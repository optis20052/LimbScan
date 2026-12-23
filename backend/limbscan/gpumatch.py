"""Exact SIFT matching on the GPU (run by gpuserve.py): the same matches, in the same order, as limbsolve's
matcher.rs and matching.py's numba code (nearest neighbour by descriptor angle, ratio test, maximum distance,
mutual). ~0.3 s instead of ~3 s on the CPU for a walk-around scan's 5000 pairs.

Exact, not close: the descriptors are bytes, their products integers, here summed by the int8 tensor cores in int32
(each byte less 128, the difference added back from each descriptor's sum), so every product is the CPU's to the
unit whatever the order of summation. One kernel goes through each pair's products tile by tile and keeps every row's
best two as matcher.rs does (the first of equal values best, a second equal one second best); it runs once over the
first picture's rows and once over the second's (the columns). The ratio and distance tests read the angles from a
table the host made with its own acos, so every decision is the CPU's too.

Usage (in the image): python gpumatch.py <in.npz> <out.npz>
  in: desc (N, 128) uint8 (all pictures, one after the other), offs (pictures + 1), pairs (P, 2) picture indices,
      acos (262145,) float64 = acos(min(b / 512^2, 1)), max_ratio, max_dist
  out: matches (M, 2) uint32 (row in the first picture, row in the second; pair by pair, rows ascending), counts (P,)
"""
import math
import os
import sys
import time

import numpy as np

os.environ.setdefault('TRITON_CACHE_DIR', '/root/.cache/triton')  # (compiled once, kept with the image's cache)
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

BM, BN = 64, 64


@triton.jit
def _best2(Q, S, work, qoff, qn, roff, rn, obase, o1, oat, o2, BM: tl.constexpr, BN: tl.constexpr):
    """One block of BM rows of one pair: over all of the pair's other rows, BN at a time, each row's best product,
    the index of its first occurrence and the second best (an equal value counted again)."""
    w = tl.program_id(0)
    p = tl.load(work + 2 * w)
    m = tl.load(work + 2 * w + 1)
    a0 = tl.load(qoff + p)
    n1 = tl.load(qn + p)
    b0 = tl.load(roff + p)
    n2 = tl.load(rn + p)
    rows = m * BM + tl.arange(0, BM)
    rok = rows < n1
    k = tl.arange(0, 128)
    a = tl.load(Q + (a0 + rows)[:, None] * 128 + k[None, :], mask=rok[:, None], other=0)
    asum = tl.load(S + a0 + rows, mask=rok, other=0)
    b1 = tl.full((BM,), -1, tl.int32)
    at = tl.full((BM,), -1, tl.int32)
    b2 = tl.full((BM,), -1, tl.int32)
    lane = tl.arange(0, BN)
    for s in range(0, n2, BN):
        cols = s + lane
        cok = cols < n2
        b = tl.load(Q + (b0 + cols)[None, :] * 128 + k[:, None], mask=cok[None, :], other=0)
        bsum = tl.load(S + b0 + cols, mask=cok, other=0)
        d = tl.dot(a, b, out_dtype=tl.int32)  # (bytes - 128) . (bytes - 128), exact
        d = d + 128 * (asum[:, None] + bsum[None, :]) + 2097152  # + 128 (sum a + sum b) + 128^3: the byte products
        d = tl.where(cok[None, :], d, -1)
        t1 = tl.max(d, axis=1)
        ti = tl.argmax(d, axis=1, tie_break_left=True)
        t2 = tl.max(tl.where(lane[None, :] == ti[:, None], -1, d), axis=1)
        # this tile after the columns before it (matcher.rs Top::put, value by value)
        gt = t1 > b1
        nb2 = tl.where(gt, tl.maximum(b1, t2), tl.where(t1 == b1, b1, tl.maximum(b2, t1)))
        at = tl.where(gt, (ti + s).to(tl.int32), at)
        b1 = tl.maximum(b1, t1)
        b2 = nb2
    o = tl.load(obase + p) + rows
    tl.store(o1 + o, b1, mask=rok)
    tl.store(oat + o, at, mask=rok)
    tl.store(o2 + o, b2, mask=rok)


def _rows(Q, S, qoff, qn, roff, rn, T, max_ratio, max_dist):
    """For every row of every pair's first side: its partner on the other side passing the tests, else -1.
    Returns (partners (sum qn,) int64 on the GPU, row offsets per pair (P + 1,) numpy)."""
    dev = Q.device
    base = np.r_[0, np.cumsum(qn)].astype(np.int64)
    nb = -(-qn // BM)
    work = np.stack([np.repeat(np.arange(len(qn)), nb), np.concatenate([np.arange(x) for x in nb])], 1) \
        if nb.sum() else np.zeros((0, 2), np.int64)
    tot = int(base[-1])
    o1 = torch.empty(tot, dtype=torch.int32, device=dev)
    oat = torch.empty(tot, dtype=torch.int32, device=dev)
    o2 = torch.empty(tot, dtype=torch.int32, device=dev)
    if len(work):
        g = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.int64)).to(dev)  # noqa: E731
        _best2[(len(work),)](Q, S, g(work.reshape(-1)), g(qoff), g(qn), g(roff), g(rn), g(base[:-1]), o1, oat, o2,
                             BM=BM, BN=BN, num_warps=4)
    top = len(T) - 1
    b1, b2 = o1.long(), o2.long()
    d1 = T[b1.clamp(0, top)]
    d2 = torch.where(b2 >= 0, T[b2.clamp(0, top)], torch.full_like(d1, math.pi))
    bad = (oat < 0) | (d1 > max_dist) | (d1 >= max_ratio * d2)
    return torch.where(bad, torch.full_like(b1, -1), oat.long()), base


def match(desc, offs, pairs, table, max_ratio, max_dist, dev='cuda'):
    desc = np.ascontiguousarray(desc, np.uint8).reshape(-1, 128)
    offs = np.asarray(offs, np.int64)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    if len(pairs) == 0:
        return np.zeros((0, 2), np.uint32), np.zeros(0, np.int64)
    D = torch.from_numpy(desc).to(dev)
    Q = (D.to(torch.int16) - 128).to(torch.int8).contiguous()
    S = Q.to(torch.int32).sum(1, dtype=torch.int32).contiguous()
    T = torch.from_numpy(np.asarray(table, np.float64)).to(dev)
    sizes = np.diff(offs)
    ao, an = offs[pairs[:, 0]], sizes[pairs[:, 0]]
    bo, bn = offs[pairs[:, 1]], sizes[pairs[:, 1]]
    r12, base1 = _rows(Q, S, ao, an, bo, bn, T, max_ratio, max_dist)  # each first-side row's partner
    r21, base2 = _rows(Q, S, bo, bn, ao, an, T, max_ratio, max_dist)  # each second-side row's partner
    pair = torch.repeat_interleave(torch.arange(len(pairs), device=dev), torch.from_numpy(an).to(dev))
    i = torch.arange(len(r12), device=dev) - torch.from_numpy(base1[:-1]).to(dev)[pair]
    at2 = (torch.from_numpy(base2[:-1]).to(dev)[pair] + r12.clamp(min=0)).clamp(0, max(len(r21) - 1, 0))
    back = r21[at2] if len(r21) else torch.full_like(r12, -1)
    ok = (r12 >= 0) & (back == i)
    m = torch.stack([i[ok], r12[ok]], 1).cpu().numpy().astype(np.uint32)
    counts = np.bincount(pair[ok].cpu().numpy(), minlength=len(pairs)).astype(np.int64)
    return m, counts


def warm():
    """The kernel compiled (or read from the cache) now, on a few random descriptors."""
    rng = np.random.default_rng(0)
    desc = rng.integers(0, 60, (300, 128), dtype=np.uint8)
    match(desc, [0, 100, 300], [[0, 1]], np.arccos(np.minimum(np.arange(262145) / 262144.0, 1.0)), 0.8, 0.7)
    torch.cuda.synchronize()


def main(argv):
    t0 = time.time()
    z = np.load(argv[0])
    m, counts = match(z['desc'], z['offs'], z['pairs'], z['acos'], float(z['max_ratio']), float(z['max_dist']))
    np.savez(argv[1], matches=m, counts=counts)
    print(f'[gpumatch] {len(counts)} pairs, {len(m)} matches in {time.time() - t0:.2f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
