"""The limb's own movement through a walk-around scan, from its outlines (GPU, ~1 s; posefit.py calls it): one surface
and, for every photo, a small turn and shift of the limb such that the surface drawn there covers the limb's cut-out.

An arm held up in the air sinks and turns by millimetres and degrees while the phone walks around it. The size step
follows it from photo to photo by the points on its skin (lensshift.py), which fit neighbouring photos well but drift
along the walk: ~4 degrees from its first photo to its last on two real arms (21 Dec, cut-outs that agreed on one shape
to 0.91 only). So the movement is a chain: what it does between two neighbouring photos stays close to what the points
said (CHAIN), the outlines bend the chain as a whole. Fitted photo by photo without the chain the outlines agree better
still, but on wrong cameras: a third to a half of the stereo matches were lost, with it none.

Where a cut-out stops before the arm does (a sleeve or a shoulder in front of the elbow), that part of the photo says
nothing: found here (_hidden) and left out here and in every later step.

Between two photos that few matches on the skin hold together (posefit._give), the chain gives more.

Usage: python irpose.py <in.npz> <out.npz> [key=value ...]
"""
import sys
import time

import numpy as np
import torch
import nvdiffrast.torch as dr
from largesteps.geometry import compute_matrix
from largesteps.optimize import AdamUniform
from largesteps.parameterize import to_differential
from largesteps.solvers import solve as lsolve

import irshape
from irrefine import dev
from irshape import context, outline, rodrigues, solver

CHAIN = 0.5, 0.25    # mm and degrees: how far the limb's movement between two photos may be from what the points said
WHOLE = 15.0, 6.0    # mm and degrees: and in all
PULL = 37.0          # what 1 mm between a photo's cut-out and the drawn outline weighs against that
SLICE = 10.0         # mm along the forearm (hidden)
LEAST = 100.0        # mm above the wrist: the arm counts at least to here


class _Photos:
    """The cut-outs (at the size posefit.py gives them) and their cameras, with the limb's movement w, d (n, 3) about
    mid (model frame): the photos' part that irshape.outline reads."""

    def __init__(self, z):
        ms = [z[f'mask_{i}'].astype(np.float32) / 255.0 for i in range(len(z['names']))]
        self.n = len(ms)
        self.H, self.W = (-(-max(m.shape[k] for m in ms) // 8) * 8 for k in (0, 1))
        mask, inside = np.zeros((2, self.n, self.H, self.W), np.float32)
        for i, m in enumerate(ms):
            mask[i, :m.shape[0], :m.shape[1]] = m
            inside[i, :m.shape[0], :m.shape[1]] = 1
        self.mask, self.inside = torch.tensor(mask, device=dev), torch.tensor(inside, device=dev)
        K = torch.tensor(z['K'], dtype=torch.float32, device=dev)
        self.f, self.c = torch.stack([K[:, 0, 0], K[:, 1, 1]], 1), torch.stack([K[:, 0, 2], K[:, 1, 2]], 1)
        # the photo's own edges in these pixels (the cut-outs are cropped)
        self.lo, self.hi = (torch.tensor(z[k], dtype=torch.float32, device=dev) for k in ('lo', 'hi'))
        self.R0, self.t0 = (torch.tensor(z[k], dtype=torch.float32, device=dev) for k in ('R', 't'))
        self.whole = 'whole' in z and bool(z['whole'])  # what lies beyond the forearm's end has to fit too (_hidden)
        self.w, self.d = (torch.zeros(self.n, 3, device=dev, requires_grad=True) for _ in range(2))

    def weigh(self, mid):
        """Each photo's mismatch counts as its mean distance along the outline, in mm."""
        self.mid = mid
        b = (self.mask > 0.5).float()[:, None]
        around = (torch.nn.functional.max_pool2d(b, 3, 1, 1) - b).sum((1, 2, 3)).clamp(min=50)
        depth = (torch.einsum('nij,j->ni', self.R0, mid) + self.t0)[:, 2]
        self.mm = depth / self.f.mean(1)  # (a pixel at the limb)
        self.per = (self.mm / around)[:, None, None]
        self.hide(torch.zeros_like(self.mask, dtype=torch.bool))

    def hide(self, hidden):
        self.hidden = hidden
        self.valid = (self.inside * ~hidden * self.per).contiguous()
        self._vsum = torch.tensor(1.0, device=dev)  # (outline's norm)

    def pose(self, s, e):
        """The cameras of photos s..e as they see the limb where it was then."""
        M = rodrigues(self.w[s:e])
        t = self.t0[s:e] + torch.einsum('nij,nj->ni', self.R0[s:e], self.mid + self.d[s:e] - M @ self.mid)
        return self.R0[s:e] @ M, t


def _draw(vw, ctx, V, Fi, along=None):
    """The pixels the surface covers in each photo (bool) and, with along (a number per vertex), its value there."""
    with torch.no_grad():
        X, _ = irshape._Sub(vw, 0, vw.n).clip(V)
        rast, _ = dr.rasterize(ctx, X, Fi, (vw.H, vw.W))
        on = rast[..., 3] > 0
        if along is None:
            return on, None
        a = dr.interpolate(along[None, :, None].expand(1, -1, 1).contiguous(), rast, Fi)[0][..., 0]
        return on, a


def _widths(vw, O, axis, at):
    """The arm's width in every cut-out (mm; n photos x the places `at`, mm up the forearm from O): from its middle to
    both edges, square to the forearm and to the line of sight. nan: not on the photo, or cut by its edge; 0: nothing of
    the arm there. And the direction each photo looks from, around the forearm (radians)."""
    reach, step = 80.0, 0.5
    r = torch.arange(-reach, reach + step / 2, step, device=dev)
    with torch.no_grad():
        R, t = vw.pose(0, vw.n)
        C = -torch.einsum('nji,nj->ni', R, t)
        X = O + torch.tensor(at, dtype=torch.float32, device=dev)[:, None] * axis  # (k, 3)
        v = X[None] - C[:, None]
        v = v - (v @ axis)[..., None] * axis
        D = v.norm(dim=-1)
        e = torch.linalg.cross(axis.expand_as(v), v / D[..., None])
        Q = X[None, :, None] + r[None, None, :, None] * e[:, :, None]  # (n, k, m, 3)
        q = torch.einsum('nij,nkmj->nkmi', R, Q) + t[:, None, None]
        uv = q[..., :2] / q[..., 2:].clamp(min=1.0) * vw.f[:, None, None] + vw.c[:, None, None]
        there = ((uv >= vw.lo[:, None, None] + 1) & (uv < vw.hi[:, None, None] - 1)).all(-1)
        px = torch.floor(uv).long()
        inn = (px[..., 0] >= 0) & (px[..., 1] >= 0) & (px[..., 0] < vw.W) & (px[..., 1] < vw.H)
        ph = torch.arange(vw.n, device=dev)[:, None, None].expand_as(inn)
        on = inn & (vw.mask[ph, px[..., 1].clamp(0, vw.H - 1), px[..., 0].clamp(0, vw.W - 1)] > 0.5)
        a = torch.linalg.cross(axis, torch.eye(3, device=dev)[axis.abs().argmin()])
        a = a / a.norm()
        c = C - O
        way = torch.atan2(c @ torch.linalg.cross(axis, a), c @ a).cpu().numpy()
    on, there, D, r = on.cpu().numpy(), there.cpu().numpy(), D.cpu().numpy(), r.cpu().numpy()
    w = np.full(on.shape[:2], np.nan)
    m = len(r) // 2
    near = int(15 / step)
    for i in range(on.shape[0]):
        for k in range(on.shape[1]):
            if not there[i, k, m]:
                continue
            o = np.flatnonzero(on[i, k, m - near:m + near + 1])
            if not len(o):
                w[i, k] = 0.0
                continue
            c = m - near + o[np.argmin(np.abs(o - near))]
            off = np.flatnonzero(~on[i, k])
            j0, j1 = off[off < c], off[off > c]
            j0, j1 = j0[-1] if len(j0) else -1, j1[0] if len(j1) else len(r)
            if j0 < 0 or j1 >= len(r) or not there[i, k, j0] or not there[i, k, j1]:
                continue  # (cut by the photo's edge)
            x0, x1 = r[j0 + 1] - step / 2, r[j1 - 1] + step / 2
            w[i, k] = x1 / np.hypot(1, x1 / D[i, k]) - x0 / np.hypot(1, x0 / D[i, k])  # (between the tangent lines)
    return w, way


def _expected(w, way):
    """The width the arm has from each photo's side by what most of them show (the same from opposite sides, smooth
    around the arm): n numbers, or None. Something in front of it only ever makes it narrower."""
    ok = np.isfinite(w)
    if ok.sum() < 8:
        return None
    A = np.c_[np.ones(len(way)), np.cos(2 * way), np.sin(2 * way)]
    use = ok & (w > 0.8 * np.percentile(w[ok], 70))
    for _ in range(6):
        if use.sum() < 6:
            return None
        # (held near a round arm: a few photos from one side alone do not say how flat it is)
        c = np.linalg.solve(A[use].T @ A[use] + np.diag([0, 1.0, 1.0]), A[use].T @ w[use])
        now = ok & (w > A @ c - np.maximum(4.0, 0.06 * c[0]))
        if (now == use).all():
            break
        use = now
    return A @ c


def _beside(vw, O, axis):
    """How far up the arm every pixel looks (mm above the wrist; (n, H, W)): where its line of sight passes nearest to
    the forearm's own line."""
    with torch.no_grad():
        R, t = vw.pose(0, vw.n)
        y, x = torch.meshgrid(torch.arange(vw.H, device=dev) + 0.5, torch.arange(vw.W, device=dev) + 0.5, indexing='ij')
        d = torch.stack([(x[None] - vw.c[:, :1, None]) / vw.f[:, :1, None], (y[None] - vw.c[:, 1:, None]) / vw.f[:, 1:, None],
                         torch.ones(vw.n, vw.H, vw.W, device=dev)], -1)
        d = torch.einsum('nhwi,nij->nhwj', d / d.norm(dim=-1, keepdim=True), R)
        w = -torch.einsum('nji,nj->ni', R, t) - O  # (from the forearm's place at the wrist to the camera)
        b = d @ axis
        return ((w @ axis)[:, None, None] - b * torch.einsum('nhwi,ni->nhw', d, w)) / (1 - b ** 2).clamp(min=0.05)


def _hidden(vw, ctx, V, Fi, O, axis):
    """Where something hides the arm (a sleeve, a shoulder): from there up its width in a photo is well below what the
    others show from its side (_widths, _expected: from the cut-outs alone, however fat the model still is). The arm ends
    (`end`, mm above the wrist) where fewer than 60 % of the photos show its whole width. Returns (the pixels that say
    nothing for the fit: a photo's hidden part, ~10 mm around the arm and nothing of the cut-outs, and everybody's beyond
    the end; the hidden parts alone, for the later steps; `ends`: where each photo's begins, inf: nowhere; end). (n, H, W)
    bool.
    Beyond the end the cut-outs do not count either, unless the model is to hold the elbow (vw.whole): held up in the air,
    the elbow and what is behind it do not move with the hand (23 Dec: they turned the cameras of a real arm by up to 1.6
    deg; without them the outlines of six real arms lie 0.4-1.0 mm off instead of 0.5-1.7, those of still printed hands
    the same)."""
    at = np.arange(40.0, 360.0, SLICE)
    w, way = _widths(vw, O, axis, at)
    whole = np.full(w.shape, np.nan)
    for k in range(len(at)):
        x = _expected(w[:, k], way)
        if x is not None:
            whole[:, k] = np.where(np.isfinite(w[:, k]), w[:, k] > x - np.maximum(6.0, 0.08 * x), np.nan)
    seen = np.isfinite(whole).sum(0)
    good = (seen >= 6) & (np.nan_to_num(whole).sum(0) >= 0.6 * seen)
    last = len(at) if good.all() else int(np.argmin(good))
    end = float(at[last]) if last < len(at) else float(at[-1] + SLICE)
    ends = np.full(vw.n, np.inf)
    for i in range(vw.n):
        for k in range(last):
            r = whole[i, k:last]
            if whole[i, k] == 0 and np.nanmean(r) < 0.4:
                ends[i] = at[k] - 0.5 * SLICE
                break
    on, a = _draw(vw, ctx, V, Fi, (V - O) @ axis)
    e = torch.tensor(np.where(np.isfinite(ends), ends, 1e9), dtype=torch.float32, device=dev)[:, None, None]
    r = int(np.ceil(10.0 / float(vw.mm.mean())))
    cut = vw.mask > 0.5

    def around(x):
        return (torch.nn.functional.max_pool2d(x.float()[:, None], 2 * r + 1, 1, r)[:, 0] > 0) & ~cut
    silent = around(on & ((a > e) | (a > end)))
    if not vw.whole:
        silent |= cut & (_beside(vw, O, axis) > max(end, LEAST))
    return silent, around(on & (a > e)), ends, end


def _overlap(vw, ctx, V, Fi):
    on, _ = _draw(vw, ctx, V, Fi)
    cut, seen = vw.mask > 0.5, (vw.inside > 0) & ~vw.hidden
    return ((on & cut & seen).sum((1, 2)) / ((on | cut) & seen).sum((1, 2)).clamp(min=1)).cpu().numpy()


def run(prep, out, iters=250, lam=30.0, lr=0.25, chain_mm=CHAIN[0], chain_deg=CHAIN[1], whole_mm=WHOLE[0],
        whole_deg=WHOLE[1], pull=PULL, step_mm=0.15, step_rad=0.0015, log=print):
    t0 = time.time()
    z = dict(np.load(prep))
    vw = _Photos(z)
    V0 = torch.tensor(z['V'], dtype=torch.float32, device=dev)
    F = torch.tensor(z['F'], dtype=torch.int64, device=dev)
    Fi = F.int().contiguous()
    # the forearm's own line: its direction, up from the wrist, and the place on it beside the wrist
    axis, O = (torch.tensor(z[k], dtype=torch.float32, device=dev) for k in ('axis', 'on'))
    vw.weigh(V0[((V0 - O) @ axis).abs() < 60].mean(0))
    M = compute_matrix(V0, F, lam)
    S = solver(M)
    u = to_differential(M, V0).clone().requires_grad_(True)
    opt = AdamUniform([u], lr=lr)
    popt = torch.optim.Adam([{'params': [vw.w]}, {'params': [vw.d]}], lr=1.0)
    ctx = context()
    silent, hidden, ends, end = _hidden(vw, ctx, V0, Fi, O, axis)
    vw.hide(silent)
    before = _overlap(vw, ctx, V0, Fi)
    cw, ww = np.radians(chain_deg), np.radians(whole_deg)
    give = torch.tensor(z['give'] if 'give' in z else np.ones(vw.n - 1), dtype=torch.float32, device=dev)[:, None]
    looks = {int(iters * s) for s in (0.15, 0.4, 0.65)}
    for it in range(int(iters)):
        k = min(1.0, (iters - it) / (0.4 * iters))
        popt.param_groups[0]['lr'], popt.param_groups[1]['lr'] = step_rad * k, step_mm * k
        opt.zero_grad()
        popt.zero_grad()
        V = lsolve(S, u)
        sil, gV, _ = outline(vw, ctx, V.detach(), Fi)
        V.backward(gV)
        with torch.no_grad():  # (the outlines' pull, and the chain's: the gradient of half its squared stretch)
            for p, c, a in ((vw.d, chain_mm, whole_mm), (vw.w, cw, ww)):
                s = (p[1:] - p[:-1]) / (c * give) ** 2
                g = pull * p.grad + p / a ** 2
                g[1:] += s
                g[:-1] -= s
                p.grad.copy_(g)
        opt.step()
        popt.step()
        if it in looks:
            silent, hidden, ends, end = _hidden(vw, ctx, V.detach(), Fi, O, axis)
            vw.hide(silent)
    with torch.no_grad():
        V = lsolve(S, u)
        after = _overlap(vw, ctx, V, Fi)
        R1, t1 = vw.pose(0, vw.n)
        # the size stays the cameras': as far from each other as they were
        C0, C1 = (-torch.einsum('nji,nj->ni', R, t) for R, t in ((vw.R0, vw.t0), (R1, t1)))
        a, b = (C1 - C1.mean(0)).double(), (C0 - C0.mean(0)).double()
        A, D, B = torch.linalg.svd(a.T @ b)
        D[-1] *= torch.sign(torch.linalg.det(A @ B))
        size = float(D.sum() / (a ** 2).sum())
        w, d = vw.w - vw.w.mean(0), vw.d - vw.d.mean(0)
        far, turn = d.norm(dim=1).cpu().numpy(), np.degrees(w.norm(dim=1).cpu().numpy())
        off = (sil / vw.n).item()
    if hasattr(S, 'close'):
        S.close()
    hid = hidden.cpu().numpy()
    np.savez(out, names=z['names'], R=R1.cpu().numpy(), t=t1.cpu().numpy() * size, size=size, before=before, after=after,
             ends=ends, end=end, moved_mm=far, turned_deg=turn, V=V.cpu().numpy() * size, F=z['F'], off_mm=off,
             **{f'hidden_{i}': np.packbits(hid[i][:z[f'mask_{i}'].shape[0], :z[f'mask_{i}'].shape[1]])
                for i in range(vw.n) if np.isfinite(ends[i])})
    log(f'[posefit] {vw.n} photos, {len(V0)} points, {int(iters)} steps in {time.time() - t0:.2f}s')


def main(argv):
    """argv: <in.npz> <out.npz> [key=value ...] (the command line; also gpuserve.py's requests)."""
    run(argv[0], argv[1], **{k: float(v) for k, v in (a.split('=') for a in argv[2:])})


if __name__ == '__main__':
    main(sys.argv[1:])
