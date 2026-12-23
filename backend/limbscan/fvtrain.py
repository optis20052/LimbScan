"""Train the few-photo shape network (fvnet.FewViewNet) on finished scans (fvexport.py), in the `limbgpu` image.

Every step: a training scan, 4-8 of its photos spread around the arm (as a guided few-photo capture takes them),
small camera and outline errors, a box of the arm (hand, wrist or forearm) -> the network's distance field against
the surface the scan's 50-70 photos made.

Usage: python fvtrain.py <data_dir> <out.pt> [iters=20000] [hold=a|b|none] [bs=4] [lr=1e-3] [size_aug=0.15]
       [pose_deg=0.6] [pose_mm=3]
  hold: leave one group of people out for an honest test (a: wrist girth < 182 mm, b: >= 182 mm; the printed hand
  is always trained on).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import fvnet as F

CROP = (48, 80, 80)  # voxels along x (the arm), y, z: 72 x 120 x 120 mm at 1.5 mm


def split(data_dir, hold):
    files = sorted(Path(data_dir).glob('*.npz'))
    meta = json.loads((Path(data_dir) / 'groups.json').read_text()) if (Path(data_dir) / 'groups.json').exists() else {}
    tr, te = [], []
    for f in files:
        g = meta.get(f.stem, 'mold')
        if g == 'odd':  # a scan whose own measurements failed: its surface is no answer to learn from
            continue
        (te if hold != 'none' and g == hold else tr).append(f)
    return tr, te


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def small_rot(deg, rng):
    from scipy.spatial.transform import Rotation as Ro
    return Ro.from_rotvec(rng.normal(0, 1, 3) * math.radians(deg) / math.sqrt(3)).as_matrix()


SIZE_AUG = 0.15  # arms made bigger or smaller by up to 15 % (with the cameras: the photos stay the same), so a
                 # held-out group of smaller (or larger) arms is not outside what the network has seen
POSE_DEG, POSE_MM = 0.6, 3.0  # largest camera errors the training adds


def sample(scan, rng):
    """One training box: (input channels (C, *CROP), hull sdf, ground-truth sdf, loss weight)."""
    sz = float(np.exp(rng.uniform(-SIZE_AUG, SIZE_AUG))) if SIZE_AUG > 0 else 1.0
    k = int(rng.choice([4, 5, 5, 6, 6, 6, 7, 8]))
    k = min(k, int((~scan.bad).sum()))
    idx = F.pick_views(scan, k, rng=rng, jitter=0.4)
    o, A = scan.frame
    # everything below in the resized arm's frame (mm); the scan itself is sampled at 1/sz
    tip = sz * ((scan.arm_b - o) @ A[0] if np.isfinite(scan.arm_b).all() else -200.0)
    gx = sz * float(((scan.V - o) @ A[0]).max())
    x_hi = min(gx - 15.0, 200.0)
    vx = F.VOXEL
    ext = np.array(CROP) * vx
    cx = rng.uniform(tip - 10.0, x_hi - ext[0] * 0.3)
    lo = np.array([cx - ext[0] / 2, -ext[1] / 2 + rng.uniform(-12, 12), -ext[2] / 2 + rng.uniform(-12, 12)])
    R = rot_x(rng.uniform(-25, 25)) @ small_rot(3.0, rng)
    shift = rng.normal(0, 2.0, 3)
    P, Pq = F.grid_points(scan.frame, lo / sz, CROP, vx / sz, rot=R, shift=shift / sz)
    pn = F.random_pose_noise(len(idx), rng.uniform(0.0, POSE_DEG), rng.uniform(0.0, POSE_MM) / sz, rng)
    # outline errors: each photo's cut-out a little fatter or thinner (px), as segmentation varies
    off = torch.tensor(rng.normal(0, 1.0, len(idx)), device=F.dev, dtype=torch.float32)
    K, Rv, tv = scan.K[idx], scan.R[idx], scan.t[idx]
    Rv = pn[0] @ Rv
    tv = tv + pn[1]
    d = F.view_distances(P, K, Rv, tv, scan.field[idx] + off[:, None, None].half(), scan.hw[idx]) * sz
    ch = F.aggregate(d, Pq[:, 0] * sz)
    hull = F.hull_sdf(d)
    gt = scan.gt.sample(Pq) * sz
    seen2 = (~torch.isnan(d)).sum(0) >= 2
    near = (gt.abs() < F.TRUNC) | (hull.abs() < F.TRUNC)
    real = Pq[:, 0] * sz < x_hi  # beyond the full scan's cut end its surface is not the limb's
    w = (1.0 + 3.0 * torch.exp(-gt.abs() / 3.0)) * (seen2 & near & real).float()
    sh = CROP
    out = [ch.view(-1, *sh), hull.view(*sh), gt.clamp(-F.TRUNC, F.TRUNC).view(*sh), w.view(*sh)]
    if rng.random() < 0.5:  # a mirrored arm (left <-> right hand) is an arm too
        out = [t.flip(-1) for t in out]
    return out


def main(data_dir, out, args):
    global SIZE_AUG, POSE_DEG, POSE_MM
    SIZE_AUG = float(args.get('size_aug', SIZE_AUG))
    POSE_DEG = float(args.get('pose_deg', POSE_DEG))
    POSE_MM = float(args.get('pose_mm', POSE_MM))
    iters = int(args.get('iters', 20000))
    bs = int(args.get('bs', 4))
    lr = float(args.get('lr', 1e-3))
    hold = args.get('hold', 'none')
    tr, te = split(data_dir, hold)
    print(f'train on {len(tr)} scans, held out {len(te)} ({hold})', flush=True)
    cache = Path(data_dir) / 'gt_cache'
    cache.mkdir(exist_ok=True)
    scans = []
    t0 = time.time()
    for f in tr:
        try:
            s = F.ScanData(f, gt_grid=False)
        except Exception as e:  # noqa: BLE001
            print(f'skip {f.stem}: {e}')
            continue
        c = cache / f'{f.stem}.pt'
        if c.exists():
            g = torch.load(c, map_location=F.dev)
            s.gt = F.GTGrid.__new__(F.GTGrid)
            s.gt.__dict__.update(g)
            s.gt.sdf = s.gt.sdf.to(F.dev)
        else:
            s.gt = F.GTGrid(s.V, s.F, s.frame)
            torch.save({k: v for k, v in s.gt.__dict__.items()}, c)
        if (~s.bad).sum() < 6:
            continue
        scans.append(s)
    print(f'{len(scans)} scans loaded in {time.time() - t0:.0f}s', flush=True)
    rng = np.random.default_rng(int(args.get('seed', 0)))
    torch.manual_seed(int(args.get('seed', 0)))
    net = F.FewViewNet().to(F.dev)
    print(f'{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters', flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler()
    hist = []
    t0 = time.time()
    for it in range(iters):
        batch = [sample(scans[rng.integers(len(scans))], rng) for _ in range(bs)]
        ch, hull, gt, w = (torch.stack([b[i] for b in batch]) for i in range(4))
        with torch.autocast('cuda', dtype=torch.float16):
            pred = hull.clamp(-F.TRUNC, F.TRUNC) + net(ch) * 4.0  # (no GROW guard: its region carries no loss)
        pred = pred.float()
        err = (pred - gt).abs()
        loss = (err * w).sum() / w.sum().clamp(min=1)
        base = ((hull.clamp(-F.TRUNC, F.TRUNC) - gt).abs() * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        hist.append((loss.item(), base.item()))
        if (it + 1) % 200 == 0:
            h = np.array(hist[-200:])
            print(f'it {it + 1:6d}  loss {h[:, 0].mean():.3f} mm (hull {h[:, 1].mean():.3f})  lr {sched.get_last_lr()[0]:.2e}  '
                  f'{(time.time() - t0) / (it + 1):.3f}s/it', flush=True)
        if (it + 1) % 2000 == 0 or it + 1 == iters:
            torch.save({'model': net.state_dict(), 'iters': it + 1, 'hold': hold, 'size_aug': SIZE_AUG,
                        'pose_deg': POSE_DEG, 'pose_mm': POSE_MM, 'train': [s.name for s in scans]}, out)


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], kv)
