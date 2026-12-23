"""The few-photo network's limb surface for one scan (in the `limbgpu` image).

    python fvinfer.py <in.npz> <weights.pt> <out.ply>

in.npz (written by fvrun.py): the photos' outline fields (fvexport.outline_field), their cameras at the fields'
scale (K, world->camera R, t; mm), the fields' sizes, and the arm frame (origin at the wrist, rows: towards the
elbow, across towards the cameras, the third axis) with the fingertips' place along the arm.
out.ply: the closed surface (mm, world frame), the largest piece of the network's zero level.
"""
import sys
from types import SimpleNamespace

import numpy as np
import torch
import trimesh

import fvnet as F


def grid(tip_x):
    """The evaluation grid in the arm frame (as fveval.eval_grid): fingertips - 25 mm to 240 mm up the forearm."""
    x0 = min(-120.0, float(tip_x) - 25.0)
    lo = np.array([x0, -96.0, -96.0])
    n = np.ceil((np.array([240.0, 96.0, 96.0]) - lo) / F.VOXEL).astype(int)
    return lo, (n + 7) // 8 * 8


WIDE = 64  # voxels added on each side across the arm for the outline hull (+-96 mm -> +-192 mm)


def hull_raw(views, idx, frame, lo, n, slab=24):
    """The outline hull's distance (mm, untruncated: 40 where fewer than two photos see the point) on a grid, a slab
    of x at a time."""
    out = torch.empty(tuple(n), device=F.dev)
    for i in range(0, n[0], slab):
        m = min(slab, n[0] - i)
        P, _ = F.grid_points(frame, lo + np.array([i * F.VOXEL, 0, 0]), (m, n[1], n[2]), F.VOXEL)
        d = F.view_distances(P, views.K[idx], views.R[idx], views.t[idx], views.field[idx], views.hw[idx])
        out[i:i + m] = F.hull_sdf(d).view(m, n[1], n[2])
    return out


def surface(net, views, frame, tip_x):
    """The network's correction on the box along the hand's axis (what it was trained on: the hand, the wrist and the
    forearm's start, where the correction fades out), the outline hull on a box twice as wide: a wrist bent 30-40
    degrees takes the forearm out of the narrow box (held-out scans cut 50-180 mm above the wrist)."""
    from skimage.measure import marching_cubes
    lo, n = grid(tip_x)
    P, Pa = F.grid_points(frame, lo, n, F.VOXEL)
    idx = np.arange(views.K.shape[0])
    lo2 = lo - np.array([0.0, WIDE * F.VOXEL, WIDE * F.VOXEL])
    n2 = n + np.array([0, 2 * WIDE, 2 * WIDE])
    with torch.no_grad():
        ch, _ = F.features(views, idx, P, Pa)
        with torch.autocast('cuda', dtype=torch.float16):
            corr = F.correction(net, ch, tuple(n))[0].float()
        del ch, P, Pa
        raw = hull_raw(views, idx, frame, lo2, n2)
        c2 = torch.zeros_like(raw)
        c2[:, WIDE:WIDE + n[1], WIDE:WIDE + n[2]] = corr
        sdf = F.combine(raw, c2)
    lo = lo2
    a = sdf.cpu().numpy()
    if a.min() >= 0 or a.max() <= 0:
        raise RuntimeError('the network found no surface')
    # one voxel of 'outside' all round, so the surface closes where the limb leaves the grid (the forearm's cut end)
    a = np.pad(a, 1, constant_values=max(float(a.max()), 1.0))
    v, f, _, _ = marching_cubes(a, level=0.0, spacing=(F.VOXEL,) * 3)
    o, A = frame
    m = trimesh.Trimesh((v + lo - F.VOXEL) @ A + o, f, process=True)
    parts = m.split(only_watertight=False)
    m = max(parts, key=lambda x: len(x.faces)) if len(parts) else m
    if m.volume < 0:  # the frame may be a reflection; normals must point out of the limb
        m.invert()
    return m


def main(inp, weights, out):
    z = np.load(inp)
    t = lambda k, dt=torch.float32: torch.tensor(z[k], device=F.dev, dtype=dt)  # noqa: E731
    views = SimpleNamespace(K=t('K'), R=t('R'), t=t('t'), field=t('field', torch.float16),
                            hw=torch.tensor(z['hw'], device=F.dev))
    frame = (np.asarray(z['frame_o'], float), np.asarray(z['frame_A'], float))
    net = F.FewViewNet().to(F.dev)
    net.load_state_dict(torch.load(weights, map_location=F.dev)['model'])
    net.eval()
    m = surface(net, views, frame, float(z['tip_x']))
    m.export(out)
    print(f'[fv-net] surface: {len(m.vertices)} vertices, watertight {m.is_watertight}, '
          f'extent {np.round(m.extents).astype(int).tolist()} mm', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
