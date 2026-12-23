"""How close a few-photo model comes to the full scan: K of a finished scan's photos (spread over the walk), the
model made from them, against the surface all of its photos made. Girths on the same planes (the full scan's
centreline), surface distances in the measured zone. Runs in the `limbgpu` image.

Usage: python fveval.py <data_dir> <out.json> k=5,6,8 [net=model.pt] [scans=a,b,...] [noise=deg,mm] [save=dir]
       [poses=dir] [pose_scale=fit|phone] [taper=30,70|0]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

import fvnet as F

STATIONS = ('hand_max', 'wrist', 'wrist_plus_50', 'wrist_plus_100', 'wrist_plus_150')


def stations(scan):
    """{name: (point, unit normal)} on the full scan's centreline (model frame)."""
    cl = scan.centreline
    if len(cl) < 5 or not np.isfinite(scan.wrist_s):
        return {}
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))]
    out = {}
    want = {'wrist': scan.wrist_s, 'wrist_plus_50': scan.wrist_s + 50, 'wrist_plus_100': scan.wrist_s + 100,
            'wrist_plus_150': scan.wrist_s + 150}
    if np.isfinite(scan.hand_s):
        want['hand_max'] = scan.hand_s
    # a dense profile through the zone the device covers: 30 mm into the hand to 150 mm up the forearm
    for s in np.arange(scan.wrist_s - 30, scan.wrist_s + 151, 10):
        want[f'p{s - scan.wrist_s:+.0f}'] = s
    o, A = scan.frame
    gx = ((scan.V - o) @ A[0]).max()  # the full scan's surface ends here (cut where its photos stopped)
    for k, s in want.items():
        if s < 5 or s > arc[-1] - 15:
            continue
        if (np.array([np.interp(s, arc, cl[:, i]) for i in range(3)]) - o) @ A[0] > min(gx, 225.0) - 15:
            continue
        p = np.array([np.interp(s, arc, cl[:, i]) for i in range(3)])
        a = np.array([np.interp(s - 10, arc, cl[:, i]) for i in range(3)])
        b = np.array([np.interp(s + 10, arc, cl[:, i]) for i in range(3)])
        n = b - a
        out[k] = (p, n / np.linalg.norm(n))
    return out


def girth(mesh, p, n, reach=75.0):
    """Tape-measure girth (convex hull perimeter) of the section through p with normal n, within `reach` mm."""
    from scipy.spatial import ConvexHull
    try:
        seg = trimesh.intersections.mesh_plane(mesh, n, p)
    except Exception:  # noqa: BLE001
        return None
    if len(seg) < 8:
        return None
    u = np.cross(n, [1.0, 0, 0])
    if np.linalg.norm(u) < 0.3:
        u = np.cross(n, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    q = (seg.reshape(-1, 3) - p) @ np.stack([u, v], 1)
    q = q[np.linalg.norm(q, axis=1) < reach]
    if len(q) < 8:
        return None
    try:
        h = ConvexHull(q)
    except Exception:  # noqa: BLE001
        return None
    return float(h.area)  # (2D: 'area' is the perimeter)


def zone_mask(scan, P):
    """Points (model frame) in the measured zone: from 60 mm into the hand to 150 mm up the forearm from the wrist."""
    o, A = scan.frame
    x = (P - o) @ A[0]
    return (x > -60) & (x < 150)


def surface_dist(scan, mesh, n=60000):
    import open3d as o3d

    def scene(V, Fc):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(np.asarray(V, np.float32)),
                                                     o3d.core.Tensor(np.asarray(Fc, np.int32))))
        return sc
    gt = trimesh.Trimesh(scan.V, scan.F, process=False)
    P, _ = trimesh.sample.sample_surface(mesh, n, seed=1)
    P = P[zone_mask(scan, P)]
    G, _ = trimesh.sample.sample_surface(gt, n, seed=2)
    G = G[zone_mask(scan, G)]
    if len(P) < 100 or len(G) < 100:
        return None
    d1 = scene(scan.V, scan.F).compute_signed_distance(o3d.core.Tensor(P.astype(np.float32))).numpy()
    d2 = np.abs(scene(mesh.vertices, mesh.faces).compute_distance(o3d.core.Tensor(G.astype(np.float32))).numpy())
    return {'pred_to_gt_med': float(np.median(np.abs(d1))), 'pred_to_gt_p90': float(np.percentile(np.abs(d1), 90)),
            'pred_signed_med': float(np.median(d1)), 'gt_to_pred_med': float(np.median(d2)),
            'gt_to_pred_p90': float(np.percentile(d2, 90)), 'within_2mm': float((np.abs(d1) < 2).mean())}


def eval_grid(scan):
    """The evaluation grid in the arm frame: fingertips - 25 mm to 180 mm up the forearm (multiples of 8)."""
    o, A = scan.frame
    tip = (scan.arm_b - o) @ A[0] if np.isfinite(scan.arm_b).all() else -200.0
    x0 = min(-120.0, tip - 25.0)
    lo = np.array([x0, -96.0, -96.0])
    n = np.ceil((np.array([240.0, 96.0, 96.0]) - lo) / F.VOXEL).astype(int)
    n = (n + 7) // 8 * 8
    return lo, n


def mesh_of(sdf, lo, n, frame, level=0.0):
    from skimage.measure import marching_cubes
    a = sdf.reshape(tuple(n)).float().cpu().numpy()
    if a.min() >= level or a.max() <= level:
        return None
    v, f, _, _ = marching_cubes(a, level=level, spacing=(F.VOXEL,) * 3)
    o, A = frame
    m = trimesh.Trimesh((v + lo) @ A + o, f[:, ::-1], process=False)
    parts = m.split(only_watertight=False)
    return max(parts, key=lambda x: len(x.faces)) if len(parts) else m


def solved_cameras(scan, cams_file, fit_scale=True):
    """The few-photo solve's cameras (fvposes.refine: cams.npz) in the full scan's frame: (views object for
    F.features, photo indices, scale full/solved). Placed by a similarity on the same photos' full-scan cameras
    (rotation from the orientations, size and shift from the centres); fit_scale=False keeps the solve's own size
    (the phone's), so the result carries its size error too."""
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation as Ro
    z = np.load(cams_file)
    names = [str(x) for x in z['names']]
    idx = np.array([scan.names.index(x) for x in names])
    Rq, Cq, Kq = np.asarray(z['R'], float), np.asarray(z['C'], float), np.asarray(z['K'], float)
    Rg = scan.R[idx].double().cpu().numpy()
    Cg = scan.centres()[idx]
    Q = Ro.from_matrix(np.array([Rg[i].T @ Rq[i] for i in range(len(idx))])).mean().as_matrix()
    A = Cq @ Q.T
    a0, g0 = A.mean(0), Cg.mean(0)
    s = float(np.sum((A - a0) * (Cg - g0)) / np.sum((A - a0) ** 2))
    s_use = s if fit_scale else 1.0
    Rn = np.array([R @ Q.T for R in Rq])
    Cn = s_use * (A - a0) + g0
    K = scan.K.clone()
    R = scan.R.clone()
    t = scan.t.clone()
    Kf = Kq.copy()
    Kf[:2] /= 4.0  # fvexport.DOWN
    for j, i in enumerate(idx):
        K[i] = torch.tensor(Kf, dtype=K.dtype)
        R[i] = torch.tensor(Rn[j], dtype=R.dtype)
        t[i] = torch.tensor(-Rn[j] @ Cn[j], dtype=t.dtype)
    return SimpleNamespace(K=K, R=R, t=t, field=scan.field, hw=scan.hw), idx, s


@torch.no_grad()
def reconstruct(scan, idx, net=None, noise=None, rng=None, views=None):
    """(hull mesh, network mesh) from the photos idx, with the full scan's cameras (optionally disturbed), or the
    given views' cameras."""
    lo, n = eval_grid(scan)
    P, Pa = F.grid_points(scan.frame, lo, n, F.VOXEL)
    pn = F.random_pose_noise(len(idx), noise[0], noise[1], rng) if noise else None
    ch, hull = F.features(views if views is not None else scan, idx, P, Pa, pose_noise=pn)
    hm = mesh_of(hull, lo, n, scan.frame)
    nm = None
    if net is not None:
        with torch.autocast('cuda', dtype=torch.float16):
            sdf = F.predict_sdf(net, ch, hull, tuple(n))
        nm = mesh_of(sdf[0], lo, n, scan.frame)
    return hm, nm


def score(scan, mesh, st, gt_g):
    if mesh is None:
        return None
    g = {k: girth(mesh, p, nn) for k, (p, nn) in st.items()}
    err = {k: (g[k] - gt_g[k]) for k in st if g[k] is not None and gt_g.get(k) is not None}
    return {'girth_err': err, 'surface': surface_dist(scan, mesh)}


def main(data_dir, out, args):
    ks = [int(k) for k in args.get('k', '5,6,8').split(',')]
    noise = tuple(float(x) for x in args['noise'].split(',')) if 'noise' in args else None
    files = sorted(Path(data_dir).glob('*.npz'))
    if 'scans' in args:
        want = set(args['scans'].split(','))
        files = [f for f in files if f.stem in want]
    net = None
    if 'net' in args:
        net = F.FewViewNet().to(F.dev)
        net.load_state_dict(torch.load(args['net'], map_location=F.dev)['model'])
        net.eval()
    save = Path(args['save']) if 'save' in args else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    res = []
    for fpath in files:
        t0 = time.time()
        try:
            scan = F.ScanData(fpath, gt_grid=False)
        except Exception as e:  # noqa: BLE001
            print(f'{fpath.stem}: load failed {e}', flush=True)
            continue
        st = stations(scan)
        if not st:
            continue
        gt = trimesh.Trimesh(scan.V, scan.F, process=False)
        gt_g = {k: girth(gt, p, nn) for k, (p, nn) in st.items()}
        row = {'scan': scan.name, 'title': scan.title, 'n_photos': scan.n, 'gt_girth': gt_g, 'k': {}}
        for k in ks:
            if k > scan.n:
                continue
            # k=0: every photo (the check that the hull code reproduces the full scan where outlines decide)
            idx = np.where(~scan.bad)[0] if k == 0 else F.pick_views(scan, k)
            rng = np.random.default_rng(0)
            hm, nm = reconstruct(scan, idx, net, noise, rng)
            row['k'][k] = {'views': [scan.names[i] for i in idx], 'hull': score(scan, hm, st, gt_g),
                           'net': score(scan, nm, st, gt_g) if net is not None else None}
            cf = Path(args['poses']) / f'{scan.name}_k{k}' / 'cams.npz' if 'poses' in args else None
            if cf is not None and cf.exists():
                # the same evaluation on the few-photo solve's cameras (fvposes.py) instead of the full scan's
                views, idx2, sc = solved_cameras(scan, cf, fit_scale=args.get('pose_scale', 'fit') == 'fit')
                hm2, nm2 = reconstruct(scan, idx2, net, None, rng, views=views)
                row['k'][k].update({'scale_full_over_solved': sc, 'hull_ref': score(scan, hm2, st, gt_g),
                                    'net_ref': score(scan, nm2, st, gt_g) if net is not None else None})
            if save is not None:
                if hm is not None:
                    hm.export(save / f'{scan.name}_k{k}_hull.ply')
                if nm is not None:
                    nm.export(save / f'{scan.name}_k{k}_net.ply')
        res.append(row)
        brief = []
        for k, r in row['k'].items():
            for kind in ('hull', 'net', 'hull_ref', 'net_ref'):
                if r.get(kind):
                    e = r[kind]['girth_err']
                    z = [abs(v) for kk, v in e.items() if kk.startswith('p')]
                    brief.append(f"k{k} {kind}: wrist {e.get('wrist', float('nan')):+.1f} zone|mean| {np.mean(z) if z else float('nan'):.1f}")
        print(f'{scan.name} ({time.time() - t0:.0f}s) ' + ' | '.join(brief), flush=True)
        del scan
        torch.cuda.empty_cache()
    Path(out).write_text(json.dumps(res, indent=1))
    summarize(res)


def summarize(res):
    import collections
    agg = collections.defaultdict(list)
    for r in res:
        for k, v in r['k'].items():
            for kind in ('hull', 'net', 'hull_ref', 'net_ref'):
                if v.get(kind):
                    e = v[kind]['girth_err']
                    z = [abs(x) for kk, x in e.items() if kk.startswith('p')]
                    agg[(int(k), kind, 'zone')].append(np.mean(z) if z else np.nan)
                    for s in STATIONS:
                        if s in e:
                            agg[(int(k), kind, s)].append(e[s])
                    if v[kind]['surface']:
                        agg[(int(k), kind, 'surf_med')].append(v[kind]['surface']['pred_to_gt_med'])
    for key in sorted(agg):
        a = np.array(agg[key], float)
        a = a[np.isfinite(a)]
        if key[2] in ('zone', 'surf_med'):
            print(f'k={key[0]} {key[1]:8s} {key[2]:16s} mean {a.mean():5.2f}  median {np.median(a):5.2f}  n={len(a)}')
        else:
            print(f'k={key[0]} {key[1]:8s} {key[2]:16s} bias {a.mean():+5.2f}  |mean| {np.abs(a).mean():5.2f}  '
                  f'p90 {np.percentile(np.abs(a), 90):5.2f}  n={len(a)}')


if __name__ == '__main__':
    kv = dict(a.split('=', 1) for a in sys.argv[3:])
    if 'taper' in kv:  # taper=30,70 or taper=0 (the network's correction everywhere)
        F.TAPER = tuple(float(v) for v in kv['taper'].split(',')) if kv['taper'] != '0' else None
    main(sys.argv[1], sys.argv[2], kv)
