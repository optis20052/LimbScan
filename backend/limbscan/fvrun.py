"""Quick scan: the limb from a few photos (about 8, ~40 degrees apart along the walk) instead of 50-70.

After the cut-outs (same as a full scan: the arm from the hand in every photo, colour + SAM 2 outlines):
  0. the photos put in order around the arm (walk_order; not always the capture order),
  1. matches between neighbouring photos on the limb (RoMa, GPU image `limbmatch`; fvmatch.py),
  2. the cameras from those matches and the phone's poses (fvposes.py / fvba.py): size from the phone's tracking,
  3. the arm's axis and wrist from the hand landmarks with these cameras (handarm.arm_in_model),
  4. the cut-outs checked against each other (repair_masks: a piece of the limb one cut-out left out is put back),
  5. the surface from a network trained on the full scans (fvnet.py, GPU image `limbgpu`; fvinfer.py): the outline
     hull of the few photos, corrected by the network on the hand and wrist where the outlines cannot tell (between
     and behind the photos); up the forearm the hull alone,
  6. measurements, exported model and colour as for a full scan (postprocess.finish_surface).

The network's weights: LIMBSCAN_FEWVIEW_NET (default <backend>/models/fewview.pt).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import trimesh

CODE = Path(__file__).resolve().parent
NET = Path(os.environ.get('LIMBSCAN_FEWVIEW_NET', CODE.parent / 'models' / 'fewview.pt'))
MATCH_IMAGE = os.environ.get('LIMBSCAN_MATCH_IMAGE', 'limbmatch')
GPU_IMAGE = os.environ.get('LIMBSCAN_GPU_IMAGE', 'limbgpu')
MAX_PHOTOS = int(os.environ.get('LIMBSCAN_QUICK_MAX', '16'))  # more photos than this: the full pipeline
# the model's outline against the cut-outs: a quick model stops 240 mm up the forearm, the cut-outs go on, so good
# quick scans score 0.79-0.96 (20 held-out scans), not a full scan's 0.95+; one that came apart scored 0.48-0.72
QUALITY_MIN = float(os.environ.get('LIMBSCAN_QUICK_QUALITY_MIN', '0.75'))


def available():
    return NET.exists() and shutil.which('podman') is not None


def is_quick(job, metas):
    """A quick scan: the app said so (meta.json 'quick'), with the phone's poses and lens for every photo."""
    meta = json.loads((job.root / 'meta.json').read_text()) if (job.root / 'meta.json').exists() else {}
    names = sorted(p.name for p in (job.root / 'images').glob('*.jpg'))
    return bool(meta.get('quick')) and 3 <= len(names) <= MAX_PHOTOS and bool(metas) \
        and all('pose' in metas.get(n, {}) and metas[n].get('K') for n in names)


def _podman(image, mounts, args, timeout=900):
    cache = Path.home() / '.cache' / 'lgcache'
    cache.mkdir(parents=True, exist_ok=True)
    cmd = ['podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all', '--security-opt', 'label=disable',
           '-e', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', '-v', f'{cache}:/root/.cache',
           '-v', f'{CODE}:/code:ro']
    for host, inside in mounts:
        cmd += ['-v', f'{host}:{inside}']
    cmd += ['-w', '/code', image, 'python', *args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f'{args[0]} failed: {(r.stdout + r.stderr)[-1500:]}')
    return r.stdout


def frame_from_arm(arm, centres):
    """(origin, rows: towards the elbow, across towards the cameras, third) as fvnet.canonical_frame."""
    o = np.asarray(arm['wrist'], float)
    x = np.asarray(arm['a'], float) - np.asarray(arm['b'], float)
    x /= np.linalg.norm(x)
    c = np.asarray(centres, float).mean(0) - o
    y = c - (c @ x) * x
    y /= np.linalg.norm(y)
    return o, np.stack([x, y, np.cross(x, y)])


REPAIR_OPEN_PX = 12      # quarter-size pixels (~14 mm on the arm): thinner than this a missed piece is edge carving
REPAIR_MIN_SHARE = 0.04  # a missed piece smaller than this share of the cut-out is left alone


def fill_holes(m, close_px=9):
    """A cut-out without speckle (closing) and without holes (background not reaching the image's edge): a hole in
    one photo's cut-out drills a tunnel through an outline hull."""
    b = cv2.morphologyEx((m > 127).astype(np.uint8), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    _, lab = cv2.connectedComponents(1 - b, connectivity=4)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    b[(b == 0) & ~np.isin(lab, edge)] = 1
    return (b * 255).astype(np.uint8)


def repair_masks(masks, K, R, C, frame, tip_x, down, log):
    """Cut-outs that miss a large piece of the limb that every other photo shows (a forearm in shadow left out of
    one cut-out: 1 of 8 photos carved the forearm away from 60 mm above the wrist in a held-out scan). The full
    pipeline does not notice (dense stereo does not carve); an outline hull keeps only what all photos agree on.
    For each photo: the hull of the other photos projected into it; a thick piece of that projection outside the
    cut-out and touching it is added to the cut-out. Thin slivers along the edge are the photo's own carving and
    stay. Returns the masks (full size), without holes (fill_holes) and repaired."""
    from .fvexport import field_K
    o, A = frame
    n = len(masks)
    masks = [fill_holes(m) for m in masks]
    small = [cv2.resize((m > 127).astype(np.uint8), (m.shape[1] // down, m.shape[0] // down),
                        interpolation=cv2.INTER_NEAREST) for m in masks]
    Kd = field_K(K, down)
    vx = 4.0
    xs = np.arange(min(-120.0, tip_x - 25.0), 260.0, vx)
    ys = np.arange(-200.0, 200.1, vx)
    W = np.stack(np.meshgrid(xs, ys, ys, indexing='ij'), -1).reshape(-1, 3) @ A + o
    seen = np.zeros((n, len(W)), bool)
    inside = np.zeros((n, len(W)), bool)
    proj = []
    for i in range(n):
        c = (W - C[i]) @ R[i].T
        z = c[:, 2]
        zs = np.where(z > 1e-6, z, 1.0)
        u, v = c[:, 0] / zs * Kd[0, 0] + Kd[0, 2], c[:, 1] / zs * Kd[1, 1] + Kd[1, 2]
        h, w = small[i].shape
        ok = (z > 1e-6) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        ui, vi = np.clip(u.astype(int), 0, w - 1), np.clip(v.astype(int), 0, h - 1)
        seen[i] = ok
        inside[i] = ok & (small[i][vi, ui] > 0)
        proj.append((ui, vi, ok, z))
    out = []
    for i in range(n):
        oth = np.arange(n) != i
        # only what most of the other photos see (a region 2-3 photos see is often a phantom of the hull)
        hull = (seen[oth].sum(0) >= max(3, n - 3)) & (inside[oth] | ~seen[oth]).all(0)
        ui, vi, ok, z = proj[i]
        k = hull & ok
        m = masks[i]
        if not k.any():
            out.append(m)
            continue
        p = np.zeros_like(small[i])
        p[vi[k], ui[k]] = 1
        r = int(np.ceil(np.median(Kd[0, 0] * vx / z[k]) / 2))  # a voxel's half size in pixels
        p = cv2.dilate(p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        miss = ((p > 0) & (small[i] == 0)).astype(np.uint8)
        e = REPAIR_OPEN_PX
        miss = cv2.morphologyEx(miss, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
        near = cv2.dilate(small[i], np.ones((5, 5), np.uint8)) > 0  # touching the cut-out
        cnt, lab, stats, _ = cv2.connectedComponentsWithStats(miss, connectivity=8)
        add = np.zeros_like(miss)
        for c in range(1, cnt):
            piece = lab == c
            if stats[c, cv2.CC_STAT_AREA] >= REPAIR_MIN_SHARE * small[i].sum() and (piece & near).sum() >= e:
                add[piece] = 1
        if add.any():
            log(f'[quick] photo {i}: its cut-out misses a piece of the limb the other photos show '
                f'({100 * add.sum() / max(1, small[i].sum()):.0f} % of its area): added')
            big = cv2.resize(add, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = np.where(big > 0, 255, m).astype(m.dtype)
        out.append(m)
    return out


def walk_order(job, names, metas):
    """The photos in order around the arm: by the phone's angle about the arm's axis (the app's placement, or the one
    found from the photos), unwrapped along the capture order. Neighbours in this order are the pairs matched. The
    capture order is not always the walk's: the app sends people back to a dot they missed (one of 22 held-out scans
    went back twice; in capture order its neighbours were 80 degrees apart and did not match)."""
    from .arscale import ar_pose
    for f in ('arm_photos.json', 'arm.json'):
        if (job.root / f).exists():
            arm = json.loads((job.root / f).read_text())
            break
    else:
        return list(names)
    a, b = np.asarray(arm['a'], float), np.asarray(arm['b'], float)
    x = (a - b) / np.linalg.norm(a - b)
    rel = np.array([ar_pose(metas[n])[:3, 3] for n in names]) - b
    rel -= np.outer(rel @ x, x)
    y = rel.mean(0)
    if np.linalg.norm(y) < 1e-6:
        y = rel[0]
    y /= np.linalg.norm(y)
    ang = np.unwrap(np.arctan2(rel @ np.cross(x, y), rel @ y))
    if len(ang) > 1 and np.corrcoef(np.arange(len(ang)), ang)[0, 1] < 0:
        ang = -ang  # the same way round as the capture
    return [names[i] for i in np.argsort(ang, kind='stable')]


def reconstruct(job, image_dir, metas):
    """The quick scan from the cut-outs on: returns the summary (as pipeline.run's)."""
    from .fvexport import DOWN, field_K, outline_field
    from .fvposes import refine
    from .handarm import arm_in_model
    from .postprocess import finish_surface
    log = job.log
    image_dir = Path(image_dir)
    mask_dir = job.root / 'colmap' / 'mask_mvs'
    work = job.root / 'quick'
    work.mkdir(exist_ok=True)
    names = sorted(p.name for p in image_dir.glob('*.jpg'))  # capture order
    order = walk_order(job, names, metas)
    log(f'[quick] {len(names)} photos' + ('' if order == names else
                                          f', in order around the arm: {[names.index(n) for n in order]}'))
    names = order
    job.status('matching the photos', 0.3)
    _podman(MATCH_IMAGE, [(image_dir.resolve(), '/img:ro'), (mask_dir.resolve(), '/mask:ro'), (work.resolve(), '/work')],
            ['fvmatch.py', '/img', '/mask', '/work/matches.npz', *names])
    job.status('camera poses', 0.45)
    few = job.root / 'colmap' / 'few'
    rec, st = refine(image_dir, mask_dir, metas, work / 'matches.npz', few, log=log)
    weak = [k for k, p in st['pairs'].items() if p['inliers'] < 100]
    if weak:
        log(f'[quick] photo pairs with few matches: {weak} (their step relies on the phone\'s tracking)')
    metric = job.root / 'colmap' / 'metric'
    shutil.rmtree(metric, ignore_errors=True)
    shutil.copytree(few / 'model', metric)
    cams = np.load(few / 'cams.npz')
    R, C, K = np.asarray(cams['R'], float), np.asarray(cams['C'], float), np.asarray(cams['K'], float)
    lmf = job.root / 'hand_landmarks.json'
    if not lmf.exists():
        raise RuntimeError('The hand was not found in the photos: keep the whole hand on screen in every photo.')
    arm = arm_in_model(metric, json.loads(lmf.read_text()), log=log)
    if arm is None:
        raise RuntimeError('The hand could not be placed from the photos: keep the whole hand on screen in every photo.')
    frame = frame_from_arm(arm, C)
    tip_x = float((np.asarray(arm['b'], float) - frame[0]) @ frame[1][0])
    masks = repair_masks([cv2.imread(str(mask_dir / (Path(n).stem + '.png')), 0) for n in names], K, R, C, frame,
                         tip_x, DOWN, log)
    fields, hw = [], []
    for m in masks:
        f = outline_field(m)
        fields.append(f)
        hw.append(f.shape)
    Kf = field_K(K, DOWN)
    np.savez(work / 'net_in.npz', field=np.stack(fields), K=np.repeat(Kf[None], len(names), 0).astype(np.float32),
             R=R.astype(np.float32), t=np.einsum('nij,nj->ni', R, -C).astype(np.float32),
             hw=np.array(hw, np.int64), frame_o=frame[0], frame_A=frame[1], tip_x=tip_x)
    job.status('limb shape (network)', 0.6)
    net_dir = NET.resolve().parent
    out = _podman(GPU_IMAGE, [(work.resolve(), '/work'), (net_dir, '/net:ro')],
                  ['fvinfer.py', '/work/net_in.npz', f'/net/{NET.name}', '/work/net_surface.ply'])
    log(out.strip().splitlines()[-1] if out.strip() else '[fv-net] done')
    surf = trimesh.load(work / 'net_surface.ply', process=False)
    scale_stats = {'reference': 'phone AR tracking', 'method': 'ar-quick', 'mode': 'arm', 'photos': len(names),
                   'pairs': st['pairs'], 'reproj_med_px': st.get('reproj_med_px'), 'focal_scale': st.get('focal_scale'),
                   'weak_pairs': weak, 'edge_vs_sheet_pct': None}
    (job.root / 'scale.json').write_text(json.dumps(scale_stats, indent=1, default=str))
    job.status('isolating limb + measurements', 0.9)
    try:
        return finish_surface(job, surf, surf, scale_stats, quality_min=QUALITY_MIN)
    except RuntimeError as e:
        if weak and 'does not match its own photos' in str(e):
            raise RuntimeError('Neighbouring photos of this quick scan could not be matched to each other, so the '
                               'model does not fit its photos. Scan again with the whole hand and forearm in view at '
                               'every dot, or make a full scan.') from e
        raise
