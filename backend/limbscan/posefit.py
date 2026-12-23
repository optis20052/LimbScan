"""Walk-around scans: the limb's own movement taken out of the cameras by its outlines, before the stereo and the
outline model are made from them (irpose.py does the fit, on the GPU).

The size step follows the limb from photo to photo by the points on its skin; over a whole walk that drifts (an arm held
up in the air: ~4 degrees, 3-5 mm). A rough outline model from all the cut-outs is moved, photo by photo, until it covers
them, the photos next to each other staying as the points had them. The corrected cameras replace colmap/metric's.

It also finds where a cut-out ends before the arm does (a sleeve, a shoulder in front of the elbow). Those parts are
written to colmap/mask_unknown/<photo>.png (255: this photo does not say what is there; the photos without such a part
have no file): the later steps leave them out instead of the whole photo.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

ON = os.environ.get('LIMBSCAN_POSEFIT', '1') == '1'
DOWN = 4            # the cut-outs' size for the fit: a pixel is ~1 mm at the limb, its share of cover seen to ~0.1
AWAY = 0.65          # (_rough)
ONE_SHAPE = 0.91     # the least overlap of the photos with the one shape after the fit (median). 23 Dec: 17 good scans 0.948-0.979,
#                      two of them of limbs that moved a lot; one of those followed badly 0.87, its girths up to 3 mm off
ROUGH_MM = 5.0, 2.5  # the rough model's grid: first the whole space around the arm, then the limb's box
HELD = 100, 20.0     # fewer matches on the skin than this between a photo and the next (limbspots.find): the chain gives there, up
#                      to 20 times (10 mm, 5 deg) where there are none: the arm was moved quickly, or a photo in between failed


class Moved(RuntimeError):
    """The photos do not show one shape: the scan is refused (its text is what the user reads). overlap: of theirs with the
    shape found, the median. An arm that drifts or is moved as a whole is followed (23 Dec: one pushed by 10 cm in mid-walk
    came out as when it lay still); this is a hand that changed, or a movement too quick to follow."""

    def __init__(self, overlap):
        super().__init__(f'The photos do not show one shape (overlap {overlap:.2f}, good scans 0.95+): the fingers or the '
                         'wrist changed position during the walk, or the arm moved too quickly to be followed. Scan again: '
                         'the arm may move a little, but the hand keeps its shape. It helps when the elbow rests on '
                         'something.')


def unknown_dir(mask_dir):
    return Path(mask_dir).parent / 'mask_unknown'


def _rough(model, masks, arm, photos):
    """The rough outline model (V, F) in mm: what most of the photos have in view and nearly all of those in their
    cut-outs (70 % on the hand, whose thin fingers a camera a few mm off would cut away). arm: handarm.arm_in_model's (the
    fingertips b, the wrist). And the names of the photos that show the limb somewhere else entirely, left out: less than
    AWAY of what 70 % of the photos agree on is in their cut-outs (a real arm whose hand moved 5-8 cm at the end of the walk,
    19 Dec: 0.04-0.64 in those photos, and they carved the whole forearm away; good photos, sleeves included: 0.81 or
    more)."""
    from scipy import ndimage
    from skimage import measure
    from . import fast
    from .hull import _box_around, _rec, _views, carve, mask_agreement
    W, tip = np.asarray(arm['wrist'], float), np.asarray(arm['b'], float)
    up = (W - tip) / np.linalg.norm(W - tip)
    ends = np.array([tip - 30 * up, W + 330 * up])
    lo, hi = ends.min(0) - 250, ends.max(0) + 250

    names = [im.name for im in _rec(model).images.values() if (masks / (Path(im.name).stem + '.png')).exists()]
    here = [True] * len(names)

    def solid(lo, hi, mm, share=0.12):
        occ, org, vx, _, _ = carve(model, masks, lo, hi, voxel=mm, min_views=int(0.6 * min(photos, sum(here))), grow_px=0,
                                  miss_share=share, hand=(W.astype(np.float32), (-up).astype(np.float32), 0.3),
                                  log=lambda *a: None, unknown=False, keep=here)
        lab, n = ndimage.label(occ > 0.5)
        if n == 0:
            return None, org, vx
        k = 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
        return lab == k, org, vx
    s, org, vx = solid(lo, hi, ROUGH_MM[0], 0.3)
    views = _views(model, masks, 0)
    if s is None or len(views) != len(names):
        return None
    agree = mask_agreement(views, (np.argwhere(s) * vx + org).astype(np.float32))
    if (agree < AWAY).any():
        here = [bool(a >= AWAY) for a in agree]
    s, org, vx = solid(lo, hi, ROUGH_MM[0])
    box = None if s is None else _box_around(s, 2)
    if box is None:
        return None
    lo = org + vx * np.array([b.start for b in box])
    hi = org + vx * np.array([b.stop - 1 for b in box])
    s, org, vx = solid(lo, hi, ROUGH_MM[1])
    if s is None or s.sum() < 2000:
        return None
    f = ndimage.gaussian_filter(np.pad(s, 3).astype(np.float32), 1.0)
    v, F, _, _ = measure.marching_cubes(f, 0.5)
    import trimesh
    m = trimesh.Trimesh((v - 3) * vx + org, F[:, ::-1], process=True)
    m = max(fast.split(m), key=lambda x: len(x.faces))
    if fast.faces_inward(m):
        m.invert()
    return np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32), {n for n, h in zip(names, here) if not h}


def _give(job, names):
    """How much more than usual the chain gives between each photo of names and the next."""
    p = job.root / 'colmap' / 'held.json'
    if not p.exists():
        return np.ones(len(names) - 1)
    h = json.loads(p.read_text())
    n = np.array([min([c for a, b, c in zip(h['names'], h['names'][1:], h['held']) if a < v and b > u] or [0])
                  for u, v in zip(names, names[1:])], float)
    return np.minimum(HELD[1], np.maximum(1.0, HELD[0] / np.maximum(n, 1)))


def _gpu(job, work, args):
    """irpose.py on work/ (in.npz -> out.npz): in the scan's warm GPU process, else in a container of its own."""
    from . import shape
    w = shape.in_scan(job, work)
    r = shape.gpu_call(job, 'irpose', [f'{w}/in.npz', f'{w}/out.npz', *args], 120)
    if r is not None:
        return r
    r = subprocess.run(shape._gpu_run(work, args, ['irpose.py', '/work/in.npz', '/work/out.npz']), capture_output=True,
                       text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


def fit(job, log=print):
    """Corrects colmap/metric's cameras and writes the photos' unknown parts; True when it did (then the later camera fix
    by outlines, shape.fix_cameras, is not needed)."""
    from . import shape
    from .handarm import arm_in_model
    from .irprep import _part as crop
    from .postprocess import _part
    model, masks, lmf = job.root / 'colmap' / 'metric', job.root / 'colmap' / 'mask_mvs', job.root / 'hand_landmarks.json'
    shutil.rmtree(unknown_dir(masks), ignore_errors=True)
    if not (ON and shape.available() and masks.exists() and lmf.exists()):
        return False
    import cv2
    import pycolmap
    t0 = time.time()
    arm = arm_in_model(model, json.loads(lmf.read_text()), log=lambda *a: None)
    if arm is None:
        log('[posefit] hand not found in 3D: the cameras stay')
        return False
    from concurrent.futures import ThreadPoolExecutor
    rec = pycolmap.Reconstruction(str(model))
    ims = sorted((im for im in rec.images.values() if im.has_pose), key=lambda i: i.name)
    with ThreadPoolExecutor(8) as ex:
        # (each photo's crop, kept for the shape step: irprep._part)
        fr = ex.submit(_rough, model, masks, arm, len(ims))
        parts = list(ex.map(lambda im: crop(job.root, masks, im.name, rec.cameras[im.camera_id], 48), ims))
        rough = fr.result()
    away = rough[2] if rough is not None else set()
    if away:
        log(f'[posefit] {len(away)} of {len(ims)} photos show the limb somewhere else, left out: '
            + ', '.join(sorted(Path(n).stem for n in away)))
    use = [(im, p) for im, p in zip(ims, parts) if p is not None and im.name not in away]
    if rough is None or len(use) < 12:
        log(f'[posefit] {"no rough model" if rough is None else f"{len(use)} usable cut-outs"}: the cameras stay')
        return False
    z = dict(names=np.array([im.name for im, _ in use]), V=rough[0], F=rough[1], wrist=np.asarray(arm['wrist'], float))
    up = z['wrist'] - np.asarray(arm['b'], float)
    z['up'] = up / np.linalg.norm(up)
    # the forearm's own line (the hand can be bent against it): its direction, and the place on it beside the wrist
    from .measure import _forearm_line
    T3 = rough[0][rough[1]].astype(float)
    C, A = T3.mean(1), np.linalg.norm(np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]), axis=1) / 2
    line = _forearm_line(C, A, z['wrist'], z['up'], 15.0)
    z['axis'] = z['up'] if line is None else line
    s = (C - z['wrist']) @ z['axis']
    near = (s > 15) & (s < 0.55 * s.max())
    mid = (C[near] * A[near, None]).sum(0) / max(A[near].sum(), 1e-9) if near.any() else z['wrist']
    z['on'] = mid - z['axis'] * ((mid - z['wrist']) @ z['axis'])
    Ks, edges = [], []
    for i, (im, p) in enumerate(use):
        m, K = p[1], p[2].copy()
        h, w = m.shape[0] // DOWN * DOWN, m.shape[1] // DOWN * DOWN
        z[f'mask_{i}'] = np.round(m[:h, :w].reshape(h // DOWN, DOWN, w // DOWN, DOWN).mean((1, 3))).astype(np.uint8)
        K[:2] /= DOWN
        Ks.append(K)
        edges.append([[-p[4][0], -p[4][1]], [p[3][0] - p[4][0], p[3][1] - p[4][1]]])
    T = [im.cam_from_world() for im, _ in use]
    edges = np.array(edges, float) / DOWN
    z.update(K=np.stack(Ks), lo=edges[:, 0], hi=edges[:, 1], R=np.stack([t.rotation.matrix() for t in T]),
             t=np.stack([np.asarray(t.translation) for t in T]))
    z['give'] = _give(job, [im.name for im, _ in use])
    z['whole'] = _part(job) == 'elbow'  # (asked for: then what lies beyond the forearm has to fit as well)
    work = job.root / 'posefit'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    np.savez(work / 'in.npz', **z)
    t1 = time.time()
    rc, text = _gpu(job, work, [])
    if rc != 0 or not (work / 'out.npz').exists():
        log(f'[posefit] failed: {text.strip().splitlines()[-1:]}: the cameras stay')
        return False
    r = dict(np.load(work / 'out.npz'))
    t2 = time.time()
    if np.median(r['after']) < ONE_SHAPE:
        # said now, not after the 12 s of steps the result would fail at (postprocess.QUALITY_MIN_FIT)
        raise Moved(float(np.median(r['after'])))
    # the cameras as they came are kept beside (for tools), the corrected ones take their place
    old = job.root / 'colmap' / 'metric_room'
    shutil.rmtree(old, ignore_errors=True)
    shutil.copytree(model, old)
    for (im, _), R, t in zip(use, r['R'].astype(float), r['t'].astype(float)):
        U, _, Vt = np.linalg.svd(R)
        rec.frames[im.frame_id].rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(U @ Vt), t)
    rec.write(str(model))
    ends = r['ends']
    if np.isfinite(ends).any():
        unknown_dir(masks).mkdir()
        for i, (im, p) in enumerate(use):
            if not np.isfinite(ends[i]):
                continue
            h, w = z[f'mask_{i}'].shape
            hid = np.unpackbits(r[f'hidden_{i}'], count=h * w).reshape(h, w).astype(np.uint8)
            # from the crop of the undistorted photo back to the photo as it is (the cut-outs' pixels)
            cam, (fw, fh) = rec.cameras[im.camera_id], p[3]
            x, y = np.meshgrid(np.arange(fw // DOWN) * DOWN + DOWN / 2, np.arange(fh // DOWN) * DOWN + DOWN / 2)
            n = cam.cam_from_img(np.c_[x.ravel(), y.ravel()].astype(float) * (cam.width / fw))
            q = np.c_[n, np.ones(len(n))] @ z['K'][i].T
            u, v = np.floor(q[:, 0] + 0.5 / DOWN).astype(int), np.floor(q[:, 1] + 0.5 / DOWN).astype(int)
            ok = (u >= 0) & (v >= 0) & (u < w) & (v < h)
            full = np.zeros(x.size, np.uint8)
            full[ok] = hid[v[ok], u[ok]] * 255
            full = cv2.resize(full.reshape(x.shape), (fw, fh), interpolation=cv2.INTER_NEAREST)
            full[cv2.imread(str(masks / (Path(im.name).stem + '.png')), cv2.IMREAD_GRAYSCALE) > 127] = 0
            cv2.imwrite(str(unknown_dir(masks) / (Path(im.name).stem + '.png')), full)
    names = [str(n)[:-4] for n in z['names']]
    log(f'[posefit] the limb followed through {len(use)} photos by its outlines: moved {np.median(r["moved_mm"]):.1f} mm in '
        f'the middle, {r["moved_mm"].max():.1f} at most, turned {np.median(r["turned_deg"]):.1f} deg, '
        f'{r["turned_deg"].max():.1f} at most; overlap with one shape {np.median(r["before"]):.3f} -> '
        f'{np.median(r["after"]):.3f} (worst {r["after"].min():.3f}), outlines {float(r["off_mm"]):.2f} mm off, size '
        f'x{float(r["size"]):.4f}; {time.time() - t0:.1f} s (photos and rough model {t1 - t0:.1f}, GPU {t2 - t1:.1f})')
    hid = [f'{n} from {e:.0f} mm' for n, e in zip(names, ends) if np.isfinite(e)]
    if hid:
        log(f'[posefit] the arm, seen to {float(r["end"]):.0f} mm above the wrist, is hidden in {len(hid)} photos '
            f'({", ".join(hid)}): unknown there')
    return True


LEAVE_MM = float(os.environ.get('LIMBSCAN_LAY_LEAVE_MM', '1'))


def lay_on(job, hull, log=print):
    """The outline model's forearm laid onto the one surface that fits all outlines (irpose.py's), faded in above the
    wrist and out before the arm's end; the hand stays as carved. Carving leaves the corners that only one or two photos
    see edge-on (they may disagree, hull.MISS_MIN): on a real arm in 20 photos 3-8 mm too far out, and the shape step
    took only half of that off (22 Dec: girth 150 mm above the wrist 289 mm, 274 in the photos). Inwards only: where the
    outline model lies inside that surface it was let down onto the stereo, which knows better (23 Dec, seven real arms: the
    stereo 1.5 mm below the outline model there and 4-6 mm below the surface; pulled out to it, a forearm got a false
    ridge, another one a crease)."""
    import trimesh
    from scipy.spatial import cKDTree
    a, r = np.load(job.root / 'posefit' / 'in.npz'), np.load(job.root / 'posefit' / 'out.npz')
    fit = trimesh.Trimesh(r['V'], r['F'], process=False)
    V = np.array(hull.vertices)
    s, end = (V - a['wrist']) @ a['axis'], float(r['end'])
    w = np.clip((s - 10) / 25, 0, 1) * np.clip((end - 10 - s) / 30, 0, 1)
    on = np.nonzero(w > 0)[0]
    d, k = cKDTree(fit.vertices).query(V[on], workers=-1)
    n = np.asarray(fit.vertex_normals)[k]
    off = ((V[on] - fit.vertices[k]) * n).sum(1)  # how far outside the fitted surface (its tangent plane there)
    w = w[on] * np.clip((15 - d) / 5, 0, 1)       # (what is far from it is not the same skin)
    # (only what lies more than LEAVE_MM off it: the fitted surface is a little smooth, and on still printed hands, where
    # the two agree, taking it as it is made the forearm 1 mm thinner)
    V[on] -= (w * np.maximum(off - LEAVE_MM, 0))[:, None] * n
    log(f'[posefit] the forearm laid onto the fitted surface: {np.median(off[w > .5]):.1f} mm in the middle, '
        f'{np.percentile(np.abs(off[w > .5]), 95):.1f} at most (95 %)')
    return trimesh.Trimesh(V, hull.faces, process=False)
