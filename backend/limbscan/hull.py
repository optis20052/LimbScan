"""The limb's shape from its outlines (visual hull): deterministic and independent of surface texture.

Every photo has an exact camera (SfM, metric) and a clean limb mask. A point in space belongs to the limb only if
it falls inside the limb's outline in every photo that sees it. Intersecting all the outlines gives a closed solid
that is exact wherever the surface is convex as seen from the camera path (forearm, wrist, the back of the hand)
and only too big in hollows no outline can see into (the cupped palm, the gaps between closed fingers). Stereo
points from the photos' texture then pull the surface into those hollows (see refine()).

Texture-based stereo alone fails on smooth, even surfaces (plain skin, the printed test model): lumps and holes.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np


_MASKS = {}  # the decoded cut-outs of one mask folder: a hull pass reads each 4 times, a scan 8 (0.36 s a pass)


def _mask_key(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return str(path), st.st_ino, st.st_mtime_ns, st.st_size


def _mask(path, decoded=None):
    """(the cut-out at path as 0/1 uint8, or None) - decoded once while the file stays the same. decoded: the file's
    pixels as cv2.imread gives them, when the caller has read it already."""
    key = _mask_key(path)
    if key is None:
        return None
    m = _MASKS.get(key)
    if m is None:
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if decoded is None else decoded
        if m is None:
            return None
        m = (m > 127).astype(np.uint8)
        d = os.path.dirname(str(path))
        for k in [k for k in _MASKS if os.path.dirname(k[0]) != d or k[0] == str(path)]:
            del _MASKS[k]  # (another scan's, or this file's older version)
        _MASKS[key] = m
    return m.copy()


def _files_key(d):
    """The files of folder d as (name, inode, mtime, size): changes whenever one of them is written."""
    out = []
    for e in sorted(os.scandir(d), key=lambda e: e.name):
        if e.is_file():
            st = e.stat()
            out.append((e.name, st.st_ino, st.st_mtime_ns, st.st_size))
    return tuple(out)


_REC = {}  # the model last read: a hull pass read the same one 9-10 times (22 Dec: ~6 ms each)


def _rec(model_dir):
    """pycolmap.Reconstruction(model_dir), read again only when its files change. Callers only read it."""
    import pycolmap
    key = (str(model_dir), _files_key(model_dir))
    got = _REC.get('rec')
    if got is None or got[0] != key:
        got = (key, pycolmap.Reconstruction(str(model_dir)))
        _REC['rec'] = got
    return got[1]


_VIEWS = {}  # the views last built (see _views)


def _views(model_dir, mask_dir, grow_px, unknown=False):
    """(rotation, translation, camera, cut-out as bool) of every photo of the model with a cut-out. unknown: the parts
    of a photo that do not say what is there (posefit.py: a sleeve in front of the elbow) count as limb, so that they
    cut nothing off. The same list is built again only when the model, a cut-out or grow_px changes (a hull pass asks 4 times: 22 Dec, ~35 ms each); the
    arrays in it are shared, and no caller changes them."""
    rec = _rec(model_dir)
    paths = [Path(mask_dir) / (Path(im.name).stem + '.png') for im in rec.images.values()]
    stats = []
    for p in paths:
        try:
            st = os.stat(p)
            stats.append((st.st_ino, st.st_mtime_ns, st.st_size))
        except OSError:
            stats.append(None)
    from .posefit import unknown_dir
    ud = unknown_dir(mask_dir) if unknown else None
    ud = ud if ud is not None and ud.exists() else None
    key = (_REC['rec'][0], str(mask_dir), tuple(stats), grow_px, _files_key(ud) if ud is not None else None)
    got = _VIEWS.get('views')
    if got is not None and got[0] == key:
        return list(got[1])
    # the cut-outs not decoded yet read side by side (cv2 lets go of the interpreter: 29 PNGs ~75 ms -> ~15 ms)
    new = [p for p, s in zip(paths, stats) if s is not None and _MASKS.get(_mask_key(p)) is None]
    pre = dict(zip(new, _per_view(lambda p: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), new)))
    views = []
    for im, p in zip(rec.images.values(), paths):
        m = _mask(p, pre.get(p))
        if m is None:
            continue
        if grow_px:  # a mask edge a pixel or two inside the real outline must not shave the limb
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1)))
        if ud is not None and (ud / p.name).exists():
            m = m | (cv2.imread(str(ud / p.name), cv2.IMREAD_GRAYSCALE) > 127)
        T = im.cam_from_world()
        cam = rec.cameras[im.camera_id]
        views.append((T.rotation.matrix().astype(np.float32), np.asarray(T.translation, np.float32), cam, m.astype(bool)))
    _VIEWS['views'] = (key, views)
    return list(views)


def _project(cam, Xc):
    """Pixel coordinates of camera-frame points (N, 3) for PINHOLE / OPENCV cameras (lens distortion included)."""
    z = Xc[:, 2]
    x, y = Xc[:, 0] / z, Xc[:, 1] / z
    p = np.asarray(cam.params, np.float64)
    if cam.model_name == 'OPENCV':
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2
        x, y = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    elif cam.model_name == 'PINHOLE':
        fx, fy, cx, cy = p
    else:
        raise ValueError(f'camera model {cam.model_name}')
    return fx * x + cx, fy * y + cy


def mask_agreement(views, points):
    """Per view: the share of the (stereo) limb points seen in the photo that fall inside its mask. A mask that
    missed part of the limb (a wrist cut off, a finger lost) scores low."""
    def one(view):
        R, t, cam, m = view
        # a few pixels of slack: stereo points on the limb's rim land right on the outline
        tol = max(3, int(0.008 * m.shape[1]))
        m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))) > 0
        Xc = points @ R.T + t
        front = Xc[:, 2] > 1.0
        u, v = _project(cam, np.where(front[:, None], Xc, 1.0))
        ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        ins = front & (ui >= 0) & (vi >= 0) & (ui < m.shape[1]) & (vi < m.shape[0])
        return m[vi[ins], ui[ins]].mean() if ins.sum() > 100 else 0.0
    return np.array(_per_view(one, views))


def _per_view(fn, views):
    """[fn(view) for view in views], the photos side by side (each one's work is its own; numpy and OpenCV let go of
    the interpreter for it): the same list."""
    if len(views) < 2:
        return [fn(v) for v in views]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(8, len(views))) as ex:
        return list(ex.map(fn, views))


MISS_SHARE = float(os.environ.get('LIMBSCAN_HULL_MISS_SHARE', '0.1'))
MISS_MIN = int(os.environ.get('LIMBSCAN_HULL_MISS_MIN', '2'))
CARVE_PROCS = int(os.environ.get('LIMBSCAN_CARVE_PROCS', str(min(24, os.cpu_count() or 1))))
# carving rule around the fingertips: a hand drifts 3-6 mm during a scan, and with HAND_SHARE three slightly offset photos
# bit a step out of a ring finger (7 Nov) and shaved the tips; no gap needs opening there
TIP_SHARE = float(os.environ.get('LIMBSCAN_HULL_TIP_SHARE', '0'))
TIP_R = float(os.environ.get('LIMBSCAN_HULL_TIP_R', '13'))
# cut-outs widened by this many pixels before the real carve. The server ran with 2 (and LIMBSCAN_SHAPE_GROW_PX=1) from
# 8 Nov; on the mold against its design (12 Nov) 0 is better: surface median 0.92 -> 0.73 mm, material in the finger
# gaps 5.2 -> 3.3 ml, the webbed surface between the fingers gone. Girths come out 0.6-1.4 % smaller with 0.
GROW_PX = int(os.environ.get('LIMBSCAN_HULL_GROW_PX', '0'))
CREST_DEG = float(os.environ.get('LIMBSCAN_HULL_CREST_DEG', '12'))  # round off crests sharper than this (degrees; 1 Nov: thumb-web fold gone, 5 mold scans 95-98 %)
FINE_MM = float(os.environ.get('LIMBSCAN_HULL_FINE_MM', '0.5'))  # >0: the hand carved on a grid this fine
SEPARATE = os.environ.get('LIMBSCAN_HULL_SEPARATE', '0') == '1'  # fingers separated where the photos show it
WEB_MM = float(os.environ.get('LIMBSCAN_HULL_WEB_MM', '12'))  # from this far beyond the knuckle joint
FINE_FROM = float(os.environ.get('LIMBSCAN_HULL_FINE_FROM', '55'))  # mm beyond the wrist (not the palm)
FINE_FACES = int(os.environ.get('LIMBSCAN_HULL_FINE_FACES', '180000'))
# the fine surface decimated to FINE_FACES (1), or at once the one sampled at twice the fine cell (0): the decimated one
# had holes and fell back to the sampled one in 64 of 69 scans on the server (17 Dec), after ~14 s of work
DECIMATE = os.environ.get('LIMBSCAN_HULL_DECIMATE', '1') == '1'
FINE_SMOOTH = float(os.environ.get('LIMBSCAN_HULL_FINE_SMOOTH', '1.2'))  # (fine voxels)
SLIT_PX = int(os.environ.get('LIMBSCAN_HULL_SLIT_PX', '15'))  # >0: slits narrower than this inside a cut-out carve with one photo
GAP_MM = float(os.environ.get('LIMBSCAN_HULL_GAP_MM', '10'))  # >0: gaps up to this wide between parts of the hand carve with two photos
GAP_CORE = 0.7  # (mm: from here off a finger's edge; right at it two photos' word shaves a finger that moved a little)
ESCAPE = float(os.environ.get('LIMBSCAN_HULL_ESCAPE', '0.15'))  # >0: fill funnel pits open in less than this share of directions
PIT_MM = float(os.environ.get('LIMBSCAN_HULL_PIT_MM', '0'))  # >0: fill pockets up to this size beyond the wrist
CLOSE_MM = float(os.environ.get('LIMBSCAN_HULL_CLOSE_MM', '2.5'))
OPEN_MM = float(os.environ.get('LIMBSCAN_HULL_OPEN_MM', '3'))  # remove bridges thinner than ~2x this beyond the wrist (31 Oct: renders of 4 mold scans cleaner, scores equal)
# carving rule beyond the wrist: the share of the photos seeing a point that may say "not hand" before it is removed.
# 0.02 (31 Oct, tuned on the rigid printed hand: 93.6 -> 94.1 %) removes a point on two photos' word; a living finger
# moves a millimetre or two during the walk and was shaved by it (12 Nov, 411e: the index finger 3-4 mm thinner in
# girth than in two other scans of the same hand; at 0.12 it matches them). On the mold against its design 0.12 costs
# little: surface median 0.73 -> 0.76 mm, material in the finger gaps 3.3 -> 4.0 ml.
HAND_SHARE = float(os.environ.get('LIMBSCAN_HULL_HAND_SHARE', '0.12'))
# leave out the photos whose fingers moved during the walk (handarm.fingers_moved)
FINGERS_MOVED = os.environ.get('LIMBSCAN_HULL_FINGERS_MOVED', '1') == '1'
SMOOTH = float(os.environ.get('LIMBSCAN_HULL_SMOOTH', '1.5'))
VOXEL = float(os.environ.get('LIMBSCAN_HULL_VOXEL', '1.0'))
# stereo in the hull's unpinned regions tore the palm on plain surfaces; the GPU shape step carves those hollows
BLEND = os.environ.get('LIMBSCAN_HULL_BLEND', '0') == '1'
CHECK = os.environ.get('LIMBSCAN_MASK_CHECK', '1') == '1'  # drop cut-outs that disagree with the others


def _near_tips(X, tips):
    """Which points X lie within TIP_R of a last finger joint. tips = (start, end) points (n, 3) of those joints."""
    near = np.zeros(len(X), bool)
    for a, b in zip(*tips):
        d = b - a
        t = np.clip((X - a) @ d / (d @ d), 0, 1)
        near |= np.linalg.norm(X - a - t[:, None] * d, axis=1) < TIP_R
    return near


_CARVE = None  # what carve()'s workers read (set before they are forked)
_BLOCK = 8192  # points worked on at a time in _carve_slab


def _one_thread():
    """In a carve() worker: the maths library on one thread (24 workers each with its own 28 threads fought over the
    cores: the 1 mm grid took 19 s instead of a few)."""
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(1)
    except Exception:  # noqa: BLE001
        pass


def _within(target, dist_mm, vx):
    """Cells within dist_mm of a True cell of `target`: distance_transform_edt(~target) * vx <= dist_mm, the same
    comparison on the same exact distances (Rust when it is there: 0.03 s instead of 1 s for a 1 mm grid)."""
    from . import fast
    d2 = fast.edt_sq(target, CARVE_PROCS) if target.any() else None
    if d2 is None:
        from scipy import ndimage
        return ndimage.distance_transform_edt(~target) * vx <= dist_mm
    # sqrt(d2) * vx is monotone in d2: the largest d2 that passes, found with the same float64 sums
    k = int((dist_mm / vx) ** 2) + 2
    while k >= 0 and not np.sqrt(np.float64(k)) * vx <= dist_mm:
        k -= 1
    return d2 <= k


def _cells(occ):
    """np.argwhere(occ > 0.5): the same rows, on all cores when the library is there (22 Dec: ~40 ms -> ~5 ms for a
    forearm's 1 mm grid, several times a hull)."""
    from . import fast
    idx = fast.argwhere(occ, 0.5, CARVE_PROCS) if occ.dtype == np.float32 else None
    return idx if idx is not None else np.argwhere(occ > 0.5)


def _box_around(mask, margin):
    """The box (a tuple of slices) around the True cells of a bool grid, widened by `margin` cells within the grid;
    None when there are none."""
    from . import fast
    b = fast.bbox(mask, CARVE_PROCS)
    if b is None:  # (without the library)
        hit = [np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != k))) for k in range(3)]
        if not len(hit[0]):
            return None
        b = tuple(slice(int(h[0]), int(h[-1]) + 1) for h in hit)
    elif b is False:
        return None
    return tuple(slice(max(0, s_.start - margin), min(n, s_.stop + margin)) for s_, n in zip(b, mask.shape))


def _open_ball(solid, r):
    """ndimage.binary_opening(solid, structure=a ball of radius r cells), the same cells: the erosion keeps the cells
    farther than r from every empty cell and from outside the array, the dilation then everything within r of them."""
    from . import fast
    out = fast.edt_sq(np.pad(~solid, 1, constant_values=True), CARVE_PROCS)
    if out is not None:
        eroded = out[1:-1, 1:-1, 1:-1] > r * r
        if not eroded.any():
            return np.zeros(solid.shape, bool)
        out = fast.edt_sq(eroded, CARVE_PROCS)
        if out is not None:
            return out <= r * r
    from scipy import ndimage
    zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return ndimage.binary_opening(solid, structure=(xx ** 2 + yy ** 2 + zz ** 2) <= r * r)


def _along(shape, origin, vx, hand):
    """(P - wrist) @ direction (float32) for the centre P of every cell of a grid: the same sums as on the (n, 3)
    array of all the cells, (d0 u0 + d1 u1) + d2 u2, without that array (290 MB for the 1 mm grid)."""
    o = np.asarray(origin, np.float32)
    ax = [(np.arange(n, dtype=np.float32) * np.float32(vx) + o[k] - hand[0][k]) * hand[1][k] for k, n in enumerate(shape)]
    return (ax[0][:, None, None] + ax[1][None, :, None]) + ax[2][None, None, :]


def _carve_slab(i):
    """One x-slab of carve()'s grid: which of its points are inside the limb (see carve)."""
    xs, gyr, gzr, views, slits, miss_share, hand, min_views, shape = _CARVE
    X = np.stack([np.full(gyr.size, xs[i], np.float32), gyr, gzr], 1)
    seen = np.zeros(len(X), np.int16)
    miss = np.zeros(len(X), np.int16)
    slit_hit = np.zeros(len(X), bool)
    gap = np.zeros(len(X), np.int16)
    for vi_, (R, t, cam, m) in enumerate(views):
        Xc_all = X @ R.T + t
        # the rest a few thousand points at a time: the same sums for every point, but the working arrays stay in the
        # processor's cache (a whole slab's were 13 MB a photo: 24 workers were no faster than 6, 12 Nov)
        for c0 in range(0, len(X), _BLOCK):
            c = slice(c0, c0 + _BLOCK)
            Xc = Xc_all[c]
            front = Xc[:, 2] > 1.0
            u, v = _project(cam, np.where(front[:, None], Xc, 1.0))
            ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
            inside = front & (ui >= 0) & (vi >= 0) & (ui < m.shape[1]) & (vi < m.shape[0])
            seen[c] += inside
            hit = np.zeros(len(Xc), bool)
            hit[inside] = m[vi[inside], ui[inside]]
            miss[c] += inside & ~hit
            if slits is not None:
                sh = np.zeros(len(Xc), np.uint8)
                sh[inside] = slits[vi_][vi[inside], ui[inside]]
                slit_hit[c] |= (sh & 1) > 0
                gap[c] += sh >> 1
    share = miss_share
    if hand is not None:
        share = np.where((X - hand[0]) @ hand[1] > 10.0, hand[2], miss_share)
        if len(hand) > 3:
            share = np.where(_near_tips(X, hand[3]), TIP_SHARE, share)
    keep_v = (seen >= min_views) & (miss <= np.maximum(MISS_MIN, share * seen))
    if slits is not None and hand is not None:
        # a narrow slit of background inside the hand's outline (the gap between two fingers, seen straight
        # through by one or two photos only): direct evidence, one photo is enough, two for a wider gap - beyond the wrist only
        keep_v &= ~((slit_hit | (gap > 1)) & ((X - hand[0]) @ hand[1] > 10.0))
    return keep_v.reshape(shape)


def _open(m):
    """Where the photo shows the background all the way out to its edge. A hole in the cut-out closed all round may be a fault of
    the cut-out: the dark rim beside a thumb held in front of a finger cut 5 mm deep into that finger (22 Dec)."""
    out = ~m
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if len(ys):
        box = slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)
        lab = cv2.connectedComponents(out[box].astype(np.uint8), connectivity=8)[1]
        rim = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        out[box] &= np.isin(lab, np.unique(rim[rim > 0]))
    return out


def _gaps(stereo, hand):
    """_gap for a scan's photos, each worked out once (the hand is carved twice)."""
    import open3d as o3d
    ray, got = o3d.t.geometry.RaycastingScene(), {}
    ray.add_triangles(o3d.core.Tensor(np.asarray(stereo.vertices, np.float32)), o3d.core.Tensor(np.asarray(stereo.faces, np.uint32)))

    def gap(view):
        k = id(view[3])  # (the cut-outs are kept as long as this is: _views)
        if k not in got:
            got[k] = view[3], *_gap(view, hand, ray)
        return got[k][1:]
    return gap


def _gap(view, hand, ray=None):
    """The background between two parts of the hand up to GAP_MM apart in this photo: where a disc that wide does not fit in
    without touching the cut-out. Two bools a pixel: from GAP_CORE mm off its edge on; and, twice as far off, where the line
    of sight meets nothing of the stereo surface either (ray: its scene)."""
    R, t, cam, m = view
    z = float(R[2] @ (hand[0] + 80.0 * hand[1]) + t[2])  # (about the knuckles)
    out, sure = np.zeros(m.shape, bool), np.zeros(m.shape, bool)
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if z < 50 or not len(ys):
        return out, sure
    px = float(cam.params[0]) / z  # (pixels to a mm)
    r = GAP_MM / 2 * px
    p = int(r) + 2
    box = slice(max(0, ys[0] - p), ys[-1] + p + 1), slice(max(0, xs[0] - p), xs[-1] + p + 1)
    c = cv2.copyMakeBorder((~m[box]).astype(np.uint8), p, p, p, p, cv2.BORDER_CONSTANT, value=1)
    d = cv2.distanceTransform(c, cv2.DIST_L2, 5)
    closed = cv2.distanceTransform((d <= r).astype(np.uint8), cv2.DIST_L2, 5) > r
    out[box] = (closed & (d > GAP_CORE * px))[p:-p, p:-p]
    if ray is not None:
        far = np.zeros(m.shape, bool)
        far[box] = (closed & (d > 2 * GAP_CORE * px))[p:-p, p:-p]
        v, u = np.nonzero(far)
        if len(v):
            import open3d as o3d
            q = np.asarray(cam.params, float)
            K = np.array([[q[0], 0, q[2]], [0, q[1], q[3]], [0, 0, 1]])
            e = cv2.undistortPoints(np.stack([u + 0.5, v + 0.5], 1)[:, None], K, q[4:8] if cam.model_name == 'OPENCV' else None)[:, 0]
            D = np.c_[e, np.ones(len(e))] @ R
            o = np.broadcast_to(-(R.T @ t), D.shape)
            sure[v, u] = ~np.isfinite(ray.cast_rays(o3d.core.Tensor(np.c_[o, D].astype(np.float32)))['t_hit'].numpy())
    return out, sure


def carve(model_dir, mask_dir, lo, hi, voxel=1.0, min_views=6, miss_share=None, grow_px=2, points=None,
          min_agreement=0.9, log=print, keep=None, hand=None, unknown=True, gaps=None):
    """Occupancy grid over the box lo..hi (mm): 1 where a point is inside the limb outline in (nearly) every photo
    seeing it, seen by >= `min_views` photos. Up to `miss_share` of those photos (at least 2) may disagree, and masks
    that disagree with the stereo `points` (< `min_agreement` of them inside) are left out: a wrong mask must not
    cut a piece off the limb. hand = (wrist, unit direction to the fingertips, share): beyond the wrist the rule is
    `share` instead (see HAND_SHARE). unknown=False: the cut-outs as they are (_views). gaps: _gaps' answer; with it gaps
    between fingers open that only one or two photos see through. Returns (occupancy float32 (nx, ny, nz), origin, voxel, the
    views used)."""
    miss_share = MISS_SHARE if miss_share is None else miss_share
    views = _views(model_dir, mask_dir, grow_px, unknown)
    if keep is not None:
        views = [v for v, k in zip(views, keep) if k]
    slits = None
    agreement = None
    if points is not None and len(points):
        P = np.asarray(points, np.float32)
        P = P[np.random.default_rng(0).choice(len(P), min(len(P), 30000), replace=False)]
        agree = mask_agreement(views, P)
        bad = agree < min_agreement
        if bad.sum() < len(views) - 8:
            views = [v for v, b in zip(views, bad) if not b]
        agreement = float(np.median(agree))
        log(f'[hull] {bad.sum()} of {len(agree)} masks disagree with the stereo surface (left out); '
            f'median agreement {np.median(agree) * 100:.1f}%')
    if hand is not None and SLIT_PX > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SLIT_PX, SLIT_PX))

        def slit(view):
            m = view[3]
            mm = m.astype(np.uint8)
            s_ = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, k).astype(bool) & ~m
            return cv2.erode(s_.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & _open(m)  # its core only
        slits = _per_view(slit, views)
    if hand is not None and gaps is not None:
        # a wider gap between two fingers, seen through by one or two photos only (22 Dec: below, where it is narrow, one
        # photo's word opened it, above it three were asked for: a bridge over a hole stayed between two knuckles).
        # Bit 0: this photo's word is enough; bit 1: two photos' is
        got = _per_view(gaps, views)
        slits = [(g[1] if s is None else s | g[1]) + 2 * g[0].astype(np.uint8) for s, g in zip(slits or [None] * len(got), got)]
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    n = np.maximum(np.ceil((hi - lo) / voxel).astype(int) + 1, 2)
    xs = (lo[0] + voxel * np.arange(n[0])).astype(np.float32)
    ys = (lo[1] + voxel * np.arange(n[1])).astype(np.float32)
    zs = (lo[2] + voxel * np.arange(n[2])).astype(np.float32)
    # the same sums in Rust (fast.py), the numpy slabs below without it
    from . import fast
    occ = fast.carve(xs, ys, zs, views, slits, miss_share, min_views, MISS_MIN, hand, CARVE_PROCS)
    if occ is None:
        occ = _carve_numpy(xs, ys, zs, views, slits, miss_share, hand, min_views)
    log(f'[hull] {len(views)} outlines carved a {n[0]}x{n[1]}x{n[2]} grid at {voxel:g} mm: '
        f'{occ.sum() * voxel ** 3 / 1000:.0f} ml inside')
    return occ, lo, voxel, views, agreement


def _carve_numpy(xs, ys, zs, views, slits, miss_share, hand, min_views):
    """carve()'s grid with numpy, slab by slab (_carve_slab)."""
    occ = np.zeros((len(xs), len(ys), len(zs)), np.float32)
    gy, gz = np.meshgrid(ys, zs, indexing='ij')
    # the slabs do not depend on each other: on all cores, in forked processes that share the photos' masks (12 Nov:
    # one core took 59 s for the 1 mm grid and 27 s for the hand's 0.5 mm one, a quarter of the whole job; threads
    # gave only 2x, the work holds the interpreter's lock). The result is the same array, bit for bit.
    global _CARVE
    _CARVE = (xs, gy.ravel(), gz.ravel(), views, slits, miss_share, hand, min_views, (len(ys), len(zs)))
    if CARVE_PROCS > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(CARVE_PROCS, len(xs)), initializer=_one_thread) as pool:
            for i, k in enumerate(pool.imap(_carve_slab, range(len(xs)), chunksize=4)):
                occ[i] = k
    else:
        for i in range(len(xs)):
            occ[i] = _carve_slab(i)
    _CARVE = None
    return occ


def watertight(mesh):
    """The largest piece, with the faces at edges shared by 3+ faces (where two parts of the limb nearly touch,
    marching cubes joins them along an edge) cut out and the gaps closed: a closed surface the GPU step keeps closed.
    8 Nov, e299: 2 such edges and 3 crumbs made the hull 'not watertight', the shape step's result was rejected and the
    raw outline (ridges across the palm) was delivered."""
    import trimesh
    from . import fast
    if mesh is None or mesh.is_watertight:
        return mesh
    parts = fast.split(mesh)  # (mesh.split(only_watertight=False): the same pieces, 22 Dec: 0.6 s -> ~0.05 s)
    if len(parts) > 1:
        mesh = max(parts, key=lambda p: len(p.faces))
    for _ in range(3):
        c = fast.edge_counts(mesh)
        if c is not None:
            bad = c > 2
        else:
            e = mesh.edges_sorted
            u, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
            bad = c[inv] > 2
        if not bad.any():
            break
        faces = np.unique(mesh.edges_face[bad])
        mesh.update_faces(~np.isin(np.arange(len(mesh.faces)), faces))
        mesh.remove_unreferenced_vertices()
        trimesh.repair.fill_holes(mesh)
        parts = fast.split(mesh)
        if len(parts) > 1:
            mesh = max(parts, key=lambda p: len(p.faces))
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    if fast.volume(mesh) < 0:  # (trimesh's volume to the bit, its first integral only)
        mesh.invert()
    return mesh


def surface(occ, origin, voxel, smooth=None, front=None):
    """Closed triangle mesh of the largest solid in the occupancy grid (marching cubes on a lightly smoothed grid:
    sub-voxel surface instead of voxel steps), let down onto the stereo surface where front (front_of) says so."""
    import trimesh
    from scipy import ndimage
    from skimage import measure
    smooth = SMOOTH if smooth is None else smooth
    lab, k = ndimage.label(occ > 0.5)
    if k == 0:
        return None
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    solid = ndimage.binary_fill_holes(lab == big).astype(np.float32)
    f = ndimage.gaussian_filter(np.pad(solid, 2), smooth) if smooth else np.pad(solid, 2)
    if front is not None:
        f = let_down(f, front, 2 * voxel, voxel, 2 * voxel)
    v, faces, _, _ = measure.marching_cubes(f, 0.5)
    v = (v - 2) * voxel + np.asarray(origin)
    mesh = trimesh.Trimesh(v, faces[:, ::-1], process=True)
    from . import fast
    if front is not None:  # (without the pieces the let-down cut off)
        mesh = max(fast.split(mesh), key=lambda p: len(p.faces))
    if fast.volume(mesh) < 0:  # (trimesh's volume to the bit, its first integral only)
        mesh.invert()
    if CREST_DEG > 0:
        mesh = round_crests(mesh, CREST_DEG)
    return mesh


_FUNNEL = None  # what fill_funnels()'s workers read (set before they are forked)


def _funnel_blocked(d):
    """For every candidate cell of fill_funnels: whether a straight line along d meets the hand within reach."""
    idx, solid, nsteps, shape = _FUNNEL
    blocked = np.zeros(len(idx), bool)
    for st in range(1, nsteps + 1):
        q = np.round(idx + d * st).astype(np.int64)
        ins = ((q >= 0) & (q < shape)).all(1)
        hit = np.zeros(len(idx), bool)
        hit[ins] = solid[q[ins, 0], q[ins, 1], q[ins, 2]]
        blocked |= hit
    return blocked


def fill_funnels(occ, origin, vx, hand, share, reach=14.0, near=5.0, log=print):
    """Funnel pits at the ends of finger gaps filled (1 Nov, user: a pit between index and middle finger, already in
    the outline model, open toward the gap so neither opening nor small-pocket filling reaches it). For every empty
    voxel near the surface beyond the wrist: the share of 26 directions in which a straight line leaves the hand within
    `reach` mm without touching it. A gap between fingers is open along itself and to the front and back; a funnel pit
    only through its small mouth: voxels open in less than `share` of the directions are filled, repeatedly, from the
    bottom of the pit up."""
    solid = occ > 0.5
    dirs = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)],
                    float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    nsteps = int(reach / vx)
    shape = np.array(solid.shape)
    total = 0
    # only cells beyond the wrist can be filled: the distance to the solid is worked out on the box that holds them
    # (widened by `near`, so every distance up to `near` inside it is the same as on the whole grid) instead of on
    # the whole forearm every round (1.7 s a round, 12 Nov)
    cx = [np.arange(n, dtype=np.float32) * vx + np.float32(origin[k]) for k, n in enumerate(solid.shape)]
    corner = [(cx[k] - hand[0][k]) * hand[1][k] for k in range(3)]
    reach_ = corner[0][:, None, None] + corner[1][None, :, None] + corner[2][None, None, :] > 5.0  # (generous: 10 is the rule)
    if not reach_.any():
        log('[hull] 0 mm3 of funnel pits filled beyond the wrist')
        return solid.astype(np.float32)
    pad = int(np.ceil(near / vx)) + 2
    box = []
    for k in range(3):
        on = np.flatnonzero(reach_.any(tuple(j for j in range(3) if j != k)))
        box.append(slice(max(on[0] - pad, 0), min(on[-1] + pad + 1, solid.shape[k])))
    box = tuple(box)
    off = np.array([b.start for b in box])
    del reach_
    from . import fast
    # (only whether a cell is open in fewer than share x 26 directions counts: the counting stops at the first number
    # that is not, which answers the same)
    cap = 0
    while cap < share * len(dirs):
        cap += 1
    for _ in range(4):
        cand = (~solid[box]) & _within(solid[box], near, vx)
        idx = fast.argwhere(cand, None, CARVE_PROCS)
        idx = (idx if idx is not None else np.argwhere(cand)) + off
        if not len(idx):
            break
        P = idx.astype(np.float32) * vx + np.asarray(origin, np.float32)
        keep = (P - hand[0]) @ hand[1] > 10.0
        idx = idx[keep]
        if not len(idx):
            break
        free = fast.funnel_free(idx, solid, dirs, nsteps, CARVE_PROCS, cap=cap)  # (the same rays in Rust)
        if free is None:
            free = np.zeros(len(idx), np.int16)
            global _FUNNEL
            _FUNNEL = (idx, solid, nsteps, shape)
            if CARVE_PROCS > 1 and len(idx) > 20000:  # each direction in its own process (13 s on one core, 12 Nov)
                import multiprocessing as mp
                with mp.get_context('fork').Pool(min(CARVE_PROCS, len(dirs)), initializer=_one_thread) as pool:
                    for blocked in pool.imap(_funnel_blocked, dirs):
                        free += ~blocked
            else:
                for d in dirs:
                    free += ~_funnel_blocked(d)
            _FUNNEL = None
        fill = idx[free < share * len(dirs)]
        if not len(fill):
            break
        solid[fill[:, 0], fill[:, 1], fill[:, 2]] = True
        total += len(fill)
    log(f'[hull] {total * vx ** 3:.0f} mm3 of funnel pits filled beyond the wrist')
    return solid.astype(np.float32)


_FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def separate_fingers(occ, origin, voxel, zone, model_dir, web_mm=None, margin=0.6, log=print):
    """Neighbouring fingers made separate where the photos show they are. The outlines only carve along the few
    lines of sight that pass straight through the gap between two fingers, so a thin wall stays between their round
    sides (1 Nov, user: from an angle the index-middle gap looked closed though a photo shows it open down to the
    knuckles). Each finger's axis comes from its joints found in the photos (triangulated, the model's frame), re-centred
    on the model; its radius is measured on the model where that finger is already free (between its middle and end
    joints). Material between two neighbouring fingers farther than its radius from both axes is removed, from
    `web_mm` beyond the knuckle onward. Only measured quantities: a finger the photos do not show (a patient without
    it) has no joints and nothing is done for it."""
    from scipy.spatial import cKDTree
    from .handarm import landmarks_in_model
    web_mm = WEB_MM if web_mm is None else web_mm
    lmf = Path(model_dir).parent.parent / 'hand_landmarks.json'
    if not lmf.exists():
        return occ
    L = landmarks_in_model(model_dir, json.loads(lmf.read_text()))
    idx = np.argwhere(occ & zone)
    if len(idx) < 1000:
        return occ
    P = idx.astype(np.float64) * voxel + origin
    tree = cKDTree(P)
    axes = {}
    for fi, f in enumerate(_FINGERS):
        if not all(k in L for k in f):
            continue
        J = [np.asarray(L[k], float) for k in f]
        pts, arc = [], []
        a0 = 0.0
        for a, b in zip(J[:-1], J[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 0.5))
            for t in np.linspace(0, 1, n, endpoint=False):
                pts.append(a + t * (b - a)); arc.append(a0 + t * np.linalg.norm(b - a))
            a0 += np.linalg.norm(b - a)
        pts, arc = np.array(pts), np.array(arc)
        pip = np.linalg.norm(J[1] - J[0]); dip = pip + np.linalg.norm(J[2] - J[1])
        # re-centre on the model between the middle and end joints (the finger is free there); radius there too
        cen, rad = pts.copy(), []
        for i in np.where((arc >= pip) & (arc <= dip))[0]:
            t_ = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]); t_ /= np.linalg.norm(t_) + 1e-12
            near = tree.query_ball_point(pts[i], 12.0)
            if len(near) < 20:
                continue
            Q = P[near]
            sl_ = np.abs((Q - pts[i]) @ t_) < voxel
            if sl_.sum() < 10:
                continue
            c = Q[sl_].mean(0)
            cen[i] = c
            rq = Q[sl_] - c
            rq -= np.outer(rq @ t_, t_)
            rad.append(np.percentile(np.linalg.norm(rq, axis=1), 95))
        if len(rad) < 5:
            continue
        mid = (arc >= pip) & (arc <= dip)
        off = (cen[mid] - pts[mid]).mean(0)
        cen[~mid] = pts[~mid] + off  # the axis shifted like its re-centred middle part
        axes[fi] = (cen, arc, float(np.median(rad)))
    if len(axes) < 2:
        return occ
    D = np.full((len(P), 4), np.inf)
    A = np.zeros((len(P), 4))
    for fi, (cen, arc, r) in axes.items():
        d, j = cKDTree(cen).query(P)
        D[:, fi], A[:, fi] = d, arc[j]
    order = np.argsort(D, axis=1)
    i1, i2 = order[:, 0], order[:, 1]
    d1, d2 = D[np.arange(len(P)), i1], D[np.arange(len(P)), i2]
    rr = np.array([axes[k][2] if k in axes else 0 for k in range(4)])
    neighbours = np.abs(i1 - i2) == 1
    beyond = A[np.arange(len(P)), i1] >= web_mm
    between = d1 + d2 < rr[i1] + rr[i2] + 8.0
    cut = neighbours & beyond & between & (d1 > rr[i1] + margin) & (d2 > rr[i2] + margin) & np.isfinite(d2)
    out = occ.copy()
    ci = idx[cut]
    out[ci[:, 0], ci[:, 1], ci[:, 2]] = False
    log(f'[hull] fingers separated: radii {", ".join(f"{axes[k][2]:.1f}" for k in sorted(axes))} mm, '
        f'{cut.sum() * voxel ** 3:.0f} mm3 between them removed')
    return out


def _fill_holes(x):
    """scipy.ndimage.binary_fill_holes(x), faster: the empty cells that cannot be reached from outside the array through
    empty cells (face to face) are filled. scipy spreads "outside" inward one layer at a time (5 s on a 0.5 mm hand
    grid, twice per scan); here the empty space is labelled once and the pieces touching the array's border are the
    outside."""
    from scipy import ndimage
    lab, k = ndimage.label(~x)
    if k == 0:
        return x.copy()
    outside = np.zeros(k + 1, bool)
    for face in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]):
        outside[np.unique(face)] = True
    outside[0] = True  # (label 0 is x itself)
    return x | ~outside[lab]


def _main_solid(occ):
    """The largest connected piece of occ with its inner holes filled (bool), or None when occ is empty."""
    from . import fast
    got = fast.main_solid(occ)  # (in Rust: the same cells)
    if got is not None:
        return None if got is False else got
    from scipy import ndimage
    lab, k = ndimage.label(occ)
    if k == 0:
        return None
    big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return _fill_holes(lab == big)


def _gauss(a, sigma, threads=None):
    """scipy.ndimage.gaussian_filter(a, sigma) for a 3D float array, on several cores. scipy filters along one axis
    after the other, each line of the array on its own; here the lines are shared out between threads (the array cut
    into slabs across another axis), so every line gets the same sums and the result is the same array. One core took
    3.7 s for a 0.5 mm hand grid, six times a scan (12 Nov)."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy import ndimage
    threads = threads or CARVE_PROCS
    if threads <= 1 or a.ndim != 3 or a.size < 4e6:
        return ndimage.gaussian_filter(a, sigma)
    src = a
    with ThreadPoolExecutor(threads) as ex:
        for axis in range(3):
            dst = np.empty(a.shape, a.dtype)
            cut = 1 if axis == 0 else 0  # the slabs lie across an axis that is not being filtered
            edges = np.linspace(0, a.shape[cut], min(threads, a.shape[cut]) + 1).astype(int)

            def part(k, src=src, dst=dst, axis=axis, cut=cut, edges=edges):
                sl = [slice(None)] * 3
                sl[cut] = slice(edges[k], edges[k + 1])
                ndimage.gaussian_filter1d(src[tuple(sl)], sigma, axis=axis, output=dst[tuple(sl)])

            list(ex.map(part, range(len(edges) - 1)))
            src = dst
    return src


def _smooth3(zone, solid, smooth_out, smooth_in):
    """(zone smoothed by smooth_out, solid smoothed by smooth_out, solid smoothed by smooth_in): the three Gaussian
    filters of the mixed surface, run side by side (the same calls as one after the other: the same arrays)."""
    return [_gauss(zone, smooth_out), _gauss(solid, smooth_out), _gauss(solid, smooth_in)]


def surface_mixed(occ, origin, voxel, zone, smooth_out, smooth_in, main=None):
    """surface() with less smoothing inside `zone` (voxels): the hand keeps its narrow finger gaps, the forearm stays
    as smooth as before. main: _main_solid(occ) when the caller already has it."""
    import trimesh
    from skimage import measure
    if main is None:
        main = _main_solid(occ)
    if main is None:
        return None
    solid = np.pad(main.astype(np.float32), 2)
    z, g_out, g_in = _smooth3(np.pad(zone, 2).astype(np.float32), solid, smooth_out, smooth_in)  # z: soft seam
    f = (1 - z) * g_out + z * g_in
    v, faces, _, _ = measure.marching_cubes(f, 0.5)
    v = (v - 2) * voxel + np.asarray(origin)
    mesh = trimesh.Trimesh(v, faces[:, ::-1], process=True)
    from . import fast
    if fast.volume(mesh) < 0:  # (trimesh's volume to the bit, its first integral only)
        mesh.invert()
    if CREST_DEG > 0:
        mesh = round_crests(mesh, CREST_DEG)
    return mesh


def round_crests(mesh, deg, rings=3, iters=30):
    """Sharp convex crests rounded off. Where outlines from different directions meet in a hollow (the thumb web, the
    base of a finger gap) the carved solid has a ridge along their intersection - a limb has none (1 Nov: a flap the
    user saw in the thumb web of a printed hand, already in the outline model). Vertices along edges bending more than
    `deg` degrees convexly, and a few rings around them, are smoothed (Laplacian, only those vertices); rounding only
    removes material, and the outline model bounds the limb from outside, so it moves toward the real surface."""
    import scipy.sparse as sp
    import trimesh
    from . import fast
    got = fast.round_crests(mesh, deg, rings, iters)  # (in Rust: the same vertices; 22 Dec, 0.18-0.36 s -> ~0.03 s)
    if got is False:
        return mesh
    if got is not None:
        return trimesh.Trimesh(got, mesh.faces, process=False)
    ang = mesh.face_adjacency_angles
    convex = mesh.face_adjacency_convex
    edges = mesh.face_adjacency_edges[(ang > np.radians(deg)) & convex]
    if len(edges) == 0:
        return mesh
    n = len(mesh.vertices)
    sel = np.zeros(n, bool)
    sel[edges.ravel()] = True
    E = mesh.edges_unique
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    for _ in range(rings):
        sel = sel | (A @ sel.astype(float) > 0)
    deg_ = np.asarray(A.sum(1)).ravel()
    V = mesh.vertices.copy()
    # only the chosen vertices move: their rows of A alone (row by row the same sums as A @ V; 10x less work)
    As, ds = A[sel], np.maximum(deg_, 1)[sel][:, None]
    for _ in range(iters):
        V[sel] = 0.5 * V[sel] + 0.5 * ((As @ V) / ds)
    return trimesh.Trimesh(V, mesh.faces, process=False)


def refine(mesh, points, max_in=12.0, radius=2.5, min_pts=6, spread=1.5, min_depth=3.0, log=print):
    """Pull the hull into hollows the outlines cannot see (cupped palm, between the fingers): each vertex moves
    inward along its normal onto the stereo surface where the stereo points around it agree (median depth, spread
    within `spread` mm). The hull is never pushed outward (it already bounds the limb) and stereo that disagrees
    with itself (lumps, holes on smooth surfaces) is ignored, and so is anything shallower than `min_depth`: on the
    convex limb the hull is the better surface (on the printed test model it is +0.6 mm, stereo -0.9 mm), so only
    real hollows the outlines cannot see are taken from stereo. The displacement is then smoothed over the mesh."""
    import scipy.sparse as sp
    import trimesh
    from scipy.spatial import cKDTree
    P = np.asarray(points, float)
    V, N = mesh.vertices, mesh.vertex_normals
    d0 = np.zeros(len(V))
    ok = np.zeros(len(V), bool)
    if len(P):
        tree = cKDTree(P)
        near = tree.query_ball_point(V - N * (max_in / 2), np.hypot(max_in / 2, radius))
        for k, idx in enumerate(near):
            if len(idx) < min_pts:
                continue
            q = P[idx] - V[k]
            depth = -(q @ N[k])
            lateral = np.linalg.norm(q + np.outer(depth, N[k]), axis=1)
            sel = (lateral < radius) & (depth > -2.0) & (depth < max_in)
            if sel.sum() < min_pts:
                continue
            dd = depth[sel]
            # the outermost consistent layer: stereo points are on the visible surface, the hull is outside it
            med = np.median(dd)
            if np.median(np.abs(dd - med)) > spread:
                continue
            if med >= min_depth:
                d0[k], ok[k] = med, True
    # smooth: stereo-supported vertices keep their depth (weight 1), the rest stay on the hull (weak weight),
    # neighbours pull each other together (no steps at the edge of a supported patch)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V),) * 2).tocsr()
    deg = np.asarray(A.sum(1)).ravel() + 1e-9
    c = np.where(ok, 1.0, 0.2)
    d = d0.copy()
    for _ in range(40):
        d = (c * d0 + (A @ d) / deg) / (c + 1.0)
    out = trimesh.Trimesh(V - N * d[:, None], mesh.faces, process=False)
    log(f'[hull] stereo supports {ok.mean() * 100:.0f}% of the hull surface; moved inward median '
        f'{np.median(d0[ok]) if ok.any() else 0:.1f} mm, max {d.max():.1f} mm')
    return out


def silhouette_support(mesh, views, edge_px=3.0):
    """Per vertex: in how many photos it lies on the limb's outline (within `edge_px` of the mask edge). Only there
    does an outline pin the hull to the real surface; elsewhere (an arm's underside on a table, any side no photo
    saw edge-on) the hull is just the boundary of what was never seen, and can be far too big."""
    V = mesh.vertices.astype(np.float32)
    count = np.zeros(len(V), np.int16)
    for R, t, cam, m in views:
        edge = (m.astype(np.uint8) - cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8))) > 0
        dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
        Xc = V @ R.T + t
        front = Xc[:, 2] > 1.0
        u, v = _project(cam, np.where(front[:, None], Xc, 1.0))
        ui, vi = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
        ins = front & (ui >= 0) & (vi >= 0) & (ui < m.shape[1]) & (vi < m.shape[0])
        on = np.zeros(len(V), bool)
        on[ins] = dist[vi[ins], ui[ins]] <= edge_px
        count += on
    return count


def blend(mesh, support, stereo_closed, min_support=2, min_region_mm2=400.0, log=print):
    """Keep the hull where outlines pin it; elsewhere move it inward onto the (closed) stereo surface; smooth the
    displacement so the two meet without a step."""
    import scipy.sparse as sp
    import trimesh
    V, N = mesh.vertices, mesh.vertex_normals
    pinned = support >= min_support
    # only large unpinned regions (an arm's underside on a table, cm across) follow stereo; small gaps between pinned
    # outlines (between fingers, in a crease) keep the hull: stereo there is the hole-ridden part that made dents
    from scipy.sparse.csgraph import connected_components
    free_e = mesh.edges_unique[~pinned[mesh.edges_unique].any(1)]
    G = sp.coo_matrix((np.ones(len(free_e)), (free_e[:, 0], free_e[:, 1])), shape=(len(V),) * 2)
    _, lab = connected_components(G, directed=False)
    va = np.zeros(len(V))
    np.add.at(va, mesh.faces.ravel(), np.repeat(mesh.area_faces / 3, 3))
    region = np.bincount(lab[~pinned], weights=va[~pinned], minlength=lab.max() + 1)
    small = ~pinned & (region[lab] < min_region_mm2)
    pinned = pinned | small
    d0 = np.zeros(len(V))
    free = np.where(~pinned)[0]
    if len(free):
        cp, _, _ = trimesh.proximity.closest_point(stereo_closed, V[free])
        d0[free] = np.clip(((V[free] - cp) * N[free]).sum(1), 0.0, None)  # inward only: the hull bounds the limb
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V),) * 2).tocsr()
    deg = np.asarray(A.sum(1)).ravel() + 1e-9
    d = d0.copy()
    for _ in range(30):
        d = (d0 + (A @ d) / deg) / 2.0
    out = trimesh.Trimesh(V - N * d[:, None], mesh.faces, process=False)
    log(f'[hull] outlines pin {pinned.mean() * 100:.0f}% of the surface; the rest follows stereo '
        f'(moved inward median {np.median(d0[free]) if len(free) else 0:.1f} mm, max {d.max():.1f} mm)')
    return out


NEAR_MM = 60.0  # the outline solid is kept this far from the limb the stereo surface shows
SPAN_MM = 150.0  # and between two of its sides up to twice this far apart


def near_stereo(stereo, occ, origin, voxel, margin=NEAR_MM, span=SPAN_MM, cell=5.0):
    """The part of the carved solid that is the limb the stereo surface shows: within `margin` mm of it, or of what lies
    between its sides (the surface grown by `span` mm and back again). Outlines can keep parts the stereo limb does not
    have (a neck or shoulder the skin mask included in a few photos, seen by too few photos to be carved away): those are
    not the limb. Until 23 Dec 45 mm from the skin alone, an arm's radius: a side no photo sees (under an elbow, under a
    forearm held level) lies further from the skin beside it and got a groove 30 mm deep; a thigh would have come out hollow."""
    from scipy import ndimage
    from . import fast
    n = int(min(4e6, stereo.area / (0.25 * cell * cell)))
    got = fast.sample_surface(stereo, n, seed=0)  # (the same points as trimesh_sample, in Rust)
    pts, _ = got if got is not None else trimesh_sample(stereo, n)
    pad = int(np.ceil(span / cell)) + 2
    size = np.ceil(np.array(occ.shape) * voxel / cell).astype(int) + 1 + 2 * pad
    ijk = np.round((pts - origin) / cell).astype(np.int64) + pad
    shell = np.zeros(size, bool)
    shell[tuple(ijk[np.all((ijk >= 0) & (ijk < size), axis=1)].T)] = True
    if not shell.any():
        return np.zeros(occ.shape, np.float32)

    def away(target):
        d2 = fast.edt_sq(target, CARVE_PROCS)
        return ndimage.distance_transform_edt(~target) if d2 is None else np.sqrt(d2, dtype=np.float32)
    deep = away(away(shell) * cell > span) * cell  # (mm inside the grown surface)
    # only the blocks of cells near that limit are worked out one by one (mostly there are none)
    b = int(round(cell / voxel))
    out = (occ > 0.5).astype(np.float32)
    held = np.pad(out > 0, [(0, -n % b) for n in occ.shape])
    held = held.reshape([k for n in held.shape for k in (n // b, b)]).any((1, 3, 5))
    low = ndimage.minimum_filter(deep, 2, origin=-1)[tuple(slice(pad, pad + n) for n in held.shape)]
    for i in np.argwhere(held & (low < span - margin)):
        box = tuple(slice(k * b, (k + 1) * b) for k in i)
        P = np.argwhere(out[box] > 0) + i * b
        gone = P[ndimage.map_coordinates(deep, P.T / b + pad, np.float32, order=1) < span - margin]
        out[tuple(gone.T)] = 0.0
    return out


LET_DOWN_MM = float(os.environ.get('LIMBSCAN_HULL_LET_DOWN', '1.5'))  # the outline solid ends this far outside the stereo surface
FAR = 6.0  # (mm: front_of tells no more apart)
INSIDE = -FAR - 1  # (front_of: further behind the stereo surface, up to twice as far: in the flesh)


def _open_edge(mesh):
    """Which faces touch the open edge of a surface with holes (bool): they have a corner on a side only one face has."""
    F = np.asarray(mesh.faces, np.int64)
    n = len(mesh.vertices)
    a, b = F[:, [0, 1, 2]].ravel(), F[:, [1, 2, 0]].ravel()
    key, count = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_counts=True)
    key = key[count == 1]
    v = np.zeros(n, bool)
    v[key // n] = v[key % n] = True
    return v[F].any(1)


def front_of(occ, origin, voxel, views, stereo, min_photos=2, step=2, log=print):
    """How far (mm, at most FAR) the outline solid's spots lie in front of the stereo surface, on a grid `step` times
    coarser than occ's (its spot i at origin + i * step * voxel); -FAR where stereo says nothing or fewer than `min_photos`
    photos look through the spot at it, INSIDE well behind it. A walk around the limb at one height never sees the cupped palm edge-on, so its
    outlines leave the palm filled, up to 5 cm deep; stereo sees the palm itself (18 Dec). let_down then ends the solid
    there, in one smooth step, wherever it lies too high. Until 22 Dec only the one biggest hollow was emptied, cell by
    cell: with a bent elbow in the photos that was the elbow, and the palm stayed up to 25 mm too full."""
    import open3d as o3d
    from scipy import ndimage
    from . import fast
    solid = occ[::step, ::step, ::step] > 0.5
    n_solid = int(solid.sum())
    idx = np.argwhere(ndimage.binary_dilation(solid, np.ones((3, 3, 3), bool)))  # (its smoothed surface ends a little outside)
    P = np.asarray(origin, np.float64) + idx * (step * voxel)
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(np.asarray(stereo.vertices, np.float32)),
                      o3d.core.Tensor(np.asarray(stereo.faces, np.uint32)))
    q = ray.compute_closest_points(o3d.core.Tensor(P.astype(np.float32)))
    D, n = P - q['points'].numpy(), q['primitive_normals'].numpy()
    d = (D * n).sum(1)
    side = np.linalg.norm(D - d[:, None] * n, axis=1)
    face = q['primitive_ids'].numpy()
    rim = _open_edge(stereo)[face]
    # nearest to the top of a bump: its faces look every way, and one's own normal alone put the spots above it beside the
    # surface or behind it (a 5 mm spike left standing in a palm, 22 Dec). There the normal evened out over the faces tells
    # the side
    uv = q['primitive_uvs'].numpy()
    even = (stereo.vertex_normals[stereo.faces[face]] * np.c_[1 - uv.sum(1), uv][..., None]).sum(1)
    d = np.where(rim, d, np.copysign(np.linalg.norm(D, axis=1), (D * even).sum(1)))
    # (beside the surface's own edge it says nothing, nor what lies behind that edge; over a hollow the nearest skin is its
    # steep side: that counts)
    ok = (d > -FAR) & (~rim | ((d > 0) & (side < np.maximum(1.5, 0.7 * d))))
    front = np.flatnonzero(ok & (d > 0.5))
    cen = [-(R.T @ t) for R, t, _, _ in views]
    seen = fast.hollow_seen(ray, P[front], cen, 0.5)
    if seen is None:
        seen = np.zeros(len(front), np.int16)
        for c in cen:
            D = P[front] - c
            L = np.linalg.norm(D, axis=1)
            r = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(c, D.shape), D].astype(np.float32)))
            th, nr = r['t_hit'].numpy(), r['primitive_normals'].numpy()  # th = 1 at the spot
            seen += np.isfinite(th) & (-(nr * D).sum(1) > 0.2 * L) & ((th - 1) * L > 0.5)  # (front faces only)
    ok[front[seen < min_photos]] = False
    out = np.full(solid.shape, -FAR, np.float32)
    out[tuple(idx[~rim & (d <= -FAR) & (d > -2 * FAR)].T)] = INSIDE
    out[tuple(idx[ok].T)] = np.minimum(d[ok], FAR)
    ml = (step * voxel) ** 3 / 1000
    log(f'[hull] let down onto the stereo surface: {((out > LET_DOWN_MM) & solid).sum() * ml:.0f} of {n_solid * ml:.0f} ml '
        '(hollows no outline shows)')
    return out


KNOWN_MM = float(os.environ.get('LIMBSCAN_HULL_KNOWN', '4'))  # the stereo surface is believed this far from where it has points


def known_stereo(stereo, closed, min_cm2=2.0):
    """The stereo surface with its small holes closed: `closed` (holes up to 10 mm bridged) where the stereo surface itself lies
    within KNOWN_MM - further from its points it is a guess that hides a hollow stereo cannot see (a palm in the shade, 22
    Dec) - without its islets."""
    from scipy.spatial import cKDTree
    from . import fast
    d, _ = cKDTree(stereo.vertices).query(closed.vertices, workers=-1)
    m = closed.copy()
    m.update_faces((d < KNOWN_MM)[m.faces].all(1))
    m.remove_unreferenced_vertices()
    parts = fast.split(m)
    big = [p for p in parts if p.area > 100 * min_cm2]
    if not big or len(big) == len(parts):
        return m
    import trimesh
    return trimesh.Trimesh(np.concatenate([p.vertices for p in big]),
                           np.concatenate([p.faces + n for p, n in zip(big, np.cumsum([0] + [len(p.vertices) for p in big]))]), process=False)


def _coarse_solid(occ, origin, voxel, pad=6):
    """The outline solid's surface at two cells, lightly smoothed (what the far look starts from): its largest piece."""
    import trimesh
    from skimage import measure
    from . import fast
    f = fast.gauss_sub(occ > 0.5, pad, 1.0, 2, CARVE_PROCS)
    if f is None:
        f = _gauss(np.pad(occ > 0.5, pad).astype(np.float32), 1.0)[::2, ::2, ::2]
    v, fc, _, _ = measure.marching_cubes(f, 0.5)
    m = trimesh.Trimesh((v * 2 - pad) * voxel + np.asarray(origin), fc[:, ::-1], process=True)
    m = max(fast.split(m), key=lambda p: len(p.faces))
    if fast.faces_inward(m):
        m.invert()
    return m


def _depth_below(mesh, stereo, reach=30.0, out=4.0):
    """How deep below every vertex of mesh (mm along its normal, + outside) the stereo surface lies that faces the same way; nan
    where there is none."""
    import open3d as o3d
    V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(np.asarray(stereo.vertices, np.float32)), o3d.core.Tensor(np.asarray(stereo.faces, np.uint32)))
    r = ray.cast_rays(o3d.core.Tensor(np.c_[V + out * N, -N].astype(np.float32)))
    h = out - r['t_hit'].numpy()
    ok = np.isfinite(h) & (h > -reach) & ((r['primitive_normals'].numpy() * N).sum(1) > 0.3)
    return np.where(ok, h, np.nan)


def _no_specks(front, torn=()):
    """Spots of which nothing is known (-FAR) in the midst of emptied ones, up to 4 cells across, emptied like these: they stood
    as spikes in the palm. So are those of the cells `torn` (flat indices: flesh by the stereo surface, empty by the photos)."""
    from scipy import ndimage
    box = _box_around(front > 0, 6)
    if box is None:
        return front
    hole = front == -FAR
    if len(torn):
        hole.ravel()[torn] = True
    f = front[box]
    c = ndimage.grey_closing(f, 5)
    k = hole[box] & (c > 0)
    f[k] = c[k]
    return front


def hollow_front(occ, origin, voxel, views, stereo, closed, look=None, log=print, hand=None):
    """front_of for the stereo surface (closed: with its holes bridged) and, where it has nothing to say, for what the photos
    show there when they are looked at from the outline solid inwards (look: shape.FarLook). hand: carve's."""
    known = known_stereo(stereo, closed)
    front = front_of(occ, origin, voxel, views, known, log=log)
    if look is not None:
        front = _looked(front, occ, origin, voxel, known, look, log)
    if hand is not None and ESCAPE > 0:
        # a stereo surface that curls inwards at its edge leaves a deep gash as narrow as 2 mm (in a fingertip, 22 Dec): what is
        # emptied but open to almost no side stays (fill_funnels)
        solid = np.asarray(occ)[::2, ::2, ::2] > 0.5
        left = solid & (front <= LET_DOWN_MM)
        whole = fill_funnels(left, origin, 2 * voxel, hand, ESCAPE, log=lambda *a: None) > 0.5
        back = whole & ~left & solid
        front[back] = -FAR
        log(f'[hull] {back.sum() * (2 * voxel) ** 3:.0f} mm3 of it narrow gashes: left as they were')
    return front


def _looked(front, occ, origin, voxel, known, look, log):
    try:
        m = _coarse_solid(occ, origin, voxel)
        got = look(m, _depth_below(m, known), np.asarray(origin, float), 2 * voxel, front.shape)
        if got is not None and len(got[0]):
            cell, mm = got
            f = front.ravel()
            new = f[cell] == -FAR  # (stereo first; it also keeps the flesh behind its skin)
            torn = cell[(f[cell] == INSIDE) & (mm > LET_DOWN_MM)]
            f[cell[new]] = mm[new]
            ml = (new & (mm > LET_DOWN_MM) & (occ[::2, ::2, ::2].ravel()[cell] > 0.5)).sum() * (2 * voxel) ** 3 / 1000
            log(f'[hull] ... and onto what the photos show where stereo is blind: {ml:.0f} ml')
            _no_specks(front, torn)
    except Exception as e:  # noqa: BLE001 (the stereo surface alone, then)
        log(f'[hull] far look failed ({e}): stereo only')
    return front


def let_down(f, front, step, node, off, soft=1.0):
    """The solid's smoothed field f (0.5 at its surface; node i at i * node - off mm) ended LET_DOWN_MM outside the stereo
    surface: front = front_of's distances (spot i at i * step mm). In place, only around the spots that lie higher."""
    hit = front > LET_DOWN_MM - 2 * soft
    if not hit.any():
        return f
    box, g = [], front
    for ax in range(3):
        w = np.flatnonzero(hit.any(tuple(a for a in range(3) if a != ax)))
        a = max(0, int(np.ceil(((w[0] - 1) * step + off) / node)))
        b = min(f.shape[ax], int(np.floor(((w[-1] + 1) * step + off) / node)) + 1)
        x = np.clip((np.arange(a, b) * node - off) / step, 0, front.shape[ax] - 1)
        i = np.minimum(x.astype(np.int64), front.shape[ax] - 2)
        s = [1, 1, 1]
        s[ax] = -1
        k = (x - i).astype(np.float32).reshape(s)
        g = np.take(g, i, ax) * (1 - k) + np.take(g, i + 1, ax) * k
        box.append(slice(a, b))
    box = tuple(box)
    f[box] = np.minimum(f[box], np.clip(0.5 - (g - LET_DOWN_MM) / (2 * soft), 0, 1))
    return f


def trimesh_sample(mesh, n):
    import trimesh
    return trimesh.sample.sample_surface(mesh, n, seed=0)[:2]


def _solid_points(occ, origin, voxel):
    idx = _cells(occ)
    if len(idx) > 400000:
        idx = idx[np.random.default_rng(0).choice(len(idx), 400000, replace=False)]
    return np.asarray(origin, np.float32) + idx.astype(np.float32) * voxel


def _footprint(P, voxel, view):
    """The solid's points P as a filled area in one photo."""
    R, t, cam, m = view
    Xc = P @ R.T + t
    front = Xc[:, 2] > 1.0
    u, v = _project(cam, np.where(front[:, None], Xc, 1.0))
    ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    ins = front & (ui >= 0) & (vi >= 0) & (ui < m.shape[1]) & (vi < m.shape[0])
    f = np.zeros(m.shape, np.uint8)
    f[vi[ins], ui[ins]] = 1
    px = max(2, int(np.ceil(voxel * float(np.asarray(cam.params)[0]) / max(1.0, np.median(Xc[front, 2])))))
    return cv2.morphologyEx(f, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))


def mask_consistency(occ, origin, voxel, views, log=print):
    """Per photo, how its cut-out disagrees with the solid all photos agree on: 'bite' = share of that solid's
    footprint the mask leaves out (a cut-out biting into a finger or the palm: a dark or backlit photo, a skin-coloured
    background), 'spill' = share of the mask outside the footprint (the cut-out ran onto the stand or the room).
    Per-view (n, 2) array."""
    P = _solid_points(occ, origin, voxel)

    def one(view):
        m = view[3]
        f = _footprint(P, voxel, view)
        core = cv2.erode(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        wide = cv2.dilate(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
        bite = float((core & ~m).sum()) / max(1, core.sum())
        spill = float((m & ~wide).sum()) / max(1, m.sum())
        return bite, spill
    return np.array(_per_view(one, views))


def _moved_beside(view, P, hand, voxel):
    """How much of a photo's cut-out (mm2, at the hand's distance) lies beside the hand as most photos have it: P the points
    of the solid they agree on, hand those of its fingers. A finger that sits 5 mm off shows 200 or more, a still hand 0-20."""
    R, t, cam, m = view
    mm = float(np.median((P[hand] @ R.T + t)[:, 2]) / np.asarray(cam.params)[0])
    r = int(round(10.0 / mm))
    near = cv2.dilate(_footprint(P, voxel, view), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    wide = cv2.dilate(_footprint(P[hand], voxel, view), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return float((m & wide & ~near).sum()) * mm * mm


LOST_SHARE = 0.05  # of the stereo surface in one 20 mm slice of the limb outside a cut-out: the photo is not used there


def _whole_cutouts(model_dir, mask_dir, points, keep, arm, log=print):
    """Walk-around scans: where a cut-out leaves out part of the limb the photo is not used, neither for the outlines nor
    (through mask_unknown/, posefit.py) in the shape step, which squashed the thumb onto two broken cut-outs (16:03 scan,
    18 Dec). Slice by slice along the arm: until 22 Dec a whole photo was dropped for 2 % of the limb, 7 of 24 on an arm
    with the elbow bent sharply for a bit of the upper arm, all of the thumb's side of the hand with them; elsewhere the
    forearm had swung a little and the hand was exact. Photos that miss the hand itself (a lost thumb, a hand that moved)
    are left out (bad_masks.json). arm: handarm.arm_in_model's. Returns the photos to keep (one bool per view, or None: all)."""
    from .posefit import unknown_dir
    P = np.asarray(points, np.float32)
    P = P[np.random.default_rng(0).choice(len(P), min(len(P), 30000), replace=False)]
    views = _views(model_dir, mask_dir, 0, unknown=True)
    names = [im.name for im in _rec(model_dir).images.values()
             if (Path(mask_dir) / (Path(im.name).stem + '.png')).exists()]
    if len(names) != len(views):
        return keep
    W = np.asarray(arm['wrist'], float)
    up = W - np.asarray(arm['b'], float)
    s = (P - W) @ (up / np.linalg.norm(up))  # mm from the wrist towards the elbow
    k = np.floor((s - s.min()) / 20.0).astype(int)
    ud = unknown_dir(mask_dir)

    def one(view):
        """(share of the hand outside the cut-out, the photo's part not to be used, from where to where on the arm)"""
        R, t, cam, m = view
        r = max(3, int(0.008 * m.shape[1]))  # (stereo points on the limb's rim land right on the outline: some slack)
        wide = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        Xc = P @ R.T + t
        u, v = _project(cam, np.where(Xc[:, 2:] > 1.0, Xc, 1.0))
        ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        ins = (Xc[:, 2] > 1.0) & (ui >= 0) & (vi >= 0) & (ui < m.shape[1]) & (vi < m.shape[0])
        lost = np.zeros(len(P), bool)
        lost[ins] = ~wide[vi[ins], ui[ins]]
        n = np.bincount(k[ins], minlength=k.max() + 1)
        bad = np.bincount(k[lost], minlength=k.max() + 1) > LOST_SHARE * np.maximum(n, 40)
        hand = ins & (s < 0)
        gone = lost[hand].mean() if hand.sum() > 100 else 1.0
        if gone > LOST_SHARE or not bad.any():
            return gone, None, None
        c = ins & bad[k]
        f = np.zeros(m.shape, np.uint8)
        f[vi[c], ui[c]] = 255
        px = int(np.ceil(8.0 * float(np.asarray(cam.params)[0]) / np.median(Xc[c, 2])))  # (8 mm around the points, 2 mm apart)
        f = cv2.dilate(f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))
        f[m] = 0
        return gone, f, (s[c].min(), s[c].max())
    got = _per_view(one, views)
    good = np.array([g[0] <= LOST_SHARE for g in got])
    both = good if keep is None else good & keep
    if both.sum() < 12:
        return keep
    part = []
    for n, (_, f, at) in zip(names, got):
        if f is not None:
            ud.mkdir(exist_ok=True)
            q = ud / (Path(n).stem + '.png')
            old = cv2.imread(str(q), cv2.IMREAD_GRAYSCALE) if q.exists() else None
            cv2.imwrite(str(q), f if old is None else np.maximum(f, old))
            part.append(f'{Path(n).stem} {at[0]:.0f}..{at[1]:.0f}')
    if part:
        log(f'[hull] {len(part)} of {len(names)} cut-outs leave out part of the arm, not used there (mm above the wrist): '
            + ', '.join(part))
    lost = [n for n, g in zip(names, good) if not g]
    if lost:
        log(f'[hull] {len(lost)} of {len(names)} cut-outs lost a piece of the hand, left out: '
            + ', '.join(f'{n} {100 * g[0]:.0f} %' for n, g in zip(names, got) if n in lost))
        f = Path(mask_dir).parent / 'bad_masks.json'
        old = json.loads(f.read_text()) if f.exists() else []
        f.write_text(json.dumps(sorted(set(old) | set(lost))))
    return both


def limb_hull(model_dir, mask_dir, stereo_surface, stereo_closed, voxel=None, log=print, hollows=None, look=None):
    """The limb as a closed surface: its outlines in every photo (texture-free) wherever an outline saw that part
    of the surface edge-on, the closed stereo surface elsewhere. None when outlines and stereo disagree (bad masks
    or cameras): the caller keeps the stereo surface. hollows: the stereo surface with its small holes closed; the
    outline solid is let down onto it wherever the photos look past the outlines (a walk around the limb; front_of), and
    with look (shape.FarLook) also where stereo has nothing."""
    from scipy.spatial import cKDTree
    from . import fast  # (here: every path needs it, also a limb without a hand)
    voxel = VOXEL if voxel is None else voxel
    lo, hi = stereo_surface.bounds[0] - 20, stereo_surface.bounds[1] + 20
    arm, lmf = None, Path(model_dir).parent.parent / 'hand_landmarks.json'
    if lmf.exists():
        from .handarm import arm_in_model
        try:
            arm = arm_in_model(model_dir, json.loads(lmf.read_text()), log=lambda *a: None)
        except Exception:  # noqa: BLE001
            pass
    # first a lenient carve (a part stays unless 30 % of the photos say otherwise) as the consensus solid; photos
    # whose cut-out bites into it or spills far outside are left out of the real carve (one bad cut-out per few
    # photos took a piece out of the little finger)
    occ0, origin0, vx0, views0, _ = carve(model_dir, mask_dir, lo, hi, voxel=2.0, grow_px=0, miss_share=0.3,
                                          log=lambda *a: None, unknown=False)  # (it may write the cut-outs trimmed)
    keep = None
    # (tracked cut-outs are consistent from photo to photo: the check, relative to the scan's own median, then only
    # removed good photos from the sides the photos see least - 31 Oct, 4 of 5 scans better without it)
    tracked = (Path(mask_dir).parent / 'masks_tracked').exists()
    if CHECK and len(views0) >= 12 and occ0.sum() > 0:
        bs = mask_consistency(occ0, origin0, vx0, views0)
        b, sp = bs[:, 0], bs[:, 1]
        bite_bad = b > max(0.01, 3 * np.median(b))
        # a bite only counts against a photo when photos from nearly the same direction (within 25 degrees) do not
        # bite: the only photo from one side (thumb side on a short walk) is outvoted by the lenient consensus and
        # removing it loses that side (31 Oct: three good thumb-side photos dropped, fingers merged)
        cen = np.asarray(origin0, float) + _cells(occ0).mean(0) * vx0
        dirs = np.array([-(R.T @ t) - cen for R, t, _, _ in views0])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        near = (dirs @ dirs.T) > np.cos(np.radians(25))
        np.fill_diagonal(near, False)
        backed = np.array([(near[i] & ~bite_bad).sum() >= 2 for i in range(len(bs))])
        bad = (bite_bad & backed) | (sp > max(0.03, 3 * np.median(sp)))
        if tracked:  # tracked cut-outs: only spills (bites there were good photos of rarely seen sides)
            bad = sp > max(0.03, 3 * np.median(sp))
        # direct evidence: the hand landmarker found the hand in the photo and the cut-out misses part of it
        cf = Path(mask_dir).parent / 'hand_cover.json'
        if os.environ.get('LIMBSCAN_HAND_COVER', '0') == '1' and cf.exists():  # off: see segment.FILL
            import pycolmap
            cov = json.loads(cf.read_text())
            names0 = [im.name for im in _rec(model_dir).images.values()
                      if (Path(mask_dir) / (Path(im.name).stem + '.png')).exists()]
            miss = np.array([(cov.get(n) is not None and cov[n] < 0.85) for n in names0])
            if len(miss) == len(bad):
                bad |= miss
        if tracked and bad.any():
            # a cut-out that ran onto something else (bare skin up to the chest, 6 Nov: 18 of 53 photos, the whole palm
            # side) is still a good photo: what the other photos do not agree on is trimmed off instead of losing it.
            # Only when it also holds what they do agree on: a photo that misses that is really wrong
            import pycolmap
            order = [im.name for im in _rec(model_dir).images.values()
                     if (Path(mask_dir) / (Path(im.name).stem + '.png')).exists()]
            P = _solid_points(occ0, origin0, vx0)
            trim = np.where(bad & (b <= max(0.03, 3 * np.median(b))))[0]
            for i in trim:
                wide = cv2.dilate(_footprint(P, vx0, views0[i]), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
                cv2.imwrite(str(Path(mask_dir) / (Path(order[i]).stem + '.png')),
                            (views0[i][3] & wide).astype(np.uint8) * 255)
            bad[trim] = False
            if len(trim):
                log(f'[hull] {len(trim)} cut-outs ran past the limb: trimmed to what the other photos agree on')
        # photos in which the fingers sat elsewhere (they moved during the walk): left out, they shave the fingers thin
        # and pointed (scan 4cbe, 10 Nov: the last 10 photos 5 mm off, a false little finger)
        if FINGERS_MOVED:
            if lmf.exists():
                import pycolmap
                from .handarm import fingers_moved
                try:
                    moved = fingers_moved(model_dir, json.loads(lmf.read_text()), log=log)
                except Exception as e:  # noqa: BLE001
                    log(f'[hull] fingers moved: check failed ({e})')
                    moved = set()
                if moved:
                    names_m = [im.name for im in _rec(model_dir).images.values()
                               if (Path(mask_dir) / (Path(im.name).stem + '.png')).exists()]
                    if len(names_m) == len(bad):
                        flag = np.array([n in moved for n in names_m])
                        if hollows is not None and arm is not None:
                            # only when the cut-out shows it as well: from the side the landmarks sit 5-20 mm off on
                            # hands that cannot move (printed ones, 4 of 6 scans lost good photos), or on someone
                            # else's hand (147 mm, 22 Dec)
                            P = _solid_points(occ0, origin0, vx0)
                            W, b_ = np.asarray(arm['wrist'], float), np.asarray(arm['b'], float)
                            fingers = (P - W) @ ((b_ - W) / np.linalg.norm(b_ - W)) > 60.0
                            for i in np.flatnonzero(flag):
                                flag[i] = fingers.sum() > 100 and _moved_beside(views0[i], P, fingers, vx0) > 100.0
                            log(f'[hull] ... of them {flag.sum()} with a cut-out that shows it')
                        bad |= flag
        if bad.sum() <= len(bs) - 12:
            keep = ~bad
            # the same photos are left out of the GPU shape step (irprep reads this list)
            import pycolmap
            rec = _rec(model_dir)
            names = [im.name for im in rec.images.values()
                     if (Path(mask_dir) / (Path(im.name).stem + '.png')).exists()]
            (Path(mask_dir).parent / 'bad_masks.json').write_text(json.dumps([n for n, k in zip(names, keep) if not k]))
        log(f'[hull] {bad.sum()} of {len(bs)} cut-outs disagree with the others (bite median {np.median(b) * 100:.1f}%, '
            f'spill median {np.median(sp) * 100:.1f}%): left out')
    if hollows is not None and arm is not None:
        keep = _whole_cutouts(model_dir, mask_dir, stereo_surface.vertices, keep, arm, log)
    if look is not None:
        look.start(model_dir)  # (the photos are chosen: written out for the GPU meanwhile)
    hand = None
    if HAND_SHARE > 0:
        # the gaps between fingers that nearly touch are seen through by only a few photos: there, a few photos say
        # so. Only beyond the wrist: on the forearm (hair, a limb that sways a little) a few photos must not carve
        # (31 Oct: the same rule over the whole limb cut real forearm away, 0.8 -> 6-16 mm vs the Structure scan)
        if arm is not None:
            W = np.asarray(arm['wrist'], float)
            u = np.asarray(arm['b'], float) - W
            hand = (W.astype(np.float32), (u / np.linalg.norm(u)).astype(np.float32), HAND_SHARE)
            if TIP_SHARE > 0:
                from .handarm import landmarks_in_model
                L = landmarks_in_model(model_dir, json.loads(lmf.read_text()))
                seg = [(L[i], L[j]) for i, j in ((3, 4), (7, 8), (11, 12), (15, 16), (19, 20)) if i in L and j in L]
                if seg:  # (past the landmark to the end of the finger; a missing finger has no landmark and no zone)
                    a = np.array([p for p, _ in seg], np.float32)
                    b = np.array([q + 12.0 * (q - p) / np.linalg.norm(q - p) for p, q in seg], np.float32)
                    hand += ((a, b),)
    # (a walk's 20 photos; more of them outvote a finger that moved)
    gaps = _gaps(stereo_surface, hand) if hollows is not None and hand is not None and GAP_MM > 0 else None
    occ, origin, vx, views, agreement = carve(model_dir, mask_dir, lo, hi, voxel=voxel, grow_px=GROW_PX, points=stereo_surface.vertices,
                                   log=log, keep=keep, hand=hand, gaps=gaps)
    if len(views) < 12:
        log(f'[hull] only {len(views)} usable outlines: keeping the stereo surface')
        return None
    occ = near_stereo(stereo_surface, occ, origin, vx)
    front = None
    if hollows is not None:  # (worked out beside the finer carving below)
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(1)
        front = pool.submit(hollow_front, occ > 0.5, origin, vx, views, stereo_surface, hollows, look, log, hand)
        pool.shutdown(wait=False)
    if OPEN_MM > 0 and hand is not None:
        # thin bridges and folds left where the cuts from the back and from the palm side of a finger gap did not quite
        # meet (a pit with a bridge between index and middle finger, a fold in the thumb web): anything thinner than
        # ~2 x OPEN_MM removed - beyond the wrist only; fingers and the thumb web are far thicker
        from scipy import ndimage
        r = max(1, int(round(OPEN_MM / vx)))
        solid = occ > 0.5
        beyond = _along(occ.shape, origin, vx, hand) > 10.0
        # only kept beyond the wrist, where it is solid: worked out in the box around that, 2 r + 2 cells wider (an
        # opened cell depends on the cells within 2 r of it; the same cells, a few times fewer to work on)
        opened = np.zeros(occ.shape, bool)
        box = _box_around(beyond & solid, 2 * r + 2)
        if box is not None:
            opened[box] = _open_ball(solid[box], r)
        n0 = int(solid.sum())
        occ = np.where(beyond, opened, solid).astype(np.float32)
        log(f'[hull] thin bridges beyond the wrist removed: {(n0 - int(occ.sum())) * vx ** 3 / 1000:.1f} ml')
        if PIT_MM > 0:
            # blind pits at the bottom of finger gaps (a few photos saw a little way into the web from the back and the
            # loose carving there dug a hole; 1 Nov, user: a pit between index and middle finger): the dents a ball of
            # radius CLOSE_MM cannot enter, kept only where they form a small compact pocket (at most PIT_MM across);
            # the gaps between fingers are long slots and are never filled
            rc = max(1, int(round(CLOSE_MM / vx)))
            zz, yy, xx = np.mgrid[-rc:rc + 1, -rc:rc + 1, -rc:rc + 1]
            ballc = (xx ** 2 + yy ** 2 + zz ** 2) <= rc * rc
            solid = occ > 0.5
            closed = ndimage.binary_closing(np.pad(solid, rc + 1), structure=ballc)[rc + 1:-rc - 1, rc + 1:-rc - 1, rc + 1:-rc - 1]
            add = closed & ~solid & beyond
            lab, k = ndimage.label(add)
            filled = 0
            if k:
                sl = ndimage.find_objects(lab)
                for i, sli in enumerate(sl, 1):
                    ext = max(sx.stop - sx.start for sx in sli) * vx
                    if ext <= PIT_MM:
                        m_ = lab[sli] == i
                        solid[sli][m_] = True
                        filled += int(m_.sum())
            occ = solid.astype(np.float32)
            log(f'[hull] {filled * vx ** 3:.0f} mm3 of small pits filled beyond the wrist')
    if ESCAPE > 0 and hand is not None:
        occ = fill_funnels(occ, origin, vx, hand, ESCAPE, log=log)
    if FINE_MM > 0 and hand is not None and vx / FINE_MM >= 1.5:
        # the hand on a finer grid: a gap between two fingers ~1 mm wide at its base is thinner than one 1 mm
        # cell and the smoothing closed it (1 Nov: the index-middle slit a photo shows to the knuckles stopped a third
        # of the way down). Carved again at FINE_MM beyond the wrist (the coarse result bounds it: fine carving only
        # removes), the whole grid upsampled, and smoothed less on the hand.
        r = int(round(vx / FINE_MM))
        fv = vx / r
        # (every cell r x r x r times: the same grid as np.repeat along each axis in turn, in one copy instead of 3)
        o_ = occ > 0.5
        up = fast.upsample(o_, r, CARVE_PROCS)  # (the same grid on all cores, 22 Dec: 0.2-0.4 s -> ~0.02 s)
        if up is None:
            up = np.ascontiguousarray(np.broadcast_to(o_[:, None, :, None, :, None], (o_.shape[0], r, o_.shape[1], r, o_.shape[2], r))
                                      ).reshape(o_.shape[0] * r, o_.shape[1] * r, o_.shape[2] * r)
        P = _cells(occ).astype(np.float32) * vx + np.asarray(origin, np.float32)
        hb = P[(P - hand[0]) @ hand[1] > FINE_FROM - 5.0]
        if len(hb):
            lo_h, hi_h = hb.min(0) - 3.0, hb.max(0) + 3.0
            occ_h, org_h, _, _, _ = carve(model_dir, mask_dir, lo_h, hi_h, voxel=fv, grow_px=GROW_PX, log=log, keep=keep,
                                          hand=hand, gaps=gaps)
            i0 = np.round((org_h - np.asarray(origin)) / fv).astype(int)
            sl = tuple(slice(max(0, a), min(up.shape[d], a + occ_h.shape[d])) for d, a in enumerate(i0))
            sub = tuple(slice(sl[d].start - i0[d], sl[d].stop - i0[d]) for d in range(3))
            beyond_h = _along(occ_h.shape, org_h, fv, hand) > FINE_FROM  # the fingers and their bases
            fine = np.where(beyond_h, occ_h > 0.5, True)[sub]
            up[sl] &= fine
            hand_zone = np.zeros(up.shape, bool)
            hand_zone[sl] = beyond_h[sub]
            if SEPARATE:
                up = separate_fingers(up, np.asarray(origin, float), fv, hand_zone, model_dir, log=log)
            main_up = _main_solid(up)  # (also what the 1 mm sampling below starts from)

            def sampled():
                """The fine grid's surface sampled at twice its cell: what is used when the decimated one has a hole."""
                import trimesh
                from skimage import measure
                # padded by more than the smoothing reaches: 2 voxels left the surface open where the limb meets
                # the box (the forearm's cut end), so it was never watertight and the shape step's result was
                # rejected - 8 Nov, e299 came out as the raw outline, ridges across the palm
                pad = int(np.ceil(3 * SMOOTH * r)) + 2
                # marching cubes with step_size=2 reads only every other cell of f: in Rust only those are smoothed
                # (the same values; 17 Dec: 0.8 s instead of ~5 s and 2 GB less memory)
                sub = [fast.gauss_sub(a, pad, s, 2, CARVE_PROCS)
                       for a, s in ((hand_zone, SMOOTH * r), (main_up, SMOOTH * r), (main_up, FINE_SMOOTH))]
                if all(a is not None for a in sub):
                    z, g_out, g_in = sub
                    f = fast.zone_mix(z, g_out, g_in, CARVE_PROCS)  # (numpy's float32 sums in one pass)
                    if f is None:
                        f = (1 - z) * g_out + z * g_in
                    if front is not None:
                        f = let_down(f, front.result(), 2 * vx, 2 * fv, pad * fv)
                    v, fc, _, _ = measure.marching_cubes(f, 0.5)
                    v = v * 2  # (the same points as step_size=2 on the whole grid)
                else:
                    solid = np.pad(main_up.astype(np.float32), pad)
                    z, g_out, g_in = _smooth3(np.pad(hand_zone, pad).astype(np.float32), solid, SMOOTH * r, FINE_SMOOTH)
                    f = (1 - z) * g_out + z * g_in
                    if front is not None:
                        f = let_down(f, front.result(), 2 * vx, fv, pad * fv)
                    v, fc, _, _ = measure.marching_cubes(f, 0.5, step_size=2)
                ms = trimesh.Trimesh((v - pad) * fv + np.asarray(origin), fc[:, ::-1], process=True)
                if front is not None:  # (without the pieces the let-down cut off)
                    ms = max(fast.split(ms), key=lambda p: len(p.faces))
                if fast.faces_inward(ms):  # (the sign of its volume only: 0.1 s less)
                    ms.invert()
                if CREST_DEG > 0:
                    ms = round_crests(ms, CREST_DEG)
                return ms

            # worked out alongside the decimated surface, not after it has failed: it is the one used in 25 scans of 27
            # (12 Nov), and waiting for the failure first cost ~12 s a scan
            from concurrent.futures import ThreadPoolExecutor
            spare_pool = ThreadPoolExecutor(1)
            spare = spare_pool.submit(sampled) if main_up is not None else None
            if (not DECIMATE or front is not None) and spare is not None:
                mesh = spare.result()
                log(f'[hull] fine surface sampled at {2 * fv:g} mm (watertight {fast.is_watertight(mesh)})')
            else:
                mesh = surface_mixed(up, origin, fv, hand_zone, SMOOTH * r, FINE_SMOOTH, main=main_up)
            if DECIMATE and mesh is not None and len(mesh.faces) > FINE_FACES:
                # the same density as before where it matters for the GPU step (it moves a 0.5 mm mesh 4x slower and
                # left the palm full): quadric decimation keeps the narrow gaps, the forearm gets coarse triangles
                import open3d as o3d
                import trimesh
                om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))
                om = om.simplify_quadric_decimation(FINE_FACES)
                om.remove_non_manifold_edges()
                om.remove_degenerate_triangles()
                om.remove_unreferenced_vertices()
                dec = trimesh.Trimesh(np.asarray(om.vertices), np.asarray(om.triangles), process=True)
                if not dec.is_watertight:
                    trimesh.repair.fill_holes(dec)
                if dec.is_watertight:
                    mesh = dec
                else:
                    # (decimation can leave a hole; a hole in the outline model makes the GPU step's result
                    # non-watertight and rejected - 1 Nov, a real hand showed the raw outline with a hole in the palm)
                    mesh = spare.result()
                    log(f'[hull] decimation left holes: fine surface sampled at {2 * fv:g} mm instead '
                        f'(watertight {mesh.is_watertight})')
            spare_pool.shutdown(wait=False)
        else:
            mesh = surface(occ, origin, vx, front=front and front.result())
    else:
        mesh = surface(occ, origin, vx, front=front and front.result())
    if mesh is None:
        return None
    mesh = watertight(mesh)
    if BLEND:
        mesh = blend(mesh, silhouette_support(mesh, views), stereo_closed() if callable(stereo_closed) else stereo_closed,
                     log=log)
    # agreement check: the stereo surface lies on or just inside the result nearly everywhere
    S = stereo_surface.vertices[::max(1, len(stereo_surface.vertices) // 50000)]
    d, _ = cKDTree(mesh.vertices).query(S, workers=-1)
    near = (d < 4.0).mean()
    log(f'[hull] {fast.volume(mesh) / 1000:.0f} ml closed surface; {near * 100:.0f}% of the stereo surface within 4 mm of it')
    # outlines that agree with the stereo limb photo by photo (nearly all stereo points inside every mask) make a
    # trustworthy hull even when the stereo surface itself is noisy (pits, lumps: a moving torch, plain surfaces)
    # (a walk-around scan has 20-30 photos, all around; a limb that moved fails the agreement whatever their number: a real
    # arm, 19 Dec, with 14 cut-outs left that held 99 % of the stereo points each, was thrown out for its elbow and sleeve)
    trusted = agreement is not None and agreement >= 0.95 and (hollows is not None or len(views) >= 24)
    if near < (0.5 if trusted else 0.8):
        log('[hull] outlines and stereo disagree: keeping the stereo surface')
        return None
    return mesh
