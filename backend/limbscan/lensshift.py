"""The phone's optical image stabiliser, taken into account.

The stabiliser slides the lens to cancel the hand's quick turns, so the picture moves by up to +-20 px (of a 960 px
frame) without the phone turning that way. A camera solve with one fixed image centre takes that for a tilt or pan of
0.5-0.8 degrees, which spoils the camera path (3-7 mm against the motion sensors on two printed-hand scans, 18 Dec),
the time offset and with them the size (+2 to +4 %). ARCore reports neither the stabiliser's position nor a way to
turn it off on every phone, so it is measured here, for any phone:

1. times: the camera's own capture times (frames.csv sensor_ts). ARCore's frame time wanders against them by up to
   20 ms within one recording;
2. `align`: the gyro against the cameras' turns, the time offset and axes taken from the ROLL about the lens's axis,
   the one turn a sliding lens cannot fake;
3. `solve`: bundle adjustment with each picture's turn from the gyro (+-0.1 deg), its own image centre free and
   sliding while the rows are read one after another, and its position held to the path the motion sensors give
   (`_Path`): that gives the real size;
4. `steady`: the photos slid back, as if the lens had stood still.

What the phone says about its camera is not taken as true, only as a start; the same solve measures:
- the focal length (the Oppo's ARCore: 1323, 1323, 1312 px, 3-4 % short each time), which also grows as the lens moves
  out to focus nearer (`zooms`, known for every picture);
- the time to read the rows (the Oppo says 8.1 ms, the pictures fit best at 3-5 ms);
- how long a picture is blended over: 9 ms more than the exposure explains, which made quick waves up to 2 % too big.

All of this on five printed-hand scans of one phone, 18-19 Dec: sizes within 0.5 % of the hand's 3D file (they were
-1.5 to +2.6 %) and within 1 % of a bank card beside it.

A phone without a stabiliser simply comes out with shifts near zero.
"""
import copy
import os

import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

from . import viscale as V
from .limbspots import FIRST as FIRST_SPOT, left_turn

TURN_SD = np.radians(0.1)   # a picture's turn against the gyro's
SHIFT_SD = 0.02             # the stabiliser's shift, as a share of the focal length (~13 px of a 960 px frame), as long as nothing
                            # better is known of it (lens_path)
SHIFT_LEAST = 0.0004        # ... and what lens_path leaves open at the very least
SLIDE_SD = 0.3              # 1/s: how fast that shift runs while a picture is read, as a share of the focal length
ZOOM_SD = 0.004             # a picture's own scale against what the reported focus says (zooms)
LENS_SD = 1.0               # the distortion's r^6 and r^8 terms
NL = 11                     # a picture's own unknowns in solve: place 3, lens shift 2, turn 3, shift speed 2, zoom 1 (its log)
NG = 15                     # those all pictures share: the gyro's axes 3, bias 3, time 1; k1, k2, log focal, readout, k3, k4, the lens's middle 2
MID_SD = 0.01               # the lens's middle against the picture's, as a share of the focal length (13 px of a 1920 px picture)
FOCAL_SD = 0.03             # the phone's focal length, as a share of itself
PATH_SD = 0.0004            # m: a picture's position against the motion sensors' path
KNOT_S = 1.5                # s: how finely the slow drift of that path is followed
BLEND = 4e-5, 3e-5          # s^2, its usual value and spread: see _Path
READOUT_SD = 0.005          # s: the time from the first to the last row against what the phone says
SWAY = (1e-3, 1.0)          # m/s2 per root Hz: how hard the limb may be pushed about against the room, least and most (measured per scan)
SWAY_S = 0.7                # s: over which time that is judged: an arm put in place during the wave moves 4 cm and then holds still
SWAY_KEEPS = 0.5            # s: how long it keeps moving after a push
SWAY_ARM = 0.2              # m: a turn of the limb counts as the movement it makes this far out
SPOTS = (40.0,) * 4 + (20.0,) * 3 + (10.0,) * 3 + (5.0,) * 3 + (3.0,) * 2 + (1.5,)  # px: see solve
BREATH = 0.007              # m: a lens of f focused at D dioptres sits f (1 + f D) from the sensor. A phone's main camera is
                            # 5-9 mm; the three scans of 18-19 Dec fit best at 4.5, 6.5 and 8


def _drag(t, w, at, sets, fast=False):
    """The stabiliser's lens as something dragged between two stops: it goes along with the picture's turn w (px/s, at
    the times t) times a gain, creeps back to a resting place at the rate leak (1/s) and stops at lo and hi. For each
    row (start, gain, leak, rest, lo, hi, lag) of sets its place at the times at, increasing: (rows, times)."""
    if fast:
        from . import fastsolve
        return fastsolve.drag(t, w, at, sets)
    start, gain, leak, rest, lo, hi, lag = np.asarray(sets, float).T
    x = np.clip(start, lo, hi)
    X = np.empty((len(t), len(x)))
    X[0] = x
    for i in range(1, len(t)):
        h = t[i] - t[i - 1]
        x = np.clip(x + h * (gain * 0.5 * (w[i - 1] + w[i]) - leak * (x - rest)), lo, hi)
        X[i] = x
    return np.array([np.interp(at - l, t, X[:, j]) for j, l in enumerate(lag)])


def lens_path(t, w, at, S, f, start=None, fast=False):
    """Where the stabiliser's lens is expected, from the gyro alone: S (px, one axis) is what the pictures say of it at the
    times at, w (px/s, at the times t) how fast the picture would run from the turn, f the focal length (px). A
    stabiliser takes the turn out of the picture (gain 1) until its lens is at a stop, stays there until the phone turns
    back, and creeps to the middle otherwise (_drag): on five scans of one phone that gives its place, 17-23 px rms of a
    1920 px picture, to 1-3 px. Why it matters: a lens free to be anywhere can hide a sideways step of the phone. The far
    room then comes out too far, by 4 % on a printed hand's scan with the hand left out, and with it the size of an arm
    that moves by itself.
    start: the last result's params. Returns dict(at (px), sd (px, the middle miss), w (1 / sd^2 per picture, less for
    those further off), mid (halfway between the stops), params)."""
    lo, hi = np.percentile(S, [2, 98])
    span = max(hi - lo, 1.0)
    scale = np.array([span / 4, 0.1, 0.5, span / 4, span / 8, span / 8, 0.004])
    # what is known beforehand (rows of G q = want, each to 1 of its unit): gain, leak, a resting place between the
    # stops, how far these are apart (1.1 degrees to each side: counts only when one was never reached), lag
    G = np.zeros((5, 7))
    G[0, 1], G[1, 2], G[2, [3, 4, 5]], G[3, [4, 5]], G[4, 6] = 10, 1, np.array([1, -0.5, -0.5]) / span, np.array([-1, 1]) / (0.012 * f), 100
    want = np.array([10, 0.5, 0, 0.04 / 0.012, 0.4])
    Q = np.array(start, float)[None] if start is not None else np.array(
        [[S[0], g, k, (lo + hi) / 2, lo, hi, 0.004] for g in (1.0, 0.8) for k in (0.1, 0.5, 2.0)])
    n, mu = len(Q), np.full(len(Q), 1e-2)
    soft = 0.05 * span + 0.5
    Gs = G * scale

    def cost(Q):
        r = _drag(t, w, at, Q, fast) - S
        return soft ** 2 * np.log1p((r / soft) ** 2).sum(1) + ((Q @ G.T - want) ** 2).sum(1), r
    c, r = cost(Q)
    for _ in range(30):
        more = np.repeat(Q, 7, 0)
        more[np.arange(7 * n), np.tile(np.arange(7), n)] += np.tile(1e-3 * scale, n)
        J = (_drag(t, w, at, more, fast).reshape(n, 7, -1) - (r + S)[:, None]) / 1e-3      # (per scale)
        v = 1 / (1 + (r / soft) ** 2)
        A = np.einsum('njt,nt,nkt->njk', J, v, J) + Gs.T @ Gs
        b = -np.einsum('njt,nt,nt->nj', J, v, r) - (Q @ G.T - want) @ Gs
        d = np.arange(7)
        A[:, d, d] = A[:, d, d] * (1 + mu[:, None]) + 1e-9
        new = Q + np.linalg.solve(A, b[..., None])[..., 0] * scale
        new[:, 2] = np.maximum(new[:, 2], 0)
        new[:, 5] = np.maximum(new[:, 5], new[:, 4])
        c1, r1 = cost(new)
        ok = c1 < c
        gain = np.where(ok, (c - c1) / np.maximum(c, 1e-9), 0)
        Q, r, c = np.where(ok[:, None], new, Q), np.where(ok[:, None], r1, r), np.where(ok, c1, c)
        mu = np.clip(np.where(ok, mu / 5, mu * 8), 1e-9, 1e9)
        if (gain < 1e-4).all() and (mu > 1).all() or (ok.all() and gain.max() < 1e-5):
            break
    j = int(np.argmin(c))
    sd = max(1.4826 * float(np.median(np.abs(r[j] - np.median(r[j])))), 1e-6)
    return dict(at=S + r[j], sd=sd, w=1 / (sd ** 2 * (1 + (r[j] / (3 * sd)) ** 2)), mid=float(Q[j, 4] + Q[j, 5]) / 2, params=Q[j])


def zooms(focus):
    """{picture: its picture scale against the scan's usual one} from {picture: focus in dioptres, or None}."""
    known = [v for v in focus.values() if v]
    if not known:
        return {}
    usual = float(np.median(known))
    return {n: (1 + BREATH * (v or usual)) / (1 + BREATH * usual) for n, v in focus.items()}


def camera_times(t_ns, rows, own=None):
    """The camera's own capture time (ns, start of exposure) for pictures known by ARCore's frame time t_ns. rows:
    frames.csv (t_ns, sensor_ts, ...); own: {t_ns: sensor_ts} where a photo carries it. A photo without one takes the
    nearest frames' difference, put on the camera's beat (frames come at whole multiples of one period). Unchanged
    when the phone does not report its camera times."""
    t_ns = np.asarray(t_ns, dtype=np.int64)
    r = np.array([(x[0], x[1]) for x in rows if x[1] > 0], dtype=np.int64).reshape(-1, 2)
    if len(r) < 10:
        return t_ns.copy()
    known = dict(zip(r[:, 0].tolist(), r[:, 1].tolist()))
    known.update({int(k): int(v) for k, v in (own or {}).items() if v and v > 0})
    s0 = r[0, 1]
    d = np.diff(r[:, 1])
    period = float(np.median(d / np.maximum(np.round(d / d.min()), 1)))
    beat = None
    if 5e6 < period < 2e8:
        n = np.round((r[:, 1] - s0) / period)
        p = np.polyfit(n, (r[:, 1] - s0).astype(float), 1)
        n = np.round((r[:, 1] - s0 - p[1]) / p[0])
        p = np.polyfit(n, (r[:, 1] - s0).astype(float), 1)
        if np.abs(r[:, 1] - s0 - np.polyval(p, n)).max() < 2e6:
            beat = p
    out = np.empty(len(t_ns), dtype=np.int64)
    for i, t in enumerate(t_ns.tolist()):
        if t in known:
            out[i] = known[t]
            continue
        v = t - float(np.interp(t - r[0, 0], r[:, 0] - r[0, 0], (r[:, 0] - r[:, 1]).astype(float)))
        if beat is not None:
            v = s0 + np.polyval(beat, np.round((v - s0 - beat[1]) / beat[0]))
        out[i] = int(round(v))
    return out


def align(gyro, t0, tc, R_wc, sd=(0.6, 0.6, 0.08)):
    """Camera-to-phone axes Rdc, gyro bias, time offset (camera time + td = sensor time) and the gyro frame's place in
    the world A, so that R_wc(t) = A G(t + td) Rdc. sd: how far a picture's tilt, pan and roll may be off (deg)."""
    Rdc, bg, td, _ = V.align_turns(gyro, tc, R_wc, t0)
    Rw, w = Ro.from_matrix(R_wc), 1 / np.radians(sd)
    A0 = (Rw * Ro.from_matrix(Rdc).inv() * V.Gyro(gyro, bg, t0).at(tc + td).inv()).mean()

    def err(x):
        Rd = Ro.from_rotvec(x[:3]) * Ro.from_matrix(Rdc)
        G = V.gyro_turns(gyro, bg + x[3:6], t0).at(tc + td + x[6])
        return (Rd.inv() * G.inv() * (Ro.from_rotvec(x[7:10]) * A0).inv() * Rw).as_rotvec()

    s = least_squares(lambda x: np.r_[(err(x) * w).ravel(), x[:3] / np.radians(3), x[3:6] / 0.01], np.zeros(10),
                      loss='soft_l1', f_scale=1.5, diff_step=1e-5, x_scale=np.r_[[.02] * 3, [.003] * 3, .01, [.02] * 3])
    x = s.x
    return dict(Rdc=(Ro.from_rotvec(x[:3]) * Ro.from_matrix(Rdc)).as_matrix(), bg=bg + x[3:6], td=float(td + x[6]),
                A=Ro.from_rotvec(x[7:10]) * A0, left_deg=np.degrees(err(x)).std(0), td_all=float(td))


def _turns(al, gyro, t0, t):
    """The cameras' turns at the times t, as the pictures show them: blended over the same spread as their positions
    (_Path; left out, the size of a quick wave came out 0.7 % small)."""
    G = V.Gyro(gyro, al['bg'], t0)
    T = al['A'] * G.at(t + al['td'])
    if al.get('blend'):
        d = np.gradient(G.w, G.t, axis=0)
        T = T * Ro.from_rotvec(al['blend'] * np.stack([np.interp(t + al['td'], G.t, d[:, j]) for j in range(3)], 1))
    return T * Ro.from_matrix(al['Rdc'])


def _speeds(tc, C, reach=0.25):
    """Each picture's speed (units/s), from the curve through it and its four nearest neighbours in time. (A smooth
    parabola through them kept a third of the speed of a quick wave: 3 Hz, pictures 67 ms apart.)"""
    v = np.zeros_like(C)
    for i in range(len(tc)):
        use = [i]
        for j in np.argsort(np.abs(tc - tc[i])):
            if len(use) == 5 or np.abs(tc[j] - tc[i]) >= reach:
                break
            if np.abs(tc[use] - tc[j]).min() > 0.015:  # (a photo and a frame of the same moment say nothing about speed)
                use.append(j)
        if len(use) >= 3:
            x = (tc[use] - tc[i]) / reach
            v[i] = np.linalg.solve(np.vander(x, increasing=True), C[use])[1] / reach
    return v


def _distort(x, k):
    """k: k1, k2 (r^2, r^4), and in solve log focal, readout, k3, k4 (r^6, r^8)."""
    r2 = (x ** 2).sum(1)
    k3, k4 = k[4:6] if len(k) > 4 else (0.0, 0.0)
    g = 1 + r2 * (k[0] + r2 * (k[1] + r2 * (k3 + r2 * k4)))
    J = g[:, None, None] * np.eye(2) + (2 * k[0] + r2 * (4 * k[1] + r2 * (6 * k3 + r2 * 8 * k4)))[:, None, None] * x[:, :, None] * x[:, None, :]
    return x * g[:, None], J, r2


def _plain_lens(f, k, far):
    """solve's lens has four distortion terms, the later steps' cameras only two: the focal length, k1 and k2 nearest to
    it out to the radius far, and what is left between the two (up to 3 px on the Oppo; left in, the outlines asked for
    other cameras than the points and a printed hand came out 0.7 % bigger). steady takes that out of the photos: a pixel
    `at` px from the lens's middle in a straightened photo is at `came` px in the photo as it came."""
    r = np.linspace(0, far, 256)
    r2 = r ** 2
    came = f * r * (1 + r2 * (k[0] + r2 * (k[1] + r2 * (k[4] + r2 * k[5]))))
    A = np.c_[r, r * r2, r * r2 ** 2]
    w = np.sqrt(r)  # (2 pi r of the picture lies at r)
    q = np.linalg.lstsq(A * w[:, None], came * w, rcond=None)[0]
    return float(q[0]), q[1:] / q[0], dict(at=np.maximum.accumulate(A @ q).tolist(), came=np.maximum.accumulate(came).tolist())


def straight_grid(size, bend):
    """For each pixel of a straightened photo (size: w, h) how far from the lens's middle it was as the photo came, at
    its usual focus: (x, y), float32. bend: of steady."""
    x, y = np.arange(size[0], dtype=np.float32) - np.float32(bend['middle'][0]), np.arange(size[1], dtype=np.float32) - np.float32(bend['middle'][1])
    r = np.sqrt(x[None] ** 2 + y[:, None] ** 2)
    at, came = np.array(bend['at']), np.array(bend['came'])
    far = np.arange(int(r.max()) + 2)  # (looked up per whole px of radius and drawn straight between them)
    s = np.interp(far, at[1:], came[1:] / at[1:]).astype(np.float32)
    i = r.astype(np.int32)
    s = s[i] + (r - i.astype(np.float32)) * (s[i + 1] - s[i])
    return x[None] * s, y[:, None] * s


def straighten(g, move, grid, middle, flags=None):
    """The picture g of a photo (or its cut-out) straightened: slid back by the lens's shift, at the usual focus and
    with the plain lens. move: its (zoom, shift x, shift y); grid: straight_grid."""
    import cv2
    z, sx, sy = (np.float32(v) for v in move)
    return cv2.remap(g, z * grid[0] + (np.float32(middle[0]) + sx), z * grid[1] + (np.float32(middle[1]) + sy),
                     cv2.INTER_CUBIC if flags is None else flags, borderMode=cv2.BORDER_REPLICATE)


def straighten_points(xy, move, bend):
    """Where the points xy (px, rows) of a photo as it came are in the straightened one."""
    d = (np.asarray(xy, float) - bend['middle'] - np.array(move[1:])) / move[0]
    at, came = np.array(bend['at']), np.array(bend['came'])
    s = np.interp(np.hypot(d[:, 0], d[:, 1]), came[1:], at[1:] / came[1:])
    return bend['middle'] + d * s[:, None]


def near_limb(rec, photos, reach=1.6):
    """The ids of the points on or near the limb: nearer to the place all the photos look at than reach times the
    cameras' distance from it. On a real arm (19 Dec) the arm and the body ended at 1.3 times, the room began at 2.2."""
    T = [im.cam_from_world().inverse() for im in rec.images.values() if im.has_pose and im.name in photos]
    C, d = np.array([t.translation for t in T]), np.array([t.rotation.matrix()[:, 2] for t in T])
    P = np.eye(3) - d[:, :, None] * d[:, None, :]
    w = np.ones(len(C))
    for _ in range(20):  # (a photo or two that look elsewhere must not count)
        F = np.linalg.solve(np.einsum('n,nij->ij', w, P), np.einsum('n,nij,nj->i', w, P, C))
        e = np.linalg.norm(np.einsum('nij,nj->ni', P, F - C), axis=1)
        w = 1 / (1 + (e / (np.median(e) + 1e-9)) ** 2)
    far = reach * np.median(np.linalg.norm(C - F, axis=1))
    return {int(i) for i, p in rec.points3D.items() if np.linalg.norm(p.xyz - F) < far}


def on_limb(rec, near, masks, share=0.7, edge=3):
    """Of the points near (ids: near_limb), those on the limb itself, and the others: the body it belongs to, clothes,
    furniture. The body moves too, but not as the arm does: a T-shirt's print gave 5700 of the 8800 points that were
    taken for a real arm (21 Dec), so the arm was followed as its owner's chest swayed. masks: {photo: its cut-out as the
    photo came, bool}. A point is on the limb when share of its photos show it in there, more than edge px from the
    outline; one that only the video saw goes with its five nearest neighbours in space. (limb ids, other ids)"""
    import cv2
    from scipy.spatial import cKDTree
    ims = [im for im in rec.images.values() if im.has_pose and masks.get(im.name) is not None]
    ids = np.array(sorted(near), dtype=np.int64)
    if len(ids) < 50 or len(ims) < 6:
        return None
    I, P, UV = _observations(ims)
    P = np.array(P, dtype=np.int64)
    j = np.searchsorted(ids, P)
    known = (j < len(ids)) & (ids[np.minimum(j, len(ids) - 1)] == P)
    seen, inside = np.zeros(len(ids)), np.zeros(len(ids))
    for i, im in enumerate(ims):
        d = cv2.distanceTransform(masks[im.name].astype(np.uint8), cv2.DIST_L2, 5)
        s = known & (I == i)
        xy = np.clip(np.round(UV[s]).astype(int), 0, [d.shape[1] - 1, d.shape[0] - 1])
        np.add.at(seen, j[s], 1)
        np.add.at(inside, j[s], d[xy[:, 1], xy[:, 0]] > edge)
    on, told = inside >= share * seen, seen > 0
    if (on & told).sum() < 50:
        return None
    if not told.all():
        X = np.array([rec.points3D[int(i)].xyz for i in ids])
        on[~told] = on[told][cKDTree(X[told]).query(X[~told], k=5)[1]].mean(1) > share
    return set(ids[on].tolist()), set(ids[~on].tolist())


def moves(still, free, limb):
    """Did the limb move by itself? How much better its own points (ids: limb) fit in the solve that lets it (free: its
    al) than in the one that takes it for part of the room (still), per picture and as a share of what one sighting
    misses by. Six unknowns more per picture bring about 3 by chance. Printed hands gave 0.5 to 2.4, arms held in the
    air 9 to 44, the calmest swaying by 2 mm (22 Dec)."""
    a, b = still['seen'], free['seen']
    k = np.isin(b['point'], np.fromiter(limb, np.int64, len(limb)))
    _, i, j = np.intersect1d(a['pic'].astype(np.int64) << 40 | a['point'].astype(np.int64),
                             b['pic'][k].astype(np.int64) << 40 | b['point'][k].astype(np.int64), return_indices=True)
    if len(i) < 200:
        return 0.0
    c = b['cost'][k][j]
    return float((a['cost'][i] - c).sum() / len(np.unique(b['pic'])) / c.mean())


def went(rec, free):
    """How far the limb went by itself during the scan (mm), in the solve that lets it (rec, its al free): 95 % of the
    pictures are nearer. A limb taken for a little too big seems to move along with the phone (up to 1 cm over a walk, on
    printed hands that lay still): that is taken out. Printed hands 3-11 mm; one pushed twice in mid-walk 107, and its few
    points still fitted a still limb (moves 4.4): those before a push and those after it hardly know of each other."""
    sway, lam = free['sway'], free['path']['lam']
    by = {im.name: im for im in rec.images.values() if im.has_pose}
    q = np.array([by[n].cam_from_world().inverse().translation for n in sway['names']]) - sway['mid']
    u, w = sway['shift'], np.ones(len(q))
    for _ in range(40):
        du, dq = u - w @ u / w.sum(), q - w @ q / w.sum()
        far = np.linalg.norm(du - dq * (w * (du * dq).sum(1)).sum() / (w * (dq ** 2).sum(1)).sum(), axis=1) / lam
        w = 1 / (1 + (far / (np.median(far) + 0.0005)) ** 2)
    return 1000 * float(np.percentile(far, 95))


def with_limb(rec, sway):
    """rec's pictures placed as the limb saw them: what it moved by itself (al['sway'] of solve) taken out of the cameras,
    so that for all later steps it is the limb that stands still. (The room's points no longer fit then.)"""
    import pycolmap
    by = {im.name: im for im in rec.images.values() if im.has_pose}
    for n, u, w in zip(sway['names'], sway['shift'], sway['turn']):
        if n in by:
            T, Rl = by[n].cam_from_world(), Ro.from_rotvec(w).as_matrix()
            R = T.rotation.matrix() @ Rl  # (a point of the limb X was at Rl (X - mid) + mid + u)
            C = sway['mid'] + Rl.T @ (T.inverse().translation - sway['mid'] - u)
            rec.frames[by[n].frame_id].rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ C)


class _Path:
    """The camera's position as the motion sensors have it, linear in its unknowns q: position(t) = phi(t) q, with
    q = (units per metre, time offset, the camera's place in the phone (3), the accelerometer's bias (3), blending,
    a spline that takes the slow drift (3 per knot)); all but the first times the units per metre.

    Blending: a picture shows the scene averaged over some time, which shortens a quick wave: by (2 pi f)^2 s^2 / 2 for
    a spread of s. On five scans of one phone the paths ask for s = 9 ms, three times what the reported exposure
    gives: 2 % of the size at 3 Hz, 0.2 % at 1 Hz. q has its difference from BLEND[0]: left wholly free, it came out
    below zero, which cannot be, on a real arm (19 Dec) and made the size 3 % too big."""

    def __init__(self, accel, gyro, t0, al, knot_s=None):
        from scipy.interpolate import BSpline
        knot_s = knot_s or KNOT_S
        self.al, self.G = al, V.Gyro(gyro, al['bg'], t0)
        self.ta = (accel[:, 0] - t0) * 1e-9
        h = float(np.median(np.diff(self.ta)))
        turn = al['A'] * self.G.at(self.ta)

        def once(y):
            return np.vstack([np.zeros(3), np.cumsum((y[1:] + y[:-1]) / 2, 0)]) * h

        def twice(y):
            return once(once(y - y.mean(0)))
        f = turn.apply(accel[:, 1:4])
        a, b = self.ta[0], self.ta[-1]
        kn = np.r_[[a] * 3, np.linspace(a, b, max(1, int(np.ceil((b - a) / knot_s))) + 1), [b] * 3]
        self.nb = len(kn) - 4
        self.B = [BSpline(kn, np.eye(self.nb)[j], 3, extrapolate=True) for j in range(self.nb)]
        self.n = 9 + 3 * self.nb
        Q = np.linalg.qr(np.stack([b(self.ta) for b in self.B], 1))[0]

        def quick(y):  # (the spline's part taken out: the drift runs to metres)
            return y - Q @ (Q.T @ y)
        self.x, self.v = quick(twice(f)), quick(once(f - f.mean(0)))
        self.up, self.a = f.mean(0), f - f.mean(0)
        self.xb = [quick(twice(turn.apply(np.tile(e, (len(self.ta), 1))))) for e in np.eye(3)]

    def covers(self, t):
        ts = t + self.al['td']
        return (ts > self.ta[0] + 0.05) & (ts < self.ta[-1] - 0.05)

    def phi(self, t):
        ts = t + self.al['td']

        def at(y):
            return np.stack([np.interp(ts, self.ta, y[:, j]) for j in range(3)], 1)
        F = np.zeros((len(t), 3, self.n))
        F[:, :, 0], F[:, :, 1] = at(self.x) + BLEND[0] * at(self.a), at(self.v)
        F[:, :, 2:5] = (self.al['A'] * self.G.at(ts)).as_matrix()
        F[:, :, 5:8] = np.stack([at(y) for y in self.xb], 2)
        F[:, :, 8] = at(self.a)
        B = np.stack([b(ts) for b in self.B], 1)
        for j in range(3):
            F[:, j, 9 + j::3] = B
        return F

    def prior(self, lam):
        """Weights (1 / sd^2) of q's entries, all with mean 0."""
        return np.r_[1e-9, 1 / (lam * np.r_[0.02, V.LEVER_PRIOR[1], [0.1] * 3, BLEND[1]]) ** 2, np.full(3 * self.nb, 1e-9)]

    def fit(self, t, C, lam=None):
        F = self.phi(t)
        for _ in range(2):  # (the priors need the units)
            w = self.prior(lam or 1.0) * (PATH_SD * (lam or 1.0)) ** 2
            q = np.linalg.solve(np.einsum('nji,njk->ik', F, F) + np.diag(w), np.einsum('nji,nj->i', F, C))
            lam = abs(q[0])
        return q


def _observations(ims):
    """(picture index, point id, xy) of every sighting of a point in the pictures ims, in their order and each
    picture's own: the same lists as a loop over every keypoint, 2.7 times faster (the keypoints without a point, two
    thirds of them, not visited)."""
    I, P, UV = [], [], []
    for i, im in enumerate(ims):
        idx, pts = im.get_observation_point2D_idxs(), im.points2D
        I += [i] * len(idx)
        for j in idx:
            q = pts[j]
            P.append(q.point3D_id)
            UV.append(q.xy)
    return np.array(I, dtype=int), P, np.array(UV)


def solve(rec, gyro, t0, times, readout, log=print, iters=25, loss=1.5, focal_sd=FOCAL_SD, readout_sd=None,
          max_points=20000, zoom=None, accel=None, limb=None, fast=None, memo=None, drop=None, zoom_sd=ZOOM_SD,
          lens_sd=LENS_SD, spots=None):
    """Bundle adjustment of rec (pycolmap, one RADIAL or OPENCV lens; its poses and points are replaced) with the
    gyro's turns and a free lens shift per picture. times: {picture: middle of its exposure, s since t0}; readout: s
    from the first to the last sensor row (portrait pictures: the rows run from the right edge to the left), a start for
    the solve. focal_sd, readout_sd: how far the focal length (share; 0: fixed) and the readout (s) may move. zoom: from
    zooms(). accel: the accelerometer's log; with it the positions follow the sensors and al['path'] has the size: lam
    (model units per metre), lam_sd, gravity (world, unit, down), ... limb: the ids of the points on or near the limb
    (near_limb): they may wander together against the room, as much as the pictures ask for. A living arm held in the
    air swayed along with the phone's wave (19 Dec: the size came out 12 % too big with the arm taken for still); a
    printed hand does not and then holds the cameras as well as the room does. The cameras are solved on the max_points points
    seen in the most pictures, the rest of the points placed on them at the end.
    fast: the loop in Rust (fastsolve; by default when it is built), the same steps as the numpy loop here.
    drop: ids of points left out altogether (on_limb: neither the room, which stands still, nor the limb).
    spots: the limb's own spots followed from photo to photo (limbspots.find, .place): more points on the limb. They start
    as if it had not moved, up to 10 cm off: SPOTS is by how much they may miss, step by step, and still pull at it.
    memo: a dict kept between two solves of the same starting model (the limb then free to move: walkscan.vi_poses):
    the sightings and the gyro's alignment, which depend on nothing else, worked out by the first and taken by the
    second (the same numbers; 0.5 s of the second's 3.8, 22 Dec).
    Returns (al, {picture: (dx, dy) px}): the alignment and the shifts."""
    if fast is None:
        from . import fastsolve
        if fastsolve.available():
            try:
                return solve(rec, gyro, t0, times, readout, log, iters, loss, focal_sd, readout_sd, max_points, zoom,
                             accel, limb, fast=True, memo=memo, drop=drop, zoom_sd=zoom_sd, lens_sd=lens_sd,
                             spots=spots)
            except fastsolve.Failed as ex:
                log(f'[shift] the fast solve failed ({ex}), the numpy one instead')
        fast = False
    cam = next(iter(rec.cameras.values()))
    p = np.array(cam.params, float)
    f, pp, k = (p[0], p[2:4], p[4:6].copy()) if cam.model.name == 'OPENCV' else (p[0], p[1:3], p[3:5].copy())
    ims = sorted((im for im in rec.images.values() if im.has_pose and im.name in times), key=lambda im: times[im.name])
    N = len(ims)
    tc = np.array([times[im.name] for im in ims])
    R0 = np.array([im.cam_from_world().rotation.matrix().T for im in ims])
    C = np.array([im.cam_from_world().inverse().translation for im in ims])
    C0 = C.copy()
    names = [im.name for im in ims]
    if memo is not None and memo.get('names') != names:
        memo.clear()
    if memo is not None and 'obs' in memo:
        I, P, UV = (a.copy() for a in memo['obs'])
    else:
        I, P, UV = _observations(ims)
        if memo is not None:
            memo['names'], memo['obs'] = names, (I.copy(), list(P), UV.copy())
    if drop:
        keep = ~np.isin(np.asarray(P, dtype=np.int64), np.fromiter(drop, np.int64, len(drop)))
        I, P, UV = I[keep], np.asarray(P, dtype=np.int64)[keep], UV[keep]
    pid, P = np.unique(P, return_inverse=True)
    keep = np.bincount(P)[P] >= 2
    I, P, UV = I[keep], P[keep], UV[keep]
    pid, P = pid[np.unique(P)], np.unique(P, return_inverse=True)[1]
    X = np.array([rec.points3D[int(q)].xyz for q in pid])
    every = (I, P, UV, X)
    if len(X) > max_points:
        seen = np.bincount(P)
        top = np.zeros(len(X), bool)
        top[np.argsort(-seen, kind='stable')[:max_points]] = True
        for i in range(N):  # and every picture keeps its own 60 best
            q = P[I == i]
            top[q[np.argsort(-seen[q], kind='stable')[:60]]] = True
        sel = top[P]
        I, UV, X, P = I[sel], UV[sel], X[top], (np.cumsum(top) - 1)[P[sel]]
    M0 = len(X)
    ids = pid if len(every[3]) == M0 else pid[top]
    on = np.isin(ids, list(limb)) if limb and accel is not None else np.zeros(M0, bool)  # (points that go with the limb)
    if spots is not None:
        at = {im.name: i for i, im in enumerate(ims)}
        i = np.array([at.get(q, -1) for q in spots['names']])[spots['I']]
        k_ = i >= 0
        I, P, UV = np.r_[I, i[k_]], np.r_[P, M0 + spots['P'][k_]], np.r_[UV, spots['UV'][k_]]
        X, on = np.r_[X, spots['X']], np.r_[on, np.ones(len(spots['X']), bool)]
        ids = np.r_[ids, FIRST_SPOT + np.arange(len(spots['X']))]
    n, M = len(I), len(X)
    soft = np.full(M, float(loss))  # (px: a point's miss from where on it counts less and less)

    def softly(it):
        if spots is not None:
            soft[M0:] = max(loss, SPOTS[min(it, len(SPOTS) - 1)])
    softly(0)
    sway = on.any() and not on.all()
    zm = np.array([(zoom or {}).get(im.name, 1.0) for im in ims])
    row = 0.5 - (UV[:, 0] + 0.5) / cam.width  # (portrait: the rows run along x)
    tg = (gyro[:, 0] - t0) * 1e-9
    logged = (tc > tg[0] + 0.1) & (tc < tg[-1] - 0.1)
    if logged.sum() < 10:
        raise RuntimeError('The size could not be measured: the motion recording does not cover the pictures. Scan again.')
    if memo is not None and 'align' in memo:
        al = copy.deepcopy(memo['align'])
    else:
        al = align(gyro, t0, tc[logged], R0[logged])
        if memo is not None:
            memo['align'] = copy.deepcopy(al)
    turn_sd = np.where(logged, TURN_SD, np.radians(60))[:, None]  # (a picture outside the motion log turns freely)
    U = np.zeros((N, 6))  # the limb's own movement at each picture (shift, turn)
    mid = np.median(X[on], axis=0) if sway else np.zeros(3)
    # an arm has weight: what it does between three pictures is judged by its change of speed, so it can drift and be put
    # in place but hardly copy a quick wave of the phone (judged by its movement alone it did, and the size came out 6 % off)
    gap = np.maximum(np.diff(tc), 0.01)
    Dw = np.zeros((N - 2, N))
    j = np.arange(N - 2)
    keeps = np.exp(-(gap[:-1] + gap[1:]) / 2 / SWAY_KEEPS)  # (and it comes to rest again)
    Dw[j, j], Dw[j, j + 1], Dw[j, j + 2] = keeps / gap[:-1], -keeps / gap[:-1] - 1 / gap[1:], 1 / gap[1:]
    span = (gap[:-1] + gap[1:]) / 3  # (its variance per unit of push)
    q_sway = np.full(N - 2, SWAY[1])  # how hard it is pushed about at each picture
    near = np.exp(-0.5 * ((tc[1:-1, None] - tc[1:-1]) / SWAY_S) ** 2) * span  # (what one moment says about another)
    near /= near.sum(1, keepdims=True)
    S, D, slide, g, k = np.zeros((N, 2)), np.zeros((N, 3)), np.zeros((N, 2)), np.zeros(7), np.r_[k, 0.0, readout, 0.0, 0.0, 0.0, 0.0]  # lens shifts, turns off the gyro, lens speeds (px/s), (axes, bias, td), (k1, k2, log focal change, readout, k3, k4, middle x, y)
    Z = np.zeros(N)  # (each picture's zoom off what zoom says, its log)
    D[~logged] = (_turns(al, gyro, t0, tc[~logged]).inv() * Ro.from_matrix(R0[~logged])).as_rotvec() if (~logged).any() else 0
    step = np.r_[[1e-4] * 3, [1e-5] * 3, 1e-4]
    prior = np.r_[[np.radians(3)] * 3, [0.01] * 3, 0.05]

    def turned(g, t):
        a = dict(al, Rdc=(Ro.from_rotvec(g[:3]) * Ro.from_matrix(al['Rdc'])).as_matrix(), bg=al['bg'] + g[3:6], td=al['td'] + g[6])
        return _turns(a, gyro, t0, t), a

    def moved(X, I, P, on, U):
        """The points as they were at their pictures: those on the limb gone with it."""
        Y, k = X[P], on[P]
        if sway:
            Y[k] = np.einsum('nij,nj->ni', Ro.from_rotvec(U[:, 3:] / arm).as_matrix()[I[k]], Y[k] - mid) + mid + U[I[k], :3]
        return Y

    S0, SW, drags = np.zeros((N, 2)), np.full((N, 2), 1 / (SHIFT_SD * f) ** 2), [None, None]  # (where the stabiliser is expected)

    def dragged(g, k, S):
        """The stabiliser's place as the turns alone would have it, fitted to what the pictures now say (S). Halfway
        between its stops is its middle: what S has of that goes to the lens's middle (k; both changed in place). (With
        S taken to be zero on average, the walk's one long turn, the lens at one stop all the way, drew it 25 px off.)"""
        a = turned(g, tc)[1]
        v = (gyro[:, 1:4] - a['bg']) @ a['Rdc'] * f * np.exp(k[2])
        at = tc + a['td']
        i = np.argsort(at, kind='stable')
        i = i[logged[i]]
        q = (tg > at[i[0]] - 0.05) & (tg < at[i[-1]] + 0.05)
        for ax, w in ((0, v[:, 1]), (1, -v[:, 0])):
            r = lens_path(tg[q], w[q], at[i], S[i, ax], f, start=drags[ax] and drags[ax]['params'], fast=bool(fast))
            S[:, ax] -= r['mid']
            k[6 + ax] += r['mid']
            r['params'][[0, 3, 4, 5]] -= r['mid']
            drags[ax] = r
            S0[i, ax] = r['at'] - r['mid']
            SW[i, ax] = np.minimum(r['w'], 1 / (SHIFT_LEAST * f) ** 2)

    def cost(C, X, S, D, slide, g, k, th, U, Z, vel):
        rho = None
        dt = k[3] * row
        T, _ = turned(g, tc[I] + dt)
        Rm = (T * Ro.from_rotvec(D[I])).as_matrix()
        Xc = np.einsum('nji,nj->ni', Rm, moved(X, I, P, on, U) - C[I] - dt[:, None] * vel[I])
        front = Xc[:, 2] > 1e-6  # (a point behind a camera: a fixed miss without a pull, not a NaN in everything)
        x = Xc[:, :2] / np.where(front, Xc[:, 2], np.inf)[:, None]
        xd, Jd, r2 = _distort(x, k)
        e = np.where(front[:, None], (f * np.exp(k[2] + Z[I]) * zm[I])[:, None] * xd + pp + k[6:8] + S[I] + dt[:, None] * slide[I] - UV, 1e3)
        q = (e ** 2).sum(1) / soft[P] ** 2
        if path:
            rho = np.where(held[:, None], C - np.einsum('nij,j->ni', Phi, th), 0)
        c = loss ** 2 * np.log1p(q).sum() + ((S - S0) ** 2 * SW).sum() + ((D / turn_sd) ** 2).sum() + ((slide / (SLIDE_SD * f)) ** 2).sum() + ((Z / zoom_sd) ** 2).sum() + ((g / prior) ** 2).sum() + (k[2] / fsd) ** 2 + ((k[3] - readout) / rsd) ** 2 + ((k[4:6] / lens_sd) ** 2).sum() + ((k[6:8] / (MID_SD * f)) ** 2).sum()
        if path:
            c += (rho ** 2).sum() * wp + (th ** 2 * wq).sum()
        if sway:
            c += ((Dw @ U) ** 2 * wander[0][:, None]).sum() + (U ** 2).sum() * wander[1]
        return c, e, (loss / soft[P]) ** 2 / (1 + q), T, Rm, Xc, x, Jd, r2, rho

    fsd, rsd = max(focal_sd, 1e-7), READOUT_SD if readout_sd is None else max(readout_sd, 1e-9)
    path, held, Phi, th, wp, wq, tdp = None, None, None, np.zeros(0), 0, 0, 0.0

    def follow(g, C):
        """The sensors' path for the present alignment, fitted to the present positions, and the speeds along it."""
        nonlocal path, held, Phi, th, wp, wq, tdp
        a = turned(g, tc)[1]
        if path is not None:
            tdp += th[1] / th[0]
        path = _Path(accel, gyro, t0, dict(a, td=a['td'] + tdp))
        held, Phi = path.covers(tc), path.phi(tc)
        th = path.fit(tc[held], C[held])
        al['blend'] = BLEND[0] + th[8] / th[0]
        wp, wq = 1 / (PATH_SD * th[0]) ** 2, path.prior(th[0])
        v = _speeds(tc, C)
        h = 0.002
        v[held] = np.einsum('nij,j->ni', path.phi(tc[held] + h) - path.phi(tc[held] - h), th) / (2 * h)
        return v

    mu, vel = 1e-4, _speeds(tc, C) if accel is None else follow(g, C)
    nt = len(th)
    n0 = NL * N + NG + nt                # (the limb's movement comes last)
    nc = n0 + (6 * N if sway else 0)
    arm = SWAY_ARM * th[0] if sway else 1.0

    def wandering():  # (weights: of its changes of speed, and 1 m about the limb's place so that it has one)
        return (1 / ((q_sway * th[0]) ** 2 * span), 1 / th[0] ** 2) if sway else (0, 0)
    wander = wandering()
    want = [NL * N + 9] + ([NL * N + NG] if path else [])  # (the doubt about the focal length and the size)
    if fast:
        from . import fastsolve
        F = fastsolve.Solver(I=I, P=P, UV=UV, row=row, tc=tc, zm=zm, turn_sd=turn_sd, on=on, gyro_t=tg, gyro_w=gyro[:, 1:4],
                             A=al['A'].as_quat(), Rdc=Ro.from_matrix(al['Rdc']).as_quat(), bg=al['bg'], td=al['td'], f=f,
                             pp=pp, loss=loss, readout=readout, fsd=fsd, rsd=rsd,
                             slide_sd=SLIDE_SD * f, zoom_sd=zoom_sd, lens_sd=lens_sd, mid_sd=MID_SD * f, step=step, prior=prior, C=C, X=X, S=S, D=D, slide=slide, Z=Z, g=g, k=k,
                             S0=S0, SW=SW,
                             th=th, U=U, vel=vel, mu=mu, sway=sway, Dw=Dw, span=span, near=near, mid=mid, arm=arm,
                             sway_lims=SWAY, q_sway=q_sway, wander=wander, soft=soft)
        if path:
            F.path(held, Phi, wp, wq, al.get('blend'))
        first = float(np.median(np.linalg.norm(F.cost()[1], axis=1)))
        trace = os.environ.get('LIMBSCAN_SOLVE_TRACE') == '1'
        for it in range(iters):
            softly(it)
            F.soft[:] = soft
            done, c0, c1 = F.step()
            if trace:
                log(f'[shift] step {it}: cost {c0:.6g} -> {c1:.6g}, units/m {F.th[0] if len(F.th) else 0:.6f}, '
                    f'focal {f * np.exp(F.k[2]):.2f}, readout {1000 * F.k[3]:.3f} ms, mu {F.mu[0]:.2g}')
            if not done:
                break
            gain = (c0 - c1) / c0
            if it in (3, 8, 14):
                C, g, th = F.C.copy(), F.g.copy(), F.th.copy()
                F.vel[:] = _speeds(tc, C) if accel is None else follow(g, C)
                if path:
                    F.th[:] = th
                    F.path(held, Phi, wp, wq, al.get('blend'))
                dragged(g, F.k, F.S)
                F.expect(S0, SW)
            if sway and it >= 4:
                F.em()
            if it > 15 and gain < (1e-6 if spots is None else 1e-5):
                break
        C, X, S, D, slide, g, k, th, U, Z, vel = (a.copy() for a in (F.C, F.X, F.S, F.D, F.slide, F.g, F.k, F.th, F.U, F.Z, F.vel))
        q_sway = F.q_sway.copy()
        c, e, rho = F.cost()
        cur = (c, e) + (None,) * 7 + (rho if path else None,)
        var = F.variances(want)
        del F
    else:
        cur = cost(C, X, S, D, slide, g, k, th, U, Z, vel)
        first = float(np.median(np.linalg.norm(cur[1], axis=1)))
    for it in range(0 if fast else iters):
        if spots is not None:
            softly(it)
            cur = cost(C, X, S, D, slide, g, k, th, U, Z, vel)
        c0, e, w, T, Rm, Xc, x, Jd, r2, rho = cur
        z = np.where(Xc[:, 2] > 1e-6, Xc[:, 2], np.inf)
        Jx = np.zeros((n, 2, 3))
        Jx[:, 0, 0] = Jx[:, 1, 1] = 1 / z
        Jx[:, :, 2] = -x / z[:, None]
        ff = (f * np.exp(k[2] + Z[I]) * zm[I])[:, None]
        Jx = ff[:, :, None] * np.einsum('nij,njk->nik', Jd, Jx)  # pixels per camera-frame point
        JX = np.einsum('nij,nkj->nik', Jx, Rm)      # ... per world point (and minus that per camera centre)
        sk = np.zeros((n, 3, 3))
        sk[:, 0, 1], sk[:, 0, 2], sk[:, 1, 2] = -Xc[:, 2], Xc[:, 1], -Xc[:, 0]
        sk -= sk.transpose(0, 2, 1)
        JD = np.einsum('nij,njk->nik', Jx, sk)
        Jg = np.zeros((n, 2, NG))
        dt = k[3] * row
        Rd = Ro.from_rotvec(D)
        back = (turned(g, tc)[0] * Rd).inv()  # (how the turns change: once per picture, not per point, which took half the time)
        for j in range(7):
            h = g.copy(); h[j] += step[j]
            d = (back * turned(h, tc)[0] * Rd).as_rotvec() / step[j]
            Jg[:, :, j] = np.einsum('nij,nj->ni', JD, d[I])
        d = (back * turned(g, tc + 1e-4)[0] * Rd).as_rotvec() / 1e-4
        Jg[:, :, 10] = np.einsum('nij,nj->ni', JD, d[I] * row[:, None]) + row[:, None] * (slide[I] - np.einsum('nij,nj->ni', JX, vel[I]))
        Jg[:, :, 7], Jg[:, :, 8] = ff * x * r2[:, None], ff * x * (r2 ** 2)[:, None]
        Jg[:, :, 9] = ff * _distort(x, k)[0]
        Jg[:, :, 11], Jg[:, :, 12] = ff * x * (r2 ** 3)[:, None], ff * x * (r2 ** 4)[:, None]
        Jg[:, 0, 13] = Jg[:, 1, 14] = 1
        JP = JX  # (per point where it is on the limb)
        if sway:
            Rl = Ro.from_rotvec(U[:, 3:] / arm).as_matrix()[I]
            y = np.einsum('nij,nj->ni', Rl, X[P] - mid)
            Js = np.concatenate([JX, np.einsum('nij,njk->nik', np.cross(y[:, None], JX), left_turn(U[:, 3:] / arm)[I]) / arm], 2)
            JP = np.where(on[P][:, None, None], np.einsum('nij,njk->nik', JX, Rl), JX)
        Jc = np.concatenate([-JX, np.tile(np.eye(2), (n, 1, 1)), JD, dt[:, None, None] * np.eye(2), Jg[:, :, 9:10], Jg]
                            + ([Js * on[P][:, None, None]] if sway else []), 2)
        sw = np.sqrt(w)[:, None]
        col = np.concatenate([NL * I[:, None] + np.arange(NL), np.tile(NL * N + np.arange(NG), (n, 1))] + ([n0 + 6 * I[:, None] + np.arange(6)] if sway else []), 1)
        rows = np.repeat(np.arange(2 * n), col.shape[1])
        A = sp.csr_matrix(((Jc * sw[:, :, None]).ravel(), (rows, np.repeat(col, 2, 0).ravel())), (2 * n, nc))
        B = sp.csr_matrix(((JP * sw[:, :, None]).ravel(), (np.repeat(np.arange(2 * n), 3), np.repeat(3 * P[:, None] + np.arange(3), 2, 0).ravel())), (2 * n, 3 * M))
        r = (e * sw).ravel()
        pr = np.zeros((N, NL)); pv = np.zeros((N, NL))
        pr[:, 3:5], pr[:, 5:8], pr[:, 8:10], pr[:, 10] = SW, 1 / turn_sd ** 2, 1 / (SLIDE_SD * f) ** 2, 1 / zoom_sd ** 2
        pv[:, 3:5], pv[:, 5:8], pv[:, 8:10], pv[:, 10] = S - S0, D, slide, Z
        pr, pv = np.r_[pr.ravel(), 1 / prior ** 2, 1e-6, 1e-6, 1 / fsd ** 2, 1 / rsd ** 2, np.full(2, 1 / lens_sd ** 2), np.full(2, 1 / (MID_SD * f) ** 2), np.ones(nt) * wq, np.zeros(nc - n0)], np.r_[pv.ravel(), g, 0, 0, k[2], k[3] - readout, k[4:8], th, np.zeros(nc - n0)]
        H = np.asarray((A.T @ A).todense()) + np.diag(pr)
        bc = -(A.T @ r) - pr * pv
        if path:
            th_ = slice(NL * N + NG, n0)
            ci = (NL * np.arange(N)[:, None] + np.arange(3))[held]
            H[ci.ravel(), ci.ravel()] += wp
            H[ci.ravel(), th_] -= wp * Phi[held].reshape(-1, nt)
            H[th_, ci.ravel()] -= wp * Phi[held].reshape(-1, nt).T
            H[th_, th_] += wp * np.einsum('nji,njk->ik', Phi[held], Phi[held])
            bc[ci.ravel()] -= wp * rho[held].ravel()
            bc[th_] += wp * np.einsum('nji,nj->i', Phi[held], rho[held])
        if sway:
            Lw = Dw.T @ (wander[0][:, None] * Dw) + wander[1] * np.eye(N)
            H[n0:, n0:] += np.kron(Lw, np.eye(6))
            bc[n0:] -= (Lw @ U).ravel()
        Bb = JP * sw[:, :, None]
        Hp = np.zeros((M, 3, 3)); np.add.at(Hp, P, np.einsum('nji,njk->nik', Bb, Bb))
        bp = -(B.T @ r)
        W = (A.T @ B).tocsr()
        done = False
        for _ in range(8):
            Hi = np.linalg.inv(Hp + (mu * np.trace(Hp, axis1=1, axis2=2)[:, None, None] / 3 + 1e-12) * np.eye(3))
            Hi = sp.bsr_matrix((Hi, np.arange(M), np.arange(M + 1)), (3 * M, 3 * M)).tocsr()
            WH = W @ Hi
            Sr = H + mu * np.diag(np.diag(H)) - np.asarray((WH @ W.T).todense())
            dc = np.linalg.solve(Sr, bc - WH @ bp)
            dp = (Hi @ (bp - W.T @ dc)).reshape(M, 3)
            q = dc[:NL * N].reshape(N, NL)
            new = (C + q[:, :3], X + dp, S + q[:, 3:5], (Ro.from_rotvec(D) * Ro.from_rotvec(q[:, 5:8])).as_rotvec(), slide + q[:, 8:10],
                   g + dc[NL * N:NL * N + 7], k + dc[NL * N + 7:NL * N + NG], th + dc[NL * N + NG:n0],
                   U + dc[n0:].reshape(N, 6) if sway else U, Z + q[:, 10])
            t = cost(*new, vel)
            if t[0] < c0:  # (the damping as limbsolve's: a still limb /2 x3, a moving one /5 x8; see mu_down there)
                mu, done = max(mu / (5 if sway else 2), 1e-9), True
                break
            mu *= 8 if sway else 3
        if not done:
            break
        C, X, S, D, slide, g, k, th, U, Z = new
        gain = (c0 - t[0]) / c0
        if it in (3, 8, 14):  # the speeds (for the readout) from the better path
            vel = _speeds(tc, C) if accel is None else follow(g, C)
            dragged(g, k, S)
            t = cost(C, X, S, D, slide, g, k, th, U, Z, vel)
        if sway and it >= 4:  # how much the limb wanders at each moment, from its movement and what is not known of it (EM)
            E = np.linalg.inv(Sr)[n0:, n0:].reshape(N, 6, N, 6)
            v = np.stack([np.einsum('ni,ij,nj->n', Dw, E[:, a, :, a], Dw, optimize=True) for a in range(6)], 1)
            q_sway = np.clip(np.sqrt(near @ (((Dw @ U) ** 2 + v) / span[:, None]).mean(1)) / th[0], *SWAY)
            wander = wandering()
            t = cost(C, X, S, D, slide, g, k, th, U, Z, vel)
        cur = t
        if it > 15 and gain < 1e-6:
            break
    miss = np.linalg.norm(cur[1], axis=1)
    seen = dict(pic=I, point=ids[P], cost=loss ** 2 * np.log1p((cur[1] ** 2).sum(1) / loss ** 2))  # (for moves)
    if not fast:
        u = np.zeros(nc)
        u[(NL * np.arange(N)[:, None] + np.arange(3)).ravel()] = (C - C.mean(0)).ravel() / ((C - C.mean(0)) ** 2).sum()
        inv = np.linalg.inv(Sr + 1e12 * np.outer(u, u))  # (the units held: free, they would count as doubt about the size)
        var = {j: inv[j, j] for j in want}
    f_sd = float(np.sqrt(var[NL * N + 9])) if focal_sd else 0.0
    zm = zm * np.exp(Z)
    # nothing in the solve holds the model's units and origin: put back, so that the other points still fit
    unit = float(np.sqrt(((C0 - C0.mean(0)) ** 2).sum() / ((C - C.mean(0)) ** 2).sum()))
    Cm = C.mean(0)
    X_spots = X[M0:].copy()
    X, vel, C, U = (X - C.mean(0)) * unit + C0.mean(0), vel * unit, (C - C.mean(0)) * unit + C0.mean(0), U * unit
    _, al = turned(g, tc)
    f, readout = f * float(np.exp(k[2])), float(k[3])
    mid, arm = (mid - Cm) * unit + C0.mean(0), arm * unit
    if len(every[3]) > M0:  # the other points, on the solved cameras
        I, P, UV, X1 = every
        X1[top] = X[:M0]
        on1 = np.isin(pid, list(limb)) if sway else np.zeros(len(X1), bool)
        dt = readout * (0.5 - (UV[:, 0] + 0.5) / cam.width)
        Rm = (_turns(al, gyro, t0, tc[I] + dt) * Ro.from_rotvec(D[I])).as_matrix()
        Cv = C[I] + dt[:, None] * vel[I]
        ray = (UV - pp - k[6:8] - S[I] - dt[:, None] * slide[I]) / (f * zm[I])[:, None]
        x = ray
        for _ in range(5):  # (the lens's distortion taken out)
            r2 = (x ** 2).sum(1)
            x = ray / (1 + r2 * (k[0] + r2 * (k[1] + r2 * (k[4] + r2 * k[5]))))[:, None]
        for _ in range(8):
            Xc = np.einsum('nji,nj->ni', Rm, moved(X1, I, P, on1, U) - Cv)
            z = np.where(Xc[:, 2] > 1e-6, Xc[:, 2], 1e9)
            e = f * (Xc[:, :2] / z[:, None] - x)
            J = np.zeros((len(P), 2, 3)); J[:, 0, 0] = J[:, 1, 1] = f / z; J[:, :, 2] = -f * Xc[:, :2] / z[:, None] ** 2
            J = np.einsum('nij,nkj->nik', J, Rm)
            if sway:
                J = np.where(on1[P][:, None, None], np.einsum('nij,njk->nik', J, Ro.from_rotvec(U[:, 3:] / arm).as_matrix()[I]), J)
            w = 1 / (1 + (e ** 2).sum(1) / loss ** 2)
            H, b = np.zeros((len(X1), 3, 3)), np.zeros((len(X1), 3))
            np.add.at(H, P, np.einsum('n,nji,njk->nik', w, J, J)); np.add.at(b, P, np.einsum('n,nji,nj->ni', w, J, e))
            H += (1e-6 * np.trace(H, axis1=1, axis2=2) + 1e-12)[:, None, None] * np.eye(3)
            X1 -= np.where(top[:, None], 0, np.linalg.solve(H, b[..., None])[..., 0])
        X = X1
    if spots is not None:
        al['spots_xyz'] = (X_spots - Cm) * unit + C0.mean(0)
    S = S + k[6:8]
    # back into the model: poses at the middle of the picture, the lens with the mean centre
    import pycolmap
    Rw = (_turns(al, gyro, t0, tc) * Ro.from_rotvec(D)).as_matrix()
    for i, im in enumerate(ims):
        rec.frames[im.frame_id].rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(Rw[i].T), -Rw[i].T @ C[i])
    for j, q in enumerate(pid):
        rec.points3D[int(q)].xyz = X[j]
    p = np.array(cam.params, float)
    k_mid = k[6:8].copy()
    fp, k, bend = _plain_lens(f, k, np.hypot(cam.width, cam.height) / 2 / f + 0.05)
    if cam.model.name == 'OPENCV':
        p[0], p[1], p[4:6] = fp, fp * p[1] / p[0], k
    else:
        p[0], p[3:5] = fp, k
    cam.params = p
    if path:  # the size: the model's units per metre
        lam, j = float(th[0]), NL * N + NG
        left = np.linalg.norm(cur[9][held], axis=1) / lam
        up = np.linalg.norm(path.up)
        rms = float(np.sqrt((left ** 2).mean() / 3))
        doubt = max(1.0, rms / PATH_SD)  # (a limb that sways while it is scanned: 1.3 mm on a real arm, 0.4 on a printed hand)
        al['path'] = dict(gravity=-path.up / up, g_read=float(up), lam=lam * unit, lam_sd=doubt * float(np.sqrt(var[j])) * unit, td=al['td'] + tdp + float(th[1] / lam), lever=th[2:5] / lam,
                          bias=-th[5:8] / lam, blend_ms=1000 * float(np.sqrt(2 * max(BLEND[0] + th[8] / lam, 0))), rms=rms, n=int(held.sum()))
        al['sway'] = dict(points=int(on.sum()), pace=q_sway, t=tc, names=[im.name for im in ims], mid=mid, shift=U[:, :3],
                          turn=U[:, 3:] / arm, move_mm=1000 * U[:, :3] / (lam * unit)) if sway else None
    al.update(focal=f, focal_sd=f_sd, readout=readout, left_deg=np.degrees(D[logged]).std(0),
              zoom={im.name: float(z) for im, z in zip(ims, zm)}, zoom_off=Z, stabiliser=drags, middle=k_mid, bend=bend, seen=seen)
    log(f'[shift] {N} pictures, {M} points solved with the gyro\'s turns and a free lens shift each: points miss '
        f'{np.median(miss):.2f} px (start {first:.2f}); lens shifts {np.round(S.std(0), 1).tolist()} px rms, up to '
        f'{np.abs(S).max():.0f}; time offset {1000 * al["td"]:+.1f} ms (all turns together said {1000 * al["td_all"]:+.1f})'
        + (f', focal length {f:.0f} px +-{100 * f_sd:.2f} %' if focal_sd else '') + f', rows read in {1000 * readout:.1f} ms; '
        f'zoom off the reported focus by {100 * Z.std():.2f} %, up to {100 * np.abs(Z).max():.1f}'
        + ('; lens where the gyro has it to ' + ' / '.join(f"{r['sd']:.1f}" for r in drags) + f' px, its middle {np.round(k_mid, 1).tolist()} px off the picture\'s' if drags[0] else ''))
    return al, {im.name: S[i] for i, im in enumerate(ims)}


def steady(image_dir, rec, shifts, zoom=None, bend=None, log=print):
    """The photos straightened: slid back to where they would be without the stabiliser, at one focus and with the plain
    lens rec's camera has now (the files in image_dir and rec's image points), so that this one lens fits all of them
    from here on. bend: al['bend'] of solve. A photo whose shift is more than a stabiliser can make was misplaced: it
    loses its pose. Returns dict(photos={name: [zoom, shift x, shift y]}, bend) for straighten: limbscan/early.py moves
    what it found on the photos as they came with it."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    cam = next(iter(rec.cameras.values()))
    f = cam.params[0]
    far = float(np.hypot(cam.width, cam.height))
    bend = dict(bend or dict(at=[0.0, 1.0, far], came=[0.0, 1.0, far]), middle=[float(cam.principal_point_x), float(cam.principal_point_y)])
    zoom = zoom or {}
    ims = [im for im in rec.images.values() if im.has_pose]
    for im in [im for im in ims if np.abs(shifts[im.name]).max() > 4 * SHIFT_SD * f]:
        log(f'[shift] {im.name}: its picture would be {np.abs(shifts[im.name]).max():.0f} px off, left out')
        rec.deregister_frame(im.frame_id)
        ims.remove(im)
    moves = {im.name: [float(zoom.get(im.name, 1.0)), *(float(v) for v in shifts[im.name])] for im in ims}
    grids = {}

    def one(im):
        p = str(Path(image_dir) / im.name)
        g = cv2.imread(p)
        size = g.shape[1], g.shape[0]
        if size not in grids:
            grids[size] = straight_grid(size, bend)
        cv2.imwrite(p, straighten(g, moves[im.name], grids[size], bend['middle']), [cv2.IMWRITE_JPEG_QUALITY, 97])

    # a thread per photo (each read, moved and written whole: the same files whatever the count): 29 photos of
    # 1920x1080 in 0.08 s instead of 0.12 with 8 threads (22 Dec)
    if ims:
        one(ims[0])  # (makes the grid)
    with ThreadPoolExecutor(max(8, min(len(ims), os.cpu_count() or 8))) as ex:
        list(ex.map(one, ims[1:]))
    for im in ims:
        for q, xy in zip(im.points2D, straighten_points([q.xy for q in im.points2D], moves[im.name], bend) if len(im.points2D) else []):
            q.xy = xy
    rec.update_point_3d_errors()
    return dict(photos=moves, bend=bend)
