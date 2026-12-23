"""Cameras of a few photos (4-8) taken far apart, from RoMa's dense limb matches (fvmatch.py) and the phone's poses.

The phone tracks the room, not the arm: between photos the arm turns 1.5-3 degrees and drifts 10-27 mm relative to
the room (people; 0.5 degrees on the fixed mold), which moves 5-6 outlines by 5-25 mm. So here the photos decide the
cameras and the phone gives only what the photos cannot: the overall size (its metric tracking) and placement.
  1. tracks: each photo's limb cells are followed through the warps to the neighbouring photos (both sides, up to
     MAX_HOP photos away), every hop checked both ways (A->B->A within 1.5 of the matcher's pixels). Against the
     full scans' cameras (22 people, 6 photos): with this check 90-95 % of the kept matches are within 2 px of their
     epipolar line (median 0.4-0.55 px), without it 50-85 %. Points seen in 3+ photos tie the camera distances
     together;
  2. start: per neighbouring pair the relative turn and direction from the essential matrix (known lens); a pair
     whose geometry is grossly off from the phone's (>12 degrees) matched the wrong thing and is not used. The
     cameras are built up from the best pair photo by photo (PnP on the points already placed: the 3-photo tracks
     keep the turns and step lengths consistent; chaining the pairs' own geometries left 1.6 degrees per step, no
     better than the phone, and the adjustment could not leave that start), then placed on the phone's cameras
     (rotation, size, shift);
  3. adjustment: cameras, points and the focal length together (robust reprojection error), the cameras only
     loosely tied to the phone's positions (POS_SIGMA) and turns (ROT_SIGMA), the focal to the reported lens;
  4. size: from the phone's steps between neighbouring photos (median), as the full pipeline's local AR scale.
"""
import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation as Ro

PX_SIGMA = 1.0          # px
POS_SIGMA = 30.0        # mm: camera position vs the phone's (arm sway + tracking error)
ROT_SIGMA = 20.0        # degrees: only keeps the solve tame; the photos decide the turns
FOCAL_SIGMA = 0.03      # the reported lens drifts 1286-1320 px between sessions (arscale.rotation_ratio)
CERT_MIN = 0.05         # RoMa certainty of a hop (RoMa's own sampling treats >0.05 as certain)
FB_PX = 1.5             # forward-backward error of a hop, in the matcher's pixels (crop side / 864)
ANCHOR_STEP = 4         # every 4th warp cell (of 288) of a photo starts a track
MAX_HOP = 2             # a track reaches up to 2 photos away on each side
GROSS_TURN_DEG = 12.0   # pair turn from the photos vs the phone's beyond this: the pair matched the wrong thing
GROSS_DIR_DEG = 35.0
MIN_PAIR_INLIERS = 200  # fewer consistent matches: the pair's own geometry is not used to start (52-72 matches gave
                        # 6-11 degree errors where the phone was within 1.5)
REL_ROT_SIGMA = 2.0     # degrees: each step's turn vs the phone's (arm turning between two photos; the phone's own
                        # step turns are within 1.7 degrees of the full scan's in the median, but up to 12)
REL_POS_SIGMA = 25.0    # mm: each step's displacement vs the phone's (10 mm: outline shift 8.1 mm median, 25: 6.8)
LOSS, LOSS_SCALE = 'huber', 3.0  # observations beyond 2.5-8 px are dropped between passes; Huber keeps the priors'
                                 # pull at large residuals (Cauchy let a wrong step's geometry silence them)
USE_REL = 1
STEP_SCALE = 1          # size from the median step between neighbouring photos (see the end of solve)


def _inside(mask, p):
    h, w = mask.shape
    ok = np.isfinite(p).all(1)
    u = np.full(len(p), -1)
    v = np.full(len(p), -1)
    u[ok] = np.round(p[ok, 0]).astype(int)
    v[ok] = np.round(p[ok, 1]).astype(int)
    ok &= (u >= 0) & (v >= 0) & (u < w) & (v < h)
    out = np.zeros(len(p), bool)
    out[ok] = mask[v[ok], u[ok]] > 0
    return out


def _hop(w, p, forward):
    """Follow pixels p of one photo through a pair's warp: (pixels in the other photo, ok)."""
    from .fvmatch import sample_warp
    if forward:
        src, dst, f, back, cert = w['box_a'], w['box_b'], w['ab'], w['ba'], w['c_a']
    else:
        src, dst, f, back, cert = w['box_b'], w['box_a'], w['ba'], w['ab'], w['c_b']
    q = sample_warp(f, src, p)
    c = sample_warp(cert, src, p)[:, 0]
    ok = np.isfinite(q).all(1)
    pb = np.full_like(q, np.nan)
    pb[ok] = sample_warp(back, dst, q[ok])
    side = max(dst[2] - dst[0], src[2] - src[0])
    fb = FB_PX * max(1.0, side / 864.0)
    with np.errstate(invalid='ignore'):
        ok &= np.isfinite(pb).all(1) & (c > CERT_MIN) & (np.linalg.norm(pb - p, axis=1) < fb)
    return q, ok


def build_tracks(warps, masks):
    """warps: {(a, a+1): fvmatch.match_pair(...)}, masks: limb cut-outs of the n photos (walk order).
    Returns (view index, track index, u, v) arrays of all observations."""
    from .fvmatch import grid_pixels
    n = len(masks)
    box = [None] * n
    for (a, b), w in warps.items():
        box[a], box[b] = w['box_a'], w['box_b']
    er = [cv2.erode((m > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) for m in masks]
    V, T, U = [], [], []
    nt = 0
    for i in range(n):
        if box[i] is None:
            continue
        s = ANCHOR_STEP
        g = grid_pixels(box[i])[s // 2::s, s // 2::s].reshape(-1, 2)
        g = g[_inside(er[i], g)]
        obs = {i: g}
        for d in (+1, -1):
            idx, p, j = np.arange(len(g)), g, i
            for _ in range(MAX_HOP):
                pair = (j, j + 1) if d > 0 else (j - 1, j)
                if pair not in warps or not len(idx):
                    break
                q, ok = _hop(warps[pair], p, d > 0)
                j += d
                ok &= _inside(er[j], q)
                idx, p = idx[ok], q[ok]
                full = np.full((len(g), 2), np.nan)
                full[idx] = p
                obs[j] = full
        seen = np.sum([np.isfinite(o[:, 0]) for o in obs.values()], 0)
        keep = np.where(seen >= 2)[0]
        tid = nt + np.arange(len(keep))
        for v, o in obs.items():
            ok = np.isfinite(o[keep, 0])
            V.append(np.full(ok.sum(), v))
            T.append(tid[ok])
            U.append(o[keep][ok])
        nt += len(keep)
    if not V:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))
    return np.concatenate(V), np.concatenate(T), np.concatenate(U)


def _angle(u, v):
    return math.degrees(math.acos(float(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def pair_geometry(pa, pb, K, Ra, Ca, Rb, Cb):
    """Relative pose of photo b to photo a from their matches: (R_ab, unit t_ab, inliers, turn vs phone, direction
    vs phone) with x_b = R_ab x_a + t_ab; R_ab None when there is too little to go on."""
    if len(pa) < 40:
        return None, None, 0, None, None
    E, inl = cv2.findEssentialMat(pa, pb, K, method=cv2.USAC_MAGSAC, prob=0.9999, threshold=1.0, maxIters=20000)
    if E is None or inl is None:
        return None, None, 0, None, None
    E = E[:3]
    n_in, R, t, _ = cv2.recoverPose(E, pa, pb, K, mask=inl.copy())
    t = t.ravel()
    turn = math.degrees(Ro.from_matrix(R @ (Rb @ Ra.T).T).magnitude())
    direction = _angle(t, Rb @ (Ca - Cb))
    return R, t, int(n_in), turn, direction


def triangulate(Rs, Cs, K, vi, ti, uv, nt):
    """Linear (DLT) point of every track from its observations."""
    A = np.zeros((nt, 3, 3))
    b = np.zeros((nt, 3))
    # least squares on the normalised rays: minimise the distance to every viewing ray
    for v in np.unique(vi):
        k = vi == v
        x = np.c_[uv[k], np.ones(k.sum())] @ np.linalg.inv(K).T
        d = x @ Rs[v]  # ray directions in the world
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        M = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
        np.add.at(A, ti[k], M)
        np.add.at(b, ti[k], M @ Cs[v])
    X = np.full((nt, 3), np.nan)
    ok = np.abs(np.linalg.det(A)) > 1e-9
    X[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    return X


def project(R, C, K, X, f=1.0):
    Xc = np.einsum('nij,nj->ni', R, X - C)
    z = Xc[:, 2]
    zz = np.maximum(z, 1e-3)
    return np.c_[K[0, 0] * f * Xc[:, 0] / zz + K[0, 2], K[1, 1] * f * Xc[:, 1] / zz + K[1, 2]], z


def adjust(K, R0, C0, R_init, C_init, vi, ti, uv, X0, fit_focal=True, f_init=1.0, pos_sigma=None, rot_sigma=None,
           max_nfev=100, rel=False, return_cost=False):
    """Cameras (R world->camera, C centres), points and the focal scale together. vi/ti/uv: observations."""
    n, m = len(R0), len(X0)
    nobs = len(vi)
    R_init = np.asarray(R_init)
    pos_sigma = POS_SIGMA if pos_sigma is None else pos_sigma
    rot_sigma = ROT_SIGMA if rot_sigma is None else rot_sigma
    steps = np.array([(i, i + 1) for i in range(n - 1)]).reshape(-1, 2)
    Rs0 = np.array([R0[b] @ R0[a].T for a, b in steps]).reshape(-1, 3, 3)
    d0 = np.array([R0[a] @ (C0[b] - C0[a]) for a, b in steps]).reshape(-1, 3)

    def unpack(x):
        R = Ro.from_rotvec(x[:3 * n].reshape(n, 3)).as_matrix() @ R_init
        C = x[3 * n:6 * n].reshape(n, 3)
        f = math.exp(x[6 * n])
        X = x[6 * n + 1:].reshape(m, 3)
        return R, C, f, X

    def res(x):
        R, C, f, X = unpack(x)
        p, _ = project(R[vi], C[vi], K, X[ti], f)
        r_px = (p - uv).ravel() / PX_SIGMA
        r_rot = Ro.from_matrix(R @ np.transpose(R0, (0, 2, 1))).as_rotvec().ravel() / math.radians(rot_sigma)
        r_pos = (C - C0).ravel() / pos_sigma
        r_f = [x[6 * n] / FOCAL_SIGMA] if fit_focal else [x[6 * n] * 1e3]
        if not rel:
            return np.r_[r_px, r_rot, r_pos, r_f]
        a, b = steps[:, 0], steps[:, 1]
        Rs = R[b] @ np.transpose(R[a], (0, 2, 1))
        r_rr = Ro.from_matrix(Rs @ np.transpose(Rs0, (0, 2, 1))).as_rotvec().ravel() / math.radians(REL_ROT_SIGMA)
        d = np.einsum('nij,nj->ni', R[a], C[b] - C[a])
        r_rp = (d - d0).ravel() / REL_POS_SIGMA
        return np.r_[r_px, r_rot, r_pos, r_f, r_rr, r_rp]

    rows, cols = [], []
    o = np.arange(nobs)
    for k in range(2):
        r = 2 * o + k
        for d in range(3):
            rows += [r, r, r]
            cols += [3 * vi + d, 3 * n + 3 * vi + d, 6 * n + 1 + 3 * ti + d]
        rows.append(r)
        cols.append(np.full(nobs, 6 * n))
    base = 2 * nobs
    for i in range(n):
        for d in range(3):
            for e in range(3):  # rotation prior row (i, d) depends on all of camera i's rotation parameters
                rows.append(np.array([base + 3 * i + d]))
                cols.append(np.array([3 * i + e]))
            rows.append(np.array([base + 3 * n + 3 * i + d]))
            cols.append(np.array([3 * n + 3 * i + d]))
    rows.append(np.array([base + 6 * n]))
    cols.append(np.array([6 * n]))
    nres = base + 6 * n + 1
    if rel:
        for k, (a, b) in enumerate(steps):
            for d in range(3):
                for e in range(3):
                    rows += [np.array([nres + 3 * k + d])] * 2
                    cols += [np.array([3 * a + e]), np.array([3 * b + e])]
                    r = nres + 3 * len(steps) + 3 * k + d
                    rows += [np.array([r])] * 4
                    cols += [np.array([3 * a + e]), np.array([3 * n + 3 * a + e]), np.array([3 * n + 3 * b + e]),
                             np.array([3 * b + e])]
        nres += 6 * len(steps)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    J = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(nres, 6 * n + 1 + 3 * m)).tocsr()
    J.data[:] = 1
    x0 = np.r_[np.zeros(3 * n), np.asarray(C_init).ravel(), math.log(f_init), X0.ravel()]
    sol = least_squares(res, x0, jac_sparsity=J, loss=LOSS, f_scale=LOSS_SCALE, x_scale='jac', method='trf',
                        max_nfev=max_nfev, tr_solver='lsmr')
    R, C, f, X = unpack(sol.x)
    p, z = project(R[vi], C[vi], K, X[ti], f)
    e = np.linalg.norm(p - uv, axis=1)
    e[z <= 0] = np.inf
    if return_cost:
        return R, C, f, X, e, float(sol.cost)
    return R, C, f, X, e


def _relative(geo, R0, C0, a, b):
    """Pose of photo b relative to photo a (x_b = R x_a + t, |t| = 1): the photos' own when the pair passed, else the
    phone's."""
    if (a, b) in geo:
        return geo[(a, b)][:2]
    if (b, a) in geo:
        R, t = geo[(b, a)][:2]
        return R.T, -R.T @ t
    R = R0[b] @ R0[a].T
    t = R0[b] @ (C0[a] - C0[b])
    return R, t / np.linalg.norm(t)


def _similarity(R, C, R0, C0):
    """(Q, s, c): the phone's frame from the solve's, x_phone = s Q x + c (rotation from the cameras' orientations,
    an arc of 4-8 centres alone fixes it poorly; size and shift from the centres)."""
    n = len(R)
    Q = Ro.from_matrix(np.array([R0[i].T @ R[i] for i in range(n)])).mean().as_matrix()
    A = C @ Q.T
    a0, g0 = A.mean(0), C0.mean(0)
    s = float(np.sum((A - a0) * (C0 - g0)) / np.sum((A - a0) ** 2))
    return Q, s, g0 - s * a0


def _retriangulate(R, C, K, vi, ti, uv, nt, views, thr=4.0):
    """Points of the tracks seen at least twice by the given cameras; an observation more than thr px off is left
    out and the point solved again. Returns (X (nt, 3) NaN where unknown, usable observation mask)."""
    use = np.isin(vi, views)
    for _ in range(2):
        cnt = np.bincount(ti[use], minlength=nt)
        k = use & (cnt[ti] >= 2)
        X = triangulate(R, C, K, vi[k], ti[k], uv[k], nt)
        X[cnt < 2] = np.nan
        p, z = project(R[vi], C[vi], K, np.nan_to_num(X[ti]))
        e = np.linalg.norm(p - uv, axis=1)
        bad = (z <= 0) | ~(e < thr)
        use = use & ~bad
    cnt = np.bincount(ti[use], minlength=nt)
    X[cnt < 2] = np.nan
    use &= cnt[ti] >= 2
    return X, use


def incremental(K, R0, C0, vi, ti, uv, nt, geo, log=print):
    """Cameras built up photo by photo: the pair with the most consistent matches first (its own geometry, the
    phone's step length), then each next photo along the walk from the points already placed (PnP on the 3-photo
    tracks: this keeps the step lengths and turns consistent, which chaining pair geometries does not), a short
    adjustment after each. Returns R, C in the phone's frame."""
    n = len(R0)
    R, C = np.array(R0, float).copy(), np.array(C0, float).copy()
    if not geo:
        return R, C
    a = max(geo, key=lambda k: geo[k][2])[0]
    b = a + 1
    Rab, t = _relative(geo, R0, C0, a, b)
    R[b] = Rab @ R[a]
    C[b] = C[a] - R[a].T @ Rab.T @ t * np.linalg.norm(C0[b] - C0[a])
    placed = [a, b]
    left, right = a - 1, b + 1
    while left >= 0 or right < n:
        for v, nb in ((right, right - 1), (left, left + 1)):
            if not 0 <= v < n:
                continue
            Rr, tr = _relative(geo, R0, C0, nb, v)  # guess from the pair (or the phone)
            Rv = Rr @ R[nb]
            Cv = C[nb] - R[nb].T @ Rr.T @ tr * np.linalg.norm(C0[v] - C0[nb])
            X, use = _retriangulate(R, C, K, vi, ti, uv, nt, placed)
            k = (vi == v) & np.isfinite(X[ti]).all(1)
            how = 'pair'
            if k.sum() >= 15:
                rvec, _ = cv2.Rodrigues(Rv)
                tvec = -Rv @ Cv
                ok, rvec, tvec, inl = cv2.solvePnPRansac(X[ti[k]], uv[k], K, None, rvec.copy(), tvec.reshape(3, 1).copy(),
                                                         useExtrinsicGuess=True, iterationsCount=500,
                                                         reprojectionError=3.0, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok and inl is not None and len(inl) >= 12:
                    inl = inl.ravel()
                    rvec, tvec = cv2.solvePnPRefineLM(X[ti[k]][inl], uv[k][inl], K, None, rvec, tvec)
                    Rp = cv2.Rodrigues(rvec)[0]
                    turn = math.degrees(Ro.from_matrix((Rp @ R[nb].T) @ (R0[v] @ R0[nb].T).T).magnitude())
                    if turn < GROSS_TURN_DEG:
                        Rv, Cv = Rp, -Rp.T @ tvec.ravel()
                        how = f'PnP {len(inl)}/{k.sum()}'
            R[v], C[v] = Rv, Cv
            placed.append(v)
            # short adjustment of what is placed so far (loose ties to the phone keep the frame)
            X, use = _retriangulate(R, C, K, vi, ti, uv, nt, placed)
            pl = np.array(sorted(placed))
            used = np.unique(ti[use])
            vm = np.full(n, -1)
            vm[pl] = np.arange(len(pl))
            tm = np.full(nt, -1)
            tm[used] = np.arange(len(used))
            Rn, Cn, _, _, en = adjust(K, R0[pl], C0[pl], R[pl], C[pl], vm[vi[use]], tm[ti[use]], uv[use], X[used],
                                      fit_focal=False, pos_sigma=300.0, rot_sigma=45.0, max_nfev=30)
            R[pl], C[pl] = Rn, Cn
            log(f'[fv-ba] photo {v} placed ({how}), {len(used)} points, reprojection median {np.median(en):.2f} px')
        left -= 1
        right += 1
    Q, s, c = _similarity(R, C, R0, C0)
    return np.array([Ri @ Q.T for Ri in R]), s * C @ Q.T + c


def solve(K, R0, C0, warps, masks, log=print, fit_focal=True):
    """K: 3x3 (pixels of the photos); R0, C0: the phone's world->camera rotations and centres (mm) of the n photos
    in walk order; warps: {(a, a+1): fvmatch.match_pair(...)}; masks: the photos' limb cut-outs.
    Returns (R, C, focal scale, stats)."""
    R0, C0 = np.asarray(R0, float), np.asarray(C0, float)
    n = len(R0)
    vi, ti, uv = build_tracks(warps, masks)
    nt = int(ti.max()) + 1 if len(ti) else 0
    lens = np.bincount(np.bincount(ti, minlength=nt), minlength=MAX_HOP * 2 + 2)[2:]
    log(f'[fv-ba] {nt} tracks: ' + ', '.join(f'{k + 2} photos {c}' for k, c in enumerate(lens) if c))
    st = {'tracks': {str(k + 2): int(c) for k, c in enumerate(lens) if c}, 'pairs': {}}
    geo = {}
    for a in range(n - 1):
        b = a + 1
        # observations of tracks seen in both photos
        ta = dict(zip(ti[vi == a], uv[vi == a]))
        tb = dict(zip(ti[vi == b], uv[vi == b]))
        both = sorted(set(ta) & set(tb))
        pa = np.array([ta[t] for t in both]).reshape(-1, 2)
        pb = np.array([tb[t] for t in both]).reshape(-1, 2)
        Rab, t, n_in, turn, dirn = pair_geometry(pa, pb, K, R0[a], C0[a], R0[b], C0[b])
        ok = Rab is not None and n_in >= MIN_PAIR_INLIERS and turn < GROSS_TURN_DEG and dirn < GROSS_DIR_DEG
        if ok:
            geo[(a, b)] = (Rab, t, n_in)
        st['pairs'][f'{a}-{b}'] = {'matches': len(both), 'inliers': n_in, 'ok': bool(ok),
                                   'turn_vs_phone': None if turn is None else round(turn, 2),
                                   'dir_vs_phone': None if dirn is None else round(dirn, 1)}
        log(f'[fv-ba] {a}-{b}: {n_in}/{len(both)} fit one geometry, turn vs phone '
            f'{"-" if turn is None else f"{turn:.1f}"} deg, direction {"-" if dirn is None else f"{dirn:.0f}"} deg'
            f'{"" if ok else " -> phone kept for this step"}')
    if nt == 0:
        return R0.copy(), C0.copy(), 1.0, dict(st, ok=False)
    R, C = incremental(K, R0, C0, vi, ti, uv, nt, geo, log=log)
    X, use = _retriangulate(R, C, K, vi, ti, uv, nt, list(range(n)), thr=8.0)
    p, z = project(R[vi], C[vi], K, np.nan_to_num(X[ti]))
    e = np.linalg.norm(p - uv, axis=1)
    e[~use] = np.inf
    good = np.isfinite(X).all(1)
    f = 1.0
    for it, thr in enumerate((8.0, 4.0, 2.5)):
        keep = good[ti] & (e < thr)
        # tracks still seen at least twice
        cnt = np.bincount(ti[keep], minlength=nt)
        keep &= cnt[ti] >= 2
        used = np.unique(ti[keep])
        remap = np.full(nt, -1)
        remap[used] = np.arange(len(used))
        Rn, Cn, fn, Xn, en = adjust(K, R0, C0, R, C, vi[keep], remap[ti[keep]], uv[keep], X[used],
                                    fit_focal=fit_focal, f_init=f, rel=bool(USE_REL))
        R, C, f = Rn, Cn, fn
        X = np.full((nt, 3), np.nan)
        X[used] = Xn
        p, z = project(R[vi], C[vi], K, np.nan_to_num(X[ti]), f)
        e = np.linalg.norm(p - uv, axis=1)
        e[(z <= 0) | ~np.isfinite(X[ti]).all(1)] = np.inf
        log(f'[fv-ba] pass {it + 1}: {len(used)} points, {keep.sum()} observations, reprojection median '
            f'{np.median(en):.2f} px (p90 {np.percentile(en, 90):.2f}), focal x{f:.4f}')
    # size from the steps between neighbouring photos, not from the whole walk (as arscale's local scale): the phone's
    # tracking drifts over a scan and one fit over the whole walk takes that drift as size. Against the full scans'
    # cameras (21 scans, 8 photos): whole walk 4.3 % mean error (p90 10.4 %), steps 3.4 % (p90 6.0 %)
    steps = [np.linalg.norm(C0[i + 1] - C0[i]) / max(np.linalg.norm(C[i + 1] - C[i]), 1e-6) for i in range(n - 1)]
    s = float(np.median(steps)) if STEP_SCALE else 1.0
    c = C.mean(0)
    C = c + s * (C - c)
    X = c + s * (X - c)
    log(f'[fv-ba] size from the steps between photos: {100 * (s - 1):+.1f} % vs the whole walk')
    turned = [math.degrees(Ro.from_matrix(R[i] @ R0[i].T).magnitude()) for i in range(n)]
    st.update(ok=True, points=int(len(used)), reproj_med_px=float(np.median(en)), focal_scale=float(f), step_scale=s,
              moved_mm=float(np.median(np.linalg.norm(C - C0, axis=1))), turned_deg=float(np.median(turned)),
              chain_ok=int(len(geo)))
    # the observations and points the last pass kept (fvposes stores them with the cameras)
    st['_tracks'] = (vi[keep], remap[ti[keep]], uv[keep], X[used])
    return R, C, f, st
