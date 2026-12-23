"""Metric scale from the phone's own motion sensors, with Earth's gravity as the ruler. No AR tracking, no card.

The photos' reconstruction (SfM) knows the camera path and turns up to an unknown scale. The phone's accelerometer and
gyro (motion.csv.gz, recorded during the scan) know the real motion in m/s2, but with their own errors: an offset in
time against the camera, an unknown turn between the camera and the sensor chip, drifting biases, and a gain error in
the accelerometer. All of those are found here per scan, from the scan itself:

1. turns: the gyro's turns between photos against the photos' turns give the camera-to-sensor rotation, the gyro
   bias and the time offset (well determined: dozens of turns of 5-40 degrees);
2. scale: between consecutive photos the accelerometer, integrated twice (turned with the gyro, corrected to the
   photos' own turns), must give the photos' displacement, `s * dc`. Unknowns: the scale s, gravity in the
   reconstruction's frame, the accelerometer bias, the camera-to-sensor offset (lever arm) and the speed at each
   photo; all linear, solved together (the visual-inertial alignment of VINS-Mono, Qin & Shen 2017, done offline
   over the whole scan);
3. the accelerometer's own gain is checked against gravity: the length of the gravity vector found in step 2 is
   gravity as this accelerometer reads it; the true value (9.81, known to 0.3 % anywhere on Earth) corrects it.

The phone's AR tracking is not used. Only the photos' capture times are needed in the sensors' clock: `t_ns` in the
photo's metadata (camera SENSOR_TIMESTAMP), or, for older scans, found by matching the photo's AR pose against the
pose lines of the motion log (exact: the same float values).
"""
import gzip
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

GRAVITY = float(os.environ.get('LIMBSCAN_GRAVITY', '9.806'))  # m/s2; 9.780 (equator) .. 9.832 (poles)


# ---------------------------------------------------------------- input

def load_motion(path):
    """(accel, gyro, poses): accel/gyro (n, 4) [t_ns, x, y, z] sorted by time; poses (n, 8) [t_ns, tx..qw]."""
    A, G, P = [], [], []
    with gzip.open(path, 'rt') as f:
        for ln in f:
            p = ln.split()
            if len(p) < 5:
                continue
            if p[0] == 'a':
                A.append(p[1:5])
            elif p[0] == 'g':
                G.append(p[1:5])
            elif p[0] == 'p' and len(p) >= 9:
                P.append(p[1:9])

    def arr(x, n):
        if not x:
            return np.zeros((0, n))
        a = np.array(x, dtype=np.float64)
        a[:, 0] = np.array([int(r[0]) for r in x], dtype=np.int64)  # exact ns
        a = a[np.argsort(a[:, 0], kind='stable')]
        return a[np.r_[True, np.diff(a[:, 0]) > 0]]
    return arr(A, 4), arr(G, 4), arr(P, 8)


def photo_times(metas, poses, tol_m=1e-5):
    """{photo name: capture time in the sensors' clock, ns}. `t_ns` when the app recorded it, else the pose line with
    the photo's exact AR pose."""
    out = {}
    for name, m in metas.items():
        if m.get('t_ns'):
            out[name] = int(m['t_ns'])
            continue
        if 'pose' not in m or not len(poses):
            continue
        T = np.array(m['pose'], float).reshape(4, 4).T
        d = np.linalg.norm(poses[:, 1:4] - T[:3, 3], axis=1)
        i = int(np.argmin(d))
        if d[i] < tol_m:
            out[name] = int(poses[i, 0])
    return out


# ---------------------------------------------------------------- quaternions (x, y, z, w), vectorised

def _qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def _prefix(q):
    """Inclusive prefix products q0, q0 q1, q0 q1 q2, ... (Hillis-Steele scan, order kept)."""
    q = q.copy()
    d = 1
    while d < len(q):
        q[d:] = _qmul(q[:-d], q[d:])
        d *= 2
    return q


class Gyro:
    """The phone's orientation from the gyro alone: R(t) = turn from the first sample to time t (device frame),
    the rate taken as a straight line between samples (held constant it lags by half a sample: 2.5 ms at 200 Hz)."""

    def __init__(self, gyro, bias=np.zeros(3), t0=None):
        self.t0 = gyro[0, 0] if t0 is None else t0
        self.t = (gyro[:, 0] - self.t0) * 1e-9
        self.w = gyro[:, 1:4] - bias
        dt = np.diff(self.t)
        self.dw = np.vstack([np.diff(self.w, axis=0) / dt[:, None], np.zeros(3)])
        inc = Ro.from_rotvec((self.w[:-1] + self.w[1:]) / 2 * dt[:, None]).as_quat()
        self.q = np.vstack([[0, 0, 0, 1.0], _prefix(inc)])

    def at(self, ts):
        """Rotation objects (device at time ts -> device at the first sample), ts in seconds since t0."""
        ts = np.atleast_1d(ts)
        k = np.clip(np.searchsorted(self.t, ts, side='right') - 1, 0, len(self.t) - 1)
        u = (ts - self.t[k])[:, None]
        extra = Ro.from_rotvec((self.w[k] + self.dw[k] * u / 2) * u).as_quat()
        return Ro.from_quat(_qmul(self.q[k], extra))


_GYROS = []


def gyro_turns(gyro, bias, t0=None):
    """Gyro(gyro, bias, t0) - the same object again for the same samples, bias and start. The size step's solvers ask
    for one bias many times over (every numeric derivative but the bias's own, the 55 starts of align_turns), and each
    Gyro integrates every sample again: 0.24 s of the step (22 Dec). The same numbers."""
    b = np.array(bias, np.float64)
    t = np.asarray(gyro[0, 0] if t0 is None else t0)
    key = (b.tobytes(), t.tobytes(), str(t.dtype))
    for g, k, G in _GYROS:
        if g is gyro and k == key:
            return G
    G = Gyro(gyro, b, t0)
    _GYROS.append((gyro, key, G))
    del _GYROS[:-16]
    return G


# ---------------------------------------------------------------- 1. turns: camera-to-sensor rotation, gyro bias, time offset

def _axis_rotations():
    out = []
    for perm in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        for sg in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3):
            M = np.zeros((3, 3))
            M[np.arange(3), perm] = sg
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def _pairs(n, k=3):
    return [(i, j) for i in range(n) for j in range(i + 1, min(n, i + k + 1))]


def align_turns(gyro, t_cam, R_wc, t0, max_offset=0.15):
    """Camera-to-device rotation R_dc, gyro bias (rad/s), time offset td (s, camera time + td = sensor time).
    t_cam: photo times (s since t0, sensor clock as recorded), R_wc: camera-to-world rotations (n, 3, 3)."""
    pairs = _pairs(len(t_cam))
    I = np.array([p[0] for p in pairs])
    J = np.array([p[1] for p in pairs])
    rel_cam = np.einsum('nji,njk->nik', R_wc[I], R_wc[J])  # R_wc_i^T R_wc_j: camera j in camera i's frame

    def resid(x, R0=None):
        Rdc = (Ro.from_rotvec(x[:3]) * Ro.from_matrix(R0)).as_matrix() if R0 is not None else Ro.from_rotvec(x[:3]).as_matrix()
        g = gyro_turns(gyro, x[3:6], t0)
        Ri, Rj = g.at(t_cam[I] + x[6]), g.at(t_cam[J] + x[6])
        rel_gyro = (Ri.inv() * Rj).as_matrix()
        rel_c = np.einsum('ij,njk,lk->nil', Rdc, rel_cam, Rdc)
        return Ro.from_matrix(np.einsum('nji,njk->nik', rel_gyro, rel_c)).as_rotvec().ravel()

    best = None
    for M in _axis_rotations():  # the camera's axes against the phone's: one of the 24 right-angle turns
        c = float(np.sum(resid(np.zeros(7), M) ** 2))
        if best is None or c < best[0]:
            best = (c, M)
    M = best[1]
    best = None
    for td in np.round(np.arange(-max_offset, max_offset + 1e-9, 0.01), 4):  # coarse time offset, then all together
        x0 = np.r_[np.zeros(6), td]  # (rounded: a start of 1e-16 makes the solver's first trust region 1e-16 wide)
        c = float(np.sum(resid(x0, M) ** 2))
        if best is None or c < best[0]:
            best = (c, x0)
    sol = least_squares(resid, best[1], args=(M,), loss='soft_l1', f_scale=np.radians(0.5), diff_step=1e-4,
                        x_scale=np.r_[[0.02] * 3, [0.005] * 3, 0.02])
    Rdc = (Ro.from_rotvec(sol.x[:3]) * Ro.from_matrix(M)).as_matrix()
    r = sol.fun.reshape(-1, 3)
    return Rdc, sol.x[3:6], float(sol.x[6]), float(np.degrees(np.median(np.linalg.norm(r, axis=1))))


def turn_ratio(gyro, bias, td, t_cam, R_wc, Rdc, t0, window=8, min_deg=3.0):
    """How much larger the photos' turns are than the gyro's (the turn about the optical axis left out: it does not
    depend on the lens). > 1: the reconstruction's lens is too short and the model too small (see arscale)."""
    g = Gyro(gyro, bias, t0)
    R = g.at(t_cam + td).as_matrix()
    a_s, a_g = [], []
    n = len(t_cam)
    for i in range(n):
        for j in range(i + 1, min(n, i + window)):
            rs = Ro.from_matrix(R_wc[i].T @ R_wc[j]).as_rotvec()
            rg = Rdc.T @ Ro.from_matrix(R[i].T @ R[j]).as_rotvec()  # device turn in camera axes
            a_s.append(np.linalg.norm(rs[:2]))
            a_g.append(np.linalg.norm(rg[:2]))
    a_s, a_g = np.array(a_s), np.array(a_g)
    k = a_g > np.radians(min_deg)
    if k.sum() < 20:
        return None
    return float(np.sum(a_s[k] * a_g[k]) / np.sum(a_g[k] ** 2))


# ---------------------------------------------------------------- 2. scale

def _preintegrate(accel, g, ta, tb, R_corr):
    """Accelerometer integrated over [ta, tb] in the device frame at ta: (alpha, beta, Ja, Jb) with alpha/beta the
    double/single integrals of the raw readings and Ja/Jb (3x3) the same of the identity (for the bias).
    R_corr: rotvec spread linearly over the interval so the gyro's turn ends on the photos' turn."""
    t = accel[:, 0]
    k0 = max(np.searchsorted(t, ta, side='right') - 1, 0)
    k1 = np.searchsorted(t, tb, side='left')
    if k1 <= k0:
        return None
    s = np.r_[ta, t[k0 + 1:k1]]
    e = np.r_[t[k0 + 1:k1], tb]
    f = accel[k0:k1, 1:4]
    keep = e > s
    s, e, f = s[keep], e[keep], f[keep]
    mid = (s + e) / 2
    Ra = g.at(np.array([ta]))
    R = (Ra.inv() * g.at(mid))
    u = ((mid - ta) / (tb - ta))[:, None]
    R = (R * Ro.from_rotvec(u * R_corr[None])).as_matrix()  # (m, 3, 3) device(t) -> device(ta)
    d = e - s
    w2 = d * (tb - s - d / 2)  # double integral weight of each piece
    y = np.einsum('mij,mj->mi', R, f)
    beta = (y * d[:, None]).sum(0)
    alpha = (y * w2[:, None]).sum(0)
    Jb = (R * d[:, None, None]).sum(0)
    Ja = (R * w2[:, None, None]).sum(0)
    return alpha, beta, Ja, Jb


def solve_scale(accel, gyro, bias_g, td, t_cam, R_wc, C, Rdc, t0, max_gap=3.0, huber=3.0, sig_p=0.002, sig_v=0.004,
                bias_sd=0.5, lever_sd=(0.03, 0.03, 0.004)):
    """Scale (metres per reconstruction unit) and the rest of the alignment. t_cam (s since t0, camera clock),
    R_wc (n, 3, 3) and C (n, 3) the camera-to-world turns and centres of the frames (photos or denser).

    Solved for lam = 1/scale (units per metre) so that the camera path stays on the measured side of the equations:
    with the scale multiplying the path instead, the path's jitter pulls the scale down (errors in variables:
    simulated 10 frames/s with 2 mm jitter gave -7.6 %, with 5 mm -36 %). Unknowns, all linear for a fixed gravity
    direction: lam, gravity (as lam * GRAVITY along its direction + a tangent correction), c = lam * accelerometer
    bias, l = lam * lever arm, u_i = lam * speed at each frame.
      position  C_j - C_i = u_i dt + 1/2 gam dt2 + lam R_i alpha - R_i Ja c + (R_j - R_i) l
      speed     0 = u_j - u_i - gam dt - lam R_i beta + R_i Jb c
    sig_p: the path's jitter (m), sig_v: the integrated accelerometer's error per interval (m/s).
    lever_sd: prior on the camera's offset from the accelerometer (m, phone axes): a few cm across the phone, a few mm
    along the camera's axis (the phone is ~9 mm thick). The phone turning to keep the limb in view makes the offset
    along the axis look like the phone's own motion (an orbit is a turn about a point in front of the camera): with
    2 cm allowed on that axis a simulated wave came out 8.5 % too big, with 4 mm 1.1 %."""
    acc = accel.copy()
    acc[:, 0] = (accel[:, 0] - t0) * 1e-9
    g = Gyro(gyro, bias_g, t0)
    ts = t_cam + td
    n = len(ts)
    R_wd = np.einsum('nij,kj->nik', R_wc, Rdc)  # device -> world
    rows = []  # (i, j, dt, alpha, beta, Ja, Jb)
    for i in range(n - 1):
        j = i + 1
        dt = ts[j] - ts[i]
        if dt <= 0 or dt > max_gap:
            continue
        Rg = (g.at(np.array([ts[i]])).inv() * g.at(np.array([ts[j]]))).as_matrix()[0]
        Rs = R_wd[i].T @ R_wd[j]
        corr = Ro.from_matrix(Rg.T @ Rs).as_rotvec()
        pi = _preintegrate(acc, g, ts[i], ts[j], corr)
        if pi is not None:
            rows.append((i, j, dt) + pi)
    if len(rows) < 8:
        raise RuntimeError(f'only {len(rows)} intervals with motion data')

    def system(gdir):
        """Rows for a fixed gravity direction (None: gravity free, 3 unknowns)."""
        ng = 3 if gdir is None else 2
        m = 1 + ng + 6 + 3 * n
        B = None if gdir is None else np.linalg.svd(gdir[None])[2][1:].T
        A, y, kind, dts = [], [], [], []
        for i, j, dt, al, be, Ja, Jb in rows:
            Ri = R_wd[i]
            P = np.zeros((3, m))
            V = np.zeros((3, m))
            gp = 0.5 * dt * dt * (np.eye(3) if B is None else B)
            gv = -dt * (np.eye(3) if B is None else B)
            P[:, 0] = Ri @ al + (0 if B is None else 0.5 * dt * dt * GRAVITY * gdir)
            V[:, 0] = -(Ri @ be) - (0 if B is None else dt * GRAVITY * gdir)
            P[:, 1:1 + ng] = gp
            V[:, 1:1 + ng] = gv
            o = 1 + ng
            P[:, o:o + 3] = -(Ri @ Ja)
            V[:, o:o + 3] = Ri @ Jb
            P[:, o + 3:o + 6] = R_wd[j] - Ri
            o += 6
            P[:, o + 3 * i:o + 3 * i + 3] = dt * np.eye(3)
            V[:, o + 3 * i:o + 3 * i + 3] = -np.eye(3)
            V[:, o + 3 * j:o + 3 * j + 3] = np.eye(3)
            A += [P, V]
            y += [C[j] - C[i], np.zeros(3)]
            kind += [0, 1]
            dts += [dt, dt]
        return np.vstack(A), np.concatenate(y), np.repeat(kind, 3), np.repeat(dts, 3), B, m

    def solve(A, y, kind, m, lam, rw):
        # weights in reconstruction units (lam: units per metre, from the previous pass)
        w = np.where(kind == 0, 1 / (sig_p * lam), 1 / (sig_v * lam)) * rw
        pri = []
        o = m - 6 - 3 * n
        lsd = np.broadcast_to(np.asarray(lever_sd, dtype=float), (3,))
        for k, sg in [(o + k, bias_sd) for k in range(3)] + [(o + 3 + k, lsd[k]) for k in range(3)] + \
                [(o + 6 + k, 2.0) for k in range(3 * n)]:
            r = np.zeros(m); r[k] = 1 / (sg * lam); pri.append(r)
        pri = np.array(pri)
        Aw = np.vstack([A * w[:, None], pri])
        x = np.linalg.lstsq(Aw, np.r_[y * w, np.zeros(len(pri))], rcond=None)[0]
        return x, Aw, w

    lam = 1.0 / max(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)) / 0.02, 1e-12)  # ~2 cm between frames
    A, y, kind, dts, B, m = system(None)
    rw = np.ones(len(y))
    for _ in range(3):  # gravity free: its direction, and the units' size for the weights
        x, _, _ = solve(A, y, kind, m, lam, rw)
        lam = abs(x[0])
    g_free = float(np.linalg.norm(x[1:4]) / x[0])
    gdir = x[1:4] / np.linalg.norm(x[1:4])
    for it in range(10):
        A, y, kind, dts, B, m = system(gdir)
        x, Aw, w = solve(A, y, kind, m, lam, rw)
        lam = x[0]
        gam = lam * GRAVITY * gdir + B @ x[1:3]
        gdir = gam / np.linalg.norm(gam)
        r = (A @ x - y) * w / rw
        if it >= 2:  # robust (Huber) reweighting: a frame where the limb moved does not pull the scale
            rw = np.where(np.abs(r) < huber, 1.0, huber / np.abs(r))
    res = (A @ x - y).reshape(-1, 2, 3) / lam  # metres
    o = 3
    c, lv = x[o:o + 3], x[o + 3:o + 6]
    dof = max(len(y) - m, 1)
    sigma2 = float(np.sum(((A @ x - y) * w) ** 2) / dof)
    try:
        lam_sd = float(np.sqrt(np.linalg.inv(Aw.T @ Aw)[0, 0] * sigma2))
    except np.linalg.LinAlgError:
        lam_sd = float('nan')
    return dict(scale=float(1 / lam), scale_sd=float(lam_sd / lam ** 2), gravity=GRAVITY * gdir, g_norm=GRAVITY,
                g_free=g_free, bias_a=c / lam, lever=lv / lam, intervals=len(rows),
                res_pos_mm=float(1000 * np.median(np.linalg.norm(res[:, 0], axis=1))),
                res_vel_mms=float(1000 * np.median(np.linalg.norm(res[:, 1], axis=1))),
                downweighted=float(np.mean(rw < 1)))


def wave_segment(accel, t0, thr=1.0, min_len=2.5, pad=0.5, bridge=1.0):
    """(start, end) in s since t0 of the longest stretch where the phone was moved hard (the walk-around scan's
    side-to-side wave: 0.4-4 Hz acceleration over thr m/s2 rms for min_len s or more), or None. A slow walk round
    the limb barely accelerates the phone (0.1-0.25 m/s2, footsteps move it ~2 mm): its size is not measurable."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfiltfilt
    ta = (accel[:, 0] - t0) * 1e-9
    fs = 1.0 / float(np.median(np.diff(ta)))
    if len(ta) < fs * 3:
        return None
    b = sosfiltfilt(butter(2, [0.4, min(4.0, 0.45 * fs)], btype='band', fs=fs, output='sos'), accel[:, 1:4], axis=0)
    e = np.sqrt(uniform_filter1d((b ** 2).sum(1), size=max(int(fs), 1)))
    on = np.r_[False, e > thr, False].astype(int)
    starts, ends = np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)
    if not len(starts):
        return None
    # one wave with short slack moments (a breath, a change of grip: up to `bridge` s) is still one wave
    new = np.r_[True, (starts[1:] - ends[:-1]) / fs > bridge]  # run k starts a new wave
    starts, ends = starts[new], ends[np.r_[new[1:], True]]
    k = int(np.argmax(ends - starts))
    a, z = ta[starts[k]], ta[ends[k] - 1]
    if z - a < min_len:
        return None
    return float(a - pad), float(z + pad)


# ---------------------------------------------------------------- 2b. scale at the frames' own times

# the camera's offset from the sensor chip, phone axes (x across the screen, y along it, z out of the screen): any
# distance across or along the phone (the Oppo's camera sits ~7 cm from its chip, 17 Dec), but a phone is under a
# centimetre thick. That last part matters: when the phone turns to keep the subject in view (walking round it, or
# round the card) an offset along the camera's axis looks exactly like a wrong accelerometer gain (the chip circles on
# a smaller sphere than the camera); simulated, a free one came out 11 cm and the gain 44 % off.
LEVER_PRIOR = ((0.0, 0.0, 0.0), (0.10, 0.10, 0.006))


def path_fit(accel, gyro, bias_g, Rdc, t0, tc, R_wc, C, win, td, lever=None, gain=1.0, knot_s=3.0, margin=2.0,
             lever_prior=LEVER_PRIOR, accel_bias_sd=None, sig=0.004, lam_prior=None):
    """The camera path against the motion sensors, compared at the frames' own times:

        C_i = lam * (x(t_i + td) / gain + R_wc_i l) + s(t_i)

    x: the accelerometer turned to the world with the gyro, gravity and mean removed, integrated twice; s: a cubic
    spline with knots every knot_s seconds that takes the integration's drift (and the slow walk: only the quick part
    of the motion, the wave, carries the size); l: the camera's offset from the sensor chip (camera axes, metres);
    lam: reconstruction units per metre. Everything but td is linear: one least-squares solve.

    Against solve_scale (photo-to-photo preintegration with a speed per frame) this keeps the path's jitter on the
    measured side and has far fewer unknowns. On the 16:03 printed-hand wave (17 Dec) solve_scale gave +36 %, this a
    few % (the true size itself is uncertain by a few %).

    win: (start, end) s since t0, the frames used. tc: frame times (s since t0, camera clock: mid-exposure when known).
    lever: None = solved, with lever_prior = (mean, sd) in the phone's axes (m; None: no prior), else known (3, m,
    camera axes). gain: the accelerometer's gain (reading / true). accel_bias_sd: also solve the accelerometer's bias
    (phone axes) with this prior (m/s2). lam_prior: (mean, sd) of lam, when the path is already in metres. sig: the path's jitter (m), only to weigh the priors against the data.
    Returns dict(lam, lam_sd, lever (m, camera axes), bias (m/s2, device), rms (units), n, gravity (world, unit, down),
    g_read (m/s2), td)."""
    from scipy.interpolate import BSpline
    a0, a1 = win[0] - margin, win[1] + margin
    ta = (accel[:, 0] - t0) * 1e-9
    m = (ta >= a0) & (ta <= a1)
    ta, f = ta[m], accel[m, 1:4]
    g = Gyro(gyro, bias_g, t0)
    kk = (tc + td >= a0) & (tc + td <= a1)
    ct = tc[kk] + td
    e = (ct >= win[0]) & (ct <= win[1])
    if e.sum() < 10 or len(ta) < 50:
        raise RuntimeError(f'only {int(e.sum())} frames in the window')
    Rwd = np.einsum('nij,kj->nik', R_wc[kk], Rdc)
    A = (Ro.from_matrix(Rwd) * g.at(ct).inv()).mean()  # gyro frame -> world
    Rt = A * g.at(ta)
    fw = Rt.apply(f)
    up = fw.mean(0)
    fs = 1 / float(np.median(np.diff(ta)))

    def once(y):  # (trapezoids: a plain running sum is half a sample ahead, twice of it 5 ms at 200 Hz)
        return np.vstack([np.zeros(y.shape[1]), np.cumsum((y[1:] + y[:-1]) / 2, 0)]) / fs

    def twice(y):  # double integral, mean removed first (gravity + the mean of the rest: the spline takes what is left)
        return once(once(y - y.mean(0)))

    def at(y):
        return np.stack([np.interp(ct, ta, y[:, j]) for j in range(y.shape[1])], 1)

    xi = at(twice(fw)) / gain
    Rk = R_wc[kk]
    if lever is not None:
        xi = xi + np.einsum('nij,j->ni', Rk, np.asarray(lever, float))
    n_int = max(1, int(np.ceil((a1 - a0) / knot_s)))
    kn = np.r_[[a0] * 3, np.linspace(a0, a1, n_int + 1), [a1] * 3]
    nb = len(kn) - 4
    Bm = np.nan_to_num(np.stack([BSpline(kn, np.eye(nb)[b], 3, extrapolate=False)(ct) for b in range(nb)], 1))
    nl = 3 if lever is None else 0
    nbias = 3 if accel_bias_sd else 0
    if nbias:  # x of a constant device-axes bias: x_b[:, j, :] for bias along device axis j
        xb = np.stack([at(twice(Rt.apply(np.tile(np.eye(3)[j], (len(ta), 1))))) for j in range(3)], 1) / gain
    nrow = len(ct)
    cols = 1 + 3 * nb + nl + nbias
    M = np.zeros((3 * nrow, cols))
    y = np.zeros(3 * nrow)
    for j in range(3):
        M[j::3, 0] = xi[:, j]
        M[j::3, 1 + j * nb:1 + (j + 1) * nb] = Bm
        if nl:
            M[j::3, 1 + 3 * nb:1 + 3 * nb + 3] = Rk[:, j, :]
        if nbias:
            M[j::3, 1 + 3 * nb + nl:] = xb[:, :, j]
        y[j::3] = C[kk][:, j]
    rows = np.repeat(e, 3)
    M, y = M[rows], y[rows]
    nd = len(y)
    pri = []
    if nl and lever_prior is not None:
        # data rows have noise sig * lam; the prior (R_dc l - mean) / sd on the data's footing, with l_u = lam l:
        # sig (R_dc l_u - lam mean) / sd, linear in l_u and lam (column 0 is lam when the gain is given)
        mean, sd = (np.broadcast_to(np.asarray(v, float), (3,)) for v in lever_prior)
        P = np.zeros((3, cols))
        P[:, 1 + 3 * nb:1 + 3 * nb + 3] = np.diag(sig / sd) @ Rdc
        P[:, 0] = -sig * mean / sd
        pri.append(P)
    if nbias:  # coefficient c = -lam b / gain on x_b: prior b / sd -> c sig gain / sd (lam cancels as above)
        P = np.zeros((3, cols)); P[:, 1 + 3 * nb + nl:] = np.eye(3) * sig * gain / accel_bias_sd; pri.append(P)
    if pri:
        M = np.vstack([M] + pri); y = np.r_[y, np.zeros(sum(len(p) for p in pri))]
    if lam_prior is not None:
        P = np.zeros((1, cols)); P[0, 0] = sig / lam_prior[1]
        M = np.vstack([M, P]); y = np.r_[y, lam_prior[0] * sig / lam_prior[1]]
    sol, *_ = np.linalg.lstsq(M, y, rcond=None)
    r = (y - M @ sol)[:nd]
    lam = float(sol[0])
    rms = float(np.sqrt(np.mean(r ** 2)))
    # the frames' errors run together over ~0.1-0.3 s: fewer independent rows than frames (lag-1 correlation)
    rr = r.reshape(-1, 3)
    rho = float(np.clip(np.mean([np.corrcoef(rr[:-1, j], rr[1:, j])[0, 1] for j in range(3)]), 0, 0.95)) if len(rr) > 5 else 0.0
    try:
        cov = np.linalg.inv(M.T @ M) * float(r @ r) / max(nd - cols, 1)
        lam_sd = float(np.sqrt(cov[0, 0] * (1 + rho) / (1 - rho)))
    except np.linalg.LinAlgError:
        lam_sd = float('nan')
    lev = np.asarray(lever, float) if lever is not None else sol[1 + 3 * nb:1 + 3 * nb + 3] / lam
    bias = -sol[1 + 3 * nb + nl:] * gain / lam if nbias else np.zeros(3)
    return dict(lam=lam, lam_sd=lam_sd, lever=lev, bias=bias, rms=rms, n=int(e.sum()), td=float(td),
                gravity=-up / np.linalg.norm(up), g_read=float(np.linalg.norm(up)), rho=rho)


def best_td(fit, td0, reach=0.04, step=0.002):
    """The time offset where fit(td) (a path_fit) leaves the smallest residual: a grid round td0, then a parabola
    through the best three. Returns the fit there."""
    grid = np.round(np.arange(td0 - reach, td0 + reach + 1e-9, step), 5)
    res = []
    for td in grid:
        try:
            res.append(fit(td)['rms'])
        except RuntimeError:
            res.append(np.inf)
    res = np.array(res)
    k = int(np.argmin(res))
    td = grid[k]
    if 0 < k < len(grid) - 1 and np.all(np.isfinite(res[k - 1:k + 2])):
        a, b, c = res[k - 1:k + 2]
        den = a - 2 * b + c
        if den > 0:
            td = grid[k] + 0.5 * step * (a - c) / den
    return fit(float(td))


def mid_offsets(frame_rows, default=0.0):
    """{t_ns: ns from the frame's timestamp to the middle of its exposure and readout} from frames.csv rows
    (t_ns, sensor_ts, exposure_ns, skew_ns, ...); `default` where the phone did not say."""
    out = {}
    for row in frame_rows:
        t, exp_, skew = int(row[0]), float(row[2]), float(row[3])
        out[t] = (max(exp_, 0) + max(skew, 0)) / 2 if exp_ > 0 or skew > 0 else default
    return out


# ---------------------------------------------------------------- all together

def recover_vi(rec, metas, motion_path, log=print, min_photos=12):
    """Metres per reconstruction unit from the motion sensors, and the diagnostics. rec: pycolmap Reconstruction."""
    accel, gyro, poses = load_motion(motion_path)
    if len(accel) < 100 or len(gyro) < 100:
        raise RuntimeError('no motion data')
    times = photo_times(metas, poses)
    ims = sorted((im for im in rec.images.values() if im.name in times), key=lambda im: times[im.name])
    if len(ims) < min_photos:
        raise RuntimeError(f'only {len(ims)} reconstructed photos with a capture time')
    t0 = gyro[0, 0]
    t_cam = np.array([(times[im.name] - t0) * 1e-9 for im in ims])
    R_wc = np.array([im.cam_from_world().rotation.matrix().T for im in ims])
    C = np.array([im.cam_from_world().inverse().translation for im in ims])
    Rdc, bg, td, turn_res = align_turns(gyro, t_cam, R_wc, t0)
    rr = turn_ratio(gyro, bg, td, t_cam, R_wc, Rdc, t0)
    out = solve_scale(accel, gyro, bg, td, t_cam, R_wc, C, Rdc, t0)
    # the accelerometer's gain from gravity: its gravity should be GRAVITY long
    out['scale_raw'] = out['scale']
    out['scale'] = out['scale'] * GRAVITY / out['g_norm']
    out.update(R_dc=Rdc, gyro_bias=bg, time_offset_ms=1000 * td, turn_residual_deg=turn_res, turn_ratio=rr,
               photos=len(ims))
    log(f"[vi] scale {1000 * out['scale']:.4f} mm/unit (+-{100 * out['scale_sd'] / out['scale_raw']:.2f} %) from "
        f"{out['intervals']} photo intervals; gravity read {out['g_norm']:.3f} m/s2, time offset "
        f"{1000 * td:+.1f} ms, turns fit to {turn_res:.2f} deg, residual {out['res_pos_mm']:.1f} mm")
    return out
