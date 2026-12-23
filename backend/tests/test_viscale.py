"""The motion-sensor scale on a simulated scan with known answers: a phone walked round a limb, its accelerometer and
gyro simulated from the path (with bias, time offset, a turned camera and a lever arm), the camera path handed over in
arbitrary units."""
import gzip

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from limbscan import viscale as V

G = np.array([0.0, -V.GRAVITY, 0.0])


def simulate(seed=0, dur=40.0, fs=200.0, fps=10.0, scale=0.37, td=0.012, bias_g=(0.004, -0.006, 0.003),
             bias_a=(0.05, -0.08, 0.04), lever=(0.01, -0.03, 0.005), noise=True):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / 1000.0)  # fine grid for the exact motion

    def path(tt):
        # a walk round the limb (radius 0.35 m, one turn) with steps bobbing and hand sway
        ang = 2 * np.pi * tt / dur
        p = np.stack([0.35 * np.sin(ang), 0.02 * np.sin(2 * np.pi * 1.7 * tt) + 0.05 * np.sin(0.3 * tt), 0.35 * np.cos(ang)], 1)
        p += 0.015 * np.stack([np.sin(2 * np.pi * 0.9 * tt + 1), np.sin(2 * np.pi * 1.3 * tt), np.sin(2 * np.pi * 0.6 * tt + 2)], 1)
        return p

    def rot(tt):
        ang = 2 * np.pi * tt / dur
        # the phone faces the limb (yaw follows the walk), with tilt and roll wobble
        rv = np.stack([0.15 * np.sin(2 * np.pi * 0.4 * tt), ang + np.pi, 0.08 * np.sin(2 * np.pi * 0.7 * tt + 0.5)], 1)
        return Ro.from_euler('xyz', rv)

    p = path(t)
    R = rot(t)
    acc_w = np.gradient(np.gradient(p, t, axis=0), t, axis=0)
    f = R.inv().apply(acc_w - G)  # specific force in the device frame
    dR = (R[:-1].inv() * R[1:]).as_rotvec() / np.diff(t)[:, None]
    w = np.vstack([dR, dR[-1:]])  # body rates
    k = np.arange(0, len(t), int(1000 / fs))
    a_meas = f[k] + np.array(bias_a) + (rng.normal(0, 0.02, (len(k), 3)) if noise else 0)
    g_meas = w[k] + np.array(bias_g) + (rng.normal(0, 0.002, (len(k), 3)) if noise else 0)
    T0 = 5_000_000_000
    tn = (T0 + t[k] * 1e9).astype(np.int64)
    accel = np.c_[tn, a_meas]
    gyro = np.c_[tn, g_meas]
    # camera: turned against the device, at a lever arm, frames stamped td early (camera time + td = sensor time)
    Rdc = Ro.from_euler('xyz', [180, 0, 0], degrees=True) * Ro.from_euler('xyz', [0.7, -0.4, 0.3], degrees=True)
    ft = np.arange(1.0, dur - 1.0, 1 / fps)
    Rw = rot(ft)
    Rwc = (Rw * Rdc).as_matrix()
    C = (path(ft) + Rw.apply(np.array(lever))) / scale
    if noise:
        C += rng.normal(0, 0.0005 / scale, C.shape)
    t_cam = ft - td
    return accel, gyro, T0, t_cam, Rwc, C, Rdc.as_matrix()


def test_turns_recovered():
    accel, gyro, T0, t_cam, Rwc, C, Rdc = simulate()
    R, bg, td, res = V.align_turns(gyro, t_cam, Rwc, T0)
    assert np.degrees(Ro.from_matrix(R.T @ Rdc).magnitude()) < 0.2
    assert np.allclose(bg, [0.004, -0.006, 0.003], atol=5e-4)
    assert abs(td - 0.012) < 0.002


def test_scale_recovered_exact():
    accel, gyro, T0, t_cam, Rwc, C, Rdc = simulate(noise=False)
    out = V.solve_scale(accel, gyro, np.array([0.004, -0.006, 0.003]), 0.012, t_cam, Rwc, C, Rdc, T0, sig_p=0.002)
    assert abs(out['scale'] / 0.37 - 1) < 0.005, out['scale'] / 0.37
    assert abs(out['g_free'] / V.GRAVITY - 1) < 0.01


def test_scale_recovered_noisy():
    accel, gyro, T0, t_cam, Rwc, C, Rdc = simulate()
    R, bg, td, _ = V.align_turns(gyro, t_cam, Rwc, T0)
    out = V.solve_scale(accel, gyro, bg, td, t_cam, Rwc, C, R, T0, sig_p=0.002)
    assert abs(out['scale'] / 0.37 - 1) < 0.01, out['scale'] / 0.37


def test_load_motion(tmp_path):
    p = tmp_path / 'motion.csv.gz'
    with gzip.open(p, 'wt') as f:
        f.write('g 200 0.1 0.2 0.3\na 100 1 2 3\ng 100 0 0 0\np 150 1 2 3 0 0 0 1\n')
    a, g, P = V.load_motion(p)
    assert a.shape == (1, 4) and g.shape == (2, 4) and g[0, 0] == 100 and P[0, 0] == 150
