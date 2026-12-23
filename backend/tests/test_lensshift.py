"""The lens stabiliser on a simulated scan with known answers: a phone waved in front of a cloud of points, its lens
sliding by a few percent of the focal length all the while, the rows read one after another, ARCore's frame times
wandering against the camera's own."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Ro

from limbscan import lensshift as L
from limbscan import viscale as V

pycolmap = pytest.importorskip('pycolmap')
F0, W, H, READ, TD = 1300.0, 1080, 1920, 0.008, -0.004
RDC = Ro.from_matrix(np.array([[0, -1.0, 0], [-1, 0, 0], [0, 0, -1]])) * Ro.from_rotvec([0.01, -0.02, 0.015])


LIMB = 0.6  # m: the points nearer than this are the limb's


def motion(t, quick=1.0):
    """Where the phone is (m) and how it is turned at time t (s): a 10 cm wave, the phone kept roughly on the target."""
    a = np.sin(2 * np.pi * 0.9 * quick * t)
    p = np.stack([0.06 * a + 0.02 * np.sin(1.3 * t), 0.02 * np.sin(2 * np.pi * 0.6 * t), 0.015 * np.sin(2.1 * t)], 1)
    R = Ro.from_rotvec(np.stack([0.08 * np.sin(2 * np.pi * 0.7 * t + 1), -0.12 * a, 0.10 * np.sin(2 * np.pi * 0.5 * t)], 1))
    return p, R


def simulate(stabiliser, seed=0, n=50, pts=300, dur=8.0, lens=1.0, focus=lambda t: 0 * t, quick=1.0, blend=0.0,
             sway=None, bent=(0.0, 0.0), jumps=0.0):
    """stabiliser: how far the lens slides (share of the focal length), or 'dragged': as a real one, along with the turns
    between two stops; quick: how much faster than 0.9 Hz the wave is; blend: the spread (s) of the moments a picture is
    averaged over; sway: (shift, turn) in m and rad of the limb, the points nearer than LIMB, at time t; bent: the
    lens's r^6 and r^8 terms; jumps: each picture's own zoom (share) that no reported focus explains."""
    motion = lambda t: globals()['motion'](t, quick)
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(-.45, .45, pts), rng.uniform(-.7, .7, pts), rng.uniform(0.3, 1.6, pts)]
    simulate.points = X
    base = Ro.from_rotvec([0, 0, 0.0])
    lever = np.array([0.04, 0.01, 0.0])  # the camera from the chip, phone axes
    # sensors at 200 Hz
    t = np.arange(-0.5, dur + 0.5, 0.005)
    R = base * motion(t)[1] * RDC.inv()  # phone -> world (motion gives the camera's turn)
    h = 1e-3
    chip = lambda q: motion(q)[0] - (base * motion(q)[1] * RDC.inv()).apply(lever)
    acc = (chip(t + h) - 2 * chip(t) + chip(t - h)) / h ** 2
    f = R.inv().apply(acc + [0, V.GRAVITY, 0])
    w = (R.inv() * (base * motion(t + h)[1] * RDC.inv())).as_rotvec() / h
    T0 = 5_000_000_000
    ns = (T0 + (t - t[0]) * 1e9).astype(np.int64)
    accel = np.c_[ns, f + rng.normal(0, .02, f.shape)]
    gyro = np.c_[ns, w + [0.003, -0.002, 0.001] + rng.normal(0, .002, w.shape)]
    # pictures: camera clock + TD = sensor clock
    tp = np.linspace(0.1, dur - 0.1, n)
    zoom = 1 + L.BREATH * focus(tp)  # the lens moves out to focus nearer: a larger picture
    if stabiliser == 'dragged':
        tt = np.arange(-0.5, dur + 0.5, 0.002)
        v = (motion(tt)[1].inv() * motion(tt + h)[1]).as_rotvec() / h * F0
        S = np.stack([L._drag(tt, w_, tp, [[0, 0.95, k_, 0, -a, a, 0.003]])[0] for w_, k_, a in ((v[:, 1], 0.6, 28), (-v[:, 0], 0.2, 30))], 1)
    else:
        S = stabiliser * F0 * np.stack([np.sin(2 * np.pi * 0.8 * tp + .4), np.cos(2 * np.pi * 1.1 * tp)], 1)
    zoom = zoom * (1 + jumps * rng.normal(0, 1, n)) if jumps else zoom
    rec = pycolmap.Reconstruction()
    cam = pycolmap.Camera(model='RADIAL', width=W, height=H, params=[lens * F0, W / 2, H / 2, -0.01, -0.02], camera_id=1)
    rec.add_camera_with_trivial_rig(cam)
    scale = 0.4  # metres per unit of the model
    seen = []
    for i in range(n):
        uv = np.full((pts, 2), np.nan)
        row = np.zeros(pts)
        for _ in range(4):  # each point at its own row's moment
            uv = 0
            for late in (-blend, blend):
                p, Rc = motion(tp[i] + row + late)
                Y = X.copy()
                if sway:
                    on, (u, w) = X[:, 2] < LIMB, sway(tp[i])
                    Y[on] = Ro.from_rotvec(w).apply(X[on] - [0, 0, .45]) + [0, 0, .45] + u
                Xc = Rc.inv().apply(Y - p)
                x = Xc[:, :2] / Xc[:, 2:]
                uv = uv + (F0 * zoom[i] * L._distort(x, (-0.01, -0.02, 0, 0, *bent))[0] + [W / 2, H / 2] + S[i]) / 2
            row = READ * (0.5 - (uv[:, 0] + 0.5) / W)
        seen.append(uv + rng.normal(0, .4, uv.shape))
    ok = [(u[:, 0] > 0) & (u[:, 0] < W) & (u[:, 1] > 0) & (u[:, 1] < H) for u in seen]
    ids = [rec.add_point3D((X[j] + rng.normal(0, .004, 3)) / scale, pycolmap.Track(), np.zeros(3, np.uint8)) for j in range(pts)]
    for i in range(n):  # the starting poses as a fixed-centre solve has them: the shift taken for a turn
        p, Rc = motion(tp[i:i + 1])
        wrong = Rc[0] * Ro.from_rotvec([-S[i, 1] / F0, S[i, 0] / F0, 0])
        k = np.flatnonzero(ok[i])
        im = pycolmap.Image(name=f'p{i:03d}.jpg', image_id=i + 1, camera_id=1)
        im.points2D = pycolmap.Point2DList([pycolmap.Point2D(seen[i][j]) for j in k])
        M = wrong.as_matrix()
        rec.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(M.T), -M.T @ p[0] / scale))
        for a, j in enumerate(k):
            rec.add_observation(ids[j], pycolmap.TrackElement(i + 1, a))
    times = {f'p{i:03d}.jpg': tp[i] - t[0] - TD for i in range(n)}
    return accel, gyro, T0, rec, times, S, scale, tp - t[0] - TD


@pytest.mark.parametrize('stabiliser', [0.012, 0.0])
def test_size_despite_the_stabiliser(stabiliser):
    accel, gyro, T0, rec, times, S, scale, tc = simulate(stabiliser)
    al, shifts = L.solve(rec, gyro, T0, times, READ, log=print)
    got = np.array([shifts[n] for n in sorted(shifts)])
    d = got - S
    assert np.abs(d - d.mean(0)).max() < 4  # px (the mean shift is the same thing as the camera's axes in the phone)
    assert abs(al['td'] - TD) < 0.002
    ims = sorted((im for im in rec.images.values()), key=lambda im: im.name)
    R = np.array([im.cam_from_world().rotation.matrix().T for im in ims])
    C = np.array([im.cam_from_world().inverse().translation for im in ims])
    fit = lambda td: V.path_fit(accel, gyro, al['bg'], al['Rdc'], T0, tc, R, C, (tc[0], tc[-1]), td, accel_bias_sd=0.1, margin=0.4)
    r = V.best_td(fit, al['td'], reach=0.012)
    true = motion(tc + TD + tc[0] * 0 + (0.1 - tc[0] - TD))[0]
    scale = np.sqrt(((true - true.mean(0)) ** 2).sum() / ((C - C.mean(0)) ** 2).sum())  # metres per unit as solved
    print(f'size {100 * (1 / r["lam"] / scale - 1):+.2f} %, left {1000 * r["rms"] * scale:.2f} mm, offset {1000 * r["td"]:+.1f} ms')
    assert abs(1 / r['lam'] / scale - 1) < 0.01


def test_size_despite_a_wrong_focal_length():
    """The phone says 3.5 % too short a focal length and refocuses during the scan (19 Dec: +2.8 % in size)."""
    focus = lambda t: 1.7 + 0.8 * np.sin(0.9 * t)
    accel, gyro, T0, rec, times, S, scale, tc = simulate(0.012, lens=0.965, focus=focus)
    at = {n: float(focus(0.1 + times[n] - tc[0])) for n in times}
    zoom = L.zooms(at)
    al, shifts = L.solve(rec, gyro, T0, times, READ, log=print, zoom=zoom)
    usual = 1 + L.BREATH * np.median(list(at.values()))
    print(f'focal length {al["focal"]:.1f}, true {F0 * usual:.1f}')
    assert abs(al['focal'] / (F0 * usual) - 1) < 0.005
    ims = sorted((im for im in rec.images.values()), key=lambda im: im.name)
    R = np.array([im.cam_from_world().rotation.matrix().T for im in ims])
    C = np.array([im.cam_from_world().inverse().translation for im in ims])
    fit = lambda td: V.path_fit(accel, gyro, al['bg'], al['Rdc'], T0, tc, R, C, (tc[0], tc[-1]), td, accel_bias_sd=0.1, margin=0.4)
    r = V.best_td(fit, al['td'], reach=0.012)
    # against the points themselves: the size of what was photographed, not of the path
    true = simulate.points
    X = np.array([rec.points3D[i].xyz for i in sorted(rec.points3D)])
    unit = np.sqrt(((true - true.mean(0)) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())
    print(f'size {100 * (1 / r["lam"] / unit - 1):+.2f} %')
    assert abs(1 / r['lam'] / unit - 1) < 0.012


@pytest.mark.parametrize('quick, blend', [(1.0, 0.0), (2.8, 0.009)])
def test_size_with_the_sensors_inside(quick, blend):
    """The size straight from the solve, also when a quick wave (2.5 Hz) is blended in the pictures (19 Dec: 2 % too
    big) and the phone is wrong about how fast it reads its rows."""
    accel, gyro, T0, rec, times, S, scale, tc = simulate(0.012, n=90, quick=quick, blend=blend)
    al, shifts = L.solve(rec, gyro, T0, times, 1.6 * READ, log=print, accel=accel)
    r, true = al['path'], simulate.points
    X = np.array([rec.points3D[i].xyz for i in sorted(rec.points3D)])
    unit = np.sqrt(((true - true.mean(0)) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())
    print(f'size {100 * (1 / r["lam"] / unit - 1):+.2f} % +-{100 * r["lam_sd"] / r["lam"]:.2f}, blended over {r["blend_ms"]:.1f} ms, '
          f'rows {1000 * al["readout"]:.1f} ms, camera {np.round(1000 * r["lever"], 1)} mm from the chip, left {1000 * r["rms"]:.2f} mm')
    assert abs(1 / r['lam'] / unit - 1) < 0.006
    assert r['lam_sd'] / r['lam'] < 0.01
    assert abs(al['readout'] - READ) < 0.0015
    if blend:
        assert abs(r['blend_ms'] - 1000 * blend) < 2
    assert r['gravity'][1] < -0.99 and abs(r['g_read'] - V.GRAVITY) < 0.1


def living_arm(t):
    """Put in place during the first two seconds (4 cm), then swaying by a few mm and half a degree."""
    put = 0.04 / (1 + np.exp(5 * (t - 1.2)))
    return (np.array([put + .003 * np.sin(1.9 * t), .004 * np.sin(1.1 * t + 1) - put / 2, .004 * np.sin(1.4 * t + 2)]),
            np.array([.008 * np.sin(1.3 * t), .008 * np.sin(1.7 * t + 1), .005 * np.sin(2.1 * t)]))


@pytest.mark.parametrize('arm', [living_arm, None])
def test_size_of_a_limb_that_moves(arm):
    """19 Dec, a real arm held in the air: taken for still, it came out 12 % too big. A still limb must not suffer."""
    accel, gyro, T0, rec, times, S, scale, tc = simulate(0.012, n=90, sway=arm)
    ids, true = np.array(sorted(rec.points3D)), simulate.points
    on = true[:, 2] < LIMB
    al, _ = L.solve(rec, gyro, T0, times, READ, log=print, accel=accel, limb=set(ids[on].tolist()))
    X, r = np.array([rec.points3D[int(i)].xyz for i in ids])[on], al['path']
    far = lambda q: np.linalg.norm(q[:, None] - q[None], axis=2)[np.triu_indices(len(q), 1)]
    size = np.median(far(X) / r['lam'] / far(true[on]))
    moved = np.linalg.norm(al['sway']['move_mm'] - np.median(al['sway']['move_mm'], axis=0), axis=1)
    print(f'limb {100 * (size - 1):+.2f} % +-{100 * r["lam_sd"] / r["lam"]:.2f}, moved {np.median(moved):.1f} mm, at most {moved.max():.0f}')
    assert abs(size - 1) < 0.012
    assert moved.max() > 25 if arm else moved.max() < 4
    # the cameras as the limb saw them: its points, still again, fall where the pictures have them
    L.with_limb(rec, al['sway'])
    cam, miss = next(iter(rec.cameras.values())), []
    shifts = al['sway']['names']
    for im in rec.images.values():
        T = im.cam_from_world()
        q = [(p.xy, rec.points3D[p.point3D_id].xyz) for p in im.points2D if p.point3D_id in set(ids[on].tolist())]
        Xc = np.array([x for _, x in q]) @ T.rotation.matrix().T + T.translation
        e = cam.img_from_cam(Xc) - np.array([u for u, _ in q])
        miss.append(np.linalg.norm(e - np.median(e, axis=0), axis=1))  # (less the lens shift)
    assert len(shifts) == len(rec.images) and np.median(np.concatenate(miss)) < 2.5


def test_a_point_behind_a_camera_does_not_break_the_solve():
    """19 Dec, a real arm: one point behind one camera made the whole solve NaN."""
    accel, gyro, T0, rec, times, S, scale, tc = simulate(0.012)
    ids = sorted(rec.points3D)
    for j in ids[:3]:
        rec.points3D[j].xyz = [0.0, 0.0, -2.0]
    al, _ = L.solve(rec, gyro, T0, times, READ, log=print, accel=accel)
    true = simulate.points[3:]
    X = np.array([rec.points3D[i].xyz for i in ids[3:]])
    unit = np.sqrt(((true - true.mean(0)) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())
    assert np.isfinite(X).all() and abs(1 / al['path']['lam'] / unit - 1) < 0.015


def test_zooms():
    assert L.zooms({'a': None, 'b': 0}) == {}  # a phone that does not say where it focuses
    z = L.zooms({'a': 1.0, 'b': 2.0, 'c': 3.0, 'd': None})
    assert z['b'] == z['d'] == 1 and z['a'] < 1 < z['c'] and abs(z['c'] - 1.0069) < 1e-4


def test_steady_puts_the_photo_at_one_focus(tmp_path):
    """The picture and the model's image points are moved together: slid back, and scaled about the image centre."""
    import cv2
    _, _, _, rec, _, _, _, _ = simulate(0.0, n=4, pts=40)
    ims = list(rec.images.values())
    mark = {}
    for im in ims:
        q = next(p.xy for p in im.points2D if 100 < p.xy[0] < W - 100 and 100 < p.xy[1] < H - 100).copy()
        g = np.zeros((H, W, 3), np.uint8)
        cv2.circle(g, tuple(np.round(q * 16).astype(int).tolist()), 6 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
        cv2.imwrite(str(tmp_path / im.name), g)
        mark[im.name] = next(i for i, p in enumerate(im.points2D) if np.allclose(p.xy, q))
    L.steady(tmp_path, rec, {im.name: np.array([7.0, -4.0]) for im in ims}, {im.name: 1.01 for im in ims}, log=print)
    for im in ims:
        g = cv2.imread(str(tmp_path / im.name), 0).astype(float)
        y, x = np.mgrid[:H, :W]
        seen = np.array([(g * x).sum(), (g * y).sum()]) / g.sum()
        assert np.abs(seen - im.points2D[mark[im.name]].xy).max() < 0.2


def test_photo_before_the_motion_log():
    """The first photo can be taken before the motion log starts (15:05 scan, 18 Dec): it turns freely."""
    accel, gyro, T0, rec, times, S, scale, tc = simulate(0.012)
    cut = gyro[:, 0] > T0 + (tc[2] + 0.05) * 1e9
    al, shifts = L.solve(rec, gyro[cut], T0, times, READ, log=print)
    im = next(im for im in rec.images.values() if im.name == 'p000.jpg')
    p, R = motion(tc[:1] + 0.1 - tc[0])
    ref = next(im for im in rec.images.values() if im.name == 'p010.jpg')
    p1, R1 = motion(tc[10:11] + 0.1 - tc[0])
    got = im.cam_from_world().rotation.matrix() @ ref.cam_from_world().rotation.matrix().T
    assert np.degrees(Ro.from_matrix(got.T @ (R[0].inv() * R1[0]).as_matrix()).magnitude()) < 0.7
    assert np.abs(shifts['p000.jpg']).max() < 4 * L.SHIFT_SD * F0


def test_camera_times():
    rng = np.random.default_rng(1)
    period = 33_329_500
    k = np.sort(rng.choice(600, 250, replace=False))
    cam = 10 ** 12 + k * period
    ar = cam + (1e6 * (8 + 12 * np.sin(k / 90))).astype(np.int64)  # ARCore's time wanders by +-12 ms
    rows = [(int(a), int(c), 1e7, 8e6) for a, c in zip(ar, cam)]
    gone = rng.random(250) < 0.2  # photos: not in the stream's own list
    got = L.camera_times(ar, [r for r, g in zip(rows, gone) if not g])
    assert np.abs(got - cam).max() < 2e5  # ns
    assert (L.camera_times(ar, []) == ar).all()  # a phone that does not report its camera times


def limbs_size(rec, al, on):
    """The size of the points on (a mask over rec's points in order) against the true ones."""
    ids, true = np.array(sorted(rec.points3D)), simulate.points
    X = np.array([rec.points3D[int(i)].xyz for i in ids])[on]
    far = lambda q: np.linalg.norm(q[:, None] - q[None], axis=2)[np.triu_indices(len(q), 1)]
    return np.median(far(X) / al['path']['lam'] / far(true[on]))


@pytest.mark.parametrize('arm', [living_arm, None])
def test_which_limb_is_alive(arm):
    """The limb solved as still and as free (walkscan._solved): its own points tell which it was. The lens as a real
    one: dragged, bent, refocusing."""
    a = dict(n=90, sway=arm, bent=(0.03, -0.02), jumps=0.002)
    accel, gyro, T0, rec, times, S, scale, tc = simulate('dragged', **a)
    ids, on = np.array(sorted(rec.points3D)), simulate.points[:, 2] < LIMB
    free, limb = pycolmap.Reconstruction(rec), set(ids[on].tolist())
    still, _ = L.solve(rec, gyro, T0, times, READ, log=print, accel=accel)
    al, shifts = L.solve(free, gyro, T0, times, READ, log=print, accel=accel, limb=limb)
    gain, size, way = L.moves(still, al, limb), limbs_size(free, al, on), L.went(free, al)
    print(f'gain {gain:.1f}, limb {100 * (size - 1):+.2f} %, went {way:.0f} mm')
    assert gain > 8 if arm else gain < 4 and way < 10
    assert abs(size - 1) < 0.012
    d = np.array([shifts[n] for n in sorted(shifts)]) - S
    assert np.abs(d - np.median(d, axis=0)).max() < 6
    assert [round(r['sd'] < 4) for r in al['stabiliser']] == [1, 1]  # (px: where the gyro has it)


def pushed_arm(t):
    """Still, then within half a second moved by 9 cm and turned by 20 degrees (a patient, in the middle of the walk)."""
    a = 1 / (1 + np.exp(-14 * (t - 4.3)))
    return a * np.array([.05, -.06, .045]), a * np.radians([6.0, 18.0, -5.0])


def own_spots(rec, times, on, apart):
    """Most of the limb's points (on: a mask over rec's) taken out of the model and followed as spots instead, as
    walkscan does it; each of the others is seen only before the time `apart` or only after it: that is all the model has
    of a limb that moved quickly. Returns (the points left, the spots, where these are)."""
    from limbscan import limbspots
    ids, names, by = np.array(sorted(rec.points3D)), sorted(times), {im.name: im for im in rec.images.values()}
    spot = [int(j) for k, j in enumerate(ids[on]) if k % 5]
    late = {int(j): k % 2 for k, j in enumerate(ids[on][::5])}
    I, P, UV, gone = [], [], [], []
    for i, n in enumerate(names):
        for a, q in enumerate(by[n].points2D):
            if q.point3D_id in late:
                gone += [(by[n].image_id, a)] if (times[n] > apart) != late[q.point3D_id] else []
            elif q.point3D_id in spot:
                I.append(i), P.append(q.point3D_id), UV.append(q.xy)
    middle = np.median([rec.points3D[int(j)].xyz for j in ids[on]], axis=0)
    for im, a in gone:
        if rec.images[im].points2D[a].has_point3D():  # (a point left with one sighting goes by itself)
            rec.delete_observation(im, a)
    for j in spot:
        rec.delete_point3D(j)
    P, k = np.unique(P, return_inverse=True)
    T = [by[n].cam_from_world().inverse() for n in names]
    t = limbspots.place(dict(names=names, I=np.array(I), P=k, UV=np.array(UV)), np.array([q.rotation.matrix() for q in T]),
                        np.array([q.translation for q in T]), next(iter(rec.cameras.values())), middle, 2.5)
    return {j for j in late if j in rec.points3D}, t, simulate.points[np.searchsorted(ids, P)]


@pytest.mark.parametrize('arm', [pushed_arm, living_arm])
def test_a_limb_followed_by_its_own_spots(arm):
    """21 Dec: an arm that went 10 cm during the walk, and a printed hand pushed along with the suitcase it lay on: hardly
    a point of the model knew the limb both before and after. Its own spots do: its size and its way come out."""
    accel, gyro, T0, rec, times, S, scale, tc = simulate('dragged', n=90, pts=700, sway=arm, jumps=0.002)
    limb, spots, true = own_spots(rec, times, simulate.points[:, 2] < LIMB, 4.8)
    al, _ = L.solve(rec, gyro, T0, times, READ, log=print, accel=accel, limb=limb, spots=spots)
    far = lambda q: np.linalg.norm(q[:, None] - q[None], axis=2)[np.triu_indices(len(q), 1)]
    lam, way = al['path']['lam'], L.went(rec, al)
    size = np.median(far(al['spots_xyz']) / lam / far(true))
    # the cameras as the limb saw them, against where they were
    L.with_limb(rec, al['sway'])
    names = sorted(times)
    by = {im.name: im for im in rec.images.values()}
    C = np.array([by[n].cam_from_world().inverse().translation for n in names]) / lam
    tp = np.array([times[n] for n in names]) - 0.5 + TD
    c = np.array([0, 0, .45])
    A = np.array([Ro.from_rotvec(arm(t)[1]).inv().apply(motion(np.array([t]))[0][0] - c - arm(t)[0]) + c for t in tp])
    R, _ = Ro.align_vectors(A - A.mean(0), C - C.mean(0))
    off = 1000 * np.linalg.norm(R.apply(C - C.mean(0)) - A + A.mean(0), axis=1)
    print(f'limb {100 * (size - 1):+.2f} %, went {way:.0f} mm, cameras {np.median(off):.1f} mm off, {np.percentile(off, 95):.1f} at most (95 %)')
    assert abs(size - 1) < 0.012 and np.median(off) < 1.5 and np.percentile(off, 95) < 5
    assert way > 40 if arm is pushed_arm else way > 10


@pytest.mark.parametrize('arm', [living_arm, pushed_arm])
def test_the_steps_in_rust_are_numpys(arm):
    from limbscan import fastsolve
    if not fastsolve.available():
        pytest.skip('limbsolve is not built')
    got = []
    for fast in (True, False):
        accel, gyro, T0, rec, times, S, scale, tc = simulate('dragged', n=40, pts=200, sway=arm, jumps=0.002)
        ids, on, spots = np.array(sorted(rec.points3D)), simulate.points[:, 2] < LIMB, None
        limb = set(ids[on].tolist())
        if arm is pushed_arm:  # (with spots that start far off and a large turn)
            limb, spots, _ = own_spots(rec, times, on, 4.8)
        al, shifts = L.solve(rec, gyro, T0, times, READ, log=print, accel=accel, limb=limb, fast=fast, spots=spots)
        got.append((al['path']['lam'], al['focal'], *np.concatenate([shifts[n] for n in sorted(shifts)])))
    a, b = np.array(got)
    print('units', a[0], b[0], 'focal length', a[1], b[1], 'shifts off', np.abs(a[2:] - b[2:]).max())
    assert abs(a[0] / b[0] - 1) < 1e-4 and abs(a[1] / b[1] - 1) < 1e-4 and np.abs(a[2:] - b[2:]).max() < 0.05


def test_the_photos_straightened_fit_the_plain_lens():
    """The later steps' camera has two distortion terms, solve's four: what is between them (3 px on the Oppo) is taken
    out of the photos."""
    import cv2
    f, k, pp, z = 1352.0, np.array([0.105, -0.35, 0.0, 0.004, 0.55, -0.42, 17.0, -20.0]), np.array([515.0, 981.5]), 1.0043
    S = np.array([12.0, 23.0]) + k[6:8]
    fp, k2, bend = L._plain_lens(f, k, np.hypot(W, H) / 2 / f + 0.05)
    bend = dict(bend, middle=pp.tolist())
    assert np.abs(np.array(bend['at']) - bend['came']).max() > 2
    x = np.random.default_rng(0).uniform([-.36, -.68], [.36, .68], (400, 2))
    came = f * z * L._distort(x, k)[0] + pp + S  # as solve sees them
    at = fp * L._distort(x, k2)[0] + pp          # as the later steps' camera does
    assert np.abs(L.straighten_points(came, [z, *S], bend) - at).max() < 0.01
    g, marks = np.zeros((H, W, 3), np.uint8), []
    for a, b in zip(came, at):
        if np.minimum(np.r_[a, b], [W, H, W, H] - np.r_[a, b]).min() > 12 and all(np.abs(a - m[0]).max() > 40 for m in marks):
            marks.append((a, b))
            cv2.circle(g, tuple(np.round(a * 16).astype(int).tolist()), 6 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
    out = L.straighten(g, [z, *S], L.straight_grid((W, H), bend), bend['middle'])[:, :, 0].astype(float)
    yy, xx = np.mgrid[-12:13, -12:13]
    for a, b in marks:
        x0, y0 = np.round(b).astype(int)
        q = out[y0 - 12:y0 + 13, x0 - 12:x0 + 13]
        assert np.hypot(x0 + (q * xx).sum() / q.sum() - b[0], y0 + (q * yy).sum() / q.sum() - b[1]) < 0.15
