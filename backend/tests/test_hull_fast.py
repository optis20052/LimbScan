"""The faster pieces of the outline carving give the same arrays as what they replace (12 Nov)."""
import numpy as np
from scipy import ndimage

from limbscan.hull import _fill_holes


def test_fill_holes_matches_scipy():
    rng = np.random.default_rng(0)
    for n in range(12):
        x = ndimage.gaussian_filter(rng.random((40, 36, 44)), 2.0 + n % 3) > 0.5  # blobs with holes, some on the border
        if n % 4 == 0:
            x[:] = False
        if n % 4 == 1:
            x[3:30, 3:30, 3:30] = True
            x[10:20, 10:20, 10:20] = False  # a closed hole
            x[10:20, 10:20, 0:12] = False  # and a tunnel to the outside (stays open)
        assert np.array_equal(_fill_holes(x), ndimage.binary_fill_holes(x))


def test_widen_convex_matches_dilate():
    import cv2
    from limbscan.sam import _widen_convex
    rng = np.random.default_rng(1)
    for _ in range(60):
        h, w = int(rng.integers(120, 500)), int(rng.integers(120, 400))
        r = int(rng.integers(1, 120))
        near = np.zeros((h, w), np.uint8)
        pts = (rng.random((int(rng.integers(3, 10)), 2)) * [w * 1.2, h * 1.2] - [w * 0.1, h * 0.1]).astype(np.int32)
        cv2.fillConvexPoly(near, cv2.convexHull(pts), 1)
        want = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        assert np.array_equal(_widen_convex(near, r), want)


def test_gauss_matches_scipy():
    from limbscan.hull import _gauss
    rng = np.random.default_rng(2)
    for shape, sigma in (((210, 170, 190), 3.0), ((160, 200, 180), 1.2), ((30, 20, 25), 2.0)):
        a = (rng.random(shape) > 0.5).astype(np.float32)
        assert np.array_equal(_gauss(a, sigma, threads=7), ndimage.gaussian_filter(a, sigma))


# --- the Rust kernels (limbscan/fast.py, backend/limbfast): the same cells as the numpy / scipy code (17 Dec) ---
import pytest  # noqa: E402

from limbscan import fast, hull  # noqa: E402

needs_rust = pytest.mark.skipif(fast.lib() is None, reason='limbfast not built (cargo build --release in backend/limbfast)')


def _blobs(rng, shape, p=0.997, grow=4):
    return ndimage.binary_dilation(rng.random(shape) > p, iterations=grow)


@needs_rust
def test_edt_and_within_match_scipy():
    rng = np.random.default_rng(3)
    for shape, p in (((70, 60, 50), 0.999), ((40, 50, 30), 0.5), ((90, 30, 41), 0.9999)):
        t = rng.random(shape) > p
        assert np.array_equal(np.sqrt(fast.edt_sq(t, 4).astype(np.float64)), ndimage.distance_transform_edt(~t))
        for mm, vx in ((5.0, 1.0), (45.0, 1.0), (2.5, 0.5), (5.0, 2.0)):
            assert np.array_equal(hull._within(t, mm, vx), ndimage.distance_transform_edt(~t) * vx <= mm)


@needs_rust
def test_open_ball_matches_binary_opening():
    rng = np.random.default_rng(4)
    for shape in ((50, 60, 45), (64, 40, 70)):
        g = _blobs(rng, shape)
        g[:, :, :6] = True  # a solid touching the border: the erosion sees outside the array as empty
        for r in (1, 3):
            zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
            want = ndimage.binary_opening(g, structure=(xx ** 2 + yy ** 2 + zz ** 2) <= r * r)
            assert np.array_equal(hull._open_ball(g, r), want)


@needs_rust
def test_gauss_sub_matches_scipy():
    rng = np.random.default_rng(5)
    for shape, sigma, pad, step in (((60, 71, 47), 3.0, 11, 2), ((60, 71, 47), 1.2, 11, 2), ((33, 40, 21), 1.5, 2, 1),
                                    ((41, 37, 29), 3.0, 0, 2)):
        g = _blobs(rng, shape)
        want = ndimage.gaussian_filter(np.pad(g, pad).astype(np.float32), sigma)[::step, ::step, ::step]
        assert np.array_equal(fast.gauss_sub(g, pad, sigma, step, 4), want)


def test_along_matches_the_matrix_product():
    rng = np.random.default_rng(6)
    W = np.array([13.3, -86.5, -420.], np.float32)
    u = rng.standard_normal(3)
    u = (u / np.linalg.norm(u)).astype(np.float32)
    for shape, origin, vx in (((40, 55, 33), np.array([-120.37, -301.1, -512.9]), 1.0),
                              ((31, 20, 27), np.array([-80.13, -250.6, -470.2]), 0.5)):
        ii = np.indices(shape).reshape(3, -1).T.astype(np.float32) * vx + np.asarray(origin, np.float32)
        assert np.array_equal(hull._along(shape, origin, vx, (W, u, 0.12)), ((ii - W) @ u).reshape(shape))


class _Cam:
    def __init__(self, model, params):
        self.model_name, self.params = model, params


def _scene(rng, n=14):
    """A few cameras around a blob, their outlines of it (slightly wrong in some) and narrow slits."""
    views = []
    for i in range(n):
        a = 2 * np.pi * i / n
        C = np.array([400 * np.cos(a), 400 * np.sin(a), 60 * np.sin(3 * a)])
        z = -C / np.linalg.norm(C)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z]).astype(np.float32)
        t = (-R @ C).astype(np.float32)
        cam = _Cam('OPENCV', [900.0, 905.0, 240.3, 320.7, 0.08, -0.05, 0.001, -0.002]) if i % 2 else \
            _Cam('PINHOLE', [880.0, 880.0, 239.5, 319.5])
        m = np.zeros((640, 480), np.uint8)
        import cv2
        cv2.ellipse(m, (240 + int(rng.integers(-6, 6)), 320), (90, 150), float(rng.integers(0, 30)), 0, 360, 1, -1)
        cv2.line(m, (240, 200), (240, 300), 0, 3)  # a slit
        views.append((R, t, cam, m.astype(bool)))
    return views


@needs_rust
def test_carve_matches_numpy():
    import cv2
    rng = np.random.default_rng(7)
    views = _scene(rng)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    slits = [cv2.erode((cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool) & ~m).astype(np.uint8),
                       np.ones((3, 3), np.uint8)).astype(bool) for *_, m in views]
    xs = (-100.3 + 1.7 * np.arange(110)).astype(np.float32)
    ys = (-120.1 + 1.7 * np.arange(130)).astype(np.float32)
    zs = (-90.7 + 1.7 * np.arange(100)).astype(np.float32)
    hand = (np.array([0.0, -20.0, 3.0], np.float32), np.array([0.0, 0.6, 0.8], np.float32), 0.12)
    # bit 1: gaps that two photos must see
    gaps = [s + 2 * (cv2.dilate(s.astype(np.uint8), np.ones((9, 9), np.uint8)) & ~m) for s, (*_, m) in zip(slits, views)]
    left = []
    for sl, hd, share in ((None, None, 0.3), (slits, hand, 0.1), (None, hand, 0.1), (gaps, hand, 0.1)):
        want = hull._carve_numpy(xs, ys, zs, views, sl, share, hd, 6)
        got = fast.carve(xs, ys, zs, views, sl, share, 6, hull.MISS_MIN, hd, 4)
        assert want.sum() > 1000 and np.array_equal(got, want)
        left.append(want.sum())
    assert left[3] < left[1] < left[2]


@needs_rust
def test_funnel_rays_match_numpy():
    rng = np.random.default_rng(8)
    solid = _blobs(rng, (60, 50, 40), p=0.995, grow=3)
    idx = np.argwhere(~solid & (rng.random(solid.shape) > 0.9))
    dirs = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)],
                    float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    hull._FUNNEL = (idx, solid, 14, np.array(solid.shape))
    want = np.zeros(len(idx), np.int16)
    for d in dirs:
        want += ~hull._funnel_blocked(d)
    hull._FUNNEL = None
    assert np.array_equal(fast.funnel_free(idx, solid, dirs, 14, 4), want)
