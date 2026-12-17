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
