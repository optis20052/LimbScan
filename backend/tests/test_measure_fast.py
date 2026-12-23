"""measure.py's vectorised per-bin statistics give numpy's numbers bit for bit (they replaced loops of np.median,
np.percentile and np.nanmedian calls, ~1 s of every scan)."""
import numpy as np

from limbscan import measure as M


def _old_q90(r, b, nbins):
    out = np.full(nbins, np.nan)
    for k in np.unique(b):
        out[k] = np.percentile(r[b == k], 90)
    return out


def _old_median(r, b, nbins):
    out = np.full(nbins, np.nan)
    for k in np.unique(b):
        out[k] = np.median(r[b == k])
    return out


def test_per_bin_matches_numpy():
    rng = np.random.default_rng(0)
    for trial in range(300):
        n = int(rng.integers(1, 2000))
        nb = int(rng.choice([8, 72]))
        r = rng.gamma(2.0, 20.0, n)
        if trial % 3 == 0:
            r = np.round(r, 1)  # ties
        b = rng.integers(0, nb, n) if trial % 2 else (rng.beta(0.5, 0.5, n) * nb).astype(int) % nb
        assert np.array_equal(M._per_bin(r, b, nb, M._q90), _old_q90(r, b, nb), equal_nan=True)
        assert np.array_equal(M._per_bin(r, b, nb, M._median), _old_median(r, b, nb), equal_nan=True)


def test_nanmedian_rows_matches_numpy():
    import warnings
    rng = np.random.default_rng(1)
    for trial in range(300):
        rmax = rng.gamma(2.0, 20.0, 72)
        rmax[rng.random(72) < rng.random()] = np.nan
        w = np.take(rmax, np.arange(72)[:, None] + np.arange(-3, 4), mode='wrap')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            old = np.array([np.nanmedian(np.take(rmax, range(k - 3, k + 4), mode='wrap')) for k in range(72)])
        assert np.array_equal(M._nanmedian_rows(w), old, equal_nan=True)


def test_hull_points_same_hull():
    import shapely
    from shapely.geometry import MultiPoint
    rng = np.random.default_rng(2)
    for _ in range(50):
        pts = rng.normal(0, 30, (int(rng.integers(8, 3000)), 2))
        a = MultiPoint([tuple(x) for x in pts]).convex_hull
        b = shapely.multipoints(pts).convex_hull
        assert a.length == b.length and a.area == b.area
        assert np.array_equal(np.asarray(a.exterior.coords), np.asarray(b.exterior.coords))
