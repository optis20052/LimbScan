"""front_of + let_down: a cupped block the outlines leave filled ends just outside the stereo surface, the rest is not touched."""
import numpy as np
import pytest
import trimesh

from limbscan.hull import FAR, INSIDE, KNOWN_MM, LET_DOWN_MM, _no_specks, front_of, hollow_front, known_stereo, surface


def _views(n=8, height=400.0, out=150.0):
    v = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        c = np.array([30 + out * np.cos(a), 30 + out * np.sin(a), height])
        v.append((np.eye(3), -c, None, None))  # (only the camera's place is used)
    return v


def _floor(z, lo=0.0, hi=60.0):
    """A flat stereo surface at height z, facing up."""
    V = np.array([[lo, lo, z], [hi, lo, z], [hi, hi, z], [lo, hi, z]], float)
    return trimesh.Trimesh(V, [[0, 1, 2], [0, 2, 3]], process=False)


def _top(mesh, x=30.0, y=30.0):
    """The highest point of the surface above (x, y)."""
    V = mesh.vertices
    return V[np.hypot(V[:, 0] - x, V[:, 1] - y) < 3.0][:, 2].max()


def _model(views, stereo):
    occ = np.ones((60, 60, 40), np.float32)  # a solid 40 mm thick
    quiet = lambda *a: None  # noqa: E731
    return surface(occ, np.zeros(3), 1.0), surface(occ, np.zeros(3), 1.0, front=front_of(
        occ, np.zeros(3), 1.0, views, stereo, log=quiet))


@pytest.mark.parametrize('z', [15.0, 24.3, 33.0])
def test_the_cup_is_let_down(z):
    before, after = _model(_views(), _floor(z))
    assert _top(before) > 39.0
    assert abs(_top(after) - (z + LET_DOWN_MM)) < 0.1  # no steps of the grid
    assert after.is_watertight


def test_a_thin_layer_is_left_to_the_outlines():
    before, after = _model(_views(), _floor(38.5))
    assert np.allclose(before.vertices, after.vertices, atol=0.02)


def test_a_surface_seen_from_behind_changes_nothing():
    f = _floor(15.0)
    f = trimesh.Trimesh(f.vertices, f.faces[:, ::-1], process=False)
    before, after = _model(_views(), f)
    assert np.array_equal(before.vertices, after.vertices)


def test_one_photo_is_not_enough():
    before, after = _model(_views(1), _floor(15.0))
    assert np.array_equal(before.vertices, after.vertices)


def test_above_the_tip_of_a_small_bump():
    """22 Dec: the nearest skin is the bump's tip, where every face looks another way: the spots above it came out beside or
    behind the surface, and a 5 mm spike was left standing in a palm."""
    f = _grid(15.0, (0, 0), (60, 60))
    tip = np.flatnonzero((np.abs(f.vertices[:, :2] - 30) < 0.1).all(1))
    assert len(tip) == 1
    f.vertices[tip, 2] += 4.0
    z = front_of(np.ones((60, 60, 40), np.float32), np.zeros(3), 1.0, _views(), f, log=QUIET)[15, 15]
    assert np.allclose(z[10:13], [1.0, 3.0, 5.0], atol=0.05)  # 20, 22, 24 mm high, the tip at 19


def test_two_hollows_are_both_let_down():
    """(until 22 Dec only the biggest was: a bent elbow took the place of the palm)"""
    occ = np.ones((60, 60, 40), np.float32)
    a, b = _floor(15.0, 0, 26), _floor(25.0, 34, 60)
    f = front_of(occ, np.zeros(3), 1.0, _views(), trimesh.util.concatenate([a, b]), log=lambda *a: None)
    m = surface(occ, np.zeros(3), 1.0, front=f)
    assert abs(_top(m, 13, 13) - 15 - LET_DOWN_MM) < 0.1 and abs(_top(m, 47, 47) - 25 - LET_DOWN_MM) < 0.1
    assert _top(m, 30, 30) > 39.0  # (nothing known there)
    assert f.max() <= FAR


# --- where stereo ends: what is believed of it, and the look beyond it (22 Dec) ---
QUIET = lambda *a: None  # noqa: E731


def _grid(z, lo, hi, step=1.0):
    """A flat surface at height z over lo..hi (x, y), facing up, with a vertex every step mm."""
    x, y = np.arange(lo[0], hi[0] + 1e-6, step), np.arange(lo[1], hi[1] + 1e-6, step)
    V = np.stack([*(a.ravel() for a in np.meshgrid(x, y, indexing='ij')), np.full(len(x) * len(y), z)], 1)
    i = np.arange(len(V)).reshape(len(x), len(y))
    a, b, c, d = (k.ravel() for k in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    return trimesh.Trimesh(V, np.r_[np.c_[a, b, c], np.c_[a, c, d]], process=False)


def test_only_what_stereo_really_saw_is_known():
    """The surface bridged beyond its points is a guess (a palm in the shade), and so are its islets."""
    seen, islet = _grid(10.0, (0, 0), (30, 30)), _grid(10.0, (50, 0), (58, 8))
    closed = trimesh.util.concatenate([_grid(10.0, (0, 0), (40, 30)), islet])
    k = known_stereo(trimesh.util.concatenate([seen, islet]), closed)
    assert 32 < k.vertices[:, 0].max() < 30 + KNOWN_MM + 0.01
    assert k.area > 900


def test_behind_the_skin_is_flesh():
    f = front_of(np.ones((60, 60, 40), np.float32), np.zeros(3), 1.0, _views(), _grid(30.0, (0, 0), (60, 60)), log=QUIET)
    z = f[15, 15]  # (a cell every 2 mm)
    assert z[17] > 0 and z[13] < 0  # in front of the surface, just behind it
    assert z[11] == INSIDE and z[2] == -FAR  # 8 mm behind it, and 26: nothing known of what lies there


def _look(cells):
    """A far look that answers with these (cells, mm in front of the skin)."""
    return lambda mesh, depth, origin, step, size: (np.ravel_multi_index(np.array(cells[0]).T, size), np.array(cells[1], np.float32))


def _half_known():
    """A block 40 mm thick; stereo saw its left half, 25 mm high; the photos show the right half 15 mm high."""
    occ = np.ones((60, 60, 40), np.float32)
    st = _grid(25.0, (0, 0), (30, 60))
    c = [(i, j, k) for i in range(16, 30) for j in range(30) for k in range(20)]
    return occ, st, (c, [min(FAR, 2.0 * k - 15.0) for _, _, k in c])


def test_the_look_empties_what_stereo_cannot_see():
    occ, st, cells = _half_known()
    m = surface(occ, np.zeros(3), 1.0, front=hollow_front(occ, np.zeros(3), 1.0, _views(), st, st, _look(cells), log=QUIET))
    assert abs(_top(m, 13, 30) - 25 - LET_DOWN_MM) < 0.1 and abs(_top(m, 47, 30) - 15 - LET_DOWN_MM) < 0.1
    alone = surface(occ, np.zeros(3), 1.0, front=hollow_front(occ, np.zeros(3), 1.0, _views(), st, st, None, log=QUIET))
    assert _top(alone, 47, 30) > 39.0


def test_the_look_never_empties_the_flesh_behind_known_skin():
    occ, st, _ = _half_known()
    c = [(i, j, k) for i in range(3, 12) for j in range(5, 25) for k in range(7, 10)]  # (7..11 mm below the skin)
    a = hollow_front(occ, np.zeros(3), 1.0, _views(), st, st, None, log=QUIET)
    b = hollow_front(occ, np.zeros(3), 1.0, _views(), st, st, _look((c, [6.0] * len(c))), log=QUIET)
    assert np.array_equal(_no_specks(a), b)


def test_a_look_that_fails_leaves_the_stereo_surface():
    occ, st, _ = _half_known()

    def broken(*a):
        raise RuntimeError('no GPU')
    a = hollow_front(occ, np.zeros(3), 1.0, _views(), st, st, None, log=QUIET)
    for look in (broken, lambda *a: None):
        assert np.array_equal(a, hollow_front(occ, np.zeros(3), 1.0, _views(), st, st, look, log=QUIET))


def test_a_speck_between_emptied_places_goes_with_them():
    f = np.full((40, 40, 20), -FAR, np.float32)
    f[5:35, 5:35, 8:] = 4.0
    small, wide, flesh = (slice(10, 13), slice(10, 13)), (slice(20, 28), slice(20, 28)), (slice(10, 12), slice(28, 30))
    f[small] = f[wide] = -FAR
    f[flesh] = INSIDE
    g = _no_specks(f.copy())
    assert (g[small][..., 10:18] == 4.0).all()
    assert (g[22:26, 22:26] == -FAR).all() and (g[flesh] == INSIDE).all()  # a finger-wide one stays, and known flesh
    assert np.array_equal(g[f > -FAR], f[f > -FAR])


def test_flesh_the_photos_see_through_goes_only_between_emptied_places():
    """22 Dec: behind a wrong bit of stereo surface, 'flesh' stood as a 5 mm spike in an emptied palm."""
    f = np.full((40, 40, 20), -FAR, np.float32)
    f[5:35, 5:35, 8:] = 4.0
    seen, unseen, edge = (slice(10, 13), slice(10, 13)), (slice(20, 23), slice(20, 23)), (slice(0, 5), slice(15, 20))
    for c in (seen, unseen, edge):
        f[c] = INSIDE
    torn = np.flatnonzero(f == INSIDE)
    at = np.stack(np.unravel_index(torn, f.shape), 1)
    torn = torn[(at[:, 0] < 13)]  # (all but `unseen`)
    g = _no_specks(f.copy(), torn)
    assert (g[seen][..., 10:18] == 4.0).all()
    assert (g[unseen] == INSIDE).all() and (g[0:3, 15:20] == INSIDE).all()
    assert np.array_equal(g[f > 0], f[f > 0])


def test_a_narrow_gash_is_not_emptied(monkeypatch):
    """22 Dec: the stereo surface curled inwards at its edge and cut a gash 2 mm wide deep into a fingertip."""
    from limbscan import hull
    occ = np.zeros((80, 80, 80), np.float32)
    occ[10:70, 10:70, 10:70] = 1
    f = np.full((40, 40, 40), -FAR, np.float32)
    gash, hollow = (slice(20, 21), slice(28, 32), slice(29, 35)), (slice(8, 18), slice(8, 24), slice(31, 35))
    f[gash] = f[hollow] = 4.0
    monkeypatch.setattr(hull, 'known_stereo', lambda *a: None)
    monkeypatch.setattr(hull, 'front_of', lambda *a, **k: f.copy())
    hand = (np.array([40, 40, 0], np.float32), np.array([0, 0, 1], np.float32), 0.12)
    g = hollow_front(occ, np.zeros(3), 1.0, _views(), None, None, log=QUIET, hand=hand)
    assert (g[gash][..., :-1] == -FAR).all() and (g[hollow] == 4.0).all()
    assert (hollow_front(occ, np.zeros(3), 1.0, _views(), None, None, log=QUIET)[gash] == 4.0).all()  # (no hand: as it is)
