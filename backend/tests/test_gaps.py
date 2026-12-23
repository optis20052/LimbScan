"""Two fingers close together stay two: the gap between them opens on the word of one or two photos that see through it, and
nothing is cut where the stereo surface shows skin (22 Dec: a bridge over a hole stayed between two knuckles)."""
import cv2
import numpy as np
import pytest
import trimesh

from limbscan import hull

F, W, H, FAR_OFF = 2000.0, 700, 900, 400.0  # 5 pixels to a mm: this gap is wider than SLIT_PX


class _Cam:
    model_name, params = 'PINHOLE', [F, F, W / 2, H / 2]


def _bar(x0, x1):
    return trimesh.creation.box(extents=(x1 - x0, 14.0, 60.0), transform=trimesh.transformations.translation_matrix(((x0 + x1) / 2, 0, 0)))


def _view(deg, bars, dent=None):
    """The photo from this side (0: straight through the gap) with the bars' cut-out; dent: a strip of it missing (x0, x1 px)."""
    a = np.radians(deg)
    z = np.array([-np.sin(a), np.cos(a), 0.0])
    x = np.array([np.cos(a), np.sin(a), 0.0])
    R = np.stack([x, np.cross(z, x), z])
    t = np.array([0, 0, FAR_OFF])
    m = np.zeros((H, W), np.uint8)
    for b in bars:
        c = b.vertices @ R.T + t
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(c[:, :2] / c[:, 2:] * F + [W / 2, H / 2]).astype(np.int32)), 1)
    if dent is not None:
        m[:, dent[0]:dent[1]] = 0
    return R.astype(np.float32), t.astype(np.float32), _Cam(), m.astype(bool)


SIDES = (35, 60, 90, 120, 145, 215, 240, 270, 300, 325)  # (none of these sees through a 6 mm gap 14 mm deep)
HAND = (np.array([0, 0, -80.0], np.float32), np.array([0, 0, 1.0], np.float32), 0.12)


def _carved(monkeypatch, views, stereo):
    monkeypatch.setattr(hull, '_views', lambda *a, **k: list(views))
    gaps = None if stereo is None else hull._gaps(stereo, HAND)
    occ, lo, vx, _, _ = hull.carve('', '', (-20, -12, -35), (20, 12, 35), voxel=1.0, hand=HAND, log=lambda *a: None, gaps=gaps)
    return lambda x, y, z: occ[tuple(np.round((np.array([x, y, z]) - lo) / vx).astype(int))] > 0.5


def _skin(*bars):
    return trimesh.util.concatenate(list(bars))


A, B = _bar(-15, -3), _bar(3, 15)


@pytest.mark.parametrize('through', [(3,), (3, 184)])
def test_the_gap_opens(monkeypatch, through):
    views = [_view(d, (A, B)) for d in SIDES + through]
    without = _carved(monkeypatch, views, None)
    assert without(0, 0, 0)  # (a wall between them: two photos are outvoted)
    solid = _carved(monkeypatch, views, _skin(A, B))
    assert not any(solid(0, y, z) for y in (-6, 0, 6) for z in (-25, 0, 25))
    assert all(solid(x, y, 0) for x in (-13, -9, -5, 5, 9, 13) for y in (-5, 0, 5))


def test_without_the_library_the_same(monkeypatch):
    views = [_view(d, (A, B)) for d in SIDES + (3, 184)]
    monkeypatch.setattr(hull, '_views', lambda *a, **k: list(views))
    monkeypatch.setattr(hull, 'CARVE_PROCS', 1)
    grid = lambda: hull.carve('', '', (-20, -12, -20), (20, 12, 20), hand=HAND, log=lambda *a: None, gaps=hull._gaps(_skin(A, B), HAND))[0]  # noqa: E731
    from limbscan import fast
    if fast.lib() is None:
        pytest.skip('no library here')
    want = grid()
    monkeypatch.setattr(fast, 'carve', lambda *a: None)
    assert np.array_equal(grid(), want)


def test_a_ring_missing_from_one_cut_out_cuts_no_finger(monkeypatch):
    """The cut-out of one photo leaves out a strip across a finger: the stereo surface shows skin there."""
    bar = _bar(-9, 9)
    views = [_view(d, (bar,)) for d in SIDES] + [_view(3, (bar,), dent=(335, 365))]
    solid = _carved(monkeypatch, views, _skin(bar))
    assert all(solid(x, y, 0) for x in (-7, 0, 7) for y in (-5, 0, 5))


def test_a_hole_closed_all_round_in_one_cut_out_cuts_no_finger(monkeypatch):
    """22 Dec: the dark rim beside a thumb held in front of a finger, taken for background, cut a notch into the finger. A
    slit as narrow that opens to the background around the hand (two fingers side by side) does cut, on one photo's word."""
    bar = _bar(-9, 9)
    views = [_view(d, (bar,)) for d in SIDES] + [_view(3, (bar,))]
    m = views[-1][3]
    cut = np.zeros_like(m)
    cut[H // 2 - 40:H // 2 + 40, 345:355] = True
    m &= ~cut
    solid = _carved(monkeypatch, views, None)
    assert all(solid(x, y, 0) for x in (-7, 0, 7) for y in (-5, 0, 5))
    m[:H // 2, 345:355] = False
    solid = _carved(monkeypatch, views, None)
    assert not any(solid(0, y, 10) for y in (-5, 0, 5)) and all(solid(x, 0, 10) for x in (-7, 7))


def test_the_gap_in_one_photo():
    v = _view(0, (A, B))
    ray = _scene(_skin(A, B))
    two, one = hull._gap(v, HAND, ray)
    mid = (H // 2, W // 2)
    assert two[mid] and one[mid]
    assert not (two | one)[v[3]].any() and not two[:, :200].any()  # neither the cut-out nor the open background
    assert not hull._gap(v, HAND, _scene(_bar(-15, 15)))[1].any()  # skin there, says stereo
    assert not hull._gap(_view(0, (_bar(-20, -8), _bar(8, 20))), HAND, ray)[0].any()  # 16 mm apart: a missing finger, not a gap


def _scene(m):
    import open3d as o3d
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    return s
