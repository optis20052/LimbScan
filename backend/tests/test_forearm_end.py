"""The scanned arm ends just below the elbow, cut straight, and is measured square to the forearm however the hand is bent."""
import types

import numpy as np
import pytest
import trimesh

from limbscan import measure as M
from limbscan import postprocess as P


def _tube(path, ra, rb=None, n=96):
    """A closed tube round `path` (k x 3), ra x rb mm half widths at each point (rb along the bend's own direction)."""
    path, ra = np.asarray(path, float), np.broadcast_to(ra, len(path)).astype(float)
    rb = ra if rb is None else np.broadcast_to(rb, len(path)).astype(float)
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    e = np.array([1.0, 0, 0])  # (every path here lies in the plane x = 0)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.concatenate([p + r * np.cos(a)[:, None] * e + q * np.sin(a)[:, None] * np.cross(d, e)
                        for p, d, r, q in zip(path, t, ra, rb)])
    i = np.arange(n)
    j = np.roll(i, -1)
    F = [np.r_[np.c_[i, j, j + n], np.c_[i, j + n, i + n]] + n * k for k in range(len(path) - 1)]
    m = len(V)
    F += [np.c_[j, i, np.full(n, m)], np.c_[i + m - n, j + m - n, np.full(n, m + 1)]]
    m = trimesh.Trimesh(np.vstack([V, path[0], path[-1]]), np.vstack(F), process=False)
    if m.volume < 0:
        m.invert()
    return m


def _arm(bend=0.0, fore=230.0, elbow=0.0, upper=0.0):
    """A hand (170 mm, bent back by `bend` degrees at the wrist, z = 0), a forearm down to z = -fore and, bent by `elbow`
    degrees there, `upper` mm of the upper arm. Even forearm: 60 mm wide at the wrist, 90 at the elbow."""
    b, e = np.deg2rad(bend), np.deg2rad(elbow)
    s = np.arange(170.0, 0, -4)
    hand = np.c_[0 * s, s * np.sin(b), s * np.cos(b)]
    z = np.linspace(0.0, fore, int(fore / 2))  # (no ring of corners at a round number of mm)
    path = np.vstack([hand, np.c_[0 * z, 0 * z, -z]])
    r = np.r_[np.interp(s, [0, 80, 170], [30, 50, 10]), np.interp(z, [0, fore], [30, 45])]
    q = np.r_[np.interp(s, [0, 80, 170], [30, 22, 8]), np.interp(z, [0, fore], [30, 45])]
    if upper:
        u = np.linspace(2.0, upper, int(upper / 2))
        path = np.vstack([path, np.c_[0 * u, u * np.sin(e), -fore - u * np.cos(e)]])
        r, q = np.r_[r, np.full(len(u), 45.0)], np.r_[q, np.full(len(u), 45.0)]
    up = -np.array([0, np.sin(b), np.cos(b)])  # (from the fingers to the wrist: what the photos give as the arm's direction)
    return _tube(path, r, q), up


def _skin(mesh, below=None, n=60000):
    """Points measured on the skin (as the stereo gives them), only up to `below` mm above the wrist."""
    p = trimesh.sample.sample_surface(mesh, n, seed=0)[0]
    return p if below is None else p[(-p[:, 2] < below) | (p[:, 0] < 0)]


def test_cut_below_a_bent_elbow():
    m, up = _arm(elbow=80, upper=120)
    place, way, at = M.forearm_end(m, np.zeros(3), up)
    assert 170 <= at < 230
    assert np.degrees(np.arccos(way @ [0, 0, -1.0])) < 4       # square to the forearm, not to the upper arm
    assert abs(-place[2] - at) < 3 and np.hypot(*place[:2]) < 5  # its middle


def test_cut_below_an_end_that_no_photo_shows():
    """The closed surface rounds itself off beyond the last measured skin."""
    m, up = _arm(fore=200)
    dome = trimesh.creation.icosphere(subdivisions=4, radius=43)
    dome.apply_translation([0, 0, -200])
    m = trimesh.boolean.union([m, dome], engine='manifold')
    at = M.forearm_end(m, np.zeros(3), up)[2]
    assert 185 <= at <= 215


def test_cut_where_the_measured_skin_ends():
    """One side of the arm has no measured skin from 200 mm on, though it runs on as smoothly as before."""
    m, up = _arm(fore=300)
    assert M.forearm_end(m, np.zeros(3), up) is None or M.forearm_end(m, np.zeros(3), up)[2] > 250
    at = M.forearm_end(m, np.zeros(3), up, points=_skin(m, below=200))[2]
    assert 185 <= at <= 205


def test_a_side_that_was_never_measured_is_no_end():
    m, up = _arm(fore=300)
    p = _skin(m)
    p = p[~((np.abs(np.arctan2(p[:, 1], p[:, 0])) < 0.5) & (p[:, 2] < -10))]  # (a dark side, all along the arm)
    e = M.forearm_end(m, np.zeros(3), up, points=p)
    assert e is None or e[2] > 250


@pytest.mark.parametrize('size', [5, 14])
def test_a_swelling_in_the_forearm_is_not_its_end(size):
    m, up = _arm(fore=300, elbow=80, upper=120)
    ball = trimesh.creation.icosphere(subdivisions=3, radius=size)
    ball.apply_translation([0, 40, -190])
    lump = trimesh.boolean.union([m, ball], engine='manifold')
    at = M.forearm_end(m, np.zeros(3), up)[2]
    assert at > 230 and abs(M.forearm_end(lump, np.zeros(3), up)[2] - at) <= 5


@pytest.mark.parametrize('bend', [0, 30, 55])
def test_girths_square_to_the_forearm(bend):
    """However far the hand is bent back, the girths of an even forearm are those of its own round sections."""
    m, up = _arm(bend=bend, fore=230)
    b = np.deg2rad(bend)
    r = M.measure(m, tip=170 * np.array([0, np.sin(b), np.cos(b)]), axis=(np.zeros(3), up))
    w = r['landmarks']['wrist']['s_mm']
    c, t = r['_centreline'], r['_tangents']
    for dd in (100, 150):
        i = int(np.argmin(np.abs(np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))] - w - dd)))
        z = -c[i][2]
        true = 2 * np.pi * np.interp(z, [0, 230], [30, 45])
        assert np.degrees(np.arccos(min(1, abs(t[i][2])))) < 5
        assert abs(r['landmarks'][f'wrist_plus_{dd}']['girth_mm'] - true) < 0.02 * true


def test_the_last_station_stays_on_the_cut_arm():
    m, up = _arm(elbow=80, upper=120)
    end = M.forearm_end(m, np.zeros(3), up)
    r = M.measure(m, tip=np.array([0, 0, 170.0]), axis=(np.zeros(3), up), end=end[0])
    assert 'wrist_plus_150' in r['landmarks']
    assert r['length_mm'] <= 170 + end[2] + 6


def test_the_model_is_closed_and_its_cut_flat():
    m, up = _arm(elbow=80, upper=120)
    m.visual.vertex_colors = np.full((len(m.vertices), 4), 200, np.uint8)
    end = M.forearm_end(m, np.zeros(3), up)
    r = M.measure(m, tip=np.array([0, 0, 170.0]), axis=(np.zeros(3), up), end=end[0])
    job = types.SimpleNamespace(log=lambda *a: None)
    c = P.clean_model(job, m, m, r['_centreline'], wrist_s=r['landmarks']['wrist']['s_mm'], end=end)
    assert c.is_watertight
    d = (np.asarray(c.vertices) - end[0]) @ end[1]
    assert -8 < d.max() < 0.01                                   # nothing beyond the cut
    flat = c.area_faces[(d[c.faces] > d.max() - 1e-3).all(1)].sum()
    ring = 2 * np.pi * np.interp(end[2], [0, 230], [30, 45])
    assert abs(flat - ring ** 2 / (4 * np.pi)) < 0.05 * flat      # one flat face over the whole section
    s = P._own_cap(c, *end[:2])
    cap = (((np.asarray(s.vertices) - end[0]) @ end[1])[s.faces] > d.max() - 1e-3).all(1)
    assert not set(np.asarray(s.faces)[cap].ravel()) & set(np.asarray(s.faces)[~cap].ravel())  # its own corners
    assert len(s.faces) == len(c.faces) and len({tuple(v) for v in np.asarray(s.visual.vertex_colors)[np.unique(s.faces[cap])]}) == 1


def _bent(elbow, upper, bend=0.0):
    """_arm with a rounded elbow at z = -230 and `upper` mm of the upper arm, one clean skin."""
    m, up = _arm(bend=bend)
    e = np.deg2rad(elbow)
    d = np.linspace(0.0, upper, int(upper / 2))
    ball = trimesh.creation.icosphere(subdivisions=5, radius=45)
    ball.apply_translation([0, 0, -230])
    return trimesh.boolean.union([m, ball, _tube(np.c_[0 * d, d * np.sin(e), -230 - d * np.cos(e)], 45.0)], engine='manifold'), up


def _past(elbow, upper, keep=None):
    """The arm bent by `elbow` degrees with `upper` mm of the upper arm, cut past the elbow; keep: which skin points were measured."""
    m, up = _bent(elbow, upper)
    end = M.forearm_end(m, np.zeros(3), up)
    p = _skin(m)
    return M.past_joint(m, end, p if keep is None else p[keep(p)])


@pytest.mark.parametrize('elbow', [45, 90, 125])
def test_with_the_elbow_cut_across_the_upper_arm(elbow):
    e = np.deg2rad(elbow)
    way = np.array([0, np.sin(e), -np.cos(e)])
    place, b, mm, seen = _past(elbow, 220)
    assert np.degrees(np.arccos(b @ way)) < 6                      # square to the upper arm
    along = (place - [0, 0, -230]) @ way
    assert 195 < along < 218                                       # just before its end
    assert np.linalg.norm(place - ([0, 0, -230] + along * way)) < 6  # its middle
    assert mm > 100 and seen > 97


def test_with_the_elbow_cut_where_the_photos_end():
    """The underside of the upper arm in no photo, and none of it from 140 mm on (a sleeve)."""
    place, b, mm, seen = _past(90, 220, keep=lambda p: ~((p[:, 1] > 60) & (p[:, 2] < -260)) & (p[:, 1] < 140))
    assert np.degrees(np.arccos(b @ [0, 1.0, 0])) < 10
    assert 120 < place[1] < 142
    assert 70 < seen < 95


def test_too_little_of_the_upper_arm():
    assert _past(90, 60) is None
    assert _past(90, 220, keep=lambda p: p[:, 1] < 55) is None  # (the sleeve ends at the elbow)


@pytest.mark.parametrize('elbow', [90, 125])
def test_the_model_with_the_elbow_keeps_its_hand(elbow):
    """Closed, cut flat across the upper arm, and nothing of the hand or the forearm is cut off with it, though the hand bent
    over reaches as far."""
    m, up = _bent(elbow, 220, bend=-60)
    m.visual.vertex_colors = np.full((len(m.vertices), 4), 200, np.uint8)
    end = M.forearm_end(m, np.zeros(3), up)
    past = M.past_joint(m, end, _skin(m))
    job = types.SimpleNamespace(log=lambda *a: None)
    tip = 170 * np.array([0, np.sin(np.deg2rad(-60)), np.cos(np.deg2rad(-60))])
    r = M.measure(m, tip=tip, axis=(np.zeros(3), up), end=end[0])
    c = P.clean_model(job, m, m, r['_centreline'], wrist_s=r['landmarks']['wrist']['s_mm'], end=past, joint=end[:2])
    assert c.is_watertight
    short = P.clean_model(job, m, m, r['_centreline'], wrist_s=r['landmarks']['wrist']['s_mm'], end=end)
    hand = [x.vertices[(x.vertices[:, 2] > -90) & (x.vertices[:, 1] < 60)] for x in (short, c)]
    assert max(np.abs(trimesh.proximity.signed_distance(x, h[::20])).max() for x, h in zip((c, short), hand)) < 1
    q = np.asarray(c.vertices) - past[0]
    near = np.linalg.norm(q, axis=1) < 100
    assert -8 < (q[near] @ past[1]).max() < 0.01
    s = P._own_cap(c, *past[:2])
    assert len(s.vertices) > len(c.vertices) and len(s.faces) == len(c.faces)


def test_laid_on_inwards_only(tmp_path):
    """The outline model gives way to the fitted surface where it lies outside it, never the other way round."""
    from limbscan import posefit
    fit, up = _arm(fore=230)
    job = types.SimpleNamespace(root=tmp_path)
    (tmp_path / 'posefit').mkdir()
    np.savez(tmp_path / 'posefit' / 'in.npz', wrist=np.zeros(3), axis=np.array([0, 0, -1.0]), up=up)
    np.savez(tmp_path / 'posefit' / 'out.npz', V=np.asarray(fit.vertices), F=np.asarray(fit.faces), end=200.0)
    hull = fit.copy()
    V = np.array(hull.vertices)
    n = np.asarray(fit.vertex_normals)
    out = V[:, 0] > 0
    V += np.where(out, 4.0, -4.0)[:, None] * n                    # one half 4 mm outside, the other 4 mm inside
    moved = np.asarray(posefit.lay_on(job, trimesh.Trimesh(V, hull.faces, process=False), log=lambda *a: None).vertices) - V
    along = (moved * n).sum(1)
    mid = (-V[:, 2] > 60) & (-V[:, 2] < 140)
    assert along.max() < 0.05
    assert np.median(along[mid & out]) < -4 + posefit.LEAVE_MM + 0.3
    assert np.abs(moved[~out]).max() < 0.05
