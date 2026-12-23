"""The hand girth is taken at one fixed place from the wrist, wherever the thumb happens to come apart in the model."""
import numpy as np
import trimesh

from limbscan.measure import measure


def _arm(hand=170.0, web=0.0):
    """A forearm, a wrist at z = 0 and a hand along +z, with a thumb that comes apart from `75 + web` mm on."""
    z = np.r_[np.arange(-110.0, hand, 2.0), hand]
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    half = np.interp(z, [-110, 0, 80, hand - 10, hand], [38, 28, 48, 34, 8])  # half width; thickness stays flat
    thick = np.interp(z, [-110, 0, hand - 10, hand], [30, 20, 14, 5])
    V = np.concatenate([np.c_[w * np.cos(a), t * np.sin(a), np.full(96, q)] for w, t, q in zip(half, thick, z)])
    F = []
    for k in range(len(z) - 1):
        i = np.arange(96) + 96 * k; j = np.roll(np.arange(96), -1) + 96 * k
        F += [np.c_[i, j, j + 96], np.c_[i, j + 96, i + 96]]
    n = len(V)
    V = np.vstack([V, [0, 0, z[0]], [0, 0, z[-1]]])
    r = np.arange(96); q = np.roll(r, -1)
    F += [np.c_[q, r, np.full(96, n)], np.c_[r + n - 96, q + n - 96, np.full(96, n + 1)]]
    body = trimesh.Trimesh(V, np.vstack(F), process=False)
    thumb = trimesh.creation.capsule(height=40, radius=9, count=[24, 24])
    thumb.apply_translation([62, 0, 85 + web])
    return trimesh.util.concatenate([body, thumb])


def _hand(mesh, hand=170.0):
    m = measure(mesh, tip=np.array([0, 0, hand]), axis=(np.zeros(3), np.array([0, 0, -1.0])))
    return m['landmarks']['wrist'], m['landmarks'].get('hand_max')


def test_same_place_wherever_the_thumb_splits():
    w, a = _hand(_arm(web=20.0))
    _, b = _hand(_arm(web=26.0))
    assert abs((w['s_mm'] - a['s_mm']) - 65.0) < 0.01 and a['from_wrist_mm'] == -65.0
    assert abs(a['girth_mm'] - b['girth_mm']) < 1.0


def test_small_hand_in_proportion():
    w, h = _hand(_arm(hand=110.0), hand=110.0)
    assert abs(h['from_wrist_mm'] + 0.42 * w['s_mm']) < 0.01 and -h['from_wrist_mm'] < 55


def test_partly_scanned_hand_has_no_hand_girth():
    m = _arm()
    m = m.slice_plane([0, 0, 60], [0, 0, -1])
    _, h = _hand(m, hand=60.0)
    assert h is None


def test_the_wrist_holds_still_in_a_flat_valley():
    """A valley flat to 0.2 % over 30 mm: noise of the size two nearly equal models differ by must not carry the wrist along."""
    from limbscan.measure import _valley_vertex
    arc = np.arange(0.0, 330.0, 5.0)
    rng = np.random.default_rng(0)
    got, old = [], []
    for k in range(200):
        g = 170 + 0.004 * np.clip(arc - 170, 0, None) ** 2 + 0.06 * np.clip(165 - arc, 0, None) ** 1.6 + rng.normal(0, .25, len(arc))
        m = int(np.argmin(np.where((arc > 120) & (arc < 230), g, 999)))
        near = g < g[m] * 1.02
        lo = hi = m
        while near[lo - 1]:
            lo -= 1
        while near[hi + 1]:
            hi += 1
        got.append(_valley_vertex(arc, g, m, lo, hi, 0))
        old.append(0.5 * (arc[lo] + arc[hi]))
    assert np.std(got) < 0.7 and np.std(got) < 0.75 * np.std(old)
    assert 160 < np.mean(got) < 185


def test_the_wrist_without_a_hand_is_the_middle_of_its_valley():
    from limbscan.measure import _valley_vertex
    arc = np.arange(0.0, 200.0, 5.0)
    g = 170 + 0.004 * arc ** 2  # (the scan ends at the wrist: no rise toward a hand)
    assert _valley_vertex(arc, g, 0, 0, 6, 0) == 15.0
