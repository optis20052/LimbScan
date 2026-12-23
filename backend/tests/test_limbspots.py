"""The limb's own spots (limbscan/limbspots.py): found again from photo to photo on skin in the shade, and where they
start in space. And what is made of them later: where the photos hardly hold to each other (posefit._give)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Ro

from limbscan import limbspots as S

cv2 = pytest.importorskip('cv2')
pycolmap = pytest.importorskip('pycolmap')
W, H, F = 480, 640, 700.0
CAM = pycolmap.Camera(model='OPENCV', width=W, height=H, params=[F, F, W / 2, H / 2, 0, 0, 0, 0], camera_id=1)


def skin(rng):
    """A skin's pattern, periodic along x: faint blotches of a few pixels."""
    g = rng.normal(0, 1, (512, 1024)).astype(np.float32)
    g = np.hstack([g, g, g])
    g = sum(cv2.GaussianBlur(g, (0, 0), s) * s for s in (1.5, 3, 6))[:, 1024:2048]
    return g / g.std()


def arm(tex, R, C, light, seed):
    """An upright arm, 40 mm thick and 300 long about the origin, as a camera at C (mm) turned by R (camera to world) sees
    it: (grey picture, cut-out, the place on the arm at every pixel). light: grey levels of its lit side; the other is in
    the shade, a tenth of that; the pattern is 4 % of the light."""
    y, x = np.mgrid[:H, :W] + 0.5
    d = np.stack([(x - W / 2) / F, (y - H / 2) / F, np.ones_like(x)], -1) @ R.T
    a, b, c = d[..., 0] ** 2 + d[..., 2] ** 2, d[..., 0] * C[0] + d[..., 2] * C[2], C[0] ** 2 + C[2] ** 2 - 40.0 ** 2
    q = b * b - a * c
    s = (-b - np.sqrt(np.maximum(q, 0))) / a
    P = C + d * s[..., None]
    on = (q > 0) & (np.abs(P[..., 1]) < 150)
    way = np.arctan2(P[..., 0], P[..., 2])
    t = cv2.remap(tex, ((way / (2 * np.pi) % 1) * 1023).astype(np.float32), ((P[..., 1] + 150) / 300 * 511).astype(np.float32), cv2.INTER_LINEAR)
    lit = light * (0.1 + 0.9 * np.clip(np.cos(way - 1.0), 0, 1))
    g = np.where(on, lit * (1 + 0.04 * t), 150)
    return np.clip(g + np.random.default_rng(seed).normal(0, 0.5, g.shape), 0, 255).round().astype(np.uint8), on, P


def around(deg):
    """A camera 350 mm from the arm, looking at it, y down."""
    a = np.radians(deg)
    C = np.array([np.sin(a), 0, np.cos(a)]) * 350
    z = -C / 350
    return np.column_stack([np.cross([0, 1.0, 0], z), [0, 1.0, 0], z]), C


def walk(turns, tex=None, light=160):
    tex = skin(np.random.default_rng(0)) if tex is None else tex
    names, photos, masks, R, C, P = [], [], {}, {}, [], []
    for i, a in enumerate(turns):
        n = f'p{i:04d}.jpg'
        Ri, Ci = around(a)
        g, on, at = arm(tex, Ri, Ci, light, i)
        names.append(n), photos.append((n, g)), C.append(Ci), P.append(at)
        masks[n], R[n] = on, Ri
    return names, photos, masks, R, np.array(C), P


def places(t, P):
    """Where each sighting lies on the arm."""
    u, v = np.floor(t['UV'][:, 0]).astype(int), np.floor(t['UV'][:, 1]).astype(int)
    return np.array([P[i][b, a] for i, a, b in zip(t['I'], u, v)])


def test_the_same_spots_from_photo_to_photo():
    names, photos, masks, R, C, P = walk(np.arange(8) * 9.0)
    t = S.find(photos, masks, R)
    assert t['names'] == names and min(t['held']) > 100
    q = places(t, P)
    n = np.bincount(t['P'])
    assert n.min() >= 2
    mid = np.stack([np.bincount(t['P'], q[:, k]) for k in range(3)], 1) / n[:, None]
    off = np.linalg.norm(q - mid[t['P']], axis=1)
    print(f'{len(n)} spots, seen {np.median(n):.0f} times, {np.median(off):.2f} mm apart, {100 * (off > 3).mean():.1f} % wrong')
    assert np.median(off) < 0.6 and (off > 3).mean() < 0.02
    # where they start: on the arm, a few mm off for the little that two photos 9 degrees apart know of the depth
    u = 1 / 350
    t = S.place(t, np.array([R[n] for n in names]), C * u, CAM, np.zeros(3), 1000 * u)
    d = np.linalg.norm(t['X'] / u - mid, axis=1)
    print(f'start {np.median(d):.1f} mm off')
    assert len(t['X']) == len(n) and np.median(d) < 6


def test_photos_that_share_nothing_do_not_hold():
    """Two halves of a walk, on two different arms: nothing holds one to the other."""
    a, b = walk(np.arange(5) * 9.0), walk(np.arange(5) * 9.0, skin(np.random.default_rng(5)))
    photos = a[1] + [(n.replace('p', 'q'), g) for n, g in b[1]]
    masks, R = dict(a[2]), dict(a[3])
    masks.update({n.replace('p', 'q'): m for n, m in b[2].items()})
    R.update({n.replace('p', 'q'): r for n, r in b[3].items()})
    t = S.find(photos, masks, R)
    assert t['held'][4] == 0 and min(t['held'][:4] + t['held'][5:]) > 100
    assert S.find(photos[:3], masks, R) is None  # (too few photos)
    blank = [(n, np.full_like(g, 90)) for n, g in photos]
    assert S.find(blank, masks, R) is None       # (nothing to see on them)


def test_without_the_rust_library(monkeypatch):
    from limbscan import fastsolve
    _, photos, masks, R, _, _ = walk(np.arange(4) * 9.0)
    if not fastsolve.available():
        pytest.skip('limbsolve is not built')
    a = S.find(photos, masks, R)
    monkeypatch.setattr(fastsolve, 'available', lambda: False)
    b = S.find(photos, masks, R)
    assert a['held'] == b['held'] and all((a[k] == b[k]).all() for k in ('I', 'P', 'UV'))


def test_how_a_turn_changes():
    w = np.random.default_rng(0).normal(0, 0.4, (50, 3))
    w[0], w[1] = 0, 1e-6
    J, h = S.left_turn(w), 1e-6
    for k in np.eye(3):
        d = (Ro.from_rotvec(w + h * k) * Ro.from_rotvec(w).inv()).as_rotvec() / h
        assert np.abs(d - J @ k).max() < 1e-5


def test_the_chain_gives_where_little_holds(tmp_path):
    from limbscan.posefit import HELD, _give
    (tmp_path / 'colmap').mkdir()
    job, names = SimpleNamespace(root=tmp_path), [f'p{i:04d}.jpg' for i in range(6)]
    assert _give(job, names).tolist() == [1] * 5  # (a limb that lay still: no such file)
    (tmp_path / 'colmap' / 'held.json').write_text(json.dumps(dict(names=names, held=[500, 50, 100, 0, 7])))
    assert np.allclose(_give(job, names), [1, HELD[0] / 50, 1, HELD[1], HELD[0] / 7])
    # a photo left out: what held the least on the way over it
    assert np.allclose(_give(job, [names[0], names[2], names[3], names[5]]), [HELD[0] / 50, 1, HELD[1]])
