"""The moved-fingers check on a synthetic hand: still photos are kept, photos whose fingers moved 7 mm are found,
landmark noise and edge-on views do not count."""
import numpy as np

from limbscan.handarm import fingers_moved_rays

RNG = np.random.default_rng(1)


def hand(shift=0.0):
    """21 landmarks (mm) of a flat hand facing +z, fingers up (+y); finger joints moved `shift` mm sideways (x)."""
    P = np.zeros((21, 3))
    P[0] = [0, 0, 0]
    for f, x in enumerate([-30, -10, 10, 30]):  # index .. little: bases 5, 9, 13, 17
        for j in range(4):
            P[5 + 4 * f + j] = [x, 80 + 25 * j, 0]
    for j in range(1, 5):  # thumb
        P[j] = [45 + 12 * j, 30 + 12 * j, 8]
    moving = [3, 4] + [k for k in range(6, 21) if (k - 5) % 4 != 0]
    P[moving, 0] += shift
    return P


def photos(n=48, moved=(), noise=1.0, edge_noise=12.0):
    """`n` cameras 400 mm away on a 280-degree walk round the hand from the palm (y up); rays to each landmark with
    `noise` mm (`edge_noise` when the palm is seen edge-on, like the landmarker)."""
    per = {}
    for i in range(n):
        a = np.radians(-40 + 280 * i / (n - 1))
        c = np.array([400 * np.sin(a), 120, 400 * np.cos(a)])
        P = hand(7.0 if i in moved else 0.0)
        facing = abs(np.cos(a))
        rays = []
        for p in P:
            q = p + RNG.normal(0, noise if facing > 0.4 else edge_noise, 3)
            d = q - c
            rays.append((c, d / np.linalg.norm(d)))
        per[f'p{i:04d}.jpg'] = (c, rays)
    return per


def test_still_hand_keeps_every_photo():
    out, why = fingers_moved_rays(photos())
    assert out == set(), why


def test_fingers_moved_late_in_the_walk_are_found():
    late = set(range(34, 44))  # the back of the hand, late in the walk (scan 4cbe, 10 Nov)
    out, why = fingers_moved_rays(photos(moved=late))
    want = {f'p{i:04d}.jpg' for i in late}
    assert out and out <= want, why
    assert len(out) >= 0.7 * len(want), why


def test_too_many_moved_leaves_all_in():
    out, why = fingers_moved_rays(photos(moved=set(range(0, 20))))
    assert out == set(), why
