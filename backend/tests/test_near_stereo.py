"""hull.near_stereo: what is kept of the outline solid. A limb seen from above only stays whole underneath, a thick one
stays full, a body part that is not the limb goes."""
import numpy as np
import trimesh

from limbscan import hull


def _tube(radius, length, seen=np.pi + 0.2):
    """The upper side of a level limb (what photos from one height show of it), or more of it."""
    a, z = np.meshgrid((np.pi - seen) / 2 + np.linspace(0, seen, 40), np.linspace(0, length, 60), indexing='ij')
    v = np.stack([radius * np.cos(a), radius * np.sin(a), z], -1).reshape(-1, 3)
    i = np.arange(39)[:, None] * 60 + np.arange(59)
    f = np.stack([i, i + 60, i + 1, i + 1, i + 60, i + 61], -1).reshape(-1, 3)
    return trimesh.Trimesh(v, f, process=False)


def _solid(radius, length, origin, shape):
    x, y, z = [origin[k] + np.arange(shape[k], dtype=float) for k in range(3)]
    r2 = x[:, None, None] ** 2 + y[None, :, None] ** 2
    return ((r2 <= radius ** 2) & (z[None, None] >= 0) & (z[None, None] <= length)).astype(np.float32)


def test_a_side_no_photo_sees_is_kept_whole():
    for radius, seen in ((40, np.pi + 0.2), (55, np.pi + 0.2), (85, 1.9 * np.pi)):  # a forearm, a calf, a thigh all round
        n = 2 * radius + 60
        origin = np.array([-n / 2, -n / 2, -20.0])
        occ = _solid(radius, 200, origin, (n, n, 240))
        kept = hull.near_stereo(_tube(radius, 200, seen), occ, origin, 1.0)
        assert (kept != occ).sum() < 0.001 * occ.sum(), radius


def test_what_is_not_the_limb_goes():
    origin = np.array([-60.0, -60.0, -20.0])
    occ = _solid(40, 200, origin, (400, 120, 240))
    limb = occ.sum()
    occ[260:380, 20:100, 40:200] = 1.0  # a shoulder 160 mm beside it
    kept = hull.near_stereo(_tube(40, 200), occ, origin, 1.0)
    assert kept[260:].sum() == 0 and abs(kept.sum() - limb) < 0.001 * limb
    # one that reaches into the limit is cut there, not kept or dropped whole
    occ[140:260, 20:100, 40:200] = 1.0
    kept = hull.near_stereo(_tube(40, 200), occ, origin, 1.0)
    edge = np.flatnonzero(kept[:, 60, 120])[-1] + origin[0] - 40
    assert abs(edge - hull.NEAR_MM) < 8
