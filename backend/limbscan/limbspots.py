"""Walk-around scans: the limb's own spots, followed from photo to photo.

The whole pictures' features (frames.joint_model) hold the cameras in the room, but say little of a limb that moves: skin
in the shade gives 20-150 of a photo's 8000 spots, hardly any of them found again in the next photo, and where the arm
moved quickly nothing linked it before and after (two scans refused for it, 21 Dec: a real arm, and a printed hand
pushed along with the suitcase it lay on). Looked for on the limb alone, with the light evened out inside its cut-out and
the spots kept upright (the phone is), the same photos share 10-50 times as many.

1. `find`: the spots of each photo, matched between photos near each other, each pair checked against one movement, and
   joined into tracks;
2. `place`: where they start in space, for lensshift.solve, which finds the limb's movement from them.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation as Ro

MOST = 6000          # spots per photo
FAINT = 0.006        # SIFT's contrast threshold, on the evened picture
NEAR = 4             # photos this many places apart are matched, and
TURN = 35.0          # deg: any two turned less than this against each other
RATIO, APART = 0.88, 1.0  # a match's angle against the second best's, and at most (radians)
LEAST = 20, 0.3      # a pair counts with this many matches of one movement, and this share of all its matches: of 860 pairs of
#                      photos from opposite sides, which share nothing, 95 % still agree on up to 15 of theirs, the most on 21
MISS = 3.0           # px: for one movement
FIRST = 1 << 50      # the tracks' ids in lensshift.solve, above those of the model's points


def even(c, inside, fine=12.0, wide=24.0, least=1.5):
    """The grey picture c with light and contrast evened out inside the cut-out, flat outside it."""
    import cv2
    f, w = c.astype(np.float32), inside.astype(np.float32)

    def g(a, s):
        return cv2.GaussianBlur(a, (0, 0), s)
    d = (f - g(f * w, fine) / (g(w, fine) + 1e-3)) * w
    s = np.sqrt(g(d * d, wide) / (g(w, wide) + 1e-3)) + least
    return np.clip(128 + 40 * d / s, 0, 255).astype(np.uint8)


def _spots(g, mask):
    """(places (n, 2) px as COLMAP counts them: a pixel's middle at .5, descriptors (n, 128) uint8 as COLMAP's)."""
    import cv2
    ys, xs = np.nonzero(mask)
    if len(ys) < 2000:
        return np.zeros((0, 2)), np.zeros((0, 128), np.uint8)
    y0, y1, x0, x1 = max(ys.min() - 20, 0), ys.max() + 20, max(xs.min() - 20, 0), xs.max() + 20
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    c = even(g[y0:y1, x0:x1], m)
    sift = cv2.SIFT_create(0, 3, FAINT, 12, 1.6)
    k, seen = [], set()
    for p in sift.detect(c, cv2.erode(m, np.ones((7, 7), np.uint8)) * 255):
        at = round(p.pt[0], 2), round(p.pt[1], 2), round(p.size, 2)
        if at not in seen:  # (one spot with two directions is one spot upright)
            seen.add(at)
            p.angle = 0.0
            k.append(p)
    k = sorted(k, key=lambda p: -p.response)[:MOST]
    if len(k) < 2:
        return np.zeros((0, 2)), np.zeros((0, 128), np.uint8)
    k, d = sift.compute(c, k)
    d = np.clip(np.round(512 * np.sqrt(d / (d.sum(1, keepdims=True) + 1e-9))), 0, 255).astype(np.uint8)
    return np.array([p.pt for p in k]) + [x0 + 0.5, y0 + 0.5], d


def _matches(desc, pairs):
    """Mutual nearest neighbours that beat the second best (matching._mutual_matches' rule) for every pair (i, j) of the
    photos' descriptors desc."""
    from . import fastsolve
    if fastsolve.available():
        return fastsolve.match(dict(enumerate(desc)), pairs, RATIO, APART)
    from .matching import _mutual_matches
    D = [d.astype(np.float32) for d in desc]
    return [_mutual_matches(D[i] @ D[j].T, RATIO, APART) if len(D[i]) and len(D[j]) else np.zeros((0, 2), int)
            for i, j in pairs]


def find(photos, masks, R, log=print):
    """The limb's tracks. photos: [(name, its grey picture or path)] in the order they were taken; masks: {name: the limb's
    cut-out in it, bool}; R: {name: the camera's turn in the room, camera to world}.
    dict(names, I (index into names), P (track), UV, held: how many matches hold each photo to the next, over it too)
    or None."""
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    photos = [(n, g) for n, g in photos if n in masks and n in R]
    names = [n for n, _ in photos]
    if len(names) < 4:
        return None

    def spots(q):
        g = q[1] if isinstance(q[1], np.ndarray) else cv2.imread(str(q[1]), cv2.IMREAD_GRAYSCALE)
        return _spots(g, masks[q[0]])

    def agree(q):
        """The matches of a pair that one movement between the two photos explains (their epipolar geometry; the lens
        shifts by itself from photo to photo, so the camera's numbers are not asked), or None: too few."""
        (i, j), m = q
        if len(m) < LEAST[0]:
            return None
        ok = cv2.findFundamentalMat(S[i][0][m[:, 0]], S[j][0][m[:, 1]], cv2.USAC_ACCURATE, MISS, 0.999, 2000)[1]
        g = m[:0] if ok is None else m[ok.ravel() > 0]
        return g.astype(int) if len(g) >= max(LEAST[0], LEAST[1] * len(m)) else None
    with ThreadPoolExecutor(12) as ex:
        S = list(ex.map(spots, photos))
        T = Ro.from_matrix(np.array([R[n] for n in names]))
        todo = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))
                if j - i <= NEAR or np.degrees((T[i].inv() * T[j]).magnitude()) < TURN]
        got = {q: g for q, g in zip(todo, ex.map(agree, zip(todo, _matches([d for _, d in S], todo)))) if g is not None}
    if not got:
        return None
    at = np.r_[0, np.cumsum([len(k) for k, _ in S])]
    a = np.concatenate([at[i] + m[:, 0] for (i, j), m in got.items()])
    b = np.concatenate([at[j] + m[:, 1] for (i, j), m in got.items()])
    track = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (at[-1], at[-1])), directed=False)[1]
    pic, uv = np.repeat(np.arange(len(names)), np.diff(at)), np.concatenate([k for k, _ in S])
    # a track with two spots in one photo holds a wrong match: those spots are left out
    _, inv, n = np.unique(track.astype(np.int64) * len(names) + pic, return_inverse=True, return_counts=True)
    keep = n[inv] == 1
    keep &= np.bincount(track[keep], minlength=track.max() + 1)[track] >= 2
    P = np.unique(track[keep], return_inverse=True)[1]
    held = [sum(len(m) for (i, j), m in got.items() if i <= k < j <= i + NEAR) for k in range(len(names) - 1)]
    log(f'[spots] {int(np.mean([len(k) for k, _ in S]))} spots on the limb in each of {len(names)} photos; {len(got)} of '
        f'{len(todo)} pairs share {LEAST[0]} or more; {int(np.median(held))} matches hold a photo to the next, {min(held)} at '
        f'the weakest place; {P.max() + 1} spots followed')
    return dict(names=names, I=pic[keep], P=P, UV=uv[keep], held=held)


def left_turn(w):
    """How the turn Exp(w) changes with w, from the left: Exp(w + d) = Exp(J d) Exp(w). (n, 3) -> (n, 3, 3)."""
    a2 = (w ** 2).sum(1)
    a = np.sqrt(a2)
    small = a2 < 1e-8
    s = np.where(small, 1, a2)
    p = np.where(small, 0.5 - a2 / 24, (1 - np.cos(a)) / s)
    q = np.where(small, 1 / 6 - a2 / 120, (a - np.sin(a)) / (s * np.where(small, 1, a)))
    W = np.zeros((len(w), 3, 3))
    W[:, 2, 1], W[:, 0, 2], W[:, 1, 0] = w[:, 0], w[:, 1], w[:, 2]
    W -= W.transpose(0, 2, 1)
    return np.eye(3) + p[:, None, None] * W + q[:, None, None] * (W @ W)


def place(t, R, C, cam, mid, unit):
    """Where the tracks t (of find) start: nearest to their lines of sight from the cameras in the room (R, C: camera to
    world, per photo of t), as if the limb had not moved, and near the limb's middle mid (15 cm; unit: the model's units
    per metre, roughly). Adds X (one per track) to t."""
    p = np.array(cam.params, float)
    f, pp = (p[0], p[2:4]) if cam.model.name == 'OPENCV' else (p[0], p[1:3])
    M = int(t['P'].max()) + 1
    d = np.c_[(t['UV'] - pp) / f, np.ones(len(t['UV']))]
    d = np.einsum('nij,nj->ni', R[t['I']], d / np.linalg.norm(d, axis=1, keepdims=True))
    Q = np.eye(3) - d[:, :, None] * d[:, None, :]
    H, b = np.zeros((M, 3, 3)), np.zeros((M, 3))
    np.add.at(H, t['P'], Q)
    np.add.at(b, t['P'], np.einsum('nij,nj->ni', Q, C[t['I']]))
    weak = 0.02  # (15 cm against the 2 cm or so that the lines miss each other by)
    return dict(t, X=np.linalg.solve(H + weak * np.eye(3), (b + weak * mid)[..., None])[..., 0])
