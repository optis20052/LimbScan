"""Repeatable, fast SIFT matching for chosen photo pairs (replaces COLMAP's CPU matcher, whose multi-threaded
search returns slightly different matches on every run).

SIFT descriptors are uint8 vectors normalised to length 512, so every dot product is an integer below 2^24 and a
float32 matrix product computes it exactly, whatever the summation order or thread count: the matches are the
same on every run. Same rules as COLMAP: nearest neighbour by descriptor angle, ratio test 0.8, maximum distance
0.7, mutual (cross-check). Geometric verification is COLMAP's own (it is repeatable with a fixed RANSAC seed).
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

MAX_RATIO = 0.8
MAX_DISTANCE = 0.7
# A pair with few matches gets only the tries in which COLMAP's own stopping rule ends once a model with the minimum
# inliers is found (below): the pairs that pass end before it anyway, and the hopeless ones (20-30 matches, none of
# them right: 60 % of the checking time, 21 Dec) stop there instead of at 10000 tries
VERIFY_CAP = os.environ.get('LIMBSCAN_VERIFY_CAP', '1') == '1'


@njit(cache=True, nogil=True)
def _mutual_matches(D, max_ratio, max_dist):
    """D: exact descriptor dot products (n1 x n2). Returns (k, 2) int64 index pairs passing COLMAP's tests."""
    n1, n2 = D.shape
    norm = 1.0 / (512.0 * 512.0)
    best12 = np.full(n1, -1, np.int64)
    for i in range(n1):
        b1, b2, bj = -1.0, -1.0, -1
        for j in range(n2):
            d = D[i, j]
            if d > b1:
                b2 = b1; b1 = d; bj = j
            elif d > b2:
                b2 = d
        if bj < 0:
            continue
        d1 = np.arccos(min(b1 * norm, 1.0))
        d2 = np.arccos(min(b2 * norm, 1.0)) if b2 >= 0 else np.pi
        if d1 > max_dist or d1 >= max_ratio * d2:
            continue
        best12[i] = bj
    best21 = np.full(n2, -1, np.int64)
    for j in range(n2):
        b1, b2, bi = -1.0, -1.0, -1
        for i in range(n1):
            d = D[i, j]
            if d > b1:
                b2 = b1; b1 = d; bi = i
            elif d > b2:
                b2 = d
        if bi < 0:
            continue
        d1 = np.arccos(min(b1 * norm, 1.0))
        d2 = np.arccos(min(b2 * norm, 1.0)) if b2 >= 0 else np.pi
        if d1 > max_dist or d1 >= max_ratio * d2:
            continue
        best21[j] = bi
    out = np.empty((n1, 2), np.int64)
    k = 0
    for i in range(n1):
        j = best12[i]
        if j >= 0 and best21[j] == i:
            out[k, 0] = i; out[k, 1] = j; k += 1
    return out[:k]


GPU = os.environ.get('LIMBSCAN_GPU_MATCH', '1') == '1'
_ACOS = None


def _acos_table():
    """acos(min(b / 512^2, 1)) for every product b the tests can see, by this machine's own acos (the one
    _mutual_matches and limbsolve's matcher call): the GPU matcher reads its angles from here, not from its own."""
    import math
    global _ACOS
    if _ACOS is None:
        norm = 1.0 / (512.0 * 512.0)
        _ACOS = np.array([math.acos(min(b * norm, 1.0)) for b in range(512 * 512 + 1)], np.float64)
    return _ACOS


def gpu_match(job, desc, pairs, max_ratio=MAX_RATIO, max_dist=MAX_DISTANCE, log=print):
    """The same as fastsolve.match, in the scan's warm GPU process (gpumatch.py), or None when it is not running."""
    from . import shape
    if getattr(job, 'gpu', None) is None:
        return None
    keys = list(desc)
    at = {k: i for i, k in enumerate(keys)}
    q = job.root / 'gpuq'
    src, dst = q / 'match_in.npz', q / 'match_out.npz'
    np.savez(src, desc=np.concatenate([np.asarray(desc[k], np.uint8).reshape(-1, 128) for k in keys]),
             offs=np.r_[0, np.cumsum([len(desc[k]) for k in keys])].astype(np.int64),
             pairs=np.array([(at[a], at[b]) for a, b in pairs], np.int64).reshape(-1, 2), acos=_acos_table(),
             max_ratio=float(max_ratio), max_dist=float(max_dist))
    try:
        r = shape.gpu_call(job, 'gpumatch', [shape.in_scan(job, src), shape.in_scan(job, dst)], timeout=120)
    except Exception as e:  # noqa: BLE001 (too slow: matched on the CPU, the later GPU steps on their own)
        log(f'[match] GPU matching failed ({e}): on the CPU')
        return None
    finally:
        src.unlink(missing_ok=True)
    if r is None or r[0] != 0 or not dst.exists():
        if r is not None:
            log(f'[match] GPU matching failed ({r[1].strip().splitlines()[-1:]}): on the CPU')
        return None
    z = np.load(dst)
    m, counts = z['matches'], z['counts']
    dst.unlink(missing_ok=True)
    return np.split(m, np.cumsum(counts)[:-1]) if len(pairs) else []


def match_pairs(db, pairs_path, verification_options, log=print, job=None):
    """Match every pair listed in pairs_path (two image names per line) and verify them geometrically. job: the scan,
    whose warm GPU process (shape.serve_start) matches when it runs."""
    import pycolmap
    from threadpoolctl import threadpool_limits
    import time
    from . import fastsolve
    t0 = time.time()
    d = pycolmap.Database.open(db)
    ids = {im.name: im.image_id for im in d.read_all_images()}
    raw = {i: np.asarray(d.read_descriptors(i).data) for i in ids.values()}
    pairs = [tuple(ln.split()[:2]) for ln in open(pairs_path).read().splitlines() if ln.strip()]
    uint8 = all(v.dtype == np.uint8 and v.shape[1:] == (128,) for v in raw.values() if v.size)
    got = gpu_match(job, raw, [(ids[a], ids[b]) for a, b in pairs], log=log) if GPU and job is not None and uint8 \
        else None
    if job is not None:  # the scan's front end is done with the GPU: MoGe's waiting model may go onto it (mogerun.py)
        (Path(job.root) / 'gpu_free').touch()
    where = 'GPU' if got is not None else 'CPU'
    if got is not None:
        res = [(ids[a], ids[b], m) for (a, b), m in zip(pairs, got)]
    elif fastsolve.available() and uint8:
        # (the same matches, 5-6 times faster: limbsolve/src/matcher.rs)
        got = fastsolve.match(raw, [(ids[a], ids[b]) for a, b in pairs], MAX_RATIO, MAX_DISTANCE)
        res = [(ids[a], ids[b], m) for (a, b), m in zip(pairs, got)]
    else:
        desc = {i: v.astype(np.float32) for i, v in raw.items()}

        def one(p):
            a, b = ids[p[0]], ids[p[1]]
            A, B = desc[a], desc[b]
            if len(A) == 0 or len(B) == 0:
                return a, b, np.zeros((0, 2), np.uint32)
            return a, b, _mutual_matches(A @ B.T, MAX_RATIO, MAX_DISTANCE).astype(np.uint32)

        with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count() or 4) as ex:  # one pair per core
            res = list(ex.map(one, pairs))
    n = 0
    for a, b, m in res:
        if len(m):
            d.write_matches(a, b, m)
            n += len(m)
    d.close()
    t1 = time.time()
    verify(db, [(a, b, np.ascontiguousarray(m, np.uint32)) for a, b, m in res], verification_options)
    log(f'[match] {len(pairs)} pairs, {n} mutual matches (exact, repeatable; {where}); {t1 - t0:.1f} s, checked in '
        f'{time.time() - t1:.1f} s')


def _tries(m, n, k, o):
    """COLMAP's RANSAC stopping rule (RANSAC::ComputeNumTrials): the tries after which it stops once its best model of
    k matches a try has m of the n matches inlying."""
    import math
    p = 1.0
    for i in range(k):
        p *= (m - i) / (n - i)
    if 1 - p <= 0:
        return 1
    if 1 - p == 1.0:
        return 1 << 62
    return math.ceil(math.log(1 - o.ransac.confidence) / math.log(1 - p) * o.ransac.dyn_num_trials_multiplier)


def _budgets(options, cap=None):
    """verify's tries for a pair of n matches, tries(n), and the options for each number of tries (opts)."""
    import copy
    cap = VERIFY_CAP if cap is None else cap
    full, m0 = options.ransac.max_num_trials, options.min_num_inliers
    opts = {full: options}

    def tries(n):
        if not cap or n < m0:  # (too few matches: no tries at all)
            return full
        c = max(_tries(m0, n, 7, options), _tries(m0, n, 5, options), _tries(m0, n, 4, options),
                options.ransac.min_num_trials) + 1
        if c >= full:
            return full
        if c not in opts:
            o = copy.deepcopy(options)
            o.ransac.max_num_trials = c
            opts[c] = o
        return c
    return tries, opts


def _order(res, budget):
    """verify's order of the pairs: the long ones first."""
    return sorted(range(len(res)), key=lambda k: (-budget[k] * max(len(res[k][2]), 1), k))


def _write_checks(d, res, order, geo):
    """The checked pairs written to the open database d in one go, in verify's order, as verify_matches stores them."""
    import pycolmap
    bad = int(pycolmap.TwoViewGeometryConfiguration.DEGENERATE)
    with pycolmap.DatabaseTransaction(d):
        for k, g in zip(order, geo):
            if int(g.config) == bad:  # (as verify_matches stores it: no matrices)
                g = pycolmap.TwoViewGeometry()
                g.config = bad
            d.write_two_view_geometry(res[k][0], res[k][1], g)


def verify(db, res, options, cap=None):
    """COLMAP's geometric verification (estimate_two_view_geometry, as its verify_matches does) of the matched pairs
    res [(image id 1, image id 2, matches)], every pair at once on all cores, written to db in one go. With cap
    (VERIFY_CAP by default) a pair with few matches gets fewer tries: it passes with options.min_num_inliers inliers at
    least, and once a model with that many is found COLMAP itself stops within _tries of it (the fundamental matrix,
    7 matches a try, needs the most; the essential matrix 5, the homography 4), so with the same random seed a pair
    that passes comes out the same. One that finds no such model in those tries is left out: with all 10000, 1-3 pairs
    of 3600-5500 found one by chance (each with exactly the minimum, an uncalibrated fit of 20-27 matches, 21 Dec)."""
    import pycolmap
    tries, opts = _budgets(options, cap)
    d = pycolmap.Database.open(db)
    cam_of = {im.image_id: im.camera_id for im in d.read_all_images()}
    cams = {c.camera_id: c for c in d.read_all_cameras()}
    used = sorted({i for a, b, _ in res for i in (a, b)})
    kp = {i: np.ascontiguousarray(d.read_keypoints(i)[:, :2], np.float64) for i in used}
    budget = [tries(len(m)) for _, _, m in res]
    order = _order(res, budget)
    none = np.zeros((0, 2), np.uint32)

    def one(k):
        a, b, m = res[k]
        return pycolmap.estimate_two_view_geometry(cams[cam_of[a]], kp[a], cams[cam_of[b]], kp[b],
                                                   m if len(m) else none, opts[budget[k]])
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        geo = list(ex.map(one, order))
    _write_checks(d, res, order, geo)
    d.close()


# A walk-around scan's pairs matched in parts as its features come (Parts, from frames.joint_model)
PARTS = os.environ.get('LIMBSCAN_MATCH_PARTS', '1') == '1'


def _sift(db):
    """{name: (image id, camera id, descriptors (n, 128) uint8, keypoints' x y (n, 2) float64)} of db's images, read
    straight from its tables over a read-only connection (another may be reading or writing db meanwhile): the same
    arrays as pycolmap's read_descriptors(i).data and read_keypoints(i)[:, :2] give (every image of a scan's two
    databases, 22 Dec). None unless every image's are SIFT's (type 0, 128 bytes a row)."""
    import sqlite3
    c = sqlite3.connect(f'file:{Path(db).resolve()}?mode=ro', uri=True)
    try:
        ims = {i: (n, cam) for i, n, cam in c.execute('SELECT image_id, name, camera_id FROM images')}
        desc, kp = {}, {}
        for i, t, rows, cols, data in c.execute('SELECT image_id, type, rows, cols, data FROM descriptors'):
            data = data or b''
            if t != 0 or (rows and cols != 128) or len(data) != rows * 128:
                return None
            desc[i] = np.frombuffer(data, np.uint8).reshape(rows, 128)
        for i, rows, cols, data in c.execute('SELECT image_id, rows, cols, data FROM keypoints'):
            data = data or b''
            if cols < 2 or len(data) != rows * cols * 4:
                return None
            kp[i] = np.ascontiguousarray(np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2], np.float64)
    finally:
        c.close()
    if set(desc) != set(ims) or set(kp) != set(ims):
        return None
    return {n: (i, cam, desc[i], kp[i]) for i, (n, cam) in ims.items()}


class _Queue:
    """Threads doing fn(k) for the k put to them, the one of least key first of those waiting (verify's order), on
    the CPUs cpus until widen() (then on all this process may use)."""

    def __init__(self, fn, n, cpus=None):
        import threading
        self.fn, self.heap, self.out, self.left, self.stop = fn, [], {}, 0, False
        self.all = os.sched_getaffinity(0)
        self.cpus, self.gen = set(cpus or self.all) or self.all, 0
        self.cv = threading.Condition()
        self.threads = [threading.Thread(target=self._work, name=f'check-{i}', daemon=True) for i in range(n)]
        for t in self.threads:
            t.start()

    def put(self, items):
        """items: [(key, k)]."""
        import heapq
        with self.cv:
            for it in items:
                heapq.heappush(self.heap, it)
            self.left += len(items)
            self.cv.notify_all()

    def widen(self):
        with self.cv:
            if self.cpus != self.all:
                self.cpus, self.gen = self.all, self.gen + 1

    def _work(self):
        import heapq
        mine = None
        while True:
            with self.cv:
                while not self.heap and not self.stop:
                    self.cv.wait()
                if self.stop:
                    return
                _, k = heapq.heappop(self.heap)
                gen, cpus = self.gen, self.cpus
            if gen != mine:
                mine = gen
                try:
                    os.sched_setaffinity(0, cpus)  # (this thread's)
                except OSError:
                    pass
            try:
                r = self.fn(k)
            except BaseException as e:  # noqa: BLE001 (raised again by wait)
                r = e
            with self.cv:
                self.out[k] = r
                self.left -= 1
                if not self.left:
                    self.cv.notify_all()

    def wait(self):
        """{k: fn(k)} of every k put, once all are done (what one of them raised, raised)."""
        with self.cv:
            while self.left:
                self.cv.wait()
            out = dict(self.out)
        for r in out.values():
            if isinstance(r, BaseException):
                raise r
        return out

    def close(self):
        """Those not begun dropped, the threads ended (after what they are doing)."""
        with self.cv:
            self.stop = True
            self.left -= len(self.heap)
            self.heap.clear()
            self.cv.notify_all()
        for t in self.threads:
            t.join()


class Parts:
    """match_pairs for a walk-around scan in parts, as its features come (frames.joint_model): the photos' pairs
    matched on the GPU the moment the photos' features are in db, and checked while the GPU still finds the frames';
    then the frames' pairs among themselves (the least matching and the most checking), then the photos' with the
    frames'. Each part's checks begin the moment its matches are back, on one queue in verify's order (the long ones
    first, of those waiting): before, every check waited for all 5400 pairs' matching, and that for the frames to be
    copied into db and read back (~0.8 s, 22 Dec). The same matches and checks, pair by pair, written to db as
    match_pairs and verify write them. photos() and frames() return False when they cannot do their part (no GPU
    process, ...): cancel(), then match_pairs does it all."""

    def __init__(self, job, db, pairs_path, options, log=print):
        import time
        self.t0 = time.time()
        self.job, self.db, self.log = job, Path(db), log
        self.pairs = [tuple(ln.split()[:2]) for ln in open(pairs_path).read().splitlines() if ln.strip()]
        self.tries, self.opts = _budgets(options)
        self.res, self.budget = [None] * len(self.pairs), [0] * len(self.pairs)
        self.ids, self.desc, self.kp, self.cam_of, self.cams = {}, {}, {}, {}, {}
        self.queue = None
        self.n_early = 0

    def _one(self, k):
        import pycolmap
        a, b, m = self.res[k]
        return pycolmap.estimate_two_view_geometry(self.cams[self.cam_of[a]], self.kp[a], self.cams[self.cam_of[b]],
                                                   self.kp[b], m if len(m) else _NONE, self.opts[self.budget[k]])

    def _take(self, feats, camera=None, ids=None):
        for n, (i, cam, desc, kp) in feats.items():
            i = i if ids is None else ids[n]
            self.ids[n], self.desc[i], self.kp[i] = i, desc, kp
            self.cam_of[i] = cam if camera is None else camera

    def _match(self, ks):
        """The pairs ks matched on the GPU and queued to be checked; False when the GPU cannot match them."""
        if not ks:
            return True
        pp = [(self.ids[self.pairs[k][0]], self.ids[self.pairs[k][1]]) for k in ks]
        got = gpu_match(self.job, {i: self.desc[i] for i in sorted({i for p in pp for i in p})}, pp, log=self.log)
        if got is None:
            return False
        for k, (a, b), m in zip(ks, pp, got):
            self.res[k] = (a, b, np.ascontiguousarray(m, np.uint32))
            self.budget[k] = self.tries(len(m))
        self.queue.put([((-self.budget[k] * max(len(self.res[k][2]), 1), k), k) for k in ks])
        return True

    def photos(self, avoid=()):
        """The photos' pairs (their features all in db now) matched and their checks begun, on the CPUs but avoid
        (those of the frames' GPU SIFT, still at work)."""
        import pycolmap
        try:
            feats = _sift(self.db)
            if not feats:
                return False
            d = pycolmap.Database.open(self.db)
            try:
                self.cams = {c.camera_id: c for c in d.read_all_cameras()}
            finally:
                d.close()
            self._take(feats)
            self.queue = _Queue(self._one, os.cpu_count() or 4, os.sched_getaffinity(0) - set(avoid))
            ks = [k for k, (a, b) in enumerate(self.pairs) if a in self.ids and b in self.ids]
            self.n_early = len(ks)
            return self._match(ks)
        except Exception as e:  # noqa: BLE001 (match_pairs does it all)
            self.log(f'[match] matching the photos\' pairs failed: {e!r}')
            return False

    def frames(self, other, ids, camera):
        """The frames' pairs matched (their features in other, the GPU SIFT's database; numbered ids in db, as
        _add_frames numbers them, on camera): among themselves first, then with the photos; then the GPU is handed
        on (gpu_free, as match_pairs does)."""
        try:
            feats = _sift(other)
            if not feats or set(feats) != set(ids) or set(feats) & set(self.ids):
                return False
            self._take(feats, camera, ids)
            if any(a not in self.ids or b not in self.ids for a, b in self.pairs):
                return False
            self.queue.widen()  # (the frames' SIFT is done: all CPUs)
            todo = [k for k, r in enumerate(self.res) if r is None]
            ff = [k for k in todo if self.pairs[k][0] in ids and self.pairs[k][1] in ids]
            first = set(ff)
            ok = self._match(ff) and self._match([k for k in todo if k not in first])
        except Exception as e:  # noqa: BLE001
            self.log(f'[match] matching the frames\' pairs failed: {e!r}')
            return False
        if ok:
            (Path(self.job.root) / 'gpu_free').touch()  # (match_pairs's: MoGe's waiting model may go onto the GPU)
        return ok

    def cancel(self):
        if self.queue is not None:
            self.queue.close()

    def finish(self, first=None):
        """Every pair written to db once checked, as match_pairs and verify write them: the matches in the pairs'
        order (while the checks run), then the checks in verify's. first: called before db is written to (the
        frames' _add_frames, joined)."""
        import time

        import pycolmap
        try:
            if first is not None:
                first()
            t1 = time.time()
            d = pycolmap.Database.open(self.db)
            try:
                n = 0
                for a, b, m in self.res:
                    if len(m):
                        d.write_matches(a, b, m)
                        n += len(m)
                geo = self.queue.wait()
                order = _order(self.res, self.budget)
                _write_checks(d, self.res, order, [geo[k] for k in order])
            finally:
                d.close()
        finally:
            self.queue.close()
        self.log(f'[match] {len(self.pairs)} pairs, {n} mutual matches (exact, repeatable; GPU, in parts as the '
                 f'features came: the photos\' {self.n_early} pairs first); all checked {time.time() - t1:.1f} s after '
                 f'the frames were matched, {time.time() - self.t0:.1f} s after the photos were ready')


_NONE = np.zeros((0, 2), np.uint32)
