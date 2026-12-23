"""lensshift.solve's loop in Rust (limbsolve/): the same steps, 10-12 times faster; matching.py's exact matcher;
and shape.py's smoothing solves on the mesh (Smoother).

The numpy loop spent 117 of its 145 s on one scan in general sparse matrix products on one core; limbsolve builds
the same sums straight from each sighting's two rows, the pictures' blocks in parallel, and factors the cameras'
matrix with faer. Python keeps everything around the loop (the alignment, the motion sensors' path, the result).

Built with `cargo build --release` in limbsolve/; LIMBSOLVE_LIB names another build. Without it the numpy loop runs.
"""
import ctypes as ct
import os
from pathlib import Path

import numpy as np

_D = ct.POINTER(ct.c_double)
_I = ct.POINTER(ct.c_int64)
_U8 = ct.POINTER(ct.c_uint8)


class Failed(RuntimeError):
    pass


class _Prob(ct.Structure):
    _fields_ = [('n_obs', ct.c_int64), ('n_pts', ct.c_int64), ('n_pic', ct.c_int64), ('nt', ct.c_int64),
                ('n_gyro', ct.c_int64), ('sway', ct.c_int64), ('path', ct.c_int64), ('has_blend', ct.c_int64),
                ('obs_pic', _I), ('obs_pt', _I), ('uv', _D), ('row', _D), ('tc', _D), ('zm', _D), ('turn_sd', _D),
                ('held', _U8), ('on', _U8), ('gy_t', _D), ('gy_w', _D),
                ('a_q', ct.c_double * 4), ('rdc_q', ct.c_double * 4), ('bg', ct.c_double * 3), ('td', ct.c_double),
                ('blend', ct.c_double), ('f', ct.c_double), ('pp', ct.c_double * 2), ('loss', ct.c_double),
                ('readout0', ct.c_double), ('fsd', ct.c_double), ('rsd', ct.c_double),
                ('slide_sd', ct.c_double), ('g_step', ct.c_double * 7), ('g_prior', ct.c_double * 7),
                ('phi', _D), ('wp', ct.c_double), ('wq', _D), ('dw', _D), ('span', _D), ('near', _D),
                ('mid', ct.c_double * 3), ('arm', ct.c_double), ('sway_lo', ct.c_double), ('sway_hi', ct.c_double),
                ('zoom_sd', ct.c_double), ('lens_sd', ct.c_double), ('shift_at', _D), ('shift_w', _D),
                ('mid_sd', ct.c_double), ('soft', _D)]


class _State(ct.Structure):
    _fields_ = [(n, _D) for n in ('c', 'x', 's', 'd', 'slide', 'g', 'k', 'th', 'u', 'vel', 'q_sway', 'wander0',
                                  'wander1', 'mu', 'z')]


_lib = None


def _load():
    global _lib
    if _lib is None:
        path = os.environ.get('LIMBSOLVE_LIB') or str(Path(__file__).resolve().parents[1] / 'limbsolve' / 'target' / 'release' / 'liblimbsolve.so')
        L = ct.CDLL(path)
        L.ls_new.restype = ct.c_void_p
        L.ls_free.argtypes = [ct.c_void_p]
        L.ls_cost.argtypes = [ct.POINTER(_Prob), ct.POINTER(_State), _D, _D]
        L.ls_cost.restype = ct.c_double
        L.ls_step.argtypes = [ct.c_void_p, ct.POINTER(_Prob), ct.POINTER(_State), _D]
        L.ls_step.restype = ct.c_int64
        L.ls_em.argtypes = [ct.c_void_p, ct.POINTER(_Prob), ct.POINTER(_State)]
        L.ls_em.restype = ct.c_int64
        L.ls_final.argtypes = [ct.c_void_p, ct.POINTER(_Prob), ct.POINTER(_State), _I, ct.c_int64, _D]
        L.ls_final.restype = ct.c_int64
        L.ls_drag.argtypes = [ct.c_int64, _D, _D, ct.c_int64, _D, ct.c_int64, _D, _D]
        L.ls_drag.restype = ct.c_int64
        L.lm_match.argtypes = [_U8, _I, ct.c_int64, _I, ct.c_int64, ct.c_double, ct.c_double]
        L.lm_match.restype = ct.c_void_p
        L.lm_counts.argtypes = [ct.c_void_p, _I]
        L.lm_counts.restype = ct.c_int64
        L.lm_take.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32)]
        L.lm_free.argtypes = [ct.c_void_p]
        L.gp_solve.argtypes = [ct.c_int64] * 3 + [_D, _I, _I, _D, _D, _D, ct.c_double, ct.c_int64, _D]
        L.gp_solve.restype = ct.c_int64
        L.sm_new.argtypes = [ct.c_int64, ct.c_int64, _I]
        L.sm_new.restype = ct.c_void_p
        L.sm_factor.argtypes = [ct.c_void_p, ct.c_double]
        L.sm_factor.restype = ct.c_int64
        L.sm_solve.argtypes = [ct.c_void_p, ct.c_int64, _D]
        L.sm_solve.restype = ct.c_int64
        L.sm_free.argtypes = [ct.c_void_p]
        _lib = L
    return _lib


def available():
    if os.environ.get('LIMBSCAN_FAST', '1') == '0':
        return False
    try:
        _load()
        return True
    except OSError:
        return False


class Smoother:
    """(I + c L) x = b on a mesh, L its graph Laplacian (each vertex's distinct neighbours: -1 each, their count on
    the diagonal) - what scipy's splu solved in shape.py, 4.7 times faster (limbsolve/src/smooth.rs: a sparse
    Cholesky factor). The order is worked out once per mesh; factor(c) for each c. ctypes lets go of the GIL in
    each call: factor() can run in a thread beside other work."""

    def __init__(self, faces, n):
        self.lib = _load()
        self.faces = np.ascontiguousarray(faces, np.int64)
        self.n = int(n)
        self.h = self.lib.sm_new(self.n, len(self.faces), self.faces.ctypes.data_as(_I))
        if not self.h:
            raise Failed('sm_new')
        self.c = None

    def factor(self, c):
        if self.lib.sm_factor(self.h, float(c)) != 0:
            self.c = None
            raise Failed(f'sm_factor({c})')
        self.c = float(c)
        return self

    def solve(self, B):
        X = np.array(B, np.float64, order='F', copy=True)
        if self.lib.sm_solve(self.h, 1 if X.ndim == 1 else X.shape[1], X.ctypes.data_as(_D)) != 0:
            raise Failed('sm_solve')
        return X

    def __del__(self):
        if getattr(self, 'h', None):
            self.lib.sm_free(self.h)
            self.h = None


def _f(a):
    return np.ascontiguousarray(a, dtype=np.float64)


class Solver:
    """One solve's problem and state. The state's arrays (C, X, S, D, slide, g, k, th, U, vel, q_sway, wander0,
    wander1, mu, Z) are numpy arrays that the steps change in place."""

    def __init__(self, *, I, P, UV, row, tc, zm, turn_sd, on, gyro_t, gyro_w, A, Rdc, bg, td, f, pp, loss, readout,
                 fsd, rsd, slide_sd, zoom_sd, lens_sd, mid_sd, step, prior, C, X, S, D, slide, Z, g, k, th, U, vel, mu, S0, SW,
                 sway=False, Dw=None, span=None, near=None, mid=None, arm=1.0, sway_lims=(0, 0), q_sway=None,
                 wander=(0, 0), soft=None):
        self.lib = _load()
        self._keep = []
        N, M = len(tc), len(X)
        p = self.p = _Prob()
        p.n_obs, p.n_pts, p.n_pic, p.nt, p.n_gyro = len(I), M, N, len(th), len(gyro_t)
        p.sway, p.path, p.has_blend = int(bool(sway)), 0, 0
        p.obs_pic, p.obs_pt = self._ptr(np.asarray(I, np.int64), _I), self._ptr(np.asarray(P, np.int64), _I)
        p.uv, p.row, p.tc, p.zm = self._ptr(UV), self._ptr(row), self._ptr(tc), self._ptr(zm)
        p.turn_sd = self._ptr(np.ravel(turn_sd))
        p.on = self._ptr(np.asarray(on, np.uint8), _U8)
        p.gy_t, p.gy_w = self._ptr(gyro_t), self._ptr(gyro_w)
        p.a_q[:], p.rdc_q[:], p.bg[:] = [float(v) for v in A], [float(v) for v in Rdc], [float(v) for v in bg]
        p.td, p.f, p.pp[:], p.loss, p.readout0 = float(td), float(f), [float(v) for v in pp], float(loss), float(readout)
        p.fsd, p.rsd, p.slide_sd = float(fsd), float(rsd), float(slide_sd)
        p.zoom_sd, p.lens_sd, p.mid_sd = float(zoom_sd), float(lens_sd), float(mid_sd)
        p.g_step[:], p.g_prior[:] = [float(v) for v in step], [float(v) for v in prior]
        p.mid[:], p.arm = [float(v) for v in (mid if mid is not None else np.zeros(3))], float(arm)
        p.sway_lo, p.sway_hi = float(sway_lims[0]), float(sway_lims[1])
        if sway:
            p.dw = self._ptr(np.stack([np.diag(Dw), np.diag(Dw, 1), np.diag(Dw, 2)], 1))
            p.span, p.near = self._ptr(span), self._ptr(near)
        self.C, self.X, self.S, self.D, self.slide = _f(C).copy(), _f(X).copy(), _f(S).copy(), _f(D).copy(), _f(slide).copy()
        self.Z = _f(Z).copy()
        self.g, self.k, self.th, self.U, self.vel = _f(g).copy(), _f(k).copy(), _f(th).copy(), _f(U).copy(), _f(vel).copy()
        self.q_sway = _f(q_sway if q_sway is not None else np.zeros(max(N - 2, 0))).copy()
        self.wander0 = _f(np.broadcast_to(wander[0], (max(N - 2, 0),))).copy()
        self.wander1, self.mu = np.array([float(wander[1])]), np.array([float(mu)])
        s = self.s = _State()
        for name in ('C', 'X', 'S', 'D', 'slide', 'g', 'k', 'th', 'U', 'vel', 'q_sway', 'wander0', 'wander1', 'mu', 'Z'):
            setattr(s, {'C': 'c', 'X': 'x', 'S': 's', 'D': 'd', 'U': 'u', 'Z': 'z'}.get(name, name),
                    getattr(self, name).ctypes.data_as(_D))
        # (each point's miss from where on it counts less and less, px: changed in place between steps)
        self.soft = _f(soft if soft is not None else np.full(M, float(loss))).copy()
        p.soft = self.soft.ctypes.data_as(_D)
        self.ws = self.lib.ls_new()
        self.n, self.N = len(I), N
        self.expect(S0, SW)

    def _ptr(self, a, kind=_D):
        a = np.ascontiguousarray(a, dtype={_D: np.float64, _I: np.int64, _U8: np.uint8}[kind])
        self._keep.append(a)
        return a.ctypes.data_as(kind)

    def path(self, held, Phi, wp, wq, blend):
        """The motion sensors' path as follow() has it now (and the pictures' blending)."""
        p = self.p
        p.path, p.nt = 1, Phi.shape[2]
        p.held, p.phi, p.wq = self._ptr(np.asarray(held, np.uint8), _U8), self._ptr(Phi), self._ptr(wq)
        p.wp = float(wp)
        p.has_blend, p.blend = int(bool(blend)), float(blend or 0.0)

    def expect(self, S0, SW):
        """Where the stabiliser is expected at each picture (N, 2) px, and how firmly: 1 / sd^2 (N, 2)."""
        self.p.shift_at, self.p.shift_w = self._ptr(S0), self._ptr(SW)

    def cost(self):
        """(cost, misses (n, 2) px, the positions' distances from the path (N, 3))"""
        e, rho = np.zeros((self.n, 2)), np.zeros((self.N, 3))
        c = self.lib.ls_cost(ct.byref(self.p), ct.byref(self.s), e.ctypes.data_as(_D), rho.ctypes.data_as(_D))
        return c, e, rho

    def step(self):
        """(accepted, cost before, cost after)"""
        out = np.zeros(2)
        r = self.lib.ls_step(self.ws, ct.byref(self.p), ct.byref(self.s), out.ctypes.data_as(_D))
        if r < 0:
            raise Failed('the cameras\' matrix could not be factored')
        return bool(r), float(out[0]), float(out[1])

    def em(self):
        if self.lib.ls_em(self.ws, ct.byref(self.p), ct.byref(self.s)) < 0:
            raise Failed('no factor for the limb\'s pace')

    def variances(self, js):
        """(Sr + 1e12 u u^T)^-1 [j, j] at the present state, undamped, the units held."""
        js = np.asarray(js, np.int64)
        out = np.zeros(len(js))
        if self.lib.ls_final(self.ws, ct.byref(self.p), ct.byref(self.s), js.ctypes.data_as(_I), len(js), out.ctypes.data_as(_D)) < 0:
            raise Failed('the final doubt could not be found')
        return dict(zip(js.tolist(), out.tolist()))

    def __del__(self):
        if getattr(self, 'ws', None):
            self.lib.ls_free(self.ws)
            self.ws = None


def drag(t, w, at, sets):
    """lensshift._drag in Rust: the lens's place at the times at for each row of sets."""
    t, w, at, sets = _f(t), _f(w), _f(at), _f(sets).reshape(-1, 7)
    out = np.zeros((len(sets), len(at)))
    if _load().ls_drag(len(t), t.ctypes.data_as(_D), w.ctypes.data_as(_D), len(at), at.ctypes.data_as(_D), len(sets),
                       sets.ctypes.data_as(_D), out.ctypes.data_as(_D)) != 0:
        raise Failed('ls_drag')
    return out


def place(rec, db, huber=0.1, rounds=100):
    """GLOMAP's global positioning on rec (its turns averaged, its tracks set, nothing placed: global_mapping with
    skip_global_positioning) by limbsolve's gp_solve (position.rs): every camera's centre and every point's place, set
    in rec. The keypoints come from the database db. Returns a line for the log."""
    import pycolmap
    L = _load()
    pids = list(rec.points3D.keys())
    el = np.array([(e.image_id, e.point2D_idx, k) for k, pid in enumerate(pids) for e in rec.points3D[pid].track.elements],
                  np.int64).reshape(-1, 3)
    ims = sorted(i for i, im in rec.images.items() if im.has_pose)
    el = el[np.isin(el[:, 0], ims)]
    at = np.full(max(ims) + 1, -1, np.int64)
    at[ims] = np.arange(len(ims))
    R = np.array([rec.images[i].cam_from_world().rotation.matrix() for i in ims])
    d = pycolmap.Database.open(str(db))
    try:
        kp = [d.read_keypoints(i)[:, :2].astype(np.float64) for i in ims]
    finally:
        d.close()
    off = np.r_[0, np.cumsum([len(k) for k in kp])]
    xy = np.concatenate(kp)[off[at[el[:, 0]]] + el[:, 1]]
    ray = np.ones((len(el), 3))
    camof = np.array([rec.images[i].camera_id for i in ims])[at[el[:, 0]]]
    for cid in np.unique(camof).tolist():
        s = camof == cid
        ray[s, :2] = rec.cameras[cid].cam_from_img(xy[s])
    cam, pt = np.ascontiguousarray(at[el[:, 0]]), np.ascontiguousarray(el[:, 2])
    C, X, info = np.zeros((len(ims), 3)), np.zeros((len(pids), 3)), np.zeros(5)
    Rf = np.ascontiguousarray(R.reshape(-1, 9))
    L.gp_solve(len(ims), len(pids), len(el), Rf.ctypes.data_as(_D), cam.ctypes.data_as(_I), pt.ctypes.data_as(_I),
               ray.ctypes.data_as(_D), C.ctypes.data_as(_D), X.ctypes.data_as(_D), float(huber), int(rounds),
               info.ctypes.data_as(_D))
    if not np.isfinite(C).all() or not np.isfinite(X).all():
        raise Failed('the cameras could not be placed')
    for k, i in enumerate(ims):
        fr = rec.frames[rec.images[i].frame_id]
        fr.rig_from_world = pycolmap.Rigid3d(fr.rig_from_world.rotation, -R[k] @ C[k])
    for k, pid in enumerate(pids):
        rec.points3D[pid].xyz = X[k]
    return (f'{len(ims)} cameras and {len(pids)} points placed from {len(el)} sightings in {info[0]:.0f} rounds, '
            f'error {info[1]:.4g} -> {info[2]:.4g}')


def match(desc, pairs, max_ratio, max_dist):
    """matching._mutual_matches(A @ B.T) for every pair (a, b) of keys of desc ({key: (n, 128) uint8}): the same
    matches in the same order, [(k, 2) uint32 array per pair]."""
    L = _load()
    keys = list(desc)
    at = {k: i for i, k in enumerate(keys)}
    stack = np.ascontiguousarray(np.concatenate([np.asarray(desc[k], np.uint8).reshape(-1, 128) for k in keys]) if keys
                                 else np.zeros((0, 128), np.uint8))
    offs = np.r_[0, np.cumsum([len(desc[k]) for k in keys])].astype(np.int64)
    pq = np.array([(at[a], at[b]) for a, b in pairs], np.int64).reshape(-1, 2)
    h = L.lm_match(stack.ctypes.data_as(_U8), offs.ctypes.data_as(_I), len(keys), pq.ctypes.data_as(_I), len(pq),
                   float(max_ratio), float(max_dist))
    try:
        counts = np.zeros(len(pq), np.int64)
        total = L.lm_counts(h, counts.ctypes.data_as(_I))
        out = np.zeros((total, 2), np.uint32)
        L.lm_take(h, out.ctypes.data_as(ct.POINTER(ct.c_uint32)))
    finally:
        L.lm_free(h)
    return np.split(out, np.cumsum(counts)[:-1]) if len(pq) else []
