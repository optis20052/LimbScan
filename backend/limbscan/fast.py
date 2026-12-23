"""The outline hull's hot loops in Rust (backend/limbfast; build it there with `cargo build --release`). The same sums
as the numpy code in hull.py, in the same order and precision, so the grids and the surface come out the same cell for
cell and vertex for vertex (17 Dec, scan 0765: the outline model 40 s -> 22 s, identical; the carves 5.1 + 4.4 s ->
1.4 + 1.1 s, the funnel pits 7.0 -> 0.4 s, the distance to the stereo surface 1.4 -> 0.1 s). Every function returns
None when the library is missing or LIMBSCAN_FAST=0, and hull.py then runs its numpy code."""
import ctypes
import os
from pathlib import Path

import numpy as np

_PATH = Path(os.environ.get('LIMBSCAN_FAST_LIB')
             or Path(__file__).resolve().parent.parent / 'limbfast' / 'target' / 'release' / 'liblimbfast.so')
_lib = None
_tried = False
_P = ctypes.c_void_p
_I = ctypes.c_int64
_D = ctypes.c_double


def lib():
    """The loaded library, or None."""
    global _lib, _tried
    if not _tried:
        _tried = True
        if os.environ.get('LIMBSCAN_FAST', '1') == '1' and _PATH.exists():
            try:
                L = ctypes.CDLL(str(_PATH))
                L.lf_carve2.argtypes = [_I, _I, _I, _P, _P, _P, _I, _P, _P, _P, _P, _P, _P, _P, _P, _D, _I, _I, _P,
                                       _D, _P, _I]
                L.lf_funnel_free.argtypes = [_I, _P, _P, _I, _I, _I, _I, _P, _I, _P, _I]
                if hasattr(L, 'lf_funnel_free_cap'):
                    L.lf_funnel_free_cap.argtypes = [_I, _P, _P, _I, _I, _I, _I, _P, _I, _P, _I, _I]
                    L.lf_funnel_free_cap.restype = ctypes.c_int32
                L.lf_gauss_sub.argtypes = [_I, _I, _I, _P, _I, _P, _I, _I, _P, _I]
                L.lf_edt_sq.argtypes = [_I, _I, _I, _P, _P, _I]
                for f in (L.lf_carve2, L.lf_funnel_free, L.lf_gauss_sub, L.lf_edt_sq):
                    f.restype = ctypes.c_int32
                for name, args in (('lf_main_solid', [_I, _I, _I, _P, _P, _I]),
                                   ('lf_remove_close', [_I, _P, _D, _P, _I]),
                                   ('lf_view_rays', [_I, _P, _P, _P, _I]),
                                   ('lf_hollow_seen', [_I, _P, _P, _P, _P, _D, _P, _I]),
                                   ('lf_sample_surface', [_I, _P, _I, _P, _P, _I, _P, _P, _P, _P, _I]),
                                   ('lf_edge_counts', [_I, _P, _P]),
                                   ('lf_upsample', [_I, _I, _I, _P, _I, _P, _I]),
                                   ('lf_bbox', [_I, _I, _I, _P, _P, _I]),
                                   ('lf_zone_mix', [_I, _P, _P, _P, _P, _I]),
                                   ('lf_watertight', [_I, _I, _P, _P]),
                                   ('lf_cell_centres', [_I, _P, _P, _D, _P, _I])):
                    if hasattr(L, name):  # (a build from before them: the others still serve)
                        getattr(L, name).argtypes = args
                        getattr(L, name).restype = ctypes.c_int32
                if hasattr(L, 'lf_face_labels'):
                    L.lf_face_labels.argtypes = [_I, _P, _P]
                    L.lf_face_labels.restype = ctypes.c_int64
                if hasattr(L, 'lf_round_crests'):
                    L.lf_round_crests.argtypes = [_I, _P, _I, _P, _D, _D, _D, _I, _I, _P, _I]
                    L.lf_round_crests.restype = ctypes.c_int64
                if hasattr(L, 'lf_argwhere'):
                    L.lf_argwhere.argtypes = [_I, _I, _I, _P, _I, ctypes.c_float, _P, _I, _I]
                    L.lf_argwhere.restype = ctypes.c_int64
                if hasattr(L, 'lf_signed_volume'):
                    L.lf_signed_volume.argtypes = [_I, _P, _I, _P, _I]
                    L.lf_signed_volume.restype = ctypes.c_double
                if hasattr(L, 'lf_plane_faces'):
                    L.lf_plane_faces.argtypes = [_I, _P, _I, _P, _P, _P, _D, _P]
                    L.lf_plane_faces.restype = ctypes.c_int64
                if hasattr(L, 'lf_orient_normals'):
                    L.lf_orient_normals.argtypes = [_I, _I, _P, _P, _I]
                    L.lf_orient_normals.restype = ctypes.c_int32
                if hasattr(L, 'lf_robust_planes'):
                    L.lf_robust_planes.argtypes = [_I, _P, _I, _I, _P, ctypes.c_size_t, _P, _P, _P, _I]
                    L.lf_robust_planes.restype = ctypes.c_int32
                for name in ('lf_nanmedian_mid_f32', 'lf_nanmedian_mid_f64'):
                    if hasattr(L, name):
                        getattr(L, name).argtypes = [_I, _I, _I, _P, _P, _I]
                        getattr(L, name).restype = ctypes.c_int32
                if hasattr(L, 'lf_trimesh_volume'):
                    L.lf_trimesh_volume.argtypes = [_I, _P, _I, _P, _I]
                    L.lf_trimesh_volume.restype = ctypes.c_double
                if hasattr(L, 'lf_pair_medians'):
                    L.lf_pair_medians.argtypes = [_I, _I, _P, _I, _P, _P, _P, _I]
                    L.lf_pair_medians.restype = ctypes.c_int64
                _lib = L
            except (OSError, AttributeError):
                _lib = None
    return _lib


def _ptr(a):
    return a.ctypes.data_as(_P)


def carve(xs, ys, zs, views, slits, miss_share, min_views, miss_min, hand, threads):
    """hull.carve's occupancy grid (len(xs), len(ys), len(zs)) float32, all slabs; None without the library or for a
    rule it does not have (the fingertip zones)."""
    L = lib()
    if L is None or (hand is not None and len(hand) > 3):
        return None
    xs, ys, zs = (np.ascontiguousarray(a, np.float32) for a in (xs, ys, zs))
    n = len(views)
    rot = np.ascontiguousarray([np.asarray(R, np.float32).ravel() for R, _, _, _ in views], np.float32)
    trans = np.ascontiguousarray([np.asarray(t, np.float32) for _, t, _, _ in views], np.float32)
    params = np.zeros((n, 8), np.float64)
    opencv = np.zeros(n, np.uint8)
    for i, (_, _, cam, _) in enumerate(views):
        if cam.model_name not in ('OPENCV', 'PINHOLE'):
            return None
        p = np.asarray(cam.params, np.float64)
        params[i, :len(p)] = p
        opencv[i] = cam.model_name == 'OPENCV'
    masks = [np.ascontiguousarray(m, np.bool_) for _, _, _, m in views]
    sl = None if slits is None else [np.ascontiguousarray(s, np.uint8) for s in slits]
    mp = (_P * n)(*[m.ctypes.data for m in masks])
    sp = None if sl is None else (_P * n)(*[s.ctypes.data for s in sl])
    h = np.array([m.shape[0] for m in masks], np.int64)
    w = np.array([m.shape[1] for m in masks], np.int64)
    hp = None
    if hand is not None:
        hp = np.concatenate([np.asarray(hand[0], np.float32), np.asarray(hand[1], np.float32)]).astype(np.float32)
    occ = np.empty((len(xs), len(ys), len(zs)), np.float32)
    rc = L.lf_carve2(len(xs), len(ys), len(zs), _ptr(xs), _ptr(ys), _ptr(zs), n, _ptr(rot), _ptr(trans), _ptr(params),
                    _ptr(opencv), ctypes.cast(mp, _P), None if sp is None else ctypes.cast(sp, _P), _ptr(h), _ptr(w),
                    float(miss_share), int(min_views), int(miss_min), None if hp is None else _ptr(hp),
                    float(hand[2]) if hand is not None else 0.0, _ptr(occ), int(threads))
    return occ if rc == 0 else None


def funnel_free(idx, solid, dirs, nsteps, threads, cap=0):
    """For each candidate cell idx (m, 3): in how many of `dirs` a straight line leaves it for nsteps cells without
    meeting `solid` (int16, as fill_funnels counts them), counted only up to cap when cap > 0; None without the
    library."""
    L = lib()
    if L is None or (cap > 0 and not hasattr(L, 'lf_funnel_free_cap')):
        return None
    idx = np.ascontiguousarray(idx, np.int64)
    solid = np.ascontiguousarray(solid, np.bool_)
    dirs = np.ascontiguousarray(dirs, np.float64)
    free = np.empty(len(idx), np.int16)
    if cap > 0:
        rc = L.lf_funnel_free_cap(len(idx), _ptr(idx), _ptr(solid), *solid.shape, len(dirs), _ptr(dirs), int(nsteps),
                                  _ptr(free), int(cap), int(threads))
    else:
        rc = L.lf_funnel_free(len(idx), _ptr(idx), _ptr(solid), *solid.shape, len(dirs), _ptr(dirs), int(nsteps),
                              _ptr(free), int(threads))
    return free if rc == 0 else None


def gauss_sub(grid, pad, sigma, step, threads):
    """scipy.ndimage.gaussian_filter(np.pad(grid, pad).astype(np.float32), sigma)[::step, ::step, ::step] for a 0/1
    grid, the same values, without the padded copy and without the cells the step skips; None without the library."""
    L = lib()
    if L is None or grid.ndim != 3:
        return None
    from scipy.ndimage._filters import _gaussian_kernel1d
    radius = int(4.0 * float(sigma) + 0.5)  # (gaussian_filter1d's truncate=4)
    w = np.ascontiguousarray(_gaussian_kernel1d(sigma, 0, radius)[::-1], np.float64)
    if np.any(np.abs(w - w[::-1]) > np.finfo(np.float64).eps):
        return None  # (correlate1d sums a symmetric kernel in pairs; only that is done here)
    # (a bool grid read as its bytes, 0/1, without a copy: ~40 ms for a forearm's fine grid)
    g = grid.view(np.uint8) if grid.dtype == np.bool_ and grid.flags.c_contiguous else np.ascontiguousarray(grid, np.uint8)
    out = np.empty([-(-(n + 2 * pad) // step) for n in g.shape], np.float32)
    rc = L.lf_gauss_sub(*g.shape, _ptr(g), int(pad), _ptr(w), radius, int(step), _ptr(out), int(threads))
    return out if rc == 0 else None


def edt_sq(target, threads):
    """Squared distance (uint32, exact) from every cell to the nearest True cell of `target`:
    scipy.ndimage.distance_transform_edt(~target) ** 2. None without the library."""
    L = lib()
    if L is None:
        return None
    t = np.ascontiguousarray(target, np.bool_)
    out = np.empty(t.shape, np.uint32)
    rc = L.lf_edt_sq(*t.shape, _ptr(t), _ptr(out), int(threads))
    return out if rc == 0 else None


def main_solid(occ, threads=0):
    """hull._main_solid in Rust (the largest piece of occ, cells joined face to face, with its inner holes filled; bool):
    the same cells (a forearm's 0.5 mm grid 1.2 s -> 0.15 s, twice a scan). False when occ is empty; None without the
    library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_main_solid') or occ.ndim != 3:
        return None
    o = np.ascontiguousarray(occ, np.bool_)
    out = np.empty(o.shape, np.bool_)
    rc = L.lf_main_solid(*o.shape, _ptr(o), _ptr(out), int(threads))
    return out if rc == 0 else False


def remove_close(points, radius, threads=0):
    """trimesh.points.remove_close(points, radius)'s mask (bool) in Rust: the same points kept (1.2 M points 0.75 s ->
    0.05 s). None without the library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_remove_close'):
        return None
    P = np.ascontiguousarray(points, np.float64)
    if P.ndim != 2 or P.shape[1] != 3:
        return None
    keep = np.empty(len(P), np.bool_)
    rc = L.lf_remove_close(len(P), _ptr(P), float(radius), _ptr(keep), int(threads))
    return keep if rc == 0 else None


def sample_surface(mesh, count, seed=0):
    """trimesh.sample.sample_surface(mesh, count, seed=seed) in Rust: the same points and faces, bit for bit (its
    random numbers drawn here, in the same order). None without the library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_sample_surface') or len(mesh.faces) == 0:
        return None
    import trimesh
    rng = getattr(trimesh.sample, 'random_generator', None)
    random = (rng(seed) if rng is not None else np.random.default_rng(seed)).random
    wc = np.ascontiguousarray(np.cumsum(mesh.area_faces), np.float64)
    pick = np.ascontiguousarray(random(count), np.float64)
    rl = np.ascontiguousarray(random((count, 2, 1)), np.float64)
    V = np.ascontiguousarray(mesh.vertices, np.float64)
    F = np.ascontiguousarray(mesh.faces, np.int64)
    pts = np.empty((count, 3), np.float64)
    fi = np.empty(count, np.int64)
    rc = L.lf_sample_surface(len(V), _ptr(V), len(F), _ptr(F), _ptr(wc), count, _ptr(pick), _ptr(rl), _ptr(pts),
                             _ptr(fi), 0)
    return (pts, fi) if rc == 0 else None


def split(mesh, only_watertight=False):
    """mesh.split(only_watertight=...) with the component labels from Rust: the same pieces in the same order (trimesh's
    own grouping and submesh on the labels scipy would give: faces joined across edges exactly two faces share,
    numbered by each piece's first face). trimesh's own split without the library."""
    L = lib()
    F = np.ascontiguousarray(mesh.faces, np.int64)
    if L is None or not hasattr(L, 'lf_face_labels') or len(F) == 0:
        return mesh.split(only_watertight=only_watertight)
    from trimesh import grouping
    labels = np.empty(len(F), np.int32)  # (int32 as scipy's: grouping sorts them)
    if L.lf_face_labels(len(F), _ptr(F), _ptr(labels)) < 0:
        return mesh.split(only_watertight=only_watertight)
    index = np.arange(len(F), dtype=np.int64)
    comps = [index[c] for c in grouping.group(labels, min_len=4 if only_watertight else 1)]
    return mesh.submesh(comps, only_watertight=only_watertight, repair=True)


def round_crests(mesh, deg, rings=3, iters=30, threads=0):
    """hull.round_crests's vertices in Rust: the same float64 bits (lf_round_crests). The new vertex array, False when
    no edge is a crest (the mesh stays as it is), or None without the library or for a face that repeats a vertex."""
    L = lib()
    if L is None or not hasattr(L, 'lf_round_crests') or len(mesh.faces) == 0:
        return None
    import trimesh
    V = np.ascontiguousarray(mesh.vertices, np.float64)
    F = np.ascontiguousarray(mesh.faces, np.int64)
    out = np.empty_like(V)
    n = L.lf_round_crests(len(V), _ptr(V), len(F), _ptr(F), float(np.radians(deg)), float(trimesh.tol.merge),
                          float(trimesh.util.TOL_ZERO), int(rings), int(iters), _ptr(out), int(threads))
    if n < 0:
        return None
    return out if n > 0 else False


def edge_counts(mesh):
    """For every row of mesh.edges_sorted, how many rows share its vertex pair (int32), or None without the library."""
    L = lib()
    F = np.ascontiguousarray(mesh.faces, np.int64)
    if L is None or not hasattr(L, 'lf_edge_counts'):
        return None
    c = np.empty(3 * len(F), np.int32)
    return c if L.lf_edge_counts(len(F), _ptr(F), _ptr(c)) == 0 else None


def hollow_seen(ray, P, centres, tol, threads=0):
    """hull.clear_hollows' count: for every cell centre P (n x 3 float64), in how many photos (camera centres) the ray
    from the camera through it meets the stereo surface (open3d scene `ray`) at a face turned to the camera, more than
    tol mm behind it (int16). The rays cast by open3d as before; building them and the tests in Rust (the same numbers:
    a forearm's 2 M cells x 15 photos 1.9 s -> ~0.3 s). None without the library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_hollow_seen'):
        return None
    import open3d as o3d
    P = np.ascontiguousarray(P, np.float64)
    seen = np.zeros(len(P), np.int16)
    rays = np.empty((len(P), 6), np.float32)
    for c in centres:
        c = np.ascontiguousarray(c, np.float64)
        L.lf_view_rays(len(P), _ptr(P), _ptr(c), _ptr(rays), int(threads))
        r = ray.cast_rays(o3d.core.Tensor(rays))
        th = np.ascontiguousarray(r['t_hit'].numpy(), np.float32)
        nrm = np.ascontiguousarray(r['primitive_normals'].numpy(), np.float32)
        L.lf_hollow_seen(len(P), _ptr(P), _ptr(c), _ptr(th), _ptr(nrm), float(tol), _ptr(seen), int(threads))
    return seen


def plane_faces(mesh, origin, normal):
    """The faces trimesh.intersections.mesh_plane(mesh, normal, origin) may cut, in face order (lf_plane_faces: a
    superset by a 1e-6 mm margin): passed as its local_faces, the same segments, 4-5 times faster. None without the
    library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_plane_faces'):
        return None
    V = np.ascontiguousarray(mesh.vertices, np.float64)
    F = np.ascontiguousarray(mesh.faces, np.int64)
    o = np.ascontiguousarray(origin, np.float64).reshape(3)
    n = np.ascontiguousarray(normal, np.float64).reshape(3)
    out = np.empty(len(F), np.int64)
    k = L.lf_plane_faces(len(V), _ptr(V), len(F), _ptr(F), _ptr(o), _ptr(n), 1e-6, _ptr(out))
    return out[:k] if k >= 0 else None


def upsample(grid, r, threads=0):
    """A bool grid with every cell repeated r times along each axis (np.repeat along each axis in turn): the same
    grid, on all cores (22 Dec: a forearm's 1 mm grid to 0.5 mm 0.2-0.4 s -> ~0.02 s). None without the library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_upsample') or grid.ndim != 3 or grid.dtype != np.bool_ or r < 1:
        return None
    g = np.ascontiguousarray(grid)
    out = np.empty([n * r for n in g.shape], np.bool_)
    rc = L.lf_upsample(*g.shape, _ptr(g), int(r), _ptr(out), int(threads))
    return out if rc == 0 else None


def argwhere(grid, thr=None, threads=0):
    """np.argwhere(grid > thr) of a float32 grid, or np.argwhere(grid) of a bool one: the same (n, 3) int64 rows in
    the same order, on all cores. None without the library or for another kind of grid."""
    L = lib()
    if L is None or not hasattr(L, 'lf_argwhere') or grid.ndim != 3:
        return None
    if grid.dtype == np.float32 and thr is not None and np.float32(thr) == thr:
        kind = 1
    elif grid.dtype == np.bool_ and thr is None:
        kind = 0
    else:
        return None
    g = np.ascontiguousarray(grid)
    t = float(thr) if kind else 0.0
    n = L.lf_argwhere(*g.shape, _ptr(g), kind, t, None, 0, int(threads))
    out = np.empty((n, 3), np.int64)
    k = L.lf_argwhere(*g.shape, _ptr(g), kind, t, _ptr(out), n, int(threads))
    return out if k == n else None


def bbox(grid, threads=0):
    """The box (a tuple of slices) holding every True cell of a bool grid; False when there is none; None without the
    library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_bbox') or grid.ndim != 3 or grid.dtype != np.bool_:
        return None
    g = np.ascontiguousarray(grid)
    b = np.empty(6, np.int64)
    if L.lf_bbox(*g.shape, _ptr(g), _ptr(b), int(threads)) != 0:
        return False
    return tuple(slice(int(b[k]), int(b[k + 3]) + 1) for k in range(3))


def zone_mix(z, a, b, threads=0):
    """(1 - z) * a + z * b for float32 arrays of one shape: numpy's float32 operations, in one pass on all cores.
    None without the library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_zone_mix') or not (z.shape == a.shape == b.shape) \
            or any(x.dtype != np.float32 for x in (z, a, b)):
        return None
    z, a, b = (np.ascontiguousarray(x) for x in (z, a, b))
    out = np.empty(z.shape, np.float32)
    L.lf_zone_mix(z.size, _ptr(z), _ptr(a), _ptr(b), _ptr(out), int(threads))
    return out


def is_watertight(mesh):
    """mesh.is_watertight, with trimesh's two answers (every edge in exactly two faces; each such pair running opposite
    ways) found in Rust and put in the mesh's cache where trimesh's own is_watertight puts them (22 Dec: 0.07 s ->
    ~5 ms for the fine surface). trimesh's own without the library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_watertight') or len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return mesh.is_watertight
    F = np.ascontiguousarray(mesh.faces, np.int64)
    flags = np.zeros(2, np.uint8)
    if L.lf_watertight(len(mesh.vertices), len(F), _ptr(F), _ptr(flags)) != 0:
        return mesh.is_watertight
    mesh._cache['is_watertight'] = bool(flags[0])
    mesh._cache['is_winding_consistent'] = bool(flags[1])
    return mesh.is_watertight


def faces_inward(mesh):
    """mesh.volume < 0 (the surface turned inside out), from the sign of a plain sum of the faces' signed volumes in
    Rust instead of trimesh's mass properties (only the sign; trimesh's own when the volume is near zero or without
    the library)."""
    L = lib()
    if L is None or not hasattr(L, 'lf_signed_volume') or len(mesh.faces) == 0:
        return mesh.volume < 0
    V = np.ascontiguousarray(mesh.vertices, np.float64)
    F = np.ascontiguousarray(mesh.faces, np.int64)
    v = L.lf_signed_volume(len(V), _ptr(V), len(F), _ptr(F), 0)
    size = float(np.prod(np.ptp(V, axis=0)))
    if not np.isfinite(v) or abs(v) <= 1e-3 * max(size, 1e-12):
        return mesh.volume < 0
    return v < 0


def cell_centres(idx, origin, voxel, threads=0):
    """np.asarray(origin, np.float64) + idx * voxel for (n, 3) int64 cell indices: the same float64 sums. None without
    the library."""
    L = lib()
    if L is None or not hasattr(L, 'lf_cell_centres'):
        return None
    idx = np.ascontiguousarray(idx, np.int64)
    o = np.ascontiguousarray(origin, np.float64).reshape(3)
    out = np.empty((len(idx), 3), np.float64)
    L.lf_cell_centres(len(idx), _ptr(idx), _ptr(o), float(voxel), _ptr(out), int(threads))
    return out


def orient_normals(N, idx, threads=0):
    """fastgeo.orient_normals after its neighbour query, in place on N (n x 3 float64, C order): True when done, False
    (N untouched) without the library or when it declines (an index out of range, a normal not a number)."""
    L = lib()
    if L is None or not hasattr(L, 'lf_orient_normals'):
        return False
    if N.dtype != np.float64 or not N.flags.c_contiguous or N.ndim != 2 or N.shape[1] != 3:
        return False
    idx = np.ascontiguousarray(idx, np.int64)
    if idx.ndim != 2 or len(idx) != len(N) or idx.shape[1] < 1:
        return False
    return L.lf_orient_normals(len(N), idx.shape[1] - 1, _ptr(idx), _ptr(N), int(threads)) == 0


_DSYEVD = None


def _dsyevd():
    """The address of LAPACK's dsyevd as scipy.linalg.cython_lapack exports it (numba's np.linalg.eigh calls this
    one), or 0."""
    global _DSYEVD
    if _DSYEVD is None:
        try:
            import scipy.linalg.cython_lapack as cl
            cap = cl.__pyx_capi__['dsyevd']
            api = ctypes.pythonapi
            api.PyCapsule_GetName.restype = ctypes.c_char_p
            api.PyCapsule_GetName.argtypes = [ctypes.py_object]
            api.PyCapsule_GetPointer.restype = ctypes.c_void_p
            api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
            _DSYEVD = api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap)) or 0
        except Exception:  # noqa: BLE001
            _DSYEVD = 0
    return _DSYEVD


def robust_planes(P, idx, threads=0):
    """fastgeo.robust_planes (numba) to the bit: (centres, normals, heights), or None without the library or when it
    declines (numba then raises or answers as before)."""
    L = lib()
    if L is None or not hasattr(L, 'lf_robust_planes') or not _dsyevd():
        return None
    P = np.ascontiguousarray(P, np.float64)
    idx = np.ascontiguousarray(idx, np.int64)
    if P.ndim != 2 or P.shape[1] != 3 or idx.ndim != 2:
        return None
    m, k = idx.shape
    C, N, H = np.empty((m, 3)), np.empty((m, 3)), np.empty(m)
    r = L.lf_robust_planes(len(P), _ptr(P), m, k, _ptr(idx), _dsyevd(), _ptr(C), _ptr(N), _ptr(H), int(threads))
    return (C, N, H) if r == 0 else None


def nanmedian_mid(a, threads=0):
    """np.nanmedian(a, axis=1) of a 3-d float32 or float64 array a (numpy's numbers to the bit: limbfast
    lf_nanmedian_mid_*; NaN where a slice is all NaN, without numpy's warning), or None."""
    L = lib()
    if L is None or not hasattr(L, 'lf_nanmedian_mid_f64') or a.ndim != 3 or a.dtype not in (np.float32, np.float64):
        return None
    a = np.ascontiguousarray(a)
    o, n, i = a.shape
    out = np.empty((o, i), a.dtype)
    f = L.lf_nanmedian_mid_f32 if a.dtype == np.float32 else L.lf_nanmedian_mid_f64
    return out if f(o, n, i, _ptr(a), _ptr(out), int(threads)) == 0 else None


def pair_medians(L3, min_count, threads=0):
    """texture.colorize's colour ratios: for every two photos a < b that both saw at least min_count vertices of
    L3 (m, n, 3) float32 (NaN: not seen), np.median over them of L3[a] - L3[b] per channel. (pairs (k, 2), medians
    (k, 3) float32, shared counts (k,)) in the order a, then b, ascending; or None."""
    L = lib()
    if L is None or not hasattr(L, 'lf_pair_medians') or L3.ndim != 3 or L3.shape[2] != 3 or L3.dtype != np.float32:
        return None
    L3 = np.ascontiguousarray(L3)
    m, n = L3.shape[:2]
    k = max(m * (m - 1) // 2, 1)
    pairs, med, cnt = np.empty((k, 2), np.int64), np.empty((k, 3), np.float32), np.empty(k, np.int64)
    r = L.lf_pair_medians(m, n, _ptr(L3), int(min_count), _ptr(pairs), _ptr(med), _ptr(cnt), int(threads))
    return (pairs[:r], med[:r], cnt[:r]) if r >= 0 else None


def volume(mesh):
    """mesh.volume, trimesh's to the bit (limbfast lf_trimesh_volume: its first integral alone, not all ten; ~0.1 s
    less on a hull), or trimesh's own."""
    L = lib()
    if L is None or not hasattr(L, 'lf_trimesh_volume') or len(mesh.faces) == 0:
        return mesh.volume
    V = np.ascontiguousarray(mesh.vertices, np.float64)
    F = np.ascontiguousarray(mesh.faces, np.int64)
    v = L.lf_trimesh_volume(len(V), _ptr(V), len(F), _ptr(F), 0)
    return np.float64(v) if np.isfinite(v) else mesh.volume
