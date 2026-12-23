"""Shape from the torch shading + outlines (GPU, ~1 min): the starting surface (outline hull) is moved until
  - drawn from every camera, it covers the limb's mask in that photo (outline term), and
  - every surface point, with the torch at the camera (cos / distance^2), the room light and each photo's
    exposure accounted for, shows one albedo in all photos that see it (shading term, irshade.cost).
The shading term ranks the true shape of the printed hand above shifted, bumpy and smoothed copies of it and far
above the outline hull, so minimising it carves the hollows the outlines cannot see (palm, knuckles, thumb web).
Vertex updates go through "large steps" smoothing (Nicolet et al. 2021), coarse to fine.

Usage: python irshape.py <prep.npz> <in.ply> <out.ply> [key=value ...]
"""
import sys
import time

import numpy as np
import torch
import nvdiffrast.torch as dr
import trimesh
from largesteps.geometry import compute_matrix
from largesteps.optimize import AdamUniform
from largesteps.parameterize import to_differential
from largesteps.solvers import CholeskySolver, solve as lsolve

from irrefine import Views, vertex_normals, dev, sample
import torch.nn.functional as tF
from irshade import Light, cost

# the shading and normal terms in two GPU kernels (irfused.py: the same numbers, ~8x faster); 0: PyTorch's
try:
    import irfused
except Exception:  # noqa: BLE001  (no Triton)
    irfused = None
FUSED = irfused is not None and __import__('os').environ.get('LIMBSCAN_SHAPE_FUSED', '1') == '1'

# the outlines drawn by OpenGL (nvdiffrast's GL rasteriser on the GPU's own raster hardware: ~3x faster than its CUDA
# rasteriser on these 0.2-0.4 M small triangles x 20-30 photos) when LIMBSCAN_SHAPE_GL=1 and the image has EGL
# (limbgpu-gl); else CUDA. The two differ only in which of two neighbouring triangles holds a pixel on their edge.
GL = __import__('os').environ.get('LIMBSCAN_SHAPE_GL', '0') == '1'
_GL = None


def context():
    """The rasteriser's context: OpenGL's (made once per process, see GL) or CUDA's."""
    global _GL
    if GL:
        if _GL is None:
            try:
                # (no derivatives of the barycentrics: nothing here uses them, and making them cost the drawing a
                # second output and a copy each call)
                _GL = dr.RasterizeGLContext(output_db=False)
            except Exception as e:  # noqa: BLE001
                print(f'[shape] no OpenGL rasteriser ({str(e)[:200]}): CUDA', flush=True)
                _GL = False
        if _GL:
            return _GL
    return dr.RasterizeCudaContext()


# The "large steps" solves (the surface from its smoothed coordinates: one forward and one backward each iteration,
# ~40 % of the step with cholespy) by cuDSS, NVIDIA's sparse direct solver (nvmath-python, in the limbgpu-ds image)
# when it is there: a Cholesky factor of the same matrix, made on the GPU (21 Dec, 87k / 193k vertices: set-up 0.46 /
# 1.13 s -> 0.10 / 0.19 s, a solve 3.5 / 7.3 ms -> 0.63 / 1.2 ms), the same surface to float rounding (3e-6). Its
# last bits vary from run to run; so do the outline gradient's (nvdiffrast's atomic sums), and the camera fix moves
# as much from a 1e-6 nudge to one gradient as from the solver (~0.1 degree): it was never repeatable by design.
# LIMBSCAN_SHAPE_SOLVER=cholespy: cholespy's (largesteps' own).
SOLVER = __import__('os').environ.get('LIMBSCAN_SHAPE_SOLVER', 'cudss')
_DSS = None  # False: cuDSS failed once in this process (not tried again)


class _Cudss:
    """M x = b for b n x 3, M = I + lam L (symmetric positive definite): cuDSS's Cholesky factor of M's lower half."""

    def __init__(self, M):
        import weakref
        from nvmath.sparse.advanced import (DirectSolver, DirectSolverMatrixType, DirectSolverMatrixViewType,
                                            DirectSolverOptions)
        M = M.coalesce()
        ij, v = M.indices(), M.values()
        low = ij[0] >= ij[1]
        self.A = torch.sparse_coo_tensor(ij[:, low], v[low], M.shape).coalesce().to_sparse_csr()
        self.b = torch.zeros(3, M.shape[0], dtype=v.dtype, device=v.device).T  # (column-major, as cuDSS takes it)
        s = DirectSolver(self.A, self.b, options=DirectSolverOptions(
            sparse_system_type=DirectSolverMatrixType.SPD, sparse_system_view=DirectSolverMatrixViewType.LOWER))
        self.close = weakref.finalize(self, s.free)  # (cuDSS's objects released when done with, or dropped)
        self.close.atexit = False
        s.plan()
        s.factorize()
        self.s = s

    def solve(self, b, backward=False):
        self.b.copy_(b)  # (the solver holds self.b itself: no reset_operands needed)
        return self.s.solve().contiguous()  # (a new tensor each time)


def solver(M):
    """M's solver for lsolve (largesteps' differentiable solve): cuDSS's (SOLVER) or cholespy's."""
    global _DSS
    if SOLVER == 'cudss' and _DSS is not False:
        try:
            S = _Cudss(M)
            _DSS = True
            return S
        except Exception as e:  # noqa: BLE001  (no nvmath / cuDSS in the image)
            print(f'[shape] no cuDSS ({str(e)[:200]}): cholespy', flush=True)
            _DSS = False
    return CholeskySolver(M)


def warm():
    """cuDSS loaded (gpuserve.py's start), not in the first step."""
    if SOLVER == 'cudss':
        V = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=torch.float32, device=dev)
        F = torch.tensor([[0, 1, 2], [1, 3, 2]], device=dev)
        S = solver(compute_matrix(V, F, 1.0))
        S.solve(torch.ones(4, 3, device=dev))
        if hasattr(S, 'close'):
            S.close()
        torch.cuda.synchronize()


def warm_run():
    """Both of the scan's runs (the camera fix's and the shape step's, at every level) a few iterations each on a small
    sphere seen by three photos, results dropped (gpuserve.py's start): the first camera fix of a scan otherwise took
    0.4 s longer than the next, loading the kernels it uses for the first time (22 Dec: 1.24 s against 0.85)."""
    import os
    import tempfile
    global _FLIP, WV
    sph = trimesh.creation.icosphere(subdivisions=3, radius=50.0)
    H, W, f = 96, 64, 200.0
    names, Ks, Rs, ts, imgs, masks, nrms = [], [], [], [], [], [], []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    for k, a in enumerate((0.0, 2.1, 4.2)):  # (three cameras 300 mm from the centre, around it)
        c, sn = np.cos(a), np.sin(a)
        R = np.array([[c, 0, -sn], [0, 1, 0], [sn, 0, c]])
        t = np.array([0.0, 0.0, 300.0])
        d = np.stack([(xx - W / 2) / f, (yy - H / 2) / f, np.ones_like(xx)], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        o = -R.T @ t  # the camera centre; the rays d in the camera frame hit the sphere where |o + s R^T d| = 50
        dw = d @ R
        b = dw @ o
        disc = b * b - (o @ o - 50.0 ** 2)
        hit = disc > 0
        s_ = -b - np.sqrt(np.where(hit, disc, 0))
        n = (o + s_[..., None] * dw) / 50.0 @ R.T  # (normals in the camera frame)
        names.append(f'w{k}.jpg')
        Ks.append(np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]))
        Rs.append(R)
        ts.append(t)
        imgs.append(np.where(hit[..., None], 180, 40).astype(np.uint8).repeat(3, -1))
        masks.append(np.where(hit, 255, 0).astype(np.uint8))
        nrms.append(np.where(hit[..., None], np.clip((n + 1) * 127.5, 0, 255), 0).astype(np.uint8))
    with tempfile.TemporaryDirectory() as d:
        prep, start = os.path.join(d, 'prep.npz'), os.path.join(d, 'start.ply')
        np.savez(prep, names=np.array(names), K=np.stack(Ks), R=np.stack(Rs), t=np.stack(ts),
                 w_norm_v=np.ones(len(sph.vertices), np.float32),
                 **{f'img_{i}': im for i, im in enumerate(imgs)}, **{f'mask_{i}': m for i, m in enumerate(masks)},
                 **{f'nrm_{i}': q for i, q in enumerate(nrms)})
        trimesh.Trimesh(sph.vertices * 1.05, sph.faces, process=False).export(start)
        import contextlib
        import io
        quiet = lambda *a, **k: None  # noqa: E731
        for kw in (dict(levels=(2,), iters=(3,), lr=0.25, w_sil=300, w_shade=0, n_pts=500, pose=1.0),
                   dict(levels=(2, 1, 0), iters=(3, 3, 3), lr=0.25, w_sil=300, n_pts=500, w_norm=15.0)):
            _FLIP = WV = None
            with contextlib.redirect_stdout(io.StringIO()):  # (normal_cost's own line about MoGe's axes)
                run(prep, start, os.path.join(d, 'out.ply'), log=quiet, **kw)
    _FLIP = WV = None
    torch.cuda.synchronize()


def surface_samples(V, F, n):
    fa = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1).norm(dim=1).detach()
    fi = torch.multinomial(fa, n, replacement=True)
    b = torch.rand(n, 2, device=dev)
    # (folded back into the triangle without indexing by a mask, which waits for the GPU every iteration: the same
    # numbers, 22 Dec)
    b = torch.where((b.sum(1) > 1)[:, None], 1 - b, b)
    return fi, torch.stack([1 - b[:, 0] - b[:, 1], b[:, 0], b[:, 1]], 1)


def _samples(V, N, F, fi, bw):
    """The samples' points and unit normals from the surface's vertices and vertex normals: faces fi, barycentric
    weights bw (irfused.tri_sample: the same numbers, one kernel each way)."""
    if FUSED:
        return irfused.tri_sample(V, F, fi, bw), irfused.tri_sample(N, F, fi, bw, norm=True)
    return (V[F[fi]] * bw[..., None]).sum(1), torch.nn.functional.normalize((N[F[fi]] * bw[..., None]).sum(1), dim=1)


def _batch(vw, budget=1.5e9):
    """Photos drawn at once: as many as fit in ~1.5 GB (~64 bytes a pixel with the gradients) - all of a walk-around
    scan's cropped photos at every level (12 at a time cost ~40 kernel launches a batch each step for nothing), a
    dozen full-size ones."""
    return max(1, min(vw.n, int(budget // (64 * vw.H * vw.W))))


_TOPO = (None, None)


def _topology(Fi):
    """nvdiffrast's table of the triangles' shared edges for antialias, made once per surface (antialias made the
    same table again in every call)."""
    global _TOPO
    if _TOPO[0] is not Fi:
        _TOPO = (Fi, dr.antialias_construct_topology_hash(Fi))
    return _TOPO[1]


def outline(vw, glctx, V, Fi, batch=None):
    """Outline mismatch (mean squared, coverage vs mask), its gradient at the vertices, and the depth buffers for
    visibility - drawn a few photos at a time so full-size photos fit in GPU memory."""
    batch = batch or _batch(vw)
    Vg = V.clone().requires_grad_(True)
    zbs, tot = [], torch.zeros((), device=V.device)
    norm = getattr(vw, '_vsum', None)
    if norm is None:
        norm = vw._vsum = vw.valid.sum()  # (once per level)
    th = _topology(Fi)
    for s in range(0, vw.n, batch):
        e = min(vw.n, s + batch)
        sub = _Sub(vw, s, e)
        clip, zv = irfused.clip(sub, Vg) if FUSED else sub.clip(Vg)
        # drawn from the clip coordinates without their gradient: the outline's gradient is antialias's alone (the
        # drawing's own backward ran on zeros every iteration: ~0.25 s a run for nothing, 22 Dec)
        rast, _ = dr.rasterize(glctx, clip.detach(), Fi, (vw.H, vw.W))
        if FUSED:  # (irfused.outline_term: the same gradient, three kernels instead of ~14)
            cov = irfused.cover(rast)
            aa = dr.antialias(cov, rast, clip, Fi, topology_hash=th)
            sil, g = irfused.outline_term(aa.detach(), vw.mask[s:e], vw.valid[s:e], norm)
            aa.backward(g)
        else:
            cover = dr.antialias((rast[..., 3:] > 0).float(), rast, clip, Fi, topology_hash=th)[..., 0]
            sil = (((cover - vw.mask[s:e]) ** 2) * vw.valid[s:e]).sum() / norm
            sil.backward()
        tot = tot + sil.detach()  # (no .item(): the GPU is not waited for between batches)
        with torch.no_grad():
            zb, _ = dr.interpolate(zv[..., None].contiguous(), rast, Fi)
            if FUSED:
                zbs.append(irfused.empty_far(zb, cov)[..., 0])
            else:
                zbs.append(zb.masked_fill_(rast[..., 3:] <= 0, 1e9)[..., 0])  # (in place: the same numbers)
        del rast, clip, zv
    return tot, Vg.grad, zbs[0] if len(zbs) == 1 else torch.cat(zbs)  # (one batch, a walk-around: no copy)


def depth_only(vw, glctx, V, Fi, batch=None):
    """outline's depth buffers alone (the same numbers), for the iterations that fit the light only."""
    batch = batch or _batch(vw)
    zbs = []
    for s in range(0, vw.n, batch):
        e = min(vw.n, s + batch)
        sub = _Sub(vw, s, e)
        clip, zv = irfused.clip(sub, V) if FUSED else sub.clip(V)
        rast, _ = dr.rasterize(glctx, clip, Fi, (vw.H, vw.W))
        zb, _ = dr.interpolate(zv[..., None].contiguous(), rast, Fi)
        zbs.append(zb.masked_fill_(rast[..., 3:] <= 0, 1e9)[..., 0])
        del rast, clip, zv
    return zbs[0] if len(zbs) == 1 else torch.cat(zbs)


def rodrigues(w):
    """Rotation matrices (n, 3, 3) of axis-angle vectors w (n, 3), differentiable."""
    th = w.norm(dim=1, keepdim=True).clamp(min=1e-9)
    k = w / th
    K = torch.zeros(len(w), 3, 3, device=w.device, dtype=w.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=w.device)[None] + s * K + (1 - c) * (K @ K)


class _Sub:
    """A slice of the photos with the same projection helpers; with per-photo pose corrections (vw.dw, vw.dt) when
    present, each slice building its own graph to them (the outline is drawn and differentiated slice by slice)."""

    def __init__(self, vw, s, e):
        self.f, self.c = vw.f[s:e], vw.c[s:e]
        if getattr(vw, 'pose', None) is not None:  # (irpose.py: the limb's own movement)
            self.R, self.t = vw.pose(s, e)
        else:
            self.R, self.t = vw.R[s:e], vw.t[s:e]
            if getattr(vw, 'dw', None) is not None:
                self.R = rodrigues(vw.dw[s:e]) @ vw.R0[s:e]
                self.t = vw.t0[s:e] + vw.dt[s:e]
        self.H, self.W = vw.H, vw.W

    cam = Views.cam
    clip = Views.clip


_FLIP = None
WV = None


def _vis(vw, P, zb):
    """(n, N) bool: sample P seen in each photo - inside it, in the limb's valid area, nearest to the camera there."""
    with torch.no_grad():
        Xc, uv = vw.cam(P)
        pix = uv.floor().long()
        inside = (pix[..., 0] >= 0) & (pix[..., 0] < vw.W) & (pix[..., 1] >= 0) & (pix[..., 1] < vw.H)
        px, py = pix[..., 0].clamp(0, vw.W - 1), pix[..., 1].clamp(0, vw.H - 1)
        ar = torch.arange(vw.n, device=dev)[:, None]
        return inside & (Xc[..., 2] < zb[ar, py, px] + 1.0) & (vw.valid[ar, py, px] > 0)


def normal_cost(vw, P, Pn, vis, wp=None):
    """The surface's direction against the MoGe-2 normals of the photos that see it (inside the cut-out, facing the
    camera): mean of 1 - cos. The photos' palm, knuckles and creases the outlines cannot carve. MoGe's axis
    convention is found once (the sign flips that best match the current surface)."""
    global _FLIP
    _, uv = vw.cam(P)
    Nm = sample(vw.nrm, uv, vw.W, vw.H)  # (n, N, 3)
    Nc = torch.einsum('nij,pj->npi', vw.R, Pn)  # surface normals in each camera's frame
    with torch.no_grad():
        if not hasattr(vw, 'deep'):
            # well inside the cut-out only (~12 px at full size from its edge): the palm and the back of the hand,
            # not the fingers - MoGe's normals are too coarse across a finger 15-20 px wide (1 Nov: fingers 96 -> 88 %
            # on the printed hand with them, palm 92 -> 97 %)
            k = 2 * max(2, 12 >> getattr(vw, 'level', 0)) + 1
            vw.deep = -tF.max_pool2d(-vw.mask[:, None], k, 1, k // 2)[:, 0]
        inn = sample(vw.deep[:, None], uv, vw.W, vw.H)[..., 0] > 0.5
        ok = vis & inn & (Nm.norm(dim=-1) > 0.5) & (Nc[..., 2] < -0.2)  # facing the camera (OpenCV: -z)
        if _FLIP is None:
            best = None
            for fx in (1, -1):
                for fy in (1, -1):
                    for fz in (1, -1):
                        f = torch.tensor([fx, fy, fz], device=dev, dtype=torch.float32)
                        c = (tF.normalize(Nm * f, dim=-1) * Nc).sum(-1)[ok].mean().item()
                        if best is None or c > best[0]:
                            best = (c, f)
            _FLIP = best[1]
            print(f'[shape] MoGe normals: axis signs {_FLIP.tolist()}, initial agreement {best[0]:.3f}', flush=True)
    Nm = tF.normalize(Nm * _FLIP, dim=-1)
    c = (Nm * Nc).sum(-1)
    w = ok.float()
    norm = w.sum().clamp(min=1)  # (normalised over all seen points: gating a region must not make it pull harder)
    if wp is not None:  # per surface point: where the normals may act (palm and back of the hand, see shape.py)
        w = w * wp[None]
    return ((1 - c) * w).sum() / norm


def _progress(log, level, it, n_it, sil, sh, V, V0, popt, dw, dt, t0):
    mv = (V - V0).norm(dim=1)
    cams = ''
    if popt is not None:
        a = dw.detach().norm(dim=1) * 57.2958
        b = dt.detach().norm(dim=1)
        cams = f'  cameras turned med {a.median().item():.2f} max {a.max().item():.2f} deg, ' \
               f'moved med {b.median().item():.2f} max {b.max().item():.2f} mm'
    log(f'[shape] L{level} it {it:4d}  outline {sil.item() * 100:.3f}  shading {sh.item() * 100:.3f}  '
        f'moved med {mv.median().item():.2f} p95 {mv.quantile(0.95).item():.2f} mm{cams}  {time.time() - t0:.0f}s')


def run(prep, src, dst, levels=(2, 1, 0), iters=(150, 150, 100), lam=30.0, lr=0.03, w_sil=1.0, w_shade=1.0,
        n_pts=150000, pose=0.0, w_fold=0.0, fold_cos=0.5, w_norm=0.0, log=print):
    """pose > 0: the photos' cameras are corrected too (a small rotation and shift each, at the coarse levels): a
    camera placed slightly off, or a limb that moved a little between photos, is lined up with the others instead of
    carving its error into the shape. pose = learning-rate scale (1: ~0.03 degree, 0.03 mm per step)."""
    t0 = time.time()
    z = dict(np.load(prep))  # (read once: every level's Views used to read all photos from the file again)
    # every level's photos made ready in the background, in order, while the set-up and the levels before run (the
    # same numbers; the GPU stood idle ~0.1 s a level while the CPU averaged the photos down, 22 Dec)
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(1)
    views = [ex.submit(Views, z, level) for level, _ in zip(levels, iters)]
    ex.shutdown(wait=False)
    m = trimesh.load(src, process=False)
    V0 = torch.tensor(m.vertices, dtype=torch.float32, device=dev)
    global WV
    WV = torch.tensor(z['w_norm_v'], dtype=torch.float32, device=dev) if 'w_norm_v' in z else None
    F = torch.tensor(m.faces, dtype=torch.int64, device=dev)
    Fi = F.int().contiguous()
    M = compute_matrix(V0, F, lam)
    S = solver(M)
    # w_fold > 0: a face whose normal turns more than acos(fold_cos) from where it started is penalised - the surface
    # may move to match the photos but not fold over itself (31 Oct: a flap in the thumb web of a printed hand where
    # the step pulled a saddle inward further than its curvature allows)
    FN0 = torch.nn.functional.normalize(torch.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]], dim=1), dim=1)
    u = to_differential(M, V0).clone().requires_grad_(True)
    opt = AdamUniform([u], lr=lr)
    glctx = context()
    light = Light(len(z['names']))
    lopt = torch.optim.Adam(light.parameters(), lr=0.03)
    nv = len(z['names'])
    dw = torch.zeros(nv, 3, device=dev, requires_grad=True)
    dt = torch.zeros(nv, 3, device=dev, requires_grad=True)
    popt = torch.optim.Adam([{'params': [dw], 'lr': 5e-4 * pose}, {'params': [dt], 'lr': 0.03 * pose}]) if pose else None
    # outlines only (the camera correction, shape.CAMFIX_ARGS): the shading and normal terms count 0, so their samples,
    # the light fitted alone first and the light itself change nothing - left out (same corrections, half the time)
    outline_only = w_shade == 0 and w_norm == 0
    for k, (level, n_it) in enumerate(zip(levels, iters)):
        vw = views[k].result()
        views[k] = None  # (freed with the level)
        vw.level = level
        refine_pose = popt is not None and (level != levels[-1] or len(levels) == 1)
        vw.R0, vw.t0 = vw.R.clone(), vw.t.clone()
        if popt is not None:
            vw.dw, vw.dt = (dw, dt) if refine_pose else (dw.detach(), dt.detach())
        first = 0 if outline_only else -60 if level == levels[0] else 0
        Vw = None
        for it in range(first, n_it):  # negative: fit the light alone first
            if it < 0 and popt is None:
                # the light fitted alone: the surface stands still, so it is worked out once and not differentiated,
                # and only the depth buffers are drawn (the same light as differentiating everything, ~4x faster)
                if Vw is None:
                    with torch.no_grad():
                        Vw = lsolve(S, u)
                        Nw = vertex_normals(Vw, F)
                        zb = depth_only(vw, glctx, Vw, Fi)  # (drawn once: the same buffers every iteration)
                fi, bw = surface_samples(Vw, F, n_pts)
                with torch.no_grad():
                    P, Pn = _samples(Vw, Nw, F, fi, bw)
                vis = None if FUSED else _vis(vw, P, zb)
                if FUSED:
                    sh, _ = irfused.costs(vw, light, P, Pn, zb)
                else:
                    sh, ok = cost(vw, light, P, Pn, vis)
                if w_norm > 0 and vw.nrm is not None and _FLIP is None:
                    # (no light in it: only MoGe's axis signs, on the same samples as before)
                    normal_cost(vw, P, Pn, vis if vis is not None else _vis(vw, P, zb))
                lopt.zero_grad()
                (w_shade * sh * 100).backward()
                lopt.step()
                if it % 50 == 0:
                    log(f'[shape] L{level} it {it:4d}  (light alone)  shading {sh.item() * 100:.3f}  {time.time() - t0:.0f}s')
                continue
            V = lsolve(S, u)
            N = vertex_normals(V, F)
            if popt is not None:
                with torch.no_grad():  # the shading below sees the corrected cameras (without a gradient to them)
                    vw.R = rodrigues(dw) @ vw.R0
                    vw.t = vw.t0 + dt
                    vw.C = -torch.einsum('nji,nj->ni', vw.R, vw.t)
                popt.zero_grad()
            sil, gV, zb = outline(vw, glctx, V.detach(), Fi)
            if outline_only:
                opt.zero_grad()
                V.backward(gV * (w_sil * 100))
                opt.step()
                if refine_pose:
                    popt.step()
                    with torch.no_grad():  # no common motion of all cameras (that is the whole model moving)
                        dw -= dw.mean(0)
                        dt -= dt.mean(0)
                if it % 50 == 0 or it == n_it - 1:
                    _progress(log, level, it, n_it, sil, torch.zeros(()), V, V0, popt, dw, dt, t0)
                continue
            fi, bw = surface_samples(V, F, n_pts)
            P, Pn = _samples(V, N, F, fi, bw)
            use_n = w_norm > 0 and vw.nrm is not None
            wp = (WV[F[fi]] * bw).sum(1) if use_n and WV is not None else None
            if FUSED:
                if use_n and _FLIP is None:
                    with torch.no_grad():  # (MoGe's axis signs, once)
                        normal_cost(vw, P.detach(), Pn.detach(), _vis(vw, P.detach(), zb))
                sh, nc = irfused.costs(vw, light, P, Pn, zb, wp, _FLIP if use_n else None)
                if use_n:
                    sh = sh + w_norm * nc
            else:
                vis = _vis(vw, P, zb)
                sh, ok = cost(vw, light, P, Pn, vis)
                if use_n:
                    sh = sh + w_norm * normal_cost(vw, P, Pn, vis, wp)
            if w_fold > 0:
                FN = torch.nn.functional.normalize(torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1), dim=1)
                sh = sh + w_fold * torch.relu(fold_cos - (FN * FN0).sum(1)).pow(2).sum() / 1000.0
            opt.zero_grad()
            lopt.zero_grad()
            # the outline gradient was computed photo batch by photo batch (memory): injected at the vertices
            torch.autograd.backward([w_shade * sh * 100, V], [None, gV * (w_sil * 100)])
            if it >= 0:
                opt.step()
                if refine_pose:
                    popt.step()
                    with torch.no_grad():  # no common motion of all cameras (that is the whole model moving)
                        dw -= dw.mean(0)
                        dt -= dt.mean(0)
            lopt.step()
            if it % 50 == 0 or it == n_it - 1:
                _progress(log, level, it, n_it, sil, sh, V, V0, popt, dw, dt, t0)
        del vw
    V = lsolve(S, u).detach().cpu().numpy()
    if hasattr(S, 'close'):
        S.close()
    trimesh.Trimesh(V, m.faces, process=False).export(dst)
    if popt is not None:  # the corrected cameras: R' = rot(dw) R, t' = t + dt (camera frame, mm)
        np.savez(str(dst) + '.poses.npz', names=z['names'], dw=dw.detach().cpu().numpy(), dt=dt.detach().cpu().numpy())
    log(f'[shape] done in {time.time() - t0:.0f}s')


def main(argv):
    """argv: <prep.npz> <in.ply> <out.ply> [key=value ...] (the command line; also gpuserve.py's requests)."""
    global _FLIP, WV
    _FLIP = WV = None  # (a fresh start when one process runs several)
    kw = {}
    for a in argv[3:]:
        k, v = a.split('=')
        kw[k] = tuple(int(x) for x in v.split(',')) if ',' in v else float(v)
    if 'n_pts' in kw:
        kw['n_pts'] = int(kw['n_pts'])
    for k in ('levels', 'iters'):  # a single level / iteration count
        if k in kw and not isinstance(kw[k], tuple):
            kw[k] = (int(kw[k]),)
    run(argv[0], argv[1], argv[2], **kw)


if __name__ == '__main__':
    main(sys.argv[1:])
