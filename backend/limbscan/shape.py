"""The final shape on the GPU: walk-around scans by limbscan/irform.py (form: the outline model moved to where the photos
agree, ~1 s), the others by limbscan/irshape.py (refine, ~1 min on the RTX 4070 Ti SUPER in October, 3-6 s since): the outline
hull moved until it matches every photo's outline and the torch shading. Both in the podman image `limbgpu` (PyTorch +
nvdiffrast).

Validated on the printed hand (two torch scans) against its STL: 95 % of the surface within 2 mm and 89 % within
1 mm (hull: 82 % / 71 %), fingers and palm 91-95 % within 2 mm.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import trimesh

IMAGE = os.environ.get('LIMBSCAN_GPU_IMAGE', 'limbgpu')
GL = os.environ.get('LIMBSCAN_SHAPE_GL', '0')  # 1: the outlines drawn by OpenGL (irshape.GL; needs an image with EGL)
CODE = Path(__file__).resolve().parent
# iters: steps at the coarse, middle and full picture size. 300,200,100 until 12 Nov; two thirds of each gives the same
# surface within what two runs of the full count differ by (the step draws random surface points), in 68 s instead of
# 93: against the mean of three full runs, vertex by vertex, an arm scan 0.08 mm typical / 0.51 mm at the 99th
# percentile (the full runs themselves 0.03-0.06 / 0.48-1.05), the mold 0.14 / 0.83 (0.14-0.34 / 0.61-2.01), and the
# mold against its design 0.70 mm as before. Half of each (150,100,50) does not: 0.22 / 1.24 on the arm.
ARGS = os.environ.get('LIMBSCAN_SHAPE_ARGS', 'lr=0.25 w_sil=300 iters=200,130,70 n_pts=100000').split()


def available():
    return os.environ.get('LIMBSCAN_SHAPE', '1') == '1' and shutil.which('podman') is not None \
        and shutil.which('nvidia-smi') is not None


def _sample_even(mesh, count, radius):
    """trimesh.sample.sample_surface_even(mesh, count, radius=radius, seed=0): the same points; the close pairs among
    its 3 x count samples found in Rust (limbfast: ~0.05 s instead of 0.75)."""
    from . import fast
    r = fast.sample_surface(mesh, count * 3, seed=0)  # (the same points, in Rust: 0.22 -> ~0.03 s)
    pts, fi = r if r is not None else trimesh.sample.sample_surface(mesh, count * 3, seed=0)
    keep = fast.remove_close(pts, radius)
    if keep is None:
        return trimesh.sample.sample_surface_even(mesh, count, radius=radius, seed=0)
    return pts[keep][:count], fi[keep][:count]


def clean(start, shaped, mu=10.0, depth=8, sm=None):
    """The GPU step's correction without its wrinkle noise: the per-vertex correction low-passed on the surface
    (sparse solve), then a fresh watertight surface (screened Poisson) - no folded triangles. Same accuracy on the
    printed hand (94 % within 2 mm), far less 'crumpled' (2-5 mm wrinkles, speckle)."""
    import numpy as np
    import open3d as o3d
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    from scipy.spatial import cKDTree
    F = start.faces
    n = len(start.vertices)
    D0 = np.asarray(shaped.vertices) - start.vertices
    if sm is not None and sm.c == mu and sm.n == n and np.array_equal(sm.faces, F):
        D = sm.solve(D0)  # (sm: _smoother(start), factored for mu: refine does that while the GPU step runs)
    else:
        A, L = _mesh_laplacian(F, n)
        D = spl.splu((sp.eye(n) + mu * L).tocsc()).solve(D0)
    if UNFOLD:
        A, L = _mesh_laplacian(F, n)
        # where the GPU step folded the surface over (its normal turned more than ~90 degrees from the outline model's:
        # the thumb web, the base of a finger gap - 31 Oct, a fold the user saw in the thumb web of a printed hand),
        # the correction there and a few rings around it is replaced by a much smoother one: a smooth hollow instead
        # of a crease. Elsewhere the detail stays.
        folded = (trimesh.Trimesh(start.vertices + D, F, process=False).vertex_normals * start.vertex_normals).sum(1) \
            < UNFOLD_COS
        if folded.any():
            zone = folded.astype(float)
            for _ in range(UNFOLD_RINGS):
                zone = np.minimum(1.0, zone + A @ zone)
            Ds = spl.splu((sp.eye(n) + UNFOLD_MU * L).tocsc()).solve(D0)
            w = spl.splu((sp.eye(n) + 2.0 * L).tocsc()).solve(zone)[:, None].clip(0, 1)  # soft edge
            D = D * (1 - w) + Ds * w
    m = trimesh.Trimesh(start.vertices + D, F, process=False)
    P, fi = _sample_even(m, 400000, 0.35)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.normals = o3d.utility.Vector3dVector(m.face_normals[fi])
    # (8 threads: the default, all 28 of the hybrid CPU, took 0.5-0.7 s instead of 0.35; multi-threaded either way, so
    # not repeatable to the last bit either way - runs differ by < 0.0001 mm)
    pm, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, scale=1.1, linear_fit=True,
                                                                       n_threads=8)
    full = trimesh.Trimesh(np.asarray(pm.vertices), np.asarray(pm.triangles), process=False)
    out = full.copy()
    d, _ = cKDTree(P).query(out.triangles_center)
    out.update_faces(d < 2.0)
    out.remove_unreferenced_vertices()
    from . import fast
    out = max(fast.split(out), key=lambda x: len(x.faces))  # (= out.split(only_watertight=False), faster)
    if out.is_watertight:
        return out
    if m.is_watertight:
        return m
    # neither is closed: the Poisson surface uncropped (closed by construction), its largest piece
    full = max(fast.split(full), key=lambda x: len(x.faces))
    return full


UNFOLD = os.environ.get('LIMBSCAN_UNFOLD', '0') == '1'  # smooth out folds left by the GPU step (see clean)
UNFOLD_MU = float(os.environ.get('LIMBSCAN_UNFOLD_MU', '300'))
UNFOLD_COS = float(os.environ.get('LIMBSCAN_UNFOLD_COS', '0'))  # surface turned more than acos(this) from the outline model
UNFOLD_RINGS = int(os.environ.get('LIMBSCAN_UNFOLD_RINGS', '6'))
CAMFIX = os.environ.get('LIMBSCAN_CAMFIX', '0') == '1'
CAMFIX_WALK = os.environ.get('LIMBSCAN_CAMFIX_WALK', '1') == '1'  # walk-around scans: on unless set to 0
CAMFIX_MAX_DEG = 2.0  # a camera turned further than this is left where it was
CAMFIX_ARGS = 'levels=2 iters=150 lr=0.25 w_sil=300 w_shade=0 n_pts=50000 pose=1'.split()


def _gpu_run(work, args, cmd=('irshape.py', '/work/prep.npz', '/work/start.ply', '/work/shape.ply')):
    cache = Path.home() / '.cache' / 'lgcache'
    cache.mkdir(parents=True, exist_ok=True)
    return ['podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all', '--security-opt', 'label=disable',
            '-e', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', '-e', f'LIMBSCAN_SHAPE_GL={GL}',
            '-v', f'{cache}:/root/.cache',
            '-v', f'{CODE}:/code:ro', '-v', f'{work}:/work', '-w', '/code', IMAGE,
            'python', *cmd, *args]


SERVE = os.environ.get('LIMBSCAN_GPU_SERVE', '1') == '1'


def serve_start(job, match_first=False):
    """The scan's warm GPU process (gpuserve.py), started with the scan: its container, PyTorch and CUDA are ready by
    the time the camera fix and the shape step need them (~1.6 s each otherwise). _gpu falls back to a container of
    its own whenever it is not running. match_first: the scan's first GPU request is the matching (a walk-around):
    the shape steps' set-up waits until it is done (gpuserve.main)."""
    if not (SERVE and available()):
        return
    q = job.root / 'gpuq'
    shutil.rmtree(q, ignore_errors=True)
    q.mkdir()
    if match_first:
        (job.root / 'gpu_free').unlink(missing_ok=True)  # (an earlier run's: it starts the shape steps' warm-up)
    cache = Path.home() / '.cache' / 'lgcache'
    cache.mkdir(parents=True, exist_ok=True)
    cmd = ['podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all', '--security-opt', 'label=disable',
           '-e', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', '-e', f'LIMBSCAN_SHAPE_GL={GL}',
           '-v', f'{cache}:/root/.cache',
           '-v', f'{CODE}:/code:ro', '-v', f'{job.root.resolve()}:/scan', '-w', '/code', IMAGE,
           'python', 'gpuserve.py', '/scan/gpuq'] + (['--match-first'] if match_first else [])
    with open(q / 'serve.log', 'w') as f:
        job.gpu = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    job.gpu_n = 0


def serve_stop(job):
    """The warm GPU process told to stop (it exits by itself within a moment; its container is removed)."""
    p = getattr(job, 'gpu', None)
    if p is None:
        return
    job.gpu = None
    if p.poll() is None:
        try:
            (job.root / 'gpuq' / 'stop').write_text('')
        except OSError:
            p.terminate()


def in_scan(job, path):
    """path (inside the scan's folder) as the warm GPU process sees it."""
    return '/scan/' + Path(path).resolve().relative_to(job.root.resolve()).as_posix()


def gpu_call(job, mod, argv, timeout=600):
    """<mod>.main(argv) in the scan's warm GPU process: (exit status, its output), or None when that process is not
    running (or stops before answering: the later steps then go without it)."""
    p = getattr(job, 'gpu', None)
    if p is None or p.poll() is not None:
        return None
    q = job.root / 'gpuq'
    n = job.gpu_n
    job.gpu_n += 1
    (q / f'{n}.tmp').write_text(json.dumps({'mod': mod, 'argv': [str(a) for a in argv]}))
    (q / f'{n}.tmp').replace(q / f'{n}.json')
    t0, rc = time.time(), q / f'{n}.rc'
    while not rc.exists() and p.poll() is None:
        if time.time() - t0 > timeout:
            serve_stop(job)
            p.terminate()
            raise subprocess.TimeoutExpired(f'gpuserve {mod}', timeout)
        time.sleep(0.005)
    if not rc.exists():
        job.gpu = None
        return None
    return int(rc.read_text() or 1), (q / f'{n}.log').read_text()


def _gpu(job, work, args, timeout=600):
    """irshape.py on work/ (prep.npz and start.ply -> shape.ply): in the scan's warm GPU process when it runs, else in
    a container of its own. Returns (exit status, its output)."""
    w = in_scan(job, work)
    r = gpu_call(job, 'irshape', [f'{w}/prep.npz', f'{w}/start.ply', f'{w}/shape.ply', *args], timeout)
    if r is not None:
        return r
    r = subprocess.run(_gpu_run(work, args), capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


FORM = os.environ.get('LIMBSCAN_SHAPE_FORM', '1') == '1'  # walk-around scans: the shape from irform.py


def _form_gpu(job, what, *files, timeout=600):
    """irform.py <what> <files> (all inside the scan's folder): in the scan's warm GPU process when it runs, else in a
    container of its own. Returns (exit status, its output)."""
    argv = [what, *[in_scan(job, f) for f in files]]
    r = gpu_call(job, 'irform', argv, timeout)
    if r is None:
        cmd = _gpu_run(job.root.resolve(), argv, cmd=('irform.py',))
        cmd[cmd.index(f'{job.root.resolve()}:/work')] = f'{job.root.resolve()}:/scan'
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        r = r.returncode, r.stdout + r.stderr
    return r


class FarLook:
    """What hull.limb_hull asks of the GPU: how deep below the outline solid the photos show the skin where stereo found
    nothing (irform.look). The photos are written out for it in the background, and for the shape step after it (form)."""

    def __init__(self, job, log=print):
        self.job, self.log, self.work, self.got = job, log, job.root / 'form', None

    def start(self, model=None):
        """The photos (the ones the outlines are taken from, bad_masks.json) written out, with this model's cameras."""
        from concurrent.futures import ThreadPoolExecutor
        from .irprep import prepare_form
        if self.got is not None:  # (an earlier model's: done with first)
            self.got[1].exception()
        pool = ThreadPoolExecutor(1)
        self.got = str(model or ''), pool.submit(prepare_form, self.job.root, self.work / 'photos', model)
        pool.shutdown(wait=False)

    def photos(self, model=None):
        """The folder with the photos as model has them, and their names."""
        if self.got is None or self.got[0] != str(model or ''):
            self.start(model)
        return self.work / 'photos', self.got[1].result()

    def __call__(self, mesh, depth, origin, step, size):
        """(cells, mm) in front of the skin on hull's grid (irform.emptied), or None when the GPU step failed."""
        import numpy as np
        a, b = self.work / 'look.npz', self.work / 'looked.npz'
        b.unlink(missing_ok=True)
        photos = self.work / 'photos'
        self.got[1].result()
        np.savez(a, V=np.asarray(mesh.vertices, np.float32), F=np.asarray(mesh.faces, np.int32), h=np.asarray(depth, np.float32),
                 origin=origin, step=step, size=np.array(size))
        rc, text = _form_gpu(self.job, 'look', photos, a, b)
        if rc != 0 or not b.exists():
            self.log(f'[look] failed: {" | ".join(text.strip().splitlines()[-3:])}')
            return None
        for line in text.splitlines():
            if line.startswith('[look]'):
                self.log(line.rstrip())
        z = np.load(b)
        return z['cell'], z['mm']


def form(job, hull, look=None, log=print, model=None, max_ratio=1.08, on_gpu=None):
    """The skin from the photos (irform.shape), closed: the outline model `hull` moved to where the photos agree; None when it
    fails. look: the scan's FarLook, whose photos are used; on_gpu: called as the GPU step starts."""
    import numpy as np
    from . import fast
    t0 = time.time()
    look = look or FarLook(job, log)
    model = model or job.root / 'colmap' / 'metric'
    photos, names = look.photos(model)
    a, b = look.work / 'start.npz', look.work / 'shape.npz'
    b.unlink(missing_ok=True)
    np.savez(a, V=np.asarray(hull.vertices, np.float32), F=np.asarray(hull.faces, np.int32))
    if on_gpu is not None:
        try:
            on_gpu()
        except Exception:  # noqa: BLE001 (only a head start)
            pass
    rc, text = _form_gpu(job, 'shape', photos, a, b)
    tail = []
    for line in text.splitlines():
        if line.startswith('[shape]'):
            log(line.rstrip())
        elif line.strip():
            tail = (tail + [line.rstrip()])[-8:]
    if rc != 0 or not b.exists():
        log(f'[shape] GPU step failed: {" | ".join(tail[-3:])}')
        return None
    t1 = time.time()
    z = np.load(b)
    if not np.isfinite(z['V']).all():
        log('[shape] GPU step failed: no surface')
        return None
    m = closed_surface(z['V'].astype(np.float64), z['N'].astype(np.float64))
    ratio = fast.volume(m) / max(fast.volume(hull), 1e-9)
    if not (0.75 < ratio < max_ratio) or not m.is_watertight:  # (as refine's)
        log(f'[shape] result rejected (volume {ratio * 100:.0f} % of the outline model, watertight {m.is_watertight})')
        return None
    shutil.rmtree(look.work, ignore_errors=True)
    log(f'[shape] {len(names)} photos, volume {ratio * 100:.1f} % of the outline model, closed in {time.time() - t1:.1f} s, '
        f'{time.time() - t0:.1f} s in all')
    return m


def closed_surface(P, N, depth=8):
    """The closed surface through the shape step's vertices P with their normals N (screened Poisson: no folds, no
    crossings), its largest piece. Cells of 1/200 of the limb's length (2.3 mm on a whole arm) leave it by 0.05 mm in the
    middle and 0.25 at the 99th percentile on the fingers (22 Dec)."""
    import numpy as np
    import open3d as o3d
    from . import fast
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.normals = o3d.utility.Vector3dVector(N)
    pm, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, scale=1.1, linear_fit=True, n_threads=8)
    m = trimesh.Trimesh(np.asarray(pm.vertices), np.asarray(pm.triangles), process=False)
    return max(fast.split(m), key=lambda x: len(x.faces))


NORMALS = os.environ.get('LIMBSCAN_NORMALS', '1') == '1'  # MoGe normals on the palm and back of the hand
NORM_THICK = float(os.environ.get('LIMBSCAN_NORM_THICK', '24'))
NORM_RAMP = float(os.environ.get('LIMBSCAN_NORM_RAMP', '8'))  # mm of thickness over which normals fade in
NORM_SOFT = float(os.environ.get('LIMBSCAN_NORM_SOFT', '3'))  # mm: the weights smoothed over the surface
W_NORM = float(os.environ.get('LIMBSCAN_W_NORM', '50'))
MOGE_IMAGE = os.environ.get('LIMBSCAN_MOGE_IMAGE', 'limbmoge3')


def normals_start(job, wait=False):
    """Start the MoGe normals in the background as soon as the photos are ready: they run on the GPU while the
    cameras, stereo and outlines are worked out (keeps the whole scan within ~3 min). normals() collects them.
    wait: started with the scan, before its photos are final (a walk-around scan's are rewritten at the end of the
    size step): the model is loaded meanwhile and MoGe waits (mogerun.py --wait) until normals_start is called again,
    then starts on the photos at once - done beside the cut-outs and stereo instead of beside the camera fix on the
    GPU (the same normals)."""
    if not (NORMALS and available()) or (FORM and getattr(job, 'walk', False)):  # (irform.py uses none)
        return
    go = job.root / 'moge_go'
    p = getattr(job, 'moge', None)
    if not wait and p is not None and getattr(job, 'moge_wait', False):
        job.moge_wait = False
        if p.poll() is None:
            go.write_text('')
            return
        job.moge = None  # (it stopped while waiting: started again, below)
    out = job.root / 'moge'
    shutil.rmtree(out, ignore_errors=True)
    go.unlink(missing_ok=True)
    (job.root / 'gpu_free').unlink(missing_ok=True)  # (written by matching.match_pairs: the frames' GPU work done)
    cache = Path.home() / '.cache' / 'lgcache'
    cmd = ['podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all', '--security-opt', 'label=disable',
           '-v', f'{cache}:/root/.cache', '-v', f'{CODE}:/code:ro', '-v', f'{(job.root / "images").resolve()}:/img:ro',
           '-v', f'{job.root.resolve()}:/scan', '-w', '/code', MOGE_IMAGE, 'python', 'mogerun.py',
           *(['--wait', '/scan/moge_go', '--gpu-after', '/scan/gpu_free'] if wait else []), '/img', '/scan/moge']
    job.moge = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    job.moge_wait = wait


def normals(job, log=print):
    """Surface normals of every photo (MoGe-3, mogerun.py) into <scan>/moge: the palm's relief, the knuckles and the
    finger sides the outlines cannot carve and skin stereo is too noisy for (1 Nov, a real hand: the palm came out
    flat with a false ridge; with the normals it has its thumb mound and hollow)."""
    out = job.root / 'moge'
    if getattr(job, 'moge', None) is None or getattr(job, 'moge_wait', False):
        normals_start(job)  # (started, or told to go on)
    p = getattr(job, 'moge', None)
    if p is None:
        return False
    t0 = time.time()
    text, _ = p.communicate(timeout=600)
    job.moge = None
    line = [x for x in text.splitlines() if x.startswith('[moge]')]
    if p.returncode != 0 or not line:
        log(f'[moge] failed: {text.strip().splitlines()[-1:]}')
        shutil.rmtree(out, ignore_errors=True)
        return False
    log(f'{line[-1]} (waited {time.time() - t0:.0f}s for them)')
    return True


def _normal_weights(job, hull, prep, model=None, log=print):
    """normal_weights stored in prep.npz as 'w_norm_v' (for tools; refine passes them to prepare)."""
    import numpy as np
    w = normal_weights(job, hull, model, log)
    z = dict(np.load(prep))
    z['w_norm_v'] = w
    np.savez(prep, **z)


def _smoother(mesh, log=print):
    """limbsolve's sparse Cholesky on the mesh (fastsolve.Smoother: normal_weights' and clean's solves, 4.7 times
    faster than scipy's splu), or None: splu then."""
    try:
        from . import fastsolve
        if fastsolve.available():
            return fastsolve.Smoother(mesh.faces, len(mesh.vertices))
    except Exception as e:  # noqa: BLE001
        log(f'[shape] no limbsolve smoother ({str(e)[:100]}): scipy')
    return None


def _mesh_laplacian(F, n):
    """(A, L): the mesh's adjacency (each distinct neighbour 1) and graph Laplacian, scipy sparse."""
    import numpy as np
    import scipy.sparse as sp
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A, sp.diags(np.asarray(A.sum(1)).ravel()) - A


def normal_weights(job, hull, model=None, log=print, sm=None):
    """Where the photos' normals may shape the surface: the palm and the back of the hand only. Beyond the wrist
    (the hand found in the photos), and where the hand is thick (> NORM_THICK mm through, measured along the inward
    normal): not the fingers (MoGe is too coarse across a finger: 1 Nov, printed-hand fingers 96 -> 90 %), not the
    forearm (hair; a real arm got worse with them, 0.51 -> 0.71 mm). Per vertex of the hull, 0..1."""
    import json
    import numpy as np
    V, N = np.asarray(hull.vertices), np.asarray(hull.vertex_normals)
    w = np.ones(len(V), np.float32)
    lmf = job.root / 'hand_landmarks.json'
    arm = None
    if lmf.exists():
        from .handarm import arm_in_model
        try:
            arm = arm_in_model(model or job.root / 'colmap' / 'metric', json.loads(lmf.read_text()), log=lambda *a: None)
        except Exception:  # noqa: BLE001
            arm = None
    if arm is None:
        log('[shape] hand not found in 3D: no photo normals')
        w[:] = 0
    else:
        W = np.asarray(arm['wrist'], float)
        u = np.asarray(arm['b'], float) - W
        u /= np.linalg.norm(u)
        w *= ((V - W) @ u > 15.0)
        import open3d as o3d
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(np.asarray(hull.faces, np.uint32)))
        rays = np.c_[V - N * 0.5, -N].astype(np.float32)
        thick = sc.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy() + 0.5  # inf where nothing is hit
        w *= np.clip((thick - NORM_THICK + NORM_RAMP / 2) / NORM_RAMP, 0, 1)
        if NORM_SOFT > 0:
            # faded in over a few mm, not switched on at a line: a hard edge at the finger bases let the palm move
            # while the finger beside it held still, and the surface folded there (1 Nov, f8d0: a slash at the
            # base of the ring finger)
            c = (NORM_SOFT / float(np.median(hull.edges_unique_length))) ** 2
            if sm is not None:  # (sm: _smoother(hull))
                w = sm.factor(c).solve(w.astype(np.float64))
            else:
                import scipy.sparse as sp
                import scipy.sparse.linalg as spl
                n = len(V)
                L = _mesh_laplacian(np.asarray(hull.faces), n)[1]
                w = spl.splu((sp.eye(n) + c * L).tocsc()).solve(w.astype(np.float64))
            w = w.clip(0, 1).astype(np.float32)
    log(f'[shape] photo normals act on {100 * w.mean():.0f}% of the surface (palm and back of the hand, faded in)')
    return w


def fix_cameras(job, hull, log=print):
    """Every photo's camera lined up with the limb's outlines in all the others (a small turn and shift each, on the
    GPU, ~15 s): a camera placed a little off, or a limb that moved a little between photos (a hand held up without
    support), otherwise carves its error into the outline model - the corrections come before the carving. Writes
    the corrected cameras to colmap/metric_fixed and returns that model, or None."""
    import numpy as np
    import pycolmap
    from .irprep import prepare
    work = job.root / 'camfix'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    t0 = time.time()
    hull.export(work / 'start.ply')
    prepare(job.root, work / 'prep.npz', work / 'start.ply', normals=False)
    t1 = time.time()
    rc, text = _gpu(job, work, CAMFIX_ARGS)
    t2 = time.time()
    pf = work / 'shape.ply.poses.npz'
    if rc != 0 or not pf.exists():
        log(f'[camfix] failed: {text.strip().splitlines()[-1:]}')
        return None
    z = np.load(pf)
    rec = pycolmap.Reconstruction(str(job.root / 'colmap' / 'metric'))
    by = {im.name: im for im in rec.images.values()}
    turned, wild = [], 0
    for name, w, dt in zip(z['names'], z['dw'], z['dt']):
        im = by.get(str(name))
        if im is None:
            continue
        th = float(np.linalg.norm(w))
        if np.degrees(th) > CAMFIX_MAX_DEG:  # it followed a bad cut-out, not the limb (18 Dec: 4.5 degrees, holes
            wild += 1                         # through the palm; good photos need less than 1)
            continue
        k = w / th if th > 1e-12 else np.zeros(3)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        dR = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        T = im.cam_from_world()
        R, t = dR @ T.rotation.matrix(), np.asarray(T.translation) + dt
        rec.frames[im.frame_id].rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(R), t)
        turned.append(np.degrees(th))
    if not turned:
        return None
    out = job.root / 'colmap' / 'metric_fixed'
    out.mkdir(exist_ok=True)
    rec.write(str(out))
    log(f'[camfix] {len(turned)} cameras corrected: turned median {np.median(turned):.2f} max {np.max(turned):.2f} deg, '
        f'moved median {np.median(np.linalg.norm(z["dt"], axis=1)):.1f} max {np.linalg.norm(z["dt"], axis=1).max():.1f} '
        f'mm, {time.time() - t0:.1f} s (photos {t1 - t0:.1f} s, GPU {t2 - t1:.1f} s)'
        + (f'; {wild} left alone (turned > {CAMFIX_MAX_DEG:g} deg)' if wild else ''))
    return out


def refine(job, hull, log=print, model=None, max_ratio=1.03, on_gpu=None, normals_=True):
    """The refined closed surface, or None (keep the hull) when the GPU step fails or its result looks wrong (more than
    max_ratio times the hull's volume: higher where stereo, which lies inside the skin, cleared the palm). on_gpu: called
    as the GPU step starts (CPU work to do meanwhile). normals_: with the photo normals (not when it stands in for form)."""
    from .irprep import prepare
    work = job.root / 'shape'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    t0 = time.time()
    hull.export(work / 'start.ply')
    args = list(ARGS)
    if NORMALS and normals_:
        normals(job, log=log)
        if (job.root / 'moge').exists():
            args.append(f'w_norm={W_NORM}')
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as ex:  # (the weights worked out while the photos are prepared; one file written)
        fs = ex.submit(_smoother, hull, log)  # (one worker: this first, the weights after it)
        fw = ex.submit(lambda: normal_weights(job, hull, model, log, fs.result())) \
            if NORMALS and any('w_norm' in a for a in args) else None
        n = prepare(job.root, work / 'prep.npz', work / 'start.ply', model=model,
                    extra=lambda: {'w_norm_v': fw.result()} if fw is not None else {})
    sm, mu = fs.result(), float(os.environ.get('LIMBSCAN_SHAPE_MU', '10'))
    if on_gpu is not None:
        try:
            on_gpu()
        except Exception:  # noqa: BLE001 (only a head start)
            pass
    with ThreadPoolExecutor(1) as ex:  # (clean's factor worked out while the GPU step runs)
        fc = ex.submit(sm.factor, mu) if sm is not None else None
        rc, text = _gpu(job, work, args)
    if fc is not None and fc.exception() is not None:
        log(f'[shape] limbsolve smoother failed ({fc.exception()}): scipy')
        sm = None
    tail = []
    for line in text.splitlines():
        line = line.rstrip()
        if line.startswith('[shape]'):
            log(line)
        elif line:
            tail = (tail + [line])[-8:]
    if rc != 0 or not (work / 'shape.ply').exists():
        log(f'[shape] GPU step failed: {" | ".join(tail[-3:])}: keeping the outline hull')
        return None
    m = clean(trimesh.load(work / 'start.ply', process=False), trimesh.load(work / 'shape.ply', process=False),
              mu=mu, depth=int(os.environ.get('LIMBSCAN_SHAPE_DEPTH', '8')), sm=sm)
    from . import fast
    vm, vh = fast.volume(m), fast.volume(hull)  # (trimesh's volumes to the bit, without its nine other integrals)
    ratio = vm / vh if vh > 0 else 0
    # the hull bounds the limb: the refined surface is the same size or smaller (hollows carved; a hull from few
    # directions is fat, and the photos' outlines and shading take that off: 31 Oct, a result at 83 % of its hull was
    # 89 % within 2 mm of the STL while the hull kept instead was 64 %). Below 75 % the step has collapsed.
    if not (0.75 < ratio < max_ratio) or not m.is_watertight:
        log(f'[shape] result rejected (volume {ratio * 100:.0f} % of the hull, watertight {m.is_watertight}): '
            'keeping the outline hull')
        return None
    log(f'[shape] {n} photos, volume {ratio * 100:.1f} % of the hull, {time.time() - t0:.0f}s in all')
    (work / 'prep.npz').unlink(missing_ok=True)
    return m
