"""A warm GPU process for one scan (podman image limbgpu, started by shape.serve_start when the scan starts): CUDA,
PyTorch and nvdiffrast are set up while the CPU works out the cameras, and the scan's GPU steps (the camera fix and
the shape: irshape.py) then run here as their inputs arrive, each as `python irshape.py ...` would run it, without
the ~1.6 s start of a container of its own.

Requests: <q>/<n>.json {"mod": "irshape" or "gpumatch", "argv": [its arguments]}, n = 0, 1, ...; answers: <n>.log
(its output), then <n>.rc (exit status). Stops at <q>/stop, or after IDLE seconds without a request.

Usage (in the image): python gpuserve.py <queue dir> [--match-first]
"""
import importlib
import json
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

IDLE = 600.0
WARM_AFTER = 30.0


def r_mod(req):
    try:
        return json.loads(req.read_text()).get('mod', 'irshape')
    except (OSError, ValueError):
        return 'irshape'


def _write(path, text):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def _warm_shape(walk=False):
    """The shape steps' set-up: nvdiffrast, the fused terms, cuDSS and every kernel of the ones the scan will use."""
    import torch
    import nvdiffrast.torch as dr
    import irshape  # (torch, nvdiffrast, largesteps)
    # CUDA, nvdiffrast's kernels and the rasteriser's first call now, not in the first step
    ctx = irshape.context()  # (OpenGL's when asked: made now, kept for the steps)
    pos = torch.tensor([[[-1, -1, 0, 1], [1, -1, 0, 1], [0, 1, 0, 1]]], dtype=torch.float32, device='cuda')
    dr.rasterize(ctx, pos, torch.tensor([[0, 1, 2]], dtype=torch.int32, device='cuda'), (8, 8))
    torch.cuda.synchronize()
    del ctx, pos
    try:
        import irfused  # the shape step's fused terms: the same
        irfused.warm()
    except Exception:  # noqa: BLE001 (irshape falls back to PyTorch's terms)
        traceback.print_exc()
    try:
        irshape.warm()  # (cuDSS's library loaded: the shape step's solves)
    except Exception:  # noqa: BLE001 (irshape falls back to cholespy)
        traceback.print_exc()
    try:
        irshape.warm_run()  # (every kernel of the camera fix and the shape step loaded, on a small sphere)
    except Exception:  # noqa: BLE001 (only a warm-up)
        traceback.print_exc()
    if walk:
        try:
            import irform  # (a walk-around scan's: the look into its hollows and its shape step)
            irform.warm()
        except Exception:  # noqa: BLE001 (only a warm-up)
            traceback.print_exc()


def main(q, match_first=False):
    q = Path(q)
    import torch
    import gpumatch
    # match_first (a walk-around scan, whose first requests are the matching ~3-4 s in): only the matcher now. The
    # shape steps' warm-up (~3.5 s, much of it on the GPU) ran beside the frames' GPU SIFT and drew it out (2.2 ->
    # 3.1 s for 263 frames, 22 Dec); it is done once the matching is (the scan writes gpu_free: it may come in parts,
    # matching.Parts), or WARM_AFTER s in without a request (the next, the camera fix, comes ~15 s after the matching)
    torch.zeros(1, device='cuda')
    gpumatch.warm()  # (its kernel compiled, or read from the cache)
    if not match_first:
        _warm_shape()
    _write(q / 'ready', f'{time.time():.3f}')
    seed = torch.initial_seed()  # (each step starts from the random numbers a process of its own would)
    n, last, t0, shape_warm = 0, time.time(), time.time(), not match_first
    while True:
        req = q / f'{n}.json'
        if not req.exists():
            if not shape_warm and ((q.parent / 'gpu_free').exists() or time.time() - t0 > WARM_AFTER):
                shape_warm = True
                try:
                    _warm_shape(match_first)
                except Exception:  # noqa: BLE001 (the steps set themselves up)
                    traceback.print_exc()
                continue
            if (q / 'stop').exists() or time.time() - last > IDLE:
                return
            time.sleep(0.01)
            continue
        if not shape_warm and r_mod(req) != 'gpumatch':
            shape_warm = True  # (a shape step asked first: its set-up first, as before)
            try:
                _warm_shape(match_first)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        r = json.loads(req.read_text())
        rc = 0
        with open(q / f'{n}.log', 'w', buffering=1) as f, redirect_stdout(f), redirect_stderr(f):
            try:
                torch.manual_seed(seed)
                importlib.import_module(r.get('mod', 'irshape')).main(r['argv'])
            except BaseException:  # noqa: BLE001 (reported to the scan, which carries on without the step)
                traceback.print_exc()
                rc = 1
        torch.cuda.empty_cache()
        _write(q / f'{n}.rc', str(rc))
        n, last = n + 1, time.time()


if __name__ == '__main__':
    import os
    import signal
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # (stopped by a failed scan: a container's first process
    # ignores SIGTERM without a handler of its own, and MoGe waited on for 15 min with 3 GB of the GPU, 22 Dec)
    main(sys.argv[1], '--match-first' in sys.argv[2:])
