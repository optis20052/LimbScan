"""Surface normals of every photo with MoGe-2 (Microsoft, MIT licence), in the `limbmoge` image (GPU).
Usage: python mogerun.py [--wait <file> [--gpu-after <file>]] <image_dir> <out_dir> [names...]   -> out_dir/<stem>.png:
normal (camera frame) as uint8 RGB = (n + 1) * 127.5, 0 where MoGe has no valid point. --wait: the model loaded (and one
photo run through it, so CUDA's kernels are loaded too; its result dropped), then the photos taken once <file> exists.
--gpu-after: the model built on the CPU meanwhile, onto the GPU only once that file exists (or GPU_WAIT s on): its
upload and first photo drew out the frames' GPU SIFT beside them (2.7 -> 3.1-3.4 s, 22 Dec)."""
import os

# One CPU thread for torch: the work is on the GPU, but building the model fills its ~300 M weights with random
# numbers (then replaced by the file's) on one thread while torch's other threads spin - 12 s of CPU in 1.6 s on 20
# cores (21 Dec), taken from the camera step running beside it. The same normals, bit for bit; the load 0.4 s longer.
os.environ['OMP_NUM_THREADS'] = '1'
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# The weights are loaded from a fixed commit, which hf_hub_download serves straight from the cache without asking the
# hub. On 11 Dec 2026 the author took model.pt out of Ruicheng/moge-3-vitl's main branch, and every scan after that
# lost its normals ("Entry Not Found").
PINNED = {'Ruicheng/moge-3-vitl': '184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be'}

# MoGe-3's infer runs in float32 unless told otherwise (use_fp16=False by default: its own autocast(enabled=False)
# overrode the one around it here), 0.32 s a photo; in half precision 0.13 s. The normals move by 0.01 degree on
# average (99 % within 0.08, 22 Dec, 29 photos), 45 times less than the 1/255 steps they are stored in; the masks not at
# all. LIMBSCAN_MOGE_FP16=0: float32.
FP16 = os.environ.get('LIMBSCAN_MOGE_FP16', '1') == '1'
GPU_WAIT = 20.0


_LUT = None


def _gpu_image(img):
    """An RGB uint8 photo (H, W, 3) as MoGe takes it, (3, H, W) floats in 0-1 on the GPU: converted there, through
    a table of numpy's x / 255.0 (the same numbers as torch.tensor(img / 255.0, float32); PyTorch's own division by a
    number multiplies by its inverse on the GPU, which rounds 1 % of the normals' bytes differently), uploading a
    quarter of the bytes."""
    global _LUT
    if _LUT is None:
        _LUT = torch.tensor(np.arange(256) / 255.0, dtype=torch.float32, device='cuda')
    return _LUT[torch.from_numpy(img).cuda().long()].permute(2, 0, 1)


def _stored(r):
    """The normals as stored, uint8 (H, W, 3) = (n + 1) * 127.5, 0 where MoGe has no valid point: made on the GPU (the
    same bytes as numpy's np.clip((n + 1) * 127.5, 0, 255).astype(np.uint8)), a quarter of the bytes downloaded."""
    q = ((r['normal'].float() + 1) * 127.5).clamp(0, 255).to(torch.uint8)
    q[~r['mask'].bool()] = 0
    return q.cpu().numpy()


def main(image_dir, out_dir, names, wait=None, gpu_after=None):
    import os
    t0 = time.time()
    ver = os.environ.get('MOGE_MODEL', 'Ruicheng/moge-3-vitl')
    if 'moge-3' in ver:
        from moge.model.v3 import MoGeModel
    else:
        from moge.model.v2 import MoGeModel
    rev = os.environ.get('MOGE_REVISION') or PINNED.get(ver)
    import warnings
    from skipinit import no_random_init
    # built without filling its weights with random numbers first (skipinit.py): the checkpoint replaces every one,
    # unless from_pretrained warns that it lacks some - then built again as usual (those keep their usual numbers)
    with warnings.catch_warnings(record=True) as said, no_random_init():
        warnings.simplefilter('always')
        m = MoGeModel.from_pretrained(ver, **({'revision': rev} if rev else {}))
    if any('absent from the checkpoint' in str(w.message) for w in said):
        m = MoGeModel.from_pretrained(ver, **({'revision': rev} if rev else {}))
    else:
        for w in said:
            warnings.showwarning(w.message, w.category, w.filename, w.lineno)
    if wait and gpu_after:
        while not (Path(gpu_after).exists() or Path(wait).exists()) and time.time() - t0 < GPU_WAIT:
            time.sleep(0.02)
    m = m.cuda().eval()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # MoGe-3's normals and mask come from its heads, before the refiner, which only moves the depth (and autotunes its
    # sparse convolutions now and then, a 10 s stall): without it the same normals and mask, bit for bit, in 0.29 s
    # a photo instead of 0.65 (21 Dec, 4 photos of a walk-around scan)
    kw = {'refine_steps': 0} if 'moge-3' in ver else {}
    kw['use_fp16'] = FP16
    ready = None
    if wait:
        try:
            first = sorted(Path(image_dir).glob('*.jpg'))[:1]
            img = cv2.imread(str(first[0])) if first else None
            if img is not None:
                with torch.no_grad():
                    m.infer(_gpu_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), **kw)
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001  (only a warm-up)
            pass
        ready = time.time() - t0
        while not Path(wait).exists():
            if time.time() - t0 > 900:  # (the scan that started it is gone: its own clean-up stops it otherwise)
                print('[moge] never told to start: stopped', flush=True)
                return
            time.sleep(0.02)
        t0 = time.time()
    names = names or sorted(p.name for p in Path(image_dir).glob('*.jpg'))
    from concurrent.futures import ThreadPoolExecutor

    def load(n):
        img = cv2.imread(str(Path(image_dir) / n))
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def save(n, q):
        cv2.imwrite(str(out / (Path(n).stem + '.png')), q[..., ::-1])

    with ThreadPoolExecutor(4) as io:  # photos read and normals written while the GPU works on the next
        loads = [io.submit(load, n) for n in names]
        saves = []
        for n, f in zip(names, loads):
            img = f.result()
            if img is None:
                continue
            with torch.no_grad():
                r = m.infer(_gpu_image(img), **kw)
            saves.append(io.submit(save, n, _stored(r)))
        for f in saves:
            f.result()
    print(f'[moge] normals of {len(names)} photos in {time.time() - t0:.0f}s ({ver}{", fp16" if FP16 else ""})'
          + (f'; model ready {ready:.0f}s after the start' if ready is not None else ''))


if __name__ == '__main__':
    import signal
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # (stopped by a failed scan: a container's first process
    # ignores SIGTERM without a handler of its own, and MoGe waited on for 15 min with 3 GB of the GPU, 22 Dec)
    a = sys.argv[1:]
    w = g = None
    if a[:1] == ['--wait']:
        w, a = a[1], a[2:]
    if a[:1] == ['--gpu-after']:
        g, a = a[1], a[2:]
    main(a[0], a[1], a[2:], wait=w, gpu_after=g)
