"""Limb cut-outs for a whole scan with SAM 2's video tracker (runs in the `limbsam` image, GPU).

The photos of one walk round the limb are one video: the tracker is told where the limb is on a few photos (points
on the hand and forearm from the hand landmarker, found in the photo itself) and follows that same object through
every photo, with memory of the frames before. One consistent object instead of a separate colour guess per photo,
which grabbed curtains, lost fingers in shine or backlight and ran onto the body behind a real arm.

Usage: python samvideo.py <prompts.json> <image_dir> <out_dir> <checkpoint>
prompts.json: {"frames": [name, ...] (capture order), "prompts": {name: {"pos": [[x, y], ...], "neg": [...]}} (0..1)}
"""
import os

# 4 CPU threads for torch (not one per core): it runs beside the camera step, and torch's idle threads spin; the same
# masks, as fast (21 Dec: 29 photos 8.2 s, 20 core-seconds instead of 29)
os.environ['OMP_NUM_THREADS'] = '4'
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch


CROP = 1024  # side of the hand crops of the second pass (0: off)
RIM = 0.06  # share of a crop's side along its edges where the first pass's cut-out stays: a hand cut by the edge lost a piece of its
# skin there (22 Dec: 8 mm carved into the base of a finger)
# the frames read, the hand's crops made and the masks written on threads, beside the GPU's work: the same files
_POOL = ThreadPoolExecutor(8)


def _load_frames(video_path, image_size, offload_video_to_cpu, img_mean=(0.485, 0.456, 0.406),
                 img_std=(0.229, 0.224, 0.225), async_loading_frames=False, compute_device=torch.device('cuda')):
    """SAM 2's load_video_frames (sam2.utils.misc) for a folder of <int>.jpg, the frames read and resized on threads
    instead of one after another: the same tensor (0.3 s instead of 0.6 a pass, 22 Dec)."""
    import sam2.utils.misc as misc
    if async_loading_frames or not (isinstance(video_path, str) and os.path.isdir(video_path)):
        return misc.load_video_frames(video_path, image_size, offload_video_to_cpu, img_mean, img_std,
                                      async_loading_frames, compute_device)
    names = sorted((p for p in os.listdir(video_path) if os.path.splitext(p)[-1] in ('.jpg', '.jpeg', '.JPG', '.JPEG')),
                   key=lambda p: int(os.path.splitext(p)[0]))
    if not names:
        raise RuntimeError(f'no images found in {video_path}')
    mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
    images = torch.zeros(len(names), 3, image_size, image_size, dtype=torch.float32)
    got = list(_POOL.map(lambda n: misc._load_img_as_tensor(os.path.join(video_path, n), image_size), names))
    for k, (img, h, w) in enumerate(got):  # (stored here: the caller's inference mode is this thread's)
        images[k] = img
    if not offload_video_to_cpu:
        images, mean, std = images.to(compute_device), mean.to(compute_device), std.to(compute_device)
    images -= mean
    images /= std
    return images, h, w


def _keep_features(pred):
    """Every frame's image features kept for the whole track (SAM 2 keeps only the last frame's): the backward pass
    and the prompted frames reuse the forward pass's instead of running the image encoder again, 58 times a scan
    instead of 68. The same masks, bit for bit (22 Dec, with _load_frames: 4.3 s instead of 5.6)."""
    orig = type(pred)._get_image_feature

    def get(inference_state, frame_idx, batch_size):
        kept = inference_state.setdefault('all_features', {})
        hit = kept.get(frame_idx)
        if hit is None:
            image = inference_state['images'][frame_idx].to(inference_state['device']).float().unsqueeze(0)
            kept[frame_idx] = hit = (image, pred.forward_image(image))
        inference_state['cached_features'] = {frame_idx: hit}  # (found there by SAM 2's own)
        return orig(pred, inference_state, frame_idx, batch_size)
    pred._get_image_feature = get
    return pred


def track(pred, fdir, names, prompts, w, h):
    """Masks {frame index: bool array} of the limb through a folder of <int>.jpg frames, from point prompts given in
    0..1 of (w, h) on some frames; both directions, each frame from the nearer prompt."""
    masks = {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        state = pred.init_state(video_path=str(fdir), offload_video_to_cpu=True)
        prompted = []
        for i, n in enumerate(names):
            p = prompts.get(n)
            if not p:
                continue
            pts = [[x * w, y * h] for x, y in p['pos']] + [[x * w, y * h] for x, y in p.get('neg', [])]
            labels = [1] * len(p['pos']) + [0] * len(p.get('neg', []))
            pred.add_new_points_or_box(state, frame_idx=i, obj_id=1, points=np.array(pts, np.float32),
                                       labels=np.array(labels, np.int32))
            prompted.append(i)
        if not prompted:
            return masks, prompted
        passes = {}
        for reverse in (False, True):
            passes[reverse] = {fi: (logits[0, 0] > 0).cpu().numpy()
                               for fi, _, logits in pred.propagate_in_video(state, reverse=reverse)}
    for fi in range(len(names)):
        # frames between two prompts are reached by both passes: keep the one that came from the nearer prompt
        before = [p for p in prompted if p <= fi]
        after = [p for p in prompted if p >= fi]
        use_fwd = bool(before) and (not after or fi - before[-1] <= after[0] - fi)
        m = passes[not use_fwd].get(fi)
        if m is None:
            m = passes[use_fwd].get(fi)
        if m is not None:
            masks[fi] = m
    return masks, prompted


def hand_crops(work, image_dir, names, hands, w, h):
    """sharpen_hand's square crops around the hand in every photo (from its landmarks; photos without take a box between
    their neighbours'), written to work/crops as <int>.jpg: {name: (x0, y0, side, A)}, or None with the hand in
    fewer than 3 photos. They need only the photos and the landmarks: main makes them (~0.6 s) in a thread while the
    first pass runs."""
    boxes = {}
    for n in names:
        lm = hands.get(n)
        if lm and len(lm) >= 21:
            P = np.array([[p[0] * w, p[1] * h] for p in lm[:21]])
            c = (P.min(0) + P.max(0)) / 2
            side = max(320.0, 1.45 * max(P.max(0) - P.min(0)))
            boxes[n] = (c[0], c[1], side)
    have = [i for i, n in enumerate(names) if n in boxes]
    if len(have) < 3:
        return None
    cdir = work / 'crops'
    cdir.mkdir(exist_ok=True)

    def one(i):
        n = names[i]
        cx, cy, side = (np.interp(i, have, [boxes[names[k]][c] for k in have]) for c in range(3))
        x0, y0 = cx - side / 2, cy - side / 2
        img = cv2.imread(str(Path(image_dir) / n))
        A = np.array([[CROP / side, 0, -x0 * CROP / side], [0, CROP / side, -y0 * CROP / side]], np.float32)
        crop = cv2.warpAffine(img, A, (CROP, CROP), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(cdir / f'{i:05d}.jpg'), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return n, (x0, y0, side, A)
    return dict(map(one, range(len(names))))


def sharpen_hand(pred, work, image_dir, names, prompts, hands, masks, w, h, geo=None):
    """Second pass on a square crop around the hand in every photo (hand_crops, or geo: what it returned), scaled to
    the tracker's input size: SAM 2's outline comes from a 256 x 256 grid, ~7 px per cell on the whole photo, which
    fills the 3-8 px gaps between fingers near their base (webbing in the model). On the crop the hand fills the grid
    (~2-3 px per cell). The hand's cut-out replaces the first one inside the crop, but for its rim (RIM); the forearm
    outside keeps the first."""
    if geo is None:
        geo = hand_crops(work, image_dir, names, hands, w, h)
    if geo is None:
        return masks
    cdir = work / 'crops'
    cp = {}
    for n, p in prompts.items():
        x0, y0, side, _ = geo[n]
        q = [[(x * w - x0) / side, (y * h - y0) / side] for x, y in p['pos']]
        q = [v for v in q if 0.01 < v[0] < 0.99 and 0.01 < v[1] < 0.99]
        if len(q) >= 3:
            cp[n] = {'pos': q}
    cm, prompted = track(pred, cdir, names, cp, CROP, CROP)
    if len(prompted) < 2:
        return masks
    out = {}
    for fi, n in enumerate(names):
        m = masks.get(fi)
        c = cm.get(fi)
        if m is None or c is None:
            out[fi] = m
            continue
        x0, y0, side, A = geo[n]
        back = cv2.warpAffine(c.astype(np.uint8), A, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255) > 0
        inside = np.zeros((h, w), bool)
        a, b = (slice(max(0, round(v + RIM * side)), max(0, round(v + (1 - RIM) * side))) for v in (y0, x0))
        inside[a, b] = True
        out[fi] = np.where(inside, back, m.astype(bool))
    return out


def build(ckpt):
    import sam2.sam2_video_predictor as svp
    from sam2.build_sam import build_sam2_video_predictor
    from skipinit import no_random_init
    svp.load_video_frames = _load_frames  # (init_state's)
    # built without filling its weights with random numbers first (skipinit.py): its checkpoint is loaded strictly,
    # replacing every one
    with no_random_init():
        pred = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_l.yaml', ckpt, device='cuda')
    return _keep_features(pred)


def _write_mask(path, m):
    """The limb (the biggest piece and any piece at least a tenth of it: a finger cut off by the frame edge) written
    to path as a PNG; its share of the frame."""
    m = m.astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if k > 2:
        a = st[1:, cv2.CC_STAT_AREA]
        m = np.isin(lab, 1 + np.where(a >= 0.1 * a.max())[0]).astype(np.uint8)
    cv2.imwrite(str(path), m * 255)
    return m.mean()


def main(prompts, image_dir, out_dir, ckpt, pred=None):
    t0 = time.time()
    pr = json.loads(Path(prompts).read_text())
    names = pr['frames']
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # the predictor reads a folder of <int>.jpg in order
    fdir = out.parent / 'frames'
    fdir.mkdir(exist_ok=True)
    for i, n in enumerate(names):
        link = fdir / f'{i:05d}.jpg'
        if not link.exists():
            link.symlink_to(Path(image_dir).resolve() / n)
    h, w = cv2.imread(str(Path(image_dir) / names[0])).shape[:2]
    if pred is None:
        pred = build(ckpt)
    prompts = {n: p for n, p in pr['prompts'].items() if p.get('pos')}
    hands = pr.get('hands') or {}
    # (the hand's crops for the second pass made meanwhile, in a thread of their own)
    crops = ThreadPoolExecutor(1).submit(hand_crops, out.parent, image_dir, names, hands, w, h) \
        if CROP and hands else None
    masks, prompted = track(pred, fdir, names, prompts, w, h)
    if not prompted:
        print('[samvideo] no prompts')
        return
    geo = crops.result() if crops is not None else None
    if geo is not None:
        masks = sharpen_hand(pred, out.parent, image_dir, names, prompts, hands, masks, w, h, geo=geo)
    t1 = time.time()
    todo = [(fi, n) for fi, n in enumerate(names) if masks.get(fi) is not None]
    areas = list(_POOL.map(lambda t: _write_mask(out / (Path(t[1]).stem + '.png'), masks[t[0]]), todo))
    print(f'[samvideo] {len(areas)} of {len(names)} photos tracked from {len(prompted)} prompted, '
          f'{t1 - t0:.0f}s tracking, limb {100 * np.median(areas):.0f}% of the frame (median)')


def wait(prompts, image_dir, out_dir, ckpt, timeout=300):
    """--wait (sam.video_prestart): torch, SAM 2 and its weights set up first, then main on the prompts once they
    appear (written whole by sam.video_track); nothing when they say cancel, or when none come."""
    pred = build(ckpt)
    t0 = time.time()
    p = Path(prompts)
    while not p.exists():
        if time.time() - t0 > timeout:
            return
        time.sleep(0.005)
    if json.loads(p.read_text()).get('cancel'):
        return
    main(prompts, image_dir, out_dir, ckpt, pred=pred)


if __name__ == '__main__':
    import signal
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # (stopped by a failed scan: a container's first process
    # ignores SIGTERM without a handler of its own, and MoGe waited on for 15 min with 3 GB of the GPU, 22 Dec)
    if sys.argv[1] == '--wait':
        wait(*sys.argv[2:6])
    else:
        main(*sys.argv[1:5])
