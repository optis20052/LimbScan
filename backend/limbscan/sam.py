"""Limb masks from SAM 2 on the GPU (limbscan/samseg.py in the `limbgpu` image), replacing the colour-based
cut-out: on a beige printed hand in front of a cream sofa, or skin against skin-coloured backgrounds, the colour
cut-out bites into fingers and palm and fills the gaps between fingers; SAM follows the object's real outline.

Prompts per photo: the hand's 21 landmarks (handarm.detect) and points along the first centimetres of the forearm
(positive), inside the projected arm outline (box).
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .shape import CODE, available as _gpu
from .segment import _image_point, arm_seg

SAM_IMAGE = os.environ.get('LIMBSCAN_SAM_IMAGE', 'limbsam')
CLEAN = os.environ.get('LIMBSCAN_SAM_CLEAN', '1') == '1'  # tracked cut-outs: only the limb (see _only_limb)
CREASE = os.environ.get('LIMBSCAN_CREASE', '0') == '1'  # creases between touching fingers cut in (creases.py). OFF: better scores on 16 scans, but on some it cut nubs and mangled the palm (31 Oct 22:58 scan)
GAP_PX = int(os.environ.get('LIMBSCAN_SAM_GAP_PX', '1'))  # >1: slivers narrower than this cut out where the colour cut-out says background (off: on a real arm a strip the colour cut-out missed split the forearm, volume -60 %)  # own image: SAM 2 needs a newer PyTorch
CKPT = Path(os.environ.get('LIMBSCAN_SAM_CKPT', Path.home() / 'ls2' / 'models' / 'sam2.1_hiera_large.pt'))


def available():
    # off by default: on the printed hand SAM's outlines were no better than the colour cut-out and the hull came
    # out thicker (wrist 49 vs 42 mm deep); kept for testing with LIMBSCAN_SAM=1
    return os.environ.get('LIMBSCAN_SAM', '0') == '1' and _gpu() and CKPT.exists()


def prompts(metas, arm, dets, names, w_of):
    a, b = np.asarray(arm['a'], float), np.asarray(arm['b'], float)
    u = (a - b) / (np.linalg.norm(a - b) + 1e-12)  # fingertips -> elbow
    wrist = np.asarray(arm['wrist'], float) if 'wrist' in arm else b + u * 0.19
    out = {}
    for n in names:
        m = metas.get(n)
        if not m or 'pose' not in m or 'K' not in m:
            continue
        w, h = w_of(m)
        pos = []
        lm = dets.get(n)
        if lm:
            pos += [p for p in lm if 0.005 < p[0] < 0.995 and 0.005 < p[1] < 0.995]
        else:  # no hand found in this photo: points along the hand's axis
            pos += [q for q in (_image_point(m, b + u * d, w, h) for d in (0.06, 0.09, 0.12)) if q]
        # the forearm just above the wrist (not further: under a printed model the axis runs into its stand)
        pos += [q for q in (_image_point(m, wrist + u * d, w, h) for d in (0.02, 0.05)) if q]
        pos = [p for p in pos if 0.005 < p[0] < 0.995 and 0.005 < p[1] < 0.995]
        if not pos:
            continue
        seg = arm_seg(m, arm, w, h)
        box = None
        if seg and seg.get('roi'):
            r = np.clip(np.asarray(seg['roi'], float), 0, 1)
            box = [float(r[:, 0].min()), float(r[:, 1].min()), float(r[:, 0].max()), float(r[:, 1].max())]
        out[n] = {'pos': pos, 'box': box}
    return out


def masks(job, image_dir, arm, metas, dets, out_mvs, log=print):
    """Write SAM masks over the colour masks used for the shape (out_mvs/<stem>.png). True when done. The feature
    masks for the camera poses stay the colour ones: their looser edge keeps more features (SAM's tight outline
    placed only 29 of 56 photos on the printed hand)."""
    t0 = time.time()
    names = sorted(p.name for p in Path(image_dir).glob('*.jpg'))
    pr = prompts(metas, arm, dets, names, lambda m: (m.get('stored_w', m.get('w', 1080)), m.get('stored_h', m.get('h', 1920))))
    if len(pr) < 0.8 * len(names):
        log(f'[sam] prompts for only {len(pr)}/{len(names)} photos: keeping the colour cut-out')
        return False
    work = job.root / 'sam'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    (work / 'prompts.json').write_text(json.dumps(pr))
    cache = Path.home() / '.cache' / 'lgcache'
    cmd = ['podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all', '--security-opt', 'label=disable',
           '-v', f'{cache}:/root/.cache', '-v', f'{CODE}:/code:ro', '-v', f'{Path(image_dir).resolve()}:/img:ro',
           '-v', f'{work}:/work', '-v', f'{CKPT.parent}:/models:ro', '-w', '/code', SAM_IMAGE,
           'python', 'samseg.py', '/work/prompts.json', '/img', '/work/masks', f'/models/{CKPT.name}']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith('[sam]')]
    if r.returncode != 0 or not lines:
        log(f'[sam] failed ({" | ".join((r.stdout + r.stderr).strip().splitlines()[-3:])}): keeping the colour cut-out')
        return False
    log(lines[-1])
    n = 0
    for p in (work / 'masks').glob('*.png'):
        name = next((x for x in names if Path(x).stem == p.stem), None)
        if name is None:
            continue
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        old = cv2.imread(str(Path(out_mvs) / p.name), cv2.IMREAD_GRAYSCALE)
        if old is not None and old.shape != m.shape:
            m = cv2.resize(m, old.shape[::-1], interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(Path(out_mvs) / p.name), m)
        n += 1
    log(f'[sam] {n} photos cut out by SAM 2 in {time.time() - t0:.0f}s')
    return n > 0


def _bridge_wrist(mm, P):
    """A watch or band across the wrist is not skin: the cut-out comes as a hand and a forearm in two pieces, and keeping
    only one piece left half the photos with the hand and the rest with the forearm (6 Nov, 26 of 52 photos, rejected as
    a moved hand). The gap is closed, at the wrist only (a closing over the whole hand would fill the finger gaps)."""
    if cv2.connectedComponents(mm, connectivity=8)[0] <= 2:
        return mm
    palm = float(np.linalg.norm(P[0] - P[9]))
    if palm < 10:
        return mm
    r = int(0.3 * palm)
    closed = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    disc = np.zeros_like(mm)
    cv2.circle(disc, tuple(int(v) for v in P[0]), int(0.9 * palm), 1, -1)
    return mm | (closed & disc)


def _widen_convex(near, r):
    """cv2.dilate(near, ellipse kernel of radius r) for a picture that holds one filled convex shape (every row one run
    of pixels), without the kernel sweep: a 300 px kernel on a phone photo took 0.1-0.3 s a photo, half of the time
    spent tidying the tracked cut-outs (12 Nov). Row by row: the kernel's row dy (a centred run, half-widths wl and wr)
    carries the shape's run in row y + dy to row y, widened by them; the runs landing in a row overlap, so the row is
    one run from the leftmost start to the rightmost end. The same picture as cv2.dilate, pixel for pixel."""
    h, w = near.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    has = near.any(1)
    ys = np.flatnonzero(has)
    out = np.zeros_like(near)
    if not len(ys):
        return out
    a = near[ys].argmax(1)
    b = w - 1 - near[ys, ::-1].argmax(1)
    lo = np.full(h, w, np.int64)
    hi = np.full(h, -1, np.int64)
    for i in range(2 * r + 1):
        nz = np.flatnonzero(k[i])
        if not len(nz):
            continue
        wl, wr = r - nz[0], nz[-1] - r
        y = ys - (i - r)  # the row this kernel row carries the runs to
        ok = (y >= 0) & (y < h)
        np.minimum.at(lo, y[ok], a[ok] - wr)
        np.maximum.at(hi, y[ok], b[ok] + wl)
    for y in np.flatnonzero(hi >= lo):
        x0, x1 = max(int(lo[y]), 0), min(int(hi[y]) + 1, w)
        if x1 > x0:
            out[y, x0:x1] = 1
    return out


EDGE_STEP = 10.0  # colour step (Lab: L 0-100, a, b) over the edge of a region read as clothes or a face, less: it is the arm


def _parted(region, rest, bgr):
    """Is region (bool, part of a cut-out) something else than the rest of the cut-out: does the colour change where they
    meet? The body-part segmenter often reads a hairy or dark forearm as clothes: of 155 such regions in 1479 photos of
    74 scans (22 Dec) only 14 were clothes or a face, the others took up to half of the forearm out of the cut-out. A
    region of the arm goes on over its edge (colour step at most 8.7), clothes and a face do not (10 to 30; the ones
    below that were not joined to the arm at all, and go with the pieces that do not hold the hand)."""
    ys, xs = np.nonzero(region)
    h, w = region.shape
    y0, y1, x0, x1 = max(0, ys.min() - 32), min(h, ys.max() + 33), max(0, xs.min() - 32), min(w, xs.max() + 33)
    a, b = region[y0:y1:2, x0:x1:2], rest[y0:y1:2, x0:x1:2]  # (half size)
    lab = cv2.cvtColor(cv2.resize(bgr[y0:y1, x0:x1], a.shape[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    lab = cv2.GaussianBlur(lab, (0, 0), 1.5).astype(np.float32) * [100 / 255, 1, 1]
    inner = cv2.erode((a | b).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # (away from the cut-out's own outline)
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    a, b = a & inner & (db > 2.5) & (db < 12), b & inner & (da > 2.5) & (da < 12)
    if a.sum() < 12 or b.sum() < 12:
        return True  # (they hardly touch)
    return float(np.linalg.norm(lab[a].mean(0) - lab[b].mean(0))) >= EDGE_STEP


def _only_limb(m, bgr, lm, classes=None):
    """The tracked cut-out of a person's limb, without what it ran onto (1 Nov, a real hand held in front of the body:
    the face, the shirt and the other hand were cut out with it in 10 of 54 photos and left lumps in the palm). Only
    the piece(s) holding the hand found in this photo are kept; face skin and clothes (the body-part segmenter) are
    removed where the colour changes at their edge (_parted), except around the hand itself, where a hand in front of
    the face stays. bgr: the photo, or a function that reads it (only needed when something is to be removed). classes:
    the photo's segment._classes(bgr, (3, 4)), made before (prefetch_classes), else made here from bgr."""
    photo = bgr if callable(bgr) else (lambda: bgr)
    mm = (m > 127).astype(np.uint8)
    h, w = mm.shape
    P = None
    if lm and len(lm) >= 21:
        P = np.array([[x * w, y * h] for x, y in [q[:2] for q in lm[:21]]], np.float32)
        mm = _bridge_wrist(mm, P)
        P = P[(P[:, 0] >= 0) & (P[:, 0] < w) & (P[:, 1] >= 0) & (P[:, 1] < h)]
        # the hand found in the photo must be the tracked one (the landmarker sometimes picks the other hand, resting
        # in the lap, when the scanned hand is edge-on in front of the face)
        if len(P) < 5 or mm[P[:, 1].astype(int), P[:, 0].astype(int)].mean() < 0.5:
            P = None
        else:
            # ... and on the main piece of the cut-out (the limb being scanned is the one nearest the phone)
            k0, lab0 = cv2.connectedComponents(mm, connectivity=8)
            if k0 > 2:
                big = 1 + int(np.argmax(np.bincount(lab0.ravel())[1:]))
                if (lab0[P[:, 1].astype(int), P[:, 0].astype(int)] == big).mean() < 0.5:
                    P = None
    if classes is not None or photo() is not None:
        from .segment import _classes
        other = (classes if classes is not None else _classes(photo(), (3, 4))) > 0.5  # face skin, clothes
        if P is not None and len(P) >= 5:
            near = np.zeros((h, w), np.uint8)
            r = int(0.35 * max(np.ptp(P[:, 0]), np.ptp(P[:, 1])))
            cv2.fillConvexPoly(near, cv2.convexHull(P.astype(np.int32)), 1)
            near = _widen_convex(near, r)
            other &= near == 0
        other = cv2.morphologyEx((other & (mm > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        # only large regions (a face, a shirt): small specks are the hair on a forearm read as something else
        k2, lab2, st2, _ = cv2.connectedComponentsWithStats(other, 8)
        large = [i for i in range(1, k2) if st2[i, cv2.CC_STAT_AREA] > 0.004 * h * w]
        if large:
            img, rest = photo(), (mm > 0) & (other == 0)
            for i in large:
                region = lab2 == i
                if img is None or _parted(region, rest, img):
                    mm[region] = 0
    k, lab = cv2.connectedComponents(mm, connectivity=8)
    if k > 2:
        if P is not None and len(P):
            pi = P.astype(int)
            keep = set(lab[pi[:, 1], pi[:, 0]].tolist()) - {0}
        else:
            keep = set()
        if not keep:
            keep = {1 + int(np.argmax(np.bincount(lab.ravel())[1:]))}
        mm = np.isin(lab, list(keep)).astype(np.uint8)
    return (mm * 255).astype(np.uint8)


def _once(read):
    """read() worked out at the first call and kept."""
    got = []

    def get():
        if not got:
            got.append(read())
        return got[0]
    return get


def video_available():
    # on: 31 Oct, 5 printed-hand scans within 2 mm of the STL 93/85/92/86/93 % (colour cut-outs) -> 97/91/94/95/90 %;
    # backlit photos and a real arm in front of the body are where the colour cut-out fails and tracking does not
    return os.environ.get('LIMBSCAN_SAM_VIDEO', '1') == '1' and _gpu() and CKPT.exists()


FACE_ON = 0.55  # palm width over palm length, as the photo shows them: 0.6-0.95 from the front or the back, 0.1-0.4 from the side


def video_prompts(dets, names, every=6, size=(1080, 1920)):
    """Points on the limb in a photo every few (capture order), from the hand landmarks found in that photo: the palm's
    centre, the middle of each finger, the wrist, and the forearm continuing the hand's line past the wrist. Only
    what the photo shows: nothing from the AR placement (it drifts). size: the photos' width and height.
    A photo that shows the hand from the side is passed over for the nearest one (up to 3 away) that shows it face-on: from the side a
    bent wrist takes the forearm off the hand's line, its two points landed on the table behind, and the tracker, which
    keeps the cut-out of the photos it was given points on, had lost half of the forearm in 4 of 14 of them (three real
    arms held up in the air, 21 Dec)."""
    def face(lm):
        P = np.array([p[:2] for p in lm[:21]], float) * size
        return np.linalg.norm(P[5] - P[17]) / max(np.linalg.norm(P[0] - P[9]), 1e-6)

    def points(lm):
        P = np.array([p[:2] for p in lm[:21]], float)
        pos = [P[[0, 5, 9, 13, 17]].mean(0), P[9], P[0]]
        pos += [(P[a] + P[b]) / 2 for a, b in ((5, 6), (9, 10), (13, 14), (17, 18), (2, 3))]  # finger middles
        down = P[0] - P[9]  # wrist away from the middle knuckle: along the forearm
        pos += [P[0] + k * down for k in (0.5, 1.0)]
        return [p.tolist() for p in pos if 0.01 < p[0] < 0.99 and 0.01 < p[1] < 0.99]
    good = {}  # photo index: how face-on
    for i, n in enumerate(names):
        lm = dets.get(n)
        if lm and len(lm) >= 21 and len(points(lm)) >= 4:
            good[i] = face(lm)
    out, i = {}, 0
    while i < len(names):
        near = [k for k in good if abs(k - i) <= 3 and names[k] not in out] if every > 3 else [k for k in good if k == i]
        on = [k for k in near if good[k] >= FACE_ON] if every > 3 else near
        if on:
            k = min(on, key=lambda k: (abs(k - i), k < i))
            out[names[k]] = {'pos': points(dets[names[k]])}
        i += every
    if len(out) < 3:  # (hardly a photo from the front or the back: from any side, as they come)
        out, last = {}, -every
        for i in sorted(good):
            if i - last >= every:
                out[names[i]] = {'pos': points(dets[names[i]])}
                last = i
    return {n: out[n] for n in names if n in out}


def _video_cmd(work, image_dir, wait=False):
    """The tracker's container (samvideo.py) on the photos in image_dir, its prompts and masks in work."""
    cache = Path.home() / '.cache' / 'lgcache'
    return (['podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all', '--security-opt', 'label=disable',
             '-v', f'{cache}:/root/.cache', '-v', f'{CODE}:/code:ro', '-v', f'{Path(image_dir).resolve()}:/img:ro',
             '-v', f'{Path(work).resolve()}:/work', '-v', f'{CKPT.parent}:/models:ro', '-w', '/code', SAM_IMAGE,
             'python', 'samvideo.py'] + (['--wait'] if wait else [])
            + ['/work/prompts.json', '/img', '/work/masks', f'/models/{CKPT.name}'])


def video_prestart(root, image_dir):
    """The tracker's container started ahead of its prompts (limbscan/early.py, before the landmarks): the container,
    torch and SAM 2 with its weights on the GPU, ~3 s, set up while MediaPipe finds the hand; video_track then hands
    it the prompts. The same tracking of the same inputs: the same masks. A Popen, or None.
    Off unless LIMBSCAN_SAM_PRESTART=1: without it the tracking is ready by the time the colour cut-outs are done
    (the cut-out step took 0.8-1.0 s either way, 12 runs, 22 Dec), and setting SAM up on the GPU beside the frames'
    SIFT slowed that by 0.2-0.4 s and a 23-photo scan's cameras by 0.5 s. Worth it once those come ~1 s sooner."""
    if not video_available() or os.environ.get('LIMBSCAN_SAM_PRESTART', '0') != '1':
        return None
    work = Path(root) / 'samvideo'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    with open(work / 'container.out', 'w') as out, open(work / 'container.err', 'w') as err:
        p = subprocess.Popen(_video_cmd(work, image_dir, wait=True), stdout=out, stderr=err)
    p.work = work
    return p


def _hand_over(work, obj):
    tmp = Path(work) / 'prompts.tmp'
    tmp.write_text(json.dumps(obj))
    tmp.replace(Path(work) / 'prompts.json')  # (whole: the container reads it the moment it appears)


def video_stop(pre):
    """A prestarted tracker that is not needed after all (too few prompts, an error before them): told to stop."""
    if pre is None or pre.poll() is not None:
        return
    _hand_over(pre.work, {'cancel': True})
    try:
        pre.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pre.terminate()
        try:
            pre.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pre.kill()
            pre.wait()


def video_track(root, image_dir, dets, pre=None):
    """The GPU half of video_masks: the limb tracked through the photos (samvideo.py) into <root>/samvideo/masks, from
    the hand landmarks alone (no cameras needed: limbscan/early.py runs it while the cameras are worked out). pre:
    video_prestart's container, waiting for the prompts. (ok, the line to log)."""
    t0 = time.time()
    names = sorted(p.name for p in Path(image_dir).glob('*.jpg'))
    # a quick scan's few photos are ~40 degrees apart: too far to track between, so every photo is prompted
    first = cv2.imread(str(Path(image_dir) / names[0])) if names else None
    pr = video_prompts(dets, names, every=1 if len(names) <= 16 else 6,
                       size=first.shape[1::-1] if first is not None else (1080, 1920))
    if len(pr) < 3:
        video_stop(pre)
        return False, f'[samvideo] the hand was found in too few photos ({len(pr)} prompts): keeping the colour cut-out'
    work = Path(root) / 'samvideo'
    if pre is not None and pre.poll() is not None:
        pre = None  # (it stopped: a container of its own, as without it)
    if pre is None:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
    hands = {n: [p[:2] for p in dets[n][:21]] for n in names if dets.get(n) and len(dets[n]) >= 21}
    if os.environ.get('LIMBSCAN_SAM_CROP', '1') != '1':
        hands = {}  # (no second, high-resolution pass on the hand)
    prompts = {'frames': names, 'prompts': pr, 'hands': hands}
    if pre is None:
        (work / 'prompts.json').write_text(json.dumps(prompts))
        r = subprocess.run(_video_cmd(work, image_dir), capture_output=True, text=True, timeout=600)
        out, err, rc, how = r.stdout, r.stderr, r.returncode, 'with the start'
    else:
        _hand_over(work, prompts)
        try:
            pre.wait(timeout=600)
        except subprocess.TimeoutExpired:
            pre.kill()
            pre.wait()
        out, err = ((work / f).read_text(errors='replace') if (work / f).exists() else ''
                    for f in ('container.out', 'container.err'))
        rc, how = pre.returncode, 'from the prompts, set up beforehand'
    lines = [ln for ln in out.splitlines() if ln.startswith('[samvideo]')]
    if rc != 0 or not lines:
        return False, (f'[samvideo] failed ({" | ".join((out + err).strip().splitlines()[-3:])}): keeping '
                       'the colour cut-out')
    return True, lines[-1] + f' ({time.time() - t0:.0f}s {how})'


def prefetch_classes(image_dir, ex):
    """_only_limb's body-part classes (face skin, clothes) of every photo in image_dir, queued on the thread pool ex:
    {name: Future of segment._classes(photo, (3, 4)) or None}, or None (no clean-up). Queued right behind the colour
    cut-outs on their threads, they run on the threads the cut-outs no longer need while the last ones (the slow
    interactive cut-outs, ~0.6 s each) finish, instead of after them in SAM's clean-up (~70 ms a photo, most of it).
    Begun beside the cut-outs on threads of their own they only slowed the cut-outs as much (22 Dec). The same arrays
    as _only_limb's own call: checked on every photo of two scans across threads, segmenters and orders."""
    if not CLEAN:
        return None
    from .segment import _classes

    def one(n):
        bgr = cv2.imread(str(Path(image_dir) / n))
        return None if bgr is None else _classes(bgr, (3, 4))
    return {n: ex.submit(one, n) for n in sorted(p.name for p in Path(image_dir).glob('*.jpg'))}


def video_masks(job, image_dir, dets, out_mvs, log=print, tracked=None, ex=None, classes=None):
    """Cut-outs of every photo by tracking the limb through the scan (samvideo.py), written over out_mvs/<stem>.png.
    tracked: video_track's result when it ran already (limbscan/early.py). ex: a thread pool to clean them up on
    (segment.build_masks' threads, which keep their body-part segmenters), else one of its own. classes:
    prefetch_classes' (the photos' body-part classes, begun before). True when done."""
    t0 = time.time()
    names = sorted(p.name for p in Path(image_dir).glob('*.jpg'))
    ok, line = tracked if tracked is not None else video_track(job.root, image_dir, dets)
    log(line)
    if not ok:
        return False
    work = job.root / 'samvideo'
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GAP_PX, GAP_PX))

    def finish(p):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        old = cv2.imread(str(Path(out_mvs) / p.name), cv2.IMREAD_GRAYSCALE)
        if old is not None and old.shape != m.shape:
            m = cv2.resize(m, old.shape[::-1], interpolation=cv2.INTER_NEAREST)
        if CLEAN:
            name = next((x for x in names if Path(x).stem == p.stem), None)
            cl = None
            if name and classes and classes.get(name) is not None:
                try:
                    cl = classes[name].result()
                except Exception:  # noqa: BLE001 (made here instead)
                    cl = None
            m = _only_limb(m, _once(lambda: cv2.imread(str(Path(image_dir) / name)) if name else None),
                           dets.get(name) if name else None, classes=cl)
        if old is not None and GAP_PX > 1:
            # SAM 2's outline comes from a 256 x 256 grid (~7 px per cell on a phone photo): the narrow gaps
            # between fingers fill in, and the model grows webbing between the fingers (31 Oct printed hand).
            # The colour cut-out (run on a crop of the hand) resolves them. Thin slivers inside SAM's outline that
            # the colour cut-out calls background are cut out again; large areas are not (that is the colour
            # cut-out failing in backlight, exactly where SAM is trusted).
            d = ((m > 127) & (old < 128)).astype(np.uint8)
            thin = d & (1 - cv2.morphologyEx(d, cv2.MORPH_OPEN, k))
            m = np.where(thin > 0, 0, m).astype(np.uint8)
        cv2.imwrite(str(Path(out_mvs) / p.name), m)

    # each photo on its own, several at once (12 Nov: one after the other this took 26 s of a 50-photo scan; the
    # body-part segmenter in _only_limb keeps one instance per thread)
    from concurrent.futures import ThreadPoolExecutor
    todo = sorted((work / 'masks').glob('*.png'))
    if ex is not None:
        list(ex.map(finish, todo))
    else:
        with ThreadPoolExecutor(max_workers=int(os.environ.get('LIMBSCAN_MASK_THREADS', '6'))) as own:
            list(own.map(finish, todo))
    n = len(todo)
    log(f'[samvideo] {n} photos cut out by tracking the limb in {time.time() - t0:.0f}s')
    if CREASE and n:
        # where neighbouring fingers touch in a photo, the dark crease between them cut in as a thin gap
        from .creases import back_views, cut
        k = px = 0
        mf = job.root / 'ar_meta.json'
        # only photos of the back of the hand: on the palm side the palm's creases and the finger pads' shadows are
        # dark too and were cut in as notches (31 Oct, the palm looked 'fake'); a gap opened from the back runs
        # through the whole hand anyway
        backs = back_views(json.loads(mf.read_text()), dets) if mf.exists() else None
        for nm in [x for x in names if backs and x in backs]:
            mp = Path(out_mvs) / (Path(nm).stem + '.png')
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            lm = dets.get(nm)
            if m is None or not lm:
                continue
            img = cv2.imread(str(Path(image_dir) / nm))
            m2, c = cut(img, m, lm)
            if c:
                cv2.imwrite(str(mp), m2)
                k += 1
                px += c
        log(f'[creases] finger creases cut into {k} of {len(backs or [])} photos of the back of the hand ({px} px)')
    if n > 0:
        (Path(out_mvs).parent / 'masks_tracked').write_text(str(n))  # hull.py: no drop check on tracked cut-outs
    return n > 0
