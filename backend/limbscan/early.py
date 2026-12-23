"""The steps of a walk-around scan that need only its photos, run in the background from the start while the cameras
and the size are worked out (~25 s of CPU): the hand's landmarks in every photo (MediaPipe), then the limb tracked
through the photos (SAM 2 video, GPU, ~10 s). They used to wait for the cameras. pipeline.run starts this and collects
it (early_landmarks, early_tracking).

    python -m limbscan.early <scan> <photos>

It works on a copy of the photos as they came (<scan>/early_img): the size step rewrites the photos at its end, slid
back to where they would be without the stabiliser (lensshift.steady, up to ~50 px). What it found is moved the same
way when collected (colmap/steady.json), so it lines up with the photos from then on.

Writes <scan>/hand_landmarks_early.json, <scan>/samvideo/masks and <scan>/samvideo/early.json ({ok, line}). A
separate process, not a thread: the cameras' work holds the interpreter for long stretches.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path


def start(job, image_dir):
    """Starts it (job.early, a Popen, its own process group); pipeline.run stops it if the scan fails first."""
    import subprocess
    (job.root / 'hand_landmarks_early.json').unlink(missing_ok=True)
    shutil.rmtree(job.root / 'samvideo', ignore_errors=True)
    snap = job.root / 'early_img'
    shutil.rmtree(snap, ignore_errors=True)
    snap.mkdir()
    for p in Path(image_dir).glob('*.jpg'):
        shutil.copyfile(p, snap / p.name)  # (a copy: steady rewrites the files in place)
    env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parent.parent)}
    with open(job.root / 'early.err', 'w') as err:
        # niced: the cameras and the size on the CPU come first (the GPU work inside barely needs the CPU)
        job.early = subprocess.Popen(['nice', '-n', '10', sys.executable, '-m', 'limbscan.early', str(job.root),
                                      str(snap)], env=env, stdout=subprocess.DEVNULL, stderr=err,
                                     start_new_session=True)


def _wait_for(job, path, log):
    p = getattr(job, 'early', None)
    while not path.exists():
        if p is None or p.poll() is not None:
            if path.exists():
                break
            err = job.root / 'early.err'
            tail = [x for x in (err.read_text().strip().splitlines() if err.exists() else []) if x.strip()][-2:]
            log(f'[early] the background step stopped ({" | ".join(tail)}): done here instead')
            return None
        time.sleep(0.05)
    return json.loads(path.read_text())


def _maps(job):
    f = job.root / 'colmap' / 'steady.json'
    return json.loads(f.read_text()) if f.exists() else None


def early_landmarks(job, metas, log=print):
    """The hand landmarks found in the background, moved onto the steadied photos (0..1 of the stored photo, as
    handarm.detect gives them), or None (then they are found here as before)."""
    if getattr(job, 'early', None) is None:
        return None
    dets, maps = _wait_for(job, job.root / 'hand_landmarks_early.json', log), _maps(job)
    if dets is None or maps is None:
        return None
    import numpy as np
    from . import lensshift as L
    out = {}
    for n, lm in dets.items():
        m = metas.get(n, {})
        W, H = m.get('stored_w', m.get('w', 1080)), m.get('stored_h', m.get('h', 1920))
        if n in maps['photos']:  # (a photo not in there was not moved)
            lm = (L.straighten_points(np.array(lm, float)[:, :2] * [W, H], maps['photos'][n], maps['bend']) / [W, H]).tolist()
        out[n] = [[x, y] for x, y in lm]
    return out


def raw_masks(job, log=print):
    """{photo: the tracked limb in it, bool, as the photo came} once the tracking is done (waited for), only the piece
    holding the hand; None when it did not run. For the size step, which tells the arm from the body with them; the
    tracking itself is collected later (early_tracking)."""
    r = _wait_for(job, job.root / 'samvideo' / 'early.json', log)
    if r is None or not r['ok']:
        return None
    import cv2
    import numpy as np
    f = job.root / 'hand_landmarks_early.json'
    dets = json.loads(f.read_text()) if f.exists() else {}

    def one(p):
        m = (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        n, lab = cv2.connectedComponents(m)
        lm = dets.get(p.stem + '.jpg')
        if n > 2 and lm:
            h, w = m.shape
            q = np.array([[x * w, y * h] for x, y in (v[:2] for v in lm)]).astype(int)
            q = q[(q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)]
            c = np.bincount(lab[q[:, 1], q[:, 0]], minlength=n)
            c[0] = 0
            if c.max() > 0:
                return lab == c.argmax()
        return m > 0
    from concurrent.futures import ThreadPoolExecutor
    ps = sorted((job.root / 'samvideo' / 'masks').glob('*.png'))
    with ThreadPoolExecutor(8) as ex:
        return {p.stem + '.jpg': m for p, m in zip(ps, ex.map(one, ps))}


def early_tracking(job, log=print):
    """(ok, line) of the limb tracked in the background (sam.video_track), its masks moved onto the steadied photos;
    None when it did not run."""
    p = getattr(job, 'early', None)
    if p is None:
        return None
    t0 = time.time()
    r = _wait_for(job, job.root / 'samvideo' / 'early.json', log)
    p.wait()
    job.early = None
    maps = _maps(job)
    if r is None or maps is None:
        return None
    if r['ok']:
        import cv2
        import numpy as np
        from . import lensshift as L
        photos, bend, grids = maps['photos'], maps['bend'], {}

        def move(f):  # (as steady moved the photo)
            m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            size = m.shape[1], m.shape[0]
            if size not in grids:
                grids[size] = L.straight_grid(size, bend)
            m = L.straighten(m, photos[f.stem + '.jpg'], grids[size], bend['middle'], cv2.INTER_LINEAR)
            cv2.imwrite(str(f), np.where(m > 127, 255, 0).astype(np.uint8))
        from concurrent.futures import ThreadPoolExecutor
        todo = [f for f in (job.root / 'samvideo' / 'masks').glob('*.png') if f.stem + '.jpg' in photos]
        for f in todo[:1]:
            move(f)  # (makes the grid)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(move, todo[1:]))
    w = time.time() - t0
    return r['ok'], r['line'] + (f'; waited {w:.0f}s for it' if w >= 1 else '')


def _write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)  # (whole or not at all: the pipeline reads it as soon as it appears)


def main(root, image_dir):
    from .handarm import detect
    from . import sam
    # the tracker's container, torch and model set up while the landmarks are found (sam.video_prestart)
    pre = sam.video_prestart(root, image_dir)
    try:
        dets = detect(image_dir, None)
        _write(root / 'hand_landmarks_early.json', dets)
        if sam.video_available():
            ok, line = sam.video_track(root, image_dir, dets, pre=pre)
        else:
            ok, line = False, '[samvideo] not set up on this server: keeping the colour cut-out'
    finally:
        sam.video_stop(pre)  # (nothing once it has run)
    (root / 'samvideo').mkdir(exist_ok=True)
    _write(root / 'samvideo' / 'early.json', {'ok': ok, 'line': line})


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
