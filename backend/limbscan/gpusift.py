"""SIFT of a walk-around scan's video frames on the GPU (COLMAP's own GPU SIFT: pycolmap-cuda12 in the podman image
`limbsift`, docker/Dockerfile.limbsift), in a container of its own while the CPU extracts the photos
(frames.joint_model): the 263 frames of a scan in ~2.2 s instead of 4.8, side by side with the photos' 2.5 s.

Started from the scan (start/finish); in the image: python gpusift.py <images> <names.txt> <out.db> <camera params>
<features> <first octave> <max image size> <peak threshold>, writing the frames and their features to out.db (one
OPENCV camera with the given params). Or prestart: the container started with the scan, its GPU and SIFT set up on a
tiny picture, waiting (python gpusift.py --wait <request.json>) until start() hands it the frames: the container's own
start, ~0.9 s, no longer waited for.

With texkeep.so (texkeep.c, built in the image: python -m limbscan.gpusift --build) preloaded into the container:
COLMAP's GPU SIFT destroys texture objects its kernels still read, which lost or garbled a pyramid level of a frame in
1 run of 6 beside the photos' SIFT; texkeep keeps them until the GPU is done (0 in 32 such runs, the same features as
a clean run). Without it the frames are checked and extracted again (_junk).
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

IMAGE = os.environ.get('LIMBSCAN_SIFT_IMAGE', 'limbsift')
ON = os.environ.get('LIMBSCAN_SIFT_GPU', '1') == '1'
CODE = Path(__file__).resolve().parent


def _available():
    return ON and shutil.which('podman') is not None and shutil.which('nvidia-smi') is not None


def _fast_cpus(n=2):
    """The logical CPUs (both hyperthreads) of this machine's n fastest cores, or [] with fewer than 8 cores.

    The GPU SIFT is one CPU thread feeding the GPU many small kernels and waiting on it: beside the photos' SIFT on
    every core it took 16 ms a frame instead of 7.8 (22 Dec), sharing a core with them. On cores of its own, with the
    photos' SIFT kept off them (frames.joint_begin), it keeps nearly its idle pace; the photos lose 4 of 28 CPUs."""
    cores = {}
    allowed = os.sched_getaffinity(0)
    for c in sorted(allowed):
        d = Path(f'/sys/devices/system/cpu/cpu{c}')
        try:
            f = int((d / 'cpufreq' / 'cpuinfo_max_freq').read_text())
            sib = (d / 'topology' / 'thread_siblings_list').read_text().strip()
        except (OSError, ValueError):
            return []
        cores.setdefault(sib, [f, []])[1].append(c)
    if len(cores) < 8:
        return []
    best = sorted(cores.values(), key=lambda v: (-v[0], min(v[1])))[:n]
    return sorted(c for _, cs in best for c in cs)


def _parse_cpus(s):
    if s == 'auto':
        return _fast_cpus()
    if s.strip() in ('', '0'):
        return []
    out = set()
    for part in s.replace(' ', '').split(','):
        a, _, b = part.partition('-')
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


# LIMBSCAN_SIFT_CPUS: auto (_fast_cpus), '' or 0 (not pinned), or a list such as 8-11
CPUS = _parse_cpus(os.environ.get('LIMBSCAN_SIFT_CPUS', 'auto'))


def _run(job, args):
    work = job.root.resolve() / 'colmap'
    work.mkdir(parents=True, exist_ok=True)
    keep = ['-e', 'LD_PRELOAD=/code/texkeep.so'] if (CODE / 'texkeep.so').exists() else []  # (see the top)
    # (pinned inside: rootless podman has no cpuset controller, and does not hand its own CPU mask on)
    pin = ['taskset', '-c', ','.join(map(str, CPUS))] if CPUS else []
    cmd = ['podman', 'run', '--rm', '--device', 'nvidia.com/gpu=all', '--security-opt', 'label=disable',
           '-v', f'{CODE}:/code:ro', '-v', f'{job.root.resolve()}:/scan', '-w', '/code', *keep, IMAGE, *pin, 'python',
           'gpusift.py', *args]
    with open(work / 'gpusift.log', 'w') as f:
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)


def prestart(job):
    """The frames' SIFT container started now, with the scan (see the top); start() hands it the frames."""
    if not _available():
        return
    req = job.root / 'colmap' / 'gpusift_req.json'
    req.unlink(missing_ok=True)
    job.gpusift = _run(job, ['--wait', '/scan/colmap/gpusift_req.json'])


def start(job, image_dir, names, params, n_feat, octave, max_size, peak):
    """The frames' SIFT started in its own GPU container (or handed to the one prestart started); a handle for finish,
    or None (no podman / GPU)."""
    if not _available():
        return None
    root = job.root.resolve()

    def inside(p):
        return '/scan/' + Path(p).resolve().relative_to(root).as_posix()
    work = root / 'colmap'
    lst, out, log = work / 'gpusift_names.txt', work / 'gpusift.db', work / 'gpusift.log'
    out.unlink(missing_ok=True)
    lst.write_text('\n'.join(names))
    args = [inside(image_dir), inside(lst), inside(out), params, str(n_feat), str(octave), str(max_size), str(peak)]
    p, job.gpusift = getattr(job, 'gpusift', None), None
    if p is not None and p.poll() is None:
        req = work / 'gpusift_req.json'
        tmp = req.with_suffix('.tmp')
        tmp.write_text(json.dumps(args))
        tmp.replace(req)  # (whole, at once: the container reads it the moment it appears)
    else:
        p = _run(job, args)
    return p, out, log, time.time(), len(names)


def finish(h, log=print, timeout=120):
    """Waits for the frames' SIFT: the database with them, or None when it failed (the CPU does them then). The
    database is complete once it has its name (main renames it last): the container's own exit is not waited for."""
    p, out, logf, t0, n = h
    rc = None
    while rc is None and not out.exists():
        if time.time() - t0 > timeout:
            p.kill()
            rc = 'timeout'
            break
        rc = p.poll()
        time.sleep(0.005)
    if out.exists():
        rc = 0
    if rc != 0 or not out.exists():
        tail = logf.read_text(errors='replace').strip().splitlines()[-1:] if logf.exists() else []
        log(f'[sift] GPU SIFT of the frames failed ({rc}: {tail}): on the CPU')
        return None
    return out


FRAMES = (4000, 0, 2000, 0.0025)  # the frames' SIFT (frames.joint_begin): features, first octave, max size, peak


def _junk(db, names):
    """Those of names (frames) whose features in db include junk: three or more keypoints on one spot (a frame's real
    ones are two at most there, one place in two directions) or at the image's corner. extract_features, with the
    photos' SIFT busy on every core beside it (as in every scan), gave 1-2 of the 263 frames up to 800 keypoints piled
    on the corner in place of real ones in most runs (22 Dec: 153 of 201 stored walk-around databases; on an idle
    machine 0 of 13 runs) - its threads' hand-over, not the GPU's SIFT: the same frames again came back clean.
    The same fault's other face: a frame's last rows (1 to 1900 of them) left where they were found, at a pixel's
    centre (x.5, y.5) never refined, with wrong descriptors - not caught by the above, it moved one scan's size 0.5 %.
    A real keypoint is never there (22 Dec: 0 in 220,000 stored frames; all 19 frames that had one were a clean frame
    in the scan's other runs), so one is enough. The fault itself was SiftGPU's (texture objects destroyed before its
    orientation kernel read them, see the top: a whole pyramid level unrefined, zeroed or dropped); with texkeep.so
    preloaded this finds nothing, and catches 99.6 % of the broken frames without it (4017 of 4032; the rest a level
    dropped outright)."""
    import sqlite3

    import numpy as np
    want, bad = set(names), []
    c = sqlite3.connect(db)
    try:
        for name, rows, cols, data in c.execute('SELECT i.name, k.rows, k.cols, k.data FROM images i '
                                                'JOIN keypoints k ON k.image_id = i.image_id'):
            if name not in want or not rows:
                continue
            xy = np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2]
            q = np.rint(xy * np.float32(100)).astype(np.int64)  # (spots of 0.01 px)
            k = np.sort((q[:, 0] << 24) + q[:, 1])
            f = xy - np.floor(xy)
            if (((xy[:, 0] < 2) & (xy[:, 1] < 2)).any() or (k[2:] == k[:-2]).any()
                    or ((f[:, 0] == 0.5) & (f[:, 1] == 0.5)).any()):
                bad.append(name)
    finally:
        c.close()
    return sorted(bad)


def _redo(db, img, bad, r, e):
    """The features of the frames bad extracted again (alone, into a database of their own) and put in db in place of
    theirs: the same features as a clean run's, bit for bit."""
    import sqlite3

    import pycolmap
    other = Path(str(db) + '.redo')
    other.unlink(missing_ok=True)
    pycolmap.extract_features(other, img, image_names=bad, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=r,
                              extraction_options=e, device=pycolmap.Device.cuda)
    c = sqlite3.connect(db)
    try:
        c.execute('ATTACH DATABASE ? AS o', (str(other),))
        mine = 'image_id = (SELECT image_id FROM images WHERE name = ?)'
        theirs = 'image_id = (SELECT image_id FROM o.images WHERE name = ?)'
        with c:
            for n in bad:
                c.execute(f'UPDATE keypoints SET (rows, cols, data) = (SELECT rows, cols, data FROM o.keypoints WHERE '
                          f'{theirs}) WHERE {mine}', (n, n))
                c.execute(f'UPDATE descriptors SET (type, rows, cols, data) = (SELECT type, rows, cols, data FROM '
                          f'o.descriptors WHERE {theirs}) WHERE {mine}', (n, n))
        c.execute('DETACH DATABASE o')
    finally:
        c.close()
    other.unlink(missing_ok=True)


def main(argv):
    img, names, out, params = Path(argv[0]), Path(argv[1]).read_text().split(), Path(argv[2]), argv[3]
    n_feat, octave, max_size, peak = int(argv[4]), int(argv[5]), int(argv[6]), float(argv[7])
    import pycolmap
    if not pycolmap.has_cuda:
        raise SystemExit('pycolmap without CUDA')
    t = time.time()
    r = pycolmap.ImageReaderOptions()
    r.camera_model, r.camera_params = 'OPENCV', params
    e = pycolmap.FeatureExtractionOptions()
    e.max_image_size = max_size
    e.use_gpu = True
    e.sift.max_num_features, e.sift.peak_threshold, e.sift.first_octave = n_feat, peak, octave
    tmp = out.with_suffix('.tmp.db')
    tmp.unlink(missing_ok=True)
    pycolmap.extract_features(tmp, img, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=r,
                              extraction_options=e, device=pycolmap.Device.cuda)
    redone, bad = [], _junk(tmp, names)
    for _ in range(3):  # (again under the same load: rarely twice)
        if not bad:
            break
        _redo(tmp, img, bad, r, e)
        redone += bad
        bad = _junk(tmp, bad)
    d = pycolmap.Database.open(tmp)
    got = sum(1 for im in d.read_all_images() if d.exists_keypoints(im.image_id))
    d.close()
    if got != len(names):
        raise SystemExit(f'{got} of {len(names)} frames extracted')
    tmp.replace(out)
    print(f'{len(names)} frames in {time.time() - t:.2f} s' + (f'; junk keypoints in {len(set(redone))}, extracted '
          f'again: {sorted(set(redone))}' + (f', still in {bad}' if bad else '') if redone else ''), flush=True)


def wait(req, timeout=600):
    """prestart's side, in the image: CUDA and the GPU SIFT set up on a tiny picture, then main on the frames once
    the request (main's arguments) appears; nothing when none comes (the scan that started it is gone)."""
    import tempfile

    import numpy as np
    import pycolmap
    if not pycolmap.has_cuda:
        raise SystemExit('pycolmap without CUDA')
    with tempfile.TemporaryDirectory() as d:
        g = (np.arange(64)[:, None] * 7 + np.arange(64)[None] * 13) % 256
        (Path(d) / 'a.pgm').write_bytes(b'P5 64 64 255\n' + g.astype(np.uint8).tobytes())
        e = pycolmap.FeatureExtractionOptions()
        e.use_gpu = True
        pycolmap.extract_features(Path(d) / 'a.db', d, image_names=['a.pgm'], extraction_options=e,
                                  device=pycolmap.Device.cuda)
    t0 = time.time()
    req = Path(req)
    while not req.exists():
        if time.time() - t0 > timeout:
            return
        time.sleep(0.005)
    main(json.loads(req.read_text()))


def build():
    """texkeep.so (see the top) built from texkeep.c with the image's own compiler and C library, beside this file."""
    subprocess.run(['podman', 'run', '--rm', '--security-opt', 'label=disable', '-v', f'{CODE}:/code', IMAGE, 'gcc',
                    '-O2', '-shared', '-fPIC', '-o', '/code/texkeep.so', '/code/texkeep.c', '-ldl', '-lpthread'],
                   check=True)


if __name__ == '__main__':
    import signal
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # (stopped by a failed scan: a container's first process
    # ignores SIGTERM without a handler of its own, and MoGe waited on for 15 min with 3 GB of the GPU, 22 Dec)
    if sys.argv[1:2] == ['--wait']:
        wait(sys.argv[2])
    elif sys.argv[1:2] == ['--build']:
        build()
    else:
        main(sys.argv[1:])
