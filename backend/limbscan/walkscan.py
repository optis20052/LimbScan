"""Walk-around scans: the phone's AR tracking is not trusted (or not there), so its poses are made here, metric and
upright, before the rest of the pipeline runs on them exactly as on AR poses.

1. the photos placed from the whole photos (the room around the limb gives plenty of features) together with the
   video frames of the stream (frames.joint_model), arbitrary scale;
2. cameras, focal length, optical stabiliser, the limb's own movement and the real size solved together with the motion
   sensors (lensshift.py); the stabiliser and the limb's movement are then taken out of the model and the photos;
3. the size comes from the side-to-side wave the app asks for at the start (the walk itself barely accelerates the
   phone): without it there is no size;
4. each photo's pose written in ARCore's convention (camera-to-world, metres, y up, GL camera axes of the landscape
   sensor image) into ar_meta.json, marked src 'vi'.

No per-phone calibration is used: the focal length, the time offset and the camera's place in the phone come from the
scan itself.

A scan is a walk-around scan when meta.json says mode 'walk', or when it has a frame stream and its photos carry no
AR poses.
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from . import frames as F
from . import lensshift as L
from . import viscale as V

MAX_SD = float(os.environ.get('LIMBSCAN_VI_MAX_SD', '0.02'))  # the scale's own uncertainty above this: no size
MOVES = 5.0  # a limb whose points gain more than this by moving on its own does move (lensshift.moves)
WENT = 20.0  # mm: and so does one that went farther than this (lensshift.went)


def is_walk(job):
    meta = json.loads((job.root / 'meta.json').read_text()) if (job.root / 'meta.json').exists() else {}
    if meta.get('mode') == 'walk':
        return True
    p = job.root / 'ar_meta.json'
    metas = json.loads(p.read_text()) if p.exists() else {}
    return F.load_stream(job.root) is not None and not any('pose' in m for m in metas.values())


def _upright(g):
    """Rotation taking the gravity direction g to -y (ARCore's world: y up)."""
    a = g / np.linalg.norm(g)
    b = np.array([0.0, -1.0, 0.0])
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def ar_pose(R_wc, C):
    """ARCore camera pose (column-major 4x4) of a COLMAP camera (portrait photo: x right, y down, z forward) with
    camera-to-world R_wc and centre C: ARCore's x is the photo's y, its y the photo's x, its z backwards
    (the inverse of arscale.rotation_ratio's mapping)."""
    M = np.eye(4)
    M[:3, 0] = R_wc[:, 1]
    M[:3, 1] = R_wc[:, 0]
    M[:3, 2] = -R_wc[:, 2]
    M[:3, 3] = C
    return M.T.ravel().tolist()


def _limb_spots(job, rec, limb, masks, when, image_dir):
    """The limb followed from photo to photo by its own spots (limbspots.py); None when they do not tell."""
    from . import limbspots as S
    by = {im.name: im for im in rec.images.values() if im.has_pose and im.name in masks and im.name in when}
    names = sorted(by, key=when.get)
    R = {n: by[n].cam_from_world().rotation.matrix().T for n in names}
    cam = next(iter(rec.cameras.values()))
    t0 = time.time()
    t = S.find([(n, image_dir / n) for n in names], masks, R, log=job.log)
    if t is None:
        return None
    names = t['names']
    X = np.array([rec.points3D[i].xyz for i in limb if i in rec.points3D])
    C = np.array([by[n].cam_from_world().inverse().translation for n in names])
    t = S.place(t, np.array([R[n] for n in names]), C, cam, np.median(X, axis=0), _unit(rec, when))
    job.log(f'[spots] {time.time() - t0:.1f} s')
    return t


def _unit(rec, when):
    """The model's units per metre, roughly, for the weak priors before the size is known: people walk around a limb at
    about 0.45 m from it."""
    T = [im.cam_from_world().inverse() for im in rec.images.values() if im.has_pose and im.name in when]
    C, d = np.array([t.translation for t in T]), np.array([t.rotation.matrix()[:, 2] for t in T])
    P = np.eye(3) - d[:, :, None] * d[:, None, :]
    F = np.linalg.solve(P.sum(0), np.einsum('nij,nj->i', P, C))
    return float(np.median(np.linalg.norm(C - F, axis=1))) / 0.45


def _solved(job, gyro, t0, when, readout, zoom, accel, photos, image_dir):
    """The size step (lensshift.solve) on job.joint_rec, twice at the same time: with the limb as one still thing with the
    room, and free to move by itself against it. A living arm always moves, if only by a few millimetres: taken for still
    it came out up to 12 % too big. One that lies still holds the cameras better than the far room does: taken for moving,
    a printed hand came out up to 2 % off instead of 0.6. The limb's own points tell which it was (lensshift.moves).
    Returns (al, shifts)."""
    import pycolmap
    from concurrent.futures import ThreadPoolExecutor
    limb, memo = L.near_limb(job.joint_rec, photos), {}  # (memo: what the second takes from the first)
    free = pycolmap.Reconstruction(job.joint_rec)
    spots = None

    def solve(rec, log, **kw):
        return L.solve(rec, gyro, t0, when, readout, log=log, zoom=zoom, accel=accel, memo=memo, **kw)
    said = {'still': [], 'free': []}
    with ThreadPoolExecutor(1) as ex:
        still = ex.submit(solve, job.joint_rec, said['still'].append)
        # the limb's own points, from the cut-outs tracked meanwhile (limbscan/early.py), not those of the body beside it:
        # that moves too, but not with it
        drop = None
        if getattr(job, 'early', None) is not None:
            from .early import raw_masks
            masks = raw_masks(job, log=job.log)
            parted = L.on_limb(free, limb, masks) if masks else None
            if parted is not None:
                job.log(f'[vi] {len(parted[0])} points on the limb; {len(parted[1])} beside it (body, clothes, furniture)')
                limb, drop = parted
            if masks:
                spots = _limb_spots(job, free, limb, masks, when, image_dir)
        while 'align' not in memo and not still.done():
            time.sleep(0.01)
        moving = solve(free, said['free'].append, limb=limb, drop=drop, spots=spots)
    gain = L.moves(still.result()[0], moving[0], limb) if moving[0].get('sway') else 0.0
    far = L.went(free, moving[0]) if moving[0].get('sway') else 0.0
    alive = gain > MOVES or far > WENT
    for line in said['free' if alive else 'still']:
        job.log(line)
    job.log(f'[vi] the limb\'s own points fit {gain:.1f} times better when it may move by itself (about 3 by chance), it '
            f'went {far:.0f} mm: ' + ('it moved' if alive else 'it lay still'))
    if alive:
        job.joint_rec = free
        if spots is not None:  # (for posefit.py: where the photos do not hold to each other)
            (job.root / 'colmap' / 'held.json').write_text(json.dumps(dict(names=spots['names'], held=spots['held'])))
        return moving
    return still.result()


def vi_poses(job, image_dir):
    """Steps 1-4 above. Returns the motion-sensor stats (also in vi.json); raises when the size cannot be measured."""
    from .pipeline import _ar_metas, run_sfm
    metas = _ar_metas(job)
    # the phone's own poses (sent even when its tracking had failed) must not seed or pair the cameras: kept aside
    for m in metas.values():
        if 'pose' in m:
            m['phone_pose'] = m.pop('pose')
    (job.root / 'ar_meta.json').write_text(json.dumps(metas))
    times = {n: int(m['t_ns']) for n, m in metas.items() if m.get('t_ns')}
    if len(times) < 12:
        raise RuntimeError('This scan has no capture times for its photos: the app is too old for a walk-around scan.')
    motion = job.root / 'motion.csv.gz'
    stream = F.load_stream(job.root)
    if not motion.exists() or stream is None:
        raise RuntimeError('The phone\'s motion log or frame stream did not arrive: scan again.')
    job.status('camera poses from the whole photos', 0.06)
    job.walk = True
    job.lens = None
    rec = run_sfm(job, image_dir, None)
    accel, gyro, _ = V.load_motion(motion)
    t0 = gyro[0, 0]
    # each picture's moment in the sensors' clock: the camera's own capture time (ARCore's wanders by up to 20 ms) plus
    # half its exposure and readout
    rows = F.load_frame_times(job.root)
    own = {int(m['t_ns']): m.get('sensor_ts') for m in metas.values() if m.get('t_ns')}
    mids = V.mid_offsets(rows)
    for m in metas.values():
        if m.get('t_ns') and (m.get('exposure_ns') or m.get('skew_ns')):
            mids.setdefault(int(m['t_ns']), (max(m.get('exposure_ns') or 0, 0) + max(m.get('skew_ns') or 0, 0)) / 2)
    known = [v for v in mids.values() if v > 0]
    typical = float(np.median(known)) if known else 0.0
    skew = [v for v in [r[3] for r in rows] + [m.get('skew_ns') or 0 for m in metas.values()] if v > 0]
    readout = 1e-9 * float(np.median(skew)) if skew else 0.0

    def seconds(t_ns):
        return (L.camera_times(t_ns, rows, own) - t0 + np.array([mids.get(int(x), typical) for x in t_ns])) * 1e-9

    job.status('steadying the pictures', 0.07)
    names = [im.name for im in job.joint_rec.images.values() if im.has_pose]
    when = seconds([times[n] if n in times else int(n[2:-4]) for n in names])
    focus = {int(r[0]): r[4] for r in rows if len(r) > 4}
    zoom = L.zooms({n: metas[n].get('focus') if n in times else focus.get(int(n[2:-4])) for n in names})
    al, shifts = _solved(job, gyro, t0, dict(zip(names, when)), readout, zoom, accel, times, Path(image_dir))
    rec = F.photos_only(job.joint_rec, times)
    sway = al.get('sway')
    if sway:  # from here on the cameras go with the limb: a living arm moves by millimetres to centimetres
        L.with_limb(rec, sway)
    maps = L.steady(image_dir, rec, shifts, {**zoom, **al['zoom']}, al['bend'], log=job.log)
    (job.root / 'colmap' / 'steady.json').write_text(json.dumps(maps))  # (limbscan/early.py)
    job.walk_rec = rec
    pc = next(iter(rec.cameras.values()))
    job.lens = [float(v) for v in pc.params]  # every later model of this scan uses this lens, fixed
    (job.root / 'colmap' / 'lens.json').write_text(json.dumps({'model': pc.model.name, 'params': job.lens,
                                                               'shifts': {n: shifts[n].tolist() for n in times if n in shifts}}))
    for m in metas.values():  # the photos' K (pixels of the uploaded photo) from the solved lens, for the later steps
        if m.get('K') and m.get('stored_w') and m.get('w'):
            k = m['w'] / m['stored_w']
            m['phone_K'] = m['K']
            m['K'] = [job.lens[0] * k, job.lens[1] * k, (job.lens[2] + 0.5) * k - 0.5, (job.lens[3] + 0.5) * k - 0.5]
    (job.root / 'ar_meta.json').write_text(json.dumps(metas))
    seg = V.wave_segment(accel, t0)
    if seg is None:
        raise RuntimeError('The size could not be measured: the side-to-side wave at the start of the scan was missing '
                           'or too gentle. Scan again and move the phone about a hand\'s width left and right for a '
                           'few seconds before walking around.')
    n = int(((when >= seg[0]) & (when <= seg[1])).sum())
    if n < 15:
        raise RuntimeError('The size could not be measured: too few pictures of the wave could be placed (the limb '
                           'must stay on screen while the phone moves side to side).')
    r = al['path']
    s, sd, gravity = 1 / r['lam'], r['lam_sd'] / r['lam'], r['gravity'] * V.GRAVITY
    stats = dict(scale_m_per_unit=s, scale_sd_pct=100 * sd, lens=job.lens, wave_s=list(seg), wave_points=n,
                 frames_placed=len(names) - rec.num_reg_images(), frames_total=len(stream[0]),
                 time_offset_ms=1000 * r['td'], time_offset_turns_ms=1000 * al['td'], mid_exposure_ms=1e-6 * typical,
                 readout_ms=1000 * al['readout'], readout_said_ms=1000 * readout, blend_ms=r['blend_ms'],
                 camera_clock=bool(rows) and any(x[1] > 0 for x in rows), gyro_bias=al['bg'].tolist(),
                 accel_bias=r['bias'].tolist(), lever_device_mm=(1000 * r['lever']).tolist(),
                 gravity_read=r['g_read'], residual_mm=1000 * r['rms'],
                 lens_shift_px=np.std(list(shifts.values()), axis=0).tolist())
    if sway:
        far = np.linalg.norm(sway['move_mm'] - np.median(sway['move_mm'], axis=0), axis=1)
        w = (sway['t'] >= seg[0]) & (sway['t'] <= seg[1])
        wave = np.linalg.norm(sway['move_mm'][w] - np.median(sway['move_mm'][w], axis=0), axis=1).max()
        stats['limb_moved_mm'] = {'median': float(np.median(far)), 'most': float(far.max()), 'wave': float(wave)}
        job.log(f'[vi] the limb moved by itself: {np.median(far):.1f} mm in the middle, {far.max():.0f} mm at most, '
                f'{wave:.0f} mm during the wave ({sway["points"]} points on it); taken out of the cameras')
    (job.root / 'vi.json').write_text(json.dumps(stats, indent=1))
    job.log(f'[vi] scale {1000 * s:.4f} mm/unit +-{100 * sd:.2f} % from {r["n"]} pictures, {n} of them in the '
            f'{seg[1] - seg[0]:.1f} s of wave; time offset {1000 * r["td"]:+.1f} ms, pictures blended over '
            f'{r["blend_ms"]:.1f} ms, camera {np.round(stats["lever_device_mm"], 1).tolist()} mm from the chip, gravity '
            f'read {r["g_read"]:.3f} m/s2, residual {stats["residual_mm"]:.1f} mm')
    if not np.isfinite(sd) or sd > MAX_SD:
        raise RuntimeError(f'The size could not be measured from the phone\'s motion (uncertain by {100 * sd:.1f} %). '
                           'Scan again walking at a steady pace with the limb in view the whole time.')
    # metric, upright poses in ARCore's convention for every placed photo
    U = _upright(gravity)
    n = 0  # (a photo the model did not place gets no pose)
    for im in rec.images.values():
        if im.name not in metas or not im.has_pose:
            continue
        Rwc = U @ im.cam_from_world().rotation.matrix().T
        Cm = U @ im.cam_from_world().inverse().translation * s
        metas[im.name]['pose'] = ar_pose(Rwc, Cm)
        metas[im.name]['src'] = 'vi'
        n += 1
    (job.root / 'ar_meta.json').write_text(json.dumps(metas))
    job.vi = stats
    job.log(f'[vi] {n}/{len(metas)} photos posed from the motion sensors (metric, upright)')
    return stats
