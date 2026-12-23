"""The walk-around scan's frame stream, solved together with the photos: a dense camera path for the real size
(lensshift.py).

The app records small grey frames (~10 per second) while the photos are taken, each named by its capture time in
the motion sensors' clock (`f_<t_ns>.jpg`, the camera's SENSOR_TIMESTAMP), stored as the sensor sees them (landscape),
with frames.json: {"w", "h", "K": [fx, fy, cx, cy] of the stored frame}.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

_SETTLE = None


def settle_eigen(wait=True):
    """pycolmap's Eigen sizes its matrix blocks by the caches of the core it first multiplies on, once per process.
    The PC's CPU has two kinds of core (16 fast threads with 48K/2M caches, 12 small cores with 32K/4M), so the same
    scan's two-view checks came out differently in their last digits from one run to the next (1017 of 5452 pairs,
    22 Dec), and so did everything after them (51 or 58 place rounds, the size 0.008 % apart). Its first products are
    made here, by a thread on the last core alone (a small core here, the class most earlier scans had): every run
    then the same. Begun by the pipeline as the scan starts (wait=False: pycolmap's import, 0.09 s, beside the photos'
    preparing), waited for before the first pycolmap work; ~5 ms."""
    global _SETTLE
    import threading

    def go():
        try:
            import pycolmap
            try:
                last = int(Path('/sys/devices/system/cpu/online').read_text().strip().split(',')[-1].split('-')[-1])
                os.sched_setaffinity(0, {last})  # (this thread alone)
            except (OSError, ValueError):
                os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
            g = np.random.default_rng(0)  # (two views of 300 points, as a pair of a scan comes)
            X = g.uniform([-1, -1, 4], [1, 1, 6], (300, 3))
            a = 0.2
            Y = X @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]) + [-0.5, 0, 0]
            x1, x2 = (np.ascontiguousarray(P[:, :2] / P[:, 2:] * 500 + [320, 240] + g.normal(0, 0.3, (len(P), 2)))
                      for P in (X, Y))
            cam = pycolmap.Camera(model='SIMPLE_PINHOLE', width=640, height=480, params=[500.0, 320.0, 240.0])
            vo = pycolmap.TwoViewGeometryOptions()
            vo.ransac.random_seed = 0
            vo.compute_relative_pose = True
            pycolmap.estimate_two_view_geometry(cam, x1, cam, x2, np.repeat(np.arange(300, dtype=np.uint32)[:, None], 2, 1), vo)
        except Exception:  # noqa: BLE001 (then as before: whichever core comes first)
            pass
    if _SETTLE is None:
        _SETTLE = threading.Thread(target=go, name='settle-eigen', daemon=True)
        _SETTLE.start()
    if wait:
        _SETTLE.join()


def load_stream(root):
    """(frame paths sorted by time, their times in ns, K of the stored landscape frame, (w, h)) or None."""
    d = Path(root) / 'frames'
    meta = d / 'frames.json'
    if not meta.exists():
        return None
    m = json.loads(meta.read_text())
    paths = sorted(d.glob('f_*.jpg'), key=lambda p: int(p.stem[2:]))
    if not paths:
        return None
    return paths, np.array([int(p.stem[2:]) for p in paths], dtype=np.int64), m['K'], (m['w'], m['h'])


def load_frame_times(root):
    """The rows of frames/frames.csv (t_ns, sensor_ts, exposure_ns, skew_ns, focus_dpt, af_state), or [] for scans
    from before the app recorded them."""
    p = Path(root) / 'frames' / 'frames.csv'
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text().splitlines()[1:]:
        v = ln.split(',')
        if len(v) >= 4:
            try:
                rows.append((int(v[0]), int(v[1]), float(v[2]), float(v[3])) + tuple(float(x) for x in v[4:6]))
            except ValueError:
                continue
    return rows


def photos_only(rec, photos):
    """A copy of rec with only the given pictures placed and the points they see, its lens written as OPENCV."""
    import pycolmap
    rec, photos = pycolmap.Reconstruction(rec), set(photos)
    for im in list(rec.images.values()):
        if im.name not in photos and im.has_pose:
            rec.deregister_frame(im.frame_id)
    for pid in [k for k, v in rec.points3D.items() if v.track.length() < 2]:
        rec.delete_point3D(pid)
    c = next(iter(rec.cameras.values()))
    if c.model.name == 'RADIAL':
        f, cx, cy, k1, k2 = c.params
        c.model, c.params = pycolmap.CameraModelId.OPENCV, [f, f, cx, cy, k1, k2, 0, 0]
    rec.update_point_3d_errors()
    return rec


MAPPER = os.environ.get('LIMBSCAN_WALK_MAPPER', 'global')  # 'incremental': COLMAP's incremental mapper (70 s instead of 9)
FAR_DEG = 90  # pictures whose phone turned more than this between them are not matched: on a printed-hand scan
              # (21 Dec) 3038 such pairs of 8206 gave 30 matches between them


def _turned_far(root, t_ns):
    """(n, n) bool: the phone turned more than FAR_DEG between these pictures (gyro alone, its bias left in: a few
    degrees over a scan). All False without a motion log."""
    from .viscale import Gyro, load_motion
    n = len(t_ns)
    p = Path(root) / 'motion.csv.gz'
    gyro = load_motion(p)[1] if p.exists() else np.zeros((0, 4))
    if len(gyro) < 10:
        return np.zeros((n, n), bool)
    q = Gyro(gyro, np.zeros(3), gyro[0, 0]).at((np.asarray(t_ns, np.float64) - gyro[0, 0]) * 1e-9).as_quat()
    c = np.clip(np.abs(q @ q.T), 0, 1)  # |cos| of half the turn between each two
    return 2 * np.degrees(np.arccos(c)) > FAR_DEG


def _ids_in_order(db, names):
    """The database's images numbered 1, 2, ... in the order of names. COLMAP numbers them as its extraction threads
    finish, in another order on every run (21 Dec: 1 2 4 10 8 ..., 2 1 8 21 5 ..., 1 2 5 4 26 ...), and the global
    mapper's result changed with it (3624, 3622, 3622 points from one scan). Every image is its own frame
    (frame_id = image_id) of the one camera's rig; a database laid out otherwise is left as it is. True when done."""
    import sqlite3
    c = sqlite3.connect(db)
    try:
        cur = dict(c.execute('SELECT name, image_id FROM images'))
        fd = c.execute('SELECT frame_id, data_id, sensor_type FROM frame_data').fetchall()
        n_frames = c.execute('SELECT COUNT(*) FROM frames').fetchone()[0]
        if (sorted(cur) != sorted(names) or len(fd) != len(cur) or n_frames != len(cur)
                or any(f != d or t != 0 for f, d, t in fd) or c.execute('SELECT COUNT(*) FROM matches').fetchone()[0]):
            return False
        off = 1 << 30
        with c:  # (one transaction)
            c.execute('CREATE TEMP TABLE idmap (old INTEGER PRIMARY KEY, new INTEGER NOT NULL)')
            c.executemany('INSERT INTO idmap VALUES (?, ?)', [(cur[n] + off, k) for k, n in enumerate(names, 1)])
            for tab, cols in (('images', ('image_id',)), ('keypoints', ('image_id',)), ('descriptors', ('image_id',)),
                              ('frames', ('frame_id',)), ('frame_data', ('frame_id', 'data_id'))):
                for col in cols:
                    c.execute(f'UPDATE {tab} SET {col} = {col} + {off}')
                    c.execute(f'UPDATE {tab} SET {col} = (SELECT new FROM idmap WHERE old = {tab}.{col})')
            c.execute('DROP TABLE idmap')
        return True
    finally:
        c.close()


def _add_plan(db, other, camera, names):
    """_add_frames's checks: (their ids {name: id in other}, the ids they get in db {name: id}, the rig's id) when the
    images of other can be added to db so, else None."""
    import sqlite3
    c = sqlite3.connect(db)
    try:
        c.execute('ATTACH DATABASE ? AS o', (str(other),))
        fd = c.execute('SELECT frame_id, data_id, sensor_type FROM o.frame_data').fetchall()
        theirs = dict(c.execute('SELECT name, image_id FROM o.images'))
        rig = c.execute('SELECT rig_id FROM rigs WHERE ref_sensor_id = ? AND ref_sensor_type = 0', (camera,)).fetchone()
        clash = c.execute('SELECT COUNT(*) FROM images WHERE name IN (SELECT name FROM o.images)').fetchone()[0]
        if (rig is None or clash or sorted(theirs) != sorted(names) or len(fd) != len(theirs)
                or c.execute('SELECT COUNT(*) FROM o.frames').fetchone()[0] != len(theirs)
                or any(f != d or t != 0 for f, d, t in fd)):
            return None
        base = max(int(c.execute('SELECT COALESCE(MAX(image_id), 0) FROM images').fetchone()[0]),
                   int(c.execute('SELECT COALESCE(MAX(frame_id), 0) FROM frames').fetchone()[0]))
        return theirs, {n: base + k for k, n in enumerate(names, 1)}, rig[0]
    finally:
        c.close()


def _add_frames(db, other, camera, names, plan=None):
    """The images of database other (their features; one camera, each image its own frame) added to db on db's camera,
    numbered after db's in the order of names. True when done; db is unchanged otherwise. plan: _add_plan's, made
    before (nothing written to db since)."""
    import sqlite3
    plan = plan or _add_plan(db, other, camera, names)
    if plan is None:
        return False
    theirs, ids, rig = plan
    c = sqlite3.connect(db)
    try:
        c.execute('ATTACH DATABASE ? AS o', (str(other),))
        with c:  # (one transaction)
            c.execute('CREATE TEMP TABLE idmap (old INTEGER PRIMARY KEY, new INTEGER NOT NULL)')
            c.executemany('INSERT INTO idmap VALUES (?, ?)', [(theirs[n], ids[n]) for n in names])
            new = '(SELECT new FROM idmap WHERE old = {})'
            c.execute(f'INSERT INTO images (image_id, name, camera_id) SELECT {new.format("image_id")}, name, ? '
                      f'FROM o.images', (camera,))
            c.execute(f'INSERT INTO keypoints SELECT {new.format("image_id")}, rows, cols, data FROM o.keypoints')
            c.execute(f'INSERT INTO descriptors SELECT {new.format("image_id")}, type, rows, cols, data '
                      f'FROM o.descriptors')
            c.execute(f'INSERT INTO frames (frame_id, rig_id) SELECT {new.format("frame_id")}, ? FROM o.frames',
                      (rig,))
            c.execute(f'INSERT INTO frame_data SELECT {new.format("frame_id")}, {new.format("data_id")}, ?, 0 '
                      f'FROM o.frame_data', (camera,))
            for tab, col in (('images', 'image_id'), ('frames', 'frame_id')):
                c.execute(f"UPDATE sqlite_sequence SET seq = (SELECT MAX({col}) FROM {tab}) WHERE name = '{tab}'")
            c.execute('DROP TABLE idmap')
        c.execute('DETACH DATABASE o')
        return True
    finally:
        c.close()


# GLOMAP's global positioning by limbsolve (fastsolve.place) instead of Ceres's
PLACE = os.environ.get('LIMBSCAN_PLACE', '1') == '1'


def _glomap_filters(rec, m):
    """What GLOMAP does after its global positioning (GlobalMapper::GlobalPositioning, COLMAP 4.2): the observations
    off by more than twice the angle allowed, then by the angle (cameras with a known focal length), the points seen
    under too small an angle, those far off in normalised image units; and the model scaled into a standard box."""
    import pycolmap
    om, E = pycolmap.ObservationManager(rec), pycolmap.ReprojectionErrorType
    om.filter_points3D_with_large_reprojection_error(2 * m.max_angular_reproj_error_deg, set(rec.point3D_ids()), E.ANGULAR)
    if any(c.has_prior_focal_length for c in rec.cameras.values()):
        om.filter_points3D_with_large_reprojection_error(m.max_angular_reproj_error_deg, set(rec.point3D_ids()), E.ANGULAR)
    om.filter_points3D_with_small_triangulation_angle(m.min_tri_angle_deg, set(rec.point3D_ids()))
    om.filter_points3D_with_large_reprojection_error(10 * m.max_normalized_reproj_error, set(rec.point3D_ids()), E.NORMALIZED)
    rec.normalize()


class _Begun:
    """joint_begin's work under way: the photos' SIFT and the frames', each in a thread (join() waits for both and
    raises what either raised)."""

    def __init__(self):
        self.threads, self.errors = [], []

    def run(self, name, fn):
        import threading

        def go():
            try:
                fn()
            except BaseException as e:  # noqa: BLE001 (raised again by join, in joint_model)
                self.errors.append(e)
        t = threading.Thread(target=go, name=name, daemon=True)
        t.start()
        self.threads.append(t)

    def join(self):
        for t in self.threads:
            t.join()
        if self.errors:
            raise self.errors[0]


def _extract(db, img, names, params, n_feat, octave, camera=None, threads=-1):
    import pycolmap
    r = pycolmap.ImageReaderOptions()
    r.camera_model, r.camera_params = 'OPENCV', params
    if camera is not None:
        r.existing_camera_id = camera
    e = pycolmap.FeatureExtractionOptions()
    e.max_image_size = 2000
    e.num_threads = threads
    e.sift.max_num_features, e.sift.peak_threshold, e.sift.first_octave = n_feat, 0.0025, octave
    pycolmap.extract_features(db, img, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=r, extraction_options=e)


def joint_begin(job, image_dir, n_frames=400):
    """joint_model's features started: the photos and the frames (at the photos' size, so that one lens serves both)
    in joint_img, the photos' SIFT on the CPU and the frames handed to the GPU SIFT container, each in a thread of its
    own; and the pairs to match. The pipeline calls it the moment the photos are prepared (job.joint_pre), beside its
    other containers' starts and the size step's setup: the photos' SIFT (~2.9 s) is what the features wait for, and
    joint_model reached it only ~0.8 s into the scan (22 Dec). The same files and calls in the same order: the same
    features and pairs. Returns the work under way (_Begun)."""
    import shutil
    import time

    import pycolmap
    from . import gpusift
    settle_eigen()
    b = _Begun()
    b.t0 = time.time()
    ws = job.root / 'colmap'
    ws.mkdir(exist_ok=True)
    b.metas = metas = json.loads((job.root / 'ar_meta.json').read_text())
    b.photos = photos = sorted(p.name for p in Path(image_dir).glob('*.jpg') if metas.get(p.name, {}).get('t_ns'))
    b.times = times = {n: int(metas[n]['t_ns']) for n in photos}
    b.img = img = ws / 'joint_img'
    shutil.rmtree(img, ignore_errors=True)
    img.mkdir()
    for n in photos:
        shutil.copy(Path(image_dir) / n, img / n)
    H, W = cv2.imread(str(img / photos[0])).shape[:2]
    m = metas[photos[0]]
    fx, fy, cx, cy = (np.array(m.get('phone_K', m['K'])) * (m.get('stored_w', W) / m.get('w', W))).tolist()
    f = (fx + fy) / 2  # (square pixels)
    b.params = params = f'{f},{f},{cx},{cy},0,0,0,0'
    b.db = db = ws / 'joint.db'
    if db.exists():
        db.unlink()

    def the_photos():
        # behind the frames' work (nice 10): their resizing and the GPU SIFT container's reading, ~4 s of one core
        # together, are what the frames' 2.2 s on the GPU wait for, and the photos' SIFT (~2.2 s on every core) took
        # the cores from them: the frames came 0.6 s after the photos (22 Dec). A thread for each photo: one per
        # core left the 29th alone at the end (2.4 against 2.2 s). (Neither changes a feature.)
        try:
            import threading
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
            if gpusift.CPUS and gpusift._available():  # (off the GPU SIFT's own cores; COLMAP's threads inherit it)
                os.sched_setaffinity(threading.get_native_id(), os.sched_getaffinity(0) - set(gpusift.CPUS))
        except (OSError, AttributeError):
            pass
        _extract(db, img, photos, params, 8000, -1, threads=max(os.cpu_count() or 1, len(photos)))
        _ids_in_order(db, photos)
        d = pycolmap.Database.open(db)
        b.camera = d.read_all_cameras()[0].camera_id
        d.close()
        b.t_photos = time.time()

    def the_frames():
        paths, ft, _, _ = load_stream(job.root)
        sel = np.unique(np.linspace(0, len(paths) - 1, min(n_frames, len(paths))).round().astype(int))

        def up(i):  # (cv2.resize keeps the pixel centres' geometry)
            g = cv2.rotate(cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE), cv2.ROTATE_90_CLOCKWISE)
            cv2.imwrite(str(img / paths[i].name), cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            return paths[i].name, int(ft[i])

        with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
            b.new = new = dict(ex.map(up, sel))
        b.frames = sorted(new)
        # the frames' SIFT on the GPU (a container of its own, gpusift.py) while the CPU does the photos'
        b.gs = gpusift.start(job, img, b.frames, params, *gpusift.FRAMES)
        b.t_handed = time.time()
        times.update(new)
        b.names = names = sorted(times, key=times.get)
        isp = [n in metas for n in names]
        far = _turned_far(job.root, [times[n] for n in names])
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))
                 if j - i <= 8 or ((isp[i] and isp[j]) or ((isp[i] or isp[j]) and (j - i) % 2 == 0) or (i % 4 == 0 and j % 4 == 0))
                 and not far[i, j]]
        (ws / 'joint_pairs.txt').write_text('\n'.join(f'{a} {b}' for a, b in pairs))

    b.run('joint-photos', the_photos)
    b.run('joint-frames', the_frames)
    return b


def joint_model(job, image_dir, n_frames=400):
    """The cameras of a walk-around scan from its photos and the frames of the stream (n_frames at most) together, through one
    lens: photos 15-20 degrees apart share few matches and drift by 5-10 px around the limb (18 Dec), the frames in
    between hold them together. Returns the model with the photos only. Its features begun by joint_begin
    (job.joint_pre, from the pipeline) or here.

    The focal length stays the phone's here: solved on the pictures alone it came out +1 to +10 % on five scans of one
    phone. lensshift.solve measures it next, against the gyro. Only the image centre and the distortion are solved."""
    import shutil
    import time

    import pycolmap
    settle_eigen()
    from . import gpusift, matching
    b, job.joint_pre = getattr(job, 'joint_pre', None), None
    if b is None:
        b = joint_begin(job, image_dir, n_frames)
    t0, lap = b.t0, [b.t0]

    def took(what):  # (how long each part took, for the log)
        lap.append(time.time())
        return f'{what} {lap[-1] - lap[-2]:.1f} s'
    ws = job.root / 'colmap'
    t_in = time.time()
    b.join()
    photos, img, db, new, frames, camera = b.photos, b.img, b.db, b.new, b.frames, b.camera
    vo = pycolmap.TwoViewGeometryOptions()
    vo.ransac.random_seed = 0
    # each pair's relative pose found with its check, on all cores (GLOMAP's turns need them: it otherwise works
    # them out itself first, one pair after another, 0.6 s; the same function on the same inliers)
    vo.compute_relative_pose = MAPPER == 'global'
    early = None
    if matching.PARTS and matching.GPU and b.gs is not None and getattr(job, 'gpu', None) is not None:
        # the photos' pairs matched and checked while the GPU still finds the frames' features, the frames' as soon
        # as theirs are found (matching.Parts); the checks kept off the frames' SIFT's cores meanwhile
        early = matching.Parts(job, db, ws / 'joint_pairs.txt', vo, log=job.log)
        if not early.photos(avoid=gpusift.CPUS):
            job.log('[match] the photos\' pairs could not be matched apart: all pairs together, once the frames are in')
            early = early.cancel()
    other = gpusift.finish(b.gs, log=job.log) if b.gs is not None else None
    t_fr = time.time()
    parts = [took('features') + f' (begun {t_in - t0:.1f} s before they were needed; the photos\' ready after '
             f'{b.t_photos - t0:.1f} s, the frames\' {t_fr - t0:.1f} s, handed to the GPU after '
             f'{getattr(b, "t_handed", t_fr) - t0:.1f} s)']
    plan = _add_plan(db, other, camera, frames) if other is not None else None
    adding = None
    if early is not None and plan is not None:
        adding = _Begun()  # (the frames copied into db beside their matching: they are read from other for it)
        adding.run('joint-add', lambda: _add_frames(db, other, camera, frames, plan))
        if not early.frames(other, plan[1], camera):
            job.log('[match] the frames\' pairs could not be matched apart: all pairs together')
            early = early.cancel()
            adding.join()
    else:
        if early is not None:
            early = early.cancel()
        if plan is None or not _add_frames(db, other, camera, frames, plan):
            _extract(db, img, frames, b.params, 4000, 0, camera)
            _ids_in_order(db, photos + frames)
    if early is not None:
        early.finish(adding.join)
    else:
        matching.match_pairs(db, ws / 'joint_pairs.txt', vo, log=job.log, job=job)
    parts.append(took('matching'))
    out = ws / 'joint_sparse'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    pycolmap.set_random_seed(0)
    if MAPPER == 'global':
        # GLOMAP: the turns of all pictures at once, then their places and the points'. Its own bundle adjustments and
        # retriangulation (23 of its 31 s) are left to the final adjustment below and lensshift.solve, which refine
        # all of it again (metric camera path within 0.05 % of the incremental mapper's on a printed-hand scan)
        o = pycolmap.GlobalPipelineOptions()
        o.random_seed = o.mapper.random_seed = 0
        o.mapper.bundle_adjustment.refine_focal_length = o.mapper.bundle_adjustment.refine_principal_point = False
        o.mapper.skip_bundle_adjustment = o.mapper.skip_retriangulation = True
        # the longest tracks only, as many as lensshift.solve takes: a scan with 51000 placed them in 24 s instead of
        # 10, for the same size (0.01 %) and lens (0.1 px)
        o.mapper.keep_max_num_tracks = 20000
        from . import fastsolve
        own = PLACE and fastsolve.available()
        if own:
            # GLOMAP's global positioning (4-12 s of Ceres from random places) is done by limbsolve from the turns
            # and the tracks (fastsolve.place, ~0.7 s; the same cameras within 0.15 % of the scene, as two of its own
            # runs differ). And the turns are averaged once, not twice: its first pass only splits the pictures into
            # pieces that can be solved apart, and a walk-around is one piece (2-3 s)
            o.multiple_models = False
            o.mapper.skip_global_positioning = True
        maps = pycolmap.global_mapping(db, img, out, options=o)
        if own and maps:
            parts.append(took('turns and tracks'))
            r = max(maps.values(), key=lambda r: r.num_reg_images())
            line = fastsolve.place(r, db)
            _glomap_filters(r, o.mapper)
            parts.append(took('places') + f' ({line})')
    else:
        o = pycolmap.IncrementalPipelineOptions()
        o.random_seed = 0
        o.num_threads = 8
        o.ba_refine_focal_length = o.ba_refine_principal_point = False
        o.mapper.init_min_tri_angle, o.mapper.init_max_forward_motion, o.init_num_trials = 4.0, 0.99, 400
        o.ba_global_frames_ratio = o.ba_global_points_ratio = 1.4
        maps = pycolmap.incremental_mapping(db, img, out, options=o)
    if not maps:
        raise RuntimeError('Camera pose estimation failed: images do not overlap enough.')
    if not (MAPPER == 'global' and own):
        parts.append(took(f'{MAPPER} mapper'))
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    c = next(iter(rec.cameras.values()))
    c.model, c.params = pycolmap.CameraModelId.RADIAL, [c.params[0], *c.params[2:6]]
    b = pycolmap.BundleAdjustmentOptions()
    b.refine_focal_length, b.refine_principal_point, b.refine_extra_params = False, True, True
    if hasattr(b, 'ceres'):
        b.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
        b.ceres.solver_options.max_num_iterations = 60 if MAPPER != 'global' else 10  # (GLOMAP's start: 20 rounds give
        # the same camera path within 0.005 % and the lens within 0.02 % as 60, on a printed-hand scan)
    if MAPPER == 'global':
        # GLOMAP's points as it placed them miss by up to 30 px, and an adjustment then throws a few of them off to
        # infinity (21 Dec: a model read 1e154 px mean error): those are left out before and after a first round. Not
        # at COLMAP's usual 4 px: the points that miss by 4-16 px here are those of the quick wave, which the size
        # solve's rolling shutter explains; without them it took the lens 1.1 % short and the hands came out 0.5 %
        # big on average, up to 1.1 % (six printed-hand scans; the incremental mapper's 4 px did the same)
        pycolmap.ObservationManager(rec).filter_all_points3D(16.0, 0.0)
        pycolmap.bundle_adjustment(rec, b)
        pycolmap.ObservationManager(rec).filter_all_points3D(16.0, 0.0)
    if MAPPER != 'global' or os.environ.get('LIMBSCAN_JOINT_BA2', '0') == '1':
        # no second round after the points are left out (GLOMAP): it moved the cost 0.5728 -> 0.5703 px on a
        # printed-hand scan in ~1 s, and lensshift.solve refines all of it again anyway. Six printed hands without it
        # (22 Dec): sizes +-0.14 % of with it, mean error 0.32 / 0.19 % (stl / outline fit) vs 0.34 / 0.24; girths
        # mean 0.89 mm vs 0.92 (wrist, palm, thumb 0.75 vs 0.84)
        pycolmap.bundle_adjustment(rec, b)
        if MAPPER == 'global':
            pycolmap.ObservationManager(rec).filter_all_points3D(16.0, 0.0)
    parts.append(took('adjustment'))
    job.joint_rec = rec  # photos and frames together, for lensshift.solve
    n_all = rec.num_reg_images()
    rec = photos_only(rec, photos)
    g, _, cx, cy, k1, k2 = next(iter(rec.cameras.values())).params[:6]
    shutil.rmtree(img, ignore_errors=True)
    job.log(f'[walk] photos and video frames solved together: {rec.num_reg_images()}/{len(photos)} photos, '
            f'{n_all - rec.num_reg_images()}/{len(new)} frames, {rec.num_points3D()} points, mean reproj '
            f'{rec.compute_mean_reprojection_error():.3f}px; lens {g:.0f} px (the phone\'s), centre '
            f'{cx:.0f} {cy:.0f}, distortion {k1:.3f} {k2:.3f}; {time.time() - t0:.0f} s: ' + ', '.join(parts))
    return rec
