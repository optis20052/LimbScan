"""LimbScan web server: mobile capture UI + job queue + results/compare API.

Run:  .venv/bin/python -m server.app          (serves https://<lan-ip>:8443)
"""
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get('LIMBSCAN_DATA', ROOT / 'data'))
REFS = Path(os.environ.get('LIMBSCAN_REFS', ROOT.parent / 'test-data' / 'references'))  # reference .obj/.stl/.ply scans
PY = sys.executable
(DATA / 'scans').mkdir(parents=True, exist_ok=True)

app = FastAPI(title='LimbScan')
jobs_q: 'queue.Queue[str]' = queue.Queue()
# photos are prepared (resize, limb masks, limb features) while the phone is still uploading: see limbscan/prefetch.py
prefetch_q: 'queue.Queue[tuple[str, Path]]' = queue.Queue()
prefetch_pending: dict[str, int] = {}
prefetch_lock = threading.Lock()
PREFETCH = os.environ.get('LIMBSCAN_PREFETCH', '1') == '1'


def scan_dir(sid):
    if not sid.replace('-', '').isalnum():
        raise HTTPException(400, 'bad id')
    d = DATA / 'scans' / sid
    if not d.exists():
        raise HTTPException(404, 'no such scan')
    return d


def references():
    out = []
    for p in sorted(REFS.iterdir()) if REFS.exists() else []:
        if p.suffix.lower() in ('.obj', '.stl', '.ply') and p.is_file():
            out.append(p)
    return out


def prefetcher():
    sys.path.insert(0, str(ROOT))
    from limbscan import prefetch
    while True:
        sid, photo = prefetch_q.get()
        try:
            prefetch.process(DATA / 'scans' / sid, photo)
        except Exception as e:  # the pipeline computes anything missing itself
            print('prefetch failed', photo, e)
        finally:
            with prefetch_lock:
                prefetch_pending[sid] = prefetch_pending.get(sid, 1) - 1


def _wait_prefetch(sid, limit=30.0):
    """Let the last photos finish preparing before the pipeline starts (else both would do the same work)."""
    t = time.time()
    while time.time() - t < limit:
        with prefetch_lock:
            if prefetch_pending.get(sid, 0) <= 0:
                return
        time.sleep(0.1)


def worker():
    while True:
        sid = jobs_q.get()
        try:
            _run_job(sid)
        except Exception as e:  # noqa: BLE001
            # one job must never stop the queue: a scan deleted while it was processing killed this thread and every
            # scan after it waited for ever (8 Nov)
            print(f'[worker] {sid}: {e!r}', flush=True)


def _run_job(sid):
    _wait_prefetch(sid)
    d = DATA / 'scans' / sid
    meta = json.loads((d / 'meta.json').read_text())
    meta['started'] = time.time(); (d / 'meta.json').write_text(json.dumps(meta))
    with open(d / 'pipeline.out', 'a') as f:
        subprocess.run([PY, '-m', 'limbscan.pipeline', str(d)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    st = json.loads((d / 'status.json').read_text()) if (d / 'status.json').exists() else {}
    meta = json.loads((d / 'meta.json').read_text())  # read again: the scan may have been renamed meanwhile
    meta['finished'] = time.time(); (d / 'meta.json').write_text(json.dumps(meta))
    if st.get('stage') == 'done':
        _agree(meta.get('group') or sid)
    if st.get('stage') == 'done' and os.environ.get('LIMBSCAN_GS_HOST') and not meta.get('quick'):
        detail_q.put(d)  # palm + fingers from 2DGS on the GPU PC (~15 min): the quick result is already there
    if st.get('stage') == 'done' and os.environ.get('LIMBSCAN_AUTO_COMPARE') == '1':
        # off by default: comparing every scan with every reference keeps all CPU cores busy for minutes; run
        # limbscan.compare by hand for validation scans
        compare_q.put(d)


compare_q: 'queue.Queue[Path]' = queue.Queue()
detail_q: 'queue.Queue[Path]' = queue.Queue()


def detailer():
    """One detail pass at a time (limbscan/detail.py); the scan's status says 'detail': running / done / failed."""
    while True:
        d = detail_q.get()
        def mark(state):
            p = d / 'status.json'
            st = json.loads(p.read_text()) if p.exists() else {}
            st['detail'] = state
            p.write_text(json.dumps(st))
        mark('running')
        with open(d / 'detail.out', 'a') as f:
            r = subprocess.run([PY, '-m', 'limbscan.detail', str(d)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=3600)
        mark('done' if r.returncode == 0 else 'failed')

_THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS')


def comparer():
    while True:
        d = compare_q.get()
        for ref in references():
            try:
                # lowest priority and a few cores: a research side job must not load the PC (or slow the next scan)
                subprocess.run(['nice', '-n', '19', PY, '-m', 'limbscan.compare', str(d / 'result' / 'limb_surface.ply'), str(ref),
                                str(d / 'compare')], cwd=ROOT, stdout=open(d / 'compare.out', 'a'), stderr=subprocess.STDOUT,
                               timeout=900, env={**os.environ, **{k: '2' for k in _THREAD_VARS}})
            except Exception as e:  # noqa
                print('compare failed', e)


def autostarter():
    """Scans the phone finished but never started: the app sends its motion log just before the start request, so a
    scan with the motion log, photos and no status after 2 minutes lost its start on the way (10 Nov, 112c: a network
    blip failed the size photos' upload and the start; the scan sat at 'capturing'). Discarded scans are deleted by
    the app, so they are not started."""
    while True:
        time.sleep(30)
        try:
            for d in (DATA / 'scans').iterdir():
                mo = d / 'motion.csv.gz'
                # (the folder's own time: when the last file came in, /piece)
                if (d / 'status.json').exists() or not mo.exists() or \
                        time.time() - max(mo.stat().st_mtime, d.stat().st_mtime) < 120:
                    continue
                walk = (d / 'frames').is_dir()  # (a walk-around scan has 15 photos or more, the others 20)
                if not (d / 'input').is_dir() or sum(1 for _ in (d / 'input').glob('*.jpg')) < (15 if walk else 20):
                    continue
                if walk:
                    _phone_meta(d)
                (d / 'status.json').write_text(json.dumps({'stage': 'queued', 'progress': 0,
                                                           'position': jobs_q.qsize() + 1}))
                print(f'[autostart] {d.name}: finished on the phone, no start received: queued', flush=True)
                jobs_q.put(d.name)
        except Exception as e:  # noqa: BLE001
            print(f'[autostart] {e!r}', flush=True)


def _resume():
    """Scans that were queued or half processed when the server last stopped (a restart, an update): queued again,
    oldest first (else they would sit there for ever, and a start sent again only answers that they are on their way)."""
    try:
        scans = sorted((DATA / 'scans').iterdir())
    except OSError:
        return
    for d in scans:
        p = d / 'status.json'
        try:
            st = json.loads(p.read_text()) if p.exists() else None
        except (OSError, ValueError):
            continue
        if st and st.get('stage') not in ('done', 'failed'):
            print(f'[resume] {d.name}: was "{st.get("stage")}" when the server stopped: queued again', flush=True)
            p.write_text(json.dumps({'stage': 'queued', 'progress': 0, 'position': jobs_q.qsize() + 1}))
            jobs_q.put(d.name)


_resume()
threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=autostarter, daemon=True).start()
threading.Thread(target=comparer, daemon=True).start()
threading.Thread(target=detailer, daemon=True).start()
if PREFETCH:  # a few in parallel: a photo takes ~0.8 s to prepare, the phone sends one every ~0.5 s
    for _ in range(int(os.environ.get('LIMBSCAN_PREFETCH_THREADS', 4))):
        threading.Thread(target=prefetcher, daemon=True).start()


@app.get('/', response_class=HTMLResponse)
def index():
    return (ROOT / 'server' / 'static' / 'index.html').read_text()


@app.get('/app.apk')
def android_app():
    """Latest LimbScan Android build, for installing straight from the phone's browser."""
    p = DATA / 'limbscan.apk'
    if not p.exists():
        raise HTTPException(404, 'no app build uploaded yet')
    return FileResponse(p, media_type='application/vnd.android.package-archive', filename='LimbScan.apk')


@app.get('/markers.pdf')
def markers_pdf():
    p = DATA / 'limbscan_markers.pdf'
    if not p.exists():
        from limbscan.markers import write_pdf
        write_pdf(str(p))
    return FileResponse(p, media_type='application/pdf', filename='limbscan_markers.pdf')


@app.post('/api/scans')
def create_scan(name: str = Form(''), group: str = Form(''), quick: str = Form(''), mode: str = Form('')):
    """group: the scans of one arm share it (the app's "Scan the same arm again" sends the first scan's); their sizes
    are compared and one agreed size comes out (limbscan/agree.py). A scan on its own is its own group.
    quick: '1' for the app's quick scan (about 8 photos; limbscan/fvrun.py).
    mode: 'walk' for the walk-around scan (size from the motion sensors and the frame stream; limbscan/walkscan.py)."""
    sid = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:4]
    d = DATA / 'scans' / sid
    (d / 'input').mkdir(parents=True)
    if group and not re.fullmatch(r'[A-Za-z0-9_-]{4,64}', group):
        raise HTTPException(400, 'bad group')
    meta = {'id': sid, 'name': name or sid, 'created': time.time(), 'group': group or sid}
    if quick == '1':
        meta['quick'] = True
    if mode == 'walk':
        meta['mode'] = 'walk'
    (d / 'meta.json').write_text(json.dumps(meta))
    return {'id': sid, 'group': group or sid}


def _agree(group):
    """The agreed size of a group of scans worked out again (after one of them finished or was deleted)."""
    try:
        from limbscan.agree import update
        update(DATA / 'scans', group, log=lambda m: print(m, flush=True))
    except Exception as e:  # noqa: BLE001
        print(f'[agree] {group}: {e!r}', flush=True)


_WARN = {}  # scan dir -> (log's mtime, warning)


def _size_warning(d):
    """{'kind': 'tracking', 'shift_mm': n} when the phone's tracking moved its own frame during the scan, else None.

    The app places the arm in the tracking's frame before the walk; the server finds the hand again in the photos, with
    their tracked poses, and logs how far apart the two are. Up to 15 mm in a normal scan. Over 100 mm the tracking
    started again or re-found its place in between, and the size it gives cannot be relied on: of 24 scans (10-12 Nov)
    6 had it and 4 of those were 4-11 % off in size (5aed +7 %, 5bd9 -11 %, 4a24 -6 %, 98ad -4 %); of the 18 without it
    none was more than 3 % from the others of the same arm."""
    f = d / 'log.txt'
    try:
        mt = f.stat().st_mtime
    except OSError:
        return None
    hit = _WARN.get(str(d))
    if hit and hit[0] == mt:
        return hit[1]
    w = None
    try:
        text = f.read_text(errors='replace')
        m = re.search(r'the phone placed it (\d+) mm from where the photos put it', text)
        if m and int(m.group(1)) > 100:
            w = {'kind': 'tracking', 'shift_mm': int(m.group(1))}
        elif re.search(r'\[quick\] photo pairs with few matches', text):
            # a quick scan whose neighbouring photos barely matched: that step's size is the phone's alone
            w = {'kind': 'overlap'}
        else:
            # a walk-around scan whose limb was still being put in place during the wave that gives the size: 41 mm on a
            # real arm (19 Dec), 3-5 % too big after the correction; printed hands on a stand: 5 mm at most
            m = re.search(r'(\d+) mm during the wave', text)
            if m and int(m.group(1)) > 15:
                w = {'kind': 'moved', 'shift_mm': int(m.group(1))}
    except OSError:
        pass
    _WARN[str(d)] = (mt, w)
    return w


def _agreed(d, brief=False):
    """result/agreed.json of a scan (None when there is none); brief: what the scan list shows."""
    f = d / 'result' / 'agreed.json'
    if not f.exists():
        return None
    try:
        a = json.loads(f.read_text())
    except ValueError:
        return None
    if brief:
        return {'state': a['state'], 'scans': a['scans'], 'agreeing': a['agreeing'], 'want': a['want'],
                'agrees': a['agrees'], 'factor': a['factor'],
                'wrist_mm': a['girths'].get('wrist', {}).get('agreed_mm')}
    return a


@app.post('/api/scans/{sid}/files')
async def upload(sid: str, files: list[UploadFile] = File(...), meta: str = Form('')):
    """Photos (live capture / upload). `meta` = JSON with the phone's AR pose for a single uploaded photo."""
    d = scan_dir(sid)
    n = 0
    for f in files:
        ext = Path(f.filename or 'x.jpg').suffix.lower() or '.jpg'
        name = Path(f.filename or '').name
        if re.fullmatch(r'[A-Za-z0-9_.-]{1,80}\.(jpg|jpeg|png)', name, re.I) and len(files) == 1:
            dst = d / 'input' / name  # the app's own name: a retried upload replaces itself, no duplicates
        else:
            dst = d / 'input' / f'{int(time.time() * 1000)}_{n:03d}{ext}'
        with open(dst, 'wb') as o:
            shutil.copyfileobj(f.file, o, 1 << 20)
        if meta and len(files) == 1:
            json.loads(meta)  # validate
            dst.with_suffix('.json').write_text(meta)
        if PREFETCH:
            with prefetch_lock:
                prefetch_pending[sid] = prefetch_pending.get(sid, 0) + 1
            prefetch_q.put((sid, dst))
        n += 1
    return {'received': n, 'total': len([p for p in (d / 'input').iterdir() if p.suffix != '.json'])}


@app.post('/api/scans/{sid}/chunk')
async def upload_chunk(sid: str, name: str = Form(...), index: int = Form(...), total: int = Form(...), chunk: UploadFile = File(...)):
    """Large files arrive in pieces (tunnels/proxies cap request size at ~100 MB)."""
    d = scan_dir(sid)
    safe = ''.join(c for c in Path(name).name if c.isalnum() or c in '._-') or 'upload.bin'
    part = d / 'input' / f'.{safe}.part'
    with open(part, 'ab' if index > 0 else 'wb') as o:
        shutil.copyfileobj(chunk.file, o, 1 << 20)
    if index == total - 1:
        part.rename(d / 'input' / f'{int(time.time() * 1000)}_{safe}')
    return {'ok': True}


@app.post('/api/scans/{sid}/start')
def start(sid: str, arm: str = Form(''), files: str = Form('')):
    """files (the walk-around scan sent piece by piece, /piece): what the phone has, {file name: size}. Anything missing
    or cut short here is named back ({'ok': False, 'missing': [...]}) and nothing starts: the phone sends it again."""
    d = scan_dir(sid)
    st = json.loads((d / 'status.json').read_text()) if (d / 'status.json').exists() else {}
    if st.get('stage') not in (None, 'done', 'failed'):  # a start sent again after a lost answer: already on its way
        return {'ok': True}
    if files:
        missing = []
        for name, size in json.loads(files).items():
            p = _walk_place(d, name)
            if p is not None and (not p.exists() or p.stat().st_size != size):
                missing.append(name)
        if missing:
            return {'ok': False, 'missing': missing}
        _phone_meta(d)
    if not any((d / 'input').iterdir()):
        raise HTTPException(400, 'no images uploaded')
    if arm:  # the arm as the phone finally placed it (refined while scanning): every photo is cut out with it
        a = json.loads(arm)
        (d / 'arm.json').write_text(json.dumps({k: a[k] for k in ('a', 'b', 'r')}))
    (d / 'status.json').write_text(json.dumps({'stage': 'queued', 'progress': 0, 'position': jobs_q.qsize() + 1}))
    jobs_q.put(sid)
    return {'ok': True}


@app.post('/api/scans/{sid}/frames')
async def upload_frames(sid: str, file: UploadFile = File(...)):
    """The walk-around scan's frame stream: a zip of f_<t_ns>.jpg grey frames + frames.json (see limbscan/frames.py)."""
    import zipfile
    d = scan_dir(sid) / 'frames'
    d.mkdir(exist_ok=True)
    tmp = d / '.upload.zip'
    with open(tmp, 'wb') as o:
        shutil.copyfileobj(file.file, o, 1 << 20)
    n = 0
    with zipfile.ZipFile(tmp) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if re.fullmatch(r'f_\d{6,20}\.jpg|frames\.json', name) and info.file_size < 5 << 20:
                (d / name).write_bytes(z.read(info))
                n += 1
    tmp.unlink()
    return {'ok': True, 'files': n}


def _walk_place(d, name):
    """Where a file of a walk-around scan belongs in the scan d, by its name alone (None: not one of its files)."""
    if re.fullmatch(r'f_\d{6,20}\.jpg|frames\.json|frames\.csv', name):
        return d / 'frames' / name
    if name == 'motion.csv.gz':
        return d / name
    if name == 'meta.json':
        return d / 'phone.json'  # (what the phone says about the scan; the server's own meta.json stays: _phone_meta)
    if re.fullmatch(r'[A-Za-z0-9_-]+\.(jpg|jpeg|json)', name):
        return d / 'input' / name
    return None


def _phone_meta(d):
    """What the phone wrote (device, photos, wave seconds, ...) under the server's own id, name, time and group."""
    p = d / 'phone.json'
    sent = json.loads(p.read_text()) if p.exists() else {}
    meta = {**sent, **json.loads((d / 'meta.json').read_text()), 'mode': 'walk'}
    tmp = d / 'meta.json.tmp'
    tmp.write_text(json.dumps(meta)); tmp.replace(d / 'meta.json')


@app.post('/api/scans/{sid}/piece')
def upload_piece(sid: str, files: list[UploadFile] = File(...)):
    """Files of a walk-around scan, sent while the phone is still taking it (22 Dec: with everything sent at the end the
    user waited 4-8 s for the upload). Each file is put in its place whole, so one sent again just replaces itself. The
    phone's /start names every file it has, and the scan starts only when they are all here."""
    d = scan_dir(sid)
    (d / 'frames').mkdir(exist_ok=True)
    n = 0
    for f in files:
        p = _walk_place(d, Path(f.filename or '').name)
        if p is None or (f.size or 0) > 30 << 20:
            continue
        tmp = d / f'.{uuid.uuid4().hex}'
        with open(tmp, 'wb') as o:
            shutil.copyfileobj(f.file, o, 1 << 20)
        tmp.replace(p)
        n += 1
    return {'ok': True, 'files': n}


@app.post('/api/scans/{sid}/walk')
async def upload_walk(sid: str, file: UploadFile = File(...), part: int = Form(1), parts: int = Form(1)):
    """The walk-around scan as the app saved it: one zip of input/ (the photos, each with its .json), frames/ (the
    frame stream: f_<t_ns>.jpg, frames.json, frames.csv), motion.csv.gz and meta.json, sent in up to 99 parts (the
    tunnel takes 100 MB at most). When the last part is in it is unpacked into the scan; then /start processes it."""
    import zipfile
    d = scan_dir(sid)
    if not 1 <= part <= parts <= 99:
        raise HTTPException(400, 'bad part')
    up = d / 'upload'
    up.mkdir(exist_ok=True)
    with open(up / f'part{part:02d}', 'wb') as o:
        shutil.copyfileobj(file.file, o, 1 << 20)
    have = [up / f'part{k:02d}' for k in range(1, parts + 1)]
    if not all(p.exists() for p in have):
        return {'ok': True, 'complete': False}
    joined = up / 'walk.zip'
    with open(joined, 'wb') as o:
        for p in have:
            with open(p, 'rb') as i:
                shutil.copyfileobj(i, o, 1 << 20)
    photos = frames = 0
    sent = {}
    try:
        with zipfile.ZipFile(joined) as z:
            for info in z.infolist():
                p = Path(info.filename)
                if info.is_dir() or p.is_absolute() or '..' in p.parts or len(p.parts) > 2 or info.file_size > 30 << 20:
                    continue
                top, name = (p.parts[0] if len(p.parts) == 2 else ''), p.name
                if top == 'input' and re.fullmatch(r'[A-Za-z0-9_.-]+\.(jpg|jpeg|json)', name):
                    (d / 'input' / name).write_bytes(z.read(info))
                    photos += not name.endswith('.json')
                elif top == 'frames' and re.fullmatch(r'f_\d{6,20}\.jpg|frames\.json|frames\.csv', name):
                    (d / 'frames').mkdir(exist_ok=True)
                    (d / 'frames' / name).write_bytes(z.read(info))
                    frames += name.endswith('.jpg')
                elif not top and name == 'motion.csv.gz':
                    (d / name).write_bytes(z.read(info))
                elif not top and name == 'meta.json':
                    sent = json.loads(z.read(info))
    except (zipfile.BadZipFile, ValueError) as e:
        shutil.rmtree(up, ignore_errors=True)
        raise HTTPException(400, f'bad walk-around upload: {e}')
    shutil.rmtree(up, ignore_errors=True)
    meta = json.loads((d / 'meta.json').read_text())
    # what the phone wrote (device, photos, wave seconds, ...) under the server's own id, name, time and group
    meta = {**{k: v for k, v in sent.items() if isinstance(k, str)}, **meta, 'mode': 'walk'}
    (d / 'meta.json').write_text(json.dumps(meta))
    return {'ok': True, 'complete': True, 'photos': photos, 'frames': frames}


@app.post('/api/scans/{sid}/motion')
async def upload_motion(sid: str, file: UploadFile = File(...)):
    """The phone's raw accelerometer, gyroscope and tracked poses during the scan (gzip text, see MotionLog.kt)."""
    (scan_dir(sid) / 'motion.csv.gz').write_bytes(await file.read())
    return {'ok': True}


@app.post('/api/log')
def device_log(session: str = Form(...), text: str = Form(...)):
    """The phone's own log for one capture session (sent during and after a scan, also when it is discarded)."""
    d = DATA / 'logs'
    d.mkdir(parents=True, exist_ok=True)
    name = re.sub(r'[^A-Za-z0-9_.-]', '_', session)[:80] or 'unknown'
    (d / f'{name}.txt').write_text(text[-600000:])
    sd = DATA / 'scans' / name
    if sd.is_dir():
        (sd / 'device_log.txt').write_text(text[-600000:])
    return {'ok': True}


@app.post('/api/traces')
async def upload_trace(file: UploadFile = File(...)):
    """A scan session's recording from the app (app/lib/trace): what the phone's tracking and hand finder saw and
    what the app did, frame by frame, for replaying the walk (app/test/replay). Kept in data/traces."""
    name = file.filename or ''
    if not re.fullmatch(r'trace_[0-9T-]{1,40}\.jsonl\.gz', name):
        raise HTTPException(400, 'expected a trace_....jsonl.gz recording')
    data = await file.read()
    if len(data) > 50_000_000:
        raise HTTPException(413, 'recording too big')
    d = DATA / 'traces'
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(data)
    return {'ok': True}


@app.post('/api/crash')
def crash_report(text: str = Form(...)):
    d = DATA / 'crashes'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{time.strftime("%Y%m%d-%H%M%S")}.txt').write_text(text[:200000])
    return {'ok': True}


@app.post('/api/check')
async def check_frame(frame: UploadFile = File(...)):
    """Live setup/capture check on a small preview frame: scale markers, exposure, sharpness."""
    import cv2
    import numpy as np
    from limbscan.scale import detect_gray
    g = cv2.imdecode(np.frombuffer(await frame.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise HTTPException(400, 'bad image')
    det = detect_gray(g)
    from limbscan.card import detect_quads, plausible_card
    quads = detect_quads(g)
    sheets = sorted({int(m) // 12 + 1 for m in det if m < 36})
    mean = float(g.mean())
    sharp = float(cv2.Laplacian(cv2.resize(g, (640, int(640 * g.shape[0] / g.shape[1]))), cv2.CV_64F).var())
    return {'markers': len(det), 'sheets': sheets, 'cards': int(sum(bool(plausible_card(q)) for q in quads)), 'brightness': mean,
            'exposure': 'dark' if mean < 70 else 'bright' if mean > 200 else 'ok', 'sharpness': sharp}


@app.get('/api/scans')
def list_scans():
    out = []
    for d in sorted((DATA / 'scans').iterdir(), reverse=True):
        try:
            # scans never sent for processing (left or discarded on the phone) are not listed: only real results
            # and the ones processing (one the phone finished whose start was lost is started by autostarter)
            if not (d / 'status.json').exists():
                continue
            meta = json.loads((d / 'meta.json').read_text())
            st = json.loads((d / 'status.json').read_text())
            out.append({**meta, 'group': meta.get('group') or meta['id'], 'stage': st.get('stage'),
                        'progress': st.get('progress'), 'summary': st.get('summary'), 'agreed': _agreed(d, brief=True),
                        'warning': _size_warning(d) if st.get('stage') == 'done' else None})
        except Exception:
            continue
    # the newest first (by the folder names, test entries that start with a letter stood above every new scan)
    return sorted(out, key=lambda s: s.get('created') or 0, reverse=True)


@app.get('/api/scans/{sid}')
def get_scan(sid: str):
    d = scan_dir(sid)
    meta = json.loads((d / 'meta.json').read_text())
    st = json.loads((d / 'status.json').read_text()) if (d / 'status.json').exists() else {'stage': 'capturing', 'progress': 0}
    res = {'meta': meta, 'status': st, 'n_input': len([p for p in (d / 'input').iterdir() if p.suffix != '.json'])}
    m = d / 'result' / 'measurements.json'
    if m.exists():
        res['measurements'] = json.loads(m.read_text())
    res['agreed'] = _agreed(d)
    res['warning'] = _size_warning(d) if st.get('stage') == 'done' else None
    res['group'] = meta.get('group') or sid
    cmp = []
    for c in sorted((d / 'compare').glob('compare_*.json')) if (d / 'compare').exists() else []:
        cmp.append({**json.loads(c.read_text()), 'key': c.stem[len('compare_'):]})
    res['compare'] = cmp
    if (d / 'log.txt').exists():
        res['log_tail'] = (d / 'log.txt').read_text().splitlines()[-12:]
    return res


@app.get('/api/scans/{sid}/file/{kind}/{name}')
def get_file(sid: str, kind: str, name: str):
    d = scan_dir(sid)
    if kind not in ('result', 'compare') or '/' in name or '..' in name:
        raise HTTPException(400)
    p = d / kind / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=name)


@app.get('/api/scans/{sid}/photos')
def list_photos(sid: str):
    """The photos the server used (capture order), and which were left out of the model."""
    d = scan_dir(sid)
    names = sorted(p.name for p in (d / 'images').glob('*.jpg')) if (d / 'images').exists() else []
    bad = json.loads((d / 'colmap' / 'bad_masks.json').read_text()) if (d / 'colmap' / 'bad_masks.json').exists() else []
    return {'photos': names, 'left_out': bad}


@app.get('/api/scans/{sid}/photo/{name}')
def get_photo(sid: str, name: str, size: int = 360, outline: int = 1):
    """One photo as a JPEG (thumbnail when size < full width), with the limb cut-out drawn in red when outline=1.
    Around the limb it is blurred beyond recognising: anyone with the address can open this site, and photos of a real arm
    can have a face behind it (22 Dec). Ten blocks across the photo: a face a third of it wide is left with three, people
    still know a friend's from about seven. The photos on disk stay as they are. Cached on disk next to the scan, once
    there is a cut-out, and made again when that changes."""
    import cv2
    import numpy as np
    d = scan_dir(sid)
    if not re.fullmatch(r'[\w.-]+\.jpg', name) or '..' in name:
        raise HTTPException(400)
    src = d / 'images' / name
    if not src.exists():
        raise HTTPException(404)
    size = max(120, min(int(size), 2000))
    cut = d / 'colmap' / 'mask_mvs' / (Path(name).stem + '.png')
    cache = d / 'thumbs' / f'{Path(name).stem}_{size}_{int(bool(outline))}_limb2.jpg'
    # private: the browser may keep it, the network in between (the tunnel's cache) not
    keep = {'Cache-Control': 'private, max-age=3600'}
    if cache.exists() and cut.exists() and cache.stat().st_mtime >= cut.stat().st_mtime:
        return FileResponse(cache, media_type='image/jpeg', headers=keep)
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    m = cv2.imread(str(cut), cv2.IMREAD_GRAYSCALE)
    known = m is not None
    m = (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) if known else np.zeros((h, w), np.uint8)
    far = cv2.resize(img, (10, max(1, round(10 * h / w))), interpolation=cv2.INTER_AREA)
    far = cv2.resize(far, (w, h), interpolation=cv2.INTER_LINEAR)
    near = cv2.dilate(m, np.ones((w // 40 | 1,) * 2, np.uint8))
    img = np.where(near[..., None] > 0, img, far)
    if outline:
        c, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, c, -1, (40, 40, 255), max(2, w // 360))
    if size < w:
        img = cv2.resize(img, (size, int(h * size / w)), interpolation=cv2.INTER_AREA)
    jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    if known:
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f'.{os.getpid()}_{time.time_ns()}.tmp')
        tmp.write_bytes(jpg); tmp.replace(cache)
    return Response(jpg, media_type='image/jpeg', headers=keep if known else {'Cache-Control': 'no-store'})


@app.post('/api/scans/{sid}/name')
def rename_scan(sid: str, name: str = Form(...)):
    name = ' '.join(name.split())[:80]
    if not name:
        raise HTTPException(400, 'empty name')
    d = scan_dir(sid)
    meta = json.loads((d / 'meta.json').read_text())
    meta['name'] = name
    tmp = d / 'meta.json.tmp'
    tmp.write_text(json.dumps(meta)); tmp.replace(d / 'meta.json')
    return {'name': name}


@app.delete('/api/scans/{sid}')
def delete_scan(sid: str):
    d = scan_dir(sid)
    try:
        group = json.loads((d / 'meta.json').read_text()).get('group')
    except (OSError, ValueError):
        group = None
    shutil.rmtree(d)
    if group and group != sid:
        _agree(group)  # the others of the same arm agree without it
    return {'ok': True}


app.mount('/static', StaticFiles(directory=ROOT / 'server' / 'static'), name='static')
app.mount('/models', StaticFiles(directory=ROOT / 'models'), name='models')  # on-device limb segmentation model


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1)); return s.getsockname()[0]
    except Exception:
        return '127.0.0.1'
    finally:
        s.close()


CERT_VERSION = '2'  # leaf cert with serverAuth EKU, <=397 days: required by iOS/macOS Safari


def ensure_cert(ip):
    cdir = DATA / 'cert'; cdir.mkdir(exist_ok=True)
    key, crt = cdir / 'key.pem', cdir / 'cert.pem'
    stamp = cdir / 'ip.txt'
    want = f'{ip} v{CERT_VERSION}'
    if not crt.exists() or not stamp.exists() or stamp.read_text() != want:
        subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-sha256', '-nodes', '-days', '397',
                        '-keyout', str(key), '-out', str(crt), '-subj', '/CN=LimbScan local',
                        '-addext', f'subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost',
                        '-addext', 'basicConstraints=critical,CA:FALSE',
                        '-addext', 'keyUsage=critical,digitalSignature,keyEncipherment',
                        '-addext', 'extendedKeyUsage=serverAuth'],
                       check=True, capture_output=True)
        stamp.write_text(want)
    return str(key), str(crt)


async def _serve_both(key, crt, https_port, http_port):
    import asyncio
    import uvicorn
    servers = [uvicorn.Server(uvicorn.Config(app, host='0.0.0.0', port=https_port, ssl_keyfile=key, ssl_certfile=crt, log_level='warning')),
               uvicorn.Server(uvicorn.Config(app, host='0.0.0.0', port=http_port, log_level='warning'))]
    await asyncio.gather(*(s.serve() for s in servers))


if __name__ == '__main__':
    import asyncio
    ip = lan_ip()
    key, crt = ensure_cert(ip)
    port = int(os.environ.get('PORT', 8443))
    http_port = int(os.environ.get('HTTP_PORT', 8080))
    print(f'''
  LimbScan running — phone on the same Wi-Fi:
    https://{ip}:{port}      live camera capture (accept the certificate warning once)
    http://{ip}:{http_port}       upload video/photos only (browsers block the camera on plain http)
''')
    asyncio.run(_serve_both(key, crt, port, http_port))
