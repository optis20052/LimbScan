"""The walk-around scan sent piece by piece (server/app.py: /piece, /start with the phone's file list). Run in the backend
folder: python -m pytest tests/test_walk_upload.py"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
os.environ['LIMBSCAN_DATA'] = tempfile.mkdtemp(prefix='limbscan_test_')
sys.path.insert(0, str(ROOT))
TestClient = pytest.importorskip('fastapi.testclient').TestClient

from server import app as S  # noqa: E402

FILES = {'frame_1.jpg': b'a' * 5000, 'frame_1.json': b'{"t_ns": 1}', 'f_1000001.jpg': b'b' * 900,
         'f_1000002.jpg': b'c' * 901, 'frames.json': b'{"w": 960}', 'frames.csv': b't_ns\n1\n',
         'motion.csv.gz': b'm' * 700, 'meta.json': b'{"device": "X", "photos": 1, "name": "not this", "id": "nor this"}'}


@pytest.fixture
def web(monkeypatch):
    sent = []
    monkeypatch.setattr(S.jobs_q, 'put', sent.append)  # (nothing is processed)
    c = TestClient(S.app)
    c.sent = sent
    c.sid = c.post('/api/scans', data={'name': 'Mine', 'mode': 'walk'}).json()['id']
    c.dir = S.DATA / 'scans' / c.sid
    return c


def piece(c, names):
    r = c.post(f'/api/scans/{c.sid}/piece', files=[('files', (n, FILES.get(n, b'x'))) for n in names])
    assert r.status_code == 200
    return r.json()['files']


def start(c):
    return c.post(f'/api/scans/{c.sid}/start', data={'files': json.dumps({n: len(b) for n, b in FILES.items()})}).json()


def test_starts_only_when_every_file_is_there(web):
    piece(web, ['frame_1.jpg', 'frame_1.json', 'f_1000001.jpg', 'frames.json'])
    assert not (web.dir / 'status.json').exists()  # not in the list of scans yet
    (web.dir / 'frames' / 'f_1000001.jpg').write_bytes(b'cut')
    r = start(web)
    assert not r['ok'] and set(r['missing']) == {'f_1000001.jpg', 'f_1000002.jpg', 'frames.csv', 'motion.csv.gz', 'meta.json'}
    assert web.sent == []
    piece(web, r['missing'])
    assert start(web) == {'ok': True}
    assert web.sent == [web.sid]
    assert start(web) == {'ok': True} and web.sent == [web.sid]  # (sent again after a lost answer: once is enough)
    for n, b in FILES.items():
        assert S._walk_place(web.dir, n).read_bytes() == b
    assert (web.dir / 'input' / 'frame_1.jpg').exists() and (web.dir / 'frames' / 'f_1000002.jpg').exists()
    m = json.loads((web.dir / 'meta.json').read_text())
    assert (m['device'], m['mode'], m['name'], m['id']) == ('X', 'walk', 'Mine', web.sid)
    assert not [p for p in web.dir.iterdir() if p.name.startswith('.')]


def test_nothing_is_written_outside_the_scan(web):
    assert piece(web, ['../../evil.jpg', 'status.json.x', '.hidden', 'a b.jpg', 'pipeline.out']) == 1  # (evil.jpg, inside input/)
    assert (web.dir / 'input' / 'evil.jpg').exists()
    assert not (web.dir.parent.parent / 'evil.jpg').exists() and not (web.dir / 'pipeline.out').exists()


def test_photos_are_shown_with_the_limb_only(web):
    import cv2
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (640, 480, 3), np.uint8)
    m = np.zeros((640, 480), np.uint8)
    m[200:400, 100:300] = 255
    for p, x in ((web.dir / 'images', img), (web.dir / 'colmap' / 'mask_mvs', m)):
        p.mkdir(parents=True)
        cv2.imwrite(str(p / ('p1.jpg' if x.ndim == 3 else 'p1.png')), x)
    r = web.get(f'/api/scans/{web.sid}/photo/p1.jpg?size=480&outline=0')
    out = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR).astype(float)
    assert out[220:380, 120:280].std() > 40 and out[450:, :].std() < 12  # the limb as it is, the rest washed out


def test_a_finished_walk_whose_start_was_lost_waits_for_its_last_file(web):
    piece(web, FILES)
    old = time.time() - 300
    os.utime(web.dir / 'motion.csv.gz', (old, old))
    assert time.time() - web.dir.stat().st_mtime < 5  # (what autostarter goes by: a file has just come in)


def test_photo_hides_what_is_around_the_limb(web):
    cv2 = pytest.importorskip('cv2')
    rng = np.random.default_rng(0)
    img = cv2.resize(rng.integers(0, 255, (160, 90), np.uint8), (1080, 1920), interpolation=cv2.INTER_NEAREST)  # 12 px blocks
    img = np.repeat(img[..., None], 3, 2)
    (web.dir / 'images').mkdir()
    cv2.imwrite(str(web.dir / 'images' / 'p0000.jpg'), img)

    def get():
        r = web.get(f'/api/scans/{web.sid}/photo/p0000.jpg?size=1080&outline=0')
        assert r.status_code == 200
        return cv2.imdecode(np.frombuffer(r.content, np.uint8), 1).astype(float), r.headers['cache-control']

    def detail(a):
        return np.abs(np.diff(a, axis=1)).mean()

    a, keep = get()  # no cut-out yet: nothing of the photo is shown, and nobody keeps this version
    assert keep == 'no-store' and detail(a) < .05 * detail(img.astype(float))
    cut = web.dir / 'colmap' / 'mask_mvs' / 'p0000.png'
    cut.parent.mkdir(parents=True)
    m = np.zeros((1920, 1080), np.uint8); m[:600, :400] = 255; cv2.imwrite(str(cut), m)
    a, keep = get()
    assert keep.startswith('private')
    assert np.abs(a[:600, :400] - img[:600, :400]).mean() < 6
    assert detail(a[700:]) < .05 * detail(img.astype(float)) and detail(a[:, 500:]) < .05 * detail(img.astype(float))
    m[:] = 0; m[1000:, 600:] = 255; cv2.imwrite(str(cut), m)  # the pipeline's later cut-out
    os.utime(cut, (time.time() + 5,) * 2)
    a, _ = get()
    assert np.abs(a[1000:, 600:] - img[1000:, 600:]).mean() < 6 and detail(a[:900]) < .05 * detail(img.astype(float))
