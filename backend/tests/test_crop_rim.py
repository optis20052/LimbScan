"""The second look at the hand, on a crop of its own (samvideo.sharpen_hand): not believed along the crop's edges."""
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

NAMES = ['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg']
W, H = 600, 800


@pytest.fixture
def video(monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')  # (samvideo sets it)
    if 'torch' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(device=lambda *a: None))  # (only the tracker needs it)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'limbscan'))
    import samvideo
    yield samvideo
    del sys.modules['samvideo']


def _hand(x, y=300):
    """21 landmarks of a hand 200 px high about (x, y)."""
    return [[(x - 60 + 6 * k) / W, (y - 100 + 10 * k) / H] for k in range(21)]


def _photos(d):
    d.mkdir()
    for n in NAMES:
        cv2.imwrite(str(d / n), np.full((H, W, 3), 90, np.uint8))
    return d


def test_a_photo_without_landmarks_gets_a_box_between_its_neighbours(video, tmp_path):
    geo = video.hand_crops(tmp_path, _photos(tmp_path / 'img'), NAMES, {'a.jpg': _hand(200), 'c.jpg': _hand(400), 'd.jpg': _hand(300)}, W, H)
    mid = {n: g[0] + g[2] / 2 for n, g in geo.items()}
    assert mid == pytest.approx({'a.jpg': 200, 'b.jpg': 300, 'c.jpg': 400, 'd.jpg': 300})


def test_nothing_is_taken_from_along_a_crops_edges(video, tmp_path, monkeypatch):
    img = _photos(tmp_path / 'img')
    hands = {n: _hand(300) for n in NAMES}
    x0, y0, side, A = video.hand_crops(tmp_path, img, NAMES, hands, W, H)['a.jpg']
    limb = np.zeros((H, W), bool)
    limb[:, 60:540] = True  # (wider than the crop: its edges run through the skin)
    c = np.ones((video.CROP, video.CROP), bool)
    c[:, -30:] = c[:50] = False  # what the tracker lost at the crop's edges
    c[400:600, 500:520] = False  # a gap between two fingers, seen on the crop only
    monkeypatch.setattr(video, 'track', lambda *a: ({k: c for k in range(4)}, NAMES))
    prompts = {n: {'pos': [[.5, .3], [.5, .4], [.45, .35]]} for n in NAMES}
    got = video.sharpen_hand(None, tmp_path, img, NAMES, prompts, hands, {k: limb for k in range(4)}, W, H)
    u, v = ((np.array([510, 500]) + .5) * side / video.CROP + (x0, y0)).astype(int)
    assert not got[0][v, u]
    lost = limb & ~got[0]
    assert lost.sum() == pytest.approx(200 * 20 * (side / video.CROP) ** 2, rel=.25)  # (the gap and nothing else)
