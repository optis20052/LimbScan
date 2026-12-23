"""What the GPU shape step gets to see (irprep.prepare_form): the photos the outlines were taken from, with their cut-outs' edges."""
import json

import cv2
import numpy as np
import pycolmap


def _scan(d, names=('p1.jpg', 'p2.jpg', 'p3.jpg')):
    (d / 'images').mkdir(parents=True)
    (d / 'colmap' / 'mask_mvs').mkdir(parents=True)
    (d / 'colmap' / 'mask_unknown').mkdir()
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(pycolmap.Camera(model='PINHOLE', width=300, height=400, params=[500.0, 500, 150, 200], camera_id=1))
    for i, n in enumerate(names):
        rng = np.random.default_rng(i)
        cv2.imwrite(str(d / 'images' / n), rng.integers(0, 255, (400, 300, 3), np.uint8))
        m = np.zeros((400, 300), np.uint8)
        cv2.rectangle(m, (100, 120), (180 + 10 * i, 299), 255, -1)
        cv2.imwrite(str(d / 'colmap' / 'mask_mvs' / n.replace('.jpg', '.png')), m)
        rec.add_image_with_trivial_frame(pycolmap.Image(name=n, image_id=i + 1, camera_id=1),
                                         pycolmap.Rigid3d(pycolmap.Rotation3d(np.eye(3)), np.array([0, 0, 300.0 + i])))
    (d / 'colmap' / 'metric').mkdir()
    rec.write(str(d / 'colmap' / 'metric'))
    return d


def test_the_photos_for_the_shape_step(tmp_path):
    from limbscan.irprep import prepare_form
    d = _scan(tmp_path / 'scan')
    u = np.zeros((400, 300), np.uint8)
    u[250:] = 255
    cv2.imwrite(str(d / 'colmap' / 'mask_unknown' / 'p3.png'), u)
    (d / 'colmap' / 'bad_masks.json').write_text(json.dumps(['p2.jpg']))
    assert prepare_form(d, d / 'form' / 'photos') == ['p1.jpg', 'p3.jpg']  # (p2's cut-out was left out of the outlines too)
    z = np.load(d / 'form' / 'photos' / 'cams.npz')
    gray, mask, ok, edge = (np.load(d / 'form' / 'photos' / f'{k}.npy') for k in ('gray', 'mask', 'ok', 'edge'))
    assert list(z['names']) == ['p1.jpg', 'p3.jpg'] and np.allclose(z['t'][:, 2], [300, 302])
    x0, y0 = 100 - 48, 120 - 48
    assert np.allclose(z['K'][0], [[500, 0, 150 - x0], [0, 500, 200 - y0], [0, 0, 1]])
    assert gray.shape == mask.shape == ok.shape == edge.shape and gray.shape[0] == 2 and gray.shape[1] % 32 == 0 == gray.shape[2] % 32
    img = cv2.imread(str(d / 'images' / 'p1.jpg'))[y0:, x0:, ::-1].astype(float) @ [0.3, 0.59, 0.11]
    assert np.abs(gray[0, 5:60, 5:60] / 32640 * 255 - img[5:60, 5:60]).max() < 1
    # the edge: half a pixel inside its last one, half a pixel outside the next
    row = edge[0, 200 - y0] / 64
    assert abs(row[100 - x0] + 0.5) < 0.05 and abs(row[99 - x0] - 0.5) < 0.05 and row[140 - x0] < -35 and row[60 - x0] > 35
    assert ok[0, 150 - y0, 100 - x0] == 1 and not ok[1, 260 - y0].any() and not ok[0, :, 260:].any()


def test_a_photo_without_its_cut_out_is_left_out(tmp_path):
    from limbscan.irprep import prepare_form
    d = _scan(tmp_path / 'scan')
    (d / 'colmap' / 'mask_mvs' / 'p1.png').unlink()
    assert prepare_form(d, tmp_path / 'out') == ['p2.jpg', 'p3.jpg']
