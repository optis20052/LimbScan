"""The finished model against its own photos (limbscan/quality.py): the elbow, which is cut off, does not count."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Ro

from limbscan.quality import photo_agreement

cv2 = pytest.importorskip('cv2')
pycolmap = pytest.importorskip('pycolmap')
trimesh = pytest.importorskip('trimesh')
W, H, F = 480, 640, 600.0


def limb(bend, thick=0.0):
    """An arm upright from 0 to 300 mm, 35 mm thick; what lies above 200 bent off by `bend` degrees."""
    m = trimesh.creation.cylinder(35 + thick, 300, sections=48).subdivide().subdivide().subdivide()
    V = m.vertices + [0, 0, 150]
    up = V[:, 2] > 200
    V[up] = Ro.from_euler('x', bend, degrees=True).apply(V[up] - [0, 0, 200]) + [0, 0, 200]
    return trimesh.Trimesh(V, m.faces, process=False)


def scan(root, m, n=10):
    """The cameras around it and its cut-outs, as the pipeline leaves them."""
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(pycolmap.Camera(model='OPENCV', width=W, height=H, params=[F, F, W / 2, H / 2, 0, 0, 0, 0], camera_id=1))
    (root / 'mask_mvs').mkdir(parents=True), (root / 'metric').mkdir()
    for i, a in enumerate(np.arange(n) * 2 * np.pi / n):
        C = np.array([np.sin(a), np.cos(a), 0]) * 450 + [0, 0, 150 + 80 * np.sin(3 * a)]
        z = np.array([0, 0, 150.0]) - C
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])  # (the photo's x to the right, y down)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])
        q = (m.vertices - C) @ R.T
        uv = q[:, :2] / q[:, 2:] * F + [W / 2, H / 2]
        g = np.zeros((H, W), np.uint8)
        for t in np.round((uv[m.faces] - 0.5) * 16).astype(np.int32):
            cv2.fillConvexPoly(g, t, 255, lineType=8, shift=4)
        cv2.imwrite(str(root / 'mask_mvs' / f'p{i:04d}.png'), g)
        im = pycolmap.Image(name=f'p{i:04d}.jpg', image_id=i + 1, camera_id=1)
        rec.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ C))
    rec.write(str(root / 'metric'))
    return root / 'metric', root / 'mask_mvs'


def test_the_part_that_is_cut_off_does_not_count(tmp_path):
    end = np.array([0, 0, 180.0]), np.array([0, 0, 1.0])
    a = scan(tmp_path / 'a', limb(50))      # the elbow went another way than the model has it
    whole, below = photo_agreement(*a, limb(0))[0], photo_agreement(*a, limb(0), end=end)[0]
    print(f'all of it {whole:.3f}, below the cut {below:.3f}')
    assert whole < 0.85 and below > 0.97
    # what is delivered still has to fit: 4 mm too thick there
    thick = photo_agreement(*a, limb(0, 4.0), end=end)[0]
    print(f'4 mm too thick {thick:.3f}')
    assert thick < 0.92
    b = scan(tmp_path / 'b', limb(0))
    assert photo_agreement(*b, limb(0))[0] > 0.98 and photo_agreement(*b, limb(0), end=end)[0] > 0.97
