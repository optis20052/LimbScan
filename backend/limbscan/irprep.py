"""Inputs for the GPU surface refinement (limbscan/irrefine.py): every photo undistorted and cropped to the limb, its
mask, pinhole intrinsics and pose (metric model, mm), plus the starting surface. One .npz file. For irform.py: prepare_form.

Usage: python -m limbscan.irprep <scan_dir> <out.npz> [start_mesh]
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np


GROW_PX = int(__import__('os').environ.get('LIMBSCAN_SHAPE_GROW_PX',
                                           __import__('os').environ.get('LIMBSCAN_HULL_GROW_PX', '0')))


_PARTS = {}  # each photo's crop as prepare makes it, without its pose (see _part)
_NRM = {}


def _file_key(p):
    try:
        st = os.stat(p)
        return (str(p), st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(p), None)


def _part(scan, mask_dir, name, cam, margin):
    """The part of a photo's view that does not depend on its pose: (crop, cut-out crop, K of the crop, full size,
    crop offset, (h, w), crop box), or None (unreadable, or under 500 cut-out pixels). The same arrays while the photo,
    its cut-out, the lens and the margin stay the same: the camera fix and the shape step crop the same photos (22 Dec:
    ~0.15 s each). Callers must not change them."""
    img_p, m_p = scan / 'images' / name, mask_dir / (Path(name).stem + '.png')
    p = np.asarray(cam.params, float)
    key = (_file_key(img_p), _file_key(m_p), cam.model_name, tuple(p.tolist()), cam.width, margin, GROW_PX)
    if key in _PARTS:
        return _PARTS[key]
    img = cv2.imread(str(img_p))
    m = cv2.imread(str(m_p), cv2.IMREAD_GRAYSCALE)
    got = None
    if img is not None and m is not None:
        if GROW_PX:  # widened like the outline carving's (hull.GROW_PX): the cut-outs sit a pixel or two inside the
            # skin's edge, and the refinement pulled the surface back to them: fingers 3 % fat in the hull came out
            # 5-9 % thin (9 Nov)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW_PX + 1, 2 * GROW_PX + 1)))
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        h, w = img.shape[:2]
        if cam.width != w:  # the model was built on resized photos
            s = w / cam.width
            K[:2] *= s
        if cam.model_name == 'OPENCV':
            dist = p[4:8]
            img = cv2.undistort(img, K, dist)
            m = cv2.undistort(m, K, dist)
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        ys, xs = np.nonzero(m > 127)
        if len(xs) >= 500:
            x0, x1 = max(0, xs.min() - margin), min(w, xs.max() + margin + 1)
            y0, y1 = max(0, ys.min() - margin), min(h, ys.max() + margin + 1)
            Kc = K.copy()
            Kc[0, 2] -= x0
            Kc[1, 2] -= y0
            got = (img[y0:y1, x0:x1, ::-1].copy(), m[y0:y1, x0:x1].copy(), Kc, (w, h), (x0, y0), (h, w),
                   (y0, y1, x0, x1))
    _PARTS[key] = got
    return got


def _unknown(path, cam, hw, box):
    """The part of a photo that does not say what is there (posefit.py) undistorted and cropped as its photo, 0/255."""
    u = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if u is None:
        return None
    p, (h, w) = np.asarray(cam.params, float), hw
    if cam.model_name == 'OPENCV':
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        K[:2] *= w / cam.width
        u = cv2.undistort(u, K, p[4:8])
    y0, y1, x0, x1 = box
    return np.where(u[y0:y1, x0:x1] > 127, 255, 0).astype(np.uint8)


def _nrm_crop(path, hw, box):
    """The photo normals at path (MoGe's PNG) cropped as its photo, or None; kept while the file stays the same."""
    key = (_file_key(path), hw, box)
    if key in _NRM:
        return _NRM[key]
    nrm = cv2.imread(str(path))
    if nrm is not None:
        h, w = hw
        if nrm.shape[:2] != (h, w):
            nrm = cv2.resize(nrm, (w, h), interpolation=cv2.INTER_NEAREST)
        y0, y1, x0, x1 = box
        nrm = nrm[y0:y1, x0:x1, ::-1].copy()
    _NRM[key] = nrm
    return nrm


def prewarm(scan, model=None, margin=48, threads=4):
    """Every photo's crop made ahead (see _part), e.g. while the stereo step runs: the camera fix then only adds the
    poses. Errors are left to prepare."""
    from concurrent.futures import ThreadPoolExecutor
    from .models import read
    try:
        scan = Path(scan)
        rec = read(str(model or scan / 'colmap' / 'metric'))
        mask_dir = scan / 'colmap' / 'mask_mvs'
        ims = sorted(rec.images.values(), key=lambda i: i.name)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda im: _part(scan, mask_dir, im.name, rec.cameras[im.camera_id], margin), ims))
    except Exception:  # noqa: BLE001 (only a head start: prepare makes what is missing)
        pass


def prepare_form(scan, out, model=None, margin=48):
    """The photos for irform.py, one file a kind in the folder out, each (photos, H, W) with every photo's crop in the corner:
    gray.npy (int16, 32640 = white), mask.npy (the cut-out, 0..255), ok.npy (1 where the photo shows what is there, 0 past its
    crop and where it is hidden: posefit.py), edge.npy (1/64 px to the cut-out's edge, + outside); cams.npz (names, K, R, t)
    last. Without the photos of bad_masks.json. Returns their names."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    from .models import read
    from .posefit import unknown_dir
    scan, out = Path(scan), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'cams.npz').unlink(missing_ok=True)
    rec = read(str(model or scan / 'colmap' / 'metric'))
    mask_dir = scan / 'colmap' / 'mask_mvs'
    bad_file = scan / 'colmap' / 'bad_masks.json'
    bad = set(json.loads(bad_file.read_text())) if bad_file.exists() else set()
    ims = [im for im in sorted(rec.images.values(), key=lambda i: i.name) if im.name not in bad]
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(lambda im: _part(scan, mask_dir, im.name, rec.cameras[im.camera_id], margin), ims))
        ims, parts = [i for i, p in zip(ims, parts) if p is not None], [p for p in parts if p is not None]
        if not parts:
            raise ValueError('no photo with a cut-out')
        size = [-(-max(p[1].shape[k] for p in parts) // 32) * 32 for k in (0, 1)]
        files = {k: np.lib.format.open_memmap(out / f'{k}.npy', 'w+', t, (len(ims), *size))
                 for k, t in (('gray', np.int16), ('mask', np.uint8), ('ok', np.uint8), ('edge', np.int16))}

        def one(i):
            img, m, _, _, _, hw, box = parts[i]
            h, w = m.shape
            files['gray'][i, :h, :w] = cv2.transform(img.astype(np.uint16), np.float32([[38.4, 75.52, 14.08]])).astype(np.int16)
            files['mask'][i, :h, :w] = m
            files['ok'][i, :h, :w] = 1
            unk = _unknown(unknown_dir(mask_dir) / (Path(ims[i].name).stem + '.png'), rec.cameras[ims[i].camera_id], hw, box)
            if unk is not None:
                files['ok'][i, :h, :w][unk > 0] = 0
            on = (m > 127).astype(np.uint8)
            a, b = cv2.distanceTransform(on, cv2.DIST_L2, 5), cv2.distanceTransform(1 - on, cv2.DIST_L2, 5)
            files['edge'][i] = 500 * 64
            files['edge'][i, :h, :w] = np.clip(np.where(on, 0.5 - a, b - 0.5), -500, 500) * 64

        list(ex.map(one, range(len(ims))))
    del files
    T = [im.cam_from_world() for im in ims]
    np.savez(out / 'cams.npz', names=np.array([im.name for im in ims]), K=np.stack([p[2] for p in parts]),
             R=np.stack([x.rotation.matrix() for x in T]), t=np.stack([np.asarray(x.translation, float) for x in T]))
    return [im.name for im in ims]


def prepare(scan, out, start=None, margin=48, model=None, extra=None, normals=True):
    """extra: a function giving more arrays for the file (called once the photos are done). normals=False: without
    the photo normals (the camera fix, which uses the outlines only: MoGe may still be writing them then)."""
    import pycolmap
    import trimesh
    scan = Path(scan)
    rec = pycolmap.Reconstruction(str(model or scan / 'colmap' / 'metric'))
    mask_dir = scan / 'colmap' / 'mask_mvs'
    import json
    from .posefit import unknown_dir
    bad_file = scan / 'colmap' / 'bad_masks.json'
    bad = set(json.loads(bad_file.read_text())) if bad_file.exists() else set()
    views = {}

    def one(im):
        part = _part(scan, mask_dir, im.name, rec.cameras[im.camera_id], margin)
        if part is None:
            return
        img, m, Kc, full, off, hw, box = part
        nrm = _nrm_crop(scan / 'moge' / (Path(im.name).stem + '.png'), hw, box) if normals else None  # MoGe's
        T = im.cam_from_world()
        views[im.name] = dict(img=img, mask=m, K=Kc.copy(), nrm=nrm, R=T.rotation.matrix(),
                              t=np.asarray(T.translation, float), full=full, off=off,
                              unk=_unknown(unknown_dir(mask_dir) / (Path(im.name).stem + '.png'),
                                           rec.cameras[im.camera_id], hw, box))

    # (the photos read, undistorted and cropped several at once: one after the other took ~1.7 s of a 29-photo scan)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, [im for im in sorted(rec.images.values(), key=lambda i: i.name) if im.name not in bad]))
    mesh = trimesh.load(start or scan / 'result' / 'limb.ply', process=False)
    names = sorted(views)
    np.savez(out, names=np.array(names), V=np.asarray(mesh.vertices, np.float32), F=np.asarray(mesh.faces, np.int32),
             K=np.stack([views[n]['K'] for n in names]), R=np.stack([views[n]['R'] for n in names]),
             t=np.stack([views[n]['t'] for n in names]), off=np.array([views[n]['off'] for n in names]),
             **{f'img_{i}': views[n]['img'] for i, n in enumerate(names)},
             **{f'mask_{i}': views[n]['mask'] for i, n in enumerate(names)},
             **{f'nrm_{i}': views[n]['nrm'] for i, n in enumerate(names) if views[n]['nrm'] is not None},
             **{f'unk_{i}': views[n]['unk'] for i, n in enumerate(names) if views[n]['unk'] is not None},
             **(extra() if extra else {}))
    return len(names)


if __name__ == '__main__':
    n = prepare(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    print(f'{n} views')
