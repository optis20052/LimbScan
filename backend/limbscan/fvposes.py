"""Cameras of a few-photo scan: the phone's AR poses, corrected on the limb itself.

The phone tracks the room, not the arm: on a seated patient the arm turns and drifts 1-3 degrees and 5-25 mm
during a capture (5-8 mm outline shift even over 15 s, 9 Nov-13 Nov scans), far too much for 5-6 outlines. SIFT
cannot match skin between photos 40-60 degrees apart, so the limb matches come from RoMa (fvmatch.py, GPU). Here
they go into a bundle adjustment made for a few photos (fvba.py): every camera starts where the phone was, is tied
to it (robustly) and is moved until the limb points line up. (COLMAP's AR-anchored adjustment, pipeline._ar_mapping,
lost the scale with 5-6 photos.)

Usage: python -m limbscan.fvposes <image_dir> <mask_dir> <ar_meta.json> <matches.npz> <out_model_dir>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np



def write_model(out, names, K, wh, R, C):
    """A COLMAP model of the cameras (no points), for the steps that read one (outlines, texture)."""
    import pycolmap
    txt = Path(out) / 'txt'
    txt.mkdir(parents=True, exist_ok=True)
    (txt / 'cameras.txt').write_text(f'1 PINHOLE {wh[0]} {wh[1]} {K[0, 0]:.6f} {K[1, 1]:.6f} {K[0, 2]:.6f} {K[1, 2]:.6f}\n')
    with open(txt / 'images.txt', 'w') as f:
        for i, n in enumerate(names):
            t = -R[i] @ C[i]
            q = pycolmap.Rotation3d(R[i]).quat  # x, y, z, w
            f.write(f'{i + 1} {q[3]:.12f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} 1 {n}\n\n')
    (txt / 'points3D.txt').write_text('')
    rec = pycolmap.Reconstruction(str(txt))
    model = Path(out) / 'model'
    model.mkdir(exist_ok=True)
    rec.write(str(model))
    shutil.rmtree(txt)
    return rec


def refine(image_dir, mask_dir, metas, match_file, out, log=print, fit_focal=True):
    """Refined cameras (pycolmap.Reconstruction, AR world, mm) of the photos in match_file, and the solve's stats."""
    import cv2
    from . import fvba
    from .arscale import ar_pose, intrinsics
    from .fvmatch import load
    names, warps = load(match_file)
    masks = [cv2.imread(str(Path(mask_dir) / (Path(n).stem + '.png')), 0) for n in names]
    h, w = masks[0].shape
    k = intrinsics(metas[names[0]], w, h)
    if k is None or not all('pose' in metas.get(n, {}) for n in names):
        raise RuntimeError('the photos carry no phone poses / lens calibration')
    K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]])
    R0, C0 = [], []
    for n in names:
        M = ar_pose(metas[n])
        R0.append(np.stack([M[:3, 1], M[:3, 0], -M[:3, 2]]))
        C0.append(M[:3, 3] * 1000.0)
    R, C, f, st = fvba.solve(K, np.array(R0), np.array(C0), warps, masks, log=log, fit_focal=fit_focal)
    tracks = st.pop('_tracks', None)
    Kf = K.copy()
    Kf[0, 0] *= f
    Kf[1, 1] *= f
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = write_model(out, names, Kf, (w, h), R, C)
    (out / 'ba.json').write_text(json.dumps(st, default=str))
    extra = {}
    if tracks is not None:
        extra = dict(obs_view=tracks[0], obs_point=tracks[1], obs_uv=tracks[2], points=tracks[3])
    np.savez(out / 'cams.npz', names=np.array(names), K=Kf, R=R, C=C, wh=np.array([w, h]), R_phone=np.array(R0),
             C_phone=np.array(C0), **extra)
    return rec, st


def main(argv):
    if argv[0] == '--eval':
        # every matched evaluation set (fvmatch --eval): cameras into <out>/<scan>_k<k>/model
        scans, mdir, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
        kv = dict(a.split('=', 1) for a in argv[4:])
        fit_focal = kv.get('focal', '1') == '1'
        for f in sorted(mdir.glob('*.npz')):
            o = out / f.stem
            if (o / 'model' / 'images.bin').exists():
                continue
            scan = f.stem.rsplit('_k', 1)[0]
            metas = json.loads((scans / scan / 'ar_meta.json').read_text())
            if not all('pose' in m and m.get('K') for m in metas.values()):
                print(f'{f.stem}: not from the native app (no phone poses / lens): skipped', flush=True)
                continue
            try:
                rec, st = refine(scans / scan / 'images', scans / scan / 'colmap' / 'mask_mvs', metas, f, o,
                                 log=lambda *a: None, fit_focal=fit_focal)
                print(f'{f.stem}: {st}', flush=True)
            except Exception as e:  # noqa: BLE001
                print(f'{f.stem}: failed {e}', flush=True)
        return
    image_dir, mask_dir, meta_file, match_file, out = argv
    rec, st = refine(image_dir, mask_dir, json.loads(Path(meta_file).read_text()), match_file, out)
    print(st)


if __name__ == '__main__':
    main(sys.argv[1:])
