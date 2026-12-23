"""Does the finished model explain its own photos? The model projected into every photo (its outline) against the
limb's cut-out there. Needs no reference scan. On good scans (printed hand, real hands with the elbow resting) the
median overlap is 0.95-0.98; when the hand moved or the fingers changed shape during the scan it falls to 0.8-0.89
(1 Nov, two scans of a hand held up in the air with the fingers moving)."""
from pathlib import Path

import cv2
import numpy as np


GROW_PX = int(__import__('os').environ.get('LIMBSCAN_SHAPE_GROW_PX',
                                           __import__('os').environ.get('LIMBSCAN_HULL_GROW_PX', '0')))


def photo_agreement(model_dir, mask_dir, mesh, n=200000, end=None):
    """Median and per-photo overlap (IoU) of the mesh's outline with the cut-outs. end: a place and a direction up the arm
    (measure.forearm_end, where the finished model is cut): only what lies below it counts, of the mesh and of the
    cut-outs. The elbow of an arm held up in the air does not move with the hand (irpose._hidden)."""
    import pycolmap
    import trimesh
    from .posefit import unknown_dir
    rec = pycolmap.Reconstruction(str(model_dir))
    P = trimesh.sample.sample_surface(mesh, n, seed=0)[0]
    hidden = unknown_dir(mask_dir)
    above = np.zeros(len(P), bool) if end is None else (P - end[0]) @ end[1] > 0

    def one(im):  # (every photo on its own: several at once, cv2 and numpy work without the interpreter lock)
        mk = cv2.imread(str(Path(mask_dir) / (Path(im.name).stem + '.png')), cv2.IMREAD_GRAYSCALE)
        if mk is None:
            return None
        if GROW_PX:  # the cut-outs as the model was made from them (hull + shape step widen them alike, 9 Nov)
            mk = cv2.dilate(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW_PX + 1, 2 * GROW_PX + 1)))
        cam = rec.cameras[im.camera_id]
        T = im.cam_from_world()
        R, t = T.rotation.matrix(), np.asarray(T.translation)
        sx, sy = mk.shape[1] / cam.width, mk.shape[0] / cam.height

        def drawn(X):
            Xc = X @ R.T + t
            Xc = Xc[Xc[:, 2] > 1]
            uv = cam.img_from_cam(Xc)
            u, v = (uv[:, 0] * sx).astype(int), (uv[:, 1] * sy).astype(int)
            ok = (u >= 0) & (v >= 0) & (u < mk.shape[1]) & (v < mk.shape[0])
            s = np.zeros(mk.shape, np.uint8)
            s[v[ok], u[ok]] = 1
            return cv2.morphologyEx(s, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
        s = drawn(P[~above])
        a = mk > 127
        if end is not None:
            a = a & (s | ~drawn(P[above]))
            # (cut-out that no mesh covers: beyond the end where its line of sight passes the arm's line there)
            y, x = np.nonzero(a & ~s)
            d = np.c_[cam.cam_from_img(np.c_[(x + 0.5) / sx, (y + 0.5) / sy]), np.ones(len(x))] @ R
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            w, b = -R.T @ t - end[0], d @ end[1]
            far = w @ end[1] - b * (d @ w) > 0  # (the sign says it: its place on the line is this over 1 - b^2)
            a[y[far], x[far]] = False
        u = cv2.imread(str(hidden / (Path(im.name).stem + '.png')), cv2.IMREAD_GRAYSCALE) if hidden.exists() else None
        if u is not None:  # (a sleeve in front of the elbow: the photo says nothing there)
            a, s = a & (u <= 127), s & (u <= 127)
        return float((a & s).sum() / max(1, (a | s).sum()))
    from concurrent.futures import ThreadPoolExecutor
    ims = list(rec.images.values())
    with ThreadPoolExecutor(8) as ex:
        vals = list(ex.map(one, ims))
    out = {im.name: v for im, v in zip(ims, vals) if v is not None}
    return (float(np.median(list(out.values()))) if out else None), out
