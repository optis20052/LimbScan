"""A finished scan as one .npz for the few-photo shape network (limbscan/fvnet.py): every photo's limb outline as a
signed distance field, its camera (metric model, mm), the phone's own AR pose, the hand landmarks, and the scan's
final surface as the ground truth.

The network learns, from full scans, what the limb looks like between a few outlines: give it 4-8 of a scan's
photos and the answer is the surface all 50-70 photos made.

Usage: python -m limbscan.fvexport <scan_dir> <out.npz>
       python -m limbscan.fvexport --all <scans_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

DOWN = 4  # outline fields stored at a quarter of the photo size (values stay in full-size pixels)


def outline_field(mask, down=DOWN):
    """Signed distance to the outline in full-size pixels (positive outside the limb), averaged down by `down`
    (averaging keeps the edge's sub-pixel place, unlike sampling)."""
    m = (mask > 127).astype(np.uint8)
    out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    ins = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    f = out - ins  # (zero between the last limb pixel and the first background one)
    h, w = m.shape
    f = cv2.resize(f, (w // down, h // down), interpolation=cv2.INTER_AREA)
    return np.clip(f, -2000, 2000).astype(np.float16)


def field_K(K, down=DOWN):
    """Intrinsics of the stored field (continuous pixel coordinates, pixel centres at +0.5 as in COLMAP)."""
    Kd = K.copy()
    Kd[:2] /= down
    return Kd


def export(scan, out, model=None):
    import pycolmap
    import trimesh
    from .arscale import ar_pose
    scan = Path(scan)
    rec = pycolmap.Reconstruction(str(model or scan / 'colmap' / 'metric'))
    mask_dir = scan / 'colmap' / 'mask_mvs'
    bad_f = scan / 'colmap' / 'bad_masks.json'
    bad = set(json.loads(bad_f.read_text())) if bad_f.exists() else set()
    metas = json.loads((scan / 'ar_meta.json').read_text()) if (scan / 'ar_meta.json').exists() else {}
    lmf = scan / 'hand_landmarks.json'
    dets = json.loads(lmf.read_text()) if lmf.exists() else {}
    names, Ks, Rs, ts, fields, flags, Ra, Ca, LM, T = [], [], [], [], [], [], [], [], [], []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        m = cv2.imread(str(mask_dir / (Path(im.name).stem + '.png')), cv2.IMREAD_GRAYSCALE)
        if m is None or (m > 127).sum() < 2000:
            continue
        cam = rec.cameras[im.camera_id]
        p = np.asarray(cam.params, float)
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        if cam.model_name == 'OPENCV' and np.abs(p[4:8]).max() > 0:
            m = cv2.undistort(m, K, p[4:8])
        if m.shape != (cam.height, cam.width):
            s = m.shape[1] / cam.width
            K[:2] *= s
        f = outline_field(m)
        Tcw = im.cam_from_world()
        names.append(im.name)
        Ks.append(field_K(K))
        Rs.append(Tcw.rotation.matrix())
        ts.append(np.asarray(Tcw.translation, float))
        fields.append(f)
        flags.append(im.name in bad)
        meta = metas.get(im.name, {})
        if 'pose' in meta:
            M = ar_pose(meta)
            Ra.append(np.stack([M[:3, 1], M[:3, 0], -M[:3, 2]]))
            Ca.append(M[:3, 3] * 1000.0)
        else:
            Ra.append(np.full((3, 3), np.nan))
            Ca.append(np.full(3, np.nan))
        T.append(float(meta.get('t', np.nan)))
        lm = dets.get(im.name)
        LM.append(np.asarray(lm[:21], float) if lm is not None and len(lm) >= 21 else np.full((21, 2), np.nan))
    if len(names) < 8:
        raise RuntimeError(f'{scan.name}: only {len(names)} usable photos')
    gt = trimesh.load(scan / 'result' / 'limb_surface.ply', process=False)
    if not gt.is_watertight:
        raise RuntimeError(f'{scan.name}: ground-truth surface not watertight')
    meas = json.loads((scan / 'result' / 'measurements.json').read_text())
    cl = np.load(scan / 'result' / 'centreline.npy') if (scan / 'result' / 'centreline.npy').exists() else np.zeros((0, 3))
    arm = {}
    if dets:
        from .handarm import arm_in_model
        try:
            a = arm_in_model(scan / 'colmap' / 'metric', dets, log=lambda *a: None)
            if a is not None:
                arm = {k: np.asarray(a[k], float) for k in ('a', 'b', 'wrist') if k in a}
        except Exception:  # noqa: BLE001
            pass
    hw = np.array([f.shape for f in fields])
    H, W = hw.max(0)
    F = np.full((len(fields), H, W), 2000, np.float16)
    for i, f in enumerate(fields):
        F[i, :f.shape[0], :f.shape[1]] = f
    lmk = meas.get('landmarks', {})
    np.savez_compressed(
        out, names=np.array(names), K=np.array(Ks, np.float32), R=np.array(Rs, np.float32), t=np.array(ts, np.float32),
        field=F, field_hw=hw, bad=np.array(flags), R_ar=np.array(Ra, np.float32), C_ar=np.array(Ca, np.float32),
        t_ms=np.array(T), lm2d=np.array(LM, np.float32), full_wh=np.array([[rec.cameras[1].width, rec.cameras[1].height]]),
        V=np.asarray(gt.vertices, np.float32), Fc=np.asarray(gt.faces, np.int32), centreline=cl.astype(np.float32),
        wrist_s=np.float32(lmk.get('wrist', {}).get('s_mm', np.nan)),
        hand_s=np.float32(lmk.get('hand_max', {}).get('s_mm', np.nan)),
        arm_a=arm.get('a', np.full(3, np.nan)), arm_b=arm.get('b', np.full(3, np.nan)),
        arm_wrist=arm.get('wrist', np.full(3, np.nan)),
        name=scan.name, title=json.loads((scan / 'meta.json').read_text()).get('name', ''))
    return len(names)


def export_all(scans_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in sorted(Path(scans_dir).iterdir()):
        st = d / 'status.json'
        if not st.exists() or json.loads(st.read_text()).get('stage') != 'done':
            continue
        if not ((d / 'colmap' / 'metric').exists() and (d / 'colmap' / 'mask_mvs').exists()
                and (d / 'result' / 'limb_surface.ply').exists()):
            continue
        o = out_dir / f'{d.name}.npz'
        if o.exists():
            continue
        try:
            n = export(d, o)
            print(f'{d.name}: {n} photos', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'{d.name}: skipped ({e})', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--all':
        export_all(sys.argv[2], sys.argv[3])
    else:
        print(export(sys.argv[1], sys.argv[2]), 'photos')
