"""Matches between photos taken far apart (40-60 degrees), on the limb only, with RoMa (dense learned matcher, MIT
licence; DINOv2 backbone, Apache 2.0). SIFT stops matching skin beyond ~30 degrees between photos (the scans' own
databases: 5-14 % of pairs at 30-40 degrees, none beyond 50), and a few-photo capture spaces them ~45 degrees.
RoMa on held-out scans: 1500-3700 limb matches per pair 40-60 degrees apart, 76-96 % within 3 px of the full
scan's cameras (median 0.4-1 px). At ~90 degrees it is unreliable, so only neighbouring photos are matched.

Each photo is cropped around its limb cut-out first (the matcher spends its resolution on the limb). Kept per
pair: the dense warp both ways on a 288 x 288 grid of each crop, so the same skin point can be followed from one
photo through its neighbours on both sides (3-photo tracks: they tie the camera distances together, fvba.py).

Runs in the `limbmatch` image (limbgpu + romatch).
"""
import cv2
import numpy as np

_MODEL = None
GRID = 288  # warp grid kept per crop (RoMa works at 864: every 3rd)


def model(device='cuda'):
    global _MODEL
    if _MODEL is None:
        from romatch import roma_outdoor
        _MODEL = roma_outdoor(device=device, coarse_res=560, upsample_res=(864, 864), use_custom_corr=False)
    return _MODEL


def crop_box(mask, margin=0.12, min_side=200):
    """Square box around the limb cut-out (x0, y0, x1, y1), clipped to the photo."""
    ys, xs = np.nonzero(mask > 127)
    h, w = mask.shape
    if len(xs) < 100:
        return 0, 0, w, h
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    s = max(x1 - x0, y1 - y0, min_side)
    m = int(margin * s)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = s / 2 + m  # square crop (the matcher works on squares)
    return (int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half)))


def grid_pixels(box, n=GRID):
    """Full-photo pixel coordinates (n, n, 2) of the warp grid's cells in a crop box."""
    x0, y0, x1, y1 = box
    u = x0 + (np.arange(n) + 0.5) / n * (x1 - x0)
    v = y0 + (np.arange(n) + 0.5) / n * (y1 - y0)
    return np.stack(np.meshgrid(u, v), -1)


BG_GREY = 'auto'  # the background outside the (dilated) limb cut-out greyed out before matching: True, False, or
                  # 'auto' (both, per pair the one with more consistent limb matches: on 22 held-out scans at 6
                  # photos greying rescued 3 pairs with no limb matches and lost 2 others)


def _grey_background(img, mask, grow=0.04):
    """The photo with everything outside the limb cut-out (grown by `grow` of the limb's size) a flat grey: the
    background is static in the room while the arm moves, and RoMa's certainty went to the background on hard pairs
    (a mall, a bed: no limb matches left)."""
    ys, xs = np.nonzero(mask > 127)
    if len(xs) < 100:
        return img
    r = max(3, int(grow * max(np.ptp(xs), np.ptp(ys))))
    m = cv2.dilate((mask > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), r / 3)[..., None]
    return (img * m + 128.0 * (1 - m)).astype(np.uint8)


def _warp_pair(img_a, img_b, ba, bb):
    import torch
    from PIL import Image
    ca = img_a[ba[1]:ba[3], ba[0]:ba[2], ::-1]
    cb = img_b[bb[1]:bb[3], bb[0]:bb[2], ::-1]
    with torch.no_grad():
        warp, cert = model().match(Image.fromarray(np.ascontiguousarray(ca)), Image.fromarray(np.ascontiguousarray(cb)),
                                   device='cuda')
    warp, cert = warp.float().cpu().numpy(), cert.float().cpu().numpy()
    if warp.ndim == 4:  # romatch always returns a batch of one
        warp, cert = warp[0], cert[0]
    H, W2 = cert.shape
    W = W2 // 2
    s = H // GRID
    ab = warp[s // 2::s, s // 2:W:s, 2:4][:GRID, :GRID]  # A cells -> B (normalised)
    baw = warp[s // 2::s, W + s // 2::s, 0:2][:GRID, :GRID]  # B cells -> A
    c_a = cert[s // 2::s, s // 2:W:s][:GRID, :GRID]
    c_b = cert[s // 2::s, W + s // 2::s][:GRID, :GRID]

    def to_px(nrm, box):
        x0, y0, x1, y1 = box
        return np.stack([x0 + (nrm[..., 0] + 1) / 2 * (x1 - x0), y0 + (nrm[..., 1] + 1) / 2 * (y1 - y0)], -1)
    return {'box_a': np.array(ba), 'box_b': np.array(bb), 'ab': to_px(ab, bb).astype(np.float32),
            'ba': to_px(baw, ba).astype(np.float32), 'c_a': c_a.astype(np.float16), 'c_b': c_b.astype(np.float16)}


def limb_score(r, mask_a, mask_b, cert_min=0.05, fb_px=1.5):
    """Cells of A's limb whose match lands on B's limb and comes back within fb_px of the matcher's pixels (the
    same test as fvba's tracks)."""
    g = grid_pixels(r['box_a']).reshape(-1, 2)
    ia = _on(mask_a, g)
    g, q, c = g[ia], r['ab'].reshape(-1, 2)[ia], r['c_a'].astype(np.float32).ravel()[ia]
    back = sample_warp(r['ba'], r['box_b'], q)
    side = max(r['box_a'][2] - r['box_a'][0], r['box_b'][2] - r['box_b'][0])
    with np.errstate(invalid='ignore'):
        ok = (c > cert_min) & (np.linalg.norm(back - g, axis=1) < fb_px * max(1.0, side / 864.0)) & _on(mask_b, q)
    return int(ok.sum())


def _on(mask, p):
    h, w = mask.shape
    u, v = np.round(p[:, 0]), np.round(p[:, 1])
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    out = np.zeros(len(p), bool)
    out[ok] = mask[v[ok].astype(int), u[ok].astype(int)] > 127
    return out


def match_pair(img_a, img_b, mask_a, mask_b):
    """Dense limb matches of two photos: dict with the crop boxes, the warp A->B and B->A as full-photo pixel
    coordinates on each crop's GRID x GRID cells, and the certainty of each."""
    ba, bb = crop_box(mask_a), crop_box(mask_b)
    if BG_GREY is True:
        return _warp_pair(_grey_background(img_a, mask_a), _grey_background(img_b, mask_b), ba, bb)
    r = _warp_pair(img_a, img_b, ba, bb)
    if BG_GREY == 'auto':
        r2 = _warp_pair(_grey_background(img_a, mask_a), _grey_background(img_b, mask_b), ba, bb)
        if limb_score(r2, mask_a, mask_b) > limb_score(r, mask_a, mask_b):
            r = r2
    return r


def sample_warp(field, box, p, n=GRID):
    """Bilinear lookup of a per-cell field (n, n[, C]) of a crop at full-photo pixels p (m, 2); NaN outside."""
    x0, y0, x1, y1 = box
    gx = (p[:, 0] - x0) / (x1 - x0) * n - 0.5
    gy = (p[:, 1] - y0) / (y1 - y0) * n - 0.5
    f = field.astype(np.float32)
    if f.ndim == 2:
        f = f[..., None]
    # as a (rows, 512) map: cv2.remap takes at most 32767 rows or columns (a large cut-out has more cells)
    m, w = len(gx), 512
    rows = max(1, -(-m // w))
    mx = np.zeros(rows * w, np.float32)
    my = np.zeros(rows * w, np.float32)
    mx[:m], my[:m] = gx, gy
    mx, my = mx.reshape(rows, w), my.reshape(rows, w)
    out = np.stack([cv2.remap(np.ascontiguousarray(f[..., c]), mx, my, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE).reshape(-1)[:m]
                    for c in range(f.shape[-1])], -1)
    inside = (gx >= 0) & (gy >= 0) & (gx <= n - 1) & (gy <= n - 1)
    out[~inside] = np.nan
    return out


def sampson(pa, pb, Ka, Ra, ta, Kb, Rb, tb):
    """Sampson distance (px) of matches under known cameras (world -> camera R, t)."""
    R = Rb @ Ra.T
    t = tb - R @ ta
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(Kb).T @ tx @ R @ np.linalg.inv(Ka)
    xa = np.c_[pa, np.ones(len(pa))]
    xb = np.c_[pb, np.ones(len(pb))]
    Fx = xa @ F.T
    Ftx = xb @ F
    num = np.sum(xb * Fx, 1) ** 2
    den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


def match_views(images, masks, log=print):
    """images, masks: lists in walk order (around the arm). Every neighbouring pair: {(a, a+1): match_pair(...)}."""
    out = {}
    for a in range(len(images) - 1):
        out[(a, a + 1)] = match_pair(images[a], images[a + 1], masks[a], masks[a + 1])
        log(f'[match] photos {a}-{a + 1}: certain cells {float((out[(a, a + 1)]["c_a"] > 0.5).mean()):.2f}')
    return out


def save(path, names, res):
    kw = {'names': np.array(names)}
    for (a, b), r in res.items():
        for k, v in r.items():
            kw[f'{k}_{a}_{b}'] = v
    np.savez_compressed(path, **kw)


def load(path):
    """(names, {(a, b): dict})"""
    z = np.load(path)
    names = [str(n) for n in z['names']]
    res = {}
    for k in z.files:
        if k.startswith('ab_'):
            _, a, b = k.split('_')
            a, b = int(a), int(b)
            res[(a, b)] = {f: z[f'{f}_{a}_{b}'] for f in ('box_a', 'box_b', 'ab', 'ba', 'c_a', 'c_b')}
    return names, res


def main(argv):
    """python fvmatch.py <image_dir> <mask_dir> <out.npz> <name> <name> ...   (names in walk order)
       python fvmatch.py --eval <data_dir> <scans_dir> <out_dir> k=6 [scans=...]: the photos fveval would pick"""
    from pathlib import Path
    if argv[0] == '--eval':
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        import fvnet as F
        data, scans, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
        kv = dict(a.split('=', 1) for a in argv[4:])
        ks = [int(k) for k in kv.get('k', '6').split(',')]
        global BG_GREY
        BG_GREY = {'1': True, '0': False}.get(kv.get('grey', 'auto'), 'auto')
        want = set(kv['scans'].split(',')) if 'scans' in kv else None
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted(data.glob('*.npz')):
            if want and f.stem not in want:
                continue
            s = F.ScanData(f, gt_grid=False)
            for k in ks:
                o = out / f'{s.name}_k{k}.npz'
                if o.exists():
                    continue
                idx = F.pick_views(s, k)
                idx = idx[np.argsort(F.azimuths(s, idx))]
                names = [s.names[i] for i in idx]
                imgs = [cv2.imread(str(scans / s.name / 'images' / n)) for n in names]
                msk = [cv2.imread(str(scans / s.name / 'colmap' / 'mask_mvs' / (n[:-4] + '.png')), 0) for n in names]
                save(o, names, match_views(imgs, msk, log=lambda *a: None))
                print(f'{s.name} k={k}: matched', flush=True)
        return
    image_dir, mask_dir, out, names = argv[0], argv[1], argv[2], argv[3:]
    imgs = [cv2.imread(str(Path(image_dir) / n)) for n in names]
    msk = [cv2.imread(str(Path(mask_dir) / (Path(n).stem + '.png')), 0) for n in names]
    save(out, names, match_views(imgs, msk))


if __name__ == '__main__':
    import sys
    main(sys.argv[1:])
