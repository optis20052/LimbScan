"""Few-photo limb shape: what the limb looks like between a handful of outlines, learned from full scans (GPU, torch).

With 4-8 photos the outlines alone give a polygon around every cross-section (each photo touches the limb along two
lines): +3.4 % girth with 5 photos of a round wrist, more where the photos bunch up. A small 3D network looks at the
outline evidence around each point and says how far inside the limb's real surface lies: it was trained on the
scans made with 50-70 photos (their final surface is the answer, a few of their photos the question).

Inputs per grid point, from the K photos (permutation-invariant, so any K works):
  - for each photo, the point's signed distance to the limb's outline (mm across the line of sight, + outside),
  - aggregated: largest (= the outline hull), second largest, mean and smallest over the photos that see it,
    the share of photos that see it and the share that see it inside the limb,
  - the point's place along the arm (mm from the wrist), so the hand and the forearm can differ.
Output: signed distance to the limb's surface (mm, + outside), as a correction of the outline hull's.

Runs in the `limbgpu` image (PyTorch). Self-contained: no pycolmap here (fvexport.py writes the inputs).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF

DOWN = 4          # outline fields are stored at 1/4 of the photo size, values in full-size pixels
TRUNC = 12.0      # mm: the signed distance is learned within +-TRUNC of the surface
VOXEL = 1.5       # mm
N_IN = 8
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------------------------------------------------------ data

class ScanData:
    """One exported scan (fvexport.py) on the GPU."""

    def __init__(self, path, device=dev, gt_grid=True):
        z = np.load(path, allow_pickle=False)
        self.name = str(z['name'])
        self.title = str(z['title'])
        self.names = [str(n) for n in z['names']]
        self.K = torch.tensor(z['K'], device=device)
        self.R = torch.tensor(z['R'], device=device)
        self.t = torch.tensor(z['t'], device=device)
        self.field = torch.tensor(z['field'], device=device)  # (N, H, W) half
        self.hw = torch.tensor(z['field_hw'], device=device)
        self.bad = np.asarray(z['bad'])
        self.R_ar = np.asarray(z['R_ar'])
        self.C_ar = np.asarray(z['C_ar'])
        self.t_ms = np.asarray(z['t_ms'])
        self.lm2d = np.asarray(z['lm2d'])
        self.full_wh = np.asarray(z['full_wh'])[0]
        self.V = np.asarray(z['V'])
        self.F = np.asarray(z['Fc'])
        self.centreline = np.asarray(z['centreline'])
        self.wrist_s = float(z['wrist_s'])
        self.hand_s = float(z['hand_s'])
        self.arm_a, self.arm_b, self.arm_wrist = (np.asarray(z[k], float) for k in ('arm_a', 'arm_b', 'arm_wrist'))
        self.device = device
        self.frame = canonical_frame(self)
        self.gt = None
        if gt_grid:
            self.gt = GTGrid(self.V, self.F, self.frame, device=device)

    @property
    def n(self):
        return len(self.names)

    def centres(self):
        return np.array([-(R.T @ t) for R, t in zip(self.R.cpu().numpy(), self.t.cpu().numpy())])


def canonical_frame(s):
    """(origin, 3x3 rows = axes) of the arm: origin at the wrist, x from the wrist towards the elbow, y/z across.
    From the hand landmarks triangulated in the model; failing that, the centreline."""
    if np.isfinite(s.arm_wrist).all() and np.isfinite(s.arm_a).all():
        o = s.arm_wrist
        x = s.arm_a - s.arm_b
    else:
        cl = s.centreline
        o = cl[np.argmin(np.abs(np.r_[0, np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))] - s.wrist_s))]
        x = cl[-1] - cl[0]
    x = x / np.linalg.norm(x)
    # y: the mean direction to the cameras, across the arm (the side the photos were taken from)
    C = s.centres() - o
    c = C.mean(0)
    y = c - (c @ x) * x
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(x, [0, 0, 1.0])
    y /= np.linalg.norm(y)
    zz = np.cross(x, y)
    return np.asarray(o, float), np.stack([x, y, zz])


def frame_from_axis(wrist, toward_elbow, cams):
    x = np.asarray(toward_elbow, float)
    x /= np.linalg.norm(x)
    c = np.asarray(cams, float).mean(0) - wrist
    y = c - (c @ x) * x
    y /= np.linalg.norm(y)
    return np.asarray(wrist, float), np.stack([x, y, np.cross(x, y)])


class GTGrid:
    """The ground-truth surface's signed distance (mm, + outside) on a 1.5 mm grid in the arm frame, for sampling
    at any point (trilinear)."""

    def __init__(self, V, F, frame, lo=(-260.0, -110.0, -110.0), hi=(240.0, 110.0, 110.0), voxel=1.5, device=dev):
        import open3d as o3d
        o, A = frame
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)
        n = np.round((self.hi - self.lo) / voxel).astype(int) + 1
        self.voxel = voxel
        g = [self.lo[i] + voxel * np.arange(n[i]) for i in range(3)]
        P = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
        W = P @ A + o  # arm frame -> model
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(V.astype(np.float32)),
                                                     o3d.core.Tensor(F.astype(np.int32))))
        d = np.empty(len(W), np.float32)
        for c0 in range(0, len(W), 4_000_000):
            d[c0:c0 + 4_000_000] = sc.compute_signed_distance(o3d.core.Tensor(W[c0:c0 + 4_000_000].astype(np.float32))).numpy()
        self.sdf = torch.tensor(np.clip(d, -40, 40).reshape(n).astype(np.float16), device=device)
        self.n = n
        self.frame = frame
        self.device = device

    def sample(self, Pa):
        """Pa: (..., 3) points in the arm frame (torch) -> sdf (...). Outside the grid: +40."""
        sh = Pa.shape[:-1]
        q = (Pa.reshape(-1, 3) - torch.tensor(self.lo, device=Pa.device, dtype=Pa.dtype)) / \
            torch.tensor((self.hi - self.lo), device=Pa.device, dtype=Pa.dtype) * 2 - 1
        # grid_sample's (x, y, z) index (W, H, D) = our (k, j, i)
        g = q[:, [2, 1, 0]].view(1, 1, 1, -1, 3)
        v = tF.grid_sample(self.sdf[None, None].float(), g, mode='bilinear', padding_mode='border', align_corners=True)
        v = v.view(sh)
        out = (q.abs() > 1).any(-1).view(sh)
        return torch.where(out, torch.full_like(v, 40.0), v)


# ------------------------------------------------------------------------------------------------ features

def view_distances(P, K, R, t, field, hw):
    """Signed distance (mm across the line of sight, + outside the outline) of world points P (M, 3) in each view;
    NaN where the view does not see the point (behind, out of the photo). Returns (V, M)."""
    Xc = torch.einsum('vij,mj->vmi', R, P) + t[:, None, :]
    z = Xc[..., 2]
    f = K[:, 0, 0]
    u = K[:, 0, 0, None] * Xc[..., 0] / z.clamp(min=1.0) + K[:, 0, 2, None]
    v = K[:, 1, 1, None] * Xc[..., 1] / z.clamp(min=1.0) + K[:, 1, 2, None]
    H, W = field.shape[1:]
    h, w = hw[:, 0, None].float(), hw[:, 1, None].float()
    ok = (z > 30) & (u > 1) & (v > 1) & (u < w - 1) & (v < h - 1)
    g = torch.stack([u / W * 2 - 1, v / H * 2 - 1], -1)[:, :, None, :]  # (V, M, 1, 2)
    s = tF.grid_sample(field[:, None].float(), g, mode='bilinear', padding_mode='border', align_corners=False)[:, 0, :, 0]
    mm = s * z / (f[:, None] * DOWN)
    return torch.where(ok, mm, torch.full_like(mm, float('nan')))


def aggregate(d, x_along):
    """Per-point input channels from the per-view distances d (V, M) and the place along the arm (M,)."""
    V = d.shape[0]
    seen = ~torch.isnan(d)
    ns = seen.sum(0).float()
    neg = torch.full_like(d, -1e4)
    dm = torch.where(seen, d, neg)
    top2 = torch.topk(dm, min(2, V), dim=0).values
    mx = top2[0]
    mx2 = top2[1] if V > 1 else mx
    mn = torch.where(seen, d, torch.full_like(d, 1e4)).min(0).values
    mean = torch.where(seen, d, torch.zeros_like(d)).sum(0) / ns.clamp(min=1)
    inside = (seen & (d < 0)).sum(0).float()
    none = ns < 1
    c = lambda a: torch.where(none, torch.zeros_like(a), a.clamp(-40, 40) / 20.0)  # noqa: E731
    one = ns < 2
    return torch.stack([
        c(mx), torch.where(one, c(mx), c(mx2)), c(mean), c(mn),
        ns / V, inside / ns.clamp(min=1), none.float(), x_along / 100.0,
    ], 0)


def hull_sdf(d):
    """The outline hull's distance (mm, + outside): the largest per-view distance; +40 where < 2 photos see it."""
    seen = ~torch.isnan(d)
    mx = torch.where(seen, d, torch.full_like(d, -1e4)).max(0).values
    return torch.where(seen.sum(0) >= 2, mx.clamp(-40, 40), torch.full_like(mx, 40.0))


def grid_points(frame, lo, n, voxel, rot=None, shift=None, device=dev):
    """World points of an n[0] x n[1] x n[2] grid starting at lo (arm frame, mm), optionally rotated about the arm
    axis by `rot` (3x3 applied in the arm frame) and shifted. Returns (world (M, 3), arm-frame (M, 3))."""
    o, A = frame
    g = [torch.arange(n[i], device=device, dtype=torch.float32) * voxel + float(lo[i]) for i in range(3)]
    Pa = torch.stack(torch.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
    Pq = Pa
    if rot is not None:
        Pq = Pq @ torch.tensor(rot, device=device, dtype=torch.float32).T
    if shift is not None:
        Pq = Pq + torch.tensor(shift, device=device, dtype=torch.float32)
    W = Pq @ torch.tensor(A, device=device, dtype=torch.float32) + torch.tensor(o, device=device, dtype=torch.float32)
    return W, Pq


def features(scan_or_views, idx, P, Pa, pose_noise=None):
    """(channels (C, M), hull sdf (M,)) for world points P with arm-frame points Pa, from the views idx."""
    s = scan_or_views
    K, R, t = s.K[idx], s.R[idx], s.t[idx]
    if pose_noise is not None:
        dR, dt = pose_noise
        R = dR @ R
        t = t + dt
    d = view_distances(P, K, R, t, s.field[idx], s.hw[idx])
    return aggregate(d, Pa[:, 0]), hull_sdf(d)


# ------------------------------------------------------------------------------------------------ network

def _gn(c):
    return nn.GroupNorm(min(8, c // 4), c)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c1 = nn.Conv3d(a, b, 3, padding=1)
        self.n1 = _gn(b)
        self.c2 = nn.Conv3d(b, b, 3, padding=1)
        self.n2 = _gn(b)
        self.skip = nn.Conv3d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        y = tF.silu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return tF.silu(y + self.skip(x))


class FewViewNet(nn.Module):
    """3D U-Net (4 levels): input channels -> correction of the outline hull's distance (mm)."""

    def __init__(self, cin=N_IN, w=(24, 48, 96, 160)):
        super().__init__()
        self.enc = nn.ModuleList()
        a = cin
        for b in w:
            self.enc.append(Block(a, b))
            a = b
        self.mid = Block(w[-1], w[-1])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(w) - 1, 0, -1):
            self.up.append(nn.ConvTranspose3d(w[i], w[i - 1], 2, stride=2))
            self.dec.append(Block(2 * w[i - 1], w[i - 1]))
        self.out = nn.Conv3d(w[0], 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = tF.max_pool3d(x, 2)
        x = self.mid(x)
        for u, d in zip(self.up, self.dec):
            x = u(x)
            s = skips.pop()
            x = d(torch.cat([x, s], 1))
        return self.out(x)[:, 0]


GROW = 20.0       # mm: how far the surface may lie outside the outline hull (8 mm cut 1 mm off the wrist girths)
# mm from the wrist towards the elbow: the correction fades out between these, the outline hull alone beyond. Held-out
# scans, 8 photos (median girth error from the hand to +100 mm): the hull is +2 mm all along; the network is -4..-1 up
# to +60, then shrinks the forearm (-7 at +100, -22 with size augmentation), where training has little of it
TAPER = (30.0, 70.0)


def correction(net, chans, shape):
    """The network's correction of the outline hull's distance (mm) on a grid (1, *shape), faded out up the forearm
    (TAPER)."""
    x = chans.view(1, chans.shape[0], *shape)
    corr = net(x) * 4.0
    if TAPER:
        xa = x[:, 7] * 100.0  # place along the arm (aggregate's last channel), mm
        corr = corr * ((TAPER[1] - xa) / (TAPER[1] - TAPER[0])).clamp(0.0, 1.0)
    return corr


def combine(raw, corr):
    """Signed distance from the hull's (raw, untruncated) and the correction. The limb cannot stick out of its
    outlines by more than GROW: where the hull is further away, or fewer than two photos see the point (no training
    signal there), the surface is kept out."""
    return torch.maximum(raw.clamp(-TRUNC, TRUNC) + corr, raw - GROW)  # raw: 40 where < 2 photos see the point


def predict_sdf(net, chans, hull, shape):
    """The network's signed distance (mm) on a grid: the hull's (truncated) plus the learned correction."""
    return combine(hull.view(1, *shape), correction(net, chans, shape))


# ------------------------------------------------------------------------------------------------ views

def azimuths(scan, idx=None):
    """Each camera's angle (degrees) around the arm axis, unwrapped along the capture order (the walk can pass
    +-180 degrees), 0 near the mean camera direction."""
    o, A = scan.frame
    C = (scan.centres() - o) @ A.T
    a = np.degrees(np.unwrap(np.arctan2(C[:, 2], C[:, 1])))  # (photos are named in capture order)
    a -= 360.0 * np.round(np.median(a) / 360.0)
    return a if idx is None else a[idx]


def pick_views(scan, k, rng=None, jitter=0.0, skip_bad=True):
    """k photos spread evenly over the walk's angles around the arm (what a guided few-photo capture asks for).
    jitter: random offset of each target as a share of the spacing."""
    a = azimuths(scan)
    ok = np.where(~scan.bad)[0] if skip_bad and (~scan.bad).sum() >= k else np.arange(scan.n)
    lo, hi = np.percentile(a[ok], 1), np.percentile(a[ok], 99)
    tg = np.linspace(lo, hi, k)
    if rng is not None and jitter > 0:
        tg = tg + rng.uniform(-jitter, jitter, k) * (hi - lo) / max(k - 1, 1)
    out = []
    for g in tg:
        cand = np.array([i for i in ok if i not in out])
        out.append(int(cand[int(np.argmin(np.abs(a[cand] - g)))]))
    return np.array(sorted(out))


def random_pose_noise(k, rot_deg, trans_mm, rng, device=dev):
    """Small rigid errors of each camera (what pose estimation from a few photos leaves)."""
    from scipy.spatial.transform import Rotation as Ro
    dR = Ro.from_rotvec(rng.normal(0, 1, (k, 3)) * math.radians(rot_deg) / math.sqrt(3)).as_matrix()
    dt = rng.normal(0, 1, (k, 3)) * trans_mm / math.sqrt(3)
    return (torch.tensor(dR, device=device, dtype=torch.float32), torch.tensor(dt, device=device, dtype=torch.float32))
