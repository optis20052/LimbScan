"""Where photos agree about a surface (GPU): every spot moved along its normal until the photos that see it show the same.

For each vertex a small patch lying on the surface (bent as the surface is: a flat one leans 0.5-1 mm inwards on a finger)
is looked at in up to VIEWS photos, at a row of heights along the normal; how alike the photos' patches are at a height is the
mean normalised correlation of all pairs of photos, each patch's mean brightness and even slope taken out (light, not skin: it
fits at every height). Runs in ~0.02-0.1 s (a CUDA kernel, compiled once and kept: ircuda.py).
"""
import torch
import torch.nn.functional as tF

import ircuda

VIEWS = 8
_K = {}

# one thread: one spot at one height. The patch's samples in every photo are read side by side and only their sums and products
# kept: the brightness's mean and even slope taken out of them afterwards (1, a and b are orthogonal over the square patch)
SRC = r"""
#define NP (M * (M + 1) / 2)
extern "C" __global__ void scores(const float* V, const float* N, const float* T1, const float* T2, const float* KK, const int* sel,
    const float* w, const float* cam, const float* img, const float* H, float* S, int n, int nh, int W, int Hh, int half, float sp,
    float noise)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * nh) return;
    int i = id / nh, h = id % nh;
    const float *v = V + 3 * i, *nn = N + 3 * i, *t1 = T1 + 3 * i, *t2 = T2 + 3 * i, *kk = KK + 3 * i;
    float hh = H[h], vx = v[0] + hh * nn[0], vy = v[1] + hh * nn[1], vz = v[2] + hh * nn[2];
    // each photo's camera, applied to the patch's centre, its two sides and its normal once
    float O[M][3], A[M][3], B[M][3], Z[M][3], ww[M], fx[M], fy[M], cx[M], cy[M], I0[M];
    const float* im[M];
    int nv = 0;
    for (int j = 0; j < M; j++) {
        float q = w[i * M + j];
        if (q <= 0) continue;
        int s = sel[i * M + j];
        const float* c = cam + 16 * s;
        for (int r = 0; r < 3; r++) {
            const float* R = c + 3 * r;
            O[nv][r] = R[0] * vx + R[1] * vy + R[2] * vz + c[9 + r];
            A[nv][r] = R[0] * t1[0] + R[1] * t1[1] + R[2] * t1[2];
            B[nv][r] = R[0] * t2[0] + R[1] * t2[1] + R[2] * t2[2];
            Z[nv][r] = R[0] * nn[0] + R[1] * nn[1] + R[2] * nn[2];
        }
        fx[nv] = c[12]; fy[nv] = c[13]; cx[nv] = c[14] - 0.5f; cy[nv] = c[15] - 0.5f;
        im[nv] = img + (size_t)s * W * Hh;
        ww[nv++] = q;
    }
    if (nv < 2) { S[id] = -1.0f; return; }
    float s0[M], sa[M], sb[M], x[M], pr[NP];
    for (int j = 0; j < nv; j++) s0[j] = sa[j] = sb[j] = 0;
    for (int j = 0; j < NP; j++) pr[j] = 0;
    float saa = 0;
    int p = (2 * half + 1) * (2 * half + 1);
    for (int e = -1; e < p; e++) {  // (-1: the middle, taken off every sample first: smaller numbers, less rounding)
        float a = e < 0 ? 0 : (e % (2 * half + 1) - half) * sp, b = e < 0 ? 0 : (e / (2 * half + 1) - half) * sp;
        float d = -0.5f * (kk[0] * a * a + 2 * kk[1] * a * b + kk[2] * b * b);
        for (int j = 0; j < nv; j++) {
            float X = O[j][0] + a * A[j][0] + b * B[j][0] + d * Z[j][0], Y = O[j][1] + a * A[j][1] + b * B[j][1] + d * Z[j][1];
            float Zc = O[j][2] + a * A[j][2] + b * B[j][2] + d * Z[j][2];
            float iz = 1.0f / fmaxf(Zc, 1.0f);
            float u = fminf(fmaxf(X * iz * fx[j] + cx[j], 0.0f), W - 1.0f), t = fminf(fmaxf(Y * iz * fy[j] + cy[j], 0.0f), Hh - 1.0f);
            int xi = min((int)u, W - 2), yi = min((int)t, Hh - 2);
            float fu = u - xi, fv = t - yi;
            const float* q = im[j] + (size_t)yi * W + xi;
            float r0 = q[0] + fu * (q[1] - q[0]), r1 = q[W] + fu * (q[W + 1] - q[W]);
            x[j] = r0 + fv * (r1 - r0);
        }
        if (e < 0) { for (int j = 0; j < nv; j++) I0[j] = x[j]; continue; }
        saa += a * a;
        int k = 0;
        for (int j = 0; j < nv; j++) {
            float y = x[j] -= I0[j];
            s0[j] += y; sa[j] += y * a; sb[j] += y * b;
            for (int l = 0; l <= j; l++) pr[k++] += y * x[l];
        }
    }
    float ip = 1.0f / p, is = 1.0f / saa, nrm[M], num = 0, sw = 0, sw2 = 0;
    int k = 0;
    for (int j = 0; j < nv; j++) {
        for (int l = 0; l <= j; l++, k++) {
            float c = pr[k] - s0[j] * s0[l] * ip - (sa[j] * sa[l] + sb[j] * sb[l]) * is;
            if (l == j) nrm[j] = 1.0f / sqrtf(fmaxf(c, 0.0f) + p * noise * noise);
            pr[k] = c;
        }
        sw += ww[j]; sw2 += ww[j] * ww[j];
    }
    k = 0;
    for (int j = 0; j < nv; j++) for (int l = 0; l <= j; l++, k++) if (l < j) num += 2 * pr[k] * nrm[j] * nrm[l] * ww[j] * ww[l];
    S[id] = num / fmaxf(sw * sw - sw2, 1e-6f);
}
"""


def curvature(V, F, N):
    """The surface's bend at each vertex: (t1, t2, (k11, k12, k22)) with height ~ -(k11 a^2 + 2 k12 a b + k22 b^2) / 2 over
    the tangent plane (Rusinkiewicz 2004: from how the normals turn along each face's edges, averaged at the vertices)."""
    ax = torch.where(N[:, :1].abs() < 0.9, torch.tensor([[1.0, 0, 0]], device=V.device), torch.tensor([[0, 1.0, 0]], device=V.device))
    t1 = tF.normalize(torch.cross(N, ax, dim=1), dim=1)
    t2 = torch.cross(N, t1, dim=1)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e = torch.stack([C - B, A - C, B - A], 1)  # (f, 3 edges, 3)
    n = N[F]
    dn = torch.stack([n[:, 2] - n[:, 1], n[:, 0] - n[:, 2], n[:, 1] - n[:, 0]], 1)
    fn = torch.cross(B - A, C - A, dim=1)
    ar = fn.norm(dim=1)
    out = torch.zeros(len(V), 3, device=V.device)
    ws = torch.zeros(len(V), device=V.device)
    # the face's own form, solved in each corner's tangent frame at once: dn . t = S (e . t)
    for k in range(3):
        v = F[:, k]
        a, b = (e * t1[v][:, None]).sum(-1), (e * t2[v][:, None]).sum(-1)
        p, q = (dn * t1[v][:, None]).sum(-1), (dn * t2[v][:, None]).sum(-1)
        # least squares of [a b 0; 0 a b] [k11 k12 k22] = [p; q] over the three edges
        saa, sbb, sab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
        M = torch.stack([torch.stack([saa, sab, torch.zeros_like(saa)], 1), torch.stack([sab, saa + sbb, sab], 1),
                         torch.stack([torch.zeros_like(saa), sab, sbb], 1)], 1)
        r = torch.stack([(a * p).sum(1), (b * p + a * q).sum(1), (b * q).sum(1)], 1)
        s = torch.linalg.solve(M + 1e-6 * (saa + sbb)[:, None, None] * torch.eye(3, device=V.device) + 1e-12 * torch.eye(3, device=V.device), r)
        out.index_add_(0, v, s * ar[:, None])
        ws.index_add_(0, v, ar)
    return t1, t2, out / ws.clamp(min=1e-9)[:, None]


def covered(zb, z, cos, x, y, r, mm, tol):
    """Whether something nearer hides a part of the patch (r pixels to each side, mm a pixel) around pixels x, y of every photo:
    that photo shows a neighbouring finger there, not this skin (its edge dug 2 mm into the finger behind, 22 Dec). zb: the
    surface's depth pictures, z the spots' own depth, cos how straight they are seen (a slope is nearer on one side by itself)."""
    near = -tF.max_pool2d(-zb[:, None], 2 * r + 1, 1, r)[:, 0]
    c = cos.clamp(min=0.2)
    return near[torch.arange(len(zb), device=zb.device)[:, None], y, x] < z - tol - r * mm * torch.sqrt(1 - c * c) / c


@torch.no_grad()
def search(vw, V, N, bend, zb, heights, spacing, half=3, views=VIEWS, min_cos=0.45, tol=1.5, noise=0.002, whole=False):
    """S (n, heights): how alike the photos see each vertex's patch at every height (mm, + outwards; -1 where fewer than two
    see it); m: how many photos. vw: the photos at one size (irform.Level), N the normals, bend: curvature's, zb: the surface's
    depth in every photo, spacing: mm between the patch's samples ((2 half + 1) squared of them), noise: the pictures' own
    (0..1), whole: only photos that see the whole patch (covered)."""
    Xc, uv = vw.cam(V)
    pix = uv.floor().long()
    ins = (pix[..., 0] >= 0) & (pix[..., 0] < vw.W) & (pix[..., 1] >= 0) & (pix[..., 1] < vw.H)
    px, py = pix[..., 0].clamp(0, vw.W - 1), pix[..., 1].clamp(0, vw.H - 1)
    ar = torch.arange(vw.n, device=V.device)[:, None]
    cos = (tF.normalize(vw.C[:, None] - V[None], dim=-1) * N[None]).sum(-1)
    vis = ins & (Xc[..., 2] < zb[ar, py, px] + tol) & (vw.inner[ar, py, px] > 0.5) & (vw.valid[ar, py, px] > 0) & (cos > min_cos)
    if whole:
        vis &= ~covered(zb, Xc[..., 2], cos, px, py, round(half * spacing / vw.mm), vw.mm, tol)
    w = torch.where(vis, cos * vw.sharp[:, None], torch.zeros_like(cos))
    w, sel = w.topk(min(views, vw.n), dim=0)  # (photos, n): the ones that see it best
    w, sel = w.T.contiguous(), sel.T.int().contiguous()
    m = sel.shape[1]
    if m not in _K:
        _K[m] = ircuda.Kernels(SRC, M=m)
    H = torch.as_tensor(heights, device=V.device, dtype=torch.float32)
    cam = torch.cat([vw.R.reshape(vw.n, 9), vw.t, vw.f, vw.c], 1).contiguous()
    n, S = len(V), torch.empty(len(V), len(H), device=V.device)
    t1, t2, kk = (x.contiguous() for x in bend)
    _K[m]('scores', n * len(H), V.contiguous(), N.contiguous(), t1, t2, kk, sel, w, cam, vw.gray[:, 0].contiguous(), H, S, n,
          len(H), vw.W, vw.H, int(half), float(spacing), float(noise))
    return S, (w > 0).sum(1)
