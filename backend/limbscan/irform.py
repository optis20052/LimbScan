"""The skin from the photos (GPU): the outline model moved, spot by spot along its normal, to where the photos agree.

shape: at every spot a small patch, bent as the surface is, is compared in up to 8 photos at a row of heights (irmatch.py);
how well the photos agree at each height is averaged over the skin around it, and one smooth offset field is solved for that
takes the best heights, the drawn outline against every photo's cut-out, and smoothness together (as DTAM does for depth
maps, Newcombe 2011). After the first two passes every photo is turned and shifted a little until its picture lies on the
others' (the cameras are 0.2-0.5 mm off in the middle, up to 2), then once more finely. Where neither photos nor outlines say
anything the surface is evened out. No light model, no photo normals. 22 Dec, six printed-hand scans against the design: 96 %
of the surface within 1 mm, 98.7 % within 2 (irshape.py before it: 85 / 94 %), the palm 0.7 mm instead of 3.7 (90 % of it), in
~1 s instead of 3-6.

look: from the outline solid, before it is let down onto the stereo surface (hull.limb_hull), how deep below its surface the
photos see the skin where stereo found nothing: bigger patches of smaller photos over 28 mm of depth, pooled and solved for
one smooth depth that meets the stereo's and fades out beyond the last spot of which anything is known. A real palm in the
shade had no stereo at all and stayed up to 18 mm too full (22 Dec); with the stereo of the printed hands' palms taken away
they come out within 0.9 mm all the same (90 %; without: 6 mm).

Usage: python irform.py look <photos folder> <in.npz> <out.npz>
       python irform.py shape <photos folder> <in.npz> <out.npz>        (the folder: irprep.prepare_form's)
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as tF
import nvdiffrast.torch as dr

import irmatch
import irshape
from irrefine import Views, vertex_normals, dev
from irsolve import Mesh

BETAS = (.01, .02, .05, .1, .2, .2)  # how firmly the heights picked and the smooth field are tied, step by step
# level: photo size (0 full, 1 half); down, up, step: the heights (mm); half, px: the patch's samples each way and their distance
# in pixels; base: the surface smoothed that much under the search (its normals); pool: the agreement averaged over the skin;
# stiff: the field's smoothness; mix: share of the next smaller photos' agreement
MIDDLE = dict(level=1, down=4., up=3., step=.7, half=3, base=30., pool=8., stiff=300., mix=0.)
FINE = dict(level=0, down=2.4, up=2.4, step=.4, half=3, base=10., pool=5., stiff=3000., mix=.5)
CONF, FLOOR = 3., .02  # agreement (pooled, above its own mean) that counts: from FLOOR (noise alone) to surely, 1 / CONF above it
HOLD = .01   # what holds a spot where it is when the photos say nothing (noise alone moved a dark palm by 3 mm)
PIN, SOFT = 3., 1.4  # the outlines' weight, a mm of drawn outline; mm off at which one counts half (living arms: they differ by ~1)
NOISE = .002  # the photos' own noise (0..1)
EVEN, KNOWN = 1e4, .3  # how strongly the surface is evened out where nothing is known of it; photos' and outlines' weight from which it is known
SKIN, ROUNDS = 3.5, 30  # mm: skin bends no tighter than this where no photo shows that it does; rounds of easing at most
LOOK = dict(lo=-25., hi=3., step=1., half=5, base=300., pool=3., stiff=30., conf=2., prior=.002)
LEAST, GAIN, DEEP, PHOTOS = .06, .03, 3., 5  # a deep place is believed: agreement, that much better than at the outlines' surface, mm below it, photos
SURE = .3, 3   # agreement and gain with which so many photos are enough (the web beside a thumb is seen by three or four)
RINGS, BETTER = 8, .1  # vertices (~2 mm) such a place may grow beyond its edge, where the photos agree that much better below as well (over
# anything deeper: false pits in palms)
FADE = .01, 60  # a known depth fades out over the skin beside it of which nothing is known: a third left 10 mm on; rounds
EVENED = 1.5  # grid cells (2 mm) over which what the lines looked down say is evened out


class Level(Views):
    """The photos at one size (2^-level), as irshape's and irfused's drawing wants them."""

    def __init__(self, ph, level):
        s, self.n, self.level = 2 ** level, ph.n, level
        avg = (lambda x: x) if s == 1 else (lambda x: tF.avg_pool2d(x, s))
        self.gray = avg(ph.gray[:, None].float() / 32640)
        self.H, self.W = self.gray.shape[2:]
        ok = ph.ok[:, None].float()
        self.valid = (ok if s == 1 else -tF.max_pool2d(-ok, s))[:, 0]
        er = 2 * max(1, 4 >> level) + 1  # (a cut-out's edge pixels are uncertain: 4 px at full size)
        self.inner = -tF.max_pool2d(-avg(ph.mask[:, None].float() / 255), er, 1, er // 2)[:, 0]
        self.edge = avg(ph.edge[:, None].float() / 64)[:, 0] / s  # (px to the cut-out's edge, + outside)
        self.f = torch.stack([ph.K[:, 0, 0], ph.K[:, 1, 1]], 1) / s
        self.c = torch.stack([ph.K[:, 0, 2], ph.K[:, 1, 2]], 1) / s
        self.stand(ph.R, ph.t)
        self.mm = float((self.t.norm(dim=1) / self.f[:, 0]).median())  # a pixel on the limb
        # how sharp each photo is where the limb is, against the sharpest
        k = torch.tensor([[0, 1., 0], [1, -4, 1], [0, 1, 0]], device=dev)[None, None]
        q, m = tF.conv2d(self.gray, k, padding=1)[:, 0] ** 2, self.inner > .5
        r = ((q * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)).sqrt()
        self.sharp = (r / r.max().clamp(min=1e-9)).clamp(.3, 1)

    def stand(self, R, t):
        self.R, self.t, self.C = R, t, -torch.einsum('nji,nj->ni', R, t)


class Photos:
    """A scan's photos on the GPU (irprep.prepare_form's folder), at every size asked for."""

    def __init__(self, d):
        def up(name):
            return torch.from_numpy(np.load(os.path.join(d, name + '.npy'))).to(dev)
        z = np.load(os.path.join(d, 'cams.npz'))
        self.K, self.R0, self.t0 = (torch.tensor(z[k], dtype=torch.float32, device=dev) for k in ('K', 'R', 't'))
        self.gray, self.mask, self.ok, self.edge = up('gray'), up('mask'), up('ok'), up('edge')
        self.n, self.got = len(self.K), {}
        self.stand(self.R0, self.t0)

    def stand(self, R, t):
        """The cameras (all sizes) put there."""
        self.R, self.t = R, t
        for lv in self.got.values():
            lv.stand(R, t)

    def level(self, k):
        if k not in self.got:
            self.got[k] = Level(self, k)
        return self.got[k]


_KEPT = None


def photos(d):
    """The photos in folder d, kept on the GPU from the look to the shape step while the files stay the same."""
    global _KEPT
    key = (str(d), os.stat(os.path.join(d, 'cams.npz')).st_mtime_ns)  # (written last)
    if _KEPT is None or _KEPT[0] != key:
        _KEPT = None
        _KEPT = (key, Photos(d))
    ph = _KEPT[1]
    ph.stand(ph.R0, ph.t0)
    return ph


def _outline(vw, g, V, F, Fi):
    """The surface's own outline as every photo would show it: (photo, y, x, the face's vertices, their weights) of each edge
    pixel - next to an empty one, not where the photo ends or says nothing."""
    clip, _ = irshape.irfused.clip(vw, V) if irshape.FUSED else vw.clip(V)
    rast, _ = dr.rasterize(g, clip, Fi, (vw.H, vw.W))
    tri = rast[..., 3]
    full = (tri > 0).float()[:, None]
    known = -tF.max_pool2d(-tF.pad(vw.valid[:, None], (2, 2, 2, 2)), 5, 1)[:, 0] > 0
    i, y, x = torch.nonzero((tri > 0) & (-tF.max_pool2d(-full, 3, 1, 1)[:, 0] < .5) & known, as_tuple=True)
    u, v = rast[i, y, x, 0], rast[i, y, x, 1]
    return i, y, x, F[tri[i, y, x].long() - 1], torch.stack([u, v, 1 - u - v], 1)


def pins(vw, g, V, F, Fi, N, near=6., soft=SOFT):
    """(h, w): how far (mm along N) the outlines want each vertex moved, and how surely: every pixel of the surface's drawn
    outline lies some way off the photo's cut-out's edge, and the spot of the surface drawn there must move by that much."""
    i, y, x, face, bw = _outline(vw, g, V, F, Fi)
    P = (V[face] * bw[..., None]).sum(1)
    Pn = tF.normalize((N[face] * bw[..., None]).sum(1), dim=1)
    cos = (tF.normalize(vw.C[i] - P, dim=1) * Pn).sum(1).abs()
    mm = ((vw.R[i, 2] * P).sum(1) + vw.t[i, 2]) / vw.f[i, 0]
    d = (vw.edge[i, y, x] + .5) * mm
    h = -d / torch.sqrt((1 - cos * cos).clamp(min=.25))
    w = torch.where((d.abs() < near) & (cos < .7), 1 / (1 + (h / soft) ** 2), torch.zeros_like(h)) * mm
    W, S = torch.zeros(len(V), device=dev), torch.zeros(len(V), device=dev)
    for k in range(3):
        W.index_add_(0, face[:, k], w * bw[:, k])
        S.index_add_(0, face[:, k], w * bw[:, k] * h)
    return S / W.clamp(min=1e-6), W


def _jac(X, f):
    """d(pixel) / d(turn, shift) of the points X in their cameras' frames: (n, 2, 6)."""
    x, y, z = X.unbind(1)
    o, a, b = torch.zeros_like(x), f[:, 0] / z, f[:, 1] / z
    D = torch.stack([torch.stack([a, o, -a * x / z], 1), torch.stack([o, b, -b * y / z], 1)], 1)
    S = torch.stack([torch.stack([o, z, -y], 1), torch.stack([-z, o, x], 1), torch.stack([y, -x, o], 1)], 1)
    return torch.cat([D @ S, D], 2)


def align(ph, vw, g, V, F, iters=3, n=40000, half=3, min_cos=.35, tol=1.5, w_out=.2, log=print):
    """Every photo laid onto the others: with the surface standing still, each camera is turned and shifted a little until its
    picture of the skin's patches lies on what the other photos show there, and its cut-out's edge on the surface's
    (Gauss-Newton; n spots of the surface)."""
    t0 = time.time()
    Fi = F.int().contiguous()
    N = vertex_normals(V, F)
    bend = irmatch.curvature(V, F, N)
    zb = irshape.depth_only(vw, g, V, Fi)
    q = torch.randperm(len(V), device=dev, generator=torch.Generator(dev).manual_seed(0))[:n]
    v, nn = V[q], N[q]
    t1, t2, kk = (b[q] for b in bend)
    ar = torch.arange(vw.n, device=dev)[:, None]
    s = torch.arange(-half, half + 1, device=dev, dtype=torch.float32) * vw.mm
    b, a = torch.meshgrid(s, s, indexing='ij')
    a, b = a.ravel(), b.ravel()
    p = len(a)
    P = v[:, None] + a[None, :, None] * t1[:, None] + b[None, :, None] * t2[:, None] \
        - (.5 * (kk[:, :1] * a * a + 2 * kk[:, 1:2] * a * b + kk[:, 2:] * b * b))[..., None] * nn[:, None]
    Q = torch.stack([torch.ones_like(a) / p ** .5, a / a.norm(), b / b.norm()])  # (an even brightness and slope: light)
    k = torch.tensor([[-1., 0, 1]], device=dev) / 2
    img = torch.cat([vw.gray, tF.conv2d(tF.pad(vw.gray, (1, 1, 0, 0), mode='replicate'), k[None, None]),
                     tF.conv2d(tF.pad(vw.gray, (0, 0, 1, 1), mode='replicate'), k.T[None, None])], 1)[None].permute(0, 2, 1, 3, 4)
    k_skin = 1 / (.017 * max(1.0, n * (2 * half * vw.mm) ** 2 / 1e5))
    R0, T0, fit = vw.R, vw.t, []
    for it in range(iters + 1):
        Xc, uv = vw.cam(v)
        pix = uv.floor().long()
        ins = (pix[..., 0] >= 0) & (pix[..., 0] < vw.W) & (pix[..., 1] >= 0) & (pix[..., 1] < vw.H)
        x, y = pix[..., 0].clamp(0, vw.W - 1), pix[..., 1].clamp(0, vw.H - 1)
        cos = (tF.normalize(vw.C[:, None] - v[None], dim=-1) * nn[None]).sum(-1)
        vis = ins & (Xc[..., 2] < zb[ar, y, x] + tol) & (vw.inner[ar, y, x] > .5) & (vw.valid[ar, y, x] > 0) & (cos > min_cos)
        i, j = torch.nonzero(vis, as_tuple=True)
        Y = torch.einsum('nij,npj->npi', vw.R[i], P[j]) + vw.t[i][:, None]
        U = Y[..., :2] / Y[..., 2:] * vw.f[i][:, None] + vw.c[i][:, None]
        G = torch.stack([2 * U[..., 0] / vw.W - 1, 2 * U[..., 1] / vw.H - 1, ((2 * i.float() + 1) / vw.n - 1)[:, None].expand(-1, p)], -1)
        S = tF.grid_sample(img, G[None, None], mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0]
        S = S - torch.einsum('cki,ij->ckj', torch.einsum('ckp,ip->cki', S, Q), Q)
        S = S / (torch.sqrt((S[0] ** 2).mean(-1, keepdim=True) + NOISE ** 2) * p ** .5)
        A, w = S[0], cos[i, j]  # (each photo's patch; what the others show there: O)
        T = torch.zeros(len(v), p, device=dev).index_add_(0, j, w[:, None] * A)
        num = torch.zeros(len(v), device=dev).index_add_(0, j, torch.ones_like(w))
        O = T[j] - w[:, None] * A
        O = O / O.norm(dim=1, keepdim=True).clamp(min=1e-6)
        ok, c = num[j] >= 3, (O * A).sum(1)
        fit.append((c * ok).sum() / ok.sum().clamp(min=1))
        if it == iters:
            break
        r = O * A.norm(dim=1, keepdim=True) - A
        e = (c.clamp(min=0) ** 2) * ok * w  # (a patch that does not look like the others' says nothing)
        g2 = S[1:].permute(1, 0, 2)
        J = _jac(Xc[i, j], vw.f[i])
        JH = torch.einsum('kai,kab->kib', J, torch.einsum('kap,kbp->kab', g2, g2) * e[:, None, None])
        H = torch.zeros(vw.n, 6, 6, device=dev).index_add_(0, i, JH @ J) * k_skin
        B = torch.zeros(vw.n, 6, device=dev).index_add_(0, i, torch.einsum('kai,ka->ki', J, torch.einsum('kap,kp->ka', g2, r) * e[:, None])) * k_skin
        # the outline: along the cut-out edge's own direction
        i, y, x, face, bw = _outline(vw, g, V, F, Fi)
        X = torch.einsum('nij,nj->ni', vw.R[i], (V[face] * bw[..., None]).sum(1)) + vw.t[i]
        y0, y1, x0, x1 = (y - 1).clamp(min=0), (y + 1).clamp(max=vw.H - 1), (x - 1).clamp(min=0), (x + 1).clamp(max=vw.W - 1)
        gr = torch.stack([vw.edge[i, y, x1] - vw.edge[i, y, x0], vw.edge[i, y1, x] - vw.edge[i, y0, x]], 1) / 2
        d = vw.edge[i, y, x] + .5
        we = w_out / (1 + (d / 1.5) ** 2) ** 2 * (d.abs() < 8)
        J = torch.einsum('ka,kai->ki', gr, _jac(X, vw.f[i]))
        H.index_add_(0, i, J[:, :, None] * J[:, None] * we[:, None, None])
        B.index_add_(0, i, -J * (we * d)[:, None])
        H = H + torch.diag(torch.tensor([1 / .02 ** 2] * 3 + [1 / 3. ** 2] * 3, device=dev))[None]
        x = torch.linalg.solve(H, B[..., None])[..., 0].clamp(-5, 5)
        dR = irshape.rodrigues(x[:, :3].clamp(-.05, .05))
        ph.stand(dR @ vw.R, torch.einsum('nij,nj->ni', dR, vw.t) + x[:, 3:])
    ang = torch.arccos((((vw.R @ R0.transpose(1, 2)).diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1)) * 57.3
    cen = V.mean(0)
    mv = ((vw.R @ cen + vw.t) - (R0 @ cen + T0)).norm(dim=1)
    log(f'[shape] photos laid onto each other: agreement {float(fit[0]):.3f} -> {float(fit[-1]):.3f}, turned {float(ang.median()):.2f} / '
        f'{float(ang.max()):.2f} deg, moved {float(mv.median()):.2f} / {float(mv.max()):.2f} mm (median / most), {time.time() - t0:.2f} s')


def _best(cost, H, step):
    """The height of the least cost at every vertex (a parabola through it and its neighbours)."""
    k = cost.argmin(1).clamp(1, len(H) - 2)
    r = torch.arange(len(cost), device=dev)
    x, y, z = cost[r, k - 1], cost[r, k], cost[r, k + 1]
    return H[k] + (.5 * (x - z) / (x - 2 * y + z).clamp(min=1e-6)).clamp(-.5, .5) * step


def _agreement(vw, small, g, V, F, Fi, N, H, half, half2, mix, noise2, **kw):
    """(the photos' agreement at every height, without its mean; how many photos): vw's, mixed with the smaller photos'."""
    bend = irmatch.curvature(V, F, N)
    S, m = irmatch.search(vw, V, N, bend, irshape.depth_only(vw, g, V, Fi), H, vw.mm, half, noise=NOISE, **kw)
    if mix > 0:
        S2, m2 = irmatch.search(small, V, N, bend, irshape.depth_only(small, g, V, Fi), H, small.mm, half2, noise=noise2, **kw)
        S = torch.where(((m >= 2) & (m2 >= 2))[:, None], (1 - mix) * S + mix * S2, S)
    C = torch.where((m >= 2)[:, None], S, torch.zeros_like(S))
    return S, C - C.mean(1, keepdim=True), m


def move(ph, g, V, F, ms, V0, kw, log=print):
    """One pass: the surface V moved to where the photos agree (V0: the outline model, which bounds the limb)."""
    t0 = time.time()
    vw = ph.level(kw['level'])
    Fi = F.int().contiguous()
    Vb = ms.smooth(V, kw['base'], 2, 30)
    N = vertex_normals(Vb, F)
    H = torch.arange(-kw['down'], kw['up'] + 1e-6, kw['step'], dtype=torch.float32, device=dev)
    S, C, m = _agreement(vw, ph.level(kw['level'] + 1) if kw['mix'] else None, g, Vb, F, Fi, N, H, kw['half'], 3, kw['mix'], NOISE, min_cos=.4, tol=1.5,
                           whole=True)
    up = ((V0 - Vb) * N).sum(1)
    C = C - .05 * (H[None] - up[:, None] - .5).clamp(min=0) ** 2  # (nothing much outside the outline model)
    A = ms.smooth(C, kw['pool'], 1, 14)  # what the skin around says, height by height
    top, k = A.max(1)
    peak = (k > 0) & (k < len(H) - 1)  # (still better at the row's end: no height found)
    c = torch.where((m >= 2) & peak, ((top - FLOOR) * CONF).clamp(0, 1), torch.zeros_like(top))
    h, w = pins(vw, g, Vb, F, Fi, N)
    w = PIN * w
    ms.factor(c + w + HOLD, kw['stiff'])
    a = ms.solve(c * H[k] + w * h)
    for beta in BETAS:
        a = ms.solve(c * _best(-C + beta * (H[None] - a[:, None]) ** 2, H, kw['step']) + w * h)
    s = S[torch.arange(len(V), device=dev), (a[:, None] - H[None]).abs().argmin(1)]
    log(f'[shape] photos at 1/{2 ** kw["level"]} ({vw.mm:.2f} mm a pixel), {-kw["down"]:g}..{kw["up"]:g} mm: {float((m >= 2).float().mean()) * 100:.0f} % '
        f'of the surface seen by 2+, moved {float(a.abs().median()):.2f} / {float(a.abs().quantile(.95)):.2f} mm (median / 95 %), agreement '
        f'{float(s[m >= 2].median()) if (m >= 2).any() else 0:.2f}, {time.time() - t0:.2f} s')
    V = Vb + a[:, None] * N
    # where neither the photos nor the outlines say anything, a thin plate through the rest: the outline model's pits stayed there
    k = torch.exp(-np.log(EVEN) * (1 - ms.smooth((c + w)[:, None], 1., 1, 14)[:, 0] / KNOWN).clamp(0, 1))
    ms.factor(k, 1.)
    return ms.solve(k[:, None] * V), c


def bend(V, F, ms):
    """How tightly the surface bends outwards at every vertex (1 / mm), once lightly smoothed."""
    V = ms.smooth(V, 3., 2, 14)
    a, b, c = irmatch.curvature(V, F, vertex_normals(V, F))[2].unbind(1)
    return (a + c) / 2 + torch.sqrt(((a - c) / 2) ** 2 + b * b)


def rounded(V, F, ms, c, log=print):
    """V with its edges rounded that are sharper than skin and that the photos do not show (c: how surely they do, 0..1). The two
    sides of the web between two fingers, each moved inwards, had pinched its top, which no photo looks down on, into a
    fin up to 2 mm high (23 Dec)."""
    t0 = time.time()
    calm = 1 - (2 * ms.smooth(c[:, None], 4., 1, 14)[:, 0]).clamp(0, 1)

    def sharp(V, F, ms, calm):
        return ((bend(V, F, ms) * SKIN - 1) * 2).clamp(0, 1) * calm
    near = [(sharp(V, F, ms, calm) > .05).float()[:, None]]
    for _ in range(14):  # (~12 mm around them: a small part of the limb)
        near.append(((2 * near[-1] - torch.sparse.mm(ms.L, near[-1])) > 1e-4).float())
    f = F[near[-1][F, 0].all(1)]
    if not len(f):
        return V
    k, f = torch.unique(f, return_inverse=True)
    X, m, calm = V[k], Mesh(f, len(k)), calm[k] * near[-4][k, 0]  # (its rim stays)
    for i in range(ROUNDS):
        z = sharp(X, f, m, calm)
        if float(z.max()) < .05:
            break
        X = X + (2 * m.smooth(z[:, None], 6., 1, 14)).clamp(0, 1) * near[-4][k] * (m.smooth(X, 4., 1, 10) - X)
    d = (X - V[k]).norm(dim=1)
    log(f'[shape] edges sharper than skin rounded: {float((d > .2).sum()) / len(V) * 100:.1f} % of the surface, {float(d.max()):.1f} mm at most, '
        f'{time.time() - t0:.2f} s')
    V = V.clone()
    V[k] = X
    return V


@torch.no_grad()
def shape(ph, V, F, passes=(MIDDLE, None, MIDDLE, None, MIDDLE, FINE), log=print):
    """(vertices, normals) of the skin, from the outline model (V, F); None among the passes: the photos aligned."""
    g, ms, V0 = irshape.context(), Mesh(F, len(V)), V
    for kw in passes:
        if kw is None:
            align(ph, ph.level(1), g, V, F, log=log)
        else:
            V, c = move(ph, g, V, F, ms, V0, kw, log)
    V = rounded(V, F, ms, c, log)
    return V, vertex_normals(V, F)


@torch.no_grad()
def look(ph, V, F, h, log=print):
    """From the outline solid's surface (V, F): how deep below it (mm along its normals, + outwards) the photos see the skin where
    the stereo surface is missing (h: the stereo's depth below every vertex, nan where there is none). Returns (V smoothed,
    its normals, the depths, the triangles below which a deep place was found surely enough)."""
    t0, kw = time.time(), LOOK
    g, ms, Fi, vw = irshape.context(), Mesh(F, len(V)), F.int().contiguous(), ph.level(1)
    Vb = ms.smooth(V, kw['base'], 2, 30)
    N = vertex_normals(Vb, F)
    H = torch.arange(kw['lo'], kw['hi'] + 1e-6, kw['step'], dtype=torch.float32, device=dev)
    _, C, m = _agreement(vw, ph.level(2), g, Vb, F, Fi, N, H, kw['half'], kw['half'], .5, NOISE / 2, min_cos=.35, tol=3.,
                         whole=True)
    A = ms.smooth(C, kw['pool'], 1, 20)
    top, k = A.max(1)
    have = torch.isfinite(h)
    h = torch.where(have, h + ((V - Vb) * N).sum(1), torch.zeros_like(h))  # (from the smoothed surface)
    c = torch.where((m >= 2) & ~have, (top * kw['conf']).clamp(0, 1), torch.zeros_like(top))
    ms.factor(c + kw['prior'] * ~have + 1. * have + 1e-4, kw['stiff'])
    a = ms.solve(c * H[k] + have * h)
    for r in range(6):
        a = ms.solve(c * _best(-A + .002 * 2 ** r * (H[None] - a[:, None]) ** 2, H, kw['step']) + have * h)
    s = A[torch.arange(len(V), device=dev), (a[:, None] - H[None]).abs().argmin(1)]
    gain = s - A[:, H > -2.1].max(1).values  # (against skin right at the outline solid's surface)
    # believed where most of the spots without stereo around say the same, then a little further, towards the hollow's brim
    no = (~have).float()[:, None]
    ok = (s > LEAST) & (gain > GAIN) & (m >= PHOTOS) | (torch.minimum(s, gain) > SURE[0]) & (m >= SURE[1])
    good = no * (ok & (a < -DEEP)).float()[:, None]
    q = ms.smooth(torch.cat([good, no], 1), 16., 1, 30)
    u = ((q[:, 0] > .5 * q[:, 1]) & (q[:, 1] > .02)).float()
    room = no[:, 0] * ((a < -1) & (gain > BETTER)).float()
    for _ in range(RINGS):
        u = u + ((u - torch.sparse.mm(ms.L, u[:, None])[:, 0]) > 1e-4).float() * room * (1 - u)
    use = u * no[:, 0]
    a = torch.where(have, a, a * use)
    deep = (use > 0) & (a < -DEEP)
    # beyond such a place's edge, and the stereo surface's, the depth fades out: a step was left where it ended at once (a finger's joint, 22 Dec)
    w = have | (use > 0)
    a = torch.where(w, a, torch.zeros_like(a))
    for _ in range(FADE[1]):
        a = torch.where(w, a, (a - torch.sparse.mm(ms.L, a[:, None])[:, 0]) / (1 + FADE[0]))
    use = torch.where(w, use, (a < -1).float())
    log(f'[look] {vw.n} photos, {len(V)} spots, {float(have.float().mean()) * 100:.0f} % of them with stereo; deeper than the outlines and no '
        f'stereo: {float(deep.float().mean()) * 100:.1f} % ({float(a[deep].median()) if deep.any() else 0:.0f} mm in the middle), {time.time() - t0:.2f} s')
    f = use[F] > .1  # (the triangles down which it looks: the found places and their seam with the stereo)
    return Vb, N, a, F[f.any(1) & (f | have[F]).all(1)]


def emptied(V, N, a, F, origin, step, size, behind=4., far=6.):
    """(cells, mm): how far each cell of a grid (size cells every `step` mm from origin; flat indices) lies in front of the skin the
    look found, along the lines it looked down: every spot between the outline solid's surface (V, the triangles F) and the
    depth found (a < 0) is air, whatever the found surface folds into."""
    F = F[(a[F] < -1).any(1)]
    if not len(F):
        return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, device=dev)
    w = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1 / 3, 1 / 3, 1 / 3]], device=dev)
    P = torch.einsum('kj,fjc->fkc', w, V[F]).reshape(-1, 3)
    Q = tF.normalize(torch.einsum('kj,fjc->fkc', w, N[F]).reshape(-1, 3), dim=1)
    d = -(a[F] @ w.T).reshape(-1)
    t = torch.arange(-3., float(d.max()) + behind, 1., device=dev)
    r = d[:, None] - t[None]
    i, j = torch.nonzero((r > -behind) & (d[:, None] > 0), as_tuple=True)
    X = torch.round((P[i] - t[j][:, None] * Q[i] - origin) / step).long()
    ok = ((X >= 0) & (X < torch.tensor(size, device=dev))).all(1)
    X, r = X[ok], r[i, j][ok].clamp(-far, far)
    if not len(X):
        return torch.zeros(0, dtype=torch.long, device=dev), torch.zeros(0, device=dev)
    lo = X.min(0).values
    n = (X.max(0).values - lo + 1).tolist()
    X = X - lo
    k = (X[:, 0] * n[1] + X[:, 1]) * n[2] + X[:, 2]
    w = torch.zeros(n[0] * n[1] * n[2], device=dev).index_add_(0, k, torch.ones_like(r))
    x = torch.zeros_like(w).index_add_(0, k, r) / w.clamp(min=1)
    # lines looked down from different spots cross, and tell a cell different things: evened out with the cells around it (single
    # cells left standing were a spike in a palm, 22 Dec)
    x, w = (_spread(v.view(1, 1, *n)).view(-1) for v in (x, (w > 0).float()))
    k = torch.unique(k)
    return ((k // (n[1] * n[2]) + lo[0]) * size[1] + k // n[2] % n[1] + lo[1]) * size[2] + k % n[2] + lo[2], x[k] / w[k]


def _spread(x, s=EVENED):
    """A volume (1, 1, x, y, z) blurred (Gaussian, s cells; nothing beyond its edges)."""
    r = int(3 * s + .5)
    g = torch.exp(-.5 * (torch.arange(-r, r + 1, device=dev) / s) ** 2)
    for shape, pad in (((-1, 1, 1), (r, 0, 0)), ((1, -1, 1), (0, r, 0)), ((1, 1, -1), (0, 0, r))):
        x = tF.conv3d(x, (g / g.sum()).view(1, 1, *shape), padding=pad)
    return x


def _surface(z):
    return torch.tensor(z['V'], dtype=torch.float32, device=dev), torch.tensor(z['F'], dtype=torch.int64, device=dev)


def main(argv):
    """argv: look|shape <photos folder> <in.npz> <out.npz> (the command line; also gpuserve.py's requests)."""
    global _KEPT
    what, d, src, dst = argv[:4]
    t0 = time.time()
    ph = photos(d)
    z = np.load(src)
    V, F = _surface(z)
    t1 = time.time()
    if what == 'look':
        found = look(ph, V, F, torch.tensor(z['h'], dtype=torch.float32, device=dev))
        cell, mm = emptied(*found, torch.tensor(z['origin'], dtype=torch.float32, device=dev), float(z['step']), [int(x) for x in z['size']])
        np.savez(dst, cell=cell.cpu().numpy(), mm=mm.cpu().numpy())
    else:
        V, N = shape(ph, V, F)
        np.savez(dst, V=V.cpu().numpy(), N=N.cpu().numpy())
        ph = _KEPT = None  # (done with the photos)
    print(f'[{what}] {time.time() - t0:.2f} s in all ({t1 - t0:.2f} s for the photos)', flush=True)


def warm():
    """Every kernel of the look and the shape step loaded, on a small sphere seen by nine photos (gpuserve.py's start)."""
    import tempfile
    import trimesh
    sph = trimesh.creation.icosphere(subdivisions=4, radius=50.0)
    n, H, W, f = 9, 128, 128, 330.0
    R, t = [], []
    for a in np.arange(n) * 2 * np.pi / n:
        c, s = np.cos(a), np.sin(a)
        R.append([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        t.append([0, 0, 400.0])
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - W / 2 + .5, yy - H / 2 + .5) - 41.6
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        np.save(d + '/gray.npy', rng.integers(8000, 24000, (n, H, W)).astype(np.int16))
        np.save(d + '/mask.npy', np.broadcast_to(np.where(r < 0, 255, 0).astype(np.uint8), (n, H, W)))
        np.save(d + '/ok.npy', np.ones((n, H, W), np.uint8))
        np.save(d + '/edge.npy', np.broadcast_to((r * 64).astype(np.int16), (n, H, W)))
        np.savez(d + '/cams.npz', K=np.array([[[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]] * n), R=np.array(R), t=np.array(t))
        ph = Photos(d)
    V, F = _surface(dict(V=sph.vertices, F=sph.faces))
    h = torch.where(V[:, 1] > 0, torch.zeros(len(V), device=dev), torch.full((len(V),), float('nan'), device=dev))
    quiet = lambda *a: None  # noqa: E731
    Vb, N, a, _ = look(ph, V, F, h, log=quiet)
    emptied(Vb, N, a - 2, F, V.min(0).values - 10, 2., [60, 60, 60])
    shape(ph, V, F, log=quiet)
    torch.cuda.synchronize()


if __name__ == '__main__':
    main(sys.argv[1:])
