"""The shape step's shading and normal terms (irshade.cost_spec + irshape.normal_cost, and the depth test before
them) in two GPU kernels, forward and backward, instead of ~700 small PyTorch operations an iteration.

Same model, same numbers up to float rounding (checked against the PyTorch terms: tools test_fused). Each kernel
takes a block of surface samples through every photo in turn, so the per-sample albedo average and the gradients of
the samples are summed in registers, not with atomics: the result is the same on every run.

Usage (irshape.run): costs(vw, light, P, Pn, zb, wp, flip) -> (shading term, normal term), differentiable in P, Pn
and the light's parameters.
"""
import os

os.environ.setdefault('TRITON_CACHE_DIR', '/root/.cache/triton')  # (compiled once, kept with the image's cache)
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

KAPPA = 0.03  # irshade.cost_spec's robust loss: sqrt(e^2 + k^2) - k
BLOCK = 64


@triton.jit
def _sp(x):  # torch.nn.functional.softplus (threshold 20)
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))


@triton.jit
def _bil(base, x, y, H, W, m, C: tl.constexpr):
    """grid_sample(bilinear, zero padding, align_corners=False) of one channel of a (H, W, C) image at source pixel
    (x, y), and the sample's derivatives in x and y."""
    x = tl.minimum(tl.maximum(x, -4.0), W + 4.0)  # (far outside: zeros either way; keeps the int conversion sane)
    y = tl.minimum(tl.maximum(y, -4.0), H + 4.0)
    x0f = tl.floor(x)
    y0f = tl.floor(y)
    fx = x - x0f
    fy = y - y0f
    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    ix0 = (x0 >= 0) & (x0 < W)
    ix1 = (x1 >= 0) & (x1 < W)
    iy0 = (y0 >= 0) & (y0 < H)
    iy1 = (y1 >= 0) & (y1 < H)
    v00 = tl.load(base + (y0 * W + x0) * C, mask=m & ix0 & iy0, other=0.0)
    v10 = tl.load(base + (y0 * W + x1) * C, mask=m & ix1 & iy0, other=0.0)
    v01 = tl.load(base + (y1 * W + x0) * C, mask=m & ix0 & iy1, other=0.0)
    v11 = tl.load(base + (y1 * W + x1) * C, mask=m & ix1 & iy1, other=0.0)
    gx = (x0f + 1.0) - x  # (grid_sample's own weights: nw = (x1 - x) (y1 - y), ...)
    gy = (y0f + 1.0) - y
    val = v00 * (gx * gy) + v10 * (fx * gy) + v01 * (gx * fy) + v11 * (fx * fy)
    dx = gy * (v10 - v00) + fy * (v11 - v01)
    dy = gx * (v01 - v00) + fx * (v11 - v10)
    return val, dx, dy


@triton.jit(do_not_specialize=['N', 'NV', 'H', 'W'])
def _fwd(P, PN, WP, CAM, EXPO, LP, PK, ZB, VAL, SCR, SAV, PART,
         N, NV, H, W, min_cos, k2, fl0, fl1, fl2,
         HAS_NRM: tl.constexpr, HAS_WP: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    pm = o < N
    Px = tl.load(P + o * 3, mask=pm, other=0.0)
    Py = tl.load(P + o * 3 + 1, mask=pm, other=0.0)
    Pz = tl.load(P + o * 3 + 2, mask=pm, other=0.0)
    Nx = tl.load(PN + o * 3, mask=pm, other=0.0)
    Ny = tl.load(PN + o * 3 + 1, mask=pm, other=0.0)
    Nz = tl.load(PN + o * 3 + 2, mask=pm, other=0.0)
    if HAS_WP:
        wp = tl.load(WP + o, mask=pm, other=0.0)
    else:
        wp = tl.where(pm, 1.0, 0.0)
    T = _sp(tl.load(LP) + 3.0)
    eks = tl.exp(tl.load(LP + 1))
    kpe = tl.exp(tl.load(LP + 2))
    Rm0 = _sp(tl.load(LP + 3) + Nx * tl.load(LP + 4) + Ny * tl.load(LP + 5) + Nz * tl.load(LP + 6))
    Rm1 = _sp(tl.load(LP + 7) + Nx * tl.load(LP + 8) + Ny * tl.load(LP + 9) + Nz * tl.load(LP + 10))
    Rm2 = _sp(tl.load(LP + 11) + Nx * tl.load(LP + 12) + Ny * tl.load(LP + 13) + Nz * tl.load(LP + 14))
    HW = H * W
    ws = tl.zeros([BLOCK], tl.float32)
    s0 = tl.zeros([BLOCK], tl.float32)
    s1 = tl.zeros([BLOCK], tl.float32)
    s2 = tl.zeros([BLOCK], tl.float32)
    nnum = tl.zeros([BLOCK], tl.float32)
    ncnt = tl.zeros([BLOCK], tl.float32)
    for n in range(NV):
        cb = CAM + n * 20  # R (9), t (3), f (2), c (2), camera centre (3)
        r00 = tl.load(cb)
        r01 = tl.load(cb + 1)
        r02 = tl.load(cb + 2)
        r10 = tl.load(cb + 3)
        r11 = tl.load(cb + 4)
        r12 = tl.load(cb + 5)
        r20 = tl.load(cb + 6)
        r21 = tl.load(cb + 7)
        r22 = tl.load(cb + 8)
        Xx = r00 * Px + r01 * Py + r02 * Pz + tl.load(cb + 9)
        Xy = r10 * Px + r11 * Py + r12 * Pz + tl.load(cb + 10)
        Xz = r20 * Px + r21 * Py + r22 * Pz + tl.load(cb + 11)
        zc = tl.maximum(Xz, 1.0)
        u = Xx / zc * tl.load(cb + 12) + tl.load(cb + 14)
        v = Xy / zc * tl.load(cb + 13) + tl.load(cb + 15)
        # the depth test (irshape.run): the pixel's nearest surface is this point's
        iu = tl.floor(tl.minimum(tl.maximum(u, -4.0), W + 4.0))
        iv = tl.floor(tl.minimum(tl.maximum(v, -4.0), H + 4.0))
        inside = pm & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        pix = n * HW + tl.minimum(tl.maximum(iv, 0.0), H - 1.0).to(tl.int32) * W + \
            tl.minimum(tl.maximum(iu, 0.0), W - 1.0).to(tl.int32)
        zbv = tl.load(ZB + pix, mask=inside, other=0.0)
        vav = tl.load(VAL + pix, mask=inside, other=0.0)
        vis = inside & (Xz < zbv + 1.0) & (vav > 0)
        xs = ((2.0 * u / W - 1.0 + 1.0) * W - 1.0) * 0.5  # (grid_sample's source pixel of irrefine.sample)
        ys = ((2.0 * v / H - 1.0 + 1.0) * H - 1.0) * 0.5
        pk = PK + n * HW * C  # (the photo's planes side by side, see pack)
        I0, _, _ = _bil(pk, xs, ys, H, W, vis, C)
        I1, _, _ = _bil(pk + 1, xs, ys, H, W, vis, C)
        I2, _, _ = _bil(pk + 2, xs, ys, H, W, vis, C)
        inn, _, _ = _bil(pk + 3, xs, ys, H, W, vis, C)
        Lx = tl.load(cb + 16) - Px
        Ly = tl.load(cb + 17) - Py
        Lz = tl.load(cb + 18) - Pz
        d = tl.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
        cs = Lx / d * Nx + Ly / d * Ny + Lz / d * Nz
        mx = tl.maximum(tl.maximum(I0, I1), I2)
        mn = tl.minimum(tl.minimum(I0, I1), I2)
        vv = vis & (inn > 0.5) & (cs > min_cos) & (mx < 0.92) & (mn > 0.003)
        q = d / 350.0
        dd = q * q
        Dt = T * tl.maximum(cs, 0.02) / dd
        mc = tl.maximum(cs, 0.0)
        S = eks * T * tl.exp(kpe * tl.log(mc)) / dd
        r0 = tl.log(tl.maximum(I0 * tl.exp(-tl.load(EXPO + n * 3)) - S, 1e-3)) - tl.log(Dt + Rm0)
        r1 = tl.log(tl.maximum(I1 * tl.exp(-tl.load(EXPO + n * 3 + 1)) - S, 1e-3)) - tl.log(Dt + Rm1)
        r2 = tl.log(tl.maximum(I2 * tl.exp(-tl.load(EXPO + n * 3 + 2)) - S, 1e-3)) - tl.log(Dt + Rm2)
        w = tl.where(vv, 1.0, 0.0)
        ws += w
        s0 += w * r0
        s1 += w * r1
        s2 += w * r2
        sb = SCR + (n * N + o) * 4
        tl.store(sb, r0, mask=pm)
        tl.store(sb + 1, r1, mask=pm)
        tl.store(sb + 2, r2, mask=pm)
        tl.store(sb + 3, w, mask=pm)
        if HAS_NRM:
            M0, _, _ = _bil(pk + 4, xs, ys, H, W, vis, C)
            M1, _, _ = _bil(pk + 5, xs, ys, H, W, vis, C)
            M2, _, _ = _bil(pk + 6, xs, ys, H, W, vis, C)
            dp, _, _ = _bil(pk + 7, xs, ys, H, W, vis, C)
            Ncx = r00 * Nx + r01 * Ny + r02 * Nz
            Ncy = r10 * Nx + r11 * Ny + r12 * Nz
            Ncz = r20 * Nx + r21 * Ny + r22 * Nz
            okn = vis & (dp > 0.5) & (tl.sqrt(M0 * M0 + M1 * M1 + M2 * M2) > 0.5) & (Ncz < -0.2)
            F0 = M0 * fl0
            F1 = M1 * fl1
            F2 = M2 * fl2
            nf = tl.maximum(tl.sqrt(F0 * F0 + F1 * F1 + F2 * F2), 1e-12)
            c = F0 / nf * Ncx + F1 / nf * Ncy + F2 / nf * Ncz
            wn = tl.where(okn, 1.0, 0.0)
            nnum += wn * (1.0 - c) * wp
            ncnt += wn
    tl.debug_barrier()  # (the scratch rows written above, read back below)
    a0 = s0 / tl.maximum(ws, 1.0)
    a1 = s1 / tl.maximum(ws, 1.0)
    a2 = s2 / tl.maximum(ws, 1.0)
    ok = ws >= 3.0
    t0 = tl.zeros([BLOCK], tl.float32)
    t1 = tl.zeros([BLOCK], tl.float32)
    t2 = tl.zeros([BLOCK], tl.float32)
    shn = tl.zeros([BLOCK], tl.float32)
    for n in range(NV):
        sb = SCR + (n * N + o) * 4
        e0 = tl.load(sb, mask=pm, other=0.0) - a0
        e1 = tl.load(sb + 1, mask=pm, other=0.0) - a1
        e2 = tl.load(sb + 2, mask=pm, other=0.0) - a2
        w = tl.load(sb + 3, mask=pm, other=0.0)
        q0 = tl.sqrt(e0 * e0 + k2)
        q1 = tl.sqrt(e1 * e1 + k2)
        q2 = tl.sqrt(e2 * e2 + k2)
        shn += w * ((q0 - 0.03) + (q1 - 0.03) + (q2 - 0.03))
        t0 += w * (e0 / q0)
        t1 += w * (e1 / q1)
        t2 += w * (e2 / q2)
    sv = SAV + o * 8
    tl.store(sv, a0, mask=pm)
    tl.store(sv + 1, a1, mask=pm)
    tl.store(sv + 2, a2, mask=pm)
    tl.store(sv + 3, t0, mask=pm)
    tl.store(sv + 4, t1, mask=pm)
    tl.store(sv + 5, t2, mask=pm)
    tl.store(sv + 6, ws, mask=pm)
    tl.store(PART + pid * 4, tl.sum(tl.where(ok, shn, 0.0), 0))
    tl.store(PART + pid * 4 + 1, tl.sum(tl.where(ok, ws, 0.0), 0))
    tl.store(PART + pid * 4 + 2, tl.sum(nnum, 0))
    tl.store(PART + pid * 4 + 3, tl.sum(ncnt, 0))


@triton.jit(do_not_specialize=['N', 'NV', 'H', 'W'])
def _bwd(P, PN, WP, CAM, EXPO, LP, PK, ZB, VAL, SAV, G, GP, GPN, PART,
         N, NV, H, W, min_cos, k2, fl0, fl1, fl2,
         HAS_NRM: tl.constexpr, HAS_WP: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    pm = o < N
    Px = tl.load(P + o * 3, mask=pm, other=0.0)
    Py = tl.load(P + o * 3 + 1, mask=pm, other=0.0)
    Pz = tl.load(P + o * 3 + 2, mask=pm, other=0.0)
    Nx = tl.load(PN + o * 3, mask=pm, other=0.0)
    Ny = tl.load(PN + o * 3 + 1, mask=pm, other=0.0)
    Nz = tl.load(PN + o * 3 + 2, mask=pm, other=0.0)
    if HAS_WP:
        wp = tl.load(WP + o, mask=pm, other=0.0)
    else:
        wp = tl.where(pm, 1.0, 0.0)
    T = _sp(tl.load(LP) + 3.0)
    eks = tl.exp(tl.load(LP + 1))
    kpe = tl.exp(tl.load(LP + 2))
    z0 = tl.load(LP + 3) + Nx * tl.load(LP + 4) + Ny * tl.load(LP + 5) + Nz * tl.load(LP + 6)
    z1 = tl.load(LP + 7) + Nx * tl.load(LP + 8) + Ny * tl.load(LP + 9) + Nz * tl.load(LP + 10)
    z2 = tl.load(LP + 11) + Nx * tl.load(LP + 12) + Ny * tl.load(LP + 13) + Nz * tl.load(LP + 14)
    Rm0 = _sp(z0)
    Rm1 = _sp(z1)
    Rm2 = _sp(z2)
    sv = SAV + o * 8
    a0 = tl.load(sv, mask=pm, other=0.0)
    a1 = tl.load(sv + 1, mask=pm, other=0.0)
    a2 = tl.load(sv + 2, mask=pm, other=0.0)
    t0 = tl.load(sv + 3, mask=pm, other=0.0)
    t1 = tl.load(sv + 4, mask=pm, other=0.0)
    t2 = tl.load(sv + 5, mask=pm, other=0.0)
    ws = tl.load(sv + 6, mask=pm, other=0.0)
    iws = 1.0 / tl.maximum(ws, 1.0)
    ok = ws >= 3.0
    gsh = tl.load(G)  # d loss / d shading term, over its normaliser
    gnc = tl.load(G + 1)  # the same for the normal term
    HW = H * W
    gPx = tl.zeros([BLOCK], tl.float32)
    gPy = tl.zeros([BLOCK], tl.float32)
    gPz = tl.zeros([BLOCK], tl.float32)
    gNx = tl.zeros([BLOCK], tl.float32)
    gNy = tl.zeros([BLOCK], tl.float32)
    gNz = tl.zeros([BLOCK], tl.float32)
    gR0 = tl.zeros([BLOCK], tl.float32)
    gR1 = tl.zeros([BLOCK], tl.float32)
    gR2 = tl.zeros([BLOCK], tl.float32)
    gT = tl.zeros([BLOCK], tl.float32)
    gks = tl.zeros([BLOCK], tl.float32)
    gkp = tl.zeros([BLOCK], tl.float32)
    PE = PART + pid * (15 + 3 * NV) + 15
    for n in range(NV):
        cb = CAM + n * 20
        r00 = tl.load(cb)
        r01 = tl.load(cb + 1)
        r02 = tl.load(cb + 2)
        r10 = tl.load(cb + 3)
        r11 = tl.load(cb + 4)
        r12 = tl.load(cb + 5)
        r20 = tl.load(cb + 6)
        r21 = tl.load(cb + 7)
        r22 = tl.load(cb + 8)
        fx = tl.load(cb + 12)
        fy = tl.load(cb + 13)
        Xx = r00 * Px + r01 * Py + r02 * Pz + tl.load(cb + 9)
        Xy = r10 * Px + r11 * Py + r12 * Pz + tl.load(cb + 10)
        Xz = r20 * Px + r21 * Py + r22 * Pz + tl.load(cb + 11)
        zc = tl.maximum(Xz, 1.0)
        u = Xx / zc * fx + tl.load(cb + 14)
        v = Xy / zc * fy + tl.load(cb + 15)
        iu = tl.floor(tl.minimum(tl.maximum(u, -4.0), W + 4.0))
        iv = tl.floor(tl.minimum(tl.maximum(v, -4.0), H + 4.0))
        inside = pm & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        pix = n * HW + tl.minimum(tl.maximum(iv, 0.0), H - 1.0).to(tl.int32) * W + \
            tl.minimum(tl.maximum(iu, 0.0), W - 1.0).to(tl.int32)
        zbv = tl.load(ZB + pix, mask=inside, other=0.0)
        vav = tl.load(VAL + pix, mask=inside, other=0.0)
        vis = inside & (Xz < zbv + 1.0) & (vav > 0)
        xs = ((2.0 * u / W - 1.0 + 1.0) * W - 1.0) * 0.5
        ys = ((2.0 * v / H - 1.0 + 1.0) * H - 1.0) * 0.5
        pk = PK + n * HW * C
        I0, I0x, I0y = _bil(pk, xs, ys, H, W, vis, C)
        I1, I1x, I1y = _bil(pk + 1, xs, ys, H, W, vis, C)
        I2, I2x, I2y = _bil(pk + 2, xs, ys, H, W, vis, C)
        inn, _, _ = _bil(pk + 3, xs, ys, H, W, vis, C)
        Lx = tl.load(cb + 16) - Px
        Ly = tl.load(cb + 17) - Py
        Lz = tl.load(cb + 18) - Pz
        d = tl.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
        hx = Lx / d
        hy = Ly / d
        hz = Lz / d
        cs = hx * Nx + hy * Ny + hz * Nz
        mx = tl.maximum(tl.maximum(I0, I1), I2)
        mn = tl.minimum(tl.minimum(I0, I1), I2)
        vv = vis & (inn > 0.5) & (cs > min_cos) & (mx < 0.92) & (mn > 0.003) & ok
        q = d / 350.0
        dd = q * q
        clc = tl.maximum(cs, 0.02)
        Dt = T * clc / dd
        mc = tl.maximum(cs, 0.0)
        lmc = tl.log(mc)
        S = eks * T * tl.exp(kpe * lmc) / dd
        E0 = tl.exp(-tl.load(EXPO + n * 3))
        E1 = tl.exp(-tl.load(EXPO + n * 3 + 1))
        E2 = tl.exp(-tl.load(EXPO + n * 3 + 2))
        Q0 = I0 * E0 - S
        Q1 = I1 * E1 - S
        Q2 = I2 * E2 - S
        D0 = Dt + Rm0
        D1 = Dt + Rm1
        D2 = Dt + Rm2
        e0 = tl.log(tl.maximum(Q0, 1e-3)) - tl.log(D0) - a0
        e1 = tl.log(tl.maximum(Q1, 1e-3)) - tl.log(D1) - a1
        e2 = tl.log(tl.maximum(Q2, 1e-3)) - tl.log(D2) - a2
        # d (sum of v * robust error) / d r: the point's own error minus its share of the albedo's
        g0 = tl.where(vv, gsh * (e0 / tl.sqrt(e0 * e0 + k2) - t0 * iws), 0.0)
        g1 = tl.where(vv, gsh * (e1 / tl.sqrt(e1 * e1 + k2) - t1 * iws), 0.0)
        g2 = tl.where(vv, gsh * (e2 / tl.sqrt(e2 * e2 + k2) - t2 * iws), 0.0)
        gq0 = tl.where(Q0 >= 1e-3, g0 / tl.maximum(Q0, 1e-3), 0.0)
        gq1 = tl.where(Q1 >= 1e-3, g1 / tl.maximum(Q1, 1e-3), 0.0)
        gq2 = tl.where(Q2 >= 1e-3, g2 / tl.maximum(Q2, 1e-3), 0.0)
        gD0 = -g0 / D0
        gD1 = -g1 / D1
        gD2 = -g2 / D2
        gS = -(gq0 + gq1 + gq2)
        tl.store(PE + n * 3, tl.sum(-gq0 * I0 * E0, 0))
        tl.store(PE + n * 3 + 1, tl.sum(-gq1 * I1 * E1, 0))
        tl.store(PE + n * 3 + 2, tl.sum(-gq2 * I2 * E2, 0))
        gD = gD0 + gD1 + gD2
        gT += gD * clc / dd + gS * S / T
        gks += gS * S
        gkp += tl.where(mc > 0, gS * S * lmc * kpe, 0.0)
        gcs = tl.where(cs >= 0.02, gD * T / dd, 0.0) + tl.where(mc > 0, gS * S * kpe / mc, 0.0)
        gdd = -gD * T * clc / (dd * dd) - gS * S / dd
        gd = gdd * 2.0 * d / (350.0 * 350.0)
        gR0 += gD0
        gR1 += gD1
        gR2 += gD2
        gNx += gcs * hx
        gNy += gcs * hy
        gNz += gcs * hz
        ax = gcs * Nx
        ay = gcs * Ny
        az = gcs * Nz
        dt_ = ax * hx + ay * hy + az * hz
        gLx = (ax - dt_ * hx) / d + gd * hx
        gLy = (ay - dt_ * hy) / d + gd * hy
        gLz = (az - dt_ * hz) / d + gd * hz
        gPx -= gLx
        gPy -= gLy
        gPz -= gLz
        gI0 = gq0 * E0
        gI1 = gq1 * E1
        gI2 = gq2 * E2
        gu = gI0 * I0x + gI1 * I1x + gI2 * I2x
        gv = gI0 * I0y + gI1 * I1y + gI2 * I2y
        if HAS_NRM:
            M0, M0x, M0y = _bil(pk + 4, xs, ys, H, W, vis, C)
            M1, M1x, M1y = _bil(pk + 5, xs, ys, H, W, vis, C)
            M2, M2x, M2y = _bil(pk + 6, xs, ys, H, W, vis, C)
            dp, _, _ = _bil(pk + 7, xs, ys, H, W, vis, C)
            Ncx = r00 * Nx + r01 * Ny + r02 * Nz
            Ncy = r10 * Nx + r11 * Ny + r12 * Nz
            Ncz = r20 * Nx + r21 * Ny + r22 * Nz
            okn = vis & (dp > 0.5) & (tl.sqrt(M0 * M0 + M1 * M1 + M2 * M2) > 0.5) & (Ncz < -0.2)
            F0 = M0 * fl0
            F1 = M1 * fl1
            F2 = M2 * fl2
            nf = tl.maximum(tl.sqrt(F0 * F0 + F1 * F1 + F2 * F2), 1e-12)
            m0 = F0 / nf
            m1 = F1 / nf
            m2 = F2 / nf
            gc = tl.where(okn, -gnc * wp, 0.0)
            # the camera-frame normal R Pn: back to Pn
            b0 = gc * m0
            b1 = gc * m1
            b2 = gc * m2
            gNx += r00 * b0 + r10 * b1 + r20 * b2
            gNy += r01 * b0 + r11 * b1 + r21 * b2
            gNz += r02 * b0 + r12 * b1 + r22 * b2
            # MoGe's normal, normalised: through the normalisation and the sampling to the pixel
            c0 = gc * Ncx
            c1 = gc * Ncy
            c2 = gc * Ncz
            dn = c0 * m0 + c1 * m1 + c2 * m2
            gM0 = (c0 - dn * m0) / nf * fl0
            gM1 = (c1 - dn * m1) / nf * fl1
            gM2 = (c2 - dn * m2) / nf * fl2
            gu += gM0 * M0x + gM1 * M1x + gM2 * M2x
            gv += gM0 * M0y + gM1 * M1y + gM2 * M2y
        gXx = gu * fx / zc
        gXy = gv * fy / zc
        gXz = tl.where(Xz >= 1.0, -(gu * Xx * fx + gv * Xy * fy) / (zc * zc), 0.0)
        gPx += r00 * gXx + r10 * gXy + r20 * gXz
        gPy += r01 * gXx + r11 * gXy + r21 * gXz
        gPz += r02 * gXx + r12 * gXy + r22 * gXz
    # the room light: softplus(room_c . [1, Pn]) per sample, the same in every photo
    sg0 = gR0 / (1.0 + tl.exp(-z0))
    sg1 = gR1 / (1.0 + tl.exp(-z1))
    sg2 = gR2 / (1.0 + tl.exp(-z2))
    gNx += sg0 * tl.load(LP + 4) + sg1 * tl.load(LP + 8) + sg2 * tl.load(LP + 12)
    gNy += sg0 * tl.load(LP + 5) + sg1 * tl.load(LP + 9) + sg2 * tl.load(LP + 13)
    gNz += sg0 * tl.load(LP + 6) + sg1 * tl.load(LP + 10) + sg2 * tl.load(LP + 14)
    tl.store(GP + o * 3, gPx, mask=pm)
    tl.store(GP + o * 3 + 1, gPy, mask=pm)
    tl.store(GP + o * 3 + 2, gPz, mask=pm)
    tl.store(GPN + o * 3, gNx, mask=pm)
    tl.store(GPN + o * 3 + 1, gNy, mask=pm)
    tl.store(GPN + o * 3 + 2, gNz, mask=pm)
    pb = PART + pid * (15 + 3 * NV)
    tl.store(pb, tl.sum(gT, 0))
    tl.store(pb + 1, tl.sum(gks, 0))
    tl.store(pb + 2, tl.sum(gkp, 0))
    tl.store(pb + 3, tl.sum(sg0, 0))
    tl.store(pb + 4, tl.sum(sg0 * Nx, 0))
    tl.store(pb + 5, tl.sum(sg0 * Ny, 0))
    tl.store(pb + 6, tl.sum(sg0 * Nz, 0))
    tl.store(pb + 7, tl.sum(sg1, 0))
    tl.store(pb + 8, tl.sum(sg1 * Nx, 0))
    tl.store(pb + 9, tl.sum(sg1 * Ny, 0))
    tl.store(pb + 10, tl.sum(sg1 * Nz, 0))
    tl.store(pb + 11, tl.sum(sg2, 0))
    tl.store(pb + 12, tl.sum(sg2 * Nx, 0))
    tl.store(pb + 13, tl.sum(sg2 * Ny, 0))
    tl.store(pb + 14, tl.sum(sg2 * Nz, 0))


def _cams(vw):
    """Per photo: R (9), t (3), f (2), c (2), camera centre (3), padding - one row of 20 floats."""
    n = vw.n
    out = torch.zeros(n, 20, device=vw.R.device, dtype=torch.float32)
    out[:, :9] = vw.R.reshape(n, 9)
    out[:, 9:12] = vw.t
    out[:, 12:14] = vw.f
    out[:, 14:16] = vw.c
    out[:, 16:19] = vw.C
    return out.contiguous()


_FL = (None, ())


def _signs(flip):
    """MoGe's axis signs (a tensor on the GPU, set once per run) as floats for the kernels: read from the GPU once,
    not every iteration (each read waited for all the work queued before it, 22 Dec)."""
    global _FL
    if _FL[0] is not flip:
        _FL = (flip, tuple(float(x) for x in (flip.tolist() if hasattr(flip, 'tolist') else flip)))  # (warm: a list)
    return _FL[1]


class _Costs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, P, Pn, torch_, ks, kp, room, expo, st):
        vw, zb, wp, flip, min_cos = st
        P, Pn = P.detach().contiguous(), Pn.detach().contiguous()
        LP = torch.cat([torch_.detach().reshape(1), ks.detach().reshape(1), kp.detach().reshape(1),
                        room.detach().reshape(12)]).contiguous()
        E = expo.detach().contiguous()
        N, NV = len(P), vw.n
        nb = triton.cdiv(N, BLOCK)
        cams = _cams(vw)
        scr = torch.empty(NV, N, 4, device=P.device, dtype=torch.float32)
        sav = torch.empty(N, 8, device=P.device, dtype=torch.float32)
        part = torch.empty(nb, 4, device=P.device, dtype=torch.float32)
        has_nrm = flip is not None and vw.nrm is not None
        fl = list(_signs(flip)) if has_nrm else [1.0, 1.0, 1.0]
        pk = pack(vw)
        wpt = wp.contiguous() if wp is not None else P
        _fwd[(nb,)](P, Pn, wpt, cams, E, LP, pk, zb, vw.valid, scr, sav, part,
                    N, NV, vw.H, vw.W, min_cos, KAPPA ** 2, fl[0], fl[1], fl[2],
                    HAS_NRM=has_nrm, HAS_WP=wp is not None, C=8, BLOCK=BLOCK, num_warps=2)
        s = part.sum(0)
        Z = s[1] * 3 + 1e-6
        Zn = s[3].clamp(min=1)
        ctx.save_for_backward(P, Pn, wpt, cams, E, LP, sav, Z, Zn, torch_.detach())
        ctx.st = (vw, zb, has_nrm, fl, wp is not None, min_cos)
        return s[0] / Z, s[2] / Zn

    @staticmethod
    def backward(ctx, gsh, gnc):
        P, Pn, wpt, cams, E, LP, sav, Z, Zn, tor = ctx.saved_tensors
        vw, zb, has_nrm, fl, has_wp, min_cos = ctx.st
        N, NV = len(P), vw.n
        nb = triton.cdiv(N, BLOCK)
        G = torch.stack([gsh.reshape(()) / Z, gnc.reshape(()) / Zn]).contiguous()
        gP = torch.empty_like(P)
        gPn = torch.empty_like(Pn)
        part = torch.empty(nb, 15 + 3 * NV, device=P.device, dtype=torch.float32)
        pk = pack(vw)
        _bwd[(nb,)](P, Pn, wpt, cams, E, LP, pk, zb, vw.valid, sav, G, gP, gPn, part,
                    N, NV, vw.H, vw.W, min_cos, KAPPA ** 2, fl[0], fl[1], fl[2],
                    HAS_NRM=has_nrm, HAS_WP=has_wp, C=8, BLOCK=BLOCK, num_warps=2)
        s = part.sum(0)
        g_torch = (s[0] * torch.sigmoid(tor + 3)).reshape(tor.shape)
        return (gP, gPn, g_torch, s[1].reshape(1), s[2].reshape(1), s[3:15].reshape(3, 4),
                s[15:].reshape(NV, 3), None)


def pack(vw):
    """The photo planes the two terms read, side by side per pixel (n, H, W, 8): colour 3, inner 1, MoGe's normal 3
    (zeros without one) and the deep mask 1 - 32 bytes, one memory sector. Read plane by plane, a sample's 32 reads in
    a photo were 32 scattered memory accesses, made for photos that do not see the sample too (22 Dec: the same
    numbers, the kernels ~2x faster). Made once per level (the planes do not change within one)."""
    pk = getattr(vw, '_pack', None)
    if pk is None:
        nrm = vw.nrm if vw.nrm is not None else torch.zeros_like(vw.img)
        pk = vw._pack = torch.cat([vw.img, vw.inner[:, None], nrm, deep_mask(vw)[:, None]], 1) \
            .permute(0, 2, 3, 1).contiguous()
    return pk


def deep_mask(vw):
    """irshape.normal_cost's 'well inside the cut-out' map (made once per level)."""
    if not hasattr(vw, 'deep'):
        import torch.nn.functional as tF
        k = 2 * max(2, 12 >> getattr(vw, 'level', 0)) + 1
        vw.deep = -tF.max_pool2d(-vw.mask[:, None], k, 1, k // 2)[:, 0].contiguous()
    return vw.deep


def costs(vw, light, P, Pn, zb, wp=None, flip=None, min_cos=0.3):
    """(irshade.cost_spec's shading term, irshape.normal_cost's term - 0 without flip) for samples P, Pn (N, 3) with
    the depth buffers zb (n, H, W) of the current surface. The normal term needs flip (MoGe's axis signs)."""
    if not vw.valid.is_contiguous():
        vw.valid = vw.valid.contiguous()
    return _Costs.apply(P, Pn, light.torch_, light.ks, light.kp, light.room, light.exp,
                        (vw, zb.contiguous(), wp, flip, min_cos))


# ------------------------------------------------------------------ the outline's projection and the surface samples
# The outline term projected every vertex into every photo with ~20 PyTorch operations (and ~30 more back), 2.3 ms of
# a 10 ms iteration at 87k vertices x 29 photos; the samples P, Pn gathered from the triangles with a backward that
# sorts its 300k indices (0.9 ms). One kernel each way here: the same formulas (float rounding apart), the vertices'
# gradients summed over the photos in registers; the samples' gradients by atomic adds (their order varies, as
# nvdiffrast's own atomic sums in the outline do: the step was never repeatable to the last bit, see irshape.SOLVER).

NEAR, FAR = 50.0, 2000.0  # irrefine.Views.clip's
CB = 256


@triton.jit(do_not_specialize=['N', 'NV'])
def _clip_fwd(X, CAM, CLIP, Z, N, NV, Wf, Hf, fpn, ffn, fmn, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    m = p < N
    x0 = tl.load(X + p * 3, mask=m, other=0.0)
    x1 = tl.load(X + p * 3 + 1, mask=m, other=0.0)
    x2 = tl.load(X + p * 3 + 2, mask=m, other=0.0)
    c = CAM + n * 16
    a = tl.load(c) * x0 + tl.load(c + 1) * x1 + tl.load(c + 2) * x2 + tl.load(c + 9)
    b = tl.load(c + 3) * x0 + tl.load(c + 4) * x1 + tl.load(c + 5) * x2 + tl.load(c + 10)
    zr = tl.load(c + 6) * x0 + tl.load(c + 7) * x1 + tl.load(c + 8) * x2 + tl.load(c + 11)
    zc = tl.maximum(zr, 1.0)
    u = a / zc * tl.load(c + 12) + tl.load(c + 14)
    v = b / zc * tl.load(c + 13) + tl.load(c + 15)
    o = CLIP + (n * N + p) * 4
    tl.store(o, (2.0 * u / Wf - 1.0) * zr, mask=m)
    tl.store(o + 1, (2.0 * v / Hf - 1.0) * zr, mask=m)
    tl.store(o + 2, (zr * fpn - ffn) / fmn, mask=m)
    tl.store(o + 3, zr, mask=m)
    tl.store(Z + n * N + p, zr, mask=m)


@triton.jit(do_not_specialize=['N', 'NV'])
def _clip_bwd(X, CAM, G, GZ, GX, PART, N, NV, Wf, Hf, az,
              HAS_GZ: tl.constexpr, POSE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    m = p < N
    x0 = tl.load(X + p * 3, mask=m, other=0.0)
    x1 = tl.load(X + p * 3 + 1, mask=m, other=0.0)
    x2 = tl.load(X + p * 3 + 2, mask=m, other=0.0)
    gx0 = tl.zeros([BLOCK], tl.float32)
    gx1 = tl.zeros([BLOCK], tl.float32)
    gx2 = tl.zeros([BLOCK], tl.float32)
    for n in range(NV):
        c = CAM + n * 16
        r00 = tl.load(c)
        r01 = tl.load(c + 1)
        r02 = tl.load(c + 2)
        r10 = tl.load(c + 3)
        r11 = tl.load(c + 4)
        r12 = tl.load(c + 5)
        r20 = tl.load(c + 6)
        r21 = tl.load(c + 7)
        r22 = tl.load(c + 8)
        fx = tl.load(c + 12)
        fy = tl.load(c + 13)
        a = r00 * x0 + r01 * x1 + r02 * x2 + tl.load(c + 9)
        b = r10 * x0 + r11 * x1 + r12 * x2 + tl.load(c + 10)
        zr = r20 * x0 + r21 * x1 + r22 * x2 + tl.load(c + 11)
        zc = tl.maximum(zr, 1.0)
        u = a / zc * fx + tl.load(c + 14)
        v = b / zc * fy + tl.load(c + 15)
        g = G + (n * N + p) * 4
        g0 = tl.load(g, mask=m, other=0.0)
        g1 = tl.load(g + 1, mask=m, other=0.0)
        g2 = tl.load(g + 2, mask=m, other=0.0)
        g3 = tl.load(g + 3, mask=m, other=0.0)
        if HAS_GZ:
            g3 += tl.load(GZ + n * N + p, mask=m, other=0.0)
        gu = g0 * (2.0 * zr / Wf)
        gv = g1 * (2.0 * zr / Hf)
        ga = gu * fx / zc
        gb = gv * fy / zc
        gzc = -(gu * fx * a + gv * fy * b) / (zc * zc)
        gz = g0 * (2.0 * u / Wf - 1.0) + g1 * (2.0 * v / Hf - 1.0) + g2 * az + g3 + tl.where(zr >= 1.0, gzc, 0.0)
        gx0 += r00 * ga + r10 * gb + r20 * gz
        gx1 += r01 * ga + r11 * gb + r21 * gz
        gx2 += r02 * ga + r12 * gb + r22 * gz
        if POSE:  # this block's share of the photo's R (g x^T) and t (g) gradients
            q = PART + (pid * NV + n) * 12
            tl.store(q, tl.sum(ga * x0))
            tl.store(q + 1, tl.sum(ga * x1))
            tl.store(q + 2, tl.sum(ga * x2))
            tl.store(q + 3, tl.sum(gb * x0))
            tl.store(q + 4, tl.sum(gb * x1))
            tl.store(q + 5, tl.sum(gb * x2))
            tl.store(q + 6, tl.sum(gz * x0))
            tl.store(q + 7, tl.sum(gz * x1))
            tl.store(q + 8, tl.sum(gz * x2))
            tl.store(q + 9, tl.sum(ga))
            tl.store(q + 10, tl.sum(gb))
            tl.store(q + 11, tl.sum(gz))
    tl.store(GX + p * 3, gx0, mask=m)
    tl.store(GX + p * 3 + 1, gx1, mask=m)
    tl.store(GX + p * 3 + 2, gx2, mask=m)


class _Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, R, t, f, c, H, W):
        X = X.detach().contiguous()
        n, N = len(R), len(X)
        cam = torch.cat([R.detach().reshape(n, 9), t.detach().reshape(n, 3), f.detach().reshape(n, 2),
                         c.detach().reshape(n, 2)], 1).contiguous()
        clip = torch.empty(n, N, 4, device=X.device, dtype=torch.float32)
        z = torch.empty(n, N, device=X.device, dtype=torch.float32)
        _clip_fwd[(triton.cdiv(N, CB), n)](X, cam, clip, z, N, n, float(W), float(H), FAR + NEAR, 2.0 * FAR * NEAR,
                                           FAR - NEAR, BLOCK=CB, num_warps=4)
        ctx.save_for_backward(X, cam)
        ctx.HW = (H, W)
        return clip, z

    @staticmethod
    def backward(ctx, gclip, gz):
        X, cam = ctx.saved_tensors
        H, W = ctx.HW
        n, N = len(cam), len(X)
        pose = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        nb = triton.cdiv(N, CB)
        gX = torch.empty_like(X)
        part = torch.empty(nb, n, 12, device=X.device, dtype=torch.float32) if pose else X
        g = gclip.contiguous() if gclip is not None else torch.zeros(n, N, 4, device=X.device)
        _clip_bwd[(nb,)](X, cam, g, gz.contiguous() if gz is not None else X, gX, part, N, n, float(W), float(H),
                         (FAR + NEAR) / (FAR - NEAR), HAS_GZ=gz is not None, POSE=pose, BLOCK=CB, num_warps=4)
        gR = gt = None
        if pose:
            s = part.sum(0)
            gR, gt = s[:, :9].reshape(n, 3, 3), s[:, 9:].contiguous()
        return gX, gR, gt, None, None, None, None


def clip(vw, X):
    """irrefine.Views.clip(X) for a Views or an irshape._Sub: (n, N, 4) clip coordinates and (n, N) depths,
    differentiable in X and in the photos' R and t (the camera fix's corrections)."""
    return _Clip.apply(X, vw.R, vw.t, vw.f, vw.c, vw.H, vw.W)


@triton.jit(do_not_specialize=['N'])
def _tri_fwd(V, F, FI, BW, OUT, N, NORM: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < N
    f = tl.load(FI + p, mask=m, other=0)
    i0 = tl.load(F + f * 3, mask=m, other=0)
    i1 = tl.load(F + f * 3 + 1, mask=m, other=0)
    i2 = tl.load(F + f * 3 + 2, mask=m, other=0)
    b0 = tl.load(BW + p * 3, mask=m, other=0.0)
    b1 = tl.load(BW + p * 3 + 1, mask=m, other=0.0)
    b2 = tl.load(BW + p * 3 + 2, mask=m, other=0.0)
    s0 = tl.load(V + i0 * 3, mask=m, other=0.0) * b0 + tl.load(V + i1 * 3, mask=m, other=0.0) * b1 \
        + tl.load(V + i2 * 3, mask=m, other=0.0) * b2
    s1 = tl.load(V + i0 * 3 + 1, mask=m, other=0.0) * b0 + tl.load(V + i1 * 3 + 1, mask=m, other=0.0) * b1 \
        + tl.load(V + i2 * 3 + 1, mask=m, other=0.0) * b2
    s2 = tl.load(V + i0 * 3 + 2, mask=m, other=0.0) * b0 + tl.load(V + i1 * 3 + 2, mask=m, other=0.0) * b1 \
        + tl.load(V + i2 * 3 + 2, mask=m, other=0.0) * b2
    if NORM:  # torch.nn.functional.normalize (eps 1e-12)
        d = tl.maximum(tl.sqrt(s0 * s0 + s1 * s1 + s2 * s2), 1e-12)
        s0 = s0 / d
        s1 = s1 / d
        s2 = s2 / d
    tl.store(OUT + p * 3, s0, mask=m)
    tl.store(OUT + p * 3 + 1, s1, mask=m)
    tl.store(OUT + p * 3 + 2, s2, mask=m)


@triton.jit(do_not_specialize=['N'])
def _tri_bwd(V, F, FI, BW, OUT, G, GV, N, NORM: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < N
    f = tl.load(FI + p, mask=m, other=0)
    i0 = tl.load(F + f * 3, mask=m, other=0)
    i1 = tl.load(F + f * 3 + 1, mask=m, other=0)
    i2 = tl.load(F + f * 3 + 2, mask=m, other=0)
    b0 = tl.load(BW + p * 3, mask=m, other=0.0)
    b1 = tl.load(BW + p * 3 + 1, mask=m, other=0.0)
    b2 = tl.load(BW + p * 3 + 2, mask=m, other=0.0)
    g0 = tl.load(G + p * 3, mask=m, other=0.0)
    g1 = tl.load(G + p * 3 + 1, mask=m, other=0.0)
    g2 = tl.load(G + p * 3 + 2, mask=m, other=0.0)
    if NORM:  # through normalize: (g - y (y . g)) / |s| (g / eps below eps)
        s0 = tl.load(V + i0 * 3, mask=m, other=0.0) * b0 + tl.load(V + i1 * 3, mask=m, other=0.0) * b1 \
            + tl.load(V + i2 * 3, mask=m, other=0.0) * b2
        s1 = tl.load(V + i0 * 3 + 1, mask=m, other=0.0) * b0 + tl.load(V + i1 * 3 + 1, mask=m, other=0.0) * b1 \
            + tl.load(V + i2 * 3 + 1, mask=m, other=0.0) * b2
        s2 = tl.load(V + i0 * 3 + 2, mask=m, other=0.0) * b0 + tl.load(V + i1 * 3 + 2, mask=m, other=0.0) * b1 \
            + tl.load(V + i2 * 3 + 2, mask=m, other=0.0) * b2
        nr = tl.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
        d = tl.maximum(nr, 1e-12)
        y0 = tl.load(OUT + p * 3, mask=m, other=0.0)
        y1 = tl.load(OUT + p * 3 + 1, mask=m, other=0.0)
        y2 = tl.load(OUT + p * 3 + 2, mask=m, other=0.0)
        yg = tl.where(nr > 1e-12, y0 * g0 + y1 * g1 + y2 * g2, 0.0)
        g0 = (g0 - y0 * yg) / d
        g1 = (g1 - y1 * yg) / d
        g2 = (g2 - y2 * yg) / d
    tl.atomic_add(GV + i0 * 3, g0 * b0, mask=m)
    tl.atomic_add(GV + i0 * 3 + 1, g1 * b0, mask=m)
    tl.atomic_add(GV + i0 * 3 + 2, g2 * b0, mask=m)
    tl.atomic_add(GV + i1 * 3, g0 * b1, mask=m)
    tl.atomic_add(GV + i1 * 3 + 1, g1 * b1, mask=m)
    tl.atomic_add(GV + i1 * 3 + 2, g2 * b1, mask=m)
    tl.atomic_add(GV + i2 * 3, g0 * b2, mask=m)
    tl.atomic_add(GV + i2 * 3 + 1, g1 * b2, mask=m)
    tl.atomic_add(GV + i2 * 3 + 2, g2 * b2, mask=m)


class _Tri(torch.autograd.Function):
    @staticmethod
    def forward(ctx, V, F, fi, bw, norm):
        V = V.detach().contiguous()
        N = len(fi)
        out = torch.empty(N, 3, device=V.device, dtype=torch.float32)
        _tri_fwd[(triton.cdiv(N, CB),)](V, F, fi, bw, out, N, NORM=norm, BLOCK=CB, num_warps=4)
        ctx.save_for_backward(V, F, fi, bw, out)
        ctx.norm = norm
        return out

    @staticmethod
    def backward(ctx, g):
        V, F, fi, bw, out = ctx.saved_tensors
        N = len(fi)
        gV = torch.zeros_like(V)
        _tri_bwd[(triton.cdiv(N, CB),)](V, F, fi, bw, out, g.contiguous(), gV, N, NORM=ctx.norm, BLOCK=CB, num_warps=4)
        return gV, None, None, None, None


def tri_sample(V, F, fi, bw, norm=False):
    """(V[F[fi]] * bw[..., None]).sum(1) - and normalised (as torch.nn.functional.normalize) when norm - for vertices
    V (nv, 3), faces F (nf, 3) int64, sampled faces fi (N,) int64 and barycentric weights bw (N, 3); differentiable in V."""
    return _Tri.apply(V, F.contiguous(), fi.contiguous(), bw.contiguous(), norm)


# ------------------------------------------------------------------ the outline term's per-pixel work
# Coverage, mismatch, gradient and the depth buffers' empty pixels took ~14 PyTorch kernels over every pixel of every
# photo each iteration (12M pixels at full size); three kernels here. The gradient is autograd's to the bit (the same
# operations in the same order), the term's value (only logged) the same to float rounding.
PB = 1024


@triton.jit
def _cover_k(R, COV, NP, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < NP
    tid = tl.load(R + p.to(tl.int64) * 4 + 3, mask=m, other=0.0)
    tl.store(COV + p, tl.where(tid > 0, 1.0, 0.0), mask=m)


@triton.jit
def _sil_k(A, M, VAL, INV, G, PART, NP, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    m = p < NP
    a = tl.load(A + p, mask=m, other=0.0)
    k = tl.load(M + p, mask=m, other=0.0)
    v = tl.load(VAL + p, mask=m, other=0.0)
    e = a - k
    # autograd's: (1 / norm) * valid (MulBackward), times 2 * e (PowBackward)
    tl.store(G + p, (tl.load(INV) * v) * (2.0 * e), mask=m)
    tl.store(PART + pid, tl.sum(e * e * v, 0))


@triton.jit
def _zfill_k(Z, COV, NP, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < NP
    c = tl.load(COV + p, mask=m, other=0.0)
    z = tl.load(Z + p, mask=m, other=0.0)
    tl.store(Z + p, tl.where(c > 0, z, 1e9), mask=m)


def cover(rast):
    """(rast[..., 3:] > 0).float(): the pixels the surface covers, (n, H, W, 1)."""
    n, H, W, _ = rast.shape
    out = torch.empty(n, H, W, 1, device=rast.device, dtype=torch.float32)
    NP = n * H * W
    _cover_k[(triton.cdiv(NP, PB),)](rast, out, NP, BLOCK=PB, num_warps=4)
    return out


def outline_term(aa, mask, valid, norm):
    """(((aa[..., 0] - mask) ** 2) * valid).sum() / norm for the antialiased coverage aa (n, H, W, 1), and its
    gradient in aa (what aa.backward needs)."""
    NP = aa.numel()
    nb = triton.cdiv(NP, PB)
    g = torch.empty_like(aa)
    part = torch.empty(nb, device=aa.device, dtype=torch.float32)
    inv = torch.ones_like(norm) / norm  # (DivBackward's grad / norm, the incoming grad 1)
    _sil_k[(nb,)](aa, mask.contiguous(), valid.contiguous(), inv, g, part, NP, BLOCK=PB, num_warps=4)
    return part.sum() / norm, g


def empty_far(zb, cov):
    """zb.masked_fill_(not covered, 1e9) in place, with cover's map."""
    NP = zb.numel()
    _zfill_k[(triton.cdiv(NP, PB),)](zb, cov, NP, BLOCK=PB, num_warps=4)
    return zb


def warm():
    """The kernels compiled (or read from the cache) now, for every variant the shape step uses, on a tiny scene."""
    from types import SimpleNamespace
    from irshade import Light
    n, H, W, dev = 2, 16, 16, 'cuda'
    R = torch.eye(3, device=dev).repeat(n, 1, 1)
    t = torch.tensor([[0.0, 0.0, 300.0]] * n, device=dev)
    vw = SimpleNamespace(n=n, H=H, W=W, R=R, t=t, f=torch.full((n, 2), 20.0, device=dev),
                         c=torch.full((n, 2), 8.0, device=dev), C=-torch.einsum('nji,nj->ni', R, t),
                         img=torch.full((n, 3, H, W), 0.3, device=dev), inner=torch.ones(n, H, W, device=dev),
                         valid=torch.ones(n, H, W, device=dev), mask=torch.ones(n, H, W, device=dev),
                         nrm=torch.zeros(n, 3, H, W, device=dev), level=2)
    vw.nrm[:, 2] = -1.0
    light = Light(n)
    P = torch.zeros(64, 3, device=dev, requires_grad=True)
    Pn = torch.tensor([[0.0, 0.0, -1.0]] * 64, device=dev, requires_grad=True)
    zb = torch.full((n, H, W), 1e9, device=dev)
    for flip, wp in ((None, None), ([1.0, 1.0, 1.0], None), ([1.0, 1.0, 1.0], torch.ones(64, device=dev))):
        sh, nc = costs(vw, light, P, Pn, zb, wp, flip)
        (sh + nc).backward()
    X = torch.zeros(5, 3, device=dev, requires_grad=True)
    dw = torch.zeros(n, 3, device=dev, requires_grad=True)
    for Rr in (R, R + dw[:, :, None]):  # (the camera fix's: R and t differentiated too)
        cl, zz = clip(SimpleNamespace(R=Rr, t=t + dw, f=vw.f, c=vw.c, H=H, W=W), X)
        (cl.sum() + zz.sum()).backward()
    rast = torch.zeros(n, H, W, 4, device=dev)
    cov = cover(rast)
    outline_term(cov, vw.mask, vw.valid, vw.valid.sum())
    empty_far(torch.zeros(n, H, W, 1, device=dev), cov)
    V = torch.rand(4, 3, device=dev, requires_grad=True)
    Fc = torch.tensor([[0, 1, 2], [1, 3, 2]], device=dev)
    fi, bw = torch.tensor([0, 1, 1], device=dev), torch.full((3, 3), 1 / 3, device=dev)
    for norm in (False, True):
        tri_sample(V, Fc, fi, bw, norm).sum().backward()
    torch.cuda.synchronize()
