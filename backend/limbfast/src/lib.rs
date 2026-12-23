//! Hot loops of the LimbScan outline hull (limbscan/hull.py), called from Python through ctypes (limbscan/fast.py).
//!
//! Every function does the same sums, in the same order and the same precision, as the numpy code it replaces, so
//! the grids come out the same cell for cell (fast.py falls back to numpy when this library is missing). No
//! dependencies: std threads only, so it builds offline on the server.

use std::sync::atomic::{AtomicUsize, Ordering};

/// A raw pointer that may cross threads: every worker reads shared inputs and writes its own part of the output.
#[derive(Clone, Copy)]
struct Ptr<T>(*mut T);
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}
impl<T> Ptr<T> {
    /// (a method, so that a closure takes the whole Ptr and not its raw pointer field)
    unsafe fn at(self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// Calls f(i) for i in 0..n on `threads` threads, handing out indices one at a time.
fn par_for<F: Fn(usize) + Sync>(n: usize, threads: usize, f: F) {
    let threads = threads.max(1).min(n.max(1));
    if threads == 1 {
        (0..n).for_each(&f);
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                f(i);
            });
        }
    });
}

fn threads_or_all(threads: i64) -> usize {
    if threads > 0 {
        threads as usize
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// One photo as carve() sees it.
struct View {
    r: [f32; 9],
    t: [f32; 3],
    p: [f64; 8], // fx fy cx cy k1 k2 p1 p2
    opencv: bool,
    mask: *const u8,
    slit: *const u8, // null: no slits
    h: i64,
    w: i64,
}
// (the masks are only read, by all the workers)
unsafe impl Sync for View {}

/// Pixel (column, row) of a world point in one photo, or None when it is behind the camera or off the photo:
/// hull._project after `X @ R.T + t` (numpy's float32 matrix product sums with FMA: x0*r0, then x1*r1 + that, then
/// x2*r2 + that; then + t), the lens maths in float64 where numpy promotes and float32 where it does not.
#[inline(always)]
fn pixel(v: &View, x: [f32; 3]) -> Option<(i64, i64)> {
    let row = |j: usize| -> f32 {
        let a = x[0] * v.r[3 * j];
        let a = x[1].mul_add(v.r[3 * j + 1], a);
        let a = x[2].mul_add(v.r[3 * j + 2], a);
        a + v.t[j]
    };
    let z = row(2);
    if !(z > 1.0) {
        return None;
    }
    let xn = row(0) / z;
    let yn = row(1) / z;
    let [fx, fy, cx, cy, k1, k2, p1, p2] = v.p;
    let (u, w) = if v.opencv {
        let r2: f32 = xn * xn + yn * yn;
        let r2d = r2 as f64;
        let rad = (1.0 + k1 * r2d) + (k2 * r2d) * r2d;
        let (xd, yd) = (xn as f64, yn as f64);
        let sx: f32 = r2 + (2.0f32 * xn) * xn;
        let sy: f32 = r2 + (2.0f32 * yn) * yn;
        let xu = (xd * rad + ((2.0 * p1) * xd) * yd) + p2 * (sx as f64);
        let yu = (yd * rad + p1 * (sy as f64)) + ((2.0 * p2) * xd) * yd;
        (fx * xu + cx, fy * yu + cy)
    } else {
        (fx * (xn as f64) + cx, fy * (yn as f64) + cy)
    };
    let (ui, vi) = (u.floor() as i64, w.floor() as i64);
    if ui >= 0 && vi >= 0 && ui < v.w && vi < v.h {
        Some((ui, vi))
    } else {
        None
    }
}

/// `(X - W) @ u > 10.0` in float32 (numpy's matrix-vector product sums in order, no FMA): beyond the wrist.
#[inline(always)]
fn beyond(x: [f32; 3], hand: &[f32; 6]) -> bool {
    let d = [x[0] - hand[0], x[1] - hand[1], x[2] - hand[2]];
    (d[0] * hand[3] + d[1] * hand[4]) + d[2] * hand[5] > 10.0
}

const BLOCK: usize = 4096;

/// hull._carve_slab for every x-slab of the grid xs × ys × zs: out[i, j, k] = 1.0 where the point is inside the limb.
/// rot: n×9 (R row-major), trans: n×3, params: n×8, opencv: n (0/1), masks/slits: n pointers to h×w bytes (slits
/// null when there are none; bit 0: one such photo carves a point beyond the wrist, bit 1: two do), hand: 6 floats
/// (wrist, unit direction) or null. Returns 0.
#[no_mangle]
pub unsafe extern "C" fn lf_carve2(
    nx: i64, ny: i64, nz: i64, xs: *const f32, ys: *const f32, zs: *const f32,
    nviews: i64, rot: *const f32, trans: *const f32, params: *const f64, opencv: *const u8,
    masks: *const *const u8, slits: *const *const u8, heights: *const i64, widths: *const i64,
    miss_share: f64, min_views: i64, miss_min: i64, hand: *const f32, hand_share: f64,
    out: *mut f32, threads: i64,
) -> i32 {
    let (nx, ny, nz, nv) = (nx as usize, ny as usize, nz as usize, nviews as usize);
    let xs = std::slice::from_raw_parts(xs, nx);
    let ys = std::slice::from_raw_parts(ys, ny);
    let zs = std::slice::from_raw_parts(zs, nz);
    let views: Vec<View> = (0..nv)
        .map(|i| {
            let mut r = [0f32; 9];
            let mut t = [0f32; 3];
            let mut p = [0f64; 8];
            r.copy_from_slice(std::slice::from_raw_parts(rot.add(9 * i), 9));
            t.copy_from_slice(std::slice::from_raw_parts(trans.add(3 * i), 3));
            p.copy_from_slice(std::slice::from_raw_parts(params.add(8 * i), 8));
            View {
                r, t, p,
                opencv: *opencv.add(i) != 0,
                mask: *masks.add(i),
                slit: if slits.is_null() { std::ptr::null() } else { *slits.add(i) },
                h: *heights.add(i),
                w: *widths.add(i),
            }
        })
        .collect();
    let views = &views;
    let hand: Option<[f32; 6]> = if hand.is_null() {
        None
    } else {
        let mut h = [0f32; 6];
        h.copy_from_slice(std::slice::from_raw_parts(hand, 6));
        Some(h)
    };
    let with_slits = !slits.is_null();
    let out = Ptr(out);
    let per_slab = ny * nz;
    par_for(nx, threads_or_all(threads), move |i| {
        let out = out;
        let slab = std::slice::from_raw_parts_mut(out.0.add(i * per_slab), per_slab);
        let mut seen = [0u16; BLOCK];
        let mut miss = [0u16; BLOCK];
        let mut slit_hit = [false; BLOCK];
        let mut gap = [0u16; BLOCK];
        let mut past = [false; BLOCK];
        let mut alive = [0u16; BLOCK];
        let mut c0 = 0;
        while c0 < per_slab {
            let n = BLOCK.min(per_slab - c0);
            seen[..n].fill(0);
            miss[..n].fill(0);
            slit_hit[..n].fill(false);
            gap[..n].fill(0);
            for c in 0..n {
                let g = c0 + c;
                past[c] = match &hand {
                    Some(h) => beyond([xs[i], ys[g / nz], zs[g % nz]], h),
                    None => false,
                };
                alive[c] = c as u16;
            }
            // a point stops being projected once it is certainly carved: more misses than its rule allows even if
            // every photo still to come sees it (its counts are then only ever read by the rule below, which gives
            // the same answer); 22 Dec: most of the box is air, out after 3 photos instead of all
            let mut na = n;
            for (k, v) in views.iter().enumerate() {
                let rest = nv - 1 - k;
                let mut w = 0;
                for q in 0..na {
                    let c = alive[q] as usize;
                    let g = c0 + c;
                    let x = [xs[i], ys[g / nz], zs[g % nz]];
                    if let Some((ui, vi)) = pixel(v, x) {
                        let o = (vi * v.w + ui) as usize;
                        seen[c] += 1;
                        if *v.mask.add(o) == 0 {
                            miss[c] += 1;
                        }
                        if with_slits {
                            let b = *v.slit.add(o);
                            slit_hit[c] |= b & 1 != 0;
                            gap[c] += (b >> 1) as u16;
                        }
                    }
                    let share = if past[c] { hand_share } else { miss_share };
                    if (miss[c] as f64) <= f64::max(miss_min as f64, share * (seen[c] as usize + rest) as f64)
                        && !(with_slits && past[c] && (slit_hit[c] || gap[c] > 1))
                    {
                        alive[w] = c as u16;
                        w += 1;
                    }
                }
                na = w;
            }
            for c in 0..n {
                let g = c0 + c;
                let past = past[c];
                let share = if past { hand_share } else { miss_share };
                let s = seen[c] as i64;
                let mut keep = s >= min_views && (miss[c] as f64) <= f64::max(miss_min as f64, share * s as f64);
                if with_slits && past && (slit_hit[c] || gap[c] > 1) {
                    keep = false;
                }
                slab[g] = if keep { 1.0 } else { 0.0 };
            }
            c0 += n;
        }
    });
    0
}

/// hull._funnel_blocked for all directions at once: free[i] = how many of the directions let a straight line leave
/// candidate cell idx[i] for nsteps cells without meeting the solid. q = round-half-even(idx + d * st), as numpy.
#[no_mangle]
pub unsafe extern "C" fn lf_funnel_free(
    m: i64, idx: *const i64, solid: *const u8, sx: i64, sy: i64, sz: i64,
    ndirs: i64, dirs: *const f64, nsteps: i64, free: *mut i16, threads: i64,
) -> i32 {
    lf_funnel_free_cap(m, idx, solid, sx, sy, sz, ndirs, dirs, nsteps, free, 0, threads)
}

/// lf_funnel_free, counting each cell's free directions only up to `cap` (> 0; 0: all): fill_funnels only asks
/// whether there are fewer than its share, and the free directions are the long walks (22 Dec).
#[no_mangle]
pub unsafe extern "C" fn lf_funnel_free_cap(
    m: i64, idx: *const i64, solid: *const u8, sx: i64, sy: i64, sz: i64,
    ndirs: i64, dirs: *const f64, nsteps: i64, free: *mut i16, cap: i64, threads: i64,
) -> i32 {
    let cap = if cap > 0 { cap as i16 } else { i16::MAX };
    let m = m as usize;
    let idx = std::slice::from_raw_parts(idx, 3 * m);
    let dirs = std::slice::from_raw_parts(dirs, 3 * ndirs as usize);
    let solid = Ptr(solid as *mut u8);
    let free = Ptr(free);
    let chunk = 4096;
    par_for((m + chunk - 1) / chunk, threads_or_all(threads), move |b| {
        let (solid, free) = (solid, free);
        for i in b * chunk..(m.min((b + 1) * chunk)) {
            let p = [idx[3 * i] as f64, idx[3 * i + 1] as f64, idx[3 * i + 2] as f64];
            let mut n = 0i16;
            for d in dirs.chunks_exact(3) {
                let mut blocked = false;
                for st in 1..=nsteps {
                    let s = st as f64;
                    let q = [
                        (p[0] + d[0] * s).round_ties_even() as i64,
                        (p[1] + d[1] * s).round_ties_even() as i64,
                        (p[2] + d[2] * s).round_ties_even() as i64,
                    ];
                    if q[0] >= 0 && q[1] >= 0 && q[2] >= 0 && q[0] < sx && q[1] < sy && q[2] < sz
                        && *solid.0.add(((q[0] * sy + q[1]) * sz + q[2]) as usize) != 0
                    {
                        blocked = true;
                        break;
                    }
                }
                if !blocked {
                    n += 1;
                    if n >= cap {
                        break;
                    }
                }
            }
            *free.0.add(i) = n;
        }
    });
    0
}

/// scipy.ndimage's 'reflect' border (abcd -> dcba|abcd|dcba), for lines longer than the filter reaches.
#[inline(always)]
fn reflect(i: i64, n: i64) -> usize {
    (if i < 0 { -i - 1 } else if i >= n { 2 * n - i - 1 } else { i }) as usize
}

/// scipy.ndimage.gaussian_filter of a 0/1 grid (nx, ny, nz) zero-padded by `pad` cells on every side, evaluated
/// only at the cells whose indices are multiples of `step` (out: ceil((n + 2 pad) / step) per axis, float32).
/// `w`: the 2 radius + 1 weights scipy hands to correlate1d. Every value is the one scipy gives at that cell: axis
/// 0, 1, 2 in turn, each in float64 as correlate1d sums a symmetric kernel ((a[i-t] + a[i+t]) * w, outermost
/// first, onto a[i] * w0) and rounded to float32 between axes. Returns 1 when a line is too short to reflect once.
/// Only where the filter reaches a non-zero cell is anything summed: every row along axis 2 carries the range of k
/// outside which it is all zero (the input's own rows, then the union over the rows each pass reads), and outside
/// it every sum is (0 + 0) * w = +0 (22 Dec: most of a forearm's fine grid is empty air; the same values).
#[no_mangle]
pub unsafe extern "C" fn lf_gauss_sub(
    nx: i64, ny: i64, nz: i64, input: *const u8, pad: i64, w: *const f64, radius: i64, step: i64,
    out: *mut f32, threads: i64,
) -> i32 {
    let r = radius as usize;
    let w = std::slice::from_raw_parts(w, 2 * r + 1);
    let fw = |t: usize| w[r - t]; // fw[-t] in correlate1d
    let n = [nx + 2 * pad, ny + 2 * pad, nz + 2 * pad];
    if n.iter().any(|&v| v <= radius) {
        return 1;
    }
    let st = step as usize;
    let m: Vec<usize> = n.iter().map(|&v| ((v + step - 1) / step) as usize).collect();
    let (n0, n1, n2) = (n[0] as usize, n[1] as usize, n[2] as usize);
    let (rx, ry, rz, p) = (nx as usize, ny as usize, nz as usize, pad as usize);
    let th = threads_or_all(threads);
    let src = std::slice::from_raw_parts(input, rx * ry * rz);
    // (lo, hi): the row is zero outside k in lo..hi (lo >= hi: all zero)
    const NONE: (u32, u32) = (u32::MAX, 0);
    let union = |a: (u32, u32), b: (u32, u32)| (a.0.min(b.0), a.1.max(b.1));
    // the input's rows, padded indices: ext0[i * n1 + j]
    let mut ext0 = vec![NONE; n0 * n1];
    let e0p = Ptr(ext0.as_mut_ptr());
    par_for(rx, th, |a| {
        for b in 0..ry {
            let row = &src[(a * ry + b) * rz..(a * ry + b + 1) * rz];
            if let Some(lo) = row.iter().position(|&v| v != 0) {
                let hi = rz - row.iter().rev().position(|&v| v != 0).unwrap();
                *e0p.at((a + p) * n1 + b + p) = ((lo + p) as u32, (hi + p) as u32);
            }
        }
    });
    let ext0 = &ext0;
    // a padded input row (i, j) as a slice indexed by padded k (valid for p <= k < p + rz), or None (all zero)
    let row0 = |i: usize, j: usize| -> Option<&[u8]> {
        if i < p || j < p || i >= p + rx || j >= p + ry {
            None
        } else {
            let o = ((i - p) * ry + (j - p)) * rz;
            Some(&src[o..o + rz])
        }
    };
    // axis 0: (m0, n1, n2)
    let mut a1 = vec![0f32; m[0] * n1 * n2];
    let mut ext1 = vec![NONE; m[0] * n1];
    let (a1p, e1p) = (Ptr(a1.as_mut_ptr()), Ptr(ext1.as_mut_ptr()));
    par_for(n1, th, |j| {
        let mut acc = vec![0f64; n2];
        for io in 0..m[0] {
            let i = (io * st) as i64;
            let mut e = ext0[i as usize * n1 + j];
            for t in 1..=r {
                e = union(e, ext0[reflect(i - t as i64, n[0]) * n1 + j]);
                e = union(e, ext0[reflect(i + t as i64, n[0]) * n1 + j]);
            }
            *e1p.at(io * n1 + j) = e;
            if e.0 >= e.1 {
                continue;
            }
            let (k0, k1) = (e.0 as usize, e.1 as usize);
            match row0(i as usize, j) {
                Some(c) => {
                    for k in k0..k1 {
                        acc[k] = c[k - p] as f64 * fw(0);
                    }
                }
                None => acc[k0..k1].fill(0.0),
            }
            for t in (1..=r).rev() {
                let wt = fw(t);
                // (a zero row adds (0 + 0) * w = +0, or leaves x + 0 = x: skipped)
                match (row0(reflect(i - t as i64, n[0]), j), row0(reflect(i + t as i64, n[0]), j)) {
                    (Some(lo), Some(hi)) => {
                        for k in k0..k1 {
                            acc[k] += (lo[k - p] as f64 + hi[k - p] as f64) * wt;
                        }
                    }
                    (Some(x), None) | (None, Some(x)) => {
                        for k in k0..k1 {
                            acc[k] += x[k - p] as f64 * wt;
                        }
                    }
                    (None, None) => {}
                }
            }
            let o = a1p.at((io * n1 + j) * n2);
            for k in k0..k1 {
                *o.add(k) = acc[k] as f32;
            }
        }
    });
    // axis 1: (m0, m1, n2)
    let mut a2 = vec![0f32; m[0] * m[1] * n2];
    let mut ext2 = vec![NONE; m[0] * m[1]];
    let (a2p, e2p) = (Ptr(a2.as_mut_ptr()), Ptr(ext2.as_mut_ptr()));
    let (a1, ext1) = (&a1, &ext1);
    par_for(m[0], th, |io| {
        let plane = &a1[io * n1 * n2..(io + 1) * n1 * n2];
        let ex = &ext1[io * n1..(io + 1) * n1];
        let row = |j: usize| -> Option<&[f32]> {
            if ex[j].0 >= ex[j].1 {
                None
            } else {
                Some(&plane[j * n2..(j + 1) * n2])
            }
        };
        let mut acc = vec![0f64; n2];
        for jo in 0..m[1] {
            let j = (jo * st) as i64;
            let mut e = ex[j as usize];
            for t in 1..=r {
                e = union(e, ex[reflect(j - t as i64, n[1])]);
                e = union(e, ex[reflect(j + t as i64, n[1])]);
            }
            *e2p.at(io * m[1] + jo) = e;
            if e.0 >= e.1 {
                continue;
            }
            let (k0, k1) = (e.0 as usize, e.1 as usize);
            match row(j as usize) {
                Some(c) => {
                    for k in k0..k1 {
                        acc[k] = c[k] as f64 * fw(0);
                    }
                }
                None => acc[k0..k1].fill(0.0),
            }
            for t in (1..=r).rev() {
                let wt = fw(t);
                match (row(reflect(j - t as i64, n[1])), row(reflect(j + t as i64, n[1]))) {
                    (Some(lo), Some(hi)) => {
                        for k in k0..k1 {
                            acc[k] += (lo[k] as f64 + hi[k] as f64) * wt;
                        }
                    }
                    (Some(x), None) | (None, Some(x)) => {
                        for k in k0..k1 {
                            acc[k] += x[k] as f64 * wt;
                        }
                    }
                    (None, None) => {}
                }
            }
            let o = a2p.at((io * m[1] + jo) * n2);
            for k in k0..k1 {
                *o.add(k) = acc[k] as f32;
            }
        }
    });
    // axis 2: (m0, m1, m2)
    let (a2, ext2) = (&a2, &ext2);
    let outp = Ptr(out);
    let lines = m[0] * m[1];
    let chunk = 64;
    par_for((lines + chunk - 1) / chunk, th, |b| {
        for l in b * chunk..lines.min((b + 1) * chunk) {
            let o = std::slice::from_raw_parts_mut(outp.at(l * m[2]), m[2]);
            let e = ext2[l];
            if e.0 >= e.1 {
                o.fill(0.0);
                continue;
            }
            let (k0, k1) = (e.0 as usize, e.1 as usize);
            let line = &a2[l * n2..(l + 1) * n2];
            for ko in 0..m[2] {
                let k = ko * st;
                // without reflection the taps are k-r..=k+r: all zero when that misses k0..k1
                if k >= r && k + r < n2 && (k + r < k0 || k >= k1 + r) {
                    o[ko] = 0.0;
                    continue;
                }
                let k = k as i64;
                let mut acc = line[k as usize] as f64 * fw(0);
                for t in (1..=r).rev() {
                    acc += (line[reflect(k - t as i64, n[2])] as f64 + line[reflect(k + t as i64, n[2])] as f64) * fw(t);
                }
                o[ko] = acc as f32;
            }
        }
    });
    0
}

/// np.repeat of a C-ordered (nx, ny, nz) byte grid r times along every axis: out is (r nx, r ny, r nz).
#[no_mangle]
pub unsafe extern "C" fn lf_upsample(nx: i64, ny: i64, nz: i64, src: *const u8, r: i64, out: *mut u8, threads: i64) -> i32 {
    let (nx, ny, nz, r) = (nx as usize, ny as usize, nz as usize, r as usize);
    if r == 0 {
        return 1;
    }
    let s = std::slice::from_raw_parts(src, nx * ny * nz);
    let (oy, oz) = (ny * r, nz * r);
    let op = Ptr(out);
    par_for(nx * r, threads_or_all(threads), |x| {
        let i = x / r;
        let plane = std::slice::from_raw_parts_mut(op.at(x * oy * oz), oy * oz);
        for j in 0..ny {
            let row = &s[(i * ny + j) * nz..(i * ny + j + 1) * nz];
            let (first, rest) = plane[j * r * oz..(j + 1) * r * oz].split_at_mut(oz);
            for (k, &v) in row.iter().enumerate() {
                first[k * r..(k + 1) * r].fill(v);
            }
            for b in rest.chunks_exact_mut(oz) {
                b.copy_from_slice(first);
            }
        }
    });
    0
}

/// np.argwhere for a C-ordered (nx, ny, nz) grid: of grid > thr for float32 (kind 1), of grid != 0 for bytes (kind
/// 0). numpy's (n, 3) int64 rows, in numpy's order, into out (room for cap rows); returns n, or -1 when out is too
/// small. With out null it only counts. Plane by plane on `threads` threads.
#[no_mangle]
pub unsafe extern "C" fn lf_argwhere(nx: i64, ny: i64, nz: i64, grid: *const u8, kind: i64, thr: f32, out: *mut i64,
                                     cap: i64, threads: i64) -> i64 {
    let (nx, ny, nz) = (nx as usize, ny as usize, nz as usize);
    let plane = ny * nz;
    let th = threads_or_all(threads);
    let gb = Ptr(grid as *mut u8);
    let gf = Ptr(grid as *mut f32);
    let on = move |o: usize| -> bool {
        if kind == 1 {
            *gf.at(o) > thr
        } else {
            *gb.at(o) != 0
        }
    };
    let mut counts = vec![0usize; nx];
    let cp = Ptr(counts.as_mut_ptr());
    par_for(nx, th, |i| {
        let mut c = 0usize;
        if kind == 1 {
            let s = std::slice::from_raw_parts(gf.at(i * plane), plane);
            for &v in s {
                c += (v > thr) as usize;
            }
        } else {
            let s = std::slice::from_raw_parts(gb.at(i * plane), plane);
            for &v in s {
                c += (v != 0) as usize;
            }
        }
        *cp.at(i) = c;
    });
    let total: usize = counts.iter().sum();
    if out.is_null() {
        return total as i64;
    }
    if total > cap as usize {
        return -1;
    }
    let mut start = vec![0usize; nx];
    for i in 1..nx {
        start[i] = start[i - 1] + counts[i - 1];
    }
    let start = &start;
    let op = Ptr(out);
    par_for(nx, th, |i| {
        let mut q = start[i];
        for j in 0..ny {
            for k in 0..nz {
                if on(i * plane + j * nz + k) {
                    let o = op.at(3 * q);
                    *o = i as i64;
                    *o.add(1) = j as i64;
                    *o.add(2) = k as i64;
                    q += 1;
                }
            }
        }
    });
    total as i64
}

/// The bounding box of the non-zero cells of a C-ordered (nx, ny, nz) byte grid: box = (x0, y0, z0, x1, y1, z1),
/// ends included. Returns 0, or 1 when there are none.
#[no_mangle]
pub unsafe extern "C" fn lf_bbox(nx: i64, ny: i64, nz: i64, grid: *const u8, bx: *mut i64, threads: i64) -> i32 {
    let (nx, ny, nz) = (nx as usize, ny as usize, nz as usize);
    let plane = ny * nz;
    let g = std::slice::from_raw_parts(grid, nx * plane);
    // per plane: (y0, z0, y1, z1) or none
    let mut per = vec![(usize::MAX, usize::MAX, 0usize, 0usize); nx];
    let pp = Ptr(per.as_mut_ptr());
    par_for(nx, threads_or_all(threads), |i| {
        let mut b = (usize::MAX, usize::MAX, 0usize, 0usize);
        for j in 0..ny {
            let row = &g[i * plane + j * nz..i * plane + (j + 1) * nz];
            if let Some(lo) = row.iter().position(|&v| v != 0) {
                let hi = nz - 1 - row.iter().rev().position(|&v| v != 0).unwrap();
                b = (b.0.min(j), b.1.min(lo), b.2.max(j), b.3.max(hi));
            }
        }
        *pp.at(i) = b;
    });
    let mut out = [i64::MAX, i64::MAX, i64::MAX, -1, -1, -1];
    for (i, b) in per.iter().enumerate() {
        if b.0 == usize::MAX {
            continue;
        }
        out[0] = out[0].min(i as i64);
        out[3] = i as i64;
        out[1] = out[1].min(b.0 as i64);
        out[2] = out[2].min(b.1 as i64);
        out[4] = out[4].max(b.2 as i64);
        out[5] = out[5].max(b.3 as i64);
    }
    if out[3] < 0 {
        return 1;
    }
    for (k, v) in out.iter().enumerate() {
        *bx.add(k) = *v;
    }
    0
}

/// numpy's (1 - z) * a + z * b, element by element in float32 (hull.limb_hull's blend of the two smoothings).
#[no_mangle]
pub unsafe extern "C" fn lf_zone_mix(n: i64, z: *const f32, a: *const f32, b: *const f32, out: *mut f32, threads: i64) -> i32 {
    let n = n as usize;
    let (z, a, b) = (std::slice::from_raw_parts(z, n), std::slice::from_raw_parts(a, n), std::slice::from_raw_parts(b, n));
    let op = Ptr(out);
    par_ranges(n, 1 << 16, threads_or_all(threads), |lo, hi| {
        let o = std::slice::from_raw_parts_mut(op.at(lo), hi - lo);
        for (q, i) in (lo..hi).enumerate() {
            o[q] = (1.0f32 - z[i]) * a[i] + z[i] * b[i];
        }
    });
    0
}

/// trimesh's (is_watertight, is_winding_consistent) of a mesh (graph.is_watertight on the face-edges (v0 v1),
/// (v1 v2), (v2 v0)): watertight when every vertex pair is the edge of exactly two face-edges, consistent when in
/// every pair of two the face-edges run opposite ways (a vertex joined to itself counts as opposite). flags[0],
/// flags[1] = 0/1. Returns 0, or -1 for a face with a vertex out of range.
#[no_mangle]
pub unsafe extern "C" fn lf_watertight(nv: i64, nf: i64, f: *const i64, flags: *mut u8) -> i32 {
    let (nv, nf) = (nv as usize, nf as usize);
    let f = std::slice::from_raw_parts(f, 3 * nf);
    if f.iter().any(|&v| v < 0 || v as usize >= nv) {
        return -1;
    }
    // face-edges bucketed by their lower vertex: (higher vertex, direction 0 lower->higher / 1 higher->lower / 2 none)
    let mut start = vec![0u32; nv + 1];
    let edge = |e: usize| -> (usize, usize) {
        let (fi, c) = (e / 3, e % 3);
        (f[3 * fi + c] as usize, f[3 * fi + (c + 1) % 3] as usize)
    };
    for e in 0..3 * nf {
        let (x, y) = edge(e);
        start[x.min(y) + 1] += 1;
    }
    for v in 0..nv {
        start[v + 1] += start[v];
    }
    let mut fill: Vec<u32> = start[..nv].to_vec();
    let mut ent = vec![(0u32, 0u8); 3 * nf];
    for e in 0..3 * nf {
        let (x, y) = edge(e);
        let lo = x.min(y);
        let dir = if x < y { 0u8 } else if x > y { 1 } else { 2 };
        ent[fill[lo] as usize] = (x.max(y) as u32, dir);
        fill[lo] += 1;
    }
    let (mut watertight, mut winding) = (true, true);
    for v in 0..nv {
        let b = &mut ent[start[v] as usize..start[v + 1] as usize];
        b.sort_unstable();
        let mut i = 0;
        while i < b.len() {
            let mut j = i + 1;
            while j < b.len() && b[j].0 == b[i].0 {
                j += 1;
            }
            if j - i != 2 {
                watertight = false;
            } else if b[i].1 != 2 && b[i].1 == b[i + 1].1 {
                winding = false;
            }
            i = j;
        }
    }
    *flags = watertight as u8;
    *flags.add(1) = winding as u8;
    0
}

/// trimesh's mesh volume (its mass properties' first integral: the sum over faces of cross_x * (a + b + c)_x / 6,
/// cross = (b - a) x (c - a)), summed in fixed chunks in order (the same value on any number of threads; trimesh sums
/// otherwise, so only the sign is used). NaN for a face with a vertex out of range.
#[no_mangle]
pub unsafe extern "C" fn lf_signed_volume(nv: i64, v: *const f64, nf: i64, f: *const i64, threads: i64) -> f64 {
    let (nv, nf) = (nv as usize, nf as usize);
    let v = std::slice::from_raw_parts(v, 3 * nv);
    let f = std::slice::from_raw_parts(f, 3 * nf);
    let chunk = 1 << 15;
    let nc = nf.div_ceil(chunk);
    let mut part = vec![0f64; nc];
    let pp = Ptr(part.as_mut_ptr());
    par_for(nc, threads_or_all(threads), |c| {
        let mut s = 0f64;
        for i in c * chunk..((c + 1) * chunk).min(nf) {
            let (ia, ib, ic) = (f[3 * i], f[3 * i + 1], f[3 * i + 2]);
            if ia < 0 || ib < 0 || ic < 0 || ia as usize >= nv || ib as usize >= nv || ic as usize >= nv {
                s = f64::NAN;
                break;
            }
            let (a, b, d) = (&v[3 * ia as usize..][..3], &v[3 * ib as usize..][..3], &v[3 * ic as usize..][..3]);
            let (u, w) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [d[0] - a[0], d[1] - a[1], d[2] - a[2]]);
            s += (u[1] * w[2] - u[2] * w[1]) * (a[0] + b[0] + d[0]);
        }
        *pp.at(c) = s;
    });
    part.iter().sum::<f64>() / 6.0
}

/// hull.clear_hollows' cell centres: origin + idx * voxel in float64, numpy's sums (out: n x 3).
#[no_mangle]
pub unsafe extern "C" fn lf_cell_centres(n: i64, idx: *const i64, origin: *const f64, voxel: f64, out: *mut f64, threads: i64) -> i32 {
    let n = n as usize;
    let idx = std::slice::from_raw_parts(idx, 3 * n);
    let o = [*origin, *origin.add(1), *origin.add(2)];
    let op = Ptr(out);
    par_ranges(n, 1 << 16, threads_or_all(threads), |lo, hi| {
        for i in lo..hi {
            for k in 0..3 {
                *op.at(3 * i + k) = o[k] + idx[3 * i + k] as f64 * voxel;
            }
        }
    });
    0
}

const FAR: u32 = u32::MAX;

/// Squared distance from every cell of an (nx, ny, nz) grid to the nearest target cell (target != 0), exact:
/// scipy.ndimage.distance_transform_edt(target == 0) ** 2 (u32::MAX where there is no target at all). One axis after
/// the other (the lower envelope of parabolas, Felzenszwalb & Huttenlocher), in integers.
#[no_mangle]
pub unsafe extern "C" fn lf_edt_sq(nx: i64, ny: i64, nz: i64, target: *const u8, out: *mut u32, threads: i64) -> i32 {
    let (nx, ny, nz) = (nx as usize, ny as usize, nz as usize);
    let th = threads_or_all(threads);
    let tg = Ptr(target as *mut u8);
    let o = Ptr(out);
    // along z (contiguous): distance to the nearest target in the line
    par_for(nx * ny, th, |l| {
        let (tg, o) = (tg, o);
        let t = std::slice::from_raw_parts(tg.0.add(l * nz), nz);
        let d = std::slice::from_raw_parts_mut(o.0.add(l * nz), nz);
        let mut last: i64 = -1;
        for k in 0..nz {
            if t[k] != 0 {
                last = k as i64;
            }
            d[k] = if last < 0 { FAR } else { ((k as i64 - last) * (k as i64 - last)) as u32 };
        }
        let mut next: i64 = -1;
        for k in (0..nz).rev() {
            if t[k] != 0 {
                next = k as i64;
            }
            if next >= 0 {
                let v = ((next - k as i64) * (next - k as i64)) as u32;
                if v < d[k] {
                    d[k] = v;
                }
            }
        }
    });
    // along y, then x: lines of `len` values `stride` apart
    let envelope = |base: usize, len: usize, stride: usize, f: &mut Vec<i64>, v: &mut Vec<usize>, z: &mut Vec<f64>| {
        let o = o;
        f.clear();
        for q in 0..len {
            let x = *o.0.add(base + q * stride);
            f.push(if x == FAR { i64::MAX } else { x as i64 });
        }
        v.clear();
        z.clear();
        for q in 0..len {
            if f[q] == i64::MAX {
                continue;
            }
            let fq = (f[q] + (q * q) as i64) as f64;
            loop {
                match v.last() {
                    None => {
                        v.push(q);
                        z.push(f64::NEG_INFINITY);
                        break;
                    }
                    Some(&p) => {
                        let s = (fq - (f[p] + (p * p) as i64) as f64) / (2.0 * (q as f64 - p as f64));
                        if s <= *z.last().unwrap() {
                            v.pop();
                            z.pop();
                        } else {
                            v.push(q);
                            z.push(s);
                            break;
                        }
                    }
                }
            }
        }
        if v.is_empty() {
            return;
        }
        let mut k = 0;
        for q in 0..len {
            while k + 1 < v.len() && z[k + 1] < q as f64 {
                k += 1;
            }
            let p = v[k] as i64;
            let d = (q as i64 - p) * (q as i64 - p) + f[p as usize];
            *o.0.add(base + q * stride) = d as u32;
        }
    };
    par_for(nx, th, |i| {
        let (mut f, mut v, mut z) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..nz {
            envelope(i * ny * nz + k, ny, nz, &mut f, &mut v, &mut z);
        }
    });
    par_for(ny, th, |j| {
        let (mut f, mut v, mut z) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..nz {
            envelope(j * nz + k, nx, ny * nz, &mut f, &mut v, &mut z);
        }
    });
    0
}

/// Union-find over runs, each set rooted at its lowest index (so a piece's root is its first run in C order).
struct Uf(Vec<u32>);
impl Uf {
    fn find(&mut self, mut a: u32) -> u32 {
        while self.0[a as usize] != a {
            let g = self.0[self.0[a as usize] as usize];
            self.0[a as usize] = g;
            a = g;
        }
        a
    }
    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a < b {
            self.0[b as usize] = a;
        } else if b < a {
            self.0[a as usize] = b;
        }
    }
}

/// Runs [start, end) along z of every line (x, y) of an nx x ny x nz grid, in C order: (runs, first run of each line).
fn line_runs(nl: usize, nz: usize, threads: usize, inside: &(dyn Fn(usize, usize) -> bool + Sync)) -> (Vec<(u32, u32)>, Vec<usize>) {
    let per: Vec<std::sync::Mutex<Vec<(u32, u32)>>> = (0..nl).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    let chunk = 256;
    par_for(nl.div_ceil(chunk), threads, |b| {
        for l in b * chunk..((b + 1) * chunk).min(nl) {
            let mut v = Vec::new();
            let mut z = 0;
            while z < nz {
                if inside(l, z) {
                    let s = z;
                    while z < nz && inside(l, z) {
                        z += 1;
                    }
                    v.push((s as u32, z as u32));
                } else {
                    z += 1;
                }
            }
            *per[l].lock().unwrap() = v;
        }
    });
    let mut runs = Vec::new();
    let mut first = Vec::with_capacity(nl + 1);
    for m in per {
        first.push(runs.len());
        runs.extend(m.into_inner().unwrap());
    }
    first.push(runs.len());
    (runs, first)
}

/// Joins the runs of neighbouring lines (y - 1 and x - 1) that share a cell: face-to-face pieces.
fn join_lines(uf: &mut Uf, runs: &[(u32, u32)], first: &[usize], nx: usize, ny: usize) {
    for x in 0..nx {
        for y in 0..ny {
            let l = x * ny + y;
            for m in [if y > 0 { Some(l - 1) } else { None }, if x > 0 { Some(l - ny) } else { None }].into_iter().flatten() {
                let (mut i, mut j) = (first[l], first[m]);
                while i < first[l + 1] && j < first[m + 1] {
                    let ((s1, e1), (s2, e2)) = (runs[i], runs[j]);
                    if s1 < e2 && s2 < e1 {
                        uf.join(i as u32, j as u32);
                    }
                    if e1 < e2 {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
            }
        }
    }
}

/// hull._main_solid: the largest piece of `occ` (cells joined face to face; of pieces of equal size the one whose first
/// cell in C order comes first, as scipy.ndimage.label numbers them and np.argmax picks among them), with its inner
/// holes filled (hull._fill_holes: every cell outside the piece that cannot reach the array's border through such
/// cells, face to face). Worked on runs of cells along z. out: 0/1 per cell. Returns 1 when no cell of occ is set (out
/// untouched), else 0.
#[no_mangle]
pub unsafe extern "C" fn lf_main_solid(nx: i64, ny: i64, nz: i64, occ: *const u8, out: *mut u8, threads: i64) -> i32 {
    let (nx, ny, nz) = (nx as usize, ny as usize, nz as usize);
    let (nl, th) = (nx * ny, threads_or_all(threads));
    let occ = std::slice::from_raw_parts(occ, nl * nz);
    // the pieces of occ
    let (runs, first) = line_runs(nl, nz, th, &|l, z| occ[l * nz + z] != 0);
    if runs.is_empty() {
        return 1;
    }
    let mut uf = Uf((0..runs.len() as u32).collect());
    join_lines(&mut uf, &runs, &first, nx, ny);
    let mut size = vec![0u64; runs.len()];
    let mut root = vec![0u32; runs.len()];
    for i in 0..runs.len() {
        root[i] = uf.find(i as u32);
        size[root[i] as usize] += (runs[i].1 - runs[i].0) as u64;
    }
    let mut best = 0u32;
    for i in 0..runs.len() {
        // (roots in the order of their pieces' first cells; strictly larger: of equal pieces the first stays)
        if root[i] == i as u32 && size[i] > size[best as usize] {
            best = i as u32;
        }
    }
    // the cells outside the piece (gaps between its runs, line by line), as pieces of their own
    let (main_r, main_f) = {
        let mut r = Vec::new();
        let mut f = Vec::with_capacity(nl + 1);
        for l in 0..nl {
            f.push(r.len());
            r.extend((first[l]..first[l + 1]).filter(|&i| root[i] == best).map(|i| runs[i]));
        }
        f.push(r.len());
        (r, f)
    };
    let mut gaps = Vec::new();
    let mut gf = Vec::with_capacity(nl + 1);
    for l in 0..nl {
        gf.push(gaps.len());
        let mut z = 0u32;
        for &(s, e) in &main_r[main_f[l]..main_f[l + 1]] {
            if s > z {
                gaps.push((z, s));
            }
            z = e;
        }
        if (z as usize) < nz {
            gaps.push((z, nz as u32));
        }
    }
    gf.push(gaps.len());
    let mut ug = Uf((0..gaps.len() as u32).collect());
    join_lines(&mut ug, &gaps, &gf, nx, ny);
    // the gap pieces that touch the array's border: the outside
    let mut outside = vec![false; gaps.len()];
    for x in 0..nx {
        for y in 0..ny {
            let l = x * ny + y;
            let edge = x == 0 || y == 0 || x + 1 == nx || y + 1 == ny;
            for i in gf[l]..gf[l + 1] {
                if edge || gaps[i].0 == 0 || gaps[i].1 as usize == nz {
                    let r = ug.find(i as u32);
                    outside[r as usize] = true;
                }
            }
        }
    }
    let out_run: Vec<bool> = (0..gaps.len()).map(|i| outside[ug.find(i as u32) as usize]).collect();
    let o = Ptr(out);
    par_for(nl, th, |l| {
        let line = std::slice::from_raw_parts_mut(o.at(l * nz), nz);
        line.iter_mut().for_each(|v| *v = 1);
        for i in gf[l]..gf[l + 1] {
            if out_run[i] {
                line[gaps[i].0 as usize..gaps[i].1 as usize].iter_mut().for_each(|v| *v = 0);
            }
        }
    });
    0
}

/// trimesh.points.remove_close's mask (what sample_surface_even keeps): of every pair of points at most r apart (as
/// scipy's cKDTree.query_pairs finds them: ((dx*dx + dy*dy) + dz*dz) <= r*r), the one in more such pairs is dropped,
/// the first of the pair (lower index) when both are in as many. Points found through a grid of cells a little larger
/// than r, so that every pair is in neighbouring cells. pts: n x 3 float64; keep: 0/1 per point. Returns 0.
#[no_mangle]
pub unsafe extern "C" fn lf_remove_close(n: i64, pts: *const f64, r: f64, keep: *mut u8, threads: i64) -> i32 {
    let n = n as usize;
    let p = std::slice::from_raw_parts(pts, 3 * n);
    let keep = Ptr(keep);
    if n == 0 {
        return 0;
    }
    let th = threads_or_all(threads);
    let rr = r * r;
    let h = r * (1.0 + 1e-6);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..n {
        for k in 0..3 {
            lo[k] = lo[k].min(p[3 * i + k]);
            hi[k] = hi[k].max(p[3 * i + k]);
        }
    }
    // cell coordinates shifted by one, so that the neighbours of the first cell are cells too
    let cell = |i: usize, k: usize| ((p[3 * i + k] - lo[k]) / h).floor() as i64 + 1;
    let dim: Vec<i64> = (0..3).map(|k| ((hi[k] - lo[k]) / h).floor() as i64 + 3).collect();
    let key = |x: i64, y: i64, z: i64| ((x * dim[1] + y) * dim[2] + z) as u64;
    let mut keys = vec![0u64; n];
    let kp = Ptr(keys.as_mut_ptr());
    par_for(n.div_ceil(65536), th, |b| {
        for i in b * 65536..((b + 1) * 65536).min(n) {
            *kp.at(i) = key(cell(i, 0), cell(i, 1), cell(i, 2));
        }
    });
    // by (key, index): a stable radix sort of the indices by key (the same order as sorting the pairs; 22 Dec: the
    // comparison sort was ~0.08 s of 0.17 for 1.2 M points)
    let order = radix_order(&keys, (dim[0] * dim[1] * dim[2]) as u64);
    // the occupied cells in key order, each with its first place in `order`
    let mut ukey: Vec<u64> = Vec::new();
    let mut start: Vec<usize> = Vec::new();
    for (j, &i) in order.iter().enumerate() {
        if ukey.last() != Some(&keys[i as usize]) {
            ukey.push(keys[i as usize]);
            start.push(j);
        }
    }
    start.push(n);
    // calls f(j) for every other point j at most r from point i
    let near = |i: usize, f: &mut dyn FnMut(usize)| {
        let (cx, cy, cz) = (cell(i, 0), cell(i, 1), cell(i, 2));
        for dx in -1..=1 {
            for dy in -1..=1 {
                let (k0, k1) = (key(cx + dx, cy + dy, cz - 1), key(cx + dx, cy + dy, cz + 1));
                let mut c = ukey.partition_point(|&k| k < k0);
                while c < ukey.len() && ukey[c] <= k1 {
                    for &j in &order[start[c]..start[c + 1]] {
                        let j = j as usize;
                        if j == i {
                            continue;
                        }
                        let d0 = p[3 * i] - p[3 * j];
                        let d1 = p[3 * i + 1] - p[3 * j + 1];
                        let d2 = p[3 * i + 2] - p[3 * j + 2];
                        if (d0 * d0 + d1 * d1) + d2 * d2 <= rr {
                            f(j);
                        }
                    }
                    c += 1;
                }
            }
        }
    };
    // how many close pairs each point is in, then which points lose a pair
    let mut deg = vec![0u32; n];
    let dp = Ptr(deg.as_mut_ptr());
    let chunk = 4096;
    par_for(n.div_ceil(chunk), th, |b| {
        for i in b * chunk..((b + 1) * chunk).min(n) {
            let mut c = 0u32;
            near(i, &mut |_| c += 1);
            *dp.at(i) = c;
        }
    });
    let deg = &deg;
    par_for(n.div_ceil(chunk), th, |b| {
        for i in b * chunk..((b + 1) * chunk).min(n) {
            let mut out = false;
            if deg[i] > 0 {
                near(i, &mut |j| {
                    // pair (min, max): the lower index is dropped when its count is at least the other's
                    if (i < j && deg[i] >= deg[j]) || (i > j && deg[i] > deg[j]) {
                        out = true;
                    }
                });
            }
            *keep.at(i) = (!out) as u8;
        }
    });
    0
}

/// Every face-edge (face f's edges (v0 v1), (v1 v2), (v2 v0), as trimesh's edges_sorted rows 3f..3f+2) with its
/// sorted vertex pair, sorted by that pair: (low, high, face-edge row). Bucketed by the low vertex, each bucket sorted
/// (the same order as one sort of them all: 22 Dec, 1.1 M face-edges ~60 ms -> ~10 ms). None for a negative vertex.
fn sorted_edges(f: &[i64], nf: usize) -> Option<Vec<(i64, i64, u32)>> {
    if f.iter().any(|&v| v < 0) {
        return None;
    }
    let nv = f.iter().copied().max().map_or(0, |m| m as usize + 1);
    let mut start = vec![0u32; nv + 1];
    for i in 0..nf {
        let (a, b, c) = (f[3 * i], f[3 * i + 1], f[3 * i + 2]);
        for (x, y) in [(a, b), (b, c), (c, a)] {
            start[x.min(y) as usize + 1] += 1;
        }
    }
    for v in 0..nv {
        start[v + 1] += start[v];
    }
    let mut fill: Vec<u32> = start[..nv].to_vec();
    let mut e: Vec<(i64, i64, u32)> = vec![(0, 0, 0); 3 * nf];
    for i in 0..nf {
        let (a, b, c) = (f[3 * i], f[3 * i + 1], f[3 * i + 2]);
        for (j, (x, y)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let lo = x.min(y) as usize;
            e[fill[lo] as usize] = (x.min(y), x.max(y), (3 * i + j) as u32);
            fill[lo] += 1;
        }
    }
    for v in 0..nv {
        e[start[v] as usize..start[v + 1] as usize].sort_unstable();
    }
    Some(e)
}

/// trimesh's mesh.split's component labels, as scipy's connected_components numbers them (in the order of each
/// piece's first face): faces joined across every edge that exactly two face-edges share (trimesh's face_adjacency:
/// group_rows(edges_sorted, require_count=2)). Returns the number of pieces (22 Dec: 0.6 s -> ~0.03 s for the hull's
/// fine surface).
#[no_mangle]
pub unsafe extern "C" fn lf_face_labels(nf: i64, f: *const i64, labels: *mut i32) -> i64 {
    let nf = nf as usize;
    let f = std::slice::from_raw_parts(f, 3 * nf);
    let labels = std::slice::from_raw_parts_mut(labels, nf);
    let Some(e) = sorted_edges(f, nf) else {
        return -1;
    };
    let mut parent: Vec<u32> = (0..nf as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    let mut i = 0;
    while i < e.len() {
        let mut j = i + 1;
        while j < e.len() && e[j].0 == e[i].0 && e[j].1 == e[i].1 {
            j += 1;
        }
        if j - i == 2 {
            let (a, b) = (find(&mut parent, e[i].2 / 3), find(&mut parent, e[i + 1].2 / 3));
            if a != b {
                parent[a.max(b) as usize] = a.min(b);
            }
        }
        i = j;
    }
    let mut lab = vec![-1i32; nf];
    let mut next = 0i32;
    for x in 0..nf {
        let r = find(&mut parent, x as u32) as usize;
        if lab[r] < 0 {
            lab[r] = next;
            next += 1;
        }
        labels[x] = lab[r];
    }
    next as i64
}

/// For every face-edge (trimesh's edges_sorted rows), how many face-edges share its vertex pair (hull.watertight's
/// np.unique(edges_sorted, axis=0, return_counts=True)[2][inverse]).
#[no_mangle]
pub unsafe extern "C" fn lf_edge_counts(nf: i64, f: *const i64, counts: *mut i32) -> i32 {
    let nf = nf as usize;
    let f = std::slice::from_raw_parts(f, 3 * nf);
    let counts = std::slice::from_raw_parts_mut(counts, 3 * nf);
    let Some(e) = sorted_edges(f, nf) else {
        return -1;
    };
    let mut i = 0;
    while i < e.len() {
        let mut j = i + 1;
        while j < e.len() && e[j].0 == e[i].0 && e[j].1 == e[i].1 {
            j += 1;
        }
        for k in i..j {
            counts[e[k].2 as usize] = (j - i) as i32;
        }
        i = j;
    }
    0
}

/// 0..n ordered by keys[i] (ties by index): least-significant-digit radix sort, 11 bits a pass, of (key, index) pairs.
fn radix_order(keys: &[u64], maxkey: u64) -> Vec<u32> {
    let n = keys.len();
    let mut a: Vec<(u64, u32)> = keys.iter().enumerate().map(|(i, &k)| (k, i as u32)).collect();
    let mut b: Vec<(u64, u32)> = vec![(0, 0); n];
    let bits = 64 - maxkey.leading_zeros();
    let mut shift = 0;
    while shift < bits {
        let mut count = vec![0usize; 2049];
        for &(k, _) in &a {
            count[((k >> shift) & 2047) as usize + 1] += 1;
        }
        for d in 0..2048 {
            count[d + 1] += count[d];
        }
        for &(k, i) in &a {
            let d = ((k >> shift) & 2047) as usize;
            b[count[d]] = (k, i);
            count[d] += 1;
        }
        std::mem::swap(&mut a, &mut b);
        shift += 11;
    }
    a.into_iter().map(|(_, i)| i).collect()
}

/// trimesh.sample.sample_surface(mesh, n, seed)'s points and faces from its random numbers (pick = random(n), rl =
/// random((n, 2, 1)), drawn by the caller in that order) and the faces' cumulative areas wc (np.cumsum(area_faces)):
/// numpy's operations in numpy's order - the face by searchsorted(wc, pick * wc[-1]), the point o + e1 r0 + e2 r1
/// with both r folded back when r0 + r1 > 1 - so the same float64 bits (22 Dec: 1.2 M points 0.22 s in numpy).
#[no_mangle]
pub unsafe extern "C" fn lf_sample_surface(nv: i64, v: *const f64, nf: i64, f: *const i64, wc: *const f64, n: i64,
                                           pick: *const f64, rl: *const f64, pts: *mut f64, fi: *mut i64,
                                           threads: i64) -> i32 {
    let (nv, nf, n) = (nv as usize, nf as usize, n as usize);
    if nf == 0 {
        return 1;
    }
    let v = std::slice::from_raw_parts(v, 3 * nv);
    let f = std::slice::from_raw_parts(f, 3 * nf);
    let wc = std::slice::from_raw_parts(wc, nf);
    let pick = std::slice::from_raw_parts(pick, n);
    let rl = std::slice::from_raw_parts(rl, 2 * n);
    let total = wc[nf - 1];
    let (po, fo) = (Ptr(pts), Ptr(fi));
    let chunk = 16384;
    par_for(n.div_ceil(chunk), threads_or_all(threads), |b| {
        for i in b * chunk..((b + 1) * chunk).min(n) {
            let x = pick[i] * total;
            let k = wc.partition_point(|&w| w < x).min(nf - 1); // (np.searchsorted, side left)
            let (a, b1, c) = (f[3 * k] as usize, f[3 * k + 1] as usize, f[3 * k + 2] as usize);
            let (mut r0, mut r1) = (rl[2 * i], rl[2 * i + 1]);
            if r0 + r1 > 1.0 {
                r0 -= 1.0;
                r1 -= 1.0;
            }
            let (r0, r1) = (r0.abs(), r1.abs());
            for j in 0..3 {
                let o = v[3 * a + j];
                let e1 = v[3 * b1 + j] - o;
                let e2 = v[3 * c + j] - o;
                *po.at(3 * i + j) = (e1 * r0 + e2 * r1) + o;
            }
            *fo.at(i) = k as i64;
        }
    });
    0
}

/// hull.clear_hollows, one photo: the rays from its camera centre c to every cell centre p (n x 3 float64), as numpy
/// builds them: rays[i] = [c, p_i - c] rounded to float32 (n x 6).
#[no_mangle]
pub unsafe extern "C" fn lf_view_rays(n: i64, p: *const f64, c: *const f64, rays: *mut f32, threads: i64) -> i32 {
    let n = n as usize;
    let p = std::slice::from_raw_parts(p, 3 * n);
    let c = [*c, *c.add(1), *c.add(2)];
    let o = Ptr(rays);
    let chunk = 16384;
    par_for(n.div_ceil(chunk), threads_or_all(threads), |b| {
        for i in b * chunk..((b + 1) * chunk).min(n) {
            let r = std::slice::from_raw_parts_mut(o.at(6 * i), 6);
            for k in 0..3 {
                r[k] = c[k] as f32;
                r[3 + k] = (p[3 * i + k] - c[k]) as f32;
            }
        }
    });
    0
}

/// hull.clear_hollows, one photo: seen[i] += 1 where its ray met the stereo surface (t_hit th, finite) at a face
/// turned to the camera (-(normal . D) > 0.2 |D|) more than tol mm behind the cell ((th - 1) |D| > tol), with
/// D = p_i - c: numpy's sums in numpy's order and precision (|D| = sqrt((dx*dx + dy*dy) + dz*dz) in float64, the
/// normal promoted to float64, th - 1 in float32).
#[no_mangle]
pub unsafe extern "C" fn lf_hollow_seen(n: i64, p: *const f64, c: *const f64, th: *const f32, nrm: *const f32, tol: f64,
                                        seen: *mut i16, threads: i64) -> i32 {
    let n = n as usize;
    let p = std::slice::from_raw_parts(p, 3 * n);
    let th = std::slice::from_raw_parts(th, n);
    let nrm = std::slice::from_raw_parts(nrm, 3 * n);
    let c = [*c, *c.add(1), *c.add(2)];
    let o = Ptr(seen);
    let chunk = 16384;
    par_for(n.div_ceil(chunk), threads_or_all(threads), |b| {
        for i in b * chunk..((b + 1) * chunk).min(n) {
            let t = th[i];
            if !t.is_finite() {
                continue;
            }
            let d = [p[3 * i] - c[0], p[3 * i + 1] - c[1], p[3 * i + 2] - c[2]];
            let l = ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt();
            let facing = (nrm[3 * i] as f64 * d[0] + nrm[3 * i + 1] as f64 * d[1]) + nrm[3 * i + 2] as f64 * d[2];
            if -facing > 0.2 * l && ((t - 1.0f32) as f64) * l > tol {
                *o.at(i) += 1;
            }
        }
    });
    0
}

/// measure.section_at's faces to cut by the plane through o with normal nrm: those with a vertex at most `margin`
/// above it and one at most `margin` below it ((v - o) . nrm), in face order, into out (nf long); returns how many,
/// or -1 for a face with a vertex out of range. With a margin above trimesh's tolerance (1e-8) this is a superset of
/// the faces trimesh.intersections.mesh_plane cuts, which it decides itself as before, from its own sums: passed as
/// its local_faces, the same segments in the same order, without sorting and coding every face of the mesh
/// (21 Dec: 205 sections of a 120 000-face hand 0.53 -> s).
#[no_mangle]
pub unsafe extern "C" fn lf_plane_faces(nv: i64, v: *const f64, nf: i64, f: *const i64, o: *const f64, nrm: *const f64,
                                        margin: f64, out: *mut i64) -> i64 {
    let v = std::slice::from_raw_parts(v, 3 * nv as usize);
    let f = std::slice::from_raw_parts(f, 3 * nf as usize);
    let (o, n) = ([*o, *o.add(1), *o.add(2)], [*nrm, *nrm.add(1), *nrm.add(2)]);
    let d: Vec<f64> = v.chunks_exact(3).map(|p| (p[0] - o[0]) * n[0] + (p[1] - o[1]) * n[1] + (p[2] - o[2]) * n[2]).collect();
    let mut k = 0usize;
    for (j, t) in f.chunks_exact(3).enumerate() {
        let (Some(&a), Some(&b), Some(&c)) = (d.get(t[0] as usize), d.get(t[1] as usize), d.get(t[2] as usize)) else {
            return -1;
        };
        if a.min(b).min(c) <= margin && a.max(b).max(c) >= -margin {
            *out.add(k) = j as i64;
            k += 1;
        }
    }
    k as i64
}

/// Calls f(lo, hi) for consecutive ranges of 0..n, `chunk` indices each, on `threads` threads.
fn par_ranges<F: Fn(usize, usize) + Sync>(n: usize, chunk: usize, threads: usize, f: F) {
    let chunk = chunk.max(1);
    par_for((n + chunk - 1) / chunk, threads, |c| f(c * chunk, ((c + 1) * chunk).min(n)));
}

/// hull.round_crests: the vertices along sharp convex crests, and `rings` rings of neighbours around them, smoothed
/// `iters` times (each halfway to the mean of its neighbours, all from the previous sweep's positions), the others
/// where they were. trimesh's and scipy's numbers in their order, so the same float64 bits (22 Dec: 0.18-0.36 s a
/// hull in numpy):
/// - face normals: np.cross of (v1 - v0, v2 - v1) (each product rounded, then subtracted), unitized with the norm
///   sqrt((x x + y y) + z z) (OpenBLAS's gemv sums its 3 products in that order) times its reciprocal; zero when the
///   norm is not above zero_tol (trimesh.util.TOL_ZERO);
/// - crests: faces adjacent across an edge exactly two face-edges share (trimesh's face_adjacency), the angle
///   |arccos(clip(n_a . n_b, -1, 1))| above ang_min, convex: the free vertex of the later face minus the edge's
///   lower vertex, dotted with the earlier face's normal, below merge_tol (trimesh.tol.merge);
/// - neighbours: every vertex pair an edge joins (trimesh's edges_unique), each vertex's in ascending order (scipy's
///   CSR rows), summed from 0.0 in that order and divided by their number (at least 1). A face that repeats a vertex
///   (merged vertices) gives an edge from a vertex to itself: scipy's matrix holds it twice (2.0), so the vertex
///   counts itself twice, in its place in the order.
/// Writes every vertex into out (nv x 3) and returns the number of crest edges (0: nothing moves), or -1 when a face
/// names a vertex out of range (trimesh's own code then).
#[no_mangle]
pub unsafe extern "C" fn lf_round_crests(nv: i64, v: *const f64, nf: i64, f: *const i64, ang_min: f64, merge_tol: f64,
                                         zero_tol: f64, rings: i64, iters: i64, out: *mut f64, threads: i64) -> i64 {
    let (nv, nf) = (nv as usize, nf as usize);
    let v = std::slice::from_raw_parts(v, 3 * nv);
    let f = std::slice::from_raw_parts(f, 3 * nf);
    let out = std::slice::from_raw_parts_mut(out, 3 * nv);
    let threads = threads_or_all(threads);
    if f.iter().any(|&x| x < 0 || x as usize >= nv) {
        return -1;
    }
    // face normals
    let mut nrm = vec![0f64; 3 * nf];
    {
        let np_ = Ptr(nrm.as_mut_ptr());
        par_ranges(nf, 8192, threads, |lo, hi| {
            for i in lo..hi {
                let p = |k: i64| {
                    let k = 3 * k as usize;
                    [v[k], v[k + 1], v[k + 2]]
                };
                let (p0, p1, p2) = (p(f[3 * i]), p(f[3 * i + 1]), p(f[3 * i + 2]));
                let a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let b = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
                let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                let norm = ((c[0] * c[0] + c[1] * c[1]) + c[2] * c[2]).sqrt();
                if norm > zero_tol {
                    let r = 1.0 / norm;
                    for k in 0..3 {
                        *np_.at(3 * i + k) = c[k] * r;
                    }
                }
            }
        });
    }
    // every face-edge by its vertex pair (low * nv + high)
    let keys: Vec<u64> = (0..3 * nf)
        .map(|r| {
            let (i, j) = (r / 3, r % 3);
            let (x, y) = (f[3 * i + j] as u64, f[3 * i + (j + 1) % 3] as u64);
            x.min(y) * nv as u64 + x.max(y)
        })
        .collect();
    let order = radix_order(&keys, (nv as u64) * (nv as u64));
    let mut sel = vec![false; nv];
    let mut crests = 0i64;
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(3 * nf / 2 + 16);
    let mut i = 0;
    while i < order.len() {
        let k = keys[order[i] as usize];
        let mut j = i + 1;
        while j < order.len() && keys[order[j] as usize] == k {
            j += 1;
        }
        let (lo, hi) = ((k / nv as u64) as usize, (k % nv as u64) as usize);
        pairs.push((lo as u32, hi as u32));
        if j - i == 2 {
            let (f0, f1) = (order[i] as usize / 3, order[i + 1] as usize / 3);
            if f0 != f1 {
                let (fa, fb) = (f0.min(f1), f0.max(f1));
                let (na, nb) = (&nrm[3 * fa..3 * fa + 3], &nrm[3 * fb..3 * fb + 3]);
                let d = ((na[0] * nb[0] + na[1] * nb[1]) + na[2] * nb[2]).clamp(-1.0, 1.0);
                if d.acos().abs() > ang_min {
                    // (trimesh: the one vertex of the face that is neither end of the edge)
                    let Some(u) = f[3 * fb..3 * fb + 3].iter().map(|&x| x as usize).find(|&x| x != lo && x != hi) else {
                        return -1;
                    };
                    let w = [v[3 * u] - v[3 * lo], v[3 * u + 1] - v[3 * lo + 1], v[3 * u + 2] - v[3 * lo + 2]];
                    if ((w[0] * na[0] + w[1] * na[1]) + w[2] * na[2]) < merge_tol {
                        sel[lo] = true;
                        sel[hi] = true;
                        crests += 1;
                    }
                }
            }
        }
        i = j;
    }
    out.copy_from_slice(v);
    if crests == 0 {
        return 0;
    }
    // each vertex's neighbours, ascending, with their weight (2 for the vertex itself, see above)
    let mut start = vec![0usize; nv + 1];
    for &(a, b) in &pairs {
        start[a as usize + 1] += 1;
        if b != a {
            start[b as usize + 1] += 1;
        }
    }
    for x in 0..nv {
        start[x + 1] += start[x];
    }
    let mut fill = start.clone();
    let mut nb = vec![(0u32, 0f64); start[nv]];
    for &(a, b) in &pairs {
        if a == b {
            nb[fill[a as usize]] = (a, 2.0);
            fill[a as usize] += 1;
            continue;
        }
        nb[fill[a as usize]] = (b, 1.0);
        fill[a as usize] += 1;
        nb[fill[b as usize]] = (a, 1.0);
        fill[b as usize] += 1;
    }
    drop(fill);
    for x in 0..nv {
        nb[start[x]..start[x + 1]].sort_unstable_by_key(|e| e.0);
    }
    for _ in 0..rings {
        let old = sel.clone();
        for x in 0..nv {
            if !old[x] && nb[start[x]..start[x + 1]].iter().any(|&(y, _)| old[y as usize]) {
                sel[x] = true;
            }
        }
    }
    let idx: Vec<usize> = (0..nv).filter(|&x| sel[x]).collect();
    let mut new = vec![0f64; 3 * idx.len()];
    for _ in 0..iters {
        {
            let cur: &[f64] = out;
            let np_ = Ptr(new.as_mut_ptr());
            let (idx, start, nb) = (&idx, &start, &nb);
            par_ranges(idx.len(), 4096, threads, move |lo, hi| {
                for t in lo..hi {
                    let x = idx[t];
                    let row = &nb[start[x]..start[x + 1]];
                    let d = row.iter().map(|e| e.1).sum::<f64>().max(1.0);
                    for k in 0..3 {
                        let mut s = 0.0f64;
                        for &(y, w) in row {
                            s += w * cur[3 * y as usize + k];
                        }
                        *np_.at(3 * t + k) = 0.5 * cur[3 * x + k] + 0.5 * (s / d);
                    }
                }
            });
        }
        for (t, &x) in idx.iter().enumerate() {
            out[3 * x..3 * x + 3].copy_from_slice(&new[3 * t..3 * t + 3]);
        }
    }
    crests
}

/// postprocess's normal orientation (fastgeo.orient_normals) after its k-nearest-neighbour query: scipy's minimum
/// spanning tree of the k-NN graph weighted by 1 - |n_i . n_j| + 1e-6, the signs propagated from each piece's lowest
/// point along it. The same tree as scipy's: its Kruskal takes the edges in a stable sort by weight of the symmetric
/// CSR matrix (rows in order, columns sorted), i.e. by (weight, lower point, higher point) - here the undirected
/// edges in that order (radix sort, stable, of the edges listed by (lower, higher)). The weight as numpy sums it:
/// ((x0 y0 + x1 y1) + x2 y2). Each point then takes its tree parent's final sign (flipped when its normal dotted
/// with the parent's, summed in that order, is below 0): the signs do not depend on the order the tree is walked in.
/// idx: n x (k + 1) neighbours (cKDTree's, the point itself usually first; a point listed as its own neighbour adds
/// nothing). nrm (n x 3) is turned in place. Returns 0, or -1 (an index out of range, a weight not a number: nrm
/// untouched, the caller uses scipy).
#[no_mangle]
pub unsafe extern "C" fn lf_orient_normals(n: i64, k: i64, idx: *const i64, nrm: *mut f64, threads: i64) -> i32 {
    let (n, k) = (n as usize, k as usize);
    if n == 0 {
        return 0;
    }
    if n >= u32::MAX as usize {
        return -1;
    }
    let threads = threads_or_all(threads);
    let idx = std::slice::from_raw_parts(idx, n * (k + 1));
    let nrm = std::slice::from_raw_parts_mut(nrm, 3 * n);
    // undirected edges (lower, higher), bucketed by the lower point, each bucket sorted and without repeats
    let mut start = vec![0usize; n + 1];
    for i in 0..n {
        for j in 1..=k {
            let c = idx[i * (k + 1) + j];
            if c < 0 || c as usize >= n {
                return -1;
            }
            let c = c as usize;
            if c != i {
                start[i.min(c) + 1] += 1;
            }
        }
    }
    for x in 0..n {
        start[x + 1] += start[x];
    }
    let mut hi = vec![0u32; start[n]];
    {
        let mut fill = start.clone();
        for i in 0..n {
            for j in 1..=k {
                let c = idx[i * (k + 1) + j] as usize;
                if c != i {
                    let (a, b) = (i.min(c), i.max(c));
                    hi[fill[a]] = b as u32;
                    fill[a] += 1;
                }
            }
        }
    }
    let mut cnt = vec![0usize; n];
    {
        let hp = Ptr(hi.as_mut_ptr());
        let cp = Ptr(cnt.as_mut_ptr());
        let start = &start;
        par_ranges(n, 4096, threads, move |lo, up| {
            for a in lo..up {
                let row = std::slice::from_raw_parts_mut(hp.at(start[a]), start[a + 1] - start[a]);
                row.sort_unstable();
                let mut m = 0;
                for t in 0..row.len() {
                    if t == 0 || row[t] != row[t - 1] {
                        row[m] = row[t];
                        m += 1;
                    }
                }
                *cp.at(a) = m;
            }
        });
    }
    let mut off = vec![0usize; n + 1];
    for a in 0..n {
        off[a + 1] = off[a] + cnt[a];
    }
    let ne = off[n];
    let mut ea = vec![0u32; ne];
    let mut eb = vec![0u32; ne];
    let mut key = vec![0u64; ne];
    {
        let (ap, bp, kp) = (Ptr(ea.as_mut_ptr()), Ptr(eb.as_mut_ptr()), Ptr(key.as_mut_ptr()));
        let (start, off, hi, cnt) = (&start, &off, &hi, &cnt);
        let nv: &[f64] = nrm;
        let bad = AtomicUsize::new(0);
        let badr = &bad;
        par_ranges(n, 4096, threads, move |lo, up| {
            for a in lo..up {
                for t in 0..cnt[a] {
                    let b = hi[start[a] + t] as usize;
                    let s = (nv[3 * a] * nv[3 * b] + nv[3 * a + 1] * nv[3 * b + 1]) + nv[3 * a + 2] * nv[3 * b + 2];
                    let w = (1.0 - s.abs()) + 1e-6;
                    if !(w > 0.0) {  // (not a number; weights are never below 1e-6 otherwise)
                        badr.store(1, Ordering::Relaxed);
                    }
                    let e = off[a] + t;
                    *ap.at(e) = a as u32;
                    *bp.at(e) = b as u32;
                    *kp.at(e) = w.to_bits();  // (positive floats sort as their bits)
                }
            }
        });
        if bad.load(Ordering::Relaxed) != 0 {
            return -1;
        }
    }
    drop(hi);
    let maxkey = key.iter().copied().max().unwrap_or(0);
    let order = radix_order(&key, maxkey);
    drop(key);
    // Kruskal: an edge joins the tree when its ends are in different pieces so far
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn root(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            let g = p[p[a as usize] as usize];
            p[a as usize] = g;
            a = g;
        }
        a
    }
    let mut tree: Vec<(u32, u32)> = Vec::with_capacity(n);
    for &e in &order {
        let (a, b) = (ea[e as usize], eb[e as usize]);
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            parent[ra.max(rb) as usize] = ra.min(rb);
            tree.push((a, b));
        }
    }
    drop(order);
    drop(ea);
    drop(eb);
    // the tree's neighbours of each point
    let mut ts = vec![0usize; n + 1];
    for &(a, b) in &tree {
        ts[a as usize + 1] += 1;
        ts[b as usize + 1] += 1;
    }
    for x in 0..n {
        ts[x + 1] += ts[x];
    }
    let mut tn = vec![0u32; ts[n]];
    {
        let mut fill = ts.clone();
        for &(a, b) in &tree {
            tn[fill[a as usize]] = b;
            fill[a as usize] += 1;
            tn[fill[b as usize]] = a;
            fill[b as usize] += 1;
        }
    }
    // from each piece's lowest point (met first in index order), every point after its parent
    let mut seen = vec![false; n];
    let mut queue: Vec<u32> = Vec::with_capacity(n);
    for r in 0..n {
        if seen[r] {
            continue;
        }
        seen[r] = true;
        queue.clear();
        queue.push(r as u32);
        let mut h = 0;
        while h < queue.len() {
            let p = queue[h] as usize;
            h += 1;
            for &c in &tn[ts[p]..ts[p + 1]] {
                let c = c as usize;
                if seen[c] {
                    continue;
                }
                seen[c] = true;
                let d = nrm[3 * c] * nrm[3 * p] + nrm[3 * c + 1] * nrm[3 * p + 1] + nrm[3 * c + 2] * nrm[3 * p + 2];
                if d < 0.0 {
                    nrm[3 * c] = -nrm[3 * c];
                    nrm[3 * c + 1] = -nrm[3 * c + 1];
                    nrm[3 * c + 2] = -nrm[3 * c + 2];
                }
                queue.push(c as u32);
            }
        }
    }
    0
}

/// LAPACK's dsyevd as scipy.linalg.cython_lapack exports it (the one numba's np.linalg.eigh calls).
type Dsyevd = unsafe extern "C" fn(*const u8, *const u8, *const i32, *mut f64, *const i32, *mut f64, *mut f64,
                                   *const i32, *mut i32, *const i32, *mut i32);

/// numba's np.median of a float64 vector (its copy is t): the middle value, or the two middle ones summed and halved.
fn median_of(t: &mut [f64]) -> f64 {
    let m = t.len();
    let half = m / 2;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let (lo, mid, _) = t.select_nth_unstable_by(half, cmp);
    let b = *mid;
    if m % 2 == 1 {
        return b;
    }
    let a = lo.iter().copied().fold(f64::NEG_INFINITY, |x, y| if y > x { y } else { x });
    (a + b) / 2.0
}

/// postprocess.skin_surface's robust local planes (fastgeo.robust_planes, numba): for each row of idx (k neighbour
/// indices into p), three rounds of the weighted centre (sums in neighbour order from 0.0, divided by the weights'
/// sum), the weighted covariance (each term w x_i x_j, left to right, summed in order, divided by the weights' sum),
/// its eigenvectors by the same dsyevd numba calls (jobz V, uplo L, workspace as its query gives it), the normal =
/// the first column, the offsets ((dx n0 + dy n1) + dz n2), their median, and the weights 1.001 within 0.6 of it,
/// else 0.001. A round whose weights come out as they went in would repeat the one before it to the bit: it is
/// skipped (the same answer, ~1/3 less work). Writes c, nrm (m x 3) and h (m); returns 0, 1 when a covariance is not
/// finite (numba raises: the caller runs numba's own code), 2 when dsyevd fails.
#[no_mangle]
pub unsafe extern "C" fn lf_robust_planes(np_: i64, p: *const f64, m: i64, k: i64, idx: *const i64, dsyevd: usize,
                                          c_out: *mut f64, n_out: *mut f64, h_out: *mut f64, threads: i64) -> i32 {
    let (npts, m, k) = (np_ as usize, m as usize, k as usize);
    if m == 0 {
        return 0;
    }
    if k == 0 || dsyevd == 0 {
        return 2;
    }
    let ev: Dsyevd = std::mem::transmute(dsyevd);
    let p = std::slice::from_raw_parts(p, 3 * npts);
    let idx = std::slice::from_raw_parts(idx, m * k);
    for &j in idx {
        if j < 0 || j as usize >= npts {
            return 2;
        }
    }
    // the workspace sizes dsyevd asks for (numba asks before every call: the same answer)
    let (jv, ul, three) = (b'V', b'L', 3i32);
    let (mut a0, mut w0) = ([1.0f64, 0., 0., 0., 1., 0., 0., 0., 1.], [0f64; 3]);
    let (mut wq, mut iq, mut info) = (0f64, 0i32, 0i32);
    ev(&jv, &ul, &three, a0.as_mut_ptr(), &three, w0.as_mut_ptr(), &mut wq, &-1, &mut iq, &-1, &mut info);
    if info != 0 {
        return 2;
    }
    let (lwork, liwork) = (wq as i32, iq);
    if lwork < 1 || liwork < 1 {
        return 2;
    }
    let status = AtomicUsize::new(0);
    let (cp, np2, hp) = (Ptr(c_out), Ptr(n_out), Ptr(h_out));
    let st = &status;
    par_ranges(m, 512, threads_or_all(threads), move |lo, hi| {
        let mut nb = vec![0f64; 3 * k];
        let mut w = vec![1f64; k];
        let mut wn = vec![0f64; k];
        let mut off = vec![0f64; k];
        let mut tmp = vec![0f64; k];
        let mut work = vec![0f64; lwork as usize];
        let mut iwork = vec![0i32; liwork as usize];
        for i in lo..hi {
            for a in 0..k {
                let j = idx[i * k + a] as usize;
                nb[3 * a..3 * a + 3].copy_from_slice(&p[3 * j..3 * j + 3]);
            }
            w.iter_mut().for_each(|x| *x = 1.0);
            let (mut c, mut n, mut med) = ([0f64; 3], [0f64; 3], 0f64);
            for round in 0..3 {
                let mut ws = 0.0f64;
                for a in 0..k {
                    ws += w[a];
                }
                c = [0.0; 3];
                for a in 0..k {
                    for t in 0..3 {
                        c[t] += nb[3 * a + t] * w[a];
                    }
                }
                for t in 0..3 {
                    c[t] /= ws;
                }
                let mut cv = [0f64; 6];  // 00 01 02 11 12 22
                for a in 0..k {
                    let (x0, x1, x2) = (nb[3 * a] - c[0], nb[3 * a + 1] - c[1], nb[3 * a + 2] - c[2]);
                    cv[0] += w[a] * x0 * x0;
                    cv[1] += w[a] * x0 * x1;
                    cv[2] += w[a] * x0 * x2;
                    cv[3] += w[a] * x1 * x1;
                    cv[4] += w[a] * x1 * x2;
                    cv[5] += w[a] * x2 * x2;
                }
                for t in 0..6 {
                    cv[t] /= ws;
                }
                if cv.iter().any(|x| !x.is_finite()) {
                    st.store(1, Ordering::Relaxed);
                    return;
                }
                // column-major copy (the matrix is symmetric: the same nine numbers)
                let mut a9 = [cv[0], cv[1], cv[2], cv[1], cv[3], cv[4], cv[2], cv[4], cv[5]];
                let mut wv = [0f64; 3];
                let mut info = 0i32;
                ev(&jv, &ul, &three, a9.as_mut_ptr(), &three, wv.as_mut_ptr(), work.as_mut_ptr(), &lwork,
                   iwork.as_mut_ptr(), &liwork, &mut info);
                if info != 0 {
                    st.store(2, Ordering::Relaxed);
                    return;
                }
                n = [a9[0], a9[1], a9[2]];
                for a in 0..k {
                    off[a] = (nb[3 * a] - c[0]) * n[0] + (nb[3 * a + 1] - c[1]) * n[1] + (nb[3 * a + 2] - c[2]) * n[2];
                }
                tmp.copy_from_slice(&off);
                med = median_of(&mut tmp);
                for a in 0..k {
                    wn[a] = (if (off[a] - med).abs() < 0.6 { 1.0 } else { 0.0 }) + 1e-3;
                }
                if round >= 1 && wn == w {
                    break;  // (the next round would come out the same)
                }
                std::mem::swap(&mut w, &mut wn);
            }
            for t in 0..3 {
                *cp.at(3 * i + t) = c[t];
                *np2.at(3 * i + t) = n[t];
            }
            *hp.at(i) = med;
        }
    });
    status.load(Ordering::Relaxed) as i32
}

/// The float types numpy's median works in here (f32, f64): NaN test, NaN, and the halving.
trait MedFloat: Copy + PartialOrd + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self>
    + std::ops::Div<Output = Self> + Send + Sync {
    fn nan_() -> Self;
    fn is_nan_(self) -> bool;
    fn two() -> Self;
}
impl MedFloat for f32 {
    fn nan_() -> Self { f32::NAN }
    fn is_nan_(self) -> bool { self.is_nan() }
    fn two() -> Self { 2.0 }
}
impl MedFloat for f64 {
    fn nan_() -> Self { f64::NAN }
    fn is_nan_(self) -> bool { self.is_nan() }
    fn two() -> Self { 2.0 }
}

/// numpy's median of values without NaN, in their own type: the middle one added to itself and halved (odd count;
/// itself), or the two middle ones added and halved (even count). t is reordered.
fn np_median<T: MedFloat>(t: &mut [T]) -> T {
    let c = t.len();
    let h = c / 2;
    let cmp = |a: &T, b: &T| a.partial_cmp(b).unwrap();
    let (_, hi, _) = t.select_nth_unstable_by(h, cmp);
    let hi = *hi;
    let lo = if c % 2 == 1 {
        hi
    } else {
        let mut m = t[0];
        for &x in &t[1..h] {
            if x > m {
                m = x;
            }
        }
        m
    };
    (lo + hi) / T::two()
}

unsafe fn nanmedian_mid<T: MedFloat>(outer: usize, len: usize, inner: usize, data: *const T, out: *mut T,
                                     threads: usize) {
    let src = Ptr(data as *mut T);
    let dst = Ptr(out);
    par_ranges(outer * inner, 2048, threads, |a, b| {
        let mut buf: Vec<T> = Vec::with_capacity(len);
        for j in a..b {
            let (o, i) = (j / inner, j % inner);
            buf.clear();
            for t in 0..len {
                let x = *src.at((o * len + t) * inner + i);
                if !x.is_nan_() {
                    buf.push(x);
                }
            }
            *dst.at(j) = if buf.is_empty() { T::nan_() } else { np_median(&mut buf) };
        }
    });
}

/// np.nanmedian(data, axis=1) of a C-ordered (outer, len, inner) float32 array into out (outer, inner), as numpy
/// works it out for len < 600 (a masked median): the NaNs left out, the two middle values of the rest added in
/// float32 and halved (one middle value: itself), NaN where every value is NaN. The same bits; numpy's warning for an
/// all-NaN slice is not given. texture.colorize: the consensus colour of 25-30 photos, ~0.12 s in numpy (22 Dec).
#[no_mangle]
pub unsafe extern "C" fn lf_nanmedian_mid_f32(outer: i64, len: i64, inner: i64, data: *const f32, out: *mut f32,
                                              threads: i64) -> i32 {
    if outer < 0 || len < 0 || inner < 0 {
        return -1;
    }
    nanmedian_mid(outer as usize, len as usize, inner as usize, data, out, threads_or_all(threads));
    0
}

/// lf_nanmedian_mid_f32 for float64 (texture.colorize's blend: the best 8 views of each vertex).
#[no_mangle]
pub unsafe extern "C" fn lf_nanmedian_mid_f64(outer: i64, len: i64, inner: i64, data: *const f64, out: *mut f64,
                                              threads: i64) -> i32 {
    if outer < 0 || len < 0 || inner < 0 {
        return -1;
    }
    nanmedian_mid(outer as usize, len as usize, inner as usize, data, out, threads_or_all(threads));
    0
}

/// texture.colorize's colour ratios between photos: for every two photos a < b (a first, then b, ascending) that
/// both saw at least min_count of the same vertices (seen: channel 0 not NaN), np.median over those vertices of
/// L[a] - L[b] (float32, each channel on its own; see np_median). l: C-ordered (m, n, 3) float32. Writes the pairs
/// (2 int64 each), their medians (3 float32) and shared counts in that order, at most m (m - 1) / 2 of them, and
/// returns how many.
#[no_mangle]
pub unsafe extern "C" fn lf_pair_medians(m: i64, n: i64, l: *const f32, min_count: i64, pairs: *mut i64,
                                         med: *mut f32, counts: *mut i64, threads: i64) -> i64 {
    if m < 0 || n < 0 {
        return -1;
    }
    let (m, n) = (m as usize, n as usize);
    let l = std::slice::from_raw_parts(l, m * n * 3);
    let words = (n + 63) / 64;
    let mut seen = vec![0u64; m * words];
    for k in 0..m {
        for v in 0..n {
            if !l[(k * n + v) * 3].is_nan() {
                seen[k * words + v / 64] |= 1u64 << (v % 64);
            }
        }
    }
    let all: Vec<(usize, usize)> = (0..m).flat_map(|a| (a + 1..m).map(move |b| (a, b))).collect();
    let mut cnt = vec![0usize; all.len()];
    let mut res = vec![[0f32; 3]; all.len()];
    let (cp, rp) = (Ptr(cnt.as_mut_ptr()), Ptr(res.as_mut_ptr()));
    let seen = &seen;
    let all_ref = &all;
    par_for(all.len(), threads_or_all(threads), |p| {
        let (a, b) = all_ref[p];
        let (sa, sb) = (&seen[a * words..(a + 1) * words], &seen[b * words..(b + 1) * words]);
        let c: usize = sa.iter().zip(sb).map(|(x, y)| (x & y).count_ones() as usize).sum();
        *cp.at(p) = c;
        if (c as i64) < min_count || c == 0 {
            return;
        }
        let mut d: [Vec<f32>; 3] = [Vec::with_capacity(c), Vec::with_capacity(c), Vec::with_capacity(c)];
        for w in 0..words {
            let mut bits = sa[w] & sb[w];
            while bits != 0 {
                let v = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                for ch in 0..3 {
                    d[ch].push(l[(a * n + v) * 3 + ch] - l[(b * n + v) * 3 + ch]);
                }
            }
        }
        let mut r = [0f32; 3];
        for ch in 0..3 {
            r[ch] = np_median(&mut d[ch]);
        }
        *rp.at(p) = r;
    });
    let mut k = 0usize;
    for (p, &(a, b)) in all.iter().enumerate() {
        if (cnt[p] as i64) < min_count || cnt[p] == 0 {
            continue;
        }
        *pairs.add(2 * k) = a as i64;
        *pairs.add(2 * k + 1) = b as i64;
        for ch in 0..3 {
            *med.add(3 * k + ch) = res[p][ch];
        }
        *counts.add(k) = cnt[p] as i64;
        k += 1;
    }
    k as i64
}

/// numpy's pairwise float64 sum (DOUBLE_pairwise_sum: under 8 values one after the other from -0.0; up to 128 in 8
/// running sums added as ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)) then the rest one by one; above that the
/// two halves, the first a multiple of 8 long).
fn np_pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0f64;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_pairwise_sum(&a[..n2]) + np_pairwise_sum(&a[n2..])
    }
}

/// trimesh's mesh.volume to the bit (triangles.mass_properties' first integral) without its nine others: per face
/// t = vertices[face], the x of np.cross(t1 - t0, t2 - t1) (a1 b2 - a2 b1, each product rounded) times
/// (t0 + t1) + t2 in x; their sum as numpy's reduction adds it (0.0 + the pairwise sum), divided by 6. NaN for a face
/// with a vertex out of range. 22 Dec: trimesh worked out all ten integrals for the log line and the shape step's
/// size check, ~0.1 s a hull.
#[no_mangle]
pub unsafe extern "C" fn lf_trimesh_volume(nv: i64, v: *const f64, nf: i64, f: *const i64, threads: i64) -> f64 {
    if nv < 0 || nf < 0 {
        return f64::NAN;
    }
    let (nv, nf) = (nv as usize, nf as usize);
    let v = std::slice::from_raw_parts(v, 3 * nv);
    let f = std::slice::from_raw_parts(f, 3 * nf);
    let mut prod = vec![0f64; nf];
    let bad = AtomicUsize::new(0);
    let pp = Ptr(prod.as_mut_ptr());
    par_ranges(nf, 65536, threads_or_all(threads), |a, b| {
        for i in a..b {
            let (i0, i1, i2) = (f[3 * i], f[3 * i + 1], f[3 * i + 2]);
            if i0 < 0 || i1 < 0 || i2 < 0 || i0 as usize >= nv || i1 as usize >= nv || i2 as usize >= nv {
                bad.store(1, Ordering::Relaxed);
                return;
            }
            let (p, q, r) = (3 * i0 as usize, 3 * i1 as usize, 3 * i2 as usize);
            let (a1, a2) = (v[q + 1] - v[p + 1], v[q + 2] - v[p + 2]);
            let (b1, b2) = (v[r + 1] - v[q + 1], v[r + 2] - v[q + 2]);
            let cx = a1 * b2 - a2 * b1;
            let fx = (v[p] + v[q]) + v[r];
            *pp.at(i) = cx * fx;
        }
    });
    if bad.load(Ordering::Relaxed) != 0 {
        return f64::NAN;
    }
    (0.0 + np_pairwise_sum(&prod)) / 6.0
}
