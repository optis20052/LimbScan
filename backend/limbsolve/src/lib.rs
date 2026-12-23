//! The walk-around scan's slow steps in Rust: the exact SIFT matcher (matcher.rs) and the size solve
//! (limbscan/lensshift.py `solve`), its inner loop: residuals and
//! Jacobians of every sighting, the normal equations with the points eliminated (Schur complement), the damped
//! Gauss-Newton (Levenberg-Marquardt) steps and the limb's wandering pace (EM). The same maths as the numpy code,
//! which builds the same sums through general sparse matrix products (117 of its 145 s on one scan, on one core).
//!
//! Every sum runs in a fixed order, so a scan gives the same numbers on every run.
//!
//! Unknowns, in lensshift's order: per picture (centre 3, lens shift 2, turn 3, shift speed 2, zoom 1) x N, then the gyro
//! alignment (axes 3, bias 3, time 1), the lens (k1, k2, log focal, readout, k3, k4, its middle 2), the path's q (nt), and with a limb
//! that may move by itself its shift and turn per picture (6) x N, last: so that the corner of the Cholesky factor
//! holds what the EM step needs.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

mod bigcache;
mod matcher;
mod position;
mod smooth;

/// The big blocks kept for their next use (bigcache.rs): the same numbers, fewer page faults.
#[global_allocator]
static GLOBAL: bigcache::Cache = bigcache::Cache;

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{matmul as trmatmul, BlockStructure};
use faer::linalg::solvers::Solve;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::reborrow::*;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
use rayon::prelude::*;
use std::slice;

type Q = [f64; 4];

/// A picture's own unknowns: centre 3, lens shift 2, turn 3, shift speed 2, zoom 1 (the log of its picture scale
/// against what the reported focus says).
const NL: usize = 11;

/// The lens: k1, k2, log focal, readout, k3, k4 (the distortion is 1 + k1 r^2 + k2 r^4 + k3 r^6 + k4 r^8), and its middle
/// against pp (x, y).
const NK: usize = 8;

/// The unknowns all pictures share, less the path's: the gyro's alignment 7 and the lens.
const NG: usize = 7 + NK;

fn timing() -> bool {
    std::env::var_os("LIMBSOLVE_TIME").is_some()
}

// ------------------------------------------------------------ the factorisations' threads: one on each fast core

/// One logical CPU of each fast core this process may use, in order: on a CPU with two kinds of core (Intel's
/// /sys/devices/cpu_core lists the fast ones) those, else every core; a core's hyper-thread twin left out. Empty
/// when the layout cannot be read.
fn fast_cores() -> Vec<usize> {
    fn list(s: &str) -> Vec<usize> {
        let mut v = Vec::new();
        for part in s.trim().split(',').filter(|p| !p.is_empty()) {
            let mut ab = part.split('-').map(|x| x.trim().parse::<usize>());
            match (ab.next(), ab.next()) {
                (Some(Ok(a)), Some(Ok(b))) => v.extend(a..=b),
                (Some(Ok(a)), None) => v.push(a),
                _ => return Vec::new(),
            }
        }
        v
    }
    let read = |p: String| std::fs::read_to_string(p).ok();
    let all = match read("/sys/devices/cpu_core/cpus".into()).or_else(|| read("/sys/devices/system/cpu/online".into())) {
        Some(s) => list(&s),
        None => return Vec::new(),
    };
    let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) } != 0 {
        return Vec::new();
    }
    all.into_iter()
        .filter(|&c| c < 8 * std::mem::size_of::<libc::cpu_set_t>() && unsafe { libc::CPU_ISSET(c, &allowed) })
        .filter(|&c| match read(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")) {
            Some(s) => list(&s).first() == Some(&c),
            None => true,
        })
        .collect()
}

static FAST: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();

/// f on the factorisations' own threads (LIMBSOLVE_FAER_THREADS of them, 8), each held to one fast core. The dense
/// Cholesky's matrix products are split evenly between its threads, and the slower cores (the PC's 12 E-cores, half
/// the speed at these sums) left the rest waiting: 3070 x 3070 in 43 ms on the shared pool, 29 ms so (22 Dec). The
/// same split, so the same numbers. LIMBSOLVE_PIN=0: the shared pool, as before.
fn on_fast<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match fast_pool() {
        Some(p) => p.install(f),
        None => f(),
    }
}

/// The pool of on_fast, when there is one.
pub(crate) fn fast_pool() -> Option<&'static rayon::ThreadPool> {
    FAST.get_or_init(|| {
        if std::env::var("LIMBSOLVE_PIN").as_deref() == Ok("0") {
            return None;
        }
        let n = std::env::var("LIMBSOLVE_FAER_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize);
        let cores = fast_cores();
        if cores.len() < n {
            return None;
        }
        let cores: Vec<usize> = cores[..n].to_vec();
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("limbsolve-fast-{i}"))
            .start_handler(move |i| unsafe {
                let mut s: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(cores[i], &mut s);
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &s);
            })
            .build()
            .ok()
    })
    .as_ref()
}

/// The slower cores of a CPU with two kinds (Intel's /sys/devices/cpu_atom lists them) that this process may use;
/// empty elsewhere.
fn slow_cores() -> Vec<usize> {
    let s = match std::fs::read_to_string("/sys/devices/cpu_atom/cpus") {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let mut v = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        let mut ab = part.split('-').map(|x| x.trim().parse::<usize>());
        match (ab.next(), ab.next()) {
            (Some(Ok(a)), Some(Ok(b))) => v.extend(a..=b),
            (Some(Ok(a)), None) => v.push(a),
            _ => return Vec::new(),
        }
    }
    let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) } != 0 {
        return Vec::new();
    }
    v.into_iter()
        .filter(|&c| c < 8 * std::mem::size_of::<libc::cpu_set_t>() && unsafe { libc::CPU_ISSET(c, &allowed) })
        .collect()
}

static WIDE: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();

/// The tiled Cholesky's threads (tiled_llt): one on each fast core (as on_fast's) and one on each slow core, each held
/// there. None with LIMBSOLVE_TILED=0, or when the fast pool is not there (then blocked_llt as before). Made by ls_new
/// (see there: not from a pinned thread).
fn wide_pool() -> Option<&'static rayon::ThreadPool> {
    WIDE.get_or_init(|| {
        if std::env::var("LIMBSOLVE_TILED").as_deref() == Ok("0") || fast_pool().is_none() {
            return None;
        }
        let mut cores = fast_cores();
        cores.extend(slow_cores());
        if cores.len() < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(cores.len())
            .thread_name(|i| format!("limbsolve-wide-{i}"))
            .start_handler(move |i| unsafe {
                let mut s: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(cores[i], &mut s);
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &s);
            })
            .build()
            .ok()
    })
    .as_ref()
}

macro_rules! lap {
    ($t:ident, $name:expr) => {
        if timing() {
            eprintln!("[limbsolve] {:<12} {:7.1} ms", $name, $t.elapsed().as_secs_f64() * 1000.0);
            $t = std::time::Instant::now();
        }
    };
}
type V3 = [f64; 3];

// ------------------------------------------------------------ rotations, as scipy's Rotation (quaternions x, y, z, w)

#[inline]
fn qmul(a: &Q, b: &Q) -> Q {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
fn qconj(a: &Q) -> Q {
    [-a[0], -a[1], -a[2], a[3]]
}

#[inline]
fn qunit(a: &Q) -> Q {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]).sqrt();
    [a[0] / n, a[1] / n, a[2] / n, a[3] / n]
}

#[inline]
fn from_rotvec(v: &V3) -> Q {
    let a2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let a = a2.sqrt();
    let s = if a <= 1e-3 { 0.5 - a2 / 48.0 + a2 * a2 / 3840.0 } else { (a / 2.0).sin() / a };
    [v[0] * s, v[1] * s, v[2] * s, (a / 2.0).cos()]
}

#[inline]
fn as_rotvec(q: &Q) -> V3 {
    let q = if q[3] < 0.0 { [-q[0], -q[1], -q[2], -q[3]] } else { *q };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
    let a = 2.0 * n.atan2(q[3]);
    let s = if a <= 1e-3 { 2.0 + a * a / 12.0 + 7.0 * a * a * a * a / 2880.0 } else { a / (a / 2.0).sin() };
    [q[0] * s, q[1] * s, q[2] * s]
}

/// Row-major 3x3 matrix of a unit quaternion.
#[inline]
fn as_matrix(q: &Q) -> [f64; 9] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let (x2, y2, z2, w2) = (x * x, y * y, z * z, w * w);
    let (xy, zw, xz, yw, yz, xw) = (x * y, z * w, x * z, y * w, y * z, x * w);
    [
        x2 - y2 - z2 + w2, 2.0 * (xy - zw), 2.0 * (xz + yw),
        2.0 * (xy + zw), -x2 + y2 - z2 + w2, 2.0 * (yz - xw),
        2.0 * (xz - yw), 2.0 * (yz + xw), -x2 - y2 + z2 + w2,
    ]
}

#[inline]
fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// A limb's turn at each picture: Exp(w), and how it changes with w from the left, Exp(w + d) = Exp(J d) Exp(w);
/// both row-major (limbspots.left_turn).
fn limb_turns(u: &[f64], arm: f64) -> Vec<([f64; 9], [f64; 9])> {
    u.chunks_exact(6)
        .map(|v| {
            let w = [v[3] / arm, v[4] / arm, v[5] / arm];
            let a2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            let a = a2.sqrt();
            let (p, q) = if a2 < 1e-8 {
                (0.5 - a2 / 24.0, 1.0 / 6.0 - a2 / 120.0)
            } else {
                ((1.0 - a.cos()) / a2, (a - a.sin()) / (a2 * a))
            };
            let k = [0.0, -w[2], w[1], w[2], 0.0, -w[0], -w[1], w[0], 0.0];
            let mut j = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            for r in 0..3 {
                for c in 0..3 {
                    let kk = k[3 * r] * k[c] + k[3 * r + 1] * k[3 + c] + k[3 * r + 2] * k[6 + c];
                    j[3 * r + c] += p * k[3 * r + c] + q * kk;
                }
            }
            (as_matrix(&qunit(&from_rotvec(&w))), j)
        })
        .collect()
}

fn inv3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let d = 1.0 / det;
    [
        [c00 * d, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * d, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * d],
        [c01 * d, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * d, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * d],
        [c02 * d, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * d, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * d],
    ]
}

// ------------------------------------------------------------ the gyro (viscale.Gyro) and the cameras' turns (_turns)

struct Gyro<'a> {
    t: &'a [f64],
    w: Vec<V3>,
    dw: Vec<V3>,
    q: Vec<Q>,
    d: Vec<V3>, // np.gradient(w, t)
}

impl<'a> Gyro<'a> {
    fn new(t: &'a [f64], raw: &[f64], bias: &V3) -> Self {
        let n = t.len();
        let w: Vec<V3> = (0..n).map(|i| [raw[3 * i] - bias[0], raw[3 * i + 1] - bias[1], raw[3 * i + 2] - bias[2]]).collect();
        let mut dw = vec![[0.0; 3]; n];
        let mut q = Vec::with_capacity(n);
        q.push([0.0, 0.0, 0.0, 1.0]);
        for i in 0..n.saturating_sub(1) {
            let h = t[i + 1] - t[i];
            for a in 0..3 {
                dw[i][a] = (w[i + 1][a] - w[i][a]) / h;
            }
            let inc = from_rotvec(&[(w[i][0] + w[i + 1][0]) / 2.0 * h, (w[i][1] + w[i + 1][1]) / 2.0 * h, (w[i][2] + w[i + 1][2]) / 2.0 * h]);
            let p = qmul(&q[i], &inc);
            q.push(p);
        }
        let mut d = vec![[0.0; 3]; n];
        if n >= 2 {
            for a in 0..3 {
                d[0][a] = (w[1][a] - w[0][a]) / (t[1] - t[0]);
                d[n - 1][a] = (w[n - 1][a] - w[n - 2][a]) / (t[n - 1] - t[n - 2]);
            }
            for i in 1..n - 1 {
                let (h1, h2) = (t[i] - t[i - 1], t[i + 1] - t[i]);
                let (ca, cb, cc) = (-h2 / (h1 * (h1 + h2)), (h2 - h1) / (h1 * h2), h1 / (h2 * (h1 + h2)));
                for a in 0..3 {
                    d[i][a] = ca * w[i - 1][a] + cb * w[i][a] + cc * w[i + 1][a];
                }
            }
        }
        Gyro { t, w, dw, q, d }
    }

    #[inline]
    fn at(&self, ts: f64) -> Q {
        let n = self.t.len();
        let k = self.t.partition_point(|&x| x <= ts);
        let k = if k == 0 { 0 } else { (k - 1).min(n - 1) };
        let u = ts - self.t[k];
        let v = [
            (self.w[k][0] + self.dw[k][0] * u / 2.0) * u,
            (self.w[k][1] + self.dw[k][1] * u / 2.0) * u,
            (self.w[k][2] + self.dw[k][2] * u / 2.0) * u,
        ];
        qunit(&qmul(&self.q[k], &from_rotvec(&v)))
    }

    /// np.interp of the rate's change at ts
    #[inline]
    fn change(&self, ts: f64) -> V3 {
        let n = self.t.len();
        if ts <= self.t[0] {
            return self.d[0];
        }
        if ts >= self.t[n - 1] {
            return self.d[n - 1];
        }
        let k = self.t.partition_point(|&x| x <= ts) - 1;
        let mut out = [0.0; 3];
        for a in 0..3 {
            let slope = (self.d[k + 1][a] - self.d[k][a]) / (self.t[k + 1] - self.t[k]);
            out[a] = slope * (ts - self.t[k]) + self.d[k][a];
        }
        out
    }
}

struct Turner<'a> {
    a: Q,
    rdc: Q,
    td: f64,
    blend: f64,
    gyro: Gyro<'a>,
}

impl<'a> Turner<'a> {
    /// turned(g, .) of lensshift.solve: the alignment with g's corrections
    fn new(p: &P<'a>, g: &[f64; 7]) -> Self {
        let rdc = qunit(&qmul(&from_rotvec(&[g[0], g[1], g[2]]), &p.rdc));
        let bias = [p.bg[0] + g[3], p.bg[1] + g[4], p.bg[2] + g[5]];
        Turner { a: p.a, rdc, td: p.td + g[6], blend: p.blend, gyro: Gyro::new(p.gt, p.gw, &bias) }
    }

    #[inline]
    fn at(&self, t: f64) -> Q {
        let ts = t + self.td;
        let mut q = qunit(&qmul(&self.a, &self.gyro.at(ts)));
        if self.blend != 0.0 {
            let d = self.gyro.change(ts);
            q = qunit(&qmul(&q, &from_rotvec(&[self.blend * d[0], self.blend * d[1], self.blend * d[2]])));
        }
        qunit(&qmul(&q, &self.rdc))
    }
}

// ------------------------------------------------------------ the problem, as Python hands it over

#[repr(C)]
pub struct Prob {
    pub n_obs: i64,
    pub n_pts: i64,
    pub n_pic: i64,
    pub nt: i64,
    pub n_gyro: i64,
    pub sway: i64,
    pub path: i64,
    pub has_blend: i64,
    pub obs_pic: *const i64,
    pub obs_pt: *const i64,
    pub uv: *const f64,
    pub row: *const f64,
    pub tc: *const f64,
    pub zm: *const f64,
    pub turn_sd: *const f64,
    pub held: *const u8,
    pub on: *const u8,
    pub gy_t: *const f64,
    pub gy_w: *const f64,
    pub a_q: [f64; 4],
    pub rdc_q: [f64; 4],
    pub bg: [f64; 3],
    pub td: f64,
    pub blend: f64,
    pub f: f64,
    pub pp: [f64; 2],
    pub loss: f64,
    pub readout0: f64,
    pub fsd: f64,
    pub rsd: f64,
    pub slide_sd: f64,
    pub g_step: [f64; 7],
    pub g_prior: [f64; 7],
    pub phi: *const f64,
    pub wp: f64,
    pub wq: *const f64,
    pub dw: *const f64,
    pub span: *const f64,
    pub near: *const f64,
    pub mid: [f64; 3],
    pub arm: f64,
    pub sway_lo: f64,
    pub sway_hi: f64,
    pub zoom_sd: f64,
    pub lens_sd: f64,
    pub shift_at: *const f64,
    pub shift_w: *const f64,
    pub mid_sd: f64,
    pub soft: *const f64,
}

#[repr(C)]
pub struct State {
    pub c: *mut f64,
    pub x: *mut f64,
    pub s: *mut f64,
    pub d: *mut f64,
    pub slide: *mut f64,
    pub g: *mut f64,
    pub k: *mut f64,
    pub th: *mut f64,
    pub u: *mut f64,
    pub vel: *const f64,
    pub q_sway: *mut f64,
    pub wander0: *mut f64,
    pub wander1: *mut f64,
    pub mu: *mut f64,
    pub z: *mut f64,
}

struct P<'a> {
    n: usize,
    m: usize,
    np: usize,
    nt: usize,
    sway: bool,
    path: bool,
    pic: &'a [i64],
    pt: &'a [i64],
    uv: &'a [f64],
    row: &'a [f64],
    tc: &'a [f64],
    zm: &'a [f64],
    tsd: &'a [f64],
    held: &'a [u8],
    on: &'a [u8],
    gt: &'a [f64],
    gw: &'a [f64],
    a: Q,
    rdc: Q,
    bg: V3,
    td: f64,
    blend: f64,
    f: f64,
    pp: [f64; 2],
    loss: f64,
    ro0: f64,
    fsd: f64,
    rsd: f64,
    s0: &'a [f64], // where the stabiliser is expected at each picture (px), and how firmly (1 / sd^2)
    sw: &'a [f64],
    lsd: f64,
    step: [f64; 7],
    prior: [f64; 7],
    phi: &'a [f64],
    wp: f64,
    wq: &'a [f64],
    dw: &'a [f64],
    span: &'a [f64],
    near: &'a [f64],
    mid: V3,
    arm: f64,
    lo: f64,
    hi: f64,
    zsd: f64,
    ksd: f64,
    msd: f64,
    soft: &'a [f64], // each point's miss from where on it counts less and less (px); loss for all but a limb's own spots
    n0: usize,
    nc: usize,
    by_pic: Vec<Vec<usize>>,
    by_pt: Vec<Vec<usize>>,
    // the sightings point by point (by_pt one after another): point j's are pt_obs[pt_at[j]..pt_at[j + 1]], seen
    // from pictures pt_pic[..] (the Schur sums read W this way: in order, not scattered over all sightings)
    pt_obs: Vec<usize>,
    pt_at: Vec<usize>,
    pt_pic: Vec<u32>,
}

unsafe fn sl<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 || p.is_null() {
        &[]
    } else {
        slice::from_raw_parts(p, n)
    }
}

impl<'a> P<'a> {
    unsafe fn new(r: &'a Prob) -> Self {
        let (n, m, np, nt) = (r.n_obs as usize, r.n_pts as usize, r.n_pic as usize, r.nt as usize);
        let sway = r.sway != 0;
        let path = r.path != 0;
        let pic = sl(r.obs_pic, n);
        let pt = sl(r.obs_pt, n);
        let mut by_pic = vec![Vec::new(); np];
        let mut by_pt = vec![Vec::new(); m];
        for o in 0..n {
            by_pic[pic[o] as usize].push(o);
            by_pt[pt[o] as usize].push(o);
        }
        let n0 = NL * np + NG + nt;
        let nb = if np >= 2 { np - 2 } else { 0 };
        let mut pt_at = Vec::with_capacity(m + 1);
        let mut pt_obs = Vec::with_capacity(n);
        pt_at.push(0);
        for v in &by_pt {
            pt_obs.extend_from_slice(v);
            pt_at.push(pt_obs.len());
        }
        let pt_pic = pt_obs.iter().map(|&o| pic[o] as u32).collect();
        P {
            n,
            m,
            np,
            nt,
            sway,
            path,
            pic,
            pt,
            uv: sl(r.uv, 2 * n),
            row: sl(r.row, n),
            tc: sl(r.tc, np),
            zm: sl(r.zm, np),
            tsd: sl(r.turn_sd, np),
            held: if path { sl(r.held, np) } else { &[] },
            on: sl(r.on, m),
            gt: sl(r.gy_t, r.n_gyro as usize),
            gw: sl(r.gy_w, 3 * r.n_gyro as usize),
            a: r.a_q,
            rdc: r.rdc_q,
            bg: r.bg,
            td: r.td,
            blend: if r.has_blend != 0 { r.blend } else { 0.0 },
            f: r.f,
            pp: r.pp,
            loss: r.loss,
            ro0: r.readout0,
            fsd: r.fsd,
            rsd: r.rsd,
            s0: sl(r.shift_at, 2 * np),
            sw: sl(r.shift_w, 2 * np),
            lsd: r.slide_sd,
            step: r.g_step,
            prior: r.g_prior,
            phi: if path { sl(r.phi, np * 3 * nt) } else { &[] },
            wp: r.wp,
            wq: sl(r.wq, nt),
            dw: if sway { sl(r.dw, 3 * nb) } else { &[] },
            span: if sway { sl(r.span, nb) } else { &[] },
            near: if sway { sl(r.near, nb * nb) } else { &[] },
            mid: r.mid,
            arm: r.arm,
            lo: r.sway_lo,
            hi: r.sway_hi,
            zsd: r.zoom_sd,
            ksd: r.lens_sd,
            msd: r.mid_sd,
            soft: sl(r.soft, m),
            n0,
            nc: n0 + if sway { 6 * np } else { 0 },
            by_pic,
            by_pt,
            pt_obs,
            pt_at,
            pt_pic,
        }
    }
}

#[derive(Clone)]
struct St {
    c: Vec<f64>,
    x: Vec<f64>,
    s: Vec<f64>,
    d: Vec<f64>,
    sl: Vec<f64>,
    g: [f64; 7],
    k: [f64; NK],
    th: Vec<f64>,
    u: Vec<f64>,
    z: Vec<f64>,
}

impl St {
    unsafe fn load(p: &P, s: &State) -> Self {
        let mut g = [0.0; 7];
        g.copy_from_slice(sl(s.g, 7));
        let mut k = [0.0; NK];
        k.copy_from_slice(sl(s.k, NK));
        St {
            c: sl(s.c, 3 * p.np).to_vec(),
            x: sl(s.x, 3 * p.m).to_vec(),
            s: sl(s.s, 2 * p.np).to_vec(),
            d: sl(s.d, 3 * p.np).to_vec(),
            sl: sl(s.slide, 2 * p.np).to_vec(),
            g,
            k,
            th: sl(s.th, p.nt).to_vec(),
            u: sl(s.u, 6 * p.np).to_vec(),
            z: sl(s.z, p.np).to_vec(),
        }
    }

    unsafe fn store(&self, s: &State) {
        let put = |dst: *mut f64, src: &[f64]| {
            if !src.is_empty() {
                slice::from_raw_parts_mut(dst, src.len()).copy_from_slice(src)
            }
        };
        put(s.c, &self.c);
        put(s.x, &self.x);
        put(s.s, &self.s);
        put(s.d, &self.d);
        put(s.slide, &self.sl);
        put(s.g, &self.g);
        put(s.k, &self.k);
        put(s.th, &self.th);
        put(s.u, &self.u);
        put(s.z, &self.z);
    }
}

// ------------------------------------------------------------ the cost (lensshift.solve's cost())

#[derive(Clone, Copy, Default)]
struct ObsEv {
    e: [f64; 2],
    w: f64,
    c: f64,
    rm: [f64; 9],
    xc: V3,
    x: [f64; 2],
    jd: [f64; 4],
    r2: f64,
    gd: f64,
    front: bool,
}

struct Ev {
    c: f64,
    obs: Vec<ObsEv>,
    rho: Vec<f64>,
}

fn evaluate(p: &P, s: &St, vel: &[f64], w0: &[f64], w1: f64) -> Ev {
    let tr = Turner::new(p, &s.g);
    let qd: Vec<Q> = (0..p.np).map(|i| from_rotvec(&[s.d[3 * i], s.d[3 * i + 1], s.d[3 * i + 2]])).collect();
    let fz = p.f * s.k[2].exp();
    let (k0, k1, k3) = (s.k[0], s.k[1], s.k[3]);
    let (k4, k5) = (s.k[4], s.k[5]);
    let l2 = p.loss * p.loss;
    let zm: Vec<f64> = (0..p.np).map(|i| p.zm[i] * s.z[i].exp()).collect();
    let limb = if p.sway { limb_turns(&s.u, p.arm) } else { Vec::new() };
    let obs: Vec<ObsEv> = (0..p.n)
        .into_par_iter()
        .with_min_len(512)
        .map(|o| {
            let i = p.pic[o] as usize;
            let j = p.pt[o] as usize;
            let dt = k3 * p.row[o];
            let t = tr.at(p.tc[i] + dt);
            let rm = as_matrix(&qunit(&qmul(&t, &qd[i])));
            let mut xw = [s.x[3 * j], s.x[3 * j + 1], s.x[3 * j + 2]];
            if p.sway && p.on[j] != 0 {
                let r = [xw[0] - p.mid[0], xw[1] - p.mid[1], xw[2] - p.mid[2]];
                let t = &limb[i].0;
                for a in 0..3 {
                    xw[a] = t[3 * a] * r[0] + t[3 * a + 1] * r[1] + t[3 * a + 2] * r[2] + p.mid[a] + s.u[6 * i + a];
                }
            }
            let v = [
                xw[0] - s.c[3 * i] - dt * vel[3 * i],
                xw[1] - s.c[3 * i + 1] - dt * vel[3 * i + 1],
                xw[2] - s.c[3 * i + 2] - dt * vel[3 * i + 2],
            ];
            let xc = [
                rm[0] * v[0] + rm[3] * v[1] + rm[6] * v[2],
                rm[1] * v[0] + rm[4] * v[1] + rm[7] * v[2],
                rm[2] * v[0] + rm[5] * v[1] + rm[8] * v[2],
            ];
            let front = xc[2] > 1e-6;
            let x = if front { [xc[0] / xc[2], xc[1] / xc[2]] } else { [0.0, 0.0] };
            let r2 = x[0] * x[0] + x[1] * x[1];
            let gd = 1.0 + r2 * (k0 + r2 * (k1 + r2 * (k4 + r2 * k5)));
            let jk = 2.0 * k0 + r2 * (4.0 * k1 + r2 * (6.0 * k4 + r2 * 8.0 * k5));
            let jd = [gd + jk * x[0] * x[0], jk * x[0] * x[1], jk * x[1] * x[0], gd + jk * x[1] * x[1]];
            let ff = fz * zm[i];
            let e = if front {
                [
                    ff * x[0] * gd + p.pp[0] + s.k[6] + s.s[2 * i] + dt * s.sl[2 * i] - p.uv[2 * o],
                    ff * x[1] * gd + p.pp[1] + s.k[7] + s.s[2 * i + 1] + dt * s.sl[2 * i + 1] - p.uv[2 * o + 1],
                ]
            } else {
                [1e3, 1e3]
            };
            let s2 = p.soft[j] * p.soft[j];
            let q = (e[0] * e[0] + e[1] * e[1]) / s2;
            ObsEv { e, w: l2 / s2 / (1.0 + q), c: l2 * q.ln_1p(), rm, xc, x, jd, r2, gd, front }
        })
        .collect();
    let mut c = 0.0;
    for o in &obs {
        c += o.c;
    }
    let mut pri = 0.0;
    for i in 0..p.np {
        for a in 0..2 {
            pri += (s.s[2 * i + a] - p.s0[2 * i + a]).powi(2) * p.sw[2 * i + a] + (s.sl[2 * i + a] / p.lsd).powi(2);
        }
        for a in 0..3 {
            pri += (s.d[3 * i + a] / p.tsd[i]).powi(2);
        }
        pri += (s.z[i] / p.zsd).powi(2);
    }
    for a in 0..7 {
        pri += (s.g[a] / p.prior[a]).powi(2);
    }
    pri += (s.k[2] / p.fsd).powi(2) + ((s.k[3] - p.ro0) / p.rsd).powi(2);
    pri += (s.k[4] / p.ksd).powi(2) + (s.k[5] / p.ksd).powi(2) + (s.k[6] / p.msd).powi(2) + (s.k[7] / p.msd).powi(2);
    c += pri;
    let mut rho = vec![0.0; 3 * p.np];
    if p.path {
        let mut r = 0.0;
        for i in 0..p.np {
            if p.held[i] != 0 {
                for a in 0..3 {
                    let mut v = s.c[3 * i + a];
                    let ph = &p.phi[(3 * i + a) * p.nt..(3 * i + a + 1) * p.nt];
                    for t in 0..p.nt {
                        v -= ph[t] * s.th[t];
                    }
                    rho[3 * i + a] = v;
                    r += v * v;
                }
            }
        }
        let mut q = 0.0;
        for t in 0..p.nt {
            q += s.th[t] * s.th[t] * p.wq[t];
        }
        c += r * p.wp + q;
    }
    if p.sway {
        let nb = p.np - 2;
        let mut a1 = 0.0;
        for r in 0..nb {
            let mut v = 0.0;
            for a in 0..6 {
                let du = p.dw[3 * r] * s.u[6 * r + a] + p.dw[3 * r + 1] * s.u[6 * (r + 1) + a] + p.dw[3 * r + 2] * s.u[6 * (r + 2) + a];
                v += du * du;
            }
            a1 += v * w0[r];
        }
        let mut a2 = 0.0;
        for v in &s.u {
            a2 += v * v;
        }
        c += a1 + a2 * w1;
    }
    Ev { c, obs, rho }
}

// ------------------------------------------------------------ one damped step (the body of lensshift.solve's loop)

#[derive(Clone, Copy, Default)]
struct JRow {
    l: [[f64; NL]; 2],
    g: [[f64; NG]; 2],
    s: [[f64; 6]; 2],
    x: [[f64; 3]; 2],
    r: [f64; 2],
}

#[derive(Clone, Copy, Default)]
struct WBlk {
    l: [[f64; 3]; NL],
    g: [[f64; 3]; NG],
    s: [[f64; 3]; 6],
}

#[derive(Clone, Copy)]
struct Ptr(*mut f64);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    #[inline]
    unsafe fn add(&self, i: usize, v: f64) {
        *self.0.add(i) += v;
    }
    #[inline]
    unsafe fn slice<'a>(&self, at: usize, n: usize) -> &'a mut [f64] {
        slice::from_raw_parts_mut(self.0.add(at), n)
    }
}

/// Sr's factor: Cholesky (its L in Ws.l's lower triangle), or (as numpy's solve does on any matrix) LU when Sr is
/// not positive definite in floating point, which happens with a few points seen from almost one direction and
/// little damping.
enum Factor {
    Llt,
    Lu(faer::linalg::solvers::PartialPivLu<f64>),
}

impl Factor {
    fn solve_in_place(&self, l: &Mat<f64>, mut m: MatMut<'_, f64>) {
        on_fast(|| match self {
            Factor::Llt => {
                let par = faer::get_global_parallelism();
                solve_lower_triangular_in_place(l.as_ref(), m.rb_mut(), par);
                solve_upper_triangular_in_place(l.as_ref().transpose(), m, par);
            }
            Factor::Lu(f) => f.solve_in_place(m),
        })
    }
}

/// The columns of a square matrix in parallel: f(column, its rows from `from(column)` on).
fn by_column(m: &mut Mat<f64>, lower: bool, f: impl Fn(usize, &mut [f64]) + Sync) {
    let (n, cs) = (m.nrows(), m.col_stride() as usize);
    let ptr = Ptr(m.as_ptr_mut());
    (0..n).into_par_iter().with_min_len(8).for_each(|c| {
        let r0 = if lower { c } else { 0 };
        f(c, unsafe { ptr.slice(c * cs + r0, n - r0) });
    });
}

/// dst's lower triangle (with the diagonal) := src's; dst is made src's size first.
fn copy_lower(dst: &mut Mat<f64>, src: &Mat<f64>) {
    let n = src.nrows();
    if dst.nrows() != n || dst.ncols() != n {
        *dst = Mat::zeros(n, n);
    }
    by_column(dst, true, |c, d| d.copy_from_slice(&src.col_as_slice(c)[c..]));
}

/// Right-looking blocked Cholesky (lower) of a's lower triangle, in place: each diagonal block by faer, the panel
/// below it by a triangular solve, and the trailing lower triangle by one matrix product, the last two in parallel
/// (at the cameras' sizes, 3000-4000, about twice as fast as faer's llt, whose recursion keeps fewer threads busy).
/// The strictly upper triangle is neither read nor written. Err when a pivot is not positive.
fn blocked_llt(mut a: MatMut<f64>, nb: usize, par: Par) -> Result<(), usize> {
    let n = a.nrows();
    let mut k = 0;
    while k < n {
        let b = nb.min(n - k);
        let d = a.as_ref().submatrix(k, k, b, b).to_owned();
        let l = d.llt(Side::Lower).map_err(|_| k)?;
        let lm = l.L();
        for c in 0..b {
            for r in c..b {
                a[(k + r, k + c)] = lm[(r, c)];
            }
        }
        if k + b < n {
            let m = n - k - b;
            {
                let (top, bottom) = a.as_mut().split_at_row_mut(k + b);
                let l11 = top.into_const().submatrix(k, k, b, b);
                let a21 = bottom.submatrix_mut(0, k, m, b);
                // A21 := A21 L11^-T, i.e. L11 A21^T = A21^T solved
                solve_lower_triangular_in_place(l11, a21.transpose_mut(), par);
            }
            let (left, right) = a.as_mut().split_at_col_mut(k + b);
            let a21 = left.into_const().submatrix(k + b, k, m, b);
            let a22 = right.submatrix_mut(k + b, 0, m, m);
            trmatmul(a22, BlockStructure::TriangularLower, Accum::Add, a21, BlockStructure::Rectangular,
                     a21.transpose(), BlockStructure::Rectangular, -1.0, par);
        }
        k += b;
    }
    Ok(())
}

/// blocked_llt with its two parallel parts cut into small tiles that every core takes from as it is free (work
/// stealing): the panel's triangular solve in TILE_PANEL rows at a time, the trailing update in TILE_COLS-wide column
/// strips (the diagonal square of each by trmatmul, the rows below it TILE_ROWS at a time by matmul), on wide_pool,
/// the fast and the slow cores together. faer's own parallel split gives each thread an equal share and the slow cores
/// (half as fast at these sums) kept the rest waiting, hence on_fast's 8 fast cores only; here they help (22 Dec: 2940 x
/// 2940 in 17.3 ms instead of 23.4, 3760 in 31.2 instead of 45.1). Each tile is summed in the same order as the whole
/// was (the update's 128 columns in one pass): the factor is the same to the bit (every element compared, both sizes).
/// Called on a thread of the fast pool (factor, through on_fast): the diagonal blocks as there.
fn tiled_llt(mut a: MatMut<f64>, nb: usize, wide: &rayon::ThreadPool) -> Result<(), usize> {
    const TILE_ROWS: usize = 96;
    const TILE_COLS: usize = 48;
    const TILE_PANEL: usize = 64;
    let n = a.nrows();
    let cs = a.col_stride();
    let csu = cs as usize;
    let base = Ptr(a.as_ptr_mut());
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut k = 0;
    while k < n {
        let b = nb.min(n - k);
        let d = a.as_ref().submatrix(k, k, b, b).to_owned();
        let l = d.llt(Side::Lower).map_err(|_| k)?;
        let lm = l.L();
        for c in 0..b {
            for r in c..b {
                a[(k + r, k + c)] = lm[(r, c)];
            }
        }
        if k + b < n {
            let m = n - k - b;
            let (k0, off) = (k, k + b);
            // A21 := A21 L11^-T, its rows TILE_PANEL at a time (each row on its own: the same numbers in any cut)
            wide.install(|| {
                (0..m.div_ceil(TILE_PANEL)).into_par_iter().for_each(|ci| unsafe {
                    let base = base;
                    let r0 = ci * TILE_PANEL;
                    let rn = TILE_PANEL.min(m - r0);
                    let l11 = MatRef::from_raw_parts(base.0.add(k0 + k0 * csu) as *const f64, b, b, 1, cs);
                    let a21 = MatMut::from_raw_parts_mut(base.0.add(off + r0 + k0 * csu), rn, b, 1, cs);
                    solve_lower_triangular_in_place(l11, a21.transpose_mut(), Par::Seq);
                });
            });
            // A22 -= A21 A21^T, its lower triangle: column strips, the diagonal square and the rows below it
            tasks.clear();
            let mut c0 = 0;
            while c0 < m {
                let cn = TILE_COLS.min(m - c0);
                tasks.push((c0, cn, usize::MAX, 0));
                let mut r0 = c0 + cn;
                while r0 < m {
                    let rn = TILE_ROWS.min(m - r0);
                    tasks.push((c0, cn, r0, rn));
                    r0 += rn;
                }
                c0 += cn;
            }
            let tasks = &tasks;
            wide.install(|| {
                tasks.par_iter().for_each(|&(c0, cn, r0, rn)| unsafe {
                    let base = base;
                    let a21 = |r: usize, nr: usize| MatRef::from_raw_parts(base.0.add(off + r + k0 * csu) as *const f64, nr, b, 1, cs);
                    if r0 == usize::MAX {
                        let dst = MatMut::from_raw_parts_mut(base.0.add(off + c0 + (off + c0) * csu), cn, cn, 1, cs);
                        trmatmul(dst, BlockStructure::TriangularLower, Accum::Add, a21(c0, cn), BlockStructure::Rectangular,
                                 a21(c0, cn).transpose(), BlockStructure::Rectangular, -1.0, Par::Seq);
                    } else {
                        let dst = MatMut::from_raw_parts_mut(base.0.add(off + r0 + (off + c0) * csu), rn, cn, 1, cs);
                        matmul(dst, Accum::Add, a21(r0, rn), a21(c0, cn).transpose(), -1.0, Par::Seq);
                    }
                });
            });
        }
        k += b;
    }
    Ok(())
}

fn block() -> usize {
    std::env::var("LIMBSOLVE_NB").ok().and_then(|v| v.parse().ok()).unwrap_or(128)
}

/// Factor the matrix whose lower triangle is held in sr: into l (kept as it is in sr, for ls_final), or for LU in sr
/// itself (its upper triangle filled in first).
fn factor(sr: &mut Mat<f64>, l: &mut Mat<f64>) -> Factor {
    copy_lower(l, sr);
    on_fast(|| factor_copied(sr, l))
}

fn factor_copied(sr: &mut Mat<f64>, l: &mut Mat<f64>) -> Factor {
    let done = match wide_pool() {
        Some(w) => tiled_llt(l.as_mut(), block(), w),
        None => blocked_llt(l.as_mut(), block(), faer::get_global_parallelism()),
    };
    match done {
        Ok(()) => Factor::Llt,
        Err(_) => {
            let n = sr.nrows();
            for c in 0..n {
                for r in c + 1..n {
                    let v = sr[(r, c)];
                    sr[(c, r)] = v;
                }
            }
            Factor::Lu(sr.partial_piv_lu())
        }
    }
}

/// The solve's buffers, kept from step to step (the cameras' matrices are 70-120 MB: allocated once, not per try).
pub struct Ws {
    llt: Option<Factor>,
    h: Mat<f64>,
    sr: Mat<f64>,
    l: Mat<f64>,
    nc: usize,
    // W in point order (P.pt_obs), each block transposed: wt[k][c][x] = w[pt_obs[k]].l[x][c], st likewise for s
    wt: Vec<[[f64; NL]; 3]>,
    st: Vec<[[f64; 6]; 3]>,
}

struct Normal {
    bc: Vec<f64>,
    hp: Vec<[[f64; 3]; 3]>,
    bp: Vec<V3>,
    w: Vec<WBlk>,
    gsum: Vec<[[f64; 3]; NG]>,
}

fn normal(p: &P, s: &St, ev: &Ev, vel: &[f64], w0: &[f64], w1: f64, h: &mut Mat<f64>) -> Normal {
    let np = p.np;
    let (n0, nc) = (p.n0, p.nc);
    let gcol = NL * np;
    // the turns' derivatives, once per picture: the gyro's alignment (7) and time
    let tr0 = Turner::new(p, &s.g);
    let qd: Vec<Q> = (0..np).map(|i| from_rotvec(&[s.d[3 * i], s.d[3 * i + 1], s.d[3 * i + 2]])).collect();
    let back: Vec<Q> = (0..np).map(|i| qconj(&qunit(&qmul(&tr0.at(p.tc[i]), &qd[i])))).collect();
    let mut dg = vec![[[0.0; 3]; 8]; np];
    for jj in 0..7 {
        let mut h = s.g;
        h[jj] += p.step[jj];
        let trh = Turner::new(p, &h);
        for i in 0..np {
            let q = qunit(&qmul(&trh.at(p.tc[i]), &qd[i]));
            let v = as_rotvec(&qmul(&back[i], &q));
            dg[i][jj] = [v[0] / p.step[jj], v[1] / p.step[jj], v[2] / p.step[jj]];
        }
    }
    for i in 0..np {
        let q = qunit(&qmul(&tr0.at(p.tc[i] + 1e-4), &qd[i]));
        let v = as_rotvec(&qmul(&back[i], &q));
        dg[i][7] = [v[0] / 1e-4, v[1] / 1e-4, v[2] / 1e-4];
    }
    let fz = p.f * s.k[2].exp();
    let k3 = s.k[3];
    let zm: Vec<f64> = (0..np).map(|i| p.zm[i] * s.z[i].exp()).collect();
    let limb = if p.sway { limb_turns(&s.u, p.arm) } else { Vec::new() };
    // every sighting's two rows of the Jacobian, weighted
    let rows: Vec<JRow> = (0..p.n)
        .into_par_iter()
        .with_min_len(512)
        .map(|o| {
            let e = &ev.obs[o];
            let i = p.pic[o] as usize;
            let j = p.pt[o] as usize;
            let row = p.row[o];
            let dt = k3 * row;
            let z = if e.front { e.xc[2] } else { f64::INFINITY };
            let jx0 = [[1.0 / z, 0.0, -e.x[0] / z], [0.0, 1.0 / z, -e.x[1] / z]];
            let ff = fz * zm[i];
            let mut jx = [[0.0; 3]; 2];
            for r in 0..2 {
                for c in 0..3 {
                    jx[r][c] = ff * (e.jd[2 * r] * jx0[0][c] + e.jd[2 * r + 1] * jx0[1][c]);
                }
            }
            let rm = &e.rm;
            let mut jxw = [[0.0; 3]; 2];
            for r in 0..2 {
                for c in 0..3 {
                    jxw[r][c] = jx[r][0] * rm[3 * c] + jx[r][1] * rm[3 * c + 1] + jx[r][2] * rm[3 * c + 2];
                }
            }
            let xc = e.xc;
            let sk = [[0.0, -xc[2], xc[1]], [xc[2], 0.0, -xc[0]], [-xc[1], xc[0], 0.0]];
            let mut jdr = [[0.0; 3]; 2];
            for r in 0..2 {
                for c in 0..3 {
                    jdr[r][c] = jx[r][0] * sk[0][c] + jx[r][1] * sk[1][c] + jx[r][2] * sk[2][c];
                }
            }
            let sw = e.w.sqrt();
            let mut out = JRow::default();
            let on = p.sway && p.on[j] != 0;
            // (a point on the limb: where it was turned to, about the limb's middle; and the picture's rows for its place on it)
            let mut jxp = jxw;
            let rr = if on {
                let r = [s.x[3 * j] - p.mid[0], s.x[3 * j + 1] - p.mid[1], s.x[3 * j + 2] - p.mid[2]];
                let t = &limb[i].0;
                for q in 0..2 {
                    for c in 0..3 {
                        jxp[q][c] = jxw[q][0] * t[c] + jxw[q][1] * t[3 + c] + jxw[q][2] * t[6 + c];
                    }
                }
                [
                    (t[0] * r[0] + t[1] * r[1] + t[2] * r[2]) / p.arm,
                    (t[3] * r[0] + t[4] * r[1] + t[5] * r[2]) / p.arm,
                    (t[6] * r[0] + t[7] * r[1] + t[8] * r[2]) / p.arm,
                ]
            } else {
                [0.0; 3]
            };
            for r in 0..2 {
                let l = &mut out.l[r];
                l[0] = -jxw[r][0];
                l[1] = -jxw[r][1];
                l[2] = -jxw[r][2];
                l[3] = if r == 0 { 1.0 } else { 0.0 };
                l[4] = if r == 1 { 1.0 } else { 0.0 };
                l[5] = jdr[r][0];
                l[6] = jdr[r][1];
                l[7] = jdr[r][2];
                l[8] = if r == 0 { dt } else { 0.0 };
                l[9] = if r == 1 { dt } else { 0.0 };
                l[10] = ff * e.x[r] * e.gd;
                let g = &mut out.g[r];
                for jj in 0..7 {
                    let d = &dg[i][jj];
                    g[jj] = jdr[r][0] * d[0] + jdr[r][1] * d[1] + jdr[r][2] * d[2];
                }
                g[7] = ff * e.x[r] * e.r2;
                g[8] = ff * e.x[r] * e.r2 * e.r2;
                g[9] = ff * e.x[r] * e.gd;
                g[11] = ff * e.x[r] * e.r2 * e.r2 * e.r2;
                g[12] = ff * e.x[r] * e.r2 * e.r2 * e.r2 * e.r2;
                g[13 + r] = 1.0;
                let d = &dg[i][7];
                g[10] = jdr[r][0] * d[0] * row + jdr[r][1] * d[1] * row + jdr[r][2] * d[2] * row
                    + row * (s.sl[2 * i + r] - (jxw[r][0] * vel[3 * i] + jxw[r][1] * vel[3 * i + 1] + jxw[r][2] * vel[3 * i + 2]));
                if on {
                    let cr = cross(&rr, &jxw[r]);
                    let l = &limb[i].1;
                    out.s[r] = [
                        jxw[r][0],
                        jxw[r][1],
                        jxw[r][2],
                        cr[0] * l[0] + cr[1] * l[3] + cr[2] * l[6],
                        cr[0] * l[1] + cr[1] * l[4] + cr[2] * l[7],
                        cr[0] * l[2] + cr[1] * l[5] + cr[2] * l[8],
                    ];
                }
                for c in 0..NL {
                    out.l[r][c] *= sw;
                }
                for c in 0..NG {
                    out.g[r][c] *= sw;
                }
                for c in 0..6 {
                    out.s[r][c] *= sw;
                }
                for c in 0..3 {
                    out.x[r][c] = jxp[r][c] * sw;
                }
                out.r[r] = e.e[r] * sw;
            }
            out
        })
        .collect();
    // the camera side, picture by picture: J^T J and -J^T r
    struct PicAcc {
        ll: [[f64; NL]; NL],
        lg: [[f64; NG]; NL],
        gg: [[f64; NG]; NG],
        ss: [[f64; 6]; 6],
        sl: [[f64; NL]; 6],
        sg: [[f64; NG]; 6],
        bl: [f64; NL],
        bg: [f64; NG],
        bs: [f64; 6],
    }
    let accs: Vec<PicAcc> = (0..np)
        .into_par_iter()
        .map(|i| {
            let mut a = PicAcc { ll: [[0.0; NL]; NL], lg: [[0.0; NG]; NL], gg: [[0.0; NG]; NG], ss: [[0.0; 6]; 6], sl: [[0.0; NL]; 6], sg: [[0.0; NG]; 6], bl: [0.0; NL], bg: [0.0; NG], bs: [0.0; 6] };
            for &o in &p.by_pic[i] {
                let jr = &rows[o];
                let on = p.sway && p.on[p.pt[o] as usize] != 0;
                for r in 0..2 {
                    let (l, g, sv, rv) = (&jr.l[r], &jr.g[r], &jr.s[r], jr.r[r]);
                    for x in 0..NL {
                        for y in 0..NL {
                            a.ll[x][y] += l[x] * l[y];
                        }
                        for y in 0..NG {
                            a.lg[x][y] += l[x] * g[y];
                        }
                        a.bl[x] -= l[x] * rv;
                    }
                    for x in 0..NG {
                        for y in 0..NG {
                            a.gg[x][y] += g[x] * g[y];
                        }
                        a.bg[x] -= g[x] * rv;
                    }
                    if on {
                        for x in 0..6 {
                            for y in 0..6 {
                                a.ss[x][y] += sv[x] * sv[y];
                            }
                            for y in 0..NL {
                                a.sl[x][y] += sv[x] * l[y];
                            }
                            for y in 0..NG {
                                a.sg[x][y] += sv[x] * g[y];
                            }
                            a.bs[x] -= sv[x] * rv;
                        }
                    }
                }
            }
            a
        })
        .collect();
    // the point side: 3x3 blocks, and W = J_cam^T J_point for every sighting
    let w: Vec<WBlk> = (0..p.n)
        .into_par_iter()
        .with_min_len(512)
        .map(|o| {
            let jr = &rows[o];
            let mut b = WBlk::default();
            for r in 0..2 {
                for c in 0..3 {
                    let xv = jr.x[r][c];
                    for x in 0..NL {
                        b.l[x][c] += jr.l[r][x] * xv;
                    }
                    for x in 0..NG {
                        b.g[x][c] += jr.g[r][x] * xv;
                    }
                    for x in 0..6 {
                        b.s[x][c] += jr.s[r][x] * xv;
                    }
                }
            }
            b
        })
        .collect();
    let pts: Vec<([[f64; 3]; 3], V3, [[f64; 3]; NG])> = (0..p.m)
        .into_par_iter()
        .map(|j| {
            let mut hp = [[0.0; 3]; 3];
            let mut bp = [0.0; 3];
            let mut gs = [[0.0; 3]; NG];
            for &o in &p.by_pt[j] {
                let jr = &rows[o];
                for r in 0..2 {
                    for x in 0..3 {
                        for y in 0..3 {
                            hp[x][y] += jr.x[r][x] * jr.x[r][y];
                        }
                        bp[x] -= jr.x[r][x] * jr.r[r];
                    }
                }
                for x in 0..NG {
                    for c in 0..3 {
                        gs[x][c] += w[o].g[x][c];
                    }
                }
            }
            (hp, bp, gs)
        })
        .collect();
    let hp: Vec<[[f64; 3]; 3]> = pts.iter().map(|v| v.0).collect();
    let bp: Vec<V3> = pts.iter().map(|v| v.1).collect();
    let gsum: Vec<[[f64; 3]; NG]> = pts.iter().map(|v| v.2).collect();
    // the dense camera matrix (both triangles; into the buffer kept from the last step, cleared) and its right-hand side
    if h.nrows() != nc || h.ncols() != nc {
        *h = Mat::zeros(nc, nc);
    } else {
        by_column(h, false, |_, d| d.fill(0.0));
    }
    let mut bc = vec![0.0; nc];
    let mut gg = [[0.0; NG]; NG];
    let mut bgl = [0.0; NG];
    for i in 0..np {
        let a = &accs[i];
        let li = NL * i;
        for x in 0..NL {
            for y in 0..NL {
                h[(li + x, li + y)] = a.ll[x][y];
            }
            for y in 0..NG {
                h[(li + x, gcol + y)] = a.lg[x][y];
                h[(gcol + y, li + x)] = a.lg[x][y];
            }
            bc[li + x] = a.bl[x];
        }
        for x in 0..NG {
            for y in 0..NG {
                gg[x][y] += a.gg[x][y];
            }
            bgl[x] += a.bg[x];
        }
        if p.sway {
            let si = n0 + 6 * i;
            for x in 0..6 {
                for y in 0..6 {
                    h[(si + x, si + y)] = a.ss[x][y];
                }
                for y in 0..NL {
                    h[(si + x, li + y)] = a.sl[x][y];
                    h[(li + y, si + x)] = a.sl[x][y];
                }
                for y in 0..NG {
                    h[(si + x, gcol + y)] = a.sg[x][y];
                    h[(gcol + y, si + x)] = a.sg[x][y];
                }
                bc[si + x] = a.bs[x];
            }
        }
        // priors: lens shift, turn, shift speed, zoom (with their values: bc -= pr * pv)
        for a2 in 0..2 {
            let ws = p.sw[2 * i + a2];
            h[(li + 3 + a2, li + 3 + a2)] += ws;
            bc[li + 3 + a2] -= ws * (s.s[2 * i + a2] - p.s0[2 * i + a2]);
            let wl = 1.0 / (p.lsd * p.lsd);
            h[(li + 8 + a2, li + 8 + a2)] += wl;
            bc[li + 8 + a2] -= wl * s.sl[2 * i + a2];
        }
        for a3 in 0..3 {
            let wt = 1.0 / (p.tsd[i] * p.tsd[i]);
            h[(li + 5 + a3, li + 5 + a3)] += wt;
            bc[li + 5 + a3] -= wt * s.d[3 * i + a3];
        }
        let wz = 1.0 / (p.zsd * p.zsd);
        h[(li + 10, li + 10)] += wz;
        bc[li + 10] -= wz * s.z[i];
    }
    let mut prg = [0.0; NG];
    let mut pvg = [0.0; NG];
    for a in 0..7 {
        prg[a] = 1.0 / (p.prior[a] * p.prior[a]);
        pvg[a] = s.g[a];
    }
    prg[7] = 1e-6;
    prg[8] = 1e-6;
    prg[9] = 1.0 / (p.fsd * p.fsd);
    pvg[9] = s.k[2];
    prg[10] = 1.0 / (p.rsd * p.rsd);
    pvg[10] = s.k[3] - p.ro0;
    for a in 0..2 {
        prg[11 + a] = 1.0 / (p.ksd * p.ksd);
        pvg[11 + a] = s.k[4 + a];
        prg[13 + a] = 1.0 / (p.msd * p.msd);
        pvg[13 + a] = s.k[6 + a];
    }
    for x in 0..NG {
        for y in 0..NG {
            h[(gcol + x, gcol + y)] = gg[x][y];
        }
        h[(gcol + x, gcol + x)] += prg[x];
        bc[gcol + x] = bgl[x] - prg[x] * pvg[x];
    }
    let tcol = gcol + NG;
    for t in 0..p.nt {
        h[(tcol + t, tcol + t)] += p.wq[t];
        bc[tcol + t] -= p.wq[t] * s.th[t];
    }
    if p.path {
        let nt = p.nt;
        for i in 0..np {
            if p.held[i] == 0 {
                continue;
            }
            for a in 0..3 {
                let ci = NL * i + a;
                let ph = &p.phi[(3 * i + a) * nt..(3 * i + a + 1) * nt];
                h[(ci, ci)] += p.wp;
                for t in 0..nt {
                    h[(ci, tcol + t)] -= p.wp * ph[t];
                    h[(tcol + t, ci)] -= p.wp * ph[t];
                }
                bc[ci] -= p.wp * ev.rho[3 * i + a];
            }
        }
        // H[th, th] += wp sum Phi^T Phi, bc[th] += wp sum Phi^T rho (summed over the held pictures in order)
        let mut pp = vec![0.0; nt * nt];
        let mut pr = vec![0.0; nt];
        for i in 0..np {
            if p.held[i] == 0 {
                continue;
            }
            for a in 0..3 {
                let ph = &p.phi[(3 * i + a) * nt..(3 * i + a + 1) * nt];
                for x in 0..nt {
                    if ph[x] == 0.0 {
                        continue;
                    }
                    for y in 0..nt {
                        pp[x * nt + y] += ph[x] * ph[y];
                    }
                    pr[x] += ph[x] * ev.rho[3 * i + a];
                }
            }
        }
        for x in 0..nt {
            for y in 0..nt {
                h[(tcol + x, tcol + y)] += p.wp * pp[x * nt + y];
            }
            bc[tcol + x] += p.wp * pr[x];
        }
    }
    if p.sway {
        // Lw = Dw^T diag(wander0) Dw + wander1 I, on every one of the six components
        let nb = np - 2;
        let mut lw = vec![[0.0; 5]; np]; // lw[m][d] = Lw[m, m + d - 2]
        for r in 0..nb {
            for x in 0..3 {
                for y in 0..3 {
                    lw[r + x][2 + y - x] += w0[r] * p.dw[3 * r + x] * p.dw[3 * r + y];
                }
            }
        }
        for m in 0..np {
            lw[m][2] += w1;
        }
        for m in 0..np {
            for d in 0..5 {
                let m2 = m as i64 + d as i64 - 2;
                if m2 < 0 || m2 >= np as i64 {
                    continue;
                }
                let m2 = m2 as usize;
                let v = lw[m][d];
                if v == 0.0 {
                    continue;
                }
                for a in 0..6 {
                    h[(n0 + 6 * m + a, n0 + 6 * m2 + a)] += v;
                    bc[n0 + 6 * m + a] -= v * s.u[6 * m2 + a];
                }
            }
        }
    }
    Normal { bc, hp, bp, w, gsum }
}

/// One step of lensshift.solve's loop from the present state: up to eight tries with growing damping. Returns
/// The damping after a try taken (mu / this) and after one refused (mu x mu_up). A still limb's solve: /2, x3. With
/// /5 and x8 every other try was refused, each a whole factor for nothing, and mu crept up: none of the solves had
/// settled at their 25 steps (21 Dec: n1 39 tries -> 29, its size 10.43955 -> 10.44034, settled 10.44080; 145857 32
/// -> 28 tries, the same size; the friend's arm 41 -> 35). The moving limb's solve (sway) keeps /5 and x8 for now:
/// gentler, it settles elsewhere (the friend's arm 0.4 % bigger, at a lower cost), to be weighed on more real arms.
fn mu_down(p: &P) -> f64 {
    if p.sway { 5.0 } else { 2.0 }
}

fn mu_up(p: &P) -> f64 {
    if p.sway { 8.0 } else { 3.0 }
}

/// (accepted, cost before, cost after); on acceptance st and mu are updated and the last try's factor is kept.
/// bare: only the cameras' matrix at this state, undamped, into ws.sr (for ls_final); nothing is moved.
fn step(p: &P, s: &mut St, vel: &[f64], w0: &[f64], w1: f64, mu: &mut f64, ws: &mut Ws, bare: bool) -> Result<(bool, f64, f64), String> {
    #[allow(unused_assignments)]
    let mut tm = std::time::Instant::now();
    let ev = evaluate(p, s, vel, w0, w1);
    let c0 = ev.c;
    lap!(tm, "cost");
    let nm = normal(p, s, &ev, vel, w0, w1, &mut ws.h);
    lap!(tm, "normal eqs");
    // W in point order for the Schur sums and the points' steps (the same numbers, read in order)
    if ws.wt.len() != p.n {
        ws.wt = vec![[[0.0; NL]; 3]; p.n];
    }
    ws.wt.par_iter_mut().with_min_len(1024).enumerate().for_each(|(k, d)| {
        let w = &nm.w[p.pt_obs[k]];
        for c in 0..3 {
            for x in 0..NL {
                d[c][x] = w.l[x][c];
            }
        }
    });
    if p.sway {
        if ws.st.len() != p.n {
            ws.st = vec![[[0.0; 6]; 3]; p.n];
        }
        ws.st.par_iter_mut().with_min_len(1024).enumerate().for_each(|(k, d)| {
            let w = &nm.w[p.pt_obs[k]];
            for c in 0..3 {
                for x in 0..6 {
                    d[c][x] = w.s[x][c];
                }
            }
        });
    }
    let (wt, st) = (&ws.wt, &ws.st);
    lap!(tm, "W by point");
    let np = p.np;
    let (n0, nc) = (p.n0, p.nc);
    let gcol = NL * np;
    let mut last = (false, c0, c0);
    for _ in 0..8 {
        let m_ = *mu;
        let hi: Vec<[[f64; 3]; 3]> = nm
            .hp
            .par_iter()
            .map(|a| {
                let d = m_ * (a[0][0] + a[1][1] + a[2][2]) / 3.0 + 1e-12;
                let mut b = *a;
                for x in 0..3 {
                    b[x][x] += d;
                }
                inv3(&b)
            })
            .collect();
        // Y = W Hi for every sighting, and G Hi for every point
        let y: Vec<WBlk> = (0..p.n)
            .into_par_iter()
            .with_min_len(512)
            .map(|o| {
                let hj = &hi[p.pt[o] as usize];
                let w = &nm.w[o];
                let mut b = WBlk::default();
                for x in 0..NL {
                    for c in 0..3 {
                        b.l[x][c] = w.l[x][0] * hj[0][c] + w.l[x][1] * hj[1][c] + w.l[x][2] * hj[2][c];
                    }
                }
                for x in 0..NG {
                    for c in 0..3 {
                        b.g[x][c] = w.g[x][0] * hj[0][c] + w.g[x][1] * hj[1][c] + w.g[x][2] * hj[2][c];
                    }
                }
                for x in 0..6 {
                    for c in 0..3 {
                        b.s[x][c] = w.s[x][0] * hj[0][c] + w.s[x][1] * hj[1][c] + w.s[x][2] * hj[2][c];
                    }
                }
                b
            })
            .collect();
        let gh: Vec<[[f64; 3]; NG]> = (0..p.m)
            .into_par_iter()
            .map(|j| {
                let (g, hj) = (&nm.gsum[j], &hi[j]);
                let mut b = [[0.0; 3]; NG];
                for x in 0..NG {
                    for c in 0..3 {
                        b[x][c] = g[x][0] * hj[0][c] + g[x][1] * hj[1][c] + g[x][2] * hj[2][c];
                    }
                }
                b
            })
            .collect();
        lap!(tm, "W Hi");
        // Sr = H + mu diag(H) - W Hi W^T: each picture's rows by one task (only what the lower triangle needs)
        // (its lower triangle only: the upper one is neither read nor kept up to date)
        copy_lower(&mut ws.sr, &ws.h);
        lap!(tm, "copy H");
        let sr = &mut ws.sr;
        for d in 0..nc {
            let v = ws.h[(d, d)];
            sr[(d, d)] += m_ * v;
        }
        let cs = sr.col_stride() as usize;
        let ptr = Ptr(sr.as_ptr_mut());
        // each picture's blocks summed first in its own buffers (by the other picture), then written once
        let sway = p.sway;
        (0..np).into_par_iter().for_each_init(
            || (vec![0.0f64; NL * NL * np], vec![0.0f64; if sway { 6 * NL * np } else { 0 }], vec![0.0f64; if sway { 36 * np } else { 0 }], vec![false; np], Vec::<usize>::with_capacity(np)),
            |(ll, sl_, ss, seen, touched), i| {
                let li = NL * i;
                let si = n0 + 6 * i;
                let mut lg = [[0.0f64; NG]; NL];
                let mut sg = [[0.0f64; NG]; 6];
                touched.clear();
                for &o in &p.by_pic[i] {
                    let j = p.pt[o] as usize;
                    let on = sway && p.on[j] != 0;
                    let yo = &y[o];
                    for k in p.pt_at[j]..p.pt_at[j + 1] {
                        let i2 = p.pt_pic[k] as usize;
                        let w2 = &wt[k];
                        if !seen[i2] {
                            seen[i2] = true;
                            touched.push(i2);
                        }
                        if i2 <= i {
                            let blk = &mut ll[NL * NL * i2..NL * NL * (i2 + 1)];
                            for a in 0..NL {
                                let ya = &yo.l[a];
                                let r = &mut blk[NL * a..NL * (a + 1)];
                                for b in 0..NL {
                                    r[b] += ya[0] * w2[0][b] + ya[1] * w2[1][b] + ya[2] * w2[2][b];
                                }
                            }
                        }
                        if on {
                            let blk = &mut sl_[6 * NL * i2..6 * NL * (i2 + 1)];
                            for a in 0..6 {
                                let ya = &yo.s[a];
                                let r = &mut blk[NL * a..NL * (a + 1)];
                                for b in 0..NL {
                                    r[b] += ya[0] * w2[0][b] + ya[1] * w2[1][b] + ya[2] * w2[2][b];
                                }
                            }
                            if i2 <= i {
                                let s2 = &st[k];
                                let blk = &mut ss[36 * i2..36 * i2 + 36];
                                for a in 0..6 {
                                    let ya = &yo.s[a];
                                    let r = &mut blk[6 * a..6 * a + 6];
                                    for b in 0..6 {
                                        r[b] += ya[0] * s2[0][b] + ya[1] * s2[1][b] + ya[2] * s2[2][b];
                                    }
                                }
                            }
                        }
                    }
                    let gj = &nm.gsum[j];
                    for a in 0..NL {
                        let ya = &yo.l[a];
                        for b in 0..NG {
                            lg[a][b] += ya[0] * gj[b][0] + ya[1] * gj[b][1] + ya[2] * gj[b][2];
                        }
                    }
                    if on {
                        for a in 0..6 {
                            let ya = &yo.s[a];
                            for b in 0..NG {
                                sg[a][b] += ya[0] * gj[b][0] + ya[1] * gj[b][1] + ya[2] * gj[b][2];
                            }
                        }
                    }
                }
                touched.sort_unstable();
                for &i2 in touched.iter() {
                    seen[i2] = false;
                    let l2 = NL * i2;
                    if i2 <= i {
                        let blk = &mut ll[NL * NL * i2..NL * NL * (i2 + 1)];
                        for b in 0..NL {
                            let col = (l2 + b) * cs;
                            for a in 0..NL {
                                unsafe { ptr.add(col + li + a, -blk[NL * a + b]) };
                            }
                        }
                        blk.fill(0.0);
                    }
                    if sway {
                        let blk = &mut sl_[6 * NL * i2..6 * NL * (i2 + 1)];
                        for b in 0..NL {
                            let col = (l2 + b) * cs;
                            for a in 0..6 {
                                unsafe { ptr.add(col + si + a, -blk[NL * a + b]) };
                            }
                        }
                        blk.fill(0.0);
                        if i2 <= i {
                            let s2 = n0 + 6 * i2;
                            let blk = &mut ss[36 * i2..36 * i2 + 36];
                            for b in 0..6 {
                                let col = (s2 + b) * cs;
                                for a in 0..6 {
                                    unsafe { ptr.add(col + si + a, -blk[6 * a + b]) };
                                }
                            }
                            blk.fill(0.0);
                        }
                    }
                }
                for b in 0..NG {
                    for a in 0..NL {
                        unsafe { ptr.add((li + a) * cs + gcol + b, -lg[a][b]) };
                    }
                    if sway {
                        for a in 0..6 {
                            unsafe { ptr.add((gcol + b) * cs + si + a, -sg[a][b]) };
                        }
                    }
                }
            },
        );
        let ggs: Vec<[[f64; NG]; NG]> = (0..p.m)
            .into_par_iter()
            .map(|j| {
                let (a, g) = (&gh[j], &nm.gsum[j]);
                let mut b = [[0.0; NG]; NG];
                for x in 0..NG {
                    for z in 0..NG {
                        b[x][z] = a[x][0] * g[z][0] + a[x][1] * g[z][1] + a[x][2] * g[z][2];
                    }
                }
                b
            })
            .collect();
        let mut gg = [[0.0; NG]; NG];
        for b in &ggs {
            for x in 0..NG {
                for z in 0..NG {
                    gg[x][z] += b[x][z];
                }
            }
        }
        for x in 0..NG {
            for z in 0..NG {
                sr[(gcol + x, gcol + z)] -= gg[x][z];
            }
        }
        lap!(tm, "schur");
        if bare {
            ws.nc = nc;
            return Ok((false, c0, c0));
        }
        // the right-hand side: bc - W Hi bp
        let mut rhs = nm.bc.clone();
        let parts: Vec<([f64; NL], [f64; 6])> = (0..np)
            .into_par_iter()
            .map(|i| {
                let mut l = [0.0; NL];
                let mut sv = [0.0; 6];
                for &o in &p.by_pic[i] {
                    let j = p.pt[o] as usize;
                    let b = &nm.bp[j];
                    let yo = &y[o];
                    for a in 0..NL {
                        l[a] += yo.l[a][0] * b[0] + yo.l[a][1] * b[1] + yo.l[a][2] * b[2];
                    }
                    if p.sway && p.on[j] != 0 {
                        for a in 0..6 {
                            sv[a] += yo.s[a][0] * b[0] + yo.s[a][1] * b[1] + yo.s[a][2] * b[2];
                        }
                    }
                }
                (l, sv)
            })
            .collect();
        for i in 0..np {
            for a in 0..NL {
                rhs[NL * i + a] -= parts[i].0[a];
            }
            if p.sway {
                for a in 0..6 {
                    rhs[n0 + 6 * i + a] -= parts[i].1[a];
                }
            }
        }
        for j in 0..p.m {
            let (a, b) = (&gh[j], &nm.bp[j]);
            for x in 0..NG {
                rhs[gcol + x] -= a[x][0] * b[0] + a[x][1] * b[1] + a[x][2] * b[2];
            }
        }
        lap!(tm, "rhs");
        let llt = factor(&mut ws.sr, &mut ws.l);
        lap!(tm, "cholesky");
        let mut dcm = Mat::<f64>::from_fn(nc, 1, |r, _| rhs[r]);
        llt.solve_in_place(&ws.l, dcm.as_mut());
        let dc: Vec<f64> = (0..nc).map(|r| dcm[(r, 0)]).collect();
        lap!(tm, "solve");
        ws.llt = Some(llt);
        ws.nc = nc;
        // the points' steps, and the new state
        let dp: Vec<V3> = (0..p.m)
            .into_par_iter()
            .map(|j| {
                let mut b = nm.bp[j];
                for k in p.pt_at[j]..p.pt_at[j + 1] {
                    let i = p.pt_pic[k] as usize;
                    let w = &wt[k];
                    for c in 0..3 {
                        let mut v = 0.0;
                        for a in 0..NL {
                            v += w[c][a] * dc[NL * i + a];
                        }
                        if p.sway && p.on[j] != 0 {
                            for a in 0..6 {
                                v += st[k][c][a] * dc[n0 + 6 * i + a];
                            }
                        }
                        b[c] -= v;
                    }
                }
                let g = &nm.gsum[j];
                for c in 0..3 {
                    let mut v = 0.0;
                    for a in 0..NG {
                        v += g[a][c] * dc[gcol + a];
                    }
                    b[c] -= v;
                }
                let hj = &hi[j];
                [
                    hj[0][0] * b[0] + hj[0][1] * b[1] + hj[0][2] * b[2],
                    hj[1][0] * b[0] + hj[1][1] * b[1] + hj[1][2] * b[2],
                    hj[2][0] * b[0] + hj[2][1] * b[1] + hj[2][2] * b[2],
                ]
            })
            .collect();
        let mut t = s.clone();
        for i in 0..np {
            let q = &dc[NL * i..NL * (i + 1)];
            for a in 0..3 {
                t.c[3 * i + a] += q[a];
            }
            t.s[2 * i] += q[3];
            t.s[2 * i + 1] += q[4];
            let nd = as_rotvec(&qunit(&qmul(&from_rotvec(&[s.d[3 * i], s.d[3 * i + 1], s.d[3 * i + 2]]), &from_rotvec(&[q[5], q[6], q[7]]))));
            t.d[3 * i..3 * i + 3].copy_from_slice(&nd);
            t.sl[2 * i] += q[8];
            t.sl[2 * i + 1] += q[9];
            t.z[i] += q[10];
        }
        for j in 0..p.m {
            for c in 0..3 {
                t.x[3 * j + c] += dp[j][c];
            }
        }
        for a in 0..7 {
            t.g[a] += dc[gcol + a];
        }
        for a in 0..NK {
            t.k[a] += dc[gcol + 7 + a];
        }
        for a in 0..p.nt {
            t.th[a] += dc[gcol + NG + a];
        }
        if p.sway {
            for a in 0..6 * np {
                t.u[a] += dc[n0 + a];
            }
        }
        lap!(tm, "update");
        let c1 = evaluate(p, &t, vel, w0, w1).c;
        lap!(tm, "trial cost");
        if timing() {
            eprintln!("[limbsolve] try mu {:.3e} cost {:.9e} -> {:.9e} {}", m_, c0, c1, if c1 < c0 { "taken" } else { "refused" });
        }
        if c1 < c0 {
            *mu = (m_ / mu_down(p)).max(1e-9);
            *s = t;
            return Ok((true, c0, c1));
        }
        *mu = m_ * mu_up(p);
        last = (false, c0, c1);
    }
    Ok(last)
}

// ------------------------------------------------------------ C interface for ctypes (limbscan/fastsolve.py)

#[no_mangle]
pub extern "C" fn ls_new() -> *mut Ws {
    let n = std::env::var("LIMBSOLVE_FAER_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    faer::set_global_parallelism(Par::rayon(n));
    // both pools made here, on the caller's thread: their cores are read from the calling thread's own affinity, and
    // made first inside on_fast that is one core (the wide pool then had none to add and was never used)
    let _ = (fast_pool(), wide_pool());
    Box::into_raw(Box::new(Ws { llt: None, h: Mat::zeros(0, 0), sr: Mat::zeros(0, 0), l: Mat::zeros(0, 0), nc: 0, wt: Vec::new(), st: Vec::new() }))
}

/// # Safety
/// ws from ls_new, freed once.
#[no_mangle]
pub unsafe extern "C" fn ls_free(ws: *mut Ws) {
    if !ws.is_null() {
        drop(Box::from_raw(ws));
    }
    bigcache::drain();
}

unsafe fn wander<'a>(p: &P, st: &'a State) -> (&'a [f64], f64) {
    let nb = if p.sway { p.np - 2 } else { 0 };
    (sl(st.wander0 as *const f64, nb), if p.sway { *st.wander1 } else { 0.0 })
}

/// The cost at the present state; e_out (2 n) and rho_out (3 N) are filled when not null.
///
/// # Safety
/// All pointers as described in Prob and State, alive for the call.
#[no_mangle]
pub unsafe extern "C" fn ls_cost(prob: *const Prob, st: *const State, e_out: *mut f64, rho_out: *mut f64) -> f64 {
    let p = P::new(&*prob);
    let st = &*st;
    let s = St::load(&p, st);
    let (w0, w1) = wander(&p, st);
    let vel = sl(st.vel, 3 * p.np);
    let ev = evaluate(&p, &s, vel, w0, w1);
    if !e_out.is_null() {
        let e = slice::from_raw_parts_mut(e_out, 2 * p.n);
        for (o, v) in ev.obs.iter().enumerate() {
            e[2 * o] = v.e[0];
            e[2 * o + 1] = v.e[1];
        }
    }
    if !rho_out.is_null() {
        slice::from_raw_parts_mut(rho_out, 3 * p.np).copy_from_slice(&ev.rho);
    }
    ev.c
}

/// One step; out = (cost before, cost after the last try). Returns 1 when a try lowered the cost (state and mu
/// updated), 0 when none of the eight did, -1 on a failed factorisation.
///
/// # Safety
/// As ls_cost; ws from ls_new.
#[no_mangle]
pub unsafe extern "C" fn ls_step(ws: *mut Ws, prob: *const Prob, st: *const State, out: *mut f64) -> i64 {
    #[allow(unused_assignments)]
    let mut tm = std::time::Instant::now();
    let p = P::new(&*prob);
    let st = &*st;
    let mut s = St::load(&p, st);
    lap!(tm, "setup");
    let (w0, w1) = wander(&p, st);
    let vel = sl(st.vel, 3 * p.np);
    let mut mu = *st.mu;
    match step(&p, &mut s, vel, w0, w1, &mut mu, &mut *ws, false) {
        Ok((ok, c0, c1)) => {
            *out = c0;
            *out.add(1) = c1;
            *st.mu = mu;
            if ok {
                s.store(st);
                1
            } else {
                0
            }
        }
        Err(_) => -1,
    }
}

/// The limb's pace at every picture from its movement and what is not known of it (lensshift.solve, `sway and
/// it >= 4`), with the factor of the last try: q_sway, wander0, wander1 updated.
///
/// # Safety
/// As ls_step.
#[no_mangle]
pub unsafe extern "C" fn ls_em(ws: *mut Ws, prob: *const Prob, st: *const State) -> i64 {
    let p = P::new(&*prob);
    let st = &*st;
    let ws = &*ws;
    let llt = match &ws.llt {
        Some(l) => l,
        None => return -1,
    };
    let np = p.np;
    let nb = np - 2;
    let n0 = p.n0;
    let ns = 6 * np;
    // E = inv(Sr)[n0:, n0:]: from the corner of the Cholesky factor (E = Linv^T Linv, Linv the inverse of the
    // factor's last block, so E[r, s] = sum_k Linv[k, r] Linv[k, s]), or with LU by solving for those columns
    let mut linv = Mat::<f64>::zeros(0, 0);
    let mut full = Mat::<f64>::zeros(0, 0);
    match llt {
        Factor::Llt => {
            let sub = ws.l.as_ref().submatrix(n0, n0, ns, ns);
            linv = Mat::<f64>::zeros(ns, ns);
            on_fast(|| faer::linalg::triangular_inverse::invert_lower_triangular(linv.as_mut(), sub, faer::get_global_parallelism()));
        }
        Factor::Lu(_) => {
            full = Mat::<f64>::from_fn(ws.nc, ns, |r, c| if r == n0 + c { 1.0 } else { 0.0 });
            llt.solve_in_place(&ws.l, full.as_mut());
        }
    }
    let is_llt = matches!(llt, Factor::Llt);
    let (li, fu) = (&linv, &full);
    let ent = |r: usize, s2: usize| -> f64 {
        if !is_llt {
            return fu[(n0 + r, s2)];
        }
        let k0 = r.max(s2);
        let (cr, cs) = (li.col(r), li.col(s2));
        let mut v = 0.0;
        for k in k0..ns {
            v += cr[k] * cs[k];
        }
        v
    };
    let u = sl(st.u as *const f64, 6 * np);
    let th0 = *st.th;
    let vm: Vec<f64> = (0..nb)
        .into_par_iter()
        .map(|i| {
            let d = [p.dw[3 * i], p.dw[3 * i + 1], p.dw[3 * i + 2]];
            let mut tot = 0.0;
            for a in 0..6 {
                let mut v = 0.0;
                for x in 0..3 {
                    for y in 0..3 {
                        v += d[x] * d[y] * ent(6 * (i + x) + a, 6 * (i + y) + a);
                    }
                }
                let du = d[0] * u[6 * i + a] + d[1] * u[6 * (i + 1) + a] + d[2] * u[6 * (i + 2) + a];
                tot += (du * du + v) / p.span[i];
            }
            tot / 6.0
        })
        .collect();
    let q = slice::from_raw_parts_mut(st.q_sway, nb);
    let w0 = slice::from_raw_parts_mut(st.wander0, nb);
    for i in 0..nb {
        let mut v = 0.0;
        for i2 in 0..nb {
            v += p.near[i * nb + i2] * vm[i2];
        }
        q[i] = (v.sqrt() / th0).clamp(p.lo, p.hi);
        w0[i] = 1.0 / ((q[i] * th0).powi(2) * p.span[i]);
    }
    *st.wander1 = 1.0 / (th0 * th0);
    0
}

/// (Sr + 1e12 u u^T)^-1 [j, j] for the given j, with u from the cameras' centres (lensshift.solve after its loop):
/// the last try's Sr with the units held, factored once more.
///
/// # Safety
/// As ls_step; js has nj entries, out nj.
#[no_mangle]
pub unsafe extern "C" fn ls_final(ws: *mut Ws, prob: *const Prob, st: *const State, js: *const i64, nj: i64, out: *mut f64) -> i64 {
    let p = P::new(&*prob);
    let st = &*st;
    let ws = &mut *ws;
    // the matrix at the end state, undamped: the last try's own is damped, a million times over after refused tries, and
    // the size then looked certain to 0.02 %
    let (w0, w1) = wander(&p, st);
    if step(&p, &mut St::load(&p, st), sl(st.vel, 3 * p.np), w0, w1, &mut 1e-9, ws, true).is_err() {
        return -1;
    }
    let nc = ws.nc;
    let sr = &mut ws.sr;
    let np = p.np;
    let c = sl(st.c as *const f64, 3 * np);
    let mut mean = [0.0; 3];
    for i in 0..np {
        for a in 0..3 {
            mean[a] += c[3 * i + a];
        }
    }
    for a in 0..3 {
        mean[a] /= np as f64;
    }
    let mut ss = 0.0;
    for i in 0..np {
        for a in 0..3 {
            ss += (c[3 * i + a] - mean[a]).powi(2);
        }
    }
    let idx: Vec<(usize, f64)> = (0..np).flat_map(|i| (0..3).map(move |a| (NL * i + a, i, a))).map(|(r, i, a)| (r, (c[3 * i + a] - mean[a]) / ss)).collect();
    for &(r, ur) in &idx {
        for &(q, uq) in &idx {
            if r >= q {
                sr[(r, q)] += 1e12 * ur * uq;
            }
        }
    }
    let llt = factor(&mut ws.sr, &mut ws.l);
    let js = sl(js, nj as usize);
    for (q, &j) in js.iter().enumerate() {
        let mut e = Mat::<f64>::zeros(nc, 1);
        e[(j as usize, 0)] = 1.0;
        llt.solve_in_place(&ws.l, e.as_mut());
        *out.add(q) = e[(j as usize, 0)];
    }
    ws.llt = None; // (ws.l now holds this factor, not the last try's)
    0
}

/// The stabiliser's lens as something dragged between two stops (lensshift.lens_path): it goes along with the turn w (px/s)
/// times a gain, creeps back to a resting place at the rate leak, and never leaves [lo, hi]. For each of n_sets rows of
/// params (start, gain, leak, rest, lo, hi, lag), the lens's place at the times at (increasing) into out (n_sets x n_at).
#[no_mangle]
pub unsafe extern "C" fn ls_drag(n: i64, t: *const f64, w: *const f64, n_at: i64, at: *const f64, n_sets: i64, params: *const f64, out: *mut f64) -> i64 {
    let (n, na, ns) = (n as usize, n_at as usize, n_sets as usize);
    if n < 2 {
        return -1;
    }
    let (t, w, at, ps) = (sl(t, n), sl(w, n), sl(at, na), sl(params, 7 * ns));
    slice::from_raw_parts_mut(out, na * ns).par_chunks_mut(na.max(1)).zip(ps.par_chunks(7)).for_each(|(o, p)| {
        let (gain, leak, rest, lo, hi, lag) = (p[1], p[2], p[3], p[4], p[5], p[6]);
        let mut x = p[0].max(lo).min(hi);
        let mut a = 0;
        for i in 1..n {
            let h = t[i] - t[i - 1];
            let was = x;
            x = (x + h * (gain * 0.5 * (w[i - 1] + w[i]) - leak * (x - rest))).max(lo).min(hi);
            while a < na && (at[a] - lag <= t[i] || i == n - 1) {
                let u = ((at[a] - lag - t[i - 1]) / h).clamp(0.0, 1.0);
                o[a] = was + u * (x - was);
                a += 1;
            }
        }
    });
    0
}
