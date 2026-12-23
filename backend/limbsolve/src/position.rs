//! The cameras' places and the points' from the cameras' turns (GLOMAP's rotation averaging) and the tracks: what
//! GLOMAP's global positioning finds, in a fraction of its time. It solves BATA (every observed ray against the
//! direction from its camera to its point, with a free length per observation: ~170 000 more unknowns) by Ceres from
//! random places, 50-100 rounds of ~100 ms; here the lengths are left out (the error is the chord between the two
//! unit directions, ~ the angle between them, which is what BATA's comes to with each length at its best) and the
//! start is every camera one unit behind a common point it looks at (a walk-around looks at the limb), the points
//! where their rays meet. Huber on the chord as GLOMAP's (0.1). Damped Gauss-Newton with the points eliminated:
//! the cameras' matrix is only 3 x cameras.
//!
//! Every sum runs in a fixed order: the same numbers on every run.

use faer::Mat;
use rayon::prelude::*;

type M3 = [[f64; 3]; 3];
type V3 = [f64; 3];

fn inv3(m: &M3) -> Option<M3> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !(det.abs() > 1e-300) || !det.is_finite() {
        return None;
    }
    let id = 1.0 / det;
    Some([
        [c00 * id, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id],
        [c01 * id, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id],
        [c02 * id, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id],
    ])
}

fn mm(a: &M3, b: &M3) -> M3 {
    let mut o = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            o[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    o
}

fn mv(a: &M3, v: &V3) -> V3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

struct Obs {
    a: M3,   // w (I - u u^T) / n^2: the observation's block of J^T W J (+ for its point and its camera, - between)
    g: V3,   // w (I - u u^T) d / n: -J^T W r for its point (its camera's is minus this)
}

struct Prob<'a> {
    cam: &'a [i64],
    pt: &'a [i64],
    d: Vec<V3>,
    by_pt: Vec<Vec<usize>>,
    by_cam: Vec<Vec<usize>>,
    delta: f64,
}

fn rho(p: &Prob, s: f64) -> (f64, f64) {
    // Huber on the chord's length: (cost, weight)
    let d2 = p.delta * p.delta;
    if s <= d2 {
        (s, 1.0)
    } else {
        let r = s.sqrt();
        (2.0 * p.delta * r - d2, p.delta / r)
    }
}

fn linearize(p: &Prob, c: &[V3], x: &[V3]) -> Vec<Obs> {
    (0..p.cam.len())
        .into_par_iter()
        .with_min_len(1024)
        .map(|o| {
            let (i, j) = (p.cam[o] as usize, p.pt[o] as usize);
            let v = [x[j][0] - c[i][0], x[j][1] - c[i][1], x[j][2] - c[i][2]];
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
            let u = [v[0] / n, v[1] / n, v[2] / n];
            let d = &p.d[o];
            let r = [u[0] - d[0], u[1] - d[1], u[2] - d[2]];
            let w = rho(p, r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).1;
            let mut a = [[0.0; 3]; 3];
            for k in 0..3 {
                for l in 0..3 {
                    a[k][l] = w * ((if k == l { 1.0 } else { 0.0 }) - u[k] * u[l]) / (n * n);
                }
            }
            let ud = u[0] * d[0] + u[1] * d[1] + u[2] * d[2];
            let g = [w * (d[0] - u[0] * ud) / n, w * (d[1] - u[1] * ud) / n, w * (d[2] - u[2] * ud) / n];
            Obs { a, g }
        })
        .collect()
}

fn total(p: &Prob, c: &[V3], x: &[V3]) -> f64 {
    let per: Vec<f64> = (0..p.by_pt.len())
        .into_par_iter()
        .map(|j| {
            let mut s = 0.0;
            for &o in &p.by_pt[j] {
                let i = p.cam[o] as usize;
                let v = [x[j][0] - c[i][0], x[j][1] - c[i][1], x[j][2] - c[i][2]];
                let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
                let d = &p.d[o];
                let r = [v[0] / n - d[0], v[1] / n - d[1], v[2] / n - d[2]];
                s += rho(p, r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).0;
            }
            s
        })
        .collect();
    per.iter().sum()
}

fn damp(m: &mut M3, mu: f64) {
    for k in 0..3 {
        m[k][k] += mu * m[k][k].clamp(1e-6, 1e32);
    }
}

/// One damped step from the linearization: (dc, dx), or None when the cameras' matrix is not positive definite.
fn solve_step(p: &Prob, ob: &[Obs], mu: f64) -> Option<(Vec<V3>, Vec<V3>, f64)> {
    let (nc, np) = (p.by_cam.len(), p.by_pt.len());
    // the points' blocks, damped, inverted; and their right-hand sides
    let pts: Vec<Option<(M3, V3)>> = (0..np)
        .into_par_iter()
        .map(|j| {
            let mut h = [[0.0; 3]; 3];
            let mut b = [0.0; 3];
            for &o in &p.by_pt[j] {
                for k in 0..3 {
                    for l in 0..3 {
                        h[k][l] += ob[o].a[k][l];
                    }
                    b[k] += ob[o].g[k];
                }
            }
            damp(&mut h, mu);
            inv3(&h).map(|hi| (hi, b))
        })
        .collect();
    let pts: Vec<(M3, V3)> = pts.into_iter().collect::<Option<Vec<_>>>()?;
    // the cameras' matrix S = Hcc - Hcx Hxx^-1 Hxc (lower triangle) and its right-hand side, a camera's rows each
    let n3 = 3 * nc;
    let mut s = Mat::<f64>::zeros(n3, n3);
    let rows: Vec<(Vec<(usize, M3)>, V3)> = (0..nc)
        .into_par_iter()
        .map(|i| {
            let mut acc: Vec<M3> = vec![[[0.0; 3]; 3]; i + 1];
            let mut hit = vec![false; i + 1];
            let mut hcc = [[0.0; 3]; 3];
            let mut rhs = [0.0; 3];
            for &o in &p.by_cam[i] {
                let j = p.pt[o] as usize;
                let (hi, bx) = &pts[j];
                let y = mm(&ob[o].a, hi);
                let yb = mv(&y, bx);
                for k in 0..3 {
                    for l in 0..3 {
                        hcc[k][l] += ob[o].a[k][l];
                    }
                    rhs[k] += yb[k] - ob[o].g[k];
                }
                for &o2 in &p.by_pt[j] {
                    let i2 = p.cam[o2] as usize;
                    if i2 > i {
                        continue;
                    }
                    let z = mm(&y, &ob[o2].a);
                    let blk = &mut acc[i2];
                    for k in 0..3 {
                        for l in 0..3 {
                            blk[k][l] -= z[k][l];
                        }
                    }
                    hit[i2] = true;
                }
            }
            damp(&mut hcc, mu);
            for k in 0..3 {
                for l in 0..3 {
                    acc[i][k][l] += hcc[k][l];
                }
            }
            hit[i] = true;
            let out: Vec<(usize, M3)> = (0..=i).filter(|&i2| hit[i2]).map(|i2| (i2, acc[i2])).collect();
            (out, rhs)
        })
        .collect();
    let mut rhs = Mat::<f64>::zeros(n3, 1);
    for (i, (blks, r)) in rows.iter().enumerate() {
        for &(i2, ref b) in blks {
            for k in 0..3 {
                for l in 0..3 {
                    s[(3 * i + k, 3 * i2 + l)] = b[k][l];
                }
            }
        }
        for k in 0..3 {
            rhs[(3 * i + k, 0)] = r[k];
        }
    }
    // (a few threads: faer's default, all of them, takes 30-50 ms on this 900 x 900 matrix instead of 3-8)
    let par = faer::Par::rayon(8);
    super::blocked_llt(s.as_mut(), 128, par).ok()?;
    faer::linalg::triangular_solve::solve_lower_triangular_in_place(s.as_ref(), rhs.as_mut(), par);
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(s.as_ref().transpose(), rhs.as_mut(), par);
    let dc: Vec<V3> = (0..nc).map(|i| [rhs[(3 * i, 0)], rhs[(3 * i + 1, 0)], rhs[(3 * i + 2, 0)]]).collect();
    let dx: Vec<V3> = (0..np)
        .into_par_iter()
        .map(|j| {
            let (hi, bx) = &pts[j];
            let mut b = *bx;
            for &o in &p.by_pt[j] {
                let t = mv(&ob[o].a, &dc[p.cam[o] as usize]);
                for k in 0..3 {
                    b[k] += t[k];
                }
            }
            mv(hi, &b)
        })
        .collect();
    // the reduction the damped model predicts: d^T b + mu d^T D d (b the right-hand side before the points were
    // eliminated, D the clamped diagonal it was damped with)
    let mut pred = 0.0;
    for i in 0..nc {
        let mut hc = [[0.0; 3]; 3];
        let mut bc = [0.0; 3];
        for &o in &p.by_cam[i] {
            for k in 0..3 {
                hc[k][k] += ob[o].a[k][k];
                bc[k] -= ob[o].g[k];
            }
        }
        for k in 0..3 {
            pred += dc[i][k] * bc[k] + mu * hc[k][k].clamp(1e-6, 1e32) * dc[i][k] * dc[i][k];
        }
    }
    for j in 0..np {
        let mut hx = [0.0; 3];
        for &o in &p.by_pt[j] {
            for k in 0..3 {
                hx[k] += ob[o].a[k][k];
            }
        }
        for k in 0..3 {
            pred += dx[j][k] * pts[j].1[k] + mu * hx[k].clamp(1e-6, 1e32) * dx[j][k] * dx[j][k];
        }
    }
    Some((dc, dx, pred))
}

/// The cameras' centres (nc x 3) and the points (np x 3) from the cameras' turns rot (nc x 9, camera from world,
/// row by row) and each observation's camera, point and ray in its camera (no x 3). info (5): rounds, start cost,
/// end cost, start chord rms, tries. Returns 0.
///
/// # Safety
/// The pointers hold the sizes given; cam and pt within range.
#[no_mangle]
pub unsafe extern "C" fn gp_solve(nc: i64, np: i64, no: i64, rot: *const f64, cam: *const i64, pt: *const i64,
                                  ray: *const f64, c_out: *mut f64, x_out: *mut f64, delta: f64, max_it: i64,
                                  info: *mut f64) -> i64 {
    // its own few threads: the loops here are short, and spread over all 28 (the slower cores too) they took 2-3x as
    // long
    let (nc, np, no) = (nc as usize, np as usize, no as usize);
    let rot = std::slice::from_raw_parts(rot, 9 * nc);
    let cam = std::slice::from_raw_parts(cam, no);
    let pt = std::slice::from_raw_parts(pt, no);
    let ray = std::slice::from_raw_parts(ray, 3 * no);
    // (the factorisations' pool, one thread held to each fast core, when it has as many threads: the same work split)
    let n = std::env::var("LIMBSOLVE_GP_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let (c, x, inf) = match super::fast_pool().filter(|p| p.current_num_threads() == n) {
        Some(pool) => pool.install(|| place(np, rot, cam, pt, ray, delta, max_it)),
        None => match rayon::ThreadPoolBuilder::new().num_threads(n).build() {
            Ok(pool) => pool.install(|| place(np, rot, cam, pt, ray, delta, max_it)),
            Err(_) => place(np, rot, cam, pt, ray, delta, max_it),
        },
    };
    for i in 0..nc {
        for k in 0..3 {
            *c_out.add(3 * i + k) = c[i][k];
        }
    }
    for j in 0..np {
        for k in 0..3 {
            *x_out.add(3 * j + k) = x[j][k];
        }
    }
    for k in 0..5 {
        *info.add(k) = inf[k];
    }
    drop((c, x));
    crate::bigcache::drain();
    0
}

fn place(np: usize, rot: &[f64], cam: &[i64], pt: &[i64], ray: &[f64], delta: f64, max_it: i64) -> (Vec<V3>, Vec<V3>, [f64; 5]) {
    let (nc, no) = (rot.len() / 9, cam.len());
    // the rays in the world: R^T ray, unit
    let d: Vec<V3> = (0..no)
        .into_par_iter()
        .map(|o| {
            let r = &rot[9 * cam[o] as usize..9 * cam[o] as usize + 9];
            let q = &ray[3 * o..3 * o + 3];
            let w = [
                r[0] * q[0] + r[3] * q[1] + r[6] * q[2],
                r[1] * q[0] + r[4] * q[1] + r[7] * q[2],
                r[2] * q[0] + r[5] * q[1] + r[8] * q[2],
            ];
            let n = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            [w[0] / n, w[1] / n, w[2] / n]
        })
        .collect();
    let mut by_pt = vec![Vec::new(); np];
    let mut by_cam = vec![Vec::new(); nc];
    for o in 0..no {
        by_pt[pt[o] as usize].push(o);
        by_cam[cam[o] as usize].push(o);
    }
    let p = Prob { cam, pt, d, by_pt, by_cam, delta };
    // start: each camera one unit behind the origin along its optical axis (centre = -R^T e_z), the points where
    // their rays pass closest
    let mut c: Vec<V3> = (0..nc).map(|i| [-rot[9 * i + 6], -rot[9 * i + 7], -rot[9 * i + 8]]).collect();
    let mut x: Vec<V3> = (0..np)
        .into_par_iter()
        .map(|j| {
            let mut a = [[0.0; 3]; 3];
            let mut b = [0.0; 3];
            for &o in &p.by_pt[j] {
                let (dd, ci) = (&p.d[o], &c[p.cam[o] as usize]);
                for k in 0..3 {
                    for l in 0..3 {
                        let pk = (if k == l { 1.0 } else { 0.0 }) - dd[k] * dd[l];
                        a[k][l] += pk;
                        b[k] += pk * ci[l];
                    }
                }
            }
            match inv3(&a) {
                Some(ai) => mv(&ai, &b),
                None => [0.0; 3],
            }
        })
        .collect();
    let t0 = std::time::Instant::now();
    let mut cost = total(&p, &c, &x);
    let start = cost;
    let mut mu = 1e-4;
    let mut nu = 2.0;
    let mut it = 0;
    let mut tries = 0;
    let mut done = false;
    let show = std::env::var_os("LIMBSOLVE_TIME").is_some();
    while !done && it < max_it as usize {
        it += 1;
        let ob = linearize(&p, &c, &x);
        let mut taken = false;
        while mu < 1e12 {
            tries += 1;
            let step = solve_step(&p, &ob, mu);
            let Some((dc, dx, pred)) = step else {
                mu *= nu;
                nu *= 2.0;
                continue;
            };
            let c1: Vec<V3> = c.iter().zip(&dc).map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]).collect();
            let x1: Vec<V3> = x.iter().zip(&dx).map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]).collect();
            let k1 = total(&p, &c1, &x1);
            let gain = (cost - k1) / pred.max(1e-300);
            if show {
                eprintln!("[gp] round {} mu {:.2e} cost {:.6e} -> {:.6e} gain {:.2} {:?}", it, mu, cost, k1, gain, t0.elapsed());
            }
            if k1 < cost {
                // (Nielsen's update, as Ceres's: well predicted steps loosen the damping, poorly predicted ones tighten it)
                done = (cost - k1) / cost < 1e-5;
                c = c1;
                x = x1;
                cost = k1;
                mu = (mu * (1.0f64 / 3.0).max(1.0 - (2.0 * gain - 1.0).powi(3))).max(1e-9);
                nu = 2.0;
                taken = true;
                break;
            }
            mu *= nu;
            nu *= 2.0;
        }
        if !taken {
            break;
        }
    }
    let n_obs = no.max(1) as f64;
    (c, x, [it as f64, start, cost, (start / n_obs).sqrt(), tries as f64])
}
