//! shape.py's two smoothing solves, (I + c L) x = b, L the mesh's graph Laplacian (each vertex's distinct
//! neighbours, -1 each, their count on the diagonal): the photo normals' weights faded in over the surface
//! (normal_weights, c from 3 mm), and the GPU step's correction low-passed (clean, c = 10). scipy's SuperLU took
//! 1.3-1.4 s for each on a 200 000-vertex arm (21 Dec: 2.7 s of the shape step); the matrix is symmetric positive
//! definite, so a sparse Cholesky factor (faer: AMD fill-reducing order, supernodal) gives the same solution, to
//! rounding (2e-15), in 0.29 s: the order 94 ms (once per mesh: both solves share it), the factor 160 ms, a solve
//! 7 ms per right-hand side. One thread: faer's parallel factor and solve were slower here (more, smaller pieces),
//! and one thread gives the same numbers on every run.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::cholesky::{factorize_symbolic_cholesky, CholeskySymbolicParams, LltRef, SymbolicCholesky, SymmetricOrdering};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};
use std::slice;

pub struct Sm {
    n: usize,
    col: Vec<usize>,
    row: Vec<usize>,
    deg: Vec<f64>,
    symb: SymbolicCholesky<usize>,
    l: Vec<f64>, // the factor's values, empty until sm_factor
}

/// Each vertex's distinct neighbours (not itself), sorted: (start of each list, the lists).
fn neighbours(n: usize, f: &[i64]) -> (Vec<usize>, Vec<usize>) {
    let mut at = vec![0usize; n + 1];
    for t in f.chunks_exact(3) {
        for &v in t {
            at[v as usize + 1] += 2;
        }
    }
    for i in 0..n {
        at[i + 1] += at[i];
    }
    let mut fill = at.clone();
    let mut nb = vec![0usize; at[n]];
    for t in f.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        for (v, p, q) in [(a, b, c), (b, c, a), (c, a, b)] {
            nb[fill[v]] = p;
            nb[fill[v] + 1] = q;
            fill[v] += 2;
        }
    }
    // sorted, repeats and the vertex itself (a collapsed face) taken out
    let mut start = vec![0usize; n + 1];
    let mut out = Vec::with_capacity(at[n] / 2 + n);
    for v in 0..n {
        let l = &mut nb[at[v]..at[v + 1]];
        l.sort_unstable();
        let mut last = usize::MAX;
        for &u in l.iter() {
            if u != last && u != v {
                out.push(u);
            }
            last = u;
        }
        start[v + 1] = out.len();
    }
    (start, out)
}

fn timing() -> bool {
    std::env::var_os("LIMBSOLVE_TIME").is_some()
}

/// The mesh's matrix pattern and its fill-reducing order. faces: nf x 3 vertex indices (< n). Null if they are not.
///
/// # Safety
/// faces holds nf * 3 values. The result is freed once, by sm_free.
#[no_mangle]
pub unsafe extern "C" fn sm_new(n: i64, nf: i64, faces: *const i64) -> *mut Sm {
    let t0 = std::time::Instant::now();
    let n = n as usize;
    let f = slice::from_raw_parts(faces, nf as usize * 3);
    if f.iter().any(|&v| v < 0 || v as usize >= n) {
        return std::ptr::null_mut();
    }
    let (start, nb) = neighbours(n, f);
    // the lower half, column by column: the diagonal, then the neighbours below it
    let mut col = Vec::with_capacity(n + 1);
    let mut row = Vec::with_capacity(n + nb.len() / 2);
    let mut deg = Vec::with_capacity(n);
    col.push(0usize);
    for j in 0..n {
        let l = &nb[start[j]..start[j + 1]];
        deg.push(l.len() as f64);
        row.push(j);
        row.extend(l.iter().filter(|&&i| i > j));
        col.push(row.len());
    }
    let sym = SymbolicSparseColMatRef::new_checked(n, n, &col, None, &row);
    let Ok(symb) = factorize_symbolic_cholesky(sym, Side::Lower, SymmetricOrdering::Amd, CholeskySymbolicParams::default()) else {
        return std::ptr::null_mut();
    };
    if timing() {
        eprintln!("[smooth] n {n}: pattern and order {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    Box::into_raw(Box::new(Sm { n, col, row, deg, symb, l: Vec::new() }))
}

/// The factor of I + c L (replacing the last one). 0, or 1 if it failed.
///
/// # Safety
/// h from sm_new.
#[no_mangle]
pub unsafe extern "C" fn sm_factor(h: *mut Sm, c: f64) -> i64 {
    let t0 = std::time::Instant::now();
    let s = &mut *h;
    let mut val = Vec::with_capacity(s.row.len());
    for j in 0..s.n {
        val.push(1.0 + c * s.deg[j]);
        val.extend(std::iter::repeat(-c).take(s.col[j + 1] - s.col[j] - 1));
    }
    let a = SparseColMatRef::new(SymbolicSparseColMatRef::new_checked(s.n, s.n, &s.col, None, &s.row), &val);
    let par = Par::Seq;
    s.l = vec![0.0f64; s.symb.len_val()];
    let mut mem = MemBuffer::new(s.symb.factorize_numeric_llt_scratch::<f64>(par, Default::default()));
    if s.symb.factorize_numeric_llt::<f64>(&mut s.l, a, Side::Lower, Default::default(), par, MemStack::new(&mut mem), Default::default()).is_err() {
        s.l.clear();
        return 1;
    }
    if timing() {
        eprintln!("[smooth] factor {:.1} ms ({} values)", t0.elapsed().as_secs_f64() * 1e3, s.l.len());
    }
    0
}

/// (I + c L) x = b in place, c from the last sm_factor; b: n x nrhs, column-major. 0, or 1 without a factor.
///
/// # Safety
/// h from sm_new; b holds n * nrhs values.
#[no_mangle]
pub unsafe extern "C" fn sm_solve(h: *const Sm, nrhs: i64, b: *mut f64) -> i64 {
    let s = &*h;
    if s.l.is_empty() {
        return 1;
    }
    let nrhs = nrhs as usize;
    let par = Par::Seq;
    let rhs = MatMut::from_column_major_slice_mut(slice::from_raw_parts_mut(b, s.n * nrhs), s.n, nrhs);
    let mut mem = MemBuffer::new(s.symb.solve_in_place_scratch::<f64>(nrhs, par));
    LltRef::<usize, f64>::new(&s.symb, &s.l).solve_in_place_with_conj(Conj::No, rhs, par, MemStack::new(&mut mem));
    0
}

/// # Safety
/// h from sm_new, freed once.
#[no_mangle]
pub unsafe extern "C" fn sm_free(h: *mut Sm) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
    crate::bigcache::drain();
}
