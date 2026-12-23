//! Exact SIFT matching (limbscan/matching.py `_mutual_matches` on A @ B.T): nearest neighbour by descriptor angle,
//! ratio test, maximum distance, mutual. The same matches, in the same order, as the numpy + numba code, which writes
//! every pair's full table of products (64 MB for 4000 x 4000) and then reads it twice, once across its rows.
//!
//! Here the products are integers (uint8 descriptors: below 2^24, as exact as float32 there), 4 x 16 at a time with
//! AVX-VNNI's byte multiply-add (or AVX2's 16-bit one), and each one goes straight into the running best two of its row
//! and of its column.
//! Ties are broken as there: the first of equal values stays best, the second equal one becomes the second best.

use rayon::prelude::*;
use std::slice;

const D: usize = 128;
const KP: usize = D / 2; // pairs of 16-bit values per descriptor

/// Running best two of one row or column: values, index of the best.
#[derive(Clone, Copy)]
struct Top {
    b1: i32,
    b2: i32,
    at: i32,
}

impl Top {
    const NEW: Top = Top { b1: -1, b2: -1, at: -1 };

    #[inline(always)]
    fn put(&mut self, d: i32, j: i32) {
        if d > self.b1 {
            self.b2 = self.b1;
            self.b1 = d;
            self.at = j;
        } else if d > self.b2 {
            self.b2 = d;
        }
    }

    /// The best index if it passes the tests of matching.py, else -1.
    #[inline]
    fn pick(&self, max_ratio: f64, max_dist: f64) -> i32 {
        if self.at < 0 {
            return -1;
        }
        let norm = 1.0 / (512.0 * 512.0);
        let d1 = (self.b1 as f64 * norm).min(1.0).acos();
        let d2 = if self.b2 >= 0 { (self.b2 as f64 * norm).min(1.0).acos() } else { std::f64::consts::PI };
        if d1 > max_dist || d1 >= max_ratio * d2 {
            -1
        } else {
            self.at
        }
    }
}

/// B's rows in blocks of 16, interleaved by pairs of values: block b, pair k holds rows 16 b .. 16 b + 16, values
/// 2 k and 2 k + 1 (16-bit), so one 256-bit load gives eight rows' pair. Missing rows are zeros.
fn pack_b(b: &[u8], n: usize) -> Vec<i16> {
    let nb = n.div_ceil(16);
    let mut out = vec![0i16; nb * KP * 32];
    for r in 0..n {
        let (blk, lane) = (r / 16, r % 16);
        for k in 0..KP {
            let o = ((blk * KP + k) * 16 + lane) * 2;
            out[o] = b[r * D + 2 * k] as i16;
            out[o + 1] = b[r * D + 2 * k + 1] as i16;
        }
    }
    out
}

/// A's rows as pairs of 16-bit values packed in 32 bits (for the broadcast), 4 rows per block, missing rows zeros.
fn pack_a(a: &[u8], n: usize) -> Vec<u32> {
    let nb = n.div_ceil(4);
    let mut out = vec![0u32; nb * 4 * KP];
    for r in 0..n {
        for k in 0..KP {
            let lo = a[r * D + 2 * k] as u32;
            let hi = a[r * D + 2 * k + 1] as u32;
            out[r * KP + k] = lo | (hi << 16);
        }
    }
    out
}

/// dots[r][c] = A row (4 rb + r) . B row (16 blk + c)
#[inline(always)]
fn kernel_scalar(ap: &[u32], bp: &[i16], rb: usize, blk: usize, dots: &mut [[i32; 16]; 4]) {
    for r in 0..4 {
        for c in 0..16 {
            let mut s = 0i32;
            for k in 0..KP {
                let a = ap[(4 * rb + r) * KP + k];
                let (a0, a1) = ((a & 0xffff) as i32, (a >> 16) as i32);
                let o = ((blk * KP + k) * 16 + c) * 2;
                s += a0 * bp[o] as i32 + a1 * bp[o + 1] as i32;
            }
            dots[r][c] = s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_avx2(ap: &[u32], bp: &[i16], rb: usize, blk: usize, dots: &mut [[i32; 16]; 4]) {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_si256(); 2]; 4];
    let a0 = ap.as_ptr().add(4 * rb * KP);
    let b0 = bp.as_ptr().add(blk * KP * 32);
    for k in 0..KP {
        let bl = _mm256_loadu_si256(b0.add(k * 32) as *const __m256i);
        let bh = _mm256_loadu_si256(b0.add(k * 32 + 16) as *const __m256i);
        for r in 0..4 {
            let a = _mm256_set1_epi32(*a0.add(r * KP + k) as i32);
            acc[r][0] = _mm256_add_epi32(acc[r][0], _mm256_madd_epi16(a, bl));
            acc[r][1] = _mm256_add_epi32(acc[r][1], _mm256_madd_epi16(a, bh));
        }
    }
    for r in 0..4 {
        _mm256_storeu_si256(dots[r].as_mut_ptr() as *mut __m256i, acc[r][0]);
        _mm256_storeu_si256(dots[r].as_mut_ptr().add(8) as *mut __m256i, acc[r][1]);
    }
}

const KQ: usize = D / 4; // quads of 8-bit values per descriptor (VNNI)

/// For VNNI: B's values less 128 (signed bytes), blocks of 16 rows interleaved by quads: block b, quad q holds rows
/// 16 b .. 16 b + 16, values 4 q .. 4 q + 4.
fn pack_b8(b: &[u8], n: usize) -> Vec<i8> {
    let nb = n.div_ceil(16);
    let mut out = vec![0i8; nb * KQ * 64];
    for r in 0..n {
        let (blk, lane) = (r / 16, r % 16);
        for q in 0..KQ {
            for e in 0..4 {
                out[((blk * KQ + q) * 16 + lane) * 4 + e] = (b[r * D + 4 * q + e] as i16 - 128) as i8;
            }
        }
    }
    out
}

/// For VNNI: A's rows as quads of bytes packed in 32 bits, 4 rows per block; and each row's sum (for the 128 taken off B).
fn pack_a8(a: &[u8], n: usize) -> (Vec<u32>, Vec<i32>) {
    let nb = n.div_ceil(4);
    let mut out = vec![0u32; nb * 4 * KQ];
    let mut sums = vec![0i32; nb * 4];
    for r in 0..n {
        let row = &a[r * D..r * D + D];
        for q in 0..KQ {
            out[r * KQ + q] = u32::from_le_bytes([row[4 * q], row[4 * q + 1], row[4 * q + 2], row[4 * q + 3]]);
        }
        sums[r] = row.iter().map(|&v| v as i32).sum();
    }
    (out, sums)
}

/// As kernel_avx2, with VNNI's byte multiply-add: A . (B - 128) + 128 sum(A), exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn kernel_vnni(ap: &[u32], sums: &[i32], bp: &[i8], rb: usize, blk: usize, dots: &mut [[i32; 16]; 4]) {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_si256(); 2]; 4];
    let a0 = ap.as_ptr().add(4 * rb * KQ);
    let b0 = bp.as_ptr().add(blk * KQ * 64);
    for q in 0..KQ {
        let bl = _mm256_loadu_si256(b0.add(q * 64) as *const __m256i);
        let bh = _mm256_loadu_si256(b0.add(q * 64 + 32) as *const __m256i);
        for r in 0..4 {
            let a = _mm256_set1_epi32(*a0.add(r * KQ + q) as i32);
            acc[r][0] = _mm256_dpbusd_avx_epi32(acc[r][0], a, bl);
            acc[r][1] = _mm256_dpbusd_avx_epi32(acc[r][1], a, bh);
        }
    }
    for r in 0..4 {
        let s = _mm256_set1_epi32(128 * sums[4 * rb + r]);
        _mm256_storeu_si256(dots[r].as_mut_ptr() as *mut __m256i, _mm256_add_epi32(acc[r][0], s));
        _mm256_storeu_si256(dots[r].as_mut_ptr().add(8) as *mut __m256i, _mm256_add_epi32(acc[r][1], s));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kern {
    Scalar,
    Avx2,
    Vnni,
}

fn mutual(a: &[u8], na: usize, b: &[u8], nb: usize, max_ratio: f64, max_dist: f64, kern: Kern) -> Vec<[u32; 2]> {
    if na == 0 || nb == 0 {
        return Vec::new();
    }
    let vnni = kern == Kern::Vnni;
    let (ap, bp) = if vnni { (Vec::new(), Vec::new()) } else { (pack_a(a, na), pack_b(b, nb)) };
    let (ap8, sums, bp8) = if vnni {
        let (x, y) = pack_a8(a, na);
        (x, y, pack_b8(b, nb))
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let mut rows = vec![Top::NEW; na];
    let mut cols = vec![Top::NEW; nb];
    let mut dots = [[0i32; 16]; 4];
    for rb in 0..na.div_ceil(4) {
        let nr = (na - 4 * rb).min(4);
        for blk in 0..nb.div_ceil(16) {
            let ncol = (nb - 16 * blk).min(16);
            match kern {
                #[cfg(target_arch = "x86_64")]
                Kern::Vnni => unsafe { kernel_vnni(&ap8, &sums, &bp8, rb, blk, &mut dots) },
                #[cfg(target_arch = "x86_64")]
                Kern::Avx2 => unsafe { kernel_avx2(&ap, &bp, rb, blk, &mut dots) },
                _ => kernel_scalar(&ap, &bp, rb, blk, &mut dots),
            }
            // rows: their columns in ascending order (only when some value can enter the best two)
            for r in 0..nr {
                let t = &mut rows[4 * rb + r];
                let dr = &dots[r];
                let mut most = i32::MIN;
                for c in 0..ncol {
                    most = most.max(dr[c]);
                }
                if most > t.b2 {
                    for c in 0..ncol {
                        t.put(dr[c], (16 * blk + c) as i32);
                    }
                }
            }
            // columns: their rows in ascending order
            for c in 0..ncol {
                let t = &mut cols[16 * blk + c];
                let mut most = i32::MIN;
                for r in 0..nr {
                    most = most.max(dots[r][c]);
                }
                if most > t.b2 {
                    for r in 0..nr {
                        t.put(dots[r][c], (4 * rb + r) as i32);
                    }
                }
            }
        }
    }
    let best21: Vec<i32> = cols.iter().map(|t| t.pick(max_ratio, max_dist)).collect();
    let mut out = Vec::new();
    for (i, t) in rows.iter().enumerate() {
        let j = t.pick(max_ratio, max_dist);
        if j >= 0 && best21[j as usize] == i as i32 {
            out.push([i as u32, j as u32]);
        }
    }
    out
}

pub struct Matches {
    pairs: Vec<Vec<[u32; 2]>>,
}

/// Match every pair (pairs: 2 n_pairs image indices) of the images whose uint8 descriptors (128 each) are stacked in
/// desc, image k's rows from offs[k] to offs[k + 1]. Returns a handle for lm_counts / lm_take / lm_free.
///
/// # Safety
/// desc holds offs[n_img] rows; pairs 2 n_pairs indices below n_img.
#[no_mangle]
pub unsafe extern "C" fn lm_match(desc: *const u8, offs: *const i64, n_img: i64, pairs: *const i64, n_pairs: i64,
                                  max_ratio: f64, max_dist: f64) -> *mut Matches {
    let offs = slice::from_raw_parts(offs, n_img as usize + 1);
    let total = offs[n_img as usize] as usize;
    let desc = if total > 0 { slice::from_raw_parts(desc, total * D) } else { &[] };
    let pairs = slice::from_raw_parts(pairs, 2 * n_pairs as usize);
    // LIMBSOLVE_MATCH_KERNEL=scalar|avx2 picks a slower one (for tests)
    let want = std::env::var("LIMBSOLVE_MATCH_KERNEL").unwrap_or_default();
    #[cfg(target_arch = "x86_64")]
    let kern = if want != "scalar" && want != "avx2" && std::is_x86_feature_detected!("avxvnni") && std::is_x86_feature_detected!("avx2") {
        Kern::Vnni
    } else if want != "scalar" && std::is_x86_feature_detected!("avx2") {
        Kern::Avx2
    } else {
        Kern::Scalar
    };
    #[cfg(not(target_arch = "x86_64"))]
    let kern = { let _ = want; Kern::Scalar };
    let out: Vec<Vec<[u32; 2]>> = (0..n_pairs as usize)
        .into_par_iter()
        .with_max_len(1)
        .map(|q| {
            let (i, j) = (pairs[2 * q] as usize, pairs[2 * q + 1] as usize);
            let (a0, a1, b0, b1) = (offs[i] as usize, offs[i + 1] as usize, offs[j] as usize, offs[j + 1] as usize);
            mutual(&desc[a0 * D..a1 * D], a1 - a0, &desc[b0 * D..b1 * D], b1 - b0, max_ratio, max_dist, kern)
        })
        .collect();
    Box::into_raw(Box::new(Matches { pairs: out }))
}

/// counts (n_pairs) of the matches of each pair; returns their sum.
///
/// # Safety
/// h from lm_match; counts has room for its pairs.
#[no_mangle]
pub unsafe extern "C" fn lm_counts(h: *const Matches, counts: *mut i64) -> i64 {
    let h = &*h;
    let mut s = 0;
    for (q, m) in h.pairs.iter().enumerate() {
        *counts.add(q) = m.len() as i64;
        s += m.len() as i64;
    }
    s
}

/// All matches, pair after pair, as (index in the first image, index in the second): 2 x the sum of lm_counts.
///
/// # Safety
/// h from lm_match; out has room.
#[no_mangle]
pub unsafe extern "C" fn lm_take(h: *const Matches, out: *mut u32) {
    let h = &*h;
    let mut o = 0;
    for m in &h.pairs {
        for p in m {
            *out.add(o) = p[0];
            *out.add(o + 1) = p[1];
            o += 2;
        }
    }
}

/// # Safety
/// h from lm_match, freed once.
#[no_mangle]
pub unsafe extern "C" fn lm_free(h: *mut Matches) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
    crate::bigcache::drain();
}
