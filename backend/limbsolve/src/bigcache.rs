//! The library's big blocks kept for the next request of the same size and alignment. glibc hands every block over
//! 32 MB (the ceiling of its mmap threshold) back to the kernel when it is freed and maps a fresh one for the next
//! request, so each of the size solve's per-step arrays (every sighting's Jacobian rows ~64 MB, its W blocks ~84 MB,
//! W Hi again per try) was paged in afresh, step after step and try after try: the kernel zeroing and faulting in
//! ~250 MB a step. Kept, the same blocks come back with their pages already there (22 Dec: printed-hand still solve
//! 2.83 -> ~2.6 s with the same blocks kept by glibc itself, MALLOC_MMAP_MAX_=0). Only where the memory comes from
//! changes: every value is computed as before. Blocks asked for zeroed still come fresh from the system (zero pages).
//! ls_free hands the kept ones back (drain). LIMBSOLVE_KEEP=0: off.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

const BIG: usize = 16 << 20; // (bytes) blocks this big or bigger are kept
const KEEP: usize = 12; // at most this many

pub struct Cache;

static KEPT: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new()); // (size, align, address)
static ON: AtomicU8 = AtomicU8::new(0); // 0 not read yet, 1 on, 2 off

fn on() -> bool {
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            // (getenv: no allocation inside the allocator)
            let v = unsafe { libc::getenv(c"LIMBSOLVE_KEEP".as_ptr()) };
            let off = !v.is_null() && unsafe { *v } == b'0' as libc::c_char;
            ON.store(if off { 2 } else { 1 }, Ordering::Relaxed);
            !off
        }
    }
}

unsafe impl GlobalAlloc for Cache {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() >= BIG && on() {
            if let Ok(mut k) = KEPT.lock() {
                if let Some(i) = k.iter().position(|&(s, a, _)| s == l.size() && a == l.align()) {
                    return k.swap_remove(i).2 as *mut u8;
                }
            }
        }
        System.alloc(l)
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        System.alloc_zeroed(l)
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if l.size() >= BIG && on() {
            if let Ok(mut k) = KEPT.lock() {
                if k.len() < KEEP {
                    k.push((l.size(), l.align(), p as usize));
                    return;
                }
            }
        }
        System.dealloc(p, l)
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        if l.size() < BIG && new < BIG {
            return System.realloc(p, l, new);
        }
        // (a big block grown or shrunk: a new one, the contents copied, the old one kept or freed)
        let nl = Layout::from_size_align_unchecked(new, l.align());
        let q = self.alloc(nl);
        if !q.is_null() {
            std::ptr::copy_nonoverlapping(p, q, l.size().min(new));
            self.dealloc(p, l);
        }
        q
    }
}

/// Every kept block back to the system.
pub fn drain() {
    let kept: Vec<(usize, usize, usize)> = match KEPT.lock() {
        Ok(mut k) => std::mem::take(&mut *k),
        Err(_) => return,
    };
    for (s, a, p) in kept {
        unsafe { System.dealloc(p as *mut u8, Layout::from_size_align_unchecked(s, a)) };
    }
}
