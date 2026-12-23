"""Clinical limb measurements: centreline, tape-measure girths, lengths, volume."""
import numpy as np
import shapely
import trimesh
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union


HAND_MM, HAND_SHARE, HAND_MIN_MM = 65.0, 0.42, 80.0  # where the hand girth is taken: see measure()


def _basis(n):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    return u, np.cross(n, u)


# Per-bin statistics without a Python loop over the bins (200 sections x 72 bins of np.median / np.percentile calls
# took ~1 s of a scan): the same numbers, bit for bit, as numpy's (tests/test_measure_fast.py)
def _per_bin(r, b, nbins, stat):
    """stat of r in each bin b (0..nbins-1); NaN where a bin is empty."""
    out = np.full(nbins, np.nan)
    order = np.lexsort((r, b))
    bs, rs = b[order], r[order]
    starts = np.flatnonzero(np.r_[True, bs[1:] != bs[:-1]])
    counts = np.diff(np.r_[starts, len(bs)])
    out[bs[starts]] = stat(rs, starts, counts)
    return out


def _median(rs, starts, counts):
    """np.median of each sorted run rs[starts : starts + counts]."""
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    return np.where(counts % 2 == 1, rs[lo], (rs[lo] + rs[hi]) / 2.0)


def _q90(rs, starts, counts):
    """np.percentile(run, 90) (numpy's 'linear' method, its own interpolation steps) of each sorted run."""
    vi = (counts - 1) * 0.9
    prev = np.floor(vi)
    g = vi - prev
    i0 = starts + prev.astype(int)
    i1 = starts + np.minimum(prev.astype(int) + 1, counts - 1)
    a, bb = rs[i0], rs[i1]
    d = bb - a
    return np.where(g >= 0.5, bb - d * (1 - g), a + d * g)


def _nanmedian_rows(w):
    """np.nanmedian of each row of a small array (NaN where a row is all NaN)."""
    s = np.sort(w, axis=1)  # (NaN last)
    n = (~np.isnan(w)).sum(1)
    ar = np.arange(len(w))
    lo, hi = np.maximum((n - 1) // 2, 0), np.maximum(n // 2, 0)
    m = np.where(n % 2 == 1, s[ar, lo], (s[ar, lo] + s[ar, hi]) / 2.0)
    return np.where(n > 0, m, np.nan)


def _despike(pts, nbins=72, win=3, tol=3.0):
    """A tape slides over thin stray fragments (hair-like flaps of reconstruction noise): drop points that
    stick out more than `tol` mm beyond the outer radius of their angular neighbourhood."""
    if len(pts) < 30:
        return pts
    c = np.median(pts, 0)
    d = pts - c
    r = np.hypot(d[:, 0], d[:, 1])
    b = ((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
    rmax = _per_bin(r, b, nbins, _q90)
    with np.errstate(all='ignore'):
        win_ = np.take(rmax, np.arange(nbins)[:, None] + np.arange(-win, win + 1), mode='wrap')
        ref = _nanmedian_rows(win_)
    ref = np.where(np.isnan(ref), np.nanmax(rmax), ref)
    keep = r <= ref[b] + tol
    return pts[keep] if keep.sum() > 0.8 * len(pts) else pts


def _complete_polar(pts, nbins=72, order=4):
    """Angular coverage of a cross-section and a completed closed curve: unseen arcs are filled with a
    periodic Fourier fit r(theta) to the seen part (limb sections are smooth and near-convex)."""
    c = pts.mean(0)
    for _ in range(3):  # re-centre on the curve, not the point mass (robust to one-sided data)
        th = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        r = np.linalg.norm(pts - c, axis=1)
        b = ((th + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
        rb = _per_bin(r, b, nbins, _median)
        thb = (np.arange(nbins) + 0.5) / nbins * 2 * np.pi - np.pi
        ok = ~np.isnan(rb)
        A = np.column_stack([np.ones(nbins)] + [f(m * thb) for m in range(1, order + 1) for f in (np.cos, np.sin)])
        coef = np.linalg.lstsq(A[ok], rb[ok], rcond=None)[0]
        # first harmonic = centre offset
        dc = np.array([coef[1], coef[2]])
        c = c + dc
        if np.linalg.norm(dc) < 0.05:
            break
    cov = ok.mean()
    rfit = A @ coef
    fill = np.c_[c[0] + rfit[~ok] * np.cos(thb[~ok]), c[1] + rfit[~ok] * np.sin(thb[~ok])]
    return cov, fill


def section_at(mesh, origin, normal, near=None, max_dist=60.0, complete=True):
    """Cut the mesh with a plane. Returns the tape-measure girth (convex-hull perimeter) of the limb
    cross-section nearest `near`, its area, contour perimeter and 3D centroid; None if no limb there."""
    from .fast import plane_faces
    # (only the faces near the plane tested: the same segments, limbfast lf_plane_faces)
    segs = trimesh.intersections.mesh_plane(mesh, normal, origin, local_faces=plane_faces(mesh, origin, normal))
    if len(segs) < 4:
        return None
    u, v = _basis(normal)
    B = np.stack([u, v], 1)
    s2 = (segs - origin) @ B  # (n,2,2)
    c0 = ((origin if near is None else near) - origin) @ B
    mid = s2.mean(1)
    keep = np.linalg.norm(mid - c0, axis=1) < max_dist + 40
    if keep.sum() < 4:
        return None
    s2 = s2[keep]
    pts = _despike(s2.reshape(-1, 2))
    cov, fill = 1.0, np.zeros((0, 2))
    if complete:
        cov, fill = _complete_polar(pts)
        if cov < 0.97 and cov > 0.5:
            pts = np.vstack([pts, fill])
    hull = shapely.multipoints(pts).convex_hull  # (the same points as MultiPoint([tuple(x) ...]), 40x faster)
    if hull.geom_type != 'Polygon':
        return None
    groups = []
    try:
        path = trimesh.load_path(s2)
        from shapely.geometry import Point
        polys = [p for p in path.polygons_closed if p is not None and p.is_valid and p.area > 4.0]
        if polys:
            un = unary_union(polys)
            groups = [g for g in (un.geoms if hasattr(un, 'geoms') else [un]) if g.distance(Point(c0)) < max_dist]
    except Exception:
        groups = []
    if groups:
        un = unary_union(groups)
        area = un.area if un.area > 0.85 * hull.area else hull.area
        cen2 = np.asarray(un.centroid.coords[0])
        perim = sum(g.exterior.length for g in groups)
    else:
        area, cen2, perim = hull.area, np.asarray(hull.centroid.coords[0]), hull.length
    cen3 = origin + B @ cen2
    if cov < 0.97 and len(fill):
        area = hull.area  # open section: closed-loop area unavailable, use completed hull
    return {'girth': hull.length, 'perimeter': perim, 'area': area, 'centroid': cen3, 'n_loops': len(groups), 'seen': cov,
            'hull2d': np.asarray(hull.exterior.coords), 'basis': (origin, u, v)}


_MESH = [None, None]  # in a worker process: (key, the mesh) of the measuring under way


def _ping():
    return True


def _sections_task(key, path, planes):
    """In a worker (SectionPool): section_at for each (point, normal) of planes on the mesh saved at path (read once
    per measuring: key)."""
    if _MESH[0] != key:
        z = np.load(path)
        _MESH[0], _MESH[1] = key, trimesh.Trimesh(z['V'], z['F'], process=False)
    m = _MESH[1]
    return [section_at(m, p, n, near=p) for p, n in planes]


class SectionPool:
    """section_at for the sections of one pass at once, in worker processes: the sections of a pass do not depend on
    each other, and the path building inside (trimesh, pure Python) holds the interpreter lock, so threads gain nothing
    (22 Dec). The same function on the same vertices and faces: the same results, bit for bit. Workers come from a
    forkserver (the scan's own process has threads: forking it is unsafe), started in a thread of its own."""

    def __init__(self, workers=8):
        import os
        import tempfile
        import threading
        self.n = workers
        self.dir = tempfile.mkdtemp(prefix='limbscan-sec-', dir='/dev/shm' if os.path.isdir('/dev/shm') else None)
        self.ex = None
        self.ready = threading.Event()
        threading.Thread(target=self._start, name='section-pool', daemon=True).start()

    def _start(self):
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ctx = mp.get_context('forkserver')
            ctx.set_forkserver_preload(['limbscan.measure'])
            ex = ProcessPoolExecutor(self.n, mp_context=ctx)
            for f in [ex.submit(_ping) for _ in range(self.n)]:  # (every worker started and its imports done now)
                f.result()
            self.ex = ex
        except Exception:  # noqa: BLE001 (measured in the scan's own process instead)
            self.ex = None
        finally:
            self.ready.set()

    def sections(self, mesh, planes, key):
        """[section_at(mesh, p, n, near=p) for p, n in planes], or None when the pool is not there."""
        import os
        if not self.ready.wait(1.0) or self.ex is None or not len(planes):
            return None  # (not up yet: measured here, ~0.7 s, rather than waited for; a later pass may find it up)
        path = os.path.join(self.dir, f'{key}.npz')
        if not os.path.exists(path):
            np.savez(path + '.tmp.npz', V=np.ascontiguousarray(mesh.vertices, np.float64),
                     F=np.ascontiguousarray(mesh.faces, np.int64))
            os.replace(path + '.tmp.npz', path)
        planes = [(np.asarray(p, float), np.asarray(n, float)) for p, n in planes]
        size = max(1, -(-len(planes) // (2 * self.n)))  # (two chunks a worker: the sections differ in cost)
        try:
            futs = [self.ex.submit(_sections_task, key, path, planes[a:a + size]) for a in range(0, len(planes), size)]
            return [s for f in futs for s in f.result()]
        except Exception:  # noqa: BLE001
            return None

    def close(self):
        import shutil
        if self.ex is not None:
            self.ex.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(self.dir, ignore_errors=True)


def _sections(mesh, planes, pool=None, key=None):
    """section_at(mesh, p, n, near=p) for every (p, n) of planes: in pool's workers when given (and working)."""
    if pool is not None:
        got = pool.sections(mesh, planes, key)
        if got is not None:
            return got
    return [section_at(mesh, p, n, near=p) for p, n in planes]


def _march(mesh, p0, t0, step, max_steps=200, max_turn_deg=55, follow_bends=False):
    """Track the limb from p0 along direction t0: section, re-centre, update tangent, repeat."""
    pts, tans, girths = [], [], []
    t0 = t0 / np.linalg.norm(t0)
    p, t, prev = p0.copy(), t0.copy(), None
    skipped = 0
    for _ in range(max_steps):
        s = section_at(mesh, p, t, near=p)
        if s is None:
            break
        g = s['girth']
        if girths and g > 1.3 * girths[-1]:
            break  # abrupt jump between two 5 mm steps: elbow/shoulder debris or the body (the hand widens gradually)
        c = s['centroid']
        if prev is not None and np.dot(c - prev, t if follow_bends else t0) < 0.3 * step:
            off = (c - prev) - np.dot(c - prev, t) * t
            if skipped < 2 and np.linalg.norm(off) > 3 * step:
                # the centre jumped sideways: a stray loop of an open scan surface took over this section. Step on
                # along the limb and look again (real debris keeps failing and still ends the march)
                skipped += 1
                p = p + t * step
                continue
            break  # not advancing along the limb any more (looping in debris)
        skipped = 0
        if np.dot(t, t0) < np.cos(np.deg2rad(max_turn_deg)):
            break  # limb bends away (elbow): stop, the segment of interest ends here
        if prev is not None:
            d = c - prev
            if np.linalg.norm(d) > 1e-6:
                t = 0.75 * t + 0.25 * d / np.linalg.norm(d)
                t /= np.linalg.norm(t)
        pts.append(c); tans.append(t.copy()); girths.append(g)
        prev = c
        p = c + t * step
    return np.array(pts).reshape(-1, 3), np.array(tans).reshape(-1, 3)


def centreline(mesh, step=5.0):
    """Smooth centreline tracked in both directions from the middle of the limb."""
    v = mesh.vertices
    c = v.mean(0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    ax = vt[0]
    t = (v - c) @ ax
    # start at the median-girth single-loop section near the middle of the long axis
    best, open_best = None, None
    for f in np.linspace(-0.25, 0.25, 11):
        p = c + ax * (np.median(t) + f * (t.max() - t.min()))
        s = section_at(mesh, p, ax, near=p)
        if s is None:
            continue
        if s['n_loops'] == 1 and (best is None or abs(f) < abs(best[0])):
            best = (f, s['centroid'])
        if s['seen'] >= 0.85 and (open_best is None or abs(f) < abs(open_best[0])):
            open_best = (f, s['centroid'])
    best = best or open_best  # an open scan surface has no closed loops: a well-seen section will do
    p0 = best[1] if best else c
    a_pts, a_t = _march(mesh, p0, ax, step)
    b_pts, b_t = _march(mesh, p0 - ax * step, -ax, step)
    pts = np.vstack([b_pts[::-1], a_pts])
    tang = np.vstack([-b_t[::-1], a_t])
    if len(pts) < 5:
        return pts, tang
    # smooth + resample at uniform arc length
    k = 3
    Ps = np.array([pts[max(0, i - k):i + k + 1].mean(0) for i in range(len(pts))])
    Ps[0], Ps[-1] = pts[0], pts[-1]
    seg = np.linalg.norm(np.diff(Ps, axis=0), axis=1)
    sarc = np.r_[0, np.cumsum(seg)]
    ss = np.arange(0, sarc[-1], step)
    out = np.stack([np.interp(ss, sarc, Ps[:, j]) for j in range(3)], 1)
    tg = np.gradient(out, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    return out, tg


def axis_line(mesh, wrist, u, step=5.0, pool=None, key=None, end=None):
    """Centreline along a known arm axis (through the wrist, u pointing up the forearm), from the fingertips to the
    end of the mesh (or to the place `end`): each point re-centred sideways on its cross-section, kept at its place along
    the axis. No tracking, so fingers, a thumb or a cut end cannot send it astray. pool: a SectionPool for the sections.
    u is the hand's direction; above the wrist the forearm's own is used: a hand bent back by 50 degrees or more had the
    forearm cut aslant (23 Dec, one arm: 288 mm of girth 150 mm above the wrist, 273 square to the forearm)."""
    wrist = np.asarray(wrist, float); u = np.asarray(u, float) / np.linalg.norm(u)
    end = None if end is None else np.asarray(end, float)
    f = _forearm_line(mesh.triangles_center, mesh.area_faces, wrist, u, 15.0, end)
    f = u if f is None else f
    hand = np.arange(((mesh.vertices - wrist) @ u).min() + 3.0, 0.0, step)
    top = ((mesh.vertices - wrist) @ f).max() - 3.0
    if end is not None:
        top = min(top, (end - wrist) @ f + 0.1)
    arm = np.arange(hand[-1] + step if len(hand) else 0.0, top, step)
    ps = [(wrist + u * s, u) for s in hand] + [(wrist + f * s, f) for s in arm]
    pts, way = [], []
    for (p, d), sec in zip(ps, _sections(mesh, ps, pool, key)):
        if sec is None:
            continue
        c = sec['centroid']
        pts.append(p + (c - p) - d * ((c - p) @ d))
        way.append(d)
    pts, way = np.array(pts).reshape(-1, 3), np.array(way).reshape(-1, 3)
    if len(pts) < 5:
        return pts, way

    def smooth(x, k=3):
        """Light smoothing of the sideways re-centring. It draws both ends in; not the far one when it is known: the last
        measuring place can be close to it."""
        w = [k if end is None else min(k, len(x) - 1 - i) for i in range(len(x))]
        return np.array([x[max(0, i - j):i + j + 1].mean(0) for i, j in enumerate(w)])
    sm = smooth(pts)
    # the limb bends (wrist, a resting forearm): cut each section square to the local direction of the centre line,
    # not to the hand's axis (a slanted cut reads a bigger girth), and re-centre once more on those sections
    for _ in range(2):
        tg = _local_dir(sm, way)
        new = []
        for p, sec in zip(sm, _sections(mesh, list(zip(sm, tg)), pool, key)):
            new.append(p if sec is None else sec['centroid'])
        sm = smooth(np.array(new))
    return sm, _local_dir(sm, way)


BESIDE_MM = 85.0  # from the forearm's line: what lies further out is no forearm (the upper arm beside it, the elbow bent sharply)


def _forearm_line(C, A, wrist, ax, lo, hi=None, step=5.0):
    """The forearm's own direction from lo to hi mm above the wrist, through the middles of the skin's rings there; ax: a
    first guess (the hand's direction). hi: a number, a place on the limb, or None: 55 % of the way to the end of the mesh.
    None: too little forearm. C, A: the faces' centres and areas."""
    q = C - wrist
    for _ in range(5):
        s = q @ ax
        top = 0.55 * s.max() if hi is None else hi if np.isscalar(hi) else (hi - wrist) @ ax
        on = (s > lo) & (s < top) & ((q * q).sum(1) - s * s < BESIDE_MM ** 2)
        if on.sum() < 100:
            return None
        k = np.floor((s[on] - lo) / step).astype(int)
        a = np.bincount(k, A[on])
        i = np.flatnonzero(a > 0)
        if len(i) < 5:
            return None
        mid = np.stack([np.bincount(k, A[on] * C[on, j]) for j in range(3)], 1)[i] / a[i][:, None]
        ax = (i - i.mean()) @ (mid - mid.mean(0))
        ax /= np.linalg.norm(ax)
    return ax


def _local_dir(pts, way, half=8, max_deg=35.0):
    """The centre line's direction at each point over +-half steps (+-40 mm), at most max_deg from the limb's direction
    there (way; a thumb or a ragged cut end must not turn the sections sideways)."""
    out = np.empty_like(pts)
    cmax = np.cos(np.deg2rad(max_deg))
    for i in range(len(pts)):
        u = way[i]
        a, b = pts[max(0, i - half)], pts[min(len(pts) - 1, i + half)]
        d = b - a
        n = np.linalg.norm(d)
        d = u if n < 1e-6 else d / n
        if d @ u < 0:
            d = -d
        if d @ u < cmax:  # too far from the axis: tilt it back to max_deg
            perp = d - u * (d @ u)
            perp /= np.linalg.norm(perp) + 1e-12
            d = u * cmax + perp * np.sqrt(1 - cmax * cmax)
        out[i] = d
    return out


def measure(mesh, step=5.0, tip=None, axis=None, pool=None, end=None):
    """Girth profile along the limb from the distal tip. Distal end = the end nearest `tip` (the fingertips, mesh
    frame) when known, else the narrower/branching (hand) end. pool: a SectionPool (the sections in its workers).
    end: with an axis, the place on the limb where to stop (forearm_end)."""
    import uuid
    key = uuid.uuid4().hex
    pts, tang = axis_line(mesh, *axis, step=step, pool=pool, key=key, end=end) if axis is not None else \
        centreline(mesh, step=step)
    rows = _sections(mesh, list(zip(pts, tang)), pool, key)
    ok = [i for i, r in enumerate(rows) if r is not None]
    pts, tang, rows = pts[ok], tang[ok], [rows[i] for i in ok]
    loops = np.array([r['n_loops'] for r in rows])
    area = np.array([r['area'] for r in rows])
    # orient so index 0 is the distal end: hand sections are flat (aspect ~2-3), forearm sections round (~1.3)
    def flat(r):
        h = r['hull2d'] - r['hull2d'].mean(0)
        ev = np.linalg.eigvalsh(h.T @ h)
        return float(np.sqrt(ev[1] / max(ev[0], 1e-9)))
    asp = np.array([flat(r) for r in rows])
    q = max(len(rows) // 4, 1)
    if tip is not None:
        tip = np.asarray(tip, float)
        flip = np.linalg.norm(pts[-1] - tip) < np.linalg.norm(pts[0] - tip)
    else:  # a cut forearm end can look like a hand (rounded off, narrow): only a guess
        flip = np.median(asp[-q:]) > np.median(asp[:q])
    if flip:
        pts, tang, rows, loops, area = pts[::-1], -tang[::-1], rows[::-1], loops[::-1], area[::-1]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    girth_raw = np.array([r['girth'] for r in rows])
    # landmarks use a lightly smoothed profile (5-sample median) so single noisy sections can't move them
    from scipy.ndimage import median_filter
    girth = median_filter(girth_raw, size=5, mode='nearest')
    L = arc[-1]
    lm = {}
    # wrist: walk from the proximal (elbow) end toward the hand; girth falls to the wrist, then rises
    # sharply into the hand. The wrist is the valley before the first >15% rise (independent of the hand).
    n = len(girth)
    seen = np.array([r['seen'] for r in rows])
    # skip the proximal end: the last 40 mm (cut, flaps) and any poorly seen stretch there (the elbow end is
    # often only partly photographed; the closed mesh tapers and wobbles, which looks like a "rise")
    j0 = n - 1
    while j0 > 0 and (arc[-1] - arc[j0] < 40 or (seen[j0] < 0.6 and arc[-1] - arc[j0] < 0.35 * L)):
        j0 -= 1
    if axis is not None:
        # the wrist found in the photos is known: start just above it. From the far end, more arm in the scan (6 Nov, an
        # elbow, a shoulder) stopped at a narrow place up the arm: a wrist of 421 mm on a hand of 221
        k0 = int(np.argmin(np.linalg.norm(pts - np.asarray(axis[0], float), axis=1)))
        j0 = min(j0, int(np.searchsorted(arc, arc[k0] + 80.0)))
    m_i, i_stop = j0, None
    for k in range(j0 - 1, -1, -1):
        if girth[k] < girth[m_i]:
            m_i = k
        elif girth[k] > 1.12 * girth[m_i] and arc[m_i] - arc[k] > 10:
            i_stop = k
            break
    if i_stop is None and arc[m_i] > 10 and girth[0] > 1.04 * girth[m_i]:
        i_stop = 0  # scan ends shortly after the wrist (hand only partly captured)
    if i_stop is not None and arc[-1] - arc[m_i] > 40:
        gmin = girth[m_i]
        tol = 0.02 * gmin  # valley = girth within 2% of the minimum; take its centre (flat, so argmin is noisy)
        lo = hi = m_i
        while lo - 1 > i_stop and girth[lo - 1] < gmin + tol: lo -= 1
        while hi + 1 < n and girth[hi + 1] < gmin + tol: hi += 1
        # wrist position = vertex of a parabola fitted to the valley: it moves continuously with the data, unlike
        # snapping to the nearest 5 mm sample, so tiny mesh differences can't jump it (and with it every station and
        # the volume zone) by a whole sample
        sw = _valley_vertex(arc, girth, m_i, lo, hi, i_stop)
        g_at = lambda s_: float(np.interp(s_, arc, girth_raw))
        lm['wrist'] = {'s_mm': sw, 'girth_mm': g_at(sw), 'min_girth_mm': float(gmin)}
        for dd in (50, 100, 150):  # standard forearm stations above the wrist, interpolated at exactly +dd
            if sw + dd <= arc[-1] - 2:
                lm[f'wrist_plus_{dd}'] = {'s_mm': sw + dd, 'girth_mm': g_at(sw + dd), 'from_wrist_mm': dd}
        # hand girth (palm with the base of the thumb): at a fixed distance from the wrist, like the forearm stations.
        # It was the last section still in one piece: right where the thumb comes apart, the girth climbs 1.5 mm per
        # mm there, and two scans of one hand read 244 and 250 mm (18 Dec). 28 scans of the printed hand: spread (sd)
        # 4.7 -> 1.5 mm; 7 of one real arm: 2.8 -> 1.9 %.
        # A small (child's) hand: in proportion to its length; full adult hands so far reach 155+ mm past the wrist.
        if sw >= HAND_MIN_MM:  # (less: the hand is only partly in the scan)
            dh = min(HAND_MM, HAND_SHARE * sw)
            lm['hand_max'] = {'s_mm': sw - dh, 'girth_mm': g_at(sw - dh), 'from_wrist_mm': -dh}
    # clinical zone: wrist -> wrist + 150 mm (forearm segment volumetry, as in lymphoedema practice)
    z0 = lm['wrist']['s_mm'] if 'wrist' in lm else 0.0
    zend = z0 + 150 if 'wrist' in lm else L
    zone = (arc >= z0) & (arc <= zend)
    # integrate with exact (interpolated) ends, not the nearest samples
    za = np.r_[z0, arc[zone], min(zend, L)]
    vol = float(np.trapezoid(np.interp(za, arc, area), za)) / 1000.0  # cm^3 (ml)
    return {
        'length_mm': float(L),
        'volume_ml': vol,
        'landmarks': lm,
        'section_seen_pct': float(100 * seen[zone].mean()) if zone.any() else None,
        'zone_mm': [float(z0), float(min(zend, L))],
        'profile': [{'s_mm': round(float(a), 1), 'girth_mm': round(float(g), 2), 'area_mm2': round(float(ar), 1), 'loops': int(l), 'seen': round(float(sn), 2)}
                    for a, g, ar, l, sn in zip(arc, girth_raw, area, loops, seen)],
        '_centreline': pts, '_tangents': tang,
    }


def _valley_vertex(arc, girth, m_i, lo, hi, i_stop):
    """Sub-sample wrist position: least-squares parabola through the valley, from where the girth has risen by 5 % toward the
    hand to 40 mm above that place. The hand's side is steep, so that place holds still; the middle of the 2 % band (before 22
    Dec: the samples within 20 mm of it) jumps with a flat valley's noise, up to 5 mm between two nearly equal models, and
    took the hand's girth with it (1.5-2 mm a mm). Same place on average (404 runs of the printed hand: 167.1 mm from the
    fingertip, the hand's girth 2.1 -> 1.6 mm sd). The band's middle when the scan ends before the hand or the valley is none."""
    c = 0.5 * (arc[lo] + arc[hi])
    first = max(i_stop if i_stop is not None else 0, 0)
    rise = 1.05 * girth[m_i]
    k = m_i
    while k > first and girth[k] < rise:
        k -= 1
    if girth[k] < rise:
        return float(c)
    x0 = float(np.interp(rise, [girth[k + 1], girth[k]], [arc[k + 1], arc[k]]))
    s = np.linspace(x0, min(x0 + 40.0, arc[-1]), 41)
    a, b, _ = np.polyfit(s - x0, np.interp(s, arc, girth), 2)
    if a > 1e-6:
        v = x0 - b / (2 * a)
        if arc[lo] - 5 <= v <= arc[hi] + 5:
            return float(v)
    return float(c)


END_FACING, END_SHARE = 0.5, 0.05
END_FAR_MM, END_BARE = 8.0, 0.15
END_WIDE = 1.6


def forearm_end(mesh, wrist, u, step=5.0, points=None):
    """Where the forearm's own skin ends, whichever comes first going up the arm:
    - it runs along the arm (nowhere turned more than 30 degrees off it, on seven real arms and four printed ones) up to the
      crease of a bent elbow, where it turns off into the upper arm or closes over what no photo shows; there is also at once
      far more of it when much of the upper arm is bare;
    - points (the stereo's): from some place on a good part of it lies far from anything measured (one arm's crease was so
      shallow that the first test ran 40 mm past it, over a hollow that is not there).
    Returns the place and the direction (up the arm) of a straight cut just before that and how far it is above the wrist in mm,
    or None: no such place. Looked for in the last 45 % of the arm only, and a swelling is no end: 40 mm of sound forearm
    follow it. wrist, u: as in axis_line."""
    wrist, u = np.asarray(wrist, float), np.asarray(u, float) / np.linalg.norm(u)
    C, A, N = mesh.triangles_center, mesh.area_faces, mesh.face_normals
    far = None

    def own(ax):
        """The faces' areas without an upper arm that lies beside the forearm, not joined to it yet: no part of its rings."""
        s = (C - wrist) @ ax
        off = np.sqrt(np.maximum(((C - wrist) ** 2).sum(1) - s * s, 0))
        if A[(off > BESIDE_MM) & (s > 15)].sum() < 3000:
            return A
        lab = _pieces(mesh, np.floor(np.maximum(s, 0) / step).astype(int))
        nearest = np.full(lab.max() + 1, np.inf)
        np.minimum.at(nearest, lab, off)
        return A * (nearest[lab] < 1.2 * np.median(off[(s > 15) & (s < 0.55 * s.max()) & (off < BESIDE_MM)]))

    def crease(ax):
        """The first ring (its lower edge, mm above the wrist) that is not the forearm's own skin, and goes on so."""
        s = (C - wrist) @ ax
        k = np.floor(np.maximum(s, 0) / step).astype(int)
        w = own(ax)
        a = np.maximum(np.bincount(k, w), 1e-9)
        bad = np.bincount(k, w * (np.abs(N @ ax) > END_FACING)) / a / END_SHARE
        # (a level upper arm's own middle, 45 mm of it, runs along the forearm's line as well: more skin than a forearm has;
        # nor is a ring the forearm's that lies beside its line for the most part)
        bad[a > END_WIDE * a[int(np.ceil(15 / step)):max(4, int(0.55 * s.max() / step))].max()] = 2.0
        bad[(np.bincount(k, A - w) > a) & (np.arange(len(a)) * step > 0.55 * s.max())] = 2.0
        if far is not None:
            low = (s > 15) & (s < 0.55 * s.max())  # (photos can miss one side of the whole arm: only what comes on top)
            bad = np.maximum(bad, (np.bincount(k, w * far) / a - w[low & far].sum() / w[low].sum()) / END_BARE)
        sound = np.flatnonzero(np.convolve(bad < 0.4, np.ones(8), 'valid') > 7.5)
        first = max(int(np.ceil(0.55 * s.max() / step)), sound[-1] + 8 if len(sound) else 0)
        for i in range(first, len(bad)):
            if bad[i] > 1 and bad[i:i + 4].mean() > 1:  # (not one bump)
                return i * step
        return None
    ax = _forearm_line(C, A, wrist, u, 15.0)
    if ax is None:
        return None
    if points is not None and len(points) > 1000:
        from scipy.spatial import cKDTree
        on = (C - wrist) @ ax > 15
        far = np.zeros(len(C), bool)
        P = np.asarray(points)[::max(1, len(points) // 100000)]
        far[on] = np.isinf(cKDTree(P).query(C[on], distance_upper_bound=END_FAR_MM, workers=-1)[0])
    at = crease(ax)
    if at is None:
        return None
    near = _forearm_line(C, own(ax), wrist, ax, max(15.0, at - 85.0), at - step)  # (its direction just below the elbow)
    if near is not None and near @ ax > 0.9:
        again = crease(near)
        if again is not None:
            ax, at = near, again
    # 5 mm below it, or 15 where there is room: the skin right at the crease is uneven. (Room: the last measuring place, 150 mm
    # above the narrowest of the wrist, which lies up to 30 mm above `wrist`, stays on the model)
    at = max(at - 3 * step, min(at - step, 185.0))
    s = (C - wrist) @ ax
    w = own(ax) * (s > at - 60) * (s < at)
    mid = (C * w[:, None]).sum(0) / w.sum()
    mid = mid + ax * (at - (mid - wrist) @ ax)
    here = _outline_round(mesh, mid, ax)
    return mid if here is None else here[1], ax, at


def _pieces(mesh, kind):
    """A number for every face: the same for neighbours of the same kind."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    adj, n = mesh.face_adjacency, len(mesh.faces)
    adj = adj[kind[adj[:, 0]] == kind[adj[:, 1]]]
    return connected_components(coo_matrix((np.ones(len(adj)), adj.T), (n, n)), False)[1]


def far_side(mesh, place, way, step=5.0):
    """The faces beyond a ring round the limb at `place` (bool): the side `way` points to, however far the limb bends back
    there."""
    C = mesh.triangles_center
    s = (C - place) @ way
    ring = np.abs(s) < step
    lab = _pieces(mesh, ring)
    near = np.argsort(np.where(ring, np.linalg.norm(C - place, axis=1), np.inf))[:50]
    rest = ~np.isin(lab, np.unique(lab[near]))
    lab = _pieces(mesh, rest)
    return rest & (lab != lab[np.argmin(np.where(rest, s, np.inf))])


def _outline_round(mesh, p, n):
    """The limb's closed outline round p in the plane across n: its girth (tape) and its middle, or None."""
    from shapely.geometry import Point
    from .fast import plane_faces
    segs = trimesh.intersections.mesh_plane(mesh, n, p, local_faces=plane_faces(mesh, p, n))
    if len(segs) < 8:
        return None
    B = np.stack(_basis(n), 1)
    polys = [g for g in trimesh.load_path((segs - p) @ B).polygons_closed if g is not None and g.area > 100]
    here = Point(0, 0)
    g = min(polys, key=lambda g: g.distance(here), default=None)
    if g is None or g.distance(here) > 10:
        return None
    return g.convex_hull.length, p + B @ np.asarray(g.centroid.coords[0])


PAST_MIN = 25.0  # mm of whole limb past a bent joint that make a model with the joint in it worth while


def past_joint(mesh, end, points, step=5.0):
    """The straight cut for a model that is to hold the joint too (an elbow with part of the upper arm): across the limb
    beyond it, just before its measured skin ends (a sleeve, the edge of the photos). end: the cut below the joint
    (forearm_end), points: the stereo's. Returns the place, the direction (away from the hand), how many mm of whole limb lie
    past the joint and which part of the skin from one cut to the other was measured (%); None when that is too little."""
    from scipy.spatial import cKDTree
    place, a = np.asarray(end[0], float), np.asarray(end[1], float)
    C, A, N = mesh.triangles_center, mesh.area_faces, mesh.face_normals
    first = _outline_round(mesh, place, a)
    side = far_side(mesh, place, a, step)
    if first is None or not side.any():
        return None
    r = first[0] / (2 * np.pi)
    q = C - (place + a * r)  # (from the joint's middle)
    seen = side.copy()
    P = np.asarray(points)[::max(1, len(points) // 100000)]
    seen[side] = np.isfinite(cKDTree(P).query(C[side], distance_upper_bound=END_FAR_MM, workers=-1)[0])
    # the measured skin outside the forearm's own line; a limb held straight has none and simply runs on
    out = seen & (np.linalg.norm(q - (q @ a)[:, None] * a, axis=1) > 1.15 * r)
    if A[out].sum() < PAST_MIN * 2 * r:
        out = seen & (q @ a > r)
    if A[out].sum() < PAST_MIN * 2 * r:
        return None
    b0 = (q[out] * A[out, None]).sum(0)
    b0 /= np.linalg.norm(b0)
    b = b0
    for _ in range(6):  # the direction its skin runs along (the joint's rounding and a closed end left out)
        on = out & (np.abs(N @ b) < 0.6)
        t = np.linalg.eigh((N[on] * A[on, None]).T @ N[on])[1][:, 0]
        b = t * np.sign(t @ b0)
    if b @ b0 < 0.7:
        return None
    # its outlines, from the far end inwards (near the joint a forearm bent back beside it joins in), and how much of each
    # ring was measured
    x = q @ b
    skin = seen & (x > 0) & (np.abs(N @ b) < 0.7)
    if not skin.any():
        return None
    n = int(x[skin].max() / step)
    girth, mid = np.full(n + 1, np.inf), np.zeros((n + 1, 3))
    ring = side & (np.abs(x - n * step) < step)
    p = (C[ring] * A[ring, None]).sum(0) / A[ring].sum()
    for k in range(n, int(r / step), -1):
        p = p + b * (k * step - (p - place - a * r) @ b)
        s = _outline_round(mesh, p, b)
        if s is not None:
            girth[k], p = s
            mid[k] = p
    share = np.array([A[skin & (np.abs(x - k * step) < step)].sum() for k in range(n + 1)]) / (2 * step * girth)
    good = share > 0.6 * share.max()
    if not good.any():
        return None
    good &= girth < 1.3 * np.median(girth[good])
    # (it does not taper: that is a half-seen stump. Each ring counts as no wider than the next: the first one, beside the
    # joint, can be a tenth wider than the limb)
    good &= girth > 0.9 * np.maximum.accumulate(np.where(good, np.minimum(girth, np.r_[girth[1:], np.inf]), 0))
    # the first stretch of whole limb past the joint, up to one ring before it ends
    few = int(PAST_MIN / step)
    j = next((i for i in range(n + 2 - few) if good[i:i + few].all()), None)
    if j is None:
        return None
    while j <= n and good[j]:
        j += 1
    j -= 2
    on = side & (x < j * step)
    return (mid[j], b, j * step - r, 100 * A[on & seen].sum() / A[on].sum()) if j * step - r >= PAST_MIN else None


def extend_past_elbow(mesh, cl, step=5.0):
    """Continue the centreline beyond the measured segment, following the limb around the elbow bend, until the
    data ends. Returns the extra points (may be empty)."""
    if len(cl) < 6:
        return np.zeros((0, 3))
    t = cl[-1] - cl[-6]; t /= np.linalg.norm(t)
    pts, _ = _march(mesh, cl[-1] + t * step, t, step, max_turn_deg=170, follow_bends=True)
    return pts
