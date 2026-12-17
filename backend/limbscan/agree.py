"""One agreed size from several scans of the same arm.

A single scan's size comes from the phone's tracking and is right to about 1.2 % (one standard deviation: nine scans of
one arm, 10 Nov, wrist 194-203 mm), with the odd scan 3 % off when the arm drifted during the walk. Nothing recorded in
one scan tells such a scan from a good one. Several scans of the same arm do: the arm has one size, so the scans must
agree, and the one that does not is left out. The median of three of those nine scans is within 0.8 % of the median of
all nine whichever three are taken (1.6 mm at the wrist).

One scan is the normal result. A second scan of the same arm is the check for when the size matters or looks off: two
that agree give the agreed size, two that do not ask for a third, which shows the one that is off.

The scans of one arm share a `group` (meta.json; the app's "Scan the same arm again"). Each done scan of the group gets
`result/agreed.json`: how its size compares with the group's, the girths at the agreed size, and `limb_agreed.stl`, its
model at the agreed size (the one to print from).
"""
import json
from pathlib import Path

import numpy as np

STATIONS = ('wrist', 'wrist_plus_50', 'wrist_plus_100', 'wrist_plus_150', 'hand_max')  # shown at the agreed size
# what the size is compared on: the wrist's girth and the mean girth from 10 mm before it to 60 mm past it. Over the
# nine scans of one arm these repeat to 1.0-1.2 %; the stations further up the forearm and the hand's largest girth
# only to 1.4-2.4 % (muscle, thumb, and the few mm the wrist's place moves along the arm), so they are not used.
SIZE = ('wrist', 'band')
OFF = 0.02  # a scan this far from the group's size does not agree with it
WANT = 2  # scans of one arm that must agree for an agreed size (one scan alone is the normal result: nothing to agree)


def _girths(scan):
    """{station: girth mm} of a done scan, or None."""
    f = Path(scan) / 'result' / 'measurements.json'
    st = Path(scan) / 'status.json'
    try:
        if json.loads(st.read_text()).get('stage') != 'done':
            return None
        m = json.loads(f.read_text())
        lm = m['landmarks']
    except (OSError, ValueError, KeyError):
        return None
    g = {k: float(lm[k]['girth_mm']) for k in STATIONS if k in lm and lm[k].get('girth_mm')}
    if 'wrist' not in g:
        return None
    sw = float(lm['wrist']['s_mm'])
    band = [float(p['girth_mm']) for p in m.get('profile', []) if sw - 10 <= p['s_mm'] <= sw + 60]
    if len(band) >= 5:
        g['band'] = float(np.mean(band))
    return g


def sizes(girths):
    """Each scan's size against the group's: {id: factor}, 1.03 = this scan's model is 3 % bigger than the group has
    it. girths: {id: {station: mm}}. Per station the scan's girth over the median of the scans that agree; the scan's
    factor is the median over SIZE. Scans that do not agree are left out of the medians, then everything is worked out again."""
    ids = list(girths)
    use = set(ids)
    f = {i: 1.0 for i in ids}
    for _ in range(4):
        med = {}
        for k in SIZE:
            v = [girths[i][k] for i in use if k in girths[i]]
            if v:
                med[k] = float(np.median(v))
        f = {i: float(np.median([girths[i][k] / med[k] for k in girths[i] if k in med])) for i in ids}
        ok = {i for i in ids if abs(f[i] - 1) <= OFF}
        if len(ok) < 2 or ok == use:
            break
        use = ok
    return f


def state(factors):
    """('agreed' | 'more' | 'disagree', the ids that agree). agreed: WANT or more scans within OFF of the group's size.
    more: one scan on its own. disagree: scans that contradict each other and too few to say which is right."""
    ok = [i for i, f in factors.items() if abs(f - 1) <= OFF]
    if len(ok) >= WANT:
        return 'agreed', ok
    if len(ok) == len(factors):
        return 'more', ok
    return 'disagree', ok


def group_of(scan):
    try:
        m = json.loads((Path(scan) / 'meta.json').read_text())
    except (OSError, ValueError):
        return None
    return m.get('group') or m.get('id')


def update(scans_dir, group, log=print):
    """Work out the group's agreed size again and write result/agreed.json (and the model at that size) for each of its
    done scans. Called when a scan of the group finishes or is deleted."""
    scans_dir = Path(scans_dir)
    members = {}
    names = {}
    for d in sorted(scans_dir.iterdir()):
        if not d.is_dir() or group_of(d) != group:
            continue
        g = _girths(d)
        if g:
            members[d.name] = g
            names[d.name] = json.loads((d / 'meta.json').read_text()).get('name', d.name)
    if not members:
        return None
    f = sizes(members)
    st, ok = state(f)
    best = min(ok or f, key=lambda i: abs(f[i] - 1))  # the model that needs the least resizing: the one to print
    rows = [{'id': i, 'name': names[i], 'factor': round(f[i], 4), 'wrist_mm': round(members[i]['wrist'], 1),
             'agrees': i in ok} for i in members]
    for i, g in members.items():
        out = {'group': group, 'state': st, 'scans': len(members), 'agreeing': len(ok), 'want': WANT,
               'factor': round(f[i], 4), 'agrees': i in ok, 'best': i == best,
               'girths': {k: {'scan_mm': round(v, 1), 'agreed_mm': round(v / f[i], 1)} for k, v in g.items() if k != 'band'},
               'members': rows}
        res = scans_dir / i / 'result'
        (res / 'agreed.json').write_text(json.dumps(out, indent=1))
        try:
            _resized(res, 1.0 / f[i])
        except Exception as e:  # noqa: BLE001
            log(f'[agree] {i}: model at the agreed size not written ({e})')
    log(f'[agree] group {group}: {len(members)} scans, {st}, sizes ' + ' '.join(f'{100 * (v - 1):+.1f}%' for v in f.values()))
    return st


def _resized(res, k):
    """limb_agreed.stl: the scan's model scaled by k about its own centre (so it stays where the viewer shows it)."""
    import trimesh
    src = res / 'limb.stl'
    if not src.exists():
        return
    m = trimesh.load(src, process=False)
    c = m.bounds.mean(0)
    m.apply_translation(-c)
    m.apply_scale(k)
    m.apply_translation(c)
    m.export(res / 'limb_agreed.stl')


if __name__ == '__main__':
    import sys
    # agree.py scans_dir id id id ...: what the group of these scans would agree on (nothing written)
    root = Path(sys.argv[1])
    G = {i: _girths(root / i) for i in sys.argv[2:]}
    G = {i: g for i, g in G.items() if g}
    F = sizes(G)
    print(state(F)[0])
    for i in G:
        print(i, f'{100 * (F[i] - 1):+.2f} %', 'wrist', round(G[i]['wrist'], 1), '->', round(G[i]['wrist'] / F[i], 1))
