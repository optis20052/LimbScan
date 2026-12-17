"""Line art from a depth render: the silhouette plus the edges where one part of the hand is in front of another."""
import json, sys, numpy as np, cv2
from skimage.morphology import skeletonize

d = np.load(sys.argv[1]); out = sys.argv[2]; crop = float(sys.argv[3])  # crop: share of the height kept
H, W = d.shape
hit = d > 0
# silhouette
m = (hit * 255).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
# depth jumps inside (mm): mark the nearer side
e = np.zeros_like(hit)
for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
    a = d[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, -dx) - max(0, dx) + max(0, -dx)] if False else None
jump = float(sys.argv[4]) if len(sys.argv) > 4 else 7.0
dd = np.zeros_like(d)
for dy, dx in ((0, 2), (2, 0)):
    sh = np.roll(np.roll(d, -dy, 0), -dx, 1)
    both = hit & (sh > 0)
    diff = sh - d
    e |= both & (diff > jump)            # this pixel is nearer
    e |= np.roll(np.roll(both & (diff < -jump), dy, 0), dx, 1)  # the neighbour is nearer
e &= cv2.erode(m, np.ones((7, 7), np.uint8)) > 0  # not the silhouette itself
e = cv2.dilate(e.astype(np.uint8), np.ones((3, 3), np.uint8))
sk = skeletonize(e > 0)
# trace skeleton paths
ys, xs = np.nonzero(sk)
pts = set(zip(ys.tolist(), xs.tolist()))
def nbrs(p):
    y, x = p
    return [(y + a, x + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (y + a, x + b) in pts]
paths = []
while pts:
    # start from an end point if there is one
    start = next((p for p in pts if len(nbrs(p)) == 1), next(iter(pts)))
    path = [start]; pts.discard(start)
    while True:
        n = nbrs(path[-1])
        if not n: break
        path.append(n[0]); pts.discard(n[0])
    if len(path) > 25: paths.append(np.array([[x, y] for y, x in path], float))
def smooth(p, k=7):
    if len(p) < 2 * k: return p
    ker = np.ones(k) / k
    q = np.stack([np.convolve(p[:, i], ker, mode="valid") for i in (0, 1)], 1)
    return np.vstack([p[:1], q, p[-1:]])
def simp(p, closed=False):
    a = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 1.2, closed)[:, 0, :]
    return a
ymax = crop * H
# the silhouette: cut open at the bottom (the forearm runs off the picture)
c = smooth(np.vstack([c, c[:6]]), 9)
keep = c[:, 1] < ymax
segs = []
cur = []
for p, k in zip(c, keep):
    if k: cur.append(p)
    elif cur: segs.append(np.array(cur)); cur = []
if cur: segs.append(np.array(cur))
lines = [simp(s) for s in segs if len(s) > 10]
lines += [simp(smooth(p)) for p in paths if p[:, 1].max() < ymax]
# frame: the drawing's bounding box, normalised to 0..1 by its height
allp = np.vstack(lines)
x0, y0 = allp[:, 0].min(), allp[:, 1].min(); y1 = allp[:, 1].max(); x1 = allp[:, 0].max()
sc = y1 - y0
out_lines = [[[round(float((x - x0) / sc), 4), round(float((y - y0) / sc), 4)] for x, y in l] for l in lines]
json.dump({"aspect": round(float((x1 - x0) / sc), 4), "lines": out_lines}, open(f"{out}/lines.json", "w"))
# preview
pv = np.zeros((H, W, 3), np.uint8); pv[hit] = (60, 60, 60)
for l in lines:
    cv2.polylines(pv, [l.astype(np.int32).reshape(-1, 1, 2)], False, (255, 255, 255), 3, cv2.LINE_AA)
cv2.imwrite(f"{out}/lines.png", cv2.resize(pv, (W // 2, H // 2)))
print(len(lines), "lines", sum(len(l) for l in lines), "points")
