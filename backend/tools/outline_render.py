"""Render a scanned hand from around its axis (open3d raycasting): shaded views + depth, for the start-view outline."""
import json, sys, numpy as np, open3d as o3d, cv2

scan = sys.argv[1]; out = sys.argv[2]
mesh = o3d.io.read_triangle_mesh(f"{scan}/result/limb.ply")
arm = json.load(open(f"{scan}/arm.json"))
a, b = np.array(arm["a"]), np.array(arm["b"])
V = np.asarray(mesh.vertices)
# axis from the mesh itself (PCA), pointing from the elbow end toward the fingertips like a->b
c0 = V.mean(0); u = np.linalg.svd(V - c0)[2][0]
if np.dot(u, b - a) < 0: u = -u
proj = (V - c0) @ u
tip, base = proj.max(), proj.min()
print("length mm", (tip - base) * 1000)
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
# a frame round the axis
e1 = np.cross(u, [0, 1, 0]); e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 0.3 else np.cross(u, [1, 0, 0]) / np.linalg.norm(np.cross(u, [1, 0, 0]))
e2 = np.cross(u, e1)
W, H = 720, 1280
def render(az, el=12.0, dist=None, fov=38):
    dist = dist or (float(sys.argv[5]) if len(sys.argv) > 5 else 1.35) * (tip - base)
    look_at = c0 + u * (base + 0.62 * (tip - base))
    d = np.cos(np.radians(el)) * (np.cos(np.radians(az)) * e1 + np.sin(np.radians(az)) * e2) + np.sin(np.radians(el)) * u
    eye = look_at + dist * d
    f = (look_at - eye); f /= np.linalg.norm(f)
    r = np.cross(f, u); r /= np.linalg.norm(r); up = np.cross(r, f)
    fy = (H / 2) / np.tan(np.radians(fov / 2))
    xs, ys = np.meshgrid(np.arange(W) - W / 2 + 0.5, np.arange(H) - H / 2 + 0.5)
    dirs = f[None, None] * fy + r[None, None] * xs[..., None] - up[None, None] * ys[..., None]
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    rays = np.concatenate([np.broadcast_to(eye, dirs.shape), dirs], -1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy(); n = ans["primitive_normals"].numpy()
    hit = np.isfinite(t)
    shade = np.clip(-(n * dirs).sum(-1), 0, 1)
    img = np.where(hit, 60 + 190 * shade, 20).astype(np.uint8)
    depth = np.where(hit, t * (dirs @ f), 0)
    return img, depth, hit
if len(sys.argv) > 3:
    az = float(sys.argv[3]); el = float(sys.argv[4]) if len(sys.argv) > 4 else 12
    img, depth, hit = render(az, el)
    np.save(f"{out}/depth.npy", depth); cv2.imwrite(f"{out}/view.png", img)
else:
    tiles = []
    for az in range(0, 360, 30):
        img, _, _ = render(az)
        cv2.putText(img, str(az), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 2)
        tiles.append(cv2.resize(img, (180, 320)))
    sheet = np.vstack([np.hstack(tiles[k:k + 6]) for k in (0, 6)])
    cv2.imwrite(f"{out}/sheet.png", sheet)
