"""8 inch wall arm: two blind mount holes into the wall face, one load hole through the tip.   python examples/make_wall_arm.py
Lies on its side as it would print: X out from the wall, Y up when mounted, Z across the thickness."""
import pathlib, sys
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from ribengine import geometry as geo

L, H, T, TIP = 203.2, 100.0, 50.8, 25.0                  # length, height at the wall, thickness, tip radius (mm)
MOUNT = dict(d=8.0, depth=40.0, y=(-30.0, 30.0))
LOAD_D = 12.0
N = 48

def ring(cx, cy, r, n=N): a = np.arange(n) * 2 * np.pi / n; return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]
cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

def fill(outer, holes):
    """Triangles (counter-clockwise, 2D) of a polygon with holes: join each hole with a cut, then clip ears."""
    P = [tuple(p) for p in outer]
    for h in sorted(holes, key=lambda h: -h[:, 0].max()):
        h = [tuple(p) for p in h[::-1]]; k = max(range(len(h)), key=lambda i: h[i][0]); m = h[k]
        def clear(q):
            for poly in [P] + [[tuple(p) for p in x] for x in holes]:
                for a, b in zip(poly, poly[1:] + poly[:1]):
                    if m in (a, b) or q in (a, b): continue
                    if cross(m, q, a) * cross(m, q, b) < 0 and cross(a, b, m) * cross(a, b, q) < 0: return False
            return True
        j = min((i for i, q in enumerate(P) if q[0] > m[0] and clear(q)), key=lambda i: (P[i][0] - m[0]) ** 2 + (P[i][1] - m[1]) ** 2)
        P = P[:j + 1] + h[k:] + h[:k + 1] + P[j:]
    out = []
    while len(P) > 3:
        best = None
        for i in range(len(P)):
            a, b, c = P[i - 1], P[i], P[(i + 1) % len(P)]; ar = cross(a, b, c)
            if ar <= 1e-9: continue
            if any(cross(a, b, p) >= -1e-12 and cross(b, c, p) >= -1e-12 and cross(c, a, p) >= -1e-12 for p in P if p not in (a, b, c)): continue
            q = ar / max((a[0]-b[0])**2+(a[1]-b[1])**2, (c[0]-b[0])**2+(c[1]-b[1])**2, (a[0]-c[0])**2+(a[1]-c[1])**2)
            if best is None or q > best[0]: best = (q, i)
        i = best[1]; out.append((P[i - 1], P[i], P[(i + 1) % len(P)])); P.pop(i)
    return np.array(out + [tuple(P)])

def build():
    cx = L - TIP; far = np.hypot(cx, H / 2); a = np.arctan2(H / 2, cx) - np.arcsin(TIP / far)    # taper line touching the round tip
    ang = np.linspace(-np.pi / 2 + a, np.pi / 2 - a, 33)
    side = np.r_[[[0, -H / 2]], np.c_[cx + TIP * np.cos(ang), TIP * np.sin(ang)], [[0, H / 2]]]
    hole = ring(cx, 0, LOAD_D / 2); tris = []
    f = fill(side, [hole])
    at = lambda q, z: np.concatenate([q, np.full(q.shape[:-1] + (1,), z)], -1)
    tris += [at(f, T), at(f, 0.0)[:, ::-1]]
    def wall(loop, lift, flip=False):                    # side surface between a loop and its shifted copy
        p, q = loop, np.roll(loop, -1, 0); t = np.r_[np.stack([p, q, q + lift], 1), np.stack([p, q + lift, p + lift], 1)]
        return t[:, ::-1] if flip else t
    s = at(side, 0.0); w = wall(s, np.array([0, 0, T])); n = len(side)
    tris += [np.delete(w, [n - 1, 2 * n - 1], 0)]         # leave out the wall face, it gets the mount holes
    tris += [wall(at(hole, 0.0), np.array([0, 0, T]), True)]
    face = np.array([[-H / 2, 0], [H / 2, 0], [H / 2, T], [-H / 2, T]]); holes = [ring(y, T / 2, MOUNT['d'] / 2) for y in MOUNT['y']]
    up = lambda q, x: np.stack([np.full(q.shape[:-1], x), q[..., 0], q[..., 1]], -1)       # (y, z) at a given x; normal is +x
    tris += [up(fill(face, holes), 0.0)[:, ::-1]]
    for h in holes: tris += [wall(up(h, 0.0), np.array([MOUNT['depth'], 0, 0]), True), up(fill(h, []), MOUNT['depth'])[:, ::-1]]
    return np.concatenate(tris)

if __name__ == '__main__':
    t = build(); t[..., 1] += H / 2
    print('open edges', geo.open_edges(t), 'size', np.ptp(t.reshape(-1, 3), 0), 'solid PLA g', round(geo.volume(t) * 1.24e-3, 1), 'triangles', len(t))
    assert geo.open_edges(t) == 0
    geo.write_stl(ROOT / 'examples/wall_arm.stl', t)
