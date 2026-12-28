"""STL input/output, voxelisation, and turning a voxel cavity into a smooth watertight surface."""
from itertools import permutations
import struct

import numpy as np


# ---------------------------------------------------------------- STL
def read_stl(path):
    raw = open(path, 'rb').read()
    if len(raw) >= 84:
        n = struct.unpack('<I', raw[80:84])[0]
        if len(raw) == 84 + 50 * n:
            rec = np.frombuffer(raw, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), n, 84)
            return rec['v'].astype(float)
    v = [list(map(float, l.split()[1:4])) for l in raw.decode('ascii', 'ignore').splitlines() if l.split()[:1] == ['vertex']]
    if not v or len(v) % 3:
        raise ValueError(f"{path} is not a readable STL file")
    return np.array(v).reshape(-1, 3, 3)


def write_stl(path, tris):
    rec = np.zeros(len(tris), np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    rec['n'] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec['v'] = tris
    with open(path, 'wb') as f:
        f.write(b'ribengine'.ljust(80, b' ') + struct.pack('<I', len(tris)) + rec.tobytes())


def volume(tris):
    return float(np.einsum('ij,ij->', tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) / 6)


def open_edges(tris):
    """Number of directed edges without a matching opposite edge. 0 means watertight."""
    _, ids = np.unique(np.round(tris.reshape(-1, 3), 5), axis=0, return_inverse=True)
    t = ids.reshape(-1, 3)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64)
    m = int(ids.max()) + 1
    u, c = np.unique(np.concatenate([e[:, 0] * m + e[:, 1], -(e[:, 1] * m + e[:, 0]) - 1]), return_counts=True)
    fwd = dict(zip(u[u >= 0].tolist(), c[u >= 0].tolist()))
    back = dict(zip((-u[u < 0] - 1).tolist(), c[u < 0].tolist()))
    return sum(abs(fwd.get(k, 0) - back.get(k, 0)) for k in fwd.keys() | back.keys())


# ---------------------------------------------------------------- voxels
def voxelize(tris, h):
    """True where a voxel centre is inside the mesh. Returns (mask, origin)."""
    org = tris.reshape(-1, 3).min(0)
    size = tris.reshape(-1, 3).max(0) - org
    n = np.maximum(1, np.ceil(size / h - 1e-4)).astype(int)
    flips = np.zeros((n[0], n[1], n[2] + 1), np.int32)
    t = (tris - org) / h
    ox, oy = 0.5 + 1.234e-4, 0.5 + 0.777e-4             # nudge rays off mesh edges
    for a, b, c in t:
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-12:
            continue
        lo = np.maximum(np.ceil(np.minimum(np.minimum(a, b), c)[:2] - (ox, oy)), 0).astype(int)
        hi = np.minimum(np.floor(np.maximum(np.maximum(a, b), c)[:2] - (ox, oy)), n[:2] - 1).astype(int)
        if (hi < lo).any():
            continue
        X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing='ij')
        px, py = X + ox - a[0], Y + oy - a[1]
        u = (px * (c[1] - a[1]) - py * (c[0] - a[0])) / det
        v = (py * (b[0] - a[0]) - px * (b[1] - a[1])) / det
        ok = (u >= 0) & (v >= 0) & (u + v <= 1)
        z = a[2] + u[ok] * (b[2] - a[2]) + v[ok] * (c[2] - a[2])
        np.add.at(flips, (X[ok], Y[ok], np.clip(np.ceil(z - 0.5), 0, n[2]).astype(int)), 1)
    return np.cumsum(flips, axis=2)[:, :, :n[2]] % 2 == 1, org


# ---------------------------------------------------------------- cavity surface (marching tetrahedra)
def _tables():
    out = []
    for perm in permutations(range(3)):
        v = [np.zeros(3, int)]
        for a in perm:
            v.append(v[-1] + np.eye(3, dtype=int)[a])
        v = np.array(v)
        for mask in range(1, 15):
            ins = [i for i in range(4) if mask >> i & 1]
            oth = [i for i in range(4) if not mask >> i & 1]
            if len(ins) == 1:
                tr = [[(ins[0], o) for o in oth]]
            elif len(oth) == 1:
                tr = [[(oth[0], i) for i in ins]]
            else:
                a, b = ins
                c, d = oth
                q = [(a, c), (a, d), (b, d), (b, c)]
                tr = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
            toward = v[ins].mean(0) - v[oth].mean(0)       # surface normal must point into the cavity
            fixed = []
            for t in tr:
                p = np.array([(v[i] + v[j]) / 2 for i, j in t])
                fixed.append(t if np.cross(p[1] - p[0], p[2] - p[0]) @ toward > 0 else t[::-1])
            out.append((v, mask, fixed))
    return out


_TABLES = _tables()


def cavity_surface(solid, origin, h, blur=True):
    """Surface of the False region of `solid` (voxels; everything off-grid counts as solid),
    oriented so that it can be appended to the part's outer mesh."""
    s = solid.astype(float)                                 # a fraction w next to the skin = w voxels of extra thickness
    s = np.where(s < 0.5, 1 - 0.5 / (s + 0.5), 0.5 / (1.5 - s))
    f = np.pad(s, 2, constant_values=1.0)
    if blur:
        for ax in range(3):
            f = (np.roll(f, 1, ax) + 2 * f + np.roll(f, -1, ax)) / 4
    f = np.where(np.abs(f - 0.5) < 1e-3, 0.501, f)
    void = f < 0.5
    dims = f.shape
    A, B = [], []
    for v, mask, trs in _TABLES:
        sl = [tuple(slice(o, dims[a] - 1 + o) for a, o in enumerate(p)) for p in v]
        hit = np.ones(tuple(d - 1 for d in dims), bool)
        for i in range(4):
            hit &= void[sl[i]] == bool(mask >> i & 1)
        c = np.argwhere(hit)
        if len(c):
            for t in trs:
                A.append(np.stack([c + v[i] for i, _ in t], 1))
                B.append(np.stack([c + v[j] for _, j in t], 1))
    if not A:
        return np.zeros((0, 3, 3))
    A, B = np.concatenate(A), np.concatenate(B)
    ia, ib = (np.ravel_multi_index(np.moveaxis(q, -1, 0), dims) for q in (A, B))
    swap = (ia > ib)[..., None]                             # same edge -> bit-identical vertex
    A, B = np.where(swap, B, A), np.where(swap, A, B)
    fa, fb = f[tuple(np.moveaxis(A, -1, 0))], f[tuple(np.moveaxis(B, -1, 0))]
    p = A + ((0.5 - fa) / (fb - fa))[..., None] * (B - A)
    return origin + (p - 2 + 0.5) * h
