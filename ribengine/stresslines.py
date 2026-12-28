"""Fast rib layout: simulate once, then trace the paths the load takes through the part.

Lines follow the two principal stress directions of the interior, seeded where stress is highest, and become
vertical webs (so they print without overhangs). Meant for parts that are loaded mostly in the print plane;
use the result directly or as a starting point for the optimiser."""
import numpy as np


def _disc(r):
    n = int(np.ceil(r))
    a = np.arange(-n, n + 1)
    i, j = np.meshgrid(a, a, indexing='ij')
    k = i * i + j * j <= r * r
    return i[k], j[k]


def _stamp(m, pts, disc):
    ij = np.rint(np.asarray(pts)).astype(int)
    a = (ij[:, 0:1] + disc[0]).ravel()
    b = (ij[:, 1:2] + disc[1]).ravel()
    ok = (a >= 0) & (b >= 0) & (a < m.shape[0]) & (b < m.shape[1])
    m[a[ok], b[ok]] = True


def principal(T):
    """T: (3, nx, ny) = xx, yy, xy -> values (2, ...) and angle of the first direction."""
    m, d = (T[0] + T[1]) / 2, (T[0] - T[1]) / 2
    r = np.hypot(d, T[2])
    return np.array([m + r, m - r]), 0.5 * np.arctan2(T[2], d)


def _trace(T, region, blocked, seed, fam, floor):
    out = []
    for sgn in (1, -1):
        p, prev, part = np.array(seed, float), None, []
        for _ in range(4 * sum(region.shape)):
            i, j = int(round(p[0])), int(round(p[1]))
            if not (0 <= i < region.shape[0] and 0 <= j < region.shape[1]) or not region[i, j] or blocked[i, j]:
                break
            v, th = principal(T[:, i, j])
            if abs(v[fam]) < floor:
                break
            th += fam * np.pi / 2
            d = np.array([np.cos(th), np.sin(th)])
            d *= sgn if prev is None else (1 if d @ prev >= 0 else -1)
            part.append(p.copy())
            p, prev = p + 0.5 * d, d
        out.append(part)
    return out[1][::-1] + out[0][1:]


def layout(stress, inner, volume, width=2.0):
    """stress: list of (6, nx, ny, nz) interior stresses, one per load. volume: rib voxels wanted.
    Returns a (nx, ny) web mask and the traced lines."""
    height = inner.sum(2)
    region = height > 0.5 * height.max()
    fields = []
    for s in stress:
        t, z = s[[0, 1, 5]] * inner, np.arange(inner.shape[2])
        mid = (inner * z).sum(2) / np.maximum(height, 1)
        T, M = t.sum(3), (t * np.sign(z - mid[:, :, None])).sum(3)
        if np.abs(M).max() > np.abs(T).max():             # bent out of the flat plane: stresses cancel, use bending
            T = M
        w = region.astype(float)
        for _ in range(3):                                # light smoothing inside the region
            num, den = T * w, w.copy()
            for ax in (1, 2):
                num = num + np.roll(num, 1, ax) + np.roll(num, -1, ax)
                den = den + np.roll(den, 1, ax - 1) + np.roll(den, -1, ax - 1)
            T = np.where(region, num / np.maximum(den, 1), 0)
        fields.append(T / np.abs(principal(T)[0]).max())

    pen = _disc(width / 2 + 0.2)

    def build(gap):
        web, lines = np.zeros_like(region), []
        near, far = _disc(gap / 2), _disc(gap)
        for T in fields:
            mag = np.abs(principal(T)[0])
            stop, noseed = np.zeros((2,) + region.shape, bool), np.zeros((2,) + region.shape, bool)
            order = np.argsort(-(mag * region).ravel())
            for q in order[:region.sum() * 2]:
                fam, i, j = np.unravel_index(q, mag.shape)
                if mag[fam, i, j] < 0.12:
                    break
                if noseed[fam, i, j]:
                    continue
                noseed[fam, i, j] = True
                l = _trace(T, region, stop[fam], (i, j), fam, 0.06)
                if len(l) * 0.5 < max(8, 0.8 * gap):
                    continue
                _stamp(stop[fam], l, near); _stamp(noseed[fam], l, far); _stamp(web, l, pen)
                lines.append(np.array(l))
                if (web * height).sum() > 1.6 * volume:
                    return web, lines
        return web, lines
    lo, hi = 3.0, float(max(region.shape))
    best = None
    for _ in range(9):
        gap = np.sqrt(lo * hi)
        web, lines = build(gap)
        v = (web * height).sum()
        if best is None or abs(v - volume) < abs(best[2] - volume):
            best = (web, lines, v)
        if v > volume:
            lo = gap
        else:
            hi = gap
    return best[0], best[1]
