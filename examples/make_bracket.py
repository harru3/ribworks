"""Writes bracket.stl: 96 x 48 x 16 mm wall bracket, two 8 mm bolt holes and one 8 mm load hole. Prints flat."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from ribengine.geometry import open_edges, volume, write_stl

OUT = [(0, 0), (24, 0), (88, 24), (96, 24), (96, 48), (0, 48)]
HOLES, R, H = [(10, 38), (10, 10), (85, 36)], 4.0, 16.0


def ears(p):
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    p, out = list(p), []
    while len(p) > 3:
        for i in range(len(p)):
            a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
            if cr(a, b, c) > 1e-9 and not any(q not in (a, b, c) and min(cr(a, b, q), cr(b, c, q), cr(c, a, q)) >= -1e-9 for q in p):
                out.append((a, b, c)); p.pop(i)
                break
        else:
            raise RuntimeError('triangulation failed')
    return out + [tuple(p)]


def circles(centers, r):
    return [[(cx + r * np.cos(t), cy + r * np.sin(t)) for t in -np.arange(48) * 2 * np.pi / 48] for cx, cy in centers]


def plate(outline, rings):
    """Triangles of a flat face with round holes in it."""
    poly = list(outline)
    for r in sorted(rings, key=lambda r: -max(q[0] for q in r)):       # stitch each hole to its nearest visible vertex
        best = min(((np.hypot(a[0] - b[0], a[1] - b[1]), i, j) for i, a in enumerate(poly) for j, b in enumerate(r)))
        _, i, j = best
        poly = poly[:i + 1] + r[j:] + r[:j + 1] + poly[i:]
    return ears(poly)


if __name__ == '__main__':
    rings = circles(HOLES, R)
    cap = plate(OUT, rings)
    T = [[(*a, H), (*b, H), (*c, H)] for a, b, c in cap] + [[(*c, 0), (*b, 0), (*a, 0)] for a, b, c in cap]
    for ring in [OUT] + rings:
        for a, b in zip(ring, ring[1:] + ring[:1]):
            T += [[(*a, 0), (*b, 0), (*b, H)], [(*a, 0), (*b, H), (*a, H)]]
    T = np.array(T, float)
    print('volume', volume(T), 'open edges', open_edges(T))
    assert open_edges(T) == 0
    write_stl(pathlib.Path(__file__).with_name('bracket.stl'), T)
