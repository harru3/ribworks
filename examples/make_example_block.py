"""Writes example_block.stl, the part behind "example block" on the start screen: a 60 x 80 x 50 mm block with four 8 mm bolt
holes in one side and one 8 mm load hole in the top, each 15 mm deep. Its load has to cross a wide hollow middle."""
import pathlib

import numpy as np
from make_bracket import circles, plate
from ribengine.geometry import open_edges, volume, write_stl

X, Y, Z = 60.0, 80.0, 50.0
R, DEEP = 4.0, 15.0
BOLTS, LOAD = [(12, 10), (12, 40), (68, 10), (68, 40)], [(48, 40)]


def side(a, b, centers, put):
    """An a x b face with blind holes. put(u, v, depth) gives the point in space; u, v and the outward direction are right-handed."""
    rings, t = circles(centers, R), []
    t += [[put(*q, 0) for q in tri] for tri in plate([(0, 0), (a, 0), (a, b), (0, b)], rings)]
    for c, ring in zip(centers, rings):
        for p, q in zip(ring, ring[1:] + ring[:1]):
            t += [[put(*q, 0), put(*p, 0), put(*p, DEEP)], [put(*q, 0), put(*p, DEEP), put(*q, DEEP)], [put(*q, DEEP), put(*p, DEEP), put(*c, DEEP)]]
    return t


T = side(X, Y, LOAD, lambda u, v, d: (u, v, Z - d)) + side(Y, X, [], lambda u, v, d: (v, u, d))
T += side(Z, Y, [(z, y) for y, z in BOLTS], lambda u, v, d: (d, v, u)) + side(Y, Z, [], lambda u, v, d: (X - d, u, v))
T += side(X, Z, [], lambda u, v, d: (u, d, v)) + side(Z, X, [], lambda u, v, d: (v, Y - d, u))
T = np.array(T, float)
hole = 24 * np.sin(2 * np.pi / 48) * R ** 2 * DEEP
assert open_edges(T) == 0 and abs(volume(T) - (X * Y * Z - 5 * hole)) < 1e-6 * volume(T)
print('volume', volume(T), 'triangles', len(T))
write_stl(pathlib.Path(__file__).with_name('example_block.stl'), T)
