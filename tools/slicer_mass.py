"""Mass of a normal print of an STL.   python tools/slicer_mass.py part.stl [perimeters] [infill %] [density g/cm3]"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine  # noqa: F401
import numpy as np
from ribengine import geometry as geo

LINE, LAYER, TOP, BOTTOM = 0.45, 0.2, 5, 4      # common 0.4 mm nozzle defaults
a = sys.argv
per, inf, rho = float(a[2]) if len(a) > 2 else 2, float(a[3]) if len(a) > 3 else 15, float(a[4]) if len(a) > 4 else 1.24
t = geo.read_stl(a[1])
v, _ = geo.voxelize(t, LAYER)
p = np.pad(v, 5 + int(per * LINE / LAYER))
core, r = p.copy(), per * LINE / LAYER
for i in range(-int(r), int(r) + 1):
    for j in range(-int(r), int(r) + 1):
        if i * i + j * j <= r * r:
            core &= np.roll(p, (i, j), (0, 1))
walls = 1 - core.sum() / p.sum()
for k in range(1, TOP + 1):
    core &= np.roll(p, -k, 2)
for k in range(1, BOTTOM + 1):
    core &= np.roll(p, k, 2)
c, m = core.sum() / p.sum(), geo.volume(t) * rho * 1e-3
print(f'solid {m:.1f} g | {per:g} perimeters {walls * m:.1f} g | {TOP} top + {BOTTOM} bottom layers {(1 - c - walls) * m:.1f} g | '
      f'{inf:g}% infill {c * m * inf / 100:.1f} g | total {(1 - c + c * inf / 100) * m:.1f} g')
