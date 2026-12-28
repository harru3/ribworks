"""Simulates a finished rib design against REAL gyroid infill (modelled wall by wall) in the same part,
at the same mass and twice the resolution.   python tools/compare_gyroid.py job.json design.npz [cell_mm]"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine  # noqa: F401
import numpy as np
from ribengine.job import prepare

t0 = time.time()
d = np.load(sys.argv[2])
cell = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
h = float(d['h']) / 2
q = prepare(sys.argv[1], voxel=h, log=lambda *_: None)
up = d['solid'].repeat(2, 0).repeat(2, 1).repeat(2, 2)
ribs = np.zeros(q.shape, bool)
n = [min(a, b) for a, b in zip(up.shape, q.shape)]
ribs[:n[0], :n[1], :n[2]] = up[:n[0], :n[1], :n[2]]
ribs = (ribs & q.part) | q.skin
target = (ribs & q.inner).sum()
X, Y, Z = np.meshgrid(*[(np.arange(m) + .5) * h * 2 * np.pi / cell for m in q.shape], indexing='ij')
g = np.abs(np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X))
gyr = q.skin | (q.inner & (g <= np.partition(g[q.inner], target)[target]))
print(f'{q.shape} voxels of {h} mm, interior filled: ribs {(ribs & q.inner).sum() / q.inner.sum():.3f}, gyroid {(gyr & q.inner).sum() / q.inner.sum():.3f}', flush=True)
sel = [i for i, nm in enumerate(q.names) if nm != 'skin push']
E = lambda s: q.mat['E'] * np.where(q.inner, np.where(s, 1.0, 1e-5), q.skin.astype(float))
a = q.flex(E(ribs), sel, 1e-3)[1]
b = q.flex(E(gyr), sel, 1e-3)[1]
c = q.flex(q.infill(target / q.inner.sum()), sel, 1e-3)[1]
for i, x, y, z in zip(sel, a, b, c):
    print(f'{q.names[i]:<26} ribs are {y / x:.2f}x as stiff as gyroid, {z / x:.2f}x as stiff as ideal infill')
print(f'{time.time() - t0:.0f} s')
