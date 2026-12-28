"""Measures the real stiffness of gyroid infill by simulating one unit cell in detail.
python tools/calibrate_infill.py <voxels per cell> <density> [density ...]      Prints E relative to solid."""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine  # noqa: F401
import numpy as np
from ribengine import fem
from ribengine.job import infill_ratio

n, nu = int(sys.argv[1]), 0.35
shape, lv = fem.pad_shape((n, n, n))
assert shape == (n, n, n), 'use a cell size divisible by 16'
KE = fem.element_stiffness(fem.d_matrix(nu), 1.0)
free = np.ones((3, n + 1, n + 1, n + 1))
for a in range(3):                                   # box walls: no motion through them
    s = [a, slice(None), slice(None), slice(None)]
    for end in (0, n):
        s[a + 1] = end
        free[tuple(s)] = 0
S = fem.Elasticity(shape, KE, free, lv)
X, Y, Z = np.meshgrid(*[(np.arange(n) + .5) * 2 * np.pi / n] * 3, indexing='ij')
g = np.abs(np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X))
idx = np.stack(np.meshgrid(*[np.arange(n + 1.)] * 3, indexing='ij'))
for rho in map(float, sys.argv[2:]):
    t = time.time()
    E = np.where(g <= np.quantile(g, rho), 1.0, 1e-5)
    S.set_E(E)

    def energy(strain):
        u0 = idx * np.array(strain, float)[:, None, None, None]
        e = E.reshape(-1)
        raw = lambda u: fem._apply_slabs(u, shape, lambda q, a, b: (KE @ q) * e[a * n * n:b * n * n])
        u = u0 + S.solve(-raw(u0), None, 1e-3)
        return float(np.vdot(u, raw(u))) / n ** 3
    C, K = energy((0, 0, 1)), energy((1, 1, 1)) / 9
    G = 0.75 * (C - K)
    Er = 9 * K * G / (3 * K + G)
    print(f'cell {n}^3, density {rho:.2f}, wall {rho * n / 3.09:.1f} voxels: E = {Er:.4f} of solid, '
          f'{Er / infill_ratio(rho, nu):.2f} of the ideal bound ({time.time() - t:.0f} s)', flush=True)
