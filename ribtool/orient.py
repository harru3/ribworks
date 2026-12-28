"""Which way up should the part be printed? Printed layers split apart more easily than they tear, so the solid part is
simulated once with the user's loads, and every direction the layers could stack in is scored on that same result."""
import json
import math
import pathlib
import tempfile

import numpy as np

from ribengine import fem, geometry as geo
from ribengine.job import MATERIALS, prepare
from ribtool import check

VOXELS = 40_000


def failure(sig, mat, up):
    """Same rule as optimize.failure_terms, for layers stacked along any direction."""
    x, y, z, yz, xz, xy = sig
    up = np.asarray(up, float) / np.linalg.norm(up)
    t = np.array([x * up[0] + xy * up[1] + xz * up[2], xy * up[0] + y * up[1] + yz * up[2], xz * up[0] + yz * up[1] + z * up[2]])
    pull = up @ t
    shear2 = np.maximum((t * t).sum(0) - pull * pull, 0)
    vm2 = x * x + y * y + z * z - x * y - y * z - x * z + 3 * (yz * yz + xz * xz + xy * xy)
    return np.sqrt(np.maximum(vm2, 0) / mat['strength_xy'] ** 2 + np.maximum(pull, 0) ** 2 / mat['strength_z'] ** 2 + shear2 / mat['shear_z'] ** 2)


def score(d):
    """d: a normal request from the page plus 'ups', a list of directions. Returns a safety factor for each."""
    with tempfile.TemporaryDirectory() as f:
        f = pathlib.Path(f)
        check.write_job(f, d)
        vol = geo.volume(geo.read_stl(f / 'part.stl'))
        h = max(0.8, math.ceil((vol / VOXELS) ** (1 / 3) * 20) / 20)
        dens = MATERIALS[json.loads((f / 'job.json').read_text('utf-8'))['material']]['density'] / 1000
        q = prepare(f / 'job.json', h, log=lambda s: None, skin_mm=0.2, mass_g=0.9 * vol * dens)
    q.solver.set_E(q.mat['E'] * q.part.astype(float))
    us = q.solver.solve_many([q.loads[i] for i in q.user], None, 1e-3, 400)
    look = (q.part & ~q.near).reshape(-1)                # right at a hold or load the numbers are not real
    if not look.any():
        look = q.part.reshape(-1)
    sigs = [((q.DB @ fem.gather(u, q.sl).T) * q.mat['E'])[:, look] for u in us]
    return [round(1 / max(max(float(np.percentile(failure(s, q.mat, up), 99.9)) for s in sigs), 1e-9), 3) for up in d['ups']]
