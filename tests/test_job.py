import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine
import numpy as np
from ribengine import job as J


def test_remote_load_has_the_right_force_and_moment():
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in (30, 20, 7)], indexing='ij')).astype(float)
    m, d = J.select_nodes({'cylinders': {'axis': 'z', 'centers': [[5, 5], [5, 14], [15, 10]], 'radius': 2}}, idx, np.ones(idx.shape[1:], bool), 1.)
    F, at, T = np.array([3., -7., 2.]), np.array([-120., 9., 3.]), np.array([.1, 0, -.4])
    f = J.load_field({'acts_at': at}, F, T, m, d, idx)
    M = np.cross(idx.reshape(3, -1).T, f.reshape(3, -1).T).sum(0)
    assert np.allclose(f.sum((1, 2, 3)), F) and np.allclose(M, np.cross(at, F) + T * 1000)
    f = J.load_field({}, 0 * F, T, m, d, idx)
    assert np.allclose(f.sum((1, 2, 3)), 0) and np.allclose(np.cross(idx.reshape(3, -1).T, f.reshape(3, -1).T).sum(0), T * 1000)


def test_baseline_print_has_the_right_mass():
    part = np.zeros((30, 24, 14), bool); part[2:28, 2:22, 1:13] = True; part[12:16, 10:14] = False
    p = np.pad(part, 1); inner = part.copy()
    for o in np.ndindex(3, 3, 3):
        inner &= p[tuple(slice(i, i + n) for i, n in zip(o, part.shape))]
    last, outer = 0, part & ~inner
    for vf in (.35, .4, .6, .9):
        e, solid, walls = J.normal_print(part, outer, .6, vf, 0.8)
        fill = min(.1, vf); g = J.gyroid_ratio(fill)
        w = (e[part] - g) / (1 - g)
        assert (e[outer] > .59).all()
        assert abs((w + (1 - w) * fill).mean() - vf) < 1e-9 and walls >= last and (e[~part] == 0).all()
        last = walls


def test_thin_wall_layers_are_judged_too():
    from types import SimpleNamespace
    from ribengine import fem
    part = np.zeros((14, 14, 8), bool); part[1:13, 1:13, 1:7] = True
    mat = dict(J.MATERIALS['PLA']); D = fem.d_matrix(mat['nu'], 1.0); h = 1.25
    C = J.Breaking(SimpleNamespace(part=part, skin=part, near=np.zeros_like(part), D=D, h=h, mat=mat, sl=fem._nslices(part.shape)))
    x = np.stack(np.meshgrid(*[np.arange(n + 1.) * h for n in part.shape], indexing='ij'))
    e, nu, mid = 1e-3, mat['nu'], (6, 6, 6)              # mid: a voxel in the middle of the top face, outward = +z
    share = lambda w: np.where(np.arange(8) == 6, w, 1.0) * part
    pull = np.stack([e * x[0], -nu * e * x[1], -nu * e * x[2]])          # stretched along the layer: plain E times strain
    for w in (.1, .4, .7, 1.):
        got = C(pull, share(w)).reshape(part.shape)[mid]
        assert abs(got - mat['E'] * e / mat['strength_xy']) < 1e-6
    push = np.stack([0 * x[0], 0 * x[0], -e * x[2]])     # pressed through the layer: it only feels what the soft voxel passes on
    thin, full = (C(push, share(w)).reshape(part.shape)[mid] for w in (.2, 1.))
    assert abs(thin - .2 * full) < .02 * full
    C.D = fem.d_matrix(0.0, 1.0)                        # no sideways squeeze, so the answer is simple
    z0 = 4 * h; bend = np.stack([e * x[0] * (x[2] - z0), 0 * x[0], -e * x[0] ** 2 / 2])      # strain grows with height
    inner, outer = (C(bend, share(w)).reshape(part.shape)[mid] for w in (1., .2))
    assert abs(outer / inner - (6.9 * h - z0) / (6.5 * h - z0)) < .02   # a thin layer sits further out than a full voxel


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('PASS', k)
