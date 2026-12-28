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


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('PASS', k)
