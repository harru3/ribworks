import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine
import numpy as np
from types import SimpleNamespace
from ribengine import fem, job as J, limit as L


def bar(bend):
    """Bar along x, 24 x 6 x 6 cubes of 1 mm, pulled (1 N) or bent (1 N mm) at its end. Free to get thinner."""
    n, w = 24, 6; shape, lv = fem.pad_shape((n, w, w)); part = np.zeros(shape, bool); part[:n, :w, :w] = True
    near = np.zeros_like(part)
    nodes = tuple(s + 1 for s in shape); free = np.zeros((3,) + nodes, bool); free[:, :n + 1, :w + 1, :w + 1] = True
    free[0, 0] = False; free[1, :, 0] = False
    if bend: free[2, 0, :, w // 2] = False
    else: free[2, :, :, 0] = False
    mat = dict(J.MATERIALS['PLA']); D = fem.d_matrix(mat['nu'], mat['z_stiffness'])
    z = np.arange(w + 1.); f = np.zeros((3,) + nodes)
    for a in range(w):                                   # even pull, or pull that grows with height, shared by the corners
        for b in range(w):
            for i, j in np.ndindex(2, 2):
                f[0, n, a + i, b + j] += ((b + .5 - w / 2) if bend else 1) / 4
    f /= (f[0, n].sum(0) * (z - w / 2)).sum() if bend else f.sum()
    return SimpleNamespace(part=part, near=near, h=1.0, mat=mat, DB=D @ fem.centroid_B(1.0), sl=fem._nslices(shape), loads=[f], user=[0],
                           solver=fem.Elasticity(shape, fem.element_stiffness(D, 1.0), free, lv)), mat['strength_xy'], w


def test_pulled_bar_carries_strength_times_area():
    q, s, w = bar(False)
    got, first, hist, _ = L.capacity(q, q.mat['E'] * q.part, 1.0 * q.part, 0)
    assert abs(got / (s * w * w) - 1) < .01 and abs(first / got - 1) < .02
    got = L.capacity(q, .3 * q.mat['E'] * q.part, .2 * q.part, 0)[0]       # weaker plastic: in proportion, whatever its stiffness
    assert abs(got / (.2 * s * w * w) - 1) < .01


def test_bent_bar_matches_the_textbook():
    q, s, w = bar(True)
    got, first, hist, _ = L.capacity(q, q.mat['E'] * q.part, 1.0 * q.part, 0)
    full = s * w ** 3 / 4                                # textbook: every fibre at its limit
    assert .93 < got / full < 1.01 and .97 < hist[-1][1] / full < 1.04


def test_least_plastic_for_a_pulled_bar_does_not_depend_on_the_start():
    q, s, w = bar(False); budget = .4 * q.part.sum()
    a, b = (L.ceiling(q, .01 * q.part, budget, 0, iters=80, guess=g * s * w * w)[0] for g in (.1, .9))
    assert abs(a / b - 1) < .02 and abs(a / (.4 * s * w * w) - 1) < .02


def test_strongest_plain_print_has_the_weight_asked_for():
    path = pathlib.Path(__file__).parents[1] / 'examples' / 'bracket.json'
    q, big = (J.prepare(path, h, log=lambda s: None) for h in (2.5, 5.0))
    light, heavy = (L.strongest_plain(q, big, g * q.solid_g, lambda s: None) for g in (.45, .75))
    assert abs(light['mass_g'] - .45 * q.solid_g) < .1 and 0 < light['safety'] < heavy['safety']


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('PASS', k)
