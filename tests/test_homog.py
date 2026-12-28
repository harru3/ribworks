import os, sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine  # noqa: F401
import numpy as np
from ribengine import fem, homog


def _beam(n=(16, 8, 8), h=2.0, levels=2):
    free, load = np.ones((3,) + tuple(a + 1 for a in n)), np.zeros((3,) + tuple(a + 1 for a in n))
    free[:, 0] = 0
    load[1, -1] = 1
    return n, h, free, load, levels


def test_direction_aware_solver_matches_the_normal_one():
    n, h, free, load, lv = _beam()
    D = fem.d_matrix(0.35, 0.8)
    a = homog.Directional(n, h, free, lv)
    a.set_C(np.broadcast_to(2000 * D, (int(np.prod(n)), 6, 6)))
    b = fem.Elasticity(n, fem.element_stiffness(D, h), free, lv)
    b.set_E(np.full(n, 2000.0))
    u, v = a.solve(load, None, 1e-4), b.solve(load, None, 1e-5)
    assert abs((load * u).sum() / (load * v).sum() - 1) < 0.04       # b's cubes also bend inside, so it is a touch softer
    assert abs(np.einsum('eij,eij->', a.work(u), a.C) / (load * u).sum() - 1) < 1e-2
    a.careful = 0
    assert np.allclose(a.solve_many([load], None, 1e-4)[0], u, atol=1e-2 * np.abs(u).max())
    a.set_E(a.C)                                                     # the retry path


def test_pattern_is_plain_when_full_and_empty():
    p = homog.Pattern(dict(nu=0.35, z_stiffness=0.8), 0.01)
    P1, P2 = p.parts(np.zeros(1))
    o, z = np.ones(1), np.zeros(1)
    assert np.allclose(p.C(o, z, z, P1, P2)[0], p.D) and np.allclose(p.C(z, o, o, P1, P2)[0], p.D)
    assert np.allclose(p.C(z, z, z, P1, P2)[0], 0.01 * p.D)


def test_pattern_slopes_match_finite_differences():
    rng = np.random.default_rng(1)
    p = homog.Pattern(dict(nu=0.35, z_stiffness=0.8), 0.01)
    P1, P2 = p.parts(rng.uniform(0, 3, 5))
    e = rng.standard_normal((5, 6))
    W = e[:, :, None] * e[:, None, :]
    x = [rng.uniform(0.2, 0.8, 5) for _ in range(3)]
    f = lambda y: np.einsum('eij,eij->e', W, p.C(*y, P1, P2))
    for i, g in enumerate(p.slopes(*x, P1, P2, W)):
        up, dn = [a.copy() for a in x], [a.copy() for a in x]
        up[i] += 1e-5
        dn[i] -= 1e-5
        assert np.allclose(g, (f(up) - f(dn)) / 2e-5, rtol=1e-5)


def test_walls_point_the_right_way_and_never_get_too_thin():
    n = (12, 12, 6)
    d = dict(w=np.zeros(n), m1=np.full(n, 0.2), m2=np.zeros(n), angle=np.full(n[:2], np.pi / 6), h=2.0, origin=np.zeros(3))
    part = np.ones((48, 48, 12), bool)
    f = homog.Walls(d, part, np.zeros(3), 0.5, 8.0, 1.0).field()[:, :, 5] > 0.5
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    x, y = np.nonzero(f)
    across = (-(x + .5) * s + (y + .5) * c) * 0.5                    # a wall is a band of constant distance across
    assert 0.12 < f.mean() < 0.3
    bands = np.sort(across)
    assert (np.diff(bands) > 3).sum() >= 1 and np.diff(bands).max() < 8.5


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v()
            print('ok', k)
