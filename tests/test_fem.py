import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine
import numpy as np
from ribengine import fem


def cantilever(n, h, nu=0.0, E=1000.0, tol=1e-8):
    shp, lv = fem.pad_shape(n)
    K = fem.element_stiffness(fem.d_matrix(nu), h)
    free = np.ones((3,) + tuple(s + 1 for s in shp)); free[:, 0] = 0
    Ef = np.zeros(shp); Ef[:n[0], :n[1], :n[2]] = E
    f = np.zeros_like(free); f[2, n[0], :n[1] + 1, :n[2] + 1] = 1
    f[2, n[0], [0, n[1]]] /= 2; f[2, n[0], :, [0, n[2]]] /= 2
    f *= 1 / f.sum()
    s = fem.Elasticity(shp, K, free, lv); s.set_E(Ef)
    u = s.solve(f, tol=tol)
    return s, f, u, Ef


def test_rigid_body_modes():
    K = fem.element_stiffness(fem.d_matrix(0.35, 0.8), 0.7)
    X = fem.CORNERS * 0.7
    for a in range(3):
        t = np.zeros((8, 3)); t[:, a] = 1
        w = np.cross(np.eye(3)[a], X)
        assert abs(K @ t.ravel()).max() < 1e-12 and abs(K @ w.ravel()).max() < 1e-12
    assert np.linalg.eigvalsh(K)[6] > 1e-4


def test_beam_matches_theory_even_one_voxel_thick():
    for n in ((40, 4, 4), (40, 4, 1)):
        *_, f, u, _ = cantilever(n, 1.0)
        L, b, t = map(float, n)
        theory = L**3 / (3 * 1000 * b * t**3 / 12) + 1.2 * L / (500 * b * t)
        got = float((f * u).sum())
        print(n, 'tip deflection', got, 'theory', theory)
        assert abs(got / theory - 1) < 0.02


def test_multigrid_converges_on_high_contrast():
    n = (48, 24, 16)
    s, f, u, E = cantilever(n, 1.0, nu=0.35, tol=1e-6)
    print('uniform its', s.its)
    r = np.random.default_rng(1).random((12, 6, 4)).repeat(4, 0).repeat(4, 1).repeat(4, 2) > 0.45
    E2 = E.copy(); E2[:48, :24, :16] *= np.where(r, 1, 1e-5)
    E2[:, 0] = E2[:, 23] = E[:, 0]
    s.set_E(E2); u = s.solve(f, tol=1e-6)
    print('porous its', s.its)
    assert np.linalg.norm(f * s.free64 - s.apply64(u)) < 2e-6 * np.linalg.norm(f)
    assert s.its < 80


def test_long_thin_arm_solves():
    """It bends so easily that 7 digits are not enough: the solver has to notice and switch to 16."""
    from ribengine import job as J
    n, w, t = 92, 6, 3
    shape, lv = fem.pad_shape((n, w, t)); part = np.zeros(shape, bool); part[:n, :w, :t] = True
    free = np.zeros((3,) + tuple(s + 1 for s in shape), bool); free[:, :n + 1, :w + 1, :t + 1] = True; free[:, 0] = False
    m = J.MATERIALS['PETG']; s = fem.Elasticity(shape, fem.element_stiffness(fem.d_matrix(m['nu'], m['z_stiffness']), 2.0), free, lv)
    s.set_E(m['E'] * part.astype(float)); f = np.zeros(free.shape); f[1, n, :w + 1, :t + 1] = 1.0
    u = s.solve_many([f], None, 1e-5, 200)[0]
    assert np.linalg.norm(f * s.free64 - s.apply64(u)) < 2e-5 * np.linalg.norm(f)


def test_block_inverse():
    a = np.random.default_rng(0).random((819, 819)); a = a @ a.T / 819 + np.eye(819)
    t = time.time(); i = fem.spd_inverse(a); print('819 dof inverse', round(time.time() - t, 2), 's')
    assert abs(i @ a - np.eye(819)).max() < 1e-9


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            t = time.time(); v(); print('PASS', k, f'{time.time()-t:.1f}s', flush=True)
