import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine
import numpy as np
from ribengine import fem, geometry as G, optimize as O

MAT = dict(strength_xy=50., strength_z=28., shear_z=25.)
BOX = np.array([[0,1,3],[0,3,2],[4,7,5],[4,6,7],[0,5,1],[0,4,5],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])


def box(a, b):
    c = np.array([[(a, b)[i][0], (a, b)[j][1], (a, b)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    t = c[BOX]
    return t if G.volume(t) > 0 else t[:, ::-1]


def small():
    shp = (16, 8, 8)
    part = np.ones(shp, bool); inner = np.zeros(shp, bool); inner[1:-1, 1:-1, 1:-1] = True
    D = fem.d_matrix(.35, .9)
    free = np.ones((3, 17, 9, 9)); free[:, 0] = 0
    f = np.zeros_like(free); f[1, -1, :, 4] = -5.; f2 = np.zeros_like(free); f2[2, -1, 4, :] = 3.
    s = fem.Elasticity(shp, fem.element_stiffness(D, 1.), free, 2)
    ign = np.zeros(shp, bool); ign[:2] = ign[-2:] = True
    return O.Problem(s, D @ fem.centroid_B(1.), 3000., MAT, part, [f, f2], [1., .5], [0, 1], ign,
                     1.6, 4, .45, .55, wall=part & ~inner, outer=part & ~inner, least=.5 * (part & ~inner))


def test_gradients_match_finite_differences():
    p = small(); rng = np.random.default_rng(3)
    x = np.where(p.inner, rng.uniform(.3, .7, p.inner.shape), 0)
    def tough(x):
        p.tough = True
        try:
            return p.objective(p.density(x, 2.), 1., 1e-10)
        finally:
            p.tough = False
    for name, fn in (('stiffness', lambda x: p.objective(p.density(x, 2.), 0., 1e-10)),
                     ('strength', lambda x: p.objective(p.density(x, 2.), 1., 1e-10)),
                     ('toughness', tough),
                     ('mass', lambda x: tuple(q[0] for q in p.constraints(p.density(x, 2.)))),
                     ('local', lambda x: tuple(q[1] for q in p.constraints(p.density(x, 2.))))):
        fn(x); v, d = fn(x); g = p.chain(d)
        dirn = np.where(p.inner, rng.standard_normal(x.shape), 0)
        e = 1e-5; num = (fn(x + e * dirn)[0] - fn(x - e * dirn)[0]) / (2 * e); ana = (g * dirn).sum()
        print(f'  {name}: analytic {ana:.6e} numeric {num:.6e}')
        assert abs(num - ana) < 1e-3 * abs(num) + 1e-9


def test_voxels_and_cavity_mesh():
    b = box((0, 0, 0), (20, 12, 10))
    v, org = G.voxelize(b, 1.0)
    assert v.shape == (20, 12, 10) and v.all()
    solid = np.ones(v.shape, bool); solid[3:9, 3:9, 3:7] = False; solid[11:17, 2:10, 2:8] = False
    solid[9:11, 5, 5] = False; solid[13, 3:9, 2:8] = True
    c = G.cavity_surface(solid, org, 1.0)
    both = np.concatenate([b, c])
    print('  cavity volume', G.volume(c), 'voxels', -(~solid).sum(), 'open edges', G.open_edges(both))
    assert G.open_edges(b) == 0 and G.open_edges(c) == 0 and G.volume(c) < 0
    assert abs(G.volume(G.cavity_surface(solid, org, 1.0, blur=False)) / (~solid).sum() + 1) < .2
    assert c.reshape(-1, 3).min() > 0.9 and (c.reshape(-1, 3) < np.array([20, 12, 10]) - .9).all()


def test_final_design_is_supported_and_on_budget():
    skin = np.zeros((20, 20, 16), bool); skin[[0, -1]] = skin[:, [0, -1]] = skin[:, :, [0, -1]] = True
    inner = ~skin; rho = np.random.default_rng(0).random(skin.shape); n = int(.3 * inner.sum())
    s = O.cut_to_solid(rho, inner, skin, n)
    assert n * .97 <= (s & inner).sum() <= n
    for k in range(1, 16):
        b = np.pad(s[:, :, k - 1], 1); sup = b[1:-1,1:-1]|b[:-2,1:-1]|b[2:,1:-1]|b[1:-1,:-2]|b[1:-1,2:]
        assert not (s[:, :, k] & inner[:, :, k] & ~sup).any()


def test_run_result_can_be_trimmed_to_any_mass():
    p = small(); p.local = None
    r = O.run(p, 14, log=lambda *_: None)
    for f in (.45, .55, .65):
        n = f * p.inner.sum(); s = O.cut_to_solid(r, p.inner, np.zeros_like(p.inner), n, True, p.wall, p.least); got = s.sum()
        assert (s >= p.least - 1e-9).all()
        print('  want', n, 'got', got); assert .9 * n <= got <= n


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            t = time.time(); v(); print('PASS', k, f'{time.time()-t:.1f}s', flush=True)
