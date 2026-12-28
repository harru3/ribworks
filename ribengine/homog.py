"""Homogenization: instead of asking "solid or empty?" at every voxel, each spot gets a pattern of thin upright walls.

The pattern is two crossing families of walls: how thick each family is (m1, m2, as a share of the spacing) and which way
they point (one angle per column, so every wall stands straight up and prints without support). Its stiffness is known in
closed form, so big voxels are enough: the walls themselves are never simulated while designing. Afterwards `walls` turns
the map back into real walls (Pantz & Trabelsi 2008; Groen & Sigmund 2018) and the caller tests those like any other design."""
import numpy as np

from . import fem
from .optimize import SelfSupport, ball_average

G8 = [np.array([i, j, k]) for i in (.5 - .5 / 3 ** .5, .5 + .5 / 3 ** .5) for j in (.5 - .5 / 3 ** .5, .5 + .5 / 3 ** .5) for k in (.5 - .5 / 3 ** .5, .5 + .5 / 3 ** .5)]


class Directional(fem.Elasticity):
    """The same solver for a material that is stiffer one way than another: a full stiffness matrix per voxel."""

    def __init__(self, shape_e, h, free, levels, **k):
        super().__init__(shape_e, np.eye(24), free, levels, **k)
        self.B = np.array([fem._grad_to_B(fem.shape_grad(g)) for g in G8])        # (8, 6, 24), unit cube
        self.h = h
        self.basis = h * np.einsum('gia,gjb->ijab', self.B, self.B).reshape(36, 576) / 8
        self.mask = fem.gather(self.free64, self.sl[0]).astype(self.dtype)

    def set_C(self, C):
        """C: (voxels, 6, 6) in MPa."""
        self.C = self.E64 = C
        K = (C.reshape(-1, 36).astype(self.dtype) @ self.basis.astype(self.dtype)).reshape(-1, 24, 24)
        K *= self.mask[:, :, None]
        K *= self.mask[:, None, :]
        self.K, self.dinv = [K], []
        for l in range(self.levels + 1):
            if l:
                sf = self.shapes[l - 1]

                def child(c):
                    i, j, k = fem.CORNERS[c]
                    T = fem._T[c].astype(self.dtype)
                    return T.T @ self.K[l - 1].reshape(sf + (24, 24))[i::2, j::2, k::2].reshape(-1, 24, 24) @ T
                self.K.append(sum(fem._POOL.map(child, range(8))))
            d = fem.scatter(np.einsum('eii->ei', self.K[l]), self.shapes[l], self.sl[l])
            tiny = 1e-9 * d.max()
            self.dinv.append(np.where(d > tiny, 1 / np.maximum(d, tiny), 0).astype(self.dtype))
            if l < self.levels:
                new = self.lam[l] is None                # must follow the design, see fem.py
                v = np.random.default_rng(0).standard_normal(d.shape).astype(self.dtype) if new else self.eig[l]
                for _ in range(self.careful or (12 if new else 5)):
                    v = self.dinv[l] * self._A(l, v)
                    n = np.linalg.norm(v)
                    v /= n
                self.lam[l], self.eig[l] = 1.15 * float(n), v
        l = self.levels
        sc = self.shapes[l]
        ids = np.arange(np.prod([n + 1 for n in sc]) * 3, dtype=np.int64).reshape((3,) + tuple(n + 1 for n in sc))
        ed = fem.gather(ids, self.sl[l])
        A = np.zeros((ids.size, ids.size))
        np.add.at(A, (ed[:, :, None], ed[:, None, :]), self.K[l].astype(float))
        d = np.diag(A).copy()
        A[np.diag_indices_from(A)] += np.where(d > 1e-9 * d.max(), 1e-6 * d, d.max())
        self.Ainv = fem.spd_inverse(A).astype(self.dtype)

    def set_E(self, C):                                  # solve_many calls this to try again more carefully
        self.set_C(C)

    def _A(self, l, u):
        m = self.shapes[l][1] * self.shapes[l][2]
        return fem._apply_slabs(u, self.shapes[l], lambda e, a, b: np.matmul(self.K[l][a * m:b * m], e.T[:, :, None])[:, :, 0].T)

    def apply64(self, u):
        return self._A(0, u.astype(self.dtype)).astype(float)

    def work(self, u):
        """(voxels, 6, 6): how much each entry of the stiffness matrix is used, so that C:work is the energy."""
        e = np.einsum('gia,ea->egi', self.B, fem.gather(u, self.sl[0]), optimize=True) * (self.h ** .5 / 8 ** .5)
        return np.einsum('egi,egj->eij', e, e, optimize=True)


def plate(angle, nu, ez=1.0):
    """Stiffness (E = 1) of upright walls running along `angle` that fill all of the space, but only touch along the wall."""
    c, s = np.cos(angle), np.sin(angle)
    z = np.zeros_like(c)
    q = 1 / (1 - nu * nu)
    # strain along the wall, strain up, shear in the wall
    a = np.stack([c * c, s * s, z, z, z, c * s], -1)
    b = np.stack([z, z, z + 1, z, z, z], -1)
    g = np.stack([z, z, z, s, c, z], -1)
    out = lambda x, y: x[..., :, None] * y[..., None, :]
    return q * (out(a, a) + ez * out(b, b)) + nu * q * ez * (out(a, b) + out(b, a)) + ez / (2 * (1 + nu)) * out(g, g)


SOLVER = Directional                                    # web/worker.mjs swaps in the graphics-chip version


class Pattern:
    """Stiffness and mass of the pattern, and their derivatives. w: solid skin share, m1, m2: wall shares."""

    def __init__(self, mat, soft):
        self.nu, self.ez = mat['nu'], mat['z_stiffness']
        self.D, self.soft = fem.d_matrix(self.nu, self.ez), soft

    def parts(self, angle):
        return plate(angle, self.nu, self.ez), plate(angle + np.pi / 2, self.nu, self.ez)

    def C(self, w, m1, m2, P1, P2):
        f = lambda x: x[:, None, None]
        a, b, both = m1 * (1 - m2), m2 * (1 - m1), m1 * m2
        r = 1 - w
        return f(w + r * (both + (1 - a - b - both) * self.soft)) * self.D + f(r * a) * P1 + f(r * b) * P2

    def slopes(self, w, m1, m2, P1, P2, W):
        """d(energy)/d(w, m1, m2) for work matrices W."""
        s, p, q = (np.einsum('eij,eij->e', W, X, optimize=True) if X.ndim == 3 else np.einsum('eij,ij->e', W, X) for X in (self.D, P1, P2))
        v = self.soft * s
        inside = m1 * (1 - m2) * p + m2 * (1 - m1) * q + m1 * m2 * s + (1 - m1) * (1 - m2) * v
        r = 1 - w
        return s - inside, r * ((1 - m2) * (p - v) + m2 * (s - q)), r * ((1 - m1) * (q - v) + m1 * (s - p))


def _double(a, k=4):
    return np.stack([np.cos(k * a), np.sin(k * a)])


def optimise(q, rf, soft, weights, floor, steps=30, log=print, move=0.2, zfree=True):
    """q: prepare() on a coarse grid. rf: solid share of the part, skin included. Returns the pattern map."""
    part, skin, least = q.part, q.skin, q.thin * q.skin
    n, shape, E = part.sum(), part.shape, q.mat['E']
    idx = np.nonzero(part.reshape(-1))[0]
    pat = Pattern(q.mat, soft)
    solver = SOLVER(shape, q.h, q.free, q.lv)
    use = [i for i in range(len(q.loads)) if weights[i] > 1e-9]
    base, weights = list(weights), list(weights)
    room = (rf * n - least.sum()) / (n - least.sum())
    if room <= 0.02:
        raise ValueError('no mass left for ribs after the baseline infill')
    w = least.copy()
    m1 = np.where(part, room / 2, 0.0)
    m2 = m1.copy()
    ang = np.zeros(shape[:2])
    sup = [SelfSupport(skin), SelfSupport(skin)]
    avg, _ = ball_average(part, 1.6)
    U, history = None, []
    look = np.linspace(0, np.pi / 2, 31)[:-1]
    for it in range(steps):
        h1, h2 = (np.where(skin, m, s.forward(np.where(skin, 1.0, m))) if zfree else m for m, s in ((m1, sup[0]), (m2, sup[1])))
        a = np.broadcast_to(ang[:, :, None], shape).reshape(-1)[idx]
        P1, P2 = pat.parts(a)
        C = np.zeros((part.size, 6, 6), np.float32)
        C[idx] = E * pat.C(w.reshape(-1)[idx], h1.reshape(-1)[idx], h2.reshape(-1)[idx], P1, P2)
        solver.set_C(C)
        U = solver.solve_many([q.loads[i] for i in use], U, 2e-3, 300)
        flex = [float((q.loads[i] * u).sum()) for i, u in zip(use, U)]
        W = sum(weights[i] * solver.work(u)[idx] for i, u in zip(use, U)) * E
        cost = sum(weights[i] * f for i, f in zip(use, flex))
        history.append(flex[0])
        log(f"  pattern {it + 1:3d}/{steps}  flex {flex[0] / history[0]:6.3f}  solver its {solver.its}")
        if it >= 6:
            for i, f in zip(use, flex):
                if i in floor:
                    weights[i] = float(np.clip(weights[i] * np.clip(f / floor[i], 0.7, 1.5) ** 2, base[i], 1e3 * base[i]))
        if it == steps - 1:
            break
        # which way should the walls run? turn each column toward the angle that would store the most energy
        full = np.zeros((part.size, 36))
        full[idx] = W.reshape(-1, 36)
        col = full.reshape(shape + (36,))
        c1, c2 = (np.einsum('xyzk,xyz->xyk', col, (1 - w) * (m + 0.02)) for m in (h1, h2))
        for _ in range(2):
            for ax in (0, 1):
                c1, c2 = ((np.roll(c, 1, ax) + 2 * c + np.roll(c, -1, ax)) / 4 for c in (c1, c2))
        F1, F2 = pat.parts(look)
        s1 = c1 @ F1.reshape(-1, 36).T + c2 @ F2.reshape(-1, 36).T               # family 1 at angle t, family 2 across it
        s2 = c1 @ F2.reshape(-1, 36).T + c2 @ F1.reshape(-1, 36).T
        swap = s2.max(2) > s1.max(2)
        best = look[s1.argmax(2)] + 0.0
        best = np.where(swap, look[s2.argmax(2)] + np.pi / 2, best)
        k = 1.0 if it < 3 else 0.5
        t = (1 - k) * _double(ang, 2) + k * _double(best, 2)
        ang = np.where(np.hypot(*t) > 1e-6, np.arctan2(t[1], t[0]) / 2, best)
        # move plastic from where it works least to where it works hardest
        a = np.broadcast_to(ang[:, :, None], shape).reshape(-1)[idx]
        P1, P2 = pat.parts(a)
        g = [np.zeros(part.size) for _ in range(3)]
        for x, y in zip(g, pat.slopes(w.reshape(-1)[idx], h1.reshape(-1)[idx], h2.reshape(-1)[idx], P1, P2, W)):
            x[idx] = y
        gw, g1, g2 = (x.reshape(shape) for x in g)
        # mass slopes: V = w + (1-w)(m1 + m2 - m1 m2)
        vw = 1 - (h1 + h2 - h1 * h2)
        v1, v2 = (1 - w) * (1 - h2), (1 - w) * (1 - h1)
        if zfree:
            inner = part & ~skin
            g1, v1 = (np.where(skin, x, sup[0].backward(x * inner)) for x in (g1, v1))
            g2, v2 = (np.where(skin, x, sup[1].backward(x * inner)) for x in (g2, v2))
        ratio = lambda x, v: np.maximum(x, 0) / np.maximum(v, 0.05)
        use1, use2 = (np.maximum(avg(ratio(x, v)), 0) for x, v in ((g1, v1), (g2, v2)))   # the average rounds below zero
        usew = np.where(skin, ratio(gw, vw), 0)
        mv = move if it < steps * 0.6 else move / 2

        def make(l):
            step = lambda x, r, lo: np.where(part, np.clip(np.maximum(x, 0.01) * np.sqrt(r / l), np.maximum(lo, x - mv), np.minimum(1, x + mv)), 0)
            return np.where(skin, np.maximum(step(w, usew, least), least), 0), step(m1, use1, 0), step(m2, use2, 0)

        def mass(w, m1, m2):
            if zfree:
                m1, m2 = (np.where(skin, m, SelfSupport(skin).forward(np.where(skin, 1.0, m))) for m in (m1, m2))
            return float((w + (1 - w) * (m1 + m2 - m1 * m2)).sum())
        lo, hi = 1e-9 * max(use1.max(), usew.max()), 1e3 * max(use1.max(), usew.max())
        for _ in range(26):
            l = np.sqrt(lo * hi)
            if mass(*make(l)) > rf * n:
                lo = l
            else:
                hi = l
        w, m1, m2 = make(hi)
    return dict(w=w, m1=h1, m2=h2, angle=ang, h=q.h, origin=q.org, flex=flex, history=history, weights=weights)


# ---- from the map back to real walls ----

def _resample(a, org, h, org2, h2, shape2):
    """Linear interpolation of a cell field onto another cell grid."""
    for ax, n in enumerate(shape2[:a.ndim]):
        x = np.clip((org2[ax] + (np.arange(n) + 0.5) * h2 - org[ax]) / h - 0.5, 0, a.shape[ax] - 1)
        i = np.minimum(x.astype(int), max(a.shape[ax] - 2, 0))
        f = (x - i).reshape((-1,) + (1,) * (a.ndim - 1 - ax))
        a = np.take(a, i, ax) * (1 - f) + np.take(a, np.minimum(i + 1, a.shape[ax] - 1), ax) * f
    return a


def _comb(ang, m1, m2, col):
    """A cross looks the same after a quarter turn. Pick the turn that agrees with the neighbours, and swap the families to match."""
    ang, m1, m2 = ang.copy(), m1.copy(), m2.copy()
    mass = (m1 + m2).sum(2) * col
    todo, done = [], np.zeros(col.shape, bool)
    import heapq
    while (col & ~done).any():
        s = np.unravel_index(np.argmax(np.where(col & ~done, mass + 1e-9, 0)), col.shape)
        done[s] = True
        heapq.heappush(todo, (-mass[s], s))
        while todo:                                      # strongest columns first, so any seam ends up where there is little plastic
            _, p = heapq.heappop(todo)
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                r = (p[0] + d[0], p[1] + d[1])
                if min(r) < 0 or r[0] >= col.shape[0] or r[1] >= col.shape[1] or done[r] or not col[r]:
                    continue
                k = int(np.rint((ang[p] - ang[r]) / (np.pi / 2)))
                ang[r] += k * np.pi / 2
                if k % 2:
                    m1[r], m2[r] = m2[r].copy(), m1[r].copy()
                done[r] = True
                heapq.heappush(todo, (-mass[r], r))
    return ang, m1, m2


def _phase(gx, gy, wt, h):
    """The smooth field whose slope best matches (gx, gy): walls sit where it crosses whole numbers."""
    wx, wy = np.minimum(wt[1:], wt[:-1]), np.minimum(wt[:, 1:], wt[:, :-1])
    tx, ty = (gx[1:] + gx[:-1]) / 2 * h, (gy[:, 1:] + gy[:, :-1]) / 2 * h

    def back(a, b):
        o = np.zeros_like(wt)
        o[1:] += a; o[:-1] -= a; o[:, 1:] += b; o[:, :-1] -= b
        return o
    A = lambda p: back(wx * np.diff(p, axis=0), wy * np.diff(p, axis=1)) + 1e-9 * p
    r = back(wx * tx, wy * ty)
    d = np.zeros_like(wt)
    d[1:] += wx; d[:-1] += wx; d[:, 1:] += wy; d[:, :-1] += wy
    d += 1e-9
    x, z = np.zeros_like(wt), r / d
    p, rz, r0 = z.copy(), (r * z).sum(), np.abs(r).max()
    for _ in range(1500):
        if np.abs(r).max() < 1e-6 * r0:
            break
        q = A(p)
        a = rz / (p * q).sum()
        x += a * p
        r = r - a * q
        z = r / d
        n = (r * z).sum()
        p, rz = z + n / rz * p, n
    return x


class Walls:
    """Real walls for a pattern map on a finer grid. solid(scale) gives, per fine cell, how deep inside plastic it is (mm)."""

    def __init__(self, design, part, org, h, spacing, thinnest):
        d, H = design, design['h']
        self.h, self.part, self.thin = h, part, thinnest
        there = (d['w'] > 0) | (d['m1'] > 0) | (d['m2'] > 0)
        col = there.any(2)
        ang, m1, m2 = _comb(d['angle'], d['m1'], d['m2'], col)
        up = lambda a: _resample(a, d['origin'], H, org, h, part.shape)
        fill = lambda a, mask: up(a * mask) / np.maximum(up(mask.astype(float)), 1e-3)     # do not blend with outside the part
        self.dist, self.t = [], []
        for i, m in enumerate((m1, m2)):
            nx, ny = -np.sin(ang + i * np.pi / 2), np.cos(ang + i * np.pi / 2)
            load = m.sum(2) / np.maximum(there.sum(2), 1)
            f = _phase(nx / spacing, ny / spacing, np.where(col, load + 0.01, 1e-6), H)
            f -= f[np.unravel_index(np.argmax(load), load.shape)]                          # one wall through the busiest column
            gx, gy = np.gradient(f, H)
            gap = np.clip(1 / np.maximum(np.hypot(gx, gy), 1e-9), 0.5 * spacing, 2 * spacing)
            f, gap = up(f), up(gap)
            self.dist.append((np.abs((f + 0.5) % 1 - 0.5) * gap).astype(np.float32))
            self.t.append((fill(m, there) * gap[:, :, None]).astype(np.float32))
            self.gap = gap
        skin = d['w'] > 0
        self.skin = up(d['w'] * skin) / np.maximum(up(skin.astype(float)), 1e-3) * H      # mm of skin

    def field(self):
        """0..1 per fine cell. Cutting it at a level makes every wall thicker or thinner by the same factor, so the caller can
        hit an exact mass. Walls under half the thinnest printable are dropped, the rest are at least printable."""
        out = np.zeros(self.part.shape, np.float32)
        for dist, t in zip(self.dist, self.t):
            t = np.where(t < 0.5 * self.thin, 0.0, np.maximum(t, self.thin))
            r = t / np.maximum(2 * dist[:, :, None], 1e-3)
            out = np.maximum(out, r / (1 + r))
        return out * self.part


def design(path, h, out, steps=24, log=print, **override):
    """Works out the pattern map for a job on big voxels and saves it for run_job(pattern=...)."""
    from . import job as J                               # job.py uses this module too
    q = J.prepare(path, h, None, None, lambda s: None, **override)
    b = float(q.job.get('base_infill', 0))
    _, c0 = q.flex(q.infill(q.full), q.every, 1e-3)
    w = list(q.weights)
    w[-1] = q.job.get('skin_support', 0.15) * sum(w[i] * c0[i] for i in q.user) / c0[-1]
    floor = {}
    if q.job.get('floor'):                               # no direction softer than an ordinary print, with 5% to spare
        _, cg = q.flex(q.mat['E'] * J.normal_print(q.part, q.skin, q.thin, q.full, h)[0], q.every, 1e-3)
        floor = {i: cg[i] / 1.05 for i in q.every if q.names[i] != 'skin push'}
    d = optimise(q, (q.full - b) / (1 - b), J.gyroid_ratio(b) if b else 1e-4, w, floor, steps, log)
    np.savez_compressed(out, **{k: d[k] for k in ('w', 'm1', 'm2', 'angle', 'h', 'origin')})
    return d

