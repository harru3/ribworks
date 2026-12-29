"""How much load a part can carry before it gives way as a whole, instead of when its worst cube first reaches the limit.

Lower bound theorem of plasticity: if some stress field balances the load and stays inside the strength everywhere, the part holds.
Finding the best such field is a convex problem, so there is one answer and no bad local ones (Herfelt et al. 2019, Mourad et al. 2021/2025).
Solved by splitting (ADMM): one elastic solve with the same stiffness every round, then each cube is cut back to its strength on its own.
Needs a material that stretches before it snaps. Says nothing about buckling."""
import numpy as np

from . import fem
from .optimize import SelfSupport, cut_to_solid


class Cubes:
    """Stress of each cube in coordinates where length squared is elastic energy: 6 for the middle, the rest for bending within the cube."""

    def __init__(self, q, E, strength):
        self.q, self.shape = q, q.part.shape
        V = q.h ** 3; Bc = fem.centroid_B(q.h); D = q.DB @ np.linalg.pinv(Bc)
        L = np.linalg.cholesky((D + D.T) / 2)
        rest = q.solver.KE64 - V * Bc.T @ q.DB
        w, v = np.linalg.eigh((rest + rest.T) / 2); keep = w > 1e-7 * w.max()
        R = np.sqrt(w[keep])[:, None] * v[:, keep].T / np.sqrt(V)
        a, b, c = 1 / q.mat['strength_xy'] ** 2, 1 / q.mat['strength_z'] ** 2, 1 / q.mat['shear_z'] ** 2
        P = np.zeros((6, 6)); P[:3, :3] = a * (1.5 * np.eye(3) - .5); P[3, 3] = P[4, 4] = 3 * a + c; P[5, 5] = 3 * a
        Pt = P.copy(); Pt[2, 2] += b                                     # layers being pulled apart
        self.cases = []
        for M in (P, Pt):
            m, Q = np.linalg.eigh(L.T @ M @ L)
            self.cases.append((np.maximum(m, 0), Q))
        self.a, self.L, self.V = a, L, V
        self.S = np.vstack([L.T @ Bc, R]).astype(np.float32)              # cube corner movement -> coordinates (times sqrt E)
        self.on = np.flatnonzero(q.part.reshape(-1) & (E.reshape(-1) > 0))
        self.E = E.reshape(-1)[self.on].astype(np.float32); self.rE = np.sqrt(self.E)
        s = strength.reshape(-1)[self.on].astype(np.float32).copy(); s[q.near.reshape(-1)[self.on]] = 1e6
        self.lim = s ** 2 / self.E

    def strain(self, u):
        return (self.S @ fem.gather(u, self.q.sl)[self.on].T.astype(np.float32)) * self.rE

    def force(self, y):
        fe = np.zeros((self.q.part.size, 24), np.float32)
        fe[self.on] = (self.V * (self.S.T @ (y * self.rE))).T
        return fem.scatter(fe, self.shape, self.q.sl).astype(np.float64)

    def _case(self, y):
        z = self.L[2].astype(np.float32) @ y[:6]                          # layer pull has the sign of this
        return z > 0

    def level(self, y):
        """Used share of strength, squared."""
        t = self._case(y); out = np.empty(y.shape[1], np.float32)
        for k, (m, Q) in enumerate(self.cases):
            i = np.flatnonzero(t == bool(k)); r = Q.T.astype(np.float32) @ y[:6, i]
            out[i] = (m.astype(np.float32) @ r ** 2 + self.a * (y[6:, i] ** 2).sum(0)) / self.lim[i]
        return out

    def cut(self, y):
        """Nearest allowed stress."""
        y = y.copy(); t = self._case(y); over = self.level(y) > 1
        for k, (m, Q) in enumerate(self.cases):
            i = np.flatnonzero(over & (t == bool(k)))
            if not len(i):
                continue
            Q = Q.astype(np.float32); r = Q.T @ y[:6, i]; m = m[:, None]
            r2, h2, lim, g = r.astype(float) ** 2, (y[6:, i].astype(float) ** 2).sum(0), self.lim[i], np.zeros(len(i))
            for _ in range(25):                                          # Newton on 1/sqrt(f2): safe and quick from below
                A, B = 1 + g * m, 1 + g * self.a
                f = (m * r2 / A ** 2).sum(0) + self.a * h2 / B ** 2
                df = -2 * ((m ** 2 * r2 / A ** 3).sum(0) + self.a ** 2 * h2 / B ** 3)
                step = 2 * f / -df * (np.sqrt(f / lim) - 1); g = g + np.maximum(step, 0)
                if (np.abs(f / lim - 1) < 1e-4).all():
                    break
            y[:6, i] = Q @ (r / (1 + g * m)).astype(np.float32); y[6:, i] /= (1 + g * self.a).astype(np.float32)
        return y


def capacity(q, E, strength, load, iters=60, push=0.5, tol=1e-3, relax=1.6, log=None):
    """Returns (proven load multiple, multiple at first yield, history of (proven, estimate), movement pattern at failure)."""
    c = Cubes(q, E, strength); q.solver.set_E(E); f = q.loads[load]
    ue = q.solver.solve_many([f], None, 1e-5, 800)[0]
    ye = c.strain(ue); first = 1 / np.sqrt(c.level(ye).max()); fu = float((f * ue).sum())
    step = push * first * fu * 3
    z = c.cut(ye * first); w = np.zeros_like(z); vr = None; hist, best = [], first
    for it in range(iters):
        t = z - w
        vr = q.solver.solve_many([-c.force(t)], None if vr is None else [vr], tol, 400)[0]
        lam = (step - float((f * vr).sum())) / fu
        s = t + c.strain(vr) + lam * ye                                  # balances lam x load
        top = float(np.sqrt(c.level(s).max())); good = lam / top; best = max(best, good)
        hist.append((good, lam))
        sr = relax * s + (1 - relax) * z
        z = c.cut(sr + w); w = w + sr - z
    return best, first, hist, vr + lam * ue


def zone(q, mm=4.0):
    """Cubes too close to a hold or load to judge: a fixed size in mm. (Counted in cubes, it changes the score when cubes shrink.)"""
    X, Y, Z = q.part.shape; h = q.h
    t = (np.asarray(q.solver.free64).reshape(3, X + 1, Y + 1, Z + 1) == 0).any(0); solid = np.zeros_like(t)
    for a, b, c in np.ndindex(2, 2, 2):
        solid[a:a + X, b:b + Y, c:c + Z] |= q.part
    t &= solid
    for i in q.user:
        t |= (q.loads[i] != 0).any(0)
    n = int(np.ceil(mm / h)) + 1; P = np.pad(t, n); near = np.zeros(q.part.shape, bool)
    for a, b, c in np.ndindex(2 * n + 1, 2 * n + 1, 2 * n + 1):
        if ((a - n - .5) ** 2 + (b - n - .5) ** 2 + (c - n - .5) ** 2) * h * h <= mm * mm:
            near |= P[a:a + X, b:b + Y, c:c + Z]
    return near & q.part


def ceiling(q, floor, budget, load, iters=60, guess=30.0, sharpen=0, printable=False, judge_all=False):
    """No design with this much plastic can carry more than this (same cubes, same rules). Plastic may be spread as thinly as it likes,
    with strength in proportion, which is better than any real infill. floor: plastic that must be there. budget: total, in cubes.
    Returns (load multiple, plastic map, history). Convex: the start does not matter.
    Only means something below what the fully solid part carries (capacity with everything solid): above that no design works at all.
    sharpen: extra rounds that make thinly spread plastic dearer, to end up solid or empty. No longer convex, but it starts from the best answer.
    printable: plastic with nothing under it (45 degrees) gets dearer too. judge_all: plastic next to holds and loads costs as much as anywhere."""
    E = np.where(q.part, q.mat['E'], 0.0); c = Cubes(q, E, np.ones(q.part.shape)); q.solver.set_E(E); f = q.loads[load]
    ue = q.solver.solve_many([f], None, 1e-5, 800)[0]; ye = c.strain(ue)
    lo = np.maximum(floor.reshape(-1)[c.on], 1e-3); near = q.near.reshape(-1)[c.on]; free = near & (not judge_all); top = np.where(near, 1e6, 1.0); lam = guess; hist = []
    z = lam * ye; w = np.zeros_like(z); vr = None
    t = 0.3 * float(np.median(np.sqrt((z ** 2).sum(0) / np.maximum(1e-12, _use(c, z) ** 2))) * np.median(np.sqrt((z ** 2).sum(0))))
    price = np.ones(len(lo))
    for it in range(iters + sharpen):
        if it >= iters and (it - iters) % 5 == 0:
            e = max(.03, .5 * .8 ** ((it - iters) // 5)); got = rho
            if printable:
                full = np.zeros(q.part.size); full[c.on] = rho; got = SelfSupport(floor > .031).forward(full.reshape(q.part.shape)).reshape(-1)[c.on]
            price = 1 / (np.minimum(got, rho) + e); price *= (rho.sum() / (price * rho).sum())
        a = z - w
        vr = q.solver.solve_many([-c.force(a)], None if vr is None else [vr], 1e-3, 400)[0]
        s = a + c.strain(vr) + lam * ye
        sr = 1.6 * s + (-.6) * z; v = sr + w
        z = _shrink(c, v, t * price, lo, free, top); w = v - z
        rho = np.where(free, lo, np.clip(_use(c, z), lo, 1)); m = float(rho.sum()); hist.append((lam, m))
        r = float(np.clip((budget - lo.sum()) / max(m - lo.sum(), 1e-9), .8, 1.25)) ** .5
        lam *= r; z *= r
    out = np.zeros(q.part.size); out[c.on] = rho
    return lam, out.reshape(q.part.shape), hist


def design(q, skin, budget, load, infill=0.03, iters=60, sharpen=100, guess=30.0, printable=True):
    """Solid-or-empty design for one load. skin: solid share each cube must have. budget: total plastic in cubes, infill included.
    Returns (solid share per cube, best load any design could carry, history)."""
    lam, rho, hist = ceiling(q, np.maximum(skin, infill * q.part), budget, load, iters, guess, sharpen, printable, True)
    x = np.clip((rho - infill) / (1 - infill), 0, 1) * q.part; p = np.pad(x, 1)
    x = np.maximum(.97 * x + .005 * sum(np.roll(p, d, a)[1:-1, 1:-1, 1:-1] for a in range(3) for d in (1, -1)), skin)     # tie-break: next to other plastic first
    want = (budget - infill * q.part.sum()) / (1 - infill)
    return cut_to_solid(x, q.part, np.zeros_like(q.part), want, printable, skin > 0, skin).astype(float), hist[iters - 1][0], hist


def _use(c, y):
    one = c.lim; c.lim = 1 / c.E
    try:
        return np.sqrt(c.level(y))
    finally:
        c.lim = one


def _shrink(c, y, t, lo, free, top):
    """Per cube: closest stress to y, minus t for every bit of plastic it needs above the floor; never above solid."""
    out = y.copy(); tens = c._case(y); need = (_use(c, y) > lo) & ~free
    for k, (m, Q) in enumerate(c.cases):
        i = np.flatnonzero(need & (tens == bool(k)))
        if not len(i):
            continue
        Q = Q.astype(np.float32); r = Q.T @ y[:6, i]; m = m[:, None]; Ei = c.E[i].astype(float); lw = lo[i]; ti = t[i] * Ei; hi = top[i]
        r2, h2 = r.astype(float) ** 2, (y[6:, i].astype(float) ** 2).sum(0)
        F = lambda g: np.sqrt(Ei * ((m * r2 / (1 + g * m) ** 2).sum(0) + c.a * h2 / (1 + g * c.a) ** 2))
        a, b = np.zeros(len(i)), np.full(len(i), 1.0)
        for _ in range(60):                                              # bracket: want the cut g where g*use = t, or use hits 1 or the floor
            v = F(b); ok = (v <= lw) | ((b * v >= ti) & (v <= hi))
            if ok.all():
                break
            b = np.where(ok, b, b * 4)
        for _ in range(40):
            g = (a + b) / 2; v = F(g); ok = (v <= lw) | ((g * v >= ti) & (v <= hi)); b = np.where(ok, g, b); a = np.where(ok, a, g)
        out[:6, i] = Q @ (r / (1 + b * m)).astype(np.float32); out[6:, i] /= (1 + b * c.a).astype(np.float32)
    return out
