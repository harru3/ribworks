"""How much load a part can carry before it gives way as a whole, instead of when its worst cube first reaches the limit.

Lower bound theorem of plasticity: if some stress field balances the load and stays inside the strength everywhere, the part holds.
Finding the best such field is a convex problem, so there is one answer and no bad local ones (Herfelt et al. 2019, Mourad et al. 2021/2025).
Solved by splitting (ADMM): one elastic solve with the same stiffness every round, then each cube is cut back to its strength on its own.
Needs a material that stretches before it snaps. Says nothing about buckling."""
from types import SimpleNamespace

import numpy as np

from . import fem
from .optimize import SelfSupport, cut_to_solid


INFILL = ([0.05, 0.10, 0.15, 0.20, 0.30, 0.35, 0.50], [0.95, 0.96, 0.98, 1.05, 1.18, 1.22, 1.35])     # peak stress in gyroid plastic / solid plastic stretched as much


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


def capacity(q, E, strength, load, iters=60, push=0.5, tol=1e-3, relax=1.6, settle=0.0):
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
        if settle and it > 20 and max(abs(a / lam - 1) for _, a in hist[-9:]) < settle:      # the estimate stopped moving
            break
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


def ceiling(q, floor, budget, load, iters=60, guess=None, sharpen=0, printable=False, judge_all=False, log=None, prior=None):
    """No design with this much plastic can carry more than this (same cubes, same rules). Plastic may be spread as thinly as it likes,
    with strength in proportion, which is better than any real infill. floor: plastic that must be there. budget: total, in cubes.
    Returns (load multiple, plastic map, history). Convex: the start does not matter.
    Only means something below what the fully solid part carries (capacity with everything solid): above that no design works at all.
    sharpen: extra rounds that make thinly spread plastic dearer, to end up solid or empty. No longer convex, but it starts from the best answer.
    printable: plastic with nothing under it (45 degrees) gets dearer too. budget None: the load stays at `guess` and the plastic comes out as the answer.
    prior: plastic map from bigger cubes, to start the sharpening from (with iters=0).
    judge_all: plastic next to holds and loads costs as much as anywhere."""
    E = np.where(q.part, q.mat['E'], 0.0); c = Cubes(q, E, np.ones(q.part.shape)); q.solver.set_E(E); f = q.loads[load]
    ue = q.solver.solve_many([f], None, 1e-5, 800)[0]; ye = c.strain(ue)
    lo = np.maximum(floor.reshape(-1)[c.on], 1e-3); near = q.near.reshape(-1)[c.on]; free = near & (not judge_all); top = np.where(near, 1e6, 1.0); hist = []
    if guess is None:                                                    # as much load as this plastic takes when it follows the solid part's stress
        one, a, b = _use(c, ye), 0.0, 1e9
        for _ in range(60):
            guess = (a * b) ** .5 if a else b / 2
            if np.where(free, lo, np.clip(guess * one, lo, 1)).sum() > budget: b = guess
            else: a = guess
    lam = guess
    z = lam * ye; w = np.zeros_like(z); vr = None
    t = 0.3 * float(np.median(np.sqrt((z ** 2).sum(0) / np.maximum(1e-12, _use(c, z) ** 2))) * np.median(np.sqrt((z ** 2).sum(0))))
    price = np.ones(len(lo)); rho = None if prior is None else np.maximum(prior.reshape(-1)[c.on], lo)
    for it in range(iters + sharpen):
        if it >= iters and (it - iters) % 5 == 0:
            e = max(.03, (.5 if prior is None else .1) * .8 ** ((it - iters) // 5)); got = rho
            if printable:
                full = np.zeros(q.part.size); full[c.on] = rho; got = SelfSupport(floor > .031).forward(full.reshape(q.part.shape)).reshape(-1)[c.on]
            price = 1 / (np.minimum(got, rho) + e); price *= (rho.sum() / (price * rho).sum())
        a = z - w
        vr = q.solver.solve_many([-c.force(a)], None if vr is None else [vr], 1e-3, 400)[0]
        s = a + c.strain(vr) + lam * ye
        sr = 1.6 * s + (-.6) * z; v = sr + w
        z = _shrink(c, v, t * price, lo, free, top); w = v - z
        rho = np.where(free, lo, np.clip(_use(c, z), lo, 1)); m = float(rho.sum()); hist.append((lam, m))
        if budget is not None:
            r = float(np.clip((budget - lo.sum()) / max(m - lo.sum(), 1e-9), .8, 1.25)) ** .5
            lam *= r; z *= r
        if log: log(it + 1, iters + sharpen, lam)
    out = np.zeros(q.part.size); out[c.on] = rho
    return lam, out.reshape(q.part.shape), hist


def field(q, skin, budget, load, infill=0.03, iters=60, sharpen=100, guess=None, printable=True, log=None, prior=None):
    """Nearly solid-or-empty plastic map for one load, ready for cut_to_solid. skin: solid share each cube must have.
    budget: total plastic in cubes, infill included. Returns (map, best load any design could carry, history)."""
    lam, rho, hist = ceiling(q, np.maximum(skin, infill * q.part), budget, load, iters, guess, sharpen, printable, True, log, prior)
    x = np.clip((rho - infill) / (1 - infill), 0, 1) * q.part; p = np.pad(x, 1)
    x = np.maximum(.97 * x + .005 * sum(np.roll(p, d, a)[1:-1, 1:-1, 1:-1] for a in range(3) for d in (1, -1)), skin)     # tie-break: next to other plastic first
    return x, hist[max(iters, 1) - 1][0], hist


def onto(a, org, h, q):
    """A map from another cube size, read at the middle of each cube of q."""
    i = [np.clip(np.floor((q.org[k] + (np.arange(n) + .5) * q.h - org[k]) / h).astype(int), 0, a.shape[k] - 1) for k, n in enumerate(q.part.shape)]
    return a[np.ix_(*i)]


def design(q, skin, budget, load, infill=0.03, printable=True, **k):
    """Solid-or-empty design for one load."""
    x, best, hist = field(q, skin, budget, load, infill, printable=printable, **k)
    want = (budget - infill * q.part.sum()) / (1 - infill)
    return cut_to_solid(x, q.part, np.zeros_like(q.part), want, printable, skin > 0, skin).astype(float), best, hist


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
        done = lambda g, v: (v <= lw) | ((g * v >= ti) & (v <= hi))      # want the smallest cut g with g*use = t, or use at 1, or at the floor
        a, b = np.zeros(len(i)), ti / np.maximum(F(0.0), 1e-12)
        for _ in range(60):
            ok = done(b, F(b))
            if ok.all():
                break
            a, b = np.where(ok, a, b), np.where(ok, b, b * 2)
        for _ in range(11):
            g = (a + b) / 2; ok = done(g, F(g)); b = np.where(ok, g, b); a = np.where(ok, a, g)
        out[:6, i] = Q @ (r / (1 + b * m)).astype(np.float32); out[6:, i] /= (1 + b * c.a).astype(np.float32)
    return out


def carries(q, solid, fill, settle=.005):
    """How many times the load a design holds before it gives way as a whole. solid: solid share of each cube, fill: infill in the rest."""
    from .job import gyroid_ratio
    r = gyroid_ratio(fill) if fill else 0.0; k = float(np.interp(fill, *INFILL))
    s = solid * q.part
    return float(capacity(q, q.mat['E'] * np.where(q.part, np.maximum(s + (1 - s) * r, 1e-4), 0), np.maximum(s + (1 - s) * r / k, 1e-4) * q.part, q.user[0], tol=1e-2, settle=settle)[2][-1][1])


def judged(q):
    """The same job with the unjudged zone around holds and loads at a fixed size."""
    q = SimpleNamespace(**vars(q)); q.near = zone(q)
    return q


def lightest(q, big, fos, fill, log=print, tries=8):
    """Least plastic that carries fos x the load. Laid out on the bigger cubes of `big`, then cleaned up on those of q;
    each time the finished design is tested and the aim corrected. Returns (solid share per cube, what it carries)."""
    q, big = judged(q), judged(big); aim, best, n = fos * 1.2, None, [0]
    skin = lambda p: np.minimum(1, p.thin) * p.skin
    def tell(it, of, lam):
        n[0] += 1; log(f'  step {n[0]:3d}/{160 + 40}  load {lam:6.2f}')
    x = field(big, skin(big), None, big.user[0], fill, guess=aim, log=tell)[0]
    base, seen = onto(x, big.org, big.h, q) * q.part, []
    for k in range(tries):
        x = field(q, skin(q), None, q.user[0], fill, 0, 15 if k else 40, aim, prior=np.where(q.part, fill + (1 - fill) * base, 0), log=None if k else tell)[0]
        base = base if k else x                                          # later tries all start from the same layout, so they can be compared
        s = cut_to_solid(x, q.part, np.zeros_like(q.part), float(x.sum()), True, q.skin, skin(q)).astype(float)
        got = carries(q, s, fill); m = float(s.sum()); good = got >= fos
        log(f'  polish {k + 1:2d}/{tries}  safety {got:6.2f}  material {m / q.part.sum() * 100:5.1f}%')
        if best is None or (good, -m if good else got) > (best[1] >= fos, -best[0].sum() if best[1] >= fos else best[1]):
            best = s, got
        if fos <= got < 1.05 * fos or k > 2 and best[1] >= fos:          # close enough, or enough tries; never stop short of the target
            break
        seen.append((np.log(aim), np.log(max(got, 1e-6) / fos))); lo, hi = [p for p in seen if p[1] < 0], [p for p in seen if p[1] >= 0]
        if lo and hi:                                                    # between the strongest that failed and the weakest that held
            a, b = max(lo, key=lambda p: p[1]), min(hi, key=lambda p: p[1])
            aim = float(np.exp(a[0] + (b[0] - a[0]) * np.clip((.02 - a[1]) / (b[1] - a[1]), .15, .85)))
        else:
            aim *= float(np.clip((1.04 * fos / got) ** (1.5 if got < fos else 1), .75, 1.35))
    return best


def lightest_plain(q, big, fos, log=print):
    """The lightest ordinary print that carries fos x the load, same recipes as job.lightest_plain. Found on big cubes, confirmed on small ones."""
    from .job import _depth, LINE_MM, TOP_MM
    q, big = judged(q), judged(big); N = tuple(range(2, 23)); seen, ok, n = 0.0, [], [0]
    deep = {id(p): (_depth(p.part, (0, 1)), _depth(p.part, (2,))) for p in (q, big)}
    def make(p, w, top, fill):
        a, b = deep[id(p)]; f = lambda mm, d: np.clip(mm / p.h - d + 1, 0, 1) * p.part
        s = np.maximum(f(w * LINE_MM, a), f(top or w * LINE_MM, b)); return s, float((s + (p.part - s) * fill).sum() / p.part.sum())
    def test(p, w, top, fill):
        s, full = make(p, w, top, fill); got = carries(p, s, fill, .006); n[0] += 1
        log(f'search: {w} walls, {fill:.0%} infill at {full * p.solid_g:.1f} g gives a safety factor of {got:.1f}'); return got
    lightest_ok = 1e9
    for top, fill in ((None, .10), (None, .05), (TOP_MM, .10), (None, .15), (None, .20), (None, .30)):
        a, b = 0, sum(make(big, w, top, fill)[1] < .9 for w in N)                # smallest number of walls that is enough, by halving
        hi = b
        while a < b:
            m = (a + b) // 2
            if make(big, N[m], top, fill)[1] * big.solid_g > lightest_ok: b = m; hi = m; continue      # heavier than one that already works
            got = test(big, N[m], top, fill); seen = max(seen, got)
            a, b = (a, m) if got >= fos else (m + 1, b)
        if a < hi:
            ok.append((make(q, N[a], top, fill)[1] * q.solid_g, a, top, fill)); lightest_ok = min(lightest_ok, ok[-1][0])
    weigh = lambda a, top, fill: make(q, N[a], top, fill)[1] * q.solid_g
    while ok:                                                            # always the lightest one left; if it fails here, one more wall
        mass, a, top, fill = min(ok, key=lambda o: o[0]); ok.remove((mass, a, top, fill))
        got = test(q, N[a], top, fill); seen = max(seen, got)
        if got >= fos:
            return dict(walls=N[a], infill=fill, top_mm=round(top or N[a] * LINE_MM, 2), mass_g=round(mass, 1), safety=round(got, 2)), seen
        if a + 1 < len(N) and make(q, N[a + 1], top, fill)[1] < .9:
            ok.append((weigh(a + 1, top, fill), a + 1, top, fill))
    return None, seen


def strongest_plain(q, big, mass, log=print):
    """The strongest ordinary print of exactly this mass: walls, top and bottom equally thick around 5 to 50% infill, or walls with a
    1.2 mm top and bottom around 10%. The thickness is whatever makes the mass right. The best two on big cubes are confirmed on small ones."""
    from .job import _depth, _fill_from_outside, TOP_MM
    q, big = judged(q), judged(big); full, ways, best = mass / q.solid_g, [], None
    def make(p, top, fill):
        a, b = _depth(p.part, (0, 1)), _depth(p.part, (2,)); base = np.clip(TOP_MM / p.h - b + 1, 0, 1) * p.part if top else np.minimum(1, p.thin) * p.skin
        if base.sum() > (full - fill) / (1 - fill) * p.part.sum():                    # no plastic left for more than the thinnest shell
            return None
        s, t, fill = _fill_from_outside(p.part, a if top else _depth(p.part, (0, 1, 2)), base, full, fill); return s, t * p.h, fill
    skin = float((np.minimum(1, q.thin) * q.skin).sum() / q.part.sum()); most = (full - skin) / (1 - skin) - 1e-6      # infill left inside the thinnest shell
    for top, fill in [(False, f) for f in sorted({min(f, most) for f in (.05, .10, .15, .20, .30, .40, .50)})] + [(True, .10)]:
        m = make(big, top, fill)
        if m:
            ways.append((carries(big, m[0], m[2], .006), top, fill)); log(f'rival: {fill:.0%} infill at {mass:.1f} g gives a safety factor of {ways[-1][0]:.1f}')
    for _, top, fill in sorted(ways, reverse=True)[:2]:
        m = make(q, top, fill)
        if m:
            got = carries(q, m[0], m[2]); log(f'rival: {m[1]:.1f} mm walls, {fill:.0%} infill at {mass:.1f} g gives a safety factor of {got:.1f}')
            if best is None or got > best['safety']:
                best = dict(recipe=f"{max(m[1], .9):.1f} mm {'walls, 1.2 mm top and bottom' if top else 'walls, top and bottom'}, {fill:.0%} infill", mass_g=round(mass, 1), safety=round(got, 2))
    return best
