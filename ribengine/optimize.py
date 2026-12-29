"""Rib growth: density optimisation with a locked skin.

design x -> smoothing filter -> projection to solid/void -> self-support filter -> density
Constraints: total interior material, and Wu et al.'s local volume limit (arXiv 1608.04366).
"""
import numpy as np

P_STIFF, E_MIN, P_LOCAL, Q_STRESS, P_STRESS = 3.0, 1e-4, 16, 0.5, 8


def ball_average(mask, radius):
    """Returns (avg, avg_transpose): weighted average over a ball, counting only `mask` voxels."""
    r = int(np.floor(radius + 1e-9))
    sh = [n + 2 * r for n in mask.shape]
    ker = np.zeros(sh)
    cone = radius < 4                                   # small = smoothing filter, large = local volume
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            for k in range(-r, r + 1):
                d = np.sqrt(i * i + j * j + k * k)
                if d <= radius:
                    ker[i, j, k] = max(radius - d, 0) if cone else 1
    kf = np.fft.rfftn(ker).real
    crop = tuple(slice(0, n) for n in mask.shape)

    def conv(a):
        return np.fft.irfftn(np.fft.rfftn(a, sh) * kf, sh)[crop]
    w = np.maximum(conv(mask.astype(float)), 1e-6)
    return (lambda a: conv(a * mask) / w * mask), (lambda g: conv(g * mask / w) * mask)


def project(x, beta):
    t = np.tanh(beta / 2)
    y = np.tanh(beta * (x - 0.5))
    return (t + y) / (2 * t), beta * (1 - y * y) / (2 * t)


class SelfSupport:
    """Langelaar's overhang filter: a voxel can only be as solid as the best of the five voxels
    beneath it, i.e. ribs lean at most 45 degrees. Layers build along +z."""
    P, EPS, XI0 = 40.0, 1e-4, 0.5

    def __init__(self, skin):
        self.skin = skin
        self.Q = self.P + np.log(5) / np.log(self.XI0)

    @staticmethod
    def _five(a):
        p = np.pad(a, 1)
        return p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]

    def forward(self, x):
        self.x, out = x, np.empty_like(x)
        self.s, self.root = np.ones_like(x), np.empty_like(x)
        for k in range(x.shape[2]):
            if k:
                self.s[:, :, k] = np.maximum(sum(a ** self.P for a in self._five(out[:, :, k - 1])), 1e-300) ** (1 / self.Q)
            d = x[:, :, k] - self.s[:, :, k]
            self.root[:, :, k] = np.sqrt(d * d + self.EPS)
            o = 0.5 * (x[:, :, k] + self.s[:, :, k] - self.root[:, :, k] + np.sqrt(self.EPS))
            out[:, :, k] = np.where(self.skin[:, :, k], x[:, :, k], np.clip(o, 0, 1))
        self.out = out
        return out

    def backward(self, g):
        g, gx = g.copy(), np.empty_like(g)
        for k in range(g.shape[2] - 1, -1, -1):
            r = (self.x[:, :, k] - self.s[:, :, k]) / self.root[:, :, k]
            free = ~self.skin[:, :, k]
            gx[:, :, k] = np.where(free, g[:, :, k] * 0.5 * (1 - r), g[:, :, k])
            if k:
                gs = g[:, :, k] * 0.5 * (1 + r) * free
                S = self.s[:, :, k] ** self.Q
                c = gs * np.where(S > 1e-250, S ** (1 / self.Q - 1), 0) * self.P / self.Q
                g[:, :, k - 1] += sum(self._five(c)) * self.out[:, :, k - 1] ** (self.P - 1)
        return gx


class MMA:
    """Method of moving asymptotes (Svanberg) for a few constraints, solved in the dual."""

    def __init__(self, n, move=0.2):
        self.move, self.x1, self.x2 = move, None, None
        self.L = self.U = None
        self.lam = None

    def update(self, x, df, g, dg):
        if self.x2 is None:
            s = np.full_like(x, 0.5)
        else:
            z = (x - self.x1) * (self.x1 - self.x2)
            s = np.clip((self.x1 - self.L) * np.where(z < 0, 0.7, np.where(z > 0, 1.2, 1.0)), 0.02, 1.0)
        self.L, self.U = x - s, x + s
        lo = np.maximum(np.maximum(0, x - self.move), self.L + 0.1 * s)
        hi = np.minimum(np.minimum(1, x + self.move), self.U - 0.1 * s)
        a, b = self.U - x, x - self.L

        def pq(d, reg):
            return a * a * (1.001 * np.maximum(d, 0) + 0.001 * np.maximum(-d, 0) + reg), \
                   b * b * (0.001 * np.maximum(d, 0) + 1.001 * np.maximum(-d, 0) + reg)
        p0, q0 = pq(df, 1e-5 * np.abs(df).mean() + 1e-12)
        pc = [pq(d, 1e-9) for d in dg]
        rhs = [float((p / a + q / b).sum()) - gi for (p, q), gi in zip(pc, g)]
        m = len(g)
        lam = np.zeros(m) if self.lam is None else self.lam.copy()

        def primal(l):
            sp = np.sqrt(p0 + sum(li * p for li, (p, _) in zip(l, pc)))
            sq = np.sqrt(q0 + sum(li * q for li, (_, q) in zip(l, pc)))
            return np.clip((sp * self.L + sq * self.U) / (sp + sq), lo, hi)

        def viol(i, l):
            y = primal(l)
            return float((pc[i][0] / (self.U - y) + pc[i][1] / (y - self.L)).sum()) - rhs[i]
        for _ in range(8 if m > 1 else 1):
            old = lam.copy()
            for i in range(m):
                t = lam.copy()
                t[i] = 0
                if viol(i, t) <= 0:
                    lam[i] = 0
                    continue
                up = max(lam[i], 1e-6)
                t[i] = up
                while viol(i, t) > 0 and up < 1e9:
                    up *= 8
                    t[i] = up
                dn = 0 if up <= 1e-6 else up / 8
                if dn:
                    t[i] = dn
                    if viol(i, t) <= 0:
                        dn, up = 0, dn
                for _ in range(22):
                    t[i] = (dn + up) / 2
                    if viol(i, t) > 0:
                        dn = t[i]
                    else:
                        up = t[i]
                lam[i] = up
            if np.allclose(lam, old, rtol=1e-3):
                break
        self.lam = lam
        self.x2, self.x1 = self.x1, x.copy()
        return primal(lam)


def failure_terms(sig, mat):
    """Failure index f and d(f^2/2)/dsig for stresses (6, n).
    f^2 = (von Mises / in-plane strength)^2 + (layer pull-apart)^2 + (layer shear)^2."""
    x, y, z, yz, xz, xy = sig
    a, b, c = 1 / mat['strength_xy'] ** 2, 1 / mat['strength_z'] ** 2, 1 / mat['shear_z'] ** 2
    zt = np.maximum(z, 0)
    vm2 = x * x + y * y + z * z - x * y - y * z - x * z + 3 * (yz * yz + xz * xz + xy * xy)
    f2 = a * vm2 + b * zt * zt + c * (yz * yz + xz * xz)
    g = np.array([a * (x - (y + z) / 2), a * (y - (x + z) / 2), a * (z - (x + y) / 2) + b * zt,
                  (3 * a + c) * yz, (3 * a + c) * xz, 3 * a * xy])
    return np.sqrt(np.maximum(f2, 0)), g


class Problem:
    """Physics + filters. `loads` are (3,nodes) force fields; `weights` scale their compliance."""

    def __init__(self, solver, DB, E0, mat, inner, loads, weights, strength_loads, ignore,
                 rib_radius, local_radius, local_limit, max_fraction, selfsupport=True, wall=None,
                 outer=None, least=0.0):
        self.s, self.DB, self.E0, self.mat = solver, DB, E0, mat
        self.inner, self.loads, self.w = inner, loads, weights
        self.outer = np.zeros_like(inner) if outer is None else outer
        self.least = least * np.ones(inner.shape)        # the skin: how full the outer layer must be
        self.strength_loads, self.count = strength_loads, inner & ~ignore
        self.filt, self.filtT = ball_average(inner & ~self.outer, rib_radius)
        self.local = None
        if local_radius:
            self.local, self.localT = ball_average(inner, max(local_radius, 4))
        self.alpha, self.vmax, self.n = local_limit, max_fraction, inner.sum()
        # wall: the outer two layers of voxels. There a density of 0.4 means "0.4 voxel thick", which is printable, so it is
        # not pushed to all or nothing, stays linear in stiffness, and may hang under the roof.
        self.wall = np.zeros_like(inner) if wall is None else wall
        self.over = SelfSupport(self.wall) if selfsupport else None
        self.tough = False                               # aim for energy before the first crack instead of strength
        self.push = 0.8                                  # share of the strength goal when growing for strength
        self.wall_max = None                             # voxels of plastic the walls may take; the rest is kept for ribs
        self.u = [None] * len(loads)
        self.adj = [None] * len(loads)
        self.c0 = self.f0 = self.t0 = None
        self.floor, self.w0 = {}, list(weights)          # floor: {load: largest flex allowed}
        self.p, self.emin = P_STIFF, E_MIN              # emin: stiffness left between ribs (baseline infill)

    def walls(self, x):
        """The second layer only counts where the outer one is full: walls grow inward without a gap."""
        a, n = np.pad(x * self.outer, 1), np.pad(self.outer.astype(float), 1)
        six = lambda p: p[:-2, 1:-1, 1:-1] + p[2:, 1:-1, 1:-1] + p[1:-1, :-2, 1:-1] + p[1:-1, 2:, 1:-1] + p[1:-1, 1:-1, :-2] + p[1:-1, 1:-1, 2:]
        self.gate = np.where(self.outer, 1.0, np.clip((six(a) / np.maximum(six(n), 1) - 0.9) / 0.1, 0, 1)) * self.wall
        return x * self.gate

    def smooth(self, x):
        return np.where(self.wall, self.walls(x), self.filt(x))

    def density(self, x, beta):
        y, self.dy = project(self.filt(x), beta)
        y = np.where(self.wall, self.walls(x), y * self.inner)
        return self.over.forward(y) if self.over else y

    def chain(self, g):
        if self.over:
            g = self.over.backward(g * self.inner)
        return self.filtT(g * self.dy * (self.inner & ~self.wall)) + g * self.gate

    def modulus(self, rho):
        p, emin = self.p, self.emin
        return self.E0 * np.where(self.inner, emin + (1 - emin) * np.where(self.wall, rho, rho ** p), 0.0)

    def constraints(self, rho):
        g = [float((rho * self.inner).sum() / (self.n * self.vmax)) - 1]
        d = [self.inner / (self.n * self.vmax)]
        if self.wall_max:
            g.append(float((rho * self.wall).sum() / self.wall_max) - 1)
            d.append(self.wall / self.wall_max)
        if self.local:
            a = self.local(rho)
            m = float((a[self.inner] ** P_LOCAL).mean())
            g.append(m ** (1 / P_LOCAL) / self.alpha - 1)
            d.append(self.localT(m ** (1 / P_LOCAL - 1) * a ** (P_LOCAL - 1) / self.n) / self.alpha)
        return g, d

    def enforce_floor(self):
        """Raise the weight of any load that is softer than its floor; relax it again once it is met."""
        for i, limit in self.floor.items():
            self.w[i] = float(np.clip(self.w[i] * np.clip(self.flexes[i] / limit, 0.7, 1.5) ** 2, self.w0[i], 1e3 * self.w0[i]))

    def objective(self, rho, strength=0.0, tol=1e-3):
        """Returns value, d/drho. strength in [0,1] blends stiffness -> strength."""
        from .fem import gather
        shape, sl = rho.shape, self.s.sl[0]
        self.s.set_E(self.modulus(rho))
        c, U = [], []
        self.u = self.s.solve_many(self.loads, None if self.u[0] is None else self.u, tol)
        self.flexes = [float((f * u).sum()) for f, u in zip(self.loads, self.u)]
        for i, u in enumerate(self.u):
            U.append(gather(u, sl) if strength > 0 else None)
            c.append(self.w[i] * self.flexes[i])
        energy = self.s.energies(self.u, self.w)
        if strength > 0 and self.tough:                  # flex of the user's loads only
            mine = [1.0 if i in self.strength_loads else 0.0 for i in range(len(self.u))]
            flex, eflex = sum(f for f, k in zip(self.flexes, mine) if k), self.s.energies(self.u, mine)
        dE = self.E0 * (1 - self.emin) * np.where(self.wall, 1.0, self.p * rho ** (self.p - 1)).reshape(-1)
        self.compliances = c
        self.c0 = self.c0 or sum(c)
        val, grad = sum(c) / self.c0, -dE * energy / self.c0
        if strength > 0:
            r = np.maximum(rho.reshape(-1), 1e-3)
            cnt = self.count.reshape(-1)
            sigs, fs, gs = [], [], []
            for i in self.strength_loads:
                sig = (self.DB @ U[i].T) * (self.E0 * r ** Q_STRESS)
                f, g = failure_terms(sig, self.mat)
                sigs.append(sig); fs.append(np.where(cnt, f, 0)); gs.append(g)
            top = max(f.max() for f in fs)
            S = sum(((f / top) ** P_STRESS).sum() for f in fs)
            phi = top * S ** (1 / P_STRESS)
            self.f0 = self.f0 or phi
            gphi = np.zeros(rho.size)
            for j, i in enumerate(self.strength_loads):
                dsig = gs[j] * ((fs[j] / top) ** (P_STRESS - 2) * S ** (1 / P_STRESS - 1) / top)
                gphi += Q_STRESS / r * (dsig * sigs[j]).sum(0)
                from .fem import scatter
                rhs = scatter((self.DB.T @ (dsig * (self.E0 * r ** Q_STRESS))).T, shape, sl)
                lam = self.adj[i] = self.s.solve(-rhs, self.adj[i], tol)
                gphi += dE * np.einsum('ij,ij->i', gather(lam, sl) @ self.s.KE64, U[i])
            if self.tough:                               # energy before the first crack ~ flex / peak stress^2; minimise the inverse
                t = phi * phi / flex
                self.t0 = self.t0 or t
                val = (1 - strength) * val + strength * t / self.t0
                grad = (1 - strength) * grad + strength * t / self.t0 * (2 * gphi / phi + dE * eflex / flex)
            else:
                val = (1 - strength) * val + strength * phi / self.f0
                grad = (1 - strength) * grad + strength * gphi / self.f0
        return val, grad.reshape(shape)


def balance(prob, x, g, beta, move):
    """One step of 'move plastic from where it works least to where it works hardest' (optimality criteria).
    The exchange rate is found by building each candidate for real, so the budget is met on every step."""
    m = prob.inner
    dv = np.maximum(prob.chain(m.astype(float)), 1e-9)
    use = np.maximum(-g, 0) / dv
    use = np.where(m, use, 0)
    lo = np.maximum(x - move, prob.least)
    hi = np.maximum(np.minimum(x + move, 1.0), lo)
    base = np.maximum(x, 0.02)                           # empty voxels must be able to come back

    def make(l):
        return np.where(m, np.clip(base * np.sqrt(use / l), lo, hi), 0.0)
    a, b = 1e-6 * use.max() + 1e-300, 1e3 * use.max() + 1e-300
    for _ in range(18):
        l = np.sqrt(a * b)
        if (prob.density(make(l), beta) * m).sum() > prob.n * prob.vmax:
            a = l
        else:
            b = l
    return make(b)


def cut_to_solid(rho, inner, skin, target, selfsupport=True, wall=None, least=0.0):
    """Final yes/no design with `target` interior voxels, every one held up from below.
    `rho` must be the smooth filtered field; a projected one has ties at 1.0 and cannot be trimmed.
    With `wall`, those voxels keep their fraction (extra skin thickness) and a float field is returned."""
    if wall is not None:
        w = np.where(wall, rho, 0.0)
        base = np.where(wall, least, 0.0)                # thin the walls if they alone are too heavy, but never the skin
        w = np.maximum(w, base)
        w = base + (w - base) * min(1.0, max(target - base.sum(), 0) / max((w - base).sum(), 1e-9))
        ribs = cut_to_solid(np.where(wall, 0, rho), inner & ~wall, skin | wall, target - w.sum(), selfsupport)
        return np.where(wall, w, ribs.astype(float))
    def make(t):
        s = skin | (inner & (rho > t))
        if selfsupport:
            for k in range(1, s.shape[2]):
                b = np.pad(s[:, :, k - 1], 1)
                s[:, :, k] &= skin[:, :, k] | b[1:-1, 1:-1] | b[:-2, 1:-1] | b[2:, 1:-1] | b[1:-1, :-2] | b[1:-1, 2:]
        return s
    lo, hi = 0.0, 1.0
    for _ in range(30):
        t = (lo + hi) / 2
        if (make(t) & inner).sum() > target:
            lo = t
        else:
            hi = t
    return make(hi)


def run(prob, iters=45, goal='stiffness', log=print, ramp=True, x0=None, skip=None, update='mma', move=0.15):
    """x0: optional starting layout; the schedule then skips the exploratory first 40%."""
    x = np.maximum(np.where(prob.inner, prob.vmax, 0.0) if x0 is None else x0.astype(float), prob.least)
    skip = (0.0 if x0 is None else 0.4) if skip is None else skip
    mma, betas = MMA(x.size), [1, 2, 4, 8, 16, 32]
    if prob.local and x0 is None:                        # break symmetry so fine ribs can form
        x = np.where(prob.inner, np.clip(x + 0.02 * np.random.default_rng(0).standard_normal(x.shape), 0, 1), 0)
    for it in range(iters):
        ph = skip + (1 - skip) * it / iters
        beta = betas[min(int(ph * 7), 5)]
        st = 0.0 if goal == 'stiffness' or ph < 0.3 else prob.push
        if ramp:                                         # start forgiving, or thin rib budgets get stuck early
            prob.p = min(P_STIFF, 1.0 + 5.0 * ph)
        rho = prob.density(x, beta)
        val, d = prob.objective(rho, st, tol=3e-3)
        if ph >= 0.3:
            prob.enforce_floor()
        g, dg = prob.constraints(rho)
        grey = float((4 * rho * (1 - rho))[prob.inner & ~prob.wall].mean())
        log(f"  step {it + 1:3d}/{iters}  objective {val:6.3f}  material {(g[0] + 1) * 100:5.1f}% of budget  "
            f"blurry {grey * 100:4.1f}%  solver its {prob.s.its}")
        m = prob.inner
        if update == 'balance':
            x = balance(prob, x, prob.chain(d), beta, move)
            continue
        new = mma.update(x[m], prob.chain(d)[m], g, [prob.chain(q)[m] for q in dg])
        x = np.zeros_like(x)
        x[m] = new
    return prob.smooth(x)                                  # smooth field: trimming it thins ribs evenly


def lightest(prob, iters, fos, check, log=print, polish=24, move=0.15, x0=None):
    """The least plastic that keeps every spot at `fos` or better.
    1. Continuation: start as even grey with no penalty and raise it slowly, so struts can form before grey is punished. The
       weight follows the safety factor, and stress only pulls on the layout when a spot comes close to the limit.
    2. Polish: work on the printable design itself, moving its surfaces. Every try is checked for real; one that is no better
       is taken back and the next is half as bold, except that a lighter one that still passes is always taken.
    The lightest try that passes is returned. With x0 (a finished design) only the polish runs."""
    x = np.maximum(np.where(prob.inner, prob.vmax, 0.0), prob.least)
    rate, last, push, low = move, None, 0.0, float(prob.least.sum() / prob.n) + 0.01
    for it in range(iters):
        ph = it / iters
        prob.p = min(P_STIFF, 1 + 2 * ph / 0.7)
        beta = [1, 2, 4, 8, 16, 32][min(int(max(ph - 0.4, 0) * 10), 5)]
        rho = prob.density(x, beta)
        _, d = prob.objective(rho, max(push, 0.01), tol=3e-3)
        peak = fos * max(float(check(prob.u[i], np.where(rho > 0.5, np.where(prob.wall, rho, 1.0), 0.0)).max()) for i in prob.strength_loads)
        if ph >= 0.3:
            prob.enforce_floor()
            push = 0.5 * push + 0.5 * prob.push * float(np.clip((peak - 0.7) / 0.3, 0, 1))
            prob.vmax = float(np.clip(prob.vmax * np.clip(peak ** 0.4, 0.94, 1.06), low, 0.9))
        if last:
            rate = float(np.clip(rate * (0.7 if peak > 1.15 * last else 1.08), 0.04, move))
        last = peak
        log(f"  step {it + 1:3d}/{iters}  objective {peak:6.3f}  material {prob.vmax * 100:5.1f}% of the part")
        x = balance(prob, x, prob.chain(d), beta, rate)
    field = prob.smooth(x) if x0 is None else x0.astype(float)
    if x0 is not None:
        prob.vmax = float(field[prob.inner].sum() / prob.n)
    prob.p, bold, best, kept = 1.0, 0.25, None, None
    n = prob.vmax * prob.n
    for it in range(polish):
        s, shift = surface_cut(prob, field, n)
        J, g = printed(prob, s, check)
        used, peak = float(s.sum()), fos * J
        merit = used * (peak ** 0.6 if peak < 1 else peak ** 2)      # about the plastic it would need at the limit; being light is no excuse
        lighter = peak <= 1 and (kept is None or used < 0.999 * kept[0])
        if lighter:
            kept = used, s
        good = best is None or merit < best[0] or lighter
        log(f"  polish {it + 1:2d}/{polish}  safety {fos / peak:6.2f}  material {used / prob.n * 100:5.1f}%  {'kept' if good else 'taken back'}")
        if good:
            best, bold = (merit, field, used, peak, g, shift), min(1.3 * bold, 0.25)
        else:
            bold *= 0.5
            if bold < 0.004:
                break
        _, field, used, peak, g, shift = best
        edge = np.abs(field + shift - 0.5) < 0.3
        gain = np.where(prob.wall, -g, prob.filt(-g))
        ref = max(float(np.median(gain[edge & prob.inner])), 1e-12 * float(np.abs(gain).max()))
        turn = np.where(gain > 0, np.clip(0.5 * np.log(np.maximum(gain, 1e-300) / ref), -1, 1), -1.0)
        field = np.where(prob.inner, np.clip(field + shift + bold * np.where(prob.wall, turn, prob.filt(turn)), -0.5, 1.5), 0.0)
        cut = np.clip((1.02 * peak) ** 0.5, 0.92, 1.08)
        n = float(np.clip(used * cut ** (max(bold / 0.25, 0.2) if peak > 0.97 else max(bold / 0.25, 0.15)), prob.least.sum() + 1, 0.95 * prob.n))
    s = best[1]
    for _ in range(6):                                   # nothing passed yet: more of the best one until it does
        if kept:
            break
        n = min(max(n, best[2]) * 1.05, 0.97 * prob.n)
        t, _ = surface_cut(prob, best[1], n)
        prob.s.set_E(prob.modulus(t))
        prob.u = prob.s.solve_many(prob.loads, prob.u, 1e-3)
        s, peak = t, fos * max(float(check(prob.u[i], t).max()) for i in prob.strength_loads)
        log(f"  polish more   safety {fos / peak:6.2f}  material {t.sum() / prob.n * 100:5.1f}%")
        if peak <= 1:
            kept = float(t.sum()), t
    return kept[1] if kept else s


def surface_cut(prob, field, target):
    """The printable design with `target` voxels of plastic whose surface follows the field. Returns it and the shift used."""
    core = prob.inner & ~prob.wall

    def make(t):
        w = np.clip(field + t, 0, 1) * prob.wall
        w = np.maximum(prob.walls(np.maximum(w, prob.least)), prob.least)
        s = core & (field + t > 0.5)
        if prob.over:
            for k in range(1, s.shape[2]):
                b = np.pad(s[:, :, k - 1] | prob.wall[:, :, k - 1], 1)
                s[:, :, k] &= b[1:-1, 1:-1] | b[:-2, 1:-1] | b[2:, 1:-1] | b[1:-1, :-2] | b[1:-1, 2:]
        return np.where(prob.wall, w, s.astype(float))
    lo, hi = -2.0, 2.0
    for _ in range(26):
        t = (lo + hi) / 2
        lo, hi = (lo, t) if make(t).sum() > target else (t, hi)
    return make(lo), lo


def printed(prob, s, check, stiff=0.3):
    """How close a printable design comes to breaking, and which way plastic helps: d(peak stress + a little bending)/d(plastic)."""
    from .fem import gather, scatter
    shape, sl = s.shape, prob.s.sl[0]
    prob.s.set_E(prob.modulus(s))
    prob.u = prob.s.solve_many(prob.loads, prob.u, 2e-3)
    prob.flexes = [float((f * u).sum()) for f, u in zip(prob.loads, prob.u)]
    dE = prob.E0 * (1 - prob.emin)
    bend = sum(w * f for w, f in zip(prob.w, prob.flexes))
    grad = -stiff * dE * prob.s.energies(prob.u, prob.w) / bend
    fs = [check(prob.u[i], s) for i in prob.strength_loads]
    top = max(f.max() for f in fs)
    S = sum(((f / top) ** 12).sum() for f in fs)
    for f, i in zip(fs, prob.strength_loads):
        U = gather(prob.u[i], sl)
        plain, g = failure_terms((prob.DB @ U.T) * prob.E0, prob.mat)
        k = np.where(f > 0, f / np.maximum(plain, 1e-12), 0)            # what the check makes of this voxel, held constant
        dsig = g / np.maximum(plain, 1e-12) * k * (f / top) ** 11 / S / top
        lam = prob.s.solve(-scatter((prob.DB.T @ (dsig * prob.E0)).T, shape, sl), None, 1e-2)
        grad += dE * np.einsum('ij,ij->i', gather(lam, sl) @ prob.s.KE64, U)
    return top, grad.reshape(shape)
