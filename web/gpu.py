"""ribengine's solver with the heavy work on the graphics chip (web/gpu.mjs). Only runs inside a browser."""
import numpy as np
from pyodide.ffi import JsException, run_sync, to_js
from ribengine import fem, homog

LINK = None                                              # set by worker.mjs: makes a gpu.mjs Solver
STATS = dict(solves=0, steps=0)


def _f32(a):
    return to_js(np.ascontiguousarray(a, np.float32).ravel())


class Elasticity(fem.Elasticity):
    def __init__(self, shape_e, KE, free, levels, **k):
        super().__init__(shape_e, KE, free, levels, **k)
        self.gpu = LINK(to_js([list(map(int, s)) for s in self.shapes]), _f32(KE), _f32(self.G), _f32(free)) if levels else None
        self.ready = self.bendy = False

    def set_E(self, E):
        if not self.gpu:
            return super().set_E(E)
        self.E64, self.cpu = E.reshape(-1).astype(float), False
        if not self.ready:                               # elements next to fixed nodes need their own coarse stiffness
            self.ready = True
            near = self.E64[self.bc_el] > 0
            el, bm = self.bc_el[near], self.bc_m[near]
            ijk = np.array(np.unravel_index(el, self.shapes[0]))
            par = np.ravel_multi_index(tuple(ijk // 2), self.shapes[1])
            o = np.argsort(par, kind='stable')
            el, bm, par, ijk = el[o], bm[o], par[o], ijk[:, o]
            ch = (ijk[0] % 2) * 4 + (ijk[1] % 2) * 2 + ijk[2] % 2
            dK = (bm[:, :, None] * bm[:, None, :] - 1) * self.KE64
            B = fem._T[ch].transpose(0, 2, 1) @ dK @ fem._T[ch]
            u, first, n = np.unique(par, return_index=True, return_counts=True)
            i32 = lambda a: to_js(np.ascontiguousarray(a, np.int32).ravel())
            self.gpu.setBC(i32(np.stack([u, first, first + n], 1)), i32(el), _f32(B))
        run_sync(self.gpu.setE(_f32(self.E64), 1e-7 * float(self.E64.max() * self.KE64[0, 0])))

    def solve_many(self, fs, u0s=None, tol=1e-5, itmax=200):
        if not self.gpu:
            return super().solve_many(fs, u0s, tol, itmax)
        for again in () if self.cpu else (False, True):  # once the chip failed for this design, do not ask it again
            if again:                                    # the smoother's step was too bold for this design: measure it again from scratch
                run_sync(self.gpu.setE(_f32(self.E64), 1e-7 * float(self.E64.max() * self.KE64[0, 0]), True))
            try:
                if tol > 2e-4 and not self.bendy and not again:
                    return self._chip(fs, u0s, tol, itmax)
                out = self._refine(fs, u0s, tol)
                self.bendy = self.bendy or tol > 2e-4    # this part needs the double-precision check every time
                return out
            except (RuntimeError, JsException):
                pass
        if not self.cpu:                                 # slow but sure
            super().set_E(self.E64)
            self.cpu = True
        self.size = None
        return super().solve_many(fs, u0s, tol, itmax)

    def _refine(self, fs, u0s, tol):
        # final checks: the chip rounds to 7 digits, so the error is measured in double precision and solved for again
        fs = [f * self.free64 for f in fs]
        us, was = [u * self.free64 for u in u0s] if u0s and tol > 2e-4 else self._chip(fs, u0s, 1e-3, 100, False), np.inf
        for _ in range(12):
            rs = [f - self.apply64(u) for f, u in zip(fs, us)]
            err = max(np.linalg.norm(q) / np.linalg.norm(f) for q, f in zip(rs, fs))
            if err < (tol if tol > 2e-4 else tol / 2) or err > 0.8 * was:
                break
            was, best = err, us
            us = [u + d for u, d in zip(us, self._chip(rs, None, 3e-2, 60, False))]
        self.size = None
        STATS['error'] = max(STATS.get('error', 0), min(err, was))
        if err > was:
            us, err = best, was
        if err > 5 * tol:
            raise RuntimeError(f'solver did not converge: residual {err:.1e}')
        return us

    def _chip(self, fs, u0s, tol, itmax, strict=True):
        out, self.its = [], 0
        u0s = u0s or [None] * len(fs)
        for a in range(0, len(fs), 4):
            f = np.stack([x * self.free64 for x in fs[a:a + 4]], -1)
            k = f.shape[-1]
            size = np.maximum(np.sqrt((f ** 2).sum((0, 1, 2, 3))), 1e-300)
            pack = lambda x: _f32(np.pad(x / size, ((0, 0),) * 4 + ((0, 4 - k),)))
            start = None if u0s[a] is None else pack(np.stack(u0s[a:a + 4], -1) * self.free64[..., None])
            x, its, err = run_sync(self.gpu.solve(pack(f), start, float(tol), int(itmax)))
            err = err.to_py()[:k]
            if strict and max(err) > max(20 * tol, 5e-3):
                raise RuntimeError(f'solver did not converge: residual {max(err):.1e} after {its} iterations')
            self.its = max(self.its, its); STATS['solves'] += 1; STATS['steps'] += its
            x = np.frombuffer(x.to_py(), np.float32).reshape(f.shape[:-1] + (4,))
            out += [x[..., i].astype(float) * size[i] for i in range(k)]
        self.size = size if len(fs) <= 4 else None       # the chip still holds this batch: energies() can use it
        return out

    def _solve(self, f, u0, tol, itmax):
        if not self.gpu or self.cpu:
            return super()._solve(f, u0, tol, itmax)
        return self.solve_many([f], None if u0 is None else [u0], tol, itmax)[0], self.its

    def energies(self, us, w):
        if not self.gpu or self.size is None:
            return super().energies(us, w)
        w = np.asarray(w) * self.size ** 2
        return np.frombuffer(run_sync(self.gpu.energies(to_js([float(v) for v in np.pad(w, (0, 4 - len(w)))]))).to_py(), np.float32).astype(float)


class Directional(homog.Directional):
    """The solver for homogenized patterns. Falls back to the slow way if the chip refuses."""
    _chip = Elasticity._chip

    def __init__(self, shape_e, h, free, levels, **k):
        super().__init__(shape_e, h, free, levels, **k)
        self.gpu, self.size = None, None
        if levels:
            try:
                self.gpu = LINK(to_js([list(map(int, s)) for s in self.shapes]), _f32(self.KE), _f32(self.G), _f32(free), _f32(self.basis))
            except JsException:
                pass

    def set_E(self, C):                                  # a second try on the slow path
        super().set_C(C)

    def set_C(self, C):
        self.C, self.cpu = C, not self.gpu
        if self.cpu:
            super().set_C(C)
        else:
            run_sync(self.gpu.setE(_f32(C), 1e-7 * float(C[:, 0, 0].max()) * self.h))

    def solve_many(self, fs, u0s=None, tol=1e-3, itmax=300):
        for again in (False, True):
            if self.cpu:
                break
            try:
                if again:
                    run_sync(self.gpu.setE(_f32(self.C), 1e-7 * float(self.C[:, 0, 0].max()) * self.h, True))
                return self._chip(fs, u0s, tol, itmax)
            except (RuntimeError, JsException):
                pass
        if not self.cpu:                                 # slow but sure
            super().set_C(self.C)
            self.cpu = True
        return super().solve_many(fs, u0s, tol, itmax)
