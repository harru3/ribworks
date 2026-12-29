"""3D linear elasticity on a voxel grid: matrix-free, multigrid-preconditioned CG.

Units: mm, N, MPa. Element arrays are (nx,ny,nz); node arrays are (3,nx+1,ny+1,nz+1).
Element stiffness is E[e] * KE, where KE is built for a reference modulus of 1.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def d_matrix(nu=0.35, ez=1.0, gz=None):
    """Normalised stiffness (in-plane E = 1). ez, gz: build-direction moduli relative to in-plane E.
    Voigt order xx yy zz yz xz xy."""
    g = 1 / (2 * (1 + nu))
    gz = g * ez if gz is None else gz
    S = np.zeros((6, 6))
    S[0, 0] = S[1, 1] = 1
    S[2, 2] = 1 / ez
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = S[1, 2] = S[2, 1] = -nu
    S[3, 3] = S[4, 4] = 1 / gz
    S[5, 5] = 1 / g
    return np.linalg.inv(S)


def _grad_to_B(dN):
    """dN: (3, m) gradients -> (6, 3m) strain matrix."""
    m = dN.shape[1]
    B = np.zeros((6, 3 * m))
    for r, (d, ax) in enumerate(((0, 0), (1, 1), (2, 2))):
        B[r, d::3] = dN[ax]
    B[3, 1::3], B[3, 2::3] = dN[2], dN[1]
    B[4, 0::3], B[4, 2::3] = dN[2], dN[0]
    B[5, 0::3], B[5, 1::3] = dN[1], dN[0]
    return B


def shape(x):
    return np.prod(np.where(CORNERS == 1, x, 1 - np.asarray(x)), axis=1)


def shape_grad(x):
    f = np.where(CORNERS == 1, x, 1 - np.asarray(x))
    s = np.where(CORNERS == 1, 1.0, -1.0)
    return np.array([s[:, a] * np.prod(np.delete(f, a, axis=1), axis=1) for a in range(3)])


def element_stiffness(D, h):
    """8-node brick with incompatible bending modes condensed out, so walls that are only
    one voxel thick still bend correctly."""
    g = 0.5 / np.sqrt(3)
    Kuu, Kua, Kaa = np.zeros((24, 24)), np.zeros((24, 9)), np.zeros((9, 9))
    for i in (0.5 - g, 0.5 + g):
        for j in (0.5 - g, 0.5 + g):
            for k in (0.5 - g, 0.5 + g):
                B = _grad_to_B(shape_grad((i, j, k)))
                A = _grad_to_B(np.diag([-4 * (2 * t - 1) for t in (i, j, k)]))
                Kuu += B.T @ D @ B / 8
                Kua += B.T @ D @ A / 8
                Kaa += A.T @ D @ A / 8
    return h * (Kuu - Kua @ np.linalg.solve(Kaa, Kua.T))


def centroid_B(h):
    return _grad_to_B(shape_grad((0.5, 0.5, 0.5))) / h


_T = np.array([np.kron(np.array([shape((c + n) / 2) for n in CORNERS]), np.eye(3)) for c in CORNERS])


def _nslices(shape_e):
    return [tuple(slice(c[a], c[a] + shape_e[a]) for a in range(3)) for c in CORNERS]


def gather(u, sl):
    """Node field -> (n_elements, 24)."""
    return np.concatenate([u[(slice(None),) + s].reshape(3, -1) for s in sl]).T


def scatter(fe, shape_e, sl):
    out = np.zeros((3,) + tuple(n + 1 for n in shape_e), fe.dtype)
    for a, s in enumerate(sl):
        out[(slice(None),) + s] += fe[:, 3 * a:3 * a + 3].T.reshape((3,) + tuple(shape_e))
    return out


_CORES = int(os.environ.get('RIBENGINE_THREADS', 0)) or max(1, min(16, (os.cpu_count() or 2) - 2))
_POOL = ThreadPoolExecutor(_CORES)                      # slabs of one operator
_LOADS = ThreadPoolExecutor(min(6, _CORES))             # load cases solved side by side (separate pool: no deadlock)
_SLAB = 8


def _apply_slabs(u, shape_e, local):
    """Sum of element forces; local(ue, a, b) maps (24, n) displacements of slabs a..b to forces."""
    nx, ny, nz = shape_e

    def work(a):
        n = min(_SLAB, nx - a)
        e = np.empty((24, n, ny, nz), u.dtype)
        for c, (i, j, k) in enumerate(CORNERS):
            e[3 * c:3 * c + 3] = u[:, a + i:a + i + n, j:j + ny, k:k + nz]
        f = local(e.reshape(24, -1), a, a + n).reshape(e.shape)
        o = np.zeros((3, n + 1, ny + 1, nz + 1), u.dtype)
        for c, (i, j, k) in enumerate(CORNERS):
            o[:, i:i + n, j:j + ny, k:k + nz] += f[3 * c:3 * c + 3]
        return a, o

    out = np.zeros_like(u)
    for a, o in _POOL.map(work, range(0, nx, _SLAB)):
        out[:, a:a + o.shape[1]] += o
    return out


def _prolong(c):
    for ax in (1, 2, 3):
        c = np.moveaxis(c, ax, 0)
        f = np.empty((2 * c.shape[0] - 1,) + c.shape[1:], c.dtype)
        f[::2] = c
        f[1::2] = 0.5 * (c[:-1] + c[1:])
        c = np.moveaxis(f, 0, ax)
    return c


def _restrict(f):
    for ax in (1, 2, 3):
        f = np.moveaxis(f, ax, 0)
        c = f[::2].copy()
        c[:-1] += 0.5 * f[1::2]
        c[1:] += 0.5 * f[1::2]
        f = np.moveaxis(c, 0, ax)
    return f


def spd_inverse(A):
    """Inverse of a symmetric positive definite matrix by block elimination. All the work is matrix
    products, which are ~10x faster here than LAPACK's inverse."""
    n = len(A)
    if n <= 48:
        return np.linalg.inv(A)
    k = n // 2
    P = spd_inverse(A[:k, :k])
    B = P @ A[:k, k:]
    S = spd_inverse(A[k:, k:] - A[k:, :k] @ B)
    C = B @ S
    return np.block([[P + C @ B.T, -C], [-C.T, S]])


def pad_shape(shape_e, max_coarse_dof=1800):
    """Smallest grid >= shape_e that can be halved until the coarsest level is cheap to invert."""
    lv = 0
    while True:
        p = [-(-n // 2 ** lv) for n in shape_e]
        if 3 * np.prod([n + 1 for n in p]) <= max_coarse_dof or min(p) <= 1:
            return tuple(n * 2 ** lv for n in p), lv
        lv += 1


class Elasticity:
    careful = 0                                          # extra rounds when measuring the smoother's step
    ridge = 1e-7                                         # extra stiffness on the coarsest grid. A long thin part needs more: its inverse does not fit in 7 digits

    """Reusable solver. Call set_E(E) for a new material field, then solve(f)."""

    def __init__(self, shape_e, KE, free, levels, sweeps=2, dtype=np.float32):
        self.dtype, self.sweeps, self.levels = dtype, sweeps, levels
        self.KE64, self.KE = KE, KE.astype(dtype)
        self.shapes = [tuple(n // 2 ** l for n in shape_e) for l in range(levels + 1)]
        self.sl = [_nslices(s) for s in self.shapes]
        self.free64 = free.astype(float)
        self.free = free.astype(dtype)
        self.G = np.einsum('cki,kl,clj->cij', _T, KE, _T)
        m = gather(self.free64, self.sl[0])
        self.bc_el = np.nonzero(m.min(1) == 0)[0]
        self.bc_m = m[self.bc_el]
        self.lam, self.eig = [None] * (levels + 1), [None] * (levels + 1)

    def apply64(self, u):
        sh = self.shapes[0]
        m = sh[1] * sh[2]
        return _apply_slabs(u, sh, lambda e, a, b: (self.KE64 @ e) * self.E64[a * m:b * m]) * self.free64

    def _A(self, l, u):
        sh = self.shapes[l]
        m = sh[1] * sh[2]
        if l == 0:
            return _apply_slabs(u, sh, lambda e, a, b: (self.KE @ e) * self.E[a * m:b * m]) * self.free
        return _apply_slabs(u, sh, lambda e, a, b: np.matmul(self.K[l][a * m:b * m], e.T[:, :, None])[:, :, 0].T)

    def set_E(self, E):
        self.E64 = E.reshape(-1).astype(float)
        self.E = self.E64.astype(self.dtype)
        self.K, self.dinv = [None], []
        for l in range(1, self.levels + 1):
            sf, sc = self.shapes[l - 1], self.shapes[l]
            if l == 1:
                e = np.stack([E.reshape(sf)[i::2, j::2, k::2].reshape(-1) for i, j, k in CORNERS], 1).astype(self.dtype)
                K = (e @ self.G.reshape(8, -1).astype(self.dtype)).reshape(-1, 24, 24)
            else:
                def child(c):
                    i, j, k = CORNERS[c]
                    kf = self.K[l - 1].reshape(sf + (24, 24))[i::2, j::2, k::2].reshape(-1, 24, 24)
                    T = _T[c].astype(self.dtype)
                    return T.T @ kf @ T
                K = sum(_POOL.map(child, range(8)))
            near = self.E64[self.bc_el] > 0          # empty space outside the part contributes nothing
            if l == 1 and near.any():                # exact Galerkin next to fixed nodes
                el, bm = self.bc_el[near], self.bc_m[near]
                ijk = np.array(np.unravel_index(el, sf))
                par = np.ravel_multi_index(tuple(ijk // 2), sc)
                ch = (ijk[0] % 2) * 4 + (ijk[1] % 2) * 2 + ijk[2] % 2
                dK = (bm[:, :, None] * bm[:, None, :] - 1) * self.KE64 * self.E64[el, None, None]
                np.add.at(K, par, np.einsum('eki,ekl,elj->eij', _T[ch], dK, _T[ch], optimize=True).astype(self.dtype))
            self.K.append(K)
        for l in range(self.levels + 1):
            if l == 0:
                de = np.diag(self.KE)[None] * self.E[:, None]
            else:
                de = np.einsum('eii->ei', self.K[l])
            d = scatter(de, self.shapes[l], self.sl[l])
            if l == 0:
                d *= self.free
            tiny = 1e-9 * d.max()
            self.dinv.append(np.where(d > tiny, 1 / np.maximum(d, tiny), 0).astype(self.dtype))
            if l < self.levels:                          # must follow the design: a value that is too low makes the solver diverge
                new = self.lam[l] is None
                v = np.random.default_rng(0).standard_normal(d.shape).astype(self.dtype) if new else self.eig[l]
                for _ in range(self.careful or (12 if new else 5)):
                    v = self.dinv[l] * self._A(l, v)
                    n = np.linalg.norm(v)
                    v /= n
                self.lam[l], self.eig[l] = 1.15 * float(n), v
        self._factor_coarse()

    def _factor_coarse(self):
        l = self.levels
        sc = self.shapes[l]
        ids = np.arange(np.prod([n + 1 for n in sc]) * 3, dtype=np.int64).reshape((3,) + tuple(n + 1 for n in sc))
        ed = gather(ids, self.sl[l])
        A = np.zeros((ids.size, ids.size))
        if l == 0:
            m = gather(self.free64, self.sl[0])
            Ke = self.E64[:, None, None] * self.KE64 * m[:, :, None] * m[:, None, :]
        else:
            Ke = self.K[l].astype(float)
        np.add.at(A, (ed[:, :, None], ed[:, None, :]), Ke)
        d = np.diag(A).copy()
        A[np.diag_indices_from(A)] += np.where(d > 1e-9 * d.max(), self.ridge * d, d.max())
        self.Ainv = spd_inverse(A).astype(self.dtype)

    def _vcycle(self, l, r):
        if l == self.levels:
            return (self.Ainv @ r.reshape(-1)).reshape(r.shape)
        # 2-step Chebyshev-weighted Jacobi, applied in reverse order afterwards (keeps it symmetric)
        hi, lo = self.lam[l], self.lam[l] / 6
        th, de = (hi + lo) / 2, (hi - lo) / 2
        w = [1 / (th + de * np.cos(np.pi * (2 * k + 1) / (2 * self.sweeps))) for k in range(self.sweeps)]
        D = self.dinv[l]
        x = self.dtype(w[0]) * D * r
        for a in w[1:]:
            x += self.dtype(a) * D * (r - self._A(l, x))
        e = _prolong(self._vcycle(l + 1, _restrict(r - self._A(l, x))))
        x += e * self.free if l == 0 else e
        for a in w[::-1]:
            x += self.dtype(a) * D * (r - self._A(l, x))
        return x

    def solve_many(self, fs, u0s=None, tol=1e-5, itmax=200):
        """Solves several load cases at the same time; each keeps its own iteration, so results match solve()."""
        go = lambda: list(_LOADS.map(lambda a: self._solve(a[0], a[1], tol, itmax), zip(fs, u0s or [None] * len(fs))))
        try:
            out = go()
        except RuntimeError:                             # the smoother's step was too bold for this design: measure it again from scratch
            self.lam, self.careful, self.ridge = [None] * len(self.lam), 60, 1e-4
            self.set_E(self.E64)
            self.careful = 0
            try:
                out = go()
            except RuntimeError:                         # last resort: 16 digits
                if self.dtype == np.float64:
                    raise
                self.dtype, self.lam = np.float64, [None] * len(self.lam)
                self.set_E(self.E64)
                out = go()
        self.its = max(i for _, i in out)
        return [u for u, _ in out]

    def energies(self, us, w):
        """Weighted sum over the loads of u.KE.u, per element: right after solve_many, with the same us."""
        return sum(wi * np.einsum('ij,ij->i', e @ self.KE64, e) for wi, e in ((wi, gather(u, self.sl[0])) for wi, u in zip(w, us)))

    def solve(self, f, u0=None, tol=1e-5, itmax=200):
        u, self.its = self._solve(f, u0, tol, itmax)
        return u

    def _solve(self, f, u0, tol, itmax):
        f = f * self.free64
        u = np.zeros_like(f) if u0 is None else u0 * self.free64
        r = f - self.apply64(u) if u0 is not None else f.copy()
        n0 = np.linalg.norm(f)
        p = rz = None
        its, best, at = 0, np.inf, 0
        while np.linalg.norm(r) > tol * n0:
            now = np.linalg.norm(r)
            if now < best:
                best, at = now, its
            if its >= itmax or its - at > 60:            # out of rounds, or no closer for a long time
                raise RuntimeError(f"solver did not converge: residual {np.linalg.norm(r)/n0:.1e} after {its} iterations")
            s = np.linalg.norm(r)
            z = self._vcycle(0, (r / s).astype(self.dtype)).astype(float) * s
            rzn = float(np.vdot(r, z))
            p = z if p is None else z + (rzn - float(np.vdot(rold, z))) / rz * p   # flexible CG
            rz, rold = rzn, r.copy()
            Ap = self.apply64(p)
            a = rz / float(np.vdot(p, Ap))
            u += a * p
            r -= a * Ap
            its += 1
        return u, its
