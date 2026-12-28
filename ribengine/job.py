"""Runs a job file: part + holds + loads + mass target -> part with generated ribs inside."""
import json
import pathlib
import time
from types import SimpleNamespace

import numpy as np

from . import export, fem, geometry as geo, optimize as opt, stresslines, viewer

# Typical printed values, NOT measured on your printer. Replace with your own test-coupon results.
MATERIALS = {
    'PLA': dict(density=1.24, E=3000., nu=0.35, z_stiffness=0.9, strength_xy=50., strength_z=28., shear_z=25.),
    'PETG': dict(density=1.27, E=1900., nu=0.38, z_stiffness=0.9, strength_xy=42., strength_z=25., shear_z=22.),
}


def touch_faces(region, tris, pts, on_part, h):
    """Surface nodes next to picked triangles: {"faces": [indices]}, optionally only within
    {"spot": {center, radius}} of the clicked point."""
    t = tris[np.asarray(region['faces'], int)]
    P, N = [], []
    for a, b, c in t:
        nrm = np.cross(b - a, c - a)
        L = np.linalg.norm(nrm)
        if L < 1e-12:
            continue
        k = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / (0.6 * h))) + 1
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
        ok = i + j <= k
        u, v = i[ok][:, None] / k, j[ok][:, None] / k
        P.append(a + u * (b - a) + v * (c - a)); N.append(np.repeat(-nrm[None] / L, ok.sum(), 0))
    P, N = np.concatenate(P), np.concatenate(N)
    if 'spot' in region:
        near = np.linalg.norm(P - np.asarray(region['spot']['center'], float), axis=1) <= region['spot']['radius']
        P, N = P[near], N[near]
    org, sh = pts[:, 0, 0, 0], np.array(on_part.shape)
    m, dirs = np.zeros_like(on_part), np.zeros_like(pts)
    base = np.rint((P - org) / h).astype(int)
    for o in np.ndindex(3, 3, 3):                        # mark part nodes within ~0.9 voxel of the picked surface
        q = base + np.array(o) - 1
        ok = ((q >= 0) & (q < sh)).all(1)
        ok[ok] &= np.linalg.norm(org + q[ok] * h - P[ok], axis=1) <= 0.9 * h
        ok[ok] &= on_part[tuple(q[ok].T)]
        m[tuple(q[ok].T)] = True
        dirs[(slice(None),) + tuple(q[ok].T)] = N[ok].T
    return m, dirs


def select_nodes(region, pts, on_part, h, tris=None):
    """Node mask for picked faces (see touch_faces), {"cylinder": {axis, center, radius}}, {"cylinders": {axis, centers, radius}}
    (a bolt pattern) or {"box": {min, max}}."""
    if 'faces' in region:
        m, dirs = touch_faces(region, tris, pts, on_part, h)
        if not m.any():
            raise ValueError('a picked hole or face is too small to simulate; try the fine setting')
        return m, dirs
    if 'cylinders' in region:
        c = region['cylinders']
        each = [select_nodes({'cylinder': {**c, 'center': q}}, pts, on_part, h) for q in c['centers']]
        m, dirs = np.zeros_like(on_part), np.zeros_like(pts)
        for mi, di in each:
            dirs[:, mi] = di[:, mi]
            m |= mi
        return m, dirs
    if 'cylinder' in region:
        c = region['cylinder']
        ax = 'xyz'.index(c['axis'])
        o = [a for a in range(3) if a != ax]
        d = np.stack([pts[a] - c['center'][i] for i, a in enumerate(o)])
        m = on_part & (np.hypot(*d) < c['radius'] + 0.95 * h)
        if 'range' in c:
            m &= (pts[ax] >= c['range'][0] - 1e-6) & (pts[ax] <= c['range'][1] + 1e-6)
        dirs = np.zeros_like(pts)
        dirs[o] = d / np.maximum(np.hypot(*d), 1e-9)
    elif 'box' in region:
        lo, hi = (np.array(region['box'][k], float)[:, None, None, None] for k in ('min', 'max'))
        m, dirs = on_part & ((pts >= lo - 1e-6) & (pts <= hi + 1e-6)).all(0), None
    else:
        raise ValueError(f"unknown region type: {list(region)}")
    if not m.any():
        raise ValueError(f"this region does not touch the part: {region}")
    return m, dirs


def spread(force, mask, dirs):
    """Distributes a force over nodes. In a hole it presses only on the side it pushes toward."""
    force = np.asarray(force, float)
    w = mask.astype(float)
    if dirs is not None:
        side = np.einsum('a,axyz->xyz', force / np.linalg.norm(force), dirs)
        if (np.clip(side, 0, None) * mask).sum() > 0.05 * mask.sum():
            w = np.clip(side, 0, None) * mask
    return force[:, None, None, None] * w / w.sum()


def wrench(force, moment, mask, pts):
    """Force (N) plus moment (N mm, about the centre of the nodes) carried by a rigid bolt pattern."""
    r = pts[:, mask]
    r = r - r.mean(1, keepdims=True)
    J = (r * r).sum() * np.eye(3) - r @ r.T
    w = np.linalg.solve(J, np.asarray(moment, float))
    f = np.zeros_like(pts)
    f[:, mask] = np.asarray(force, float)[:, None] / mask.sum() + np.cross(w, r.T).T
    return f


def load_field(load, force, torque, mask, dirs, pts):
    """`acts_at`: where the force really is (e.g. the payload); its lever arm becomes a moment on the bolts."""
    if 'acts_at' not in load and not np.any(torque):
        return spread(force, mask, dirs)
    M = np.asarray(torque, float) * 1000
    if 'acts_at' in load:
        M = M + np.cross(np.asarray(load['acts_at'], float) - pts[:, mask].mean(1), force)
    return wrench(force, M, mask, pts)


def infill_ratio(vf, nu):
    """Stiffness of the best possible isotropic infill at this density (Hashin-Shtrikman bound).
    Real gyroid/grid/cubic infill is softer, so comparisons against it are conservative."""
    K, G = 1 / (3 * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    k = 4 * G * K * vf / (4 * G + 3 * K * (1 - vf))
    g = G * vf * (9 * K + 8 * G) / ((9 * K + 8 * G) + 6 * (K + 2 * G) * (1 - vf))
    return 9 * k * g / (3 * k + g)


def gyroid_ratio(vf):
    """Stiffness of real gyroid infill relative to solid, interpolated from tools/calibrate_infill.py."""
    if vf < 0.1:
        return 0.0204 * (vf / 0.1) ** 1.37
    return float(np.exp(np.interp(np.log(vf), np.log([0.1, 0.2, 0.35, 0.5, 1.0]), np.log([0.0204, 0.0528, 0.1241, 0.2241, 1.0]))))


SOLVER = fem.Elasticity                                 # web/worker.mjs swaps in the graphics-chip version
LINE_MM, BASE_FILL = 0.45, 0.10


def normal_print(part, skin, inner, fraction, h):
    """The baseline: an ordinary print of the same mass, i.e. x walls and 10% gyroid with a normal top and bottom.
    `fraction` is how full the inside is. Returns (stiffness relative to solid, solid wall voxels, wall count x)."""
    d = np.where(np.pad(part, 1), 1e9, 0.0)
    for ax in (0, 1):                                    # in-plane distance to the outside or a hole, in voxels
        d = np.moveaxis(d, ax, 0)
        i = np.arange(len(d))
        d = np.moveaxis(np.stack([(d + ((i - k) ** 2)[:, None, None]).min(0) for k in i]), 0, ax)
    d = np.sqrt(d)[1:-1, 1:-1, 1:-1]
    fill = min(BASE_FILL, fraction)                      # too light even for that: just sparser infill
    want = (fraction - fill) / (1 - fill) * inner.sum()
    level, count = np.unique(np.round(d[inner], 6), return_counts=True)
    full = np.cumsum(count)
    n = int(np.searchsorted(full, want))
    w = np.zeros(part.shape)
    d = np.round(d, 6)
    w[inner & (d < level[n])] = 1
    w[inner & (d == level[n])] = part_full = (want - (full[n] - count[n])) / count[n]   # innermost wall is partial
    depth = level[n] - 1 + part_full if want > 0 else 1
    e = np.where(inner, w + (1 - w) * gyroid_ratio(fill), skin.astype(float))
    return e, skin | (w == 1), max(1, round(depth * h / LINE_MM))


def shell_print(part, skin, inner, fraction, h, fill=0.10):
    """The rival to beat: walls, top and bottom all thickened equally around 10% gyroid, at the same mass.
    Returns (stiffness relative to solid, solid voxels, shell thickness in mm)."""
    d = np.where(np.pad(part, 1), 1e9, 0.0)
    for ax in range(3):
        d = np.moveaxis(d, ax, 0)
        i = np.arange(len(d))
        d = np.moveaxis(np.stack([(d + ((i - k) ** 2)[:, None, None]).min(0) for k in i]), 0, ax)
    d = np.round(np.sqrt(d)[1:-1, 1:-1, 1:-1], 6)
    fill = min(fill, fraction)
    want = (fraction - fill) / (1 - fill) * inner.sum()
    level, count = np.unique(d[inner], return_counts=True)
    full = np.cumsum(count)
    n = int(np.searchsorted(full, want))
    w = np.where(inner & (d < level[n]), 1.0, 0.0)
    prev = level[n - 1] if n else 1.0                    # depth already full; the next layer is partly filled
    w[inner & (d == level[n])] = part_full = (want - (full[n] - count[n])) / count[n]
    return (np.where(inner, w + (1 - w) * gyroid_ratio(fill), skin.astype(float)), skin | (w == 1),
            float((prev + part_full * (level[n] - prev)) * h) if want > 0 else h)


def longest_bridge(solid, h):
    """Rough span of the widest ceiling the printer has to bridge inside the part, in mm."""
    worst = 0
    for k in range(1, solid.shape[2]):
        roof, n = solid[:, :, k] & ~solid[:, :, k - 1], 0
        while roof.any():
            p = np.pad(roof, 1)
            roof = roof & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            if n % 2:                                    # alternate shapes, so the result is roughly round
                roof = roof & p[:-2, :-2] & p[2:, 2:] & p[:-2, 2:] & p[2:, :-2]
            n += 1
        worst = max(worst, n)
    return max(0, 2 * worst - 1) * h


def prepare(path, voxel=None, iters=None, goal=None, log=print, **override):
    """Everything up to (not including) growing ribs: voxels, skin, holds, load cases, solver."""
    path = pathlib.Path(path)
    job = json.loads(path.read_text(encoding='utf-8'))
    job.update({k: v for k, v in dict(voxel_mm=voxel, iterations=iters, goal=goal, **override).items() if v is not None})
    h, goal, cert = job.get('voxel_mm', 1.0), job.get('goal', 'stiffness'), float(job.get('load_certainty', 0.5))
    if goal not in ('stiffness', 'strength', 'toughness'):
        raise ValueError('goal must be "stiffness", "strength" or "toughness"')
    mat = {**MATERIALS[job['material']], **job.get('material_overrides', {})}
    tris = geo.read_stl(path.parent / job['part'])
    if geo.open_edges(tris):
        raise ValueError('the STL is not watertight; repair it first')
    vox, org = geo.voxelize(tris, h)
    shape, lv = fem.pad_shape(vox.shape, job.get('coarse_dof', 1800))
    part = np.zeros(shape, bool)
    part[tuple(slice(0, n) for n in vox.shape)] = vox
    inner = part.copy()
    for _ in range(max(1, round(job.get('skin_mm', 1.0) / h))):
        p, m = np.pad(inner, 1), inner.copy()
        for o in np.ndindex(3, 3, 3):
            m &= p[tuple(slice(a, a + n) for a, n in zip(o, shape))]
        inner = m
    skin = part & ~inner

    vol, dens = geo.volume(tris), mat['density'] * 1e-3
    scale = vol / (part.sum() * h ** 3)
    skin_g, solid_g = skin.sum() * h ** 3 * scale * dens, vol * dens
    target = float(job['mass_g'])
    vf = (target - skin_g) / (solid_g - skin_g)
    log(f"part {solid_g:.1f} g if solid, skin alone {skin_g:.1f} g, target {target:.1f} g -> {vf * 100:.0f}% of the inside can be ribs")
    if not 0.03 < vf < 0.95:
        raise ValueError(f'mass target must be between about {skin_g + .03 * (solid_g - skin_g):.0f} and {solid_g:.0f} g')

    # nodes, holds, loads
    idx = np.stack(np.meshgrid(*[np.arange(n + 1) for n in shape], indexing='ij')).astype(float)
    pts = org[:, None, None, None] + idx * h
    on_part = np.zeros(pts.shape[1:], bool)
    sl = fem._nslices(shape)
    for s in sl:
        on_part[s] |= part
    free, bc = np.ones_like(pts), np.zeros_like(on_part)
    free[:, ~on_part] = 0
    for r in job['fixed']:
        m, _ = select_nodes(r, pts, on_part, h, tris)
        free[:, m] = 0
        bc |= m
    u = 1 - cert
    names, loads, weights, user = [], [], [], []
    for i, l in enumerate(job['loads']):
        F, T = np.array(l.get('force_N', [0, 0, 0]), float), np.array(l.get('torque_Nm', [0, 0, 0]), float)
        m, dirs = select_nodes(l['on'], pts, on_part, h, tris)
        bc |= m
        user.append(len(loads))
        nm = l.get('name', f'load {i + 1}')
        names.append(nm); loads.append(load_field(l, F, T, m, dirs, pts)); weights.append(1.0)
        main = F if F.any() else T
        for v in np.eye(3)[np.argsort(np.abs(main))[:2]]:    # the loads you forgot to mention
            v = v - main * (v @ main) / (main @ main)
            v *= np.linalg.norm(main) / np.linalg.norm(v)
            names.append(f"{nm}, off-axis {'xyz'[np.abs(v).argmax()]}")
            loads.append(load_field(l, v, 0 * T, m, dirs, pts) if F.any() else load_field(l, F, v, m, dirs, pts))
            weights.append((0.5 * u) ** 2)
    press = np.zeros_like(pts)                           # light push over the whole skin
    pad = np.pad(part, 1)
    for ax in range(3):
        for sgn in (0, 1):
            nb = [slice(1, -1)] * 3
            nb[ax] = slice(2, None) if sgn else slice(0, -2)
            face = part & ~pad[tuple(nb)]
            for c in fem.CORNERS:
                if c[ax] == sgn:
                    press[ax][tuple(slice(o, o + n) for o, n in zip(c, shape))] += face * (-1 if sgn else 1) * h * h / 4 * 0.01
    names.append('skin push'); loads.append(press); weights.append(0.0)

    D = fem.d_matrix(mat['nu'], mat['z_stiffness'])
    solver = SOLVER(shape, fem.element_stiffness(D, h), free, lv)
    DB = D @ fem.centroid_B(h)
    near = np.zeros(shape, bool)
    for s in sl:
        near |= bc[s]
    for _ in range(2):
        p = np.pad(near, 1)
        near = near | p[:-2, 1:-1, 1:-1] | p[2:, 1:-1, 1:-1] | p[1:-1, :-2, 1:-1] | p[1:-1, 2:, 1:-1] | p[1:-1, 1:-1, :-2] | p[1:-1, 1:-1, 2:]

    def flex(E, sel, tol=1e-4, itmax=600):                          # flex error scales with tol squared
        solver.set_E(E)
        us = solver.solve_many([loads[i] for i in sel], None, tol, itmax)
        return us, [float((loads[i] * v).sum()) for i, v in zip(sel, us)]
    every = list(range(len(loads)))
    infill = lambda f: mat['E'] * np.where(inner, infill_ratio(f, mat['nu']), skin.astype(float))
    log(f"grid {shape}, {int(part.sum())} voxels of {h} mm; {len(loads)} load cases")
    return SimpleNamespace(**locals())


def run_job(path, voxel=None, iters=None, goal=None, out=None, log=print, **override):
    t0 = time.time()
    q = prepare(path, voxel, iters, goal, log, **override)
    path, job, h, goal, cert, mat, tris, org = q.path, q.job, q.h, q.goal, q.cert, q.mat, q.tris, q.org
    part, inner, skin, vol, dens, scale = q.part, q.inner, q.skin, q.vol, q.dens, q.scale
    skin_g, solid_g, target, vf, names, loads, weights = q.skin_g, q.solid_g, q.target, q.vf, q.names, q.loads, q.weights
    user, solver, DB, near, flex, infill, every, sl = q.user, q.solver, q.DB, q.near, q.flex, q.infill, q.every, q.sl
    b = float(job.get('base_infill', 0))                 # sparse infill everywhere between the ribs
    rf = (vf - b) / (1 - b)
    if rf < 0.02:
        raise ValueError('no mass left for ribs after the baseline infill')
    soft = gyroid_ratio(b) if b else 0
    _, c0 = flex(infill(vf), every, 1e-4)
    weights[-1] = job.get('skin_support', 0.15) * sum(weights[i] * c0[i] for i in user) / c0[-1]
    use = [i for i in every if weights[i] > 1e-6]
    wall = None
    if job.get('wall_growth'):
        p = np.pad(skin, 1)
        wall = inner & (p[:-2, 1:-1, 1:-1] | p[2:, 1:-1, 1:-1] | p[1:-1, :-2, 1:-1] | p[1:-1, 2:, 1:-1] | p[1:-1, 1:-1, :-2] | p[1:-1, 1:-1, 2:])
    if job.get('ideal'):                                 # no print or on/off rules at all: the best any design could do
        wall = inner
    problem = lambda **k: opt.Problem(
        solver, DB, mat['E'], mat, skin, inner, [loads[i] for i in use], [weights[i] for i in use],
        [use.index(i) for i in user], near, max_fraction=rf, **k)
    prob = problem( rib_radius=max(1.5, job.get('rib_mm', 1.2) / h),
        local_radius=None if cert >= 0.95 or not job.get('spread', True) or job.get('ideal') else (4 + 12 * cert) / h,
        local_limit=min(0.9, rf * (1.25 + 1.5 * cert)), 
        selfsupport=job.get('self_supporting', True) and not job.get('ideal'), wall=wall)
    prob.emin, prob.push = max(opt.E_MIN, soft), job.get('strength_share', 0.8)
    prob.tough = goal == 'toughness'
    if job.get('floor'):                                 # no direction softer than a normal print, with 5% to spare
        _, cg = flex(mat['E'] * normal_print(part, skin, inner, vf, h)[0], every)
        prob.floor = {j: cg[i] / 1.05 for j, i in enumerate(use) if names[i] != 'skin push'}
    log(f"growing ribs for {goal}, load certainty {cert:.2f}")
    n_it, x0 = job.get('iterations', 45), None
    if job.get('start') == 'stress_lines':
        us, _ = flex(infill(vf), every[:-1], 1e-3)       # every direction, not only the design load
        web, lines = stresslines.layout([(DB @ fem.gather(v, sl).T).reshape((6,) + part.shape) for v in us], inner,
                                        rf * inner.sum() * (1 if n_it else 1.35))   # unrefined: leave some to trim
        log(f"  {len(lines)} stress lines traced ({time.time() - t0:.0f} s)")
        x0 = np.where(inner, np.where(web[:, :, None], 0.95, 0.02), 0.0)
    if job.get('start') == 'shell':
        x0 = np.where(inner, (shell_print(part, skin, inner, vf, h, b)[0] - soft) / (1 - soft), 0.0)
    if str(job.get('start')).startswith('ideal'):        # where would plastic go with no print rules? that fixes the wall/rib split
        easy = problem(rib_radius=1.5, local_radius=None, local_limit=1, selfsupport=False, wall=inner)
        easy.emin = prob.emin
        best = opt.run(easy, job.get('ideal_steps', 12), 'stiffness', lambda s: None)
        prob.wall_max = max(float((best * wall).sum()), 0.02 * rf * inner.sum())
        ribs = inner & ~wall
        left = rf * inner.sum() - prob.wall_max
        log(f"  ideal split: {prob.wall_max / (rf * inner.sum()):.0%} of the plastic in thicker walls ({time.time() - t0:.0f} s)")
        if job['start'] == 'ideal':                      # ribs start where the ideal design is densest
            t = np.sort(best[ribs])[::-1][min(int(left), ribs.sum() - 1)]
            seed = np.clip(0.5 + 0.45 * (best - t) / max(t, 0.02), 0.02, 0.95)
        elif job['start'] == 'ideal_lines':
            us, _ = flex(infill(vf), every[:-1], 1e-3)
            web, _ = stresslines.layout([(DB @ fem.gather(v, sl).T).reshape((6,) + part.shape) for v in us], ribs, left)
            seed = np.where(web[:, :, None], 0.95, 0.02)
        else:
            seed = np.full(part.shape, left / ribs.sum())
        x0 = np.where(wall, best, np.where(ribs, seed, 0.0))
    rho = opt.run(prob, n_it, goal, log, job.get('ramp', True), x0, None, job.get('update', 'mma'), job.get('move', 0.15)) if n_it else np.where(prob.wall, x0, prob.filt(x0))
    if job.get('polish'):                                # ribs are solid by now, so walls and ribs compete fairly
        p = np.pad(skin, 1)
        wall = inner & (p[:-2, 1:-1, 1:-1] | p[2:, 1:-1, 1:-1] | p[1:-1, :-2, 1:-1] | p[1:-1, 2:, 1:-1] | p[1:-1, 1:-1, :-2] | p[1:-1, 1:-1, 2:])
        first = opt.cut_to_solid(rho, inner, skin, rf * inner.sum(), job.get('self_supporting', True))
        prob.wall, prob.over = wall, opt.SelfSupport(skin | wall) if job.get('self_supporting', True) else None
        rho = opt.run(prob, job['polish'], goal, log, job.get('ramp', True), np.where(inner, first, 0.0), 0.7)

    want = rf * inner.sum()                              # hit the mass of the smooth mesh, not of the voxels
    n = want
    for _ in range(1 if job.get('ideal') else 4):
        solid = opt.cut_to_solid(rho, inner, skin, n, job.get('self_supporting', True) and not job.get('ideal'), wall)
        cav = geo.cavity_surface(np.where(part, solid, 1.0), org, h)
        mass = (vol + (1 - b) * geo.volume(cav)) * dens
        n = np.clip(n + (target - mass) / (1 - b) / dens / h ** 3 / scale, 0.3 * want, 1.7 * want)
    frac = float((solid * inner).sum() / inner.sum())
    out = pathlib.Path(out or path.parent / 'out' / f'{path.stem}_{goal}')   # save first: a failed check must not lose it
    out.mkdir(parents=True, exist_ok=True)
    full = np.concatenate([tris, cav])
    geo.write_stl(out / 'part_with_ribs.stl', full)
    export.write_all(out, path.stem, tris, cav, b)
    np.savez_compressed(out / 'design.npz', solid=solid, part=part, skin=skin, origin=org, h=h)
    log(f"checking the finished design (mass {mass:.1f} g)")
    soft_ = max(opt.E_MIN, soft)
    us, c = flex(mat['E'] * np.where(inner, soft_ + (1 - soft_) * solid, skin.astype(float)), every)
    _, cu = flex(infill(b + (1 - b) * frac), every)

    def peaks(disp, where):                              # how close each of the user's loads comes to breaking the part
        return [float(opt.failure_terms((DB @ fem.gather(disp[i], sl).T) * mat['E'], mat)[0][(where & ~near).reshape(-1)].max()) for i in user]

    def crack_energy(flexes, peak):                      # mJ put in before the first crack; does not depend on the size of the load
        return np.array([0.5 * f / p ** 2 for f, p in zip(flexes, peak)])
    mine = peaks(us, solid > 0.5)
    peak, tough = max(mine), crack_energy([c[i] for i in user], mine)
    tough_vs, tough_r, rival_t = 0.0, 0.0, None
    e_base, base_solid, walls = normal_print(part, skin, inner, b + (1 - b) * frac, h)
    if job.get('compare', True):
        uo, co = flex(mat['E'] * e_base, every)
        po, full_frac, tried = peaks(uo, base_solid), b + (1 - b) * frac, []
        safe_o, ways = 1 / max(po), [(crack_energy([co[i] for i in user], po), f'{walls} walls, {min(BASE_FILL, full_frac):.0%} infill')]
        log('comparing with thicker shells')
        for fill in sorted({min(f, full_frac) for f in (b or 0.05, 0.05, 0.10, 0.15)}):    # the user's loads only, to find the stiffest
            e, s, mm = shell_print(part, skin, inner, full_frac, h, fill)
            u, c_ = flex(mat['E'] * e, user)
            ps = peaks(dict(zip(user, u)), s)
            ways.append((crack_energy(c_, ps), f'{mm:.1f} mm shell, {fill:.0%} infill'))
            tried.append((sum(a / co[i] for a, i in zip(c_, user)), 1 / max(ps), e, mm, fill))
        best = min(tried, key=lambda t: t[0])
        tough_vs, tough_r, rival_t = min(((tough / e).min(), e.min(), n) for e, n in ways)      # against the toughest ordinary print
        shell_mm, shell_fill, safe_h = best[3], best[4], max(t[1] for t in tried)
        rival, safe_r = f'{shell_mm:.1f} mm shell, {shell_fill:.0%} infill', max(safe_h, safe_o)
        _, ch = flex(mat['E'] * best[2], every)
        cr = ch
        if len(user) < best[0]:                          # plain walls are stiffer than every shell
            cr, rival = co, f'{walls} walls, {min(BASE_FILL, full_frac):.0%} infill'
    else:
        co = ch = cr = [0.0] * len(every)
        safe_o = safe_h = safe_r = shell_mm = 0.0
        rival = None
    rep = dict(goal=goal, load_certainty=cert, voxel_mm=h, skin_mm=round(max(1, round(job.get('skin_mm', 1.0) / h)) * h, 3), mass_g=round(mass, 2), target_g=target, solid_g=round(solid_g, 2),
               skin_g=round(skin_g, 2), rib_fraction=round(frac, 4), base_infill=b,
               cases=[dict(name=nm, flex_mm=round(ci / max(np.linalg.norm(l.sum((1, 2, 3))), 1e-9), 4) if nm != 'skin push' and np.linalg.norm(l.sum((1, 2, 3))) > 1e-6 else None,
                           stiffness_vs_infill=round(ideal / ci, 3), stiffness_vs_baseline=round(o / ci, 3), shell_vs_baseline=round(o / s, 3) if s else 0, stiffness_vs_rival=round(v / ci, 3), told_optimizer=i in use)
                      for i, (nm, l, ci, ideal, o, s, v) in enumerate(zip(names, loads, c, cu, co, ch, cr))],
               safety_factor_uncalibrated=round(1 / peak, 2), safety_factor_baseline=round(safe_o, 2), safety_factor_shell=round(safe_h, 2), rival=rival, safety_factor_rival=round(safe_r, 2), shell_mm=round(shell_mm, 2), baseline=f'{walls} walls, {min(BASE_FILL, b + (1 - b) * frac):.0%} infill', longest_internal_bridge_mm=longest_bridge(solid > 0.5, h),
               crack_energy_mJ=round(float(tough.min()), 1), crack_energy_rival=round(float(tough_r), 1), toughness_vs_rival=round(float(tough_vs), 3), rival_toughness=rival_t,
               open_edges=geo.open_edges(full), seconds=round(time.time() - t0))
    (out / 'report.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    viewer.write(out / 'view.html', tris, cav, rep)
    return rep, out
