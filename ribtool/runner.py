"""One run of the tool:  python -m ribtool.runner <folder with job.json>
mode: stiffness | strength | toughness (best result at mass_g), or weight (lightest design that reaches fos)."""
import json
import math
import pathlib
import sys

import ribengine  # noqa: F401  (sets thread limits before NumPy loads)
from ribengine import geometry as geo
from ribengine.job import prepare, run_job
from ribtool import bambu

VOXELS = {'quick': 40_000, 'medium': 75_000, 'fine': 130_000}
STEPS = {'quick': 24, 'medium': 30, 'fine': 40}


def detail(tris, quality):
    """Cube size in mm; also the skin thickness, because the skin is one cube thick."""
    return max(0.8, math.ceil((geo.volume(tris) / VOXELS[quality]) ** (1 / 3) * 20) / 20)


def limits(job_path, h):
    """Mass of the skin alone and of the solid part."""
    solid = geo.volume(geo.read_stl(job_path.parent / 'part.stl'))
    dens = {'PLA': 1.24e-3, 'PETG': 1.27e-3}[json.loads(job_path.read_text())['material']]
    q = prepare(job_path, h, log=lambda s: None, skin_mm=h, mass_g=0.93 * solid * dens)
    return q.skin_g, q.solid_g


def lightest(path, job, h, folder, say):
    """The lightest thick shell that reaches the safety factor (quick to check), then ribs, if they can do it with less."""
    fos, b = float(job['fos']), job['base_infill']
    skin, solid = limits(path, h)
    floor, cap = b + (1 - b) * 0.03 + 0.03, 0.85
    seen = []

    def attempt(s, kind, log=lambda t: None, name='search', **k):
        r, out = run_job(path, h, 0 if kind == 'shell' else STEPS[job['quality']], 'stiffness' if kind == 'shell' else 'strength', folder / name,
                         log=log, skin_mm=h, start='shell', mass_g=skin + s * (solid - skin), **k)
        return r, out

    def passes(s, kind):
        r, _ = attempt(s, kind, compare=False)
        seen.append(r['safety_factor_uncalibrated'])
        say(f"search {len(seen)}: {kind} at {r['mass_g']:.1f} g gives a safety factor of {seen[-1]:.1f}")
        return seen[-1] >= fos
    best, lo, hi, s = None, floor, cap, floor
    for _ in range(8):
        if passes(s, 'shell'):
            best = hi = s
        else:
            lo = s
        if best == floor or hi / lo < 1.05:
            break
        s = cap if best is None and s == floor else math.sqrt(lo * hi)
        if best is None and lo == cap:
            break
    kind = 'shell'
    for _ in range(3):
        s = max(floor, 0.85 * best) if best else cap
        if best == floor or not passes(s, 'ribs'):
            break
        best, kind = s, 'ribs'
    if best is None:
        raise ValueError(f'No weight reaches a safety factor of {fos:g} here. The best found was {max(seen):.1f}. Lower the load or the safety factor.')
    r, out = attempt(best, kind, say, 'out')
    return r, out, best <= floor + 1e-9


def main(folder):
    folder = pathlib.Path(folder)
    path = folder / 'job.json'
    job = json.loads(path.read_text('utf-8'))
    say = lambda s: print(s, flush=True)
    tris = geo.read_stl(folder / 'part.stl')
    h = detail(tris, job['quality'])
    say(f'detail {h:g} mm, skin {h:g} mm')
    at_min = False
    if job['mode'] == 'weight':
        r, out, at_min = lightest(path, job, h, folder, say)
    else:
        skin, solid = limits(path, h)
        low = skin + (job['base_infill'] + 0.05) * (solid - skin)
        mass = float(job['mass_g'])
        if mass < low:
            need = math.ceil(low / solid * 100)          # the page reads this number for its "change and solve" button
            raise ValueError(f'Not enough plastic for both walls and infill. Use a density of at least {need}%.' if need <= 94 else
                             'This part is too thin for ribs at this detail. Try a finer detail or less infill.')
        if mass > 0.94 * solid:
            raise ValueError(f'That is almost solid, so there is no room for ribs. Use a density of at most 94% ({math.floor(9.4 * solid) / 10:g} g).')
        # strength and toughness depend on one worst spot, so no method always wins: those goals also try a second
        # method and the plain thick shell, and keep the best
        tries = []
        for goal in (('stiffness',) if job['mode'] == 'stiffness' else (job['mode'], 'strength' if job['mode'] == 'toughness' else 'stiffness', 'shell')):
            tries.append(run_job(path, h, 0 if goal == 'shell' else STEPS[job['quality']], 'stiffness' if goal == 'shell' else goal, folder / f'try_{goal}',
                                 log=say, skin_mm=h, start=None if goal == 'stiffness' else 'shell'))
            say(f"{goal} method: safety factor {tries[-1][0]['safety_factor_uncalibrated']:.1f}")
        r, best = max(tries, key=lambda t: t[0]['crack_energy_mJ' if job['mode'] == 'toughness' else 'safety_factor_uncalibrated'])
        out = pathlib.Path(best).rename(folder / 'out')
    r.update(mode=job['mode'], sized=job.get('sized', True), fos=float(job['fos']), at_minimum=at_min, volume_mm3=geo.volume(tris))
    if job.get('printer'):
        say('slicing in Bambu Studio to check the file')
        try:
            r.update(bambu.convert(out / 'for_bambu_orca.3mf', out / 'bambu_project.3mf', job['printer']), printer=job['printer'])
        except RuntimeError as e:
            r['slicer_error'] = str(e)
    (out / 'report.json').write_text(json.dumps(r, indent=2), 'utf-8')
    say('DONE')


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except (ValueError, RuntimeError) as e:
        print(f'ERROR {e}', flush=True)
        sys.exit(1)
