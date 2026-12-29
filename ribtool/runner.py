"""One run of the tool:  python -m ribtool.runner <folder with job.json>
mode: stiffness | strength | toughness (best result at mass_g), or weight (lightest design that reaches fos;
show says what it is compared with: the lightest normal print that is as strong, or the strongest one of the same weight)."""
import json
import math
import pathlib
import shutil
import sys

import ribengine  # noqa: F401  (sets thread limits before NumPy loads)
from ribengine import geometry as geo
from ribengine import homog, limit
from ribengine.job import MATERIALS, lightest_plain, prepare, run_job
from ribtool import bambu

VOXELS = {'quick': 75_000, 'medium': 130_000, 'fine': 240_000}
SKIN = 0.9                                              # mm, two walls: the same at every detail, so the designs are comparable
STEPS = {'quick': 30, 'medium': 40, 'fine': 40}         # more steps were tried (up to 200) and did not help
REFINE = 16                                             # steps at fine, after a full run at medium
PATTERN, CLEAN, SPACING = 24, 12, 10                    # homogenization: steps on the map, steps on the real walls, wall spacing in cubes


def walls(path, h, goals, out, log, **k):
    """Homogenization: work out the best wall pattern on cubes twice as big, draw it as real walls, clean those up.
    Returns one result per goal; 'shell' is the plain thick shell."""
    m = path.parent / 'pattern.npz'
    homog.design(path, 2 * h, m, PATTERN, log, skin_mm=SKIN, **{a: b for a, b in k.items() if a == 'mass_g'})
    log('pattern ready')
    tries = []
    for g in goals:
        own = dict(start='shell') if g == 'shell' else dict(pattern=str(m), spacing_mm=SPACING * h, skip=0.6, start='pattern')
        tries.append(run_job(path, h, 0 if g == 'shell' else CLEAN, 'stiffness' if g == 'shell' else g, out.with_name(f'{out.name}_{g}'), log=log, skin_mm=SKIN, **own, **k))
        log(f"{g} method: safety factor {tries[-1][0]['safety_factor_uncalibrated']:.1f}")
    return tries


def detail(tris, quality):
    """Cube size in mm. The skin does not depend on it."""
    return max(0.8, math.ceil((geo.volume(tris) / VOXELS[quality]) ** (1 / 3) * 20) / 20)


def limits(job_path, h):
    """Mass of the skin alone and of the solid part."""
    solid = geo.volume(geo.read_stl(job_path.parent / 'part.stl'))
    dens = MATERIALS[json.loads(job_path.read_text())['material']]['density'] / 1000
    q = prepare(job_path, h, log=lambda s: None, skin_mm=SKIN, mass_g=0.93 * solid * dens)
    return q.skin_g, q.solid_g


def lightest(path, job, h, folder, say):
    """The lightest ribbed design that reaches the safety factor, and the lightest ordinary print that does, to compare with."""
    fos, b = float(job['fos']), job['base_infill']
    solid = geo.volume(geo.read_stl(path.parent / 'part.stl')) * MATERIALS[job['material']]['density'] / 1000
    q = prepare(path, h, log=lambda s: None, skin_mm=SKIN, mass_g=0.93 * solid)
    whole = job.get('method') == 'limit'                 # plastic limit design: judged by the load the whole part carries
    strong, plain, best = job.get('show') == 'strength', None, 0.0
    double = lambda: prepare(path, 2 * h, log=lambda s: None, skin_mm=SKIN, mass_g=0.93 * solid)
    if strong:
        pass                                             # its rival has the weight of the ribs, which is not known yet
    elif whole:
        plain, best = limit.lightest_plain(q, double(), fos, say)
    else:
        plain, best = lightest_plain(q, fos, say)
    room = q.solid_g - q.skin_g
    start = plain['mass_g'] if plain else q.skin_g + 0.45 * room     # where to begin; the solver moves away from it by itself
    start = min(max(start, q.skin_g + (b + (1 - b) * 0.12) * room), q.skin_g + 0.8 * room)
    del q
    r, out = run_job(path, h, STEPS[job['quality']], 'light', folder / 'out', log=say, skin_mm=SKIN, start=None, mass_g=start)
    if r['safety_factor_uncalibrated'] < fos and not plain:
        raise ValueError(f"No weight reaches a safety factor of {fos:g} here. The best found was {max(best, r['safety_factor_uncalibrated']):.1f}. Lower the load or the safety factor.")
    if strong and whole:
        r['strongest'] = limit.strongest_plain(prepare(path, h, log=lambda s: None, skin_mm=SKIN, mass_g=0.93 * solid), double(), r['mass_g'], say)
    elif not whole and r['safety_factor_rival'] >= fos and (not plain or plain['mass_g'] > r['mass_g']) and not strong:
        plain = dict(plain or {}, recipe='a thicker shell or more infill', mass_g=r['mass_g'], safety=r['safety_factor_rival'])      # the comparison at equal weight tries more recipes
    r['plain'] = plain
    return r, out


def main(folder):
    folder = pathlib.Path(folder)
    path = folder / 'job.json'
    job = json.loads(path.read_text('utf-8'))
    say = lambda s: print(s, flush=True)
    tris = geo.read_stl(folder / 'part.stl')
    if job.get('method') == 'limit' and (job['mode'] != 'weight' or len(job['loads']) > 1):
        job['method'], job['several_loads'] = 'simp', len(job['loads']) > 1      # plastic limit design knows one load so far
        path.write_text(json.dumps(job), 'utf-8')
    h = detail(tris, job['quality'])
    big = detail(tris, 'medium')
    pattern = job.get('method') == 'homogenization' and job['mode'] != 'weight'
    twice = not pattern and job['mode'] == 'stiffness' and job['quality'] == 'fine' and h < big
    say(f'detail {h:g} mm, skin {min(h, SKIN):g} mm' + (f', first at {big:g} mm' if twice else ''))
    if job['mode'] == 'weight':
        r, out = lightest(path, job, h, folder, say)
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
        # small cubes alone settle on a worse layout than medium ones, so fine first solves at medium and then refines that
        tries, steps, more = [], STEPS[job['quality']], {}
        if twice:
            _, first = run_job(path, big, STEPS['medium'], 'stiffness', folder / 'first', log=say, skin_mm=SKIN, start=None, compare=False)
            say('refining with smaller cubes')
            steps, more = REFINE, dict(refine=str(first / 'design.npz'), skip=0.6)
        if pattern:
            tries += walls(path, h, ('stiffness',) if job['mode'] == 'stiffness' else ('strength', 'stiffness', 'shell'), folder / 'walls', say)
        for goal in () if pattern else (('stiffness',) if job['mode'] == 'stiffness' else (job['mode'], 'strength' if job['mode'] == 'toughness' else 'stiffness', 'shell')):
            tries.append(run_job(path, h, 0 if goal == 'shell' else steps, 'stiffness' if goal == 'shell' else goal, folder / f'try_{goal}',
                                 log=say, skin_mm=SKIN, start=None if goal == 'stiffness' else 'shell', **more))
            say(f"{goal} method: safety factor {tries[-1][0]['safety_factor_uncalibrated']:.1f}")
        r, best = max(tries, key=lambda t: t[0]['crack_energy_mJ' if job['mode'] == 'toughness' else 'safety_factor_uncalibrated'])
        out = pathlib.Path(best).rename(folder / 'out')
    r.update(mode=job['mode'], show=job.get('show', 'weight'), method=job.get('method', 'simp'), several_loads=job.get('several_loads', False), sized=job.get('sized', True), fos=float(job['fos']), volume_mm3=geo.volume(tris))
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
