"""Strongest goal, exactly as the app runs it (medium detail), against ordinary prints at many weights.
python tools/strength_sweep.py bracket|block [workers]      finished weights are skipped, so it can be restarted
python tools/strength_sweep.py bracket|block 2 --only 60,65
python tools/strength_sweep.py bracket|block --table        prints what is done so far"""
import json, os, pathlib, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).parents[1]
PART = dict(bracket=('bracket', (40, 20, 25, 30, 35, 45, 50, 55, 60, 65)), block=('wall_block', (83, 120, 60, 100, 160, 200, 230, 260)))
name = sys.argv[1]; src, masses = PART[name]
if '--only' in sys.argv:
    masses = [float(x) for x in sys.argv[sys.argv.index('--only') + 1].split(',')]
OUT = ROOT / f'examples/out/strength_{name}'


def setup(m, d):
    j = json.loads((ROOT / f'examples/{src}.json').read_text()); shutil.copy(ROOT / f'examples/{src}.stl', d / 'part.stl')
    job = dict(part='part.stl', fixed=j['fixed'], loads=j['loads'], material='PLA', load_certainty=0.5, start='stress_lines', floor=True, spread=False, wall_growth=True, update='balance',
               skin_support=0.03, base_infill=0.03,      # the same settings as ribtool/check.py
               mode='strength', method='simp', quality='medium', mass_g=m, fos=1, sized=True, printer=None)
    (d / 'job.json').write_text(json.dumps(job))


def one(m):
    d, t = OUT / f'{m:g}g', time.time()
    if (d / 'row.json').exists():
        return
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); setup(m, d)      # a run that was cut off starts again
    with open(d / 'log.txt', 'w') as log:
        bad = subprocess.run([sys.executable, '-m', 'ribtool.runner', str(d)], cwd=ROOT, env=dict(os.environ, RIBENGINE_THREADS=os.environ.get('RIBENGINE_THREADS', '3'), PYTHONPATH=str(ROOT)), stdout=log, stderr=log).returncode
    if bad or not (d / 'out/report.json').exists():
        return print(f'{m:g} g FAILED: ' + (d / 'log.txt').read_text()[-300:], flush=True)
    tries = {g: json.loads(((d / f'try_{g}') / 'report.json').read_text()) for g in ('strength', 'stiffness', 'shell') if (d / f'try_{g}').exists()}
    won = next(g for g in ('strength', 'stiffness', 'shell') if g not in tries); tries[won] = r = json.loads((d / 'out/report.json').read_text())
    row = dict(g=m, mass=r['mass_g'], won=won, **{g: x['safety_factor_uncalibrated'] for g, x in tries.items()}, walls=r['safety_factor_baseline'], walls_name=r['baseline'],
               shell_print=r['safety_factor_shell'], stiff_vs_rival=r['cases'][0]['stiffness_vs_rival'], seconds=round(time.time() - t))
    (d / 'row.json').write_text(json.dumps(row)); show(row)


def show(r):
    ribs, best = max(r['strength'], r['stiffness']), max(r['walls'], r['shell_print'])
    print(f"{r['g']:>4} g ({r['mass']:.1f})  ribs: strength {r['strength']:5.2f} stiffness {r['stiffness']:5.2f} | app keeps {r['won']} | {r['walls_name']} {r['walls']:5.2f} | thicker shell {r['shell_print']:5.2f}"
          f" | ribs vs walls {ribs / r['walls']:.2f}x, vs best ordinary {ribs / best:.2f}x | {r['seconds']} s", flush=True)


if '--table' in sys.argv:
    for r in sorted((json.loads(p.read_text()) for p in OUT.glob('*/row.json')), key=lambda r: r['g']):
        show(r)
else:
    with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as ex:
        list(ex.map(one, masses))
