"""Compares ways of growing ribs, several designs at once (one core each).  python tools/methods.py <part,part> <method> ...
Numbers are stiffness divided by the best ordinary print of the same weight (over 1 = better)."""
import os, sys, pathlib, time
os.environ['RIBENGINE_THREADS'] = '1'
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
from concurrent.futures import ProcessPoolExecutor, as_completed
RUNS = ROOT / 'ribtool/runs'
PARTS = {'block': (RUNS / '20261227-171256-wall_block/job.json', 1.85, dict(mass_g=83.3)),
         'bracket': (RUNS / '20261227-171005-bracket/job.json', 1.15, dict(mass_g=24.3)),
         'bracket35': (RUNS / '20261227-171005-bracket/job.json', 1.15, dict(mass_g=35)),
         'arm': (ROOT / 'examples/wall_arm.json', 2.4, dict(mass_g=340))}
new = dict(spread=False, wall_growth=True)
METHODS = {'now': {}, 'no spread rule': dict(spread=False), 'wall growth': dict(wall_growth=True), 'both': new,
           'both, shell start': dict(new, start='shell'), 'both, even start': dict(new, start='none'), 'no spread, less push': dict(spread=False, skin_support=.03), 'both, less push': dict(new, skin_support=.03),
           'b': dict(spread=False, update='balance'), 'b both': dict(new, update='balance'), 'b both, even': dict(new, update='balance', start='none'), 'b even': dict(spread=False, update='balance', start='none'),
           'c': dict(spread=False, update='balance', skin_support=.03), 'c both': dict(new, update='balance', skin_support=.03),
           'c 30': dict(spread=False, update='balance', skin_support=.03, iterations=30), 'c both 30': dict(new, update='balance', skin_support=.03, iterations=30),
           's lines': dict(new, update='balance', skin_support=.03, iterations=24, goal='strength'), 's shell': dict(new, update='balance', skin_support=.03, iterations=24, goal='strength', start='shell'),
           's pure shell': dict(new, update='balance', skin_support=.03, iterations=24, goal='strength', start='shell', strength_share=1.0),
           **{f't {n}': dict(new, update='balance', skin_support=.03, base_infill=.03, iterations=24, goal='toughness', **k) for n, k in {
               'shell': dict(start='shell'), 'lines': {}, 'pure shell': dict(start='shell', strength_share=.95), 'shell, no floor': dict(start='shell', floor=False)}.items()},
           'plain shell': dict(new, update='balance', base_infill=.03, start='shell', iterations=0),
           'ideal': dict(new, start='none', ideal=True, floor=False),
           'split': dict(new, start='ideal'), 'split, lines': dict(new, start='ideal_lines'), 'split, even': dict(new, start='ideal_even'),
           'two-stage': dict(spread=False, polish=10), 'two-stage, overhangs': dict(spread=False, polish=10, self_supporting=False),
           'two-stage, even': dict(spread=False, polish=10, start='none'), 'two-stage, even, overhangs': dict(spread=False, polish=10, start='none', self_supporting=False),
           'split, 30 steps': dict(new, start='ideal', iterations=30)}

def one(a):
    part, m = a
    from ribengine.job import run_job
    path, h, kw = PARTS[part]; t = time.time()
    m, _, fill = m.partition('@')                        # 'both@3' = with 3% infill between the ribs
    kw = {**kw, **({'base_infill': float(fill) / 100} if fill else {})}; tag = m + fill
    try:
        r, _ = run_job(path, h, METHODS[m].get('iterations', int(os.environ.get('STEPS', 16))), METHODS[m].get('goal', 'stiffness'), ROOT / 'examples/out/methods' / f'{part}_{tag}'.replace(' ', '_').replace(',', ''), log=open(ROOT / 'examples/out/methods' / f'{part}_{tag}.log'.replace(' ', '_').replace(',', ''), 'w', buffering=1).write if 0 else (lambda s, f=open(ROOT / 'examples/out/methods' / f'{part}_{tag}.log'.replace(' ', '_').replace(',', ''), 'w', buffering=1): f.write(s + '\n')), skin_mm=h, **{**kw, **{k: v for k, v in METHODS[m].items() if k not in ('iterations', 'goal')}})
        return part, m + ' ' + fill, r['mass_g'], [c['stiffness_vs_rival'] for c in r['cases']], r['safety_factor_uncalibrated'], str(r['safety_factor_rival']) + f"  TOUGH {r['toughness_vs_rival']} ({r['crack_energy_mJ']} vs {r['crack_energy_rival']} mJ, {r['rival_toughness']})", r['open_edges'], time.time() - t
    except Exception as e:
        return part, m, 0, repr(e)[:150], 0, 0, 0, time.time() - t

if __name__ == '__main__':
    todo = [(p, m) for p in sys.argv[1].split(',') for m in (sys.argv[2:] or METHODS)]
    with ProcessPoolExecutor(int(os.environ.get('JOBS', 9))) as ex:
        for f in as_completed([ex.submit(one, a) for a in todo]):
            part, m, g, c, s, sr, oe, t = f.result()
            print(f'{part:10s} {m:22s} {g:6.1f} g  {c}  safety {s} / {sr}  open {oe}  {t:.0f} s', flush=True)
