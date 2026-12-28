"""Wall block: ribs + 5% against walls and thicker shells at many masses, plus two load positions at 83 g.   python tools/block_sweep.py
Four at a time, 3 threads each; finished runs are skipped, so it can be restarted."""
import json, os, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).parents[1]; OUT = ROOT / 'examples/out/block'
RUN = "import sys;from ribengine.job import run_job;run_job(sys.argv[1],1.25,30,'stiffness',sys.argv[3],log=lambda s:print(s,flush=True),mass_g=float(sys.argv[2]),skin_mm=1.25,compare=False)"
def one(a):
    job, m = a; d, t = OUT / (f'{m:g}g' if job == 'wall_block' else job), time.time(); d.mkdir(parents=True, exist_ok=True); src = f'examples/{job}.json'
    env = dict(os.environ, RIBENGINE_THREADS='3', PYTHONPATH=str(ROOT))
    with open(d / 'log.txt', 'a') as log:
        for need, cmd in (('report.json', ['-c', RUN, src, str(m), str(d)]), ('mixes.json', ['tools/slicer_mixes.py', src, str(d)])):
            if not (d / need).exists() and subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, stdout=log, stderr=log).returncode:
                return print(f'{d.name} FAILED, see {d / "log.txt"}', flush=True)
    x = json.loads((d / 'mixes.json').read_text())['rows']; b = x[1][1]
    print(f'{d.name} done in {time.time() - t:.0f} s\n' + '\n'.join(f'   {n:<28}' + ' '.join(f'{p / q:5.2f}' for p, q in zip(b, c)) + f'   safety {s}' for n, c, s in x), flush=True)
W = 'wall_block'
with ThreadPoolExecutor(4) as ex: list(ex.map(one, [(W, 83), (W + '_edge', 83), (W + '_wide', 83), (W, 120), (W, 60), (W, 100), (W, 160), (W, 200), (W, 230), (W, 260)]))
