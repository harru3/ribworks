"""Ribs + 5% against walls and thicker shells on the bracket, at many masses.   python tools/mass_sweep.py [masses...]
Four at a time, 3 threads each (12 cores); finished masses are skipped, so it can be restarted."""
import json, os, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).parents[1]; OUT = ROOT / 'examples/out/sweep'; OUT.mkdir(parents=True, exist_ok=True)
JOB = "import sys;from ribengine.job import run_job;m=float(sys.argv[1]);run_job('examples/bracket.json',0.8,30,'stiffness',sys.argv[2],log=lambda s:print(s,flush=True),mass_g=m,skin_mm=0.8,base_infill=0.05,start='stress_lines',floor=True,compare=False)"
def one(m):
    d, t = OUT / f'{m:g}g', time.time(); d.mkdir(exist_ok=True)
    env = dict(os.environ, RIBENGINE_THREADS='3', PYTHONPATH=str(ROOT))
    with open(d / 'log.txt', 'a') as log:
        for need, cmd in (('report.json', ['-c', JOB, str(m), str(d)]), ('mixes.json', ['tools/slicer_mixes.py', 'examples/bracket.json', str(d)])):
            if not (d / need).exists() and subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, stdout=log, stderr=log).returncode:
                return print(f'{m:g} g FAILED, see {d / "log.txt"}', flush=True)
    x = json.loads((d / 'mixes.json').read_text())['rows']; b = x[1][1]
    print(f'{m:g} g done in {time.time() - t:.0f} s: ' + ' | '.join(f'{n} {b[0] / c[0]:.2f} s{s}' for n, c, s in x), flush=True)
with ThreadPoolExecutor(4) as ex: list(ex.map(one, map(float, sys.argv[1:] or range(30, 70, 10))))
