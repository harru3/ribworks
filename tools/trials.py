"""Same-mass trials on the bracket.   python tools/trials.py <ribs|infill_ribs> [mass g, default 40] [steps] [voxel mm]
ribs           optimized ribs, hollow between them
infill_ribs    5% gyroid everywhere, the rest of the mass as ribs
Every report is relative to the baseline: x walls and 10% gyroid at the same mass."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from ribengine.job import run_job

kind = sys.argv[1]
mass = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
voxel = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
base, start = {'ribs': (0, 'stress_lines'), 'infill_ribs': (0.05, 'stress_lines')}[kind]
name = f'{kind}_{mass:g}g'
r, out = run_job(ROOT / 'examples/bracket.json', voxel, steps, 'stiffness', ROOT / 'examples/out/trials' / name,
                 log=lambda s: print(f'[{name}] {s}', flush=True), mass_g=mass, skin_mm=0.8, base_infill=base, start=start, floor=True)
print(f"RESULT {name}: {r['mass_g']} g, {r['seconds']} s, safety {r['safety_factor_uncalibrated']} vs baseline ({r['baseline']}) {r['safety_factor_baseline']}, "
      f"widest gap {r['longest_internal_bridge_mm']} mm | " + ', '.join('%s %.2fx' % (c['name'], c['stiffness_vs_baseline']) for c in r['cases']))
