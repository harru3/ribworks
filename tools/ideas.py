"""Quick screening run.   python tools/ideas.py <job name> [voxel] [steps]"""
import pathlib, sys
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
from ribengine.job import run_job
n, h, k = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.6, int(sys.argv[3]) if len(sys.argv) > 3 else 16
r, _ = run_job(ROOT / f'examples/{n}.json', h, k, out=ROOT / f'examples/out/ideas/{n}_{h:g}', skin_mm=h, log=lambda s: print(f'[{n}] {s}', flush=True) if 'step' not in s else None)
print(f"RESULT {n} {r['mass_g']}/{r['solid_g']} g, {r['seconds']} s, baseline {r['baseline']}, shell {r['shell_mm']} mm, safety ribs {r['safety_factor_uncalibrated']} shell {r['safety_factor_shell']} base {r['safety_factor_baseline']}")
for c in r['cases']: print(f"   {c['name']:<20} ribs {c['stiffness_vs_baseline']:.2f}  shell {c['shell_vs_baseline']:.2f}  ribs/shell {c['stiffness_vs_baseline'] / c['shell_vs_baseline']:.2f}")
