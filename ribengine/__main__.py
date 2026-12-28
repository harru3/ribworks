import argparse

from .job import run_job

a = argparse.ArgumentParser(prog='python -m ribengine', description='Grow load-bearing ribs inside a finished part.')
a.add_argument('job', help='job .json file')
a.add_argument('--goal', choices=['stiffness', 'strength'])
a.add_argument('--voxel', type=float, help='detail in mm; smaller is finer and slower')
a.add_argument('--iters', type=int)
a.add_argument('--certainty', type=float, help='0 = loads are a guess, 1 = loads are exact')
a.add_argument('--mass', type=float, help='target mass in grams')
a.add_argument('--out')
o = a.parse_args()
rep, out = run_job(o.job, o.voxel, o.iters, o.goal, o.out, log=lambda s: print(s, flush=True), load_certainty=o.certainty, mass_g=o.mass)
print(f"\nmass {rep['mass_g']} g (solid would be {rep['solid_g']} g)")
for c in rep['cases']:
    print(f"  {c['name']:<24} {c['stiffness_vs_baseline']:.2f}x as stiff as {rep['baseline']} of the same mass" + ('' if c['told_optimizer'] else '  (not told to optimizer)'))
print(f"safety factor {rep['safety_factor_uncalibrated']} (uncalibrated)   longest internal bridge {rep['longest_internal_bridge_mm']} mm   "
      f"open edges {rep['open_edges']}   {rep['seconds']} s\nwritten to {out}")
