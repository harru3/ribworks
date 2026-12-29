# Project notes (26 Dec 2026)

Read this first when continuing on another computer or in a new Claude session.

## Goal
Fork a slicer (OrcaSlicer, later) that takes a finished part, holds, loads and a mass target, and generates ribs and
webs along the load paths. The outside never changes; the skin may only thicken inward. This is not just denser infill.

## Decisions
- Prove it in simulation on the three-hole bracket first, then do a print test, then OrcaSlicer.
- Goal selector: stiffness or strength. Strength mode is weak so far (+7% safety factor on the bracket).
- Baseline at ANY mass = x walls + 10% infill (wall count raised until the mass matches). Built into every report.
- Current trial mass: 40 g on the bracket, where the baseline is 11 walls.
- Use stress lines for a fast layout. Buckling check comes later.
- Lower arm: the 6-bolt circle inputs torque, the 4-bolt pattern carries the rest of the arm.
  Joint torque (10 N m) and load distance (233 mm) are guesses.

## Best case for ribs (27 Dec 2026)
Screened three bulky blocks at 28% of solid weight, coarse cubes (`examples/make_best_case.py`, `tools/ideas.py`).
Main-load stiffness, ribs over a 10% thicker shell: pedestal 1.63x, wall block 2.13x, spacer 2.81x. The spacer is trivial
(one solid column does it), so the wall block won. The pedestal got softer off-axis than the baseline.

Wall block, 60x80x50 mm, 83.3 g, 1.25 mm cubes, 200 N down near the front edge, vs 6 walls + 10% (`tools/slicer_mixes.py`):
| | main | off-axis x | off-axis y | skin push | safety |
|---|---|---|---|---|---|
| ribs, 5% | 3.19 | 1.83 | 1.42 | 0.55 | 15.4 |
| 2.6 mm shell, 5% | 0.93 | 1.47 | 1.36 | 0.59 | 12.8 |
| 2.1 mm shell, 10% | 1.10 | 1.31 | 1.22 | 1.02 | 18.8 |
| 1.6 mm shell, 15% | 1.24 | 1.14 | 1.09 | 1.52 | 18.6 |
| 1.2 mm shell, 18% | 1.13 | 0.95 | 0.95 | 1.59 | 13.7 |

Ribs win stiffness only, not strength. The load is a round spot on a thin skin, so part of the gain is ribs propping up that spot.

## Bracket weight sweep, 20 to 65 g (27 Dec 2026)
`tools/mass_sweep.py`, 0.8 mm cubes, results in `examples/out/sweep`. Main load: ribs + 5% are 5 to 22% stiffer than walls + 10%, but
-3% to +5% against a smooth shell + 5% (a tie). That shell is safer at 9 of 10 weights. Shell + 5% beats shell + 10%: use it as the rival.

## Block weight sweep and load position (27 Dec 2026)
`tools/block_sweep.py`, 1.25 mm cubes, `examples/out/block`. Main load, ribs over the stiffest other recipe: 60 g 0.86x, 83 g 2.56x,
100 g 2.85x, 120 g 2.63x, 160 g 2.11x, 200 g 1.72x, 230 g 1.54x, 260 g 1.28x. Off-axis about equal from 160 g.
At 83 g: load spread wide 1.94x, load above a side wall 1.13x (and ribs less safe). So ribs need a load that enters mid-face, away
from the walls, and enough mass for ribs to reach the supports (13% of the inside worked, 4.5% did not).

## Tool (`ribtool/`)
Export: 3MF = original part at 5% infill, 0 walls, plus a modifier (box minus cavities) at 100% infill, 20 walls. Bambu Studio
crashes if a 3MF is tagged as its own without its private extras, so the plain file is untagged and `bambu.py` converts it.

On the bracket at 24 g the strength method gave safety factor 11.3 and the stiffness method 14.1, so Strongest runs both and
keeps the safer one. Lightest (300 N, target 6) gave 43 g at 7.1, where a thicker shell of the same weight has 8.5: no gain there.
Safety factors jump between runs because they depend on one worst spot.

## READ FIRST: corrected 40 g result (27 Dec 2026)
All four re-simulated with the same checks and the same plastic (39.23 g in voxels, about 40 g as a smooth mesh). Stiffness vs baseline:
| | main | lengthwise | sideways | skin push | safety |
|---|---|---|---|---|---|
| 11 walls, 10% | 1.00 | 1.00 | 1.00 | 1.00 | 7.1 |
| smooth thicker shell, 10% | 1.14 | 1.02 | 1.41 | 1.36 | 10.0 |
| smooth hollow shell | 1.22 | 1.08 | 1.43 | 0.20 | 11.5 |
| ribs, 5% | 1.22 | 1.01 | 1.43 | 1.43 | 10.7 |

The older thick-shell numbers below used rough (randomly filled) inner walls and understated the shell, especially its safety
factor. Always compare new designs with `tools/shells.py` at equal voxel mass. Decided: bare-minimum experimental tool,
stiffness matters most, no break tests for now.

## Results (bracket, stiffness, simulated)
40 g, 5% gyroid + ribs (`infill_ribs`, 30 steps), relative to each alternative of the same mass:
| | vs baseline (11 walls, 10%) | vs thicker walls AND top/bottom, 10% | vs thick hollow shell |
|---|---|---|---|
| Hanging weight | 1.22x | 1.10x | 1.01x |
| Off-axis x (lengthwise) | 1.01x | 1.02x | 0.95x |
| Off-axis z (sideways) | 1.43x | 1.03x | 1.01x |
| Skin push | 1.43x | about 1.12x | far stiffer |
| Safety factor (uncalibrated) | 10.7 vs 7.1 | 10.7 vs 8.1 | 10.7 vs 8.0 |

The thick-shell numbers came from one-off designs (`examples/out/trials/walls*_40g` on the laptop; the option was removed).
18.6 g (baseline 2 walls, 10%), older settings: pure ribs 1.24/0.80/0.88x, 5% + ribs 1.08/0.99/1.04x.
Lower arm 41.9 g (baseline 2 walls, 10%), pure ribs against simulated gyroid: 1.21/1.12/1.06x.

Pure ribs at 40 g has NO result: the final check failed to converge once and the design was lost. The check is now
sturdier and saves the design first, but the original failure was not reproduced, so the fix is unconfirmed.

## Next steps
1. Run `python tools/trials.py ribs 40`, then `python tools/trials.py infill_ribs 28`.
2. Speed: a step is roughly set_E 1/3, solves 1/3, MMA 1/3. MMA is single-core. Coarse-to-fine is not built yet.
3. Open `for_prusaslicer.3mf` in PrusaSlicer to check it (not installed on the laptop).
4. Print test: ribs vs baseline at the same mass, loaded until they break.
5. Later: buckling check, adaptive cubic infill, OrcaSlicer.

## Known limits
Nothing has been checked against a real print. `base_infill` designs need the 3MF; the STL has no infill between ribs.
RIBENGINE_THREADS sets the thread count (default: cores minus 2). OpenBLAS was very slow with multithreaded small solves on the Snapdragon laptop, so `ribengine/__init__.py` limits it to one thread.

## Wall arm (tools/arm_sweep.py, 1.6 mm cubes, 200 N spread evenly along the pin)

Ribs + 5% against the stiffest other recipe: 200 g 1.38x, 270 g 1.39x, 340 g 1.13x, 420 g 1.24x, 500 g 1.22x, 600 g 1.20x.
The rival is walls + 10% up to 420 g, then a thick shell + 5%. Safety factor, ribs / best other: 8.6/19.2, 15.1/24.5, 25.0/24.9,
37.9/30.7, 31.0/37.1, 54.9/48.2. Not tested: a stiff pin that loads the side faces more, or finer cubes.

## Browser version: speed test (2026-12-27)
Pyodide 314.0.8 + NumPy 2.4.6 runs the engine unchanged, except that ThreadPoolExecutor is replaced by a serial stand-in. Same laptop, Quick:
block 83 g: desktop 52 s, desktop one core 106 s, browser 262 s. Bracket 24 g: 58 s, 115 s, 259 s. Results match the desktop (block Load 1 1.708x both; bracket 0.989x both).
Start-up 2 s from local files; 200 MB memory (block). One stiffness-operator step, 147k cubes: NumPy in browser 65 ms, desktop about 11 ms (measured while the
browser test was also running), WebGPU 1.6 ms (batched, Adreno GPU), relative difference 9e-8. Test page: tools/webtest (needs the pyodide folder, app.zip and the job folders beside it).
Idea not tried: the optimiser never starts from a thick shell, only compares with one at the end. Start from it too and keep the winner.

## New rib recipe and WebGPU (2026-12-27, later the same day)
Stiffness against the best ordinary print of the same weight, Quick, your load (block 83.3 g / bracket 24.3 g):
old recipe 1.71 / 0.99; no spread rule 1.94 / -; perimeter may grow 1.02 / 1.13; both 1.51 / 1.14; both + `update=balance` 1.57 / 1.11;
**both + balance + skin_support 0.03, 30 steps 1.97 / 1.15** (off-axis 1.40, 1.29 / 0.97, 1.12). No-rules bound (`ideal`, not printable): 2.61 / 1.20.
Dropped: shell start 1.18 / 1.15, fixed wall/rib split 1.76 / 1.11, ribs then walls 1.66 / 1.07, overhangs allowed (within 0.03), even start 1.13 / 1.14.
MMA was unstable on these jobs (objective rose 6x, material swung 11-101% of budget). `balance` is an optimality-criteria step that
meets the budget by building each candidate. The numbers before "balance" above were measured with the unstable update.
Infill 1/2/3/4/5%: block 2.25/2.24/2.20/2.11/1.97, bracket 1.16/1.16/1.17/1.15/1.15. Gyroid stiffness below 10% is extrapolated. Default is now 3%.
Strongest tries strength (from a shell), stiffness and the plain shell: bracket safety 17.1 vs 12.8, block 38.2 vs 38.3 (the shell wins).
Lightest: finds the lightest shell first, then tries ribs lighter: bracket, 200 N, target 10: ribs 33.3 g, shell 41.6 g.
Solver: the smoother's eigenvalue is now updated with every design; before, it was measured once and could make the solver diverge.
WebGPU (web/gpu.mjs, web/gpu.py): same results as the desktop (bracket 1.168 both), bracket 50 s against 85 s on the desktop. Needs Chrome or Edge (JSPI);
otherwise it falls back to the slow solver. Build with `python web/build.py`, view with `--serve`. Method tests: tools/methods.py.

## Toughest goal (2026-12-27, v5.03)
Goal = energy put in before the first crack = flex / (2 x peak use^2), worst load; it does not depend on the size of the load. Nothing after the first crack is modelled.
Against the toughest ordinary print, 24 steps, 3% infill, bracket / block: toughness from a shell 1.50 / 0.31, 95% share 1.54 / 0.30, no floor 1.52 / 0.57,
from stress lines 1.30 / 0.29, the stiffness recipe 1.04 / 0.14, strength from a shell (5% infill) 1.61 / 0.42, plain shell 1.00 / 1.00.
So the strength design is as tough as the toughness design. Toughest tries both and the plain shell, and keeps the best (the shell on the block).
Web version on another PC: `python web/build.py`, then `python desktop/build.py --web` makes a zip with its own Python and a small local server (web/launch.py).

## Materials (2026-12-28, v5.17)
One table, `MATERIALS` in `ribengine/job.py`; the page's densities are checked against it by a test. Rounded from printed test bars, none measured here:
- ABS: Bambu (1.05 g/cm3, strength 41 flat / 32 upright, annealed) and Ultimaker (stiffness 1680 stretched / 2070 bent, strength 39). Bambu's 3800 MPa stiffness was left out: its own bending value is 1880.
- ASA: Bambu 2450 / 2120 MPa, 37 / 31; Polymaker 2170-2380 / 1970, 39-44 / 30-32. Density 1.07 from other makers' sheets.
- PC: Bambu 1.20, 2110 / 1450 MPa, 62 / 56; Ultimaker 2050-2310, 60-63. Upright strength lowered to 35: Bambu's bars were annealed, most prints are not.
- TPU 95A: Ultimaker 67 / 56 MPa, breaks at 24 / 6.4, no yield. Bambu lists only 9 MPa stiffness. Stiffness gains do not depend on it (everything scales), the safety factor is rough because TPU stretches far.
Sideways squeeze (nu) and layer shear are typical guesses. Plain beam against theory: 0.97-0.98 for all six.
Bracket, coarse cubes, same density: ribs 1.29-1.33x stiffer than the best ordinary print in PLA, ABS, ASA, PC and TPU.

## Homogenization (2026-12-28, branch `homogenization`)
Second method (`ribengine/homog.py`, "Method" in the page). Three stages: (1) on cubes twice as big, every spot gets a pattern of two crossing
families of upright walls; their thickness and direction are optimised with a stiffness known in closed form (24 steps). (2) The map is drawn as real
walls (a smooth field whose whole numbers are the walls, 10 cubes apart, none thinner than 1.25 cubes). (3) 12 steps of the normal method clean them up,
then the same finish, overhang rule, weight match and comparison as SIMP.
Is it really the map that helps? Control: SIMP on the same big cubes, then the same 12 steps: block 2.02x. With the map: 3.7-3.8x. Without the clean-up the walls bend
0.029-0.033 mm, with it 0.024-0.027.
Spacing 6/10/16/25 mm on the block: 3.45/3.72/3.81/3.47x.
Making walls too thin to print count as weak during stage 1 made the result worse (0.040-0.056 mm on the map).
Zones of different gyroid density, the other candidate: 0.0217 mm if solid zones may sit on 5% infill (about half of the solid hangs in the air), 0.0266 on 10%,
0.0372 on 15%, 0.0514 if capped at 50% density. Dropped.
In the browser, stiffness vs the best ordinary print, medium, 3% infill (SIMP / homogenization):
block 82 g, seven runs each at 81.8-82.3 g, 3.01-3.67 (mean 3.27) / 3.65-3.87 (mean 3.79) (quick - / 3.21, fine 3.13 / 3.73), bracket 28 g 1.18 / 1.31-1.35, wall arm 340 g bends 0.119 / 0.116 mm but is weaker (safety 28.7 / 21.4).
SIMP on the block lands on quite different designs depending on tiny weight changes and even the ORDER in which the load's triangles are listed (same part, same holes; repeats are identical). Not tracked down.
Other goals: bracket safety 8.79 / 8.48, toughness 1.59 / 1.41, lightest for safety 7 25.7 / 28.0 g; block safety 20.3 / 24.5 (an ordinary print: 28.5). SIMP stays the default.
Time at medium, stiffness: block about 125 / 90 s. Bambu slices the block at 80.7 g for 82.0, 3 h 13 min.

## Safety check, baseline and the strength/weight goal (2026-12-28, 5.18)
The old check skipped wall voxels less than half full, so some ordinary shells looked up to twice as strong as they are. `job.Breaking` now judges
every bit of wall as a thin layer on the outer side of its voxel. Block 60 g, 1.73 mm shell on 5% infill, voxels 1.25 / 1.0 / 0.8 mm: old 14.0 / 7.0 / 6.4,
new 9.0 / 7.2 / 6.4. Thin walls still score high on big voxels. Infill is taken never to break. Strength numbers above this section used the old check.
Baseline: as many walls as fit, 1.2 mm top and bottom (was 0.9), 10% gyroid.
Goals on the page: stiffness, strength/weight (lightest design that reaches a minimum safety factor), toughness. Homogenization only for stiffness.
Strength goal at equal weight, old check, block 60 / 83 / 120 g and bracket 30 g: today 5.4 / 9.1 / 11.0 / 9.6; continuation (even grey start, penalty 1 to 3)
8.9 / 15.2 / 27.6 / 7.5; from the stiffness design 8.5 / 18.6 / 24.7 / 8.6; stiffness method 9.4 / 17.0 / 38.4 / 7.2.

## Strength/weight uses the new solver (2026-12-29, 5.19)
`optimize.lightest` (goal "light"): weight is the goal, safety a limit; continuation, then a polish of the printable design.
Compared with `job.lightest_plain`, the lightest ordinary print that is as safe: 2 to 22 walls, a 1.2 mm top or an even shell, 5 to 20% infill.
Safety check: slivers of wall behind a fuller voxel are averaged with it. In 5.18 they gave false weak spots in inside corners (block, 1.5 mm voxels:
3 walls 18.4, 4 walls 8.0). Scores now rise with wall thickness, but still depend on voxel size (block shell 2.25 mm, 10%: 20.6 / 16.4 / 9.6 at 1.5 / 1.25 / 1.0 mm).
Not settled: block at safety 20 is about a tie at quick detail (normal 85 g, ours 88 g). The bracket was not rerun with this check.
