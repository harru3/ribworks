# Strength method: plastic limit design (draft, 2026-12-29)

Code: `ribengine/limit.py`, tests: `tests/test_limit.py`. In the app since 5.20, as the goals strength and weight since 5.21, with one load. Simulation only, nothing printed.

**Rule:** a part fails when it cannot carry more load, not when its worst cube first reaches the limit.
Find the stress pattern that balances the load, stays inside the strength everywhere, and needs the least plastic.
This is a convex problem before the "solid or empty" step: one best answer, no bad local ones.

1. Skin and minimum infill are fixed.
2. Solve for the best plastic map, partly filled plastic allowed (`limit.ceiling`). This is the ceiling for this weight, up to what the fully solid part carries.
3. Make thinly spread plastic dearer step by step until it is solid or empty. No longer guaranteed best, but the gap to the ceiling is known.
   Plastic with nothing under it at 45 degrees gets dearer too, and the app's overhang rule makes the final cut.
4. Score the finished part separately (`limit.capacity`): "proven" (a balanced stress pattern was found) and "estimate" (where the solver is heading).
5. Holds and loads: skip a zone of a fixed size in mm (4), never a number of cubes.

## In the app: least weight for a safety factor
The load is fixed at yours times the safety factor and the weight comes out as the answer. It is laid out on cubes twice as big first, then
cleaned up at full detail: faster, and it fixes the 60 g failure below (17 to 30). The finished ribs are tested and the aim corrected until they hold.
The lightest normal print (2 to 22 walls, 5 to 20% infill) is judged the same way. Several loads still use the old worst-spot method.
The goals strength and weight give the same part. Weight compares it with the lightest normal print that is as strong, strength with the
strongest normal print of the same weight (walls plus 5 to 50% infill, thickness chosen to hit the weight).

Example block, 200 N, in the browser: safety factor 40 takes 70.7 g with ribs and 130.1 g without (46% lighter, about 4 min at medium detail).
The strongest normal print of 70.7 g reaches 14.8 (ribs +173%). PETG arm, 100 N, safety factor 3: 27.2 g reaches 3.1, the strongest normal
print of that weight 2.0 (+51%, about 6 min).
At a safety factor of 6 a normal print wins (40.6 against 44.7 g). Flat bracket at 12: about 22 g against 30.0 g.

## When the load leans
Load carried by the plain test block (no holes, about 83 g), designed for a straight load, as a multiple of 200 N:

| | straight | 15 degrees, worst way | 30 degrees, worst way |
|---|---|---|---|
| plastic limit design | 64.0 | 56.8 | 50.6 |
| stiffness ribs | 56.2 | 54.6 | 54.6 |
| even shell, 10% infill | 25.9 | 26.2 | 28.3 |

## Block at every weight, overhangs included (1.25 mm cubes, PLA, one load)
Load carried, as a multiple of the 200 N test load. Solver estimates for comparing designs, not safe loads: the proven part is lower, often by a third to a half.
Ribs from the older methods weigh 1 to 5% less than listed.

| g | many walls, 10% | best shell | old strength method | stiffness method | new method | best possible |
|---|---|---|---|---|---|---|
| 60 | 15 | 15 | 16 | 29 | **17** | 48 |
| 83 | 18 | 26 | 31 | 56 | **62** | 74 |
| 100 | 22 | 34 | 41 | 69 | **85** | 93 |
| 120 | 26 | 46 | 51 | 87 | **107** | 115 |
| 160 | 42 | 73 | 88 | 105 | **151** | 156 |
| 200 | 76 | 106 | 125 | 142 | **181** | 180 |
| 230 | 123 | 138 | 159 | 155 | **180** | 180 |
| 260 | 169 | 171 | 172 | 170 | **180** | 180 |

- 83 to 200 g: 1.7 to 2.5 times the best shell, and 10 to 44% above the stiffness method.
- 60 g: it fails. 17 against 29 for the stiffness method, far below the possible 48. Too little plastic is left for full struts after the solid-or-empty step.
- 230 g: still 31% above the best shell. 260 g: the part is nearly solid, so methods meet. The solid block carries about 180.

## First tests: block, 83 g PLA, 200 N, one load, no overhang rule
Score vs cube size (2.25 mm shell, 10% infill): 25.7 / 27.4 / 27.5 / 26.4 at 2.5 / 2 / 1.5 / 1.25 mm. Old worst-cube score: 22.1 at 2, 16.4 at 1.25.
Ceiling at 2.5 mm from different starts and steps: 79-85; separate check 81-82. Solid-or-empty version: 75.

| 1.25 mm cubes | g | carries (estimate) | proven |
|---|---|---|---|
| shell 2.2 mm, 10% | 83.5 | 25.7 | 17.8 |
| shell 1.6 mm, 15% | 82.2 | 25.7 | 17.2 |
| variable infill | 83.0 | 28.5 | 26.0 |
| ribs + variable infill | 83.0 | 30.7 | 16.1 |
| ribs today (stiffness method) | 82.1 | 57.2 | 37.0 |
| limit-load design | 85.2 | 66.6 | 53.4 |

## Ribs vs variable infill, all parts (gain over the best normal shell; load = estimate, not proven)
Variable infill is the strength version, except on the block (stiffness version).

| part | ribs: load / stiffness | variable infill | ribs + variable infill |
|---|---|---|---|
| block 83 g | +123% / 3.5x | +11% / 1.8x | +19% / 2.2x |
| bracket 30 g | +26% / 1.16x | -1% / 1.00x | +29% / 1.26x |
| long arm 70 g (ribs only 64 g) | +8% / 1.29x | +11% / 1.12x | +21% / 1.21x |
| slim arm 31 g PETG | +38% / 1.38x | +20% / 1.11x | +23% / 1.12x |

## Not covered yet
Very light parts (see 60 g), buckling of thin ribs, tilted loads, brittle snapping (PLA), a real print. One part only.

## Sources
- Herfelt, Poulsen, Hoang 2019, convex strength-based design: https://doi.org/10.1007/s00158-018-2108-y
- Mourad et al. 2025, several materials, step-by-step removal of partly filled plastic: https://doi.org/10.46298/jtcam.12427
- da Silva et al., splitting method for limit loads: https://run.unl.pt/bitstream/10362/184480/1/1-s2.0-S0266352X2400836X-main.pdf
- Bean, Vel, Lopez-Anido 2025, gyroid strength (abstract only read): https://link.springer.com/article/10.1007/s40964-025-01200-7
