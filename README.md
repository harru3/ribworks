# ribWorks

Grows ribs inside a 3D printed part, shaped by the loads it has to carry. **The outside of your part does not change.**

**Try it: https://harru3.github.io/ribworks/**

It runs in your browser. Your part is never uploaded.

1. Open an STL.
2. Click where it is held and where it is loaded.
3. Pick a goal: Stiffest, Strongest, Toughest or Lightest.
4. Download a file for PrusaSlicer, Bambu Studio or OrcaSlicer.

Use Chrome or Edge on a computer. The solver runs on the graphics chip (WebGPU); without it, it still works but is much slower.

## Does it help?

Every result is compared with the best ordinary print of the same weight (thicker walls plus infill). Two examples, at 3% base infill:

| Part | Stiffness | Strength |
|---|---|---|
| Wall block | 2.2x | no gain, a thick shell is as strong |
| Bracket | 1.17x | about 1.3x |

If a thicker shell is just as good, the tool says so.

## Limits

- **Everything here is simulated. Nothing has been checked against a real print yet**, so don't rely on it where a failure could hurt someone.
- Material values are typical, not measured. The stiffness of infill below 10% is an estimate.
- Buckling is not checked, and bolts are treated as glued to their holes.
- "Toughest" means energy absorbed before the first crack, not what happens after it.
- The safety factor is for comparing designs, not a guarantee.

## How it works

1. `ribengine/geometry.py` turns the STL into small cubes and locks the outer layer.
2. `ribengine/fem.py` simulates the part under every load. `web/gpu.mjs` does the same on the graphics chip.
3. `ribengine/optimize.py` moves plastic to where it works hardest, into ribs or thicker walls, and keeps ribs within 45 degrees so they print without supports.
4. `ribengine/job.py` adds loads you did not list, tests the finished design again and compares it with ordinary prints.

What was tried and what failed is in [NOTES.md](NOTES.md).

## Run it yourself

With Python 3 and NumPy (`pip install -r requirements.txt`):

```
python web/build.py
python web/build.py --serve
```

Then open http://localhost:8772. To run the engine without the page: `python -m ribengine examples/bracket.json --goal stiffness`.
Tests: `python tests/test_fem.py`, and the same for `test_optimize.py`, `test_job.py` and `test_tool.py`.

## Related work

- [Wu et al., Infill Optimization for Additive Manufacturing](https://arxiv.org/abs/1608.04366), an early inspiration
- [Strecs3D](https://github.com/tomohiron907/Strecs3D): sets infill density from a stress analysis
- [BreakPoint](https://github.com/tilwassmer-oss/BreakPoint): strength checks and topology optimisation in the browser
- [Voxwerk](https://github.com/gaberdiel3d/Voxwerk): topology optimisation for printed parts

## License

MIT, see [LICENSE](LICENSE). `web/pyodide` holds unmodified [Pyodide](https://pyodide.org) and NumPy files under their own licences.
