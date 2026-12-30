# ribWorks

[![ribWorks: a block cut open to show the ribs inside](ribtool/og.png)](https://harru3.github.io/ribworks/)

**https://harru3.github.io/ribworks/**

ribWorks is a 3D printing infill optimization tool that grows structural ribs inside a 3D printed part. the outer shell of the part does not change, allowing it to be applied to any design without changes. 

ribWorks runs in your browser and your part is not uploaded.


## steps 

1. open an STL.
2. select material and optimization goal
3. select faces where the part is held and where it is loaded.
4. export file as 3mf project file for PrusaSlicer, Bambu Studio, or OrcaSlicer.

use chrome or edge. the solver runs on the graphics chip (WebGPU); without it, it still works but is much slower.

## efficacy

every result is compared with the best ordinary print of the same weight. if a thicker shell is just as good, the tool says so.

## limits

- everything here is simulated, do not rely on predicted safety factors for critical components.
- material values are typical
- buckling is not checked


## How it works

1. `ribengine/geometry.py` turns the STL into small cubes and locks the outer layer.
2. `ribengine/fem.py` simulates the part under every load. `web/gpu.mjs` does the same on the graphics chip.
3. `ribengine/optimize.py` moves plastic to where it works hardest, into ribs or thicker walls, and keeps ribs within 45 degrees so they print without supports.
4. `ribengine/job.py` adds loads you did not list, tests the finished design again and compares it with ordinary prints.

What was tried and what failed is in [NOTES.md](NOTES.md).


## related research and work

- [Wu et al., Infill Optimization for Additive Manufacturing](https://arxiv.org/abs/1608.04366), an early inspiration
- [Strecs3D](https://github.com/tomohiron907/Strecs3D): sets infill density from a stress analysis
- [BreakPoint](https://github.com/tilwassmer-oss/BreakPoint): strength checks and topology optimisation in the browser
- [Voxwerk](https://github.com/gaberdiel3d/Voxwerk): topology optimisation for printed parts

## license

MIT, see [LICENSE](LICENSE). `web/pyodide` holds unmodified [Pyodide](https://pyodide.org) and NumPy files under their own licences.
