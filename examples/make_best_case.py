"""Three bulky parts whose load has to cross a wide hollow middle: the best case for ribs over walls."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from ribengine import export, geometry as geo

def spot(c, r, f): return {'faces': f, 'spot': {'center': c, 'radius': r}}
Z0, Z1, X0, X1 = [8, 9], [10, 11], [0, 1], [2, 3]        # triangle numbers of each box side (see export._box)
IDEAS = {
    'pedestal': ((70, 70, 50), [spot([x, y, 0], 7, Z0) for x in (9, 61) for y in (9, 61)], spot([35, 35, 50], 9, Z1), [0, 0, -500]),
    'wall_block': ((60, 80, 50), [spot([0, y, z], 7, X0) for y in (12, 68) for z in (10, 40)], spot([48, 40, 50], 8, Z1), [0, 0, -200]),
    'spacer': ((60, 60, 50), [spot([30, 30, 0], 9, Z0)], spot([30, 30, 50], 9, Z1), [0, 0, -500]),
}
for name, (size, fixed, on, F) in IDEAS.items():
    t = export._box(np.zeros(3), np.array(size, float))
    for f, ax, v in ((Z0, 2, 0), (Z1, 2, size[2]), (X0, 0, 0)):
        assert np.allclose(t[f][:, :, ax], v), name
    assert geo.volume(t) > 0 and geo.open_edges(t) == 0
    geo.write_stl(ROOT / f'examples/{name}.stl', t)
    solid = np.prod(size) * 1.24e-3
    (ROOT / f'examples/{name}.json').write_text(json.dumps(dict(part=f'{name}.stl', material='PLA', mass_g=round(.28 * solid, 1), goal='stiffness',
        load_certainty=.5, skin_mm=1.6, voxel_mm=1.6, base_infill=.05, start='stress_lines', floor=True, fixed=fixed,
        loads=[dict(name='load', force_N=F, on=on)]), indent=1))
