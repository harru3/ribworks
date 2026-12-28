"""Re-simulates the saved 40 g rib design or the baseline with the same checks as tools/shells.py.   python tools/recheck.py <ribs|base> [mass g]"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
import ribengine  # noqa
import numpy as np
from ribengine import fem, job as J, optimize as opt
T = ROOT / 'examples/out/trials'
q = J.prepare(ROOT / 'examples/bracket.json', 0.8, log=lambda s: None, mass_g=float(sys.argv[2]) if len(sys.argv) > 2 else 40, skin_mm=0.8)
if sys.argv[1] == 'ribs':
    solid = np.load(T / 'infill_ribs_40g/design.npz')['solid']; fill = .05
    e = np.where(q.inner, np.where(solid, 1.0, J.gyroid_ratio(.05)), q.skin.astype(float)); f_in = solid[q.inner] + .05 * ~solid[q.inner]
else:
    e, solid, _ = J.normal_print(q.part, q.skin, q.inner, q.vf, 0.8); fill = .1; f_in = np.array([q.vf])
us, c = q.flex(q.mat['E'] * e, q.every); idx = []
for i in q.user:
    f, _ = opt.failure_terms((q.DB @ fem.gather(us[i], q.sl).T) * q.mat['E'], q.mat)
    f = f[(solid & q.part & ~q.near).reshape(-1)]; idx.append([float(f.max()), float(np.sort(f)[-20:].mean()), float(np.quantile(f, .999))])
r = dict(fill=fill, voxel_mass_g=round(float(q.skin_g + f_in.mean() * (q.solid_g - q.skin_g)), 2), compliance=c, safety=round(1 / max(i[0] for i in idx), 2), safety_worst20=round(1 / idx[0][1], 2), safety_p999=round(1 / idx[0][2], 2))
np.savez_compressed(T / f'recheck_{sys.argv[1]}.npz', solid=solid & q.part, part=q.part, h=0.8, report=json.dumps(r)); print(sys.argv[1], r)
