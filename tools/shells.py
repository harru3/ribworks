"""Simulates smooth thicker shells (walls, top and bottom) on the bracket, to compare with a finished rib design.
python tools/shells.py <infill, 0 or 0.10> <out.npz> [mass g]"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
import ribengine  # noqa
import numpy as np
from ribengine import fem, job as J, optimize as opt

fill, out, mass = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
q = J.prepare(ROOT / 'examples/bracket.json', 0.8, log=lambda s: None, mass_g=mass, skin_mm=0.8)
d = np.where(np.pad(q.part, 1), 1e9, 0.0)
for ax in range(3):                                      # 3D distance to the outside
    d = np.moveaxis(d, ax, 0); i = np.arange(len(d))
    d = np.moveaxis(np.stack([(d + ((i - k) ** 2)[:, None, None]).min(0) for k in i]), 0, ax)
d = np.round(np.sqrt(d)[1:-1, 1:-1, 1:-1], 6)
want = (q.vf - fill) / (1 - fill) * q.inner.sum()
level, count = np.unique(d[q.inner], return_counts=True); full = np.cumsum(count); n = int(np.searchsorted(full, want))
w = np.where(q.inner & (d < level[n]), 1.0, 0.0)
w[q.inner & (d == level[n])] = part = (want - (full[n] - count[n])) / count[n]      # innermost layer is partly thick
soft = max(opt.E_MIN, J.gyroid_ratio(fill) if fill else 0)
E = q.mat['E'] * np.where(q.inner, w + (1 - w) * soft, q.skin.astype(float))
us, c = q.flex(E, q.every)
solid, worst, idx = q.skin | (w == 1), 0, []
for i in q.user:
    f, _ = opt.failure_terms((q.DB @ fem.gather(us[i], q.sl).T) * q.mat['E'], q.mat)
    f = f[(solid & ~q.near).reshape(-1)]; worst = max(worst, float(f.max())); idx.append([float(np.sort(f)[-20:].mean()), float(np.quantile(f, .999))])
m = q.skin_g + (w + (1 - w) * fill)[q.inner].mean() * (q.solid_g - q.skin_g)
r = dict(fill=fill, mass_g=round(float(m), 2), shell_mm=round(float((level[n] - 1 + part) * 0.8), 2), compliance=c, safety=round(1 / worst, 2), safety_worst20=round(1 / idx[0][0], 2), safety_p999=round(1 / idx[0][1], 2))
np.savez_compressed(out, solid=q.skin | (w >= .5), part=q.part, h=0.8, report=json.dumps(r)); print(r, 'top/bottom solid layers', int((w[60, 30] >= .5).sum()))
