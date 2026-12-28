"""Every sensible slicer recipe at the same plastic as a finished rib design: thicker shell plus gyroid from 0% up to 'all infill'.
python tools/slicer_mixes.py <job.json> <rib output folder>"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from ribengine import fem, job as J, optimize as opt
out = pathlib.Path(sys.argv[2]); r = json.loads((out / 'report.json').read_text()); h = r['voxel_mm']
q = J.prepare(sys.argv[1], h, log=lambda s: None, skin_mm=r['skin_mm'], mass_g=r['target_g'])
solid = np.load(out / 'design.npz')['solid']; b = r['base_infill']
frac = b + (1 - b) * float((solid & q.inner).sum() / q.inner.sum())
def test(e, where):
    us, c = q.flex(q.mat['E'] * e, q.every)
    f = max(float(opt.failure_terms((q.DB @ fem.gather(us[i], q.sl).T) * q.mat['E'], q.mat)[0][(where & ~q.near).reshape(-1)].max()) for i in q.user)
    return c, round(1 / f, 2)
rows = [('ribs', *test(np.where(q.inner, np.where(solid, 1.0, max(opt.E_MIN, J.gyroid_ratio(b) if b else 0)), q.skin.astype(float)), solid & q.part))]
e, w, x = J.normal_print(q.part, q.skin, q.inner, frac, h); rows.append((f'{x} walls, thin faces, 10%', *test(e, w)))
for fill in [f for f in (.05, .10, .15) if f < frac - .01] + [frac]:
    e, w, mm = J.shell_print(q.part, q.skin, q.inner, frac, h, fill); rows.append((f'{mm:.1f} mm shell, {fill:.0%} gyroid', *test(e, w)))
    print(rows[-1][0], flush=True)
(out / 'mixes.json').write_text(json.dumps(dict(names=q.names, rows=rows)))
for n, c, s in rows: print(f'{n:<28}', ' '.join(f'{rows[1][1][i] / c[i]:6.2f}' for i in range(len(c))), '  safety', s)
