"""Checks a request from the page and writes the job file. Shared by the PC app and the web version."""
import base64
import json

import numpy as np

from ribengine import geometry as geo
from ribengine.job import MATERIALS


def write_job(folder, d):
    t = np.frombuffer(base64.b64decode(d['tris']), '<f4').reshape(-1, 3, 3).astype(float)
    if not np.isfinite(t).all() or not len(t):
        raise ValueError('The STL has invalid coordinates.')
    if geo.volume(t) <= 0 or geo.open_edges(t):
        raise ValueError('This STL has holes in its surface. Repair it in your slicer or CAD program first.')
    j = d['job']
    if not j['fixed'] or not j['loads']:
        raise ValueError('Add at least one hold and one load.')
    if j['mode'] not in ('stiffness', 'strength', 'toughness', 'weight') or j['quality'] not in ('quick', 'medium', 'fine') or j['material'] not in MATERIALS:
        raise ValueError('Unknown setting.')
    if j.get('method', 'simp') not in ('simp', 'homogenization', 'limit'):
        raise ValueError('Unknown setting.')
    if j['mode'] == 'weight' and not j.get('sized', True):
        raise ValueError('Lightest needs a force on every load.')
    infill = float(j['infill'])
    if not 0 <= infill <= 30:
        raise ValueError('Base infill must be between 0 and 30%.')
    geo.write_stl(folder / 'part.stl', t)
    job = dict(part='part.stl', load_certainty=0.5, start='stress_lines', floor=True, spread=False, wall_growth=True, update='balance', skin_support=0.03, base_infill=round(infill) / 100, mass_g=float(j['mass_g'] or 1),
               fos=float(j['fos']), sized=bool(j.get('sized', True)), show='strength' if j.get('show') == 'strength' else 'weight', method=j.get('method', 'simp'), **{k: j[k] for k in ('fixed', 'loads', 'mode', 'quality', 'material', 'printer')})
    (folder / 'job.json').write_text(json.dumps(job), 'utf-8')
