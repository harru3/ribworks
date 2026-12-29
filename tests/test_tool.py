import sys, pathlib, json, re, tempfile, zipfile
import xml.etree.ElementTree as ET
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import ribengine
import numpy as np
from ribengine import export, geometry as geo, job as J


def test_picked_spot_marks_only_nearby_surface_nodes():
    h, t = 1.0, export._box(np.zeros(3), np.array([20., 16., 10.]))
    pts = np.stack(np.meshgrid(*[np.arange(-2, n + 3) * h for n in (20, 16, 10)], indexing='ij'))
    on = ((pts >= 0).all(0)) & (pts[0] <= 20) & (pts[1] <= 16) & (pts[2] <= 10)
    m, d = J.select_nodes({'faces': [10, 11]}, pts, on, h, t)              # whole top
    assert m.sum() == 21 * 17 and (pts[2][m] == 10).all() and np.allclose(d[:, m].T, [0, 0, -1])
    m, _ = J.select_nodes({'faces': [10, 11], 'spot': {'center': [10, 8, 10], 'radius': 4}}, pts, on, h, t)
    r = np.hypot(pts[0][m] - 10, pts[1][m] - 8)
    assert r.max() <= 5 and m.sum() >= 45 and (pts[2][m] == 10).all()


def test_smooth_shell_has_the_right_mass():
    part = np.zeros((26, 22, 18), bool); part[1:-1, 1:-1, 1:-1] = True
    outer = part.copy(); outer[2:-2, 2:-2, 2:-2] = False
    last = 0
    for vf in (.05, .1, .3, .6):
        e, _, mm = J.shell_print(part, outer, vf, 1.0)
        fill = min(.1, vf); g = J.gyroid_ratio(fill); w = (e[part] - g) / (1 - g)
        assert abs((w + (1 - w) * fill).mean() - vf) < 1e-9 and mm >= last
        last = mm


def test_best_way_up_keeps_bending_out_of_the_layers():
    import base64
    from ribtool import orient
    c = np.array([[[0, 0, 0], [60, 14, 12]][i][0:1] + [[0, 0, 0], [60, 14, 12]][j][1:2] + [[0, 0, 0], [60, 14, 12]][k][2:3] for i in (0, 1) for j in (0, 1) for k in (0, 1)], '<f4')
    t = c[np.array([[0,1,3],[0,3,2],[4,7,5],[4,6,7],[0,5,1],[0,4,5],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])]
    from ribengine import geometry as geo
    t = t if geo.volume(t.astype(float)) > 0 else t[:, ::-1]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); end = lambda s: dict(faces=np.nonzero(n[:, 0] * s > 1)[0].tolist())
    job = dict(fixed=[end(-1)], loads=[dict(name='Load 1', on=end(1), force_N=[0, -50, 0])], sized=True, mode='stiffness', quality='quick', material='PLA', mass_g=5, fos=1, infill=3, printer=None)
    x, y, z = orient.score(dict(tris=base64.b64encode(np.ascontiguousarray(t, '<f4').tobytes()).decode(), job=job, ups=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    print('  safety standing on end', x, 'on edge', y, 'flat', z)      # the load is parallel to the bed on end and flat
    assert x < 0.8 * min(y, z)
    sig, mat = np.random.default_rng(0).normal(size=(6, 50)), dict(strength_xy=50., strength_z=28., shear_z=25.)
    from ribengine import optimize as opt
    assert np.allclose(orient.failure(sig, mat, [0, 0, 1]), opt.failure_terms(sig, mat)[0])


def test_page_and_engine_agree_on_materials():
    import pathlib, re
    from ribengine.job import MATERIALS
    page = (pathlib.Path(__file__).parents[1] / 'ribtool' / 'index.html').read_text('utf-8')
    shown = {v: float(g) for v, g in re.findall(r'<option value="(\w+)" data-g="([\d.]+)"', page)}
    assert shown == {k: m['density'] for k, m in MATERIALS.items()}


def test_progress_moves_forward():
    from ribtool.server import progress
    log = ['detail 2 mm', 'part 80 g', 'grid', 'growing ribs', '  9 stress lines traced', '  step   1/16  x', '  step  16/16  x', 'checking the finished design', 'comparing with thicker shells', 'slicing in Bambu Studio']
    for mode in ('stiffness', 'strength', 'toughness', 'weight'):
        seen = [progress(log[:n], mode)[0] for n in range(1, len(log) + 1)]
        assert seen == sorted(seen) and 0 < seen[0] and seen[-1] < 1
    log[1:1] = ['  pattern   1/24  x', '  pattern  24/24  x', 'pattern ready']
    for mode in ('stiffness', 'strength', 'toughness', 'weight'):
        seen = [progress(log[:n], mode)[0] for n in range(1, len(log) + 1)]
        assert seen == sorted(seen) and 0 < seen[0] and seen[-1] < 1
    assert progress(log[:2], 'stiffness')[1] == 'Finding the best pattern, step 1 of 24'
    del log[1:4]
    two = ['part 80 g', 'growing ribs', '  step  16/16  x', 'checking the finished design', 'comparing with thicker shells', 'strength method: safety factor 9.0', 'part 80 g', 'growing ribs']
    for before in ([], ['  pattern  24/24  x', 'pattern ready']):       # never backwards between two designs
        seen = [progress(before + two[:n], 'strength')[0] for n in range(1, len(two) + 1)]
        assert seen == sorted(seen)
    assert progress(log[:6], 'stiffness')[1] == 'Growing ribs, step 1 of 16'


def test_lightest_plain_print_passes_and_has_the_right_mass():
    import json, pathlib
    from types import SimpleNamespace
    from ribengine import job as J
    from ribtool.server import progress
    q = J.prepare(pathlib.Path(__file__).parents[1] / 'examples' / 'bracket.json', 2.5, log=lambda s: None)
    easy, _ = J.lightest_plain(q, 0.01, lambda s: None)
    assert easy['walls'] == 2 and q.skin_g < easy['mass_g'] < q.solid_g
    hard, best = J.lightest_plain(q, easy['safety'] * 1.01, lambda s: None)
    assert hard is None or (hard['mass_g'] >= easy['mass_g'] and hard['safety'] >= easy['safety'])
    assert J.lightest_plain(q, 1e6, lambda s: None)[0] is None and best > 0
    log = ['detail 2 mm', 'search: 2 walls', 'search: 3 walls', 'part 80 g', 'growing ribs', '  step   1/40  x', '  step  40/40  x', '  polish  1/24  x', '  polish 24/24  x', 'checking the finished design', 'comparing with thicker shells']
    seen = [progress(log[:n], 'weight')[0] for n in range(1, len(log) + 1)]
    assert seen == sorted(seen) and 0 < seen[0] and seen[-1] < 1


def test_second_copy_gets_its_own_port():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from ribtool.server import start
    old = ThreadingHTTPServer(('127.0.0.1', 0), BaseHTTPRequestHandler)      # shares its port, as older versions did
    new, port = start(old.server_port)
    again, other = start(old.server_port)
    assert len({old.server_port, port, other}) == 3
    for s in (old, new, again):
        s.server_close()


def test_slicer_files_hold_the_part_and_its_cavity():
    part = export._box(np.zeros(3), np.array([20., 16., 10.]))
    cav = export._box(np.array([5., 5., 3.]), np.array([15., 11., 7.]))[:, ::-1]   # facing inward, as cavities are
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d); export.write_all(d, 'a & b', part, cav, .05)
        for f, cfg in (('for_bambu_orca.3mf', 'model_settings'), ('for_prusaslicer.3mf', 'Slic3r_PE_model')):
            with zipfile.ZipFile(d / f) as z:
                root, conf = ET.fromstring(z.read('3D/3dmodel.model')), z.read(f'Metadata/{cfg}.config').decode()
            ET.fromstring(conf); ns = {'m': root.tag[1:].split('}')[0]}; vols, tris = [], []
            for mesh in root.findall('.//m:mesh', ns):
                v = np.array([[float(p.get(k)) for k in 'xyz'] for p in mesh.findall('.//m:vertex', ns)])
                tris.append(v[np.array([[int(q.get(k)) for k in ('v1', 'v2', 'v3')] for q in mesh.findall('.//m:triangle', ns)])])
            if cfg.startswith('Slic3r'):
                ids = [tuple(map(int, q)) for q in re.findall(r'firstid="(\d+)" lastid="(\d+)"', conf)]
                assert ids[-1][1] == len(tris[0]) - 1
                tris = [tris[0][a:b + 1] for a, b in ids]
            assert np.isclose(geo.volume(tris[0]), 3200) and np.isclose(geo.volume(tris[1]), 22 * 18 * 12 - 240)
            assert '5%' in conf and '100%' in conf


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('PASS', k)
