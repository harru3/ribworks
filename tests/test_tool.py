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
    inner = np.zeros_like(part); inner[2:-2, 2:-2, 2:-2] = True
    last = 0
    for vf in (.05, .1, .3, .6):
        e, _, mm = J.shell_print(part, part & ~inner, inner, vf, 1.0)
        fill = min(.1, vf); g = J.gyroid_ratio(fill); w = (e[inner] - g) / (1 - g)
        assert abs((w + (1 - w) * fill).mean() - vf) < 1e-9 and mm >= last
        last = mm


def test_progress_moves_forward():
    from ribtool.server import progress
    log = ['detail 2 mm', 'part 80 g', 'grid', 'growing ribs', '  9 stress lines traced', '  step   1/16  x', '  step  16/16  x', 'checking the finished design', 'comparing with thicker shells', 'slicing in Bambu Studio']
    for mode in ('stiffness', 'strength', 'toughness', 'weight'):
        seen = [progress(log[:n], mode)[0] for n in range(1, len(log) + 1)]
        assert seen == sorted(seen) and 0 < seen[0] and seen[-1] < 1
    assert progress(log[:6], 'stiffness')[1] == 'Growing ribs, step 1 of 16'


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
