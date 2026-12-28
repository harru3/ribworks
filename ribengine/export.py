"""Slicer-ready 3MF projects: the untouched part with sparse infill, plus a modifier that makes ribs and skin solid.

The modifier is a box around the part with the cavities cut out of it. Slicers only apply a modifier where it
overlaps the part, so everything except the cavities prints solid and the cavities get the sparse infill.
The part itself has 0 walls and the modifier has many: that makes the slicer run continuous lines along each rib
(checked in Bambu Studio 2.9). Only one extra top and bottom layer is asked for, because the modifier already makes the
skin solid; the usual five added 13% plastic to the test bracket."""
import zipfile

import numpy as np

_TYPES = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def _box(lo, hi):
    c = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * (hi - lo) + lo
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([c[[a, b, d]] for a, b, d_, e in q for a, b, d in ((a, b, d_), (a, d_, e))])


def _mesh(tris):
    v, i = np.unique(np.round(tris.reshape(-1, 3), 4), axis=0, return_inverse=True)
    t = i.reshape(-1, 3)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    return v, t


def _xml(v, t):
    return ('<mesh><vertices>' + ''.join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(p) for p in v) + '</vertices><triangles>'
            + ''.join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(p) for p in t) + '</triangles></mesh>')


def _save(path, model, name, config):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', _TYPES)
        z.writestr('_rels/.rels', _RELS)
        z.writestr('3D/3dmodel.model', model)
        z.writestr(name, config)


def _model(extra, body):
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
            + extra + body + '</model>')


def write_all(out, name, tris, cavity, base_infill):
    """Writes for_bambu_orca.3mf and for_prusaslicer.3mf. base_infill 0 leaves the cavities empty."""
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    a, b = _mesh(tris), _mesh(np.concatenate([_box(lo - 1, hi + 1), cavity]))
    pct = f'{round(base_infill * 100)}%'
    name = ''.join(c if c.isalnum() or c in ' -_' else '_' for c in name)
    place = '1 0 0 0 1 0 0 0 1 %.4f %.4f %.4f' % (128 - (lo[0] + hi[0]) / 2, 128 - (lo[1] + hi[1]) / 2, -lo[2])

    # Bambu Studio and OrcaSlicer: one object made of two parts
    meta = lambda k, v: f'<metadata key="{k}" value="{v}"/>'
    eye = meta('matrix', '1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1')
    _save(out / 'for_bambu_orca.3mf', _model(
        ' xmlns:BambuStudio="http://schemas.bambulab.com/package/2021"><metadata name="BambuStudio:3mfVersion">1</metadata>',
        f'<resources><object id="1" type="model">{_xml(*a)}</object><object id="2" type="model">{_xml(*b)}</object>'
        '<object id="3" type="model"><components><component objectid="1"/><component objectid="2"/></components></object></resources>'
        f'<build><item objectid="3" transform="{place}" printable="1"/></build>'),
        'Metadata/model_settings.config',
        '<?xml version="1.0" encoding="UTF-8"?>\n<config><object id="3">' + meta('name', name) + meta('extruder', 1)
        + meta('sparse_infill_density', pct) + meta('sparse_infill_pattern', 'gyroid') + meta('wall_loops', 0) + ''.join(
            meta(k, v) for k, v in (('top_shell_layers', 1), ('bottom_shell_layers', 1), ('top_shell_thickness', 0), ('bottom_shell_thickness', 0)))
        + '<part id="1" subtype="normal_part">' + meta('name', name) + eye + '</part>'
        + '<part id="2" subtype="modifier_part">' + meta('name', 'ribs (solid)') + eye + meta('sparse_infill_density', '100%')
        + meta('sparse_infill_pattern', 'zig-zag') + meta('wall_loops', 20) + '</part></object></config>')

    # PrusaSlicer: one mesh, split into volumes by triangle range
    v = np.concatenate([a[0], b[0]])
    t = np.concatenate([a[1], b[1] + len(a[0])])
    m = lambda kind, k, val: f'<metadata type="{kind}" key="{k}" value="{val}"/>'
    one = m('volume', 'matrix', '1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1')
    _save(out / 'for_prusaslicer.3mf', _model(
        ' xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06"><metadata name="slic3rpe:Version3mf">1</metadata>'
        '<metadata name="Application">PrusaSlicer-2.7.0</metadata>',
        f'<resources><object id="1" type="model">{_xml(v, t)}</object></resources><build><item objectid="1" transform="{place}" printable="1"/></build>'),
        'Metadata/Slic3r_PE_model.config',
        '<?xml version="1.0" encoding="UTF-8"?>\n<config><object id="1" instances_count="1">' + m('object', 'name', name)
        + m('object', 'fill_density', pct) + m('object', 'fill_pattern', 'gyroid') + m('object', 'perimeters', 0) + ''.join(
            m('object', k, v) for k, v in (('top_solid_layers', 1), ('bottom_solid_layers', 1), ('top_solid_min_thickness', 0), ('bottom_solid_min_thickness', 0)))
        + f'<volume firstid="0" lastid="{len(a[1]) - 1}">' + m('volume', 'name', name) + m('volume', 'volume_type', 'ModelPart') + one + '</volume>'
        + f'<volume firstid="{len(a[1])}" lastid="{len(t) - 1}">' + m('volume', 'name', 'ribs (solid)') + m('volume', 'modifier', 1)
        + m('volume', 'volume_type', 'ParameterModifier') + one + m('volume', 'fill_density', '100%') + m('volume', 'fill_pattern', 'rectilinear') + m('volume', 'perimeters', 20)
        + '</volume></object></config>')
