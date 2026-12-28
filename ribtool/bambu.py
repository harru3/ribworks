"""Uses an installed Bambu Studio to turn our 3MF into a native project and to read the real sliced weight."""
import json
import os
import pathlib
import re
import subprocess
import tempfile

HOME = pathlib.Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Bambu Studio'
EXE, PROFILES = HOME / 'bambu-studio.exe', HOME / 'resources/profiles/BBL'


def printers():
    """0.4 mm printers, with the ones set up in Bambu Studio on this computer first."""
    if not EXE.exists():
        return []
    every = sorted(p.stem for p in (PROFILES / 'machine').glob('* 0.4 nozzle.json'))
    try:
        raw = (pathlib.Path(os.environ['APPDATA']) / 'BambuStudio/BambuStudio.conf').read_text('utf-8', 'ignore')
        conf = json.loads(raw[:raw.rfind('}') + 1])
        mine = [conf.get('presets', {}).get('machine', '')] + [m.get('model', '') + ' 0.4 nozzle' for m in conf.get('models', [])]
    except (OSError, ValueError, KeyError):
        mine = []
    first = [m for i, m in enumerate(mine) if m in every and m not in mine[:i]]
    return first + [p for p in every if p not in first]


def _flat(kind, name):
    d = json.loads((PROFILES / kind / f'{name}.json').read_text('utf-8'))
    base = _flat(kind, d['inherits']) if d.get('inherits') else {}
    base.update(d)
    base.pop('inherits', None)
    return base


def convert(src, dst, printer):
    """Returns {'sliced_g', 'print_time'}. Raises RuntimeError with a readable reason."""
    if printer not in printers():
        raise RuntimeError('that printer is not in your Bambu Studio')
    m = _flat('machine', printer)
    names = m.get('default_filament_profile') or ['Generic PLA']
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        for f, d in (('m', m), ('p', _flat('process', m['default_print_profile'])), ('f', _flat('filament', names[0]))):
            d['from'] = 'system'
            (t / f'{f}.json').write_text(json.dumps(d), 'utf-8')
        try:
            subprocess.run([str(EXE), '--load-settings', f"{t / 'm.json'};{t / 'p.json'}", '--load-filaments', str(t / 'f.json'), '--arrange', '1',
                            '--slice', '0', '--outputdir', str(t), '--export-3mf', 'o.3mf', str(pathlib.Path(src).resolve())], cwd=t, capture_output=True, timeout=300)
            res = json.loads((t / 'result.json').read_text('utf-8'))
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f'Bambu Studio did not finish ({type(e).__name__})')
        if res.get('return_code') != 0 or not (t / 'o.3mf').exists():
            raise RuntimeError(res.get('error_string', 'unknown slicing error'))
        head = (t / 'plate_1.gcode').open(encoding='utf-8', errors='ignore').read(6000)
        dst.write_bytes((t / 'o.3mf').read_bytes())
    g, h = re.search(r'total filament weight \[g\] : ([\d.]+)', head), re.search(r'total estimated time: ([^\n]+)', head)
    return dict(sliced_g=float(g[1]) if g else None, print_time=h[1].strip() if h else None)
