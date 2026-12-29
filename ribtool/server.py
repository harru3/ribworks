"""Rib tool: a small local app.   python -m ribtool.server      (only reachable from this computer)"""
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).parent
PORT = 8770
RUNS = ROOT / 'runs'
FILES = {'part_with_ribs.stl', 'for_bambu_orca.3mf', 'for_prusaslicer.3mf', 'bambu_project.3mf', 'report.json'}
state = {'proc': None, 'dir': None, 'start': 0, 'mode': '', 'stopped': False}


def begin(d):
    from ribtool import check
    if state['proc'] and state['proc'].poll() is None:
        raise ValueError('A run is already going. Stop it first.')
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', d.get('name') or 'part')[:40]
    folder = RUNS / f'{time.strftime("%Y%m%d-%H%M%S")}-{name}'
    folder.mkdir(parents=True)
    try:
        check.write_job(folder, d)
    except Exception:
        shutil.rmtree(folder)                            # nothing useful in it
        raise
    log = open(folder / 'log.txt', 'w', encoding='utf-8')
    state.update(stopped=False, dir=folder, mode=d['job']['mode'], start=time.time(), proc=subprocess.Popen(
        [sys.executable, '-m', 'ribtool.runner', str(folder)], cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT))


def progress(lines, mode):
    """(share done, what is happening), read from the runner's log."""
    searches = sum(l.startswith('search: ') for l in lines)
    start = max([i for i, l in enumerate(lines) if l.startswith('part ')], default=None)
    lo, hi = 0.20, 0.95                                  # the slice of the bar that belongs to the current rib run
    k = [l for l in lines if l.startswith('  pattern')]
    if mode == 'weight':
        if start is None:
            return 0.10 + 0.005 * min(searches, 19), f'Trying normal prints, number {searches + 1}'
    if k:
        if 'pattern ready' not in lines:
            n, m = map(int, re.match(r'\s*pattern\s+(\d+)/(\d+)', k[-1]).groups())
            return 0.20 + 0.20 * n / m, f'Finding the best pattern, step {n} of {m}'
        lo = 0.40
    ends = [i for i, l in enumerate(lines) if re.match(r'\w+ method: safety', l)]
    tries = 3 if mode in ('strength', 'toughness') else 1
    if tries > 1:                                        # several designs in a row, the best one is kept
        n = min(len(ends), tries - 1)
        lo, hi = (lo + (0.95 - lo) * (n + i) / tries for i in (0, 1))
        if ends and len(ends) < tries:
            start = max(start or 0, ends[-1])            # the last design is done: do not count its steps again
    elif lines and ', first at' in lines[0]:
        lo, hi = (0.50, 0.95) if any(l.startswith('refining') for l in lines) else (0.20, 0.60)
    if any(l.startswith('slicing') for l in lines):
        return 0.95, 'Checking the file in Bambu Studio'
    share, text = 0.0, 'Setting up'
    for l in lines[start or 0:]:
        if l.startswith('growing'):
            share, text = 0.07, 'Finding the load paths'
        elif m := re.match(r'\s*step\s+(\d+)/(\d+)', l):
            share, text = 0.25 + (0.25 if mode == 'weight' else 0.50) * int(m[1]) / int(m[2]), f'Growing ribs, step {m[1]} of {m[2]}'
        elif m := re.match(r'\s*polish\s+(\d+)/(\d+)', l):
            share, text = 0.50 + 0.25 * int(m[1]) / int(m[2]), f'Trimming, step {m[1]} of {m[2]}'
        elif l.startswith('checking'):
            share, text = 0.77, 'Testing the finished ribs'
        elif l.startswith('comparing'):
            share, text = 0.87, 'Comparing with a thicker shell'
        elif l.startswith('rival'):
            share, text = 0.93, 'Testing normal prints of the same weight'
    return lo + (hi - lo) * share, text


def status():
    p, d = state['proc'], state['dir']
    if not p:
        return dict(state='idle')
    lines = (d / 'log.txt').read_text('utf-8', 'replace').splitlines()
    out = dict(state='running', seconds=round(time.time() - state['start']), log=lines[-12:])
    out['progress'], out['stage'] = progress(lines, state['mode'])
    if p.poll() is not None:
        if lines and lines[-1] == 'DONE':
            out.update(state='done', folder=str(d / 'out'), report=json.loads((d / 'out/report.json').read_text('utf-8')),
                       files=[f for f in FILES if (d / 'out' / f).exists()])
        else:
            bad = [l for l in lines if l.startswith('ERROR ')]
            out.update(state='failed', error='Stopped.' if state['stopped'] else bad[-1][6:] if bad else (lines[-1] if lines else 'The run stopped.'))
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def local(self):                                     # refuse other websites that try to talk to this app
        host = (self.headers.get('Host') or '').split(':')[0]
        origin = self.headers.get('Origin')
        return host in ('127.0.0.1', 'localhost') and origin in (None, f'http://127.0.0.1:{PORT}', f'http://localhost:{PORT}')

    def send(self, body, kind='application/json', code=200, name=None):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        if name:
            self.send_header('Content-Disposition', f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.local():
            return self.send({'error': 'local only'}, code=403)
        path = self.path.split('?')[0]
        if path == '/':
            return self.send((ROOT / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if path == '/icon.svg':
            return self.send((ROOT / 'icon.svg').read_bytes(), 'image/svg+xml')
        if path == '/status':
            return self.send(status())
        if path == '/printers':
            from ribtool import bambu
            return self.send(bambu.printers())
        if path == '/example/example_block':
            return self.send((ROOT.parent / f'examples/{path[9:]}.stl').read_bytes(), 'application/octet-stream')
        if path == '/part' and state['dir']:
            return self.send((state['dir'] / 'part.stl').read_bytes(), 'application/octet-stream')
        f = path.removeprefix('/file/')
        if f in FILES and state['dir'] and (state['dir'] / 'out' / f).exists():
            kind = re.search(r'\?as=(prusa|bambu|general)$', self.path)
            stem = state['dir'].name.split('-', 2)[2]
            return self.send((state['dir'] / 'out' / f).read_bytes(), 'application/octet-stream', name=f'{stem}_{kind[1]}.3mf' if kind else f'{stem}_{f}')
        self.send({'error': 'not found'}, code=404)

    def do_POST(self):
        if not self.local() or self.headers.get('Content-Type') != 'application/json':
            return self.send({'error': 'local only'}, code=403)
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        try:
            if self.path == '/orient':
                from ribtool import orient
                return self.send({'safety': orient.score(json.loads(body))})
            if self.path == '/run':
                begin(json.loads(body))
            elif self.path == '/stop' and state['proc'] and state['proc'].poll() is None:
                state['stopped'] = True
                state['proc'].kill()
                state['proc'].wait()
            self.send({'ok': True})
        except (ValueError, KeyError, TypeError) as e:
            self.send({'error': str(e)}, code=400)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False                          # Windows would let two copies share one address, and the older one answers


def start(first):
    """The first free port, so an older copy that is still open cannot answer for this one."""
    for port in range(first, first + 20):
        try:
            return Server(('127.0.0.1', port), Handler), port
        except OSError:
            print(f'Port {port} is taken, probably by another Rib tool window.')
    raise SystemExit('No free port. Close the other Rib tool windows and try again.')


if __name__ == '__main__':
    s, PORT = start(PORT)
    print(f'Rib tool is running at http://127.0.0.1:{PORT}\nClose this window to quit.')
    if '--no-browser' not in sys.argv:
        webbrowser.open(f'http://127.0.0.1:{PORT}')
    s.serve_forever()
