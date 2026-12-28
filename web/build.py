"""Builds dist/web: the whole tool as plain files for any static host. No server, nothing is uploaded by visitors.
python web/build.py <folder with the unpacked pyodide-core and its numpy wheel>   (remembered as web/pyodide)
python web/build.py --serve   then opens it on this computer only, http://127.0.0.1:8772"""
import functools, http.server, pathlib, shutil, sys, zipfile
ROOT = pathlib.Path(__file__).parents[1]; WEB = ROOT / 'web'; OUT = ROOT / 'dist/web'


def build():
    keep = WEB / 'pyodide'
    if not keep.exists():
        src = pathlib.Path(sys.argv[1]); keep.mkdir()
        for f in ('pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json', *[p.name for p in src.glob('numpy-*.whl')]):
            shutil.copy(src / f, keep)
    shutil.rmtree(OUT, ignore_errors=True)               # only ever holds what this script writes
    shutil.copytree(keep, OUT / 'pyodide')
    page = (ROOT / 'ribtool/index.html').read_text('utf-8').replace('href="/icon.svg', 'href="icon.svg')
    assert page.count('<script>') == 1
    (OUT / 'index.html').write_text(page.replace('<script>', '<script src="shim.js"></script><script>'), 'utf-8')
    for f in ('worker.mjs', 'gpu.mjs', 'shim.js'):
        shutil.copy(WEB / f, OUT)
    shutil.copy(ROOT / 'ribtool/icon.svg', OUT)
    shutil.copy(ROOT / 'ribtool/og.png', OUT)            # link preview picture, named in the page's head
    (OUT / 'example').mkdir()
    shutil.copy(ROOT / 'examples/example_block.stl', OUT / 'example')
    with zipfile.ZipFile(OUT / 'engine.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in [*(ROOT / 'ribengine').glob('*.py'), *[p for n in ('__init__', 'runner', 'check', 'orient', 'bambu') if (p := ROOT / f'ribtool/{n}.py').exists()]]:
            z.write(f, f.relative_to(ROOT).as_posix())
        for n in ('gpu.py', 'webapp.py'):
            z.write(WEB / n, n)
    print(round(sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6, 1), 'MB in', OUT)


class Files(http.server.SimpleHTTPRequestHandler):
    extensions_map = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json', '.svg': 'image/svg+xml', '': 'application/octet-stream'}

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    if '--serve' in sys.argv:
        http.server.ThreadingHTTPServer(('127.0.0.1', 8772), functools.partial(Files, directory=OUT)).serve_forever()
    build()
