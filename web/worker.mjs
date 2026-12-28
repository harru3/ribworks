// Runs the engine inside the page: Python (Pyodide) with the solver on the graphics chip. Stopping = ending this worker.
import { loadPyodide } from './pyodide/pyodide.mjs';
import { connect, Solver } from './gpu.mjs';
const get = async u => { const r = await fetch(u); if (!r.ok) throw Error('Could not load ' + u); return new Uint8Array(await r.arrayBuffer()); };
let py, chip = null;
const ready = (async () => {
  py = await loadPyodide({ indexURL: new URL('./pyodide/', location.href).href });
  await py.loadPackage('numpy');
  py.unpackArchive(await get('engine.zip'), 'zip');
  py.setStdout({ batched: s => postMessage({ line: s }) }); py.setStderr({ batched: s => console.log(s) });
  let why = '';
  try { if (!WebAssembly.Suspending) throw Error('This browser cannot pause Python for the graphics chip.'); chip = await connect(); chip.onuncapturederror = e => console.error(e.error.message); chip.lost.then(() => postMessage({ lost: 1 })); }
  catch (e) { why = e.message; chip = null; }
  py.globals.set('LINK', chip ? (s, K, G, f, b) => new Solver(chip, s, K, G, f, b) : null);
  py.runPython('import sys; sys.path.insert(0, "."); import webapp; webapp.setup(LINK)');
  postMessage({ ready: 1, chip: !!chip, why });
})().catch(e => postMessage({ broken: String(e) }));

onmessage = async e => {
  await ready;
  if (e.data.orient) {
    try { py.globals.set('REQUEST', e.data.orient); postMessage({ safety: JSON.parse(await py.runPythonAsync('import webapp; webapp.orient(REQUEST)')) }); }
    catch (x) { postMessage({ safety: null, why: String(x).trim().split('\n').pop().replace(/^\w*Error: /, '') }); }
    return;
  }
  try {
    py.globals.set('REQUEST', e.data.run);
    await py.runPythonAsync('import webapp; webapp.run(REQUEST)');
    const files = {}, d = '/job/out/';
    for (const f of py.FS.readdir(d)) if (/\.(stl|3mf|json)$/.test(f)) files[f] = py.FS.readFile(d + f);
    postMessage({ files });
  } catch (x) { const m = String(x).trim().split('\n').pop(); postMessage({ failed: m.replace(/^\w*Error: /, '') }); }
};
