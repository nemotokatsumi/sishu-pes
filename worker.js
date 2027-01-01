// 絵から PES を作る所。画面が固まらないように、別の係(Web Worker)で動かす。
// 計算はすべてこのブラウザの中。絵もデータも外へは送らない。
import { astar, field, lines, pick } from './astar.js?v=2';

Object.assign(globalThis, { sishuAstar: astar, sishuField: field, sishuLines: lines, sishuPick: pick });
globalThis.sishuStep = (done, total) => say('progress', { done, total });
const here = p => new URL(p, import.meta.url);
const say = (type, more) => self.postMessage({ type, ...more });
// Python 本体と画像の部品は、公式の配布元から読み込む(読み込むだけで、こちらからは何も送らない)
const CDN = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
const PY = ['common', 'compare', 'dogface', 'fastmorph', 'fastpath', 'fur', 'geometry', 'job', 'parts', 'regions', 'render', 'stitch'];
const DIR = '/work/pic';
let py, run;

async function get(p, kind = 'arrayBuffer') {
  const r = await fetch(here(p), { cache: 'no-cache' }); // 新しくしたとき、古い部品と混ざらないように
  if (!r.ok) throw new Error(`${p} ${r.status}`);
  return r[kind]();
}

const ready = (async () => {
  say('loading', { step: 1 });
  const { loadPyodide } = await import(`${CDN}pyodide.mjs`);
  py = await loadPyodide({ indexURL: CDN });
  say('loading', { step: 2 });
  await py.loadPackage(['numpy', 'opencv-python', 'pillow'], { messageCallback() {} });
  say('loading', { step: 3 });
  py.unpackArchive(await get('./py/pyembroidery-1.5.1-py2.py3-none-any.whl'), 'whl');
  py.FS.mkdirTree('/app/engine');
  py.FS.writeFile('/app/engine/__init__.py', '');
  await Promise.all(PY.map(async n => py.FS.writeFile(`/app/engine/${n}.py`, await get(`./engine/${n}.py`, 'text'))));
  run = py.runPython(`
import sys, json, shutil, traceback
from pathlib import Path
sys.path.insert(0, "/app")
from engine import fastmorph
fastmorph.install()
from engine import job
from engine.common import UserError, meter
from js import sishuStep
meter.out = sishuStep
job.KEEP = True

D = Path("${DIR}")

def run(what, ask):
    ask = json.loads(ask)
    try:
        out = {"ok": True, **{"analyze": job.analyze, "sew": job.sew}[what](D, ask)}
    except UserError as e:
        out = {"ok": False, "error": str(e)}
    except MemoryError:
        out = {"ok": False, "error": "メモリが足りませんでした。ほかのタブを閉じるか、パソコンで試してください。"}
    except Exception:
        traceback.print_exc()
        out = {"ok": False, "error": "うまく作れませんでした。別の絵か、部品の直しを変えて、もう一度試してください。"}
    return json.dumps(out, ensure_ascii=False)
run`);
  say('ready');
})();
ready.catch(e => { console.error(e); say('broken'); });

function wipe() {
  if (!py.FS.analyzePath(DIR).exists) return;
  for (const f of py.FS.readdir(DIR)) if (f !== '.' && f !== '..') py.FS.unlink(`${DIR}/${f}`);
}
const take = f => py.FS.readFile(`${DIR}/${f}`);

const JOBS = {
  open({ bytes }) {
    wipe(); py.FS.mkdirTree(DIR);
    py.FS.writeFile(`${DIR}/source`, new Uint8Array(bytes));
    const out = JSON.parse(run('analyze', '{}'));
    return out.ok ? { ...out, files: { 'picture.jpg': take('picture.jpg') } } : (wipe(), out);
  },
  cut({ cuts }) { return JSON.parse(run('analyze', JSON.stringify({ cuts }))); },
  sew(ask) {
    const out = JSON.parse(run('sew', JSON.stringify(ask)));
    return out.ok ? { ...out, files: { 'preview.png': take('preview.png'), 'design.pes': take('design.pes') } } : out;
  },
  drop() { wipe(); py.runPython('job.forget()'); return { ok: true }; }
};

let line = Promise.resolve();
self.onmessage = ({ data: { id, job, ask } }) => {
  line = line.then(async () => {
    let out;
    try { await ready; out = JOBS[job](ask); }
    catch (e) { console.error(e); out = { ok: false, dead: true, error: '途中で止まりました。ほかのタブを閉じて、もう一度試してください。' }; }
    self.postMessage({ type: 'done', id, out });
  });
};
