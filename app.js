'use strict';
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const NS = 'http://www.w3.org/2000/svg';
const HINT = {
  pick: '直したいところを押してください。色のついた線は、もう直したところです。',
  flow: '面を押したまま、糸を流したい向きへなぞってください。毛は、付け根から毛先へ。',
  cut: '分けたい面の、端から端まで線を引いてください。'
};
const MERGE = [5, 9, 14, 20], MERGE_T = ['しない', '少し', 'ほどほど', '強く'];
let file = null, pic = null, edits = {}, cuts = [], past = [], on = null, tool = 'pick', stroke = null, dirty = false;

function show(id) { for (const s of ['#s-pick', '#s-work']) $(s).hidden = s !== id; $('#again').hidden = id !== '#s-work'; }
let toastT;
function toast(t) { $('#toast').textContent = t; $('#toast').hidden = false; clearTimeout(toastT); toastT = setTimeout(() => { $('#toast').hidden = true; }, 7000); }
let busyT = '', since = 0, tick;
function busy(t) {
  if (t && !busyT) { since = Date.now(); tick = setInterval(tell, 1000); }
  if (!t) { clearInterval(tick); eta = null; }
  busyT = t || '';
  $('#busy').hidden = !t;
  tell();
}
function tell() {
  if (!busyT) return;
  const s = Math.floor((Date.now() - since) / 1000);
  $('#busy-t').textContent = (state.ready ? busyT : LOAD[state.step]) + (s >= 3 && !eta ? `　${s}秒` : '');
  $('#busy-left').hidden = !eta;
  if (eta) $('#busy-left').textContent = leftText();
}

/* ---- PES ができるまでの残り時間 ----
   作る係が「どこまで進んだか」を、基準の機械での秒(量)で知らせてくる。それに、このパソコンでの実際の速さ(量 1 あたり何秒か)を掛ける。
   速さは進みながら測り直す。前回の速さと準備の秒数だけを、このブラウザに覚えておく。 */
const OPEN = 10, pace = { speed: +memo('sishu-pace') || 0, prep: +memo('sishu-prep') || 0 };
let eta = null, lastSew = null;
function memo(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch { return null; } }
function sewGuess() { // 縫うほうの量の見込み
  const z = (+$('#size').value / 70) ** 2;
  return lastSew ? 3 + (lastSew.units - 3) * z / lastSew.z : 4 + 7 * z;
}
function expect(units) { eta = { base: 0, done: 0, total: units, later: units - OPEN, marks: [], shown: null, label: null, at: Date.now(), from: Date.now() }; }
function nextJob(units) { eta.base = eta.done; eta.total = eta.base + units; eta.later = 0; eta.sewing = true; }
function moved(m) {
  if (!eta) return;
  const now = Date.now();
  if (!eta.marks.length) eta.marks.push([now, 0]);
  if (!m.done && eta.done > eta.base) { eta.base = eta.done; eta.later = 0; } // 止まったあとのやり直しでは、切り分けから続けて動く
  eta.done = eta.base + m.done;
  eta.marks.push([now, eta.done]);
  if (!eta.sewing || m.done > 0.35) eta.total = eta.base + m.total + eta.later;
}
function measured() { // このパソコンの速さ。全体を 2、直近を 1 の重みで
  const M = eta.marks, a = M[0], b = M[M.length - 1];
  if (!b || b[1] <= 0) return 0;
  const c = M.find(q => q[1] >= b[1] - 4 && q[1] < b[1] - 1) || a;
  return (2 * (b[0] - a[0]) / (b[1] - a[1]) + (b[0] - c[0]) / (b[1] - c[1])) / 3000;
}
function secondsLeft(now) {
  const d = eta.done, live = measured();
  if (!pace.speed && d < 2.5) return null;
  const v = pace.speed ? (live * d + pace.speed * 6) / (d + 6) : live;
  if (!state.ready) return Math.max(2, pace.prep - (now - eta.from) / 1000) + eta.total * v;
  const last = eta.marks.length ? eta.marks[eta.marks.length - 1][0] : now;
  return Math.max(0, eta.total - d - Math.min(2, (now - last) / 1000 / v)) * v;
}
function leftText() {
  const now = Date.now(), raw = secondsLeft(now);
  if (raw === null) return state.ready ? '残り時間を計算しています' : '残り時間は、準備が終わってから出ます';
  const dt = (now - eta.at) / 1000; eta.at = now;
  if (eta.shown === null) eta.shown = raw;
  else { // 1 秒ずつ減らしながら寄せる。少しの遅れなら減り方をゆるめるだけにして、数字は増やさない
    eta.shown = Math.max(0, eta.shown - dt);
    const gap = raw - eta.shown;
    if (gap < 0) eta.shown += gap * Math.min(1, 0.1 * dt);
    else if (gap > Math.max(20, raw * 0.35)) eta.shown += gap / 2;
    else eta.shown += Math.min(gap, 0.8 * dt);
  }
  const s = eta.shown, n = s > 57 ? Math.round(s / 10) * 10 : Math.max(5, Math.round(s / 5) * 5);
  if (eta.label === null || n < eta.label || n >= eta.label + 20) eta.label = n;
  const k = eta.label;
  return k <= 5 ? 'もうすぐ PES ができます' : 'PES ができるまで、あと約 ' + (k >= 60 ? Math.floor(k / 60) + '分' : '') + (k % 60 ? k % 60 + '秒' : '');
}
function arrived() { // 終わったら、次のために速さを覚える
  if (!eta || !eta.sewing) return;
  const v = measured(), a = eta.marks[0], b = eta.marks[eta.marks.length - 1];
  if (v > 0) memo('sishu-pace', pace.speed = (b[0] - a[0]) / (b[1] - a[1]) / 1000);
  lastSew = { units: eta.done - eta.base, z: (+$('#size').value / 70) ** 2 };
}

/* ---- 作る係(worker.js)とのやりとり ---- */
const LOAD = ['', 'はじめの準備をしています（1/3）', 'はじめの準備をしています（2/3）', 'はじめの準備をしています（3/3）'];
let mill = null, waits = new Map(), count = 0, state = { step: 1, ready: false, broken: false };
function hire() {
  state = { step: 1, ready: false, broken: false };
  const t0 = Date.now();
  mill = new Worker('./worker.js?v=2', { type: 'module' });
  mill.onmessage = ({ data: m }) => {
    if (m.type === 'loading') state.step = m.step;
    if (m.type === 'ready') { state.ready = true; memo('sishu-prep', pace.prep = (Date.now() - t0) / 1000); }
    if (m.type === 'progress') return moved(m);
    if (m.type === 'broken') fire('準備に失敗しました。ページを開き直してください。');
    if (m.type === 'done' && waits.has(m.id)) {
      const w = waits.get(m.id); waits.delete(m.id);
      if (m.out.ok) return w.yes(m.out);
      w.no(new Error(m.out.error));
      if (m.out.dead) fire('');
    }
    tell();
  };
  mill.onerror = () => fire('途中で止まりました。ほかのタブを閉じて、もう一度試してください。');
}
/* 止まってしまった係は入れ替える。絵は手元にあるので、続きからできる */
function fire(why) {
  if (mill) mill.terminate();
  mill = null;
  for (const w of waits.values()) w.no(new Error(why));
  waits = new Map();
  if (why && $('#busy').hidden) toast(why);
  tell();
}
function ask(job, data = {}, move = []) {
  const fresh = !mill;
  if (fresh) hire();
  return (async () => {
    if (fresh && file && job === 'sew' && eta) Object.assign(eta, { later: eta.total, total: eta.total + OPEN, shown: null, label: null }); // 切り分けからやり直すぶん
    if (fresh && file && job !== 'open' && job !== 'drop') await send('open', { bytes: await file.arrayBuffer() });
    return send(job, data, move);
  })();
}
function send(job, data, move = []) {
  return new Promise((yes, no) => { const id = ++count; waits.set(id, { yes, no }); mill.postMessage({ id, job, ask: data }, move); });
}
/* 押したときに手元のデータを渡す。新しいものができたら古いものは手放す */
const blobs = {};
function keep(files) {
  const T = { jpg: 'image/jpeg', png: 'image/png', pes: 'application/octet-stream' };
  for (const [n, v] of Object.entries(files || {})) {
    if (blobs[n]) URL.revokeObjectURL(blobs[n]);
    blobs[n] = URL.createObjectURL(new Blob([v], { type: T[n.split('.').pop()] }));
  }
}
const url = name => blobs[name] || '';
/* ---- 絵を送る ---- */
async function upload() {
  const r = await ask('open', { bytes: await file.arrayBuffer() });
  keep(r.files);
  return r;
}
async function start(f) {
  if (!f) return;
  if (f.size > 20 * 1024 * 1024) return toast('ファイルが大きすぎます。20MB までにしてください。');
  file = f;
  try {
    lastSew = null;
    expect(OPEN + sewGuess());
    busy('絵を部品に分けています');
    pic = await upload();
    edits = {}; cuts = []; past = []; on = null;
    await sew();
    show('#s-work'); tab('preview');
    if (pic.notes.length) toast(pic.notes[0]);
  } catch (e) { toast(e.message); show('#s-pick'); }
  finally { busy(''); }
}
function settings() {
  return { size_mm: +$('#size').value, density: +$('#density').value, fur_stitch_mm: +$('#hair').value, bed_mm: +$('#bed').value,
    merge: MERGE[+$('#merge').value], fabric: $('#fabric').value, pes_version: $('#old').checked ? 1 : 6 };
}
async function sew() {
  if (eta) nextJob(sewGuess()); else { expect(OPEN + sewGuess()); nextJob(sewGuess()); }
  busy('縫い目を作っています');
  const r = await ask('sew', { labels: { ...edits }, cuts, settings: settings() });
  arrived();
  keep(r.files);
  $('#preview').src = url('preview.png');
  $('#save').href = url('design.pes');
  $('#save').download = (file.name || 'sishu').replace(/\.[^.]+$/, '') + '.pes';
  const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
  $('#facts').innerHTML = fact('大きさ', `${r.size_mm[0]} × ${r.size_mm[1]} mm`) + fact('針数', r.stitches.toLocaleString()) + fact('糸の色', `${r.threads} 色`)
    + fact('糸替え', `${r.changes} 回`) + fact('糸切り', `${r.trims} 回`) + fact('縫う時間の目安', `約 ${r.minutes} 分`);
  $('#warn').replaceChildren(...r.warnings.map(t => { const li = document.createElement('li'); li.textContent = t; return li; }));
  $('#order').replaceChildren(...r.order.map((o, i) => {
    const li = document.createElement('li'), b = document.createElement('b'), s = document.createElement('span');
    b.style.background = o.rgb;
    s.textContent = `${i + 1}. ブラザー ${o.nearest_brother_thread.number} に近い色`;
    li.append(b, s); return li;
  }));
  dirty = false; $('#redo').disabled = $('#apply').disabled = true;
  draw();
}
async function redo() {
  try { await sew(); tab('preview'); } catch (e) { toast(e.message); } finally { busy(''); }
}
function touched() { dirty = true; $('#redo').disabled = $('#apply').disabled = false; $('#undo').disabled = !past.length; }

/* ---- 部品を直す ---- */
const FUR = ['fur', 'ear', 'paw'], FIXED = ['line', 'mouth', 'glint', 'skip']; // FIXED は縫い方を選べない
const LONG = 7; // サテンの糸がこれ(mm)より長くなる所は、途中にも針を落とす
const own = L => L.stitch && !FIXED.includes(L.kind);
const label = id => edits[id] || pic.labels[id] || { kind: 'fur' };
const region = id => pic.regions.find(r => r.id === id);
const kindName = k => pic.kinds[k].replace(/（.*/, '');
function el(n, a, ...c) { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); e.append(...c); return e; }
const dOf = polys => polys.map(p => 'M' + p.map(q => q.join(' ')).join('L') + 'Z').join('');

function draw() {
  const svg = el('svg', { viewBox: `0 0 ${pic.w} ${pic.h}`, role: 'group', 'aria-label': '部品の図' });
  svg.append(el('image', { href: url('picture.jpg'), width: pic.w, height: pic.h }));
  /* 小さい部品を上に置いて、押せるようにする。線は太めに受ける */
  for (const r of [...pic.regions].sort((a, b) => b.area - a.area)) {
    const L = label(r.id), p = el('path', { d: dOf(r.poly), 'fill-rule': 'evenodd', class: 'r' + (edits[r.id] ? ' changed' : '') + (on === r.id ? ' on' : ''), 'data-id': r.id });
    p.append(el('title', {}, kindName(L.kind)));
    svg.append(p);
  }
  for (const r of pic.regions) if (own(label(r.id))) svg.append(...hatch(r, label(r.id)));
  for (const r of pic.regions) {
    const L = label(r.id);
    if (L.flow && !own(L) && FUR.includes(L.kind)) svg.append(...arrow(L.flow));
  }
  const live = el('g', { id: 'live' });
  svg.append(live);
  $('#canvas').replaceChildren(svg);
  $('#canvas').className = tool === 'pick' ? '' : 'draw';
  $('#hint').textContent = HINT[tool];
  panel();
}
function arrow(f) {
  const a = f[f.length - 1], b = f[Math.max(0, f.length - 4)], t = Math.atan2(a[1] - b[1], a[0] - b[0]), s = 30;
  const w = d => `${a[0] - s * Math.cos(t + d)} ${a[1] - s * Math.sin(t + d)}`;
  const d = 'M' + f.map(q => q.join(' ')).join('L') + `M${w(0.5)}L${a.join(' ')}L${w(-0.5)}`;
  return [el('path', { d, fill: 'none', stroke: '#fff', 'stroke-width': 13, 'stroke-linecap': 'round', 'pointer-events': 'none' }),
    el('path', { d, fill: 'none', stroke: '#c2571a', 'stroke-width': 6, 'stroke-linecap': 'round', 'pointer-events': 'none' })];
}
/* 選んだ縫い方を、糸の向きのしま模様で見せる。サテンは通った線、畳縫いはレンガのような切れ目 */
function hatch(r, L) {
  const id = 'h' + r.id, d = L.stitch === 'satin' ? 'M0 5H48M0 17H48' : 'M0 5H40M-16 17H16M24 17H56';
  const line = (c, w) => el('path', { d, fill: 'none', stroke: c, 'stroke-width': w });
  return [el('pattern', { id, width: 48, height: 24, patternUnits: 'userSpaceOnUse', patternTransform: `rotate(${-L.angle})` }, line('#fff', 5), line('#1f5f7a', 2.5)),
    el('path', { d: dOf(r.poly), 'fill-rule': 'evenodd', fill: `url(#${id})`, 'fill-opacity': 0.7, class: 'hatch' })];
}
/* 面を角度 deg の糸で横切る長さ(mm)を、短い順に */
function spans(r, deg) {
  const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t), mm = +$('#size').value / (Math.max(pic.w, pic.h) - 48);
  const P = r.poly.map(p => p.map(([x, y]) => [x * c - y * s, x * s + y * c])), ys = P.flat().map(q => q[1]);
  const lo = Math.min(...ys), hi = Math.max(...ys), out = [];
  for (let i = 0; i < 60; i++) {
    const y = lo + (hi - lo) * (i + 0.5) / 60, xs = [];
    for (const p of P) {
      p.forEach((a, k) => {
        const b = p[(k + 1) % p.length];
        if ((a[1] <= y) !== (b[1] <= y)) xs.push(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]));
      });
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) out.push((xs[k + 1] - xs[k]) * mm);
  }
  return out.sort((a, b) => a - b);
}
/* はじめの角度: サテンは糸がいちばん短くなる向き、畳縫いは 45 度 */
function firstAngle(r, stitch) {
  if (stitch !== 'satin') return 45;
  let best = 90, least = Infinity;
  for (let a = 0; a < 180; a += 15) {
    const v = spans(r, a), m = v[Math.floor(v.length * 0.9)] || 0;
    if (m < least - 0.2) { least = m; best = a; }
  }
  return best;
}
function sewPanel(L, r) {
  const can = !FIXED.includes(L.kind), mine = own(L);
  $('#sew-h').hidden = L.kind === 'skip';
  $('#stitches').hidden = !can;
  $$('[data-stitch]').forEach(b => b.setAttribute('aria-pressed', b.dataset.stitch === (mine ? L.stitch : '')));
  $('#turn').hidden = !mine;
  let t = '';
  if (L.kind === 'glint') t = '光は小さいので、縫い方は選べません。';
  else if (!can) t = L.kind === 'skip' ? '' : '線にそって縫うので、縫い方と角度は選べません。';
  else if (!mine) t = FUR.includes(L.kind) ? '毛の流れにそって縫います。' : '絵に合わせて、縫い方と角度を決めます。';
  else {
    $('#angle').value = L.angle;
    $('#hand').setAttribute('transform', `rotate(${-L.angle})`);
    $('#dial').setAttribute('aria-valuenow', L.angle);
    const long = spans(r, L.angle).pop() || 0, mm = long < 10 ? long.toFixed(1) : Math.round(long);
    if (L.stitch === 'satin') {
      t = long > LONG ? `糸がいちばん長い所で約 ${mm}mm になります。浮いて引っかからないように、途中にも針を落とします（割りサテン）。なめらかなつやがほしいときは、角度を変えるか、「線で切る」で面を細くしてください。`
        : `糸はいちばん長い所で約 ${mm}mm です。途中で針を落とさずに、なめらかに縫えます。`;
    } else if (long < 2.5) t = '細い面なので、サテンのほうがきれいに出ます。';
  }
  $('#sew-note').textContent = t;
}
function pickStitch(s) {
  const L = label(on);
  if (s === (own(L) ? L.stitch : '')) return;
  edit(on, s ? { stitch: s, angle: own(L) ? L.angle : firstAngle(region(on), s) } : { stitch: undefined, angle: undefined });
}
/* 回している間は、しま模様だけを動かす。離すまでが 1 回ぶんの直し */
let gripped = false, turning = false;
function turnTo(v) {
  const a = ((Math.round(v) % 180) + 180) % 180, L = label(on);
  if (!own(L) || a === L.angle) return;
  if (!turning) remember();
  turning = gripped;
  edits[on] = { ...L, angle: a };
  const p = $('#h' + on);
  if (p) p.setAttribute('patternTransform', `rotate(${-a})`);
  sewPanel(edits[on], region(on)); touched();
}
function panel() {
  $('#none').hidden = on !== null; $('#one').hidden = on === null;
  if (on === null) return;
  const L = label(on), r = region(on);
  $('#one-name').textContent = kindName(L.kind);
  $('#color').value = (L.color || r.color).toLowerCase();
  $('#kinds').replaceChildren(...Object.keys(pic.kinds).map(k => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = kindName(k); b.dataset.kind = k; b.setAttribute('aria-pressed', k === L.kind);
    b.onclick = () => edit(on, { kind: k });
    return b;
  }));
  sewPanel(L, r);
  $('#twin').hidden = !twin(r);
  $('#reset').hidden = !edits[on];
}
function remember() { past.push(JSON.stringify({ edits, cuts })); if (past.length > 50) past.shift(); }
function edit(id, change) { remember(); edits[id] = { ...label(id), ...change }; touched(); draw(); }
function twin(r) {
  const n = pic.regions.find(q => label(q.id).kind === 'nose'), x = n ? n.c[0] : pic.w / 2;
  let best = null;
  for (const q of pic.regions) {
    if (q.id === r.id) continue;
    const d = Math.abs((q.c[0] + r.c[0]) / 2 - x) + Math.abs(q.c[1] - r.c[1]), s = q.area / r.area;
    if (d < 0.06 * pic.w && s > 0.6 && s < 1.6 && Math.abs(q.c[0] - r.c[0]) > 0.04 * pic.w && (!best || d < best.d)) best = { d, q, x };
  }
  return best;
}
const point = e => {
  const b = $('#canvas svg').getBoundingClientRect();
  return [Math.round((e.clientX - b.left) * pic.w / b.width), Math.round((e.clientY - b.top) * pic.h / b.height)];
};
function down(e) {
  const id = e.target.dataset ? e.target.dataset.id : undefined;
  if (id === undefined) { if (tool === 'pick') { on = null; draw(); } return; }
  if (tool === 'pick') { on = +id; draw(); return; }
  e.preventDefault();
  stroke = { id: +id, line: [point(e)] };
}
function move(e) {
  if (!stroke) return;
  const p = point(e), q = stroke.line[stroke.line.length - 1];
  if (Math.hypot(p[0] - q[0], p[1] - q[1]) < 8) return;
  stroke.line.push(p);
  $('#live').replaceChildren(...(tool === 'flow' ? arrow(stroke.line)
    : [el('path', { d: 'M' + stroke.line.map(v => v.join(' ')).join('L'), fill: 'none', stroke: '#a5382c', 'stroke-width': 7, 'stroke-dasharray': '18 12', 'pointer-events': 'none' })]));
}
async function up() {
  if (!stroke) return;
  const s = stroke; stroke = null;
  const a = s.line[0], b = s.line[s.line.length - 1];
  if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 30) { draw(); return; }
  if (tool === 'flow') {
    const L = label(s.id);
    if (FIXED.includes(L.kind)) { toast('ここは線にそって縫うか、小さいので、向きは選べません。'); draw(); return; }
    on = s.id;
    if (FUR.includes(L.kind) && !own(L)) { edit(s.id, { flow: s.line }); return; }
    const deg = Math.round(Math.atan2(a[1] - b[1], b[0] - a[0]) * 180 / Math.PI);
    edit(s.id, { stitch: own(L) ? L.stitch : ['bow', 'tongue', 'flat'].includes(L.kind) ? 'tatami' : 'satin', angle: (deg + 360) % 180 }); return;
  }
  remember(); cuts.push({ id: s.id, line: s.line });
  const n = pic.regions.length;
  try {
    busy('分けています');
    const r = await ask('cut', { cuts });
    Object.assign(pic, r);
    if (r.regions.length === n) { cuts.pop(); past.pop(); toast('分かれませんでした。面の端から端まで線を引いてください。'); }
    else { on = r.regions[r.regions.length - 1].id; touched(); setTool('pick'); }
  } catch (e) { cuts.pop(); past.pop(); toast(e.message); }
  finally { busy(''); draw(); }
}
async function undo() {
  if (!past.length) return;
  const p = JSON.parse(past.pop()), recut = p.cuts.length !== cuts.length;
  edits = p.edits; cuts = p.cuts; on = null;
  if (recut) { try { busy('戻しています'); Object.assign(pic, await ask('cut', { cuts })); } catch (e) { toast(e.message); } finally { busy(''); } }
  touched(); draw();
}
function setTool(t) { tool = t; $$('[data-tool]').forEach(b => b.setAttribute('aria-pressed', b.dataset.tool === t)); draw(); }
function tab(t) {
  $$('[data-tab]').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === t));
  $('#v-preview').hidden = $('#p-result').hidden = t !== 'preview';
  $('#v-parts').hidden = $('#p-part').hidden = t !== 'parts';
}
function values() {
  $('#size-v').textContent = $('#size').value + ' mm';
  $('#merge-v').textContent = MERGE_T[+$('#merge').value];
  $('#density-v').textContent = (+$('#density').value).toFixed(1);
  $('#hair-v').textContent = (+$('#hair').value).toFixed(1) + ' mm';
  $('#bed-v').textContent = (+$('#bed').value).toFixed(2) + ' mm';
}

/* ---- つなぐ ---- */
$('#file').onchange = e => { start(e.target.files[0]); e.target.value = ''; };
const drop = $('#drop');
drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); start(e.dataTransfer.files[0]); };
$$('[data-tab]').forEach(b => { b.onclick = () => tab(b.dataset.tab); });
$$('[data-tool]').forEach(b => { b.onclick = () => setTool(b.dataset.tool); });
$('#canvas').addEventListener('pointerdown', down);
window.addEventListener('pointermove', move);
window.addEventListener('pointerup', up);
window.addEventListener('pointercancel', () => { stroke = null; });
$('#color').onchange = e => edit(on, { color: e.target.value.toUpperCase() });
$('#twin').onclick = () => {
  const t = twin(region(on)); if (!t) return;
  const L = { ...label(on) };
  if (L.flow) L.flow = L.flow.map(([x, y]) => [Math.round(2 * t.x - x), y]);
  if (own(L)) L.angle = (180 - L.angle) % 180;
  edit(t.q.id, L);
};
$$('[data-stitch]').forEach(b => { b.onclick = () => pickStitch(b.dataset.stitch); });
function aim(e) { // 5 度きざみ
  const b = $('#dial').getBoundingClientRect();
  turnTo(Math.round(Math.atan2(b.top + b.height / 2 - e.clientY, e.clientX - b.left - b.width / 2) * 36 / Math.PI) * 5);
}
$('#dial').addEventListener('pointerdown', e => { e.preventDefault(); gripped = true; $('#dial').focus(); aim(e); });
window.addEventListener('pointermove', e => { if (gripped) aim(e); });
for (const t of ['pointerup', 'pointercancel']) window.addEventListener(t, () => { gripped = turning = false; });
$('#dial').onkeydown = e => {
  const d = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 15, PageDown: -15 }[e.key];
  if (d) { e.preventDefault(); turnTo(label(on).angle + d); }
};
$('#angle').onchange = e => { const v = parseFloat(e.target.value); if (Number.isFinite(v)) turnTo(v); e.target.value = label(on).angle; };
$('#reset').onclick = () => { remember(); delete edits[on]; touched(); draw(); };
$('#undo').onclick = undo;
$('#apply').onclick = $('#redo').onclick = redo;
$$('#p-result input').forEach(i => { i.oninput = () => { values(); touched(); }; });
$('#again').onclick = () => { if (mill) ask('drop').catch(() => {}); pic = null; file = null; show('#s-pick'); };
values();
show('#s-pick');
hire();
