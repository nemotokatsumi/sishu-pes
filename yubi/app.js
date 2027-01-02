/* 画面の動き。縫い目づくりは engine.js、PES は pes.js */
(() => {
'use strict';
const $ = id => document.getElementById(id), app = $('app'), cv = $('cv'), g = cv.getContext('2d');
const STITCH = { tatami: '畳縫い', radial: '放射縫い', satin: 'サテン' };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), copy = o => JSON.parse(JSON.stringify(o));
const r2 = v => Math.round(v * 100) / 100;

// ---- 作品 ------------------------------------------------------------------
let doc = blank(), pic = null;       // pic: {img, blob, long, alpha}
let undo = [], redo = [];
let tab = 'draw', tool = 'area', stitch = 'radial', color = 26, width = 1.2, sel = null, how = 'move', node = null;
let sewn = [], blocks = [], info = Sew.stats([]);

function blank() { return { v: 1, key: Date.now().toString(36), parts: [], hoop: [100, 100], next: 1 }; }
const partOf = id => doc.parts.find(p => p.id === id) || null;

function snapshot() { return JSON.stringify({ parts: doc.parts, hoop: doc.hoop, next: doc.next }); }
let base = snapshot();
function commit() { // 1 つの操作が終わるたびに呼ぶ
  const now = snapshot(); if (now === base) { refresh(); return; }
  undo.push(base); if (undo.length > 80) undo.shift(); redo = []; base = now;
  refresh(); keep();
}
function travel(from, to) {
  if (!from.length) return;
  to.push(base); base = from.pop(); Object.assign(doc, JSON.parse(base));
  if (!partOf(sel)) sel = null; node = null; refresh(); keep();
}

function resew() {
  try { sewn = Sew.sew(doc.parts); } catch (e) { console.error(e); say('縫い目を作れない形がありました。元に戻すか、形を直してください'); return; }
  blocks = Sew.toBlocks(sewn); info = Sew.stats(blocks);
}

// ---- 取っておく ---------------------------------------------------------------
// いまの作品は 1 操作ごとに localStorage へ。下絵と前の作品は IndexedDB へ
const LS = 'yubi.now';
let dbp = null, keepFail = false;
function db() {
  return dbp || (dbp = new Promise((ok, ng) => {
    const r = indexedDB.open('yubi', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('works', { keyPath: 'key' });
    setTimeout(() => ng(new Error('timeout')), 4000);
    r.onsuccess = () => { r.result.onversionchange = () => { r.result.close(); dbp = null; }; ok(r.result); }; r.onerror = () => ng(r.error); r.onblocked = () => ng(new Error('blocked'));
  }).catch(e => { dbp = null; throw e; }));
}
async function idb(mode, fn) {
  const d = await db();
  return new Promise((ok, ng) => { const t = d.transaction('works', mode), q = fn(t.objectStore('works')); t.oncomplete = () => ok(q.result); t.onerror = t.onabort = () => ng(t.error); });
}
let keepTimer = 0;
const record = () => ({ key: doc.key, at: Date.now(), doc: copy(doc), pic: pic ? { blob: pic.blob, long: pic.long, alpha: pic.alpha } : null, thumb: thumb() });
function keep() {
  let ok = false;
  try { localStorage.setItem(LS, JSON.stringify({ at: Date.now(), doc })); ok = true; } catch (e) { /* いっぱい、または使えない */ }
  clearTimeout(keepTimer);
  keepTimer = setTimeout(async () => {
    try { if (doc.parts.length || pic) await idb('readwrite', s => s.put(record())); ok = true; } catch (e) { console.warn(e); }
    keepFail = !ok; $('saved').textContent = ok ? 'このスマホに保存ずみ' : '保存できていません';
    if (!ok) say('このブラウザでは自動で保存できません。「受け取る」から、直せるデータを保存してください');
  }, 300);
}
addEventListener('pagehide', () => { try { localStorage.setItem(LS, JSON.stringify({ at: Date.now(), doc })); } catch (e) { /* 上と同じ */ } });

function restoreNow() { // すぐ読めるほう。待たずに描き始められる
  try { const now = JSON.parse(localStorage.getItem(LS)); if (now) { doc = check(now.doc); base = snapshot(); } } catch (e) { console.warn(e); }
}
async function restoreMore() { // 下絵と、localStorage になかったときの最後の作品
  try {
    const key = doc.key, fresh = () => doc.key === key && !pic;
    if (doc.parts.length) { const w = await idb('readonly', s => s.get(key)); if (w && w.pic && fresh()) await setPic(w.pic.blob, w.pic.long, w.pic.alpha); return; }
    const all = await idb('readonly', s => s.getAll()); all.sort((a, b) => b.at - a.at); const w = localStorage.getItem(LS) ? all.find(w => w.key === key) : all[0];
    if (!w || !fresh() || doc.parts.length) return;
    doc = check(w.doc); base = snapshot(); if (w.pic) await setPic(w.pic.blob, w.pic.long, w.pic.alpha);
  } catch (e) { console.warn(e); }
}

/* 開いたファイルの中身をたしかめる。知らない値は通さない */
function check(d) {
  const num = (v, a, b) => { if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error('bad'); return clamp(v, a, b); };
  if (!d || d.v !== 1 || !Array.isArray(d.parts) || d.parts.length > 300) throw new Error('bad');
  const hoop = [num(d.hoop && d.hoop[0], 20, 400), num(d.hoop && d.hoop[1], 20, 400)], seen = new Set();
  const parts = d.parts.map((p, i) => {
    const line = p.kind === 'line';
    if (!Array.isArray(p.nodes) || p.nodes.length < (line ? 2 : 3) || p.nodes.length > 400) throw new Error('bad');
    let id = Number.isInteger(p.id) && p.id > 0 && !seen.has(p.id) ? p.id : 100000 + i; seen.add(id);
    return { id, kind: line ? 'line' : 'area', nodes: p.nodes.map(q => ({ x: num(q.x, -400, 800), y: num(q.y, -400, 800), ...(q.c ? { c: 1 } : {}) })),
      stitch: STITCH[p.stitch] ? p.stitch : 'tatami', color: Number.isInteger(p.color) && p.color >= 1 && p.color <= 64 ? p.color : 20,
      angle: num(p.angle || 0, 0, 180) % 180, center: { x: num(p.center ? p.center.x : 50, -400, 800), y: num(p.center ? p.center.y : 50, -400, 800) }, width: num(p.width || 1.2, 0.4, 6) };
  });
  return { v: 1, key: typeof d.key === 'string' && /^[a-z0-9]{1,20}$/.test(d.key) ? d.key : Date.now().toString(36), parts, hoop, next: Math.max(0, ...parts.map(p => p.id)) + 1 };
}

// ---- 見える範囲 -----------------------------------------------------------------
let W = 0, H = 0, dpr = 1, view = { k: 3, x: 0, y: 0 };
const toScreen = (x, y) => [x * view.k + view.x, y * view.k + view.y], toMm = (x, y) => [(x - view.x) / view.k, (y - view.y) / view.k];
function fitTo(x0, y0, x1, y1, pad) {
  const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);
  view.k = clamp(Math.min((W - pad * 2) / w, (H - pad * 2) / h), 0.5, 60);
  view.x = W / 2 - (x0 + x1) / 2 * view.k; view.y = H / 2 - (y0 + y1) / 2 * view.k;
}
function fitAll() { fitTo(0, 0, doc.hoop[0], doc.hoop[1], 10); stale = true; paint(); }
function resize() {
  const b = $('stage').getBoundingClientRect(), nw = Math.round(b.width), nh = Math.round(b.height), d = Math.min(3, window.devicePixelRatio || 1);
  if (!nw || !nh || (nw === W && nh === H && d === dpr)) return;
  const first = !W, mid = first ? null : toMm(W / 2, H / 2);
  W = nw; H = nh; dpr = d; cv.width = layer.width = W * d; cv.height = layer.height = H * d;
  if (first) fitTo(0, 0, doc.hoop[0], doc.hoop[1], 10); else { view.x = W / 2 - mid[0] * view.k; view.y = H / 2 - mid[1] * view.k; }
  stale = true; paint();
}

// ---- 絵を出す --------------------------------------------------------------------
const layer = document.createElement('canvas'), lg = layer.getContext('2d');
let stale = true, drawn = null, asked = false, live = null; // live: いま動かしている部品
const paint = () => { if (!asked) { asked = true; requestAnimationFrame(() => { asked = false; render(); }); } };

const shadeCache = {};
function shades(c) { // 糸のつや。向きと順番で少しずつ明るさを変える
  return shadeCache[c] || (shadeCache[c] = [0.78, 0.88, 0.96, 1.04, 1.14].map(k => { const t = Pes.THREADS[c], lift = k > 1 ? (k - 1) * 150 : 0, dark = t[0] + t[1] + t[2] < 200 ? (k - 0.78) * 110 : 0; return `rgb(${t.slice(0, 3).map(v => Math.round(clamp(v * Math.min(1, k) + lift * 0.5 + dark, 0, 255))).join()})`; }));
}
const tone = (dx, dy, i) => { const a = Math.abs(Math.cos(Math.atan2(dy, dx) - 0.9)); return clamp(Math.round(a * 2.4 + (Math.imul(i, 2654435761) >>> 24) / 160), 0, 4); };
function drawRuns(c, runs, col) {
  const s = shades(col); let P = [], n = 0; c.lineWidth = 0.34; c.lineCap = 'round';
  const flush = () => { P.forEach((p, i) => { c.strokeStyle = s[i]; c.stroke(p); }); P = []; n = 0; }; // 少しずつ描いて、下縫いが上に出ないようにする
  for (const r of runs) for (let i = 1; i < r.length; i++) { const a = r[i - 1], b = r[i], t = tone(b[0] - a[0], b[1] - a[1], i), p = P[t] || (P[t] = new Path2D()); p.moveTo(a[0], a[1]); p.lineTo(b[0], b[1]); if (++n > 40) flush(); }
  flush();
}
function pathOf(paths) { const p = new Path2D(); for (const q of paths) { q.forEach((a, i) => i ? p.lineTo(a[0], a[1]) : p.moveTo(a[0], a[1])); p.closePath(); } return p; }

function renderLayer() {
  lg.setTransform(1, 0, 0, 1, 0, 0); lg.clearRect(0, 0, layer.width, layer.height);
  lg.setTransform(dpr * view.k, 0, 0, dpr * view.k, dpr * view.x, dpr * view.y);
  for (const s of sewn) { if (live && s.id === live) continue; drawRuns(lg, s.pieces, s.color); }
  drawn = { ...view }; stale = false;
}

function cloth(c) {
  const [hw, hh] = doc.hoop;
  c.fillStyle = '#8f9cab'; c.fillRect(0, 0, W, H);
  c.save(); c.translate(view.x, view.y); c.scale(view.k, view.k);
  c.fillStyle = '#d3dbe0'; c.fillRect(0, 0, hw, hh);
  if (pic && tab !== 'save' && !player) { const k = pic.long / Math.max(pic.img.width, pic.img.height), w = pic.img.width * k, h = pic.img.height * k; c.globalAlpha = pic.alpha; c.drawImage(pic.img, hw / 2 - w / 2, hh / 2 - h / 2, w, h); c.globalAlpha = 1; }
  c.lineWidth = 1 / view.k; c.strokeStyle = '#1c254018'; c.beginPath();
  for (let x = 10; x < hw; x += 10) { c.moveTo(x, 0); c.lineTo(x, hh); } for (let y = 10; y < hh; y += 10) { c.moveTo(0, y); c.lineTo(hw, y); } c.stroke();
  c.strokeStyle = '#1c254055'; c.setLineDash([1.2, 1.2]); c.beginPath(); c.moveTo(hw / 2, 0); c.lineTo(hw / 2, hh); c.stroke(); c.setLineDash([]);
  c.restore();
}

function render() {
  if (!W) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0); cloth(g);
  if (player) { player.paint(); return; }
  if (stale && !pinch) renderLayer();
  // 下絵をなぞる間は、縫い目をうすくして下絵を見せる
  g.globalAlpha = pic && tab === 'draw' ? 0.6 : 1;
  const k = drawn ? view.k / drawn.k : 1;
  g.drawImage(layer, view.x - drawn.x * k, view.y - drawn.y * k, W * k, H * k); g.globalAlpha = 1;
  g.save(); g.translate(view.x, view.y); g.scale(view.k, view.k);
  const px = 1 / view.k, p = partOf(sel);
  if (live && p) { g.fillStyle = Pes.hex(p.color); g.globalAlpha = 0.85; g.fill(pathOf(Sew.outline(p)), 'evenodd'); g.globalAlpha = 1; }
  if (act && act.pts && act.pts.length > 1) { // いま描いている線
    g.beginPath(); act.pts.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]));
    if (act.type === 'area' || act.type === 'oval') { if (act.type === 'oval') g.closePath(); g.globalAlpha = 0.35; g.fillStyle = Pes.hex(color); g.fill(); g.globalAlpha = 1; }
    g.lineJoin = g.lineCap = 'round';
    if (act.type === 'line') { g.lineWidth = width; g.strokeStyle = Pes.hex(color); g.stroke(); }
    else { g.lineWidth = 4.5 * px; g.strokeStyle = '#fff'; g.stroke(); g.lineWidth = 2 * px; g.strokeStyle = '#d9411e'; g.stroke(); }
  }
  if (p && (tab === 'edit' || tab === 'order')) {
    const o = pathOf(Sew.outline(p)); g.lineJoin = 'round'; g.lineWidth = 4 * px; g.strokeStyle = '#ffffffcc'; g.stroke(o); g.lineWidth = 2 * px; g.strokeStyle = '#d9411e'; g.stroke(o);
  }
  g.restore();
  if (p && tab === 'edit') handles(p);
  if (act && act.at && act.touch && (act.pts || act.type === 'node' || act.type === 'center')) loupe(act.at);
}

const dot = (x, y, r, fill, line) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = fill; g.fill(); g.lineWidth = 2; g.strokeStyle = line; g.stroke(); };
function boxOf(p) { let a = 1e9, b = 1e9, c = -1e9, d = -1e9; for (const q of Sew.outline(p).flat()) { a = Math.min(a, q[0]); c = Math.max(c, q[0]); b = Math.min(b, q[1]); d = Math.max(d, q[1]); } return [a, b, c, d]; }
const sizeKnob = p => { const b = boxOf(p), [x, y] = toScreen(b[2], b[3]); return [x + 16, y + 16]; };
function handles(p) {
  if (how === 'shape') p.nodes.forEach((q, i) => { const [x, y] = toScreen(q.x, q.y); dot(x, y, i === node ? 9 : 6, i === node ? '#d9411e' : '#fff', i === node ? '#fff' : '#d9411e'); });
  else {
    const b = boxOf(p), [x, y] = sizeKnob(p); dot(x, y, 12, '#23335c', '#fff');
    g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.moveTo(x - 5, y - 5); g.lineTo(x + 5, y + 5); g.moveTo(x + 5, y); g.lineTo(x + 5, y + 5); g.lineTo(x, y + 5); g.moveTo(x - 5, y); g.lineTo(x - 5, y - 5); g.lineTo(x, y - 5); g.stroke();
    label(`${(b[2] - b[0]).toFixed(1)} × ${(b[3] - b[1]).toFixed(1)} mm`, ...toScreen((b[0] + b[2]) / 2, b[1]));
    if (p.kind === 'area' && p.stitch !== 'radial') arrow(p, b);
  }
  if (p.kind === 'area' && p.stitch === 'radial') { const [x, y] = toScreen(p.center.x, p.center.y); dot(x, y, 14, '#ffb020', '#fff'); g.strokeStyle = '#1c2540'; g.lineWidth = 2.5; g.beginPath(); g.moveTo(x - 7, y); g.lineTo(x + 7, y); g.moveTo(x, y - 7); g.lineTo(x, y + 7); g.stroke(); }
}
function arrow(p, b) { // 糸の向き
  const [x, y] = toScreen((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), a = -p.angle * Math.PI / 180, n = 22, dx = Math.cos(a) * n, dy = Math.sin(a) * n;
  for (const [w, c] of [[6, '#fff'], [2.5, '#d9411e']]) { g.lineWidth = w; g.strokeStyle = c; g.lineCap = 'round'; g.beginPath(); g.moveTo(x - dx, y - dy); g.lineTo(x + dx, y + dy); g.stroke(); }
}
function label(t, x, y) {
  g.font = '600 13px -apple-system,"Hiragino Sans","Noto Sans JP",sans-serif'; const w = g.measureText(t).width + 14; x = clamp(x - w / 2, 4, W - w - 4); y = clamp(y - 34, 4, H - 28);
  g.fillStyle = '#1c2540e6'; g.beginPath(); if (g.roundRect) g.roundRect(x, y, w, 24, 8); else g.rect(x, y, w, 24); g.fill(); g.fillStyle = '#fff'; g.textBaseline = 'middle'; g.fillText(t, x + 7, y + 12.5);
}
function loupe([x, y]) { // 指にかくれる所を、すみに大きく出す
  const r = 46, cx = x < W / 2 && y < 130 ? W - r - 8 : r + 8, cy = r + 8, z = 1.8;
  g.save(); g.beginPath(); g.arc(cx, cy, r, 0, 7); g.clip();
  g.drawImage(cv, (x - r / z) * dpr, (y - r / z) * dpr, 2 * r / z * dpr, 2 * r / z * dpr, cx - r, cy - r, 2 * r, 2 * r);
  g.restore(); g.lineWidth = 3; g.strokeStyle = '#fff'; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.stroke();
  g.lineWidth = 1; g.strokeStyle = '#1c2540'; g.beginPath(); g.moveTo(cx - 6, cy); g.lineTo(cx + 6, cy); g.moveTo(cx, cy - 6); g.lineTo(cx, cy + 6); g.stroke();
}

// ---- 指の動き ----------------------------------------------------------------------
// 1 本は描く・直す、2 本は広げる・動かす。2 本目がふれたら、1 本目の操作はなかったことにする
const fingers = new Map(); let act = null, pinch = null;
const where = e => { const b = cv.getBoundingClientRect(); return [(e.clientX - b.left) * (W / b.width), (e.clientY - b.top) * (H / b.height)]; };
const hitPart = (x, y) => { // 小さい部品も選べるように、まわりも見る
  for (const r of [0, 6, 12]) for (let i = doc.parts.length - 1; i >= 0; i--) {
    const o = Sew.outline(doc.parts[i]);
    for (const [dx, dy] of r ? [[r, 0], [-r, 0], [0, r], [0, -r]] : [[0, 0]]) { const [mx, my] = toMm(x + dx, y + dy); if (Sew.inside(o, mx, my)) return doc.parts[i].id; }
  }
  return null;
};
cv.addEventListener('pointerdown', e => {
  if (e.button > 0 || fingers.size >= 2) return;
  e.preventDefault(); try { cv.setPointerCapture(e.pointerId); } catch (x) { /* 合成したイベントでは使えない */ }
  const s = where(e); fingers.set(e.pointerId, s);
  if (fingers.size === 2) { cancel(); const [a, b] = [...fingers.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, m: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], v: { ...view } }; return; }
  if (!player) begin(s, e.pointerType !== 'mouse'); paint();
});
cv.addEventListener('pointermove', e => {
  if (!fingers.has(e.pointerId)) return;
  const s = where(e); fingers.set(e.pointerId, s);
  if (pinch && fingers.size === 2) {
    const [a, b] = [...fingers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    view.k = clamp(pinch.v.k * d / pinch.d, 0.5, 60); const k = view.k / pinch.v.k;
    view.x = m[0] - (pinch.m[0] - pinch.v.x) * k; view.y = m[1] - (pinch.m[1] - pinch.v.y) * k; paint(); return;
  }
  if (!act) return;
  const more = e.getCoalescedEvents ? e.getCoalescedEvents() : []; // 速く動かしたときの途中の点も拾う
  for (const q of more.length ? more : [e]) move(q.clientX === undefined ? s : where(q));
  paint();
});
function lift(e) {
  if (!fingers.delete(e.pointerId)) return;
  if (pinch) { if (!fingers.size) { pinch = null; stale = true; } paint(); return; }
  if (e.type === 'pointercancel') cancel(); else if (act) end();
  paint();
}
cv.addEventListener('pointerup', lift); cv.addEventListener('pointercancel', lift);
cv.addEventListener('wheel', e => { e.preventDefault(); const s = where(e), k0 = view.k; view.k = clamp(view.k * Math.exp(-e.deltaY * 0.0015), 0.5, 60); const k = view.k / k0; view.x = s[0] - (s[0] - view.x) * k; view.y = s[1] - (s[1] - view.y) * k; stale = true; paint(); }, { passive: false });
for (const t of ['gesturestart', 'gesturechange', 'contextmenu', 'dblclick']) document.addEventListener(t, e => e.preventDefault(), { passive: false });
document.addEventListener('touchmove', e => { if (e.target === cv) e.preventDefault(); }, { passive: false });

function begin(s, touch) {
  const m = toMm(...s); act = { type: 'pan', s0: s, at: s, m0: m, touch, moved: false };
  if (tab === 'draw') { act.type = tool; act.pts = [m]; return; }
  if (tab !== 'edit') { act.v = { ...view }; return; }
  const p = partOf(sel), near = (x, y, r) => Math.hypot(x - s[0], y - s[1]) < r;
  if (p) {
    act.before = copy(p);
    if (p.kind === 'area' && p.stitch === 'radial' && near(...toScreen(p.center.x, p.center.y), 24)) { act.type = 'center'; return; }
    if (how === 'shape') {
      let best = 26, hit = null; p.nodes.forEach((q, i) => { const [x, y] = toScreen(q.x, q.y), d = Math.hypot(x - s[0], y - s[1]); if (d < best) { best = d; hit = i; } });
      if (hit !== null) { node = hit; act.type = 'node'; buttons(); return; }
    } else {
      if (near(...sizeKnob(p), 26)) { act.type = 'size'; const b = boxOf(p); act.o = [b[0], b[1]]; act.d = Math.hypot(m[0] - b[0], m[1] - b[1]) || 1; return; }
      if (Sew.inside(Sew.outline(p), ...m)) { act.type = 'move'; return; }
    }
  }
  act.v = { ...view };
}
function move(s) {
  const a = act, m = toMm(...s); a.at = s; if (Math.hypot(s[0] - a.s0[0], s[1] - a.s0[1]) > 6) a.moved = true;
  const p = partOf(sel), dx = m[0] - a.m0[0], dy = m[1] - a.m0[1];
  if (a.type === 'area' || a.type === 'line') { const l = a.pts[a.pts.length - 1]; if (Math.hypot(m[0] - l[0], m[1] - l[1]) * view.k > 1.2) a.pts.push(m); return; }
  if (a.type === 'oval') { a.pts = oval(a.m0, m).map(q => [q.x, q.y]); a.pts = Sew.curve(oval(a.m0, m), true); return; }
  if (!a.moved) return;
  if (a.type === 'pan') { view.x = a.v.x + s[0] - a.s0[0]; view.y = a.v.y + s[1] - a.s0[1]; return; }
  if (!p) return;
  if (a.type === 'center') {
    p.center = { x: r2(m[0]), y: r2(m[1]) };
    for (const q of doc.parts) { if (q === p) continue; const c = q.kind === 'area' && q.stitch === 'radial' ? q.center : q.kind === 'area' ? middle(q) : null; if (c && Math.hypot(c.x - m[0], c.y - m[1]) * view.k < 12) p.center = { x: r2(c.x), y: r2(c.y) }; } // ほかの中心や鼻に吸いつく
    return;
  }
  if (live !== sel) { live = sel; stale = true; }
  if (a.type === 'node') { p.nodes[node].x = r2(m[0]); p.nodes[node].y = r2(m[1]); }
  else if (a.type === 'move') { a.before.nodes.forEach((q, i) => { p.nodes[i].x = r2(q.x + dx); p.nodes[i].y = r2(q.y + dy); }); p.center = { x: r2(a.before.center.x + dx), y: r2(a.before.center.y + dy) }; }
  else if (a.type === 'size') {
    const k = clamp(Math.hypot(Math.max(0.1, m[0] - a.o[0]), Math.max(0.1, m[1] - a.o[1])) / a.d, 0.1, 10), f = q => ({ x: r2(a.o[0] + (q.x - a.o[0]) * k), y: r2(a.o[1] + (q.y - a.o[1]) * k) });
    p.nodes = a.before.nodes.map(q => ({ ...q, ...f(q) })); p.center = f(a.before.center);
  }
}
const middle = p => { const b = boxOf(p); return { x: r2((b[0] + b[2]) / 2), y: r2((b[1] + b[3]) / 2) }; };
function oval([x0, y0], [x1, y1]) { const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, rx = Math.abs(x1 - x0) / 2, ry = Math.abs(y1 - y0) / 2; return Array.from({ length: 8 }, (_, i) => ({ x: r2(cx + rx * Math.cos(i * Math.PI / 4)), y: r2(cy + ry * Math.sin(i * Math.PI / 4)) })); }
function cancel() { const p = partOf(sel); if (act && act.before && p) Object.assign(p, act.before); act = null; if (live) { live = null; stale = true; } }
function end() {
  const a = act; act = null;
  if (a.pts) { add(a); return; }
  if (a.type === 'pan') {
    if (a.moved) { stale = true; return; }
    if (tab === 'edit' || tab === 'order') { const id = hitPart(...a.s0); if (how === 'shape' && id === null) { node = null; } else select(id); refresh(); }
    return;
  }
  live = null; stale = true;
  if (!a.moved && (a.type === 'move')) { const id = hitPart(...a.s0); if (id !== sel) { select(id); refresh(); } return; } // 重なった上の部品を選び直す
  commit();
}

function add(a) { // 描いた形を部品にする
  let nodes;
  const box = a.pts.reduce((r, q) => [Math.min(r[0], q[0]), Math.min(r[1], q[1]), Math.max(r[2], q[0]), Math.max(r[3], q[1])], [1e9, 1e9, -1e9, -1e9]), w = box[2] - box[0], h = box[3] - box[1];
  if (a.type === 'oval') { if (w < 1 || h < 1) return say('まるは、指をななめに引いて描きます'); nodes = oval([box[0], box[1]], [box[2], box[3]]); }
  else if (a.type === 'line') { if (Math.hypot(w, h) < 1) return say('線は、指ですっと引いて描きます'); nodes = Sew.fit(a.pts, false, 0.15); }
  else { if (Math.max(w, h) < 1.5) return say('ぐるっと囲むように描いてください'); nodes = Sew.fit(a.pts, true, 0.2); }
  if (!nodes || (a.type !== 'line' && Sew.areaSum(Sew.outline({ kind: 'area', nodes })) < 1)) return say('形が細すぎました。ぐるっと囲むように描いてください');
  nodes.forEach(q => { q.x = r2(q.x); q.y = r2(q.y); });
  const p = { id: doc.next++, kind: a.type === 'line' ? 'line' : 'area', nodes, stitch: a.type === 'line' ? 'satin' : stitch, color, angle: 0, center: { x: 0, y: 0 }, width };
  auto(p); doc.parts.push(p); sel = p.id; node = null; commit();
}
function auto(p) { // 縫い方に合わせて、糸の向きと中心をおまかせで決める
  if (p.kind === 'line') return;
  if (p.stitch === 'satin') p.angle = Sew.satinAngle(p);
  if (p.stitch === 'tatami') p.angle = 45;
  if (p.stitch === 'radial') { const last = [...doc.parts].reverse().find(q => q !== p && q.kind === 'area' && q.stitch === 'radial'); p.center = last ? { ...last.center } : middle(p); }
}

// ---- 画面の部品 -----------------------------------------------------------------------
function select(id) { if (id !== sel) node = null; sel = id; }
function press(seg, v) { for (const b of $(seg).children) b.setAttribute('aria-pressed', b.value === v); }
function chip(id, c) { $(id).firstElementChild.style.background = Pes.hex(c); $(id).lastElementChild.textContent = Pes.THREADS[c][4]; }
function buttons() {
  const p = partOf(sel), i = doc.parts.indexOf(p), area = p && p.kind === 'area';
  $('undo').disabled = !undo.length; $('redo').disabled = !redo.length;
  press('tool', tool); press('dStitch', stitch); chip('dColor', color); $('dStitch').hidden = tool === 'line'; $('dWidthBox').hidden = tool !== 'line'; $('dWidth').value = width; $('dWidthOut').textContent = width.toFixed(1) + ' mm';
  $('noSel').hidden = !!p; $('sel').hidden = !p; $('empty').hidden = !!(doc.parts.length || pic || tab !== 'draw');
  if (p) {
    const shape = how === 'shape'; press('how', how); chip('eColor', p.color); press('eStitch', p.stitch);
    $('moveRow').hidden = shape; $('eStitch').hidden = !area; $('eWidthBox').hidden = area; $('eWidth').value = p.width; $('eWidthOut').textContent = p.width.toFixed(1) + ' mm';
    $('angleRow').hidden = shape || !area || p.stitch === 'radial'; $('angle').value = p.angle; $('angleOut').textContent = p.angle === 0 ? 'よこ' : p.angle === 90 ? 'たて' : p.angle + '度';
    $('centerRow').hidden = shape || !area || p.stitch !== 'radial'; $('sameCenter').hidden = !doc.parts.some(q => q !== p && q.kind === 'area' && q.stitch === 'radial' && (q.center.x !== p.center.x || q.center.y !== p.center.y));
    $('partActs').hidden = shape; $('nodeActs').hidden = !shape; $('down').disabled = i <= 0; $('up').disabled = i === doc.parts.length - 1;
    const n = p.nodes[node]; $('delNode').disabled = !n || p.nodes.length <= (area ? 3 : 2); $('cornerNode').disabled = !n; $('cornerNode').textContent = n && n.c ? '丸くする' : '角にする';
  }
  for (const b of $('tabs').children) b.setAttribute('aria-pressed', b.value === tab);
  app.dataset.tab = tab;
}
const sizeText = () => info.n ? `${info.w.toFixed(1)} × ${info.h.toFixed(1)} mm` : `${doc.hoop[0]} × ${doc.hoop[1]} mm の枠`;
function refresh() { resew(); stale = true; $('size').textContent = sizeText(); buttons(); if (tab === 'order') list(); if (tab === 'save') summary(); paint(); }
function go(t) {
  const was = tab; tab = t; if (how === 'shape' && t !== 'edit') { how = 'move'; fitTo(0, 0, doc.hoop[0], doc.hoop[1], 10); }
  if (t === 'save' || (t === 'draw' && was !== 'draw')) { if (t === 'save') sel = null; }
  buttons(); resize(); refresh();
}
$('tabs').onclick = e => { const b = e.target.closest('button'); if (b) go(b.value); };
$('tool').onclick = e => { if (e.target.value) { tool = e.target.value; buttons(); } };
$('dStitch').onclick = e => { if (e.target.value) { stitch = e.target.value; buttons(); } };
$('dWidth').oninput = e => { width = +e.target.value; buttons(); };
$('dColor').onclick = () => colors(color, c => { color = c; buttons(); });
$('eColor').onclick = () => { const p = partOf(sel); if (p) colors(p.color, c => { p.color = c; commit(); }); };
$('eStitch').onclick = e => { const p = partOf(sel); if (e.target.value && p && p.stitch !== e.target.value) { p.stitch = e.target.value; auto(p); commit(); } };
$('how').onclick = e => {
  const v = e.target.value, p = partOf(sel); if (!v || v === how || !p) return; how = v; node = null; buttons(); resize();
  if (v === 'shape') { const b = boxOf(p); fitTo(...b, 44); } else fitTo(0, 0, doc.hoop[0], doc.hoop[1], 10); // 小さい部品でも点をつまめる大きさにする
  stale = true; paint();
};
const sliding = (id, f) => { $(id).oninput = e => { const p = partOf(sel); if (p) { f(p, +e.target.value); refresh(); } }; $(id).onchange = commit; };
sliding('angle', (p, v) => { p.angle = v; }); sliding('eWidth', (p, v) => { p.width = v; });
$('sameCenter').onclick = () => { const p = partOf(sel), q = [...doc.parts].reverse().find(q => q !== p && q.kind === 'area' && q.stitch === 'radial' && (q.center.x !== p.center.x || q.center.y !== p.center.y)); if (q) { p.center = { ...q.center }; commit(); } };
function shift(id, d) { const i = doc.parts.findIndex(p => p.id === id), j = i + d; if (i < 0 || j < 0 || j >= doc.parts.length) return;[doc.parts[i], doc.parts[j]] = [doc.parts[j], doc.parts[i]]; commit(); }
$('up').onclick = () => shift(sel, 1); $('down').onclick = () => shift(sel, -1);
$('del').onclick = () => { doc.parts = doc.parts.filter(p => p.id !== sel); sel = null; commit(); say('消しました。上の矢印で元に戻せます'); };
$('mirror').onclick = () => {
  const p = partOf(sel); if (!p) return; const X = doc.hoop[0], q = copy(p); q.id = doc.next++; q.nodes = p.nodes.map(n => ({ ...n, x: r2(X - n.x) })).reverse(); q.center.x = r2(X - p.center.x); q.angle = (180 - p.angle) % 180;
  doc.parts.splice(doc.parts.indexOf(p) + 1, 0, q); sel = q.id; commit(); say('まん中の点線をはさんで、反対側に作りました');
};
$('addNode').onclick = () => {
  const p = partOf(sel); if (!p) return; const n = p.nodes, closed = p.kind === 'area'; let i = node;
  if (i === null || (!closed && i === n.length - 1)) { i = 0; let L = 0; for (let k = 0; k < (closed ? n.length : n.length - 1); k++) { const q = n[(k + 1) % n.length], d = Math.hypot(q.x - n[k].x, q.y - n[k].y); if (d > L) { L = d; i = k; } } }
  if (n.length >= 200) return say('点が多すぎます'); const a = n[i], b = n[(i + 1) % n.length], line = Sew.curve(n, closed); let best = null, bd = 1e9; const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
  for (const q of line) { const d = Math.hypot(q[0] - mx, q[1] - my); if (d < bd) { bd = d; best = q; } }
  n.splice(i + 1, 0, { x: r2(best[0]), y: r2(best[1]) }); node = i + 1; commit();
};
$('delNode').onclick = () => { const p = partOf(sel); if (p && node !== null && p.nodes.length > (p.kind === 'area' ? 3 : 2)) { p.nodes.splice(node, 1); node = null; commit(); } };
$('cornerNode').onclick = () => { const p = partOf(sel), n = p && p.nodes[node]; if (n) { if (n.c) delete n.c; else n.c = 1; commit(); } };
$('undo').onclick = () => travel(undo, redo); $('redo').onclick = () => travel(redo, undo);
$('fit').onclick = fitAll;
addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key === 'z') { e.preventDefault(); if (e.shiftKey) travel(redo, undo); else travel(undo, redo); } });

let sayTimer = 0;
function say(t) { $('toast').textContent = t; $('toast').classList.add('on'); clearTimeout(sayTimer); sayTimer = setTimeout(() => $('toast').classList.remove('on'), 3200); }

// ---- 下から出る板 ------------------------------------------------------------------------
function sheet(title, fill) { $('sheet').querySelector('h2').textContent = title; $('body').replaceChildren(); fill($('body')); app.classList.add('sheet'); $('closeSheet').focus(); }
const closeSheet = () => app.classList.remove('sheet'); $('closeSheet').onclick = $('shade').onclick = closeSheet;
const el = (t, o, ...kids) => { const e = Object.assign(document.createElement(t), o); e.append(...kids); return e; };
const hue = i => { const [r, gg, b] = Pes.THREADS[i].map(v => v / 255), M = Math.max(r, gg, b), m = Math.min(r, gg, b), d = M - m; if (d < 0.08) return [0, M]; const h = M === r ? ((gg - b) / d + 6) % 6 : M === gg ? (b - r) / d + 2 : (r - gg) / d + 4; return [1 + Math.round(h * 1.7) % 10, M]; };
const SORTED = Array.from({ length: 64 }, (_, i) => i + 1).sort((a, b) => { const x = hue(a), y = hue(b); return x[0] - y[0] || y[1] - x[1]; });
function colors(now, done) {
  sheet('糸の色', box => {
    const grid = ids => el('div', { className: 'colors' }, ...ids.map(i => { const b = el('button', { title: Pes.THREADS[i][4], onclick: () => { closeSheet(); done(i); } }); b.style.background = Pes.hex(i); b.setAttribute('aria-label', Pes.THREADS[i][4]); b.setAttribute('aria-pressed', i === now); return b; }));
    const used = [...new Set(doc.parts.map(p => p.color))];
    if (used.length) box.append(el('h3', { textContent: 'この作品で使っている色' }), grid(used));
    box.append(el('h3', { textContent: 'ブラザーの標準の 64 色' }), grid(SORTED), el('p', { className: 'hint', textContent: `いま選んでいる色: ${Pes.THREADS[now][4]}（${now}番）` }));
  });
}

async function setPic(blob, long, alpha) {
  const url = URL.createObjectURL(blob);
  try {
    const im = new Image(); await new Promise((ok, ng) => { im.onload = ok; im.onerror = () => ng(new Error('image')); im.src = url; });
    if (!im.naturalWidth) throw new Error('image');
    const k = Math.min(1, 1400 / Math.max(im.naturalWidth, im.naturalHeight)), c = document.createElement('canvas'); // 大きい写真は、ここで小さくしてメモリを節約する
    c.width = Math.max(1, Math.round(im.naturalWidth * k)); c.height = Math.max(1, Math.round(im.naturalHeight * k)); c.getContext('2d').drawImage(im, 0, 0, c.width, c.height);
    const small = k < 1 ? await new Promise(ok => c.toBlob(ok, 'image/jpeg', 0.88)) : blob;
    pic = { img: c, blob: small || blob, long: long || Math.min(doc.hoop[0], doc.hoop[1]) * 0.7, alpha: alpha || 0.7 };
  } finally { URL.revokeObjectURL(url); }
}
const choosePic = () => $('picFile').click();
$('picBtn').onclick = () => pic ? picSheet() : choosePic(); $('openPic').onclick = choosePic;
$('picFile').onchange = async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try { await setPic(f); tab = 'draw'; refresh(); keep(); picSheet(); } catch (x) { say('この絵は開けませんでした。スクリーンショットにすると開けることがあります'); }
};
function picSheet() {
  sheet('下絵', box => {
    const out = el('output', { textContent: Math.round(pic.long) + ' mm' }), size = el('input', { type: 'range', min: 20, max: Math.max(...doc.hoop), step: 1, value: pic.long, oninput: e => { pic.long = +e.target.value; out.textContent = pic.long + ' mm'; paint(); }, onchange: keep });
    const a = el('input', { type: 'range', min: 0.15, max: 1, step: 0.05, value: pic.alpha, oninput: e => { pic.alpha = +e.target.value; paint(); }, onchange: keep });
    box.append(el('label', { className: 'slide' }, '大きさ', size, out), el('label', { className: 'slide' }, '濃さ', a, el('output')),
      el('div', { className: 'row acts' }, el('button', { textContent: 'ほかの絵にする', onclick: () => { closeSheet(); choosePic(); } }), el('button', { textContent: '下絵をはずす', className: 'warn', onclick: () => { pic = null; closeSheet(); refresh(); keep(); } }), el('button', { textContent: 'なぞる', className: 'main', onclick: closeSheet })));
  });
}

// ---- 作品の出し入れ ------------------------------------------------------------------------
function thumb() {
  try { const c = document.createElement('canvas'); c.width = c.height = 112; mini(c, sewn, info.box); return c.toDataURL('image/png'); } catch (e) { return ''; }
}
function mini(c, list, box) { const x = c.getContext('2d'); if (!box) return; const k = Math.min(c.width / (box[2] - box[0] + 2), c.height / (box[3] - box[1] + 2)); x.setTransform(k, 0, 0, k, c.width / 2 - (box[0] + box[2]) / 2 * k, c.height / 2 - (box[1] + box[3]) / 2 * k); for (const s of list) drawRuns(x, s.pieces, s.color); }
function open(d, picture) { doc = d; pic = picture || null; undo = []; redo = []; sel = node = null; how = 'move'; tab = 'draw'; base = snapshot(); closeSheet(); buttons(); W = 0; resize(); refresh(); keep(); }
async function stash() { clearTimeout(keepTimer); if (doc.parts.length || pic) await idb('readwrite', s => s.put(record())); }
$('works').onclick = () => sheet('作品（試作版）', async box => {
  const act2 = el('div', { className: 'row acts' }, el('button', { textContent: '新しく描く', className: 'main', onclick: async () => {
    try { await stash(); } catch (e) { if (doc.parts.length && !box.dataset.sure) { box.dataset.sure = 1; return say('いまの作品を取っておけません。もう一度押すと、消して新しくします'); } }
    open(blank());
  } }), el('button', { textContent: '直せるデータを開く', onclick: () => $('docFile').click() }));
  const old = el('div', { className: 'works' });
  box.append(act2, old, el('h3', { textContent: '消えないようにするには' }), el('p', { className: 'hint', textContent: '描いたものは、このスマホの中だけに自動で残ります。Safari は 7 日使わないと消すことがあるので、共有ボタンの「ホーム画面に追加」で置いた画面から描くのがおすすめです。大事な作品は「受け取る」の「あとで直せるデータ」も保存してください。' }));
  try {
    const all = (await idb('readonly', s => s.getAll())).filter(w => w.key !== doc.key).sort((a, b) => b.at - a.at);
    if (all.length) old.append(el('h3', { textContent: '前の作品' }));
    for (const w of all.slice(0, 30)) {
      const d = new Date(w.at), row = el('div', { className: 'work' }); let sure = false;
      row.append(el('img', { src: /^data:image\/png/.test(w.thumb) ? w.thumb : '', alt: '' }), el('button', { className: 'name', textContent: `${d.getMonth() + 1}月${d.getDate()}日 ${d.getHours()}:${String(d.getMinutes()).padStart(2, '0')}`, onclick: async () => {
        try { await stash(); } catch (e) { /* 開くほうを優先 */ }
        try { const nd = check(w.doc); pic = null; if (w.pic) await setPic(w.pic.blob, w.pic.long, w.pic.alpha).catch(() => {}); open(nd, pic); } catch (e) { say('この作品は開けませんでした'); }
      } }), el('button', { className: 'warn', textContent: '消す', onclick: async e => { if (!sure) { sure = true; e.target.textContent = '本当に消す'; return; } try { await idb('readwrite', s => s.delete(w.key)); row.remove(); } catch (x) { say('消せませんでした'); } } }));
      old.append(row);
    }
  } catch (e) { console.warn(e); }
});
$('openSample').onclick = () => { const d = blank(); d.parts = copy(Sample.parts); d.next = d.parts.length + 1; open(d, null); say('見本を開きました。「直す」で部品をさわってみてください'); };
$('docFile').onchange = async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try {
    if (f.size > 5e6) throw new Error('big');
    const t = await f.text(); if (t.startsWith('#PES')) return say('これはミシン用のPESです。直せるのは、名前の終わりが「.nui.json」のほうです');
    const j = JSON.parse(t); if (j.app !== 'yubi') throw new Error('bad'); const d = check(j.doc); d.key = Date.now().toString(36);
    try { await stash(); } catch (x) { /* 開くほうを優先 */ } open(d, null); say('開きました');
  } catch (x) { closeSheet(); say('開けませんでした。名前の終わりが「.nui.json」のファイルを選んでください'); }
};

// ---- 縫う順 -----------------------------------------------------------------------------
function list() {
  const ol = $('list'), top = $('panel').scrollTop; ol.replaceChildren();
  $('play').disabled = !info.n; $('orderHint').textContent = doc.parts.length ? '上から順に縫います。' : 'まだ部品がありません。';
  doc.parts.forEach((p, i) => {
    const c = el('canvas', { width: 88, height: 88 }), o = Sew.outline(p), b = boxOf(p), x = c.getContext('2d'), k = Math.min(72 / (b[2] - b[0] || 1), 72 / (b[3] - b[1] || 1), 20);
    x.translate(44 - (b[0] + b[2]) / 2 * k, 44 - (b[1] + b[3]) / 2 * k); x.scale(k, k); x.fillStyle = Pes.hex(p.color); x.fill(pathOf(o), 'evenodd');
    const mv = (t, d, n) => { const q = el('button', { className: 'icon', disabled: n, onclick: () => { sel = p.id; shift(p.id, d); } }); q.setAttribute('aria-label', t); q.innerHTML = `<svg viewBox="0 0 24 24"><path d="${d < 0 ? 'm6 15 6-6 6 6' : 'm6 9 6 6 6-6'}"/></svg>`; return q; };
    ol.append(el('li', { className: p.id === sel ? 'on' : '' }, c, el('button', { className: 'name', onclick: () => { select(p.id === sel ? null : p.id); refresh(); } }, `${i + 1}. ${Pes.THREADS[p.color][4]}`, el('small', { textContent: p.kind === 'line' ? `線 ${p.width.toFixed(1)}mm` : STITCH[p.stitch] })), mv('先に縫う', -1, !i), mv('後に縫う', 1, i === doc.parts.length - 1)));
  });
  $('panel').scrollTop = top;
}

let player = null;
$('play').onclick = () => {
  if (!info.n) return; const segs = [], starts = [], lay = document.createElement('canvas'), pg = lay.getContext('2d');
  blocks.forEach((b, k) => { starts.push(segs.length); b.runs.forEach((r, j) => { for (let i = 1; i < r.length; i++) segs.push([r[i - 1], r[i], b.color, k, i]); }); });
  const rate = [1, 3, 9]; let at = 0, done = 0, run = true, last = 0, sp = 1, v = null;
  const draw = () => {
    if (!v || v.k !== view.k || v.x !== view.x || v.y !== view.y || lay.width !== cv.width || lay.height !== cv.height || at < done) { lay.width = cv.width; lay.height = cv.height; v = { ...view }; done = 0; pg.setTransform(dpr * v.k, 0, 0, dpr * v.k, dpr * v.x, dpr * v.y); }
    pg.lineWidth = 0.34; pg.lineCap = 'round'; const n = Math.floor(at); let key = null;
    for (; done < n; done++) { const [a, b, c, , i] = segs[done], s = shades(c)[tone(b[0] - a[0], b[1] - a[1], i)]; if (s !== key) { if (key) pg.stroke(); pg.beginPath(); pg.strokeStyle = key = s; } pg.moveTo(a[0], a[1]); pg.lineTo(b[0], b[1]); }
    if (key) pg.stroke();
  };
  const cur = () => segs[clamp(Math.floor(at), 0, segs.length - 1)];
  const text = () => { const s = cur(); $('now').firstElementChild.style.background = Pes.hex(s[2]); $('now').lastElementChild.textContent = at >= segs.length ? `縫い終わり（${info.n.toLocaleString()}針）` : `${s[3] + 1} / ${blocks.length} 本目の糸 ${Pes.THREADS[s[2]][4]}　${Math.floor(at).toLocaleString()}針`; $('seek').value = at; $('toggle').textContent = run ? '止める' : at >= segs.length ? 'もう一度' : '再生'; };
  player = {
    paint() { draw(); g.setTransform(1, 0, 0, 1, 0, 0); g.drawImage(lay, 0, 0); g.setTransform(dpr, 0, 0, dpr, 0, 0); if (at < segs.length) { const [x, y] = toScreen(...cur()[0]); dot(x, y, 5, '#fff', '#d9411e'); } },
    go(i) { at = clamp(i, 0, segs.length); text(); paint(); },
    jump(d) { const k = at >= segs.length ? blocks.length : cur()[3]; this.go(d > 0 ? (starts[k + 1] ?? segs.length) : at - starts[k] > 40 && k < blocks.length ? starts[k] : starts[Math.max(0, k - 1)]); },
    toggle() { if (!run && at >= segs.length) at = 0; run = !run; last = 0; text(); if (run) requestAnimationFrame(tick); paint(); },
    speed() { sp = (sp + 1) % 3; $('speed').textContent = '速さ ' + ['ゆっくり', 'ふつう', 'はやい'][sp]; }, hold() { run = false; text(); }, stop() { run = false; }, get at() { return at; }, get n() { return segs.length; },
  };
  const me = player;
  const tick = t => { if (player !== me || !run) return; if (last) at = Math.min(segs.length, at + Math.min(100, t - last) / 1000 * clamp(segs.length / 75, 30, 400) * rate[sp]); last = t; if (at >= segs.length) run = false; text(); render(); if (run) requestAnimationFrame(tick); };
  $('seek').max = segs.length; $('speed').textContent = '速さ ふつう'; sel = null; app.classList.add('playing'); resize(); fitTo(0, 0, doc.hoop[0], doc.hoop[1], 10); text(); requestAnimationFrame(tick);
};
$('seek').oninput = e => { const v = +e.target.value; player.hold(); player.go(v); };
$('toggle').onclick = () => player.toggle(); $('speed').onclick = () => player.speed(); $('prevC').onclick = () => player.jump(-1); $('nextC').onclick = () => player.jump(1);
$('endPlay').onclick = () => { player.stop(); player = null; app.classList.remove('playing'); resize(); refresh(); };

// ---- 受け取る ------------------------------------------------------------------------------
const fitsHoop = () => { const [w, h] = doc.hoop; return info.w <= w + 0.05 && info.h <= h + 0.05; };
function summary() {
  const ok = info.n > 0;
  $('sum').textContent = ok ? `${sizeText()}、${info.n.toLocaleString()}針、糸 ${info.colors}色（糸替え${info.changes}回）、糸切り${info.trims}回、およそ${Math.max(1, Math.round(info.minutes))}分` : 'まだ部品がありません。「描く」で形を描いてください。';
  const w = []; if (ok && !fitsHoop()) w.push(`${doc.hoop[0]} × ${doc.hoop[1]} mm の枠に入りません。長い辺を小さくするか、枠を変えてください。`);
  if (info.colors > 6) w.push(`糸が ${info.colors} 色あります。6 針のミシンでは、途中で糸のかけ替えが要ります。`);
  const lost = sewn.filter(s => !s.pieces.length).length; if (lost) w.push(`小さすぎるか、ほかの部品の下に隠れて、縫わない部品が ${lost} 個あります。`);
  $('warn').replaceChildren(...w.map(t => el('li', { textContent: t })));
  $('long').value = ok ? Math.round(Math.max(info.w, info.h) * 10) / 10 : ''; $('long').disabled = !ok; $('hoop').value = doc.hoop.join('x');
  for (const id of ['pesShare', 'pesSave']) $(id).disabled = !ok || !fitsHoop(); for (const id of ['docShare', 'docSave']) $(id).disabled = !doc.parts.length;
  const can = canShare(); $('pesShare').hidden = $('docShare').hidden = !can;
}
$('long').onchange = e => {
  const v = parseFloat(e.target.value), old = Math.max(info.w, info.h); if (!(v >= 10 && v <= 300) || !old) { say('10 から 300 の数字を入れてください'); summary(); return; }
  const [hx, hy] = doc.hoop, whole = v / old, near = Math.abs((info.box[0] + info.box[2] - hx) / 2) < 0.5 && Math.abs((info.box[1] + info.box[3] - hy) / 2) < 0.5;
  doc.parts.forEach(p => { if (p.kind === 'line') p.width = clamp(Math.round(p.width * whole * 10) / 10, 0.4, 6); });
  for (let i = 0; i < 3; i++) { // 大きさを変えて、枠のまん中に置く。縫い縮みの分は一緒に伸びないので、少しずつ合わせる
    const k = v / Math.max(info.w, info.h), cx = (info.box[0] + info.box[2]) / 2, cy = (info.box[1] + info.box[3]) / 2, f = q => ({ x: hx / 2 + (q.x - cx) * k, y: hy / 2 + (q.y - cy) * k });
    doc.parts.forEach(p => { p.nodes = p.nodes.map(n => ({ ...n, ...f(n) })); p.center = f(p.center); }); resew(); if (!info.n) break;
  }
  const tidy = q => { q.x = r2(q.x); q.y = r2(q.y); }; doc.parts.forEach(p => { p.nodes.forEach(tidy); tidy(p.center); });
  if (pic && near) pic.long = clamp(pic.long * whole, 10, 400); commit();
};
$('hoop').onchange = e => { const [w, h] = e.target.value.split('x').map(Number), dx = (w - doc.hoop[0]) / 2, dy = (h - doc.hoop[1]) / 2; doc.hoop = [w, h]; doc.parts.forEach(p => { p.nodes.forEach(n => { n.x = r2(n.x + dx); n.y = r2(n.y + dy); }); p.center = { x: r2(p.center.x + dx), y: r2(p.center.y + dy) }; }); commit(); fitAll(); };

const stamp = () => { const d = new Date(), p = v => String(v).padStart(2, '0'); return p(d.getMonth() + 1) + p(d.getDate()) + '_' + p(d.getHours()) + p(d.getMinutes()); };
const files = { // ブラザーの説明書に合わせて、名前は半角の英数字と _ だけ
  pes: () => new File([Pes.write(blocks, doc.hoop, 'N' + stamp().replace('_', '').slice(0, 7))], `nui_${stamp()}.pes`, { type: 'application/octet-stream' }),
  doc: () => new File([JSON.stringify({ app: 'yubi', doc })], `nui_${stamp()}.nui.json`, { type: 'application/json' }),
};
const canShare = () => { if (window.Trial) return false; try { return !!(navigator.canShare && navigator.canShare({ files: [new File(['a'], 'a.pes', { type: 'application/octet-stream' })] })); } catch (e) { return false; } };
async function give(kind, share) {
  let f; try { f = files[kind](); } catch (e) { console.error(e); return say(e.message === 'colors' ? '糸替えが多すぎます。同じ色の部品を続けて縫う順にしてください' : 'ファイルを作れませんでした'); }
  try {
    if (share) { await navigator.share({ files: [f] }); return; }
    if (window.Trial) { await Trial.save(f); return say('保存しました'); }
    const a = el('a', { href: URL.createObjectURL(f), download: f.name }); document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    say(`${f.name} を保存しました。「ファイル」アプリのダウンロードを見てください`);
  } catch (e) {
    if (e && (e.name === 'AbortError' || e.code === 'declined')) return; // 本人がやめた
    console.warn(e); say(share ? 'このブラウザでは送れませんでした。「保存」を使ってください' : '保存できませんでした。もう一度押してみてください');
  }
}
$('pesShare').onclick = () => give('pes', true); $('pesSave').onclick = () => give('pes', false); $('docShare').onclick = () => give('doc', true); $('docSave').onclick = () => give('doc', false);

// ---- はじめ ------------------------------------------------------------------------------
new ResizeObserver(resize).observe($('stage'));
(async () => {
  restoreNow(); buttons(); resize(); fitAll(); refresh();
  await restoreMore(); fitAll(); refresh(); if (doc.parts.length) $('saved').textContent = 'このスマホに保存ずみ';
  try { if (navigator.storage && navigator.storage.persist) navigator.storage.persist(); } catch (e) { /* なくても動く */ }
  window.Yubi = { get doc() { return doc; }, get info() { return info; }, get blocks() { return blocks; }, get view() { return view; }, get player() { return player; }, files, toScreen }; // 動作確認用
  document.dispatchEvent(new Event('yubi-ready'));
})();
})();
