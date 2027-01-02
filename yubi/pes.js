/* PES（版 6）に書き出す。並びは pyembroidery 1.5.1（MIT License, EmbroidePy）の書き方に合わせた。
   色はブラザーの標準 64 色だけを使うので、ミシンの画面と刺しゅうPRO で同じ色になる。 */
(function (root) {
  'use strict';
  // [赤, 緑, 青, 英語名, 日本語の呼び方]  番号は 1 から
  const THREADS = [null,
    [14, 31, 124, 'Prussian Blue', '紺'], [10, 85, 163, 'Blue', '青'], [0, 135, 119, 'Teal Green', '青緑'], [75, 107, 175, 'Cornflower Blue', 'くすんだ青'],
    [237, 23, 31, 'Red', '赤'], [209, 92, 0, 'Reddish Brown', '赤茶'], [145, 54, 151, 'Magenta', '赤紫'], [228, 154, 203, 'Light Lilac', 'うす紅藤'],
    [145, 95, 172, 'Lilac', '藤色'], [158, 214, 125, 'Mint Green', '若葉'], [232, 169, 0, 'Deep Gold', '濃い金色'], [254, 186, 53, 'Orange', '山吹'],
    [255, 255, 0, 'Yellow', '黄色'], [112, 188, 31, 'Lime Green', '黄緑'], [186, 152, 0, 'Brass', '真ちゅう色'], [168, 168, 168, 'Silver', '銀ねず'],
    [125, 111, 0, 'Russet Brown', '黄土茶'], [255, 255, 179, 'Cream Brown', 'クリーム'], [79, 85, 86, 'Pewter', '濃いグレー'], [0, 0, 0, 'Black', '黒'],
    [11, 61, 145, 'Ultramarine', '群青'], [119, 1, 118, 'Royal Purple', '濃い赤紫'], [41, 49, 51, 'Dark Gray', '墨色'], [42, 19, 1, 'Dark Brown', 'こげ茶'],
    [246, 74, 138, 'Deep Rose', '濃いピンク'], [178, 118, 36, 'Light Brown', '茶色'], [252, 187, 197, 'Salmon Pink', 'サーモンピンク'], [254, 55, 15, 'Vermilion', '朱色'],
    [240, 240, 240, 'White', '白'], [106, 28, 138, 'Violet', 'すみれ色'], [168, 221, 196, 'Seacrest', 'うすい青緑'], [37, 132, 187, 'Sky Blue', '空色'],
    [254, 179, 67, 'Pumpkin', 'かぼちゃ色'], [255, 243, 107, 'Cream Yellow', 'レモンクリーム'], [208, 166, 96, 'Khaki', 'きつね色'], [209, 84, 0, 'Clay Brown', 'れんが色'],
    [102, 186, 73, 'Leaf Green', '葉っぱ色'], [19, 74, 70, 'Peacock Blue', '深い青緑'], [135, 135, 135, 'Gray', 'グレー'], [216, 204, 198, 'Warm Gray', 'あたたかいグレー'],
    [67, 86, 7, 'Dark Olive', '濃いオリーブ'], [253, 217, 222, 'Flesh Pink', 'うすピンク'], [249, 147, 188, 'Pink', 'ピンク'], [0, 56, 34, 'Deep Green', '深緑'],
    [178, 175, 212, 'Lavender', 'ラベンダー'], [104, 106, 176, 'Wisteria Violet', '青藤'], [239, 227, 185, 'Beige', 'ベージュ'], [247, 56, 102, 'Carmine', '紅色'],
    [181, 75, 100, 'Amber Red', 'あずき色'], [19, 43, 26, 'Olive Green', '黒緑'], [199, 1, 86, 'Dark Fuchsia', '濃い紅'], [254, 158, 50, 'Tangerine', 'みかん色'],
    [168, 222, 235, 'Light Blue', '水色'], [0, 103, 62, 'Emerald Green', '緑'], [78, 41, 144, 'Purple', '紫'], [47, 126, 32, 'Moss Green', '草色'],
    [255, 204, 204, 'Flesh Pink', '桜色'], [255, 217, 17, 'Harvest Gold', 'たまご色'], [9, 91, 166, 'Electric Blue', '明るい青'], [240, 249, 112, 'Lemon Yellow', 'レモン色'],
    [227, 243, 91, 'Fresh Green', '黄みの若草'], [255, 153, 0, 'Orange', 'オレンジ'], [255, 240, 141, 'Cream Yellow', 'うすい黄色'], [255, 200, 200, 'Applique', '肌ピンク']];
  const hex = i => '#' + THREADS[i].slice(0, 3).map(v => v.toString(16).padStart(2, '0')).join('');

  class Bytes {
    constructor() { this.b = new Uint8Array(1 << 16); this.n = 0; }
    u8(v) { if (this.n === this.b.length) { const c = new Uint8Array(this.n * 2); c.set(this.b); this.b = c; } this.b[this.n++] = v & 255; }
    u16(v) { this.u8(v); this.u8(v >> 8); }
    u24(v) { this.u16(v); this.u8(v >> 16); }
    u32(v) { this.u16(v); this.u16(v >> 16); }
    f32(v) { const d = new DataView(new ArrayBuffer(4)); d.setFloat32(0, v, true); for (let i = 0; i < 4; i++) this.u8(d.getUint8(i)); }
    str(s) { for (const c of s) this.u8(c.charCodeAt(0)); }
    str8(s) { this.u8(s.length); this.str(s); }
    str16(s) { this.u16(s.length); this.str(s); }
    fill(v, n) { while (n-- > 0) this.u8(v); }
    put(at, v, size) { for (let i = 0; i < size; i++) this.b[at + i] = (v >> (8 * i)) & 255; }
    done() { return this.b.slice(0, this.n); }
  }

  function icon(points, ext, buffer) { // ミシンの画面に出る 48×38 の小さな絵
    const g = new Uint8Array(228);
    const row = (y, a) => a.forEach((v, i) => { g[y * 6 + i] = v; });
    row(1, [240, 255, 255, 255, 255, 15]); row(2, [8, 0, 0, 0, 0, 16]); row(3, [4, 0, 0, 0, 0, 32]);
    for (let y = 4; y < 34; y++) row(y, [2, 0, 0, 0, 0, 64]);
    row(34, [4, 0, 0, 0, 0, 32]); row(35, [8, 0, 0, 0, 0, 16]); row(36, [240, 255, 255, 255, 255, 15]);
    const [l, t, r, b] = ext, s = Math.min((48 - buffer) / ((r - l) || 1), (38 - buffer) / ((b - t) || 1));
    const tx = -(r + l) / 2 * s + 24, ty = -(b + t) / 2 * s + 19;
    for (const p of points) { const x = Math.floor(p[0] * s + tx), y = Math.floor(p[1] * s + ty); if (x >= 0 && x < 48 && y >= 0 && y < 38) g[y * 6 + (x >> 3)] |= 1 << (x % 8); }
    return g;
  }

  /* blocks: [{color: 1..64, runs: [[[x,y] mm ...] ...]}]  hoop: [幅, 高さ] mm  name: 半角英数字 */
  function write(blocks, hoop, name) {
    blocks = blocks.filter(b => b.runs.length);
    if (!blocks.length) throw new Error('empty');
    if (blocks.length > 200) throw new Error('colors');
    // 0.1mm の整数にして、まん中を原点に置く
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
    for (const k of blocks) for (const run of k.runs) for (const p of run) { const x = Math.round(p[0] * 10), y = Math.round(p[1] * 10); l = Math.min(l, x); r = Math.max(r, x); t = Math.min(t, y); b = Math.max(b, y); }
    if (![l, t, r, b].every(Number.isFinite)) throw new Error('number');
    const ox = Math.floor((l + r) / 2), oy = Math.floor((t + b) / 2);
    const B = blocks.map(k => ({ color: k.color, runs: k.runs.map(run => run.map(p => [Math.round(p[0] * 10) - ox, Math.round(p[1] * 10) - oy])) }));
    l -= ox; r -= ox; t -= oy; b -= oy;
    const cx = (l + r) / 2, cy = (t + b) / 2, L = l - cx, T = t - cy, R = r - cx, D = b - cy, W = R - L, H = D - T;
    const f = new Bytes(), label = (String(name || '').replace(/[^A-Za-z0-9]/g, '') || 'design').slice(0, 8);

    f.str('#PES0060'); const pecAt = f.n; f.u32(0);
    f.u16(1); f.str('02'); f.str8(label); f.u8(0); f.u8(0); f.u8(0); f.u8(0);
    f.u16(0); f.u16(0); f.u16(hoop[0]); f.u16(hoop[1]); f.u16(0);
    [0xC8, 0xC8, 0x64, 0x64, 0x64, 7, 0x13, 1, 1, 0, 100, 1, 0].forEach(v => f.u16(v));
    f.u8(0); [1, 0, 0, 1, 0, 0].forEach(v => f.f32(v));
    f.u16(0); f.u16(0); f.u16(0); f.u16(B.length);
    for (const k of B) { const c = THREADS[k.color]; f.str8(String(k.color)); f.u8(c[0]); f.u8(c[1]); f.u8(c[2]); f.u8(0); f.u32(0xA); f.str8(c[3]); f.str8('Brother'); f.str8('Brother'); }
    f.u16(1); f.u16(0xFFFF); f.u16(0);

    f.str16('CEmbOne'); f.fill(0, 16);
    [1, 0, 0, 1, 350 + 650 - W / 2, 100 + H + 900 - H / 2].forEach(v => f.f32(v));
    f.u16(1); f.u16(0); f.u16(0); f.u16(Math.trunc(W)); f.u16(Math.trunc(H)); f.fill(0, 8);
    const secAt = f.n; f.u16(0); f.u16(0xFFFF); f.u16(0);
    f.str16('CSewSeg');
    const ax = L + cx, ay = D + cy, log = []; let sec = 0, prev = -1, x = 0, y = 0, first = true;
    const last = B.map(k => { for (let i = B.length - 1; ; i--) if (B[i].color === k.color) return i; });
    const seg = (flag, code, pts) => { if (!first) f.u16(0x8003); first = false; if (prev !== code) { log.push([sec, code]); prev = code; } f.u16(flag); f.u16(code); f.u16(pts.length); for (const p of pts) { f.u16(Math.trunc(p[0] - ax)); f.u16(Math.trunc(p[1] - ay)); } sec++; };
    B.forEach((k, i) => k.runs.forEach(run => { seg(1, last[i], [[x, y], run[0]]); seg(0, last[i], run);[x, y] = run[run.length - 1]; }));
    f.u16(log.length); for (const g of log) { f.u16(g[0]); f.u16(g[1]); }
    f.put(secAt, sec, 2); f.u16(0); f.u16(0);
    f.u32(0); f.u32(0); log.forEach((_, i) => { f.u32(i); f.u32(0); });

    // ここからミシンが読む部分 (PEC)
    f.put(pecAt, f.n, 4);
    f.str('LA:' + label.padEnd(16) + '\r'); f.fill(0x20, 12); f.u8(0xFF); f.u8(0); f.u8(6); f.u8(38);
    f.fill(0x20, 12); const idx = [B.length - 1, ...B.map(k => k.color)]; idx.forEach(v => f.u8(v)); f.fill(0x20, 463 - B.length);
    const at = f.n; f.u16(0); f.u24(0); f.u8(0x31); f.u8(0xFF); f.u8(0xF0); f.u16(r - l); f.u16(b - t); f.u16(0x1E0); f.u16(0x1B0);
    const val = (v, long, flag) => { if (!long && v > -64 && v < 63) f.u8(v & 127); else { v = (v & 0xFFF) | 0x8000 | (flag << 8); f.u8(v >> 8); f.u8(v); } };
    let px = 0, py = 0, two = true, begin = true;
    B.forEach((k, i) => {
      if (i) { f.u8(0xFE); f.u8(0xB0); f.u8(two ? 2 : 1); two = !two; }
      for (const run of k.runs) {
        const flag = begin ? 0x10 : 0x20; begin = false;
        val(run[0][0] - px, true, flag); val(run[0][1] - py, true, flag); [px, py] = run[0];
        for (const p of run) { val(p[0] - px, false, 0); val(p[1] - py, false, 0); [px, py] = p; }
      }
    });
    f.u8(0xFF); f.put(at + 2, f.n - at, 3);
    const ext = [l, t, r, b], flat = k => k.runs.flat();
    for (const v of icon(B.flatMap(flat), ext, 4)) f.u8(v);
    for (const k of B) for (const v of icon(flat(k), ext, 5)) f.u8(v);
    idx.forEach(v => f.u8(v)); f.fill(0x20, 128 - idx.length);
    f.fill(0, 0x90 * B.length);
    for (const k of B) { const c = THREADS[k.color]; f.u24(c[0] << 16 | c[1] << 8 | c[2]); }
    f.u16(0);
    return f.done();
  }

  const api = { THREADS, hex, write };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Pes = api;
})(typeof self !== 'undefined' ? self : globalThis);
