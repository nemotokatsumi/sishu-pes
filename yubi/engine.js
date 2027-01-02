/* 縫い目を作るところ。長さはすべて mm。画面とは切り離してあるので、Node でも動く。
   部品: {id, kind:'area'|'line', nodes:[{x,y,c}], stitch:'tatami'|'radial'|'satin', color:番号, angle:度, center:{x,y}, width:mm} */
(function (root) {
  'use strict';
  const C = root.ClipperLib || (typeof require === 'function' ? require('./clipper.js') : null);
  const K = 1000; // Clipper は整数で計算するので、mm を 1/1000 mm にする

  // 縫い方の標準。試し縫いの結果で変えるときはここ
  const SEW = {
    gap: 0.2,        // 糸と糸の間。密度 5.0 = 1mm に 5 本
    stitch: 4.0,     // 畳縫いと放射縫いの 1 針
    satinMax: 7.0,   // サテンの 1 針の上限。これより広い所は途中にも針を落とす
    pull: 0.2,       // 縫い縮みの分だけ、両端を外へのばす
    under: 1.0,      // 上の部品の下へ、もぐらせる幅
    cutMin: 20,      // 上の部品に隠れる所がこれ (mm2) より広ければ、下は縫わない
    radial: 1.25,    // 放射縫いで、いちばん開く所の間隔 (gap の何倍か)
    link: 4.0,       // 同じ部品の中で、糸を切らずに渡ってよい長さ
    thin: 0.9,       // これより細い線は 3 重の走り縫い
    min: 0.35,       // これより短い針目は作らない
    speed: 600,      // 時間の目安に使う 1 分あたりの針数
  };

  // ---- 形 --------------------------------------------------------------
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const areaOf = p => { let s = 0; for (let i = 0, j = p.length - 1; i < p.length; j = i++) s += p[j][0] * p[i][1] - p[i][0] * p[j][1]; return s / 2; };
  const toC = p => p.map(q => ({ X: Math.round(q[0] * K), Y: Math.round(q[1] * K) }));
  const fromC = p => p.map(q => [q.X / K, q.Y / K]);

  function clip(type, subj, cut) {
    const c = new C.Clipper(), out = new C.Paths();
    c.AddPaths(subj.map(toC), C.PolyType.ptSubject, true);
    if (cut && cut.length) c.AddPaths(cut.map(toC), C.PolyType.ptClip, true);
    c.Execute(type, out, C.PolyFillType.pftNonZero, C.PolyFillType.pftNonZero);
    return out.map(fromC).filter(p => p.length > 2);
  }
  const union = paths => paths.length ? clip(C.ClipType.ctUnion, paths) : [];
  const minus = (a, b) => b.length ? clip(C.ClipType.ctDifference, a, b) : a;

  function offset(paths, d) {
    if (!paths.length || !d) return paths;
    const o = new C.ClipperOffset(2, 0.02 * K), out = new C.Paths();
    o.AddPaths(paths.map(toC), C.JoinType.jtRound, C.EndType.etClosedPolygon);
    o.Execute(out, d * K);
    return out.map(fromC).filter(p => p.length > 2);
  }

  // 点をなめらかにつなぐ。c が付いた点は角のまま
  function curve(nodes, closed) {
    const n = nodes.length;
    if (n < 2) return nodes.map(p => [p.x, p.y]);
    const tan = nodes.map((p, i) => {
      if (p.c || (!closed && (i === 0 || i === n - 1))) return null;
      const a = nodes[(i + n - 1) % n], b = nodes[(i + 1) % n], L = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      return [(b.x - a.x) / L, (b.y - a.y) / L];
    });
    const out = [];
    for (let i = 0; i < (closed ? n : n - 1); i++) {
      const a = nodes[i], b = nodes[(i + 1) % n], L = Math.hypot(b.x - a.x, b.y - a.y), h = L / 3;
      const t0 = tan[i], t1 = tan[(i + 1) % n];
      const p1 = t0 ? [a.x + t0[0] * h, a.y + t0[1] * h] : [a.x + (b.x - a.x) / 3, a.y + (b.y - a.y) / 3];
      const p2 = t1 ? [b.x - t1[0] * h, b.y - t1[1] * h] : [b.x - (b.x - a.x) / 3, b.y - (b.y - a.y) / 3];
      const m = Math.max(1, Math.min(60, Math.ceil(L / 0.35)));
      for (let k = 0; k < m; k++) {
        const t = k / m, s = 1 - t, c0 = s * s * s, c1 = 3 * s * s * t, c2 = 3 * s * t * t, c3 = t * t * t;
        out.push([c0 * a.x + c1 * p1[0] + c2 * p2[0] + c3 * b.x, c0 * a.y + c1 * p1[1] + c2 * p2[1] + c3 * b.y]);
      }
    }
    if (!closed) out.push([nodes[n - 1].x, nodes[n - 1].y]);
    return out;
  }

  // 部品の外形。線は太さの分だけふくらませる
  function outline(part) {
    if (part.kind === 'line') {
      const o = new C.ClipperOffset(2, 0.02 * K), out = new C.Paths();
      o.AddPath(toC(curve(part.nodes, false)), C.JoinType.jtRound, C.EndType.etOpenRound);
      o.Execute(out, Math.max(0.2, part.width / 2) * K);
      return out.map(fromC).filter(p => p.length > 2);
    }
    return union([curve(part.nodes, true)]).filter(p => Math.abs(areaOf(p)) > 0.3);
  }
  const areaSum = paths => Math.abs(paths.reduce((s, p) => s + areaOf(p), 0));

  function inside(paths, x, y) {
    let hit = false;
    for (const p of paths) for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
      const a = p[i], b = p[j];
      if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) hit = !hit;
    }
    return hit;
  }
  function segInside(paths, a, b) {
    const n = Math.max(2, Math.ceil(dist(a, b) / 0.5));
    for (let i = 1; i < n; i++) if (!inside(paths, a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)) return false;
    return true;
  }

  // ---- 行に切る ----------------------------------------------------------
  // どの縫い方も「行」と「行の中の区間」にして、となり合う区間をつないで 1 つの帯にする
  function parallelRows(paths, deg, gap) {
    const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t); // u = 糸の向き, v = 進む向き（y は下向き）
    const q = paths.map(p => p.map(([x, y]) => [x * c - y * s, x * s + y * c]));
    let lo = Infinity, hi = -Infinity;
    for (const p of q) for (const a of p) { if (a[1] < lo) lo = a[1]; if (a[1] > hi) hi = a[1]; }
    if (!(hi > lo)) return { rows: [], back: null };
    const n = Math.max(1, Math.round((hi - lo) / gap)), g = (hi - lo) / n, rows = [];
    for (let i = 0; i < n; i++) {
      const v = lo + (i + 0.5) * g, xs = [];
      for (const p of q) for (let k = 0, j = p.length - 1; k < p.length; j = k++) {
        const a = p[k], b = p[j];
        if ((a[1] > v) !== (b[1] > v)) xs.push((b[0] - a[0]) * (v - a[1]) / (b[1] - a[1]) + a[0]);
      }
      xs.sort((a, b) => a - b);
      const iv = [];
      for (let k = 0; k + 1 < xs.length; k += 2) if (xs[k + 1] - xs[k] > 0.05) iv.push([xs[k], xs[k + 1]]);
      rows.push({ v, i, iv });
    }
    return { rows, back: (u, v) => [u * c + v * s, -u * s + v * c] };
  }

  function rayIntervals(paths, c, th) {
    const dx = Math.cos(th), dy = Math.sin(th), ts = [];
    for (const p of paths) for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
      const ax = p[i][0] - c.x, ay = p[i][1] - c.y, bx = p[j][0] - c.x, by = p[j][1] - c.y;
      const sa = ax * dy - ay * dx, sb = bx * dy - by * dx; // 光線の左右どちらか
      if ((sa > 0) !== (sb > 0)) {
        const k = sa / (sa - sb), r = (ax + (bx - ax) * k) * dx + (ay + (by - ay) * k) * dy;
        if (r > 0) ts.push(r);
      }
    }
    ts.sort((a, b) => a - b);
    if (ts.length % 2) ts.unshift(0);
    const iv = [];
    for (let i = 0; i + 1 < ts.length; i += 2) if (ts[i + 1] - ts[i] > 0.05) iv.push([ts[i], ts[i + 1]]);
    return iv;
  }

  function ringIntervals(paths, c, r) {
    const hits = [];
    for (const p of paths) for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
      const ax = p[j][0] - c.x, ay = p[j][1] - c.y, dx = p[i][0] - p[j][0], dy = p[i][1] - p[j][1];
      const A = dx * dx + dy * dy, B = 2 * (ax * dx + ay * dy), D = B * B - 4 * A * (ax * ax + ay * ay - r * r);
      if (!A || D <= 0) continue;
      const q = Math.sqrt(D);
      for (const k of [(-B - q) / (2 * A), (-B + q) / (2 * A)]) if (k >= 0 && k < 1) hits.push(Math.atan2(ay + dy * k, ax + dx * k));
    }
    const on = t => inside(paths, c.x + r * Math.cos(t), c.y + r * Math.sin(t));
    if (!hits.length) return on(0.1) ? [[0, 2 * Math.PI]] : [];
    hits.sort((a, b) => a - b);
    const iv = [];
    for (let i = 0; i < hits.length; i++) {
      const a = hits[i], b = i + 1 < hits.length ? hits[i + 1] : hits[0] + 2 * Math.PI;
      if ((b - a) * r > 0.3 && on((a + b) / 2)) iv.push([a, b]);
    }
    return iv;
  }

  function sections(rows, cyclic) {
    const done = []; let open = [];
    for (const row of rows) {
      const next = [], used = new Map(), meets = row.iv.map(v => open.filter(s => { const l = s[s.length - 1]; return Math.min(l.b, v[1]) - Math.max(l.a, v[0]) > 0.02; }));
      for (const m of meets) for (const s of m) used.set(s, (used.get(s) || 0) + 1);
      row.iv.forEach((v, k) => {
        const cell = { row, a: v[0], b: v[1] };
        if (meets[k].length === 1 && used.get(meets[k][0]) === 1) { meets[k][0].push(cell); next.push(meets[k][0]); }
        else { const s = [cell]; done.push(s); next.push(s); }
      });
      open = next;
    }
    if (cyclic && rows.length > 2) { // 一周して、はじめの帯とおわりの帯をつなぐ
      for (const tail of open) {
        const l = tail[tail.length - 1];
        const heads = done.filter(s => s !== tail && s[0].row === rows[0] && Math.min(l.b, s[0].b) - Math.max(l.a, s[0].a) > 0.02);
        if (heads.length === 1) { tail.push(...heads[0]); done.splice(done.indexOf(heads[0]), 1); }
      }
    }
    return done;
  }

  // ---- 縫い目 ------------------------------------------------------------
  const frac = v => v - Math.floor(v);

  function pushSplit(out, q, max) { // 長すぎる 1 針を等分する
    const p = out[out.length - 1];
    if (p) { const n = Math.ceil(dist(p, q) / max - 1e-6); for (let i = 1; i < n; i++) out.push([p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n]); }
    out.push(q);
  }

  // 1 行の中の針の位置。となりの行とそろわないように phase でずらす
  function needles(a, b, L, phase) {
    const out = [], lo = Math.min(a, b), hi = Math.max(a, b), edge = L * 0.22;
    for (let k = Math.ceil(lo / L - phase); (k + phase) * L < hi; k++) { const u = (k + phase) * L; if (u - lo > edge && hi - u > edge) out.push(u); }
    return a <= b ? out : out.reverse();
  }

  function sewParallel(paths, deg, gap, o) {
    const { rows, back } = parallelRows(paths, deg, gap);
    const out = [];
    for (const sec of sections(rows)) {
      const pts = []; let fwd = true;
      for (const { row, a, b } of sec) {
        let p = a - o.pull, q = b + o.pull;
        if (q - p < SEW.min) { if (sec.length > 3) continue; }
        if (!fwd) [p, q] = [q, p];
        pushSplit(pts, back(p, row.v), o.max);
        if (o.satin) {
          const len = Math.abs(q - p), n = len > SEW.satinMax ? Math.ceil(len * 1.25 / SEW.satinMax) : 1; // 1.25: 下でずらす分
          const j = n > 1 ? (frac(row.i * 0.382) - 0.5) * 0.5 : 0;
          for (let k = 1; k < n; k++) pts.push(back(p + (q - p) * (k + j) / n, row.v));
        } else for (const u of needles(p, q, o.stitch, o.phase(row.i))) pts.push(back(u, row.v));
        pts.push(back(q, row.v));
        fwd = !fwd;
      }
      if (pts.length > 1) out.push(pts);
    }
    return out;
  }

  function sewRings(paths, c, gap) { // 放射縫いの下縫い。毛と直角に、輪を描くように縫う
    let R = 0; for (const p of paths) for (const a of p) R = Math.max(R, Math.hypot(a[0] - c.x, a[1] - c.y));
    const rows = [];
    for (let r = R - gap / 2, i = 0; r > 0.8; r -= gap, i++) rows.push({ v: r, i, iv: ringIntervals(paths, c, r) });
    const out = [];
    for (const sec of sections(rows)) {
      const pts = []; let fwd = true;
      for (const { row, a, b } of sec) {
        const r = row.v, n = Math.max(1, Math.ceil((b - a) * r / Math.min(2.5, Math.max(0.8, r)))), one = [];
        for (let k = 0; k <= n; k++) { const t = a + (b - a) * k / n; one.push([c.x + r * Math.cos(t), c.y + r * Math.sin(t)]); }
        if (!fwd) one.reverse();
        for (const q of one) pushSplit(pts, q, 3);
        fwd = !fwd;
      }
      if (pts.length > 1) out.push(pts);
    }
    return out;
  }

  function sewRadial(paths, c, gap, o) {
    let R = 0; for (const p of paths) for (const a of p) R = Math.max(R, Math.hypot(a[0] - c.x, a[1] - c.y));
    // 糸は行きと帰りの 2 本で 1 組。中心に近づくほど組の数を半分ずつ減らし、間隔をほぼ一定に保つ
    const wide = 2 * gap * SEW.radial, base = 6; // 組と組の間の、いちばん広い所
    let m = 0; while (2 * Math.PI * R / (base << m) > wide && m < 12) m++;
    const N = base << m, startAt = l => wide / (2 * Math.PI / (base << l)); // l 段目の組が始まる半径
    const level = j => { let l = m; while (l > 0 && j % 2 === 0) { j /= 2; l--; } return l; };
    const rows = [];
    for (let j = 0; j < N; j++) { const th = 2 * Math.PI * j / N; rows.push({ v: th, i: j, iv: rayIntervals(paths, c, th), r0: level(j) ? startAt(level(j) - 1) : 0.3 }); }
    const half = (r, r0) => { // 組の片側の開き (mm)。段が増えた所では、なめらかにせばめる
      let l = 0; while (l < m && startAt(l) < r) l++;
      const sp = 2 * Math.PI * r / (base << l) / 4, from = l ? startAt(l - 1) : 0, k = l ? Math.min(1, (r - from) / (0.2 * from + 0.01)) : 1;
      return Math.min(sp * (k + (1 - k) * 2), Math.max(0, (r - r0) * 0.35));
    };
    const at = (th, r, side, r0) => { const t = th + side * half(r, r0) / Math.max(r, 0.2); return [c.x + r * Math.cos(t), c.y + r * Math.sin(t)]; };
    const out = [];
    for (const sec of sections(rows, true)) {
      const pts = [];
      for (const { row, a, b } of sec) {
        const tip = Math.max(a, row.r0), end = b + o.pull, r0 = row.r0 > a ? row.r0 : -1e9;
        if (end - tip < 0.8) continue;
        pushSplit(pts, at(row.v, end, -1, r0), o.max);
        for (const r of needles(end, tip, o.stitch, frac(row.i * 0.618))) pts.push(at(row.v, r, -1, r0));
        pts.push(at(row.v, tip, 0, r0));
        for (const r of needles(tip, end, o.stitch, frac(row.i * 0.618 + 0.5))) pts.push(at(row.v, r, 1, r0));
        pts.push(at(row.v, end, 1, r0));
      }
      if (pts.length > 2) out.push(pts);
    }
    return out;
  }

  function resample(p, step) {
    let L = 0; for (let i = 1; i < p.length; i++) L += dist(p[i - 1], p[i]);
    const n = Math.max(1, Math.round(L / step)), out = [p[0]]; let acc = 0, k = 1;
    for (let i = 1; i < p.length && k < n; i++) {
      const d = dist(p[i - 1], p[i]);
      while (k < n && acc + d >= L * k / n && d > 0) { const t = (L * k / n - acc) / d; out.push([p[i - 1][0] + (p[i][0] - p[i - 1][0]) * t, p[i - 1][1] + (p[i][1] - p[i - 1][1]) * t]); k++; }
      acc += d;
    }
    out.push(p[p.length - 1]);
    return out;
  }

  function sewLine(part) {
    const mid = curve(part.nodes, false), run = resample(mid, 2.0), w = part.width;
    if (w < SEW.thin) return [[...run, ...run.slice(0, -1).reverse(), ...run.slice(1)]];
    const fine = resample(mid, SEW.gap), pts = [...run].reverse(), h = w / 2 + SEW.pull / 2; // まず真ん中を 1 回走り、はじめの端から折り返す
    fine.forEach((q, i) => {
      const a = fine[Math.max(0, i - 2)], b = fine[Math.min(fine.length - 1, i + 2)], L = dist(a, b) || 1, s = i % 2 ? 1 : -1;
      const hh = Math.min(h, Math.max(0.25, Math.sqrt(Math.max(0, h * h - Math.pow(Math.max(0, h * 0.6 - Math.min(i, fine.length - 1 - i) * SEW.gap), 2))))); // 端を丸める
      pts.push([q[0] - s * hh * (b[1] - a[1]) / L, q[1] + s * hh * (b[0] - a[0]) / L]);
    });
    return [pts];
  }

  function bboxAxis(paths) { // 形の長い向き（度）と、細長さ
    let n = 0, mx = 0, my = 0; const all = [];
    for (const p of paths) for (const q of resample([...p, p[0]], 0.5)) { all.push(q); mx += q[0]; my += q[1]; n++; }
    mx /= n; my /= n; let a = 0, b = 0, d = 0;
    for (const q of all) { const x = q[0] - mx, y = q[1] - my; a += x * x; b += x * y; d += y * y; }
    const t = 0.5 * Math.atan2(2 * b, a - d), r = Math.sqrt((a - d) * (a - d) + 4 * b * b) / (a + d || 1);
    return { deg: -t * 180 / Math.PI, long: r, x: mx, y: my };
  }
  // サテンは短いほうへ糸を渡すときれい。丸に近ければ横
  function satinAngle(part) { const s = bboxAxis(outline(part)); return s.long < 0.12 ? 0 : ((Math.round((s.deg + 90) / 5) * 5) % 180 + 180) % 180; }

  function thinOut(p) {
    const out = [p[0]];
    for (let i = 1; i < p.length - 1; i++) if (dist(out[out.length - 1], p[i]) >= SEW.min) out.push(p[i]);
    const e = p[p.length - 1]; while (out.length > 1 && dist(out[out.length - 1], e) < SEW.min) out.pop();
    out.push(e); return out;
  }

  // 帯を近い順につなぐ。つなげない所で糸を切る
  function connect(groups, region) {
    const pieces = []; let cur = null;
    for (const { list, far } of groups) {
      const rest = list.slice();
      while (rest.length) {
        let best = 0, flip = false, bd = Infinity;
        if (cur) { const e = cur[cur.length - 1]; rest.forEach((s, i) => { const d0 = dist(e, s[0]), d1 = dist(e, s[s.length - 1]); if (d0 < bd) { bd = d0; best = i; flip = false; } if (d1 < bd) { bd = d1; best = i; flip = true; } }); }
        let s = rest.splice(best, 1)[0]; if (flip) s = s.slice().reverse();
        if (cur && (bd < 0.6 || ((far || bd <= SEW.link) && segInside(region, cur[cur.length - 1], s[0])))) { pushSplit(cur, s[0], 2.5); cur.push(...s.slice(1)); }
        else { cur = s.slice(); pieces.push(cur); }
      }
    }
    return pieces.map(thinOut).filter(p => p.length > 1);
  }

  const PHASE = [0, 0.5, 0.25, 0.75];
  function sewPart(part, region) {
    if (part.kind === 'line') return connect([{ list: sewLine(part) }], region);
    const inner = offset(region, -0.6), groups = [], o = { pull: SEW.pull, max: SEW.stitch, stitch: SEW.stitch };
    const edge = inner.filter(p => Math.abs(areaOf(p)) > 3).map(p => resample([...p, p[0]], 2.2));
    if (part.stitch === 'radial') {
      groups.push({ list: edge, far: true }, { list: sewRings(inner, part.center, 1.2), far: true });
      groups.push({ list: sewRadial(region, part.center, SEW.gap, o) });
    } else if (part.stitch === 'satin') {
      const w = part.angle;
      groups.push({ list: sewParallel(inner, w + 90, 1.5, { pull: 0, max: 2.5, stitch: 2.5, phase: () => 0 }), far: true });
      groups.push({ list: sewParallel(region, w, SEW.gap, { pull: SEW.pull, max: SEW.satinMax, satin: true }) });
    } else {
      groups.push({ list: edge, far: true }, { list: sewParallel(inner, part.angle + 90, 2.0, { pull: 0, max: 3, stitch: 3, phase: i => i % 2 / 2 }), far: true });
      groups.push({ list: sewParallel(region, part.angle, SEW.gap, { ...o, phase: i => PHASE[i % 4] }) });
    }
    return connect(groups.filter(g => g.list.length), region);
  }

  const cache = new Map();
  /* 全部の部品を下から順に縫う。返すもの: [{id, color, pieces:[[x,y]...]}] 。pieces の切れ目で糸を切る */
  function sew(parts) {
    const shapes = parts.map(outline), out = [], keep = new Map();
    parts.forEach((part, i) => {
      let hide = [];
      for (let k = i + 1; k < parts.length; k++) if (parts[k].kind === 'area') hide.push(...shapes[k]);
      if (part.kind === 'line') hide = [];
      let key, region = shapes[i];
      if (hide.length) {
        const box = b => b.reduce((r, p) => { for (const q of p) { r[0] = Math.min(r[0], q[0]); r[1] = Math.min(r[1], q[1]); r[2] = Math.max(r[2], q[0]); r[3] = Math.max(r[3], q[1]); } return r; }, [1e9, 1e9, -1e9, -1e9]);
        const a = box(region); hide = hide.filter(p => { const b = box([p]); return b[0] < a[2] && b[2] > a[0] && b[1] < a[3] && b[3] > a[1]; });
      }
      key = JSON.stringify([part.kind, part.nodes, part.stitch, part.angle, part.center, part.width, hide.map(p => [p.length, areaOf(p).toFixed(3), p[0], p[p.length >> 1]])]);
      let pieces = cache.get(key) || keep.get(key);
      if (!pieces) {
        if (hide.length) {
          const u = offset(union(hide), -SEW.under);
          // 穴のある形もあるので、まとまりごとの広さで見る
          const big = u.filter(p => areaOf(p) > 0 && areaOf(p) >= SEW.cutMin), holes = u.filter(p => areaOf(p) < 0);
          if (big.length) region = minus(region, big.concat(holes)).filter(p => Math.abs(areaOf(p)) > 0.5);
        }
        pieces = region.length ? sewPart(part, region) : [];
      }
      keep.set(key, pieces);
      out.push({ id: part.id, color: part.color, pieces });
    });
    cache.clear(); keep.forEach((v, k) => cache.set(k, v));
    return out;
  }

  const tie = (a, b) => { const L = dist(a, b); if (L < 0.01) return []; const d = Math.min(0.6, L); return [[a[0] + (b[0] - a[0]) / L * d, a[1] + (b[1] - a[1]) / L * d], a]; };
  /* 糸の順に並べる: [{color, runs:[[x,y]...]}]。同じ色が続けば 1 つにまとめ、近ければ糸も切らない。両端に止め縫いを付ける */
  function toBlocks(sewn) {
    const blocks = [];
    for (const s of sewn) {
      if (!s.pieces.length) continue;
      let b = blocks[blocks.length - 1];
      if (!b || b.color !== s.color) blocks.push(b = { color: s.color, runs: [], ids: [] });
      for (const p of s.pieces) { b.runs.push([p[0], ...tie(p[0], p[1]), ...p.slice(1), ...tie(p[p.length - 1], p[p.length - 2])]); b.ids.push(s.id); }
    }
    return blocks;
  }

  function stats(blocks) {
    let n = 0, trims = 0, longest = 0, x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, len = 0;
    for (const b of blocks) for (const r of b.runs) {
      trims++; n += r.length;
      r.forEach((p, i) => { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); if (i) { const d = dist(p, r[i - 1]); longest = Math.max(longest, d); len += d; } });
    }
    if (!n) return { n: 0, trims: 0, longest: 0, w: 0, h: 0, changes: 0, colors: 0, minutes: 0, box: null };
    const changes = blocks.length - 1;
    return { n, trims: trims - 1, longest, w: x1 - x0, h: y1 - y0, changes, colors: new Set(blocks.map(b => b.color)).size,
      minutes: n / SEW.speed + (trims - 1) * 0.1 + changes * 0.1, thread: len / 1000, box: [x0, y0, x1, y1] };
  }

  // ---- 指で描いた線を、少ない点に直す -------------------------------------------
  function fit(raw, closed, tol) {
    let p = raw.filter((q, i) => !i || dist(q, raw[i - 1]) > 0.02);
    if (p.length < 2) return null;
    if (closed) {
      // 端が重なった所や、こぶを落として、いちばん大きい輪だけ残す
      const loops = union([p]).filter(q => areaOf(q) > 0).sort((a, b) => areaOf(b) - areaOf(a));
      if (!loops.length || areaOf(loops[0]) < 1) return null;
      p = loops[0];
    }
    p = resample(closed ? [...p, p[0]] : p, 0.3); if (closed) p.pop();
    const n = p.length; if (n < 3) return closed ? null : p.map(q => ({ x: q[0], y: q[1] }));
    const at = i => closed ? p[(i + n * 4) % n] : p[Math.max(0, Math.min(n - 1, i))];
    // 角: 前後 1.5mm の向きが 65 度より曲がる所
    const W = Math.min(5, Math.floor(n / 6)) || 1, turn = p.map((q, i) => {
      if (!closed && (i < W || i > n - 1 - W)) return 0;
      const a = at(i - W), b = at(i + W), t = Math.atan2(b[1] - q[1], b[0] - q[0]) - Math.atan2(q[1] - a[1], q[0] - a[0]);
      return Math.abs(Math.atan2(Math.sin(t), Math.cos(t)));
    });
    const corner = new Set();
    turn.forEach((t, i) => { if (t < 1.13) return; for (let d = 1; d <= W * 2; d++) { const a = closed ? (i - d + n) % n : i - d, b = closed ? (i + d) % n : i + d; if (turn[a] > t || turn[b] >= t && turn[b] !== undefined && b !== i && turn[b] > t) return; if (corner.has(a) || corner.has(b)) return; } corner.add(i); });
    // 手ぶれをならす。角は動かさない
    let q = p.map(a => a.slice());
    for (let k = 0; k < 4; k++) q = q.map((a, i) => { if (corner.has(i) || (!closed && (i === 0 || i === n - 1))) return a; const l = closed ? q[(i + n - 1) % n] : q[i - 1], r = closed ? q[(i + 1) % n] : q[i + 1]; return [(l[0] + 2 * a[0] + r[0]) / 4, (l[1] + 2 * a[1] + r[1]) / 4]; });
    const pick = new Set(corner);
    if (closed) { if (pick.size < 4) for (let k = 0; k < 4; k++) pick.add(Math.round(n * k / 4) % n); } else { pick.add(0); pick.add(n - 1); }
    const nodesOf = () => [...pick].sort((a, b) => a - b).map(i => ({ x: q[i][0], y: q[i][1], ...(corner.has(i) ? { c: 1 } : {}) }));
    for (let guard = 0; guard < 60; guard++) { // いちばんずれている所に点を足していく
      const ids = [...pick].sort((a, b) => a - b), nodes = nodesOf(); let worst = 0, where = -1;
      const line = curve(nodes, closed), g = new Float64Array(line.flat());
      for (let i = 0; i < n; i++) {
        if (pick.has(i)) continue; let d = Infinity;
        for (let k = 0; k < g.length; k += 2) { const e = (g[k] - q[i][0]) ** 2 + (g[k + 1] - q[i][1]) ** 2; if (e < d) d = e; }
        if (d > worst) { worst = d; where = i; }
      }
      if (Math.sqrt(worst) < tol + 0.12 || ids.length > 48) break;
      pick.add(where);
    }
    return nodesOf();
  }

  const api = { SEW, curve, outline, areaSum, areaOf, inside, sew, toBlocks, stats, fit, bboxAxis, satinAngle, union, dist };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Sew = api;
})(typeof self !== 'undefined' ? self : globalThis);
