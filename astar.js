// 渡り道さがし(A*)。fastpath.py と同じ計算を JavaScript で。
const DX = [1, -1, 0, 0, 1, 1, -1, -1], DY = [0, 0, 1, -1, 1, -1, 1, -1];
let G = new Float64Array(0), came = new Int32Array(0), hf = new Float64Array(1 << 16), hc = new Float64Array(1 << 16), hp = new Int32Array(1 << 16);
export function astar(m, cost, fx, fy, flow, w, h, sx, sy, tx, ty, lim3) {
  const n = w * h;
  if (G.length < n) { G = new Float64Array(n); came = new Int32Array(n); }
  G.fill(1e18, 0, n); came.fill(-1, 0, n);
  const s = sy * w + sx, t = ty * w + tx;
  const H = (x, y) => Math.sqrt((x - tx) * (x - tx) + (y - ty) * (y - ty));
  G[s] = 0; hf[0] = H(sx, sy); hc[0] = 0; hp[0] = s;
  let size = 1;
  while (size) {
    const c = hc[0], p = hp[0];
    size--;
    const lf = hf[size], lc = hc[size], lp = hp[size];
    let i = 0;
    for (;;) {
      let j = 2 * i + 1;
      if (j >= size) break;
      if (j + 1 < size && hf[j + 1] < hf[j]) j++;
      if (hf[j] >= lf) break;
      hf[i] = hf[j]; hc[i] = hc[j]; hp[i] = hp[j]; i = j;
    }
    hf[i] = lf; hc[i] = lc; hp[i] = lp;
    if (p === t) {
      let k = 1, q = p;
      while (came[q] >= 0) { q = came[q]; k++; }
      const out = new Int32Array(k * 2);
      q = p;
      for (let r = k - 1; r >= 0; r--) { out[2 * r] = q % w; out[2 * r + 1] = (q / w) | 0; q = came[q]; }
      return out;
    }
    if (c > G[p]) continue;
    const px = p % w, py = (p / w) | 0;
    for (let d = 0; d < 8; d++) {
      const nx = px + DX[d], ny = py + DY[d];
      if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
      const q = ny * w + nx;
      if (!m[q]) continue;
      const step = d < 4 ? 1 : 1.414;
      let k = cost[q];
      if (flow && k > 1) {
        const a = Math.abs(DX[d] * fx[q] + DY[d] * fy[q]) / step;
        k = 1 + (k - 1) * Math.sqrt(Math.max(0, 1 - a * a));
      }
      const nc = c + step * k, e = nc + H(nx, ny);
      if (nc < G[q] && e <= lim3) {
        G[q] = nc; came[q] = p;
        if (size === hf.length) {
          const a = new Float64Array(size * 2), b = new Float64Array(size * 2), o = new Int32Array(size * 2);
          a.set(hf); b.set(hc); o.set(hp); hf = a; hc = b; hp = o;
        }
        let i = size++;
        while (i) { const j = (i - 1) >> 1; if (hf[j] <= e) break; hf[i] = hf[j]; hc[i] = hc[j]; hp[i] = hp[j]; i = j; }
        hf[i] = e; hc[i] = nc; hp[i] = q;
      }
    }
  }
  return new Int32Array(0);
}

// 渡り道えらび。geometry.py の Travel.path / visible と fur.py の sew の中の選び方と、同じ計算を 1 回の呼び出しで。
export const field = (m, fx, fy, flow, w, h, G) => ({ m, fx, fy, flow, w, h, G });
function snap(T, x, y) {
  const gx = Math.trunc(x / T.G), gy = Math.trunc(y / T.G);
  let best = null, bd = 1e9;
  for (let j = Math.max(gy - 3, 0); j < Math.min(gy + 4, T.h); j++) for (let i = Math.max(gx - 3, 0); i < Math.min(gx + 4, T.w); i++) {
    const d = (i - gx) * (i - gx) + (j - gy) * (j - gy);
    if (T.m[j * T.w + i] && d < bd) { best = [i, j]; bd = d; }
  }
  return best;
}
function total(a, o, n) { // numpy の sum と同じ足し順(答えの最後の桁までそろえる)
  if (n < 8) { let s = 0; for (let i = 0; i < n; i++) s += a[o + i]; return s; }
  if (n <= 128) {
    const r = [a[o], a[o + 1], a[o + 2], a[o + 3], a[o + 4], a[o + 5], a[o + 6], a[o + 7]];
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] += a[o + i + k];
    let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) s += a[o + i];
    return s;
  }
  let h = n >> 1; h -= h % 8;
  return total(a, o, h) + total(a, o + h, n - h);
}
const even = v => { const r = Math.round(v); return r - v === 0.5 && r % 2 ? r - 1 : r; };
function seen(T, cost, way, along, slack) {
  const k = way.length / 2, d = new Float64Array(k);
  for (let i = 1; i < k; i++) { const x = way[2 * i] - way[2 * i - 2], y = way[2 * i + 1] - way[2 * i - 1]; d[i] = d[i - 1] + Math.sqrt(x * x + y * y); }
  const D = d[k - 1];
  let n = 1, px = [way[0]], py = [way[1]];
  if (!(D < 1e-6)) {
    const c = Math.max(1, even(D / T.G)), step = D / c;
    n = c + 1; px = new Float64Array(n); py = new Float64Array(n);
    let j = 0;
    for (let i = 0; i < n; i++) {
      const t = i === c ? D : i * step;
      while (j < k - 1 && d[j + 1] <= t) j++;
      if (j === k - 1 || d[j] === t) { px[i] = way[2 * j]; py[i] = way[2 * j + 1]; continue; }
      const w = d[j + 1] - d[j];
      px[i] = (way[2 * j + 2] - way[2 * j]) / w * (t - d[j]) + way[2 * j];
      py[i] = (way[2 * j + 3] - way[2 * j + 1]) / w * (t - d[j]) + way[2 * j + 1];
    }
  }
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const q = Math.min(Math.max(Math.trunc(py[i] / T.G), 0), T.h - 1) * T.w + Math.min(Math.max(Math.trunc(px[i] / T.G), 0), T.w - 1);
    if (!(cost[q] > 1)) continue;
    if (!T.flow || n < 2) { v[i] = 1; continue; }
    const a = Math.max(i - 1, 0), b = Math.min(i + 1, n - 1), e = b - a;
    let gx = (px[b] - px[a]) / e, gy = (py[b] - py[a]) / e;
    const l = Math.sqrt(gx * gx + gy * gy) + 1e-9;
    gx /= l; gy /= l;
    const f = Math.abs(gx * T.fx[q] + gy * T.fy[q]), cross = Math.sqrt(Math.min(Math.max(1 - f * f, 0), 1));
    v[i] = Math.max(Math.min(Math.max((cross - slack) / (1 - slack), 0), 1), along);
  }
  return total(v, 0, n) * T.G;
}
export function pick(T, cost, cx, cy, to, far, most, mostSeen, along, slack) {
  const s = snap(T, cx, cy);
  let best = Infinity, out = null;
  if (s) for (let i = 0; i < far.length; i++) {
    const bx = to[2 * i], by = to[2 * i + 1], t = snap(T, bx, by);
    if (!t) continue;
    const c = astar(T.m, cost, T.fx, T.fy, T.flow, T.w, T.h, s[0], s[1], t[0], t[1], most / T.G * 3), k = c.length / 2;
    if (!k) continue;
    const n = Math.max(k, 2), way = new Float64Array(2 * n);
    for (let j = 1; j < k - 1; j++) { way[2 * j] = (c[2 * j] + 0.5) * T.G; way[2 * j + 1] = (c[2 * j + 1] + 0.5) * T.G; }
    way[0] = cx; way[1] = cy; way[2 * n - 2] = bx; way[2 * n - 1] = by;
    const v = seen(T, cost, way, along, slack);
    if (v > mostSeen) continue;
    const score = v + 0.15 * far[i];
    if (score < best) { best = score; out = [i, way]; }
  }
  if (!out) return new Float64Array(0);
  const r = new Float64Array(out[1].length + 1);
  r[0] = out[0]; r.set(out[1], 1);
  return r;
}

// 毛の流れに沿った線を引く。fur.py の _streamlines と同じ計算(小数の丸め方も numpy に合わせる)。
// near, hard は Python 側の配列。draw が OpenCV で塗るたびに中身が変わるので、写さずに直に読む。
export function lines(ux, uy, on, spots, near, hard, pen, draw, w, h, ox, oy, sep, step, most) {
  const f = Math.fround, bend = f(0.6), far = f(sep), got = {};
  const view = (k, p, t) => { if (!got[k] || !got[k].data.length) { got[k]?.release(); got[k] = p.getBuffer(t); } return got[k].data; }; // 途中でメモリが広がると、つなぎ直しが要る
  const size = [], xs = [], ys = [], seeds = [];
  let N = view('n', near, 'u8'), K = view('h', hard, 'u8'), p = 0, head = 0;
  const trace = (x, y, sgn, half) => { // half: 小数を 32 ビットで数える線
    const X = [], Y = [];
    let dx = 0, dy = 0;
    for (let s = 0; s < most; s++) {
      const i = Math.trunc(half && s ? f(y + 0.5) : y + 0.5) - oy, j = Math.trunc(half && s ? f(x + 0.5) : x + 0.5) - ox, k = i * w + j;
      if (i < 0 || j < 0 || i >= h || j >= w || !on[k] || K[k]) break;
      X.push(x); Y.push(y);
      let vx = ux[k], vy = uy[k];
      if (!s) { vx *= sgn; vy *= sgn; }
      else {
        let d = f(f(vx * dx) + f(vy * dy));
        if (d < 0) { vx = -vx; vy = -vy; d = -d; }
        if (d < bend) break;
      }
      dx = vx; dy = vy;
      x += f(vx * step); y += f(vy * step);
      if (half) { x = f(x); y = f(y); }
    }
    return [X, Y];
  };
  for (;;) {
    let x, y, half = false;
    if (head < seeds.length) { x = seeds[head]; y = seeds[head + 1]; head += 2; }
    else {
      while (p < spots.length && N[spots[p]]) p++;
      if (p >= spots.length) break;
      x = spots[p] % w + ox; y = Math.floor(spots[p] / w) + oy; half = true;
    }
    const i = Math.trunc(y + 0.5) - oy, j = Math.trunc(x + 0.5) - ox, k = i * w + j;
    if (i < 0 || j < 0 || i >= h || j >= w || !on[k] || N[k]) continue;
    const [ax, ay] = trace(x, y, 1, half), [bx, by] = trace(x, y, -1, half);
    const X = bx.slice(1).reverse().concat(ax), Y = by.slice(1).reverse().concat(ay), n = X.length;
    if (n > 1) {
      const Q = view('p', pen, 'i32');
      for (let q = 0; q < n; q++) { Q[2 * q] = even((X[q] - ox) * 8); Q[2 * q + 1] = even((Y[q] - oy) * 8); }
    }
    if (n < 4) {
      N[k] = 1;
      if (n > 1) draw(n, true);
    } else {
      draw(n, false);
      size.push(n);
      for (let q = 0; q < n; q++) { xs.push(X[q]); ys.push(Y[q]); }
      for (let q = 0; q < n; q += 4) {
        const c = (Math.trunc(Y[q] + 0.5) - oy) * w + Math.trunc(X[q] + 0.5) - ox, nx = f(-uy[c] * far), ny = f(ux[c] * far);
        seeds.push(X[q] + nx, Y[q] + ny, X[q] - nx, Y[q] - ny);
      }
    }
    N = view('n', near, 'u8'); K = view('h', hard, 'u8');
  }
  for (const b of Object.values(got)) b.release();
  const pts = new Float64Array(xs.length * 2);
  for (let q = 0; q < xs.length; q++) { pts[2 * q] = xs[q]; pts[2 * q + 1] = ys[q]; }
  return [Int32Array.from(size), pts];
}
