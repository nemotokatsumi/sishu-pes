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
