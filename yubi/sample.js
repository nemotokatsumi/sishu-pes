/* 見本の犬。はじめて開いた人が、縫い方と再生をすぐ試せるようにする */
(function (root) {
  'use strict';
  const N = (...a) => a.map(p => ({ x: p[0], y: p[1], ...(p[2] ? { c: 1 } : {}) }));
  const flip = ns => ns.map(p => ({ ...p, x: 100 - p.x })).reverse();
  const nose = { x: 50, y: 56 };
  const P = (nodes, stitch, color, more) => ({ kind: 'area', nodes, stitch, color, angle: 0, center: { ...nose }, width: 1.2, ...more });
  const oval = (cx, cy, rx, ry) => Array.from({ length: 8 }, (_, i) => ({ x: +(cx + rx * Math.cos(i * Math.PI / 4)).toFixed(2), y: +(cy + ry * Math.sin(i * Math.PI / 4)).toFixed(2) }));
  const earL = N([30, 42], [18, 33], [15.5, 17, 1], [27, 21], [39, 31]), inL = N([27, 34], [20.5, 30], [19, 21.5, 1], [26.5, 25.5], [32, 31]);
  const pawL = N([32, 83], [32.5, 78], [38, 75.5], [43.5, 78], [44.5, 83], [38, 85.5]);
  const top = N([50, 27.5], [37, 28.5], [25.5, 37], [18.5, 50, 1], [24, 54], [33, 56], [50, 60], [67, 56], [76, 54], [81.5, 50, 1], [74.5, 37], [63, 28.5]);
  const low = N([50, 49.5], [42, 50.5], [34, 54.5], [24, 52.5], [17.5, 57, 1], [21, 63], [20.5, 69, 1], [29, 73], [40, 77.5], [50, 79], [60, 77.5], [71, 73], [79.5, 69, 1], [79, 63], [82.5, 57, 1], [76, 52.5], [66, 54.5], [58, 50.5]);
  const brow = N([33, 43.2], [36, 40.6], [40, 40.4], [42.2, 42.4], [38, 43.2]);
  const parts = [
    P(pawL, 'tatami', 47, { angle: 90 }), P(flip(pawL), 'tatami', 47, { angle: 90 }),
    P(earL, 'radial', 26, { center: { x: 34, y: 42 } }), P(flip(earL), 'radial', 26, { center: { x: 66, y: 42 } }),
    P(inL, 'radial', 47, { center: { x: 33, y: 38 } }), P(flip(inL), 'radial', 47, { center: { x: 67, y: 38 } }),
    P(top, 'radial', 26), P(low, 'radial', 47),
    P(oval(29.5, 60.5, 3.6, 2.5), 'satin', 43), P(oval(70.5, 60.5, 3.6, 2.5), 'satin', 43),
    P(brow, 'satin', 47, { angle: 90 }), P(flip(brow), 'satin', 47, { angle: 90 }),
    P(oval(38.5, 50.5, 4.3, 4.8), 'satin', 20), P(oval(61.5, 50.5, 4.3, 4.8), 'satin', 20),
    P(oval(37.3, 48.8, 1.5, 1.7), 'satin', 29), P(oval(60.3, 48.8, 1.5, 1.7), 'satin', 29),
    P(N([46.6, 64.5], [53.4, 64.5], [52.8, 69], [50, 71], [47.2, 69]), 'satin', 43),
    { ...P(N([42.5, 62.5], [46, 65], [50, 62.8], [54, 65], [57.5, 62.5]), 'satin', 24), kind: 'line', width: 1 },
    P(N([50, 53], [54.8, 54], [54.6, 57.6], [50, 60.4], [45.4, 57.6], [45.2, 54]), 'satin', 24),
  ].map((p, i) => ({ id: i + 1, ...p }));
  const api = { parts, hoop: [100, 100] };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Sample = api;
})(typeof self !== 'undefined' ? self : globalThis);
