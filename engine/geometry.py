"""形の分解: 中心線の抽出、縫い目の行、最短の渡り道。単位は作業px (1px=0.1mm)。"""
from __future__ import annotations

import heapq

import cv2
import numpy as np


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen の細線化。"""
    a = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(a, s, (0, 1)) for s in
                 ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            b = sum(q.astype(np.int16) for q in p)
            t = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.int16) for i in range(8))
            n, e, s, w = p[0], p[2], p[4], p[6]
            c = (n * e * s == 0) & (e * s * w == 0) if step == 0 else (n * e * w == 0) & (n * s * w == 0)
            kill = (a == 1) & (b >= 2) & (b <= 6) & (t == 1) & c
            if kill.any():
                a[kill] = 0
                changed = True
        if not changed:
            return a[1:-1, 1:-1].astype(bool)


def skeleton_paths(mask: np.ndarray, dist: np.ndarray) -> list[tuple[np.ndarray, bool, tuple[bool, bool]]]:
    """中心線を枝ごとの点列 (x,y) に分ける。短い毛羽は落とす。戻り値は (点列, 輪かどうか, 両端が行き止まりか)。"""
    sk = thin(mask)
    for _ in range(4):
        paths = _trace(sk)
        if len(paths) <= 1:
            break
        drop = []
        for pts, closed, e0, e1 in paths:
            if closed or (e0 > 1 and e1 > 1):
                continue
            w = dist[pts[:, 1], pts[:, 0]].max()
            if len(pts) < 1.6 * w + 3:
                drop.append((len(pts), pts))
        if not drop:
            break
        drop.sort(key=lambda t: t[0])
        for _, pts in drop[:max(1, len(drop) // 2)]:
            inner = pts[1:-1] if len(pts) > 2 else pts
            sk[inner[:, 1], inner[:, 0]] = False
            for x, y in (pts[0], pts[-1]):
                if _deg(sk, x, y) == 0:
                    sk[y, x] = False
        sk = thin(sk)
    return [(p.astype(float), c, (a <= 1, b <= 1)) for p, c, a, b in _trace(sk)]


def _deg(sk, x, y):
    h, w = sk.shape
    return int(sk[max(y - 1, 0):min(y + 2, h), max(x - 1, 0):min(x + 2, w)].sum()) - int(sk[y, x])


def _trace(sk):
    ys, xs = np.nonzero(sk)
    pix = set(zip(xs.tolist(), ys.tolist()))
    def nb(p):
        x, y = p
        four = [q for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if q in pix]
        out = list(four)
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = (x + dx, y + dy)
            if q in pix and (x + dx, y) not in pix and (x, y + dy) not in pix:
                out.append(q)
        return out
    N = {p: nb(p) for p in pix}
    nodes = {p for p in pix if len(N[p]) != 2}
    seen, paths = set(), []
    for n in nodes:
        for q in N[n]:
            if (n, q) in seen:
                continue
            path = [n, q]
            seen.add((n, q))
            while path[-1] not in nodes:
                nxt = [r for r in N[path[-1]] if r != path[-2]]
                if not nxt:
                    break
                path.append(nxt[0])
            seen.add((path[-1], path[-2]))
            paths.append((np.array(path), False, len(N[path[0]]), len(N[path[-1]])))
    used = {tuple(p) for pp in paths for p in pp[0].tolist()} | nodes
    left = pix - used
    while left:
        s = left.pop()
        path = [s]
        cur, prev = s, None
        while True:
            nxt = [r for r in N[cur] if r != prev and (r in left)]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            left.discard(cur)
            path.append(cur)
        if len(path) > 8:
            paths.append((np.array(path), True, 2, 2))
    return paths


def smooth_path(pts: np.ndarray, sigma: float, closed: bool, step: float) -> np.ndarray:
    """点列をなめらかにして等間隔に打ち直す。"""
    if len(pts) < 3:
        return pts
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    if closed:
        reps = r // len(pts) + 1
        e = np.concatenate([pts] * (2 * reps + 1))
        s = np.stack([np.convolve(e[:, i], k, "same") for i in (0, 1)], 1)[reps * len(pts):(reps + 1) * len(pts)]
        s = np.vstack([s, s[:1]])
    else:  # 端点で点対称に折り返すと、端の位置が縮まない
        m = min(r, len(pts) - 1)
        e = np.vstack([2 * pts[0] - pts[m:0:-1], pts, 2 * pts[-1] - pts[-2:-m - 2:-1]])
        s = np.stack([np.convolve(e[:, i], k, "same") for i in (0, 1)], 1)[m:m + len(pts)]
    return resample(s, step)


def resample(pts: np.ndarray, step: float) -> np.ndarray:
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if d[-1] < 1e-6:
        return pts[:1]
    n = max(1, int(round(d[-1] / step)))
    t = np.linspace(0, d[-1], n + 1)
    return np.stack([np.interp(t, d, pts[:, i]) for i in (0, 1)], 1)


def ray(mask: np.ndarray, p: np.ndarray, n: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """各点 p から向き n に、mask を出るまでの距離。"""
    h, w = mask.shape
    m = int(limit.max()) * 2 + 2
    t = np.arange(m) * 0.5
    q = p[:, None] + n[:, None] * t[None, :, None]
    xi = np.clip(np.rint(q[..., 0]).astype(int), 0, w - 1)
    yi = np.clip(np.rint(q[..., 1]).astype(int), 0, h - 1)
    inside = mask[yi, xi]
    inside[:, 0] = True
    first_out = np.where(inside.all(1), m, inside.argmin(1))
    return np.minimum(first_out * 0.5, limit)


class Rows:
    """領域を angle 向きの行に切り、つながった行のまとまり(区画)に分ける。"""

    def __init__(self, mask: np.ndarray, angle: float, spacing: float, min_run: float):
        h, w = mask.shape
        a = np.deg2rad(angle)
        self.u = np.array([np.cos(a), np.sin(a)])
        self.v = np.array([-np.sin(a), np.cos(a)])
        ys, xs = np.nonzero(mask)
        P = np.stack([xs, ys], 1)
        pu, pv = P @ self.u, P @ self.v
        self.u0, self.v0 = np.floor(pu.min()) - 2, pv.min() + spacing * 0.5
        nu = int(pu.max() - self.u0) + 4
        nv = max(1, int((pv.max() - self.v0) / spacing) + 1)
        gu = self.u0 + np.arange(nu)
        gv = self.v0 + np.arange(nv) * spacing
        X = gu[None] * self.u[0] + gv[:, None] * self.v[0]
        Y = gu[None] * self.u[1] + gv[:, None] * self.v[1]
        S = cv2.remap(mask.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR) > 0.5
        self.spacing = spacing
        self.sections: list[list[tuple[int, float, float]]] = []
        active: list[list] = []
        for r in range(nv):
            d = np.diff(np.concatenate([[0], S[r].astype(np.int8), [0]]))
            runs = [(self.u0 + s, self.u0 + e - 1) for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
            merged = []
            for s, e in runs:  # 0.3mm 未満のすき間はつなぐ
                if merged and s - merged[-1][1] < 3:
                    merged[-1] = (merged[-1][0], e)
                else:
                    merged.append((s, e))
            runs = [q for q in merged if q[1] - q[0] >= min_run]
            hit_s = [[i for i, sec in enumerate(active) if sec[-1][1] <= e and sec[-1][2] >= s] for s, e in runs]
            hit_r = [[j for j, (s, e) in enumerate(runs) if sec[-1][1] <= e and sec[-1][2] >= s] for sec in active]
            nxt, cont = [], set()
            for j, (s, e) in enumerate(runs):
                if len(hit_s[j]) == 1 and len(hit_r[hit_s[j][0]]) == 1:
                    sec = active[hit_s[j][0]]
                    pw, cw = sec[-1][2] - sec[-1][1], e - s
                    if 0.45 < (cw + 4) / (pw + 4) < 2.2:
                        sec.append((r, s, e))
                        nxt.append(sec)
                        cont.add(hit_s[j][0])
                        continue
                nxt.append([(r, s, e)])
            self.sections += [sec for i, sec in enumerate(active) if i not in cont]
            active = nxt
        self.sections += active

    def xy(self, u: float, r: int) -> np.ndarray:
        return u * self.u + (self.v0 + r * self.spacing) * self.v


try:
    from .fastpath import astar
except ImportError:  # numba なしでも動く(遅い)
    astar = None
_NONE = np.zeros((1, 1))


class Travel:
    """領域の中だけを通る渡り道 (0.5mm 格子)。"""
    G = 5
    slack = 0.35  # 流れとのずれ(sin)がここまでなら、渡り糸も毛に見えるとみなす

    def __init__(self, mask: np.ndarray, theta: np.ndarray | None = None):
        h, w = mask.shape
        self.flow = None
        if theta is not None:  # 毛の流れに沿う渡り糸は毛に見えるので、流れを横切る分だけを「見える」と数える
            y = np.minimum(np.arange(h // self.G + 1) * self.G + 2, h - 1)
            x = np.minimum(np.arange(w // self.G + 1) * self.G + 2, w - 1)
            t = theta[np.ix_(y, x)]
            self.flow = np.cos(t), np.sin(t)
        small = cv2.resize(mask.astype(np.float32), (w // self.G + 1, h // self.G + 1), interpolation=cv2.INTER_AREA)
        self.m = small > 0.6
        self.cost = np.ones(self.m.shape, np.float32)

    def mark(self, poly: np.ndarray):
        """縫い終わった所。上を渡ると糸が見えるので、できるだけ避ける。"""
        cv2.fillPoly(self.cost, [np.rint(poly / self.G).astype(np.int32)], 5.0)

    def mark_line(self, pts: np.ndarray):
        cv2.polylines(self.cost, [np.rint(pts / self.G).astype(np.int32)], False, 5.0, 1)

    def _snap(self, p):
        gx, gy = int(p[0] / self.G), int(p[1] / self.G)
        best, bd = None, 1e9
        for y in range(max(gy - 3, 0), min(gy + 4, self.m.shape[0])):
            for x in range(max(gx - 3, 0), min(gx + 4, self.m.shape[1])):
                if self.m[y, x] and (d := (x - gx) ** 2 + (y - gy) ** 2) < bd:
                    best, bd = (x, y), d
        return best

    def visible(self, way: np.ndarray, along_cost: float = 0.0) -> float:
        """渡り道のうち、縫い終わった面の上を通る長さ(px)。"""
        p = resample(way, self.G)
        c = np.clip((p / self.G).astype(int), 0, [self.m.shape[1] - 1, self.m.shape[0] - 1])
        hit = self.cost[c[:, 1], c[:, 0]] > 1
        if self.flow is not None and len(p) > 1:
            d = np.gradient(p, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            along = np.abs(d[:, 0] * self.flow[0][c[:, 1], c[:, 0]] + d[:, 1] * self.flow[1][c[:, 1], c[:, 0]])
            cross = np.sqrt(np.clip(1 - along ** 2, 0, 1))  # 流れとのずれ 20 度くらいまでは毛に見える
            return float((hit * np.maximum(np.clip((cross - self.slack) / (1 - self.slack), 0, 1), along_cost)).sum() * self.G)
        return float(hit.sum() * self.G)

    def path(self, a, b, limit: float) -> np.ndarray | None:
        s, t = self._snap(a), self._snap(b)
        if s is None or t is None:
            return None
        if astar is not None:
            fx, fy = self.flow if self.flow is not None else (_NONE, _NONE)
            c = astar(self.m, self.cost, np.asarray(fx, np.float64), np.asarray(fy, np.float64), self.flow is not None, *s, *t, limit / self.G * 3)
            if not len(c):
                return None
            pts = (c + 0.5) * self.G
            return np.vstack([np.asarray(a)[None], pts[1:-1], np.asarray(b)[None]]) if len(pts) > 2 else np.vstack([a, b])
        h = lambda p: np.hypot(p[0] - t[0], p[1] - t[1])
        q, g, came = [(h(s), 0.0, s)], {s: 0.0}, {}
        lim = limit / self.G
        while q:
            f, c, p = heapq.heappop(q)
            if p == t:
                out = [p]
                while p in came:
                    p = came[p]
                    out.append(p)
                pts = (np.array(out[::-1], float) + 0.5) * self.G
                return np.vstack([np.asarray(a)[None], pts[1:-1], np.asarray(b)[None]]) if len(pts) > 2 else np.vstack([a, b])
            if c > g[p]:
                continue
            for dx, dy, w in ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
                n = (p[0] + dx, p[1] + dy)
                if not (0 <= n[1] < self.m.shape[0] and 0 <= n[0] < self.m.shape[1]) or not self.m[n[1], n[0]]:
                    continue
                k = float(self.cost[n[1], n[0]])
                if self.flow is not None and k > 1:
                    along = abs(dx * self.flow[0][n[1], n[0]] + dy * self.flow[1][n[1], n[0]]) / w
                    k = 1 + (k - 1) * max(0.0, 1 - along ** 2) ** 0.5
                nc = c + w * k
                if nc < g.get(n, 1e9) and nc + h(n) <= lim * 3:
                    g[n] = nc
                    came[n] = p
                    heapq.heappush(q, (nc + h(n), nc, n))
        return None
