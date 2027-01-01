"""毛並み: 元の絵から毛の流れと濃淡を読み取り、流れに沿った短い針目で縫う。単位は作業px (0.1mm)。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import PX_PER_MM as MM
from .common import rgb_to_lab
from .geometry import Travel, resample

try:
    from .fastpath import lines as fast_lines, pick as fast_pick
except ImportError:  # ブラウザの外では、下の同じ計算を Python でする
    fast_lines = fast_pick = None


def _blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def orientation(rgb: np.ndarray, mask: np.ndarray, detail: float = 9.0) -> tuple[np.ndarray, np.ndarray]:
    """毛の流れ(向き 0〜π)と、その確かさ 0〜1。糸や毛の細かいスジの向きを、まわりと平均して求める。"""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    g = _blur(g, 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)  # 輪郭の線に引っぱられない
    c, s, e = (gx * gx - gy * gy) * inner, 2 * gx * gy * inner, (gx * gx + gy * gy) * inner
    C = S = None
    for sig in (detail, detail * 2.2, detail * 6):  # はっきりしない所は、広い範囲の向きで補う
        a, b, w = _blur(c, sig), _blur(s, sig), _blur(e, sig) + 1e-3
        coh = np.hypot(a, b) / w
        if C is None:
            C, S, conf = a / w * coh, b / w * coh, coh.copy()
        else:
            k = np.clip(0.35 - conf, 0, 0.35) / 0.35
            C, S = C + k * a / w * coh, S + k * b / w * coh
    n = _blur(inner, 4.5) + 1e-3
    C, S = _blur(C * inner, 4.5) / n, _blur(S * inner, 4.5) / n
    far = inner == 0  # ふちは内側の向きをのばす
    if far.any() and inner.any():
        _, idx = cv2.distanceTransformWithLabels(far.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        for A in (C, S):
            lut = np.zeros(idx.max() + 1, np.float32)
            lut[idx[~far]] = A[~far]
            A[far] = lut[idx[far]]
        C, S = _blur(C, 2.0), _blur(S, 2.0)
    return (0.5 * np.arctan2(S, C) + np.pi / 2) % np.pi, conf


def tone(rgb: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """糸目をならした色 (Lab)。マスクの外の色は混ぜない。"""
    lab = rgb_to_lab(rgb).astype(np.float32)
    m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    w = _blur(m, sigma) + 1e-4
    return np.dstack([_blur(lab[..., i] * m, sigma) / w for i in range(3)])


def shades(lab: np.ndarray, rgb: np.ndarray, mask: np.ndarray, k: int, contrast: float) -> tuple[np.ndarray, np.ndarray]:
    """濃淡を k 段に分ける境目 (L) と、各段の糸の色 (暗い順)。"""
    L = lab[..., 0][mask]
    lo, hi = np.percentile(L, [3, 97])
    edges = np.linspace(lo, hi, k + 1)[1:-1]
    # 面積の多い明るさに段を寄せる（等間隔と等面積の中間）
    if k > 1:
        edges = 0.5 * edges + 0.5 * np.percentile(L, np.linspace(0, 100, k + 1)[1:-1])
    lv = np.digitize(lab[..., 0], edges)
    pal = []
    raw = rgb_to_lab(rgb)
    for i in range(k):
        m = mask & (lv == i)
        c = raw[m] if m.any() else raw[mask]
        # 糸と糸のすき間の濃い影だけのぞいた、糸そのものの色
        q = c[c[:, 0] >= np.percentile(c[:, 0], 8)].mean(0)
        pal.append(q)
    pal = np.array(pal, np.float32)
    mid = pal[:, 0].mean()
    pal[:, 0] = np.clip(mid + (pal[:, 0] - mid) * contrast - 3.0, 5, 94)  # 縫うと濃淡が弱く見えるぶんを足す
    pal[:, 1:] *= 1.12
    out = cv2.cvtColor(pal.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return edges, (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def streamlines(theta: np.ndarray, mask: np.ndarray, sep: float, max_len: float, rng) -> list[np.ndarray]:
    """流れに沿った線を、ほぼ等間隔(sep)で面いっぱいに引く。間隔をそろえるため 3 倍に拡大して計算する。"""
    z = 3
    big = lambda a, f: cv2.resize(a.astype(np.float32), None, fx=z, fy=z, interpolation=f)
    on = big(mask, cv2.INTER_LINEAR) > 0.5
    ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    if not len(ys):
        return []
    edge = int(2 * sep * z) + 4  # 線の太さぶんの余白
    y0, x0 = max(int(ys[0]) - edge, 0), max(int(xs[0]) - edge, 0)
    box = np.s_[y0:ys[-1] + edge, x0:xs[-1] + edge]  # 面のある所だけを計算する
    c, s = (np.ascontiguousarray(big(f(2 * theta), cv2.INTER_LINEAR)[box]) for f in (np.cos, np.sin))
    lines = _streamlines(0.5 * np.arctan2(s, c), on[box], sep * z, max_len * z, 2.0 * z, rng, x0, y0)
    return [(p + 0.5) / z - 0.5 for p in lines]


def _streamlines(theta, mask, sep, max_len, step, rng, ox=0, oy=0) -> list[np.ndarray]:
    """ox, oy: 渡された配列の左上が、面全体のどこか。線の座標は面全体のもので持つ。"""
    h, w = mask.shape
    if fast_lines is not None:
        return fast_lines(theta, mask, sep, max_len, step, rng, ox, oy)
    ux, uy = np.cos(theta), np.sin(theta)
    near = np.zeros((h, w), np.uint8)  # ここから先は新しい線を始めない
    hard = np.zeros((h, w), np.uint8)  # ここに入ったら線を止める

    def trace(x, y, sgn):
        out, dx, dy = [], None, None
        for _ in range(int(max_len / step / 2)):
            i, j = int(y + 0.5) - oy, int(x + 0.5) - ox
            if not (0 <= i < h and 0 <= j < w) or not mask[i, j] or hard[i, j]:
                break
            out.append((x, y))
            vx, vy = ux[i, j], uy[i, j]
            if dx is None:
                vx, vy = vx * sgn, vy * sgn
            elif vx * dx + vy * dy < 0:
                vx, vy = -vx, -vy
            if dx is not None and vx * dx + vy * dy < 0.6:  # 急に折れる所で止める
                break
            dx, dy = vx, vy
            x, y = x + vx * step, y + vy * step
        return out

    ys, xs = np.nonzero(mask)
    order = rng.permutation(len(xs))
    spots, free = (ys * w + xs)[order], near.reshape(-1)  # まだ空いている所を、まとめて先へ探す
    seeds, lines, p = deque(), [], 0
    r1, r2 = max(1, int(round(sep * 2 * 0.93))), max(1, int(round(sep * 2 * 0.55)))
    while True:
        if seeds:
            x, y = seeds.popleft()
        else:
            while p < len(order):
                hit = free[spots[p:p + 2048]] == 0
                k = int(hit.argmax())
                if hit[k]:
                    p += k
                    break
                p += len(hit)
            if p >= len(order):
                break
            x, y = float(xs[order[p]] + ox), float(ys[order[p]] + oy)
        i, j = int(y + 0.5) - oy, int(x + 0.5) - ox
        if not (0 <= i < h and 0 <= j < w) or not mask[i, j] or near[i, j]:
            continue
        a, b = trace(x, y, 1), trace(x, y, -1)
        pts = np.array(b[:0:-1] + a)
        q = (np.rint((pts - [ox, oy]) * 8)).astype(np.int32).reshape(-1, 1, 2) if len(pts) else None
        if len(pts) < 4:
            near[i, j] = 1
            if len(pts) > 1:
                cv2.polylines(near, [q], False, 1, 2, cv2.LINE_8, 3)
            continue
        cv2.polylines(near, [q], False, 1, r1, cv2.LINE_8, 3)
        cv2.polylines(hard, [q], False, 1, r2, cv2.LINE_8, 3)
        lines.append(pts)
        for m in range(0, len(pts), 4):
            i, j = int(pts[m, 1] + .5) - oy, int(pts[m, 0] + .5) - ox
            nx, ny = -uy[i, j], ux[i, j]
            seeds.append((pts[m, 0] + nx * sep, pts[m, 1] + ny * sep))
            seeds.append((pts[m, 0] - nx * sep, pts[m, 1] - ny * sep))
    return lines


@dataclass
class Fur:
    mask: np.ndarray                 # 毛並みとして縫う範囲
    palette: np.ndarray              # 濃淡の糸色 (暗い順)
    theta: np.ndarray
    runs: list = field(default_factory=list)  # 段ごとの点列
    region: np.ndarray | None = None
    base_angle: float = 0.0


def plan(rgb: np.ndarray, mask: np.ndarray, sew_mask: np.ndarray, k: int, sep_mm: float, outside: np.ndarray,
         feather_mm: float, strand: float, seed: int = 3, crisp: float = 0.5, contrast: float = 1.2, folds: bool = False) -> Fur:
    """rgb: 作業座標の元の絵。mask: 色を読み取る範囲。sew_mask: 縫う範囲(上物の下も含む)。outside: 毛先を出してよい所。"""
    rng = np.random.default_rng(seed)
    theta, _ = orientation(rgb, mask)
    fine, wide = tone(rgb, mask, 4.0), tone(rgb, mask, 10.0)
    lab = fine.copy()
    lab[..., 0] += crisp * (fine[..., 0] - wide[..., 0])  # 毛束の境目の影をはっきりさせる
    if folds:  # リボンなど: 上下のゆるい明暗より、結び目やしわの影を優先する
        inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(bool)
        mask = inner if inner.sum() > 0.4 * mask.sum() else mask  # 輪郭の影は、しわとして読まない
        fine = tone(rgb, mask, 3.0)
        lab = fine.copy()
        lab[..., 0] = fine[..., 0] - 0.8 * (tone(rgb, mask, 16.0)[..., 0] - fine[..., 0][mask].mean())
    _, idx = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(idx.max() + 1, np.float32)
    lut[idx[mask]] = lab[..., 0][mask]
    L = np.where(mask, lab[..., 0], lut[idx])
    edges, pal = shades(lab, rgb, mask, k, contrast)
    amp = strand * (np.percentile(L[mask], 95) - np.percentile(L[mask], 5))
    fur = Fur(sew_mask, pal, theta, [[] for _ in range(k)])
    for pts in streamlines(theta, sew_mask, sep_mm * MM, 300, rng):
        pts = _feather(pts, outside, feather_mm * MM, rng)
        n = len(pts)
        i = np.clip(np.rint(pts[:, 1]).astype(int), 0, L.shape[0] - 1)
        j = np.clip(np.rint(pts[:, 0]).astype(int), 0, L.shape[1] - 1)
        wob = np.interp(np.arange(n), np.arange(0, n + 12, 12), rng.normal(0, 0.6, len(np.arange(0, n + 12, 12))))
        lv = np.digitize(L[i, j] + amp * (rng.normal(0, 0.8) + wob), edges)
        lv = _merge_short(lv, 14 if folds else 24)  # 4.8mm より短い色の切れはしは作らない
        cut = np.nonzero(np.diff(lv))[0] + 1
        s = 0
        for e in list(cut) + [n]:
            a = max(0, s - (int(rng.integers(1, 6)) if s else 0))  # となりの色と少し重ねて、かみ合わせる
            fur.runs[int(lv[s])].append(pts[a:e])
            s = e
    return fur


def _feather(pts, outside, reach, rng):
    """毛先が地の色へはみ出す所を、長さをばらつかせて延ばす。"""
    for _ in range(2):
        if len(pts) > 3:
            d = pts[-1] - pts[-4]
            d = d / (np.linalg.norm(d) + 1e-9)
            t = pts[-1] + d * 5
            i, j = int(round(t[1])), int(round(t[0]))
            if 0 <= i < outside.shape[0] and 0 <= j < outside.shape[1] and outside[i, j]:
                m = int(reach * rng.random() ** 1.3 / 2)
                ext = [pts[-1] + d * 2 * (q + 1) for q in range(m)]
                ext = [p for p in ext if outside[min(max(int(p[1]), 0), outside.shape[0] - 1), min(max(int(p[0]), 0), outside.shape[1] - 1)]]
                if ext:
                    pts = np.vstack([pts, ext])
        pts = pts[::-1]
    return pts


def _merge_short(lv, need):
    lv = lv.copy()
    while True:
        b = np.concatenate([[0], np.nonzero(np.diff(lv))[0] + 1, [len(lv)]])
        n = np.diff(b)
        if len(n) <= 1 or n.min() >= need:
            return lv
        i = int(n.argmin())
        left = lv[b[i] - 1] if i else None
        right = lv[b[i + 1]] if i + 1 < len(n) else None
        me = lv[b[i]]
        pick = right if left is None or (right is not None and abs(int(right) - int(me)) < abs(int(left) - int(me))) else left
        lv[b[i]:b[i + 1]] = pick


def sew(fur: Fur, level: int, stitch_mm: float, min_mm: float, cur, trav: Travel, rng, max_walk_mm: float = 20.0,
        max_cross_mm: float = 1.0, along_cost: float = 0.0, cut=None, reach: int = 10) -> list[np.ndarray]:
    """同じ段の毛を近い順に縫う。まだ縫っていない所(あとで隠れる)を渡り、見える所が長いときは糸を切る。"""
    runs = [r for r in fur.runs[level] if len(r) > 3]
    if not runs:
        return []
    ends = np.array([[r[0], r[-1]] for r in runs])
    alive = np.ones(len(runs), bool)
    segs, seg = [], []
    while alive.any():
        if cur is None:
            i, side = int(np.nonzero(alive)[0][0]), 0
            d = 0.0
        else:
            D = np.linalg.norm(ends - cur, axis=2)
            D[~alive] = 1e9
            i, side = np.unravel_index(D.argmin(), D.shape)
            d = D[i, side]
        way = None
        if seg and d > 0.9 * MM:  # いちばん近い毛より、見えずに渡れる毛を優先して、糸切りを減らす
            best = None
            near = np.argsort(D, axis=None)[:reach]
            if fast_pick is not None:
                near = near[~(D.ravel()[near] > max_walk_mm * MM)]
                hit = fast_pick(trav, cur, ends.reshape(-1, 2)[near], D.ravel()[near], max_walk_mm * MM, max_cross_mm * MM, along_cost) if len(near) else None
                if hit is not None:
                    best = (0, *np.unravel_index(near[hit[0]], D.shape), hit[1])
                near = ()
            for f in near:
                a, b = np.unravel_index(f, D.shape)
                if D[a, b] > max_walk_mm * MM:
                    break
                w = trav.path(cur, ends[a, b], max_walk_mm * MM)
                if w is None or (v := trav.visible(w, along_cost)) > max_cross_mm * MM:
                    continue
                score = v + 0.15 * D[a, b]
                if best is None or score < best[0]:
                    best = (score, a, b, w)
            if best is not None:
                _, i, side, way = best
        alive[i] = False
        r = runs[i] if side == 0 else runs[i][::-1]
        pts = (cut or hair)(r, stitch_mm, min_mm, rng)
        a, b = _root(pts, fur.mask), _root(pts[::-1], fur.mask)
        if b is not None:  # 毛先まで縫ったら根元へ戻り、毛先どうしを糸でつながない
            pts = np.vstack([pts, b])
        if a is not None:
            pts = np.vstack([a, pts])
        if seg and d > 0.9 * MM:
            if way is None:
                segs.append(np.array(seg))
                seg = []
            else:
                seg += list(resample(way, 2.0 * MM)[1:-1])
        seg += list(pts)
        cur = pts[-1]
        trav.mark_line(r)
    segs.append(np.array(seg))
    return segs


def _root(pts: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """先頭の点が毛の範囲の外(毛先)なら、内側に入って最初の針落ちを返す。"""
    def inside(p):
        i, j = int(round(p[1])), int(round(p[0]))
        return 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and mask[i, j]
    if inside(pts[0]):
        return None
    for q in pts[1:]:
        if inside(q):
            return q + 1.5  # 同じ穴に落とさない
    return None


def hair(r: np.ndarray, stitch_mm: float, min_mm: float, rng) -> np.ndarray:
    """1 本の流れを、長さをばらつかせた短い針目に分ける。"""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))])
    T, t = d[-1], [0.0]
    first = True
    while True:
        s = stitch_mm * MM * rng.uniform(0.9, 1.12) * (rng.uniform(0.45, 1.0) if first else 1)
        first = False
        if t[-1] + s > T - min_mm * MM:
            break
        t.append(t[-1] + max(s, min_mm * MM))
    if T > 0:
        t.append(T)
    return np.stack([np.interp(t, d, r[:, i]) for i in (0, 1)], 1)
