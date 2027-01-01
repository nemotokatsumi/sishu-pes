"""図案 → 縫い目 → PES。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import pyembroidery as pe
from pyembroidery.EmbThreadPec import get_thread_set

from . import fur as furmod
from .common import (PX_PER_MM, UserError, absorb_small, dark_ids, drop_slivers, hexcolor, load_flat, load_rgba,
                     need_file, note_path, rgb_to_lab, smooth_labels)
from .geometry import Rows, Travel, ray, resample, skeleton_paths, smooth_path

MM = PX_PER_MM
THREADS = {40: (0.4, 1.0), 60: (0.28, 0.85)}  # 番手: (見た目の太さ mm, 毛の間隔をふつうの糸の何倍にするか)
MAX_SATIN_MM = 7.0   # サテン1針の上限
SEAM_ROWS = 1       # 広いサテンの区画の境目で重ねる行の数
MAX_COLUMN_MM = 6.0  # これより太い帯はタタミにする


@dataclass
class Opt:
    density: float = 0.4          # 糸の間隔 mm (往復で 1 つと数える。0.4 = 刺しゅうPRO の 5.0 本/mm)
    min_len: float = 1.0
    tatami_len: float = 3.5       # タタミの針目 mm
    pull: float = 0.2             # 縮み補正(片側) mm
    overlap: float = 0.6          # となりの色の下にもぐらせる幅 mm
    fill_under: float = 14.0      # この面積(mm2)以下の上物は、下を抜かずに重ねて縫う
    underlay: bool = True
    edge_pin: bool = True         # 面のふちのすぐ内側に 1 針置く
    round_ends: bool = False       # 丸い形の端を、短い針まで使って丸く縫う
    split: float = 0.0            # 広いサテンで、途中に針を落とす間隔 mm。0 なら落とさない
    per_color: dict = field(default_factory=dict)


@dataclass
class Region:
    color: int
    mask: np.ndarray
    kind: str = ""
    area: float = 0.0
    columns: list = field(default_factory=list)
    segs: list = field(default_factory=list)  # 糸を切らずに縫う点列のまとまり


# ---- 準備 --------------------------------------------------------------------

def prepare(path: Path, max_colors: int, size_mm: float, min_area_mm2: float, min_feature_mm: float):
    f = load_flat(path, max_colors)
    ys, xs = np.nonzero(f.labels >= 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    scale = size_mm * MM / max(x1 - x0, y1 - y0)  # 作業px / 元px
    pad = 20
    W, H = int(round((x1 - x0) * scale)) + 2 * pad, int(round((y1 - y0) * scale)) + 2 * pad
    M = np.array([[scale, 0, pad - x0 * scale], [0, scale, pad - y0 * scale]], np.float32)
    n = len(f.palette)
    stack = []
    for i in range(-1, n):
        one = (f.labels == i).astype(np.float32)
        if scale < 1:
            one = cv2.GaussianBlur(one, (0, 0), 0.45 / scale)
        stack.append(cv2.warpAffine(one, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=1.0 if i < 0 else 0.0))
    lab = np.argmax(np.stack(stack), 0).astype(np.int32) - 1
    lab = smooth_labels(lab, n, 1.6)
    if min_feature_mm > 0:
        lab = drop_slivers(lab, n, min_feature_mm * MM, dark_ids(f.palette))
    lab, removed = absorb_small(lab, n, min_area_mm2 * MM * MM)
    return f, lab, {"scale": scale, "pad": pad, "x0": int(x0), "y0": int(y0)}, removed


def classify(r: Region, o: Opt, forced: str | None):
    dist = cv2.distanceTransform(np.pad(r.mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    wmax = 2 * dist.max() / MM
    r.area = r.mask.sum() / MM ** 2
    if forced in ("tatami", "satin_fill"):
        r.kind = forced
        return
    if wmax <= MAX_COLUMN_MM or forced in ("satin", "line"):
        paths = skeleton_paths(r.mask, dist)
        if paths:
            length = sum(len(p) for p, _, _ in paths) / MM
            sk_w = np.concatenate([dist[p[:, 1].astype(int), p[:, 0].astype(int)] for p, _, _ in paths])
            width = 2 * float(np.median(sk_w)) / MM
            if forced == "line" or (forced is None and width < 1.0 and length > 3 * width):
                r.kind, r.columns = "line", [p for p, _, _ in paths]
                return
            if forced == "satin" or length > 2.2 * width:
                cols = [c for p, cl, free in paths if (c := satin_column(r.mask, p, cl, free, dist, o))]
                cov = np.zeros(r.mask.shape, np.uint8)
                laid = 0.0
                for c in cols:
                    laid += float((np.linalg.norm(c["L"] - c["R"], axis=1) * o.density * MM).sum())
                    for a, b, d, e in zip(c["L"][:-1], c["L"][1:], c["R"][1:], c["R"][:-1]):
                        cv2.fillConvexPoly(cov, np.rint([a, b, d, e]).astype(np.int32), 1)
                hit = (cov.astype(bool) & r.mask).sum() / max(1, r.mask.sum())
                near = cv2.dilate(r.mask.astype(np.uint8), np.ones((2 * int(o.pull * MM + 2) + 1,) * 2, np.uint8)).astype(bool)
                spill = (cov.astype(bool) & ~near).sum() / max(1, r.mask.sum())
                overlap = laid / max(1, int(cov.sum()))
                if cols and (forced == "satin" or (hit > 0.94 and spill < 0.12 and overlap < 1.3)):
                    r.kind, r.columns = "satin", cols
                    return
    r.kind = "satin_fill" if wmax <= 6.6 and r.area < 42 else "tatami"


def satin_column(mask, pts, closed, free, dist, o: Opt):
    w = float(np.median(dist[pts[:, 1].astype(int), pts[:, 0].astype(int)])) * 2
    sigma = max(3.0, w * 0.35)
    step = o.density * MM
    c = smooth_path(pts, sigma, closed, step)
    if len(c) < 3:
        return None
    if not closed:  # 中心線は端まで届かないので、形の端まで伸ばす
        for end in (0, -1):
            if not free[end]:  # 枝分かれの所は伸ばさない（重なって糸だまりになる）
                continue
            d = c[0] - c[min(3, len(c) - 1)] if end == 0 else c[-1] - c[max(-4, -len(c))]
            d = d / (np.linalg.norm(d) + 1e-9)
            ext = ray(mask, c[[end]], d[None], np.array([w]))[0] - 1
            if ext > step:
                t = np.arange(step, ext, step)[:, None]
                add = c[end] + d * t
                c = np.vstack([add[::-1], c]) if end == 0 else np.vstack([c, add])
    g = np.gradient(c, axis=0) if not closed else (np.roll(c[:-1], -1, 0) - np.roll(c[:-1], 1, 0))
    if closed:
        g = np.vstack([g, g[:1]])
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-g[:, 1], g[:, 0]], 1)
    yi = np.clip(c[:, 1].astype(int), 0, mask.shape[0] - 1)
    xi = np.clip(c[:, 0].astype(int), 0, mask.shape[1] - 1)
    lim = np.maximum(dist[yi, xi] * 1.5, w * 0.6) + 2
    a, b = ray(mask, c, nrm, lim), ray(mask, c, -nrm, lim)
    a, b = _medfilt(a, closed), _medfilt(b, closed)
    # 間隔は中心線でなく、カーブの外側のふちで測る（外側がすくのを防ぐ）。内側の詰まりは satin_points で短い針にする
    e1, e2 = c + nrm * a[:, None], c - nrm * b[:, None]
    adv = np.maximum(np.linalg.norm(np.diff(e1, axis=0), axis=1), np.linalg.norm(np.diff(e2, axis=0), axis=1))
    adv = np.convolve(np.pad(np.clip(adv, step * 0.7, step * 1.9), 2, mode="edge"), np.ones(5) / 5, "valid")
    t = np.concatenate([[0], np.cumsum(adv)])
    q = np.linspace(0, t[-1], max(3, int(np.ceil(t[-1] / step)) + 1))
    c, nrm = [np.stack([np.interp(q, t, v[:, i]) for i in (0, 1)], 1) for v in (c, nrm)]
    a, b = np.interp(q, t, a), np.interp(q, t, b)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    p = o.pull * MM
    half_min = max(o.min_len, 1.0) * MM / 2 + 0.6
    a, b = np.maximum(a + p, half_min), np.maximum(b + p, half_min)
    return {"C": c, "L": c + nrm * a[:, None], "R": c - nrm * b[:, None], "closed": closed, "w": float(np.median(a + b)) / MM}


def _medfilt(v, closed, r=2):
    e = np.pad(v, r, mode="wrap" if closed else "edge")
    m = np.median(np.stack([e[i:len(v) + i] for i in range(2 * r + 1)]), 0)
    e = np.pad(m, r, mode="wrap" if closed else "edge")
    return np.mean(np.stack([e[i:len(v) + i] for i in range(2 * r + 1)]), 0)


# ---- 縫い目 ------------------------------------------------------------------

def run(pts: np.ndarray, length_mm: float = 2.2) -> np.ndarray:
    return resample(np.asarray(pts, float), length_mm * MM)


def split_long(pts: list, max_mm: float) -> list:
    out = [pts[0]]
    for q in pts[1:]:
        d = np.linalg.norm(np.asarray(q) - out[-1]) / MM
        if d > max_mm:
            a = np.asarray(out[-1])
            k = int(np.ceil(d / max_mm))
            out += [a + (np.asarray(q) - a) * j / k for j in range(1, k)]
        out.append(np.asarray(q))
    return out


def satin_points(col, o: Opt, start: np.ndarray | None) -> np.ndarray:
    C, L, R = col["C"], col["L"], col["R"]
    if col["closed"] and start is not None:  # 輪は近いところから始める
        k = int(np.linalg.norm(C[:-1] - start, axis=1).argmin())
        C, L, R = [np.vstack([np.roll(v[:-1], -k, 0), v[k:k + 1]]) for v in (C, L, R)]
    elif start is not None and np.linalg.norm(C[0] - start) > np.linalg.norm(C[-1] - start):
        C, L, R = C[::-1], L[::-1], R[::-1]
    out: list = []
    top_rev = False
    if o.underlay and len(C) > 6 and col["w"] > 1.6:
        if col["w"] > 2.0:  # 幅のあるサテンは、両ふちの内側を走ってから
            for side, rev in ((L, False), (R, True)):
                e = C + (side - C) * np.maximum(0.3, 1 - 7.0 / (np.linalg.norm(side - C, axis=1, keepdims=True) + 1e-9))
                out += list(run(e[::-1] if rev and not col["closed"] else e))
            top_rev = col["closed"]
        else:
            out += list(run(C))
            top_rev = True
        if col["w"] > 2.0:  # 粗いジグザグで土台を作る
            s = max(1, int(round(2.6 / o.density / 2)))
            idx = np.arange(0, len(C), s)
            if top_rev:
                idx = idx[::-1]
            for j, i in enumerate(idx):
                q = L[i] if j % 2 else R[i]
                out.append(C[i] + (q - C[i]) * 0.65)
            top_rev = not top_rev
    if top_rev and not col["closed"]:
        C, L, R = C[::-1], L[::-1], R[::-1]
    # 表のサテン。きついカーブの内側は 1 本おきに短くして糸だまりを避ける
    dl = np.linalg.norm(np.diff(L, axis=0, prepend=L[:1]), axis=1)
    dr = np.linalg.norm(np.diff(R, axis=0, prepend=R[:1]), axis=1)
    tight = o.density * MM * 0.5
    for i in range(len(C)):
        l, r = L[i], R[i]
        if i % 2 and np.linalg.norm(l - r) > 2 * o.min_len * MM:
            if dl[i] < tight:
                l = r + (l - r) * 0.72
            if dr[i] < tight:
                r = l + (r - l) * 0.72
        pair = [l, r]
        out += pair
    return np.array(split_long(out, MAX_SATIN_MM + 1.0))


def fill_rows(R: Rows, sec, o: Opt, stitch: float, flip_v: bool, flip_u: bool, pull: float, satin: bool) -> list:
    rows = sec[::-1] if flip_v else sec
    if satin and o.split and np.mean([e - s for _, s, e in rows]) > 3 * MM:  # ジグザグの終わりは片側しか埋まらない。下の区画との境目にすき間が出ないよう、SEAM_ROWS 行だけ重ねる
        k = 0 if flip_v else -1
        more = [(rows[k][0] + j, *rows[k][1:]) for j in range(1, SEAM_ROWS + 1)]
        rows = more[::-1] + rows if flip_v else rows + more
    L, need = stitch * MM, o.min_len * MM
    pts: list = []
    fwd = not flip_u
    longest = max(e - s for _, s, e in rows)
    if o.round_ends:
        need = min(need, 0.5 * MM)
    for r, s, e in rows:
        if e - s < (0.55 * need if o.edge_pin else min(1.2 * need, 0.6 * longest)) and (satin or not o.edge_pin) and len(sec) > 6:  # 端の短すぎる行は、棒のように見えるので打たない
            continue
        p = pull if o.edge_pin else pull * min(1.0, (e - s) / (3 * MM))  # 丸い形の端がかくばらないようにする
        s, e = s - p, e + p
        if e - s < need:
            c = (s + e) / 2
            s, e = c - need / 2, c + need / 2
        a, b = (s, e) if fwd else (e, s)
        if satin:  # ジグザグ。行ごとに片側ずつ打つ
            if o.split and pts and abs(a - turn) > MAX_SATIN_MM * MM:  # 割りサテン。針落ちを行ごとにずらして、筋が出ないようにする
                S, lo, hi = o.split * MM, min(a, turn) + 1.5 * MM, max(a, turn) - 1.5 * MM
                g = np.arange(lo + (r * 0.618034 % 1) * S, hi, S)
                q0, q1 = pts[-1], R.xy(a, r)
                pts += [q0 + (q1 - q0) * (v - turn) / (a - turn) for v in (g if a > turn else g[::-1])]
            turn = a
            pts.append(R.xy(a, r))
            fwd = not fwd
            continue
        else:  # 針落ちを 4 行周期でずらして、筋が出ないようにする
            off = (r % 4) * L / 4 + (r % 2) * L / 8
            g = np.arange(np.ceil((s - off) / L), np.floor((e - off) / L) + 1) * L + off
            g = g[(g > s + need) & (g < e - need)]
            if o.edge_pin and R.spacing < need and e - s > 3 * need:
                # 折り返しでは次の行の 1 針目が省かれる(近すぎるため)ので、端のすぐ内側に 1 針置いてすき間を小さくする
                g = g[(g >= s + 1.9 * need) & (g <= e - 1.9 * need)]
                g = np.concatenate([[s + need], g, [e - need]])
            inner = g if fwd else g[::-1]
        if pts and np.linalg.norm(R.xy(a, r) - pts[-1]) < need - 0.5:  # 近すぎる 2 針は、外側の 1 針だけ残す
            if (a - turn) * (-1 if fwd else 1) > 0:
                pts[-1] = R.xy(a, r)
        else:
            pts.append(R.xy(a, r))
        turn = b
        pts += [R.xy(u, r) for u in inner]
        pts.append(R.xy(b, r))
        fwd = not fwd
    return pts


MAX_VISIBLE_MM = 4.0  # 縫い終わった面の上を、これより長く渡るくらいなら糸を切る


def fill_region(mask, o: Opt, angle: float, spacing: float, stitch: float, pull: float,
                cur, trav: Travel, satin=False) -> list[list]:
    """区画を順に縫う。つながりは領域の内側(できればまだ縫っていない所)を通り、無理なら糸を切る。"""
    R = Rows(mask, angle, spacing * MM, 3)
    secs = [s for s in R.sections if len(s) > 1 or (s[0][2] - s[0][1]) > 8]
    if not secs:
        return []
    base = trav.cost.copy()

    def attempt(first):
        """最初の区画と向きを決めて、あとは近い順。戻り値は (悪さ, 縫い方, 渡り道)。"""
        trav.cost[:] = base
        left, at, plan, bad = list(range(len(secs))), cur, [], 0.0
        while left:
            best = None
            for i in left if first is None else [first[0]]:
                for fv, fu in ((False, False), (False, True), (True, False), (True, True)) if first is None else [first[1:]]:
                    r, a, b = secs[i][-1] if fv else secs[i][0]
                    p = R.xy(b if fu else a, r)
                    d = 0 if at is None else np.linalg.norm(p - at)
                    if best is None or d < best[0]:
                        best = (d, i, fv, fu, p)
            first = None
            d, i, fv, fu, p = best
            way = None
            if at is not None and d > 1.5 * MM:
                way = trav.path(at, p, 45 * MM)
                vis = 1e9 if way is None else trav.visible(way)
                if vis > MAX_VISIBLE_MM * MM:
                    way = "cut"
                    bad += 80
                else:
                    bad += vis * 3 + 0.1 * d
            sec = secs[i]
            left.remove(i)
            plan.append((i, fv, fu, way))
            n = len(sec)
            r, a, b = sec[0] if fv else sec[-1]
            at = R.xy(b if fu ^ (n % 2 == 1) else a, r)
            if spacing < 1:
                trav.mark(np.array([R.xy(s, r) for r, s, _ in sec] + [R.xy(e, r) for r, _, e in sec[::-1]]))
        return bad, plan

    starts = [None]
    if 1 < len(secs) <= 7 and spacing < 1:
        starts += [(i, fv, fu) for i in range(len(secs)) for fv in (False, True) for fu in (False, True)]
    _, plan = min((attempt(f) for f in starts), key=lambda t: t[0])
    segs, seg = [], []
    for i, fv, fu, way in plan:
        pts = fill_rows(R, secs[i], o, stitch, fv, fu, pull * MM, satin)
        if way is not None and not isinstance(way, str):
            seg += list(run(way)[1:-1] if seg else run(way)[:-1])
        elif isinstance(way, str) and seg:
            segs.append(seg)
            seg = []
        seg += pts
    return segs + [seg]


def sew_region(r: Region, o: Opt, cur, angle: float) -> list[np.ndarray]:
    if r.kind == "line":  # 細い線は同じ所を 3 回縫って太らせる
        segs = []
        for c in r.columns:
            p = smooth_path(c, 5.0, False, max(o.min_len, 1.0) * MM)
            if cur is not None and np.linalg.norm(p[-1] - cur) < np.linalg.norm(p[0] - cur):
                p = p[::-1]
            t = np.gradient(p, axis=0) if len(p) > 1 else np.zeros_like(p)
            nrm = np.stack([-t[:, 1], t[:, 0]], 1) / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
            dist = cv2.distanceTransform(np.pad(r.mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
            yi, xi = np.clip(np.rint(p[:, 1]).astype(int), 0, dist.shape[0] - 1), np.clip(np.rint(p[:, 0]).astype(int), 0, dist.shape[1] - 1)
            wd = np.clip(cv2.dilate(dist, np.ones((5, 5)))[yi, xi] - 2.0, 1.3, 3.8)[:, None]  # 太い所は外へ、細い所は寄せて縫う
            q = np.vstack([p, (p + nrm * wd)[::-1][1:], (p - nrm * wd)[1:]])
            if segs and np.linalg.norm(q[0] - cur) < 2.5 * MM:
                segs[-1] = np.vstack([segs[-1], q])
            else:
                segs.append(q)
            cur = q[-1]
        return segs
    if r.kind == "satin":
        segs, todo = [], list(range(len(r.columns)))
        trav = Travel(r.mask)
        while todo:
            def dist_to(i):
                c = r.columns[i]
                P = c["C"] if c["closed"] else c["C"][[0, -1]]
                return 0 if cur is None else np.linalg.norm(P - cur, axis=1).min()
            i = min(todo, key=dist_to)
            todo.remove(i)
            pts = satin_points(r.columns[i], o, cur)
            way = trav.path(cur, pts[0], 30 * MM) if segs else None
            if segs and (np.linalg.norm(pts[0] - cur) < 1.5 * MM or way is not None):
                mid = run(way)[1:-1] if way is not None else np.empty((0, 2))
                segs[-1] = np.vstack([segs[-1], mid, pts])
            else:
                segs.append(pts)
            cur = pts[-1]
        return segs
    trav = Travel(r.mask)
    satin = r.kind == "satin_fill"
    out: list[list] = []
    if o.underlay and r.area > 8:
        inset = cv2.erode(r.mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        cs, _ = cv2.findContours(inset, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for c in sorted(cs, key=len, reverse=True):
            c = c[:, 0].astype(float)
            if len(c) < 40:
                continue
            if cur is not None:
                k = int(np.linalg.norm(c - cur, axis=1).argmin())
                c = np.roll(c, -k, 0)
            p = run(np.vstack([c, c[:1]]), 2.0)
            way = trav.path(cur, p[0], 45 * MM) if out else None
            if out and way is not None:
                out[-1] += list(run(way)[1:-1]) + list(p)
            else:
                out.append(list(p))
            cur = p[-1]
        if r.area > 25 and inset.any():
            segs = fill_region(inset.astype(bool), o, angle + 90, 2.6, 3.8, 0, cur, trav)
            out = _join(out, segs, trav)
            cur = out[-1][-1] if out else cur
    top = fill_region(r.mask, o, angle, o.density / 2, o.tatami_len, o.pull, cur, trav, satin)
    return [np.array(split_long(s, MAX_SATIN_MM + 1.0)) for s in _join(out, top, trav)]


def _join(a: list, b: list, trav: Travel) -> list:
    if a and b:
        way = trav.path(a[-1][-1], b[0][0], 45 * MM)
        if way is not None:
            a[-1] += list(run(way)[1:-1]) + list(b[0])
            b = b[1:]
    return a + b


def clean(pts: np.ndarray, min_mm: float) -> np.ndarray:
    """近すぎる針落ちを間引く（最後の点は残す）。"""
    keep = [pts[0]]
    for q in pts[1:-1]:
        if np.linalg.norm(q - keep[-1]) >= min_mm * MM - 0.5:
            keep.append(q)
    if len(pts) > 1:
        while len(keep) > 1 and np.linalg.norm(pts[-1] - keep[-1]) < min_mm * MM - 0.5:
            keep.pop()
        keep.append(pts[-1])
    return np.array(keep)


def pick_angle(r: Region, default: float) -> float:
    """途切れや短い行がいちばん少なくなる向きを選ぶ。サテンは糸が長くなりすぎない向き。"""
    if r.kind == "satin":
        return default
    best = None
    for a in [default] + [default + d for d in (30, 60, 90, 120, 150)]:
        R = Rows(r.mask, a, 0.8 * MM, 3)
        w = np.array([e - s for sec in R.sections for _, s, e in sec]) / MM
        if not len(w):
            continue
        cost = len(R.sections) + 6 * (w < 1.5).mean() + (0 if a == default else 0.8)
        if r.kind == "satin_fill":
            cost += 8 * (w > MAX_SATIN_MM - 0.5).mean() + 0.35 * float(np.median(w))
        if best is None or cost < best[0]:
            best = (cost, a)
    return float(best[1]) if best else default


class Writer:
    """縫い目を PES に書く。糸替え・糸切り・返し縫いをまとめて受け持つ。"""

    def __init__(self, min_len: float):
        self.min_len, self.pat = min_len, pe.EmbPattern()
        self.st = {"cur": None, "trims": 0, "rgb": None, "fresh": True}

    @property
    def cur(self):
        return None if self.st["fresh"] else self.st["cur"]

    def thread(self, rgb) -> bool:
        """糸を替える。前と同じ色なら替えない。戻り値は同じ色が続くかどうか。"""
        rgb, st = tuple(int(v) for v in rgb), self.st
        if rgb == st["rgb"]:
            return True
        if st["rgb"] is not None:
            self.pat.add_command(pe.COLOR_CHANGE)
        th = nearest_brother(rgb)
        self.pat.add_thread({"color": rgb[0] << 16 | rgb[1] << 8 | rgb[2], "description": th["name"],
                             "catalog": str(th["number"]), "brand": "Brother (nearest)"})
        st["rgb"], st["fresh"] = rgb, True
        return False

    def emit(self, segs):
        st = self.st
        for s in segs:
            s = clean(np.asarray(s), self.min_len)
            if len(s) < 2:
                continue
            if st["cur"] is not None and not st["fresh"]:
                self.pat.add_command(pe.TRIM)
                st["trims"] += 1
            st["fresh"] = False
            self.pat.add_stitch_absolute(pe.JUMP, *s[0])
            for q in _tie(s) + list(s[1:]) + _tie(s[::-1]):
                self.pat.add_stitch_absolute(pe.STITCH, *q)
            st["cur"] = s[-1]

    def save(self, out: Path, blueprint: Path, side: dict, pes_version: int, hoop: tuple[float, float]) -> dict:
        pat, (hw, hh) = self.pat, hoop
        pat.add_command(pe.END)
        _, _, pen = segments(pat)  # 糸切り・糸替えの命令は (0,0) を持つので、針落ちだけで外枠を測る
        ext = np.concatenate([pen.min(0), pen.max(0)])
        pat.translate(-(ext[0] + ext[2]) / 2, -(ext[1] + ext[3]) / 2)
        # PES の名前欄は半角英数字だけ（日本語を入れると見出しの長さがずれて壊れる）
        pat.metadata("name", "".join(c for c in out.stem if c.isascii() and c.isalnum())[:8] or "design")
        pe.write(pat, str(out), {"version": pes_version})
        rep = inspect(out)
        w, h = rep["size_mm"]
        warnings = []
        fits = (w <= hw and h <= hh) or (h <= hw and w <= hh)
        if not fits:
            warnings.append(f"仕上がり {w}×{h}mm が枠 {hw:g}×{hh:g}mm に入りません。size_mm を小さくするか hoop_mm を実際の枠に合わせてください。")
        if rep["max_stitch_mm"] > 12:
            warnings.append("12mm を超える針目があります。")
        side = {"blueprint": str(blueprint), "bounds_work_px": [float(v) for v in ext], **side}
        sidecar(out).write_text(json.dumps(side, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"output_pes": str(out), "pes_version": pes_version, **rep, "fits_hoop": bool(fits), "hoop_mm": f"{hw:g}x{hh:g}",
                "sew_order": [{"rgb": hexcolor(c), "nearest_brother_thread": nearest_brother(c)}
                              for c in ((t.get_red(), t.get_green(), t.get_blue()) for t in pe.read(str(out)).threadlist)],
                "warnings": warnings}


# ---- 全体 --------------------------------------------------------------------

def nearest_brother(rgb) -> dict:
    ths = [t for t in get_thread_set() if t is not None]
    lab = rgb_to_lab(np.array([[t.get_red(), t.get_green(), t.get_blue()] for t in ths], np.uint8))
    d = np.linalg.norm(lab - rgb_to_lab(np.array([rgb], np.uint8))[0], axis=1)
    t = ths[int(d.argmin())]
    return {"name": t.description, "number": t.catalog_number, "rgb": hexcolor((t.get_red(), t.get_green(), t.get_blue())),
            "difference": round(float(d.min()), 1)}


def generate(blueprint: Path, out: Path, max_colors: int, density: float, min_len: float, size_mm: float = 70.0,
             hoop_mm: str = "100x100", pull_mm: float = 0.2, overlap_mm: float = 0.6, underlay: bool = True,
             tatami_len: float = 3.5, min_area_mm2: float = 1.5, min_feature_mm: float = 0.8,
             pes_version: int = 6, color_settings: dict | None = None, texture: str = "auto",
             source_image: str | None = None, fur_colors: list[int] | None = None, fur_shades: int = 6,
             fur_spacing_mm: float | None = None, fur_stitch_mm: float | None = None, feather_mm: float = 1.0, fur_strand: float = 0.03,
             fur_contrast: float = 1.2, fur_thread: int = 40, fur_cross_mm: float = 2.0,
             edge_line: str | None = None, lines_per_mm: float | None = None, fur_open: float = 0.0) -> dict:
    if lines_per_mm:  # 刺しゅうPRO の「密度」(本/mm)
        density = 2 / lines_per_mm
    if not 0.25 <= density <= 1.5:
        raise UserError("stitch_density は糸の間隔(mm)で、0.25〜1.5 です（標準 0.4。小さいほど糸が密）。"
                        "density_lines_per_mm なら 1.4〜8.0 です（標準 5.0。大きいほど糸が密）。")
    if not 0.5 <= min_len <= 3:
        raise UserError("min_stitch_len_mm は 0.5〜3.0 で指定してください（標準 1.0）。")
    if pes_version not in (1, 6):
        raise UserError("pes_version は 6（標準）か 1（古いミシン向け）です。")
    try:
        hw, hh = (float(v) for v in hoop_mm.lower().replace("×", "x").split("x"))
    except ValueError as e:
        raise UserError("hoop_mm は '100x100' のように書いてください。") from e
    if not 10 <= size_mm <= 360:
        raise UserError("size_mm（長いほうの辺）は 10〜360 で指定してください。")
    note = note_path(blueprint)
    face = json.loads(note.read_text(encoding="utf-8")).get("dog_face") if note.is_file() else None
    if face:  # 犬の顔の型で作った図案は、部品ごとに決まった縫い方で縫う
        from . import dogface
        rep = dogface.sew(blueprint, face, out, density, min_len, size_mm, (hw, hh), pull_mm, underlay, pes_version, fur_stitch_mm, max_colors, fur_open)
        return {**rep, "density_lines_per_mm": round(2 / density, 2), "face": face}
    fur_stitch_mm = fur_stitch_mm or 1.6
    flat, lab, tf, removed = prepare(blueprint, max_colors, size_mm, min_area_mm2, min_feature_mm)
    cfg = {int(k): dict(v) for k, v in (color_settings or {}).items()}
    known = {"angle", "density", "type", "pull_mm", "skip"}
    for k, v in cfg.items():
        if k not in range(len(flat.palette)) or set(v) - known:
            raise UserError(f"color_settings の指定が正しくありません: {k}: {v}。使えるのは {sorted(known)}、色番号は 0〜{len(flat.palette) - 1}。")
        if v.get("type") not in (None, "auto", "tatami", "satin", "satin_fill", "line"):
            raise UserError("color_settings の type は auto / tatami / satin / satin_fill / line です。")
    if not 0 <= fur_open <= 1:
        raise UserError("fur_open は 0〜1 です。")
    if fur_thread not in THREADS:
        raise UserError("fur_thread は 40（ふつうの糸）か 60（細い糸）です。")
    fur_mm, fur_gap = THREADS[fur_thread]
    fur_spacing_mm = fur_spacing_mm or round(density / 2 * fur_gap, 3)
    base = Opt(density, min_len, tatami_len, pull_mm, overlap_mm, underlay=underlay)
    opts = {}
    for i in range(len(flat.palette)):
        c = cfg.get(i, {})
        opts[i] = Opt(float(c.get("density", density)), min_len, tatami_len, float(c.get("pull_mm", pull_mm)),
                      overlap_mm, underlay=underlay)

    furs, fur_note, src = plan_fur(blueprint, flat, lab, tf, texture, source_image, fur_colors, fur_shades, fur_spacing_mm,
                                   feather_mm, fur_strand, base, fur_contrast)
    whole = lab.copy()
    for fu in furs:
        lab = np.where(fu.region, FUR, lab)

    regs: list[Region] = []
    for i in range(len(flat.palette)):
        if cfg.get(i, {}).get("skip"):
            continue
        cnt, cc = cv2.connectedComponents((lab == i).astype(np.uint8), connectivity=4)
        for c in range(1, cnt):
            t = cfg.get(i, {}).get("type")
            whole_c = fill_small_holes(cc == c, base.fill_under * MM * MM)
            for part in split_thin(whole_c) if i in dark_ids(flat.palette) else [whole_c]:
                r = Region(i, part)
                classify(r, opts[i], None if t == "auto" else t)
                regs.append(r)
    if not regs:
        raise UserError("縫う部分が残りませんでした。size_mm を大きくするか min_area_mm2 を小さくしてください。")

    order = _color_order(regs)
    ground = [r for r in order if furs and r.kind == "tatami" and r.area > 60]  # 毛の下になる地の面
    rest = [r for r in order if not any(r is g for g in ground)]
    _underlap(ground + [Region(FUR, f.mask, "satin") for f in furs] + rest, base)

    wr = Writer(min_len)
    st, thread, emit, pat = wr.st, wr.thread, wr.emit, wr.pat
    kinds: dict = {}

    def sew_flat(r: Region):
        same = thread(flat.palette[r.color])
        a = cfg.get(r.color, {}).get("angle")
        a = pick_angle(r, (0, 45, -45, 20, -20)[r.color % 5]) if a is None else float(a)
        emit(sew_region(r, opts[r.color], st["cur"] if same else None, a))
        kinds.setdefault(r.color, {}).setdefault(r.kind, 0)
        kinds[r.color][r.kind] += 1

    for r in ground:
        sew_flat(r)
    rng = np.random.default_rng(5)
    for fu in furs:
        trav = Travel(fu.mask, fu.theta)
        n = len(fu.palette)
        first = min(1, n - 1)
        for step, lv in enumerate([first] + [i for i in range(n) if i != first]):
            same = thread(fu.palette[lv])
            cur = st["cur"] if same else None
            segs = []
            if step == 0 and underlay:  # 毛のすき間から布が見えないよう、暗めの糸で薄く下地を敷く
                segs = fill_region(cv2.erode(fu.region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool), base,
                                   fu.base_angle, 0.55 if fu is not furs[0] else 0.8, 3.5, 0, cur, trav)
                cur = segs[-1][-1] if segs else cur
            hairs = furmod.sew(fu, lv, fur_stitch_mm, min_len, cur, trav, rng, 14.0,
                               0.5 if fu is not furs[0] else fur_cross_mm if lv < n - 2 else 0.7 * fur_cross_mm, 0.0 if lv < n - 2 else 0.1)  # 明るい糸は横切ると目立つので厳しく
            if segs and hairs:
                segs = _join([list(q) for q in segs], [list(q) for q in hairs], trav)
            emit(segs or hairs)
    dark = dark_ids(flat.palette)
    last_dark = next((r for r in reversed(rest) if r.color in dark), None)
    glint, light = [], None
    if furs and last_dark is not None:
        P = rgb_to_lab(flat.palette)
        light = flat.palette[int(P[:, 0].argmax())]
        glint = glints(source_in_work(blueprint, tf, lab.shape, source_image)[0], np.isin(whole, dark), regs, dark, min_len)
    for r in rest:
        sew_flat(r)
        if r is last_dark and glint:
            thread(light)
            emit(glint)
    if edge_line:
        c = np.array([parse_hex(edge_line)], np.uint8)
        have = np.array([[t.get_red(), t.get_green(), t.get_blue()] for t in pat.threadlist], np.uint8)
        d = np.linalg.norm(rgb_to_lab(have) - rgb_to_lab(c)[0], axis=1)
        thread(have[int(d.argmin())] if d.min() < 8 else c[0])  # 近い色の糸をもう使っていれば、それで縫う
        emit(edge_lines(whole, regs))
    side = {"transform": tf, "work_size": [int(lab.shape[1]), int(lab.shape[0])], "max_colors": max_colors, "fur": fur_note,
            "thread_mm": {hexcolor(c): fur_mm for c in furs[0].palette} if furs else {},
            "palette": [hexcolor(c) for c in flat.palette]}
    rep = wr.save(out, blueprint, side, pes_version, (hw, hh))
    warnings = rep["warnings"]
    if rep["color_blocks"] > len({r.color for r in regs}) + sum(len(f.palette) for f in furs) + 3:
        warnings.append("同じ色に何度も戻る順番になっています。小さな島を減らすと糸替えが減ります。")
    return {**rep, "regions": len(regs), "removed_tiny_islands": removed, "density_lines_per_mm": round(2 / density, 2), "fur": fur_note,
            "colors": [{"index": i, "rgb": hexcolor(c), "nearest_brother_thread": nearest_brother(c), "sewn_as": kinds.get(i, {})}
                       for i, c in enumerate(flat.palette)]}



FUR = 1000  # lab の中で「毛並みとして縫う所」を表す番号


def parse_hex(t: str) -> tuple[int, int, int]:
    try:
        v = t.lstrip("#")
        assert len(v) == 6
        return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))
    except (AssertionError, ValueError) as e:
        raise UserError("色は '#E3B23C' のように書いてください。") from e


def source_in_work(blueprint: Path, tf: dict, shape, source_image: str | None):
    """元の絵を、縫い目を作る座標に重ねる。図案づくりのときのメモがあればその位置合わせを使う。"""
    M, src = np.eye(2, 3), source_image
    note = note_path(blueprint)
    if note.is_file():
        d = json.loads(note.read_text(encoding="utf-8"))
        if not src or Path(src).expanduser().resolve() == Path(d["source"]):
            src, M = src or d["source"], np.array(d["source_to_blueprint"], float)
    if not src or not Path(src).expanduser().is_file():
        return None, None
    rgba = load_rgba(need_file(src))
    if not note.is_file():
        with_bp = load_rgba(blueprint)
        M = np.array([[with_bp.shape[1] / rgba.shape[1], 0, 0], [0, with_bp.shape[0] / rgba.shape[0], 0]])
    sc = tf["scale"]
    T = np.array([[sc, 0, tf["pad"] - tf["x0"] * sc], [0, sc, tf["pad"] - tf["y0"] * sc], [0, 0, 1]])
    A = (T @ np.vstack([M, [0, 0, 1]]))[:2]
    return cv2.warpAffine(rgba[..., :3], A.astype(np.float32), (shape[1], shape[0]), flags=cv2.INTER_AREA, borderValue=(255, 255, 255)), str(src)


def plan_fur(blueprint, flat, lab, tf, texture, source_image, fur_colors, k, sep, feather, strand, o: Opt, contrast: float = 1.2):
    if texture not in ("auto", "fur", "flat"):
        raise UserError("texture は auto / fur / flat のどれかです。")
    if texture == "flat":
        return [], None, None
    if not 1 <= k <= 8 or not 0.12 <= sep <= 1.0:
        raise UserError("fur_shades は 1〜8、fur_spacing_mm は 0.12〜1.0 で指定してください。")
    rgb, src = source_in_work(blueprint, tf, lab.shape, source_image)
    if rgb is None:
        if texture == "fur" or source_image:
            raise UserError("毛並みを読み取る元の絵が見つかりません。source_image で元の絵を指定してください。")
        return [], None, None
    n = len(flat.palette)
    touch = cv2.dilate((lab < 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    def body(ids):  # 外ふちのワッペン枠と、目の光のような小さな島は毛にしない
        m = np.isin(lab, ids)
        cnt, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
        edge = set(np.unique(cc[m & touch]).tolist())
        ok = [c for c in range(1, cnt) if c not in edge and st[c, 4] > 8 * MM * MM]
        return np.isin(cc, ok) & m
    area = np.array([body([i]).sum() for i in range(n)], float)
    P = rgb_to_lab(flat.palette)
    if fur_colors is None:
        chroma = np.hypot(P[:, 1], P[:, 2])
        main = int(np.argmax(area * (chroma > 8)))
        hue = np.degrees(np.arctan2(P[:, 2], P[:, 1]))
        diff = np.abs((hue - hue[main] + 180) % 360 - 180)
        ids = [i for i in range(n) if diff[i] < 12 and np.linalg.norm(P[i, 1:] - P[main, 1:]) < 15 and P[i, 0] > 30 and 0.4 < chroma[i] / chroma[main] < 2.2
               and area[i] > 0.4 * (lab == i).sum()]
    else:
        ids = [int(i) for i in fur_colors if 0 <= int(i) < n]
    groups = [(ids, k)]
    extra = np.zeros(lab.shape, bool)  # 口元や手先の明るい毛: 毛に囲まれた淡い色の面は毛とみなす
    if fur_colors is None:
        base_m = body(ids)
        near = cv2.dilate(base_m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        for i in range(n):
            if i in ids or P[i, 0] < 70 or chroma[i] > 1.1 * chroma[main]:
                continue
            h = np.degrees(np.arctan2(P[i, 2], P[i, 1]))
            if abs((h - hue[main] + 180) % 360 - 180) > 30:
                continue
            m = body([i])
            cnt, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
            for c in range(1, cnt):
                q = cc == c
                ring = cv2.dilate(q.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~q
                if (near & ring).sum() > 0.45 * ring.sum():
                    extra |= q
    hues = np.degrees(np.arctan2(P[:, 2], P[:, 1]))
    left = [i for i in range(n) if i not in ids and np.hypot(P[i, 1], P[i, 2]) > 30]
    while left:  # リボンのような中くらいの面も、しわの濃淡と向きを 3 段で拾う
        g = [i for i in left if abs((hues[i] - hues[left[0]] + 180) % 360 - 180) < 16]
        left = [i for i in left if i not in g]
        size = area[g].sum() / MM ** 2
        if 20 < size < 600:  # 小さめの面(舌など)は 2 段
            groups.append((g, min(3 if size > 60 else 2, k)))
    furs, notes = [], []
    taken = np.zeros(lab.shape, bool)
    ground = np.zeros(lab.shape, bool)
    for i in range(n):
        if i not in ids and area[i] > 60 * MM * MM and not any(i in g for g, _ in groups):
            ground |= lab == i
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(o.overlap * MM) + 1,) * 2)
    for g, kk in groups:
        m = body(g) & ~taken
        if furs:  # ほおのハートのような小さな形は、きれいなサテンで縫う
            cnt, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
            m = np.isin(cc, [c for c in range(1, cnt) if st[c, 4] > 20 * MM * MM])
        if not furs:
            m |= extra
        if m.sum() < 20 * MM * MM:
            continue
        main_fur = not furs
        sew = fill_small_holes(m, o.fill_under * MM * MM)
        sew |= cv2.dilate(m.astype(np.uint8), ker).astype(bool) & (lab >= 0) & ~ground & ~taken
        dark = np.isin(lab, dark_ids(flat.palette))
        thin = dark & ~cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((21, 21), np.uint8)).astype(bool)
        sew |= dark & cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)  # 目や鼻のきわにすき間を作らない
        sew |= thin & cv2.dilate(m.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)  # 口の線の下も毛で埋める
        fu = furmod.plan(rgb, m, sew, kk, sep if main_fur else max(sep, 0.85 * o.density), ground, feather if main_fur else 0.3, strand if main_fur else 0.0,
                         crisp=0.5, contrast=contrast if main_fur else 1.45, folds=not main_fur)
        fu.region = m
        fu.base_angle = 0.0 if main_fur else 90.0
        taken |= m
        furs.append(fu)
        notes.append({"blueprint_colors": sorted(set(g) | set(np.unique(lab[m & extra]).tolist())), "thread_colors": [hexcolor(c) for c in fu.palette], "source": src})
    return furs, notes or None, src


def glints(rgb: np.ndarray, dark: np.ndarray, regs: list[Region], ids, min_len: float) -> list[np.ndarray]:
    """目や鼻の小さな光。元の絵の黒い所にある明るい点を拾い、短い 1 針の重ね縫いにする。"""
    inner = np.zeros(dark.shape, bool)
    for r in regs:
        if r.color in ids and r.kind != "line":
            inner |= cv2.erode(r.mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    other = cv2.dilate((~dark).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)  # 図案にある光とは重ねない
    L = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), (0, 0), 0.8) / 2.55
    hit = (L > 45) & inner & ~other
    hit = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnt, cc, st, cen = cv2.connectedComponentsWithStats(hit, connectivity=8)
    out = []
    for c in sorted(range(1, cnt), key=lambda c: -st[c, 4])[:6]:
        ys, xs = np.nonzero(cc == c)
        if len(xs) < 14:
            continue
        P = np.stack([xs, ys], 1).astype(float)
        w, v = np.linalg.eigh(np.cov(P.T))
        d = v[:, 1]
        t = (P - cen[c]) @ d
        half = float(np.clip((np.percentile(t, 97) - np.percentile(t, 3)) / 2, (min_len + 0.1) * MM / 2, 1.3 * MM))
        a, b = cen[c] - d * half, cen[c] + d * half
        o = np.array([-d[1], d[0]]) * 1.2
        out.append(np.array([a, b, a + o, b + o]))
    return out


def edge_lines(lab: np.ndarray, regs: list[Region]) -> list[np.ndarray]:
    """ワッペン枠の内と外のきわに入れる細い線。"""
    touch = cv2.dilate((lab < 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rim = max((r for r in regs if (r.mask & touch).any()), key=lambda r: (r.mask & touch).sum(), default=None)
    if rim is None:
        return []
    out = []
    ring = max((c for c in rim.columns if c["closed"]), key=lambda c: len(c["C"]), default=None) if rim.kind == "satin" else None
    if ring is not None:  # サテンのふちの点をそのまま使うと、線とサテンの間にすき間ができない
        for side in ("L", "R"):
            e, c = ring[side], ring["C"]
            u = (c - e) / (np.linalg.norm(c - e, axis=1, keepdims=True) + 1e-9)
            out.append(resample(smooth_path((e + u * 0.2)[:-1], 2.0, True, 2.0), 1.3 * MM))
        return out
    solid = cv2.morphologyEx(rim.mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    solid = cv2.dilate(solid, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(solid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for c in sorted(cs, key=len, reverse=True)[:2]:
        if len(c) < 200:
            continue
        p = smooth_path(c[:, 0].astype(float), 9.0, True, 1.3 * MM)
        out.append(p)
    return out


def _tie(s: np.ndarray) -> list:
    """縫い始め・終わりの返し縫い (0.6mm)。"""
    d = s[1] - s[0]
    L = np.linalg.norm(d)
    if L < 1e-6:
        return []
    q = s[0] + d / L * min(6.0, L)
    return [s[0], q, s[0]]


def split_thin(mask: np.ndarray) -> list[np.ndarray]:
    """鼻と口の線のように、太い所と細い線がつながった形を分ける。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    thick = cv2.dilate(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k), np.ones((3, 3), np.uint8)).astype(bool) & mask
    if not thick.any():
        return [mask]
    thin = mask & ~thick
    thick = cv2.GaussianBlur(cv2.morphologyEx(thick.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 7 if thick.sum() > 900 else 1.5) > 0.5  # 目や鼻の丸みをなめらかに
    out = []
    for m, least in ((thick, 100), (thin, 30)):
        cnt, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        out += [cc == c for c in range(1, cnt) if st[c, 4] >= least]
    return out or [mask]


def fill_small_holes(mask: np.ndarray, max_px: float) -> np.ndarray:
    """小さな上物(目の光など)の下は抜かずに埋めておく。"""
    H, W = mask.shape
    cnt, cc, st, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    out = mask.copy()
    for c in range(1, cnt):
        x, y, w, h, a = st[c]
        if a <= min(max_px, mask.sum() * 0.6) and x > 0 and y > 0 and x + w < W and y + h < H:
            out |= cc == c
    return out


def _underlap(order: list[Region], o: Opt):
    """先に縫う面を、後から縫う色の下へ少しもぐらせて、すき間が開かないようにする。"""
    later = np.full(order[0].mask.shape, -1, np.int32)
    for i, r in enumerate(order):
        later[r.mask] = i
    fur_at = next((i for i, r in enumerate(order) if r.color == FUR), 0)
    for i, r in enumerate(order):
        if r.kind != "satin":
            disc = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(mm * MM)) + 1,) * 2)
            grow = lambda mm: cv2.dilate(r.mask.astype(np.uint8), disc(mm)).astype(bool) & (later > i)
            add = grow(o.overlap if i >= fur_at else 0.25)
            if i < fur_at:  # 毛の下になる地は深めに、枠のサテンの下は糸が重なりすぎないよう浅めに
                add |= grow(min(o.overlap, 0.5)) & np.isin(later, [j for j, q in enumerate(order) if q.color == FUR])
            r.mask = r.mask | add


def _color_order(regs: list[Region]) -> list[Region]:
    """重なりの上下を守りながら、糸替えが少なくなる順に並べる。

    上下が決まっているのは「ほかの色に囲まれた小さい部分」と「面のふちに乗るサテン」だけで、
    となり合うだけの色はどちらが先でもよいことにする。
    """
    k = np.ones((5, 5), np.uint8)
    n = len(regs)
    pre: list[set] = [set() for _ in range(n)]
    bodies = [r.mask.astype(np.uint8) for r in regs]
    for j in range(n):
        ring = cv2.dilate(bodies[j], k).astype(bool) & ~regs[j].mask
        total = max(1, ring.sum())
        for i in range(n):
            if regs[i].color == regs[j].color:
                continue
            over = (regs[i].mask & regs[j].mask).any() and regs[i].area > regs[j].area  # 穴を埋めた上に乗る
            touch = (ring & regs[i].mask).sum() / total
            nested = touch > 0.55 and regs[j].area < regs[i].area
            edge = regs[j].kind == "satin" and regs[i].kind != "satin" and touch > 0.25
            if over or nested or edge:
                pre[j].add(i)
    for j in range(n):  # 互いに「上」になったら、小さいほうを上にする
        for i in list(pre[j]):
            if j in pre[i]:
                (pre[j] if regs[i].area < regs[j].area else pre[i]).discard(i if regs[i].area < regs[j].area else j)
    cen = [np.array(np.nonzero(r.mask)[::-1]).mean(1) for r in regs]

    def sweep(c, done):
        got = set()
        while m := {i for i in range(n) if i not in done and i not in got and regs[i].color == c and pre[i] <= done | got}:
            got |= m
        return got

    left, out, done, pos = set(range(n)), [], set(), None
    while left:
        cand = {c: sweep(c, done) for c in {regs[i].color for i in left}}
        if not any(cand.values()):  # 三つ巴で決まらないときは、大きいものから縫う
            i = max(left, key=lambda i: regs[i].area)
            cand = {regs[i].color: {i}}
        def score(c):
            rest = sum(1 for i in left - cand[c] if regs[i].color == c)
            return (rest == 0, sum(regs[i].area for i in cand[c]))
        c = max((c for c in cand if cand[c]), key=score)
        block = set(cand[c])
        while block:
            i = min((i for i in block if not (pre[i] & block)), default=min(block),
                    key=lambda i: 0 if pos is None else np.linalg.norm(cen[i] - pos))
            out.append(regs[i])
            pos = cen[i]
            block.discard(i)
            done.add(i)
            left.discard(i)
    return out


def sidecar(pes: Path) -> Path:
    return pes.with_suffix(".pes.json")


# ---- 読み戻し ----------------------------------------------------------------

def segments(pat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """縫い目を線分 (x0,y0,x1,y1)[0.1mm] と色番号、針落ち点に直す。飛び・糸切りは含まない。"""
    seg, col, pen = [], [], []
    c, prev, down = 0, None, False
    for x, y, cmd in pat.stitches:
        k = cmd & pe.COMMAND_MASK
        if k == pe.STITCH:
            if prev is not None and down:
                seg.append((*prev, x, y))
                col.append(c)
            pen.append((x, y))
            prev, down = (x, y), True
        elif k == pe.JUMP:
            prev, down = (x, y), True  # 飛んだ先が次の縫い始め
        elif k in (pe.TRIM,):
            down = False
        elif k in (pe.COLOR_CHANGE, pe.STOP):
            c += 1
            down = False
    return np.array(seg, float).reshape(-1, 4), np.array(col, int), np.array(pen, float).reshape(-1, 2)


def read_pes(path: Path):
    try:
        pat = pe.read(str(path))
    except Exception as e:
        raise UserError(f"PES を読めませんでした: {path} ({e})") from e
    if pat is None or not pat.stitches:
        raise UserError(f"PES に縫い目がありません: {path}")
    return pat


def inspect(path: Path) -> dict:
    pat = read_pes(path)
    seg, col, pen = segments(pat)
    L = np.linalg.norm(seg[:, 2:] - seg[:, :2], axis=1) / 10
    b = [pen[:, 0].min(), pen[:, 1].min(), pen[:, 0].max(), pen[:, 1].max()]
    n = len(pen)
    trims = sum(1 for s in pat.stitches if s[2] & pe.COMMAND_MASK == pe.TRIM)
    return {"size_mm": [round(float(b[2] - b[0]) / 10, 1), round(float(b[3] - b[1]) / 10, 1)], "stitches": n,
            "color_blocks": int(col.max()) + 1, "threads_used": len({t.color for t in pat.threadlist}), "trims": trims,
            "thread_length_m": round(float(L.sum()) / 1000, 1), "max_stitch_mm": round(float(L.max()), 1),
            "median_stitch_mm": round(float(np.median(L)), 2), "estimated_minutes": int(round(n / 600 + trims * 0.12 + float(col.max())))}
