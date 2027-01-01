"""領域に名前(目・鼻・毛・耳…)を付け、縫う部品の並びに組み立てる。

labels: {領域の番号: {"kind": ..., "color": 省略可, "flow": [[x,y],...] 省略可}}
名前の付け方は 3 通り: guess()(決まりごと)、ai.py(AI)、画面での直し。どれも同じ形なので、混ぜて使える。
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from . import dogface as d
from .common import UserError, rgb_to_lab
from .geometry import skeleton_paths, smooth_path
from .regions import Picture, comps, disc, fill, morph, nearest_fill, width_of

KINDS = {  # 画面に出す名前
    "fur": "毛（鼻から外へ）", "ear": "たれ耳", "paw": "前足", "eye": "目", "nose": "鼻", "glint": "光", "mouth": "口",
    "cheek": "ほお", "tongue": "舌", "bow": "リボン", "line": "細い線", "flat": "平らな面", "skip": "縫わない",
}
FUR = ("fur", "ear", "paw")
FIXED = ("line", "mouth", "glint", "skip")  # 縫い方(サテン・畳縫い)と角度を選べないもの
BLACK, WHITE = "#17130F", "#FFFFFF"


def is_color(v) -> bool:
    return isinstance(v, str) and len(v) == 7 and v[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in v[1:])


def clean_labels(asked: dict, ids: set) -> dict:
    """画面や AI から来た指定を、使える値だけにする。"""
    out = {}
    for k, v in list(asked.items())[:600]:
        if not str(k).isdigit() or int(k) not in ids or not isinstance(v, dict) or v.get("kind") not in KINDS:
            continue
        q = {"kind": v["kind"]}
        if is_color(v.get("color")):
            q["color"] = v["color"].upper()
        f = v.get("flow")
        if isinstance(f, list) and 2 <= len(f) <= 200:
            f = np.array([[float(a), float(b)] for a, b in f])
            if np.isfinite(f).all() and np.linalg.norm(f[-1] - f[0]) > 20:
                q["flow"] = np.clip(f, -200, 3000).tolist()
        if v.get("stitch") in ("satin", "tatami") and v["kind"] not in FIXED:
            q["stitch"] = v["stitch"]
            a = v.get("angle")
            if isinstance(a, (int, float)) and np.isfinite(a):
                q["angle"] = float(-a % 180)  # 画面の角度は左回り(45 = 右上がり)、縫うほうは y が下向きなので逆
        out[int(k)] = q
    return out


def lab_of(hexc: str) -> np.ndarray:
    return rgb_to_lab(np.array([[int(hexc[i:i + 2], 16) for i in (1, 3, 5)]], np.uint8))[0]


# ---- 決まりごとで名前を付ける -------------------------------------------------

def solid(r) -> float:
    x0, y0, x1, y1 = r.box
    cs, _ = cv2.findContours(fill(r.mask[y0:y1, x0:x1]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)
    return cv2.contourArea(c) / max(1.0, cv2.contourArea(cv2.convexHull(c)))


def find_face(R, w, A):
    """黒い丸から、左右の目と鼻を選ぶ。"""
    dark = [r for r in R if not r.line and lab_of(r.color)[0] < 34 and (0.022 * w) ** 2 < r.area < 0.06 * A]
    light = [r for r in R if lab_of(r.color)[0] > 70 and r.area < 0.006 * A]
    def badness(r):  # 目らしさ: 丸い、中に白い光がある
        x0, y0, x1, y1 = r.box
        sparkle = any(x0 < q.c[0] < x1 and y0 < q.c[1] < y1 for q in light)
        return 6 * max(0, 0.95 - solid(r)) + abs(np.log((x1 - x0) / (y1 - y0))) - (1.2 if sparkle else 0)
    bad = {r.id: badness(r) for r in dark}
    best = None
    for a in dark:
        for b in dark:
            dx, dy = b.c[0] - a.c[0], b.c[1] - a.c[1]
            if not 0.1 * w < dx < 0.7 * w or abs(dy) > 0.18 * dx:
                continue
            for n in dark:
                if n is a or n is b:
                    continue
                mx, my = n.c[0] - (a.c[0] + b.c[0]) / 2, n.c[1] - (a.c[1] + b.c[1]) / 2
                if abs(mx) > 0.2 * dx or not 0.05 * dx < my < 1.1 * dx:
                    continue
                s = abs(np.log(a.area / b.area)) + 3 * abs(dy) / dx + 3 * abs(mx) / dx - 0.3 * np.log(a.area + b.area) + bad[a.id] + bad[b.id]
                if best is None or s < best[0]:
                    best = (s, a, b, n)
    return best[1:] if best else None


def guess(pic: Picture) -> tuple[dict, list[str]]:
    R, w, A = pic.regions, pic.w, float(pic.body.sum())
    kind, notes = {r.id: ("line" if r.line else "fur") for r in R}, []
    y = np.nonzero(pic.body.any(1))[0]
    top, bottom = float(y[0]), float(y[-1])
    h = bottom - top
    face = find_face(R, w, A)
    if not face:
        notes.append("目と鼻を見つけられませんでした。画面で、目と鼻を選んでください。")
        return {i: {"kind": k} for i, k in kind.items()}, notes
    eL, eR, nose = face
    kind[eL.id] = kind[eR.id] = "eye"
    kind[nose.id] = "nose"
    nx, ny = nose.c
    span, eye_y = eR.c[0] - eL.c[0], (eL.c[1] + eR.c[1]) / 2
    holes = {}
    for e in face:  # 光や鼻の穴でふちが欠けていても、丸い形の中とみなす
        cs, _ = cv2.findContours(e.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        holes[e.id] = cv2.dilate(cv2.fillConvexPoly(np.zeros(e.mask.shape, np.uint8), cv2.convexHull(np.vstack(cs)), 1), disc(0.004 * w)).astype(bool)
    main = max((r for r in R if kind[r.id] == "fur"), key=lambda r: r.area)
    fur_lab = [lab_of(r.color) for r in R if kind[r.id] == "fur" and r.area > 0.05 * A]
    for r in R:
        if kind[r.id] in ("eye", "nose"):
            continue
        L, a, b = lab_of(r.color)
        chroma, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a))
        x, yy = r.c
        inside = next((e for e in face if (r.mask & holes[e.id]).sum() > 0.7 * r.area), None)
        if inside is not None:
            kind[r.id] = "glint" if L > 55 else "eye" if inside is not nose else "nose"
            continue
        pink = -60 < hue < 40 and chroma > 14 and L > 42
        if yy > ny and abs(x - nx) < 0.62 * span and yy - ny < 0.95 * span:
            if L < 45 and chroma < 45 and r.area < 0.012 * A and yy - ny < 0.62 * span:
                kind[r.id] = "mouth"
                continue
            if pink and r.area < 0.05 * A and abs(x - nx) < 0.12 * span and not r.line and yy - ny < 0.72 * span:
                kind[r.id] = "tongue"
                continue
        near = min((np.linalg.norm(np.array([L, a, b]) - f) for f in fur_lab), default=99)
        x0, y0, x1, y1 = r.box
        if yy > ny + 0.45 * span and abs(x - nx) < 0.62 * span and (chroma > 45 or near > 28) and L > 20 and chroma > 15 and (y1 - y0) < 0.35 * h and r.area < 0.12 * A and (near > 14 or hue > 82) and not (pink and yy - ny < 0.72 * span and r.area < 0.012 * A):
            kind[r.id] = "bow"
            continue
        if pink and not r.line and r.area < 0.03 * A and yy > eye_y - 0.1 * span and abs(x - nx) > 0.4 * span and L > 60:
            kind[r.id] = "cheek"
            continue
        if r.line:
            continue
        pair = lambda q: q is not r and not q.line and abs((q.c[0] + x) / 2 - nx) < 0.05 * w and abs(q.c[1] - yy) < 0.05 * h and 0.6 < q.area / r.area < 1.6
        if yy > bottom - 0.3 * h and y1 > bottom - 0.08 * h and abs(x - nx) > 0.13 * w and 0.015 * A < r.area < 0.1 * A and 0.6 < (x1 - x0) / (y1 - y0) < 2.2 and solid(r) > 0.845 and any(pair(q) for q in R):
            kind[r.id] = "paw"
            continue
        inner = x1 if x < nx else x0  # 顔に近いほうの端
        side = min(x0 - 24, pic.body.shape[1] - 24 - x1) < 0.06 * w and abs(inner - nx) > 0.22 * w
        if side and (y1 - y0) > 0.3 * h and (y1 - y0) > 1.15 * (x1 - x0) and top + 0.12 * h < yy and y0 < eye_y and y1 > ny - 0.02 * h and r.area > 0.03 * A and any(pair(q) for q in R):
            kind[r.id] = "ear"
    # 口につながる黒い線、リボンの影
    bows = [r for r in R if kind[r.id] == "bow"]
    for r in R:  # くびれで切れたリボンの片側
        if not r.line and kind[r.id] in ("fur", "cheek", "tongue") and any(q.color == r.color and abs((q.c[0] + r.c[0]) / 2 - nx) < 0.04 * w and abs(q.c[1] - r.c[1]) < 0.05 * h for q in bows):
            kind[r.id] = "bow"
    bows = [r for r in R if kind[r.id] == "bow"]
    if bows:
        m = morph(np.any([r.mask for r in bows], 0), cv2.MORPH_CLOSE, 0.02 * w)
        m = cv2.dilate(fill(m).astype(np.uint8), disc(3)).astype(bool)
        for r in R:
            if kind[r.id] in ("fur", "line") and (r.mask & m).sum() > 0.7 * r.area:
                kind[r.id] = "bow"
    if not any(k == "mouth" for k in kind.values()):
        notes.append("口の線が見つかりませんでした。")
    return {i: {"kind": k} for i, k in kind.items()}, notes


# ---- 縫う部品に組み立てる -----------------------------------------------------

def build(pic: Picture, labels: dict, tune: dict | None = None) -> dict:
    """dogface.sew が読む設定(spec)を返す。"""
    tune = {"grow_mm": 0.45, "eye_ring": "auto", **(tune or {})}
    R, w = {r.id: r for r in pic.regions}, pic.w
    lab = {int(k): v for k, v in labels.items()}
    K = {i: lab.get(i, {}).get("kind", "fur") for i in R}
    color = {i: (lab.get(i, {}).get("color") or R[i].color).upper() for i in R}
    of = lambda *ks: [R[i] for i in R if K[i] in ks]
    union = lambda rs: np.any([r.mask for r in rs], 0) if rs else np.zeros(pic.body.shape, bool)
    eyes, noses = of("eye"), of("nose")
    if noses:
        nose_m = fill(union(noses))
        yx = np.nonzero(nose_m)
        O = np.array([(yx[1].min() + yx[1].max()) / 2, (yx[0].min() + yx[0].max()) / 2])
    else:
        yx = np.nonzero(pic.body)
        O = np.array([yx[1].mean(), yx[0].mean() + 0.05 * w])
    U, PX = 1250 / max(pic.body.shape[1] - 48, pic.body.shape[0] - 48), max(pic.body.shape[1] - 48, pic.body.shape[0] - 48) / 70.0
    at = lambda q: np.round((np.asarray(q, float) - O) * U, 1).tolist()

    def polys(m, sg=1.6, least=160):
        g = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), sg) > 0.5).astype(np.uint8)
        cs, h = cv2.findContours(g, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        P, C = [], []
        for q, e in zip(cs, h[0] if h is not None else []):
            if cv2.contourArea(q) >= least:
                (P if e[3] < 0 else C).append(at(smooth_path(q[:, 0].astype(float), 1.5, True, 3.0)))
        return P, C

    parts = []

    def own(i, angle=90.0, own="base"):
        """この領域に、画面で選んだ縫い方と角度。選んでいなければ空。"""
        v = lab.get(i, {})
        return {"how": "satin" if v["stitch"] == "satin" else "fill", "angle": v.get("angle", angle), "own": own} if v.get("stitch") else {}

    def first(rs):
        """まとめて縫う部品では、選んであるもののうち、いちばん大きい領域の指定を使う。"""
        return next((own(r.id, own="top") for r in sorted(rs, key=lambda r: -r.area) if own(r.id)), {})

    def add(name, col, how, m=None, ids=(), **k):
        p, c = polys(m) if m is not None else ([], [])
        if m is not None and not p:
            return
        parts.append({"name": name, "color": col, "how": how, "poly": p, **({"cut": c} if c else {}), **k})

    # 毛: 目・口・リボンなどをどけて、まわりの毛で埋める
    furs = of(*FUR)
    if not furs and not of("flat", "bow"):
        raise UserError("縫うところがありません。毛や目などの部品を選んでください。")
    layer = np.full(pic.body.shape, -1, np.int32)
    group: dict = {}  # 同じ色・同じ流れのものは 1 つの部品にする
    for r in furs:
        flow = lab.get(r.id, {}).get("flow")
        key = (color[r.id], K[r.id], r.id if K[r.id] != "fur" or flow or own(r.id) else -1)
        g = group.setdefault(key, len(group))
        layer[r.mask] = g
    skip = union(of("skip")) | (~pic.body)
    line_m = union(of("line"))
    feature = pic.body & (layer < 0) & ~skip
    big = fill(union(of("bow", "flat"))) if of("bow", "flat") else np.zeros_like(skip)
    layer = nearest_fill(layer, feature) if furs else layer
    layer[skip] = -1
    keys = {g: k for k, g in group.items()}
    size = {g: int((layer == g).sum()) for g in keys}
    holds = lambda g: 1 if noses and (cv2.dilate(nose_m.astype(np.uint8), disc(0.02 * w)).astype(bool) & (layer == g)).sum() > 0.4 * (cv2.dilate(nose_m.astype(np.uint8), disc(0.02 * w)).sum()) else 0
    rank = lambda g: ({"fur": 0, "ear": 1, "paw": 2}[keys[g][1]] + (3 if holds(g) and size[g] < 0.45 * pic.body.sum() else 0), -size[g])
    order = sorted(keys, key=rank)
    same = {}
    for n, g in enumerate(order):
        m = (layer == g) & ~big
        later = np.isin(layer, order[n + 1:]) | big
        col, k, rid = keys[g]
        small, mine = [], own(rid)
        for q in comps(m, 200):
            if width_of(q) < 1.15 * PX and (mine or k == "fur" and not lab.get(rid, {}).get("flow")):
                small.append(q)  # 細すぎて毛の面にできない所は、線で縫う
        for q in small:
            m = m & ~q
        grown = m | (cv2.dilate(m.astype(np.uint8), disc(tune["grow_mm"] * PX)).astype(bool) & later & pic.body)
        flow = lab.get(rid, {}).get("flow") if rid >= 0 else None
        if m.any():
            if mine:
                add({"fur": "毛", "ear": "耳", "paw": "前足"}[k], col, m=grown, **mine)
            elif k == "fur" and flow is None:
                add("毛", col, "radial", grown)
            else:
                if flow:
                    flow = smooth_path(np.asarray(flow, float), 3, False, 12.0)
                guides = [flow] if flow is not None else ear_flow(m, O) if k == "ear" else paw_flow(m)
                add({"fur": "毛", "ear": "耳", "paw": "前足"}[k], col, "flow", grown, guides=[at(q) for q in guides])
        for q in small:
            same.setdefault(col, []).append(q)
    for col, ms in same.items():
        strokes(parts, "毛の線", col, ms, at, PX, w)
    for r in of("flat"):
        add("平らな面", color[r.id], m=fill(r.mask), **{"how": "fill", "angle": 90, **own(r.id)})
    for r in of("cheek"):
        add("ほお", color[r.id], m=fill(r.mask), **{"how": "satin", **own(r.id, own="top")})
    t = of("tongue")
    if t:
        add("舌", color[max(t, key=lambda r: r.area).id], m=fill(morph(union(t), cv2.MORPH_CLOSE, 0.006 * w)), **{"how": "fill", **first(t)})
    b = of("bow")
    if b:
        ribbon(add, union(b), b, color, w, own, tune["grow_mm"] * PX)
    lines: dict = {}
    for r in sorted(of("line"), key=lambda r: -r.area):  # 近い色の線は 1 本にまとめる
        c = next((h for h in lines if np.linalg.norm(lab_of(h) - lab_of(color[r.id])) < 16), color[r.id])
        lines[c] = lines.get(c, np.zeros_like(r.mask)) | r.mask
    for col, m in lines.items():
        strokes(parts, "細い線", col, comps(morph(m, cv2.MORPH_CLOSE, 3), 60), at, PX, w)
    m = of("mouth")
    if m:
        whole = union(m)
        if noses:  # 鼻の下から始まる線は、鼻の中まで伸ばして切れ目をなくす
            whole = morph(whole, cv2.MORPH_CLOSE, 0.005 * w)
        strokes(parts, "口", color[max(m, key=lambda r: r.area).id], [whole], at, PX, w, most=0.2)
    for r in eyes:
        cs, _ = cv2.findContours(r.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        e = morph(fill(r.mask), cv2.MORPH_OPEN, 0.32 * width_of(fill(r.mask)))
        if not e.any():
            e = fill(r.mask)
        cs, _ = cv2.findContours(e.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        e = cv2.fillConvexPoly(np.zeros(e.shape, np.uint8), cv2.convexHull(np.vstack(cs)), 1).astype(bool)
        if e.sum() < 4 * (0.5 * PX) ** 2:
            continue
        add("目", BLACK if lab_of(color[r.id])[0] < 12 else color[r.id], m=e, **{"how": "satin", **own(r.id, own="top")})
        r._eye = e
    if noses:
        nose_m = morph(nose_m, cv2.MORPH_CLOSE, 0.012 * w)
        nm = nose_m if not of("glint") else fill(nose_m | (union(of("glint")) & cv2.dilate(nose_m.astype(np.uint8), disc(4)).astype(bool)))
        c = color[max(noses, key=lambda r: r.area).id]
        add("鼻", BLACK if lab_of(c)[0] < 12 else c, m=nm, **{"how": "satin", **first(noses)})
    g = of("glint")
    if g:
        ps = []
        for r in g:
            p, _ = polys(widen(r.mask, 1.35 * PX if any((r.mask & fill(e.mask)).any() for e in eyes) else 0.9 * PX), 1.2, 60)
            ps += p
        parts.append({"name": "光", "color": WHITE, "how": "satin", "poly": ps})
    # 目のまわりの毛が暗いときは、目が沈まないよう、白い点線を入れる
    rings = []
    for r in eyes:
        e = getattr(r, "_eye", None)
        if e is None:
            continue
        rim = cv2.dilate(e.astype(np.uint8), disc(0.014 * w)).astype(bool) & ~cv2.dilate(e.astype(np.uint8), disc(3)).astype(bool) & (layer >= 0)
        dark = np.percentile([lab_of(keys[v][0])[0] for v in layer[rim][::7]], 35) if rim.any() else 99
        if tune["eye_ring"] is True or (tune["eye_ring"] == "auto" and dark < 45):
            cs, _ = cv2.findContours(cv2.erode(e.astype(np.uint8), disc(0.45 * PX)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                q = smooth_path(max(cs, key=len)[:, 0].astype(float), 4, True, 4)
                rings.append(at(np.vstack([q, q[:4]])))
    if rings:
        parts.append({"name": "目のまわりの点線", "color": WHITE, "how": "run", "line": rings, "widths": [[0.0]]})
    merge_threads(parts, tune.get("merge", 5.0))
    parts = fewer_changes(parts)
    spec = d.parse({}, None)
    spec["trace"] = {"list": parts}
    return spec


def fewer_changes(parts):
    """間の部品と重ならないものは、同じ糸の続きへ前倒しして、糸替えを減らす。"""
    def m(p):
        a = np.zeros((420, 420), np.uint8)
        q = lambda v: np.rint((np.asarray(v, float) + 1000) * 0.21).astype(np.int32)
        for v in p.get("poly", []):
            cv2.fillPoly(a, [q(v)], 1)
        for v in p.get("line", []):
            cv2.polylines(a, [q(v)], False, 1, 4)
        return a > 0
    out: list = []
    for p in parts:
        me = m(p)
        for i in range(len(out) - 1, -1, -1):
            if out[i][0]["color"] == p["color"]:
                out.insert(i + 1, (p, me))
                break
            if (out[i][1] & me).any():
                out.append((p, me))
                break
        else:
            out.append((p, me))
    return [p for p, _ in out]


def merge_threads(parts, near):
    """ほとんど同じ色は同じ糸にする。続けて縫えるので糸替えが減る。"""
    seen: list = []
    for p in parts:
        c = lab_of(p["color"])
        if c[0] < 16 and np.hypot(c[1], c[2]) < 12:
            p["color"] = BLACK
            c = lab_of(BLACK)
        for h in seen:
            if np.linalg.norm(lab_of(h) - c) < near:
                p["color"] = h
                break
        else:
            seen.append(p["color"])


def widen(m, least):
    w = width_of(m)
    return m if w >= least else cv2.dilate(m.astype(np.uint8), disc((least - w) / 2)).astype(bool)


def strokes(parts, name, col, masks, at, PX, w, most=0.3):
    """細い形を、真ん中の線に直して三度縫いにする。太さは絵に合わせる。"""
    by: dict = {}
    for m in masks:
        y, x = np.nonzero(m)
        y0, x0 = max(y.min() - 3, 0), max(x.min() - 3, 0)
        s = m[y0:y.max() + 4, x0:x.max() + 4]
        z = 2  # 半分の大きさで十分。細線化が速くなる
        q = cv2.resize(s.astype(np.float32), None, fx=1 / z, fy=1 / z, interpolation=cv2.INTER_AREA) > 0.45
        q = np.pad(q, 2)
        dist = cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5)
        for p, closed, _ in skeleton_paths(q, dist):
            if len(p) * z < 0.012 * w:
                continue
            wd = 2 * z * float(np.median(dist[p[:, 1].astype(int), p[:, 0].astype(int)])) / PX
            sp = round(float(np.clip((wd - 0.4) / 2, 0, most)), 2)
            by.setdefault(round(sp / 0.06) * 0.06, []).append(at(smooth_path((p - 2) * z + [x0, y0], 5, False, 3.0)))
    for sp, ls in sorted(by.items()):
        parts.append({"name": name, "color": col, "how": "line", "line": ls, "widths": [[round(sp, 2)]]})


def row_edges(m):
    y = np.nonzero(m.any(1))[0]
    a = np.array([np.nonzero(m[r])[0][[0, -1]] for r in y], float)
    k = max(5, len(y) // 12) | 1
    f = lambda v: np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, "valid")
    return y.astype(float), f(a[:, 0]), f(a[:, 1])


def ear_flow(m, O):
    """たれ耳: 付け根(顔に近い上の端)から毛先へ。左右のふちの形にそって流す。"""
    m = max(comps(morph(m, cv2.MORPH_OPEN, 6)) or [m], key=np.sum)
    y, a, b = row_edges(m)
    s = np.linspace(0, len(y) - 1, 14).astype(int)
    return [np.stack([a[s] + (b[s] - a[s]) * t, y[s]], 1) for t in (0.06, 0.3, 0.55, 0.8, 0.94)]


def paw_flow(m):
    m = max(comps(m), key=np.sum)
    y, x = np.nonzero(m)
    return [np.array([(v, y.min()), (v, y.max())], float) for v in np.linspace(x.min(), x.max(), 5)]


def ribbon(add, m, rs, color, w, own=lambda i: {}, grow=0.0):
    """リボン: 左右の羽と結び目に分ける。影は細い線かサテンで重ねる。"""
    main = max(rs, key=lambda r: r.area)
    m = morph(fill(morph(m, cv2.MORPH_CLOSE, 0.012 * w)), cv2.MORPH_OPEN, 0.004 * w)
    x = np.nonzero(m.any(0))[0]
    x0, x1 = x[0], x[-1]
    W, h = x1 - x0, m.sum(0).astype(float)
    mid = slice(int(x0 + 0.38 * W), int(x0 + 0.62 * W))
    v = np.convolve(np.pad(h[mid], 7, mode="edge"), np.ones(15) / 15, "valid")
    c = int(np.median(np.nonzero(v <= v.min() * 1.25)[0])) + mid.start
    half = 0.105 * W
    col = np.arange(m.shape[1])
    knot = m & (np.abs(col - c) < half)
    shade = [r for r in rs if r is not main and r.area > 0.02 * m.sum() and np.linalg.norm(lab_of(color[r.id]) - lab_of(color[main.id])) > 7]
    face = [r for r in rs if not any(r is q for q in shade)]

    def lay(name, q, **k):
        """縫い方を選んだ領域だけ、別の部品に分けて縫う。"""
        if not any(own(r.id) and (r.mask & q).any() for r in face):
            add(name, color[main.id], m=q, **k)
            return
        at, rest = np.full(q.shape, -1, np.int32), 1 << 20
        for r in face:
            at[r.mask & q] = r.id if own(r.id) else rest
        at = nearest_fill(at, q & (at < 0))
        ids = sorted({int(v) for v in np.unique(at[q])} - {-1}, key=lambda v: (v != rest, v))
        for n, v in enumerate(ids):
            p = q & (at == v)
            p |= cv2.dilate(p.astype(np.uint8), disc(grow)).astype(bool) & q & np.isin(at, ids[n + 1:])
            add(name, color[main.id] if v == rest else color[v], m=p, **{**k, **({} if v == rest else own(v))})

    for side, ang in ((col < c - half - 4, -6), (col > c + half + 4, 6)):
        lay("リボン", m & side, how="fill", angle=ang)
    # 影
    for r in rs:
        if any(r is q for q in shade):
            q = r.mask & ~knot
            for v in comps(q, 250):
                if width_of(v) > 0.018 * w:
                    add("リボンの影", color[r.id], m=v, **{"how": "satin", **own(r.id)})
    lay("リボンの結び目", knot, how="satin", angle=90)


def to_json(spec) -> str:
    return json.dumps(spec, ensure_ascii=False)
