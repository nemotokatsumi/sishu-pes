"""絵を、色のまとまり(領域)に分ける。何の部品かはここでは決めない。

手順: 背景を外す → 似た色をまとめる → つながりごとに分ける → 細い線と面を分ける。
座標はすべて「作業の絵」(犬の幅を WORK px にそろえたもの)の px。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import UserError, background_mask, hexcolor, meter, rgb_to_lab

WORK = 1400          # 犬の幅(px)。7cm なら 1mm = 20px
MAX_COLORS = 14
LINE_W = 0.013       # これより細いものは線とみなす(幅に対する比。7cm で約 0.9mm)
MIN_AREA = 0.00035   # これより小さい面は、まわりにまとめる(全体の面積に対する比)

MAX_REGIONS = 160    # これより細かく分かれる絵は、写真に近く、そのままでは縫えない
BAD_BG = "背景を分けられませんでした。背景が 1 色(白など)か、透明の絵を使ってください。"


def disc(r: float) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(round(r))) + 1,) * 2)


def morph(m: np.ndarray, how: int, r: float) -> np.ndarray:
    return cv2.morphologyEx(np.pad(m, 40).astype(np.uint8), how, disc(r))[40:-40, 40:-40].astype(bool)


def comps(m: np.ndarray, least: float = 1) -> list[np.ndarray]:
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = []
    for i in sorted(range(1, n), key=lambda i: -st[i, 4]):
        if st[i, 4] >= least:
            x, y, w, h = st[i, :4]
            q = np.zeros(m.shape, bool)
            q[y:y + h, x:x + w] = cc[y:y + h, x:x + w] == i
            out.append(q)
    return out


def fill(m: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros(m.shape, np.uint8), cs, -1, 1, -1).astype(bool)


def width_of(m: np.ndarray) -> float:
    return 2 * float(cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5).max())


@dataclass
class Region:
    id: int
    mask: np.ndarray
    color: str
    line: bool = False
    box: tuple = ()
    area: float = 0.0
    c: tuple = ()

    def measure(self):
        ys, xs = np.flatnonzero(self.mask.any(1)), np.flatnonzero(self.mask.any(0))
        x0, y0, x1, y1 = self.box = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
        m = self.mask[y0:y1, x0:x1]
        row, n = np.count_nonzero(m, 1), np.count_nonzero(m)
        self.area, self.c = float(n), (float(np.count_nonzero(m, 0) @ np.arange(x0, x1) / n), float(row @ np.arange(y0, y1) / n))
        return self


@dataclass
class Picture:
    rgb: np.ndarray
    body: np.ndarray
    regions: list = field(default_factory=list)

    @property
    def w(self) -> float:
        x = np.nonzero(self.body.any(0))[0]
        return float(x[-1] - x[0] + 1)


def palette(lab: np.ndarray, most: int) -> np.ndarray:
    """よく使われる色を拾う。平らに塗った絵は色が固まっているので、固まりの山を大きい順に取る。"""
    q = np.round(lab / 3).astype(int)
    key, inv, n = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-n)
    cen, share = [], []
    for i in order[:4000]:
        c = key[i] * 3.0
        if n[i] < 0.0004 * len(lab):
            break
        d = [np.linalg.norm((c - p) * [0.8, 1, 1]) for p in cen]
        if d and min(d) < 5:
            continue
        cen.append(c)
        if len(cen) >= 40:
            break
    cen = np.array(cen, np.float32)
    for _ in range(6):  # k-means の仕上げ(外れた色に引っぱられないよう、近い点だけで平均する)
        d = np.linalg.norm(lab[:, None] - cen[None], axis=2)
        w = d.argmin(1)
        near = d.min(1) < 9
        cen = np.array([lab[(w == i) & near].mean(0) if ((w == i) & near).any() else cen[i] for i in range(len(cen))], np.float32)
    n = np.bincount(w, minlength=len(cen)).astype(float) / len(lab)
    cen, n = list(cen), list(n)
    while len(cen) > 1:  # 似た色をまとめる。面積が小さい色ほど、先にまとめる
        a = np.array(cen)
        d = np.linalg.norm((a[:, None] - a[None]) * [0.9, 1, 1], axis=2) + np.eye(len(a)) * 1e9
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] > 6 and len(cen) <= most:
            break
        cen[i] = (cen[i] * n[i] + cen[j] * n[j]) / (n[i] + n[j] + 1e-9)
        n[i] += n[j]
        del cen[j], n[j]
    return np.array(cen, np.float32)


def nearest_fill(lab: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """hole の所を、いちばん近い外側の番号で埋める。"""
    if not hole.any() or hole.all():
        return lab
    _, idx = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(idx.max() + 1, lab.dtype)
    lut[idx[~hole]] = lab[~hole]
    return np.where(hole, lut[idx], lab)


def load(rgba: np.ndarray, colors: int = MAX_COLORS) -> Picture:
    h, w = rgba.shape[:2]
    s = min(1.0, 1600 / max(h, w))
    small = cv2.resize(rgba, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgba
    tol = 9.0
    for tol in (9.0, 4.5, 2.6):  # 白い犬は背景との差が小さいので、うまく囲めるまで厳しくする
        bg = background_mask(small, tol)
        if not bg.any():
            raise UserError(BAD_BG)
        fg = comps(morph(~bg, cv2.MORPH_OPEN, 2), 400)
        if not fg:
            continue
        b = fill(fg[0])
        pts = np.vstack([np.argwhere(q)[::9] for q in fg])
        hull = cv2.contourArea(cv2.convexHull(pts.astype(np.int32)))
        if np.count_nonzero(b) > 0.55 * hull:
            break
    else:
        raise UserError("犬の形が背景に溶けています。白い犬のときは、背景をうすい水色などの 1 色にした絵を使ってください。")
    y, x = np.nonzero(b)
    x0, y0, x1, y1 = x.min() / s, y.min() / s, (x.max() + 1) / s, (y.max() + 1) / s
    if (x1 - x0) * (y1 - y0) > 0.985 * h * w and b.mean() > 0.9:
        raise UserError(BAD_BG)
    z, pad = WORK / max(x1 - x0, y1 - y0), 24
    W, H = int((x1 - x0) * z) + 2 * pad, int((y1 - y0) * z) + 2 * pad
    M = np.array([[z, 0, pad - x0 * z], [0, z, pad - y0 * z]], np.float32)
    src = rgba.astype(np.float32)
    a = src[..., 3:] / 255
    src = np.dstack([src[..., :3] * a + 255 * (1 - a), src[..., 3]])
    if z < 1:
        src = cv2.GaussianBlur(src, (0, 0), 0.4 / z)
    big = np.clip(cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR if z < 1 else cv2.INTER_CUBIC, borderValue=(255, 255, 255, 0)), 0, 255).astype(np.uint8)
    rgb = cv2.medianBlur(big[..., :3], 7)
    bg = background_mask(np.dstack([rgb, big[..., 3]]), tol)
    body = fill(comps(~bg)[0])
    meter.reach(1.6)
    lab = rgb_to_lab(cv2.bilateralFilter(rgb, 7, 18, 5))
    # 境目のにじみは色として数えない
    g = cv2.morphologyEx(rgb_to_lab(rgb), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(-1)
    flat = body & (g < 9)
    px = lab[flat if np.count_nonzero(flat) > 0.2 * np.count_nonzero(body) else body]
    px = px[np.random.default_rng(0).permutation(len(px))[:60000]]
    meter.reach(2.5)
    cen = palette(px, colors)
    meter.reach(2.8)
    who = np.zeros(body.shape, np.int32)
    best = np.full(body.shape, 1e9, np.float32)
    for i, c in enumerate(cen):
        d = np.linalg.norm(lab - c, axis=-1)
        m = d < best
        best[m], who[m] = d[m], i
    meter.reach(3.5)
    # にじみの帯(となりの 2 色の間の色)を消す: 4px より細いところは近い色へ
    keep = np.zeros(body.shape, bool)
    for i in range(len(cen)):
        m = (who == i) & body
        keep |= morph(m, cv2.MORPH_OPEN, 2) & m
    who = nearest_fill(np.where(body, who, -1), body & ~keep)
    who[~body] = -1
    meter.reach(4.0)
    # 目の中の光など背景と同じ白も、body の内側なら色として残る
    A = np.count_nonzero(body)
    for _ in range(2):
        for i in range(len(cen)):
            n, cc, st, _ = cv2.connectedComponentsWithStats((who == i).astype(np.uint8), connectivity=4)
            for j in range(1, n):
                if st[j, 4] >= MIN_AREA * A:
                    continue
                X, Y, bw, bh = st[j, :4]
                sl = np.s_[max(Y - 2, 0):Y + bh + 2, max(X - 2, 0):X + bw + 2]
                m = cc[sl] == j
                ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
                v = who[sl][ring]
                v = v[v >= 0]
                if not len(v):
                    continue
                u, q = np.unique(v, return_counts=True)
                # 濃い線のきれはしと、黒の中の白い光は残す
                c0, c1 = cen[i], cen[u[q.argmax()]]
                if abs(c0[0] - c1[0]) > 30 and st[j, 4] > 0.3 * MIN_AREA * A:
                    continue
                if max(bw, bh) > 0.022 * W and np.linalg.norm(c0 - c1) > 9 and st[j, 4] > 90:
                    continue
                who[sl][m] = u[q.argmax()]
    pic = Picture(rgb, body)
    meter.reach(4.5)
    wpx = pic.w
    lw = LINE_W * wpx
    todo = []  # 色ごとの手間の見込み
    for i in range(len(cen)):
        st = cv2.connectedComponentsWithStats((who == i).astype(np.uint8), connectivity=8)[2][1:, 4] / A
        todo.append(0.05 + sum(0.03 + 0.13 * min(1.0, v / 0.01) + 0.6 * v for v in st if v >= 0.25 * MIN_AREA))
    meter.rest(sum(todo) + 1.1)
    for i in range(len(cen)):
        dark = cen[i][0] < 42
        for m in comps(who == i, 0.25 * MIN_AREA * A):
            color = hexcolor(np.median(rgb[m], axis=0).round())
            whole = fill(m) if np.count_nonzero(m) < 0.6 * A else m  # 目の光や口で空いた穴は、くびれとみなさない
            W = width_of(whole) if dark else width_of(m)
            if W <= lw * 1.15:
                pic.regions.append(Region(0, m, color, True))
                continue
            # 鼻につながった口のように、黒いかたまりから出ている細い所は、線として切り離す
            t = max(lw, 0.42 * W) if dark and np.count_nonzero(m) < 0.05 * A else lw
            core = morph(whole, cv2.MORPH_OPEN, t / 2)
            thin = m & ~cv2.dilate(core.astype(np.uint8), disc(3)).astype(bool)
            for q in comps(thin, 60) if dark else []:
                if _long(q, wpx):
                    m = m & ~q
                    pic.regions.append(Region(0, q, color, True))
            for q in comps(m, 0.25 * MIN_AREA * A):
                for v in [n & q for n in neck_cut(fill(q), A)] if not dark or np.count_nonzero(q) > 0.05 * A else [q]:
                    pic.regions.append(Region(0, v, color, False))
        meter.step(todo[i])
    if len(pic.regions) > MAX_REGIONS:
        raise UserError("絵が細かすぎて、縫える部品に分けられませんでした。写真や写実的な絵ではなく、色をべた塗りにした平らなイラストを使ってください。")
    for k, r in enumerate(pic.regions):
        r.id = k
        r.measure()
    meter.step(0.2)
    return pic


def neck_cut(m: np.ndarray, A: float) -> list[np.ndarray]:
    """くびれでつながった 2 つの面(たれ耳と肩、前足とほおなど)を、くびれで切る。"""
    if np.count_nonzero(m) < 0.02 * A:
        return [m]
    z = 4
    small = cv2.resize(m.astype(np.float32), None, fx=1 / z, fy=1 / z, interpolation=cv2.INTER_AREA) > 0.5
    d = cv2.distanceTransform(np.pad(small, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    least = 0.012 * A / z ** 2
    for t in np.arange(1, d.max() * 0.62, 0.7):
        seeds = [q for q in comps(d > t, 12) if (d[q].max()) > max(1.65 * t, 0.018 * np.sqrt(A) / z)]
        if len(seeds) < 2:
            continue
        lab = np.full(small.shape, -1, np.int32)
        for i, q in enumerate(seeds):
            lab[q] = i
        # くびれの線で分かれるよう、太い所から順に広げる
        for lv in np.arange(t, 0, -0.5):
            for _ in range(60):
                grow = np.full(small.shape, -1, np.int32)
                for i in range(len(seeds)):
                    g = cv2.dilate((lab == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                    grow[g & (lab < 0) & small & (d >= lv - 0.5)] = i
                if (grow < 0).all():
                    break
                lab = np.where((lab < 0) & (grow >= 0), grow, lab)
        lab = nearest_fill(lab, small & (lab < 0))
        n = np.bincount(lab[lab >= 0], minlength=len(seeds))
        if (n >= least).sum() < 2:
            continue
        big = [i for i in range(len(seeds)) if n[i] >= least]
        for i in range(len(seeds)):
            if i not in big:
                lab[lab == i] = big[0]
        up = nearest_fill(np.where(small, lab, -1), ~small | (lab < 0))
        up = cv2.resize(up.astype(np.uint8), m.shape[::-1], interpolation=cv2.INTER_NEAREST)
        out = []
        for i in big:
            out += neck_cut(m & (up == i), A) if (m & (up == i)).any() else []
        return out
    return [m]


def _long(m, w) -> bool:
    y, x = np.nonzero(m)
    return max(np.ptp(x), np.ptp(y)) > 0.022 * w


def cut(pic: Picture, cuts: list) -> Picture:
    """線で引いた所で領域を分ける。cuts: [{"id": 番号, "line": [[x,y],...]}]。新しい番号は、いまの最大の次から付く。"""
    for c in cuts:
        r = next((q for q in pic.regions if q.id == int(c["id"])), None)
        q = np.array(c["line"], np.float32)
        if r is None or len(q) < 2:
            continue
        # 端が少し足りない線でも切れるように、いちばん近いふちまで伸ばす
        for end in (0, -1):
            x, y = int(np.clip(round(float(q[end][0])), 0, r.mask.shape[1] - 1)), int(np.clip(round(float(q[end][1])), 0, r.mask.shape[0] - 1))
            if r.mask[y, x]:
                near = 90
                sl = np.s_[max(y - near, 0):y + near, max(x - near, 0):x + near]
                yy, xx = np.nonzero(~r.mask[sl])
                if len(yy):
                    k = np.hypot(yy + sl[0].start - y, xx + sl[1].start - x).argmin()
                    e = np.array([[xx[k] + sl[1].start, yy[k] + sl[0].start]], np.float32)
                    q = np.vstack([e, q]) if end == 0 else np.vstack([q, e])
        wall = cv2.polylines(np.zeros(r.mask.shape, np.uint8), [np.rint(q).astype(np.int32)], False, 1, 3)
        # いちばん大きい部分と、それ以外に分ける
        n, cc = cv2.connectedComponents((r.mask & (wall == 0)).astype(np.uint8), connectivity=4)
        size = np.bincount(cc.ravel(), minlength=n)
        ids = [i for i in range(1, n) if size[i] > 0.02 * r.area]
        if len(ids) < 2:
            continue
        lab = np.where(np.isin(cc, ids), cc, -1)
        lab = nearest_fill(lab.astype(np.int32), r.mask & (lab < 0))
        ids.sort(key=lambda i: -size[i])
        whole = r.mask
        r.mask = whole & (lab == ids[0])
        r.measure()
        for i in ids[1:]:
            pic.regions.append(Region(max(p.id for p in pic.regions) + 1, whole & (lab == i), r.color, r.line).measure())
    return pic


def settle(pic: Picture) -> Picture:
    """保存して読み直したのと同じ形にそろえる(重なった所は、番号の大きいほうのもの)。"""
    ids = np.full(pic.body.shape, -1, np.int16)
    for r in pic.regions:
        ids[r.mask] = r.id
    return Picture(pic.rgb, pic.body, _split(ids, [r.color for r in pic.regions], [r.line for r in pic.regions]))


def _split(ids, color, line) -> list:
    out = []
    for i, (c, l) in enumerate(zip(color, line)):
        m = ids == i
        if m.any():
            out.append(Region(i, m, str(c), bool(l)).measure())
    return out


def save(pic: Picture, path) -> None:
    ids = np.full(pic.body.shape, -1, np.int16)
    for r in pic.regions:
        ids[r.mask] = r.id
    np.savez_compressed(path, ids=ids, rgb=pic.rgb, body=pic.body, color=np.array([r.color for r in pic.regions]), line=np.array([r.line for r in pic.regions]))


def restore(path) -> Picture:
    with np.load(path, allow_pickle=False) as z:
        ids, pic = z["ids"], Picture(z["rgb"], z["body"])
        pic.regions = _split(ids, z["color"], z["line"])
    return pic
