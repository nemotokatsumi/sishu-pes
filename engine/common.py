"""色の扱い・画像の読み書き・図案(ラベル画像)の共通処理。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PX_PER_MM = 10  # 作業用の解像度 (1px = 0.1mm。PES の最小単位と同じ)


class UserError(Exception):
    """利用者にそのまま見せてよい、直し方つきのエラー。"""


def resolve(path: str) -> Path:
    return Path(path).expanduser().resolve()


def need_file(path: str) -> Path:
    p = resolve(path)
    if not p.is_file():
        raise UserError(f"ファイルが見つかりません: {p}")
    return p


def out_path(path: str, suffix: str) -> Path:
    p = resolve(path)
    if p.suffix.lower() != suffix:
        p = p.with_suffix(suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_rgba(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as im:
            return np.array(im.convert("RGBA"))
    except Exception as e:
        raise UserError(f"画像として開けませんでした: {path} ({e})") from e


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(...,3) uint8 → CIE Lab (float)。色の近さは Lab の距離で測る。"""
    a = np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(np.asarray(rgb).shape)


def hexcolor(rgb) -> str:
    return "#%02X%02X%02X" % tuple(int(v) for v in rgb)


@dataclass
class Flat:
    """平らな図案。labels は -1 が「縫わない」、0..n-1 が palette の番号。"""
    labels: np.ndarray
    palette: np.ndarray  # (n,3) uint8


def background_mask(rgba: np.ndarray, tol: float = 9.0) -> np.ndarray:
    """縫わない背景。透明ならそれを、なければ外周とつながった同色の部分を背景とみなす。"""
    alpha = rgba[..., 3]
    if (alpha < 128).mean() > 0.002:
        return alpha < 128
    rgb = rgba[..., :3]
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    med = np.median(edge, axis=0)
    near = np.linalg.norm(rgb_to_lab(rgb) - rgb_to_lab(med[None].astype(np.uint8))[0], axis=-1) < tol
    edge_near = np.concatenate([near[0], near[-1], near[:, 0], near[:, -1]]).mean()
    if edge_near < 0.6:  # 外周が一色でない = 全面を縫う図案
        return np.zeros(near.shape, bool)
    _, cc = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
    ids = np.unique(np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))
    return np.isin(cc, ids[ids > 0])


def quantize(rgba: np.ndarray, max_colors: int, bg: np.ndarray | None = None) -> Flat:
    """背景以外を max_colors 色以下にまとめる。

    面積の大きい似た色から順に統合するので、目や舌のような小さくても目立つ色が残りやすい。
    """
    bg = background_mask(rgba) if bg is None else bg
    fg = ~bg
    if fg.sum() < 50:
        raise UserError("図案の中に縫う部分が見つかりません（全部が背景と判定されました）。")
    exact, inv = np.unique(rgba[..., :3][fg], axis=0, return_inverse=True)
    if len(exact) <= max_colors:  # もう平らな図案なら、そのままの色を使う
        labels = np.full(bg.shape, -1, np.int32)
        labels[fg] = inv.reshape(-1)
        return _by_area(labels, exact.astype(np.uint8))
    # 色みの違いを明るさの違いより重く見る（黄色いリボンと薄茶の毛を分けるため）
    lab = rgb_to_lab(rgba[..., :3]) * np.array([1, 1.7, 1.7], np.float32)
    pts = lab[fg].astype(np.float32)
    rng = np.random.default_rng(0)
    sample = pts[rng.choice(len(pts), min(len(pts), 60000), replace=False)]
    k = int(min(32, max(max_colors * 3, 16), len(np.unique(sample.round(1), axis=0))))
    if k > 1:
        cv2.setRNGSeed(1)
        _, _, centers = cv2.kmeans(sample, k, None, (3, 40, 0.3), 2, cv2.KMEANS_PP_CENTERS)
    else:
        centers = sample[:1]
    lab_near = _nearest(pts, centers)
    n = np.bincount(lab_near, minlength=len(centers)).astype(float)
    cen = [c.astype(float) for c in centers]
    groups = [[i] for i in range(len(cen))]
    keep = [i for i in range(len(cen)) if n[i] > 0]
    cen, groups, n = [cen[i] for i in keep], [groups[i] for i in keep], [n[i] for i in keep]
    total = sum(n)
    while len(cen) > 1:
        c = np.array(cen)
        w = np.array(n) / total
        d = np.linalg.norm(c[:, None] - c[None], axis=-1)
        size = (w[:, None] * w[None] / (w[:, None] + w[None])) ** 0.18
        cost = d * size + np.eye(len(c)) * 1e9
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        if len(cen) <= max_colors and d[i, j] > 6:
            break
        i, j = min(i, j), max(i, j)
        cen[i] = (cen[i] * n[i] + cen[j] * n[j]) / (n[i] + n[j])
        n[i] += n[j]
        groups[i] += groups[j]
        del cen[j], groups[j], n[j]
    lut = np.zeros(len(centers), int)
    for gi, g in enumerate(groups):
        lut[g] = gi
    fg_lab = lut[lab_near]
    labels = np.full(bg.shape, -1, np.int32)
    labels[fg] = fg_lab
    rgb = rgba[..., :3]
    pal = np.array([np.median(rgb[labels == i], axis=0) for i in range(len(groups))]).astype(np.uint8)
    return _by_area(labels, pal)


def _by_area(labels: np.ndarray, pal: np.ndarray) -> Flat:
    """色番号を面積の大きい順にそろえる（ツールをまたいでも同じ番号になる）。"""
    n = np.bincount(labels[labels >= 0], minlength=len(pal))
    order = np.argsort(-n, kind="stable")
    lut = np.full(len(pal) + 1, -1)
    lut[order] = np.arange(len(pal))
    return Flat(lut[labels].astype(np.int32), pal[order])


def _nearest(pts: np.ndarray, centers: np.ndarray) -> np.ndarray:
    out = np.empty(len(pts), np.int64)
    for s in range(0, len(pts), 200000):
        d = ((pts[s:s + 200000, None] - centers[None]) ** 2).sum(-1)
        out[s:s + 200000] = d.argmin(1)
    return out


def smooth_labels(labels: np.ndarray, n: int, sigma: float) -> np.ndarray:
    """境目のギザギザとゴマ粒を消す（色ごとにぼかして一番強い色を採用）。"""
    best = cv2.GaussianBlur((labels < 0).astype(np.float32), (0, 0), sigma)
    out = np.full(labels.shape, -1, np.int32)
    for i in range(n):
        s = cv2.GaussianBlur((labels == i).astype(np.float32), (0, 0), sigma)
        m = s > best
        best[m] = s[m]
        out[m] = i
    return out


def absorb_small(labels: np.ndarray, n: int, min_px: float) -> tuple[np.ndarray, int]:
    """小さすぎて縫えない島を、まわりで一番多い色に吸収する。"""
    labels = labels.copy()
    removed = 0
    k = np.ones((3, 3), np.uint8)
    for i in range(-1, n):
        cnt, cc, st, _ = cv2.connectedComponentsWithStats((labels == i).astype(np.uint8), connectivity=4)
        for c in range(1, cnt):
            if st[c, 4] >= min_px:
                continue
            x, y, w, h = st[c, :4]
            sl = np.s_[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1]
            m = (cc[sl] == c)
            ring = cv2.dilate(m.astype(np.uint8), k).astype(bool) & ~m
            if not ring.any():
                continue
            v, q = np.unique(labels[sl][ring], return_counts=True)
            labels[sl][m] = v[q.argmax()]
            removed += 1
    return labels, removed


def drop_slivers(lab: np.ndarray, n: int, width: float, keep_ids=()) -> np.ndarray:
    """縫えない細さの部分を、まわりの色に置きかえる。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(width)) | 1),) * 2)
    keep = np.zeros(lab.shape, bool)
    for i in range(-1, n):
        keep |= cv2.morphologyEx((lab == i).astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool) & (lab == i)
        if i in keep_ids:  # 口の線のような濃い細線は残す
            keep |= lab == i
    if keep.all():
        return lab
    _, idx = cv2.distanceTransformWithLabels((~keep).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx[keep]] = lab[keep]
    out = lut[idx]
    # 角の丸まりは元に戻す（細い部分だけを置きかえる）
    changed = (out != lab).astype(np.uint8)
    cnt, cc, st, _ = cv2.connectedComponentsWithStats(changed, connectivity=4)
    small = np.isin(cc, np.nonzero(st[:, 4] < width * width * 1.5)[0]) & (cc > 0)
    return np.where(small, lab, out)


def absorb_thin(lab: np.ndarray, n: int, width: float, keep_ids=()) -> np.ndarray:
    """どこも width より細い島(縁取りの切れはし・毛の細い斑点)を、いちばん長く接する色に吸収する。"""
    lab = lab.copy()
    k = np.ones((3, 3), np.uint8)
    for i in range(n):
        if i in keep_ids:
            continue
        cnt, cc, st, _ = cv2.connectedComponentsWithStats((lab == i).astype(np.uint8), connectivity=4)
        for c in range(1, cnt):
            x, y, w, h = st[c, :4]
            sl = np.s_[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1]
            m = np.pad(cc[sl] == c, 1)
            if 2 * cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).max() >= width:
                continue
            m = m[1:-1, 1:-1]
            around = lab[sl][cv2.dilate(m.astype(np.uint8), k).astype(bool) & ~m]
            around = around[around >= 0]
            if len(around):
                v, q = np.unique(around, return_counts=True)
                lab[sl][m] = v[q.argmax()]
    return lab


def absorb_fringe(lab: np.ndarray, n: int, width: float) -> np.ndarray:
    """外側のふちに残った細い縁取り(影やにじみの跡)を、内側の色に吸収する。"""
    lab = lab.copy()
    k = np.ones((3, 3), np.uint8)
    for i in range(n):
        cnt, cc, st, _ = cv2.connectedComponentsWithStats((lab == i).astype(np.uint8), connectivity=4)
        for c in range(1, cnt):
            m = cc == c
            ring = cv2.dilate(m.astype(np.uint8), k).astype(bool) & ~m
            around = lab[ring]
            if (around < 0).mean() < 0.15 or (around >= 0).sum() == 0:
                continue
            if 2 * cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).max() > width:
                continue
            v, q = np.unique(around[around >= 0], return_counts=True)
            lab[m] = v[q.argmax()]
    return lab


def dark_ids(palette: np.ndarray) -> tuple[int, ...]:
    return tuple(int(i) for i in np.nonzero(rgb_to_lab(palette)[:, 0] < 32)[0])


def note_path(png: Path) -> Path:
    """図案といっしょに置くメモ（元の絵の場所と重ね方）。"""
    return png.with_name(png.name + ".json")


def flat_to_rgba(f: Flat) -> np.ndarray:
    out = np.zeros(f.labels.shape + (4,), np.uint8)
    for i, c in enumerate(f.palette):
        out[f.labels == i] = [*c, 255]
    return out


def load_flat(path: Path, max_colors: int) -> Flat:
    return quantize(load_rgba(path), max_colors)


class Meter:
    """どこまで進んだかの物差し。画面の残り時間に使うだけで、できあがりには関わらない。

    量の単位は、基準の機械での秒。パソコンごとの速さは画面(app.js)のほうで掛ける。
    """

    def __init__(self):
        self.done, self.total, self.out = 0.0, 0.0, None

    def begin(self, total: float):
        self.done, self.total = 0.0, total
        self._say()

    def rest(self, units: float):
        """残りの量が分かったので、全体を直す。"""
        self.total = self.done + units
        self._say()

    def step(self, units: float):
        self.done += units
        self._say()

    def reach(self, done: float):
        self.done = max(self.done, done)
        self._say()

    def _say(self):
        if self.out:
            self.out(float(self.done), float(max(self.total, self.done)))


meter = Meter()
