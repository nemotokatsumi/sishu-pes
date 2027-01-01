"""PES の縫い目を絵にする。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .stitch import inspect, read_pes, segments, sidecar

THREAD_MM = 0.4  # 一般的な 40 番手の糸の見た目の太さ
WIDE_RATIO, TAPER_MM, HOLE_MM = 0.8, 0.45, 0.12  # 縫った現物の写真と見比べて決めた、糸の太さ・端の細り・針穴の影
FABRIC = np.array([236, 233, 226], np.float32)
MARGIN_MM = 2.0


def colors_of(pat, col: np.ndarray) -> np.ndarray:
    th = pat.threadlist
    pal = np.array([[t.get_red(), t.get_green(), t.get_blue()] for t in th] or [[0, 0, 0]], np.uint8)
    return pal[np.minimum(col, len(pal) - 1)]


def widths(pes: Path, rgb: np.ndarray) -> np.ndarray:
    """針目ごとの糸の太さ mm。細い糸を使う色は、PES と一緒に置いたメモに書いてある。"""
    f = sidecar(pes)
    fine = json.loads(f.read_text(encoding="utf-8")).get("thread_mm") or {} if f.is_file() else {}
    out = np.full(len(rgb), THREAD_MM)
    key = rgb.astype(int) @ [65536, 256, 1]
    for c, mm in fine.items():
        out[key == int(c[1:], 16)] = mm
    return out


def render(pes: Path, png: Path, px_per_mm: int = 16) -> dict:
    pat = read_pes(pes)
    seg, col, pen = segments(pat)
    s = px_per_mm / 10
    mn, mx = pen.min(0) - MARGIN_MM * 10, pen.max(0) + MARGIN_MM * 10
    W, H = (np.ceil((mx - mn) * s)).astype(int)
    img = np.empty((H, W, 3), np.float32)
    img[:] = FABRIC
    yy, xx = np.mgrid[:H, :W]
    img -= (((xx // 5 + yy // 5) % 2) * 5)[..., None]  # 布目
    img = np.clip(img, 0, 255).astype(np.uint8)
    f = sidecar(pes)
    side = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    if side.get("fabric_outline_work_px"):  # 縫わない所に生地が見えるワッペン
        o = np.array(side["fabric_outline_work_px"]) + pen.min(0) - side["bounds_work_px"][:2]
        felt = np.zeros((H, W), np.uint8)
        cv2.fillPoly(felt, [np.rint((o - mn) * s * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        c = np.array([int(side["fabric"][i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        noise = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 14
        img[felt > 0] = np.clip(c + noise[..., None], 0, 255).astype(np.uint8)[felt > 0]
    rgb = colors_of(pat, col).astype(np.float32)
    d = seg[:, 2:] - seg[:, :2]
    ang = np.arctan2(d[:, 1], d[:, 0])
    light = 0.82 + 0.23 * np.cos(ang) ** 2  # 糸の向きで光り方が変わる。横向きの糸は明るく、縦向きは沈んで見える
    SS, SH = 2, 4  # 2 倍で描いて縮める
    big = cv2.resize(img, (W * SS, H * SS), interpolation=cv2.INTER_NEAREST)
    fix = lambda q: np.rint(q * (1 << SH)).astype(np.int32)
    A, B = (seg[:, :2] - mn) * s * SS, (seg[:, 2:] - mn) * s * SS
    wid = widths(pes, rgb) * WIDE_RATIO * px_per_mm * SS
    n = np.linalg.norm(B - A, axis=1) + 1e-9
    u = (B - A) / n[:, None]
    v = np.stack([-u[:, 1], u[:, 0]], 1)
    end = np.minimum(TAPER_MM * px_per_mm * SS, n * 0.45)  # 針の落ちる両端は糸が沈んで細くなり、となりとの間に下が少しのぞく
    hole = max(1, int(round(HOLE_MM * px_per_mm * SS)))
    E, V = end[:, None], v * wid[:, None]

    def shape(k, cut):
        c, t = u * (E * cut), u * E
        return fix(np.stack([A + c + V * k * 0.22, A + t + V * k / 2, B - t + V * k / 2, B - c + V * k * 0.22,
                             B - c - V * k * 0.22, B - t - V * k / 2, A + t - V * k / 2, A + c - V * k * 0.22], 1))
    base = rgb * light[:, None]
    tint = lambda q: np.clip(q, 0, 255).tolist()
    under, body, shine = shape(1.0, 0.1), shape(0.66, 0.6), shape(0.24, 1.1)
    c0, c1 = tint(base * 0.68), tint(base * np.where(rgb.min(1) > 225, 0.88, 0.80)[:, None])
    c2, c3 = tint(base), tint(base * 0.96 + 26)
    h0, h1 = fix(A - u * E * 0.55).tolist(), fix(A + u * E * 0.75).tolist()
    for i, thick in enumerate((n > wid).tolist()):
        cv2.line(big, h0[i], h1[i], c0[i], hole, cv2.LINE_AA, SH)
        cv2.fillConvexPoly(big, under[i], c1[i], cv2.LINE_AA, SH)
        if thick:
            cv2.fillConvexPoly(big, body[i], c2[i], cv2.LINE_AA, SH)
            cv2.fillConvexPoly(big, shine[i], c3[i], cv2.LINE_AA, SH)
    img = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    meta = PngInfo()
    meta.add_text("pes_path", str(pes))
    meta.add_text("px_per_mm", str(px_per_mm))
    Image.fromarray(img).save(png, pnginfo=meta)
    return {"output_png": str(png), "image_px": [int(W), int(H)], "px_per_mm": px_per_mm, **inspect(pes),
            "note": "画面上の絵です。生地の縮みや糸の張りは再現していません。"}
