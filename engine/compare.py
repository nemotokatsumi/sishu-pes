"""正解図案と PES の見比べ。数字は PES の縫い目そのものから計算する。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import UserError, background_mask, hexcolor, load_flat, load_rgba, rgb_to_lab
from . import fur as furmod
from .render import MARGIN_MM, colors_of, widths
from .stitch import parse_hex, read_pes, segments, sidecar, source_in_work

FONTS = ["/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
         "/System/Library/Fonts/Hiragino Sans GB.ttc", "C:/Windows/Fonts/meiryo.ttc",
         "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
# 糸団子の目安。標準の密度 5.0 本/mm なら1層で糸 5mm/mm2。2層と下縫いまでを目安にする（細い糸は 40 番の太さに直して数える）
MAX_THREAD_PER_MM2 = 11.0
MAX_NEEDLE_PER_MM2 = 9.0


def font(size: int):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size), True
        except OSError:
            pass
    return ImageFont.load_default(size), False


def sewn_map(pat, M: np.ndarray, size: tuple[int, int], px_per_mm: float, wid: np.ndarray) -> np.ndarray:
    """一番上に見える糸の色番号（縫っていない所は -1）。"""
    seg, col, _ = segments(pat)
    out = np.full((size[1], size[0]), -1, np.int32)
    P = seg.reshape(-1, 2) @ M[:, :2].T + M[:, 2]
    P = np.rint(P * 16).astype(np.int32).reshape(-1, 2, 2)
    t = np.maximum(1, np.rint(wid * px_per_mm)).astype(int)
    for i in range(len(P)):
        cv2.line(out, tuple(P[i, 0].tolist()), tuple(P[i, 1].tolist()), int(col[i]), int(t[i]), cv2.LINE_8, 4)
    return out


def density(pat, wid: np.ndarray) -> tuple[list[dict], dict]:
    seg, _, pen = segments(pat)
    mn = np.minimum(pen.min(0), 0) - 20
    G = 5  # 0.5mm 格子
    W, H = ((pen.max(0) - mn) / G).astype(int) + 6
    d = np.linalg.norm(seg[:, 2:] - seg[:, :2], axis=1)
    k = np.maximum(1, np.ceil(d / 2)).astype(int)  # 0.2mm ごとに刻む
    idx = np.repeat(np.arange(len(seg)), k)
    t = (np.concatenate([np.arange(q) for q in k]) + 0.5) / k[idx]
    q = seg[idx, :2] + (seg[idx, 2:] - seg[idx, :2]) * t[:, None]
    c = ((q - mn) / G).astype(int)
    L = np.zeros((H, W), np.float32)
    np.add.at(L, (c[:, 1], c[:, 0]), (d / k / 10 * wid / 0.4)[idx])
    N = np.zeros((H, W), np.float32)
    c = ((pen - mn) / G).astype(int)
    np.add.at(N, (c[:, 1], c[:, 0]), 1)
    box = lambda a: cv2.blur(a, (3, 3), borderType=cv2.BORDER_CONSTANT) * 4  # 1.5mm 角の平均を 1mm2 あたりに
    L, N = box(L), box(N)
    bad = (L > MAX_THREAD_PER_MM2) | (N > MAX_NEEDLE_PER_MM2)
    cnt, cc, st, cen = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=8)
    spots = []
    for i in range(1, cnt):
        m = cc == i
        x, y = (cen[i] + 0.5) * G + mn
        spots.append({"pes_xy": [float(x), float(y)], "area_mm2": round(st[i, 4] * 0.25, 2),
                      "thread_mm_per_mm2": round(float(L[m].max()), 1), "needle_per_mm2": round(float(N[m].max()), 1)})
    spots.sort(key=lambda s: -max(s["thread_mm_per_mm2"] / MAX_THREAD_PER_MM2, s["needle_per_mm2"] / MAX_NEEDLE_PER_MM2))
    on = L > 0.5
    return spots, {"thread_mm_per_mm2_median": round(float(np.median(L[on])), 1),
                   "thread_mm_per_mm2_max": round(float(L.max()), 1), "needle_per_mm2_max": round(float(N.max()), 1)}


def compare(blueprint: Path, preview: Path, out: Path, pes_path: Path | None = None, max_colors: int = 15) -> dict:
    with Image.open(preview) as im:
        meta = dict(getattr(im, "text", {}) or {})
        prev = im.convert("RGB")
    pes = pes_path or (Path(meta["pes_path"]) if meta.get("pes_path") else None)
    if pes is None or not pes.is_file():
        raise UserError("プレビューの元になった PES が見つかりません。render_pes_preview で作った PNG をそのまま渡すか、"
                        "pes_path で PES の場所を指定してください。")
    pat = read_pes(pes)
    _, col, pen = segments(pat)
    side = json.loads(sidecar(pes).read_text(encoding="utf-8")) if sidecar(pes).is_file() else None
    f = load_flat(blueprint, side["max_colors"] if side else max_colors)
    ys, xs = np.nonzero(f.labels >= 0)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    if side:  # 作ったときの位置と大きさをそのまま使う（ずれをごまかさない）
        tf = side["transform"]
        sc, ox, oy = tf["scale"], tf["pad"] - tf["x0"] * tf["scale"], tf["pad"] - tf["y0"] * tf["scale"]
        bx, by = side["bounds_work_px"][:2]
        W, H = side["work_size"]
        shift = np.array([bx, by]) - pen.min(0)
    else:  # 他のソフトの PES は外枠を合わせて比べる
        w, h = pen.max(0) - pen.min(0)
        sc = min(w / (x1 - x0), h / (y1 - y0))
        ox, oy = 20 - x0 * sc, 20 - y0 * sc
        W, H = int((x1 - x0) * sc) + 40, int((y1 - y0) * sc) + 40
        shift = np.array([20 + (x1 - x0) * sc / 2, 20 + (y1 - y0) * sc / 2]) - (pen.max(0) + pen.min(0)) / 2
    U = 2  # 0.05mm の細かさで判定
    M = np.array([[U, 0, shift[0] * U], [0, U, shift[1] * U]], float)
    T = np.array([[sc * U, 0, ox * U], [0, sc * U, oy * U]], np.float32)
    size = (W * U, H * U)
    want = cv2.warpAffine((f.labels + 1).astype(np.float32), T, size, flags=cv2.INTER_NEAREST).astype(int) - 1
    wid = widths(pes, colors_of(pat, col))
    top = sewn_map(pat, M, size, 10 * U, wid)
    th = colors_of(pat, np.arange(int(col.max()) + 1))
    D = np.linalg.norm(rgb_to_lab(th)[:, None] - rgb_to_lab(f.palette)[None], axis=-1)
    near = np.append(D.argmin(1), -1)
    got = near[top]
    fur, srcview = None, None
    if side and side.get("fur"):  # 毛並みの面は濃淡の糸で縫うので、図案では 1 つの色とみなし、質は元の絵と比べる
        rgb, _ = source_in_work(blueprint, side["transform"], (H, W), side["fur"][0]["source"])
        for g in side["fur"]:
            hues = np.array([parse_hex(c) for c in g["thread_colors"]])
            mine = np.isin(top, [i for i, t in enumerate(th) if (np.abs(hues - t).max(1) == 0).any()])
            region = np.isin(want, g["blueprint_colors"])
            got = np.where(mine & region, want, got)
        if rgb is not None:
            fur = fur_match(pat, side, rgb, top, th, M, U, np.isin(want, side["fur"][0]["blueprint_colors"]))
            srcview = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
    A, B = want >= 0, got >= 0
    miss, wrong, spill = A & ~B, A & B & (got != want), ~A & B
    k3 = np.ones((3 * 2 * U + 1,) * 2, np.uint8)
    cols = []
    for i, c in enumerate(f.palette):
        m = want == i
        if not m.any():
            continue
        g = got == i
        # 0.3mm までのずれを許したとき、その色がちゃんと見えている割合
        tol = (m & cv2.dilate(g.astype(np.uint8), k3).astype(bool)).sum() / m.sum()
        cols.append({"index": i, "rgb": hexcolor(c), "area_percent": round(m.sum() / A.sum() * 100, 1),
                     "coverage_percent": round((m & g).sum() / m.sum() * 100, 1),
                     "coverage_within_0.3mm_percent": round(tol * 100, 1),
                     "not_sewn_percent": round((m & ~B).sum() / m.sum() * 100, 1),
                     "covered_by_other_color_percent": round((m & B & ~g).sum() / m.sum() * 100, 1)})
    spots, dens = density(pat, wid)
    for s in spots:
        x, y = (np.array(s["pes_xy"]) + shift)
        s["mm_from_top_left"] = [round((x - 20) / 10, 1), round((y - 20) / 10, 1)]
        s["pes_xy"] = [round(v) for v in s["pes_xy"]]
    # 大きな塗り残し・色ずれの場所
    bad = cv2.morphologyEx((miss | wrong).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3 * U + 1,) * 2, np.uint8))
    cnt, _, st, cen = cv2.connectedComponentsWithStats(bad)
    big = sorted(((st[i, 4] / (100 * U * U), cen[i]) for i in range(1, cnt)), key=lambda t: -t[0])
    gaps = [{"mm_from_top_left": [round((c[0] / U - 20) / 10, 1), round((c[1] / U - 20) / 10, 1)], "area_mm2": round(a, 2),
             "kind": "塗り残し" if miss[int(c[1]), int(c[0])] else "色ずれ"} for a, c in big[:8] if a >= 0.3]

    # 図案にあるのに、ほとんど見えなくなった形（目の光など、小さくても大事なもの）
    lost = []
    for i, c in enumerate(f.palette):
        cnt, cc, st, cen = cv2.connectedComponentsWithStats((want == i).astype(np.uint8), connectivity=8)
        for j in range(1, cnt):
            a = st[j, 4] / (100 * U * U)
            if a < 0.8:
                continue
            x, y, w, h = st[j, :4]
            m = np.pad((cc[y:y + h, x:x + w] == j).astype(np.uint8), 1)
            if 2 * cv2.distanceTransform(m, cv2.DIST_L2, 5).max() / (10 * U) < 1.0:  # 細すぎて、もともと縫えない形
                continue
            seen = float((got[cc == j] == i).mean())
            if seen < 0.3:
                lost.append({"color": hexcolor(c), "area_mm2": round(a, 1), "visible_percent": round(seen * 100),
                             "mm_from_top_left": [round((cen[j][k] / U - 20) / 10, 1) for k in (0, 1)]})
    _picture(out, f, want, got, miss, wrong, spill, prev, meta, spots, M, W, H, U, sc, pen, shift, srcview)
    return {"output_diff_png": str(out), "pes_path": str(pes), "silhouette_iou": round((A & B).sum() / (A | B).sum(), 4),
            "color_match_percent": round((want[A] == got[A]).mean() * 100, 1),
            "not_sewn_percent": round(miss.sum() / A.sum() * 100, 1), "wrong_color_percent": round(wrong.sum() / A.sum() * 100, 1),
            "outside_percent": round(spill.sum() / A.sum() * 100, 1), "color_coverage": cols,
            "lost_shapes": lost[:20], "largest_errors": gaps, **({"fur_match": fur} if fur else {}), "over_density_count": len(spots), "over_density_spots": spots[:20], "density": dens,
            "density_limits": {"thread_mm_per_mm2": MAX_THREAD_PER_MM2, "needle_per_mm2": MAX_NEEDLE_PER_MM2,
                               "note": "目安の値です。生地・糸・接着芯で変わるので試し縫いで確かめてください。"},
            "aligned_by": "作成時の位置" if side else "外枠合わせ（このツール以外で作った PES）"}


def fur_match(pat, side, rgb, top, th, M, U, where) -> dict:
    """毛並みが元の絵にどれだけ近いか: 糸の向きと、濃淡。"""
    g = side["fur"][0]
    pal = np.array([parse_hex(c) for c in g["thread_colors"]])
    is_fur = np.array([(np.abs(pal - t).max(1) == 0).any() for t in th])
    t2 = top[::U, ::U][:rgb.shape[0], :rgb.shape[1]]
    m = np.isin(t2, np.nonzero(is_fur)[0]) & where[::U, ::U][:rgb.shape[0], :rgb.shape[1]]
    theta, conf = furmod.orientation(rgb, m)
    seg, col, _ = segments(pat)
    P = (seg.reshape(-1, 2) @ M[:, :2].T + M[:, 2]).reshape(-1, 2, 2) / U
    d = P[:, 1] - P[:, 0]
    L = np.linalg.norm(d, axis=1)
    c = np.clip(P.mean(1).astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1])
    # 一番上に見えている毛の針目だけを数える
    ok = is_fur[np.minimum(col, len(is_fur) - 1)] & (L > 6) & (t2[c[:, 1], c[:, 0]] == col) & (conf[c[:, 1], c[:, 0]] > 0.25)
    diff = np.abs((np.arctan2(d[:, 1], d[:, 0]) - theta[c[:, 1], c[:, 0]] + np.pi / 2) % np.pi - np.pi / 2)[ok]
    if not len(diff):
        return {}
    a = furmod.tone(rgb, m, 8.0)[m]
    b = furmod.tone(th[np.maximum(t2, 0)].astype(np.uint8), m, 8.0)[m]
    return {"direction_error_deg_mean": round(float(np.degrees(np.average(diff, weights=L[ok]))), 1),
            "direction_within_20deg_percent": round(float(np.average(diff < np.radians(20), weights=L[ok]) * 100), 1),
            "shade_correlation": round(float(np.corrcoef(a[:, 0], b[:, 0])[0, 1]), 2),
            "mean_color_difference": round(float(np.linalg.norm(a - b, axis=1).mean()), 1),
            "note": "向きは 0 に近いほど、濃淡の相関は 1 に近いほど元の絵に近い。毛並みに見えるかは必ず絵を見て判断すること。"}


def _picture(out, f, want, got, miss, wrong, spill, prev, meta, spots, M, W, H, U, sc, pen, shift, srcview=None):
    h = 900
    z = h / (H * U)
    w = int(round(W * U * z))
    pal = np.vstack([f.palette, [[255, 255, 255]]]).astype(np.uint8)
    fit = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    one = pal[want].copy()
    yy, xx = np.mgrid[:want.shape[0], :want.shape[1]]
    chk = np.where(((xx // 24 + yy // 24) % 2)[..., None], 255, 238).astype(np.uint8)
    one = np.where((want < 0)[..., None], chk, one)
    # プレビューは図案と同じ位置・大きさに合わせて置く
    ppm = float(meta.get("px_per_mm", 0)) or prev.width / ((pen[:, 0].max() - pen[:, 0].min()) / 10 + 2 * MARGIN_MM)
    k = 10 * U / ppm
    o = (pen.min(0) - MARGIN_MM * 10 + shift) * U
    p = np.array(prev)
    p = cv2.GaussianBlur(p, (0, 0), 0.5)
    two = cv2.warpAffine(p, np.array([[k, 0, o[0]], [0, k, o[1]]], np.float32), (W * U, H * U), flags=cv2.INTER_AREA,
                         borderValue=(236, 233, 226))
    g = cv2.cvtColor(pal[want], cv2.COLOR_RGB2GRAY)
    three = np.repeat((g * 0.35 + 160).clip(0, 255).astype(np.uint8)[..., None], 3, 2)
    three[want < 0] = 255
    three[spill] = (90, 150, 235)
    three[wrong] = (255, 120, 60)
    three[miss] = (225, 0, 20)
    fo, ja = font(26)
    fs, _ = font(19)
    T = (["① 正解図案", "② PESプレビュー", "③ 差分"] if ja else ["1 Blueprint", "2 PES preview", "3 Difference"])
    panels = [one, two, three]
    if srcview is not None:  # 毛並みを見比べるため、元の絵も左に並べる
        panels, T = [srcview] + panels, ["元の絵" if ja else "Source"] + T
    n = len(panels)
    sub = ("赤=塗れていない  オレンジ=色ずれ  青=はみ出し  紫の丸=糸が密すぎる所" if ja
           else "red=not sewn orange=wrong colour blue=outside purple=too dense")
    can = Image.new("RGB", ((w + 20) * n + 20, h + 110), "white")
    dr = ImageDraw.Draw(can)
    for i, a in enumerate(panels):
        im = Image.fromarray(fit(a))
        if i == n - 1:
            d2 = ImageDraw.Draw(im)
            for s in spots:
                q = (np.array(s["pes_xy"]) + shift) * U * z
                r = 9 + 3 * min(6, s["area_mm2"])
                d2.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], outline=(130, 0, 200), width=4)
        x = 20 + i * (w + 20)
        can.paste(im, (x, 60))
        dr.text((x + 4, 18), T[i], fill="black", font=fo)
    dr.text((20 + (n - 1) * (w + 20) - max(0, int(dr.textlength(sub, font=fs)) - w), h + 72), sub, fill=(60, 60, 60), font=fs)
    can.save(out)
