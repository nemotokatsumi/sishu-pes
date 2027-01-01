"""1 枚ぶんの仕事。サーバーから別プロセスで呼ばれる: python -m engine.job analyze|sew <作業フォルダ>

作業フォルダの中身: source(送られた絵) / ask.json(指定) → regions.json, picture.jpg / preview.png, design.pes, result.json
"""
from __future__ import annotations

import json
import sys
import time
import traceback
import zlib
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import dogface, regions, stitch
from . import parts as P
from .common import UserError, hexcolor, meter
from .compare import density, widths, colors_of
from .render import render

MAX_PIXELS = 30_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS // 2  # この 2 倍で、開く前に止まる
# 縫い方の標準。試し縫いの結果で変えるときは、ここか、画面の「くわしい設定」で
SEWING = {"size_mm": 70.0, "density": 5.0, "fur_stitch_mm": 4.4, "bed_mm": 0.52, "cross_mm": 0.6, "pull_mm": 0.2,
          "grow_mm": 0.45, "merge": 5.0, "eye_ring": "auto", "fabric": "#7B7C7F", "pes_version": 6, "hoop_mm": 100}
LIMITS = {"size_mm": (30, 180), "density": (3.0, 6.5), "fur_stitch_mm": (2.0, 6.0), "bed_mm": (0.35, 1.5), "cross_mm": (0.3, 3.0),
          "pull_mm": (0.0, 0.6), "grow_mm": (0.2, 1.0), "merge": (3.0, 25.0), "hoop_mm": (60, 360)}


def settings(ask: dict) -> dict:
    s = dict(SEWING)
    for k, v in (ask or {}).items():
        if k in LIMITS:
            lo, hi = LIMITS[k]
            v = float(v)
            s[k] = float(np.clip(v, lo, hi)) if np.isfinite(v) else s[k]
        elif k == "eye_ring" and v in ("auto", True, False):
            s[k] = v
        elif k == "fabric" and P.is_color(v):
            s[k] = v.upper()
        elif k == "pes_version" and v in (1, 6):
            s[k] = v
    return s


def open_source(d: Path) -> np.ndarray:
    try:
        with Image.open(d / "source") as im:
            if im.format not in ("PNG", "JPEG", "WEBP"):
                raise UserError("PNG・JPEG・WebP の絵を選んでください。")
            if im.width * im.height > MAX_PIXELS:
                raise UserError("絵が大きすぎます。3000万画素までにしてください。")
            im = ImageOps.exif_transpose(im)
            if min(im.size) < 200:
                raise UserError("絵が小さすぎます。短い辺が 200 ピクセル以上の絵を使ってください。")
            im.thumbnail((2400, 2400))
            return np.array(im.convert("RGBA"))
    except UserError:
        raise
    except Image.DecompressionBombError as e:
        raise UserError("絵が大きすぎます。3000万画素までにしてください。") from e
    except Exception as e:
        raise UserError("絵として開けませんでした。PNG か JPEG で保存し直してください。") from e


KEEP = False  # ブラウザの中では同じ Python が動き続けるので、切り分けた絵や縫った面をメモリに取っておく
_kept: dict = {}


def forget():
    _kept.clear()
    dogface.SEWN.clear()


def picture(d: Path):
    """切り分けは 1 回だけ。2 回目からは取っておいたものを使う。"""
    if KEEP:
        src = d / "source"
        key = (str(src), zlib.crc32(src.read_bytes())) if src.is_file() else None
        if key is None or _kept.get("key") != key:
            forget()
            pic = regions.settle(regions.load(open_source(d)))
            _kept.update(key=key, pic=pic)
        pic = _kept["pic"]
        return regions.Picture(pic.rgb, pic.body, [replace(r) for r in pic.regions])
    f = d / "regions.npz"
    if not f.is_file():
        regions.save(regions.load(open_source(d)), f)
    return regions.restore(f)


def prepared(pic, ask: dict):
    """線で切った所を分けて、部品の種類を見当づける。同じ切り方なら、前の答えを使う。"""
    cuts = ask.get("cuts") or []
    key = json.dumps(cuts)
    if KEEP and _kept.get("cuts") == key:
        pic.regions = [replace(r) for r in _kept["regions"]]
    else:
        regions.cut(pic, cuts)
        _kept.update(cuts=key, regions=[replace(r) for r in pic.regions], guess=P.guess(pic))
    return deepcopy(_kept["guess"])


def sew_units(pic, labels: dict, size_mm: float) -> float:
    """部品を組み立てる前に、縫うほうの残りの量を見込む。部品がそろったら dogface が数え直す。"""
    h, w = (v - 48 for v in pic.body.shape)
    z, mm2 = dogface.scale_of(size_mm * 10 * w / max(w, h), size_mm * 10 * h / max(w, h)), (size_mm / max(w, h)) ** 2
    out = 2.8 + dogface.finish_units(z)
    for r in pic.regions:
        v = labels.get(r.id, {})
        a = r.area * mm2
        if r.line or v.get("kind") in ("line", "mouth", "glint", "skip") or a < 1.5:
            continue
        out += dogface.part_units({"fur": "radial", "ear": "flow", "paw": "flow"}.get(v.get("kind"), "fill") if not v.get("stitch") else "fill", a, z)
    return out


def outline_json(m: np.ndarray) -> list:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 1.3, True)[:, 0].tolist() for c in cs if len(c) > 2]


def describe(pic) -> list:
    return [{"id": r.id, "color": r.color, "line": r.line, "area": round(r.area / pic.body.sum(), 5), "c": [round(v) for v in r.c],
             "box": list(r.box), "poly": outline_json(r.mask)} for r in pic.regions]


def analyze(d: Path, ask: dict) -> dict:
    meter.begin(10)
    pic = picture(d)
    meter.rest(0.9)
    labels, notes = prepared(pic, ask)
    h, w = pic.body.shape
    Image.fromarray(np.where(pic.body[..., None], pic.rgb, 255).astype(np.uint8)).save(d / "picture.jpg", quality=88)
    meter.reach(meter.total)
    return {"w": w, "h": h, "regions": describe(pic), "labels": {str(k): v for k, v in labels.items()}, "notes": notes, "kinds": P.KINDS}


def sew(d: Path, ask: dict) -> dict:
    s = settings(ask.get("settings"))
    meter.begin(10)
    pic = picture(d)
    meter.step(0.1)
    labels, notes = prepared(pic, ask)
    labels.update(P.clean_labels(ask.get("labels") or {}, {r.id for r in pic.regions}))
    meter.step(0.3)
    meter.rest(sew_units(pic, labels, s["size_mm"]))
    spec = P.build(pic, labels, s)
    meter.step(2.6)
    spec["colors"]["fabric"] = s["fabric"]
    dogface.BED_MM, dogface.CROSS_MM = s["bed_mm"], s["cross_mm"]
    flat = d / "flat.png"
    dogface.draw(spec, flat, extras=False)
    meter.step(0.2)
    pes = d / "design.pes"
    rep = stitch.generate(flat, pes, 15, 2 / s["density"], 1.0, size_mm=s["size_mm"], hoop_mm=f"{s['hoop_mm']:g}x{s['hoop_mm']:g}",
                          pull_mm=s["pull_mm"], pes_version=int(s["pes_version"]), fur_stitch_mm=s["fur_stitch_mm"])
    render(pes, d / "preview.png", 16 if s["size_mm"] <= 90 else 10)
    meter.reach(meter.total - 0.1)
    pat = stitch.read_pes(pes)
    _, col, _ = stitch.segments(pat)
    spots, _ = density(pat, widths(pes, colors_of(pat, col)))
    warn = list(rep["warnings"])
    if rep.get("wide_satin_mm"):
        warn.append(f"サテンにした面のうち {len(rep['wide_satin_mm'])} か所は幅が広く、糸がいちばん長い所で約 {max(rep['wide_satin_mm']):.0f}mm になります。浮かないように、途中にも針を落としました（割りサテン）。")
    if rep["threads_used"] > 14:
        warn.append(f"糸が {rep['threads_used']} 色あります。「糸の色をまとめる」を強くすると減ります。")
    meter.reach(meter.total)
    return {"size_mm": rep["size_mm"], "stitches": rep["stitches"], "trims": rep["trims"], "threads": rep["threads_used"], "changes": rep["color_blocks"] - 1,
            "minutes": rep["estimated_minutes"], "thread_m": rep["thread_length_m"], "order": rep["sew_order"], "warnings": warn, "notes": notes,
            "dense_mm2": round(sum(q["area_mm2"] for q in spots), 1), "settings": s}


def main():
    what, d = sys.argv[1], Path(sys.argv[2])
    ask = json.loads((d / "ask.json").read_text("utf-8")) if (d / "ask.json").is_file() else {}
    t = time.time()
    try:
        out = {"ok": True, **{"analyze": analyze, "sew": sew}[what](d, ask)}
    except UserError as e:
        out = {"ok": False, "error": str(e)}
    except Exception:
        traceback.print_exc()
        out = {"ok": False, "error": "うまく作れませんでした。別の絵か、部品の直しを変えて、もう一度試してください。", "bug": True}
    out["seconds"] = round(time.time() - t, 1)
    (d / f"{what}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
