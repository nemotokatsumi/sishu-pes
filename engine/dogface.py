"""犬の顔: 同じ作風の図案を部品から描き、部品ごとに決まった縫い方で縫う。

共通なのは作風の決まり: 大きな黒目に白い光、w 形の細い口、ピンクのほお・舌、鼻から放射状に流れる毛、しまのふち、縫い方と縫う順番。
犬種ごとに変えるのは形: 目・鼻・口・ほお・舌・まゆ・足・リボンの大きさと位置と形、頭と耳の輪郭、毛の房、色。
寸法は「型の単位」(鼻の中心が原点、右が +x、下が +y。全体の幅がおよそ 1770)。左右対称なので右半分だけを書く。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import fur as furmod
from .common import PX_PER_MM as MM
from .common import UserError, background_mask, hexcolor, meter, note_path, rgb_to_lab
from .geometry import Travel, resample, smooth_path

HEAD_STAND = [(0, -545), (200, -543), (350, -525), (470, -440), (550, -320), (625, -120), (675, 60), (682, 240), (640, 385), (540, 470), (300, 500), (0, 500)]
EAR_STAND = [(180, -500), (240, -570), (310, -636), (385, -640), (440, -590), (470, -500), (492, -380), (250, -380)]
EAR_INNER = [(278, -500), (340, -540), (398, -575), (402, -490), (405, -408), (340, -450)]
MUZZLE = [(52, -150), (112, -95), (160, -15), (250, 18), (345, -8), (440, -52), (560, -40), (760, 60), (800, 330), (720, 620), (200, 640)]
SHAPE = {  # ふつうの形。犬種の設定や face の shape で、項目ごとに置きかえる
    "head": HEAD_STAND, "ear": EAR_STAND, "ear_inner": EAR_INNER, "muzzle": MUZZLE,
    "eye": {"x": 207, "y": -75, "w": 172, "h": 176, "glints": [[-21, -33, 76, 64], [43, 49, 42, 38]]},
    "nose": {"w": 144, "h": 111, "kind": "round", "glint": False},
    "mouth": {"top": 50, "peak": 78, "dip": 121, "end": 92, "w": 372},
    "cheek": {"x": 352, "y": 62, "w": 180, "h": 100, "kind": "oval"},
    "tongue": {"y": 96, "w": 208, "h": 220},
    "brow": {"x": 230, "y": -229, "w": 166, "h": 66},
    "fringe": {"head": 66, "ear": 58},  # 毛先のギザギザの長さ
    "paw": {"x": 398, "y": 358, "w": 295, "h": 250, "lines": [352, 438]},
    "bow": {"y": 534, "w": 492, "h": 204},
}
BREEDS = {  # ears: drop=たれ耳 stand=立ち耳。fluff: 毛先のギザギザ 0〜1
    "pomeranian": {"ears": "stand", "fluff": 1.0, "colors": {"fur": "#F4F1EC"}},
    "golden": {  # 犬種標準(耳は短めで目の少し上から垂れる・頭は幅広くゆるいアーチ・口まわりは太く深い・白い模様はない)に合わせた子犬の顔。
        # 口元は毛とほぼ同じ色にする。はっきり白くすると、別の犬種に見える
        "ears": "drop", "fluff": 1.0, "colors": {"fur": "#ECC282", "muzzle": "#F3D8A8", "ear": "#D59D55"},
        "shape": {
            "head": [(0, -600), (150, -590), (298, -540), (406, -440), (460, -310), (478, -160), (480, 0), (488, 130), (470, 245), (400, 350), (272, 425), (130, 455), (0, 460)],
            "ear": [(352, -396), (420, -458), (508, -448), (590, -362), (642, -232), (648, -100), (614, 10), (560, 96), (508, 132), (464, 78), (440, -30), (422, -150), (394, -268), (356, -338)],
            "muzzle": [(34, -120), (70, -85), (130, -40), (215, -5), (285, 60), (312, 150), (285, 255), (205, 340), (100, 385), (0, 394)],
            "eye": {"x": 214, "y": -112, "w": 140, "h": 148, "glints": [[-16, -27, 60, 54], [34, 40, 32, 30]]},
            "nose": {"w": 174, "h": 126, "kind": "wide", "glint": False},
            "mouth": {"top": 52, "peak": 88, "dip": 140, "end": 88, "w": 330},
            "cheek": {"x": 346, "y": 52, "w": 124, "h": 74, "kind": "oval"},
            "tongue": {"y": 106, "w": 150, "h": 136},
            "fringe": {"head": 84, "ear": 92},
            "paw": {"x": 372, "y": 330, "w": 300, "h": 240, "lines": [326, 414]},
            "bow": {"y": 470, "w": 456, "h": 214},
        }},
}
COLORS = {"fur": "#EBC78D", "ear": "", "muzzle": "", "paw": "", "brow": "", "pink": "#DE8FA3", "black": "#17130F", "nose": "",
          "bow": "#F2D21F", "border1": "#F6F0D8", "border2": "#F2D21F", "fabric": "#7B7C7F"}
SPEC = {"breed": "", "ears": "stand", "fluff": 0.6, "frame": False, "bow": False, "paws": False, "stripe_mm": 5.5}
BED_MM = 0.52  # 毛の下に、同じ色の糸で先に敷く面の間隔。生地の色を隠す
CROSS_MM = 0.6  # 縫い終わった毛の上を、流れからそれて渡ってよい長さ。長いと、向きの違う糸が目立つ
JITTER = 0.07  # 針落ちの不ぞろいさ
SEWN: dict = {}  # 縫い終わった毛の面。作り直しで同じ面が来たら使う
FLOW: dict = {}  # 最後に縫った絵の、毛の向きの地図(確認用)
STITCH_MM = 4.4  # 毛 1 針の長さ。短いと針穴が目立ち、毛がざらついて見える


@dataclass
class Part:
    name: str
    color: str
    poly: list = field(default_factory=list)   # 面の輪郭(複数可)
    line: list = field(default_factory=list)   # 線
    inside: list = field(default_factory=list) # この輪郭の中だけを使う
    how: str = "fill"                          # radial / ear / fill / satin / line / border
    angle: float = 90.0
    cut: list = field(default_factory=list)    # くり抜く輪郭
    guides: list = field(default_factory=list) # 毛の流れを決める線(付け根から毛先へ)。radial では放射の向きをその近くだけ曲げる
    widths: list = field(default_factory=list) # ribbon の線の幅(line の点ごと)
    zone: list = field(default_factory=list)   # guides をきかせる範囲(空なら全体)
    own: str = ""                              # 画面で縫い方を選んだ面。base = 上に重なる所を抜く / top = 抜かない(目・鼻・ほお・舌)


# ---- 型 ----------------------------------------------------------------------

def spline(P, n=24, closed=True) -> np.ndarray:
    P = np.asarray(P, float)
    if closed:
        P = np.vstack([P[-1:], P, P[:2]])
    else:
        P = np.vstack([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
           for a, b, c, d in zip(P[:-3], P[1:-2], P[2:-1], P[3:])]
    return np.vstack(out + ([] if closed else [P[-2:-1]]))


def ellipse(cx, cy, rx, ry, rot=0.0, n=72) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    x, y = rx * np.cos(t), ry * np.sin(t)
    return np.stack([cx + x * c - y * s, cy + x * s + y * c], 1)


def mirror(p) -> np.ndarray:
    return (np.asarray(p, float) * [-1, 1])[::-1]


def tufts(poly: np.ndarray, weight, amp: float, period: float, out_dir, rng) -> np.ndarray:
    """輪郭を、毛束の先のようなギザギザにする。weight(点)=0 の所はなめらかなまま。"""
    p = resample(np.vstack([poly, poly[:1]]), 4.0)[:-1]
    w = np.array([weight(q) for q in p])
    d = np.array([out_dir(q) for q in p], float)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    saw, t, step, high = np.zeros(len(p)), 0.0, period, 1.0
    for i in range(len(p)):
        t += 4.0 / step
        if t >= 1:
            t, step, high = 0.0, period * rng.uniform(0.75, 1.3), rng.uniform(0.6, 1.0)
        saw[i] = high * (t / 0.75 if t < 0.75 else (1 - t) / 0.25)
    return p + d * (amp * w * saw)[:, None]


def both(half) -> np.ndarray:
    """右半分の点から、左右対称の輪郭を作る。"""
    h = [tuple(p) for p in half]
    return spline(h + [(-x, y) for x, y in h[::-1] if abs(x) > 1])


def heart(cx, cy, w, h) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    x = np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 14.5
    y = np.where(y < 0, y + 0.22 * np.exp(-(x / 0.22) ** 2), y)  # 糸の太さで埋まるぶん、上のくぼみを深くする
    return np.stack([cx + x * w / 2, cy + (y + 0.12) * h / 2], 1)


def ribbon_sides(a: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.gradient(a, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.stack([-t[:, 1], t[:, 0]], 1) * (np.asarray(w)[:, None] / 2)
    return a + n, a - n


def ribbon_outline(a, w) -> np.ndarray:
    x, y = ribbon_sides(a, w)
    return np.vstack([x, y[::-1]])


def traced_parts(spec: dict) -> list[Part]:
    """イラストから写し取った部品を、縫う順に並べる。"""
    T, c, out = spec["trace"], spec["colors"], []
    if "list" in T:  # 部品と縫い方を、縫う順に細かく指定したもの
        arr = lambda v: [np.array(q, float) for q in v]
        for q in T["list"]:
            p = Part(**{**q, **{k: arr(q.get(k, [])) for k in ("poly", "line", "inside", "cut", "guides", "zone")}})
            p.widths = arr(q.get("widths", []))
            if p.how == "ribbon":
                p.poly = [ribbon_outline(a, w) for a, w in zip(p.line, p.widths)]
            out.append(p)
        return out
    P = lambda key: [(q["color"], np.array(q.get("poly") or q.get("line"), float)) for q in T[key]]

    def add(name, key, **kw):
        for color in dict.fromkeys(q["color"] for q in T[key]):
            out.append(Part(name, color, [p for h, p in P(key) if h == color], **kw))

    head = [p for _, p in P("fur")]
    add("毛", "fur", how="radial")
    add("毛の色分け", "patch", how="radial", inside=head)
    add("耳", "ear", how="ear", inside=head)
    add("耳の内側・ほお", "pink", how="satin", angle=90)
    add("舌", "tongue", angle=90)
    add("まゆ", "brow", how="satin", angle=90)
    add("目", "eye", how="satin", angle=90)
    add("鼻", "nose", how="satin", angle=90)
    if T["line"]:
        out.append(Part("口の線", T["nose"][0]["color"], line=[p for _, p in P("line")], how="line"))
    add("目の光", "glint", how="satin", angle=90)
    if spec["frame"]:
        k = next((j for j, p in enumerate(out) if p.name == "目の光"), len(out) - 1)
        out.insert(k + 1, Part("ふち1", c["border1"], how="border"))
        out.append(Part("ふち2", c["border2"], how="border"))
    return out


def same_dark(T: dict) -> None:
    """目・鼻・口の黒は、同じ糸にそろえる(茶色い鼻などはそのまま)。"""
    q = T["eye"] + T["nose"]
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
    for v in q:
        if np.linalg.norm(rgb(v["color"]) - rgb(q[0]["color"])) < 45:
            v["color"] = q[0]["color"]
    for key in ("pink", "tongue", "ear", "patch"):
        for v in T[key]:
            for u in T["pink"] + T["tongue"] + T["ear"] + T["patch"]:
                if np.linalg.norm(rgb(v["color"]) - rgb(u["color"])) < 28:
                    v["color"] = u["color"]
                    break


def build(spec: dict) -> list[Part]:
    """縫う順に並んだ部品。"""
    if spec.get("trace"):
        return traced_parts(spec)
    c, S = spec["colors"], spec["shape"]
    rng = np.random.default_rng(7)
    fluff = float(spec["fluff"])
    drop = spec["ears"] == "drop"
    away = lambda q: q
    head = both(S["head"])
    low, far = head[:, 1].max(), np.abs(head[:, 0]).max()
    side = lambda q: float(np.clip((abs(q[0]) - 0.56 * far) / 120, 0, 1) * np.clip((q[1] + 420) / 120, 0, 1) * np.clip((low - q[1]) / 60, 0, 1))
    if not (spec["paws"] or spec["bow"]):  # あごの下が見えるので、下側も毛先にする
        cheeks = side
        side = lambda q: max(cheeks(q), 0.75 * float(np.clip((q[1] - low + 150) / 90, 0, 1)))
    head = tufts(head, side, S["fringe"]["head"] * fluff, 78, away, rng)
    fur, inner, parts = [head], [], []
    if not drop:
        ear = spline(S["ear"])
        fur += [mirror(ear), ear]
        inner = [mirror(spline(S["ear_inner"])), spline(S["ear_inner"])]
    parts.append(Part("毛", c["fur"], fur, how="radial"))
    if c["muzzle"]:  # 鼻すじから口元・ほおの下まで。毛の流れは顔と同じ中心から続ける
        parts.append(Part("口元の毛", c["muzzle"], [both(S["muzzle"])], inside=[head], how="radial"))
    if spec["paws"]:
        q = S["paw"]
        paw = spline([(q["x"] + a * q["w"] / 2, q["y"] + b * q["h"]) for a, b in
                      ((-1, 0.73), (-0.92, 0.33), (-0.5, 0.07), (0, 0), (0.5, 0.07), (0.92, 0.33), (1, 0.73), (0.84, 0.96), (0, 1), (-0.84, 0.96))])
        parts.append(Part("前足", c["paw"] or c["muzzle"] or c["fur"], [mirror(paw), paw], angle=90))
    if drop:
        ear = spline(S["ear"])
        e0, e1 = ear[:, 0].min(), ear[:, 0].max()
        top, bot = ear[:, 1].min(), ear[:, 1].max()
        lowear = lambda q: float(np.clip((q[1] - top - 0.27 * (bot - top)) / (0.35 * (bot - top)), 0, 1) * np.clip((abs(q[0]) - e0 - 0.42 * (e1 - e0)) / 60, 0, 1))
        ear = tufts(ear, lowear, S["fringe"]["ear"] * fluff, 66, lambda q: (0.6 * np.sign(q[0]) * (abs(q[0]) > e0 + 0.73 * (e1 - e0)), 1.0), rng)
        parts.append(Part("耳", c["ear"] or c["fur"], [mirror(ear), ear], how="ear"))
    q = S["cheek"]
    make = heart if q["kind"] == "heart" else (lambda x, y, w, h: ellipse(x, y, w / 2, h / 2))
    parts.append(Part("耳の内側・ほお", c["pink"], inner + [make(s * q["x"], q["y"], q["w"], q["h"]) for s in (-1, 1)], how="satin", angle=90))
    q = S["tongue"]
    r, y1 = q["w"] / 2, q["y"] + q["h"]
    parts.append(Part("舌", c["pink"], [spline([(0, q["y"]), (0.55 * r, q["y"] + 0.12 * q["h"]), (0.98 * r, y1 - 0.62 * q["h"]), (0.92 * r, y1 - 0.28 * q["h"]),
                                                (0.5 * r, y1 - 0.05 * q["h"]), (0, y1), (-0.5 * r, y1 - 0.05 * q["h"]), (-0.92 * r, y1 - 0.28 * q["h"]),
                                                (-0.98 * r, y1 - 0.62 * q["h"]), (-0.55 * r, q["y"] + 0.12 * q["h"])])], angle=90))
    e = S["eye"]
    parts.append(Part("目", c["black"], [ellipse(s * e["x"], e["y"], e["w"] / 2, e["h"] / 2) for s in (-1, 1)], how="satin", angle=90))
    if c["brow"]:
        q = S["brow"]
        brow = spline([(q["x"] + a * q["w"] / 2, q["y"] + b * q["h"] / 2) for a, b in ((-1, 1), (-0.72, -0.33), (-0.1, -1), (0.6, -0.64), (1, 0.5), (0.84, 1), (0, 0.64))])
        parts.append(Part("まゆ", c["brow"], [mirror(brow), brow], how="satin", angle=90))
    q, m = S["nose"], S["mouth"]
    P = {"round": [(1, -0.5), (0.62, -0.94), (0, -1.03), (-0.62, -0.94), (-1, -0.5), (-0.92, 0.25), (-0.47, 0.8), (0, 0.97), (0.47, 0.8), (0.92, 0.25)],
         "wide": [(1, -0.3), (0.72, -0.9), (0, -1), (-0.72, -0.9), (-1, -0.3), (-0.8, 0.35), (-0.38, 0.82), (0, 0.97), (0.38, 0.82), (0.8, 0.35)],
         "oval": [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)]}[q["kind"]]
    lip = spline([(0, m["top"]), (0, m["peak"]), (0.075 * m["w"], m["peak"] + 0.51 * (m["dip"] - m["peak"])), (0.18 * m["w"], m["peak"] + 0.91 * (m["dip"] - m["peak"])),
                  (0.29 * m["w"], m["dip"]), (0.4 * m["w"], m["dip"] - 0.31 * (m["dip"] - m["end"])), (0.5 * m["w"], m["end"])], closed=False)
    lines = [lip * [-1, 1], lip]
    if spec["paws"]:
        p = S["paw"]
        lines += [np.array([(s * x, p["y"] + 0.49 * p["h"]), (s * x, p["y"] + 0.86 * p["h"])]) for s in (-1, 1) for x in p["lines"]]
    parts.append(Part("鼻", c["nose"] or c["black"], [spline([(a * q["w"] / 2, b * q["h"] / 2) for a, b in P])], how="satin", angle=90))
    parts.append(Part("口と足先の線", c["black"], line=lines, how="line"))
    glint = [ellipse(s * (e["x"] + dx), e["y"] + dy, w / 2, h / 2) for s in (-1, 1) for dx, dy, w, h in e["glints"]]
    if q["glint"]:
        glint.append(ellipse(0, -0.24 * q["h"], 0.24 * q["w"], 0.1 * q["h"]))
    parts.append(Part("目の光", c["border1"], glint, how="satin", angle=90))
    if spec["frame"]:
        parts.append(Part("ふち1", c["border1"], how="border"))
    if spec["bow"]:
        q = S["bow"]
        at = lambda a, b: (a * q["w"] / 2, q["y"] + b * q["h"] / 2)
        wing = spline([at(a, b) for a, b in ((0.14, -0.33), (0.45, -0.55), (0.77, -1), (0.94, -0.92), (1, -0.14), (0.99, 0.65), (0.9, 1), (0.65, 0.75), (0.37, 0.4), (0.14, 0.32))])
        parts.append(Part("リボン", c["bow"], [mirror(wing)], angle=6))
        parts.append(Part("リボン", c["bow"], [wing], angle=-6))
        parts.append(Part("リボンの結び目", c["bow"], [spline([at(a, b) for a, b in ((-0.2, -0.39), (0, -0.49), (0.2, -0.39), (0.235, 0), (0.2, 0.39), (0, 0.51), (-0.2, 0.39), (-0.235, 0))])],
                          how="satin", angle=125))
    if spec["frame"]:
        parts.append(Part("ふち2", c["border2"], how="border"))
    return parts


GAP, WIDE = 74.0, 86.0  # 絵とふちの間、ふちの幅


def ring(parts: list[Part]) -> np.ndarray:
    """ふちの中心線。絵のまわりを、ゆるやかに波打つ線で囲む。"""
    z, o = 0.25, 1100
    m = np.zeros((int(2 * o * z),) * 2, np.uint8)
    for p in parts:
        for q in p.poly if not p.inside else []:
            cv2.fillPoly(m, [np.rint((q + o) * z).astype(np.int32)], 1)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r * z) + 1,) * 2)
    m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc(65)), disc(GAP + WIDE / 2))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disc(70))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0] / z - o
    return smooth_path(c.astype(float), 13.0, True, 6.0)[:-1]


def offset(c: np.ndarray, d: float) -> np.ndarray:
    g = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    n = np.stack([g[:, 1], -g[:, 0]], 1)
    if np.sum(n * (c - c.mean(0))) < 0:
        n = -n
    return c + n * d


def stripes(c: np.ndarray, unit_mm: float, stripe_mm: float) -> np.ndarray:
    """中心線の各点が何本目のしまか。必ず偶数本にして、つなぎ目で同じ色が続かないようにする。"""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1))])
    n = max(4, 2 * int(round(s[-1] * unit_mm / stripe_mm / 2)))
    return np.minimum((s[:-1] / s[-1] * n).astype(int), n - 1)


# ---- 図案 --------------------------------------------------------------------

def parse(face: dict | None, image: np.ndarray | None) -> dict:
    face = dict(face or {})
    bad = set(face) - set(SPEC) - {"colors", "shape"}
    if bad:
        raise UserError(f"face に使えない項目があります: {sorted(bad)}。使えるのは {sorted(set(SPEC) | {'colors', 'shape'})}。")
    breed = str(face.get("breed") or "")
    if breed and breed not in BREEDS:
        raise UserError(f"face の breed は {sorted(BREEDS)} のどれかです。ほかの犬種は breed を省き、ears・fluff・colors で指定してください。")
    base = BREEDS.get(breed, {})
    out = {**SPEC, **{k: v for k, v in base.items() if k not in ("colors", "shape")}, **{k: v for k, v in face.items() if k not in ("colors", "shape")}}
    if out["ears"] not in ("drop", "stand"):
        raise UserError("face の ears は drop（たれ耳）か stand（立ち耳）です。")
    if not 0 <= float(out["fluff"]) <= 1 or not 3 <= float(out["stripe_mm"]) <= 15:
        raise UserError("face の fluff は 0〜1、stripe_mm は 3〜15 です。")
    shape = json.loads(json.dumps(SHAPE))
    for over in (base.get("shape", {}), face.get("shape") or {}):
        for k, v in json.loads(json.dumps(over)).items():
            if k not in SHAPE or (isinstance(SHAPE[k], dict) and (not isinstance(v, dict) or set(v) - set(SHAPE[k]))):
                raise UserError(f"face の shape の {k} が正しくありません。使える形: {json.dumps(SHAPE, ensure_ascii=False)}")
            shape[k] = {**shape[k], **v} if isinstance(v, dict) else v
    if shape["nose"]["kind"] not in ("round", "wide", "oval") or shape["cheek"]["kind"] not in ("oval", "heart"):
        raise UserError("shape の nose.kind は round / wide / oval、cheek.kind は oval / heart です。")
    out["shape"] = shape
    mine = face.get("colors") or {}
    if set(mine) - set(COLORS):
        raise UserError(f"face の colors に使えない項目があります: {sorted(set(mine) - set(COLORS))}。使えるのは {sorted(COLORS)}。")
    col = {**COLORS, **base.get("colors", {})}
    if image is not None and "fur" not in mine and not breed:
        col["fur"] = fur_color(image)
    col.update({k: str(v) for k, v in mine.items()})
    for k, v in col.items():
        if v:
            t = v.lstrip("#")
            if len(t) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in t):
                raise UserError(f"face の色 {k} は '#EBC78D' のように書いてください。")
            col[k] = "#" + t.upper()
    out["colors"] = col
    return out


def fur_color(rgba: np.ndarray) -> str:
    """元の絵の、まん中あたりでいちばん多い明るめの色を毛の色とみなす。"""
    h, w = rgba.shape[:2]
    ok = ~background_mask(rgba)
    ok[: h // 5] = ok[-h // 5:] = False
    ok[:, : w // 5] = ok[:, -w // 5:] = False
    px = rgba[..., :3][ok]
    if len(px) < 100:
        return COLORS["fur"]
    lab = rgb_to_lab(px[:: max(1, len(px) // 20000)]).astype(np.float32)
    _, k, cen = cv2.kmeans(lab, 6, None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    n = np.bincount(k[:, 0], minlength=6) * (cen[:, 0] > 25)
    c = cen[n.argmax()].reshape(1, 1, 3)
    return hexcolor((np.clip(cv2.cvtColor(c, cv2.COLOR_LAB2RGB), 0, 1)[0, 0] * 255).round().astype(int))


def layout(spec: dict):
    parts = build(spec)
    if not spec["frame"]:  # 顔だけ
        p = np.vstack([q for a in parts if not a.inside for q in a.poly])
        return parts, None, p.min(0), p.max(0)
    c = ring(parts)
    out = offset(c, WIDE / 2)
    lo, hi = out.min(0), out.max(0)
    return parts, c, lo, hi


def draw(spec: dict, dst: Path, px: int = 1254, extras: bool = True) -> dict:
    """部品を平らな色で描いて、図案の PNG にする。"""
    parts, c, lo, hi = layout(spec)
    pad, z = 40, (px - 80) / float((hi - lo).max())
    size = np.ceil((hi - lo) * z).astype(int) + 2 * pad
    SS = 1
    img = np.zeros((size[1] * SS, size[0] * SS, 4), np.uint8)
    at = lambda q: np.rint(((q - lo) * z + pad) * SS).astype(np.int32)
    rgba = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (255,)
    if c is not None:
        n = stripes(c, 70.0 / float((hi - lo).max()), float(spec["stripe_mm"]))
        a, b = offset(c, WIDE / 2), offset(c, -WIDE / 2)
        for k in range(len(c)):
            j = (k + 1) % len(c)
            cv2.fillConvexPoly(img, at(np.array([a[k], a[j], b[j], b[k]])), rgba(spec["colors"]["border2" if n[k] % 2 else "border1"]))
    for p in parts:
        for q in p.poly:
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [at(q)], 1)
            if p.inside:
                keep = np.zeros_like(m)
                for e in p.inside:
                    cv2.fillPoly(keep, [at(e)], 1)
                m &= keep
            for e in p.cut:
                cv2.fillPoly(m, [at(e)], 0)
            img[m > 0] = rgba(p.color)
        for q in p.line if p.how != "ribbon" else []:
            cv2.polylines(img, [at(q)], False, rgba(p.color), max(2, int(round(12 * z * SS))))
    Image.fromarray(img).save(dst)
    note_path(dst).write_text(json.dumps({"dog_face": spec}, ensure_ascii=False, indent=1), encoding="utf-8")
    if not extras:
        return {"output_png": str(dst)}
    svg = dst.with_suffix(".svg")
    svg.write_text(to_svg(spec, parts, c, lo, hi), encoding="utf-8")
    pretty = dst.with_name(dst.stem + "_イラスト.png")
    illustrate(spec, parts, c, lo, hi, pretty)
    return {"output_png": str(dst), "illustration_png": str(pretty), "illustration_svg": str(svg), "size_px": [int(size[0]), int(size[1])], "face": {k: v for k, v in spec.items() if k != "trace"},
            "colors": [{"rgb": h, "parts": sorted({p.name for p in parts if p.color == h})} for h in dict.fromkeys(p.color for p in parts)],
            "background": "透明（縫わない部分。生地がそのまま見える）"}


def shapes(spec, parts, c, lo, hi):
    """イラスト用の図形を下から順に: (色, 輪郭, 切り抜く輪郭か None, 線の太さか 0)。"""
    if c is not None:
        yield spec["colors"]["fabric"], offset(c, WIDE / 2 + 12), None, 0
        n = stripes(c, 70.0 / float((hi - lo).max()), float(spec["stripe_mm"]))
        a, b = offset(c, WIDE / 2), offset(c, -WIDE / 2)
        for t in range(n.max() + 1):
            k = np.nonzero(n == t)[0]
            k = np.append(k, (k[-1] + 1) % len(c))
            yield spec["colors"]["border2" if t % 2 else "border1"], np.vstack([a[k], b[k][::-1]]), None, 0
    for p in parts:
        for q in p.poly:
            color = p.color  # 同じ糸でも向きで沈んで見える所は、イラストでは少し濃くして形をわからせる
            if p.name in ("前足", "リボンの結び目"):
                color = hexcolor([int(int(p.color[i:i + 2], 16) * 0.92) for i in (1, 3, 5)])
            yield color, q, (p.inside[0] if p.inside else None), 0
        for q in p.line if p.how != "ribbon" else []:
            yield p.color, q, None, 11


def to_svg(spec, parts, c, lo, hi) -> str:
    lo, hi = lo - 24, hi + 24
    pts = lambda q: " ".join(f"{x:.1f},{y:.1f}" for x, y in q - lo)
    w, h = hi - lo
    out, defs = [], []
    for color, q, cut, line in shapes(spec, parts, c, lo, hi):
        extra = ""
        if cut is not None:
            defs.append(f'<clipPath id="c{len(defs)}"><polygon points="{pts(cut)}"/></clipPath>')
            extra = f' clip-path="url(#c{len(defs) - 1})"'
        out.append(f'<polyline points="{pts(q)}" fill="none" stroke="{color}" stroke-width="{line}" stroke-linecap="round" stroke-linejoin="round"/>' if line
                   else f'<polygon points="{pts(q)}" fill="{color}"{extra}/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}"><defs>{"".join(defs)}</defs>\n' + "\n".join(out) + "\n</svg>\n")


def illustrate(spec, parts, c, lo, hi, dst: Path, px: int = 1400):
    """お客様に見せる、なめらかなイラスト。"""
    lo, hi, SS = lo - 24, hi + 24, 3
    z = px * SS / float((hi - lo).max())
    size = np.ceil((hi - lo) * z).astype(int)
    img = np.zeros((size[1], size[0], 4), np.uint8)
    at = lambda q: np.rint((q - lo) * z).astype(np.int32)
    for color, q, cut, line in shapes(spec, parts, c, lo, hi):
        m = np.zeros(img.shape[:2], np.uint8)
        if line:
            cv2.polylines(m, [at(q)], False, 1, int(line * z))
        else:
            cv2.fillPoly(m, [at(q)], 1)
        if cut is not None:
            k = np.zeros_like(m)
            cv2.fillPoly(k, [at(cut)], 1)
            m &= k
        img[m > 0] = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5)) + (255,)
    Image.fromarray(img).convert("RGBa").resize((size[0] // SS, size[1] // SS), Image.LANCZOS).convert("RGBA").save(dst)


# ---- 縫い目 ------------------------------------------------------------------

def phase_cut(center, period_mm: float):
    """中心からの距離で針落ちをそろえ、となりの線とは黄金比でずらし、長さも少し不ぞろいにする。針の穴が散り、段の筋が出ない。"""
    state = {"i": 0}

    def cut(r: np.ndarray, stitch_mm: float, min_mm: float, rng) -> np.ndarray:
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))])
        state["i"] += 1
        L = period_mm * MM
        base = np.linalg.norm(r[0] - center), np.linalg.norm(r[-1] - center)
        rising = base[1] >= base[0]
        off = ((state["i"] * 0.618034 % 1) * L - (base[0] if rising else -base[0])) % L
        t = np.arange(off, d[-1], L)
        t = t + rng.uniform(-JITTER, JITTER, len(t)) * L
        t = t[(t > min_mm * MM) & (t < d[-1] - min_mm * MM)]
        t = np.concatenate([[0], t, [d[-1]]])
        return np.stack([np.interp(t, d, r[:, i]) for i in (0, 1)], 1)
    return cut


class Gaps:
    """毛の分け目。流れに沿った細いすき間を散らし、下の生地を少しだけ見せる。針落ちを左右へ寄せるだけなので、穴やほつれにはならない。"""

    def __init__(self, m: np.ndarray, theta: np.ndarray, center, amount: float, rng):
        self.c = np.zeros((0, 2))
        ys, xs = np.nonzero(cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)))
        want = int(len(ys) / MM ** 2 * 0.32 * amount)
        if not want or not len(ys):
            return
        far = np.hypot(xs - center[0], ys - center[1])
        p = 0.35 + (far / far.max()) ** 1.5  # 毛先に近いほど少し多く
        grid, keep = np.zeros(m.shape, np.uint8), []
        for i in rng.choice(len(ys), size=min(len(ys), want * 6), replace=False, p=p / p.sum()):
            if grid[ys[i], xs[i]]:
                continue
            keep.append(i)
            cv2.circle(grid, (int(xs[i]), int(ys[i])), int(1.1 * MM), 1, -1)
            if len(keep) >= want:
                break
        self.c = np.stack([xs[keep], ys[keep]], 1).astype(float)
        t = theta[ys[keep], xs[keep]]
        self.t = np.stack([np.cos(t), np.sin(t)], 1)
        self.n = np.stack([-self.t[:, 1], self.t[:, 0]], 1)
        self.half = rng.uniform(0.7, 1.5, len(keep)) * MM
        self.push = rng.uniform(0.10, 0.18, len(keep)) * MM

    def part(self, pts: np.ndarray, min_mm: float) -> np.ndarray:
        """1 本の毛の針落ちを、分け目の外へ寄せる。"""
        if not len(self.c) or len(pts) < 2:
            return pts
        lo, hi = pts.min(0) - 2 * MM, pts.max(0) + 2 * MM
        for i in np.nonzero(((self.c > lo) & (self.c < hi)).all(1))[0]:
            a, b = (pts - self.c[i]) @ self.t[i], (pts - self.c[i]) @ self.n[i]
            if (a.max() < 0) or (a.min() > 0):
                continue
            o = np.argsort(a)
            mid = np.interp(0.0, a[o], b[o])  # 分け目の真ん中を通るときの、左右のずれ
            if abs(mid) > 0.8 * MM:
                continue
            if np.abs(a).min() > max(min_mm, 0.9) * MM:  # 近くに針落ちがなければ 1 針足して、そこで曲げる
                j = int(np.nonzero((a[:-1] < 0) != (a[1:] < 0))[0][0]) + 1
                pts = np.insert(pts, j, self.c[i] + self.n[i] * mid, axis=0)
                a, b = (pts - self.c[i]) @ self.t[i], (pts - self.c[i]) @ self.n[i]
            w = np.clip(1 - (a / self.half[i]) ** 2, 0, 1) * (1 - abs(mid) / (0.8 * MM))
            pts = pts + self.n[i] * (w * self.push[i] * 1.4 * (1 if mid >= 0 else -1))[:, None]
        return pts


def clip(r: np.ndarray, m: np.ndarray, least: float) -> list[np.ndarray]:
    """線のうち、面の中にある所だけを取り出す。"""
    r = resample(r, 1.0)
    i, j = np.clip(np.rint(r[:, 1]).astype(int), 0, m.shape[0] - 1), np.clip(np.rint(r[:, 0]).astype(int), 0, m.shape[1] - 1)
    b = np.nonzero(np.diff(np.concatenate([[0], m[i, j].astype(int), [0]])))[0]
    return [r[s:e] for s, e in zip(b[::2], b[1::2]) if e - s > least]


def patch(lines, m: np.ndarray, theta: np.ndarray, most: float) -> list[np.ndarray]:
    """線と線の間に残った小さなすき間へ、流れに沿った短い毛を足す。"""
    c = np.zeros(m.shape, np.uint8)
    for r in lines:
        cv2.polylines(c, [np.rint(r).astype(np.int32)], False, 1, 3)
    hole = cv2.morphologyEx((m & (c == 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(hole)
    out = []
    for i in range(1, n):
        if st[i, 4] < 14:
            continue
        x, y = cen[i]
        t = theta[int(round(y)), int(round(x))]
        a = np.arange(-most / 2, most / 2 + 1)[:, None]
        p = np.array([[x, y]]) + a * [[np.cos(t), np.sin(t)]]
        out += clip(p, m, MM)[:1]
    return out


def scale_of(w: float, h: float) -> float:
    """絵の広さ(作業px)が、7cm の顔の何倍か。"""
    return w * h / 4.9e5


def part_units(how: str, area_mm2: float, z: float) -> float:
    """部品ひとつの手間の見込み(基準の機械での秒)。画面の残り時間に使う。実測から決めた。"""
    fix, per = {"radial": (0.95, 0.0033), "flow": (0.35, 0.0072), "ear": (0.35, 0.0072), "fill": (0.2, 0.0002), "satin": (0.02, 0.001)}.get(how, (0.01, 0.0))
    return 0.28 * (fix * z + per * area_mm2) / z ** 0.25


def finish_units(z: float) -> float:
    """PES を書いて予想図を描く手間。"""
    return 0.5 + 0.7 * z


def sew(blueprint: Path, spec: dict, out: Path, density: float, min_len: float, size_mm: float, hoop, pull: float, underlay: bool,
        pes_version: int, stitch_mm: float | None, max_colors: int, open_: float = 0.0) -> dict:
    from . import stitch as st  # 循環を避けるため、ここで読む
    parts, c, lo, hi = layout(spec)
    with Image.open(blueprint) as im:
        a = np.array(im.convert("RGBA"))[..., 3] > 127
    ys, xs = np.nonzero(a)
    pad, x0, y0 = 20, int(xs.min()), int(ys.min())
    k = size_mm * MM / float((hi - lo).max())
    W, H = [int(v) + 2 * pad for v in np.ceil((hi - lo) * k)]
    tf = {"scale": size_mm * MM / max(xs.max() + 1 - x0, ys.max() + 1 - y0), "pad": pad, "x0": x0, "y0": y0}
    at = lambda q: (np.asarray(q, float) - lo) * k + pad
    nose = at((0.0, 0.0))

    drawn = {}  # 同じ部品の形を何度も使うので、一度塗ったら取っておく

    def mask(polys, grow=0.0, inside=()):
        """部品の形。取っておいたものを渡すので、書きかえるときは copy() する。"""
        key = tuple(map(id, polys)), float(grow), tuple(map(id, inside))
        if key not in drawn:
            drawn[key] = polys, paint(polys, grow, inside)
            drawn[key][1].setflags(write=False)
        return drawn[key][1]

    def paint(polys, grow, inside):
        if len(inside):
            return mask(polys, grow) & mask(inside)
        if grow:
            e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(abs(grow) * MM)) + 1,) * 2)
            return (cv2.dilate if grow > 0 else cv2.erode)(mask(polys).astype(np.uint8), e).astype(bool)
        m = np.zeros((H * 2, W * 2), np.uint8)
        for q in polys:
            cv2.fillPoly(m, [np.rint(at(q) * 2).astype(np.int32)], 1)
        return cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5

    o = st.Opt(density, min_len, 2.6, pull, 0.6, underlay=underlay, edge_pin=False)
    wr = st.Writer(min_len)
    rng = np.random.default_rng(5)
    row, L = density / 2, stitch_mm or STITCH_MM
    over = [p for p in parts if p.how != "border" and p.poly]
    done = np.zeros((H, W), bool)
    FLOW.update(theta=np.zeros((H, W)), on=np.zeros((H, W), bool))
    inland = np.any([mask(p.poly, 0, p.inside) for p in over], axis=0)
    inland = cv2.erode(cv2.morphologyEx(inland.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(bool)

    def cover(q, inset):
        """部品が下を隠す範囲。くり抜いた所は隠さない。"""
        m = mask(q.poly, -inset)
        return m & ~mask(q.cut, inset) if q.cut else m

    def hidden(i, inset=0.45):
        """あとで上に重なる部品の下。ふちから inset mm より内側は縫わずに抜き、糸の重なりを減らす。"""
        m = np.zeros((H, W), bool)
        for q in over[i + 1:]:
            if q.how != "radial":
                m |= cover(q, 0.9 if q.how in ("ear", "flow") else inset)
        return m

    def guided(p, m, base=None):
        """案内の線の向きを、近いほど強くきかせて面全体に広げる。計算するのは、面 m のまわりだけ。"""
        ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        out = np.zeros((H, W)) if base is None else base.copy()
        if not len(ys):
            return out
        y0, y1, x0, x1 = max(ys[0] - 40, 0) // 4, (ys[-1] + 40) // 4 + 2, max(xs[0] - 40, 0) // 4, (xs[-1] + 40) // 4 + 2
        box = np.s_[y0 * 4:y1 * 4 - 4, x0 * 4:x1 * 4 - 4]
        g = [resample(at(q), 6.0) for q in p.guides]
        P = np.vstack([(q[1:] + q[:-1]) / 2 for q in g])
        T = np.vstack([(d := np.diff(q, axis=0)) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9) for q in g])
        full = np.zeros(((H + 3) // 4, (W + 3) // 4, 2), np.float32)
        sy, sx = [q.ravel() for q in np.mgrid[y0 * 4:min(y1 * 4, H):4, x0 * 4:min(x1 * 4, W):4]]
        w = ((sx[:, None] - P[None, :, 0]) ** 2 + (sy[:, None] - P[None, :, 1]) ** 2) + 30.0
        w = 1 / (w * np.sqrt(w))
        v = w @ T
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        part = full[y0:y1, x0:x1]
        part[:] = v.reshape(part.shape)
        v = cv2.warpAffine(full, np.array([[4, 0, 0], [0, 4, 0]], np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[box]
        if base is None:
            out[box] = np.arctan2(v[..., 1], v[..., 0])
            return out
        z = cv2.GaussianBlur(mask(p.zone).astype(np.float32), (0, 0), 1.6 * MM) if p.zone else np.ones((H, W), np.float32)
        z, base = z[box], base[box]
        out[box] = np.arctan2(z * v[..., 1] + (1 - z) * np.sin(base), z * v[..., 0] + (1 - z) * np.cos(base))
        return out

    now = 0.0  # いま縫っている部品の手間
    setup = (L, row, min_len, underlay, open_, BED_MM, CROSS_MM, JITTER)

    def once(q, theta, *more):
        """同じ面を同じ条件で縫った答えがあれば、それを使う(作り直しで、変えていない面を待たない)。結果は縫い直したときとまったく同じ。"""
        ys, xs = np.flatnonzero(q.any(1)), np.flatnonzero(q.any(0))
        y0, x0 = max(ys[0] - 44, 0), max(xs[0] - 44, 0)
        box = np.s_[y0:ys[-1] + 45, x0:xs[-1] + 45]
        h = hashlib.sha1(repr((setup, q.shape, int(y0), int(x0), rng.bit_generator.state, *(None if v is None else np.asarray(v).tolist() for v in more))).encode())
        for a in (q, theta, inland):
            h.update(np.ascontiguousarray(a[box]).tobytes())
        return h, box

    def furry(i, p):
        m = mask(p.poly, 0, p.inside) & ~hidden(i)
        if p.cut:
            m &= ~mask(p.cut)
        if p.how == "radial":
            later = [q for q in over[i + 1:] if q.how == "radial"]
            for q in later:  # 口元など、毛の中の色分けは、同じ流れのまま境目をかみ合わせる
                m &= ~cover(q, 0.4)
            yy, xx = np.mgrid[:H, :W]
            theta = np.arctan2(yy - nose[1], xx - nose[0])
            m &= np.hypot(xx - nose[0], yy - nose[1]) > 1.2 * MM
            middle = nose
            if p.guides:
                theta = guided(p, m, theta)
        elif p.how == "flow":
            theta, middle = guided(p, m), None
        else:  # たれ耳: 付け根から外へ、そのあと下へ流れる
            yy, xx = np.mgrid[:H, :W]
            u, v = (xx - nose[0]) / k, (yy - nose[1]) / k
            e = np.array(spec["shape"]["ear"], float) if not spec.get("trace") else np.vstack([np.array(q["poly"], float) for q in spec["trace"]["ear"]])
            t = np.clip((v - e[:, 1].min() - 20) / (0.5 * np.ptp(e[:, 1])), 0, 1)
            deg = 28 + 64 * t * t * (3 - 2 * t)
            theta = np.where(u > 0, np.radians(deg), np.pi - np.radians(deg))
            middle = None
        FLOW["theta"][m], FLOW["on"][m] = theta[m], True
        upper = np.any([cover(q, 0.1) for q in over[i + 1:]] + [np.zeros((H, W), bool)], axis=0)  # あとから重なる所には敷かない
        segs_all = []
        cnt, cc, stt, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        meter.step(0.22 * now)
        each = 0.78 * now / max(1, stt[1:, 4].sum())
        for j in sorted(range(1, cnt), key=lambda j: stt[j, 0]):
            if stt[j, 4] < 1.5 * MM * MM:
                continue
            q = cc == j
            cur = wr.cur
            under = []
            ctr = middle if middle is not None else np.array([(xs2 := np.nonzero(q))[1].mean(), xs2[0].min() - 60.0])
            key, box = once(q, theta, cur, ctr, nose if p.how == "radial" else None)
            key.update(np.ascontiguousarray(upper[box]).tobytes())
            key = key.hexdigest()
            if key in SEWN:
                segs, rng.bit_generator.state = SEWN[key]
                segs_all += segs
                meter.step(each * stt[j, 4])
                continue
            trav = Travel(q, theta)
            gaps = Gaps(q, theta, ctr, open_, rng)
            if underlay:
                ins = cv2.erode(q.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
                if open_ == 0:  # 部品どうしの境目では端まで敷く。生地に面した外側だけ内へ入れて、毛先から下敷きが出ないようにする
                    ins = cv2.erode(q.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & inland & ~upper
                if open_ > 0:  # 下縫いも毛の流れにそろえ、分け目を横切らせない
                    base = [t for r in furmod.streamlines(theta.astype(np.float32), ins, 1.3 * MM, 2000, rng) for t in clip(r, ins, 2 * MM)]
                    under = furmod.sew(furmod.Fur(q, np.zeros((1, 3), np.uint8), theta, [base]), 0, 2.8, min_len, cur, Travel(ins, theta), rng, 30.0, 30.0, 0.0,
                                       cut=lambda r, *a: gaps.part(furmod.hair(r, *a), min_len)) if base else []
                    under, trav = [list(s) for s in under], Travel(q, theta)
                else:
                    turn = (theta + np.pi / 2).astype(np.float32)  # 毛と直角に敷く。毛と平行だと、同じ所にすき間が残る
                    base = [t for r in furmod.streamlines(turn, ins, BED_MM * MM, 2000, rng) for t in clip(r, ins, 0.8 * MM)]
                    under = furmod.sew(furmod.Fur(q, np.zeros((1, 3), np.uint8), turn, [base]), 0, 2.6, min_len, cur, Travel(ins, turn), rng, 30.0, 30.0, 0.0) if base else []
                    under, trav = [list(s) for s in under], Travel(q, theta)
                cur = under[-1][-1] if under else cur
            meter.step(0.2 * each * stt[j, 4])
            wide = cv2.dilate(q.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)  # ふちで線が間引かれないよう、広めに引いてから切る
            if p.how == "radial":
                wide &= np.hypot(xx - nose[0], yy - nose[1]) > 1.2 * MM
            lines = [t for r in furmod.streamlines(theta.astype(np.float32), wide, row * MM, 2000, rng) for t in clip(r, q, min_len * MM)]
            lines += patch(lines, q, theta, L * MM)
            meter.step(0.2 * each * stt[j, 4])
            f = furmod.Fur(q, np.zeros((1, 3), np.uint8), theta, [lines])
            comb = phase_cut(ctr, L)
            trav.slack = 0.17
            hair = furmod.sew(f, 0, L, min_len, cur, trav, rng, 20.0, CROSS_MM, 0.0, cut=lambda r, *a: gaps.part(comb(r, *a), min_len), reach=40)
            segs = st._join([list(s) for s in under], [list(s) for s in hair], trav) if under else hair
            SEWN[key] = segs, rng.bit_generator.state
            while len(SEWN) > 120:
                del SEWN[next(iter(SEWN))]
            segs_all += segs
            meter.step(0.6 * each * stt[j, 4])
        wr.emit([np.array(st.split_long(list(s), 7.0)) for s in segs_all if len(s)])

    wide_satin = []  # 画面で選んだサテンのうち、幅が広くて途中で針を落とした面の、いちばん長い糸(mm)

    def chosen(i, p, poly):
        """画面で縫い方と角度を選んだ面。広いサテンは、糸が長く浮かないよう、途中に散らして針を落とす(割りサテン)。"""
        m = mask([poly]).copy()
        if p.cut:
            m &= ~mask(p.cut)
        if p.own == "base" or p.how != "satin":
            m &= ~hidden(i)
            for q in over[i + 1:]:
                if q.how == "radial":
                    m &= ~cover(q, 0.4)
        n, cc, stt, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for j in range(1, n):
            if stt[j, 4] < 0.8 * MM * MM:
                continue
            r = st.Region(0, cc == j, "satin_fill" if p.how == "satin" else "tatami")
            r.area = r.mask.sum() / MM ** 2
            if p.how != "satin":
                wr.emit(st.sew_region(r, o, wr.cur, p.angle))
                continue
            R = st.Rows(r.mask, p.angle, 0.5 * MM, 3)
            long = max((e - s for sec in R.sections for _, s, e in sec), default=0) / MM
            if long > st.MAX_SATIN_MM:
                wide_satin.append(long)
            side = (5, 1) if min(p.angle % 180, 180 - p.angle % 180) < 45 else (1, 5)  # 糸と直角のほうへ少し広げる
            r.mask = cv2.dilate(r.mask.astype(np.uint8), np.ones(side, np.uint8)).astype(bool)
            cur = wr.cur
            if cur is not None and not r.mask[int(np.clip(cur[1], 0, H - 1)), int(np.clip(cur[0], 0, W - 1))]:
                cur = None
            keep, wr.min_len = wr.min_len, min(wr.min_len, 0.5)
            wr.emit(st.sew_region(r, replace(o, round_ends=p.own == "top", split=5.5, min_len=min(o.min_len, 0.5)), cur, p.angle))
            wr.min_len = keep

    def flat(i, p, poly):
        if p.own:
            return chosen(i, p, poly)
        r = st.Region(0, mask([poly]).copy(), "satin_fill" if p.how == "satin" else "tatami")
        r.area = r.mask.sum() / MM ** 2
        if p.how == "satin":  # 縦に渡す糸は左右の端が欠けて見えるので、横へ少し広げておく
            r.mask = cv2.dilate(r.mask.astype(np.uint8), np.ones((1, 5), np.uint8)).astype(bool)
        else:  # サテンは途中で切れると筋が出るので抜かない
            r.mask &= ~hidden(i)
        if p.how == "satin":
            cur = wr.cur  # 離れた所からの渡り糸が見えないよう、形の外からは新しく縫い始める
            if cur is not None and not r.mask[int(np.clip(cur[1], 0, H - 1)), int(np.clip(cur[0], 0, W - 1))]:
                cur = None
            segs = st.sew_region(r, replace(o, round_ends=True), cur, p.angle)
            keep, wr.min_len = wr.min_len, min(wr.min_len, 0.5)  # 丸い形の端は短い針になる。間引くと角ばる
            wr.emit(segs)
            wr.min_len = keep
            return
        wr.emit(st.sew_region(r, o, wr.cur, p.angle))

    def bean(q, spread=0.0):
        """三度縫い。spread mm だけ左右にずらして重ねると、太く見える。"""
        s = st.run(resample(at(q), 1.0), 1.1)
        a, b = ribbon_sides(s, np.full(len(s), 2 * spread * MM))
        wr.emit([np.vstack([a, b[::-1], s[1:]])])

    def ribbon(q, w):
        """細い線を、線に直角のサテンで縫う。真ん中を先に走って土台にし、かぶせながら戻る。"""
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        n = max(3, int(round(d[-1] / (density * MM / 2))))
        t = np.linspace(d[-1], 0, n)
        a = np.stack([np.interp(t, d, q[:, j]) for j in (0, 1)], 1)
        x, y = ribbon_sides(a, np.interp(t, d, w) + 0.15 * MM)
        z = np.where((np.arange(n) % 2 == 0)[:, None], x, y)
        keep, wr.min_len = wr.min_len, min(wr.min_len, 0.5)
        wr.emit([np.vstack([st.run(q, 1.6), z])])
        wr.min_len = keep

    if c is not None:
        ringw, tag = at(c), stripes(c, k / MM, float(spec["stripe_mm"]))
    col = None

    def border(which):
        nonlocal col
        if col is None:
            m = np.zeros((H, W), np.uint8)
            a, b = at(offset(c, WIDE / 2)), at(offset(c, -WIDE / 2))
            cv2.fillPoly(m, [np.rint(a).astype(np.int32)], 1)
            cv2.fillPoly(m, [np.rint(b).astype(np.int32)], 0)
            m = m.astype(bool)
            dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
            col = st.satin_column(m, np.vstack([ringw, ringw[:1]]), True, (False, False), dist, o)
            near = np.linalg.norm(col["C"][:, None] - ringw[None], axis=2).argmin(1)
            col["tag"] = tag[near]
        C, A, B, g = col["C"], col["L"], col["R"], col["tag"]
        cut = np.concatenate([[0], np.nonzero(np.diff(g))[0] + 1, [len(g)]])
        runs = [(int(g[s]), s, e) for s, e in zip(cut[:-1], cut[1:])]
        if len(runs) > 2 and runs[0][0] == runs[-1][0]:  # 縫い始めが、しまの途中のとき
            runs = runs[:-1]
        segs = []
        if which == 0:  # 下縫い: 両ふちの内側を一周ずつ、そのあと粗いジグザグ
            u = []
            if underlay:
                for e in (A, B):
                    v = e - C
                    u += list(st.run(C + v * np.maximum(0.3, 1 - 7.0 / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))))
                h = max(1, int(round(2.4 / density / 2)))
                for j, q in enumerate(range(0, len(C), h)):
                    u.append(C[q] + ((A if j % 2 else B)[q] - C[q]) * 0.65)
            segs = [u] if u else []
        sub = replace(o, underlay=False)
        for t, s, e in runs:
            if t % 2 != which:
                continue
            e2 = min(e + 1, len(C))
            pts = list(st.satin_points({"C": C[s:e2], "L": A[s:e2], "R": B[s:e2], "closed": False, "w": col["w"]}, sub, None))
            if segs and which == 0 and len(segs[-1]):  # 次のしまへは、あとで隠れる所を通って渡る
                p0 = int(np.linalg.norm(C - segs[-1][-1], axis=1).argmin())
                mid = C[p0:s] if p0 < s else C[s:p0][::-1]
                segs[-1] = list(segs[-1]) + (list(st.run(mid)) if len(mid) > 8 else []) + pts
            else:
                segs.append(pts)
        wr.emit(segs)

    z = scale_of(W, H)
    plan = [part_units(p.how, sum(abs(cv2.contourArea(np.float32(at(q)))) for q in p.poly) / MM ** 2, z) for p in parts]
    meter.rest(sum(plan) + finish_units(z))
    goal = meter.done
    for p, now in zip(parts, plan):
        meter.reach(goal)
        goal += now
        wr.thread([int(p.color[j:j + 2], 16) for j in (1, 3, 5)])
        i = next((j for j, q in enumerate(over) if q is p), -1)
        if p.how in ("radial", "ear", "flow"):
            furry(i, p)
        elif p.how == "ribbon":
            for q, w in zip(p.line, p.widths):
                ribbon(at(q), np.asarray(w, float) * k)
        elif p.how == "run":  # 一度だけ走る線。針目が点線に見える
            for q in p.line:
                wr.emit([st.run(at(q), 1.3)])
        elif p.how == "line":
            for q in p.line:
                bean(q, float(p.widths[0][0]) if len(p.widths) else 0.0)
        elif p.how == "border":
            border(0 if p.name == "ふち1" else 1)
        else:
            for q in p.poly:
                flat(i, p, q)
    side = {"transform": tf, "work_size": [W, H], "max_colors": max_colors, "fur": None, "thread_mm": {},
            "fabric": spec["colors"]["fabric"], "fabric_outline_work_px": (np.round(at(offset(c, WIDE / 2 + 12)), 1) if c is not None else np.array([[-300, -300], [W + 300, -300], [W + 300, H + 300], [-300, H + 300]])).tolist(), "face": spec}
    return {**wr.save(out, blueprint, side, pes_version, hoop), "wide_satin_mm": [round(v, 1) for v in wide_satin]}
