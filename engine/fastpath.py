"""渡り道さがし(A*)と、毛の線を引く所の速い版。ブラウザの中では numba が使えないので、JavaScript(astar.js)に任せる。"""
import cv2
import numpy as np
from js import sishuAstar, sishuField, sishuLines, sishuPick
from pyodide.ffi import create_proxy, to_js

z = lambda a, t: to_js(np.ascontiguousarray(a, t).ravel())


def astar(m, cost, fx, fy, use_flow, sx, sy, tx, ty, lim3):
    h, w = m.shape
    r = sishuAstar(z(m, np.uint8), z(cost, np.float32), z(fx, np.float64), z(fy, np.float64), bool(use_flow), w, h, sx, sy, tx, ty, float(lim3))
    return np.asarray(r.to_py(), np.int64).reshape(-1, 2)


def pick(trav, cur, to, far, most, most_seen, along_cost):
    """行き先の候補を近い順に試し、見えずに渡れるものを選ぶ。返すのは (候補の番号, 道)。なければ None。"""
    if getattr(trav, "field", None) is None:
        h, w = trav.m.shape
        fx, fy = trav.flow if trav.flow is not None else (np.zeros(1), np.zeros(1))
        trav.field = sishuField(z(trav.m, np.uint8), z(fx, np.float64), z(fy, np.float64), trav.flow is not None, w, h, trav.G)
    r = sishuPick(trav.field, z(trav.cost, np.float32), float(cur[0]), float(cur[1]), z(to, np.float64), z(far, np.float64),
                  float(most), float(most_seen), float(along_cost), float(trav.slack))
    if not r.length:
        return None
    r = np.asarray(r.to_py(), float)
    return int(r[0]), r[1:].reshape(-1, 2)


def lines(theta, mask, sep, max_len, step, rng, ox, oy):
    """fur._streamlines と同じ計算。線をたどるのは JavaScript、引いた線を太く塗るのは OpenCV。"""
    h, w = mask.shape
    ux, uy, on = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32), mask.astype(np.uint8)
    near, hard = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    spots = np.flatnonzero(on).astype(np.int32)[rng.permutation(int(on.sum()))]
    pen = np.zeros((int(max_len / step) + 4, 1, 2), np.int32)
    r1, r2 = max(1, int(round(sep * 2 * 0.93))), max(1, int(round(sep * 2 * 0.55)))

    def draw(n, short):
        cv2.polylines(near, [pen[:n]], False, 1, 2 if short else r1, cv2.LINE_8, 3)
        if not short:
            cv2.polylines(hard, [pen[:n]], False, 1, r2, cv2.LINE_8, 3)
    px = [create_proxy(v) for v in (near, hard, pen, draw)]
    try:
        r = sishuLines(z(ux, np.float32), z(uy, np.float32), z(on, np.uint8), to_js(spots), *px, w, h, ox, oy, float(sep), float(step), int(max_len / step / 2))
        size, pts = np.asarray(r[0].to_py()), np.asarray(r[1].to_py()).reshape(-1, 2)
    finally:
        for p in px:
            p.destroy()
    return np.split(pts, np.cumsum(size)[:-1]) if len(size) else []
