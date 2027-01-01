"""大きな丸い筆での太らせ・細らせを、同じ答えのまま速くする。ブラウザの中の OpenCV は、これがとても遅い。

丸い筆は「行ごとに決まった幅」なので、横にいちばん近い点までの距離を 1 回測れば、行ごとの比べ算だけで済む。
"""
import cv2
import numpy as np

_dilate, _erode, _morph = cv2.dilate, cv2.erode, cv2.morphologyEx
FAR = 255


def _rows(k):
    """筆の行ごとの半分の幅。丸い(左右対称で切れ目のない)筆でなければ None。"""
    k = np.asarray(k) != 0
    h, w = k.shape
    if h != w or h < 9 or h % 2 == 0 or h > 501 or k.all():
        return None
    n = k.sum(1)
    c = w // 2
    if (n % 2 == 0).any():
        return None
    half = n // 2
    x = np.abs(np.arange(w) - c)
    if not (k == (x[None] <= half[:, None])).all() or not (half == half[::-1]).all():
        return None
    return half


def _grow(m, half):
    r = len(half) // 2
    H, W = m.shape
    out = np.zeros((H, W), bool)
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if not len(ys):
        return out
    y0, y1 = ys[0], ys[-1] + 1
    x0, x1 = max(xs[0] - r, 0), min(xs[-1] + r + 1, W)
    s = m[y0:y1, x0:x1]
    w = x1 - x0
    i = np.arange(w, dtype=np.int32)
    a = np.maximum.accumulate(np.where(s, i, -10 ** 6).astype(np.int32), axis=1)
    b = np.minimum.accumulate(np.where(s, i, 10 ** 6).astype(np.int32)[:, ::-1], axis=1)[:, ::-1]
    d = np.minimum(np.minimum(i - a, b - i), FAR if r < FAR else 30000).astype(np.uint8 if r < FAR else np.int16)
    done = {}
    for dy in range(-r, r + 1):
        v = int(half[dy + r])
        if v not in done:
            done = {v: d <= v}
        near = done[v]
        t0, t1 = y0 + dy, y1 + dy
        c0, c1 = max(t0, 0), min(t1, H)
        if c0 < c1:
            out[c0:c1, x0:x1] |= near[c0 - t0:c1 - t0]
    return out


def _try(m, k, shrink):
    m = np.asarray(m)
    if m.ndim != 2 or m.dtype != np.uint8:
        return None
    half = _rows(k)
    if half is None:
        return None
    top = m.max()
    on = m == top
    if top == 0:
        return m.copy()
    if not (on | (m == 0)).all():
        return None
    return ((~_grow(~on, half)) if shrink else _grow(on, half)).astype(np.uint8) * top


def dilate(m, k, *a, **q):
    r = _try(m, k, False) if not a and not q else None
    return _dilate(m, k, *a, **q) if r is None else r


def erode(m, k, *a, **q):
    r = _try(m, k, True) if not a and not q else None
    return _erode(m, k, *a, **q) if r is None else r


def morphologyEx(m, op, k, *a, **q):
    if not a and not q and op in (cv2.MORPH_OPEN, cv2.MORPH_CLOSE):
        first = _try(m, k, op == cv2.MORPH_OPEN)
        if first is not None:
            second = _try(first, k, op == cv2.MORPH_CLOSE)
            if second is not None:
                return second
    return _morph(m, op, k, *a, **q)


def install():
    cv2.dilate, cv2.erode, cv2.morphologyEx = dilate, erode, morphologyEx
