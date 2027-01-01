"""大きな丸い筆での太らせ・細らせを、同じ答えのまま速くする。ブラウザの中の OpenCV は、これがとても遅い。

丸い筆は「行ごとに決まった幅」なので、横につながった所の両端を延ばして数えるだけで済む。
"""
import cv2
import numpy as np

_dilate, _erode, _morph = cv2.dilate, cv2.erode, cv2.morphologyEx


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
    """横につながった所(始まりと終わり)を、筆の行ごとの幅だけ延ばして、上下の行へ重ねる。"""
    r = len(half) // 2
    H, W = m.shape
    out = np.zeros((H, W), bool)
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if not len(ys):
        return out
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = max(int(xs[0]) - r, 0), min(int(xs[-1]) + r + 1, W)
    h, w = y1 - y0, x1 - x0
    p = np.zeros((h, w + 2), bool)
    p[:, 1:-1] = m[y0:y1, x0:x1]
    row, col = np.divmod(np.flatnonzero(p[:, 1:] != p[:, :-1]), w + 1)
    S = w + 1
    at = (row[::2, None] + np.arange(2 * r + 1)) * S
    a = at + np.maximum(col[::2, None] - half, 0)
    b = at + np.minimum(col[1::2, None] + half, w)
    n = (h + 2 * r) * S
    d = np.bincount(a.ravel(), minlength=n) - np.bincount(b.ravel(), minlength=n)
    g = (np.cumsum(d) > 0).reshape(-1, S)[:, :w]
    t0, t1 = max(y0 - r, 0), min(y1 + r, H)
    out[t0:t1, x0:x1] = g[t0 - y0 + r:t1 - y0 + r]
    return out


_known = {}


def _try(m, k, shrink):
    m, k = np.asarray(m), np.asarray(k)
    if m.ndim != 2 or m.dtype != np.uint8:
        return None
    key = k.shape, k.tobytes()
    if key not in _known:
        _known[key] = _rows(k)
    half = _known[key]
    if half is None:
        return None
    if shrink:  # 細らせるときは、面のまわりだけ見れば足りる
        ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        if not len(ys):
            return m.copy()
        box = np.s_[max(ys[0] - 1, 0):ys[-1] + 2, max(xs[0] - 1, 0):xs[-1] + 2]
        if m[box].size < 0.8 * m.size:
            part = _try(m[box], k, True)
            if part is None:
                return None
            out = np.zeros_like(m)
            out[box] = part
            return out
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
