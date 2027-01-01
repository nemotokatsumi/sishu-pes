"""渡り道さがし(A*)の速い版。ブラウザの中では numba が使えないので、JavaScript(astar.js)に任せる。"""
import numpy as np
from js import sishuAstar
from pyodide.ffi import to_js


def astar(m, cost, fx, fy, use_flow, sx, sy, tx, ty, lim3):
    h, w = m.shape
    z = lambda a, t: to_js(np.ascontiguousarray(a, t).ravel())
    r = sishuAstar(z(m, np.uint8), z(cost, np.float32), z(fx, np.float64), z(fy, np.float64), bool(use_flow), w, h, sx, sy, tx, ty, float(lim3))
    return np.asarray(r.to_py(), np.int64).reshape(-1, 2)
