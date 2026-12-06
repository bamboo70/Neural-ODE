"""数值基线预测器：PCHIP / 线性 / 常速度，统一接口。

predict_at(t, x, y, valid, times) -> (x_hat, y_hat)
  t/x/y 为整段轨迹（invalid 位置为 NaN），valid 为可用的观测帧，
  times 为需要预测的时刻（通常就是全部帧）。输入不含 holdout 帧。
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

NAN = float("nan")


def _anchors(t, x, y, valid):
    m = np.asarray(valid, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    return np.asarray(t, dtype=float)[m], np.asarray(x, dtype=float)[m], np.asarray(y, dtype=float)[m]


def _empty(times):
    z = np.full(len(times), NAN)
    return z, z.copy()


def predict_linear(t, x, y, valid, times):
    """相邻观测线性插值；观测区间外取最近观测值。"""
    times = np.asarray(times, dtype=float)
    ta, xa, ya = _anchors(t, x, y, valid)
    if ta.size < 2:
        return _empty(times)
    return np.interp(times, ta, xa), np.interp(times, ta, ya)


def predict_pchip(t, x, y, valid, times):
    """PCHIP 分段三次单调插值；观测区间外取最近观测值。"""
    times = np.asarray(times, dtype=float)
    ta, xa, ya = _anchors(t, x, y, valid)
    if ta.size < 2:
        return _empty(times)
    xh = np.interp(times, ta, xa)
    yh = np.interp(times, ta, ya)
    inside = (times >= ta[0]) & (times <= ta[-1])
    xh[inside] = PchipInterpolator(ta, xa)(times[inside])
    yh[inside] = PchipInterpolator(ta, ya)(times[inside])
    return xh, yh


def predict_cv(t, x, y, valid, times):
    """最近观测 + 局部常速度外推（速度由相邻观测差分估计）。"""
    times = np.asarray(times, dtype=float)
    ta, xa, ya = _anchors(t, x, y, valid)
    if ta.size < 2:
        return _empty(times)
    vx = np.gradient(xa, ta)
    vy = np.gradient(ya, ta)
    right = np.clip(np.searchsorted(ta, times), 0, ta.size - 1)
    left = np.clip(right - 1, 0, ta.size - 1)
    idx = np.where(np.abs(times - ta[left]) <= np.abs(times - ta[right]), left, right)
    return xa[idx] + vx[idx] * (times - ta[idx]), ya[idx] + vy[idx] * (times - ta[idx])


PREDICTORS = {"pchip": predict_pchip, "linear": predict_linear, "cv": predict_cv}
