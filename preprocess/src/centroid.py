"""群体质心轨迹：阈值筛帧、短缺口 PCHIP、Savitzky-Golay 速度。

质心只用真实观测（valid），不掺 PCHIP 伪观测；某帧观测鸽数占比低于
min_obs_frac 时该帧质心置 NaN。补缺与求导参数与个体轨迹一致。
"""
import numpy as np

from preprocess import DT, fill_short_gaps, sg_velocity

CENTROID_MIN_OBS_FRAC = 2.0 / 3.0
SCHEMA_VERSION = 1


def centroid_valid(valid, min_frac=CENTROID_MIN_OBS_FRAC):
    """逐帧观测鸽数、占比与是否达到阈值。"""
    n_obs = valid.sum(1)
    f_obs = n_obs / float(valid.shape[1])
    return n_obs, f_obs, f_obs >= min_frac


def centroid_track(X, Y, valid, times, dt=DT, min_frac=CENTROID_MIN_OBS_FRAC):
    """单次飞行的质心轨迹；返回可直接存 npz 的数组字典。"""
    n_obs, f_obs, ok = centroid_valid(valid, min_frac)
    T = X.shape[0]
    x = np.full(T, np.nan)
    y = np.full(T, np.nan)
    x[ok] = np.where(valid, X, 0.0)[ok].sum(1) / n_obs[ok]
    y[ok] = np.where(valid, Y, 0.0)[ok].sum(1) / n_obs[ok]

    xf, yf, filled = fill_short_gaps(x[:, None], y[:, None])
    return dict(
        times=times,
        dt=dt,
        x=x,
        y=y,
        x_filled=xf[:, 0],
        y_filled=yf[:, 0],
        vx=sg_velocity(xf)[:, 0],
        vy=sg_velocity(yf)[:, 0],
        valid=ok,
        filled=filled[:, 0],
        n_obs=n_obs,
        f_obs=f_obs,
        min_obs_frac=float(min_frac),
    )
