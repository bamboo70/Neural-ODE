"""GPS 预处理核心函数：每次飞行 -> T×N 数组。

约定
----
* 数组形状统一为 (T, N)：T 帧、N 个体；鸽子按 pigeon_ids 顺序排列。
* NaN 表示缺失；valid 为真实观测，filled 为 PCHIP 插值，两者互斥。
* 猎鹰单列为 (T,) 数组，valid 由二维重建是否成功决定。
* 所有速度均为局部 ENU 米制下的 m/s，时间单位为秒。

参数与规则见 docs/preprocessing.md。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

DT = 0.2                    # 采样间隔 (s)
SG_WINDOW, SG_ORDER = 7, 2  # Savitzky-Golay 窗长 (帧) 与多项式阶数
MAXFILL = 5                 # 允许插值的内部缺口上限 (帧)，即 1 s
TAKEOFF_SPEED = 10.0        # 起飞判定阈值 (m/s)
TAKEOFF_HOLD = 5            # 阈值需保持的帧数，即 1 s
FALCON_MIN_BIRDS = 3        # 二维重建至少需要的个体数
SCHEMA_VERSION = 3
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0


def find_runs(ok: np.ndarray) -> list[tuple[int, int]]:
    """返回布尔序列中连续 True 段的 [start, end) 列表。"""
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def enu_xy(lon, lat, lon0, lat0):
    """经纬度 -> 局部 ENU 米制 (x 东, y 北)。"""
    x = (lon - lon0) * np.cos(np.radians(lat0)) * M_PER_DEG_LON
    y = (lat - lat0) * M_PER_DEG_LAT
    return x, y


def fill_short_gaps(X, Y, maxlen=MAXFILL):
    """用 PCHIP 填充 <= maxlen 帧的内部缺口；首尾缺口不外推。

    返回 (X_filled, Y_filled, filled_mask)，X 与 Y 的缺失位置必须一致。
    """
    if not np.array_equal(np.isnan(X), np.isnan(Y)):
        raise ValueError("X 与 Y 的缺失模式不一致")
    Xf, Yf = X.copy(), Y.copy()
    filled = np.zeros(X.shape, dtype=bool)
    T = X.shape[0]
    for j in range(X.shape[1]):
        ok = ~np.isnan(X[:, j])
        if ok.sum() < 2:
            continue
        runs = find_runs(ok)
        for (p_st, p_en), (n_st, n_en) in zip(runs, runs[1:]):
            st, en = p_en, n_st  # 缺口位于相邻两个有效段之间
            if en - st > maxlen:
                continue
            idx = np.arange(T)
            m = ok & (idx >= p_en - 4) & (idx < n_st + 4)
            if m.sum() < 2:
                continue
            Xf[st:en, j] = PchipInterpolator(idx[m], X[m, j])(idx[st:en])
            Yf[st:en, j] = PchipInterpolator(idx[m], Y[m, j])(idx[st:en])
            filled[st:en, j] = True
    return Xf, Yf, filled


def sg_velocity(P, dt=DT, window=SG_WINDOW, order=SG_ORDER):
    """在 valid|filled 连续段上求 Savitzky-Golay 一阶导；短于窗长的段为 NaN。"""
    V = np.full(P.shape, np.nan)
    for j in range(P.shape[1]):
        for st, en in find_runs(~np.isnan(P[:, j])):
            if en - st >= window:
                V[st:en, j] = savgol_filter(
                    P[st:en, j], window, order, deriv=1, delta=dt, mode="interp"
                )
    return V


def falcon_2d(X, Y, dist2pred):
    """逐时刻解 d² = (Xf-x)² + (Yf-y)² + h²，重建猎鹰平面位置与竖直距离。

    最小二乘的常数项为 Xf² + Yf² + h²，故 h = sqrt(c - Xf² - Yf²)（截断到 0）。
    返回 (FX, FY, H, RESID, HCLIP)，不可解时刻前四个为 NaN、HCLIP 为 False：
      RESID = 逐帧最小二乘残差 rms（单位 m²，即距离平方的残差；物理锚点：
              距离 d 处 dist2pred 舍入误差 δ 产生的 d² 误差约 2·d·δ）
      HCLIP = 该帧 h²<0 被截断为 0
    """
    T = X.shape[0]
    FX, FY, H, RESID = (np.full(T, np.nan) for _ in range(4))
    HCLIP = np.zeros(T, dtype=bool)
    for i in range(T):
        ok = ~np.isnan(dist2pred[i]) & ~np.isnan(X[i]) & ~np.isnan(Y[i])
        if ok.sum() < FALCON_MIN_BIRDS:
            continue
        A = np.c_[-2.0 * X[i, ok], -2.0 * Y[i, ok], np.ones(ok.sum())]
        b = dist2pred[i, ok] ** 2 - X[i, ok] ** 2 - Y[i, ok] ** 2
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        FX[i], FY[i] = sol[0], sol[1]
        h2 = sol[2] - sol[0] ** 2 - sol[1] ** 2
        HCLIP[i] = h2 < 0.0
        H[i] = np.sqrt(max(h2, 0.0))
        RESID[i] = np.sqrt(np.mean((b - A @ sol) ** 2))
    return FX, FY, H, RESID, HCLIP


def takeoff_index(speed):
    """群体中位速度首次 > 阈值且保持 HOLD 帧的帧号；找不到返回 0。"""
    s = np.asarray(speed, dtype=float)
    med = np.full(s.shape[0], np.nan)
    enough = np.sum(~np.isnan(s), axis=1) >= 3
    if enough.any():
        with np.errstate(all="ignore"):
            med[enough] = np.nanmedian(s[enough], axis=1)
    for i in range(s.shape[0] - TAKEOFF_HOLD + 1):
        win = med[i:i + TAKEOFF_HOLD]
        if np.all(win > TAKEOFF_SPEED):
            return i
    return 0


def build_flight(x: pd.DataFrame) -> dict:
    """把一次飞行的原始长表处理成数组字典（不含文件 I/O）。"""
    x = x.sort_values(["pigeon", "time"])
    times = np.sort(x["time"].unique())
    birds = np.sort(x["pigeon"].unique())
    T, N = len(times), len(birds)
    ti = {t: i for i, t in enumerate(times)}

    # 长表 -> (T, N) 矩阵
    lon = np.full((T, N), np.nan)
    lat = np.full((T, N), np.nan)
    spd = np.full((T, N), np.nan)
    d2p = np.full((T, N), np.nan)
    hdg = np.full((T, N), np.nan)
    for j, b in enumerate(birds):
        xb = x[x["pigeon"] == b]
        ii = [ti[t] for t in xb["time"]]
        lon[ii, j] = xb["lon"].to_numpy()
        lat[ii, j] = xb["lat"].to_numpy()
        spd[ii, j] = xb["speed"].to_numpy()
        d2p[ii, j] = xb["dist2pred"].to_numpy()
        hdg[ii, j] = xb["focal_head"].to_numpy()

    # 原点取首个有有效定位时刻的群体质心
    i0 = np.flatnonzero(~np.isnan(lon).all(axis=1))[0]
    lon0, lat0 = np.nanmean(lon[i0]), np.nanmean(lat[i0])
    X, Y = enu_xy(lon, lat, lon0, lat0)

    # focal_head 是 GPS 航向约定（弧度，0=北、顺时针，值域 [-π, π]），
    # 转 ENU 数学角（弧度，0=东、逆时针）：h_enu = π/2 - h
    HENU = np.where(
        np.isfinite(hdg),
        np.remainder(np.pi / 2.0 - hdg + np.pi, 2.0 * np.pi) - np.pi,
        np.nan,
    )

    Xf, Yf, filled = fill_short_gaps(X, Y)
    VX, VY = sg_velocity(Xf), sg_velocity(Yf)

    FX, FY, FH, FRES, FHCLIP = falcon_2d(X, Y, d2p)
    falcon_valid = np.isfinite(FX)
    FVX = sg_velocity(FX[:, None])[:, 0]
    FVY = sg_velocity(FY[:, None])[:, 0]
    FVH = sg_velocity(FH[:, None])[:, 0]
    PR = sg_velocity(d2p)

    trim = takeoff_index(spd)
    sl = slice(trim, None)

    return dict(
        schema_version=SCHEMA_VERSION,
        flight=int(x["study.flight"].iloc[0]),
        condition=str(x["condition"].iloc[0]),
        dt=DT,
        times=times[sl],
        pigeon_ids=birds,
        X=Xf[sl], Y=Yf[sl],
        VX=VX[sl], VY=VY[sl],
        heading_enu=HENU[sl],
        valid=(~np.isnan(X))[sl],
        filled=filled[sl],
        falcon_valid=falcon_valid[sl],
        falcon_X=FX[sl], falcon_Y=FY[sl],
        falcon_VX=FVX[sl], falcon_VY=FVY[sl],
        falcon_h=FH[sl], falcon_Vh=FVH[sl],
        falcon_residual=FRES[sl],
        falcon_h_clipped=FHCLIP[sl],
        pred_dist=d2p[sl], pred_rate=PR[sl],
        trim_frame=int(trim),
        origin_lon=float(lon0),
        origin_lat=float(lat0),
    )


def qc_report(out: dict) -> dict:
    """单次飞行的质检指标与不变量检查。"""
    X, Y, valid, filled = out["X"], out["Y"], out["valid"], out["filled"]
    observed = valid | filled
    if np.any(valid & filled):
        raise AssertionError("valid 与 filled 重叠")
    if not np.array_equal(np.isnan(X), np.isnan(Y)):
        raise AssertionError("X 与 Y 缺失模式不一致")
    if not np.array_equal(~np.isnan(X), observed):
        raise AssertionError("位置缺失与掩码不一致")

    spd = np.hypot(out["VX"], out["VY"])
    spd = spd[np.isfinite(spd)]
    pd_ = out["pred_dist"]
    pr_ = out["pred_rate"]
    fh = out["falcon_h"]
    if out["condition"] == "c" and (np.isfinite(pd_).any() or np.isfinite(fh).any()):
        raise AssertionError("对照飞行不应含天敌距离")

    hen = out["heading_enu"]
    n_valid = int(valid.sum())
    heading_cov = 100.0 * float(np.isfinite(hen).sum()) / max(n_valid, 1)

    fres = out["falcon_residual"]
    fres_ok = fres[np.isfinite(fres)]
    fres_med = float(np.sqrt(np.median(fres_ok))) if fres_ok.size else np.nan
    fres_p90 = float(np.sqrt(np.percentile(fres_ok, 90))) if fres_ok.size else np.nan
    n_clip = int(np.sum(out["falcon_valid"] & out["falcon_h_clipped"]))

    return dict(
        flight=out["flight"],
        condition=out["condition"],
        N=len(out["pigeon_ids"]),
        T=len(out["times"]),
        dur_s=round(float(out["times"][-1] - out["times"][0]) + DT, 1),
        missing_pct=round(100.0 * (~observed).mean(), 1),
        filled_pct=round(100.0 * filled.mean(), 1),
        trim_s=round(float(out["times"][0]), 1),
        speed_p01=round(float(np.percentile(spd, 1)), 1) if spd.size else np.nan,
        speed_p99=round(float(np.percentile(spd, 99)), 1) if spd.size else np.nan,
        heading_cov_pct=round(heading_cov, 1),
        falcon_frames=int(out["falcon_valid"].sum()),
        falcon_h_clipped_frames=n_clip,
        falcon_resid_med_m=round(fres_med, 2) if np.isfinite(fres_med) else np.nan,
        falcon_resid_p90_m=round(fres_p90, 2) if np.isfinite(fres_p90) else np.nan,
        pred_cov_pct=round(100.0 * np.isfinite(pd_).mean(), 1),
        pred_rate_cov_pct=round(100.0 * np.isfinite(pr_).mean(), 1),
        falcon_h_med=round(float(np.nanmedian(fh)), 1) if np.isfinite(fh).any() else np.nan,
        falcon_h_max=round(float(np.nanmax(fh)), 1) if np.isfinite(fh).any() else np.nan,
    )
