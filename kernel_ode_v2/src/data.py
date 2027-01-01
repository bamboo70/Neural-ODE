"""飞行级数据（schema v3）：掩码、加速度目标、falcon_ok、窗口/帧采样（numpy only）。

schema v3 新增字段的用法：
  * heading_enu (T,N)：焦点鸟身体系极轴；缺失 NaN，缺失帧该鸟不进损失、不当焦点鸟。
  * falcon_residual / falcon_h_clipped：falcon_ok = falcon_valid & ~h_clipped
    & (residual < τ)，τ 写配置、加载时现算（改 τ 不重跑预处理）。
  * 坏帧整帧屏蔽天敌输入（天敌状态每帧一个量）。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from common.tracks import DEFAULT_DATA

EPS_HORIZ = 0.5        # 天敌水平距离最小可信值 (m)：d3²-h² 低于 (EPS_HORIZ)² 的鸟该帧屏蔽
MIN_RUN = 3            # 加速度目标：连续有效段最少帧数


@dataclass
class FlightData:
    flight: int
    condition: str
    t: np.ndarray            # (T,) s
    dt: float
    pigeon_ids: np.ndarray   # (N,)
    pos: np.ndarray          # (T,N,2) float32，缺失 NaN
    vel: np.ndarray          # (T,N,2) float32
    heading: np.ndarray      # (T,N) float32 heading_enu，缺失 NaN
    observed: np.ndarray     # (T,N) bool = valid & ~filled & finite（帧级 holdout 已取消）
    accel: np.ndarray        # (T,N,2) float32 平滑差分目标
    accel_mask: np.ndarray   # (T,N) bool
    falcon_ok: np.ndarray    # (T,) bool 帧级：valid & ~h_clipped & finite & (residual<τ) & 速度/高度有限
    falcon_x: np.ndarray     # (T,)
    falcon_y: np.ndarray     # (T,)
    falcon_h: np.ndarray     # (T,)
    falcon_vx: np.ndarray    # (T,)
    falcon_vy: np.ndarray    # (T,)
    falcon_vh: np.ndarray    # (T,)
    pred_dist: np.ndarray    # (T,N) 逐鸽三维距离 (m)
    pred_rate: np.ndarray    # (T,N) 距离变化率 (m/s)

    @property
    def n_frames(self):
        return int(self.t.size)

    @property
    def n_birds(self):
        return int(self.pigeon_ids.size)


def compute_falcon_ok(valid, clipped, residual, tau):
    """falcon_ok = falcon_valid & ~h_clipped & residual 有限且 < τ。"""
    return valid & ~clipped & np.isfinite(residual) & (residual < tau)


def _smooth_accel(view_t, vx, vy, observed, window):
    """SG 平滑速度后 np.gradient：加速度目标（与旧版一致）。"""
    T, N = vx.shape
    acc = np.full((T, N, 2), np.nan, dtype=np.float32)
    mask = np.zeros((T, N), dtype=bool)
    win = int(window) if int(window) % 2 == 1 else int(window) + 1
    win = max(3, win)
    for j in range(N):
        obs = observed[:, j] & np.isfinite(vx[:, j]) & np.isfinite(vy[:, j])
        k = 0
        while k < T:
            if not obs[k]:
                k += 1
                continue
            e = k
            while e + 1 < T and obs[e + 1]:
                e += 1
            n = e - k + 1
            if n >= MIN_RUN:
                w = min(win, n if n % 2 == 1 else n - 1)
                if w >= 3:
                    sx = savgol_filter(vx[k:e + 1, j], w, 2)
                    sy = savgol_filter(vy[k:e + 1, j], w, 2)
                else:
                    sx = vx[k:e + 1, j]
                    sy = vy[k:e + 1, j]
                ax = np.gradient(sx, view_t[k:e + 1])
                ay = np.gradient(sy, view_t[k:e + 1])
                acc[k:e + 1, j, 0] = ax
                acc[k:e + 1, j, 1] = ay
                mask[k:e + 1, j] = True
            k = e + 1
    return acc, mask


def load_flight(fid, cfg):
    """读 v3 npz -> FlightData；falcon_ok 由配置 τ 现算。"""
    base = Path(cfg.data.data_dir) if cfg.data.data_dir else DEFAULT_DATA
    hits = list(Path(base).glob(f"flight_{int(fid):03d}_*.npz"))
    if not hits:
        raise FileNotFoundError(f"no npz for flight {fid} under {base}")
    z = np.load(hits[0])
    if int(z["schema_version"]) < 3:
        raise ValueError(
            f"flight {fid}: schema v{z['schema_version']} < 3，请先跑 v3 预处理")

    x = np.asarray(z["X"], dtype=float)
    y = np.asarray(z["Y"], dtype=float)
    vx = np.asarray(z["VX"], dtype=float)
    vy = np.asarray(z["VY"], dtype=float)
    valid = np.asarray(z["valid"], dtype=bool)
    filled = np.asarray(z["filled"], dtype=bool)
    observed = valid & ~filled & np.isfinite(x) & np.isfinite(y)

    acc, acc_mask = _smooth_accel(
        np.asarray(z["times"], dtype=float), vx, vy, observed,
        cfg.train.accel_window)

    f_valid = np.asarray(z["falcon_valid"], dtype=bool)
    f_clip = np.asarray(z["falcon_h_clipped"], dtype=bool)
    f_res = np.asarray(z["falcon_residual"], dtype=float)
    falcon_ok = compute_falcon_ok(f_valid, f_clip, f_res, cfg.data.falcon_tau)

    def fcol(name):
        return np.asarray(z[name], dtype=float)

    fx, fy, fh = fcol("falcon_X"), fcol("falcon_Y"), fcol("falcon_h")
    fvx, fvy, fvh = fcol("falcon_VX"), fcol("falcon_VY"), fcol("falcon_Vh")
    falcon_ok &= (np.isfinite(fx) & np.isfinite(fy) & np.isfinite(fh)
                  & np.isfinite(fvx) & np.isfinite(fvy) & np.isfinite(fvh))

    return FlightData(
        flight=int(z["flight"]),
        condition=str(z["condition"]),
        t=np.asarray(z["times"], dtype=float),
        dt=float(z["dt"]),
        pigeon_ids=np.asarray(z["pigeon_ids"], dtype=int),
        pos=np.stack([x, y], axis=-1).astype(np.float32),
        vel=np.stack([vx, vy], axis=-1).astype(np.float32),
        heading=np.asarray(z["heading_enu"], dtype=float).astype(np.float32),
        observed=observed,
        accel=acc, accel_mask=acc_mask,
        falcon_ok=falcon_ok,
        falcon_x=fx, falcon_y=fy, falcon_h=fh,
        falcon_vx=fvx, falcon_vy=fvy, falcon_vh=fvh,
        pred_dist=np.asarray(z["pred_dist"], dtype=float).astype(np.float32),
        pred_rate=np.asarray(z["pred_rate"], dtype=float).astype(np.float32),
    )


def velocity_at(fd, k, j, reach=3):
    """优先用预处理速度；NaN 时用邻近观测差分，再退化为 0。"""
    v = fd.vel[k, j]
    if np.isfinite(v).all():
        return v.astype(np.float32)
    for d in range(1, reach + 1):
        for k2 in (k - d, k + d):
            if 0 <= k2 < fd.n_frames and fd.observed[k2, j]:
                p2 = fd.pos[k2, j]
                if np.isfinite(p2).all():
                    return ((fd.pos[k, j] - p2) / (fd.t[k] - fd.t[k2])).astype(np.float32)
    return np.zeros(2, dtype=np.float32)


def candidate_starts(fd, length, min_active, min_obs):
    """窗口起点：帧 s 观测鸟数 ≥ min_active，且 [s+1, s+length) 内观测帧数 ≥ min_obs。"""
    obs = fd.observed
    starts = []
    for s in range(0, fd.n_frames - length + 1):
        if int(obs[s].sum()) < min_active:
            continue
        if int(obs[s + 1:s + length].sum()) < min_obs:
            continue
        starts.append(s)
    return np.asarray(starts, dtype=np.int64)


def _nan0(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0).astype(np.float32)


def frame_batch(samples):
    """单帧 batch（0a/0b 用）。samples: [(fd, k), ...] -> numpy 字典。"""
    max_n = max(fd.n_birds for fd, _ in samples)
    B = len(samples)
    pos = np.zeros((B, max_n, 2), dtype=np.float32)
    vel = np.zeros_like(pos)
    heading = np.zeros((B, max_n), dtype=np.float32)
    heading_ok = np.zeros((B, max_n), dtype=bool)
    observed = np.zeros((B, max_n), dtype=bool)
    vel_ok = np.zeros((B, max_n), dtype=bool)
    accel = np.zeros_like(pos)
    accel_mask = np.zeros((B, max_n), dtype=bool)
    f_ok = np.zeros(B, dtype=bool)
    f_x = np.zeros(B, dtype=np.float32)
    f_y = np.zeros(B, dtype=np.float32)
    f_h = np.zeros(B, dtype=np.float32)
    f_vx = np.zeros(B, dtype=np.float32)
    f_vy = np.zeros(B, dtype=np.float32)
    f_vh = np.zeros(B, dtype=np.float32)
    pred_dist = np.zeros((B, max_n), dtype=np.float32)
    pred_rate = np.zeros((B, max_n), dtype=np.float32)
    pred_finite = np.zeros((B, max_n), dtype=bool)
    for b, (fd, k) in enumerate(samples):
        n = fd.n_birds
        pos[b, :n] = _nan0(fd.pos[k, :n])
        vel[b, :n] = _nan0(fd.vel[k, :n])
        heading[b, :n] = _nan0(fd.heading[k, :n])
        heading_ok[b, :n] = np.isfinite(fd.heading[k, :n])
        observed[b, :n] = fd.observed[k, :n]
        vel_ok[b, :n] = fd.observed[k, :n] & np.isfinite(fd.vel[k, :n]).all(-1)
        accel[b, :n] = _nan0(fd.accel[k, :n])
        accel_mask[b, :n] = fd.accel_mask[k, :n]
        f_ok[b] = fd.falcon_ok[k]
        f_x[b] = _nan0(fd.falcon_x[k])
        f_y[b] = _nan0(fd.falcon_y[k])
        f_h[b] = _nan0(fd.falcon_h[k])
        f_vx[b] = _nan0(fd.falcon_vx[k])
        f_vy[b] = _nan0(fd.falcon_vy[k])
        f_vh[b] = _nan0(fd.falcon_vh[k])
        pred_dist[b, :n] = _nan0(fd.pred_dist[k, :n])
        pred_rate[b, :n] = _nan0(fd.pred_rate[k, :n])
        pred_finite[b, :n] = (np.isfinite(fd.pred_dist[k, :n])
                              & np.isfinite(fd.pred_rate[k, :n]))
    falcon = dict(ok=f_ok, x=f_x, y=f_y, h=f_h, vx=f_vx, vy=f_vy, vh=f_vh,
                  pred_dist=pred_dist, pred_rate=pred_rate,
                  pred_finite=pred_finite)
    return {"pos": pos, "vel": vel, "heading": heading, "heading_ok": heading_ok,
            "observed": observed, "vel_ok": vel_ok, "accel": accel,
            "accel_mask": accel_mask, "falcon": falcon}


def window_tensors(fd, start, length, anchors=None):
    """窗口真值表（teacher forcing 用）：逐帧真值 + 注入掩码。

    anchors: 可选重锚帧偏移列表（阶段 2 multiple shooting）。
    返回 numpy 字典（形状 (L,N,...)，falcon 为 (L,) 或 (L,N)）。
    """
    L = length
    frames = slice(start, start + length)
    n = fd.n_birds
    pos_t = _nan0(fd.pos[frames, :n])
    vel_t = _nan0(fd.vel[frames, :n])
    heading = _nan0(fd.heading[frames, :n])
    heading_ok = np.isfinite(fd.heading[frames, :n])
    observed = fd.observed[frames, :n].copy()
    vel_ok = observed & np.isfinite(fd.vel[frames, :n]).all(-1)

    inj = np.zeros((L, n), dtype=bool)
    inj_pos = np.zeros((L, n, 2), dtype=np.float32)
    inj_vel = np.zeros((L, n, 2), dtype=np.float32)
    for j in range(n):
        hit = np.flatnonzero(observed[:, j])
        if hit.size == 0:
            continue
        k0 = int(hit[0])
        inj[k0, j] = True
        inj_pos[k0, j] = pos_t[k0, j]
        inj_vel[k0, j] = velocity_at(fd, start + k0, j)
    if anchors:
        for off in anchors:
            if 0 <= off < L:
                m = observed[off]
                inj[off, m] = True
                inj_pos[off, m] = pos_t[off, m]
                for j in np.flatnonzero(m):
                    inj_vel[off, j] = velocity_at(fd, start + off, j)

    fok = fd.falcon_ok[frames].copy()
    falcon = dict(
        ok=fok,
        x=_nan0(fd.falcon_x[frames]), y=_nan0(fd.falcon_y[frames]),
        h=_nan0(fd.falcon_h[frames]),
        vx=_nan0(fd.falcon_vx[frames]), vy=_nan0(fd.falcon_vy[frames]),
        vh=_nan0(fd.falcon_vh[frames]),
        pred_dist=_nan0(fd.pred_dist[frames, :n]),
        pred_rate=_nan0(fd.pred_rate[frames, :n]),
        pred_finite=(np.isfinite(fd.pred_dist[frames, :n])
                     & np.isfinite(fd.pred_rate[frames, :n])),
    )
    return {"pos_t": pos_t, "vel_t": vel_t, "heading": heading,
            "heading_ok": heading_ok, "observed": observed, "vel_ok": vel_ok,
            "inj": inj, "inj_pos": inj_pos, "inj_vel": inj_vel,
            "falcon": falcon, "dt": float(fd.dt), "start": int(start),
            "length": L}


def full_tensors(fd, anchors=None):
    """严格 rollout 的整段输入：从最早的首个观测帧开始。"""
    first = []
    for j in range(fd.n_birds):
        hit = np.flatnonzero(fd.observed[:, j])
        if hit.size:
            first.append(int(hit[0]))
    if not first:
        raise ValueError(f"flight {fd.flight}: no observations")
    start = int(min(first))
    win = window_tensors(fd, start, fd.n_frames - start, anchors=anchors)
    return win


def falcon_bird_mask(fd, k):
    """帧 k 各鸟天敌特征可用性（不含 heading/observed 条件，调用方自行交集）。"""
    if not fd.falcon_ok[k]:
        return np.zeros(fd.n_birds, dtype=bool)
    d3 = fd.pred_dist[k]
    h = fd.falcon_h[k]
    h2 = d3 * d3 - h * h
    return (np.isfinite(d3) & np.isfinite(fd.pred_rate[k])
            & np.isfinite(h) & (h2 > EPS_HORIZ * EPS_HORIZ))


def frame_samples_0a(fd, cfg):
    """0a 样本帧：仅 c 航班，加速度有效 & 焦点鸟 heading/速度有限。"""
    m = fd.accel_mask & np.isfinite(fd.heading) & fd.observed \
        & np.isfinite(fd.vel).all(-1)
    return [(fd, int(k)) for k in np.flatnonzero(m.any(axis=1))]


def frame_samples_0b(fd, cfg):
    """0b-lite 样本帧：falcon_ok 帧且帧内至少一只鸟天敌特征可用。"""
    out = []
    for k in np.flatnonzero(fd.falcon_ok):
        m = falcon_bird_mask(fd, k) & fd.accel_mask[k] & fd.observed[k] \
            & np.isfinite(fd.heading[k]) & np.isfinite(fd.vel[k]).all(-1)
        if m.any():
            out.append((fd, int(k)))
    return out
