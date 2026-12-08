"""飞行级数据：缺失掩码、加速度目标、窗口/帧 batch 构造（numpy only）。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from common.flights import load_flight_view
from common.tracks import DEFAULT_DATA


@dataclass
class FlightData:
    view: object
    pos: np.ndarray       # (T,N,2) float32, 缺失为 NaN
    vel: np.ndarray       # (T,N,2) float32, 缺失为 NaN
    train_mask: np.ndarray
    init_mask: np.ndarray
    eval_mask: np.ndarray
    accel: np.ndarray     # (T,N,2) float32, 平滑差分
    accel_mask: np.ndarray
    falcon_pos: np.ndarray   # (T,2) 因果零阶保持
    falcon_vel: np.ndarray
    falcon_valid: np.ndarray

    @property
    def flight(self):
        return int(self.view.flight)

    @property
    def condition(self):
        return str(self.view.condition)

    @property
    def n_frames(self):
        return int(self.view.n_frames)

    @property
    def n_birds(self):
        return int(self.view.n_birds)

    @property
    def t(self):
        return self.view.t

    @property
    def observed(self):
        return self.view.observed

    @property
    def holdout(self):
        return self.view.holdout

    @property
    def dt(self):
        return float(self.view.dt)


def _smooth_accel(view, window):
    T, N = view.t.size, view.pigeon_ids.size
    acc = np.full((T, N, 2), np.nan, dtype=np.float32)
    mask = np.zeros((T, N), dtype=bool)
    win = int(window) if int(window) % 2 == 1 else int(window) + 1
    win = max(3, win)
    for j in range(N):
        obs = view.observed[:, j] & np.isfinite(view.vx[:, j]) & np.isfinite(view.vy[:, j])
        k = 0
        while k < T:
            if not obs[k]:
                k += 1
                continue
            e = k
            while e + 1 < T and obs[e + 1]:
                e += 1
            n = e - k + 1
            if n >= 3:
                w = min(win, n if n % 2 == 1 else n - 1)
                if w >= 3:
                    vx = savgol_filter(view.vx[k:e + 1, j], w, 2)
                    vy = savgol_filter(view.vy[k:e + 1, j], w, 2)
                else:
                    vx = view.vx[k:e + 1, j]
                    vy = view.vy[k:e + 1, j]
                ax = np.gradient(vx, view.t[k:e + 1])
                ay = np.gradient(vy, view.t[k:e + 1])
                acc[k:e + 1, j, 0] = ax
                acc[k:e + 1, j, 1] = ay
                mask[k:e + 1, j] = True
            k = e + 1
    return acc, mask


def _hold_falcon(view):
    T = view.t.size
    pos = np.zeros((T, 2), dtype=np.float32)
    vel = np.zeros((T, 2), dtype=np.float32)
    valid = np.zeros(T, dtype=bool)
    last = None
    for k in range(T):
        ok = bool(view.falcon_valid[k]) and np.isfinite(view.falcon_x[k]) \
            and np.isfinite(view.falcon_y[k])
        if ok:
            last = (np.array([view.falcon_x[k], view.falcon_y[k]], dtype=np.float32),
                    np.array([view.falcon_vx[k], view.falcon_vy[k]], dtype=np.float32))
        if last is not None:
            pos[k], vel[k] = last
            valid[k] = True
    vel[~np.isfinite(vel)] = 0.0
    return pos, vel, valid


def load_flight_data(fid, cfg):
    v = load_flight_view(fid, data_dir=cfg.data.data_dir or DEFAULT_DATA,
                         holdout_frac=cfg.data.holdout_frac, seed=cfg.data.seed)
    pos = np.stack([v.x, v.y], axis=-1).astype(np.float32)
    vel = np.stack([v.vx, v.vy], axis=-1).astype(np.float32)
    acc, acc_mask = _smooth_accel(v, cfg.train.accel_window)
    fpos, fvel, fvalid = _hold_falcon(v)
    return FlightData(
        view=v, pos=pos, vel=vel,
        train_mask=v.train_mask(), init_mask=v.init_mask(), eval_mask=v.eval_mask(),
        accel=acc, accel_mask=acc_mask,
        falcon_pos=fpos, falcon_vel=fvel, falcon_valid=fvalid,
    )


def load_centroid(fid, cfg):
    """预处理的群体质心轨迹（preprocess/scripts/build_centroid.py 产物）。"""
    base = Path(cfg.data.data_dir or DEFAULT_DATA) / "centroid"
    hits = sorted(base.glob(f"flight_{int(fid):03d}_*.npz"))
    if not hits:
        raise FileNotFoundError(f"no centroid npz for flight {fid} under {base}")
    z = np.load(hits[0])
    keys = ["times", "dt", "x", "y", "x_filled", "y_filled", "vx", "vy",
            "valid", "filled", "n_obs", "f_obs"]
    out = {k: np.asarray(z[k]) for k in keys}
    out["min_obs_frac"] = float(z["min_obs_frac"])
    out["path"] = str(hits[0])
    return out


def velocity_at(fd, k, j, reach=3):
    """优先用预处理速度；NaN 时用邻近观测差分，再退化为 0。"""
    v = fd.vel[k, j]
    if np.isfinite(v).all():
        return v.astype(np.float32)
    t = fd.t
    for d in range(1, reach + 1):
        for k2 in (k - d, k + d):
            if 0 <= k2 < fd.n_frames and fd.view.observed[k2, j]:
                p2 = fd.pos[k2, j]
                if np.isfinite(p2).all():
                    return ((fd.pos[k, j] - p2) / (t[k] - t[k2])).astype(np.float32)
    return np.zeros(2, dtype=np.float32)


def candidate_starts(fd, length, init_key, loss_key, cfg,
                     min_active=None, min_obs=None):
    init = getattr(fd, init_key)
    loss = getattr(fd, loss_key)
    min_active = cfg.train.min_start_active if min_active is None else min_active
    min_obs = cfg.train.min_window_obs if min_obs is None else min_obs
    starts = []
    for s in range(0, fd.n_frames - length + 1):
        if int(init[s].sum()) < min_active:
            continue
        if int(loss[s + 1:s + length].sum()) < min_obs:
            continue
        starts.append(s)
    return np.asarray(starts, dtype=np.int64)


def frame_batch(samples, cfg):
    """samples: [(fd, k), ...]；返回单帧 batch（numpy）。"""
    max_n = max(fd.n_birds for fd, _ in samples)
    B = len(samples)
    pos = np.zeros((B, max_n, 2), dtype=np.float32)
    vel = np.zeros_like(pos)
    active = np.zeros((B, max_n), dtype=bool)
    acc = np.zeros_like(pos)
    acc_mask = np.zeros((B, max_n), dtype=bool)
    fpos = np.zeros((B, 2), dtype=np.float32)
    fvel = np.zeros_like(fpos)
    fvalid = np.zeros(B, dtype=bool)
    for b, (fd, k) in enumerate(samples):
        n = fd.n_birds
        pos[b, :n] = np.nan_to_num(fd.pos[k, :n], nan=0.0)
        vel[b, :n] = np.nan_to_num(fd.vel[k, :n], nan=0.0)
        active[b, :n] = fd.train_mask[k, :n] & np.isfinite(fd.pos[k, :n]).all(-1)
        acc[b, :n] = np.nan_to_num(fd.accel[k, :n], nan=0.0)
        acc_mask[b, :n] = fd.accel_mask[k, :n] & active[b, :n]
        fpos[b] = fd.falcon_pos[k]
        fvel[b] = fd.falcon_vel[k]
        fvalid[b] = fd.falcon_valid[k]
    return {"pos": pos, "vel": vel, "active": active, "accel": acc,
            "accel_mask": acc_mask, "falcon_pos": fpos,
            "falcon_vel": fvel, "falcon_valid": fvalid}


def window_batch(samples, length, cfg, init_key="train_mask", loss_key="train_mask",
                 inject_starts=None):
    """samples: [(fd, start), ...]；输出定长窗口 batch（numpy）。

    inject_starts: 可选，逐样本的额外注入帧偏移（用于阶段 2 multiple shooting）。
    """
    max_n = max(fd.n_birds for fd, _ in samples)
    B = len(samples)
    pos = np.zeros((B, length, max_n, 2), dtype=np.float32)
    vel = np.zeros_like(pos)
    mask = np.zeros((B, length, max_n), dtype=bool)
    vel_mask = np.zeros((B, length, max_n), dtype=bool)
    init_pos = np.zeros((B, max_n, 2), dtype=np.float32)
    init_vel = np.zeros_like(init_pos)
    init_active = np.zeros((B, max_n), dtype=bool)
    inj_mask = np.zeros((B, length, max_n), dtype=bool)
    inj_pos = np.zeros_like(pos)
    inj_vel = np.zeros_like(pos)
    fpos = np.zeros((B, length, 2), dtype=np.float32)
    fvel = np.zeros_like(fpos)
    fvalid = np.zeros((B, length), dtype=bool)

    for b, (fd, s) in enumerate(samples):
        n = fd.n_birds
        frames = slice(s, s + length)
        raw = fd.pos[frames, :n]
        rawvel = fd.vel[frames, :n]
        pos[b, :, :n] = np.nan_to_num(raw, nan=0.0)
        vel[b, :, :n] = np.nan_to_num(rawvel, nan=0.0)
        init = getattr(fd, init_key)[s, :n]
        loss = getattr(fd, loss_key)[frames, :n]
        ok = np.isfinite(raw).all(-1)
        mask[b, :, :n] = loss & ok
        vel_mask[b, :, :n] = loss & np.isfinite(rawvel).all(-1)
        init_active[b, :n] = init & np.isfinite(fd.pos[s, :n]).all(-1)

        for j in range(n):
            hit = np.flatnonzero(getattr(fd, init_key)[frames, j] & np.isfinite(raw[:, j]).all(-1))
            if hit.size == 0:
                continue
            k0 = int(hit[0])
            inj_mask[b, k0, j] = True
            inj_pos[b, k0, j] = np.nan_to_num(fd.pos[s + k0, j], nan=0.0)
            inj_vel[b, k0, j] = velocity_at(fd, s + k0, j)

        if inject_starts is not None and inject_starts[b] is not None:
            for off in inject_starts[b]:
                k0 = int(off)
                if k0 < 0 or k0 >= length:
                    continue
                obs = getattr(fd, init_key)[s + k0, :n] & np.isfinite(raw[k0]).all(-1)
                for j in np.flatnonzero(obs):
                    inj_mask[b, k0, j] = True
                    inj_pos[b, k0, j] = np.nan_to_num(fd.pos[s + k0, j], nan=0.0)
                    inj_vel[b, k0, j] = velocity_at(fd, s + k0, int(j))

        init_pos[b, :n] = np.nan_to_num(fd.pos[s, :n], nan=0.0)
        for j in range(n):
            if init_active[b, j]:
                init_vel[b, j] = velocity_at(fd, s, j)

        fpos[b] = fd.falcon_pos[frames]
        fvel[b] = fd.falcon_vel[frames]
        fvalid[b] = fd.falcon_valid[frames]

    return {"pos": pos, "vel": vel, "mask": mask, "vel_mask": vel_mask,
            "init_pos": init_pos, "init_vel": init_vel,
            "init_active": init_active, "inj_mask": inj_mask, "inj_pos": inj_pos,
            "inj_vel": inj_vel, "falcon_pos": fpos, "falcon_vel": fvel,
            "falcon_valid": fvalid,
            "dt": np.asarray([fd.dt for fd, _ in samples], dtype=np.float32)}


def full_batch(fd, cfg):
    """严格 rollout 的整段输入；从最早的非 holdout 观测帧开始。"""
    first = []
    for j in range(fd.n_birds):
        hit = np.flatnonzero(fd.init_mask[:, j])
        if hit.size:
            first.append(int(hit[0]))
    if not first:
        raise ValueError(f"flight {fd.flight}: no init observations")
    start = min(first)
    length = fd.n_frames - start
    batch = window_batch([(fd, start)], length, cfg, init_key="init_mask",
                         loss_key="eval_mask")
    batch["start"] = start
    batch["eval_mask"] = fd.eval_mask[start:]
    batch["observed"] = fd.view.observed[start:]
    batch["pigeon_ids"] = fd.view.pigeon_ids
    batch["flight"] = fd.flight
    batch["condition"] = fd.condition
    batch["times"] = fd.t[start:]
    batch["true_pos"] = np.nan_to_num(fd.pos[start:], nan=0.0)
    return batch
