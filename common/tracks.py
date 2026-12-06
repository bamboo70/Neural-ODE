"""逐个体轨迹视图：读取预处理 npz，提供留出划分与归一化常数。

仅依赖 numpy；torch 相关逻辑不进入本模块。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


@dataclass
class Track:
    flight: int
    pigeon_id: int
    condition: str
    t: np.ndarray        # (T,) s
    x: np.ndarray        # (T,) m
    y: np.ndarray        # (T,) m
    valid: np.ndarray    # (T,) bool，真实观测
    holdout: np.ndarray  # (T,) bool，留出 valid 帧（评测用，不参与训练）
    t_ref: float         # 时间归一化尺度 = 该飞行末帧时刻
    cx: float
    cy: float
    scale: float         # 位置归一化尺度 = valid 点 RMS 半径

    def norm_t(self, t):
        return np.asarray(t, dtype=float) / self.t_ref

    def norm_xy(self, x, y):
        return (np.asarray(x) - self.cx) / self.scale, (np.asarray(y) - self.cy) / self.scale

    def denorm_xy(self, xn, yn):
        return np.asarray(xn) * self.scale + self.cx, np.asarray(yn) * self.scale + self.cy


def flight_ids(data_dir=DEFAULT_DATA):
    return sorted(int(p.name[7:10]) for p in Path(data_dir).glob("flight_*.npz"))


def load_flight(fid, data_dir=DEFAULT_DATA):
    hits = list(Path(data_dir).glob(f"flight_{fid:03d}_*.npz"))
    if not hits:
        raise FileNotFoundError(f"no npz for flight {fid} under {data_dir}")
    return np.load(hits[0])


def load_track(fid, j, data_dir=DEFAULT_DATA, holdout_frac=0.1, seed=0, z=None):
    """取第 j 只鸽子的轨迹；holdout 从 valid 帧里按固定种子随机抽。"""
    z = load_flight(fid, data_dir) if z is None else z
    valid = z["valid"][:, j]
    n_valid = int(valid.sum())
    rng = np.random.default_rng([seed, int(z["flight"]), int(z["pigeon_ids"][j])])
    holdout = np.zeros_like(valid)
    k = int(round(holdout_frac * n_valid))
    if k:
        holdout[rng.choice(np.flatnonzero(valid), size=k, replace=False)] = True

    x = z["X"][:, j].copy()
    y = z["Y"][:, j].copy()
    xm, ym = x[valid], y[valid]
    cx, cy = float(xm.mean()), float(ym.mean())
    scale = float(np.sqrt(np.mean((xm - cx) ** 2 + (ym - cy) ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return Track(
        flight=int(z["flight"]),
        pigeon_id=int(z["pigeon_ids"][j]),
        condition=str(z["condition"]),
        t=z["times"].astype(float),
        x=x, y=y, valid=valid, holdout=holdout,
        t_ref=float(z["times"][-1]),
        cx=cx, cy=cy, scale=scale,
    )


def iter_tracks(fid, min_valid=100, data_dir=DEFAULT_DATA, holdout_frac=0.1, seed=0):
    """该飞行中 valid 帧数达标的全部个体。"""
    z = load_flight(fid, data_dir)
    for j in range(z["X"].shape[1]):
        if int(z["valid"][:, j].sum()) < min_valid:
            continue
        yield load_track(fid, j, data_dir=data_dir, holdout_frac=holdout_frac, seed=seed, z=z)
