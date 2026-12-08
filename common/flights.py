"""整次飞行视图：全体个体 + 猎鹰观测，供交互核模型使用。

与 common.tracks 的逐轨迹视图并列；holdout 的随机数序列与 Track 完全一致，
保证与 benchmark / raw_ode 的评测帧口径相同。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.tracks import DEFAULT_DATA, flight_ids


TEST_FLIGHTS = (11, 21, 43, 46)
VAL_FLIGHTS = (9, 22, 32, 38)
EXCLUDE_FLIGHTS = (33,)


@dataclass
class FlightView:
    flight: int
    condition: str
    t: np.ndarray          # (T,)
    x: np.ndarray          # (T,N) m
    y: np.ndarray          # (T,N) m
    vx: np.ndarray         # (T,N) m/s
    vy: np.ndarray         # (T,N) m/s
    valid: np.ndarray      # (T,N) bool
    filled: np.ndarray     # (T,N) bool
    observed: np.ndarray   # (T,N) bool = valid & ~filled & finite
    holdout: np.ndarray    # (T,N) bool, observed 中留出
    pigeon_ids: np.ndarray  # (N,)
    falcon_valid: np.ndarray  # (T,)
    falcon_x: np.ndarray      # (T,)
    falcon_y: np.ndarray      # (T,)
    falcon_vx: np.ndarray     # (T,)
    falcon_vy: np.ndarray     # (T,)
    falcon_h: np.ndarray      # (T,) 竖直距离 (m)
    falcon_vh: np.ndarray     # (T,) 竖直距离变化率 (m/s)
    pred_dist: np.ndarray     # (T,N) 逐鸽三维距离 (m)
    pred_rate: np.ndarray     # (T,N) 距离变化率 (m/s)，正=远离
    dt: float

    @property
    def n_frames(self):
        return int(self.t.size)

    @property
    def n_birds(self):
        return int(self.pigeon_ids.size)

    @property
    def has_falcon(self):
        return bool(self.falcon_valid.any())

    def train_mask(self):
        return self.observed & ~self.holdout

    def init_mask(self):
        return self.observed & ~self.holdout

    def eval_mask(self):
        return self.observed & self.holdout


def load_flight_view(fid, data_dir=DEFAULT_DATA, holdout_frac=0.1, seed=0):
    data_dir = DEFAULT_DATA if data_dir is None else data_dir
    hits = list(Path(data_dir).glob(f"flight_{fid:03d}_*.npz"))
    if not hits:
        raise FileNotFoundError(f"no npz for flight {fid} under {data_dir}")
    z = np.load(hits[0])

    x = np.asarray(z["X"], dtype=float)
    y = np.asarray(z["Y"], dtype=float)
    valid = np.asarray(z["valid"], dtype=bool)
    filled = np.asarray(z["filled"], dtype=bool)
    observed = valid & ~filled & np.isfinite(x) & np.isfinite(y)

    holdout = np.zeros_like(valid)
    for j in range(valid.shape[1]):
        idx = np.flatnonzero(valid[:, j])
        k = int(round(holdout_frac * idx.size))
        if k:
            rng = np.random.default_rng([seed, int(z["flight"]), int(z["pigeon_ids"][j])])
            holdout[rng.choice(idx, size=k, replace=False), j] = True
    holdout &= observed

    return FlightView(
        flight=int(z["flight"]),
        condition=str(z["condition"]),
        t=np.asarray(z["times"], dtype=float),
        x=x, y=y,
        vx=np.asarray(z["VX"], dtype=float),
        vy=np.asarray(z["VY"], dtype=float),
        valid=valid, filled=filled, observed=observed, holdout=holdout,
        pigeon_ids=np.asarray(z["pigeon_ids"], dtype=int),
        falcon_valid=np.asarray(z["falcon_valid"], dtype=bool),
        falcon_x=np.asarray(z["falcon_X"], dtype=float),
        falcon_y=np.asarray(z["falcon_Y"], dtype=float),
        falcon_vx=np.asarray(z["falcon_VX"], dtype=float),
        falcon_vy=np.asarray(z["falcon_VY"], dtype=float),
        falcon_h=np.asarray(z["falcon_h"], dtype=float),
        falcon_vh=np.asarray(z["falcon_Vh"], dtype=float),
        pred_dist=np.asarray(z["pred_dist"], dtype=float),
        pred_rate=np.asarray(z["pred_rate"], dtype=float),
        dt=float(z["dt"]),
    )


def flight_split(data_dir=DEFAULT_DATA, exclude=EXCLUDE_FLIGHTS,
                 test=TEST_FLIGHTS, val=VAL_FLIGHTS):
    """固定飞行级划分；返回 train/val/test 列表。"""
    data_dir = DEFAULT_DATA if data_dir is None else data_dir
    all_ids = set(flight_ids(data_dir))
    test = [int(f) for f in test]
    val = [int(f) for f in val]
    exclude = [int(f) for f in exclude]
    missing = [f for f in test + val + exclude if f not in all_ids]
    if missing:
        raise FileNotFoundError(f"flights missing from {data_dir}: {missing}")
    overlap = set(test) & set(val)
    if overlap:
        raise ValueError(f"test/val overlap: {sorted(overlap)}")
    train = sorted(all_ids - set(test) - set(val) - set(exclude))
    if set(train) & (set(test) | set(val)):
        raise ValueError("train split overlaps test/val")
    return {"train": train, "val": sorted(val), "test": sorted(test)}


def split_conditions(split, data_dir=DEFAULT_DATA):
    """每个划分的捕食/对照飞行数与个体数，用于日志。"""
    out = {}
    for key, fids in split.items():
        cond = {"p": [], "c": []}
        n_birds = 0
        for fid in fids:
            z = load_flight_view(fid, data_dir)
            cond[z.condition].append(fid)
            n_birds += z.n_birds
        out[key] = {"flights": len(fids), "birds": n_birds,
                    "predator": len(cond["p"]), "control": len(cond["c"]),
                    "predator_flights": cond["p"], "control_flights": cond["c"]}
    return out
