"""kernel_ode 配置、固定划分与产物路径。"""
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from common.flights import (EXCLUDE_FLIGHTS, TEST_FLIGHTS, VAL_FLIGHTS,
                            flight_split)
from common.tracks import DEFAULT_DATA

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent


@dataclass
class DataConfig:
    data_dir: str = ""                 # 空 = common.tracks.DEFAULT_DATA
    holdout_frac: float = 0.1
    seed: int = 0
    exclude_flights: tuple = EXCLUDE_FLIGHTS
    test_flights: tuple = TEST_FLIGHTS
    val_flights: tuple = VAL_FLIGHTS


@dataclass
class ModelConfig:
    R: float = 4.0                     # 同类邻域半径 (m)
    U: float = 19.75                   # 全局速度尺度 (m/s)
    width: int = 64
    depth: int = 3
    w_p_init: float = 2.0              # 权重指数 (1-(d/R)^2)^p 的初值
    use_gain: bool = False             # 是否启用密度/极化乘法增益
    gain_hidden: int = 16              # 密度/极化增益 MLP 隐层宽
    falcon_R: float = 100.0            # 天敌核支撑半径 (m)
    falcon_sigma: float = 30.0         # 天敌权重尺度 (m)
    use_falcon: bool = True
    zero_init_falcon: bool = True

    @property
    def accel_scale(self):
        return self.U * self.U / self.R


@dataclass
class TrainConfig:
    stage0a_steps: int = 400
    stage0a_lr: float = 1e-3
    stage0a_batch: int = 4096
    stage0b_steps: int = 400
    stage0b_lr: float = 1e-3
    stage0b_batch: int = 2048
    accel_window: int = 7              # 加速度平滑窗（奇数）
    window: int = 20                   # 阶段 1 窗长（帧）
    min_start_active: int = 2
    min_window_obs: int = 5
    stage1_steps: int = 2000
    stage1_lr: float = 1e-3
    weight_decay: float = 1e-4
    eval_every: int = 50
    patience: int = 200
    save_every: int = 200
    grad_clip: float = 5.0
    val_per_flight: int = 8            # 验证：每个 val 飞行固定窗口数
    stage2_window: int = 100
    stage2_batch: int = 8              # 阶段 2 每步飞行数（每飞行 1 窗）
    stage2_long_frac: float = 0.25     # 阶段 2 整段窗口占比，其余 multiple shooting
    stage2_steps: int = 800
    stage2_lr: float = 3e-4
    stage2_chunk: int = 20             # 截断 BPTT / 重锚块长（帧）
    seed: int = 0


@dataclass
class KernelConfig:
    tag: str = "base"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def data_dir(cfg):
    return Path(cfg.data.data_dir) if cfg.data.data_dir else DEFAULT_DATA


def make_split(cfg):
    return flight_split(
        data_dir(cfg),
        exclude=cfg.data.exclude_flights,
        test=cfg.data.test_flights,
        val=cfg.data.val_flights,
    )


def split_hash(split):
    raw = json.dumps({k: sorted(int(f) for f in v) for k, v in split.items()},
                     sort_keys=True).encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def _filtered(cls, d):
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in d.items() if k in names}


def from_dict(d):
    return KernelConfig(
        tag=d.get("tag", "base"),
        data=DataConfig(**_filtered(DataConfig, d.get("data", {}))),
        model=ModelConfig(**_filtered(ModelConfig, d.get("model", {}))),
        train=TrainConfig(**_filtered(TrainConfig, d.get("train", {}))),
    )


def save_config(cfg, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))


def load_config(path):
    return from_dict(json.loads(Path(path).read_text()))


def default_out(cfg):
    return SUB / "results" / f"run_{cfg.tag}"
