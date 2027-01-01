"""kernel_ode（重写版）配置、固定划分与产物路径。

尺度常量（设计文档 §2-4）：
  U = 19.7 m/s（SG 速度中位）、R0 = 4 m（输出尺度 accel_scale = U²/R0 沿用旧版常数）、
  天敌侧 R' = 100 m、H = 100 m、V = 12 m/s、同类核 σ 初值 2 m。
"""
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from common.flights import (EXCLUDE_FLIGHTS, TEST_FLIGHTS, VAL_FLIGHTS,
                            flight_split)
from common.tracks import DEFAULT_DATA

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent

U = 19.7
R0 = 4.0
RPRIME = 100.0
HSCALE = 100.0
VSCALE = 12.0
SIGMA0 = 2.0


@dataclass
class DataConfig:
    data_dir: str = ""                  # 空 = common.tracks.DEFAULT_DATA
    falcon_tau: float = 7.19            # falcon_ok 残差阈值 (m²)，v3 实测 p90
    exclude_flights: tuple = EXCLUDE_FLIGHTS
    test_flights: tuple = TEST_FLIGHTS
    val_flights: tuple = VAL_FLIGHTS
    seed: int = 0


@dataclass
class ModelConfig:
    width: int = 64                     # 核/自项 MLP 隐层宽
    depth: int = 3                      # 核/自项 MLP 隐层数（每层 width）
    sigma0: float = SIGMA0              # 同类核 σ softplus 初值 (m)
    kernel: str = "gauss"               # 交互核形式："gauss"=exp(−(d/σ)²)，"cauchy"=1/(1+(d/σ)²)
    zero_init_falcon: bool = True
    use_self_term: bool = True          # False = 结构上无自项：α 不建不训不计算
    attn: bool = False                  # 通道注意力 δ（零初始化、恒等锚）
    attn_lambda: float = 0.1            # L_attn = λ_attn·mean(δ²)（开门费）
    attn_scale: float = 1.0             # k：δ = k·tanh(z) 的全局上限旋钮（不参与梯度）

    @property
    def accel_scale(self):
        return U * U / R0


@dataclass
class TrainConfig:
    # 阶段 0a：单帧加速度回归（仅 c 航班）
    stage0a_steps: int = 400
    stage0a_lr: float = 1e-3
    stage0a_batch: int = 4096
    # 阶段 0b-lite：冻结 f/σ/自项，残差回归只训 f'
    stage0b_steps: int = 400
    stage0b_lr: float = 1e-3
    stage0b_batch: int = 2048
    # 公共
    accel_window: int = 7               # 加速度平滑窗（奇数）
    window: int = 20                    # 阶段 1 窗长（帧）
    min_start_active: int = 2           # 锚点起点最少观测鸟数
    min_window_obs: int = 5             # 窗内最少观测帧（鸟×帧）
    stage1_steps: int = 2000
    stage1_lr: float = 1e-3
    weight_decay: float = 1e-4
    eval_every: int = 50
    patience: int = 200
    early_stop: str = "val"             # "val"=用 val 早停；"none"=固定步数跑满（小实验）
    save_every: int = 200
    grad_clip: float = 5.0
    val_per_flight: int = 8             # 阶段 1 早停：每个 val 飞行固定窗口数
    stage2_window: int = 100
    stage2_batch: int = 8               # 阶段 2 每步飞行数（每飞行 1 窗）
    stage2_long_frac: float = 0.25      # 整段窗口占比，其余每 20 帧重锚
    stage2_steps: int = 800
    stage2_lr: float = 3e-4
    stage2_chunk: int = 20              # 截断 BPTT / 重锚块长（帧）
    loss_pos_scale: float = 2.0         # 位置损失归一化 σ₀ (m)
    lam_max: float = 10.0               # λ = pos/vel 比上限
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
