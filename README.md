# 鸽子群逃逸的个体认知建模（课程项目）

基于 Neural ODE 的个体决策模型：感知 → 策略表 → 衰减世界模型 → 两层决策 φ/ψ。
当前阶段：数据预处理完成；逐轨迹重建基准（数值基线 + Neural ODE 基线）开发中。

## 目录

```
.
├── data/                      # 共享数据
│   ├── raw/                   # 原始数据（不随仓库分发）
│   └── processed/             # 预处理产物：每次飞行一个 npz（可重生成）
├── preprocess/                # 数据预处理
│   ├── src/preprocess.py      # 核心函数（纯函数，无文件 I/O）
│   ├── scripts/build_dataset.py   # 入口：raw -> processed
│   └── docs/preprocessing.md      # 方法、参数、npz schema 与质检结果
├── common/                    # 基准共享工具（numpy/scipy）
│   ├── tracks.py              # 逐个体轨迹、窗口、留出/遮蔽
│   └── metrics.py             # masked 指标
├── benchmark/                 # 数值基线：PCHIP / 线性 / 常速度
├── raw_ode/                   # 逐轨迹 Neural ODE 基线
└── toy/                       # 自用可视化（不随仓库）
```

## 数据来源

- 主数据：Papadopoulou et al. (2022), Dryad,
  `doi:10.5061/dryad.905qfttkc`。GPS 轨迹由 Sankey et al. (2021, Current Biology) 收集与预处理。
  43 次飞行（27 次捕食 / 16 次对照），5 Hz。
- 备用：Zenodo 的 empirical 数据（`data/raw/empirical`），当前流程未使用。

原始数据受 Dryad 使用条款约束，不随代码仓库分发；按下方步骤自行下载后放入 `data/raw/`。

## 运行

依赖：Python 3.12，`pip install -r requirements.txt`（按子项目分组注释；
preprocess 只需 numpy/pandas/scipy，benchmark 另需 matplotlib，raw_ode 另需 torch/torchdiffeq）。

```bash
# 在项目根目录下执行
python preprocess/scripts/build_dataset.py
```

输出 `data/processed/flight_XXX_{predator|control}.npz` 与逐飞行质检表。
npz 字段、处理规则与质检数字见 `preprocess/docs/preprocessing.md`。

可视化（需 matplotlib）：`python toy/animate_flight.py 11 21`，输出 `toy/flight_XXX.gif` 与 poster。

代码中的路径均以脚本所在位置为锚、相对项目根推导，可在任意工作目录下运行。
