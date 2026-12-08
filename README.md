# 鸽子群逃逸的个体认知建模（课程项目）

基于 Neural ODE 的个体决策模型：感知 → 策略表 → 衰减世界模型 → 两层决策 φ/ψ。
当前阶段：数据预处理与逐轨迹基准已结案（raw_ode 留作阴性对照）；交互核保底模型（kernel_ode）重写中，旧版归档为 kernel_ode_old（分支 `kernel_ode_v1`）。

## 目录

```
.
├── data/                      # 共享数据
│   ├── raw/                   # 原始数据（不随仓库分发）
│   └── processed/             # 预处理产物：每次飞行一个 npz（可重生成）
├── preprocess/                # 数据预处理（说明见 README.md）
│   ├── src/preprocess.py      # 核心函数（纯函数，无文件 I/O）
│   ├── scripts/build_dataset.py   # 入口：raw -> processed
│   └── docs/preprocessing.md      # 方法、参数、npz schema 与质检结果
├── common/                    # 基准共享工具（numpy/scipy；结构与口径见 README.md）
│   ├── tracks.py              # 逐个体轨迹、窗口、留出/遮蔽
│   ├── flights.py             # 整次飞行视图（全体个体 + 猎鹰）
│   └── metrics.py             # masked 指标
├── benchmark/                 # 数值基线：PCHIP / 线性 / 常速度
│   ├── src/baselines.py       # 三种预测器（统一 predict_at 接口）
│   ├── scripts/               # run_baselines / plot_results / gap_sweep / animate_flight
│   ├── docs/baseline.md       # 协议、方法、产物与当前结果
│   └── results/               # 指标 CSV、预测 npz、图与动画（不随仓库）
├── raw_ode/                   # 逐轨迹 Neural ODE 基线（阴性对照；说明见 README.md）
│   ├── src/ode_model.py       # 模型、窗口采样、训练与预测
│   ├── scripts/               # train_tracks / eval_tracks / plot_stage1 / plot_rollout
│   ├── docs/raw_ode.md        # 设计协议（规划）
│   ├── docs/stage1_results.md # 实际执行、结果与结论
│   └── results/               # checkpoint、指标、图与 rollout（不随仓库）
├── kernel_ode/                # 交互核模型（重写中，当前为空骨架）
├── kernel_ode_old/            # 旧版交互核模型（归档，不再维护；历史在分支 kernel_ode_v1）
│   ├── src/                   # 数据/几何/核/rollout/训练/评测/可视化
│   ├── scripts/               # train / eval / plot
│   ├── docs/kernel_ode.md     # 协议、阶段与产物
│   └── results/               # checkpoint、指标、预测与图（不随仓库）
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

# 数值基线重建 + 可视化 + 缺口压力测试 + 整群动画
python benchmark/scripts/run_baselines.py
python benchmark/scripts/plot_results.py
python benchmark/scripts/gap_sweep.py
python benchmark/scripts/animate_flight.py --flight 11

# 逐轨迹 Neural ODE（需 torch/torchdiffeq；先在 testode 或集群环境）
python raw_ode/scripts/train_tracks.py --width 128
python raw_ode/scripts/eval_tracks.py --width 128

# 已有 checkpoint 时，只重画分析图与逐鸽 rollout
python raw_ode/scripts/plot_stage1.py
python raw_ode/scripts/plot_rollout.py 11 21 43 46 --all-pigeons

# 交互核保底模型（旧版归档；新 kernel_ode 尚未实现）
python kernel_ode_old/scripts/train.py --stage all --tag base
python kernel_ode_old/scripts/eval.py --run kernel_ode_old/results/run_base
python kernel_ode_old/scripts/plot.py --run kernel_ode_old/results/run_base
```

输出 `data/processed/flight_XXX_{predator|control}.npz` 与逐飞行质检表。
npz 字段、处理规则与质检数字见 `preprocess/docs/preprocessing.md`。
基线协议、结果与图件说明见 `benchmark/docs/baseline.md`。

可视化（需 matplotlib）：`python toy/animate_flight.py 11 21`，输出 `toy/flight_XXX.gif` 与 poster。

代码中的路径均以脚本所在位置为锚、相对项目根推导，可在任意工作目录下运行。
