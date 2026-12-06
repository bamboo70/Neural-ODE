# 鸽子群逃逸的个体认知建模（课程项目）

基于 Neural ODE 的个体决策模型：感知 → 策略表 → 衰减世界模型 → 两层决策 φ/ψ。
当前阶段：经验数据预处理。

## 目录

```
.
├── data/
│   ├── raw/          # 原始数据（Dryad 与 Zenodo 下载，不随仓库分发）
│   └── processed/    # 预处理产物：每次飞行一个 npz（可重生成）
├── src/
│   └── preprocess.py # 预处理核心函数（纯函数，无文件 I/O）
├── scripts/
│   └── build_dataset.py  # 入口：raw -> processed
├── docs/
│   └── preprocessing.md  # 方法、参数、npz schema 与质检结果
└── toy/
    └── animate_flight.py # 可视化：单飞行轨迹动画（GIF + poster）
```

## 数据来源

- 主数据：Papadopoulou et al. (2022), Dryad,
  `doi:10.5061/dryad.905qfttkc`。GPS 轨迹由 Sankey et al. (2021, Current Biology) 收集与预处理。
  43 次飞行（27 次捕食 / 16 次对照），5 Hz。
- 备用：Zenodo 的 empirical 数据（`data/raw/empirical`），当前流程未使用。

原始数据受 Dryad 使用条款约束，不随代码仓库分发；按下方步骤自行下载后放入 `data/raw/`。

## 运行

依赖：Python 3.12、numpy、pandas、scipy（`pip install -r requirements.txt`）。

```bash
# 在项目根目录下执行
python scripts/build_dataset.py
```

输出 `data/processed/flight_XXX_{predator|control}.npz` 与逐飞行质检表。
npz 字段、处理规则与质检数字见 `docs/preprocessing.md`。

可视化（需 matplotlib）：`python toy/animate_flight.py 11 21`，输出 `toy/flight_XXX.gif` 与 poster。

代码中的路径均以脚本所在位置为锚、相对项目根推导，可在任意工作目录下运行。
