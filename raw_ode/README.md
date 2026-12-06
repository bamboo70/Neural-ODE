# raw_ode：逐轨迹 Neural ODE

最直接的逐鸽拟合基线：每只鸽子单独训练一个 Neural ODE，只看轨迹、不看行为。
阶段二已决定不做，保留它作为阴性对照——有数据处可以"看起来像鸽子"，无数据处无从外推。
设计上的失效分析见 `docs/stage1_results.md`。

## 结构

```
raw_ode/
├── src/ode_model.py          # f(t,x)：3→W→W→2 SiLU；窗口采样、训练、预测
├── scripts/
│   ├── train_tracks.py       # 逐鸽训练（--width / --flights / --sample-per-flight）
│   ├── eval_tracks.py        # 严格 rollout 评测 → metrics / pred
│   ├── plot_stage1.py        # 重新生成 figs/ 的 9 张分析图
│   └── plot_rollout.py       # 逐鸽 rollout GIF + 末帧 → rollout/
├── sbatch/stage1_s6.sbatch   # 三宽度（50/128/256）训练+评测的集群作业
├── docs/
│   ├── raw_ode.md            # 设计与协议（规划）
│   └── stage1_results.md     # 实际执行、结果与结论
└── results/
    ├── stage1_s6/            # 正式产物（见下）
    └── s1s6_slurm-*.out/.err # 集群作业日志
```

## 产物（results/stage1_s6/）

- `ckpt/width{50,128,256}/` — 每宽度 24 个逐鸽 checkpoint（4 次飞行 × 6 只）
- `metrics_width*.csv` — 逐鸽 holdout RMSE、方向误差
- `pred_width*.npz` — rollout 预测序列
- `train_log_width*.csv` — 训练步数与早停记录
- `figs/` — 9 张分析图：宽度对比、误差随时长、四组典型轨迹、窗口 vs 全程、
  天敌对照、逐飞行窗口诊断（best/worst 4 s 窗口）
- `rollout/flight_{011,021,043,046}/` — 每鸽一张 rollout GIF 与末帧 PNG

## 运行

依赖 torch/torchdiffeq（testode 环境或集群）。数据加载与掩蔽口径来自 `common/`，
holdout 与其他基线一致（seed=0、10%）。

```bash
# 完整训练 + 评测：见 sbatch/stage1_s6.sbatch（博雅一号）
# 已有 ckpt 时，只重画图
python raw_ode/scripts/plot_stage1.py                             # 9 张图 → figs/
python raw_ode/scripts/plot_rollout.py 11 21 43 46 --all-pigeons  # → rollout/
```

绘图建议限 2 线程控温（`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`）；
`plot_stage1.py` 全量约 2 分钟，单鸽动画约 1–2 分钟。
