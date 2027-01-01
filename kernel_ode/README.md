# kernel_ode（重写版）

鸽群交互核 Neural ODE 的重写实现。旧版已归档至 `kernel_ode_old/`，demo4 对照版
（止血 clamp + pred_dist/pred_rate 天敌核）归档于 `kernel_ode_v2/`（2026-12-27）；
本目录为设计文档 `docs/设计讨论记录.md` §1/§5/§6/§8 已确认方案的主版本实现。

## 目录结构

```
kernel_ode/
  src/
    config.py    配置、尺度常量（U=19.7 m/s、R'=100 m、H=100 m、V=12 m/s、
                 accel_scale=U²/R0）、固定划分与产物路径
    data.py      schema v3 读取、falcon_ok（τ 现算）、加速度目标、窗口/帧采样
    model.py     自项 α(s) MLP + 同类核 f（5 维）+ 天敌核 f'（7 维），身体系
    rollout.py   逐帧 RK4 + teacher forcing 积分、整段 rollout、轨迹保存、
                 val 整段 rollout 评测器、0a 转弯诊断
    loss.py      0a/0b-lite 单帧损失、窗口损失 ℓ_win、截断 BPTT、λ 标定
    train.py     四段训练驱动（0a → 0b-lite → 1 → 2）+ checkpoint + 最终轨迹保存
  scripts/
    train.py     命令行训练入口
  tests/
    test_contracts.py   契约测试（合成数据，无真实数据依赖）
  sbatch/
    contract_test.sbatch  契约测试
    demo4.sbatch          4 测试航班小实验（正式训练前看效果用）
  analysis/        heading QC（2026-12-26，heading_enu 转换依据）
  docs/            设计讨论记录（设计口径）、实现说明（接口级，见下）
  results/         运行产物（run_<tag>/）
```

## 模型（docs/设计讨论记录.md §1）

dv/dt = α(s/U)·ê_head + Σ_j w_ij·f(x_ij)/Σ_j w_ij + f'(x'_i)，w = exp(−(d/σ)²)，σ 可学（初值 2 m）。

* 输入在焦点鸟**身体系**：θ = 邻居/天敌方位 − heading_enu（(cosθ, sinθ) 成对喂入）；
  u∥/u⊥ 沿连接线（焦点 → 邻居/天敌），数值与旧版连线系一致。
* 同类核 5 维 (d/σ, cosθ, sinθ, u∥/U, u⊥/U)；天敌核 7 维
  (d3/R', cosθ, sinθ, pr/U, u⊥/U, u_n/V, falcon_h/H)：d3=√(dx²+dy²+h²) 与
  pr/u⊥/u_n 由焦点积分态与天敌真值模型内现算（正交系 r̂/ê_t/n̂=ê_t×r̂，设计
  文档 §8），h 取 falcon_h 帧级广播；天敌项无显式距离权重。
* f/f' 输出身体系两分量，按 heading 转回全局，× accel_scale。
* heading 只做极轴；缺 heading 帧该鸟不进损失、不当焦点鸟（加速度为 0）。

## 数据（schema v3）

* `observed = valid & ~filled & finite`（帧级 holdout 已取消）。
* falcon_ok = falcon_valid & ~h_clipped & (residual < τ)，τ 在配置里（默认 7.19 m²），
  训练加载时现算；坏帧整帧屏蔽天敌输入。
* 窗口锚点：起点 ≥2 观测鸟、窗内 ≥5 观测帧；逐鸟在各自首个观测帧注入真值；
  阶段 2 每 20 帧对观测鸟重锚（截断 BPTT）。
* 加速度目标：SG(7,2) 平滑速度后 np.gradient，训练时现算。

## 训练（docs/设计讨论记录.md §5）

| 阶段 | 内容 | 步数/lr/batch |
|------|------|---------------|
| 0a | 单帧加速度 L1（仅 c 航班，mask=加速度有效&帧内≥1观测邻居） | 400 / 1e-3 / 4096 |
| 0b-lite | 冻结 f/σ/自项只训 f'，目标 = a_true − 冻结部分预测 | 400 / 1e-3 / 2048 |
| 1 | 20 帧窗、每步每训练航班 1 窗（34 窗/步）、逐鸟 TF、累加后 ÷B 一次 backward | 2000 / 1e-3 / — |
| 2 | 100 帧窗、每步 8 航班、25% 整段 + 75% 每 20 帧重锚、早停看 val 整段 rollout RMSE | 800 / 3e-4 / — |

损失：ℓ_win = 1/L Σ_k (1/N_k) Σ_i (|Δp|₁/2/σ₀ + λ|Δv|₁/2/U)，σ₀=2 m；
λ = 开局 pos/vel 比 clamp[0,10]；注入帧与缺 heading 帧不进损失。
早停两口径（--early-stop）：正式=val 早停（阶段1 val 短窗、阶段2 val 整段 rollout
RMSE）；4 测试航班小实验=none（固定步数跑满、不用 val）。
划分：test (11,21,43,46)、val (9,22,32,38)、exclude (33)、train 34。

## 运行（项目根目录下执行）

```bash
# 契约测试（合成数据，集群）
sbatch kernel_ode/sbatch/contract_test.sbatch
# 或直接 python kernel_ode/tests/test_contracts.py

# 4 测试航班小实验（train=val=test=4 飞、固定步数跑满、不用 val 早停；指标只作诊断）
sbatch kernel_ode/sbatch/demo4.sbatch
# 或等价命令
python kernel_ode/scripts/train.py --stage all --tag demo4 \
  --train-flights 11,21,43,46 --val-flights 11,21,43,46 \
  --test-flights 11,21,43,46 --early-stop none

# 正式训练（集群，GPU）
python kernel_ode/scripts/train.py --stage all --tag base
# 单阶段 / 冒烟
python kernel_ode/scripts/train.py --stage 0a --tag base
python kernel_ode/scripts/train.py --stage 2 --tag base --stage2-steps 10
```

## 产物清单（results/run_<tag>/）

* `config.json`、`split.json`：超参/τ/划分/seed（可复现）
* `ckpt_stage0a/0b/1/2.pt`：各阶段 checkpoint（含 split_hash、best_val）
* `train_stage0a/0b/1/2.csv`：训练日志（每步 loss/val/λ）
* `trajectories/flight_XXX.npz`：test+val 每鸟每帧预测位置/速度 + 真值与掩码
  （先训后评：一切指标离线可算）

## 契约测试覆盖

尺度与 σ 初值、身体系旋转、同类/天敌核已知解、falcon_ok 阈值、窗口采样与注入/重锚、
损失公式逐项对照、λ 标定 clamp、0a/0b 掩码与冻结、截断 BPTT 与整段损失一致性、
整段 rollout 与轨迹保存清单。

## 接口级实现说明

各模块的用途、输入输出、关键实现与公式、运行方式见
[docs/实现说明.md](docs/实现说明.md)，供写报告时直接改写引用。
