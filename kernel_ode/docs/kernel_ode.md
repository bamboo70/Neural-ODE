# 共享交互核保底模型（kernel_ode）

保底模型：所有飞行、所有个体共用同一个同类交互核 $f$ 与天敌核 $f'$，没有个体/飞行异质性。
与主架构独立，用来回答"共享结构能走到哪一步"。

## 1. 数据与划分

- 数据：`data/processed/*.npz`；有效观测 `observed = valid & ~filled`。`filled` 与 NaN 一律按缺失处理，不插值、不作初值、不进损失、不参与评测。
- 飞行级划分（互不重叠）：
  - test：11、21（捕食），43、46（对照）
  - val：9、32（捕食），22、38（对照）
  - train：其余 34 次（22 捕食 + 12 对照）
- 删除 flight 33：唯一"捕食但天敌全程 >100 m"且有效率约 45% 的样本。
- holdout：沿用 `common.tracks` 的逐鸟 10% 随机留出（`seed=0`），与 benchmark / raw_ode 同帧。
  test 飞行的 holdout 只用于指标；train/val 飞行的 holdout 不进损失与初值。

## 2. 模型结构

$$
\dot x_i=v_i,\qquad
\dot v_i=
\frac{\sum_{j\in N_i} w_{ij} f_{ij}}{\sum_{j\in N_i} w_{ij}}
+\mathbf 1_{\text{pred}}\, w'_i f'_i .
$$

- 同类邻居 $N_i=\{j:d_{ij}<R\}$，权重 $w_{ij}=(1-(d_{ij}/R)^2)^2$；对邻居**加权平均**，不做 KNN / all-to-all。
- $f$ 只看局部无量纲特征 $(d/R,\ u_\parallel/U,\ u_\perp/U)$（$u=v_i-v_j$，$u_\parallel$、$u_\perp$ 为相对速度的法向/切向分量），输出局部分量 $(g_\parallel,g_\perp)$，转回全局系后乘 $U^2/R$；核是小型 MLP（宽 32、2 层）。
- $f'$ 独立核：支撑半径 $R'$、权重 $e^{-(d'/\sigma)^2}$，不做邻居数归一化；天敌位置按当前帧零阶保持，因果、不用未来帧。
- 没有自项 $h(v_i)$、没有自身速度输入、没有逐飞行归一化——个体差异只能通过邻居构型与天敌相对位置进入。
- 常数：$R=4$ m、$U=19.75$ m/s、$R'=100$ m、$\sigma=30$ m。

## 3. 监督结构

- 窗口：长度 $L$（阶段 1 为 20 帧 = 4 s，阶段 2 为 100 帧 = 20 s）。起点需满足首帧至少 2 只在 `init_mask`（observed & ~holdout）且有可用速度，且窗内（不含起点）至少 5 个训练帧。
- 注入：每只鸟在窗口内**它自己**第一个 `init_mask` 帧注入位置与速度（速度优先取预处理 VX/VY，NaN 时用邻近观测差分，再退化为 0）；注入后持续积分、不再重置，同一窗口里不同鸟可以在不同帧注入。注入帧的预测被强制等于观测，误差恒为 0，但计入损失归一化的分母。
- 损失：位置 L1（米），只统计"训练掩码 ∩ 该鸟已激活"的帧；按全部掩码单元数求平均，即**鸟多、帧多的窗口权重大**（与 raw_ode 的窗口等权不同）。
- 阶段 0a：只用对照飞行，单帧回归。目标加速度由 VX/VY 经 Savitzky–Golay 平滑（7 帧）后差分；只取加速掩码内、且至少有一个同类邻居的帧。
- 阶段 0b：冻结 $f$，只用捕食飞行，单帧回归**残差加速度**（总加速度 − $f$ 的贡献）；只取天敌在 $R'$ 内、且至少有一个同类邻居的帧。
- 阶段 1：解冻全部参数，整群短窗联合 rollout 回归（上述 L1）；每步随机抽 32 个训练窗口。
- 阶段 2：长窗 rollout；反传按 20 帧分块、块间 `detach`（截断 BPTT），损失按块数归一化后累加，近似整段 L1。
- 验证与早停：固定 32 个验证窗口，取自 val 飞行，起点要求窗内含 holdout 帧；验证损失是这些窗口 rollout 的 masked L1，但掩码只统计 val 飞行的**非 holdout** 帧（val 整段不参与训练，仍是未见数据）。每 50 步评估，200 步无改善回滚最优权重。
- 优化细节：Adam + 余弦退火（各阶段 lr 1e-3 / 1e-3 / 3e-4，wd 1e-4，梯度裁剪 5）；积分 RK4 固定步 0.2 s。

## 4. 评测

- 严格 rollout：每只鸟在它第一个非 holdout 有效帧注入一次，此后不再注入/同化；缺口继续积分预测，全程没有观测修正——与 raw_ode 同一外推口径。
- 指标：holdout 帧上的 RMSE / MAE / 中位误差 / 方向误差；逐鸟计算后按条件取 median + IQR。PCHIP 在同一测试飞行、同一 holdout 帧上重算，作同口径参考。
- 时长分层：按每只鸟"注入后的年龄"取 $\le h$ 的**累积**帧汇总（0.2 / 0.5 / 1 / 2 / 4 / 10 s），不是互斥分桶。
- 唯一附加运行：`--no-falcon`（去掉 $f'$），不做其他消融。

## 5. 运行

```bash
# 本地/testode 或集群，项目根目录
python kernel_ode/scripts/train.py --stage all --tag base
python kernel_ode/scripts/eval.py --run kernel_ode/results/run_base
python kernel_ode/scripts/plot.py --run kernel_ode/results/run_base
```

分阶段提交（集群）：

```bash
sbatch kernel_ode/sbatch/stage0.sbatch
sbatch kernel_ode/sbatch/stage1.sbatch
sbatch kernel_ode/sbatch/stage2.sbatch
```

冒烟示例：

```bash
python kernel_ode/scripts/train.py --stage all --tag smoke \
  --out kernel_ode/results/run_smoke --device cpu \
  --width 8 --window 8 --batch 4 --stage1-steps 3 --stage2-steps 3
python kernel_ode/scripts/eval.py --run kernel_ode/results/run_smoke
python kernel_ode/scripts/plot.py --run kernel_ode/results/run_smoke
```

## 6. 产物

`kernel_ode/results/run_<tag>/`：

- `config.json`、`split.json`
- `ckpt_stage0a.pt`、`ckpt_stage0b.pt`、`ckpt_stage1.pt`、`ckpt_stage2.pt`
- `train_stage*.csv`
- `metrics_test.csv`、`metrics_horizon.csv`、`metrics_pchip.csv`
- `pred_test.npz`：按测试飞行 pad 的整段预测、真值、观测/评测/注入掩码、天敌轨迹
- `kernel_curves.npz`：$f$ 与 $f'$ 在网格上的局部分量
- `figs/`：轨迹、误差-时长、核曲线、交互快照、近距离 GIF

`--no-falcon` 评测时文件名追加 `_nofalcon` 后缀。
