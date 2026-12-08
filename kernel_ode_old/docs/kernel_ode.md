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

- 同类邻居 $N_i=\{j:d_{ij}<R\}$，权重 $w_{ij}=(1-(d_{ij}/R)^2)^p$；$p>0$ 由 $\mathrm{softplus}$ 参数化，初值 2，常规训练可学；43/46 诊断中固定 $p=2$。对邻居**加权平均**，不做 KNN / all-to-all。
- $f$ 只看局部无量纲特征 $(d/R,\ u_\parallel/U,\ u_\perp/U)$（$u=v_i-v_j$，$u_\parallel$、$u_\perp$ 为相对速度的法向/切向分量），输出局部分量 $(g_\parallel,g_\perp)$，转回全局系后乘 $U^2/R$；核是小型 MLP（宽 64、3 层）。
- 密度/极化增益 $g_i=\exp(\mathrm{MLP}_g([n_i/10,P_i]))$ 已从默认模型关闭（`use_gain=False`）：它只缩放同类加速度，与 $f$ 的幅值不可辨识，阶段 0a 还会把它压小。代码保留可选的乘法分支，但当前训练不启用。
- $f'$ 独立核：支撑半径 $R'$、权重 $e^{-(d'/\sigma)^2}$，不做邻居数归一化；天敌位置按当前帧零阶保持，因果、不用未来帧。
- 没有自项 $h(v_i)$、没有自身速度输入、没有逐飞行归一化——个体差异只能通过邻居构型与天敌相对位置进入。
- 常数：$R=4$ m、$U=19.75$ m/s、$R'=100$ m、$\sigma=30$ m。
- 兼容性：旧 checkpoint 仍可加载；但新代码默认按无 gain 前向，重绘旧 demo4 checkpoint 会与旧图不同。

## 3. 监督结构

- 窗口：长度 $L$（阶段 1 为 20 帧 = 4 s，阶段 2 为 100 帧 = 20 s）。起点需满足首帧至少 2 只在 `init_mask`（observed & ~holdout）且有可用速度，且窗内（不含起点）至少 5 个训练帧。
- 注入：每只鸟在窗口内**它自己**第一个 `init_mask` 帧注入位置与速度（速度优先取预处理 VX/VY，NaN 时用邻近观测差分，再退化为 0）；注入后持续积分、不再重置，同一窗口里不同鸟可以在不同帧注入。注入帧不进入损失（既不贡献误差，也不进分母）。
- 损失：鸟→飞行等权。每个窗口内，先对每只鸟的误差取平均，再对有鸟的帧平均；窗口权重为 $1/(|B_w||T_{w,b}|)$，窗口内权重和 = 1。位置项 $L_{pos}=\mathrm{mean}_{w,b}|e_{w,b}|/R$（$e=(|\Delta x|+|\Delta y|)/2$）；速度项 $L_{vel}$ 同口径除以 $U$；总损失 $L=L_{pos}+\lambda_v L_{vel}$。$\lambda_v$ 在阶段开始时用固定校准窗口算一次并冻结（$\lambda_v=L_{pos}/L_{vel}$，截断到 $[0,10]$）。不再按掩码单元总数平均，因此鸟多、帧多的窗口不会自动权重更大。
- 阶段 0a：只用对照飞行，单帧回归。目标加速度由 VX/VY 经 Savitzky–Golay 平滑（7 帧）后差分；只取加速掩码内、且至少有一个同类邻居的帧。
- 阶段 0b：冻结 $f$ 与 $p$（以及可选的 gain），只用捕食飞行，单帧回归**残差加速度**（总加速度 − $f$ 的贡献）；只取天敌在 $R'$ 内、且至少有一个同类邻居的帧。
- 阶段 1：解冻全部可训练参数，整群短窗联合 rollout；每步每个训练飞行抽 1 个窗口（34 个窗口/步），起点逐飞行随机。43/46 诊断只放开 $f$。
- 阶段 2：长窗 rollout；每步抽 8 个飞行、每飞行 1 窗。25% 窗口整段积分，其余每 20 帧在观测帧重新锚定（multiple shooting），块间 `detach`；损失权重按**完整窗口**预计算，分块求和，不再按块数除。
- 验证与早停：
  - 阶段 1：每个 val 飞行固定 8 个窗口（起点要求窗内含 holdout 帧）；验证损失是同口径加权位置+速度损失，掩码只统计 val 飞行的**非 holdout** 帧。
  - 阶段 2：4 个 val 飞行做**严格整段 rollout**（每鸟只注入一次），在 holdout 帧上逐鸟算 RMSE，按条件取 p/c 中位数再平均，作为唯一的选择/早停分数。每 50 步评估，200 步无改善回滚最优权重；CSV 同时记录 p/c 中位数作诊断。
  - 时程、方向、P90/最差鸟、成对距离、分桶等只记录，不参与选 checkpoint；test 飞行不参与任何选择。
- 优化细节：Adam + 余弦退火（各阶段 lr 1e-3 / 1e-3 / 3e-4，wd 1e-4，梯度裁剪 5）；积分 RK4 固定步 0.2 s。

## 4. 评测

- 严格 rollout：每只鸟在它第一个非 holdout 有效帧注入一次，此后不再注入/同化；缺口继续积分预测，全程没有观测修正——与 raw_ode 同一外推口径。
- 指标：holdout 帧上的 RMSE / MAE / 中位误差 / 方向误差；逐鸟计算后按条件取 median + IQR。PCHIP 在同一测试飞行、同一 holdout 帧上重算，作同口径参考。
- 时长分层：按每只鸟"注入后的年龄"取 $\le h$ 的**累积**帧汇总（0.2 / 0.5 / 1 / 2 / 4 / 10 s），不是互斥分桶。
- 唯一附加运行：`--no-falcon`（去掉 $f'$），不做其他消融。

### 混合评测（诊断）

模型定位是“环境条件给定下的内部交互律”，不是轨迹预测器。为了在不建模环境的前提下看交互核的作用，用两种混合口径，均只作诊断，不替代严格闭环：

- **F 型（焦点鸽自由，其余真实）**：每个锚点用真实状态初始化整群；焦点鸽注入一次后自由积分；其余鸽在每一有观测帧注入真实位置/速度，缺失帧继续按模型积分。对应 `scripts/plot_rollout_stages_data.py`。图：灰=全体真实轨迹，蓝=焦点真值，绿/橙=训练/留出锚点的焦点 rollout。
- **R 型（质心虚拟鸽，参与交互）**：不选代表鸽。把预处理质心轨迹当作额外一只虚拟同类鸽：位置/速度取 `data/processed/centroid/` 产物（逐帧观测占比 ≥2/3 才算、内部 ≤5 帧 PCHIP、SG7p2 求导；长缺口在本脚本内线性插值供驱动）；所有真鸽各注入一次后闭环。虚拟鸽在每个 RK4 子步按相邻两帧质心线性插值钳制，自身加速度置零；它作为第 N+1 个 active 邻居进入其他鸽的同类核加权平均，受 R=4 m 邻域限制——只有距质心 4 m 内的真鸽“看得见”它。蓝色轨迹用未填充质心（缺测帧断开）；橙色为预测鸽群质心（活跃真鸽位置的逐帧均值），静图/动图中均画完整全程。静态图：灰=全体真实轨迹，蓝=真实质心，橙=预测质心，绿=每只真鸽单条完整 rollout；动图：灰/绿短尾迹，蓝/橙完整轨迹。对应 `scripts/plot_rollout_centroid.py`，指标与同条件纯闭环 rollout 对照（holdout 帧）。

两种均按 stage 0a/0b/1/2 × test flights 11/21/43/46 输出静图 + GIF。F 型产物在 `results/run_demo4/rollout_stages_data/`（96 静图 + 96 GIF + `metrics_rollout_by_stage.csv`）；R 型产物在 `results/run_demo4/rollout_centroid/`（16 静图 + 16 GIF + `metrics_centroid.csv`）。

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

四飞行 demo（非正式，仅用于快速看拟合；正式训练仍用 `train.py`）：

```bash
python kernel_ode/scripts/train_demo4.py --flights 11 21 43 46 --tag demo4 --device cuda
python kernel_ode/scripts/eval.py --run kernel_ode/results/run_demo4
python kernel_ode/scripts/plot.py --run kernel_ode/results/run_demo4
```

`train_demo4.py` 令 train/val/test 都等于指定的 4 个飞行，阶段 0、1、2 只在这 4 个飞行上训练；holdout 仍按逐鸟 10% 保留。它不写入正式 `run_base`，结果不能当正式测试结果。

43/46 逐鸽预训练 + 仅 $f$ 诊断（2026-12-08）：

```bash
python kernel_ode/scripts/train_seq43_46.py \
  --tag seq_f3_43_46 --out kernel_ode/results/run_seq_f3_43_46 --device cuda
sbatch kernel_ode/sbatch/seq43_46.sbatch
```

- 选鸽与顺序：43/24 → 46/24 → 43/28 → 46/43 → 43/48 → 46/53；累计已训鸽，每只保存 checkpoint。
- 逐鸽阶段：非焦点鸽逐帧注入真实观测（teacher forcing），焦点鸽从起点后自由积分；损失只算焦点鸽位置 L1；窗长 20 帧，按 holdout 早停。下一只从上一只的最优权重继续。
- 四阶段：从 `ckpt_seq_final.pt` 接 0a/0b/1/2，只在 43/46 上训练；`use_gain=False`、`p=2`、$f'$ 冻结，优化器只更新 $f$。
- 43/46 都是对照飞行，阶段 0b 会保存一个与 0a 相同的空跑 checkpoint。
- 冒烟：`sbatch kernel_ode/sbatch/seq43_46_smoke.sbatch`。

冒烟示例：

```bash
python kernel_ode/scripts/train.py --stage all --tag smoke \
  --out kernel_ode/results/run_smoke --device cpu \
  --width 8 --depth 1 --window 8 \
  --stage1-steps 3 --stage2-steps 3 \
  --stage2-window 24 --stage2-batch 2 --stage2-chunk 8 \
  --val-per-flight 1 --eval-every 1 --patience 2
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

43/46 诊断额外产物：

- `sequence.json`：选鸽顺序
- `ckpt_seq_01_*`…`ckpt_seq_06_*`：每只训完的模型
- `ckpt_seq_final.pt`：接四阶段的最终逐鸽模型
- `train_seq_*.csv`、`seq_summary.csv`：逐鸽训练日志与 val 汇总

`--no-falcon` 评测时文件名追加 `_nofalcon` 后缀。
