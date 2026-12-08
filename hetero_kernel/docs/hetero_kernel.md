# 异质交互核（hetero_kernel）

状态：方案说明与实现（2026-12-08）。v1 六组已完成；同日改为 v2：K 步积分、速度自项、径向平滑罚。代码在 `hetero_kernel/src` 与 `scripts`；测试与批量运行只在集群执行，本地不跑。v1 结果保留在旧 run 目录。v2 七组的结果、转弯失效证据与选参诊断见 [`v2_results.md`](v2_results.md)。
定位：第二个基于核的保底模型。邻居项不再用 MLP，而是把未知交互核写成固定基的线性展开，岭回归闭式求解；不做梯度训练、不做 rollout 反传。与 `kernel_ode_old` 共用数据口径与评测协议，用来回答：非参数核能否解释鸽群（含天敌）的加速度与长时轨迹。

## 1. 数据与划分

- 数据：`data/processed/*.npz`；有效观测 `observed = valid & ~filled & finite`；`filled` 与 NaN 一律按缺失处理，不插值。
- 飞行级划分沿用 `common.flights.flight_split()`：

| 划分 | 捕食 | 对照 |
|---|---|---|
| test | 11、21 | 43、46 |
| val | 9、32 | 22、38 |
| train | 22 次 | 12 次 |

- flight 33 排除；holdout 沿用逐鸟 10%（`seed=0`），与 benchmark / raw_ode / kernel_ode_old 同帧。holdout 帧不进拟合。
- 天敌按外生轨迹处理：只取 `falcon_valid` 的帧，不预测 falcon 运动，不参与损失。
- 两个实验设计的数据范围不同：
  - **A1**：只用 train 中 12 次对照飞行；模型只有鸽子-鸽子核。
  - **B**：用全部 34 次 train 飞行；鸽子-鸽子核 + 天敌-鸽子核。
  - val/test 不变。A1 在捕食 val/test 上只作分布外诊断，不参与选择。

## 2. 模型骨架

$$
\dot x_i=v_i,\qquad
\dot v_i=\sum_{k\in\mathcal K}\frac{1}{N_i^{(k)}}\sum_{j\in\mathcal S_i^{(k)}} F^{ab}_{ij}
\;+\;\psi\big(|v_i|\big)\,v_i,
\qquad a=c(i),\ b=c(j).
$$

- A1：$\mathcal K=\{p\}$；B：$\mathcal K=\{p,f\}$。
- $N_i^{(k)}$ 是该帧内类型 $k$ 的**保留邻居数**（见 §5），对邻居取平均；falcon 只有一只，$N_i^{(f)}=1$。
- **自项** $\psi(|v_i|)v_i$：沿本鸽速度方向、只改速率不改方向；$\psi$ 是速率的一元核，基展开见 §4。交互项全是相对速度 $u=v_j-v_i$ 的成对项，动量守恒，整群速率无法改变；自项是唯一能改变整群速率的项。转弯仍只能来自交互项。v1 无自项。
- 时间离散用 K 步梯形积分（避免对速度求导）：
  $$
  \sum_{n=m}^{m+K-1}\frac{\Delta t}{2}\Big(g_i(t_n)+g_i(t_{n+1})\Big)
  =v_i(t_{m+K})-v_i(t_m)+\varepsilon_{i,m},
  $$
  右端 $g_i$ 即上一式的加速度，每帧各自用当帧的位置/速度与保留邻居集合，K 默认 5（1 s）。

## 3. 三个核变体

记 $u_{ij}=v_j-v_i$，$r_{ij}=\|x_j-x_i\|$，$\hat r_{ij}=(x_j-x_i)/r_{ij}$，
$\hat t_{ij}=J\hat r_{ij}$（$\hat r$ 逆时针转 $90^\circ$）。

### V0 各向同性

$$
F^{ab}_{ij}=\phi^{ab}(r_{ij})\,u_{ij}.
$$

每个类型对一个未知一元核。V0 是基线，与 `kernel_ode_old` 的成对核同输入（距离 + 相对速度），只是把 MLP 换成线性基。

### V1 连线各向异性

$$
F^{ab}_{ij}
=\phi^{ab}_{\parallel}(r_{ij})\,(u_{ij}\cdot\hat r_{ij})\,\hat r_{ij}
+\phi^{ab}_{\perp}(r_{ij})\,(u_{ij}\cdot\hat t_{ij})\,\hat t_{ij}.
$$

即把相对速度拆成沿连线/垂直连线两个分量，各配一个一元核；不引入二维非参数回归。$(\hat r,\hat t)$ 局部坐标随构型旋转，整体严格旋转等变。
交叉项 $M_{\parallel\perp},M_{\perp\parallel}$ 本批不做；若残差随连线方向系统变化再考虑。

### V2 朝向各向异性

$$
F^{ab}_{ij}=\phi^{ab}\!\big(r_{ij},\cos\theta_i\big)\,u_{ij},
\qquad \theta_i=\angle\big(\hat r_{ij},\hat v_i\big).
$$

核依赖"连线与本鸽速度方向"的夹角，用来表达正前/正后交互弱（盲区）。基函数取径向 × 角度：
$\psi_l(r)\chi_m(\theta)$，$\chi_0=1$，$\chi_m(\theta)=\cos(m\theta)$（左右镜像对称），$m\le M$。
V2 **只调制强度，不改变力的方向**；更一般的方向调制不在本批。

### 嵌套关系

- V0 $\subset$ V1：取 $\phi_\parallel\equiv\phi_\perp$。
- V0 $\subset$ V2：取 $m=0$。
- V1 与 V2 互不包含，分别与 V0 比较。

| 变体 | 每类型对未知函数 | 每类型对系数数 |
|---|---|---|
| V0 | $\phi(r)$ | $L$ |
| V1 | $\phi_\parallel(r),\phi_\perp(r)$ | $2L$ |
| V2 | $\phi(r,\cos\theta)$ | $(M+1)L$ |

## 4. 基函数与线性系统

- 径向基：均匀节点上的高斯鼓包
  $$
  \psi_l(r)=\exp\!\Big(-\frac{(r-r_l)^2}{2h^2}\Big),\quad
  r_l=l\,h,\quad h=R/L,\quad l=1,\dots,L.
  $$
  首批 $L=12$（去噪版）或 $24$（对照组）；截断 $R_{pp}$、$R_{pf}$ 分别取。
- 自项基：速率轴 $[0,V]$，$V=25$ m/s，同样用高斯鼓包
  $$
  \xi_l(s)=\exp\!\Big(-\frac{(s-s_l)^2}{2h_v^2}\Big),\quad
  s_l=l\,h_v,\quad h_v=V/L_v,\quad l=1,\dots,L_v,
  $$
  $L_v=8$；$\psi(s)=\sum_l s_l\,\xi_l(s)$。第 $l$ 列特征是 $\xi_l(|v_i|)\,v_i\in\mathbb R^2$，两分量共用同一标量系数 $s_l$。
- 拟合用 K 步窗口（$K=5$）。每个样本 $(i,m)$、每个类型对 $(a,b)$、每个基 $l$（V1 再分 $\parallel/\perp$）一行特征：
  $$
  A_{(i,m),(ab,l)}
  =\sum_{n=m}^{m+K-1}\frac{\Delta t}{2N_i^{(b)}(t_n)}\sum_{j\in\mathcal S_i^{(b)}(t_n)}
  \Big[\psi_l(r_{ij}^n)\,\xi_{ij}^n+\psi_l(r_{ij}^{n+1})\,\xi_{ij}^{n+1}\Big],
  $$
  $\xi=u$（V0/V2），$\xi=(u\cdot\hat r)\hat r$ 或 $(u\cdot\hat t)\hat t$（V1）；V2 的 $\psi_l$ 换成 $\psi_l(r)\chi_m(\theta_i)$。邻居集合与 $N_i^{(b)}$ 逐帧取（见 §5）。
- 右端：$b_{i,m}=v_i(t_{m+K})-v_i(t_m)\in\mathbb R^2$；2 维输出共用同一组标量系数，每个样本贡献 2 个方程。
- 目标函数（$c$ 为交互系数，$s$ 为自项系数，$c_b$ 是第 $b$ 块的系数序列）：
  $$
  \min_{c,s}\;\sum_{f}\frac{1}{W_f}\sum_{i,m}
  \big\|A_{i,m}\theta-b_{i,m}\big\|^2
  +\lambda\|c\|^2+\lambda\rho_{\rm self}\|s\|^2
  +\mu\sum_b\|D_2c_b\|^2+\mu\rho_{\rm self}\|D_2s\|^2,
  $$
  $W_f$ 为飞行 $f$ 的有效窗口行数；$D_2$ 是沿径向系数的二阶差分（V1 的 par/perp 各一条，V2 的每个角度阶各一条；自项沿速率）。
- 装配：按 flight/帧分块流式累加 $A^\top W A$ 与 $A^\top W b$，不显式存 $A$。列数：A1 为 $L$、$2L$、$(M+1)L$，再加 $L_v$；B 的类型对部分翻倍。
- 求解：
  $$
  \hat\theta=\big(A^\top W A+\mathrm{diag}(\lambda_{\rm vec})+\mu D_2^\top D_2\big)^{-1}A^\top W b,
  $$
  $\lambda_{\rm vec}$ 按块给：交互块共用 $\lambda$（$\lambda_{pf}$ 可用 `pf_factor` 缩放），自项块用 $\lambda_{\rm self}=\lambda\rho_{\rm self}$。一次 Cholesky/`solve`，同时记录条件数。
- 噪声与共线：条件数按块监控；某距离段没有数据时该段系数不可辨识，只能靠 $\lambda$、$\mu$ 收缩。

## 5. 拟合样本口径

- 窗口 $[m,m+K]$：焦点鸽在窗口内**每帧**都需 `observed & ~holdout`；holdout 帧不进拟合（v1 漏了这条，v2 修正）。
- 邻居逐帧 pairwise-complete：在帧 $n$，邻居 $j$ 需当帧 `observed & ~holdout` 且距离不超过截断才进入该帧的力，$N_i^{(k)}(t_n)$ 取当帧保留数。K 步梯形每帧各用自己的邻居集合。
- 一个窗口至少在一帧里有 1 个邻居，否则丢弃。
- 行权重：对每个飞行先除以本飞行的窗口行数，再对飞行取平均，即**飞行等权**，避免大群/长飞行主导。
- 不插值补邻居；不做逐飞行参数、不做 gain。

## 6. 实验方案

v2 本批只做 A1（12 次对照），共 7 次拟合：$\{\text{V0},\text{V1},\text{V2}\}\times\{\text{去噪},\text{不去噪}\}$，另加 V0 的 $K=10$ 诊断。B 的代码保留，待 A1 复核后再定。

| 组 | 数据 | 交互核 | 设置 |
|---|---|---|---|
| V0/V1/V2 去噪 | 12 次对照 | 对应变体 + 自项 | $L=12$，$\mu$ 网格 |
| V0/V1/V2 对照 | 12 次对照 | 对应变体 + 自项 | $L=24$，$\mu=0$ |
| V0 $K=10$ | 12 次对照 | V0 + 自项 | $L=24$，$\mu=0$，诊断用 |

- 超参选择：$\lambda$ 与 $\mu$ 联合在 val 上选，指标为 **2 s 闭环 rollout 的逐鸟 RMSE 中位数**；$\lambda\in10^{-8..2}$、$\mu\in10^{-6..2}$（均相对 $\mathrm{tr}(G)/C$），$\rho_{\rm self}=1$。$L$、$M$、$R$、$K$ 首批固定，不进网格。
- 去噪与对照只差 $L$ 和 $\mu$，同一变体内直接对比，判断"变正常"是数据支持还是罚出来的。
- 评测沿用现有协议：
  - 严格闭环 rollout：每鸟在首个非 holdout 有效帧注入一次，此后不再同化；RK4 固定步 $\Delta t=0.2$ s；邻居用预测状态。
  - 指标：holdout 帧 RMSE / MAE / 中位误差 / 方向误差；逐鸟后按条件取 median + IQR。
  - 时长分层：注入后 $\le 0.2/0.5/1/2/4/10$ s 的累积帧。
  - PCHIP 在同一测试飞行、同一 holdout 帧上重算作参考。
  - 报告 20 帧、100 帧与整段 rollout，便于和 `kernel_ode_old` 的 ~207 m 对照。
- 诊断（不进选择）：
  - holdout 上 K 步积分残差（检查线性拟合本身）；
  - 核曲线：V0 的 $\phi(r)$；V1 的 $\phi_\parallel,\phi_\perp$；V2 在 $\theta=0,\pi/2,\pi$ 的切片；自项 $\psi(s)$；
  - 自项与交互项的加速度范数占比（防自项一家独大）；
  - 条件数、各类型对样本量。
- A1 与 B 的差异同时包含"数据量"和"天敌项"两个因素：control 航班上的差异主要反映数据量，捕食航班上的差异才与 pf 有关；解读时分开说。

## 7. 实现结构

4 个模块，其余是脚本；V0/V1/V2 的差别只集中在 `kernel.py` 的 `frame_terms`。

```
hetero_kernel/
├── src/
│   ├── kernel.py    # PairSpec；径向/角度/速率基；列布局；frame_terms（唯一特征实现）
│   ├── design.py    # flight_arrays / data_stats / K 步 accumulate / 平滑罚 / solve_ridge
│   ├── model.py     # hold_falcon / velocity_at / KernelModel.accel / rollout_flight
│   └── evaluate.py  # 指标、时长分层、PCHIP、pred 打包
├── scripts/
│   ├── fit.py       # 数据统计 -> 法方程 -> λ 路径 -> coeff.npz
│   ├── eval.py      # test 严格 rollout -> metrics/pred
│   ├── plot.py      # 核曲线、误差-时长、最差个体轨迹
│   └── plot_rollout.py  # F/R 型混合诊断图（焦点鸽自由 / 质心虚拟鸽）
├── tests/test_hetero.py   # unittest，无 pytest 依赖
├── sbatch/run_all.sbatch  # 测试 + 6 组合串行
├── docs/hetero_kernel.md
└── results/         # 不随仓库
```

三条约定：

- `frame_terms` 同时被拟合（梯形两帧平均）和 rollout（当前帧）调用，公式不会写岔。
- `make_layout` 的列顺序同时被 design 与 model 使用。
- `design.py` 的线代部分（`solve_ridge`）不依赖 model/rollout；λ 选择由 `fit.py` 注入打分。

`accumulate` 按飞行等权：每飞行先除以自己的窗口行数，再对飞行取平均。邻居逐帧 pairwise-complete，$N_i$ 用当帧保留数；K 步窗口的每帧各用当帧的邻居集合与特征。

## 8. 运行与测试（集群）

本地不装/不跑；在集群 `$HOME/Neural-ODE` 下执行。

单组合（去噪版）：

```bash
python hetero_kernel/scripts/fit.py --design A1 --variant V0 --tag a1_v0_den \
    --steps 5 --self --nbasis 12 --mu-grid=-6,-4,-2,0,2
python hetero_kernel/scripts/eval.py --run hetero_kernel/results/run_a1_v0_den
python hetero_kernel/scripts/plot.py --run hetero_kernel/results/run_a1_v0_den
```

v2 批次（3 变体 × 去噪/对照 + V0 K=10）用 `hetero_kernel/sbatch/run_all.sbatch` 串行跑：

```bash
sbatch hetero_kernel/sbatch/run_all.sbatch
```

脚本先跑 `python -m unittest discover -s hetero_kernel/tests -v`，通过后再依次拟合并评测。

F/R 型混合诊断图（只读已有 `coeff.npz`，不重新拟合）：

```bash
python hetero_kernel/scripts/plot_rollout.py --run hetero_kernel/results/run_b_v0 --modes F R
TAG=b_v0 sbatch --export=ALL,TAG=b_v0 hetero_kernel/sbatch/plot_rollout.sbatch
```

F 型=焦点鸽锚点后自由、其余逐帧注入真实观测；R 型=预处理质心作为额外虚拟同类鸽参与加速度，橙线为预测鸽群质心。产物在 `run_<tag>/rollout/F|R/`，指标 `metrics_F.csv`、`metrics_R.csv`。

`fit.py` 常用参数：`--steps 5`（K）、`--self`、`--nbasis 12`、`--nbasis-self 8`、`--order 4`、`--lambdas=-8,-6,-4,-2,0,2`、`--mu-grid=-6,-4,-2,0,2`（空 = 不去噪）、`--self-lam-factor 1.0`、`--pf-factor 1.0`、`--r-pp/--r-pf`（0 = 数据分位自动）、`--inspect`（只打印统计）。

产物在 `results/run_<tag>/`：

- `config.json`、`metrics_val.csv`、`coeff.npz`（系数、λ、条件数、G/h）
- `metrics_test.csv`、`metrics_pchip.csv`、`metrics_horizon.csv`
- `pred_test.npz`、`kernel_curves.npz`、`figs/`

## 9. 参数与待定

| 符号 | 含义 | 首批取值 |
|---|---|---|
| $R_{pp}$ | 鸽子截断 | 训练集 pp 距离 99% 分位（先统计；候选 8/10/12 m） |
| $R_{pf}$ | 天敌截断 | 训练集 falcon 距离 95% 分位，上限 100 m |
| $L$ | 径向基个数 | 12（去噪）/ 24（对照）；V2 的径向部分同 |
| $h$ | 节点间距 | $R/L$ |
| $M$ | 角度阶数（V2） | 4 |
| $K$ | 积分步数 | 5（1 s）；诊断 10 |
| $L_v$ | 自项速率基个数 | 8 |
| $V$ | 自项速率上限 | 25 m/s |
| $\lambda$ | 岭参数 | 对数网格 $10^{-8}\sim10^{2}$（按 $\mathrm{tr}(G)/C$ 归一） |
| $\mu$ | 平滑罚 | 对数网格 $10^{-6}\sim10^{2}$（同上归一），空 = 0 |
| $\rho_{\rm self}$ | 自项岭倍数 | 1 |
| $\Delta t$ | 积分/采样步长 | 0.2 s |
| 积分器 | | RK4 |

待数据统计后固定：$R_{pp}$、$R_{pf}$、各类型对样本量与 falcon 可见帧占比。

## 10. 已知边界与风险

- **K 步拟合 ≠ 长时最优**：窗口目标平均掉 1 s 内的细节，长 rollout 仍可能漂移；与 `kernel_ode_old` 共有。
- **pf 样本稀少**：天敌只有一只，V2 的角度基会进一步稀释；预期 pf 曲线噪声大，靠 $\lambda_{pf}$ 收缩。
- **A1/B 的数据量混杂**：见 §6 最后一条。
- **缺失的相关性**：逐帧 pairwise-complete 假设缺失与状态无关；窗口要求焦点鸽全程有观测，holdout 会再削掉一部分窗口。
- **外推**：核只在数据覆盖的距离/角度/速率范围内有保证；速率超过 $V$ 时自项基全为 0，属于硬截断，解读高速段要小心。
- **V2 的速率**：二维非参数，样本效率低于 V0/V1；若 val 上无改善，优先相信 V0/V1。
- **自项可能吸走交互项**：拟合本身看不出因果，需报告自项/交互项加速度范数占比；自项不能产生转弯，转弯仍归交互项。
- **与 v1 不可直接比**：v1 的 `flight_arrays` 未排除 holdout，v2 已修；v1 结果只作历史参照。

## 参考

Lu, Maggioni, Tang. *Learning interaction kernels in heterogeneous systems of agents from multiple trajectories.* arXiv:1910.04832（PDF 在 `D:\Neural ODE\ref\1910.04832.pdf`）；参考实现 LearningDynamics（MATLAB）。
