# 数据预处理说明（schema v3）

本文档对应 `preprocess/src/preprocess.py` 与 `preprocess/scripts/build_dataset.py`，描述从 Dryad 原始
CSV 到 `data/processed/*.npz` 的全部处理、参数与质检结果。

## 1. 输入

`data/raw/doi_10_5061_dryad_905qfttkc__v20220209/all_emp_data.csv`
（Papadopoulou et al. 2022，原始 GPS 轨迹由 Sankey et al. 2021 收集并预处理）。

- 43 次飞行，键为 `study.flight`（编号 9–51）；`condition` = `p`（捕食，27 次）/ `c`（对照，16 次）。
- 5 Hz（0.2 s），每只鸟每个时间戳一行；单次飞行 7–34 只。
- 缺失表现为定位列（`lon`/`lat` 及派生列）为 NaN，而非行被删除：原始 111,298 行中 16.4% 缺失。
  缺失主要是单鸟掉点（不存在整帧全缺）；作者未做插值，只删错点并在分析时按可用个体计算。
- 原始数据**包含起飞段**（前 5 s 群体中位速度中位仅 2.4 m/s），且**没有做** 500 m 站点半径裁剪。

## 2. 输出

每次飞行一个文件：`data/processed/flight_XXX_{predator|control}.npz`，共 43 个。

### 2.1 字段说明

所有数组共享两个维度：**T = 裁剪后的帧数**（0.2 s 一帧），**N = 该次放飞的个体数**。
同一行是同一时刻的全体成员，同一列是一只鸟的完整时间序列（`X[t, j]` 即第 j 只鸽子在
时刻 t 的位置）。T、N 因飞行而异。缺测一律记 **NaN**，不是 0 或哨兵值。

**身份与时基**

- `flight`、`condition`：原始场次编号（9–51）与组别（`p` 捕食 / `c` 对照）。
- `dt`：采样间隔，0.2 s。
- `times`：长度 T 的秒数（每帧一个值）。已裁掉起飞段，首值不一定为 0
  （如 flight 11 从 3.8 s 起），不同飞行的时间轴各从自身记录起算。
- `schema_version`：字段约定的版本号，当前 3（见 §2.2；v2 起提供逐鸽与天敌的 3D 距离/速率，
  v3 起另提供头朝向 `heading_enu` 与天敌重建质量列 `falcon_residual`/`falcon_h_clipped`）。
- `trim_frame`、`origin_lon`、`origin_lat`：溯源信息——起飞裁剪落在原始第几帧、
  局部坐标原点对应的经纬度。

**位置与速度**

- `pigeon_ids`：原始个体编号，顺序即矩阵列顺序。
- `X`、`Y`：平面位置（米），局部直角坐标，x 向东、y 向北；原点取该飞行首个有定位
  时刻的群体质心。
- `VX`、`VY`：速度（m/s），由位置经 SG 平滑求导（见 §3.4）；缺测处为 NaN，
  段长不足 7 帧的孤立点也留 NaN。
- `heading_enu`：头朝向（弧度，ENU 数学角：0 = 东、逆时针为正），由原始 `focal_head`
  列按 GPS 航向约定（0 = 北、顺时针）转换而来（见 §3.8）；与位置同为 (T, N)，
  缺测为 NaN。它是身体系极轴的更干净来源（不依赖 SG 导数），覆盖与精度见 §3.8。

**掩码**（T×N 布尔表，与 `X` 逐单元对应）

- `valid`：真实观测。
- `filled`：≤1 s 的内部短缺口经 PCHIP 插的值（见 §3.3），与 `valid` 互斥。
- 两者皆 False 的单元即 NaN：不可用。
- 用途：损失里用哪套帧作监督目标属于下游设计（只用 `valid`，或 `valid|filled`
  并对 filled 降权）；数据侧只如实标注。
- 仓库统一约定（`common/flights.py`）：`observed = valid & ~filled`，
  `init/anchor = observed & ~holdout`；各方法文档必须显式声明训练/评测用的是哪套掩码。

**猎鹰**（逐帧序列，不是矩阵；对照飞行全部为 False / NaN）

- `falcon_valid`：该帧二维重建是否成功。
- `falcon_X`、`falcon_Y`：猎鹰平面位置（米），供可视化与 rollout 使用。
- `falcon_VX`、`falcon_VY`：猎鹰平面速度（m/s）。
- `falcon_h`：猎鹰相对鸽群的竖直距离（米，非负），由 §3.5 的拟合解校正得到；
  拟合失败处为 NaN，解被截断处为 0（配 `falcon_h_clipped` 标记），用时须配 `falcon_valid`。
- `falcon_Vh`：`falcon_h` 的变化率（m/s，SG 一阶导，§3.5）。
- `falcon_residual`：该帧二维重建的最小二乘残差 rms（单位 **m²**，即距离平方的残差，
  不可解帧为 NaN）。物理锚点：距离 d 处 `dist2pred` 舍入误差 δ 产生的 d² 误差约 2·d·δ。
  用于下游"该帧天敌信息是否可信"的质量筛选（τ 阈值策略见 kernel_ode 设计文档），
  预处理不删帧、不设阈值，只如实标注。
- `falcon_h_clipped`：该帧解出的 h²<0 被截断为 0（bool，不可解帧为 False）。
  截断帧的重建量是折中解，只宜作参考（见 §3.5、§5-4）。
- `pred_dist`：逐鸽与猎鹰的**三维距离**（米），即原始 `dist2pred`；不做缺口填充，缺测为 NaN。
- `pred_rate`：`pred_dist` 的变化率（m/s），正=远离、负=接近；SG 一阶导，只在连续有效段上给值（§3.5）。

### 2.2 字段速查表

| 键 | 形状 | 类型 | 含义 |
|---|---|---|---|
| `schema_version` | () | int | 当前为 3 |
| `flight` | () | int | `study.flight` |
| `condition` | () | str | `p` / `c` |
| `dt` | () | float | 0.2 s |
| `times` | (T,) | float | 秒；已裁掉起飞段，首帧即起始时刻 |
| `pigeon_ids` | (N,) | int | 原始个体编号，保持飞行内原编号 |
| `X`, `Y` | (T,N) | float | 局部 ENU，米；x 东、y 北；NaN = 缺失 |
| `VX`, `VY` | (T,N) | float | m/s |
| `heading_enu` | (T,N) | float | 头朝向，弧度，ENU 数学角（见 §3.8） |
| `valid` | (T,N) | bool | 真实观测 |
| `filled` | (T,N) | bool | PCHIP 插值（与 `valid` 互斥） |
| `falcon_valid` | (T,) | bool | 该时刻二维重建成功 |
| `falcon_X`, `falcon_Y` | (T,) | float | 猎鹰平面位置（米） |
| `falcon_VX`, `falcon_VY` | (T,) | float | 猎鹰平面速度（m/s） |
| `falcon_h` | (T,) | float | 校正后的竖直距离（米，非负；见 §3.5） |
| `falcon_Vh` | (T,) | float | 竖直距离变化率（m/s） |
| `falcon_residual` | (T,) | float | 重建 LSQ 残差 rms（m²，见 §3.5） |
| `falcon_h_clipped` | (T,) | bool | 该帧 h²<0 被截断为 0 |
| `pred_dist` | (T,N) | float | 逐鸽与猎鹰的三维距离（米），不填充 |
| `pred_rate` | (T,N) | float | 三维距离变化率（m/s），正=远离 |
| `trim_frame` | () | int | 起飞裁剪在原始帧上的位置（溯源用） |
| `origin_lon`, `origin_lat` | () | float | 局部原点（该飞行首个有定位时刻的群体质心） |

不变式（`qc_report` 已强制检查）：`valid & filled` 为空；`isnan(X) == ~(valid|filled)`；
`X` 与 `Y` 缺失模式一致；`pigeon_ids` 无重复；对照飞行的 `falcon_*`（含 `falcon_residual`）、
`pred_*` 全为 NaN、`falcon_h_clipped` 全为 False。

### 2.3 读取示例

以 `flight_011_predator.npz`（8 只，T=208，约 41.6 s）为例：

```python
import numpy as np
d = np.load("data/processed/flight_011_predator.npz")
X, VX         = d["X"], d["VX"]           # (T, N) 米 / m/s
hdg           = d["heading_enu"]          # (T, N) 弧度，ENU 数学角
valid, filled = d["valid"], d["filled"]   # (T, N) bool
t, ids        = d["times"], d["pigeon_ids"]
d3, rate      = d["pred_dist"], d["pred_rate"]   # (T, N) 三维距离 / 距离变化率
fres, fclip   = d["falcon_residual"], d["falcon_h_clipped"]  # (T,) m² / bool
```

典型取值（前 3 帧、前 4 只）：

```
t[:6]                 [3.8 4.0 4.2 4.4 4.6 4.8]      # 已裁起飞段，起点因飞行而异
ids                   [27 37 43 57 65 84 92 94]      # 原始个体编号
X[0:3, 0:4]           [[-21.27 -23.64 -21.00 -23.01]
                       [-22.38 -24.47 -22.25 -24.26]
                       [-23.08 -24.61 -22.94 -25.09]]
VX[0:3, 0:4]          [[ -6.39  -4.72  -6.32  -6.49]
                       [ -4.54  -2.64  -4.62  -4.77]
                       [ -2.43  -0.35  -2.73  -2.75]]
valid / filled        [0:3, 0:4] 全为 True / False
```

掩码的典型形态：

- 第 4 列（id 65）第 9–75 帧为 NaN：13 s 的长缺口，超出 1 s 阈值，不插值；第 76 帧起恢复。
- 同一列第 0–2 帧为 `filled`：插值在裁剪前进行，该缺口跨越了起飞裁剪边界，
  左锚点落在起飞段内——数值可用，但置信度低于普通内部缺口。
- 猎鹰时刻序列：`falcon_valid` 为 True 处 `falcon_X/Y` 有效；对照飞行恒 False、坐标全 NaN。

## 3. 处理步骤

### 3.1 去重与整理

按 `(study.flight, time, pigeon)` 去重（实际 0 条重复），再按飞行整理为 `(T, N)` 矩阵。

### 3.2 局部 ENU

取该飞行首个有有效定位时刻的群体质心为原点，经纬度转米（纬向 110540 m/deg，
经向 111320·cos(lat) m/deg，误差 <0.3%）。

### 3.3 缺失与短缺口插值

- 定义：`valid` = 真实观测；`filled` = 插值；两者之外为缺失。
- 规则：仅填充**内部**缺口且长度 ≤5 帧（1 s），用 PCHIP（两侧各取至多 4 个有效点）；
  前导/尾部缺口永不外推。插值在起飞裁剪之前完成，故裁剪后窗口开头出现的 `filled`
  可能来自跨越裁剪边界的缺口（左锚点在起飞段内）。
- 依据：在干净航迹上人为挖洞的实验中（每档约 1,400 个样本），PCHIP 的误差为

  | 缺口 | 位置误差(中位) | 速度误差(中位) | 方向误差(p90) |
  |---|---|---|---|
  | 0.2 s | 0.06 m | 0.00 m/s | 0.0° |
  | 0.6 s | 0.13 m | 0.05 m/s | 0.5° |
  | 1.0 s | 0.24 m | 0.23 m/s | 2.1° |
  | 2.0 s | 0.75 m | 0.84 m/s | 8.6° |
  | 3.0 s | 1.52 m | 1.51 m/s | 14.6° |

  1 s 以内速度误差约 1%（基准速度约 19.6 m/s）；2 s 起明显变差，故阈值取 1 s。
- 覆盖率：实际内部缺失帧中约 11% 落在 ≤1 s 的缺口；最终 `filled` 仅占总单元 0.67%。
- 用途：`filled` 帧是否参与监督属于下游损失设计；数据侧只提供标志位。

### 3.4 速度

Savitzky–Golay：窗长 7 帧、二次多项式、`delta=0.2`，在 `valid|filled` 的连续段上求一阶导；
段长 <7 帧则速度留 NaN。97.2%–100% 的 `valid` 帧（平均 99.7%）有速度；
`filled` 帧中约 95% 有速度（少数插值点紧邻长缺口、可用段不足 7 帧）。

### 3.5 猎鹰：二维重建与 3D 距离/速率

原始数据只给每只鸽子的 3D 斜距 `dist2pred`，没有猎鹰坐标。逐时刻解

```
d_i² = (X_f - x_i)² + (Y_f - y_i)² + h²
```

未知数 `(X_f, Y_f, c)`，其中最小二乘的常数项 `c = X_f² + Y_f² + h²`，要求 ≥3 只有效鸟。因此

```
h = sqrt(max(c - X_f² - Y_f², 0))
```

在 v2 修正了此式（v1 直接取 `sqrt(c)`，把猎鹰相对坐标原点的水平距离混进了高差，偏高数十至数百米）。
校验（全量 43 次飞行）：

- 校正后逐帧距离残差中位 0.0003–0.09 m（逐帧 p90 ≤ 0.15 m），与 `dist2pred` 保留 2 位小数的
  舍入量级一致，说明“每帧一个公共竖直偏移”的假设成立；
- 留一鸟重解（N≥8 的 3,251 个时刻）：X 的 sd 中位 0.13 m、Y 0.08 m、h 0.1 m；
- `h` 随时间明显变化（如 flight 11 由 27 m 升至 162 m，flight 21 由 9 m 升至 139 m），
  确实不能当作常数。约 15% 的时刻（713/4,852 帧）解出 `c < X_f² + Y_f²`，按上式截断为 0；
  其中 258 帧的 `h²` 低于 −100 m²。这些多与个别鸟距离不自洽有关（例如 flight 17 第 40–43 帧
  有一只鸽子偏离群 168 m 而 `dist2pred` 仅 100.7 m，无法与“距群 20 m”的天敌同时成立），
  此时 `falcon_X/Y` 是折中解、仅作参考；截断后 `d3 − horiz` 在 13 次飞行中出现低于 −2 m，
  3 次低于 −10 m（最差 flight 17 −41 m）；
- 捕食飞行成功重建覆盖 98%–100% 的时刻；对照飞行无猎鹰数据（全部 NaN）。

**逐鸽 3D 距离与速率**

- `pred_dist` 直接取原始 `dist2pred`（三维直线距离），**不做缺口填充**：缺测帧保持 NaN，
  避免把插值出来的“距离”当成观测用于损失。
- `pred_rate` 为 `pred_dist` 的 SG 一阶导（窗 7、2 阶、`dt=0.2`），逐只鸽子只在连续有效段上求值，
  段长 <7 帧留 NaN；符号约定正=远离、负=接近。
- 与解析式 `[(u_par·horiz) + h·Vh]/d3`（用重建的 `X/Y/VX/VY/h/Vh` 合成）对比：
  逐飞行相关 0.56–1.000，多数 ≥0.99（flight 16/26/34 为 0.96/0.92/0.93，flight 17 受
  上述坏帧牵连低至 0.56）；逐点差中位 0.0–0.5 m/s。两种口径基本一致，故直接存 SG 导数
  （它是 `pred_dist` 自身的导数，不受重建病态影响）；
  同时保留 `h/Vh` 与平面量，便于 rollout 时在无 z 的模型里合成 3D 几何（`d3 = sqrt(horiz² + h²)`）。
- 覆盖：捕食飞行 `pred_dist` 的非 NaN 单元约占 98%–100%（与二维重建覆盖一致），
  `pred_rate` 因 SG 段长要求略低；对照飞行两者全 NaN。

**v3 新增：重建质量列**

- `falcon_residual`：逐帧 LSQ 残差 rms（m²），即上一步 `b − A·sol` 的 rms。
  `dist2pred` 只保留 2 位小数，故完好帧的残差也应落在舍入量级（约 2·d·δ，δ≈0.005 m）。
  残差显著偏大的帧说明"公共竖直偏移"假设被个别鸟破坏，天敌量不可信。
- `falcon_h_clipped`：h²<0 截断标记。截断帧的重建量是折中解（见上文 713/4,852 帧统计）。
- 预处理**不删帧、不设阈值**：是否采纳该帧的天敌信息由下游按 τ 阈值决定
  （τ 策略见 kernel_ode 设计文档 §6），阈值改动能立即生效、无需重跑预处理。

### 3.6 起飞裁剪

用原始 `speed` 列，按帧取有效鸟的中位速度；首个“>10 m/s 且连续 5 帧（1 s）保持”的时刻之前全部裁掉；
找不到则从首帧开始。裁剪长度平均 2.3 s（中位约 2 s）。部分飞行（如 17、27、33、38）记录开始时
群体已在 13–20 m/s，属于起飞后才开始记录，故不裁剪。

### 3.7 群体质心轨迹（附加产物）

`preprocess/scripts/build_centroid.py` 以主 npz 为基础为每次飞行生成一条质心轨迹，供诊断性
rollout 使用，**不改主 npz**。规则与个体轨迹保持一致：

- 逐帧质心只取 `valid=True` 的个体做等权平均，不掺 PCHIP 伪观测。
  记该帧观测鸽数 `n_obs`、占比 `f_obs = n_obs / N`；仅当 `f_obs >= 2/3` 时质心有效，
  否则记 NaN（先按阈值筛帧，再补缺）。
- 对筛后的质心序列，按 §3.3 的规则做内部短缺口 PCHIP 填充（≤5 帧），
  再按 §3.4 求 SG 一阶导（窗 7、2 阶、`dt=0.2`），连续段短于 7 帧的速度为 NaN。
- 输出 `data/processed/centroid/flight_XXX_{predator|control}.npz`（43 个）与 `centroid_qc.csv`。

字段（一维、长度 T，时基与主 npz 相同）：

| 字段 | 含义 |
|---|---|
| `x`、`y` | 原始质心位置（米）；低于阈值或无观测为 NaN |
| `x_filled`、`y_filled` | 短缺口 PCHIP 填充后的质心位置 |
| `vx`、`vy` | 质心 SG 速度（m/s），非连续段为 NaN |
| `valid` | 该帧 `f_obs >= 2/3` |
| `filled` | 质心短缺口被 PCHIP 填充 |
| `n_obs` | 该帧真实观测鸽数 |
| `f_obs` | 该帧观测占比 |
| `min_obs_frac` | 阈值（2/3），随文件保存 |

覆盖情况：4 个 test flight 中 11/43/46 质心有效帧 100%，21 为 98.1%（补缺后速度覆盖 100%）。
低覆盖飞行按阈值大量置 NaN：33 号 0%（本就被排除）、34 号 6.8%、40 号 14.5%、13 号 32.0%、
27 号 38.7%、17 号 46.3%。质心速度与”逐鸽 SG 速度再平均”的差异：无缺口时完全一致，
有补缺的 21/46 号速度差中位约 0.15 m/s（约 1%），量级与个体速度中位 16–26 m/s 相符。

### 3.8 头朝向（focal_head → ENU，v3 新增）

原始 `focal_head` 是 GPS 航向约定：**弧度，0 = 北，顺时针增加**（值域 [−π, π]，
实测全量范围正是 [−3.09, +3.14]）。与 ENU 数学角（弧度，0 = 东，逆时针增加）的关系为
`h_enu = π/2 − h`，结果再折回 (−π, π]。

依据（`kernel_ode/analysis/heading_qc.py` 对 7 种约定做全量比对，见
`kernel_ode/results/heading_qc/` 与 `docs/heading_qc_results.md`）：

- 该约定下 `heading_enu` 与 SG 速度方向 `atan2(VY, VX)` 的中位差仅 **6.08°**
  （p90 10.8°；85.4% ≤10°；有符号中位 2.08°）→ 身体系≈速度系，heading 是身体系极轴的
  干净来源（不依赖 SG 导数，低速无奇点）。
- 逐飞行（43 个）中位差 1.2–8.3°，p90 ≤ 12.2°；heading 覆盖率 94.7–99.5%（按 valid 帧计）。
- heading 帧间跳变与速度方向跳变几乎一致（中位 10.6 vs 9.9 deg/s），数据本身干净。

存储上 `heading_enu` 与位置同为 (T, N)，缺测为 NaN、不插值（头朝向是观测，不做 PCHIP）。

## 4. 质检汇总（全量 43 次飞行）

- 628 条个体轨迹；裁剪后共 7,343 帧、105,742 个 (帧, 个体) 单元。
- 缺失 16.4%（按单元汇总；逐飞行平均为 13.1%），`filled` 0.67%（逐飞行平均 0.4%）；
  缺失集中在少数飞行（最差 33 号约 54%）。
- 掩码、缺失一致性、时间单调等不变式全部通过。
- 逐飞行明细由 `preprocess/scripts/build_dataset.py` 运行时打印并落盘为
  `data/processed/qc_report.csv`（列：N、T、时长、缺失率、填充率、裁剪、速度分位、
  heading 覆盖率、猎鹰帧数、h 截断帧数、重建残差 med/p90、`pred_dist`/`pred_rate` 覆盖率、
  `falcon_h` 中位/最大值）。
- v3 新增质检项实测（43 飞行，2026-12-26 集群重跑）：heading 覆盖率平均 98.8%（最低 94.7%）；
  转换后 heading 与 SG 速度方向中位差 6.08°（p90 10.78°、85.4% ≤10°），与 heading_qc 独立统计一致；
  天敌重建 4,852 帧有效、其中 713 帧（14.7%）h<0 截断；逐帧残差（m²）p50/p75/p90/p95 =
  1.77/3.77/7.19/10.13（sqrt 后 1.33/1.94/2.68/3.18 m），与 `dist2pred` 舍入量级一致，供下游 τ 定阈值。

## 5. 已知局限

1. 缺失率高（>30%）的飞行（13、17、27、33、34 等）轨迹断续，长缺口会把轨迹切段，影响长时积分与平滑求导。
2. 部分体在飞行中途永久掉线（尾部缺失占 8.2%），不会恢复，也无从插值。
3. `filled` 帧是低置信观测；如果下游把它们当监督目标，可能把插值误差引入损失。
4. `pred_dist` 是原始 3D 斜距，精度受其 2 位小数舍入限制；`falcon_h`、`falcon_X/Y` 是从斜距反解的
   拟合量而非实测坐标。约 15% 的帧 `h` 被截断为 0（高度差偏保守）；个别帧的鸟距离与公共高度
   假设不自洽，此时 `falcon_X/Y` 最多可偏出数十米，只宜作可视化参考，不宜逐帧精读。
   v3 起这些帧可由 `falcon_h_clipped` / `falcon_residual` 识别并按下游阈值排除。
   观测只有平面位置，模型本身仍无 z 状态。
5. 时间轴按各飞行自身记录，起点不必对齐（不同飞行释放时刻不同）。
6. `heading_enu` 覆盖率约 95%–99.5%（不是 100%），且与速度方向存在约 6° 中位差——
   缺 heading 的帧不进以身体系为极轴的训练样本（下游掩码处理），
   差距本身是数据特性，不是预处理缺陷。

## 6. 复现

```bash
# 本地（WSL, conda env testode）或集群（neuralode），项目根目录下执行
python preprocess/scripts/build_dataset.py
python preprocess/scripts/build_centroid.py   # 附加：群体质心轨迹
```

集群（博雅一号）提交：`sbatch preprocess/sbatch/build_dataset.sbatch`
（输出日志在 `preprocess/results/`）。依赖：numpy、pandas、scipy（见 `requirements.txt`）。
原始 CSV 路径与输出路径写在脚本顶部。
