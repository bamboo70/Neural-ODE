# 逐轨迹数值基线

逐只鸽子独立重建位置轨迹的数值基线。与 Neural ODE 基线使用完全相同的留出划分、掩码口径和指标，保证对比公平。

## 1. 评测协议

- 数据视图：`common/tracks.py` 的 `iter_tracks`，`min_valid=100` 帧。
- 输入锚点：`anchor = valid & ~holdout`。holdout 为 valid 帧中按固定种子（`seed=0`）随机抽 10%，按 (flight, pigeon) 独立抽取。
- **filled（预处理补的短缺口）与 NaN 帧既不作为输入，也不进入评测**；评测只用 holdout 帧的真值。
- 三种方法都只能从 anchor 帧取信息：holdout 真值仅用于打分，filled/NaN 不可见。指标衡量的是同一信息集下对留出帧的重建/外推能力，不是对全轨迹的拟合能力。
- 指标（`common/metrics.py`）：RMSE、MAE、中位误差（米）；方向误差为每个 holdout 帧相对前一帧位移的夹角中位数（度，要求全帧稠密预测）。
- 汇总：先按个体得到指标，再按对照/捕食分组取 median 与 IQR。

## 2. 方法

三者接口一致：`predict_at(t, x, y, valid, times) -> (x_hat, y_hat)`，对全部帧输出稠密预测。
**PCHIP 作为主基线**（随机留出与长缺口下均最优），线性与常速度保留为次要对照，不作为 Neural ODE 的主要比较对象。

| 方法 | 定义 | 区间外行为 |
| --- | --- | --- |
| `pchip` | 对锚点做 PCHIP 分段三次单调 Hermite 插值 | 取最近观测值（避免三次外推发散） |
| `linear` | 相邻锚点线性内插（`np.interp`） | 取最近观测值 |
| `cv` | 最近锚点位置 + 局部常速度（速度由相邻锚点差分估计），按时间外推 | 同样按端点速度外推 |

## 3. 运行与产物

```bash
# 全部 43 次飞行、三种方法（数秒）
python benchmark/scripts/run_baselines.py
# 可选：--flights 11 21 --methods pchip linear --holdout-frac 0.1 --seed 0 --min-valid 100
```

输出到 `benchmark/results/`：

- `metrics_<method>.csv`：逐轨道指标，列 `method, flight, pigeon, condition, n_valid, n_eval, rmse, mae, median_err, dir_deg`。
- `summary.csv`：按 (method, condition) 的 median / IQR。
- `pred_<method>.npz`：全部轨道的稠密预测（`flight, pigeon, offset, times, pred, anchor`），供画图与动画复用。

## 4. 可视化

```bash
python benchmark/scripts/plot_results.py       # 箱线图 + 典型轨迹
python benchmark/scripts/gap_sweep.py          # 合成连续缺口压力测试
python benchmark/scripts/animate_flight.py --flight 11   # 整群重建动画
```

- `fig_rmse_by_method`：逐轨道 holdout RMSE 箱线图，按方法 × 条件分组（灰=对照，橙=捕食）。每个箱对应一条轨迹的误差：箱体为 25–75 分位，横线为中位数，须为 1.5×IQR，异常点不显示。读法：箱体越低、越窄越好。
- `fig_example_tracks`：四条代表性轨迹（捕食/对照 × 缺失多/无缺失），叠加观测点、holdout 真值与三种重建曲线；线型区分方法（实线 PCHIP、虚线线性、点线 CV）。看缺口处三种曲线是否分叉。
- `fig_gap_sweep`：**合成缺口压力测试**，主协议之外的诊断。在 valid 段内部挖掉长度 2–32 帧（0.4–6.4 s）的连续块，用其余观测重建，统计块内 RMSE 随缺口长度的变化；点为跨轨迹中位数，带子为 IQR。因为随机 10% 留出几乎只产生 1 帧缺口，主协议看不出长缺口下的方法差异，这张图补足该场景。横纵轴均为对数，曲线近似直线表示误差随缺口长度近似指数增长；精确数值见 `gap_sweep.csv`。
- `anim_flight_XXX.gif`：整群动画，左起依次为观测（valid 实心、filled 空心）与三种方法的重建。每个时刻所有个体都会画出：有观测的个体位置来自观测，缺失个体的位置是方法给出的重建值（空心圈）；尾迹为最近 15 帧（3 s）。猎鹰在取景范围内画实心点，出画时在边缘画三角标记。
- `gap_sweep.csv`：压力测试数值（method, length_frames, seconds, n_blocks, med, q25, q75）。

## 5. 当前结果（43 次飞行，494 条轨迹）

按条件中位数：

| 方法 | 条件 | 轨迹数 | RMSE (m) | MAE (m) | 方向误差 (°) |
| --- | --- | --- | --- | --- | --- |
| pchip | control | 191 | 0.09 | 0.08 | 0.5 |
| pchip | predator | 303 | 0.11 | 0.09 | 0.6 |
| linear | control | 191 | 0.17 | 0.13 | 1.0 |
| linear | predator | 303 | 0.21 | 0.17 | 1.3 |
| cv | control | 191 | 0.16 | 0.14 | 1.2 |
| cv | predator | 303 | 0.19 | 0.16 | 1.6 |

5 Hz 采样下相邻帧位移约 1–3 m，随机留出的缺口多为 1–3 帧，因此留出误差是亚米级；PCHIP 约为线性/常速度的一半，且方向误差明显更低。长缺口下的退化见 `fig_gap_sweep`：2 帧缺口时 PCHIP 约 0.1 m、常速度约 0.17 m；32 帧（6.4 s）缺口时 PCHIP 约 5.3 m、线性约 7.5 m、常速度约 8.8 m，三者差距随缺口变长而拉大。

## 6. 与 Neural ODE 基线的衔接

`raw_ode/` 复用同一数据视图、同一 holdout、同一指标函数与同一套画图/动画脚本；结果 CSV 在基线列基础上增加 `width, iters, Nfe, train_time, early_stop`，图中直接多一条曲线，不需要另做模板。

依赖：numpy、scipy、matplotlib、pandas（仅画箱线图时用于读表）。路径均以脚本位置为锚，可在任意工作目录运行。
