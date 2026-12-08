# common：跨子项目共享口径

各模型子项目（benchmark / raw_ode / kernel_ode / kernel_ode_old）共用的数据读取、留出划分与评测指标。
只依赖 numpy（不引入 torch），保证各基线的评测帧完全一致、结果可比。

## 结构

```
common/
├── tracks.py    # 逐个体轨迹视图（Track）
├── flights.py   # 整次飞行视图（FlightView，全体个体 + 猎鹰）
└── metrics.py   # masked 轨迹指标
```

## tracks.py

- `load_track(fid, j)` → `Track`：单只鸽子的一条轨迹，含 `t / x / y`、
  `valid`（真实观测）、`holdout`（留出评测帧）、归一化常数 `t_ref / cx / cy / scale`
  （时间除以末帧时刻，位置减质心除以 RMS 半径）。
- `iter_tracks(fid, min_valid=100)`：该飞行中观测帧数达标的全部个体。
- `flight_ids()` / `load_flight(fid)`：枚举与读取 `data/processed/*.npz`。

## flights.py

- `load_flight_view(fid)` → `FlightView`：整群位置/速度 `(T, N)`、`observed`、
  `holdout` 与猎鹰观测 `falcon_*`；提供 `train_mask()` / `eval_mask()`。
- `flight_split()`：固定的飞行级划分——test `(11, 21, 43, 46)`、
  val `(9, 22, 32, 38)`、排除 `33`，其余为 train（kernel_ode / kernel_ode_old 使用）。
- `split_conditions()`：各划分的飞行数、个体数与捕食/对照构成，供日志。

## metrics.py

- `rmse / mae / median_error / direction_error_deg`：均为 masked 版本，
  `pred/true` 为 `(T, 2)` 米制位置；方向误差是相邻帧位移夹角（预测需全帧稠密）。
- `track_metrics(pred_x, pred_y, track)`：单条轨迹的一组指标，默认用 `holdout` 掩蔽。
- `summarize(rows)`：按组汇总中位数与 IQR。

## 评测口径（三处一致）

- holdout：从 `valid` 帧随机抽 10%，随机数种子为 `[0, flight, pigeon_id]`；
  `Track` 与 `FlightView` 使用同一随机序列，因此逐轨基线和整群基线抽中的是同一批帧。
- `observed = valid & ~filled & finite`；held-out 帧一律不参与训练。
- `filled` 为预处理填补帧（如线性插值补缺），不算真实观测，不进入训练或评测。
