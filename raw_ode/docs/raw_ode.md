# 逐轨迹 Neural ODE 基线

每只鸽子一个独立的时间相关向量场 f(t, x)，在归一化坐标下积分重建位置轨迹。与数值基线使用相同的留出划分、掩码口径与指标，主对比对象为 PCHIP。

## 1. 模型与归一化

- 输入 `(t/T, (x-cx)/s, (y-cy)/s)`，输出 `d(x_norm)/d(t_norm)`；`T` 为该飞行末帧时刻（不减起点），`cx, cy` 为 valid 点均值，`s` 为 valid 点 RMS 半径。
- 网络 3→W→W→2，SiLU，权重初始化 N(0, 0.1²)，偏置 0；默认 W=128。
- 归一化常数与训练配置写入 checkpoint，预测时原样还原，不依赖外部文件。

## 2. 监督结构

- 每条 `(flight, pigeon)` 独立训练一个 f，不共享参数，也没有跨个体/天敌输入；f 只看 `(t, x, y)`，时间输入是整次飞行的绝对归一化时间。
- 锚点 `anchor = valid & ~holdout`；holdout 为 valid 中随机 10%（`seed=0`），filled 与 NaN 帧不进入损失。
- 窗口：连续 L=20 帧（4 s），起始帧必须是 anchor，且窗内 anchor 目标帧（不含起点）至少 5 个。窗口可以跨越缺测段——只要求首帧有观测。
- 每步从全部合法起点中随机抽 32 个窗口，各自从首帧状态独立积分 20 帧。

单窗口损失（在归一化坐标上计算，不在米上）：

$$
\ell_s=\frac{\sum_{k=1}^{19}\sum_{c\in\{x,y\}} m_{k,c}\,|\hat p_{k,c}-p_{k,c}|}{2\sum_{k=1}^{19} m_k}
$$

- $m$ 取 `anchor`（训练）或 `holdout`（验证）掩码；**第 0 帧恒被排除**（它是积分初值，不参与监督）。
- L1 用归一化位置计算，等价米误差约为 $\ell \times s$（$s$ 为该轨迹的 RMS 半径），所以同一损失值在不同尺度轨迹上对应的米误差不同。
- 总损失 = 32 个窗口 $\ell_s$ 的均值；每个窗口内部先按有效帧数平均，窗口之间再等权。**因此少数高误差窗口（转弯、对抗机动）会被同批直飞窗口摊薄**，训练损失小不代表每一段都拟合好；评价必须用逐窗口/逐帧误差，不能看训练损失。
- 验证与早停：固定一组验证窗口（起点为 anchor、窗内至少 1 个 holdout 帧），每 50 步计算 holdout-only 的同一个 L1；200 步无改善（$10^{-6}$）即停，回滚到该评估点的最优权重。验证帧与评测帧同为 holdout，即模型选择发生在评测帧上。
- 复现细节：Adam lr=1e-3、weight decay=1e-4，余弦退火至 1%，最多 2000 步；积分器 dopri5，rtol=1e-7、atol=1e-9；每 200 步原子写一次 checkpoint 并标记 `done`，中断残留重训，评测只读 `done` 的轨迹。

## 3. 预测与评测

- 从首个 anchor 帧积分到轨迹末尾，得到全帧稠密预测（米）；首帧之前的帧为 NaN。
- 评测是**纯外推**：训练只在 4 s 窗口内监督，长程一致性没有任何约束，评测中途也没有同化/重锚；误差随积分时长累积，与窗口内拟合质量是两回事。
- 指标与数值基线同源（`common/metrics.py`）：只看 holdout 帧的 RMSE / MAE / 中位误差 / 方向误差；方向误差使用稠密预测的逐帧位移。
- 额外记录 `width, iters, Nfe, train_time, early_stop`（Nfe 为评测积分中的向量场调用次数）。

## 4. 运行

```bash
# 训练（串行、逐条独立；--max-tracks 用于小冒烟）
python raw_ode/scripts/train_tracks.py --width 128
python raw_ode/scripts/train_tracks.py --width 128 --flights 11 --max-tracks 1

# 评测
python raw_ode/scripts/eval_tracks.py --width 128
```

输出：

- `raw_ode/results/ckpt/width<W>/flight_XXX_pigeon_YYY.pt`：逐轨迹 checkpoint。
- `raw_ode/results/train_log.csv`：逐轨迹训练记录。
- `raw_ode/results/metrics_width<W>.csv`：列同数值基线，另有 `width, iters, Nfe, train_time, early_stop`。
- `raw_ode/results/pred_width<W>.npz`：与 `pred_<method>.npz` 同结构（`flight, pigeon, offset, times, pred, anchor`，加 `width`），画图与动画可直接复用。

GPU 评测与训练只需 `--device cuda`（默认自动检测）；脚本路径以文件位置为锚，可在任意工作目录运行。

## 5. 执行与结果

阶段一已执行完毕；实际规模、指标、典型失效与结论见 `stage1_results.md`。本文只保留设计与协议。

## 6. 与数值基线的对比口径

- 主对比：逐轨道 holdout 指标与 PCHIP 对齐（同帧、同掩码、同指标函数）。
- 长缺口：复用 `benchmark/scripts/gap_sweep.py` 的挖块协议（换成 ODE 预测）考察缺口变长时的退化速度；这是 ODE 相对插值的预期优势区间。
- 图件：`plot_results.py` 的箱线图/典型轨迹/动画模板可直接叠加 `pred_width<W>.npz`。
