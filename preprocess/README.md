# preprocess：GPS 数据预处理

把原始 `all_emp_data.csv` 转成每次飞行一个 npz
（`data/processed/flight_XXX_{predator|control}.npz`，schema v3，5 Hz）。
处理规则、参数、字段含义与质检数字全部在 `docs/preprocessing.md`，
此处只做导航。

## 结构

```
preprocess/
├── src/preprocess.py        # 核心函数（纯函数，无文件 I/O）
├── src/centroid.py          # 群体质心轨迹（附加产物）
├── scripts/build_dataset.py # 入口：raw CSV → 43 个 npz + 质检表
├── scripts/build_centroid.py# 入口：43 个 npz → 质心轨迹 npz + QC
├── sbatch/build_dataset.sbatch  # 集群（博雅一号）提交脚本
└── docs/preprocessing.md    # 方法、参数、npz schema 与质检结果
```

`src/preprocess.py` 依次完成：剔除重复行、按飞行分组、起飞裁剪、
局部 ENU 坐标（米）、≤1 s 内部缺口 PCHIP 插值、Savitzky–Golay 速度、
`focal_head` → ENU 头朝向转换、猎鹰二维重建（含逐帧残差与 h 截断标记）
与逐鸽 3D 距离/速率，最后 `qc_report` 检查掩码与缺失一致性。

`src/centroid.py` 按 2/3 观测占比筛帧、等权求质心，再做同样的短缺口填充与 SG 求导；
产物在 `data/processed/centroid/`，不改主 npz（详见 `docs/preprocessing.md` §3.7）。

## 运行

```bash
# 项目根目录下
python preprocess/scripts/build_dataset.py
python preprocess/scripts/build_centroid.py   # 可选：质心附加产物
```

只依赖 numpy / pandas / scipy。输出到 `data/processed/`，
控制台打印逐飞行质检表与总体汇总（缺失率、filled 占比、裁剪时长）。

## 与下游的接口

- 数组统一 `(T, N)`（帧 × 个体），NaN 表示缺失；猎鹰为 `(T,)`。
- v2 起捕食飞行提供逐鸽 3D 距离 `pred_dist` 与距离变化率 `pred_rate`（正=远离），
  以及校正后的竖直距离 `falcon_h` 与 `falcon_Vh`；对照飞行这些字段全为 NaN。
- v3 起每只鸽子提供 ENU 头朝向 `heading_enu`（弧度，数学角；由原始 `focal_head`
  按 GPS 航向约定转换，见 `docs/preprocessing.md` §3.8）；天敌重建额外给出
  `falcon_residual`（逐帧 LSQ 残差，m²）与 `falcon_h_clipped`（h²<0 截断标记），
  供下游按质量阈值筛选帧——预处理不删帧、不设阈值，只如实标注。
- `valid` 为真实观测；`filled` 为 PCHIP 插值，二者互斥，之外为缺失。
  `pred_dist` 不做缺口填充，`pred_rate` 只在连续有效段上求。
- 速度只在 `valid | filled` 的连续段上求，短段为 NaN。
- `common/` 在此之上定义 `observed = valid & ~filled`、holdout 与评测口径。
