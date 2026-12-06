# preprocess：GPS 数据预处理

把原始 `all_emp_data.csv` 转成每次飞行一个 npz
（`data/processed/flight_XXX_{predator|control}.npz`，schema v1，5 Hz）。
处理规则、参数、字段含义与质检数字全部在 `docs/preprocessing.md`，
此处只做导航。

## 结构

```
preprocess/
├── src/preprocess.py        # 核心函数（纯函数，无文件 I/O）
├── scripts/build_dataset.py # 入口：raw CSV → 43 个 npz + 质检表
└── docs/preprocessing.md    # 方法、参数、npz schema 与质检结果
```

`src/preprocess.py` 依次完成：剔除重复行、按飞行分组、起飞裁剪、
局部 ENU 坐标（米）、≤1 s 内部缺口 PCHIP 插值、Savitzky–Golay 速度、
猎鹰二维重建，最后 `qc_report` 检查掩码与缺失一致性。

## 运行

```bash
# 项目根目录下
python preprocess/scripts/build_dataset.py
```

只依赖 numpy / pandas / scipy。输出到 `data/processed/`，
控制台打印逐飞行质检表与总体汇总（缺失率、filled 占比、裁剪时长）。

## 与下游的接口

- 数组统一 `(T, N)`（帧 × 个体），NaN 表示缺失；猎鹰为 `(T,)`。
- `valid` 为真实观测；`filled` 为 PCHIP 插值，二者互斥，之外为缺失。
- 速度只在 `valid | filled` 的连续段上求，短段为 NaN。
- `common/` 在此之上定义 `observed = valid & ~filled`、holdout 与评测口径。
