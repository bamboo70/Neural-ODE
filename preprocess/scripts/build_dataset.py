"""构建预处理数据集：每次飞行生成一个 npz。

用法（项目根目录下）：python preprocess/scripts/build_dataset.py [--out DIR]
输出：data/processed/flight_XXX_{predator|control}.npz
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(SUB / "src"))
from preprocess import build_flight, qc_report, SCHEMA_VERSION  # noqa: E402

CSV = REPO / "data" / "raw" / "doi_10_5061_dryad_905qfttkc__v20220209" / "all_emp_data.csv"
OUT_DIR = REPO / "data" / "processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    out_dir = Path(ap.parse_args().out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    n_dup = int(df.duplicated(["study.flight", "time", "pigeon"]).sum())
    df = df.drop_duplicates(["study.flight", "time", "pigeon"])

    rows = []
    for _, x in df.groupby("study.flight"):
        out = build_flight(x)
        rows.append(qc_report(out))
        tag = "predator" if out["condition"] == "p" else "control"
        np.savez_compressed(out_dir / f"flight_{out['flight']:03d}_{tag}.npz", **out)

    rep = pd.DataFrame(rows)
    rep.to_csv(out_dir / "qc_report.csv", index=False)
    print(rep.to_string(index=False))
    print(
        f"\nflights={len(rep)}  schema=v{SCHEMA_VERSION}  dup_rows_removed={n_dup}"
        f"  total_birds={rep.N.sum()}  mean_missing={rep.missing_pct.mean():.1f}%"
        f"  mean_filled={rep.filled_pct.mean():.1f}%  mean_trim={rep.trim_s.mean():.1f}s"
    )
    p = rep[rep.condition == "p"]
    if len(p):
        print(
            f"falcon 重建: {int(p.falcon_frames.sum())} 帧有效"
            f"（h<0 截断 {int(p.falcon_h_clipped_frames.sum())} 帧）"
            f" 残差 sqrt(med/p90) = {np.nanmedian(p.falcon_resid_med_m):.2f} / "
            f"{np.nanmedian(p.falcon_resid_p90_m):.2f} m"
        )
    print(
        f"heading 覆盖率(valid 帧) = {rep.heading_cov_pct.mean():.1f}%"
        f"（最低 {rep.heading_cov_pct.min():.1f}%）"
    )
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
