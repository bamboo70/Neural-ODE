"""为每个已处理 flight 生成群体质心轨迹 npz（只产数据，不画图）。

用法（项目根目录下）：python preprocess/scripts/build_centroid.py
前置：先运行 build_dataset.py 生成 data/processed/flight_*.npz
输出：data/processed/centroid/flight_XXX_{predator|control}.npz
      data/processed/centroid/centroid_qc.csv
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(SUB / "src"))
from centroid import (CENTROID_MIN_OBS_FRAC, SCHEMA_VERSION,  # noqa: E402
                      centroid_track)

SRC = REPO / "data" / "processed"
OUT = SRC / "centroid"


def _qc(fid, cond, n_birds, out):
    spd = np.hypot(out["vx"], out["vy"])
    spd = spd[np.isfinite(spd)]
    return dict(
        flight=fid,
        condition=cond,
        N=n_birds,
        T=len(out["times"]),
        valid_pct=round(100.0 * out["valid"].mean(), 1),
        filled_pct=round(100.0 * out["filled"].mean(), 1),
        vel_pct=round(100.0 * np.isfinite(out["vx"]).mean(), 1),
        n_obs_med=float(np.median(out["n_obs"])),
        f_obs_p05=round(float(np.percentile(out["f_obs"], 5)), 3),
        speed_p50=round(float(np.percentile(spd, 50)), 2) if spd.size else np.nan,
        speed_p99=round(float(np.percentile(spd, 99)), 2) if spd.size else np.nan,
    )


def main():
    files = sorted(SRC.glob("flight_*.npz"))
    if not files:
        raise SystemExit(f"no processed flights under {SRC}; run build_dataset.py first")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in files:
        z = np.load(f)
        fid = int(z["flight"])
        cond = str(z["condition"])
        out = centroid_track(z["X"], z["Y"], z["valid"], z["times"])
        rec = dict(schema_version=SCHEMA_VERSION, kind="centroid",
                   flight=fid, condition=cond, **out)
        tag = "predator" if cond == "p" else "control"
        np.savez_compressed(OUT / f"flight_{fid:03d}_{tag}.npz", **rec)
        rows.append(_qc(fid, cond, z["valid"].shape[1], out))

    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "centroid_qc.csv", index=False)
    print(rep.to_string(index=False))
    print(f"\nmin_obs_frac={CENTROID_MIN_OBS_FRAC:.3f}  flights={len(rep)}"
          f"  written to {OUT}")


if __name__ == "__main__":
    main()
