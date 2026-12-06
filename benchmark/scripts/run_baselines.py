"""数值基线重建驱动：逐轨道预测、指标、稠密预测落盘。

用法：python benchmark/scripts/run_baselines.py [--flights 11 21] [--methods pchip linear cv]
输出：benchmark/results/metrics_<method>.csv、pred_<method>.npz、summary.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from common.tracks import flight_ids, iter_tracks
from common.metrics import track_metrics
from baselines import PREDICTORS

FIELDS = ["flight", "pigeon", "condition", "n_valid", "n_eval",
          "rmse", "mae", "median_err", "dir_deg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", type=int, nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=list(PREDICTORS))
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-valid", type=int, default=100)
    ap.add_argument("--out", type=Path, default=SUB / "results")
    args = ap.parse_args()

    for m in args.methods:
        if m not in PREDICTORS:
            raise SystemExit(f"unknown method {m}; choices {list(PREDICTORS)}")

    args.out.mkdir(parents=True, exist_ok=True)
    fids = args.flights or flight_ids()
    rows = {m: [] for m in args.methods}
    preds = {m: {"flight": [], "pigeon": [], "times": [], "pred": [], "anchor": []}
             for m in args.methods}

    t0 = time.time()
    for fid in fids:
        n = 0
        for tr in iter_tracks(fid, min_valid=args.min_valid,
                              holdout_frac=args.holdout_frac, seed=args.seed):
            n += 1
            anchor = tr.valid & ~tr.holdout
            for m in args.methods:
                xh, yh = PREDICTORS[m](tr.t, tr.x, tr.y, anchor, tr.t)
                mm = track_metrics(xh, yh, tr)
                rows[m].append(dict(method=m, flight=tr.flight, pigeon=tr.pigeon_id,
                                    condition=tr.condition,
                                    n_valid=int(tr.valid.sum()), **mm))
                d = preds[m]
                d["flight"].append(tr.flight)
                d["pigeon"].append(tr.pigeon_id)
                d["times"].append(tr.t)
                d["pred"].append(np.stack([xh, yh], axis=-1))
                d["anchor"].append(anchor)
        print(f"flight {fid:3d}: {n} tracks  ({time.time() - t0:6.1f}s)")

    summary = []
    for m in args.methods:
        with open(args.out / f"metrics_{m}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["method"] + FIELDS)
            w.writeheader()
            w.writerows(rows[m])

        d = preds[m]
        offset = np.cumsum([0] + [len(t) for t in d["times"]])
        np.savez_compressed(
            args.out / f"pred_{m}.npz",
            flight=np.array(d["flight"]), pigeon=np.array(d["pigeon"]),
            offset=offset, times=np.concatenate(d["times"]),
            pred=np.concatenate(d["pred"]),
            anchor=np.concatenate(d["anchor"]),
        )

        for cond in ("c", "p"):
            rs = [r for r in rows[m] if r["condition"] == cond]
            if not rs:
                continue
            rec = {"method": m, "group": cond, "n_tracks": len(rs)}
            for k in ("rmse", "mae", "median_err", "dir_deg"):
                v = np.array([r[k] for r in rs], dtype=float)
                v = v[np.isfinite(v)]
                if v.size:
                    rec[k + "_med"] = float(np.median(v))
                    rec[k + "_iqr"] = float(np.percentile(v, 75) - np.percentile(v, 25))
                else:
                    rec[k + "_med"] = rec[k + "_iqr"] = float("nan")
            summary.append(rec)

    fields = ["method", "group", "n_tracks", "rmse_med", "rmse_iqr", "mae_med",
              "median_err_med", "dir_deg_med", "dir_deg_iqr"]
    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)

    print(f"\n{'method':8s} {'cond':4s} {'n':>4s} {'RMSE med':>9s} {'IQR':>7s} "
          f"{'MAE med':>8s} {'dir med':>8s}")
    for r in summary:
        print(f"{r['method']:8s} {r['group']:4s} {r['n_tracks']:4d} "
              f"{r['rmse_med']:9.1f} {r['rmse_iqr']:7.1f} "
              f"{r['mae_med']:8.1f} {r['dir_deg_med']:8.1f}")
    print(f"\nwrote {args.out}/metrics_*.csv, pred_*.npz, summary.csv  "
          f"({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
