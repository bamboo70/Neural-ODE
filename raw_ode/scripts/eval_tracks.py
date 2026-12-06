"""逐轨迹 Neural ODE 评测：加载 checkpoint，稠密预测、指标、预测落盘。

用法：python raw_ode/scripts/eval_tracks.py --width 128 [--flights 11 21]
输出：raw_ode/results/metrics_width<W>.csv、pred_width<W>.npz、终端汇总。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from common.tracks import load_flight, load_track
from common.metrics import track_metrics
from ode_model import predict_track

FIELDS = ["flight", "pigeon", "condition", "n_valid", "n_eval",
          "rmse", "mae", "median_err", "dir_deg",
          "width", "iters", "Nfe", "train_time", "early_stop"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--flights", type=int, nargs="*", default=None)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=SUB / "results")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    ckpt_dir = args.ckpt or (SUB / "results" / "ckpt" / f"width{args.width}")
    args.out.mkdir(parents=True, exist_ok=True)
    flights_wanted = set(args.flights) if args.flights else None

    ckpts = sorted(ckpt_dir.glob("flight_*_pigeon_*.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints under {ckpt_dir}")

    rows, preds = [], {"flight": [], "pigeon": [], "times": [], "pred": [], "anchor": [], "offset": []}
    n_skip = 0
    for ck_path in ckpts:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if not ck.get("done", False):
            n_skip += 1
            continue
        fid, pid = int(ck["flight"]), int(ck["pigeon"])
        if flights_wanted and fid not in flights_wanted:
            continue
        z = load_flight(fid)
        j = int(np.flatnonzero(np.asarray(z["pigeon_ids"]) == pid)[0])
        tr = load_track(fid, j, holdout_frac=args.holdout_frac, seed=args.seed, z=z)

        px, py, nfe, _ = predict_track(tr, ck_path, device)
        pred = np.stack([px, py], -1)
        mask = tr.holdout & np.isfinite(px) & np.isfinite(py)
        m = track_metrics(px, py, tr, mask=mask)
        rows.append(dict(flight=fid, pigeon=pid, condition=tr.condition,
                         n_valid=int(tr.valid.sum()), **m,
                         width=int(ck["width"]), iters=int(ck["steps"]), Nfe=int(nfe),
                         train_time=float(ck["train_time"]),
                         early_stop=int(bool(ck["early_stop"]))))
        preds["flight"].append(fid)
        preds["pigeon"].append(pid)
        preds["times"].append(tr.t)
        preds["pred"].append(pred)
        preds["anchor"].append(tr.valid & ~tr.holdout)

    if n_skip:
        print(f"skipped {n_skip} unfinished checkpoints")
    if not rows:
        raise SystemExit("no finished tracks evaluated (check --flights / --ckpt)")

    with open(args.out / f"metrics_width{args.width}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    offset = np.cumsum([0] + [len(t) for t in preds["times"]])
    np.savez_compressed(
        args.out / f"pred_width{args.width}.npz",
        flight=np.array(preds["flight"]), pigeon=np.array(preds["pigeon"]),
        offset=offset, times=np.concatenate(preds["times"]),
        pred=np.concatenate(preds["pred"]),
        anchor=np.concatenate(preds["anchor"]),
        width=args.width,
    )

    print(f"\n{'cond':4s} {'n':>4s} {'RMSE med':>9s} {'IQR':>7s} {'MAE med':>8s} "
          f"{'dir med':>8s} {'Nfe med':>8s}")
    for cond in ("c", "p"):
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            continue
        rm = np.array([r["rmse"] for r in rs])
        md = np.array([r["dir_deg"] for r in rs])
        nfe = np.array([r["Nfe"] for r in rs], float)
        print(f"{cond:4s} {len(rs):4d} {np.median(rm):9.2f} "
              f"{np.percentile(rm, 75) - np.percentile(rm, 25):7.2f} "
              f"{np.median([r['mae'] for r in rs]):8.2f} {np.nanmedian(md):8.2f} "
              f"{np.median(nfe):8.0f}")
    print(f"\nwrote {args.out}/metrics_width{args.width}.csv, pred_width{args.width}.npz")


if __name__ == "__main__":
    main()
