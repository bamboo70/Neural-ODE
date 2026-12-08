#!/usr/bin/env python
"""异质交互核评测入口：test 严格 rollout + PCHIP 同口径。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))

from common.flights import load_flight_view
from hetero_kernel.src.evaluate import (horizon_rows, metrics_rows, pack_flights,
                                        pchip_rows, write_csv)
from hetero_kernel.src.kernel import PairSpec
from hetero_kernel.src.model import KernelModel, rollout_flight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    run = args.run
    with open(run / "config.json") as f:
        cfg = json.load(f)
    spec = PairSpec(**cfg["spec"])
    coeff = np.load(run / "coeff.npz")["coeff"]
    model = KernelModel(coeff, spec)

    rows, prows, items, pitems, packed = [], [], [], [], []
    for fid in cfg["split"]["test"]:
        view = load_flight_view(fid)
        pred, active, first = rollout_flight(model, view)
        r, it = metrics_rows(view, pred, active, first)
        pr, pit = pchip_rows(view)
        rows += r
        prows += pr
        items.append((view, it))
        pitems.append((view, pit))
        packed.append((view, pred, active, first))
        med = float(np.median([x["rmse"] for x in r])) if r else float("nan")
        print(f"flight {fid:3d} {view.condition} birds={len(r)} "
              f"rmse_med={med:.2f}", flush=True)

    hrows = horizon_rows(items, "kernel") + horizon_rows(pitems, "pchip")
    write_csv(run / "metrics_test.csv", rows)
    write_csv(run / "metrics_pchip.csv", prows)
    write_csv(run / "metrics_horizon.csv", hrows)
    np.savez_compressed(run / "pred_test.npz", **pack_flights(packed))

    print(f"\n{'method':6s} {'cond':4s} {'n':>4s} {'RMSE med':>9s} "
          f"{'MAE med':>8s} {'dir med':>8s}")
    for name, rr in (("kernel", rows), ("pchip", prows)):
        for cond in ("p", "c"):
            sub = [x for x in rr if x["condition"] == cond]
            if not sub:
                continue
            print(f"{name:6s} {cond:4s} {len(sub):4d} "
                  f"{np.median([x['rmse'] for x in sub]):9.2f} "
                  f"{np.median([x['mae'] for x in sub]):8.2f} "
                  f"{np.nanmedian([x['dir_deg'] for x in sub]):8.2f}")
    print(f"\nwrote {run}/metrics_test.csv, pred_test.npz", flush=True)


if __name__ == "__main__":
    main()
