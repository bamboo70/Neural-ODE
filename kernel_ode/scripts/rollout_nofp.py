"""fp 消融 rollout：关天敌项（use_falcon=False）整段 rollout + 指标 + 质心漂移对照。

stage2 ckpt，8 航班；轨迹另存 run/trajectories_nofp/（npz 格式与主轨迹一致，
可被 eval_traj.py 与画图脚本消费）；质心漂移对 run/trajectories（开天敌）
与 trajectories_nofp（关天敌）同口径计算。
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

from config import load_config  # noqa: E402
from data import load_flight  # noqa: E402
from model import FlockModel  # noqa: E402
from rollout import save_trajectories, val_rollout_rmse  # noqa: E402

FLIGHTS = [9, 11, 21, 22, 32, 38, 43, 46]


def centroid_rows(npz_dir):
    """全部航班：预测质心相对首帧位移（mask=observed&heading_ok&active&有限）。"""
    rows = []
    for p in sorted(Path(npz_dir).glob("flight_*.npz")):
        z = np.load(p)
        pred = np.asarray(z["pred_pos"], dtype=float)
        mask = (z["observed"] & z["heading_ok"] & z["active"]) \
            & np.isfinite(pred).all(-1)
        k0 = int(np.flatnonzero(mask.any(1))[0]) if mask.any(1).any() else None
        if k0 is None:
            continue
        c0 = pred[k0, mask[k0]].mean(0)
        drift = [float(np.linalg.norm(pred[k, mask[k]].mean(0) - c0))
                 if mask[k].any() else float("nan")
                 for k in range(k0, len(mask))]
        dr = [d for d in drift if np.isfinite(d)]
        rows.append({"dir": str(npz_dir), "flight": int(z["flight"]),
                     "cond": str(z["condition"]), "start_frame": k0,
                     "n_valid": len(dr),
                     "max_drift": float(max(dr)), "final_drift": float(dr[-1])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=SUB / "results" / "run_base")
    ap.add_argument("--ckpt", default="ckpt_stage2.pt")
    ap.add_argument("--flights", default=",".join(str(f) for f in FLIGHTS))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    flights = [int(x) for x in args.flights.split(",") if x.strip()]

    cfg = load_config(args.run / "config.json")
    model = FlockModel(cfg)
    ck = torch.load(args.run / args.ckpt, map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    device = torch.device(args.device)
    fds = [load_flight(f, cfg) for f in flights]

    outdir = args.run / "trajectories_nofp"
    save_trajectories(model, fds, outdir, device, use_falcon=False)
    print(f"trajectories_nofp written to {outdir}", flush=True)

    score, med = val_rollout_rmse(model, fds, device, use_falcon=False)
    print(f"val_rollout_rmse(no fp): {score:.4f} med={med}", flush=True)

    rows = centroid_rows(args.run / "trajectories") + centroid_rows(outdir)
    if not rows:
        raise SystemExit("no trajectory npz found")
    path = outdir / "centroid_drift.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"centroid {r}", flush=True)
    print("NOFP_DONE", flush=True)


if __name__ == "__main__":
    main()
