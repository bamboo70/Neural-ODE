"""离线轨迹指标：读 trajectories/*.npz，算逐飞 rollout 指标与 p/c 汇总。

口径（与 val_rollout_rmse 一致）：
  mask = observed & heading_ok & active & isfinite(pred_pos)；
  位置 RMSE/MAE 逐鸟 → 逐飞中位 → p/c 中位再平均；
  方向角 = ∠(pred_vel, true_vel)（|v|>0.5 的帧）逐鸟中位 → 同上；
  horizon = 起始帧 k 与 k+h 帧都进 mask 时 |pred_pos[k+h] − true_pos[k+h]| 的 RMSE。

用法（集群，项目根目录）：
  python kernel_ode/scripts/eval_traj.py --traj-dir kernel_ode/results/run_demo4/trajectories
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

HORIZONS = (0.5, 1.0, 2.0, 4.0, 10.0)


def _angle_deg(u, v):
    dot = (u * v).sum(-1)
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return np.degrees(np.arctan2(cross, dot))


def flight_metrics(npz_path):
    z = np.load(npz_path)
    pred = np.asarray(z["pred_pos"], dtype=float)
    true = np.asarray(z["true_pos"], dtype=float)
    pvel = np.asarray(z["pred_vel"], dtype=float)
    tvel = np.asarray(z["true_vel"], dtype=float)
    dt = float(z["dt"])
    mask = (z["observed"] & z["heading_ok"] & z["active"]
            & np.isfinite(pred).all(-1))
    T, N, _ = pred.shape

    rmses, maes, dirs = [], [], []
    for j in range(N):
        m = mask[:, j]
        if not m.any():
            continue
        e = np.linalg.norm(pred[:, j] - true[:, j], axis=-1)[m]
        rmses.append(float(np.sqrt(np.mean(e ** 2))))
        maes.append(float(np.mean(e)))
        vm = m & (np.linalg.norm(pvel[:, j], axis=-1) > 0.5) \
            & (np.linalg.norm(tvel[:, j], axis=-1) > 0.5)
        if vm.any():
            dirs.append(float(np.median(
                np.abs(_angle_deg(pvel[:, j][vm], tvel[:, j][vm])))))

    horizons = {}
    for h in HORIZONS:
        hk = int(round(h / dt))
        if hk >= T:
            horizons[h] = float("nan")
            continue
        errs = []
        for k in range(T - hk):
            m = mask[k] & mask[k + hk]
            if not m.any():
                continue
            errs.append(np.linalg.norm(pred[k + hk, m] - true[k + hk, m],
                                       axis=-1))
        horizons[h] = float(np.sqrt(np.mean(np.concatenate(errs) ** 2))) \
            if errs else float("nan")

    def med(x):
        return float(np.median(x)) if x else float("nan")

    return {
        "flight": int(z["flight"]),
        "condition": str(z["condition"]),
        "birds": int(np.sum([bool(mask[:, j].any()) for j in range(N)])),
        "rmse_med": med(rmses),
        "mae_med": med(maes),
        "dir_med": med(dirs),
        **{f"h{h:g}s": horizons[h] for h in HORIZONS},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    files = sorted(args.traj_dir.glob("flight_*.npz"))
    if not files:
        raise SystemExit(f"no trajectory npz under {args.traj_dir}")

    keys = ["flight", "condition", "birds", "rmse_med", "mae_med", "dir_med"] \
        + [f"h{h:g}s" for h in HORIZONS]
    rows = []
    for f in files:
        r = flight_metrics(f)
        rows.append(r)
        print(" | ".join(f"{k}={r[k]:.3f}" if isinstance(r[k], float)
                         else f"{k}={r[k]}" for k in keys[1:]),
              flush=True)

    out = args.out or args.traj_dir.parent / "metrics_traj.csv"
    with open(out, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
        for cond in ("p", "c"):
            sub = [r for r in rows if r["condition"] == cond]
            if not sub:
                continue
            agg = {k: float(np.nanmedian([r[k] for r in sub]))
                   for k in keys if k not in ("flight", "condition", "birds")}
            agg.update({"flight": "", "condition": f"{cond}_median",
                        "birds": sum(r["birds"] for r in sub)})
            fh.write(",".join(str(agg[k]) for k in keys) + "\n")
    print(f"written {out}", flush=True)


if __name__ == "__main__":
    main()
