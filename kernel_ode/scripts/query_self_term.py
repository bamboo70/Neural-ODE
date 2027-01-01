"""查询自项 α(s/U) 曲线（各阶段 ckpt）：存 CSV + PNG，打印摘要。

α 为 1 维 MLP（s/U -> 标量），沿 heading 的加速度 = α(s)·accel_scale。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import U, load_config  # noqa: E402
from model import FlockModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=SUB / "results" / "run_base")
    args = ap.parse_args()

    cfg = load_config(args.run / "config.json")
    scale = float(cfg.model.accel_scale)
    stages = [("0a", "ckpt_stage0a.pt"), ("0b", "ckpt_stage0b.pt"),
              ("1", "ckpt_stage1.pt"), ("2", "ckpt_stage2.pt")]
    s = torch.linspace(0.0, 60.0, 121)
    x = (s / U).unsqueeze(-1)
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, fname in stages:
        ck = torch.load(args.run / fname, map_location="cpu", weights_only=False)
        model = FlockModel(cfg)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        with torch.no_grad():
            a = (model.alpha(x) * scale).squeeze(-1).numpy()
        sigma = float(model.sigma())
        ax.plot(s.numpy(), a, label=f"{name} (sigma={sigma:.2f})")
        sgn = np.sign(a)
        cross = np.flatnonzero(sgn[1:] < sgn[:-1])
        s0 = float(s[cross[0]]) if len(cross) else float("nan")
        iu = int(np.argmin(np.abs(s.numpy() - U)))
        i2 = int(np.argmin(np.abs(s.numpy() - 2 * U)))
        rows.append({"stage": name, "sigma": sigma,
                     "alpha_0": float(a[0]), "alpha_U": float(a[iu]),
                     "alpha_2U": float(a[i2]), "alpha_3U": float(a[-1]),
                     "zero_cross_speed": s0,
                     "max_acc": float(a.max()), "min_acc": float(a.min())})
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvline(U, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("speed s (m/s)")
    ax.set_ylabel("along-heading accel (m/s^2)")
    ax.set_title("self-term alpha(s) by stage (dashed: U=19.7)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.run / "alpha_curve.png", dpi=150)
    plt.close(fig)
    with open(args.run / "alpha_curve.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r, flush=True)
    print("ALPHA_DONE", flush=True)


if __name__ == "__main__":
    main()
