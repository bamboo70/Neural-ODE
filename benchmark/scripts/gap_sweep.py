"""合成连续缺口压力测试：挖掉长度 L 的连续观测块，用剩余观测重建。

主协议（随机 10% 留出）几乎只有 1 帧缺口；本脚本在 valid 段内部挖掉
2–32 帧的连续块，专门考察各方法随缺口变长的退化速度。

用法：python benchmark/scripts/gap_sweep.py [--lengths 2 4 8 16 32] [--blocks 3]
输出：benchmark/results/gap_sweep.csv、figs/fig_gap_sweep.png|pdf
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from common.tracks import flight_ids, iter_tracks
from baselines import PREDICTORS

MCOLOR = {"pchip": "#2b6cb0", "linear": "#d69e2e", "cv": "#38a169"}


def runs_of(mask):
    """连续 True 段的 [start, end) 列表。"""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="*", default=[2, 4, 8, 16, 32])
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-valid", type=int, default=100)
    ap.add_argument("--methods", nargs="*", default=list(PREDICTORS))
    ap.add_argument("--out", type=Path, default=SUB / "results")
    args = ap.parse_args()

    recs = []  # (method, L, block_rmse)
    for fid in flight_ids():
        for tr in iter_tracks(fid, min_valid=args.min_valid,
                              holdout_frac=args.holdout_frac, seed=args.seed):
            runs = runs_of(tr.valid)
            for L in args.lengths:
                starts = [s for a, b in runs for s in range(a + 1, b - L + 1)]
                if not starts:
                    continue
                rng = np.random.default_rng([args.seed, tr.flight, tr.pigeon_id, L])
                picks = rng.choice(starts, size=min(args.blocks, len(starts)), replace=False)
                for s in picks:
                    block = np.zeros_like(tr.valid)
                    block[s:s + L] = True
                    anchor = tr.valid & ~tr.holdout & ~block
                    for m in args.methods:
                        xh, yh = PREDICTORS[m](tr.t, tr.x, tr.y, anchor, tr.t)
                        e = np.hypot(xh - tr.x, yh - tr.y)[block]
                        recs.append((m, L, float(np.sqrt(np.mean(e ** 2)))))
        print(f"flight {fid:3d} done, {len(recs)} blocks")

    rows = []
    for m in args.methods:
        for L in args.lengths:
            v = np.array([r[2] for r in recs if r[0] == m and r[1] == L])
            if not v.size:
                continue
            rows.append(dict(method=m, length_frames=L, seconds=0.2 * L, n_blocks=v.size,
                             med=float(np.median(v)),
                             q25=float(np.percentile(v, 25)),
                             q75=float(np.percentile(v, 75))))
    with open(args.out / "gap_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "length_frames", "seconds",
                                          "n_blocks", "med", "q25", "q75"])
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for m in args.methods:
        rs = [r for r in rows if r["method"] == m]
        xs = [r["length_frames"] for r in rs]
        med = [r["med"] for r in rs]
        lo = [r["q25"] for r in rs]
        hi = [r["q75"] for r in rs]
        ax.plot(xs, med, "o-", color=MCOLOR[m], label=m)
        ax.fill_between(xs, lo, hi, color=MCOLOR[m], alpha=0.15)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(args.lengths)
    ax.set_xticklabels([f"{L}\n({0.2 * L:.1f}s)" for L in args.lengths])
    ax.set_xlabel("contiguous gap length (frames / seconds)")
    ax.set_ylabel("block RMSE (m)")
    ax.set_title("Synthetic gap stress test (median, IQR over tracks)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    outdir = args.out / "figs"
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"fig_gap_sweep.{ext}", dpi=150)
    plt.close(fig)
    print("wrote", args.out / "gap_sweep.csv", "and figs/fig_gap_sweep.*")


if __name__ == "__main__":
    main()
