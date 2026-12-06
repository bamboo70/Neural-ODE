"""基线结果可视化：箱线图、典型轨迹。

用法：python benchmark/scripts/plot_results.py [--out benchmark/results]
输入：run_baselines.py 产出的 metrics_*.csv、pred_*.npz
输出：benchmark/results/figs/fig_rmse_by_method.*、fig_example_tracks.*
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))

from common.tracks import flight_ids, iter_tracks

MCOLOR = {"pchip": "#2b6cb0", "linear": "#d69e2e", "cv": "#38a169"}
MSTYLE = {"pchip": dict(ls="-", lw=1.8), "linear": dict(ls="--", lw=1.3),
          "cv": dict(ls=":", lw=1.5)}
COND = {"c": ("control", "#9aa5b1"), "p": ("predator", "#e8892b")}


def load_preds(out, method):
    npz = np.load(out / f"pred_{method}.npz")
    idx = {}
    for i, (f, p) in enumerate(zip(npz["flight"], npz["pigeon"])):
        lo, hi = npz["offset"][i], npz["offset"][i + 1]
        idx[(int(f), int(p))] = (npz["times"][lo:hi], npz["pred"][lo:hi], npz["anchor"][lo:hi])
    return idx


def fig_box(df, methods, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(methods))
    for k, cond in enumerate(["c", "p"]):
        label, color = COND[cond]
        data = [df[(df.method == m) & (df.condition == cond)].rmse.values for m in methods]
        bp = ax.boxplot(data, positions=x + (k - 0.5) * 0.34, widths=0.30,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.2),
                        whiskerprops=dict(color="0.4"), capprops=dict(color="0.4"))
        for b in bp["boxes"]:
            b.set_facecolor(color)
            b.set_alpha(0.55)
            b.set_edgecolor("0.35")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("holdout RMSE per track (m)")
    ax.set_title("Holdout RMSE per track (random 10% of valid frames)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend([Line2D([], [], color=COND[c][1], lw=8, alpha=0.55) for c in ("c", "p")],
              [COND[c][0] for c in ("c", "p")], frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / "figs" / f"fig_rmse_by_method.{ext}", dpi=150)
    plt.close(fig)


def pick_examples(min_valid=100, max_missing=0.35):
    picks = {c: {"max": None, "min": None} for c in ("c", "p")}
    for fid in flight_ids():
        for tr in iter_tracks(fid, min_valid=min_valid):
            mf = 1.0 - tr.valid.mean()
            if mf > max_missing:
                continue
            for key, better in (("max", lambda a, b: a > b), ("min", lambda a, b: a < b)):
                cur = picks[tr.condition][key]
                if cur is None or better(mf, cur[0]):
                    picks[tr.condition][key] = (mf, tr)
    return [picks["p"]["max"][1], picks["p"]["min"][1],
            picks["c"]["max"][1], picks["c"]["min"][1]]


def fig_examples(methods, pred_idx, out):
    tracks = [t for t in pick_examples() if t is not None]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
    for ax, tr in zip(axes.ravel(), tracks):
        obs = tr.valid & ~tr.holdout
        ax.plot(tr.x[obs], tr.y[obs], ".", color="0.45", ms=2.5, label="observed")
        ax.plot(tr.x[tr.holdout], tr.y[tr.holdout], "s", mfc="none", mec="black",
                ms=3.5, mew=0.7, label="holdout (true)")
        for m in reversed(methods):
            _, pred, _ = pred_idx[m][(tr.flight, tr.pigeon_id)]
            ax.plot(pred[:, 0], pred[:, 1], color=MCOLOR[m], alpha=0.9, label=m, **MSTYLE[m])
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.margins(0.03)
        name = COND[tr.condition][0]
        ax.set_title(f"flight {tr.flight} pigeon {tr.pigeon_id} ({name}), "
                     f"missing {100 * (1 - tr.valid.mean()):.0f}%", fontsize=9)
        ax.set_xlabel("x east (m)")
        ax.set_ylabel("y north (m)")
    leg = [Line2D([], [], marker=".", ls="", color="0.45", ms=5, label="observed"),
           Line2D([], [], marker="s", ls="", mfc="none", mec="black", ms=5, label="holdout (true)")]
    leg += [Line2D([], [], color=MCOLOR[m], label=m, **MSTYLE[m]) for m in methods]
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / "figs" / f"fig_example_tracks.{ext}", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SUB / "results")
    args = ap.parse_args()
    out = args.out
    (out / "figs").mkdir(parents=True, exist_ok=True)

    metrics = {}
    for p in sorted(out.glob("metrics_*.csv")):
        m = p.stem.split("_", 1)[1]
        metrics[m] = pd.read_csv(p)
    methods = [m for m in MCOLOR if m in metrics]
    if not methods:
        raise SystemExit(f"no metrics_*.csv under {out}")
    pred_idx = {m: load_preds(out, m) for m in methods}

    df = pd.concat(metrics.values(), ignore_index=True)
    fig_box(df, methods, out)
    fig_examples(methods, pred_idx, out)
    print("wrote", out / "figs")


if __name__ == "__main__":
    main()
