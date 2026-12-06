"""整群重建动画：观测 vs 各数值基线的稠密重建。

用法：python benchmark/scripts/animate_flight.py [--flight 11] [--stride 2] [--fps 10]
输入：data/processed + benchmark/results/pred_<method>.npz
输出：benchmark/results/figs/anim_flight_XXX.gif / _poster.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))

from common.tracks import load_flight

MCOLOR = {"pchip": "#2b6cb0", "linear": "#d69e2e", "cv": "#38a169"}
RED = "#c53030"
TRAIL = 15


def load_pred(out, method, fid):
    npz = np.load(out / f"pred_{method}.npz")
    idx = {}
    for i, (f, p) in enumerate(zip(npz["flight"], npz["pigeon"])):
        if f != fid:
            continue
        lo, hi = npz["offset"][i], npz["offset"][i + 1]
        idx[int(p)] = npz["pred"][lo:hi]
    return idx


def trail(ax, xs, ys, lo, k, color, lw, alpha=0.6):
    segs = [[[xs[s], ys[s]], [xs[s + 1], ys[s + 1]]]
            for s in range(lo, k)
            if np.isfinite(xs[s]) and np.isfinite(xs[s + 1])]
    if not segs:
        return None
    return ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, alpha=alpha, zorder=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flight", type=int, default=11)
    ap.add_argument("--methods", nargs="*", default=["pchip", "linear", "cv"])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", type=Path, default=SUB / "results")
    args = ap.parse_args()

    fid = args.flight
    z = load_flight(fid)
    t = z["times"]
    X, Y, valid, filled = z["X"], z["Y"], z["valid"], z["filled"]
    FX, FY, fv = z["falcon_X"], z["falcon_Y"], z["falcon_valid"]
    cond = "control (no falcon)" if str(z["condition"]) == "c" else "predator"
    n = X.shape[1]
    preds = {m: load_pred(args.out, m, fid) for m in args.methods}

    xs = X[np.isfinite(X)]
    ys = Y[np.isfinite(Y)]
    pad = 0.06 * max(xs.max() - xs.min(), ys.max() - ys.min())
    xlim = (xs.min() - pad, xs.max() + pad)
    ylim = (ys.min() - pad, ys.max() + pad)

    def falcon_mark(ax, fx, fy):
        if not (np.isfinite(fx) and np.isfinite(fy)):
            return []
        if xlim[0] <= fx <= xlim[1] and ylim[0] <= fy <= ylim[1]:
            return ax.plot(fx, fy, "o", color=RED, ms=6, zorder=5)
        cx, cy = 0.5 * (xlim[0] + xlim[1]), 0.5 * (ylim[0] + ylim[1])
        dx, dy = fx - cx, fy - cy
        tx = (xlim[1] - cx) / dx if dx > 0 else (xlim[0] - cx) / dx if dx < 0 else np.inf
        ty = (ylim[1] - cy) / dy if dy > 0 else (ylim[0] - cy) / dy if dy < 0 else np.inf
        t = min(tx, ty)
        return ax.plot(cx + 0.96 * t * dx, cy + 0.96 * t * dy, "^", color=RED, ms=7, zorder=5)

    panels = ["obs"] + args.methods
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.8), sharex=True, sharey=True)
    for ax, p in zip(axes, panels):
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("x east (m)")
    axes[0].set_ylabel("y north (m)")
    axes[0].set_title("observations")

    fig.suptitle(f"flight {fid:03d} | {n} pigeons | {cond} | reconstruction", fontsize=11)
    handles = [Line2D([], [], color="0.45", marker=".", ls="", label="valid"),
               Line2D([], [], color="#e8892b", marker="o", ls="", mfc="none", label="filled"),
               Line2D([], [], color=RED, lw=2, label="falcon")]
    axes[0].legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
    for ax, m in zip(axes[1:], args.methods):
        ax.set_title(m, color=MCOLOR[m])
    txt = axes[0].text(0.03, 0.95, "", transform=axes[0].transAxes,
                       fontsize=9, family="monospace", va="top")

    pools = [[] for _ in panels]

    def draw(k):
        for pool in pools:
            for a in pool:
                a.remove()
            pool.clear()
        lo = max(0, k - TRAIL + 1)
        ok = valid[k]
        fl = filled[k]
        pools[0].extend(axes[0].plot(X[k, ok], Y[k, ok], ".", color="0.45", ms=5)[:])
        pools[0].extend(axes[0].plot(X[k, fl], Y[k, fl], "o", mfc="none", mec="#e8892b", ms=5)[:])
        for j in range(n):
            c = trail(axes[0], X[:, j], Y[:, j], lo, k, "0.65", 0.8)
            if c is not None:
                pools[0].append(c)
        pools[0].extend(falcon_mark(axes[0], FX[k], FY[k]) if fv[k] else [])

        for ax, m, pool in zip(axes[1:], args.methods, pools[1:]):
            for j in range(n):
                p = preds[m].get(int(z["pigeon_ids"][j]))
                if p is None:
                    continue
                c = trail(ax, p[:, 0], p[:, 1], lo, k, MCOLOR[m], 0.8)
                if c is not None:
                    pool.append(c)
                pool.extend(ax.plot(p[k, 0], p[k, 1], "o", mfc="none",
                                    mec=MCOLOR[m], ms=5, zorder=4)[:])
            if fv[k]:
                pool.extend(falcon_mark(ax, FX[k], FY[k]))

        miss = 100 * (~(valid[k] | filled[k])).mean()
        txt.set_text(f"t = {t[k]:5.1f} s\nmissing {miss:4.0f}%")

    frames = list(range(0, len(t), args.stride))
    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / args.fps, blit=False)
    outdir = args.out / "figs"
    outdir.mkdir(parents=True, exist_ok=True)
    gif = outdir / f"anim_flight_{fid:03d}.gif"
    anim.save(gif, writer=PillowWriter(fps=args.fps), dpi=90)
    draw(frames[int(len(frames) * 0.55)])
    fig.savefig(outdir / f"anim_flight_{fid:03d}_poster.png", dpi=120)
    plt.close(fig)
    print("wrote", gif)


if __name__ == "__main__":
    main()
