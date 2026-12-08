"""只读产物的可视化：轨迹、GIF、误差-时长、核曲线、交互快照。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection


def _load_pred(path):
    return np.load(path)


def _closest_falcon(z):
    best = (np.inf, None, None)
    for i in range(len(z["flight"])):
        if z["condition"][i] != "p":
            continue
        T, N = int(z["n_frames"][i]), int(z["n_birds"][i])
        fv = z["falcon_valid"][i, :T]
        if not fv.any():
            continue
        true = z["true"][i, :T, :N]
        fp = z["falcon_pos"][i, :T]
        d = np.hypot(true[..., 0] - fp[:, None, 0], true[..., 1] - fp[:, None, 1])
        d[~np.isfinite(d)] = np.inf
        k = int(np.argmin(np.where(fv[:, None], d, np.inf).min(axis=1)))
        md = float(np.nanmin(np.where(fv[:, None], d, np.nan)))
        if md < best[0]:
            best = (md, i, k)
    return best


def plot_trajectories(z, out, suffix=""):
    F = len(z["flight"])
    ncol = 2
    nrow = int(np.ceil(F / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 4.2 * nrow), squeeze=False)
    for i in range(F):
        ax = axes[i // ncol, i % ncol]
        T, N = int(z["n_frames"][i]), int(z["n_birds"][i])
        true = z["true"][i, :T, :N]
        pred = z["pred"][i, :T, :N]
        obs = z["observed"][i, :T, :N]
        for j in range(N):
            m = obs[:, j]
            ax.plot(true[m, 0], true[m, 1], color="0.75", lw=0.6, zorder=1)
            mm = np.isfinite(pred[:, j, 0])
            ax.plot(pred[mm, 0], pred[mm, 1], lw=1.0, zorder=2)
        if z["condition"][i] == "p":
            fv = z["falcon_valid"][i, :T]
            fp = z["falcon_pos"][i, :T]
            ax.plot(fp[fv, 0], fp[fv, 1], color="crimson", lw=1.3, ls="--",
                    label="falcon")
            ax.legend(loc="best", fontsize=7)
        ax.set_title(f"flight {int(z['flight'][i])} ({z['condition'][i]})")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(alpha=0.2)
    for k in range(F, nrow * ncol):
        axes[k // ncol, k % ncol].axis("off")
    fig.tight_layout()
    path = Path(out) / f"fig_trajectories{suffix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_error_horizon(out, suffix="", src=None):
    path = Path(src or out) / f"metrics_horizon{suffix}.csv"
    if not path.exists():
        return None
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for method, ls in (("kernel", "-"), ("pchip", "--")):
        for cond, color in (("p", "crimson"), ("c", "steelblue")):
            sub = [r for r in rows if r.get("method", "kernel") == method
                   and r["condition"] == cond]
            if not sub:
                continue
            h = np.array([float(r["horizon"]) for r in sub])
            y = np.array([float(r["rmse"]) for r in sub])
            ax.plot(h, y, marker="o", ls=ls, color=color,
                    label=f"{method} {cond}")
    ax.set_xlabel("prediction horizon (s)")
    ax.set_ylabel("RMSE (m)")
    ax.set_xscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = Path(out) / f"fig_error_horizon{suffix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_kernels(out, suffix="", src=None):
    path = Path(src or out) / f"kernel_curves{suffix}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    specs = [
        (z["d"], z["u"], z["f_par"][..., 0], "conspecific $f_\\parallel$", "d (m)"),
        (z["d"], z["u"], z["f_perp"][..., 1], "conspecific $f_\\perp$", "d (m)"),
        (z["d_falcon"], z["u_falcon"], z["f_falcon"][..., 0],
         "falcon $f'$ (outward)", "d' (m)"),
    ]
    for ax, (d, u, val, title, ylabel) in zip(axes, specs):
        im = ax.imshow(val, origin="lower", aspect="auto",
                       extent=[u.min(), u.max(), d.min(), d.max()])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("relative speed / U")
        ax.set_ylabel(ylabel)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="m/s²")
    fig.tight_layout()
    path = Path(out) / f"fig_kernels{suffix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_interactions(z, out, suffix=""):
    md, i, k = _closest_falcon(z)
    if i is None:
        return None
    T, N = int(z["n_frames"][i]), int(z["n_birds"][i])
    true = z["true"][i, :T, :N]
    fp = z["falcon_pos"][i, :T]
    frames = [max(0, k - 20), k, min(T - 1, k + 20)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, kk in zip(axes, frames):
        p = true[kk]
        keep = np.isfinite(p).all(-1)
        p = p[keep]
        segs, ws = [], []
        for a in range(len(p)):
            for b in range(a + 1, len(p)):
                d = np.linalg.norm(p[a] - p[b])
                if d < 4.0:
                    segs.append([p[a], p[b]])
                    ws.append(1.0 - d / 4.0)
        if segs:
            ax.add_collection(LineCollection(segs, colors="0.6",
                                             linewidths=np.array(ws) * 2.0))
        ax.scatter(p[:, 0], p[:, 1], s=18, color="steelblue", zorder=3)
        if z["falcon_valid"][i, kk]:
            ax.scatter(fp[kk, 0], fp[kk, 1], s=90, marker="*",
                       color="crimson", zorder=4)
            dmin = np.nanmin(np.hypot(p[:, 0] - fp[kk, 0], p[:, 1] - fp[kk, 1]))
            ax.set_title(f"t={z['times'][i, kk]:.1f}s  min d'={dmin:.1f}m", fontsize=9)
        else:
            ax.set_title(f"t={z['times'][i, kk]:.1f}s", fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
    fig.suptitle(f"flight {int(z['flight'][i])} interaction snapshots", fontsize=10)
    fig.tight_layout()
    path = Path(out) / f"fig_interactions{suffix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_close_gif(z, out, suffix="", max_frames=160):
    md, i, k = _closest_falcon(z)
    if i is None:
        return None
    T, N = int(z["n_frames"][i]), int(z["n_birds"][i])
    true = z["true"][i, :T, :N]
    pred = z["pred"][i, :T, :N]
    fp = z["falcon_pos"][i, :T]
    half = max_frames // 2
    k0, k1 = max(0, k - half), min(T, k + half)
    frames = list(range(k0, k1, 2))
    if not frames:
        return None
    allp = np.concatenate([true[k0:k1].reshape(-1, 2), pred[k0:k1].reshape(-1, 2)], 0)
    allp = allp[np.isfinite(allp).all(1)]
    x0, x1 = allp[:, 0].min() - 5, allp[:, 0].max() + 5
    y0, y1 = allp[:, 1].min() - 5, allp[:, 1].max() + 5
    fig, ax = plt.subplots(figsize=(6, 5))
    sc_t = ax.scatter([], [], s=26, color="steelblue", label="observed")
    sc_p = ax.scatter([], [], s=26, facecolors="none", edgecolors="darkorange",
                      label="predicted")
    sc_f = ax.scatter([], [], s=100, marker="*", color="crimson", label="falcon")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)

    def draw(kk):
        t = true[kk]
        p = pred[kk]
        mt = np.isfinite(t).all(-1)
        mp = np.isfinite(p).all(-1)
        sc_t.set_offsets(t[mt])
        sc_p.set_offsets(p[mp])
        if z["falcon_valid"][i, kk]:
            sc_f.set_offsets(fp[kk][None])
        else:
            sc_f.set_offsets(np.empty((0, 2)))
        ax.set_title(f"flight {int(z['flight'][i])}  t={z['times'][i, kk]:.1f}s")
        return sc_t, sc_p, sc_f

    ani = FuncAnimation(fig, draw, frames=frames, interval=120, blit=False)
    path = Path(out) / f"fig_close_approach{suffix}.gif"
    ani.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)
    return path


def plot_all(pred_path, out, suffix=""):
    z = _load_pred(pred_path)
    out = Path(out)
    src = Path(pred_path).parent
    out.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_trajectories(z, out, suffix),
        plot_error_horizon(out, suffix, src=src),
        plot_kernels(out, suffix, src=src),
        plot_interactions(z, out, suffix),
        plot_close_gif(z, out, suffix),
    ]
    return [p for p in paths if p is not None]
