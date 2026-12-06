"""逐鸽 rollout 动画与末帧静态图（整群 + 焦点鸽 + 窗口积分 + 天敌）。

用法（项目根目录，单线程/限线程以控温）：
    python raw_ode/scripts/plot_rollout.py 11 21 43 46 --all-pigeons
    python raw_ode/scripts/plot_rollout.py 11 --pigeon 65
    python raw_ode/scripts/plot_rollout.py 11 --focal-window      # 4 s 窗口动画
    python raw_ode/scripts/plot_rollout.py 11 --to-end            # 焦点鸽积到末端
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torchdiffeq import odeint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "raw_ode" / "src"))
from common.flights import load_flight_view  # noqa: E402
from common.tracks import load_flight, load_track  # noqa: E402
from ode_model import (ODEFunc, BenchConfig, prepare_track, _to_tensors,  # noqa: E402
                       _WindowFunc)

FOCAL = {11: 65, 21: 65, 43: 28, 46: 24}
GREEN, ORANGE = "#2e8b57", "#e8892b"


def load_model(run, fid, pid):
    ck = torch.load(run / f"ckpt/width256/flight_{fid:03d}_pigeon_{pid}.pt",
                    map_location="cpu", weights_only=False)
    cfg = BenchConfig(**{k: v for k, v in ck["config"].items()
                         if k in BenchConfig.__dataclass_fields__})
    model = ODEFunc(ck["width"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg


def build_paths(run, fid, pid, horizon=None):
    z = load_flight(fid)
    j = int(np.flatnonzero(np.asarray(z["pigeon_ids"]) == pid)[0])
    tr = load_track(fid, j, z=z)
    v = load_flight_view(fid)
    model, cfg = load_model(run, fid, pid)
    d = prepare_track(tr, cfg)
    dts = _to_tensors(d, "cpu")

    obs_all = np.flatnonzero(v.observed[:, j])
    if horizon is None:
        starts = obs_all
    else:
        starts = [s for s in obs_all if s + horizon <= len(tr.t)]
    windows = {}
    for s in starts:
        tg = dts["t"][s:] - dts["t"][s] if horizon is None else dts["tau"]
        y0 = torch.stack([dts["pos"][s, 0], dts["pos"][s, 1], dts["t"][s]])
        with torch.no_grad():
            sol = odeint(_WindowFunc(model), y0, tg,
                         rtol=cfg.rtol, atol=cfg.atol)
        seg = sol[:, :2].numpy()
        windows[int(s)] = (seg[:, 0] * tr.scale + tr.cx,
                           seg[:, 1] * tr.scale + tr.cy)
    return v, j, tr, windows, cfg.window


def nan_break(x, y, m):
    """缺测帧填 NaN，让折线在空档处断开而不是首尾直连。"""
    return np.where(m, x, np.nan), np.where(m, y, np.nan)


def make_gif(run, fid, pid, step, fps, horizon, tag, outdir):
    v, j, tr, windows, wlen = build_paths(run, fid, pid, horizon)
    T = len(v.t)
    obs = v.observed
    fv = v.falcon_valid & np.isfinite(v.falcon_x) & np.isfinite(v.falcon_y)

    x0, x1 = np.percentile(v.x[obs], [2, 98])
    y0, y1 = np.percentile(v.y[obs], [2, 98])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * 1.1 + 10

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)")
    ax.set_ylabel("y north (m)")

    bird_lines = [ax.plot([], [], color="0.72", lw=0.45, alpha=0.65,
                          solid_capstyle="round", zorder=1)[0] for _ in range(v.n_birds)]
    focal_line, = ax.plot([], [], color="steelblue", lw=1.8,
                          solid_capstyle="round", zorder=2)
    falcon_line, = ax.plot([], [], color="crimson", lw=1.3, ls="--", zorder=1.8)
    win_lines = {}
    bird_dots = ax.scatter([], [], s=10, color="0.55", zorder=4)
    focal_dot = ax.scatter([], [], s=42, color="steelblue", zorder=5)
    falcon_dot = ax.scatter([], [], s=120, marker="*", color="crimson", zorder=6)

    handles = [Line2D([], [], color="0.72", lw=1.2, label="all pigeons"),
               Line2D([], [], color="steelblue", lw=1.8, label=f"pigeon {pid}"),
               Line2D([], [], color=GREEN, lw=1.4, label="trained-anchor window"),
               Line2D([], [], color=ORANGE, lw=1.4, label="holdout-anchor window")]
    if fv.any():
        handles.append(Line2D([], [], color="crimson", lw=1.4, ls="--", label="falcon"))
    ax.legend(handles=handles, loc="upper right", fontsize=7, frameon=False)

    def draw(i):
        for k in range(v.n_birds):
            m = obs[:i + 1, k]
            bird_lines[k].set_data(*nan_break(v.x[:i + 1, k], v.y[:i + 1, k], m))
        focal_line.set_data(*nan_break(v.x[:i + 1, j], v.y[:i + 1, j], obs[:i + 1, j]))
        if fv.any():
            falcon_line.set_data(*nan_break(v.falcon_x[:i + 1], v.falcon_y[:i + 1],
                                            fv[:i + 1]))
            falcon_dot.set_offsets([v.falcon_x[i], v.falcon_y[i]] if fv[i]
                                   else np.empty((0, 2)))
        cur = np.flatnonzero(obs[i])
        bird_dots.set_offsets(np.c_[v.x[i, cur], v.y[i, cur]])
        focal_dot.set_offsets([v.x[i, j], v.y[i, j]] if obs[i, j] else np.empty((0, 2)))

        for s, (wx, wy) in windows.items():
            if s > i:
                continue
            ln = win_lines.get(s)
            if ln is None:
                ho = bool(v.holdout[s, j])
                ln = ax.plot([], [], lw=0.9, alpha=0.55, solid_capstyle="round",
                             color=ORANGE if ho else GREEN,
                             zorder=3.0 if ho else 2.8)[0]
                win_lines[s] = ln
            k = i - s if horizon is None else min(i - s, wlen - 1)
            ln.set_data(wx[:k + 1], wy[:k + 1])
        ax.set_title(f"flight {fid} ({v.condition})  pigeon {pid}  t={v.t[i]:.1f} s",
                     fontsize=10)
        return []

    frames = list(range(0, T, step))
    ani = FuncAnimation(fig, draw, frames=frames, interval=int(1000 / fps), blit=False)
    if outdir is not None:
        path = outdir / f"pigeon_{pid}_rollout.gif"
        last = outdir / f"pigeon_{pid}_last_frame.png"
    else:
        stem = "gif" if tag == "win" else f"gif_{tag}"
        path = run / "gifs" / f"{stem}_flight_{fid:03d}.gif"
        last = run / "figs" / (f"fig_last_flight_{fid:03d}.png" if tag == "win"
                               else f"fig_{tag}_last_flight_{fid:03d}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    last.parent.mkdir(parents=True, exist_ok=True)
    ani.save(path, writer=PillowWriter(fps=fps))
    draw(T - 1)
    fig.savefig(last, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}  frames={len(frames)}  windows={len(windows)}", flush=True)
    print(f"saved {last}", flush=True)


def pigeon_ids(run, fid):
    return sorted(int(p.stem.rsplit("_pigeon_", 1)[1])
                  for p in (run / "ckpt/width256").glob(f"flight_{fid:03d}_pigeon_*.pt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flights", nargs="*", type=int)
    ap.add_argument("--run", default=str(BASE / "raw_ode/results/stage1_s6"))
    ap.add_argument("--pigeon", type=int)
    ap.add_argument("--all-pigeons", action="store_true")
    ap.add_argument("--focal-window", action="store_true", help="4 s 窗口动画（默认不跑）")
    ap.add_argument("--to-end", action="store_true", help="焦点鸽 anchor→末端")
    ap.add_argument("--pause", type=float, default=0.0, help="每只后暂停秒数（散热）")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--fps", type=int, default=8)
    a = ap.parse_args()

    run = Path(a.run)
    flights = a.flights or sorted(FOCAL)
    print(f"torch threads={torch.get_num_threads()}  run={run}", flush=True)

    if a.pigeon is not None:
        (fid,) = flights
        outdir = run / "rollout" / f"flight_{fid:03d}"
        outdir.mkdir(parents=True, exist_ok=True)
        make_gif(run, fid, a.pigeon, a.step, a.fps, None, "rollout", outdir)
        return

    for fid in flights:
        if a.all_pigeons:
            outdir = run / "rollout" / f"flight_{fid:03d}"
            outdir.mkdir(parents=True, exist_ok=True)
            for p in pigeon_ids(run, fid):
                if (outdir / f"pigeon_{p}_rollout.gif").exists() and \
                   (outdir / f"pigeon_{p}_last_frame.png").exists():
                    print(f"skip flight_{fid:03d} pigeon_{p} (exists)", flush=True)
                    continue
                make_gif(run, fid, p, a.step, a.fps, None, "rollout", outdir)
                if a.pause > 0:
                    time.sleep(a.pause)
        elif a.focal_window:
            make_gif(run, fid, FOCAL[fid], a.step, a.fps, 20, "win", None)
        elif a.to_end:
            make_gif(run, fid, FOCAL[fid], a.step, a.fps, None, "rollout", None)
        else:
            ap.error("请指定 --all-pigeons / --pigeon / --focal-window / --to-end")


if __name__ == "__main__":
    main()
