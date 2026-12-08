#!/usr/bin/env python
"""B 方案异质交互核（V0/V1/V2）的 F/R 型诊断 rollout 图。

F 型：每个锚点由真实状态初始化整群；焦点鸽此后自由积分，其余鸽逐帧注入
真实观测（缺失帧继续积分）。颜色：灰=全体真值，蓝=焦点真值，
绿=训练帧锚点路径，橙=holdout 帧锚点路径。

R 型：预处理群体质心（观测占比>=2/3、PCHIP<=5 帧、SG 速度）作为额外
虚拟鸽，参与其余鸽子的加速度；它在 RK4 各子步被钳制、自身加速度置零。
真鸽全部闭环（各自首个非 holdout 观测帧注入一次）。蓝=真实质心，
橙=预测鸽群质心（活跃真鸽均值），绿=逐鸽 rollout。

用法（项目根目录）：
    python hetero_kernel/scripts/plot_rollout.py \
      --run hetero_kernel/results/run_b_v0 --modes F R
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))

from common.flights import load_flight_view  # noqa: E402
from common.metrics import direction_error_deg, mae, rmse  # noqa: E402
from common.tracks import DEFAULT_DATA  # noqa: E402
from hetero_kernel.src.kernel import PairSpec  # noqa: E402
from hetero_kernel.src.model import (  # noqa: E402
    KernelModel, first_frames, hold_falcon, rk4_step, rollout_flight,
    velocity_at,
)

GREEN, ORANGE, BLUE, GRAY = "#2e8b57", "#e8892b", "steelblue", "0.72"
DEFAULT_PICKS = {
    11: [27, 37, 57, 65, 92, 94],
    21: [24, 46, 59, 65, 85, 98],
    43: [24, 28, 48, 61, 80, 91],
    46: [24, 43, 53, 64, 84, 98],
}


def read_picks(path, flights):
    """从 raw_ode 的 width256 指标表读每个 flight 的 6 只焦点鸽。"""
    if path is None or not Path(path).exists():
        print(f"raw metrics missing: {path}; using built-in list", flush=True)
        return {f: list(DEFAULT_PICKS[f]) for f in flights}
    by = {f: set() for f in flights}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            f = int(row["flight"])
            if f in by:
                by[f].add(int(row["pigeon"]))
    out = {f: sorted(by[f]) for f in flights}
    bad = {f: v for f, v in out.items() if len(v) != 6}
    if bad:
        raise SystemExit(f"expected 6 pigeons per flight in {path}: {bad}")
    return out


def _bird_slice(view, pid):
    j = np.flatnonzero(view.pigeon_ids == int(pid))
    if j.size != 1:
        raise KeyError(f"flight {view.flight}: pigeon {pid} not found")
    return int(j[0])


def _obs_xy(view, j):
    return view.observed[:, j] & np.isfinite(view.x[:, j]) \
        & np.isfinite(view.y[:, j])


def _obs_starts(view, j, stride):
    return np.flatnonzero(_obs_xy(view, j))[::max(1, int(stride))]


def _limits(view, extra=None):
    x = view.x[view.observed]
    y = view.y[view.observed]
    x0, x1 = np.percentile(x, [2, 98])
    y0, y1 = np.percentile(y, [2, 98])
    if extra is not None:
        m = np.isfinite(extra).all(-1)
        if m.any():
            x0 = min(x0, float(np.percentile(extra[m, 0], 2)))
            x1 = max(x1, float(np.percentile(extra[m, 0], 98)))
            y0 = min(y0, float(np.percentile(extra[m, 1], 2)))
            y1 = max(y1, float(np.percentile(extra[m, 1], 98)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * 1.08 + 10
    return (cx - half, cx + half), (cy - half, cy + half)


def _load_centroid(fid):
    base = Path(DEFAULT_DATA) / "centroid"
    hits = sorted(base.glob(f"flight_{int(fid):03d}_*.npz"))
    if not hits:
        raise FileNotFoundError(f"no centroid npz for flight {fid} under {base}")
    z = np.load(hits[0])
    return {k: np.asarray(z[k]) for k in
            ("times", "x", "y", "x_filled", "y_filled", "vx", "vy")}


def _fill_gaps(t, arr):
    ok = np.isfinite(arr).all(-1)
    if not ok.any():
        raise ValueError("centroid has no valid frame")
    out = arr.copy()
    for d in range(arr.shape[1]):
        out[:, d] = np.interp(t, t[ok], arr[ok, d])
    return out


# ---------------------------------------------------------------- F 型

def _anchor_batch_F(view, s):
    pos_obs = np.stack([view.x, view.y], -1)
    o = view.observed[s] & np.isfinite(pos_obs[s]).all(-1)
    pos = np.zeros((view.n_birds, 2))
    vel = np.zeros((view.n_birds, 2))
    active = o.copy()
    pos[o] = pos_obs[s, o]
    for j in np.flatnonzero(o):
        vel[j] = velocity_at(view, int(s), int(j))
    return pos, vel, active, pos_obs


def rollout_anchor_f(model, view, s, focal_j, fpos, fvel, fvalid,
                     max_frames=0):
    """从锚点 s 起积分；焦点鸽自由，其余鸽逐帧注入真实观测。"""
    T = view.n_frames if max_frames <= 0 else min(view.n_frames,
                                                  int(s) + int(max_frames))
    pos, vel, active, pos_obs = _anchor_batch_F(view, s)
    if not active[focal_j]:
        return None
    dt = float(view.dt)
    path = np.full((T - int(s), 2), np.nan)
    path[0] = pos[focal_j]
    for k in range(int(s) + 1, T):
        pos, vel = rk4_step(model, pos, vel, active, dt,
                            fpos[k - 1], fvel[k - 1], bool(fvalid[k - 1]))
        o = view.observed[k] & np.isfinite(pos_obs[k]).all(-1)
        o[focal_j] = False
        pos[o] = pos_obs[k, o]
        for j in np.flatnonzero(o):
            vel[j] = velocity_at(view, k, int(j))
        active[o] = True
        if active[focal_j]:
            path[k - int(s)] = pos[focal_j]
    return path


def collect_paths_f(view, j, anchors):
    paths = []
    for s, xy in anchors:
        if xy is None:
            continue
        paths.append((int(s), _nan_xy(xy), bool(view.holdout[s, j])))
    return paths


def _nan_xy(xy):
    ok = np.isfinite(xy).all(-1, keepdims=True)
    return np.where(ok, xy, np.nan)


def _anchor_metrics_f(view, j, paths):
    errs, dirs = [], []
    for s, xy, _ in paths:
        true = np.stack([view.x[s:s + len(xy), j],
                         view.y[s:s + len(xy), j]], -1)
        m = view.holdout[s:s + len(xy), j] & np.isfinite(true).all(-1) \
            & np.isfinite(xy).all(-1)
        if not m.any():
            continue
        d = xy[m] - true[m]
        errs.append(np.hypot(d[:, 0], d[:, 1]))
        dirs.append(direction_error_deg(xy, true, m))
    if not errs:
        return {"rmse": float("nan"), "mae": float("nan"),
                "dir_deg": float("nan"), "n_eval": 0}
    e = np.concatenate(errs)
    dirs = np.asarray([d for d in dirs if np.isfinite(d)], dtype=float)
    return {"rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(e)),
            "dir_deg": float(np.median(dirs)) if dirs.size else float("nan"),
            "n_eval": int(e.size)}


def _strict_metrics(view, pred, act):
    true = np.stack([view.x, view.y], -1)
    mask = view.eval_mask() & act & np.isfinite(pred).all(-1)
    out = {}
    for j, pid in enumerate(view.pigeon_ids):
        m = mask[:, j]
        if not m.any():
            continue
        out[int(pid)] = {
            "rmse": rmse(pred[:, j], true[:, j], m),
            "mae": mae(pred[:, j], true[:, j], m),
            "dir_deg": direction_error_deg(pred[:, j], true[:, j], m),
            "n_eval": int(m.sum()),
        }
    return out


def _legend_f(view):
    h = [Line2D([], [], color=GRAY, lw=1.2, label="all pigeons"),
         Line2D([], [], color=BLUE, lw=1.6, label="focal truth"),
         Line2D([], [], color=GREEN, lw=1.4, label="train-anchor rollout"),
         Line2D([], [], color=ORANGE, lw=1.4, label="holdout-anchor rollout")]
    if view.has_falcon:
        h.append(Line2D([], [], color="crimson", lw=1.2, ls="--",
                        label="falcon"))
    return h


def plot_last_f(view, tag, pid, j, paths, lims, metrics, out):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for k in range(view.n_birds):
        m = _obs_xy(view, k)
        ax.plot(np.where(m, view.x[:, k], np.nan),
                np.where(m, view.y[:, k], np.nan),
                color=GRAY, lw=0.45, alpha=0.65, zorder=1)
    m = _obs_xy(view, j)
    ax.plot(np.where(m, view.x[:, j], np.nan),
            np.where(m, view.y[:, j], np.nan),
            color=BLUE, lw=1.6, zorder=2)
    for _, xy, hold in paths:
        ax.plot(xy[:, 0], xy[:, 1],
                color=ORANGE if hold else GREEN,
                lw=0.75, alpha=0.38, zorder=2.8 if hold else 2.6)
    fv = view.falcon_valid & np.isfinite(view.falcon_x) \
        & np.isfinite(view.falcon_y)
    if fv.any():
        ax.plot(np.where(fv, view.falcon_x, np.nan),
                np.where(fv, view.falcon_y, np.nan),
                color="crimson", lw=1.2, ls="--", zorder=3.2)
    xlim, ylim = lims
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)", fontsize=8)
    ax.set_ylabel("y north (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    rec = metrics.get(pid, {})
    ax.set_title(f"{tag} | flight {view.flight} ({view.condition}) | "
                 f"pigeon {pid} | RMSE={rec.get('rmse', float('nan')):.1f} m",
                 fontsize=8)
    ax.legend(handles=_legend_f(view), loc="upper right", fontsize=7,
              frameon=False)
    fig.tight_layout()
    path = (out / "F" / f"flight_{view.flight:03d}"
            / f"pigeon_{pid}_last_frame.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}", flush=True)


def make_gif_f(view, tag, pid, j, paths, lims, out, step, fps):
    T = view.n_frames
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    xlim, ylim = lims
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)")
    ax.set_ylabel("y north (m)")

    bird_lines = [ax.plot([], [], color=GRAY, lw=0.45, alpha=0.65,
                          solid_capstyle="round", zorder=1)[0]
                  for _ in range(view.n_birds)]
    focal_line, = ax.plot([], [], color=BLUE, lw=1.8,
                          solid_capstyle="round", zorder=2)
    falcon_line, = ax.plot([], [], color="crimson", lw=1.3, ls="--",
                           zorder=1.8)
    win_lines = [ax.plot([], [], lw=0.75, alpha=0.38,
                         solid_capstyle="round",
                         color=ORANGE if hold else GREEN,
                         zorder=2.8 if hold else 2.6)[0]
                 for _, _, hold in paths]
    bird_dots = ax.scatter([], [], s=10, color="0.55", zorder=4)
    focal_dot = ax.scatter([], [], s=42, color=BLUE, zorder=5)
    falcon_dot = ax.scatter([], [], s=120, marker="*", color="crimson",
                            zorder=6)
    ax.legend(handles=_legend_f(view), loc="upper right", fontsize=7,
              frameon=False)
    fv = view.falcon_valid & np.isfinite(view.falcon_x) \
        & np.isfinite(view.falcon_y)

    def draw(i):
        for k in range(view.n_birds):
            m = _obs_xy(view, k)[:i + 1]
            bird_lines[k].set_data(
                np.where(m, view.x[:i + 1, k], np.nan),
                np.where(m, view.y[:i + 1, k], np.nan))
        m = _obs_xy(view, j)[:i + 1]
        focal_line.set_data(np.where(m, view.x[:i + 1, j], np.nan),
                            np.where(m, view.y[:i + 1, j], np.nan))
        if fv.any():
            falcon_line.set_data(
                np.where(fv[:i + 1], view.falcon_x[:i + 1], np.nan),
                np.where(fv[:i + 1], view.falcon_y[:i + 1], np.nan))
            falcon_dot.set_offsets([view.falcon_x[i], view.falcon_y[i]]
                                   if fv[i] else np.empty((0, 2)))
        cur = np.flatnonzero(view.observed[i])
        bird_dots.set_offsets(np.c_[view.x[i, cur], view.y[i, cur]])
        focal_dot.set_offsets([view.x[i, j], view.y[i, j]]
                              if view.observed[i, j] else np.empty((0, 2)))
        for ln, (s, xy, _) in zip(win_lines, paths):
            if s > i:
                ln.set_data([], [])
            else:
                k = min(i - s, len(xy) - 1)
                ln.set_data(xy[:k + 1, 0], xy[:k + 1, 1])
        ax.set_title(f"{tag} | flight {view.flight} | "
                     f"pigeon {pid} | t={view.t[i]:.1f} s", fontsize=9)
        return []

    ani = FuncAnimation(fig, draw, frames=list(range(0, T, max(1, int(step)))),
                        interval=int(1000 / max(1, int(fps))), blit=False)
    outdir = out / "F" / f"flight_{view.flight:03d}"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"pigeon_{pid}_rollout.gif"
    ani.save(path, writer=PillowWriter(fps=max(1, int(fps))))
    plt.close(fig)
    print(f"saved {path}", flush=True)


# ---------------------------------------------------------------- R 型

def _rk4_centroid(model, pos, vel, active, dt, c0, v0, c1, v1,
                  fp, fv, fvld, N):
    """一个 RK4 步；虚拟鸽在每个子步按真实质心插值钳制。"""
    def at(p, v, frac):
        p = p.copy()
        v = v.copy()
        p[N] = (1.0 - frac) * c0 + frac * c1
        v[N] = (1.0 - frac) * v0 + frac * v1
        return p, v

    def deriv(p, v):
        a = model.accel(p, v, active, fp, fv, fvld)
        a[N] = 0.0
        return v, a

    p0, vv0 = at(pos, vel, 0.0)
    k1v, k1a = deriv(p0, vv0)
    p2, vv2 = at(pos + 0.5 * dt * k1v, vel + 0.5 * dt * k1a, 0.5)
    k2v, k2a = deriv(p2, vv2)
    p3, vv3 = at(pos + 0.5 * dt * k2v, vel + 0.5 * dt * k2a, 0.5)
    k3v, k3a = deriv(p3, vv3)
    p4, vv4 = at(pos + dt * k3v, vel + dt * k3a, 1.0)
    k4v, k4a = deriv(p4, vv4)
    new_p = pos + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    new_v = vel + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
    new_p[N] = c1
    new_v[N] = v1
    return new_p, new_v


def rollout_centroid_r(model, view, cent, max_frames=0):
    T = view.n_frames if max_frames <= 0 else min(view.n_frames,
                                                  int(max_frames))
    N = view.n_birds
    first = first_frames(view, view.observed & ~view.holdout)
    usable = first >= 0
    if not usable.any():
        raise ValueError(f"flight {view.flight}: no init observations")
    start = int(first[usable].min())
    if start >= T:
        raise ValueError(f"flight {view.flight}: start {start} >= T {T}")

    if cent["times"].size != view.n_frames \
            or not np.allclose(cent["times"], view.t):
        raise ValueError(f"flight {view.flight}: centroid time axis mismatch")
    tt = view.t[:T]
    cpos_raw = np.stack([cent["x"][:T], cent["y"][:T]], -1).astype(float)
    cpos = _fill_gaps(tt, np.stack(
        [cent["x_filled"][:T], cent["y_filled"][:T]], -1).astype(float))
    cvel = _fill_gaps(tt, np.stack(
        [cent["vx"][:T], cent["vy"][:T]], -1).astype(float))

    fpos, fvel, fvalid = hold_falcon(view)
    dt = float(view.dt)
    pos_obs = np.stack([view.x, view.y], -1)
    pos = np.zeros((N + 1, 2))
    vel = np.zeros((N + 1, 2))
    active = np.zeros(N + 1, dtype=bool)
    for j in np.flatnonzero(first == start):
        pos[j] = pos_obs[start, j]
        vel[j] = velocity_at(view, start, int(j))
        active[j] = True
    pos[N] = cpos[start]
    vel[N] = cvel[start]
    active[N] = True

    pred = np.full((T, N, 2), np.nan)
    act = np.zeros((T, N), dtype=bool)
    pred[start] = pos[:N]
    act[start] = active[:N]
    for k in range(start + 1, T):
        pos, vel = _rk4_centroid(
            model, pos, vel, active, dt,
            cpos[k - 1], cvel[k - 1], cpos[k], cvel[k],
            fpos[k - 1], fvel[k - 1], bool(fvalid[k - 1]), N)
        for j in np.flatnonzero(first == k):
            pos[j] = pos_obs[k, j]
            vel[j] = velocity_at(view, k, int(j))
            active[j] = True
        pos[N] = cpos[k]
        vel[N] = cvel[k]
        active[N] = True
        pred[k] = pos[:N]
        act[k] = active[:N]
    return {"pred": pred, "active": act, "first": first, "start": start,
            "centroid": cpos_raw, "centroid_filled": cpos}


def _pred_centroid(pred, active):
    T = pred.shape[0]
    out = np.full((T, 2), np.nan)
    ok = active & np.isfinite(pred).all(-1)
    for k in range(T):
        if ok[k].any():
            out[k] = pred[k, ok[k]].mean(0)
    return out


def _metrics_r(view, pred, active, T):
    true = np.stack([view.x[:T], view.y[:T]], -1)
    mask = view.eval_mask()[:T] & active & np.isfinite(pred).all(-1)
    rows = []
    for j in range(view.n_birds):
        m = mask[:, j]
        if not m.any():
            continue
        rows.append({"rmse": rmse(pred[:, j], true[:, j], m),
                     "mae": mae(pred[:, j], true[:, j], m),
                     "dir_deg": direction_error_deg(pred[:, j], true[:, j], m),
                     "n_eval": int(m.sum())})
    return rows


def _summarize(rows):
    if not rows:
        return {"rmse_med": float("nan"), "mae_med": float("nan"),
                "dir_med": float("nan"), "n_birds": 0}
    return {"rmse_med": float(np.median([r["rmse"] for r in rows])),
            "mae_med": float(np.median([r["mae"] for r in rows])),
            "dir_med": float(np.nanmedian([r["dir_deg"] for r in rows])),
            "n_birds": len(rows)}


def _legend_r(view, T):
    h = [Line2D([], [], color=GRAY, lw=1.2, label="pigeons (truth)"),
         Line2D([], [], color=BLUE, lw=1.8, label="centroid (virtual pigeon)"),
         Line2D([], [], color=ORANGE, lw=1.6, label="predicted centroid"),
         Line2D([], [], color=GREEN, lw=1.2, label="kernel rollout")]
    fv = view.falcon_valid[:T] & np.isfinite(view.falcon_x[:T]) \
        & np.isfinite(view.falcon_y[:T])
    if fv.any():
        h.append(Line2D([], [], color="crimson", lw=1.2, ls="--",
                        label="falcon"))
    return h


def plot_last_r(view, tag, pred, cpos, cpred, lims, summary, out, T):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for j in range(view.n_birds):
        m = _obs_xy(view, j)[:T]
        ax.plot(np.where(m, view.x[:T, j], np.nan),
                np.where(m, view.y[:T, j], np.nan),
                color=GRAY, lw=0.45, alpha=0.65, zorder=1)
    m = np.isfinite(cpos).all(-1)
    ax.plot(np.where(m, cpos[:, 0], np.nan), np.where(m, cpos[:, 1], np.nan),
            color=BLUE, lw=1.8, zorder=3)
    m = np.isfinite(cpred).all(-1)
    ax.plot(np.where(m, cpred[:, 0], np.nan), np.where(m, cpred[:, 1], np.nan),
            color=ORANGE, lw=1.6, zorder=3.1)
    for j in range(view.n_birds):
        mm = np.isfinite(pred[:, j]).all(-1)
        ax.plot(pred[mm, j, 0], pred[mm, j, 1], color=GREEN, lw=0.7,
                alpha=0.45, zorder=2)
    fv = view.falcon_valid[:T] & np.isfinite(view.falcon_x[:T]) \
        & np.isfinite(view.falcon_y[:T])
    if fv.any():
        ax.plot(np.where(fv, view.falcon_x[:T], np.nan),
                np.where(fv, view.falcon_y[:T], np.nan),
                color="crimson", lw=1.2, ls="--", zorder=3.2)
    xlim, ylim = lims
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)", fontsize=8)
    ax.set_ylabel("y north (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(f"{tag} | flight {view.flight} ({view.condition}) | "
                 f"centroid virtual | RMSE med={summary['rmse_med']:.1f} m",
                 fontsize=8)
    ax.legend(handles=_legend_r(view, T), loc="upper right", fontsize=7,
              frameon=False)
    fig.tight_layout()
    path = (out / "R" / f"flight_{view.flight:03d}"
            / f"flight_{view.flight:03d}_last_frame.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}", flush=True)


def make_gif_r(view, tag, pred, cpos, cpred, lims, out, T, tail, step, fps):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    xlim, ylim = lims
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)")
    ax.set_ylabel("y north (m)")

    bird_lines = [ax.plot([], [], color=GRAY, lw=0.5, alpha=0.65,
                          solid_capstyle="round", zorder=1)[0]
                  for _ in range(view.n_birds)]
    pred_lines = [ax.plot([], [], color=GREEN, lw=0.7, alpha=0.55,
                          solid_capstyle="round", zorder=2)[0]
                  for _ in range(view.n_birds)]
    centroid_line, = ax.plot([], [], color=BLUE, lw=1.8,
                             solid_capstyle="round", zorder=3)
    predc_line, = ax.plot([], [], color=ORANGE, lw=1.6,
                          solid_capstyle="round", zorder=3.1)
    bird_dots = ax.scatter([], [], s=10, color="0.55", zorder=4)
    pred_dots = ax.scatter([], [], s=10, color=GREEN, alpha=0.6, zorder=4)
    centroid_dot = ax.scatter([], [], s=60, color=BLUE, zorder=5)
    predc_dot = ax.scatter([], [], s=48, color=ORANGE, zorder=5)
    falcon_line, = ax.plot([], [], color="crimson", lw=1.3, ls="--",
                           zorder=1.8)
    falcon_dot = ax.scatter([], [], s=120, marker="*", color="crimson",
                            zorder=6)
    ax.legend(handles=_legend_r(view, T), loc="upper right", fontsize=7,
              frameon=False)
    fv = view.falcon_valid[:T] & np.isfinite(view.falcon_x[:T]) \
        & np.isfinite(view.falcon_y[:T])

    def draw(i):
        lo = max(0, i - tail + 1)
        for j in range(view.n_birds):
            m = _obs_xy(view, j)[:T][lo:i + 1]
            bird_lines[j].set_data(
                np.where(m, view.x[lo:i + 1, j], np.nan),
                np.where(m, view.y[lo:i + 1, j], np.nan))
            mm = np.isfinite(pred[lo:i + 1, j]).all(-1)
            pred_lines[j].set_data(
                np.where(mm, pred[lo:i + 1, j, 0], np.nan),
                np.where(mm, pred[lo:i + 1, j, 1], np.nan))
        m = np.isfinite(cpos[:i + 1]).all(-1)
        centroid_line.set_data(np.where(m, cpos[:i + 1, 0], np.nan),
                               np.where(m, cpos[:i + 1, 1], np.nan))
        m = np.isfinite(cpred[:i + 1]).all(-1)
        predc_line.set_data(np.where(m, cpred[:i + 1, 0], np.nan),
                            np.where(m, cpred[:i + 1, 1], np.nan))
        cur = np.flatnonzero(view.observed[i])
        bird_dots.set_offsets(np.c_[view.x[i, cur], view.y[i, cur]])
        pcur = np.flatnonzero(np.isfinite(pred[i]).all(-1))
        pred_dots.set_offsets(np.c_[pred[i, pcur, 0], pred[i, pcur, 1]])
        centroid_dot.set_offsets([cpos[i]] if np.isfinite(cpos[i]).all()
                                 else np.empty((0, 2)))
        predc_dot.set_offsets([cpred[i]] if np.isfinite(cpred[i]).all()
                              else np.empty((0, 2)))
        if fv.any():
            lo_f = max(0, i - tail + 1)
            falcon_line.set_data(
                np.where(fv[lo_f:i + 1], view.falcon_x[lo_f:i + 1], np.nan),
                np.where(fv[lo_f:i + 1], view.falcon_y[lo_f:i + 1], np.nan))
            falcon_dot.set_offsets([view.falcon_x[i], view.falcon_y[i]]
                                   if fv[i] else np.empty((0, 2)))
        ax.set_title(f"{tag} | flight {view.flight} | "
                     f"centroid virtual | t={view.t[i]:.1f} s", fontsize=9)
        return []

    ani = FuncAnimation(fig, draw, frames=list(range(0, T, max(1, int(step)))),
                        interval=int(1000 / max(1, int(fps))), blit=False)
    outdir = out / "R" / f"flight_{view.flight:03d}"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"flight_{view.flight:03d}_rollout.gif"
    ani.save(path, writer=PillowWriter(fps=max(1, int(fps))))
    plt.close(fig)
    print(f"saved {path}", flush=True)


# ---------------------------------------------------------------- main

def run_f(model, view, picks, tag, args, out):
    fpos, fvel, fvalid = hold_falcon(view)
    pred0, act0, _ = rollout_flight(model, view)
    strict = _strict_metrics(view, pred0, act0)
    lims = _limits(view)
    rows = []
    for pid in picks:
        j = _bird_slice(view, pid)
        starts = _obs_starts(view, j, args.anchor_stride)
        anchors = []
        for s in starts:
            xy = rollout_anchor_f(model, view, int(s), j, fpos, fvel, fvalid,
                                  args.max_frames)
            anchors.append((int(s), xy))
        paths = collect_paths_f(view, j, anchors)
        anchor = _anchor_metrics_f(view, j, paths)
        rec = strict.get(pid, {})
        rows.append({
            "run": tag, "flight": view.flight, "pigeon": pid,
            "condition": view.condition,
            "rmse_strict": rec.get("rmse", float("nan")),
            "mae_strict": rec.get("mae", float("nan")),
            "dir_deg_strict": rec.get("dir_deg", float("nan")),
            "n_eval_strict": rec.get("n_eval", 0),
            "rmse_anchor": anchor["rmse"], "mae_anchor": anchor["mae"],
            "dir_deg_anchor": anchor["dir_deg"],
            "n_eval_anchor": anchor["n_eval"],
        })
        plot_last_f(view, tag, pid, j, paths, lims, strict, out)
        if not args.no_gif:
            make_gif_f(view, tag, pid, j, paths, lims, out,
                       args.frame_step, args.fps)
    return rows


def run_r(model, view, tag, args, out):
    cent = _load_centroid(view.flight)
    res = rollout_centroid_r(model, view, cent, args.max_frames)
    T = res["pred"].shape[0]
    cpred = _pred_centroid(res["pred"], res["active"])
    s = _summarize(_metrics_r(view, res["pred"], res["active"], T))
    rows = [{"run": tag, "flight": view.flight, "condition": view.condition,
             "mode": "centroid", **s}]
    line = (f"flight {view.flight} centroid: rmse_med={s['rmse_med']:.2f} "
            f"birds={s['n_birds']}")
    if not args.no_baseline:
        base = rollout_flight(model, view)
        sb = _summarize(_metrics_r(view, base[0][:T], base[1][:T], T))
        rows.append({"run": tag, "flight": view.flight,
                     "condition": view.condition, "mode": "closed", **sb})
        line += f" | closed: rmse_med={sb['rmse_med']:.2f}"
    print(line, flush=True)
    lims = _limits(view, cpred)
    plot_last_r(view, tag, res["pred"], res["centroid"], cpred, lims, s, out, T)
    if not args.no_gif:
        make_gif_r(view, tag, res["pred"], res["centroid"], cpred, lims, out,
                   T, args.tail, args.frame_step, args.fps)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["F", "R"],
                    choices=["F", "R"])
    ap.add_argument("--flights", nargs="+", type=int, default=[11, 21, 43, 46])
    ap.add_argument("--raw-metrics", type=Path,
                    default=REPO / "raw_ode/results/stage1_s6/metrics_width256.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--anchor-stride", type=int, default=1)
    ap.add_argument("--tail", type=int, default=5)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()

    run = args.run.resolve()
    out = (args.out or (run / "rollout")).resolve()
    cfg = json.loads((run / "config.json").read_text())
    spec = PairSpec(**cfg["spec"])
    coeff = np.load(run / "coeff.npz")["coeff"]
    model = KernelModel(coeff, spec)
    tag = f"B/{spec.variant}"
    picks = read_picks(args.raw_metrics, args.flights)
    print(f"run={run}\nout={out}\nmodel={tag} r_pp={spec.r_pp:.2f}", flush=True)

    views = {f: load_flight_view(f) for f in args.flights}
    rows_f, rows_r = [], []
    for fid in args.flights:
        view = views[fid]
        t0 = time.time()
        if "F" in args.modes:
            rows_f += run_f(model, view, picks[fid], tag, args, out)
        if "R" in args.modes:
            rows_r += run_r(model, view, tag, args, out)
        print(f"flight {fid}: {time.time() - t0:.1f}s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    if rows_f:
        path = out / "metrics_F.csv"
        fields = ["run", "flight", "pigeon", "condition",
                  "rmse_strict", "mae_strict", "dir_deg_strict",
                  "n_eval_strict", "rmse_anchor", "mae_anchor",
                  "dir_deg_anchor", "n_eval_anchor"]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_f)
        print(f"saved {path}", flush=True)
    if rows_r:
        path = out / "metrics_R.csv"
        fields = ["run", "flight", "condition", "mode", "rmse_med",
                  "mae_med", "dir_med", "n_birds"]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_r)
        print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
