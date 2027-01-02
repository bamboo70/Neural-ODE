"""F 型 rollout 图（新 kernel_ode demo4）：焦点鸽自由积分、邻居 teacher forcing。

口径：每个锚点（焦点鸽的每个观测帧，stride 1）注入焦点鸽真实状态一次，
之后不再重置；邻居一律取真值（tf 模式），非焦点鸽天然保持真实。
新流水线无 holdout，故没有橙色锚点线，全部锚点 rollout 绿色。

图例：灰线=全群真值（缺测断线）、steelblue=焦点鸽真值、绿线=各锚点 rollout、
crimson 虚线=天敌。每 (stage, flight, 6 只焦点鸽) 一张末帧静图 + 一个 GIF。
标题 RMSE 与 CSV 指标口径 = 观测帧（整段 rollout，无 holdout）。
画框 limits = 真值 2/98 百分位 ∪ 各锚点 rollout 坐标（MAD 剔除爆炸轨迹点）。
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from common.metrics import direction_error_deg, mae, rmse  # noqa: E402
from config import load_config  # noqa: E402
from data import load_flight, velocity_at  # noqa: E402
from model import FlockModel  # noqa: E402
from rollout import (FALCON_KEYS, FlockState, rk4_step,  # noqa: E402
                     rollout_full_tf, to_device)

GREEN = "#2e8b57"
STAGE_NAMES = {"0": "stage0 (0b)", "0a": "stage0a", "0b": "stage0b",
               "1": "stage1", "2": "stage2"}
STAGE_CKPTS = {"0": "ckpt_stage0b.pt", "0a": "ckpt_stage0a.pt",
               "0b": "ckpt_stage0b.pt", "1": "ckpt_stage1.pt",
               "2": "ckpt_stage2.pt"}
# raw_ode/results/stage1_s6/metrics_width256.csv 的 4x6 名单
DEFAULT_PICKS = {
    11: [27, 37, 57, 65, 92, 94],
    21: [24, 46, 59, 65, 85, 98],
    43: [24, 28, 48, 61, 80, 91],
    46: [24, 43, 53, 64, 84, 98],
}


def _nan0(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64),
                         nan=0.0).astype(np.float32)


def _load_model(ckpt_path, cfg, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FlockModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def _bird_slice(fd, pid):
    j = np.flatnonzero(fd.pigeon_ids == int(pid))
    if j.size != 1:
        raise KeyError(f"flight {fd.flight}: pigeon {pid} not found")
    return int(j[0])


def _obs_xy(fd, j):
    return fd.observed[:, j] & np.isfinite(fd.pos[:, j]).all(-1)


def _obs_starts(fd, j, stride):
    idx = np.flatnonzero(_obs_xy(fd, j))
    return idx[::max(1, int(stride))]


def _nan_xy(xy):
    ok = np.isfinite(xy).all(axis=1, keepdims=True)
    return np.where(ok, xy, np.nan)


def _anchor_batch(fd, starts, focal_j):
    """共享时间轴的多锚点 batch：焦点鸽仅在其锚点帧注入一次。"""
    starts = np.asarray(sorted(int(s) for s in starts), dtype=np.int64)
    T, N = fd.n_frames, fd.n_birds
    B = len(starts)
    min_start = int(starts.min())
    L = T - min_start
    frames = np.arange(min_start, T)

    pos_t = _nan0(fd.pos[frames, :N])
    vel_t = _nan0(fd.vel[frames, :N])
    heading = _nan0(fd.heading[frames, :N])
    heading_ok = np.isfinite(fd.heading[frames, :N])
    observed = fd.observed[frames, :N].copy()
    vel_ok = observed & np.isfinite(fd.vel[frames, :N]).all(-1)

    inj = np.zeros((B, L, N), dtype=bool)
    inj_pos = np.zeros((B, L, N, 2), dtype=np.float32)
    inj_vel = np.zeros_like(inj_pos)
    for b, s in enumerate(starts):
        off = int(s - min_start)
        if observed[off, focal_j]:
            inj[b, off, focal_j] = True
            inj_pos[b, off, focal_j] = pos_t[off, focal_j]
            inj_vel[b, off, focal_j] = velocity_at(fd, int(s), focal_j)

    fok = fd.falcon_ok[frames].copy()
    falcon = dict(
        ok=fok,
        x=_nan0(fd.falcon_x[frames]), y=_nan0(fd.falcon_y[frames]),
        h=_nan0(fd.falcon_h[frames]),
        vx=_nan0(fd.falcon_vx[frames]), vy=_nan0(fd.falcon_vy[frames]),
        vh=_nan0(fd.falcon_vh[frames]),
    )
    return {"pos_t": pos_t, "vel_t": vel_t, "heading": heading,
            "heading_ok": heading_ok, "observed": observed, "vel_ok": vel_ok,
            "inj": inj, "inj_pos": inj_pos, "inj_vel": inj_vel,
            "falcon": falcon, "dt": float(fd.dt), "start": min_start,
            "length": L}


def _frame(win, k):
    return {"pos_t": win["pos_t"][k], "vel_t": win["vel_t"][k],
            "heading": win["heading"][k], "heading_ok": win["heading_ok"][k],
            "nbr": win["vel_ok"][k],
            "falcon": {key: win["falcon"][key][k:k + 1] for key in FALCON_KEYS}}


@torch.no_grad()
def _rollout_batch(model, win, use_falcon):
    """批量积分 B 个锚点（tf 模式），返回 (B, L, N, 2) 位置。"""
    L = win["pos_t"].shape[0]
    N = win["pos_t"].shape[1]
    B = win["inj"].shape[0]
    dev = win["pos_t"].device
    dt = win["dt"]
    state = FlockState(
        torch.zeros(B, N, 2, device=dev, dtype=win["pos_t"].dtype),
        torch.zeros(B, N, 2, device=dev, dtype=win["pos_t"].dtype),
        torch.zeros(B, N, dtype=torch.bool, device=dev),
    )
    pos_seq, vel_seq = [], []
    for k in range(L):
        if k > 0:
            state = rk4_step(model, state, _frame(win, k - 1), dt,
                             use_falcon, "tf")
        m = win["inj"][:, k]
        if bool(m.any()):
            state.pos = torch.where(m.unsqueeze(-1), win["inj_pos"][:, k],
                                    state.pos)
            state.vel = torch.where(m.unsqueeze(-1), win["inj_vel"][:, k],
                                    state.vel)
            state.active = state.active | m
        pos_seq.append(state.pos)
        vel_seq.append(state.vel)
    return (torch.stack(pos_seq, 0).permute(1, 0, 2, 3).cpu().numpy(),
            torch.stack(vel_seq, 0).permute(1, 0, 2, 3).cpu().numpy())


@torch.no_grad()
def anchor_rollout_data(model, fd, starts, focal_j, device, use_falcon):
    win = to_device(_anchor_batch(fd, starts, focal_j), device)
    pred, _ = _rollout_batch(model, win, use_falcon)
    return pred, np.asarray(sorted(int(s) for s in starts)), \
        int(min(starts))


def collect_paths(fd, j, pred, starts, min_start):
    paths = []
    for b, s in enumerate(starts):
        if not fd.observed[s, j]:
            continue
        off = int(s - min_start)
        paths.append((int(s), _nan_xy(pred[b, off:, j])))
    return paths


def _strict_metrics(fd, res):
    """整段 rollout 逐鸟观测帧指标（无 holdout）。"""
    pred, _, active, _, start = res
    true = _nan0(fd.pos[start:])
    mask = (fd.observed[start:] & np.isfinite(fd.heading[start:])
            & active & np.isfinite(pred).all(-1))
    out = {}
    for j, pid in enumerate(fd.pigeon_ids):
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


def _robust_1d(v):
    """MAD 稳健剔除：爆炸轨迹（|x|~1e10）落在 50×MAD 之外被剔除，
    正常 rollout 漂移点全部保留，避免爆炸鸟把画框撑爆、压扁正常群。"""
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return v
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    thr = 50.0 * max(float(mad), 1e-6)
    return v[np.abs(v - med) <= thr]


def _limits(fd, extra=None):
    """画框 = 真值 2/98 百分位 ∪ extra（锚点 rollout 坐标，MAD 剔除爆炸点）。"""
    x = fd.pos[:, :, 0][fd.observed]
    y = fd.pos[:, :, 1][fd.observed]
    x0, x1 = np.percentile(x, [2, 98])
    y0, y1 = np.percentile(y, [2, 98])
    if extra is not None and extra.size:
        ex = _robust_1d(extra[:, 0])
        ey = _robust_1d(extra[:, 1])
        if ex.size:
            x0 = min(x0, float(ex.min()))
            x1 = max(x1, float(ex.max()))
        if ey.size:
            y0 = min(y0, float(ey.min()))
            y1 = max(y1, float(ey.max()))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * 1.08 + 10
    return (cx - half, cx + half), (cy - half, cy + half)


def _draw_base(ax, fd, j, paths, lims, title):
    xlim, ylim = lims
    for k in range(fd.n_birds):
        m = _obs_xy(fd, k)
        ax.plot(np.where(m, fd.pos[:, k, 0], np.nan),
                np.where(m, fd.pos[:, k, 1], np.nan),
                color="0.75", lw=0.45, alpha=0.65, zorder=1)
    m = _obs_xy(fd, j)
    ax.plot(np.where(m, fd.pos[:, j, 0], np.nan),
            np.where(m, fd.pos[:, j, 1], np.nan),
            color="steelblue", lw=1.6, zorder=2)
    for s, xy in paths:
        ax.plot(xy[:, 0], xy[:, 1], color=GREEN, lw=0.75, alpha=0.38,
                zorder=2.6)
    fv = fd.falcon_ok & np.isfinite(fd.falcon_x) & np.isfinite(fd.falcon_y)
    if fv.any():
        ax.plot(np.where(fv, fd.falcon_x, np.nan),
                np.where(fv, fd.falcon_y, np.nan),
                color="crimson", lw=1.2, ls="--", zorder=3.2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)", fontsize=8)
    ax.set_ylabel("y north (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=8)


def _legend_handles(fd):
    h = [Line2D([], [], color="0.72", lw=1.2, label="all pigeons"),
         Line2D([], [], color="steelblue", lw=1.6, label="focal truth"),
         Line2D([], [], color=GREEN, lw=1.4, label="anchor rollout")]
    if fd.falcon_ok.any():
        h.append(Line2D([], [], color="crimson", lw=1.2, ls="--",
                        label="falcon"))
    return h


def plot_last(fd, stage, pid, j, paths, lims, rec, out):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    title = (f"{STAGE_NAMES[stage]} | flight {fd.flight} ({fd.condition}) | "
             f"pigeon {pid} | RMSE={rec.get('rmse', float('nan')):.1f} m")
    _draw_base(ax, fd, j, paths, lims, title)
    ax.legend(handles=_legend_handles(fd), loc="upper right", fontsize=7,
              frameon=False)
    fig.tight_layout()
    path = (out / f"stage{stage}" / f"flight_{fd.flight:03d}"
            / f"pigeon_{pid}_last_frame.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}", flush=True)


def make_gif(fd, stage, pid, j, paths, lims, out, step, fps):
    T = fd.n_frames
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    xlim, ylim = lims
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)")
    ax.set_ylabel("y north (m)")

    bird_lines = [ax.plot([], [], color="0.72", lw=0.45, alpha=0.65,
                          solid_capstyle="round", zorder=1)[0]
                  for _ in range(fd.n_birds)]
    focal_line, = ax.plot([], [], color="steelblue", lw=1.8,
                          solid_capstyle="round", zorder=2)
    falcon_line, = ax.plot([], [], color="crimson", lw=1.3, ls="--", zorder=1.8)
    win_lines = [ax.plot([], [], lw=0.75, alpha=0.38, solid_capstyle="round",
                         color=GREEN, zorder=2.6)[0]
                 for _ in paths]
    bird_dots = ax.scatter([], [], s=10, color="0.55", zorder=4)
    focal_dot = ax.scatter([], [], s=42, color="steelblue", zorder=5)
    falcon_dot = ax.scatter([], [], s=120, marker="*", color="crimson", zorder=6)
    ax.legend(handles=_legend_handles(fd), loc="upper right", fontsize=7,
              frameon=False)
    fv = fd.falcon_ok & np.isfinite(fd.falcon_x) & np.isfinite(fd.falcon_y)

    def draw(i):
        for k in range(fd.n_birds):
            m = _obs_xy(fd, k)[:i + 1]
            bird_lines[k].set_data(
                np.where(m, fd.pos[:i + 1, k, 0], np.nan),
                np.where(m, fd.pos[:i + 1, k, 1], np.nan))
        m = _obs_xy(fd, j)[:i + 1]
        focal_line.set_data(np.where(m, fd.pos[:i + 1, j, 0], np.nan),
                            np.where(m, fd.pos[:i + 1, j, 1], np.nan))
        if fv.any():
            falcon_line.set_data(
                np.where(fv[:i + 1], fd.falcon_x[:i + 1], np.nan),
                np.where(fv[:i + 1], fd.falcon_y[:i + 1], np.nan))
            falcon_dot.set_offsets([fd.falcon_x[i], fd.falcon_y[i]]
                                   if fv[i] else np.empty((0, 2)))
        cur = np.flatnonzero(fd.observed[i])
        bird_dots.set_offsets(np.c_[fd.pos[i, cur, 0], fd.pos[i, cur, 1]])
        focal_dot.set_offsets([fd.pos[i, j, 0], fd.pos[i, j, 1]]
                              if fd.observed[i, j] else np.empty((0, 2)))
        for ln, (s, xy) in zip(win_lines, paths):
            if s > i:
                ln.set_data([], [])
            else:
                k = min(i - s, len(xy) - 1)
                ln.set_data(xy[:k + 1, 0], xy[:k + 1, 1])
        ax.set_title(f"{STAGE_NAMES[stage]} | flight {fd.flight} | "
                     f"pigeon {pid} | t={fd.t[i]:.1f} s", fontsize=9)
        return []

    ani = FuncAnimation(fig, draw, frames=list(range(0, T, max(1, int(step)))),
                        interval=int(1000 / max(1, int(fps))), blit=False)
    outdir = out / f"stage{stage}" / f"flight_{fd.flight:03d}"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"pigeon_{pid}_rollout.gif"
    ani.save(path, writer=PillowWriter(fps=max(1, int(fps))))
    plt.close(fig)
    print(f"saved {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_demo4")
    ap.add_argument("--stages", nargs="+", default=["0a", "0b", "1", "2"],
                    choices=sorted(STAGE_CKPTS))
    ap.add_argument("--flights", nargs="+", type=int, default=[11, 21, 43, 46])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="auto",
                    help="auto=cuda if available else cpu；坏卡时先 print 再求值，可显式 cpu 兜底")
    ap.add_argument("--anchor-stride", type=int, default=1)
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--no-falcon", action="store_true",
                    help="rollout without falcon term (fp ablation)")
    args = ap.parse_args()

    run = args.run.resolve()
    out = (args.out or (run / "rollout_stages_data")).resolve()
    cfg = load_config(run / "config.json")
    picks = {f: list(DEFAULT_PICKS[f]) for f in args.flights}
    use_falcon = not args.no_falcon
    print(f"run={run}\nout={out}\nneighbors=data\n"
          f"use_falcon={use_falcon}", flush=True)
    device = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)
    print(f"device={device}", flush=True)

    cache = {f: load_flight(f, cfg) for f in args.flights}
    rows = []
    for stage in args.stages:
        ckpt = run / STAGE_CKPTS[stage]
        if not ckpt.exists():
            raise SystemExit(f"missing checkpoint: {ckpt}")
        model = _load_model(ckpt, cfg, device)
        for fid in args.flights:
            fd = cache[fid]
            t0 = time.time()
            strict = _strict_metrics(
                fd, rollout_full_tf(model, fd, device, use_falcon=use_falcon))
            for pid in picks[fid]:
                j = _bird_slice(fd, pid)
                starts = _obs_starts(fd, j, args.anchor_stride)
                pred, st, min_start = anchor_rollout_data(
                    model, fd, starts, j, device, use_falcon)
                paths = collect_paths(fd, j, pred, st, min_start)
                lims = _limits(fd, np.concatenate([xy for _, xy in paths],
                                                  axis=0))
                rec = strict.get(pid, {})
                rows.append({
                    "stage": stage, "flight": fid, "pigeon": pid,
                    "condition": fd.condition, "neighbors": "data",
                    "rmse_obs": rec.get("rmse", float("nan")),
                    "mae_obs": rec.get("mae", float("nan")),
                    "dir_deg_obs": rec.get("dir_deg", float("nan")),
                    "n_eval_obs": rec.get("n_eval", 0),
                })
                plot_last(fd, stage, pid, j, paths, lims, rec, out)
                make_gif(fd, stage, pid, j, paths, lims, out,
                         args.frame_step, args.fps)
                del pred
            print(f"{STAGE_NAMES[stage]} flight {fid}: "
                  f"{len(picks[fid])} focal pigeons, "
                  f"{time.time() - t0:.1f}s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics_rollout_by_stage.csv"
    fields = ["stage", "flight", "pigeon", "condition", "neighbors",
              "rmse_obs", "mae_obs", "dir_deg_obs", "n_eval_obs"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
