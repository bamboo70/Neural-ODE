"""四个阶段模型在 raw_ode 同款 24 只鸽子上的 rollout 图。

每个 stage / flight 目录下输出 6 张末帧静态图 + 6 个逐鸽 GIF：
    rollout_stages/stage0a/flight_011/pigeon_027_last_frame.png
    rollout_stages/stage0a/flight_011/pigeon_027_rollout.gif
    ...
    rollout_stages/stage0b/...
    rollout_stages/stage1/...
    rollout_stages/stage2/...

用法（项目根目录）：
    python kernel_ode/scripts/plot_rollout_stages.py \
      --run kernel_ode/results/run_demo4 --stages 0a 0b 1 2 --device cuda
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
from data import load_flight_data, velocity_at  # noqa: E402
from engine import load_ckpt  # noqa: E402
from evaluate import rollout_flight  # noqa: E402
from objectives import WINDOW_KEYS, to_tensors  # noqa: E402
from rollout import rollout_window  # noqa: E402

GREEN, ORANGE = "#2e8b57", "#e8892b"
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


def read_picks(path, flights):
    """从 raw_ode 的 width256 指标表读每个 flight 的 6 只鸽子。"""
    if path is None or not Path(path).exists():
        print(f"raw metrics missing: {path}; using built-in raw_ode 24 list",
              flush=True)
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


def _bird_slice(fd, pid):
    j = np.flatnonzero(fd.view.pigeon_ids == int(pid))
    if j.size != 1:
        raise KeyError(f"flight {fd.flight}: pigeon {pid} not found")
    return int(j[0])


def _obs_xy(fd, j):
    return fd.observed[:, j] & np.isfinite(fd.pos[:, j]).all(-1)


def _obs_starts(fd, j, stride):
    idx = np.flatnonzero(_obs_xy(fd, j))
    return idx[::max(1, int(stride))]


def _nan_xy(xy):
    """非有限帧置 NaN，画线时自动断开。"""
    ok = np.isfinite(xy).all(axis=1, keepdims=True)
    return np.where(ok, xy, np.nan)


def _anchor_batch(fd, starts):
    """从多个锚点同时起步的整群初值 batch。

    每个锚点 s 用该帧所有有观测个体作初值；未观测个体保持 inactive。
    与 raw_ode 一样，从锚点之后不再注入任何位置。
    """
    starts = np.asarray(sorted(int(s) for s in starts), dtype=np.int64)
    T, N = fd.n_frames, fd.n_birds
    B = len(starts)
    L = T - int(starts.min())
    init_pos = np.zeros((B, N, 2), dtype=np.float32)
    init_vel = np.zeros_like(init_pos)
    init_active = np.zeros((B, N), dtype=bool)
    fpos = np.zeros((B, L, 2), dtype=np.float32)
    fvel = np.zeros_like(fpos)
    fvalid = np.zeros((B, L), dtype=bool)

    for b, s in enumerate(starts):
        obs = fd.observed[s] & np.isfinite(fd.pos[s]).all(-1)
        init_active[b] = obs
        init_pos[b, obs] = fd.pos[s, obs]
        for j in np.flatnonzero(obs):
            init_vel[b, j] = velocity_at(fd, int(s), int(j))
        rem = T - int(s)
        fpos[b, :rem] = fd.falcon_pos[int(s):]
        fvel[b, :rem] = fd.falcon_vel[int(s):]
        fvalid[b, :rem] = fd.falcon_valid[int(s):]

    zeros_pos = np.zeros((B, L, N, 2), dtype=np.float32)
    return {
        "pos": zeros_pos,
        "vel": np.zeros_like(zeros_pos),
        "mask": np.zeros((B, L, N), dtype=bool),
        "vel_mask": np.zeros((B, L, N), dtype=bool),
        "init_pos": init_pos,
        "init_vel": init_vel,
        "init_active": init_active,
        "inj_mask": np.zeros((B, L, N), dtype=bool),
        "inj_pos": np.zeros_like(zeros_pos),
        "inj_vel": np.zeros_like(zeros_pos),
        "falcon_pos": fpos,
        "falcon_vel": fvel,
        "falcon_valid": fvalid,
        "dt": np.full(B, fd.dt, dtype=np.float32),
    }


@torch.no_grad()
def anchor_rollout(model, fd, starts, cfg, device, use_falcon):
    """一次批量积分所有锚点，返回 (pred, starts, start0)。"""
    batch = _anchor_batch(fd, starts)
    t = to_tensors(batch, device, WINDOW_KEYS)
    pred, _, _, _ = rollout_window(model, t, use_falcon=use_falcon)
    return pred.cpu().numpy(), np.asarray(sorted(int(s) for s in starts)), \
        int(min(starts))


def collect_paths(fd, j, pred, starts):
    """从批量结果里抽出某只鸽子的 anchor -> 末端路径。"""
    paths = []
    for b, s in enumerate(starts):
        if not fd.observed[s, j]:
            continue
        rem = fd.n_frames - int(s)
        xy = _nan_xy(pred[b, :rem, j])
        paths.append((int(s), xy, bool(fd.holdout[s, j])))
    return paths


def _limits(fd):
    x = fd.view.x[fd.observed]
    y = fd.view.y[fd.observed]
    x0, x1 = np.percentile(x, [2, 98])
    y0, y1 = np.percentile(y, [2, 98])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * 1.08 + 10
    return (cx - half, cx + half), (cy - half, cy + half)


def _draw_base(ax, fd, j, paths, lims, title):
    xlim, ylim = lims
    for k in range(fd.n_birds):
        m = _obs_xy(fd, k)
        ax.plot(np.where(m, fd.view.x[:, k], np.nan),
                np.where(m, fd.view.y[:, k], np.nan),
                color="0.75", lw=0.45, alpha=0.65, zorder=1)
    m = _obs_xy(fd, j)
    ax.plot(np.where(m, fd.view.x[:, j], np.nan),
            np.where(m, fd.view.y[:, j], np.nan),
            color="steelblue", lw=1.6, zorder=2)
    for s, xy, hold in paths:
        ax.plot(xy[:, 0], xy[:, 1],
                color=ORANGE if hold else GREEN,
                lw=0.75, alpha=0.38, zorder=2.6 if not hold else 2.8)
    fv = fd.view.falcon_valid & np.isfinite(fd.view.falcon_x) \
        & np.isfinite(fd.view.falcon_y)
    if fv.any():
        ax.plot(np.where(fv, fd.view.falcon_x, np.nan),
                np.where(fv, fd.view.falcon_y, np.nan),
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
         Line2D([], [], color=GREEN, lw=1.4, label="train-anchor rollout"),
         Line2D([], [], color=ORANGE, lw=1.4, label="holdout-anchor rollout")]
    if fd.falcon_valid.any():
        h.append(Line2D([], [], color="crimson", lw=1.2, ls="--",
                        label="falcon"))
    return h


def plot_last(fd, stage, pid, j, paths, lims, metrics, out):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    rec = metrics.get(pid, {})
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
                         color=ORANGE if hold else GREEN,
                         zorder=2.8 if hold else 2.6)[0]
                 for _, _, hold in paths]
    bird_dots = ax.scatter([], [], s=10, color="0.55", zorder=4)
    focal_dot = ax.scatter([], [], s=42, color="steelblue", zorder=5)
    falcon_dot = ax.scatter([], [], s=120, marker="*", color="crimson", zorder=6)
    ax.legend(handles=_legend_handles(fd), loc="upper right", fontsize=7,
              frameon=False)
    fv = fd.view.falcon_valid & np.isfinite(fd.view.falcon_x) \
        & np.isfinite(fd.view.falcon_y)

    def draw(i):
        for k in range(fd.n_birds):
            m = _obs_xy(fd, k)[:i + 1]
            bird_lines[k].set_data(
                np.where(m, fd.view.x[:i + 1, k], np.nan),
                np.where(m, fd.view.y[:i + 1, k], np.nan))
        m = _obs_xy(fd, j)[:i + 1]
        focal_line.set_data(np.where(m, fd.view.x[:i + 1, j], np.nan),
                            np.where(m, fd.view.y[:i + 1, j], np.nan))
        if fv.any():
            falcon_line.set_data(
                np.where(fv[:i + 1], fd.view.falcon_x[:i + 1], np.nan),
                np.where(fv[:i + 1], fd.view.falcon_y[:i + 1], np.nan))
            falcon_dot.set_offsets([fd.view.falcon_x[i], fd.view.falcon_y[i]]
                                   if fv[i] else np.empty((0, 2)))
        cur = np.flatnonzero(fd.observed[i])
        bird_dots.set_offsets(np.c_[fd.view.x[i, cur], fd.view.y[i, cur]])
        focal_dot.set_offsets([fd.view.x[i, j], fd.view.y[i, j]]
                              if fd.observed[i, j] else np.empty((0, 2)))
        for ln, (s, xy, _) in zip(win_lines, paths):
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


def _strict_metrics(fd, res):
    """严格整段 rollout 的逐鸟 holdout 指标。"""
    pred = res["pred"]
    active = res["active"]
    true = np.stack([fd.view.x, fd.view.y], -1)
    mask = fd.eval_mask & active & np.isfinite(pred).all(-1)
    out = {}
    for j, pid in enumerate(fd.view.pigeon_ids):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_demo4")
    ap.add_argument("--stages", nargs="+", default=["0a", "0b", "1", "2"],
                    choices=sorted(STAGE_CKPTS))
    ap.add_argument("--flights", nargs="+", type=int, default=[11, 21, 43, 46])
    ap.add_argument("--raw-metrics", type=Path,
                    default=REPO / "raw_ode/results/stage1_s6/metrics_width256.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--anchor-stride", type=int, default=1,
                    help="每隔几个观测帧取一个 rollout 锚点")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    run = args.run.resolve()
    out = (args.out or (run / "rollout_stages")).resolve()
    cfg = load_config(run / "config.json")
    picks = read_picks(args.raw_metrics, args.flights)
    device = torch.device(args.device)
    use_falcon = bool(cfg.model.use_falcon)
    print(f"run={run}\nout={out}\ndevice={device} use_falcon={use_falcon}",
          flush=True)

    cache = {f: load_flight_data(f, cfg) for f in args.flights}
    rows = []
    for stage in args.stages:
        ckpt = run / STAGE_CKPTS[stage]
        if not ckpt.exists():
            raise SystemExit(f"missing checkpoint: {ckpt}")
        model, _ = load_ckpt(ckpt, cfg, device)
        model.eval()
        for fid in args.flights:
            fd = cache[fid]
            t0 = time.time()
            res = rollout_flight(model, fd, cfg, use_falcon=use_falcon)
            metrics = _strict_metrics(fd, res)
            for pid in picks[fid]:
                rec = metrics.get(pid, {})
                rows.append({"stage": stage, "flight": fid, "pigeon": pid,
                             "condition": fd.condition,
                             "rmse": rec.get("rmse", float("nan")),
                             "mae": rec.get("mae", float("nan")),
                             "dir_deg": rec.get("dir_deg", float("nan")),
                             "n_eval": rec.get("n_eval", 0)})
            starts = set()
            for pid in picks[fid]:
                j = _bird_slice(fd, pid)
                starts.update(int(s) for s in _obs_starts(fd, j, args.anchor_stride))
            starts = sorted(starts)
            pred, st, _ = anchor_rollout(model, fd, starts, cfg, device, use_falcon)
            paths_by_j = {_bird_slice(fd, pid): collect_paths(
                fd, _bird_slice(fd, pid), pred, st)
                for pid in picks[fid]}
            lims = _limits(fd)
            for pid in picks[fid]:
                j = _bird_slice(fd, pid)
                plot_last(fd, stage, pid, j, paths_by_j[j], lims, metrics, out)
                make_gif(fd, stage, pid, j, paths_by_j[j], lims, out,
                         args.frame_step, args.fps)
            print(f"{STAGE_NAMES[stage]} flight {fid}: "
                  f"{len(starts)} anchors, {time.time() - t0:.1f}s", flush=True)
            del pred

    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics_rollout_by_stage.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "flight", "pigeon",
                                           "condition", "rmse", "mae",
                                           "dir_deg", "n_eval"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
