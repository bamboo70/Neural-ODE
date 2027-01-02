"""R 型 rollout 图（新 kernel_ode demo4）：真实群体质心作为额外虚拟鸽。

虚拟鸽状态 = 预处理质心轨迹（观测占比 >=2/3 的帧、PCHIP<=5 帧、SG 速度），
它在 RK4 各子步被钳制，不反过来被真鸽推动；作为第 N+1 个 active 邻居参与
其他鸽的同类核加权平均——与真鸽邻居同口径，cauchy 软核无硬截断，远处权重
自然衰减。
真鸽全部闭环积分（各自首个观测帧注入一次，邻居取积分状态）。
橙色线为预测鸽群的逐帧质心（活跃真鸽均值）。
指标口径：观测帧（新流水线无 holdout）。
每个 stage/flight 输出一张末帧静态图 + 一个 GIF + metrics_centroid.csv。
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
from common.tracks import DEFAULT_DATA  # noqa: E402
from config import load_config  # noqa: E402
from data import load_flight, velocity_at  # noqa: E402
from model import FlockModel  # noqa: E402
from rollout import rollout_full_tf  # noqa: E402

GREEN, BLUE, ORANGE, GRAY = "#2e8b57", "steelblue", "#e8833a", "0.72"
STAGE_NAMES = {"0": "stage0 (0b)", "0a": "stage0a", "0b": "stage0b",
               "1": "stage1", "2": "stage2"}
STAGE_CKPTS = {"0": "ckpt_stage0b.pt", "0a": "ckpt_stage0a.pt",
               "0b": "ckpt_stage0b.pt", "1": "ckpt_stage1.pt",
               "2": "ckpt_stage2.pt"}


def _nan0(a):
    return np.nan_to_num(np.asarray(a, dtype=np.float64),
                         nan=0.0).astype(np.float32)


def _load_model(ckpt_path, cfg, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FlockModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def _load_centroid(fid):
    base = DEFAULT_DATA / "centroid"
    hits = sorted(base.glob(f"flight_{int(fid):03d}_*.npz"))
    if not hits:
        raise FileNotFoundError(f"no centroid npz for flight {fid} under {base}")
    z = np.load(hits[0])
    keys = ["times", "dt", "x", "y", "x_filled", "y_filled", "vx", "vy",
            "valid", "filled", "n_obs", "f_obs"]
    return {k: np.asarray(z[k]) for k in keys}


def _first_frames(fd):
    init = fd.observed & np.isfinite(fd.pos).all(-1)
    first = np.full(fd.n_birds, -1, dtype=int)
    for j in range(fd.n_birds):
        hit = np.flatnonzero(init[:, j])
        if hit.size:
            first[j] = int(hit[0])
    return first


def _pred_centroid(pred, active):
    T = pred.shape[0]
    out = np.full((T, 2), np.nan, dtype=np.float32)
    ok = active & np.isfinite(pred).all(-1)
    for k in range(T):
        if ok[k].any():
            out[k] = pred[k, ok[k]].mean(0)
    return out


def _fill_gaps(t, arr):
    ok = np.isfinite(arr).all(-1)
    if not ok.any():
        return arr
    out = arr.copy()
    for d in range(arr.shape[1]):
        out[:, d] = np.interp(t, t[ok], arr[ok, d])
    return out


def _rk4_centroid(model, pos, vel, active, heading, heading_ok, dt,
                  c0, v0, c1, v1, falcon, use_falcon, N):
    """一个 RK4 步；虚拟鸽在每个子步按真实质心插值钳制。"""
    def at(p, v, frac):
        p = p.clone()
        v = v.clone()
        p[0, N] = (1.0 - frac) * c0 + frac * c1
        v[0, N] = (1.0 - frac) * v0 + frac * v1
        return p, v

    def deriv(p, v):
        a = model.accel(p, v, heading, heading_ok, p, v, active,
                        falcon=falcon, use_falcon=use_falcon)
        a = a.clone()
        a[0, N] = 0.0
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
    new_p[0, N] = c1
    new_v[0, N] = v1
    return new_p, new_v


@torch.no_grad()
def rollout_centroid(model, fd, cent, use_falcon, device):
    T = fd.n_frames
    N = fd.n_birds
    first = _first_frames(fd)
    usable = first >= 0
    if not usable.any():
        raise ValueError(f"flight {fd.flight}: no init observations")
    start = int(first[usable].min())

    if cent["times"].size != T or not np.allclose(cent["times"], fd.t):
        raise ValueError(f"flight {fd.flight}: centroid time axis mismatch")
    tt = fd.t[:T]
    cpos_raw = np.stack([cent["x"][:T], cent["y"][:T]], -1).astype(np.float32)
    cpos = _fill_gaps(tt, np.stack(
        [cent["x_filled"][:T], cent["y_filled"][:T]], -1).astype(np.float32))
    cvel = _fill_gaps(tt, np.stack(
        [cent["vx"][:T], cent["vy"][:T]], -1).astype(np.float32))
    if not (np.isfinite(cpos).all() and np.isfinite(cvel).all()):
        raise ValueError(f"flight {fd.flight}: centroid still has gaps")
    cpos_safe = _nan0(cpos)
    cvel_safe = _nan0(cvel)

    pos = torch.zeros(1, N + 1, 2, device=device)
    vel = torch.zeros(1, N + 1, 2, device=device)
    active = torch.zeros(1, N + 1, dtype=torch.bool, device=device)
    for j in np.flatnonzero(first == start):
        pos[0, j] = torch.as_tensor(fd.pos[start, j], device=device)
        vel[0, j] = torch.as_tensor(velocity_at(fd, start, int(j)),
                                    device=device)
        active[0, j] = True
    pos[0, N] = torch.as_tensor(cpos_safe[start], device=device)
    vel[0, N] = torch.as_tensor(cvel_safe[start], device=device)
    active[0, N] = True

    pred = np.full((T, N, 2), np.nan, dtype=np.float32)
    act = np.zeros((T, N), dtype=bool)
    pred[start] = pos[0, :N].cpu().numpy()
    act[start] = active[0, :N].cpu().numpy()

    dt = float(fd.dt)
    for k in range(start + 1, T):
        heading = torch.cat([
            torch.as_tensor(_nan0(fd.heading[k - 1]), device=device),
            torch.zeros(1, device=device)])
        hok = torch.cat([
            torch.as_tensor(np.isfinite(fd.heading[k - 1]), device=device),
            torch.zeros(1, dtype=torch.bool, device=device)])
        if use_falcon and fd.falcon_ok[k - 1]:
            falcon = {
                "ok": torch.tensor([True], device=device),
                "x": torch.tensor([float(fd.falcon_x[k - 1])], device=device),
                "y": torch.tensor([float(fd.falcon_y[k - 1])], device=device),
                "h": torch.tensor([float(fd.falcon_h[k - 1])], device=device),
                "vx": torch.tensor([float(fd.falcon_vx[k - 1])], device=device),
                "vy": torch.tensor([float(fd.falcon_vy[k - 1])], device=device),
                "vh": torch.tensor([float(fd.falcon_vh[k - 1])], device=device),
            }
        else:
            falcon = None
        pos, vel = _rk4_centroid(
            model, pos, vel, active, heading[None], hok[None], dt,
            torch.as_tensor(cpos_safe[k - 1], device=device),
            torch.as_tensor(cvel_safe[k - 1], device=device),
            torch.as_tensor(cpos_safe[k], device=device),
            torch.as_tensor(cvel_safe[k], device=device),
            falcon, use_falcon, N)
        for j in np.flatnonzero(first == k):
            pos[0, j] = torch.as_tensor(fd.pos[k, j], device=device)
            vel[0, j] = torch.as_tensor(velocity_at(fd, k, int(j)),
                                        device=device)
            active[0, j] = True
        pos[0, N] = torch.as_tensor(cpos_safe[k], device=device)
        vel[0, N] = torch.as_tensor(cvel_safe[k], device=device)
        active[0, N] = True
        pred[k] = pos[0, :N].cpu().numpy()
        act[k] = active[0, :N].cpu().numpy()

    return {"pred": pred, "active": act, "first": first, "start": start,
            "centroid": cpos_raw}


def _metrics(fd, pred, active, T):
    true = _nan0(fd.pos[:T])
    mask = fd.observed[:T] & np.isfinite(fd.heading[:T]) & active \
        & np.isfinite(pred).all(-1)
    rows = []
    for j in range(fd.n_birds):
        m = mask[:, j]
        if not m.any():
            continue
        rows.append({
            "rmse": rmse(pred[:, j], true[:, j], m),
            "mae": mae(pred[:, j], true[:, j], m),
            "dir_deg": direction_error_deg(pred[:, j], true[:, j], m),
            "n_eval": int(m.sum()),
        })
    return rows


def _closed_metrics(fd, res):
    pred, _, active, _, start = res
    true = _nan0(fd.pos[start:])
    mask = (fd.observed[start:] & np.isfinite(fd.heading[start:])
            & active & np.isfinite(pred).all(-1))
    rows = []
    for j in range(fd.n_birds):
        m = mask[:, j]
        if not m.any():
            continue
        rows.append({
            "rmse": rmse(pred[:, j], true[:, j], m),
            "mae": mae(pred[:, j], true[:, j], m),
            "dir_deg": direction_error_deg(pred[:, j], true[:, j], m),
            "n_eval": int(m.sum()),
        })
    return rows


def _summarize(rows):
    if not rows:
        return {"rmse_med": float("nan"), "mae_med": float("nan"),
                "dir_med": float("nan"), "n_birds": 0}
    return {
        "rmse_med": float(np.median([r["rmse"] for r in rows])),
        "mae_med": float(np.median([r["mae"] for r in rows])),
        "dir_med": float(np.nanmedian([r["dir_deg"] for r in rows])),
        "n_birds": len(rows),
    }


def _obs_xy(fd, j, T):
    return fd.observed[:T, j] & np.isfinite(fd.pos[:T, j]).all(-1)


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


def _limits(fd, T, extra=None):
    """画框 = 真值 2/98 百分位 ∪ extra 数组们（预测质心/rollout，MAD 剔除爆炸点）。"""
    x = fd.pos[:T, :, 0][fd.observed[:T]]
    y = fd.pos[:T, :, 1][fd.observed[:T]]
    x0, x1 = np.percentile(x, [2, 98])
    y0, y1 = np.percentile(y, [2, 98])
    if extra is not None:
        if not isinstance(extra, (list, tuple)):
            extra = [extra]
        for arr in extra:
            if arr is None or not arr.size:
                continue
            ex = _robust_1d(arr[:, 0])
            ey = _robust_1d(arr[:, 1])
            if ex.size:
                x0 = min(x0, float(ex.min()))
                x1 = max(x1, float(ex.max()))
            if ey.size:
                y0 = min(y0, float(ey.min()))
                y1 = max(y1, float(ey.max()))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * 1.08 + 10
    return (cx - half, cx + half), (cy - half, cy + half)


def _falcon(fd, T):
    fv = fd.falcon_ok[:T] & np.isfinite(fd.falcon_x[:T]) \
        & np.isfinite(fd.falcon_y[:T])
    return fd.falcon_x[:T], fd.falcon_y[:T], fv


def _legend(fd, T):
    h = [Line2D([], [], color=GRAY, lw=1.2, label="pigeons (truth)"),
         Line2D([], [], color=BLUE, lw=1.8, label="centroid (virtual pigeon)"),
         Line2D([], [], color=ORANGE, lw=1.6, label="predicted centroid"),
         Line2D([], [], color=GREEN, lw=1.2, label="kernel rollout")]
    if _falcon(fd, T)[2].any():
        h.append(Line2D([], [], color="crimson", lw=1.2, ls="--",
                        label="falcon"))
    return h


def plot_last(fd, stage, pred, cpos, cpred, lims, summary, out, T):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for j in range(fd.n_birds):
        m = _obs_xy(fd, j, T)
        ax.plot(np.where(m, fd.pos[:T, j, 0], np.nan),
                np.where(m, fd.pos[:T, j, 1], np.nan),
                color=GRAY, lw=0.45, alpha=0.65, zorder=1)
    m = np.isfinite(cpos).all(-1)
    ax.plot(np.where(m, cpos[:, 0], np.nan), np.where(m, cpos[:, 1], np.nan),
            color=BLUE, lw=1.8, zorder=3)
    m = np.isfinite(cpred).all(-1)
    ax.plot(np.where(m, cpred[:, 0], np.nan), np.where(m, cpred[:, 1], np.nan),
            color=ORANGE, lw=1.6, zorder=3.1)
    for j in range(fd.n_birds):
        mm = np.isfinite(pred[:, j]).all(-1)
        ax.plot(pred[mm, j, 0], pred[mm, j, 1], color=GREEN, lw=0.7,
                alpha=0.45, zorder=2)
    fx, fy, fv = _falcon(fd, T)
    if fv.any():
        ax.plot(np.where(fv, fx, np.nan), np.where(fv, fy, np.nan),
                color="crimson", lw=1.2, ls="--", zorder=3.2)
    xlim, ylim = lims
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("x east (m)", fontsize=8)
    ax.set_ylabel("y north (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(f"{STAGE_NAMES[stage]} | flight {fd.flight} ({fd.condition}) | "
                 f"centroid virtual | RMSE med={summary['rmse_med']:.1f} m",
                 fontsize=8)
    ax.legend(handles=_legend(fd, T), loc="upper right", fontsize=7,
              frameon=False)
    fig.tight_layout()
    path = (out / f"stage{stage}" / f"flight_{fd.flight:03d}"
            / f"flight_{fd.flight:03d}_last_frame.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}", flush=True)


def make_gif(fd, stage, pred, cpos, cpred, lims, out, T, tail, step, fps):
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
                  for _ in range(fd.n_birds)]
    pred_lines = [ax.plot([], [], color=GREEN, lw=0.7, alpha=0.55,
                          solid_capstyle="round", zorder=2)[0]
                  for _ in range(fd.n_birds)]
    centroid_line, = ax.plot([], [], color=BLUE, lw=1.8,
                             solid_capstyle="round", zorder=3)
    predc_line, = ax.plot([], [], color=ORANGE, lw=1.6,
                          solid_capstyle="round", zorder=3.1)
    bird_dots = ax.scatter([], [], s=10, color="0.55", zorder=4)
    pred_dots = ax.scatter([], [], s=10, color=GREEN, alpha=0.6, zorder=4)
    centroid_dot = ax.scatter([], [], s=60, color=BLUE, zorder=5)
    predc_dot = ax.scatter([], [], s=48, color=ORANGE, zorder=5)
    falcon_line, = ax.plot([], [], color="crimson", lw=1.3, ls="--", zorder=1.8)
    falcon_dot = ax.scatter([], [], s=120, marker="*", color="crimson", zorder=6)
    ax.legend(handles=_legend(fd, T), loc="upper right", fontsize=7,
              frameon=False)
    fx, fy, fv = _falcon(fd, T)

    def draw(i):
        lo = max(0, i - tail + 1)
        for j in range(fd.n_birds):
            m = _obs_xy(fd, j, T)[lo:i + 1]
            bird_lines[j].set_data(
                np.where(m, fd.pos[lo:i + 1, j, 0], np.nan),
                np.where(m, fd.pos[lo:i + 1, j, 1], np.nan))
            mm = np.isfinite(pred[lo:i + 1, j]).all(-1)
            pred_lines[j].set_data(np.where(mm, pred[lo:i + 1, j, 0], np.nan),
                                   np.where(mm, pred[lo:i + 1, j, 1], np.nan))
        m = np.isfinite(cpos[:i + 1]).all(-1)
        centroid_line.set_data(np.where(m, cpos[:i + 1, 0], np.nan),
                               np.where(m, cpos[:i + 1, 1], np.nan))
        m = np.isfinite(cpred[:i + 1]).all(-1)
        predc_line.set_data(np.where(m, cpred[:i + 1, 0], np.nan),
                            np.where(m, cpred[:i + 1, 1], np.nan))
        cur = np.flatnonzero(fd.observed[i] & np.isfinite(fd.pos[i]).all(-1))
        bird_dots.set_offsets(np.c_[fd.pos[i, cur, 0], fd.pos[i, cur, 1]])
        pcur = np.flatnonzero(np.isfinite(pred[i]).all(-1))
        pred_dots.set_offsets(np.c_[pred[i, pcur, 0], pred[i, pcur, 1]])
        centroid_dot.set_offsets([cpos[i]] if np.isfinite(cpos[i]).all()
                                 else np.empty((0, 2)))
        predc_dot.set_offsets([cpred[i]] if np.isfinite(cpred[i]).all()
                              else np.empty((0, 2)))
        if fv.any():
            lo_f = max(0, i - tail + 1)
            falcon_line.set_data(
                np.where(fv[lo_f:i + 1], fx[lo_f:i + 1], np.nan),
                np.where(fv[lo_f:i + 1], fy[lo_f:i + 1], np.nan))
            falcon_dot.set_offsets([fx[i], fy[i]] if fv[i] else np.empty((0, 2)))
        ax.set_title(f"{STAGE_NAMES[stage]} | flight {fd.flight} | "
                     f"centroid virtual | t={fd.t[i]:.1f} s", fontsize=9)
        return []

    ani = FuncAnimation(fig, draw, frames=list(range(0, T, max(1, int(step)))),
                        interval=int(1000 / max(1, int(fps))), blit=False)
    outdir = out / f"stage{stage}" / f"flight_{fd.flight:03d}"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"flight_{fd.flight:03d}_rollout.gif"
    ani.save(path, writer=PillowWriter(fps=max(1, int(fps))))
    plt.close(fig)
    print(f"saved {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=SUB / "results" / "run_demo4")
    ap.add_argument("--stages", nargs="+", default=["0a", "0b", "1", "2"],
                    choices=sorted(STAGE_CKPTS))
    ap.add_argument("--flights", nargs="+", type=int, default=[11, 21, 43, 46])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="auto",
                    help="auto=cuda if available else cpu；坏卡时先 print 再求值，可显式 cpu 兜底")
    ap.add_argument("--tail", type=int, default=5, help="动图尾迹帧数")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--no-falcon", action="store_true",
                    help="rollout without falcon term (fp ablation)")
    args = ap.parse_args()

    run = args.run.resolve()
    out = (args.out or (run / "rollout_centroid")).resolve()
    cfg = load_config(run / "config.json")
    use_falcon = not args.no_falcon
    print(f"run={run}\nout={out}\ncentroid virtual pigeon\n"
          f"use_falcon={use_falcon}", flush=True)
    device = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("cpu")) \
        if args.device == "auto" else torch.device(args.device)
    print(f"device={device}", flush=True)

    cache = {f: load_flight(f, cfg) for f in args.flights}
    cent_cache = {f: _load_centroid(f) for f in args.flights}
    rows = []
    for stage in args.stages:
        ckpt = run / STAGE_CKPTS[stage]
        if not ckpt.exists():
            raise SystemExit(f"missing checkpoint: {ckpt}")
        model = _load_model(ckpt, cfg, device)
        for fid in args.flights:
            fd = cache[fid]
            t0 = time.time()
            res = rollout_centroid(model, fd, cent_cache[fid], use_falcon,
                                   device)
            T = res["pred"].shape[0]
            cpred = _pred_centroid(res["pred"], res["active"])
            s = _summarize(_metrics(fd, res["pred"], res["active"], T))
            rows.append({"stage": stage, "flight": fid, "condition": fd.condition,
                         "mode": "centroid", **s})
            line = (f"{STAGE_NAMES[stage]} flight {fid} centroid: "
                    f"rmse_med={s['rmse_med']:.2f} birds={s['n_birds']}")
            base = rollout_full_tf(model, fd, device, use_falcon=use_falcon)
            sb = _summarize(_closed_metrics(fd, base))
            rows.append({"stage": stage, "flight": fid,
                         "condition": fd.condition, "mode": "closed", **sb})
            line += f" | closed: rmse_med={sb['rmse_med']:.2f}"
            print(line + f" ({time.time() - t0:.1f}s)", flush=True)
            lims = _limits(fd, T, [cpred, res["pred"].reshape(-1, 2)])
            make_gif(fd, stage, res["pred"], res["centroid"], cpred,
                     lims, out, T, args.tail, args.frame_step, args.fps)
            plot_last(fd, stage, res["pred"], res["centroid"], cpred,
                      lims, s, out, T)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics_centroid.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "flight", "condition",
                                           "mode", "rmse_med", "mae_med",
                                           "dir_med", "n_birds"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
