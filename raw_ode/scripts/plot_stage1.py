"""阶段一图件复现：宽度对比、误差随时长、典型轨迹、窗口 vs 全程、天敌对照、窗口诊断。

用法（项目根目录）：
    python raw_ode/scripts/plot_stage1.py
    python raw_ode/scripts/plot_stage1.py --figs widths,time,examples
    python raw_ode/scripts/plot_stage1.py --figs windows --flight 46
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torchdiffeq import odeint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "raw_ode" / "src"))
from common.tracks import load_flight, load_track  # noqa: E402
from common.flights import load_flight_view  # noqa: E402
from ode_model import (ODEFunc, BenchConfig, prepare_track, _to_tensors,  # noqa: E402
                       _WindowFunc)

WIDTHS = [50, 128, 256]
COND = {"c": ("control", "#6b7785"), "p": ("predator", "#e8892b")}
FOCAL = {11: 65, 21: 65, 43: 28, 46: 24}
GREEN, ORANGE = "#2e8b57", "#e8892b"
FALCON_PICKS = [(21, 65), (21, 59), (11, 65), (43, 28)]
ALL_FIGS = ("widths", "time", "examples", "local", "falcon", "windows")


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def key(r):
    return int(r["flight"]), int(r["pigeon"])


def load_model(run, fid, pid):
    ck = torch.load(run / f"ckpt/width256/flight_{fid:03d}_pigeon_{pid}.pt",
                    map_location="cpu", weights_only=False)
    cfg = BenchConfig(**{k: v for k, v in ck["config"].items()
                         if k in BenchConfig.__dataclass_fields__})
    model = ODEFunc(ck["width"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg


def load_pred(run, w):
    z = np.load(run / f"pred_width{w}.npz")
    idx = {}
    for i, (f, p) in enumerate(zip(z["flight"], z["pigeon"])):
        lo, hi = z["offset"][i], z["offset"][i + 1]
        idx[(int(f), int(p))] = (z["times"][lo:hi], z["pred"][lo:hi], z["anchor"][lo:hi])
    return idx


# ---------- 1. 宽度对比 ----------

def fig_widths(run, out):
    m = {w: read_csv(run / f"metrics_width{w}.csv") for w in WIDTHS}
    for rows in m.values():
        for r in rows:
            for k in ("rmse", "dir_deg"):
                r[k] = float(r[k])
    pchip = {}
    pc_path = BASE / "benchmark/results/metrics_pchip.csv"
    if pc_path.exists():
        for r in read_csv(pc_path):
            pchip[(int(r["flight"]), int(r["pigeon"]))] = float(r["rmse"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for cond in ("c", "p"):
        label, color = COND[cond]
        rows = {w: [r for r in m[w] if r["condition"] == cond] for w in WIDTHS}
        ks = [key(r) for r in rows[WIDTHS[0]]]
        for ax, field, scale in ((axes[0], "rmse", "log"), (axes[1], "dir_deg", "linear")):
            y = np.array([[next(r[field] for r in rows[w] if key(r) == k) for w in WIDTHS]
                          for k in ks])
            for yi in y:
                ax.plot(WIDTHS, yi, color=color, alpha=0.25, lw=0.8)
            med = np.median(y, axis=0)
            ax.plot(WIDTHS, med, color=color, lw=2.4, marker="o", label=f"{label} median")
            ax.set_xticks(WIDTHS)
            ax.set_xlabel("width")
            ax.set_ylabel("holdout RMSE (m)" if field == "rmse" else "direction error (deg)")
            ax.set_yscale(scale)
            ax.grid(alpha=0.25, which="both")
            ax.legend(fontsize=8, frameon=False)
    if pchip:
        pc_all = np.array(list(pchip.values()))
        axes[0].axhline(np.median(pc_all), color="0.25", ls="--", lw=1.2,
                        label=f"PCHIP {np.median(pc_all):.2f} m")
        axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title("Per-track holdout RMSE vs width", fontsize=10)
    axes[1].set_title("Per-track direction error vs width", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_rmse_dir_by_width.png", dpi=150)
    plt.close(fig)


# ---------- 2. 误差随积分时长 ----------

def time_error(run, preds):
    m = {w: read_csv(run / f"metrics_width{w}.csv") for w in WIDTHS}
    out = {w: {c: ([], []) for c in ("c", "p")} for w in WIDTHS}
    cache = {}
    for w in WIDTHS:
        for r in m[w]:
            fid, pid = key(r)
            if fid not in cache:
                cache[fid] = load_flight(fid)
            z = cache[fid]
            j = int(np.flatnonzero(np.asarray(z["pigeon_ids"]) == pid)[0])
            tr = load_track(fid, j, z=z)
            t, pred, anchor = preds[w][(fid, pid)]
            k0 = int(np.flatnonzero(anchor)[0])
            trel = t - t[k0]
            err = np.hypot(pred[:, 0] - tr.x, pred[:, 1] - tr.y)
            msk = tr.holdout & np.isfinite(err)
            out[w][r["condition"]][0].append(trel[msk])
            out[w][r["condition"]][1].append(err[msk])
    for w in WIDTHS:
        for c in ("c", "p"):
            out[w][c] = (np.concatenate(out[w][c][0]), np.concatenate(out[w][c][1]))
    return out


def fig_time(run, outdir, preds):
    out = time_error(run, preds)
    bins = np.arange(0, 185, 5)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    lw = {50: 1.0, 128: 1.4, 256: 2.0}
    for ax, cond in zip(axes, ("c", "p")):
        for w in WIDTHS:
            t, e = out[w][cond]
            which = np.digitize(t, bins) - 1
            xs, med, q1, q3 = [], [], [], []
            for b in range(len(bins) - 1):
                v = e[which == b]
                if v.size < 3:
                    continue
                xs.append((bins[b] + bins[b + 1]) / 2)
                med.append(np.median(v))
                q1.append(np.percentile(v, 25))
                q3.append(np.percentile(v, 75))
            ax.plot(xs, med, lw=lw[w], label=f"w{w} median")
            ax.fill_between(xs, q1, q3, alpha=0.10)
        ax.set_yscale("log")
        ax.set_xlabel("time since first anchor (s)")
        ax.set_title(f"{COND[cond][0]} flights", fontsize=10)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("holdout error (m)")
    fig.tight_layout()
    fig.savefig(outdir / "fig_error_over_time.png", dpi=150)
    plt.close(fig)


# ---------- 3. 典型轨迹 ----------

def fig_examples(run, out, preds):
    rows = read_csv(run / "metrics_width256.csv")
    for r in rows:
        r["rmse"] = float(r["rmse"])
    ctl = sorted([r for r in rows if r["condition"] == "c"], key=lambda r: r["rmse"])
    pre = sorted([r for r in rows if r["condition"] == "p"], key=lambda r: r["rmse"])
    picks = [ctl[len(ctl) // 2], ctl[-1], pre[len(pre) // 2], pre[-1]]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0))
    cache = {}
    for ax, r in zip(axes.ravel(), picks):
        fid, pid = key(r)
        if fid not in cache:
            cache[fid] = load_flight(fid)
        z = cache[fid]
        j = int(np.flatnonzero(np.asarray(z["pigeon_ids"]) == pid)[0])
        tr = load_track(fid, j, z=z)
        t, pred, _ = preds[256][(fid, pid)]
        obs = tr.valid & ~tr.holdout
        ax.plot(tr.x[obs], tr.y[obs], ".", color="0.5", ms=2.2, label="observed")
        ax.plot(tr.x[tr.holdout], tr.y[tr.holdout], "s", mfc="none", mec="black",
                ms=3.2, mew=0.7, label="holdout true")
        ax.plot(pred[:, 0], pred[:, 1], color=COND[r["condition"]][1], lw=1.4,
                label="w256 prediction")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
        ax.margins(0.03)
        ax.set_title(f"flight {fid} pigeon {pid} ({COND[r['condition']][0]}), "
                     f"RMSE {r['rmse']:.1f} m", fontsize=9)
        ax.set_xlabel("x east (m)")
        ax.set_ylabel("y north (m)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_example_tracks.png", dpi=150)
    plt.close(fig)


# ---------- 4. 窗口拟合 vs 全程 rollout ----------

def window_error(tr, model, cfg, n, seed=0):
    d = prepare_track(tr, cfg)
    dts = _to_tensors(d, "cpu")
    rng = np.random.default_rng(seed)
    pick = rng.choice(d["starts"], size=min(n, len(d["starts"])), replace=False)
    vals = []
    with torch.no_grad():
        for s in pick:
            y0 = torch.stack([dts["pos"][s, 0], dts["pos"][s, 1], dts["t"][s]])
            sol = odeint(_WindowFunc(model), y0, dts["tau"],
                         rtol=cfg.rtol, atol=cfg.atol)
            mask = dts["anchor"][s:s + cfg.window].clone()
            mask[0] = False
            if not mask.any():
                continue
            err = (sol[:, :2] - dts["pos_nanfree"][s:s + cfg.window]).abs().mean(1)
            vals.append(float((err * mask).sum() / mask.sum()))
    return float(np.median(vals)) * tr.scale if vals else np.nan


def fig_local(run, out, n_windows):
    rows = read_csv(run / "metrics_width256.csv")
    zcache = {}
    pts = []
    for r in rows:
        fid, pid = int(r["flight"]), int(r["pigeon"])
        if fid not in zcache:
            zcache[fid] = load_flight(fid)
        z = zcache[fid]
        j = int(np.flatnonzero(np.asarray(z["pigeon_ids"]) == pid)[0])
        tr = load_track(fid, j, z=z)
        model, cfg = load_model(run, fid, pid)
        wl = window_error(tr, model, cfg, n_windows)
        pts.append((r["condition"], wl, float(r["rmse"])))
        print(f"  {fid} p{pid}: window {wl:.2f} m  rollout {float(r['rmse']):.1f} m",
              flush=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for c in ("c", "p"):
        sub = [o for o in pts if o[0] == c]
        ax.scatter([o[1] for o in sub], [o[2] for o in sub],
                   s=30, color=COND[c][1], alpha=0.8, label=COND[c][0])
    ax.plot([1, 200], [1, 200], color="0.3", ls="--", lw=1, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 20)
    ax.set_ylim(10, 200)
    ax.set_xlabel("windowed 4 s reconstruction error (m, median L1)")
    ax.set_ylabel("full-trajectory rollout RMSE (m)")
    ax.set_title("Local fit vs global rollout (width 256)", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_local_vs_rollout.png", dpi=150)
    plt.close(fig)


# ---------- 5. 天敌对照 ----------

def fig_falcon(run, out, preds):
    met = {(int(r["flight"]), int(r["pigeon"])): float(r["rmse"])
           for r in read_csv(run / "metrics_width256.csv")}
    views = {}
    fig, axes = plt.subplots(len(FALCON_PICKS), 2, figsize=(12, 3.6 * len(FALCON_PICKS)),
                             gridspec_kw={"width_ratios": [1.1, 1.4]})
    for row, (fid, pid) in enumerate(FALCON_PICKS):
        if fid not in views:
            views[fid] = load_flight_view(fid)
        v = views[fid]
        j = int(np.flatnonzero(v.pigeon_ids == pid)[0])
        t, pred = preds[256][(fid, pid)][:2]
        truth = np.stack([v.x[:, j], v.y[:, j]], -1)
        err = np.hypot(pred[:, 0] - truth[:, 0], pred[:, 1] - truth[:, 1])
        ok = v.valid[:, j] & np.isfinite(err)
        ho = v.holdout[:, j]
        fv = v.falcon_valid & np.isfinite(v.falcon_x) & np.isfinite(v.falcon_y)
        d = np.full(len(t), np.inf)
        d[fv] = np.hypot(v.falcon_x[fv] - truth[fv, 0], v.falcon_y[fv] - truth[fv, 1])
        d[~np.isfinite(d)] = np.inf
        if np.isfinite(d).any():
            k = int(np.argmin(d))
            tag = f"closest d'={d[k]:.1f} m"
        else:
            k = int(np.nanargmax(np.where(ok, err, np.nan)))
            tag = "no falcon"
        t0, t1 = max(t[0], t[k] - 10), min(t[-1], t[k] + 10)
        win = (t >= t0) & (t <= t1)

        ax = axes[row, 0]
        for j2 in range(v.n_birds):
            m = v.observed[:, j2] & win
            ax.plot(v.x[m, j2], v.y[m, j2], color="0.65", lw=0.55, alpha=0.7, zorder=1)
        m = v.observed[:, j] & win
        ax.plot(v.x[m, j], v.y[m, j], color="steelblue", lw=1.6, label="focal truth", zorder=3)
        mm = win & np.isfinite(pred[:, 0])
        ax.plot(pred[mm, 0], pred[mm, 1], color="darkorange", lw=1.6,
                label="focal prediction", zorder=4)
        if fv.any():
            fw = fv & win
            ax.plot(v.falcon_x[fw], v.falcon_y[fw], color="crimson", lw=1.5, ls="--",
                    label="falcon", zorder=5)
            ax.scatter(v.falcon_x[k], v.falcon_y[k], s=110, marker="*", color="crimson",
                       zorder=6)
        if ok[win].any():
            mh = win & ok & ho
            ax.scatter(truth[mh, 0], truth[mh, 1],
                       s=12, facecolors="none", edgecolors="black", linewidths=0.5,
                       zorder=5, label="holdout true")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
        ax.set_xlabel("x east (m)")
        ax.set_ylabel("y north (m)")
        ax.set_title(f"flight {fid} pigeon {pid} ({v.condition}), RMSE {met[(fid, pid)]:.1f} m\n"
                     f"window {t0:.0f}-{t1:.0f} s, {tag}", fontsize=9)
        ax.legend(fontsize=6.5, loc="best", frameon=False)

        ax2 = axes[row, 1]
        ax2.plot(t[ok], err[ok], color="darkorange", lw=1.0, label="rollout error (valid frames)")
        hs = ok & ho
        ax2.scatter(t[hs], err[hs], s=10, color="black", zorder=3, label="holdout error")
        ax2.set_yscale("log")
        ax2.set_ylim(0.3, 400)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("position error (m)", color="darkorange")
        ax2.tick_params(axis="y", labelcolor="darkorange")
        ax2.grid(alpha=0.25, which="both")
        ax2.axvspan(t0, t1, color="0.85", alpha=0.5, zorder=0)
        if fv.any():
            ax3 = ax2.twinx()
            ax3.plot(t[fv], d[fv], color="crimson", lw=1.1, alpha=0.8)
            ax3.set_ylabel("falcon distance d' (m)", color="crimson")
            ax3.tick_params(axis="y", labelcolor="crimson")
            ax3.axhline(30, color="crimson", ls=":", lw=0.8, alpha=0.6)
            ax3.scatter(t[k], d[k], marker="*", s=90, color="crimson", zorder=5)
        ax2.set_title("error along trajectory vs falcon distance", fontsize=9)
        ax2.legend(fontsize=6.5, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_falcon_windows.png", dpi=150)
    plt.close(fig)


# ---------- 6. 逐飞行窗口诊断 ----------

def build_windows(run, fid, pid):
    z = load_flight(fid)
    j = int(np.flatnonzero(np.asarray(z["pigeon_ids"]) == pid)[0])
    tr = load_track(fid, j, z=z)
    v = load_flight_view(fid)
    model, cfg = load_model(run, fid, pid)
    d = prepare_track(tr, cfg)
    dts = _to_tensors(d, "cpu")
    wins = {}
    for s in np.flatnonzero(v.observed[:, j]):
        if s + cfg.window > len(tr.t):
            continue
        y0 = torch.stack([dts["pos"][s, 0], dts["pos"][s, 1], dts["t"][s]])
        with torch.no_grad():
            sol = odeint(_WindowFunc(model), y0, dts["tau"],
                         rtol=cfg.rtol, atol=cfg.atol)
        seg = sol[:, :2].numpy()
        wins[int(s)] = (seg[:, 0] * tr.scale + tr.cx, seg[:, 1] * tr.scale + tr.cy)
    return v, j, wins, cfg.window


def select_windows(v, j, wins, wlen):
    errs = {}
    for s, (wx, wy) in wins.items():
        ix = np.arange(s, s + wlen)
        m = v.observed[ix, j]
        if m.sum() < 8:
            continue
        e = np.hypot(wx - v.x[ix, j], wy - v.y[ix, j])
        errs[s] = float(e[m].mean())
    tr_s = [s for s in errs if not v.holdout[s, j]]
    pr_s = [s for s in errs if v.holdout[s, j]]
    picks = []
    for tag, pool in (("train", tr_s), ("holdout", pr_s)):
        if not pool:
            continue
        best = min(pool, key=lambda s: errs[s])
        worst = max(pool, key=lambda s: errs[s])
        picks += [(tag, "best", best), (tag, "worst", worst if worst != best else best)]
    return picks, errs


def panel(ax, v, j, wins, s, wlen, err, tag):
    ix = np.arange(s, s + wlen)
    for j2 in range(v.n_birds):
        m = v.observed[ix, j2]
        ax.plot(v.x[ix, j2][m], v.y[ix, j2][m], color="0.72", lw=0.6, alpha=0.7, zorder=1)
    m = v.observed[ix, j]
    ax.plot(v.x[ix, j][m], v.y[ix, j][m], color="steelblue", lw=2.0, zorder=3,
            label="focal truth")
    wx, wy = wins[s]
    color = ORANGE if v.holdout[s, j] else GREEN
    ax.plot(wx, wy, color=color, lw=1.8, zorder=4, label="window prediction")
    ax.scatter(v.x[s, j], v.y[s, j], s=55, color=color, edgecolors="black",
               linewidths=0.6, zorder=6)
    ax.scatter(wx[-1], wy[-1], s=30, marker="s", facecolors="none",
               edgecolors=color, linewidths=1.0, zorder=6)

    fv = v.falcon_valid[ix] & np.isfinite(v.falcon_x[ix])
    dmin = np.nan
    if fv.any():
        ax.plot(v.falcon_x[ix][fv], v.falcon_y[ix][fv], color="crimson", lw=1.5,
                ls="--", zorder=5, label="falcon")
        d = np.hypot(v.falcon_x[ix] - v.x[ix, j], v.falcon_y[ix] - v.y[ix, j])
        d[~fv] = np.inf
        k = int(np.argmin(d))
        if np.isfinite(d[k]):
            dmin = float(d[k])
            ax.scatter(v.falcon_x[ix[k]], v.falcon_y[ix[k]], s=110, marker="*",
                       color="crimson", zorder=7)

    xx, yy = v.x[ix][v.observed[ix]], v.y[ix][v.observed[ix]]
    x0, x1 = np.percentile(xx, [2, 98])
    y0, y1 = np.percentile(yy, [2, 98])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 * 1.15 + 8
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    label = "trained anchor" if tag[0] == "train" else "holdout anchor"
    extra = f", min d'={dmin:.0f} m" if np.isfinite(dmin) else ""
    ax.set_title(f"{label} ({tag[1]})  t={v.t[s]:.1f}-{v.t[s + wlen - 1]:.1f} s  "
                 f"mean err {err:.1f} m{extra}", fontsize=8)
    ax.set_xlabel("x east (m)", fontsize=8)
    ax.set_ylabel("y north (m)", fontsize=8)
    ax.tick_params(labelsize=7)


def fig_windows(run, out, flights, pid_override):
    for fid in flights:
        pid = pid_override or FOCAL[fid]
        v, j, wins, wlen = build_windows(run, fid, pid)
        picks, errs = select_windows(v, j, wins, wlen)
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.0))
        for ax, (tag, which, s) in zip(axes.ravel(), picks):
            panel(ax, v, j, wins, s, wlen, errs[s], (tag, which))
        handles = [Line2D([], [], color="0.72", lw=1.2, label="all pigeons"),
                   Line2D([], [], color="steelblue", lw=2.0, label=f"pigeon {pid} truth"),
                   Line2D([], [], color=GREEN, lw=1.8, label="trained-anchor window"),
                   Line2D([], [], color=ORANGE, lw=1.8, label="holdout-anchor window")]
        if v.falcon_valid.any():
            handles.append(Line2D([], [], color="crimson", lw=1.5, ls="--", label="falcon"))
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
        fig.suptitle(f"flight {fid} ({v.condition})  pigeon {pid}  —  4 s windows, "
                     f"network integrated from window anchor", fontsize=10)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fig.savefig(out / f"fig_windows_flight_{fid:03d}.png", dpi=150)
        plt.close(fig)
        print(f"saved fig_windows_flight_{fid:03d}.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(BASE / "raw_ode/results/stage1_s6"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--figs", default=",".join(ALL_FIGS),
                    help="逗号分隔: " + ",".join(ALL_FIGS))
    ap.add_argument("--flight", type=int, action="append", default=None)
    ap.add_argument("--pigeon", type=int, default=None)
    ap.add_argument("--n-windows", type=int, default=32,
                    help="local 图每条轨迹抽的窗口数（默认 32，与原图一致）")
    a = ap.parse_args()

    run = Path(a.run)
    out = Path(a.out) if a.out else run / "figs"
    out.mkdir(parents=True, exist_ok=True)
    figs = [s.strip() for s in a.figs.split(",") if s.strip()]
    print(f"run={run}\nout={out}\nfigs={figs}  torch threads={torch.get_num_threads()}",
          flush=True)

    if "examples" in figs or "time" in figs:
        preds = {w: load_pred(run, w) for w in WIDTHS}
    else:
        preds = None
    if "falcon" in figs:
        preds = preds or {256: load_pred(run, 256)}
    if "widths" in figs:
        fig_widths(run, out)
        print("saved fig_rmse_dir_by_width.png", flush=True)
    if "time" in figs:
        fig_time(run, out, preds)
        print("saved fig_error_over_time.png", flush=True)
    if "examples" in figs:
        fig_examples(run, out, preds)
        print("saved fig_example_tracks.png", flush=True)
    if "local" in figs:
        fig_local(run, out, a.n_windows)
        print("saved fig_local_vs_rollout.png", flush=True)
    if "falcon" in figs:
        fig_falcon(run, out, preds)
        print("saved fig_falcon_windows.png", flush=True)
    if "windows" in figs:
        fig_windows(run, out, a.flight or sorted(FOCAL), a.pigeon)


if __name__ == "__main__":
    main()
