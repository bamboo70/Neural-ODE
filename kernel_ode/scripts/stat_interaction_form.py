"""从真实轨迹统计"互作随距离的衰减形状"：为权重函数形式选型提供归纳偏置。

原理：
  模型结构 acc_i = alpha(s_i)·e_h + Σ_j w(d_ij)·f_ij / Σ_j w(d_ij) + fp。
  用已训好的自项 alpha 从 SG 加速度目标中减去个体贡献，残差 a_res 主要由
  邻居贡献构成。把 a_res 按邻居距离 d 分箱做条件平均，得到经验互作-距离
  曲线（不预设任何权重形式），与候选核 exp(-(d/s)^2)、exp(-d/s)、
  1/(1+(d/s)^2) 的形状对比，看真实尾部更像哪种衰减。
  另有离群回归检验：偏离群质心 >2 m 的鸟，其残差加速度是否指向群中心
  （远场引力是否存在的直接证据）。

口径与训练一致：SG 平滑(accel_window)+np.gradient 加速度目标；alpha 取
run_base stage2 ckpt；p 航班只取鹰远帧（falcon_ok 且 pred_dist 跨鸟中位
>100 m）排除 fp 干扰；c 航班全帧。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import load_config, U  # noqa: E402
from data import DEFAULT_DATA, load_flight  # noqa: E402
from model import FlockModel  # noqa: E402

D_EDGES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0,
           10.0, 15.0, 20.0, 30.0, 40.0]
PRED_FAR = 100.0            # p 航班仅取鹰距离中位 > 100 m 的帧
THETA_BINS = [("th_front", 0.0, 60.0), ("th_side", 60.0, 120.0),
              ("th_back", 120.0, 180.0)]          # |theta| 度分层
UPAR_BINS = [("upar_approach", -1e9, -0.05), ("upar_neutral", -0.05, 0.05),
             ("upar_recede", 0.05, 1e9)]          # u_par / U 分层
OUTLIER_BINS = [2.0, 5.0, 10.0, 20.0, 40.0]


def alpha_self(model, fd, k, obs):
    """自项预测（全局 ENU，m/s^2）：alpha(s/U)·e_h·accel_scale。"""
    v = torch.from_numpy(fd.vel[k][obs].astype(np.float32))
    h = torch.from_numpy(fd.heading[k][obs].astype(np.float32))
    s = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-3)
    a = model.alpha(s / U)[:, 0] * model.cfg.model.accel_scale
    e_h = torch.stack([torch.cos(h), torch.sin(h)], dim=-1)
    return (a.unsqueeze(-1) * e_h).numpy()


def collect_pairs(fd, model, use_frame):
    """逐帧收集 (d, th_deg, upar, uperp, a_long, a_lat)，拼接返回。"""
    cols = [[] for _ in range(6)]
    for k in range(fd.n_frames):
        if not use_frame[k]:
            continue
        obs = (fd.observed[k] & fd.accel_mask[k]
               & np.isfinite(fd.heading[k])
               & np.isfinite(fd.vel[k]).all(-1))
        n = int(obs.sum())
        if n < 2:
            continue
        idx = np.flatnonzero(obs)
        pos = fd.pos[k][idx]
        vel = fd.vel[k][idx]
        h = fd.heading[k][idx]
        a_res = fd.accel[k][idx] - alpha_self(model, fd, k, obs)
        e_h = np.stack([np.cos(h), np.sin(h)], axis=-1)
        e_p = np.stack([-np.sin(h), np.cos(h)], axis=-1)
        a_long = (a_res * e_h).sum(-1)
        a_lat = (a_res * e_p).sum(-1)

        dd = pos[:, None] - pos[None, :]
        d = np.linalg.norm(dd, axis=-1)
        np.fill_diagonal(d, np.inf)
        th = np.arctan2(dd[..., 1], dd[..., 0]) - h[:, None]
        th = np.abs((th * 180 / np.pi + 180) % 360 - 180)
        u = vel[:, None] - vel[None, :]
        e_d = dd / np.maximum(d, 1e-6)[..., None]
        upar = (u * e_d).sum(-1) / U
        uperp = (e_d[..., 0] * u[..., 1] - e_d[..., 1] * u[..., 0]) / U

        m = np.isfinite(d)
        cols[0].append(d[m]); cols[1].append(th[m]); cols[2].append(upar[m])
        cols[3].append(uperp[m])
        cols[4].append(np.broadcast_to(a_long[:, None], d.shape)[m])
        cols[5].append(np.broadcast_to(a_lat[:, None], d.shape)[m])
    return [np.concatenate(c) if c else np.zeros(0) for c in cols]


def bin_stats(d, v1, v2, edges):
    """按 d 分箱返回 [(d_mid, n, mean1, se1, mean2, se2)]（含空桶）。"""
    lo = np.clip(np.searchsorted(edges, d, side="right") - 1, 0,
                 len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = lo == b
        n = int(m.sum())
        if n:
            rows.append((0.5 * (edges[b] + edges[b + 1]), n,
                         float(np.mean(v1[m])),
                         float(np.std(v1[m]) / np.sqrt(n)),
                         float(np.mean(v2[m])),
                         float(np.std(v2[m]) / np.sqrt(n))))
        else:
            rows.append((0.5 * (edges[b] + edges[b + 1]), 0,
                         float("nan"), float("nan"), float("nan"),
                         float("nan")))
    return rows


def collect_outliers(fd, model, use_frame):
    """偏离质心 >= 2 m 的鸟：残差加速度指向质心方向的分量（逐帧）。"""
    dist, pull = [], []
    for k in range(fd.n_frames):
        if not use_frame[k]:
            continue
        obs = (fd.observed[k] & fd.accel_mask[k]
               & np.isfinite(fd.heading[k])
               & np.isfinite(fd.vel[k]).all(-1))
        n = int(obs.sum())
        if n < 3:
            continue
        pos = fd.pos[k][obs]
        c = np.median(pos, axis=0)
        d = np.linalg.norm(pos - c, axis=-1)
        rhat = (c - pos) / np.maximum(d, 1e-6)[:, None]
        a_res = fd.accel[k][obs] - alpha_self(model, fd, k, obs)
        m = d >= OUTLIER_BINS[0]
        dist.append(d[m]); pull.append((a_res * rhat)[m])
    dist = np.concatenate(dist) if dist else np.zeros(0)
    pull = np.concatenate(pull) if pull else np.zeros(0)
    rows = []
    for b in range(len(OUTLIER_BINS) - 1):
        lo, hi = OUTLIER_BINS[b], OUTLIER_BINS[b + 1]
        m = (dist >= lo) & (dist < hi)
        n = int(m.sum())
        if n:
            rows.append((0.5 * (lo + hi), n, float(np.mean(pull[m])),
                         float(np.std(pull[m]) / np.sqrt(n))))
        else:
            rows.append((0.5 * (lo + hi), 0, float("nan"), float("nan")))
    return rows


def frame_ok(fd, cfg):
    """返回 (T,) bool：该帧是否进入统计（c 全帧；p 仅鹰远帧）。"""
    if fd.condition == "c":
        return np.ones(fd.n_frames, dtype=bool)
    base = Path(cfg.data.data_dir) if cfg.data.data_dir else Path(DEFAULT_DATA)
    hits = list(base.glob(f"flight_{int(fd.flight):03d}_*.npz"))
    z = np.load(hits[0])
    pdm = np.nanmedian(z["pred_dist"], axis=1)
    return fd.falcon_ok & np.isfinite(pdm) & (pdm > PRED_FAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_base",
                    help="config + ckpt 来源（用 run_base stage2 的 alpha）")
    ap.add_argument("--split", type=Path,
                    default=SUB / "results" / "run_int_attn" / "split.json")
    ap.add_argument("--out", type=Path,
                    default=SUB / "results" / "interaction_form")
    args = ap.parse_args()

    cfg = load_config(args.run / "config.json")
    ck = torch.load(args.run / "ckpt_stage2.pt", map_location="cpu",
                    weights_only=False)
    model = FlockModel(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    fids = json.loads(args.split.read_text())["train"]

    cols = [[] for _ in range(6)]
    outlier_rows = []
    with torch.no_grad():
        print(f"sigma={float(model.sigma()):.3f} m", flush=True)
        for fid in fids:
            fd = load_flight(int(fid), cfg)
            use = frame_ok(fd, cfg)
            parts = collect_pairs(fd, model, use)
            for i in range(6):
                cols[i].append(parts[i])
            outlier_rows.extend(collect_outliers(fd, model, use))
            print(f"flight {fid} ({fd.condition}): {int(use.sum())} frames, "
                  f"{len(parts[0])} pairs", flush=True)
    d, th, upar, uperp, a_long, a_lat = [
        np.concatenate(c) if c else np.zeros(0) for c in cols]
    print(f"total pairs={len(d)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "pairs.npz", d=d, th=th, upar=upar, uperp=uperp,
             a_long=a_long, a_lat=a_lat)

    with open(args.out / "d_bins.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subset", "d_mid", "n", "a_long_mean", "a_long_se",
                    "a_lat_mean", "a_lat_se"])
        subsets = [("all", np.ones(len(d), dtype=bool))]
        subsets += [(nm, (th >= lo) & (th < hi)) for nm, lo, hi in THETA_BINS]
        subsets += [(nm, (upar >= lo) & (upar < hi))
                    for nm, lo, hi in UPAR_BINS]
        for name, m in subsets:
            for dm, n, m1, s1, m2, s2 in bin_stats(d[m], a_long[m],
                                                   a_lat[m], D_EDGES):
                w.writerow([name, f"{dm:.2f}", n,
                            f"{m1:.4f}" if np.isfinite(m1) else "nan",
                            f"{s1:.4f}" if np.isfinite(s1) else "nan",
                            f"{m2:.4f}" if np.isfinite(m2) else "nan",
                            f"{s2:.4f}" if np.isfinite(s2) else "nan"])

    with open(args.out / "outlier_pull.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dist_mid", "n", "pull_mean", "pull_se"])
        for dm, n, mu, se in outlier_rows:
            w.writerow([f"{dm:.2f}", n,
                        f"{mu:.4f}" if np.isfinite(mu) else "nan",
                        f"{se:.4f}" if np.isfinite(se) else "nan"])

    plot(args.out)


def plot(out):
    z = np.load(out / "pairs.npz")
    d, th, a_long, a_lat = z["d"], z["th"], z["a_long"], z["a_lat"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, v, name in [(axes[0], a_long, "a_long (along heading)"),
                        (axes[1], a_lat, "a_lat (perp heading)")]:
        bs = bin_stats(d, v, v, D_EDGES)
        dm = np.array([r[0] for r in bs]); mu = np.array([r[2] for r in bs])
        se = np.array([r[3] for r in bs])
        ok = np.isfinite(mu)
        ax.errorbar(dm[ok], mu[ok], se[ok], fmt="o-", capsize=3,
                    label="empirical mean +/- SE")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("neighbor distance d (m)")
        ax.set_ylabel("residual accel (m/s^2)")
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_d_bins.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    bs = bin_stats(d, a_long, a_long, D_EDGES)
    dm = np.array([r[0] for r in bs])
    mu = np.abs(np.array([r[2] for r in bs]))
    mu = mu / np.nanmax(mu)
    dd = np.linspace(0.2, 40, 300)
    ax.plot(dm, mu, "ko-", label="empirical |a_long| (normalized)")
    ax.plot(dd, np.exp(-(dd / 2.5) ** 2), "--", label="exp(-(d/2.5)^2)")
    ax.plot(dd, np.exp(-dd / 2.5), "--", label="exp(-d/2.5)")
    ax.plot(dd, 1 / (1 + (dd / 2.5) ** 2), "--", label="1/(1+(d/2.5)^2)")
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("d (m)")
    ax.set_ylabel("normalized magnitude")
    ax.set_title("shape comparison: empirical vs candidate kernels (s=2.5 m)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_shape_compare.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (nm, lo, hi) in zip(axes, THETA_BINS):
        m = (th >= lo) & (th < hi)
        bs = bin_stats(d[m], a_long[m], a_long[m], D_EDGES)
        dm = np.array([r[0] for r in bs]); mu = np.array([r[2] for r in bs])
        se = np.array([r[3] for r in bs])
        ok = np.isfinite(mu)
        ax.errorbar(dm[ok], mu[ok], se[ok], fmt="o-", capsize=3)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("d (m)")
        ax.set_ylabel("a_long (m/s^2)")
        ax.set_title(f"|theta| {lo:.0f}-{hi:.0f} deg (n={int(m.sum())})")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_theta.png", dpi=150)
    plt.close(fig)

    rows = list(csv.DictReader(open(out / "outlier_pull.csv")))
    dm = np.array([float(r["dist_mid"]) for r in rows])
    mu = np.array([float(r["pull_mean"]) if r["pull_mean"] != "nan"
                   else np.nan for r in rows])
    se = np.array([float(r["pull_se"]) if r["pull_se"] != "nan"
                   else np.nan for r in rows])
    n = np.array([int(r["n"]) for r in rows])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(dm, mu, se, fmt="o-", capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("distance from flock centroid (m)")
    ax.set_ylabel("residual accel toward centroid (m/s^2)")
    ax.set_title("outlier pull: does residual accel point back to the flock?")
    for x, y, nn in zip(dm, mu, n):
        ax.annotate(f"n={nn}", (x, y), fontsize=7,
                    textcoords="offset points", xytext=(4, 4))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_outlier_pull.png", dpi=150)
    plt.close(fig)
    print("PLOT_DONE", flush=True)


if __name__ == "__main__":
    main()
