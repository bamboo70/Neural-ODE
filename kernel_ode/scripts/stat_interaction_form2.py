"""v2：互作权重形式的统计推断（修复 v1 的"广播混淆"）。

v1 缺陷：焦点鸟残差被复制到它的所有邻居对，d 分箱曲线因此测的是
"拥有 d 米邻居的鸟的总残差"而非"d 米邻居的边际贡献"，任何核形式都会
给出平坦曲线。v2 用两个互补口径直接回答"真实权重是什么形状"：

  A. 最近邻距离分析（每鸟每帧一个样本，无广播）：
     E[a_res | d_NN]：若互作短程，d_NN 超出核范围后残差应衰减；
     若仍平坦，则为远场信号（或 α 偏置，用 B 交叉验证）。
     E[a_true − a_pred | d_NN]：模型失配随 d_NN 的系统性 = 核形式错误签名。
  B. 非参数核拟合（数据在模型自身几何里"想要"的权重形状）：
     固定 run_base 的 f（特征网络）与 σ（feat 缩放），把聚合权重换成
     14 个非负直方图参数 w(d)（w 首桶固定 1 定标），加 2 维常数偏置，
     对训练帧目标 a_true − α 做回归；多起点 Adam。另拟合四种参数形式
     （Gaussian/exp/Cauchy/混合）对比 R²，与 σ=2.5 现值和纯偏置基线比较。

口径与训练一致：teacher forcing（焦点与邻居均真值）；目标 = SG 平滑差分
加速度；身体系 (a_long, a_lat)；c 航班全帧 + p 航班仅鹰远帧（falcon_ok
且 pred_dist 跨鸟中位 > 100 m）。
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
OUTLIER_BINS = [2.0, 5.0, 10.0, 20.0, 40.0]
EPS = 1e-8


def frame_ok(fd, cfg):
    """c 航班全帧；p 航班仅 falcon_ok 且 pred_dist 中位 > PRED_FAR。"""
    if fd.condition == "c":
        return np.ones(fd.n_frames, dtype=bool)
    base = Path(cfg.data.data_dir) if cfg.data.data_dir else Path(DEFAULT_DATA)
    hits = list(base.glob(f"flight_{int(fd.flight):03d}_*.npz"))
    z = np.load(hits[0])
    pdm = np.nanmedian(z["pred_dist"], axis=1)
    return fd.falcon_ok & np.isfinite(pdm) & (pdm > PRED_FAR)


def collect_flight(fd, model, device, use):
    """整航班批量前向，逐帧收集 bird 级与 pair 级统计量（numpy）。

    返回 (bird_rows, pair_rows)：
      bird_rows: [(dnn, a_long, a_lat, ml, mlat, mabs, dcent, pull)]
      pair_rows: [(d, phi0, phi1, focal_local)]
    """
    ks = np.flatnonzero(use)
    if len(ks) == 0:
        return [], []
    T = len(ks)
    n = fd.n_birds
    obs = (fd.observed[ks] & fd.accel_mask[ks]
           & np.isfinite(fd.heading[ks])
           & np.isfinite(fd.vel[ks]).all(-1))

    pos = torch.from_numpy(np.nan_to_num(fd.pos[ks], nan=0.0).astype(np.float32)).to(device)
    vel = torch.from_numpy(np.nan_to_num(fd.vel[ks], nan=0.0).astype(np.float32)).to(device)
    heading = torch.from_numpy(np.nan_to_num(fd.heading[ks], nan=0.0).astype(np.float32)).to(device)
    heading_ok = torch.from_numpy(np.isfinite(fd.heading[ks])).to(device)
    nbr = torch.from_numpy((fd.observed[ks] & np.isfinite(fd.vel[ks]).all(-1))).to(device)
    falcon = dict(
        ok=fd.falcon_ok[ks].copy(),
        x=np.nan_to_num(fd.falcon_x[ks], nan=0.0).astype(np.float32),
        y=np.nan_to_num(fd.falcon_y[ks], nan=0.0).astype(np.float32),
        h=np.nan_to_num(fd.falcon_h[ks], nan=0.0).astype(np.float32),
        vx=np.nan_to_num(fd.falcon_vx[ks], nan=0.0).astype(np.float32),
        vy=np.nan_to_num(fd.falcon_vy[ks], nan=0.0).astype(np.float32),
        vh=np.nan_to_num(fd.falcon_vh[ks], nan=0.0).astype(np.float32),
    )
    falcon = {k: torch.from_numpy(v).to(device) for k, v in falcon.items()}

    with torch.no_grad():
        a_pred = model.accel(pos, vel, heading, heading_ok, pos, vel, nbr,
                             falcon, use_falcon=True)          # (T,n,2) ENU
        speed = torch.linalg.norm(vel, dim=-1, keepdim=True).clamp_min(EPS)
        raw_self = model.alpha(speed / U) * model.cfg.model.accel_scale
        e_h = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)

        sigma = model.sigma()
        delta = pos[:, None, :, :] - pos[:, :, None, :]         # (T,n,n,2)
        d = torch.linalg.norm(delta, dim=-1)
        ds = d.clamp_min(EPS)
        e = delta / ds.unsqueeze(-1)
        theta = torch.atan2(delta[..., 1], delta[..., 0]) - heading[:, :, None]
        u = vel[:, None, :, :] - vel[:, :, None, :]
        u_par = (u * e).sum(-1) / U
        u_perp = (e[..., 0] * u[..., 1] - e[..., 1] * u[..., 0]) / U
        feat = torch.stack([d / sigma, torch.cos(theta), torch.sin(theta),
                            u_par, u_perp], dim=-1)             # (T,n,n,5)
        phi = model.f(feat)                                     # (T,n,n,2) 身体系

        a_pred_np = a_pred.cpu().numpy()
        raw_self_np = raw_self.cpu().numpy()
        e_h_np = e_h.cpu().numpy()
        d_np = d.cpu().numpy()
        phi_np = phi.cpu().numpy()
        pos_np = pos.cpu().numpy()

    a_true = fd.accel[ks]
    scale = float(model.cfg.model.accel_scale)
    bird_rows, pair_rows = [], []
    for t in range(T):
        m = obs[t]
        idx = np.flatnonzero(m)
        nn = len(idx)
        if nn < 2:
            continue
        a_res = a_true[t, idx] - raw_self_np[t, idx] * e_h_np[t, idx]   # ENU
        e_h_i = e_h_np[t, idx]
        e_p_i = np.stack([-e_h_i[:, 1], e_h_i[:, 0]], axis=-1)
        a_long = (a_res * e_h_i).sum(-1)
        a_lat = (a_res * e_p_i).sum(-1)
        misfit = a_true[t, idx] - a_pred_np[t, idx]
        ml = (misfit * e_h_i).sum(-1)
        mlat = (misfit * e_p_i).sum(-1)
        mabs = np.linalg.norm(misfit, axis=-1)

        dd = d_np[t][np.ix_(idx, idx)]
        np.fill_diagonal(dd, np.inf)
        dnn = dd.min(axis=1)
        ph = phi_np[t][np.ix_(idx, idx)]                        # (nn,nn,2)

        cent = np.median(pos_np[t, idx], axis=0)
        dcent = np.linalg.norm(pos_np[t, idx] - cent, axis=-1)
        rhat = (cent - pos_np[t, idx]) / np.maximum(dcent, 1e-6)[:, None]
        pull = (a_res * rhat).sum(-1)

        offset = len(bird_rows)
        for j in range(nn):
            bird_rows.append((float(dnn[j]), float(a_long[j]),
                              float(a_lat[j]), float(ml[j]), float(mlat[j]),
                              float(mabs[j]), float(dcent[j]), float(pull[j])))
        ok = np.isfinite(dd)
        for j in range(nn):
            mj = ok[j]
            for j2 in np.flatnonzero(mj):
                pair_rows.append((float(dd[j, j2]), float(ph[j, j2, 0]),
                                  float(ph[j, j2, 1]), offset + j))
    return bird_rows, pair_rows


def bin_stats(v, y1, y2, edges):
    """按 v 分箱返回 [(v_mid, n, mean1, se1, mean2, se2)]（含空桶）。"""
    lo = np.clip(np.searchsorted(edges, v, side="right") - 1, 0,
                 len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = lo == b
        n = int(m.sum())
        if n:
            rows.append((0.5 * (edges[b] + edges[b + 1]), n,
                         float(np.mean(y1[m])),
                         float(np.std(y1[m]) / np.sqrt(n)),
                         float(np.mean(y2[m])),
                         float(np.std(y2[m]) / np.sqrt(n))))
        else:
            rows.append((0.5 * (edges[b] + edges[b + 1]), 0,
                         float("nan"), float("nan"), float("nan"),
                         float("nan")))
    return rows


# ---------------- 拟合 B：非参数/参数权重对 (a_long, a_lat) 的回归 ----------------

def _predict(w, idx, phi, scale, bias):
    m = int(idx.max().item()) + 1
    S = torch.zeros(m, device=w.device).scatter_add_(0, idx, w)
    num = torch.zeros(m, 2, device=w.device)
    num.scatter_add_(0, idx.unsqueeze(-1).expand(-1, 2), w.unsqueeze(-1) * phi)
    return num / S.clamp_min(EPS).unsqueeze(-1) * scale + bias


def _fit(wfn, d, idx, phi, tgt, accel_scale, n_starts, steps, lr, device):
    best = None
    for _ in range(n_starts):
        lw = (torch.randn(wfn.n_params, device=device) * 0.3).requires_grad_(True)
        bias = torch.zeros(2, device=device).requires_grad_(True)
        opt = torch.optim.Adam([lw, bias], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            w = wfn(d, lw)
            loss = ((_predict(w, idx, phi, accel_scale, bias) - tgt) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            loss = ((_predict(wfn(d, lw), idx, phi, accel_scale, bias)
                     - tgt) ** 2).mean()
        if best is None or loss < best[0]:
            best = (float(loss), lw.detach().clone(), bias.detach().clone())
    return best


class _WGauss:
    n_params = 1

    def __call__(self, d, lw):
        s = torch.nn.functional.softplus(lw[0]).clamp_min(0.05)
        return torch.exp(-(d / s) ** 2)


class _WExp:
    n_params = 1

    def __call__(self, d, lw):
        s = torch.nn.functional.softplus(lw[0]).clamp_min(0.05)
        return torch.exp(-d / s)


class _WCauchy:
    n_params = 1

    def __call__(self, d, lw):
        s = torch.nn.functional.softplus(lw[0]).clamp_min(0.05)
        return 1.0 / (1.0 + (d / s) ** 2)


class _WMix:
    n_params = 3

    def __call__(self, d, lw):
        s1 = torch.nn.functional.softplus(lw[0]).clamp_min(0.05)
        s2 = torch.nn.functional.softplus(lw[1]).clamp_min(0.05)
        a = torch.nn.functional.softplus(lw[2])
        return torch.exp(-(d / s1) ** 2) + a * torch.exp(-d / s2)


class _WHist:
    """直方图权重：首桶固定 1，其余 softplus ≥ 0。"""

    n_params = len(D_EDGES) - 2

    def __init__(self, edges):
        self.edges = torch.tensor(edges, dtype=torch.float32)
        self.nb = len(edges) - 1

    def __call__(self, d, lw):
        dev = d.device
        if self.edges.device != dev:
            self.edges = self.edges.to(dev)
        wb = torch.cat([torch.ones(1, device=dev),
                        torch.nn.functional.softplus(lw)])
        bins = torch.clamp(torch.searchsorted(
            self.edges, d, right=True) - 1, 0, self.nb - 1)
        return wb[bins]


def r2_stats(pred, tgt):
    sst = ((tgt - tgt.mean(0)) ** 2).sum(0)
    sse = ((pred - tgt) ** 2).sum(0)
    return float(1 - sse.sum() / sst.sum()), \
        float(1 - sse[0] / sst[0]), float(1 - sse[1] / sst[1])


def fit_all(d, phi, idx, tgt, accel_scale, device):
    """拟合直方图 + 四种参数形式 + 两条基线，返回对比表与各曲线样本。"""
    tgt_t = torch.from_numpy(tgt.astype(np.float32)).to(device)
    d_t = torch.from_numpy(d.astype(np.float32)).to(device)
    phi_t = torch.from_numpy(phi.astype(np.float32)).to(device)
    idx_t = torch.from_numpy(idx.astype(np.int64)).to(device)
    scale_t = torch.tensor(accel_scale, device=device)

    def r2_of(w):
        with torch.no_grad():
            bias = torch.zeros(2, device=device)
            pred = _predict(w, idx_t, phi_t, scale_t, bias)
            return r2_stats(pred, tgt_t)

    rows = []
    # 基线 1：纯偏置（无邻居项）
    with torch.no_grad():
        bias0 = tgt_t.mean(0)
        r2n = r2_stats(bias0.unsqueeze(0).expand_as(tgt_t), tgt_t)
    rows.append(["bias_only", "bias=mean", r2n[0], r2n[1], r2n[2],
                 float(torch.sqrt(((bias0.unsqueeze(0).expand_as(tgt_t)
                                    - tgt_t) ** 2).mean()))])
    # 基线 2：σ=2.5 高斯（模型现状聚合）+ 偏置
    with torch.no_grad():
        bias_init = tgt_t.mean(0)
    bias = bias_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([bias], lr=0.05)
    w0 = torch.exp(-(d_t / 2.5) ** 2)
    for _ in range(400):
        opt.zero_grad()
        loss = ((_predict(w0, idx_t, phi_t, scale_t, bias) - tgt_t) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = _predict(w0, idx_t, phi_t, scale_t, bias)
        r2g = r2_stats(pred, tgt_t)
    rows.append(["gauss_fixed_s2.5", "s=2.5", r2g[0], r2g[1], r2g[2],
                 float(torch.sqrt(((pred - tgt_t) ** 2).mean()))])

    forms = [("gauss", _WGauss()), ("exp", _WExp()), ("cauchy", _WCauchy()),
             ("mix", _WMix())]
    param_curves = {}
    for name, wfn in forms:
        loss, lw, bias = _fit(wfn, d_t, idx_t, phi_t, tgt_t, scale_t,
                              6, 1500, 0.05, device)
        with torch.no_grad():
            pred = _predict(wfn(d_t, lw), idx_t, phi_t, scale_t, bias)
            r2 = r2_stats(pred, tgt_t)
            rmse = float(torch.sqrt(((pred - tgt_t) ** 2).mean()))
        rows.append([name, _describe(wfn, lw), r2[0], r2[1], r2[2], rmse])
        param_curves[name] = (wfn, lw.detach().clone())

    hist = _WHist(D_EDGES)
    loss, lw, bias = _fit(hist, d_t, idx_t, phi_t, tgt_t, scale_t,
                          8, 1500, 0.05, device)
    with torch.no_grad():
        pred = _predict(hist(d_t, lw), idx_t, phi_t, scale_t, bias)
        r2 = r2_stats(pred, tgt_t)
        rmse = float(torch.sqrt(((pred - tgt_t) ** 2).mean()))
    rows.append(["histogram14", "free per-bin", r2[0], r2[1], r2[2], rmse])
    w_hist = torch.cat([torch.ones(1, device=device),
                        torch.nn.functional.softplus(lw)]).cpu().numpy()
    return rows, w_hist, param_curves


def _describe(wfn, lw):
    with torch.no_grad():
        p = [float(x) for x in lw]
    if wfn.n_params == 1:
        s = float(torch.nn.functional.softplus(torch.tensor(p[0])).clamp_min(0.05))
        return f"s={s:.3f}"
    s1 = float(torch.nn.functional.softplus(torch.tensor(p[0])).clamp_min(0.05))
    s2 = float(torch.nn.functional.softplus(torch.tensor(p[1])).clamp_min(0.05))
    a = float(torch.nn.functional.softplus(torch.tensor(p[2])))
    return f"s1={s1:.3f},s2={s2:.3f},A={a:.3f}"


# ---------------- 画图 ----------------

def plot_dnn(out, dnn, a_long, a_lat, mabs, ml):
    panels = [("a_long residual", a_long, "$a_{long}$"),
              ("a_lat residual", a_lat, "$a_{lat}$"),
              ("model misfit |a_true-a_pred|", mabs, "misfit"),
              ("model misfit along heading", ml, "misfit long")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (name, v, lab) in zip(axes.flat, panels):
        bs = bin_stats(dnn, v, v, D_EDGES)
        dm = np.array([r[0] for r in bs]); mu = np.array([r[2] for r in bs])
        se = np.array([r[3] for r in bs]); n = np.array([r[1] for r in bs])
        ok = np.isfinite(mu)
        ax.errorbar(dm[ok], mu[ok], se[ok], fmt="o-", capsize=3)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("nearest-neighbor distance d_NN (m)")
        ax.set_ylabel(f"E[{lab} | d_NN] (m/s^2)")
        ax.set_title(name)
        for x, y, nn in zip(dm[ok], mu[ok], n[ok]):
            ax.annotate(f"{nn}", (x, y), fontsize=6, color="gray",
                        textcoords="offset points", xytext=(3, -8))
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_dnn.png", dpi=150)
    plt.close(fig)

    with open(out / "dnn_bins.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["d_mid", "n", "a_long_mean", "a_long_se",
                    "a_lat_mean", "a_lat_se", "misfit_abs_mean", "misfit_abs_se"])
        bl = bin_stats(dnn, a_long, a_lat, D_EDGES)
        bm = bin_stats(dnn, mabs, ml, D_EDGES)
        for r1, r2 in zip(bl, bm):
            w.writerow([f"{r1[0]:.2f}", r1[1],
                        f"{r1[2]:.4f}" if np.isfinite(r1[2]) else "nan",
                        f"{r1[3]:.4f}" if np.isfinite(r1[3]) else "nan",
                        f"{r1[4]:.4f}" if np.isfinite(r1[4]) else "nan",
                        f"{r1[5]:.4f}" if np.isfinite(r1[5]) else "nan",
                        f"{r2[2]:.4f}" if np.isfinite(r2[2]) else "nan",
                        f"{r2[3]:.4f}" if np.isfinite(r2[3]) else "nan"])


def plot_w_fit(out, w_hist, param_curves):
    dd = np.linspace(0.2, 40, 300)
    ddt = torch.from_numpy(dd.astype(np.float32))
    mids = [0.5 * (D_EDGES[b] + D_EDGES[b + 1]) for b in range(len(D_EDGES) - 1)]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.step(mids, w_hist / w_hist[0], where="mid", color="k",
            label="free histogram w(d)")
    ax.plot(dd, np.exp(-(dd / 2.5) ** 2), "b--", label="gauss s=2.5 (current)")
    styles = {"gauss": ("g-", "gauss fitted"), "exp": ("r-", "exp fitted"),
              "cauchy": ("m-", "cauchy fitted"), "mix": ("c-", "mix fitted")}
    for name, (st, lab) in styles.items():
        wfn, lw = param_curves[name]
        with torch.no_grad():
            wv = wfn(ddt, lw).numpy()
        ax.plot(dd, wv / wv[0], st, label=lab)
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.3)
    ax.set_xlabel("d (m)")
    ax.set_ylabel("normalized weight")
    ax.set_title("fitted interaction weight vs distance (v2)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_w_fit.png", dpi=150)
    plt.close(fig)


def plot_outlier(out, dcent, pull):
    fig, ax = plt.subplots(figsize=(8, 5))
    bs = bin_stats(dcent[dcent >= OUTLIER_BINS[0]], pull[dcent >= OUTLIER_BINS[0]],
                   pull[dcent >= OUTLIER_BINS[0]], OUTLIER_BINS)
    dm = np.array([r[0] for r in bs]); mu = np.array([r[2] for r in bs])
    se = np.array([r[3] for r in bs]); n = np.array([r[1] for r in bs])
    ok = np.isfinite(mu)
    ax.errorbar(dm[ok], mu[ok], se[ok], fmt="o-", capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("distance from flock centroid (m)")
    ax.set_ylabel("residual accel toward centroid (m/s^2)")
    ax.set_title("outlier pull (all flights pooled)")
    for x, y, nn in zip(dm[ok], mu[ok], n[ok]):
        ax.annotate(f"n={nn}", (x, y), fontsize=7,
                    textcoords="offset points", xytext=(4, 4))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_outlier_pull.png", dpi=150)
    plt.close(fig)

    with open(out / "outlier_pull.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dist_mid", "n", "pull_mean", "pull_se"])
        for r in bs:
            w.writerow([f"{r[0]:.2f}", r[1],
                        f"{r[2]:.4f}" if np.isfinite(r[2]) else "nan",
                        f"{r[3]:.4f}" if np.isfinite(r[3]) else "nan"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_base",
                    help="config + ckpt 来源（run_base stage2 的 f/alpha）")
    ap.add_argument("--ckpt", default="ckpt_stage0a.pt",
                    help="检查点文件名。默认 stage0a：teacher-forcing 单帧口径，"
                         "与残差统计一致；stage1/2 是 rollout 训练，真值状态下 "
                         "输出失配 10+ m/s²，不能用于本统计。")
    ap.add_argument("--split", type=Path,
                    default=SUB / "results" / "run_int_attn" / "split.json")
    ap.add_argument("--out", type=Path,
                    default=SUB / "results" / "interaction_form2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.run / "config.json")
    device = torch.device(args.device if torch.cuda.is_available()
                          and args.device == "cuda" else "cpu")
    ck = torch.load(args.run / args.ckpt, map_location="cpu",
                    weights_only=False)
    model = FlockModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    fids = json.loads(args.split.read_text())["train"]
    print(f"sigma={float(model.sigma().detach()):.3f} m, device={device}",
          flush=True)

    birds, pairs = [], []
    with torch.no_grad():
        for fid in fids:
            fd = load_flight(int(fid), cfg)
            use = frame_ok(fd, cfg)
            br, pr = collect_flight(fd, model, device, use)
            off = len(birds)
            birds.extend(br)
            pairs.extend([(x[0], x[1], x[2], x[3] + off) for x in pr])
            print(f"flight {fid} ({fd.condition}): {int(use.sum())} frames, "
                  f"{len(br)} bird-frames, {len(pr)} pairs", flush=True)
    print(f"total bird-frames={len(birds)}, pairs={len(pairs)}", flush=True)

    b = np.asarray(birds, dtype=np.float64)      # (M,8)
    dnn, a_long, a_lat = b[:, 0], b[:, 1], b[:, 2]
    ml, mlat, mabs = b[:, 3], b[:, 4], b[:, 5]
    dcent, pull = b[:, 6], b[:, 7]
    p = np.asarray(pairs, dtype=np.float64)      # (P,4)
    pd, phi = p[:, 0], p[:, 1:3]
    pfocal = p[:, 3].astype(np.int64)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "v2_data.npz", dnn=dnn, a_long=a_long, a_lat=a_lat,
             ml=ml, mlat=mlat, mabs=mabs, dcent=dcent, pull=pull,
             pd=pd, phi=phi, pfocal=pfocal)
    plot_dnn(args.out, dnn, a_long, a_lat, mabs, ml)
    plot_outlier(args.out, dcent, pull)
    print("A_DONE", flush=True)

    scale = float(model.cfg.model.accel_scale)
    rows, w_hist, param_curves = fit_all(pd, phi, pfocal,
                                         b[:, 1:3], scale, device)
    with open(args.out / "fit_compare.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["form", "params", "r2_total", "r2_long", "r2_lat", "rmse"])
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.5f}", f"{r[3]:.5f}",
                        f"{r[4]:.5f}", f"{r[5]:.4f}"])
    for r in rows:
        print(f"FIT {r[0]:>16s} {r[1]:>20s} r2={r[2]:+.5f} "
              f"(long {r[3]:+.5f}, lat {r[4]:+.5f}) rmse={r[5]:.4f}",
              flush=True)
    with open(args.out / "w_hist.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["d_lo", "d_hi", "w"])
        for bi in range(len(D_EDGES) - 1):
            w.writerow([D_EDGES[bi], D_EDGES[bi + 1], f"{w_hist[bi]:.4f}"])
    plot_w_fit(args.out, w_hist, param_curves)
    print("B_DONE", flush=True)


if __name__ == "__main__":
    main()
