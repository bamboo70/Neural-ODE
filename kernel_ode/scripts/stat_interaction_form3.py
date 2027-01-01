"""v3：纯数据交互核推断——完全不使用任何训练模型。

回答：数据本身支持的 conspecific 权重 w(d) 是什么形状？

  a_i = self(speed_i) + (1/N_i) Σ_j w(d_ij) · [a·r̂ + b·(Δv·r̂)r̂ + c·(Δv·t̂)t̂] + ε

三个方向基（r̂=指向邻居单位向量，t̂=其法向，Δv=v_j−v_i）：
  att   = r̂                     （与速度差无关的吸引/排斥）
  par   = (Δv·r̂) r̂             （连线方向速度差响应）
  perp  = (Δv·t̂) t̂             （横向速度差响应 = 对齐）
自项 = 8 个速度高斯鼓包 × v_i（沿速度方向），加 2 维截距（不罚）。
w(d) 两种参数化：
  (1) 自由直方图（14 桶 × 3 块 = 42 列）：岭回归 + 航班级 bootstrap 给出每桶 SE；
  (2) 参数形式 w(d;σ) ∈ {gauss, exp, cauchy}：σ 网格上线性解（给定 σ 即线性），
      验证集（split val 的 c 航班）选 (σ, λ)，bootstrap 重选 σ 得置信区间。
模型选择口径：每航班法方程先除以本航班行数，再对航班平均（航班等权）；
ridge λ 相对 trace(G)/C 取 10 的幂，截距列不罚。
R² 按行加权口径：SSE=Σ_f [n_f(cᵀGc−2cᵀh)+y2_f]，SST=Σy2−||Σsy||²/N。
主口径 = c 航班全帧（无天敌）；--pool 另跑 c + p 航班鹰远帧（pred_dist 中位
>100 m）作为稳健性对照，两套结果写两个目录。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import load_config  # noqa: E402
from data import DEFAULT_DATA, load_flight  # noqa: E402

D_EDGES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0,
           10.0, 15.0, 20.0, 30.0, 40.0]
NB = len(D_EDGES) - 1
D_MID = np.array([0.5 * (D_EDGES[b] + D_EDGES[b + 1]) for b in range(NB)])
SIGMA_GRID = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0,
              6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 30.0, 40.0]
LAM_POWERS = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0]
SELF_BUMPS = 8
V_MAX = 25.0
R_MAX = 40.0
PRED_FAR = 100.0
N_BOOT = 200
BLOCKS = ("att", "par", "perp")

C_HIST = NB * 3 + SELF_BUMPS + 1      # 42 + 8 + 1(截距)
C_SIG = 3 + SELF_BUMPS + 1            # 3 块 + 8 自项 + 1 截距
I_HIST = C_HIST - 1
I_SIG = C_SIG - 1


def _w_form(name, d, s):
    if name == "gauss":
        return np.exp(-(d / s) ** 2)
    if name == "exp":
        return np.exp(-d / s)
    if name == "cauchy":
        return 1.0 / (1.0 + (d / s) ** 2)
    raise ValueError(name)


def frame_ok(fd, cfg, pool):
    if fd.condition == "c":
        return np.ones(fd.n_frames, dtype=bool)
    if not pool:
        return np.zeros(fd.n_frames, dtype=bool)
    base = Path(cfg.data.data_dir) if cfg.data.data_dir else Path(DEFAULT_DATA)
    hits = list(base.glob(f"flight_{int(fd.flight):03d}_*.npz"))
    z = np.load(hits[0])
    pdm = np.nanmedian(z["pred_dist"], axis=1)
    return fd.falcon_ok & np.isfinite(pdm) & (pdm > PRED_FAR)


def _speed_bumps(speed):
    """(nn,8)：[0,V_MAX] 上均匀节点高斯鼓包，s>V_MAX 全 0。"""
    h = V_MAX / SELF_BUMPS
    centers = h * np.arange(1, SELF_BUMPS + 1)
    z = (speed[:, None] - centers) / h
    return np.exp(-0.5 * z * z) * (speed[:, None] <= V_MAX)


def collect_flight(fd, cfg, pool):
    """单航班统计（法方程已按行数归一）。

    返回 dict: n_rows, sy, y2, bin_pairs,
              G_hist, h_hist, G_sig{(form,s)}, h_sig{(form,s)}。
    """
    ks = np.flatnonzero(frame_ok(fd, cfg, pool))
    if len(ks) == 0:
        return None
    obs = (fd.observed[ks] & fd.accel_mask[ks]
           & np.isfinite(fd.vel[ks]).all(-1)
           & np.isfinite(fd.pos[ks]).all(-1))

    Gf = np.zeros((C_HIST, C_HIST), dtype=np.float64)
    hf = np.zeros((C_HIST, 2), dtype=np.float64)
    Gs = {(f, s): np.zeros((C_SIG, C_SIG), dtype=np.float64)
          for f in ("gauss", "exp", "cauchy") for s in SIGMA_GRID}
    hs = {k: np.zeros((C_SIG, 2), dtype=np.float64) for k in Gs}
    n_rows = 0
    sy = np.zeros(2, dtype=np.float64)
    y2 = 0.0
    bin_pairs = np.zeros(NB, dtype=np.int64)

    for t in ks:
        m = obs[t]
        idx = np.flatnonzero(m)
        nn = len(idx)
        if nn < 2:
            continue
        p = fd.pos[t, idx].astype(np.float64)
        v = fd.vel[t, idx].astype(np.float64)
        dx = p[None, :, :] - p[:, None, :]
        d = np.hypot(dx[..., 0], dx[..., 1])
        ok = np.isfinite(d) & (d > 1e-9) & (d < R_MAX)
        np.fill_diagonal(ok, False)
        d = np.where(ok, d, 0.0)
        rhat = np.where(ok[..., None], dx / np.maximum(d, 1e-9)[..., None], 0.0)
        that = np.stack([-rhat[..., 1], rhat[..., 0]], axis=-1)
        du = v[None, :, :] - v[:, None, :]
        par = (du * rhat).sum(-1)
        perp = (du * that).sum(-1)
        blocks = np.stack([rhat, rhat * par[..., None],
                           that * perp[..., None]], axis=-1)   # (nn,nn,2,3)
        bins = np.clip(np.searchsorted(D_EDGES, d, side="right") - 1, 0, NB - 1)

        A = np.zeros((nn, NB, 2, 3), dtype=np.float64)
        for b in range(NB):
            mb = ok & (bins == b)
            cnt = int(mb.sum())
            bin_pairs[b] += cnt
            if cnt:
                A[:, b] = np.einsum("ij,ijvk->ivk",
                                    mb.astype(np.float64), blocks)
        N_i = ok.sum(1)
        Ninv = np.where(N_i > 0, 1.0 / np.maximum(N_i, 1), 0.0)

        Y = fd.accel[t, idx].astype(np.float64)      # (nn,2)
        sy += Y.sum(0)
        y2 += float((Y * Y).sum())
        s = np.linalg.norm(v, axis=-1)
        B = _speed_bumps(s)                          # (nn,8)
        X_self = B[..., None] * v[:, None, :]        # (nn,8,2)
        one = np.ones((nn, 1, 2), dtype=np.float64)

        X_int = A.reshape(nn, NB * 3, 2) * Ninv[:, None, None]
        X_hist = np.concatenate([X_int, X_self, one], axis=1)   # (nn,C_HIST,2)
        Gf += np.einsum("icp,icq->pq", X_hist, X_hist)
        hf += np.einsum("icp,ic->p", X_hist, Y)

        for f in ("gauss", "exp", "cauchy"):
            for sg in SIGMA_GRID:
                wv = _w_form(f, D_MID, sg)           # (NB,)
                X_int_s = (A * wv[None, :, None, None]).sum(1) \
                    * Ninv[:, None, None]            # (nn,3,2)
                X_s = np.concatenate([X_int_s, X_self, one], axis=1)
                Gs[(f, sg)] += np.einsum("icp,icq->pq", X_s, X_s)
                hs[(f, sg)] += np.einsum("icp,ic->p", X_s, Y)
        n_rows += nn

    if n_rows == 0:
        return None
    Gf /= n_rows
    hf /= n_rows
    for k in Gs:
        Gs[k] /= n_rows
        hs[k] /= n_rows
    return {"n_rows": n_rows, "sy": sy, "y2": y2, "bin_pairs": bin_pairs,
            "G_hist": Gf, "h_hist": hf, "G_sig": Gs, "h_sig": hs}


def collect_set(fids, cfg, pool, tag):
    recs = {}
    for fid in fids:
        fd = load_flight(int(fid), cfg)
        r = collect_flight(fd, cfg, pool)
        if r is None:
            print(f"  {tag} flight {fid} ({fd.condition}): skipped", flush=True)
            continue
        recs[int(fid)] = r
        print(f"  {tag} flight {fid} ({fd.condition}): rows={r['n_rows']} "
              f"pairs={int(r['bin_pairs'].sum())}", flush=True)
    return recs


def _solve(G, h, lam, icol):
    A = G + lam * np.eye(G.shape[0])
    A[icol, icol] -= lam
    try:
        return np.linalg.solve(A, h)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, h, rcond=None)[0]


def _r2(recs, coef, key=None, n_hist=True):
    """行加权 R² 与 RMSE。key=None → 直方图列；否则 (form,σ) 的 G_sig。"""
    sse = 0.0
    n = 0
    for r in recs.values():
        if n_hist:
            G, h = r["G_hist"], r["h_hist"]
        else:
            G, h = r["G_sig"][key], r["h_sig"][key]
        nr = r["n_rows"]
        sse += nr * (float(np.trace(coef.T @ G @ coef))
                     - 2.0 * float(np.trace(coef.T @ h))) + r["y2"]
        n += nr
    sy_tot = np.zeros(2)
    y2_tot = 0.0
    for r in recs.values():
        sy_tot += r["sy"]
        y2_tot += r["y2"]
    sst = y2_tot - float((sy_tot * sy_tot).sum()) / n
    r2 = 1.0 - sse / sst
    rmse = float(np.sqrt(sse / n))
    return r2, rmse


def _mean_sys(recs, key=None, n_hist=True):
    """航班等权平均法方程（每航班已按行数归一）。"""
    C = C_HIST if n_hist else C_SIG
    Gt = np.zeros((C, C))
    ht = np.zeros((C, 2))
    for r in recs.values():
        if n_hist:
            Gt += r["G_hist"]
            ht += r["h_hist"]
        else:
            Gt += r["G_sig"][key]
            ht += r["h_sig"][key]
    Gt /= len(recs)
    ht /= len(recs)
    return Gt, ht


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_base",
                    help="config 来源（data_dir / accel_window）")
    ap.add_argument("--split", type=Path,
                    default=SUB / "results" / "run_int_attn" / "split.json")
    ap.add_argument("--out-base", type=Path,
                    default=SUB / "results" / "interaction_form3")
    args = ap.parse_args()

    cfg = load_config(args.run / "config.json")
    split = json.loads(args.split.read_text())
    train_fids = [int(f) for f in split["train"]]
    val_fids = [int(f) for f in split["val"]]

    for pool, suffix in ((False, ""), (True, "_pool")):
        out = Path(str(args.out_base) + suffix)
        out.mkdir(parents=True, exist_ok=True)
        tag = "c+p far-falcon" if pool else "c only"
        print(f"=== 口径: {tag} -> {out}", flush=True)
        tr = collect_set(train_fids, cfg, pool, "train")
        va = collect_set(val_fids, cfg, pool, "val")
        if not tr or not va:
            print("train/val 无数据，跳过", flush=True)
            continue
        bin_pairs = sum((r["bin_pairs"] for r in tr.values()),
                        np.zeros(NB, dtype=np.int64))
        print(f"train flights={len(tr)} val flights={len(va)} "
              f"bin pairs={bin_pairs.astype(int).tolist()}", flush=True)

        # ---- 直方图：λ 网格选 val ----
        Gt, ht = _mean_sys(tr, n_hist=True)
        scale_h = float(np.trace(Gt) / C_HIST)
        best_hist = None
        for p in LAM_POWERS:
            lam = scale_h * (10.0 ** p)
            coef = _solve(Gt, ht, lam, I_HIST)
            r2t, rmt = _r2(tr, coef, n_hist=True)
            r2v, rmv = _r2(va, coef, n_hist=True)
            print(f"  hist lam=1e{p:+.0f} train_r2={r2t:+.5f} "
                  f"val_r2={r2v:+.5f} val_rmse={rmv:.4f}", flush=True)
            if best_hist is None or r2v > best_hist[1]:
                best_hist = ((p, lam, r2t, r2v, rmv, coef), r2v)
        (p_h, lam_h, r2t_h, r2v_h, rmv_h, coef_hist), _ = best_hist

        # ---- 参数形式：(form, σ, λ) 网格选 val ----
        scale_s = float(np.trace(_mean_sys(tr, key=("gauss", 2.5),
                                           n_hist=False)[0]) / C_SIG)
        rows, sigma_path = [], {f: [] for f in ("gauss", "exp", "cauchy")}
        best = {}
        for f in ("gauss", "exp", "cauchy"):
            for sg in SIGMA_GRID:
                Gf, hf = _mean_sys(tr, key=(f, sg), n_hist=False)
                best_v = -np.inf
                for p in LAM_POWERS:
                    lam = scale_s * (10.0 ** p)
                    coef = _solve(Gf, hf, lam, I_SIG)
                    r2v, rmv = _r2(va, coef, key=(f, sg), n_hist=False)
                    if r2v > best_v:
                        best_v, rec = r2v, (p, lam, coef)
                sigma_path[f].append((sg, best_v))
                if f not in best or best_v > best[f][1]:
                    best[f] = (sg, rec, best_v)
            sgb, (p_b, lam_b, coef_b), r2b = best[f]
            r2t_b, _ = _r2(tr, coef_b, key=(f, sgb), n_hist=False)
            rows.append([f, f"{sgb:.3f}", f"{p_b:+.0f}", f"{r2t_b:+.6f}",
                         f"{r2b:+.6f}"])
            print(f"  {f}: sigma*={sgb} lam=1e{p_b:+.0f} train_r2={r2t_b:+.5f} "
                  f"val_r2={r2b:+.5f}", flush=True)
        rows.append(["histogram14", "free", f"{p_h:+.0f}", f"{r2t_h:+.6f}",
                     f"{r2v_h:+.6f}"])

        # ---- bootstrap：直方图每桶 SE + 参数 σ* 分布（λ 固定为 val 选出的） ----
        rng = np.random.default_rng(0)
        fids = sorted(tr.keys())
        L = len(fids)
        coefs_hist = np.zeros((N_BOOT, C_HIST, 2))
        sig_boot = {f: np.zeros(N_BOOT) for f in ("gauss", "exp", "cauchy")}
        for b in range(N_BOOT):
            pick = rng.integers(0, L, size=L)
            Gt = np.zeros((C_HIST, C_HIST))
            ht = np.zeros((C_HIST, 2))
            for i in pick:
                Gt += tr[fids[i]]["G_hist"]
                ht += tr[fids[i]]["h_hist"]
            coefs_hist[b] = _solve(Gt / L, ht / L, lam_h, I_HIST)
            for f in ("gauss", "exp", "cauchy"):
                lam_f = best[f][1][1]
                best_v = -np.inf
                for sg in SIGMA_GRID:
                    Gs = np.zeros((C_SIG, C_SIG))
                    hs = np.zeros((C_SIG, 2))
                    for i in pick:
                        Gs += tr[fids[i]]["G_sig"][(f, sg)]
                        hs += tr[fids[i]]["h_sig"][(f, sg)]
                    r2v, _ = _r2(tr, _solve(Gs / L, hs / L, lam_f, I_SIG),
                                 key=(f, sg), n_hist=False)
                    if r2v > best_v:
                        best_v, sgb = r2v, sg
                sig_boot[f][b] = sgb

        coef_m = coefs_hist.mean(0)
        coef_se = coefs_hist.std(0)
        wprof = []
        for b in range(NB):
            c = coef_m[b * 3:(b + 1) * 3]            # (3,2)
            se = coef_se[b * 3:(b + 1) * 3]
            norm = float(np.linalg.norm(c))
            norm_se = float(np.linalg.norm(se))
            wprof.append((D_EDGES[b], D_EDGES[b + 1], D_MID[b], int(bin_pairs[b]),
                          c, se, norm, norm_se))

        # ---- CSV / 图 ----
        with open(out / "sigma_path.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["form", "sigma", "val_r2"])
            for f in sigma_path:
                for sg, r2v in sigma_path[f]:
                    w.writerow([f, f"{sg:.3f}", f"{r2v:.6f}"])

        with open(out / "fit_compare3.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["form", "sigma", "lam_pow", "train_r2", "val_r2"])
            for r in rows:
                w.writerow(r)

        with open(out / "w_profile.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["d_lo", "d_hi", "d_mid", "n_pairs",
                        "att_x", "att_y", "par_x", "par_y", "perp_x", "perp_y",
                        "norm", "norm_se"])
            for (lo, hi, mid, n, c, se, norm, norm_se) in wprof:
                w.writerow([f"{lo:.1f}", f"{hi:.1f}", f"{mid:.2f}", n,
                            f"{c[0, 0]:.4f}", f"{c[0, 1]:.4f}",
                            f"{c[1, 0]:.4f}", f"{c[1, 1]:.4f}",
                            f"{c[2, 0]:.4f}", f"{c[2, 1]:.4f}",
                            f"{norm:.4f}", f"{norm_se:.4f}"])

        with open(out / "sigma_boot.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["form", "sigma_p05", "sigma_p50", "sigma_p95"])
            for f in sig_boot:
                arr = sig_boot[f]
                w.writerow([f, f"{np.percentile(arr, 5):.3f}",
                            f"{np.percentile(arr, 50):.3f}",
                            f"{np.percentile(arr, 95):.3f}"])

        np.savez(out / "v3_fit.npz",
                 coef_hist=coef_hist, coefs_hist=coefs_hist,
                 sig_boot_gauss=sig_boot["gauss"],
                 sig_boot_exp=sig_boot["exp"],
                 sig_boot_cauchy=sig_boot["cauchy"],
                 d_mid=D_MID, bin_pairs=bin_pairs)

        fig, ax = plt.subplots(figsize=(9, 6))
        for f, st in (("gauss", "g-"), ("exp", "r-"), ("cauchy", "m-")):
            xs = [x[0] for x in sigma_path[f]]
            ys = [x[1] for x in sigma_path[f]]
            ax.plot(xs, ys, st, label=f)
            ax.axvline(best[f][0], color=st[0], ls=":", lw=1)
        ax.axhline(r2v_h, color="k", ls="--", lw=1, label="histogram14 (val)")
        ax.set_xscale("log")
        ax.set_xlabel("sigma (m)")
        ax.set_ylabel("val R2")
        ax.set_title(f"kernel scale path (data-driven, {tag})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_sigma_path.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 6))
        mids = np.array([w[2] for w in wprof])
        norms = np.array([w[6] for w in wprof])
        nse = np.array([w[7] for w in wprof])
        nmax = np.maximum(norms.max(), 1e-12)
        ax.errorbar(mids, norms / nmax, nse / nmax, fmt="ko-", capsize=3,
                    label="free histogram (norm)")
        dd = np.linspace(0.2, 40, 300)
        for f, st, lab in (("gauss", "b--", "gauss s=2.5 (current)"),
                           ("exp", "r-", f"exp s={best['exp'][0]:.1f} (fitted)"),
                           ("cauchy", "m-",
                            f"cauchy s={best['cauchy'][0]:.1f} (fitted)")):
            s = 2.5 if f == "gauss" else best[f][0]
            wv = _w_form(f, dd, s)
            ax.plot(dd, wv / wv[0], st, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("d (m)")
        ax.set_ylabel("normalized weight")
        ax.set_title(f"data-driven kernel envelope vs distance ({tag})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_profile.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for k, (ax, blk) in enumerate(zip(axes, BLOCKS)):
            cx = np.array([w[4][k, 0] for w in wprof])
            cy = np.array([w[4][k, 1] for w in wprof])
            sx = np.array([w[5][k, 0] for w in wprof])
            sy = np.array([w[5][k, 1] for w in wprof])
            ax.errorbar(mids, cx, sx, fmt="o-", capsize=3, label="x")
            ax.errorbar(mids, cy, sy, fmt="s-", capsize=3, label="y")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xscale("log")
            ax.set_xlabel("d (m)")
            ax.set_ylabel("coef")
            ax.set_title(f"block {blk}")
            ax.legend()
            ax.grid(alpha=0.3)
        fig.suptitle(f"per-block coefficient profile ({tag})")
        fig.tight_layout()
        fig.savefig(out / "fig_w_coef.png", dpi=150)
        plt.close(fig)
        print(f"DONE {out}", flush=True)


if __name__ == "__main__":
    main()
