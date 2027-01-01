"""v4：权重形式选择——粗桶 + 按加速度 RMS 加权 + 远邻显著性检验。

v3 的帧级噪声（RMSE≈6.6 m/s²）盖过交互信号（≈0.6 m/s²），14 桶自由直方图
在 val 选出的大正则下系数全零，σ 网格全平局。v4 用两个手段提升统计功效：
  (1) 粗桶：14 桶 → 4 桶（0–2.5 / 2.5–5 / 5–10 / 10–40 m），交互参数 42→12，
      SE 显著下降，"远邻影响是否为零"成为数据有能力回答的问题；
  (2) 帧加权：每帧权重 = clip(该帧加速度 RMS, 0.1, 30)——有响应的帧（转弯、
      避让）交互信号强，平稳巡航帧几乎只贡献噪声，加权提高信噪比。
每套法方程同时按无权重（对照）与加权两口径累加；λ 取两档固定值
（1e-8 与 1e-2 × trace/C）看形状与稳定性（不再做 val 选择，v3 已证 val 最优
即压平）；200 次航班级 bootstrap 给出每桶每块系数 SE 与"远邻（5–40 m）
联合系数"的 z 值。
预先判据（加权粗桶）：远邻任一块 |z|≥2 且无权重口径同向 → 慢衰减；
仅近邻（<5 m）显著 → 陡衰减（σ≈2.5 量级）成立；全不显著 → 不可识别。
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
COARSE_EDGES = [0.0, 2.5, 5.0, 10.0, 40.0]
NC = len(COARSE_EDGES) - 1
C_MID = np.array([0.5 * (COARSE_EDGES[b] + COARSE_EDGES[b + 1])
                  for b in range(NC)])
SELF_BUMPS = 8
V_MAX = 25.0
R_MAX = 40.0
PRED_FAR = 100.0
N_BOOT = 200
W_MIN, W_MAX = 0.1, 30.0
BLOCKS = ("att", "par", "perp")
FAR_BINS = [8, 9, 10, 11, 12, 13]      # 5–40 m 的 14 桶索引

C_HIST = NB * 3 + SELF_BUMPS + 1       # 42 + 8 + 1
C_COARSE = NC * 3 + SELF_BUMPS + 1     # 12 + 8 + 1
I_HIST = C_HIST - 1
I_COARSE = C_COARSE - 1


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
    h = V_MAX / SELF_BUMPS
    centers = h * np.arange(1, SELF_BUMPS + 1)
    z = (speed[:, None] - centers) / h
    return np.exp(-0.5 * z * z) * (speed[:, None] <= V_MAX)


def _accum(X, Y, G, h, w=None):
    """X (M,C,2), Y (M,2) → G += Σ w_i X⊗X, h += Σ w_i X·Y（分量并行）。"""
    Xr = X.transpose(0, 2, 1).reshape(-1, X.shape[1])   # (2M, C)
    Yr = Y.reshape(-1)                                  # (2M,)
    if w is None:
        G += Xr.T @ Xr
        h += Xr.T @ Yr
    else:
        wr = np.repeat(w, 2)
        G += Xr.T @ (wr[:, None] * Xr)
        h += Xr.T @ (wr * Yr)


def collect_flight(fd, cfg, pool):
    """单航班统计，返回无权重/加权两口径 × 14 桶/粗桶四套法方程。"""
    ks = np.flatnonzero(frame_ok(fd, cfg, pool))
    if len(ks) == 0:
        return None
    obs = (fd.observed[ks] & fd.accel_mask[ks]
           & np.isfinite(fd.vel[ks]).all(-1)
           & np.isfinite(fd.pos[ks]).all(-1))

    Gf = np.zeros((C_HIST, C_HIST), dtype=np.float64)
    hf = np.zeros(C_HIST, dtype=np.float64)
    Gc = np.zeros((C_COARSE, C_COARSE), dtype=np.float64)
    hc = np.zeros(C_COARSE, dtype=np.float64)
    Gfw = np.zeros((C_HIST, C_HIST), dtype=np.float64)
    hfw = np.zeros(C_HIST, dtype=np.float64)
    Gcw = np.zeros((C_COARSE, C_COARSE), dtype=np.float64)
    hcw = np.zeros(C_COARSE, dtype=np.float64)
    n = 0.0
    sy = np.zeros(2, dtype=np.float64)
    y2 = 0.0
    nw = 0.0
    syw = np.zeros(2, dtype=np.float64)
    y2w = 0.0
    bin_pairs = np.zeros(NB, dtype=np.int64)
    bin_pairs_w = np.zeros(NB, dtype=np.float64)
    bin_pairs_c = np.zeros(NC, dtype=np.int64)
    bin_pairs_cw = np.zeros(NC, dtype=np.float64)

    for pos, t in enumerate(ks):
        m = obs[pos]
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
        bins_c = np.clip(np.searchsorted(COARSE_EDGES, d,
                                         side="right") - 1, 0, NC - 1)

        A = np.zeros((nn, NB, 2, 3), dtype=np.float64)
        Ac = np.zeros((nn, NC, 2, 3), dtype=np.float64)
        for b in range(NB):
            mb = ok & (bins == b)
            cnt = int(mb.sum())
            bin_pairs[b] += cnt
            if cnt:
                A[:, b] = np.einsum("ij,ijvk->ivk",
                                    mb.astype(np.float64), blocks)
        for b in range(NC):
            mb = ok & (bins_c == b)
            cnt = int(mb.sum())
            bin_pairs_c[b] += cnt
            if cnt:
                Ac[:, b] = np.einsum("ij,ijvk->ivk",
                                     mb.astype(np.float64), blocks)
        N_i = ok.sum(1)
        Ninv = np.where(N_i > 0, 1.0 / np.maximum(N_i, 1), 0.0)

        Y = fd.accel[t, idx].astype(np.float64)      # (nn,2)
        w_t = float(np.sqrt(np.mean(Y * Y)))
        w_t = min(max(w_t, W_MIN), W_MAX)

        sy += Y.sum(0)
        y2 += float((Y * Y).sum())
        syw += w_t * Y.sum(0)
        y2w += w_t * float((Y * Y).sum())
        s = np.linalg.norm(v, axis=-1)
        B = _speed_bumps(s)                          # (nn,8)
        X_self = B[..., None] * v[:, None, :]        # (nn,8,2)
        one = np.ones((nn, 1, 2), dtype=np.float64)

        X_int = A.transpose(0, 1, 3, 2).reshape(nn, NB * 3, 2) \
            * Ninv[:, None, None]
        X_hist = np.concatenate([X_int, X_self, one], axis=1)   # (nn,51,2)
        _accum(X_hist, Y, Gf, hf)
        _accum(X_hist, Y, Gfw, hfw, np.full(nn, w_t))

        X_intc = Ac.transpose(0, 1, 3, 2).reshape(nn, NC * 3, 2) \
            * Ninv[:, None, None]
        X_coarse = np.concatenate([X_intc, X_self, one], axis=1)  # (nn,21,2)
        _accum(X_coarse, Y, Gc, hc)
        _accum(X_coarse, Y, Gcw, hcw, np.full(nn, w_t))

        n += nn
        nw += w_t * nn
        for b in range(NB):
            bin_pairs_w[b] += w_t * int((ok & (bins == b)).sum())
        for b in range(NC):
            bin_pairs_cw[b] += w_t * int((ok & (bins_c == b)).sum())

    if n == 0:
        return None
    for G, h, tot in ((Gf, hf, n), (Gc, hc, n),
                      (Gfw, hfw, nw), (Gcw, hcw, nw)):
        G /= tot
        h /= tot
    return {"n": n, "sy": sy, "y2": y2, "bin_pairs": bin_pairs,
            "bin_pairs_c": bin_pairs_c,
            "G_h": Gf, "h_h": hf, "G_c": Gc, "h_c": hc,
            "nw": nw, "syw": syw, "y2w": y2w, "bin_pairs_w": bin_pairs_w,
            "bin_pairs_cw": bin_pairs_cw,
            "G_hw": Gfw, "h_hw": hfw, "G_cw": Gcw, "h_cw": hcw}


def collect_set(fids, cfg, pool, tag):
    recs = {}
    for fid in fids:
        fd = load_flight(int(fid), cfg)
        r = collect_flight(fd, cfg, pool)
        if r is None:
            print(f"  {tag} flight {fid} ({fd.condition}): skipped", flush=True)
            continue
        recs[int(fid)] = r
        print(f"  {tag} flight {fid} ({fd.condition}): rows={r['n']:.0f} "
              f"wrows={r['nw']:.0f} pairs={int(r['bin_pairs'].sum())}",
              flush=True)
    return recs


def _solve(G, h, lam, icol):
    A = G + lam * np.eye(G.shape[0])
    A[icol, icol] -= lam
    try:
        return np.linalg.solve(A, h)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, h, rcond=None)[0]


def _r2(recs, coef, gk, hk, nk, syk, y2k):
    sse = 0.0
    n = 0.0
    for r in recs.values():
        sse += r[nk] * (float(coef @ r[gk] @ coef)
                        - 2.0 * float(coef @ r[hk])) + r[y2k]
        n += r[nk]
    sy_tot = np.zeros(2)
    y2_tot = 0.0
    for r in recs.values():
        sy_tot += r[syk]
        y2_tot += r[y2k]
    sst = y2_tot - float((sy_tot * sy_tot).sum()) / n
    return 1.0 - sse / sst, float(np.sqrt(sse / n))


def _mean_sys(recs, gk, hk):
    C = recs[next(iter(recs))][gk].shape[0]
    Gt = np.zeros((C, C))
    ht = np.zeros(C)
    for r in recs.values():
        Gt += r[gk]
        ht += r[hk]
    Gt /= len(recs)
    ht /= len(recs)
    return Gt, ht


COMBOS = [
    ("hist_p", "G_h", "h_h", "n", "sy", "y2", C_HIST, I_HIST),
    ("hist_w", "G_hw", "h_hw", "nw", "syw", "y2w", C_HIST, I_HIST),
    ("coarse_p", "G_c", "h_c", "n", "sy", "y2", C_COARSE, I_COARSE),
    ("coarse_w", "G_cw", "h_cw", "nw", "syw", "y2w", C_COARSE, I_COARSE),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_base")
    ap.add_argument("--split", type=Path,
                    default=SUB / "results" / "run_int_attn" / "split.json")
    ap.add_argument("--out-base", type=Path,
                    default=SUB / "results" / "interaction_form4")
    args = ap.parse_args()

    cfg = load_config(args.run / "config.json")
    split = json.loads(args.split.read_text())
    train_fids = [int(f) for f in split["train"]]
    val_fids = [int(f) for f in split["val"]]

    for pool, suffix in ((False, ""), (True, "_pool")):
        out = Path(str(args.out_base) + suffix)
        out.mkdir(parents=True, exist_ok=True)
        tag = "c+p far-falcon" if pool else "c only"
        print(f"=== {tag} -> {out}", flush=True)
        tr = collect_set(train_fids, cfg, pool, "train")
        va = collect_set(val_fids, cfg, pool, "val")
        if not tr or not va:
            print("train/val 无数据，跳过", flush=True)
            continue

        # ---- 固定两档 λ：1e-8（看形状）与 1e-2（看稳定性） ----
        fits = {}
        for lam_pow in (-8.0, -2.0):
            print(f"-- lam_pow={lam_pow:+.0f} --", flush=True)
            for name, gk, hk, nk, syk, y2k, C, icol in COMBOS:
                Gt, ht = _mean_sys(tr, gk, hk)
                lam = float(np.trace(Gt) / C) * (10.0 ** lam_pow)
                coef = _solve(Gt, ht, lam, icol)
                r2t, rmt = _r2(tr, coef, gk, hk, nk, syk, y2k)
                r2v, rmv = _r2(va, coef, gk, hk, nk, syk, y2k)
                fits[(name, lam_pow)] = (lam, coef, r2t, r2v)
                print(f"  {name}: train_r2={r2t:+.5f} val_r2={r2v:+.5f} "
                      f"val_rmse={rmv:.4f}", flush=True)

        # ---- bootstrap（λ=1e-8 档，航班级重采样） ----
        rng = np.random.default_rng(0)
        fids = sorted(tr.keys())
        L = len(fids)
        boots = {"hist_p": np.zeros((N_BOOT, C_HIST)),
                 "hist_w": np.zeros((N_BOOT, C_HIST)),
                 "coarse_p": np.zeros((N_BOOT, C_COARSE)),
                 "coarse_w": np.zeros((N_BOOT, C_COARSE))}
        for b in range(N_BOOT):
            pick = rng.integers(0, L, size=L)
            for name, gk, hk, nk, syk, y2k, C, icol in COMBOS:
                Gt = np.zeros((C, C))
                ht = np.zeros(C)
                for i in pick:
                    Gt += tr[fids[i]][gk]
                    ht += tr[fids[i]][hk]
                lam = fits[(name, -8.0)][0]
                boots[name][b] = _solve(Gt / L, ht / L, lam, icol)

        def mse(arr):
            return arr.mean(0), arr.std(0)

        cm_p, cs_p = mse(boots["coarse_p"])
        cm_w, cs_w = mse(boots["coarse_w"])
        hm_w, hs_w = mse(boots["hist_w"])
        hm_p, hs_p = mse(boots["hist_p"])

        # ---- 远邻联合检验（粗桶：5–10 + 10–40 两桶系数之和） ----
        far_rows = []
        print("VERDICT:", flush=True)
        any_sig = False
        for k, blk in enumerate(BLOCKS):
            fp = boots["coarse_p"][:, 2 * 3 + k] + boots["coarse_p"][:, 3 * 3 + k]
            fw = boots["coarse_w"][:, 2 * 3 + k] + boots["coarse_w"][:, 3 * 3 + k]
            nw = boots["coarse_w"][:, 0 * 3 + k] + boots["coarse_w"][:, 1 * 3 + k]
            hp = boots["hist_p"][:, np.array(FAR_BINS) * 3 + k].sum(1)
            hw = boots["hist_w"][:, np.array(FAR_BINS) * 3 + k].sum(1)
            z_fp = fp.mean() / max(fp.std(), 1e-12)
            z_fw = fw.mean() / max(fw.std(), 1e-12)
            z_nw = nw.mean() / max(nw.std(), 1e-12)
            z_hp = hp.mean() / max(hp.std(), 1e-12)
            z_hw = hw.mean() / max(hw.std(), 1e-12)
            sig = abs(z_fw) >= 2.0 and abs(z_fp) >= 2.0 \
                and np.sign(z_fw) == np.sign(z_fp)
            any_sig |= sig
            print(f"  {blk}: far_w z={z_fw:+.2f} far_p z={z_fp:+.2f} "
                  f"near_w z={z_nw:+.2f} hist_far_w z={z_hw:+.2f} "
                  f"hist_far_p z={z_hp:+.2f} -> {'SIGNIFICANT' if sig else 'ns'}",
                  flush=True)
            far_rows.append([blk, f"{fp.mean():.4f}", f"{fp.std():.4f}",
                             f"{z_fp:+.3f}", f"{fw.mean():.4f}",
                             f"{fw.std():.4f}", f"{z_fw:+.3f}",
                             f"{nw.mean():.4f}", f"{z_nw:+.3f}",
                             f"{z_hw:+.3f}", f"{z_hp:+.3f}", "sig" if sig else "ns"])
        print(f"CONCLUSION: far-neighbor significant={any_sig} "
              f"(慢衰减{'支持' if any_sig else '不支持，近邻？看 coarse w 前两桶'})",
              flush=True)

        # ---- CSV ----
        with open(out / "far_test.csv", "w", newline="") as fh:
            wcsv = csv.writer(fh)
            wcsv.writerow(["block", "far_p_mean", "far_p_se", "far_p_z",
                           "far_w_mean", "far_w_se", "far_w_z",
                           "near_w_mean", "near_w_z",
                           "hist_far_w_z", "hist_far_p_z", "verdict"])
            for row in far_rows:
                wcsv.writerow(row)

        with open(out / "coarse_profile.csv", "w", newline="") as fh:
            wcsv = csv.writer(fh)
            hdr = ["d_lo", "d_hi", "d_mid", "n_pairs", "n_wpairs"]
            for blk in BLOCKS:
                hdr += [f"{blk}_p", f"{blk}_p_se", f"{blk}_p_z",
                        f"{blk}_w", f"{blk}_w_se", f"{blk}_w_z"]
            wcsv.writerow(hdr)
            bp = sum((r["bin_pairs_c"] for r in tr.values()),
                     np.zeros(NC, dtype=np.int64))
            bpw = sum((r["bin_pairs_cw"] for r in tr.values()),
                      np.zeros(NC, dtype=np.float64))
            for b in range(NC):
                row = [f"{COARSE_EDGES[b]:.1f}", f"{COARSE_EDGES[b + 1]:.1f}",
                       f"{C_MID[b]:.2f}", int(bp[b]), f"{bpw[b]:.0f}"]
                for k in range(3):
                    i = b * 3 + k
                    row += [f"{cm_p[i]:.4f}", f"{cs_p[i]:.4f}",
                            f"{cm_p[i] / max(cs_p[i], 1e-12):+.2f}",
                            f"{cm_w[i]:.4f}", f"{cs_w[i]:.4f}",
                            f"{cm_w[i] / max(cs_w[i], 1e-12):+.2f}"]
                wcsv.writerow(row)

        with open(out / "w_profile_w.csv", "w", newline="") as fh:
            wcsv = csv.writer(fh)
            hdr = ["d_lo", "d_hi", "d_mid", "n_pairs", "n_wpairs"]
            for blk in BLOCKS:
                hdr += [f"{blk}_p", f"{blk}_p_se", f"{blk}_w", f"{blk}_w_se"]
            hdr += ["norm_p", "norm_p_se", "norm_w", "norm_w_se"]
            wcsv.writerow(hdr)
            bp = sum((r["bin_pairs"] for r in tr.values()),
                     np.zeros(NB, dtype=np.int64))
            bpw = sum((r["bin_pairs_w"] for r in tr.values()),
                      np.zeros(NB, dtype=np.float64))
            for b in range(NB):
                row = [f"{D_EDGES[b]:.1f}", f"{D_EDGES[b + 1]:.1f}",
                       f"{D_MID[b]:.2f}", int(bp[b]), f"{bpw[b]:.0f}"]
                for k in range(3):
                    i = b * 3 + k
                    row += [f"{hm_p[i]:.4f}", f"{hs_p[i]:.4f}",
                            f"{hm_w[i]:.4f}", f"{hs_w[i]:.4f}"]
                cp = hm_p[b * 3:(b + 1) * 3]
                cw = hm_w[b * 3:(b + 1) * 3]
                sp = hs_p[b * 3:(b + 1) * 3]
                sw = hs_w[b * 3:(b + 1) * 3]
                row += [f"{np.linalg.norm(cp):.4f}",
                        f"{np.linalg.norm(sp):.4f}",
                        f"{np.linalg.norm(cw):.4f}",
                        f"{np.linalg.norm(sw):.4f}"]
                wcsv.writerow(row)

        np.savez(out / "v4_fit.npz",
                 coarse_p=cm_p, coarse_p_se=cs_p,
                 coarse_w=cm_w, coarse_w_se=cs_w,
                 hist_p=hm_p, hist_p_se=hs_p,
                 hist_w=hm_w, hist_w_se=hs_w,
                 boots_coarse_p=boots["coarse_p"],
                 boots_coarse_w=boots["coarse_w"],
                 boots_hist_p=boots["hist_p"],
                 boots_hist_w=boots["hist_w"],
                 d_mid=D_MID, c_mid=C_MID, bin_pairs=bp, bin_pairs_w=bpw)

        # ---- 图 1：粗桶 4 点 × 3 块，无权重/加权对照 ----
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, (marr, sarr, title) in zip(
                axes, ((cm_p, cs_p, "plain"), (cm_w, cs_w, "weighted"))):
            for k, (blk, st) in enumerate(zip(BLOCKS, ("r-o", "g-s", "b-^"))):
                cv = marr[np.arange(NC) * 3 + k]
                sv = sarr[np.arange(NC) * 3 + k]
                ax.errorbar(C_MID, cv, sv, fmt=st, capsize=3, label=blk)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xscale("log")
            ax.set_xlabel("d (m)")
            ax.set_ylabel("coef (m/s^2 per unit)")
            ax.set_title(f"coarse 4-bin profile ({title})")
            ax.legend()
            ax.grid(alpha=0.3)
        fig.suptitle(f"coarse kernel shape ({tag})")
        fig.tight_layout()
        fig.savefig(out / "fig_coarse.png", dpi=150)
        plt.close(fig)

        # ---- 图 2：14 桶加权形状（λ=1e-8）+ 候选曲线 ----
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for k, (ax, blk) in enumerate(zip(axes, BLOCKS)):
            cv = hm_w[np.arange(NB) * 3 + k]
            sv = hs_w[np.arange(NB) * 3 + k]
            ax.errorbar(D_MID, cv, sv, fmt="k-o", capsize=3, ms=4)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xscale("log")
            ax.set_xlabel("d (m)")
            ax.set_ylabel("coef")
            ax.set_title(f"block {blk} (weighted, lam=1e-8)")
            ax.grid(alpha=0.3)
        fig.suptitle(f"14-bin weighted shape ({tag})")
        fig.tight_layout()
        fig.savefig(out / "fig_shape14.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 6))
        mids = D_MID
        norms = np.array([np.linalg.norm(hm_w[b * 3:(b + 1) * 3])
                          for b in range(NB)])
        nse = np.array([np.linalg.norm(hs_w[b * 3:(b + 1) * 3])
                        for b in range(NB)])
        nmax = np.maximum(norms.max(), 1e-12)
        ax.errorbar(mids, norms / nmax, nse / nmax, fmt="ko-", capsize=3,
                    label="free histogram (weighted, norm)")
        dd = np.linspace(0.2, 40, 300)
        for f, st, lab in (("gauss", "b--", "gauss s=2.5 (current)"),
                           ("exp", "r-", "exp s=13"),
                           ("cauchy", "m-", "cauchy s=16")):
            s = {"gauss": 2.5, "exp": 13.0, "cauchy": 16.0}[f]
            wv = _w_form(f, dd, s)
            ax.plot(dd, wv / wv[0], st, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("d (m)")
        ax.set_ylabel("normalized weight envelope")
        ax.set_title(f"14-bin shape vs candidate forms ({tag})")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_shape_env.png", dpi=150)
        plt.close(fig)
        print(f"DONE {out}", flush=True)


if __name__ == "__main__":
    main()
