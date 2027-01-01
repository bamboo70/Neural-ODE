"""头朝向（focal_head）可用性 QC + 模型尺度常量统计。

比对原始 CSV 的 focal_head 与 npz 的 SG 速度方向（VX/VY），
含 7 种角度约定检验（GPS 航向多为"北 0 顺时针"，与 ENU 数学角不同），
并统计速度、邻距、猎鹰距离/高度/速率分布（供 kernel_ode 重写定尺度）。
输出：kernel_ode/results/heading_qc/ 下三个 CSV + 一张图。
依赖：numpy、matplotlib（集群 neuralode 环境）。
"""
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("NEURAL_ODE_ROOT", os.path.join(os.path.expanduser("~"), "Neural-ODE"))
RAW = os.environ.get("RAW_CSV", os.path.join(
    ROOT, "data/raw/doi_10_5061_dryad_905qfttkc__v20220209/all_emp_data.csv"))
PROC = os.environ.get("PROC_DIR", os.path.join(ROOT, "data/processed"))
OUT = os.environ.get("OUT_DIR", os.path.join(ROOT, "kernel_ode/results/heading_qc"))

DEG = np.pi / 180.0

CONVENTIONS = [
    ("raw", lambda h: h),
    ("pi/2-h", lambda h: np.pi / 2 - h),
    ("-h", lambda h: -h),
    ("h-pi/2", lambda h: h - np.pi / 2),
    ("pi-h", lambda h: np.pi - h),
    ("h+pi/2", lambda h: h + np.pi / 2),
    ("h+pi", lambda h: h + np.pi),
]


def _f(s):
    try:
        v = float(s)
        return v if np.isfinite(v) else np.nan
    except (ValueError, TypeError):
        return np.nan


def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def pct(a, q):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.nanpercentile(a, q)) if a.size else np.nan


def load_raw(path):
    """{(flight, pigeon, time_key): (speed, focal_head)}，time_key = round(time*10)。"""
    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                flight = int(_f(row.get("study.flight")))
                pigeon = int(_f(row.get("pigeon")))
                tk = int(round(_f(row.get("time")) * 10))
            except (ValueError, TypeError):
                continue
            data[(flight, pigeon, tk)] = (_f(row.get("speed")), _f(row.get("focal_head")))
    return data


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = load_raw(RAW)
    files = sorted(glob.glob(os.path.join(PROC, "flight_*.npz")))
    print(f"raw entries {len(raw)}, flights {len(files)}", flush=True)

    acc = {"h": [], "tv": [], "spd": [], "u": [], "hj": [], "vj": [],
           "fmed_nn": [], "fext": [], "pd": [], "pr": [], "fh": [], "fvh": [],
           "fal_ok": 0, "fal_all": 0, "nbird": []}
    pf = []  # 每飞行：(flight, cond, N, T, cov, H, th_v, use, S)

    for path in files:
        try:
            d = np.load(path)
            flight, cond = int(d["flight"]), str(d["condition"])
            times = d["times"]
            ids = d["pigeon_ids"]
            X, Y = d["X"], d["Y"]
            VX, VY = d["VX"], d["VY"]
            valid = d["valid"].astype(bool)
        except KeyError as e:
            print(f"[warn] {os.path.basename(path)}: 缺字段 {e}，跳过", flush=True)
            continue
        T, N = X.shape

        H = np.full((T, N), np.nan)
        S = np.full((T, N), np.nan)
        for t in range(T):
            tk = int(round(float(times[t]) * 10))
            for j in range(N):
                key = (flight, int(ids[j]), tk)
                if key in raw:
                    S[t, j], H[t, j] = raw[key]

        th_v = np.arctan2(VY, VX)
        use = valid & np.isfinite(H) & np.isfinite(th_v)
        spd_sg = np.hypot(VX, VY)

        if use.any():
            acc["h"].append(H[use])
            acc["tv"].append(th_v[use])
            acc["spd"].append(S[use])
            acc["u"].append(spd_sg[use])

        for j in range(N):
            h = H[:, j]
            ok = np.isfinite(h)
            if ok.sum() > 1:
                acc["hj"].append(np.abs(wrap_pi(np.diff(h[ok]))))
            tv = np.where(valid[:, j], th_v[:, j], np.nan)
            okv = np.isfinite(tv)
            if okv.sum() > 1:
                acc["vj"].append(np.abs(wrap_pi(np.diff(tv[okv]))))

        try:
            for t in range(T):
                okb = np.flatnonzero(valid[t])
                if okb.size < 2:
                    continue
                n = int(okb.size)
                px = np.asarray(X[t], dtype=float)[okb]
                py = np.asarray(Y[t], dtype=float)[okb]
                dmat = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :])
                nd = dmat + np.eye(n) * 1e9
                acc["fmed_nn"].append(float(np.median(np.min(nd, axis=1))))
                mask = np.triu(np.ones((n, n), dtype=bool), 1)
                acc["fext"].append(float(np.max(dmat[mask])))
        except Exception as e:
            print(f"    [warn] {os.path.basename(path)} neighbor stats: {e}", flush=True)

        if cond == "p":
            fv = d["falcon_valid"].astype(bool)
            acc["fal_all"] += int(fv.size)
            acc["fal_ok"] += int(fv.sum())
            fh = d["falcon_h"][fv]
            fvh = d["falcon_Vh"][fv]
            acc["fh"].append(fh[np.isfinite(fh)])
            acc["fvh"].append(fvh[np.isfinite(fvh)])
            pd_ = d["pred_dist"]
            pr_ = d["pred_rate"]
            acc["pd"].append(pd_[np.isfinite(pd_)])
            acc["pr"].append(pr_[np.isfinite(pr_)])
            nb = np.isfinite(pd_).sum(axis=1)
            acc["nbird"].append(nb[nb > 0])

        cov = 100.0 * np.isfinite(H).sum() / max(int(valid.sum()), 1)
        pf.append((flight, cond, int(N), int(T), cov, H, th_v, use, S))
        print(f"  flight {flight} ({cond}) N={N} T={T} cov={cov:.1f}%", flush=True)

    h_all = np.concatenate(acc["h"])
    tv_all = np.concatenate(acc["tv"])
    spd_all = np.concatenate(acc["spd"])
    u_all = np.concatenate(acc["u"])
    hj_all = np.concatenate(acc["hj"])
    vj_all = np.concatenate(acc["vj"])
    bins = [(0, 2), (2, 5), (5, 10), (10, 15), (15, np.inf)]

    print("\n== 约定检验：heading 与 SG 速度方向的 |Δ|（度）==", flush=True)
    conv_rows = []
    best = None
    for name, fn in CONVENTIONS:
        d = np.abs(wrap_pi(fn(h_all) - tv_all))
        med = float(np.nanmedian(d) / DEG)
        conv_rows.append(dict(convention=name, med_abs_deg=round(med, 2),
                              p90_abs_deg=round(pct(d, 90) / DEG, 2),
                              share_le10=round(100 * (d <= 10 * DEG).mean(), 1),
                              share_le20=round(100 * (d <= 20 * DEG).mean(), 1)))
        print(f"  {name:10s} med={med:7.2f} p90={pct(d, 90) / DEG:7.2f} "
              f"<=10deg:{100 * (d <= 10 * DEG).mean():5.1f}% "
              f"<=20deg:{100 * (d <= 20 * DEG).mean():5.1f}%", flush=True)
        if best is None or med < best[0]:
            best = (med, name, fn)
    print(f"  -> 最佳约定: {best[1]}，med |Δ| = {best[0]:.2f} deg", flush=True)

    _, bname, bfn = best
    d_best = wrap_pi(bfn(h_all) - tv_all)
    print(f"\n== 最佳约定（{bname}）下 ==", flush=True)
    print(f"signed med = {np.nanmedian(d_best) / DEG:.2f} deg（0 = 无系统偏置）", flush=True)
    for lo, hi in bins:
        m = np.isfinite(spd_all) & (spd_all >= lo) & (spd_all < hi)
        if m.sum() < 50:
            print(f"  speed [{lo},{hi}) n={m.sum()}（不足 50，跳过）", flush=True)
            continue
        dd = np.abs(d_best[m])
        print(f"  speed [{lo},{hi}) n={m.sum()} med={np.nanmedian(dd) / DEG:.2f} "
              f"p90={pct(dd, 90) / DEG:.2f} "
              f"<=10deg:{100 * (dd <= 10 * DEG).mean():.1f}%", flush=True)
    print(f"heading 帧间跳变 med={pct(hj_all, 50) / DEG / 0.2:.1f} deg/s "
          f"p90={pct(hj_all, 90) / DEG / 0.2:.1f}", flush=True)
    print(f"速度方向帧间跳变 med={pct(vj_all, 50) / DEG / 0.2:.1f} deg/s "
          f"p90={pct(vj_all, 90) / DEG / 0.2:.1f}", flush=True)

    per_flight = []
    for flight, cond, N, T, cov, H, th_v, use, S in pf:
        raw_d = np.abs(np.where(use, wrap_pi(H - th_v), np.nan))
        best_d = np.abs(np.where(use, wrap_pi(bfn(H) - th_v), np.nan))
        per_flight.append(dict(
            flight=flight, condition=cond, N=N, T=T,
            heading_cov_pct=round(cov, 1),
            raw_med_abs_deg=round(np.nanmedian(raw_d) / DEG, 2),
            best_med_abs_deg=round(np.nanmedian(best_d) / DEG, 2),
            best_p90_abs_deg=round(np.nanpercentile(best_d, 90) / DEG, 2),
            best_share_le10=round(100 * float((best_d <= 10 * DEG)[use].mean()), 1),
            best_share_le20=round(100 * float((best_d <= 20 * DEG)[use].mean()), 1),
            best_low5_med_deg=round(np.nanmedian(best_d[use & (S < 5)]) / DEG, 2)
            if (use & (S < 5)).any() else np.nan,
        ))

    fmed = np.asarray(acc["fmed_nn"], float)
    fext = np.asarray(acc["fext"], float)
    print("\n== 尺度常量 ==", flush=True)
    print(f"速度(SG) med={pct(u_all, 50):.2f} p10={pct(u_all, 10):.2f} "
          f"p90={pct(u_all, 90):.2f} m/s", flush=True)
    print(f"原始speed列 med={np.nanmedian(spd_all):.2f} m/s"
          f"（可用帧 {np.isfinite(spd_all).sum()}）", flush=True)
    print(f"帧内中位最近邻距 p25/p50/p75 = "
          f"{pct(fmed, 25):.2f}/{pct(fmed, 50):.2f}/{pct(fmed, 75):.2f} m", flush=True)
    print(f"帧内最远对距 p50/p90 = {pct(fext, 50):.1f}/{pct(fext, 90):.1f} m", flush=True)

    scale_rows = [
        ("speed_sg_median_mps", pct(u_all, 50)),
        ("speed_sg_p10", pct(u_all, 10)),
        ("speed_sg_p90", pct(u_all, 90)),
        ("raw_speed_col_median_mps", np.nanmedian(spd_all)),
        ("frame_med_nn_p25", pct(fmed, 25)),
        ("frame_med_nn_p50", pct(fmed, 50)),
        ("frame_med_nn_p75", pct(fmed, 75)),
        ("frame_extent_p50", pct(fext, 50)),
        ("frame_extent_p90", pct(fext, 90)),
    ]
    if acc["pd"]:
        pd_ = np.concatenate(acc["pd"])
        pr_ = np.concatenate(acc["pr"])
        fh = np.concatenate(acc["fh"])
        fvh = np.concatenate(acc["fvh"])
        nb = np.concatenate(acc["nbird"])
        print(f"pred_dist p50/p90/max = {pct(pd_, 50):.0f}/{pct(pd_, 90):.0f}/{np.max(pd_):.0f} m", flush=True)
        print(f"pred_rate p10/p50/p90 = {pct(pr_, 10):.1f}/{pct(pr_, 50):.1f}/{pct(pr_, 90):.1f} m/s（负=接近）", flush=True)
        print(f"falcon_h p50/p90/max = {pct(fh, 50):.0f}/{pct(fh, 90):.0f}/{np.max(fh):.0f} m", flush=True)
        print(f"falcon_Vh |.| p50/p90 = {pct(np.abs(fvh), 50):.1f}/{pct(np.abs(fvh), 90):.1f} m/s", flush=True)
        print(f"falcon_valid 覆盖率 = {100.0 * acc['fal_ok'] / max(acc['fal_all'], 1):.1f}%", flush=True)
        print(f"每帧有 pred_dist 的鸟数 med = {np.median(nb):.1f}", flush=True)
        scale_rows += [
            ("pred_dist_p50", pct(pd_, 50)),
            ("pred_dist_p90", pct(pd_, 90)),
            ("pred_dist_max", np.max(pd_)),
            ("pred_rate_p10", pct(pr_, 10)),
            ("pred_rate_p50", pct(pr_, 50)),
            ("pred_rate_p90", pct(pr_, 90)),
            ("falcon_h_p50", pct(fh, 50)),
            ("falcon_h_p90", pct(fh, 90)),
            ("falcon_h_max", np.max(fh)),
            ("falcon_vh_abs_p50", pct(np.abs(fvh), 50)),
            ("falcon_vh_abs_p90", pct(np.abs(fvh), 90)),
            ("falcon_valid_cov_pct", 100.0 * acc["fal_ok"] / max(acc["fal_all"], 1)),
            ("n_birds_with_pred_dist_med", np.median(nb)),
        ]

    with open(os.path.join(OUT, "heading_qc_by_flight.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_flight[0].keys()))
        w.writeheader()
        w.writerows(per_flight)
    with open(os.path.join(OUT, "heading_qc_conventions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(conv_rows[0].keys()))
        w.writeheader()
        w.writerows(conv_rows)
    with open(os.path.join(OUT, "scale_constants.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(scale_rows)

    try:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].hist(np.abs(d_best) / DEG, bins=90, range=(0, 90))
        ax[0].set(xlabel=f"|heading - velocity direction| (deg), {bname}",
                  ylabel="frames", title="overall")
        xs, ys = [], []
        for lo, hi in bins:
            m = np.isfinite(spd_all) & (spd_all >= lo) & (spd_all < hi)
            if m.sum() >= 50:
                xs.append(f"[{lo},{hi})")
                ys.append(np.nanmedian(np.abs(d_best[m])) / DEG)
        ax[1].bar(xs, ys)
        ax[1].set(xlabel="raw speed (m/s)", ylabel="median |Δ| (deg)", title="by speed bin")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "heading_qc.png"), dpi=150)
        print("\nfigure saved: heading_qc.png", flush=True)
    except Exception as e:
        print(f"[warn] 图失败: {e}", flush=True)

    print("\nJOB_DONE", flush=True)


if __name__ == "__main__":
    main()
