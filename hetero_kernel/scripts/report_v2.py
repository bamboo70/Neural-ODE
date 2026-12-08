#!/usr/bin/env python
"""v2 批次汇总：超参、test 误差、核曲线、自项占比、1 s 转角一致性。"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))

from common.flights import load_flight_view
from hetero_kernel.src.design import flight_arrays
from hetero_kernel.src.kernel import PairSpec, frame_terms, make_layout
from hetero_kernel.src.model import KernelModel

RUNS = ("a1_v0_den", "a1_v0_ctl", "a1_v1_den", "a1_v1_ctl",
        "a1_v2_den", "a1_v2_ctl", "a1_v0_ctl_k10")


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _horizon(run):
    path = run / "metrics_horizon.csv"
    out = {}
    if not path.exists():
        return out
    for r in csv.DictReader(open(path)):
        if r["method"] == "kernel" and r["condition"] == "c":
            out[float(r["horizon"])] = float(r["rmse"])
    return out


def _test_med(run):
    rows = list(csv.DictReader(open(run / "metrics_test.csv")))
    sub = [float(r["rmse"]) for r in rows if r["condition"] == "c"]
    return float(np.median(sub)) if sub else float("nan")


def _kernel_stats(run, spec):
    z = np.load(run / "kernel_curves.npz")
    r = z["r_pp"]
    sel = (r >= 0.5) & (r <= min(3.0, spec.r_pp))
    if spec.variant == "V0":
        y = z["pp_iso"]
    elif spec.variant == "V1":
        y = z["pp_par"]
    else:
        y = z["pp_ang"][2]
    return float(np.mean(y[sel] < 0)), float(y[sel].min())


def _self_curve(run):
    z = np.load(run / "kernel_curves.npz")
    if "speed" not in z:
        return float("nan"), float("nan"), float("nan")
    s, psi = z["speed"], z["self"]
    return tuple(float(np.interp(v, s, psi)) for v in (13.0, 18.0, 21.0))


def _self_share(spec, coeff, views):
    slices, _ = make_layout(spec)
    sl = slices[("self",)]
    ratios = []
    for view in views:
        pos, vel, ok, fpos, fvel, fvalid = flight_arrays(view)
        for n in range(0, view.n_frames, 10):
            if not ok[n].any():
                continue
            d = pos[n][None, :, :] - pos[n][:, None, :]
            r = np.hypot(d[..., 0], d[..., 1])
            mask = np.outer(ok[n], ok[n]) & (r <= spec.r_pp)
            np.fill_diagonal(mask, False)
            terms = frame_terms(pos[n], vel[n], ok[n], spec, slices, mask)
            a_self = np.einsum("icd,c->id", terms[:, sl, :], coeff[sl])
            a_int = np.einsum("icd,c->id", terms, coeff) - a_self
            n_int = np.linalg.norm(a_int, axis=1)
            sel = ok[n] & (n_int > 1e-9)
            ratios.extend((np.linalg.norm(a_self[sel], axis=1) / n_int[sel]).tolist())
    if not ratios:
        return float("nan")
    rr = float(np.median(ratios))
    return rr / (1.0 + rr)


def _turn_stats(run, step=5):
    z = np.load(run / "pred_test.npz")
    dt = 0.2
    tru, pre = [], []
    for i in range(len(z["flight"])):
        if z["condition"][i] != "c":
            continue
        T, N = int(z["n_frames"][i]), int(z["n_birds"][i])
        pred = z["pred"][i, :T, :N]
        true = z["true"][i, :T, :N]
        active = z["active"][i, :T, :N]
        for j in range(N):
            hit = np.flatnonzero(active[:, j])
            if not hit.size:
                continue
            k0 = int(hit[0])
            if k0 + step + 1 >= T:
                continue
            p0 = pred[k0 + 1, j] - pred[k0, j]
            p1 = pred[k0 + step + 1, j] - pred[k0 + step - 1, j]
            t0 = true[k0 + 1, j] - true[k0, j]
            t1 = true[k0 + step + 1, j] - true[k0 + step - 1, j]
            if not np.isfinite(np.concatenate([p0, p1, t0, t1])).all():
                continue
            tru.append(_wrap(np.arctan2(t1[1], t1[0]) - np.arctan2(t0[1], t0[0])))
            pre.append(_wrap(np.arctan2(p1[1], p1[0]) - np.arctan2(p0[1], p0[0])))
    tru, pre = np.array(tru), np.array(pre)
    sel = np.abs(tru) > np.deg2rad(3.0)
    if sel.sum() < 3:
        return (float("nan"), float("nan"), int(sel.sum()),
                float("nan"), float("nan"))
    corr = float(np.corrcoef(tru[sel], pre[sel])[0, 1])
    opp = float(np.mean(np.sign(tru[sel]) != np.sign(pre[sel])))
    mag_t = float(np.degrees(np.mean(np.abs(tru[sel]))))
    mag_p = float(np.degrees(np.mean(np.abs(pre[sel]))))
    return corr, opp, int(sel.sum()), mag_t, mag_p


def _speed(pos, k, ok, dt=0.2):
    """中心差分优先，端点退化到前向/后向。"""
    if k - 1 >= 0 and k + 1 < len(pos) and ok[k - 1] and ok[k + 1]:
        d = pos[k + 1] - pos[k - 1]
        return float(np.hypot(d[0], d[1]) / (2.0 * dt))
    if k + 1 < len(pos) and ok[k + 1]:
        d = pos[k + 1] - pos[k]
        return float(np.hypot(d[0], d[1]) / dt)
    if k - 1 >= 0 and ok[k - 1]:
        d = pos[k] - pos[k - 1]
        return float(np.hypot(d[0], d[1]) / dt)
    return float("nan")


def _speed_profile(run, ages=(0.0, 1.0, 2.0, 4.0, 10.0)):
    z = np.load(run / "pred_test.npz")
    out = {}
    for age in ages:
        step = int(round(age / 0.2))
        pv, tv = [], []
        for i in range(len(z["flight"])):
            if z["condition"][i] != "c":
                continue
            T, N = int(z["n_frames"][i]), int(z["n_birds"][i])
            pred = z["pred"][i, :T, :N]
            true = z["true"][i, :T, :N]
            active = z["active"][i, :T, :N]
            for j in range(N):
                hit = np.flatnonzero(active[:, j])
                if not hit.size:
                    continue
                k = int(hit[0]) + step
                if k + 1 >= T or not active[k, j]:
                    continue
                okp = active[:, j] & np.isfinite(pred[:, j]).all(-1)
                okt = np.isfinite(true[:, j]).all(-1)
                if not (okp[k] and okp[k + 1] and okt[k] and okt[k + 1]):
                    continue
                sp = _speed(pred[:, j], k, okp)
                st = _speed(true[:, j], k, okt)
                if np.isfinite(sp) and np.isfinite(st):
                    pv.append(sp)
                    tv.append(st)
        if pv:
            out[age] = (float(np.mean(pv)), float(np.mean(tv)), len(pv))
    return out


def main():
    root = SUB / "results"
    out_rows = []
    speed_rows = []
    control_views = None
    for tag in RUNS:
        run = root / f"run_{tag}"
        if not (run / "coeff.npz").exists():
            print(f"missing {run}")
            continue
        cfg = json.load(open(run / "config.json"))
        spec = PairSpec(**cfg["spec"])
        coeff = np.load(run / "coeff.npz")["coeff"]
        best = cfg["best"]
        if control_views is None:
            control_views = [load_flight_view(f) for f in cfg["split"]["test"]
                             if load_flight_view(f).condition == "c"]
        neg, ymin = _kernel_stats(run, spec)
        psi = _self_curve(run)
        share = _self_share(spec, coeff, control_views)
        corr, opp, n_turn, mag_t, mag_p = _turn_stats(run)
        h = _horizon(run)
        row = {
            "tag": tag, "variant": spec.variant,
            "denoise": int(bool(cfg["mu_powers"])), "steps": cfg["steps"],
            "lam_rel": best["lam_rel"], "mu": best["mu"], "cond": best["cond"],
            "val_score": best["score"], "test_rmse_med": _test_med(run),
            "rmse_0.2s": h.get(0.2, float("nan")),
            "rmse_1s": h.get(1.0, float("nan")),
            "rmse_10s": h.get(10.0, float("nan")),
            "phi_neg": neg, "phi_min": ymin,
            "psi13": psi[0], "psi18": psi[1], "psi21": psi[2],
            "self_share": share, "turn_corr": corr, "turn_opp": opp,
            "n_turn": n_turn, "turn_true_deg": mag_t, "turn_pred_deg": mag_p,
        }
        out_rows.append(row)
        prof = _speed_profile(run)
        for age, (pv, tv, n) in prof.items():
            speed_rows.append({"tag": tag, "age": age, "pred_speed": pv,
                               "true_speed": tv, "n": n})
        spd = " ".join(f"{a:g}s:{pv:.1f}/{tv:.1f}"
                       for a, (pv, tv, _) in prof.items())
        print(f"{tag:13s} {spec.variant} den={row['denoise']} K={row['steps']} "
              f"rmse10={row['rmse_10s']:6.1f} med={row['test_rmse_med']:5.1f} "
              f"phi_neg={neg:.2f} share={share:.2f} "
              f"turn r={corr:+.2f} opp={opp:.2f} "
              f"mag={mag_p:.1f}/{mag_t:.1f} (n={n_turn})", flush=True)
        print(f"    speed pred/true {spd}", flush=True)

    path = root / "v2_summary.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    spath = root / "v2_speed.csv"
    with open(spath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(speed_rows[0].keys()))
        w.writeheader()
        w.writerows(speed_rows)
    print(f"wrote {path} and {spath}")


if __name__ == "__main__":
    main()
