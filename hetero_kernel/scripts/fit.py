#!/usr/bin/env python
"""异质交互核拟合入口：数据统计 -> K 步法方程 -> (lambda, mu) 路径 -> 存系数。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))

from common.flights import flight_split, load_flight_view
from hetero_kernel.src.design import (accumulate, auto_radii,
                                      condition_number, data_stats,
                                      lambda_vector, smooth_penalty,
                                      solve_ridge)
from hetero_kernel.src.evaluate import score_val, write_csv
from hetero_kernel.src.kernel import PairSpec, make_layout
from hetero_kernel.src.model import KernelModel


def _views(fids, condition=None):
    out = []
    for fid in fids:
        v = load_flight_view(fid)
        if condition is None or v.condition == condition:
            out.append(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=("A1", "B"), default="B")
    ap.add_argument("--variant", choices=("V0", "V1", "V2"), default="V0")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--r-pp", type=float, default=0.0, help="0 = 数据分位自动")
    ap.add_argument("--r-pf", type=float, default=0.0, help="0 = 数据分位自动")
    ap.add_argument("--nbasis", type=int, default=12)
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--steps", type=int, default=5,
                    help="梯形积分的步数 K（0.2 s/步）")
    ap.add_argument("--self", action="store_true", help="加入速度自项")
    ap.add_argument("--nbasis-self", type=int, default=8)
    ap.add_argument("--v-max", type=float, default=25.0)
    ap.add_argument("--self-lam-factor", type=float, default=1.0)
    ap.add_argument("--pf-factor", type=float, default=1.0)
    ap.add_argument("--lambdas", default="-8,-6,-4,-2,0,2",
                    help="相对 trace(G)/C 的 10 的幂，逗号分隔")
    ap.add_argument("--mu-grid", default="",
                    help="平滑罚幂次（相对 trace(G)/C），空 = 不去噪")
    ap.add_argument("--val-window", type=float, default=2.0,
                    help="val 选择用的 rollout 时长（秒）")
    ap.add_argument("--inspect", action="store_true", help="只打印数据统计后退出")
    args = ap.parse_args()

    tag = args.tag or f"{args.design.lower()}_{args.variant.lower()}"
    out = args.out or (SUB / "results" / f"run_{tag}")
    split = flight_split()
    cond = "c" if args.design == "A1" else None
    train_views = _views(split["train"], cond)
    val_views = _views(split["val"], cond)

    stats = data_stats(train_views)
    r_pp, r_pf = auto_radii(stats)
    r_pp = args.r_pp if args.r_pp > 0 else r_pp
    r_pf = args.r_pf if args.r_pf > 0 else r_pf
    print(f"design={args.design} variant={args.variant} tag={tag}", flush=True)
    print(f"train flights={len(train_views)} val flights={len(val_views)} "
          f"r_pp={r_pp:.2f} r_pf={r_pf:.2f}", flush=True)
    print(json.dumps(stats, indent=1), flush=True)
    if args.inspect:
        return

    spec = PairSpec(design=args.design, variant=args.variant,
                    r_pp=r_pp, r_pf=r_pf, n_basis=args.nbasis,
                    order=args.order, use_self=args.self,
                    n_basis_self=args.nbasis_self, v_max=args.v_max)
    slices, n_cols = make_layout(spec)
    print(f"columns={n_cols} steps={args.steps} accumulating...", flush=True)
    G, h, acc = accumulate(train_views, spec, steps=args.steps)
    if not (np.isfinite(G).all() and np.isfinite(h).all()):
        raise SystemExit("non-finite normal equations; missing-value leak")
    scale = float(np.trace(G) / max(n_cols, 1))
    print(f"trace/C={scale:.4g}", flush=True)

    mu_powers = [float(x) for x in args.mu_grid.split(",") if x.strip()]
    P = smooth_penalty(spec, slices, args.self_lam_factor) if mu_powers else None

    powers = [float(x) for x in args.lambdas.split(",")]
    val_rows, best = [], None
    for p in powers:
        lam = scale * (10.0 ** p)
        for q in (mu_powers if mu_powers else [None]):
            mu = 0.0 if q is None else scale * (10.0 ** q)
            lv = lambda_vector(spec, slices, lam, args.pf_factor,
                               args.self_lam_factor)
            coeff = solve_ridge(G, h, lv, P, mu)
            model = KernelModel(coeff, spec)
            score, med = score_val(model, val_views, args.val_window)
            rec = {"lam_rel": p, "lam": lam,
                   "mu_rel": float("nan") if q is None else q, "mu": mu,
                   "score": score,
                   "rmse_p_med": med.get("p", float("nan")),
                   "rmse_c_med": med.get("c", float("nan")),
                   "cond": condition_number(G, lv, P, mu)}
            val_rows.append(rec)
            print(f"  lam=1e{p:+.0f} mu={mu:.3g} score={score:.3f} "
                  f"p={rec['rmse_p_med']:.3f} c={rec['rmse_c_med']:.3f} "
                  f"cond={rec['cond']:.3g}", flush=True)
            if best is None or score < best["row"]["score"]:
                best = {"row": rec, "coeff": coeff, "lam_vec": lv}

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "coeff.npz",
        coeff=best["coeff"], lam=best["row"]["lam"],
        lam_rel=best["row"]["lam_rel"], lam_vec=best["lam_vec"],
        mu=best["row"]["mu"], mu_rel=best["row"]["mu_rel"],
        steps=args.steps, score=best["row"]["score"],
        cond=best["row"]["cond"], lambdas=np.array([r["lam"] for r in val_rows]),
        scores=np.array([r["score"] for r in val_rows]),
        G=G, h=h,
    )
    cfg = {
        "tag": tag, "spec": spec.to_dict(), "split": split,
        "radii": {"r_pp": r_pp, "r_pf": r_pf},
        "data_stats": stats,
        "acc_stats": {k: v for k, v in acc.items() if k != "per_flight"},
        "per_flight": acc["per_flight"],
        "steps": args.steps,
        "pf_factor": args.pf_factor,
        "self_lam_factor": args.self_lam_factor,
        "mu_powers": mu_powers,
        "val_window": args.val_window,
        "lambdas": powers,
        "best": best["row"],
    }
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=1)
    write_csv(out / "metrics_val.csv", val_rows)
    print(f"best lam_rel={best['row']['lam_rel']:+.0f} "
          f"mu={best['row']['mu']:.3g} score={best['row']['score']:.3f} "
          f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
