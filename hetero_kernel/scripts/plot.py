#!/usr/bin/env python
"""核曲线、误差-时长与最差个体轨迹图。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))

from hetero_kernel.src.kernel import (AngularBasis, PairSpec, RadialBasis,
                                      make_layout)


def _curves(spec, coeff, R, pair, slices):
    r = np.linspace(0.0, R, 160)
    B = RadialBasis(R, spec.n_basis).values(r)
    out = {"r": r}
    if spec.variant == "V0":
        out["iso"] = B @ coeff[slices[pair + ("iso",)]]
    elif spec.variant == "V1":
        out["par"] = B @ coeff[slices[pair + ("par",)]]
        out["perp"] = B @ coeff[slices[pair + ("perp",)]]
    else:
        M = spec.order
        C = coeff[slices[pair + ("ang",)]].reshape(spec.n_basis, M + 1)
        thetas = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi)
        ang = []
        for th in thetas:
            chi = AngularBasis(M).values(np.array(np.cos(th)))
            ang.append(B @ (C @ chi))
        out["theta"] = np.array(thetas)
        out["ang"] = np.array(ang)
    return out


def plot_curves(spec, coeff, slices, out):
    n_panels = 1 + int(spec.use_falcon) + int(spec.use_self)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 3.6),
                             squeeze=False)
    ax = axes[0, 0]
    c = _curves(spec, coeff, spec.r_pp, ("p", "p"), slices)
    if spec.variant == "V0":
        ax.plot(c["r"], c["iso"], label=r"$\phi^{pp}$")
    elif spec.variant == "V1":
        ax.plot(c["r"], c["par"], label=r"$\phi^{pp}_\parallel$")
        ax.plot(c["r"], c["perp"], label=r"$\phi^{pp}_\perp$")
    else:
        for th, y in zip(c["theta"], c["ang"]):
            ax.plot(c["r"], y, label=rf"$\theta={th:.2f}$")
    ax.set_title("pigeon-pigeon")
    ax.set_xlabel("r (m)")
    ax.set_ylabel("kernel (a per unit)"
                  if spec.variant != "V2" else "kernel")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    curves = {"r_pp": c["r"]}
    for k, v in c.items():
        if k != "r":
            curves["pp_" + k] = v

    if spec.use_falcon:
        ax2 = axes[0, 1]
        c2 = _curves(spec, coeff, spec.r_pf, ("p", "f"), slices)
        if spec.variant == "V0":
            ax2.plot(c2["r"], c2["iso"], label=r"$\phi^{pf}$")
        elif spec.variant == "V1":
            ax2.plot(c2["r"], c2["par"], label=r"$\phi^{pf}_\parallel$")
            ax2.plot(c2["r"], c2["perp"], label=r"$\phi^{pf}_\perp$")
        else:
            for th, y in zip(c2["theta"], c2["ang"]):
                ax2.plot(c2["r"], y, label=rf"$\theta={th:.2f}$")
        ax2.set_title("falcon on pigeon")
        ax2.set_xlabel("r (m)")
        ax2.legend(fontsize=7)
        ax2.grid(alpha=0.3)
        curves["r_pf"] = c2["r"]
        for k, v in c2.items():
            if k != "r":
                curves["pf_" + k] = v

    if spec.use_self:
        ax3 = axes[0, n_panels - 1]
        s = np.linspace(0.0, spec.v_max, 160)
        B = RadialBasis(spec.v_max, spec.n_basis_self).values(s)
        psi = B @ coeff[slices[("self",)]]
        ax3.plot(s, psi, color="#8e44ad", label=r"$\psi^{pp}$")
        ax3.axhline(0.0, color="k", lw=0.5)
        ax3.set_title("self (speed)")
        ax3.set_xlabel("|v| (m/s)")
        ax3.set_ylabel("rate (1/s)")
        ax3.legend(fontsize=7)
        ax3.grid(alpha=0.3)
        curves["speed"] = s
        curves["self"] = psi

    fig.tight_layout()
    fig.savefig(out / "figs" / "kernel_curves.png", dpi=160)
    plt.close(fig)
    np.savez_compressed(out / "kernel_curves.npz", **curves)


def plot_horizon(out):
    path = out / "metrics_horizon.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(open(path)))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for method, style in (("kernel", "-o"), ("pchip", "--")):
        for cond, color in (("p", "#c0392b"), ("c", "#2e86c1")):
            sub = [r for r in rows if r["method"] == method
                   and r["condition"] == cond]
            if not sub:
                continue
            xs = [float(r["horizon"]) for r in sub]
            ys = [float(r["rmse"]) for r in sub]
            ax.plot(xs, ys, style, color=color, ms=4,
                    label=f"{method} {cond}")
    ax.set_xscale("log")
    ax.set_xlabel("horizon (s)")
    ax.set_ylabel("RMSE (m)")
    ax.set_title("rollout error vs horizon")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figs" / "error_horizon.png", dpi=160)
    plt.close(fig)


def plot_tracks(out):
    mpath = out / "metrics_test.csv"
    ppath = out / "pred_test.npz"
    if not (mpath.exists() and ppath.exists()):
        return
    rows = list(csv.DictReader(open(mpath)))
    z = np.load(ppath)
    flights = z["flight"]
    for fid in flights:
        i = int(np.flatnonzero(flights == fid)[0])
        sub = [r for r in rows if int(r["flight"]) == fid]
        if not sub:
            continue
        worst = max(sub, key=lambda r: float(r["rmse"]))
        pid = int(worst["pigeon"])
        n, nb = int(z["n_frames"][i]), int(z["n_birds"][i])
        col = int(np.flatnonzero(z["pigeon_ids"][i, :nb] == pid)[0])
        t = z["times"][i, :n]
        true = z["true"][i, :n, col]
        obs = z["observed"][i, :n, col]
        pred = z["pred"][i, :n, col]
        true = np.where(obs[:, None], true, np.nan)
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot(true[:, 0], true[:, 1], color="#2e86c1", lw=1.6, label="observed")
        ax.plot(pred[:, 0], pred[:, 1], color="#e67e22", lw=1.2, label="rollout")
        ax.set_title(f"flight {fid} pigeon {pid} "
                     f"RMSE {float(worst['rmse']):.1f} m", fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "figs" / f"track_{fid}.png", dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    out = args.run
    with open(out / "config.json") as f:
        cfg = json.load(f)
    spec = PairSpec(**cfg["spec"])
    coeff = np.load(out / "coeff.npz")["coeff"]
    slices, _ = make_layout(spec)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    plot_curves(spec, coeff, slices, out)
    plot_horizon(out)
    plot_tracks(out)
    print(f"wrote {out}/figs and kernel_curves.npz", flush=True)


if __name__ == "__main__":
    main()
