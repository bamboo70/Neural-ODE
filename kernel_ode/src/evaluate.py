"""严格 rollout 评测、分层指标、PCHIP 对照与核曲线导出。"""
import csv
from pathlib import Path

import numpy as np
import torch

from common.metrics import direction_error_deg, mae, median_error, rmse
from benchmark.src.baselines import predict_pchip
from data import full_batch, load_flight_data
from engine import load_ckpt
from objectives import WINDOW_KEYS, to_tensors
from rollout import rollout_window

HORIZONS = (0.2, 0.5, 1.0, 2.0, 4.0, 10.0)


def rollout_flight(model, fd, cfg, use_falcon=True):
    b = full_batch(fd, cfg)
    t = to_tensors(b, next(model.parameters()).device, WINDOW_KEYS)
    with torch.no_grad():
        pred, _, active, _ = rollout_window(model, t, use_falcon=use_falcon)
    pred = pred.cpu().numpy()
    active = active.cpu().numpy()
    start = int(b["start"])
    full_pred = np.full((fd.n_frames, fd.n_birds, 2), np.nan, dtype=np.float32)
    full_active = np.zeros((fd.n_frames, fd.n_birds), dtype=bool)
    full_inj = np.zeros((fd.n_frames, fd.n_birds), dtype=bool)
    full_pred[start:] = pred[0]
    full_active[start:] = active[0]
    full_inj[start:] = b["inj_mask"][0]
    return {"pred": full_pred, "active": full_active, "injected": full_inj,
            "start": start, "batch": b}


def _bird_metrics(pred, true, mask):
    return {
        "rmse": rmse(pred, true, mask),
        "mae": mae(pred, true, mask),
        "median_err": median_error(pred, true, mask),
        "dir_deg": direction_error_deg(pred, true, mask),
        "n_eval": int(mask.sum()),
    }


def _first_init(fd):
    first = np.full(fd.n_birds, -1, dtype=int)
    for j in range(fd.n_birds):
        hit = np.flatnonzero(fd.init_mask[:, j])
        if hit.size:
            first[j] = int(hit[0])
    return first


def _metrics_rows(fd, pred, active):
    rows, horizon = [], []
    mask = fd.eval_mask & active & np.isfinite(pred).all(-1)
    true = np.stack([fd.view.x, fd.view.y], -1)
    first = _first_init(fd)
    for j in range(fd.n_birds):
        m = mask[:, j]
        if not m.any():
            continue
        pj, tj = pred[:, j], true[:, j]
        rec = {"flight": fd.flight, "pigeon": int(fd.view.pigeon_ids[j]),
               "condition": fd.condition, **_bird_metrics(pj, tj, m),
               "first_init": int(first[j])}
        rows.append(rec)
        horizon.append((j, m, pj, tj, first[j]))
    return rows, horizon


def _horizon_rows_all(items, method):
    out = []
    for cond in ("p", "c"):
        for h in HORIZONS:
            errs = []
            for it in items:
                if it["fd"].condition != cond:
                    continue
                t = it["fd"].t
                for j, m, pj, tj, first in it["horizon"]:
                    age = t - (t[first] if first >= 0 else t[0])
                    sel = m & (age <= h + 1e-9)
                    if sel.any():
                        errs.append(np.hypot(pj[sel, 0] - tj[sel, 0],
                                             pj[sel, 1] - tj[sel, 1]))
            if not errs:
                continue
            e = np.concatenate(errs)
            out.append({"method": method, "condition": cond, "horizon": h,
                        "n": int(e.size),
                        "rmse": float(np.sqrt(np.mean(e ** 2))),
                        "mae": float(np.mean(e)),
                        "median_err": float(np.median(e))})
    return out


def _pchip_rows(fd):
    rows, horizon = [], []
    anchors = fd.observed & ~fd.holdout
    true = np.stack([fd.view.x, fd.view.y], -1)
    first = _first_init(fd)
    for j in range(fd.n_birds):
        px, py = predict_pchip(fd.t, fd.view.x[:, j], fd.view.y[:, j],
                               anchors[:, j], fd.t)
        pred = np.stack([px, py], -1)
        m = fd.eval_mask[:, j] & np.isfinite(pred).all(-1)
        if not m.any():
            continue
        rows.append({"flight": fd.flight, "pigeon": int(fd.view.pigeon_ids[j]),
                     "condition": fd.condition, **_bird_metrics(pred, true[:, j], m)})
        horizon.append((j, m, pred, true[:, j], first[j]))
    return rows, horizon


def _write(path, rows):
    path = Path(path)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _pack_flights(items):
    F = len(items)
    Tmax = max(it["fd"].n_frames for it in items)
    Nmax = max(it["fd"].n_birds for it in items)
    out = {
        "flight": np.array([it["fd"].flight for it in items]),
        "condition": np.array([it["fd"].condition for it in items]),
        "n_frames": np.array([it["fd"].n_frames for it in items]),
        "n_birds": np.array([it["fd"].n_birds for it in items]),
        "start": np.array([it["res"]["start"] for it in items]),
        "pigeon_ids": np.full((F, Nmax), -1, dtype=int),
        "times": np.full((F, Tmax), np.nan, dtype=np.float32),
        "pred": np.full((F, Tmax, Nmax, 2), np.nan, dtype=np.float32),
        "true": np.full((F, Tmax, Nmax, 2), np.nan, dtype=np.float32),
        "observed": np.zeros((F, Tmax, Nmax), dtype=bool),
        "eval_mask": np.zeros((F, Tmax, Nmax), dtype=bool),
        "active": np.zeros((F, Tmax, Nmax), dtype=bool),
        "injected": np.zeros((F, Tmax, Nmax), dtype=bool),
        "falcon_pos": np.full((F, Tmax, 2), np.nan, dtype=np.float32),
        "falcon_valid": np.zeros((F, Tmax), dtype=bool),
    }
    for i, it in enumerate(items):
        fd, res = it["fd"], it["res"]
        n, T = fd.n_birds, fd.n_frames
        out["pigeon_ids"][i, :n] = fd.view.pigeon_ids
        out["times"][i, :T] = fd.t
        out["pred"][i, :T, :n] = res["pred"]
        out["true"][i, :T, :n] = np.stack([fd.view.x, fd.view.y], -1)
        out["observed"][i, :T, :n] = fd.observed
        out["eval_mask"][i, :T, :n] = fd.eval_mask
        out["active"][i, :T, :n] = res["active"]
        out["injected"][i, :T, :n] = res["injected"]
        out["falcon_pos"][i, :T] = fd.falcon_pos
        out["falcon_valid"][i, :T] = fd.falcon_valid
    return out


def kernel_curves(model, cfg, device):
    model.eval()
    d = torch.linspace(0, cfg.model.R, 64, device=device)
    u = torch.linspace(-1, 1, 64, device=device)
    dd, uu = torch.meshgrid(d, u, indexing="ij")
    feat_par = torch.stack([dd / cfg.model.R, uu, torch.zeros_like(dd)], -1)
    feat_perp = torch.stack([dd / cfg.model.R, torch.zeros_like(dd), uu], -1)
    with torch.no_grad():
        f_par = model.f(feat_par).cpu().numpy() * cfg.model.accel_scale
        f_perp = model.f(feat_perp).cpu().numpy() * cfg.model.accel_scale
        df = torch.linspace(0, cfg.model.falcon_R, 64, device=device)
        uf = torch.linspace(-1, 1, 64, device=device)
        ddf, uuf = torch.meshgrid(df, uf, indexing="ij")
        ff = torch.stack([ddf / cfg.model.falcon_R, uuf,
                          torch.zeros_like(ddf)], -1)
        f_falcon = model.fp(ff).cpu().numpy() * cfg.model.accel_scale
    return {"d": d.cpu().numpy(), "u": u.cpu().numpy(),
            "f_par": f_par, "f_perp": f_perp,
            "d_falcon": df.cpu().numpy(), "u_falcon": uf.cpu().numpy(),
            "f_falcon": f_falcon}


def run_eval(cfg, ckpt, out, device, use_falcon=True, suffix=""):
    model, ck = load_ckpt(ckpt, cfg, device)
    model.cfg.use_falcon = bool(use_falcon)
    model.eval()
    split = ck["split"]
    rows, pch, items, pch_items = [], [], [], []
    for fid in split["test"]:
        fd = load_flight_data(fid, cfg)
        res = rollout_flight(model, fd, cfg, use_falcon=use_falcon)
        r, h = _metrics_rows(fd, res["pred"], res["active"])
        pr, ph = _pchip_rows(fd)
        rows += r
        pch += pr
        items.append({"fd": fd, "res": res, "horizon": h})
        pch_items.append({"fd": fd, "horizon": ph})
        med = np.median([x["rmse"] for x in r]) if r else float("nan")
        print(f"flight {fid:3d} {fd.condition} birds={len(r)} rmse_med={med:.2f}",
              flush=True)
    hrows = _horizon_rows_all(items, "kernel") + _horizon_rows_all(pch_items, "pchip")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / f"metrics_test{suffix}.csv", rows)
    _write(out / f"metrics_horizon{suffix}.csv", hrows)
    _write(out / f"metrics_pchip{suffix}.csv", pch)
    np.savez_compressed(out / f"pred_test{suffix}.npz", **_pack_flights(items))
    np.savez_compressed(out / f"kernel_curves{suffix}.npz", **kernel_curves(model, cfg, device))

    print(f"\n{'method':6s} {'cond':4s} {'n':>4s} {'RMSE med':>9s} {'MAE med':>8s} "
          f"{'dir med':>8s}")
    for name, rr in (("kernel", rows), ("pchip", pch)):
        for cond in ("p", "c"):
            sub = [x for x in rr if x["condition"] == cond]
            if not sub:
                continue
            print(f"{name:6s} {cond:4s} {len(sub):4d} "
                  f"{np.median([x['rmse'] for x in sub]):9.2f} "
                  f"{np.median([x['mae'] for x in sub]):8.2f} "
                  f"{np.nanmedian([x['dir_deg'] for x in sub]):8.2f}")
    print(f"\nwrote {out}/metrics_test{suffix}.csv, pred_test{suffix}.npz")
    return rows, pch, hrows
