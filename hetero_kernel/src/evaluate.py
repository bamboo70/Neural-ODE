"""严格 rollout 指标、时长分层、PCHIP 参考与预测打包。"""
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from common.metrics import direction_error_deg, mae, median_error, rmse
from hetero_kernel.src.model import hold_falcon, rollout_flight

HORIZONS = (0.2, 0.5, 1.0, 2.0, 4.0, 10.0)


def _bird_metrics(pred, true, mask):
    return {
        "rmse": rmse(pred, true, mask),
        "mae": mae(pred, true, mask),
        "median_err": median_error(pred, true, mask),
        "dir_deg": direction_error_deg(pred, true, mask),
        "n_eval": int(mask.sum()),
    }


def metrics_rows(view, pred, active, first):
    mask = view.eval_mask() & active & np.isfinite(pred).all(-1)
    true = np.stack([view.x, view.y], axis=-1)
    rows, items = [], []
    for j in range(view.n_birds):
        m = mask[:, j]
        if not m.any():
            continue
        rec = {"flight": int(view.flight), "pigeon": int(view.pigeon_ids[j]),
               "condition": view.condition,
               **_bird_metrics(pred[:, j], true[:, j], m),
               "first_init": int(first[j])}
        rows.append(rec)
        items.append((j, m, pred[:, j], true[:, j], int(first[j])))
    return rows, items


def score_val(model, views, window=20.0):
    """val 上的早段（age<=window 帧）逐鸟 RMSE；返回按条件中位数与均值。"""
    per = {}
    for view in views:
        pred, active, first = rollout_flight(model, view)
        mask = view.eval_mask() & active & np.isfinite(pred).all(-1)
        true = np.stack([view.x, view.y], axis=-1)
        for j in range(view.n_birds):
            if first[j] < 0:
                continue
            age = view.t - view.t[first[j]]
            sel = mask[:, j] & (age <= window + 1e-9)
            if sel.any():
                e = np.hypot(pred[sel, j, 0] - true[sel, j, 0],
                             pred[sel, j, 1] - true[sel, j, 1])
                per.setdefault(view.condition, []).append(
                    float(np.sqrt(np.mean(e ** 2))))
    med = {c: float(np.median(v)) for c, v in per.items() if v}
    score = float(np.mean(list(med.values()))) if med else float("inf")
    return score, med


def _anchors(t, x, y, valid):
    m = np.asarray(valid, dtype=bool) & np.isfinite(x) & np.isfinite(y)
    return np.asarray(t, dtype=float)[m], np.asarray(x, dtype=float)[m], \
        np.asarray(y, dtype=float)[m]


def predict_pchip(t, x, y, valid, times):
    times = np.asarray(times, dtype=float)
    ta, xa, ya = _anchors(t, x, y, valid)
    if ta.size < 2:
        z = np.full(len(times), np.nan)
        return z, z.copy()
    xh = np.interp(times, ta, xa)
    yh = np.interp(times, ta, ya)
    inside = (times >= ta[0]) & (times <= ta[-1])
    xh[inside] = PchipInterpolator(ta, xa)(times[inside])
    yh[inside] = PchipInterpolator(ta, ya)(times[inside])
    return xh, yh


def pchip_rows(view):
    rows, items = [], []
    anchors = view.observed & ~view.holdout
    true = np.stack([view.x, view.y], axis=-1)
    for j in range(view.n_birds):
        hit = np.flatnonzero(anchors[:, j])
        if not hit.size:
            continue
        px, py = predict_pchip(view.t, view.x[:, j], view.y[:, j],
                               anchors[:, j], view.t)
        pred = np.stack([px, py], axis=-1)
        m = view.eval_mask()[:, j] & np.isfinite(pred).all(-1)
        if not m.any():
            continue
        rows.append({"flight": int(view.flight), "pigeon": int(view.pigeon_ids[j]),
                     "condition": view.condition,
                     **_bird_metrics(pred, true[:, j], m)})
        items.append((j, m, pred, true[:, j], int(hit[0])))
    return rows, items


def horizon_rows(packed, method):
    """packed: [(view, items), ...]；按条件与累积时长汇总。"""
    out = []
    for cond in ("p", "c"):
        for h in HORIZONS:
            errs = []
            for view, items in packed:
                if view.condition != cond:
                    continue
                for j, m, pj, tj, first in items:
                    if first < 0:
                        sel = m
                    else:
                        age = view.t - view.t[first]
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


def pack_flights(items):
    """items: [(view, pred, active, first), ...]"""
    F = len(items)
    Tmax = max(v.n_frames for v, _, _, _ in items)
    Nmax = max(v.n_birds for v, _, _, _ in items)
    out = {
        "flight": np.array([v.flight for v, _, _, _ in items]),
        "condition": np.array([v.condition for v, _, _, _ in items]),
        "n_frames": np.array([v.n_frames for v, _, _, _ in items]),
        "n_birds": np.array([v.n_birds for v, _, _, _ in items]),
        "pigeon_ids": np.full((F, Nmax), -1, dtype=int),
        "times": np.full((F, Tmax), np.nan),
        "pred": np.full((F, Tmax, Nmax, 2), np.nan),
        "true": np.full((F, Tmax, Nmax, 2), np.nan),
        "observed": np.zeros((F, Tmax, Nmax), dtype=bool),
        "eval_mask": np.zeros((F, Tmax, Nmax), dtype=bool),
        "active": np.zeros((F, Tmax, Nmax), dtype=bool),
        "falcon_pos": np.full((F, Tmax, 2), np.nan),
        "falcon_valid": np.zeros((F, Tmax), dtype=bool),
    }
    for i, (view, pred, active, _) in enumerate(items):
        n, T = view.n_birds, view.n_frames
        fpos, _, fvalid = hold_falcon(view)
        out["pigeon_ids"][i, :n] = view.pigeon_ids
        out["times"][i, :T] = view.t
        out["pred"][i, :T, :n] = pred
        out["true"][i, :T, :n] = np.stack([view.x, view.y], axis=-1)
        out["observed"][i, :T, :n] = view.observed
        out["eval_mask"][i, :T, :n] = view.eval_mask()
        out["active"][i, :T, :n] = active
        out["falcon_pos"][i, :T] = fpos
        out["falcon_valid"][i, :T] = fvalid
    return out


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
