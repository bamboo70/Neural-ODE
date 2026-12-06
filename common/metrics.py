"""Masked 轨迹指标（numpy only）。

pred/true 均为 (T, 2) 位置数组（米），mask 为 (T,) bool。
"""
import numpy as np


def position_errors(pred, true, mask):
    e = np.hypot(pred[..., 0] - true[..., 0], pred[..., 1] - true[..., 1])
    return e[mask]


def rmse(pred, true, mask):
    e = position_errors(pred, true, mask)
    return float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan")


def mae(pred, true, mask):
    e = position_errors(pred, true, mask)
    return float(np.mean(e)) if e.size else float("nan")


def median_error(pred, true, mask):
    e = position_errors(pred, true, mask)
    return float(np.median(e)) if e.size else float("nan")


def direction_error_deg(pred, true, mask, stat="median"):
    """每个 mask 帧的相对前一帧位移方向夹角（度）；pred 需在全帧上稠密。"""
    a = pred[1:] - pred[:-1]
    b = true[1:] - true[:-1]
    m = mask[1:] & np.isfinite(b).all(axis=1) & np.isfinite(a).all(axis=1)
    if m.sum() == 0:
        return float("nan")
    na = np.linalg.norm(a[m], axis=1)
    nb = np.linalg.norm(b[m], axis=1)
    ok = (na > 1e-9) & (nb > 1e-9)
    if ok.sum() == 0:
        return float("nan")
    cos = np.clip((a[m][ok] * b[m][ok]).sum(1) / (na[ok] * nb[ok]), -1.0, 1.0)
    deg = np.degrees(np.arccos(cos))
    return float(np.median(deg) if stat == "median" else np.mean(deg))


def track_metrics(pred_x, pred_y, track, mask=None):
    """单条轨迹的一组指标；mask 默认用 holdout。"""
    pred = np.stack([pred_x, pred_y], axis=-1)
    true = np.stack([track.x, track.y], axis=-1)
    m = track.holdout if mask is None else mask
    return {
        "rmse": rmse(pred, true, m),
        "mae": mae(pred, true, m),
        "median_err": median_error(pred, true, m),
        "dir_deg": direction_error_deg(pred, true, m),
        "n_eval": int(m.sum()),
    }


def summarize(rows, group="condition"):
    """按分组键汇总中位数与 IQR（对每行 dict 的数值字段）。"""
    groups = {}
    for r in rows:
        groups.setdefault(r[group], []).append(r)
    out = []
    for g, rs in sorted(groups.items()):
        rec = {"group": g, "n_tracks": len(rs)}
        for k in ("rmse", "mae", "median_err", "dir_deg"):
            v = np.array([r[k] for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            if v.size:
                rec[k + "_med"] = float(np.median(v))
                rec[k + "_iqr"] = float(np.percentile(v, 75) - np.percentile(v, 25))
        out.append(rec)
    return out
