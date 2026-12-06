"""逐轨迹 Neural ODE 重建：模型、窗口采样、训练与稠密预测（torch 依赖）。

一只鸽子一个 f(t, x)；位置与时间按该轨迹归一化，常数存入 checkpoint。
训练只用 anchor = valid & ~holdout，filled 与 NaN 不进入损失。
"""
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint


@dataclass
class BenchConfig:
    width: int = 128
    window: int = 20          # 窗口帧数（4 s @ 5 Hz）
    batch: int = 32           # 每步采样窗口数
    min_window_valid: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_steps: int = 2000
    eval_every: int = 50
    save_every: int = 200
    patience: int = 200       # 验证无改善的步数上限
    min_delta: float = 1e-6
    seed: int = 0
    rtol: float = 1e-7
    atol: float = 1e-9


class ODEFunc(nn.Module):
    """f(t, x) = dx/dt，输入 (t_norm, x_norm, y_norm)，输出 (vx, vy)。"""

    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 2),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.1)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, t, y):
        if y.dim() == 1:
            z = torch.cat([t.reshape(1), y], dim=-1)
        else:
            z = torch.cat([t.expand(*y.shape[:-1], 1), y], dim=-1)
        return self.net(z)


class _WindowFunc(nn.Module):
    """batched 窗口积分：状态多一维窗起点 t0，窗内相对时间 tau 与 t0 相加得绝对时间。"""

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, tau, y):
        t_abs = tau + y[..., 2:3]
        vel = self.base(t_abs, y[..., :2])
        return torch.cat([vel, torch.zeros_like(y[..., 2:3])], dim=-1)


class _Counter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.n = 0

    def forward(self, t, y):
        self.n += 1
        return self.base(t, y)


def make_model(cfg, device):
    return ODEFunc(cfg.width).to(device)


def prepare_track(tr, cfg):
    t = tr.norm_t(tr.t).astype(np.float64)
    xn, yn = tr.norm_xy(tr.x, tr.y)
    pos = np.stack([xn, yn], -1).astype(np.float32)
    anchor = tr.valid & ~tr.holdout
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    starts = np.array([s for s in range(len(t) - cfg.window + 1)
                       if anchor[s] and anchor[s + 1:s + cfg.window].sum() >= cfg.min_window_valid],
                      dtype=np.int64)
    return {"t": t, "pos": pos, "anchor": anchor, "holdout": tr.holdout,
            "dt": dt, "tau": np.arange(cfg.window, dtype=np.float32) * dt, "starts": starts}


def _to_tensors(d, device):
    return {
        "pos": torch.as_tensor(d["pos"], device=device),
        "pos_nanfree": torch.as_tensor(np.nan_to_num(d["pos"]), device=device),
        "t": torch.as_tensor(d["t"].astype(np.float32), device=device),
        "anchor": torch.as_tensor(d["anchor"], device=device),
        "holdout": torch.as_tensor(d["holdout"], device=device),
        "tau": torch.as_tensor(d["tau"], device=device),
    }


def _window_index(starts, cfg, device):
    s = torch.as_tensor(starts, dtype=torch.long, device=device)
    idx = s[:, None] + torch.arange(cfg.window, device=device)[None, :]
    return s, idx


def _window_loss(model, dts, starts, cfg, mask_key="anchor"):
    s, idx = _window_index(starts, cfg, dts["pos"].device)
    mask = dts[mask_key][idx]
    mask[:, 0] = False
    keep = mask.sum(1) > 0
    if not bool(keep.any()):
        return None
    s, idx, mask = s[keep], idx[keep], mask[keep]
    y0 = torch.stack([dts["pos"][s, 0], dts["pos"][s, 1], dts["t"][s]], dim=-1)
    sol = odeint(_WindowFunc(model), y0, dts["tau"], rtol=cfg.rtol, atol=cfg.atol)
    pred = sol[:, :, :2].permute(1, 0, 2)
    targets = dts["pos_nanfree"][idx]
    m = mask[..., None].float()
    per_win = ((pred - targets).abs() * m).sum(dim=(1, 2)) / (m.sum(dim=(1, 2)) * 2 + 1e-8)
    return per_win.mean()


def _val_starts(d, cfg):
    hold, anchor, w = d["holdout"], d["anchor"], cfg.window
    cand = np.array([s for s in range(len(d["t"]) - w + 1)
                     if anchor[s] and hold[s + 1:s + w].sum() >= 1], dtype=np.int64)
    if cand.size == 0:
        return cand
    rng = np.random.default_rng([cfg.seed, 7, 7])
    k = min(32, cand.size)
    return rng.choice(cand, size=k, replace=False)


def _save_ckpt(path, model, tr, cfg, steps, best_val, train_time, early_stop, width, done=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "state_dict": model.state_dict(),
        "width": int(width),
        "config": asdict(cfg),
        "flight": int(tr.flight),
        "pigeon": int(tr.pigeon_id),
        "condition": str(tr.condition),
        "norm": {"t_ref": float(tr.t_ref), "cx": float(tr.cx),
                 "cy": float(tr.cy), "scale": float(tr.scale)},
        "steps": int(steps),
        "best_val": None if best_val is None else float(best_val),
        "train_time": float(train_time),
        "early_stop": bool(early_stop),
        "done": bool(done),
        "torch_version": torch.__version__,
    }, tmp)
    tmp.replace(path)


def is_done(path):
    if not Path(path).exists():
        return False
    try:
        return bool(torch.load(path, map_location="cpu", weights_only=False).get("done", False))
    except Exception:
        return False


def fit_track(tr, cfg, device, out_path, force=False):
    """训练一条轨迹；已完成的 checkpoint 且不 force 时返回 None，半截的会重训。"""
    if is_done(out_path) and not force:
        return None
    t0 = time.time()
    torch.manual_seed(cfg.seed + 100003 * int(tr.flight) + int(tr.pigeon_id))
    rng = np.random.default_rng([cfg.seed, int(tr.flight), int(tr.pigeon_id)])
    d = prepare_track(tr, cfg)
    if d["starts"].size == 0:
        return {"status": "no_window", "steps": 0, "best_val": None,
                "train_time": 0.0, "early_stop": False}

    model = make_model(cfg, device)
    dts = _to_tensors(d, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_steps, eta_min=cfg.lr * 0.01)
    vstarts = _val_starts(d, cfg)
    best, best_state, bad, early_stop, steps = float("inf"), None, 0, False, 0
    pat_evals = max(1, cfg.patience // cfg.eval_every)

    for step in range(1, cfg.max_steps + 1):
        pick = rng.choice(d["starts"], size=cfg.batch, replace=d["starts"].size < cfg.batch)
        loss = _window_loss(model, dts, pick, cfg, "anchor")
        if loss is None:
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        steps = step

        if step % cfg.eval_every == 0:
            with torch.no_grad():
                val = _window_loss(model, dts, vstarts, cfg, "holdout") if vstarts.size else None
            if val is not None:
                v = float(val.item())
                if v < best - cfg.min_delta:
                    best, bad = v, 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= pat_evals:
                        early_stop = True
        if step % cfg.save_every == 0:
            _save_ckpt(out_path, model, tr, cfg, step, best if np.isfinite(best) else None,
                       time.time() - t0, early_stop, cfg.width)
        if early_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _save_ckpt(out_path, model, tr, cfg, steps, best if np.isfinite(best) else None,
               time.time() - t0, early_stop, cfg.width, done=True)
    return {"status": "done", "steps": steps, "best_val": None if not np.isfinite(best) else best,
            "train_time": time.time() - t0, "early_stop": early_stop}


def predict_track(tr, ckpt_path, device, rtol=None, atol=None):
    """从首个 anchor 起积分到轨迹末尾，返回全帧稠密预测（米）与 Nfe。"""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = BenchConfig(**{k: v for k, v in ck["config"].items()
                         if k in BenchConfig.__dataclass_fields__})
    model = ODEFunc(ck["width"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    anchor = tr.valid & ~tr.holdout
    start = int(np.flatnonzero(anchor)[0])
    tx = torch.as_tensor(tr.norm_t(tr.t)[start:].astype(np.float32), device=device)
    y0 = torch.as_tensor(np.stack(tr.norm_xy(tr.x[start], tr.y[start])).astype(np.float32), device=device)

    counter = _Counter(model)
    with torch.no_grad():
        sol = odeint(counter, y0, tx, rtol=rtol or cfg.rtol, atol=atol or cfg.atol)

    pred = np.full((len(tr.t), 2), np.nan)
    pred[start:] = sol.detach().cpu().numpy()
    px, py = tr.denorm_xy(pred[:, 0], pred[:, 1])
    return px, py, int(counter.n), start
