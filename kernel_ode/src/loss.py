"""训练目标：0a/0b-lite 单帧回归与窗口位置/速度损失。

窗口损失合同（设计文档 §5）：
  ℓ_win = 1/L Σ_k (1/N_k) Σ_i ( |Δp|₁/2/σ₀ + λ·|Δv|₁/2/U )
  * 帧内等权 → 帧间平均 → 窗（航班）等权 → 步；N_k 为该帧进损失鸟数；
  * 注入帧与缺 heading 帧不进损失；λ = pos/vel 比 clamp[0, 10]，每阶段开局标一次。
"""
import numpy as np
import torch

from config import U
from rollout import (FlockState, _frame, inject_frame, rk4_step,
                     rollout_window, to_device)

EPS = 1e-8


def masked_l1(pred, target, mask):
    m = mask.unsqueeze(-1).float()
    return ((pred - target).abs() * m).sum() / (m.sum() * 2 + EPS)


def stage0a_loss(model, batch):
    """0a：单帧加速度 L1（m/s² 无归一化）。

    mask = 加速度有效 & heading/速度有限 & 帧内至少 1 个观测邻居。
    """
    n = batch["observed"] & batch["vel_ok"]
    has_nbr = (n.sum(1)[:, None] - n.float()) >= 1.0
    pred = model.accel(batch["pos"], batch["vel"], batch["heading"],
                       batch["heading_ok"], batch["pos"], batch["vel"],
                       batch["vel_ok"], falcon=None, use_falcon=False)
    mask = batch["accel_mask"] & batch["heading_ok"] & batch["vel_ok"] & has_nbr
    return masked_l1(pred, batch["accel"], mask)


def stage0b_loss(model, batch):
    """0b-lite：目标 = a_true − 冻结部分预测；只训 f'（冻结由调用方完成）。"""
    with torch.no_grad():
        base = model.self_and_conspecific(
            batch["pos"], batch["vel"], batch["heading"], batch["heading_ok"],
            batch["pos"], batch["vel"], batch["vel_ok"])
    residual = batch["accel"] - base
    pred = model.falcon_accel(batch["pos"], batch["vel"], batch["heading"],
                              batch["heading_ok"], batch["falcon"])
    falcon = batch["falcon"]
    mask = (batch["accel_mask"] & batch["heading_ok"] & batch["observed"]
            & batch["vel_ok"] & falcon["ok"][:, None])
    return masked_l1(pred, residual, mask)


def _frame_terms(pred_pos, pred_vel, pos_t, vel_t, mask, vmask, cfg):
    L = pred_pos.shape[0]
    n_k = mask.sum(1).clamp_min(1).float()
    pos_err = (pred_pos - pos_t).abs().sum(-1) * 0.5 / cfg.train.loss_pos_scale
    vel_err = (pred_vel - vel_t).abs().sum(-1) * 0.5 / U
    pos_term = ((pos_err * mask.float()).sum(1) / n_k).sum() / L
    vel_term = ((vel_err * vmask.float()).sum(1) / n_k).sum() / L
    return pos_term, vel_term


def window_terms(model, win, use_falcon=True, mode="tf"):
    pred_pos, pred_vel, active, inj, _ = rollout_window(
        model, win, use_falcon=use_falcon, mode=mode)
    mask = active & win["observed"] & win["heading_ok"] & ~inj
    vmask = mask & win["vel_ok"]
    return _frame_terms(pred_pos, pred_vel, win["pos_t"], win["vel_t"],
                        mask, vmask, model.cfg)


def attn_penalty(model, clear=True):
    """λ_attn·mean(δ²)（开门费）：取自模型捕获的 δ 缓存并清空；未捕获 → (None, None)。"""
    if model.delta is None or not model._attn_buf:
        return None, None
    ds = torch.cat([d.reshape(-1) for d in model._attn_buf])
    mean2 = (ds ** 2).mean()
    if clear:
        model._attn_buf.clear()
    return model.cfg.model.attn_lambda * mean2, mean2


def window_loss(model, win, lam, use_falcon=True, mode="tf", with_pen=True):
    """with_pen=False：评估口径裸损失——开门费是正则项，不进 val/早停判据。"""
    if model.delta is not None:
        model.start_attn_capture()
    pos, vel = window_terms(model, win, use_falcon=use_falcon, mode=mode)
    pen, _ = attn_penalty(model)
    model.end_attn_capture()
    attn = float(pen.detach()) if pen is not None else 0.0
    loss = pos + lam * vel + (pen if (pen is not None and with_pen) else 0.0)
    return loss, pos, vel, attn


def window_loss_truncated(model, win, chunk, lam, denom=1.0,
                          use_falcon=True, mode="tf"):
    """阶段 2：按 chunk 帧分段反传；每段按全窗长度 L 归一化，总和 = ℓ_win/denom。

    开门费按 chunk 分段加入（δ 缓存随 chunk 清空）。返回 (total, attn_total)。
    """
    L = win["pos_t"].shape[0]
    N = win["pos_t"].shape[1]
    dev = win["pos_t"].device
    dt = win["dt"]
    cfg = model.cfg
    if model.delta is not None:
        model.start_attn_capture()
    state = FlockState(
        torch.zeros(1, N, 2, device=dev, dtype=win["pos_t"].dtype),
        torch.zeros(1, N, 2, device=dev, dtype=win["pos_t"].dtype),
        torch.zeros(1, N, dtype=torch.bool, device=dev),
    )
    total = 0.0
    attn_total = 0.0
    for k0 in range(0, L, chunk):
        k1 = min(L, k0 + chunk)
        if k0 > 0:
            state = rk4_step(model, state, _frame(win, k0 - 1), dt,
                             use_falcon, mode).detach()
        pos_seq, vel_seq, act_seq, inj_seq = [], [], [], []
        for k in range(k0, k1):
            if k > k0:
                state = rk4_step(model, state, _frame(win, k - 1), dt,
                                 use_falcon, mode)
            inject_frame(state, win, k)
            pos_seq.append(state.pos[0])
            vel_seq.append(state.vel[0])
            act_seq.append(state.active[0])
            inj_seq.append(win["inj"][k])
        pred_pos = torch.stack(pos_seq, 0)
        pred_vel = torch.stack(vel_seq, 0)
        active = torch.stack(act_seq, 0)
        inj = torch.stack(inj_seq, 0)
        mask = (active & win["observed"][k0:k1] & win["heading_ok"][k0:k1]
                & ~inj)
        vmask = mask & win["vel_ok"][k0:k1]
        n_k = mask.sum(1).clamp_min(1).float()
        pos_err = ((pred_pos - win["pos_t"][k0:k1]).abs().sum(-1) * 0.5
                   / cfg.train.loss_pos_scale)
        vel_err = (pred_vel - win["vel_t"][k0:k1]).abs().sum(-1) * 0.5 / U
        chunk_loss = (((pos_err * mask.float()).sum(1) / n_k).sum()
                      + lam * ((vel_err * vmask.float()).sum(1) / n_k).sum()) \
            / L / denom
        pen, _ = attn_penalty(model)
        if pen is not None:
            chunk_loss = chunk_loss + pen / denom
            attn_total += float(pen.detach()) / denom
        chunk_loss.backward()
        total += float(chunk_loss.detach()) * denom
        state = state.detach()
    model.end_attn_capture()
    return total, attn_total


@torch.no_grad()
def calibrate_lambda(model, wins, device, use_falcon=True, mode="tf"):
    """λ = 开局 pos/vel 项比值，clamp[0, lam_max]。wins: numpy 窗口字典列表。"""
    if not wins:
        return 1.0, 0.0, 0.0
    model.eval()
    ps, vs = [], []
    for win in wins:
        t = to_device(win, device)
        p, v = window_terms(model, t, use_falcon=use_falcon, mode=mode)
        ps.append(float(p))
        vs.append(float(v))
    model.train()
    pos, vel = float(np.mean(ps)), float(np.mean(vs))
    lam = float(min(max(pos / max(vel, 1e-6), 0.0), model.cfg.train.lam_max))
    return lam, pos, vel
