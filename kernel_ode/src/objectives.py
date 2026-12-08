"""训练目标：加速度回归、鸟→飞行等权位置/速度损失、截断 BPTT。"""
import numpy as np
import torch

from geometry import conspecific_pairs, falcon_pairs
from rollout import init_state, rollout_window, rollout_chunk, rk4_step

WINDOW_KEYS = ("pos", "vel", "mask", "vel_mask", "init_pos", "init_vel",
               "init_active", "inj_mask", "inj_pos", "inj_vel",
               "falcon_pos", "falcon_vel", "falcon_valid", "dt")
FRAME_KEYS = ("pos", "vel", "active", "accel", "accel_mask",
              "falcon_pos", "falcon_vel", "falcon_valid")

EPS = 1e-8


def to_tensors(batch, device, keys):
    out = {}
    for k in keys:
        if k in batch:
            out[k] = torch.as_tensor(batch[k], device=device)
    return out


def masked_l1(pred, target, mask):
    m = mask.unsqueeze(-1).float()
    return ((pred - target).abs() * m).sum() / (m.sum() * 2 + EPS)


def cell_weights(valid):
    """(B,L,N) bool -> 每窗口权重和=1，且每个鸟的总权重相等。"""
    cell = valid.float()
    per_bird = cell.sum(1)                                  # (B,N)
    n_birds = (per_bird > 0).sum(1)                         # (B,)
    denom = per_bird.clamp_min(1).unsqueeze(1) * n_birds.clamp_min(1)[:, None, None]
    return cell / denom


def _axis_l1(pred, target):
    return (pred - target).abs().mean(-1)                   # (B,L,N)


def window_terms(model, batch, use_falcon=True):
    """整段 rollout；返回 (位置项, 速度项)，均已按 R、U 无量纲化。"""
    pred, vpred, active, _ = rollout_window(model, batch, use_falcon=use_falcon)
    valid = batch["mask"] & active & ~batch["inj_mask"]
    vvalid = valid & batch["vel_mask"]
    wp = cell_weights(valid)
    wv = cell_weights(vvalid)
    pos = (_axis_l1(pred, batch["pos"]) * wp).sum((1, 2)).mean()
    vel = (_axis_l1(vpred, batch["vel"]) * wv).sum((1, 2)).mean()
    return pos / model.cfg.R, vel / model.cfg.U


def window_loss(model, batch, lam, use_falcon=True):
    pos, vel = window_terms(model, batch, use_falcon=use_falcon)
    return pos + lam * vel


def window_loss_truncated(model, batch, chunk, lam, use_falcon=True,
                          do_backward=True):
    """按 chunk 帧分段反传；返回整段加权 loss（不再按块数除）。"""
    L = batch["pos"].shape[1]
    B = batch["pos"].shape[0]
    valid = batch["mask"] & ~batch["inj_mask"]
    vvalid = valid & batch["vel_mask"]
    wp = cell_weights(valid)
    wv = cell_weights(vvalid)
    state = init_state(batch)
    total = 0.0
    for k0 in range(0, L, chunk):
        k1 = min(L, k0 + chunk)
        if k0 > 0:
            dt = batch["dt"][:, None, None]
            state = rk4_step(model, state, dt,
                             batch["falcon_pos"][:, k0 - 1],
                             batch["falcon_vel"][:, k0 - 1],
                             batch["falcon_valid"][:, k0 - 1], use_falcon)
        pred, vpred, active, state = rollout_chunk(model, state, batch, k0, k1,
                                                   use_falcon)
        gate = active & ~batch["inj_mask"][:, k0:k1]
        err_p = _axis_l1(pred, batch["pos"][:, k0:k1]) * gate
        err_v = _axis_l1(vpred, batch["vel"][:, k0:k1]) * gate
        loss = ((err_p * wp[:, k0:k1]).sum((1, 2)) / model.cfg.R
                + lam * (err_v * wv[:, k0:k1]).sum((1, 2)) / model.cfg.U).sum() / B
        if do_backward:
            loss.backward()
        total += float(loss.detach())
        state = state.detach()
    return total


def stage0a_loss(model, batch, cfg):
    g = conspecific_pairs(batch["pos"], batch["vel"], batch["active"], cfg.R)
    acc = model.conspecific_accel(batch["pos"], batch["vel"], batch["active"])
    mask = batch["accel_mask"] & g["has"]
    return masked_l1(acc, batch["accel"], mask)


def stage0b_loss(model, batch, cfg):
    with torch.no_grad():
        acc_f = model.conspecific_accel(batch["pos"], batch["vel"], batch["active"])
    residual = batch["accel"] - acc_f
    acc_fp = model.falcon_accel(batch["pos"], batch["vel"], batch["active"],
                                batch["falcon_pos"], batch["falcon_vel"],
                                batch["falcon_valid"])
    g = falcon_pairs(batch["pos"], batch["vel"], batch["active"],
                     batch["falcon_pos"], batch["falcon_vel"],
                     batch["falcon_valid"], cfg.falcon_R, cfg.falcon_sigma)
    gc = conspecific_pairs(batch["pos"], batch["vel"], batch["active"], cfg.R)
    mask = batch["accel_mask"] & g["mask"] & gc["has"]
    return masked_l1(acc_fp, residual, mask)


def frame_samples(fd, mask_name="train_mask", require_accel=True):
    m = getattr(fd, mask_name).copy()
    if require_accel:
        m &= fd.accel_mask
    return [(fd, int(k)) for k in np.flatnonzero(m.any(axis=1))]


def near_falcon_samples(fd, cfg, mask_name="train_mask"):
    if not fd.falcon_valid.any():
        return []
    d = np.hypot(fd.pos[..., 0] - fd.falcon_pos[:, None, 0],
                 fd.pos[..., 1] - fd.falcon_pos[:, None, 1])
    m = getattr(fd, mask_name) & fd.accel_mask & fd.falcon_valid[:, None] \
        & (d < cfg.model.falcon_R)
    return [(fd, int(k)) for k in np.flatnonzero(m.any(axis=1))]
