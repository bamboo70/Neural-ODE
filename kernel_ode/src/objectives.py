"""训练目标：加速度回归、masked 位置 L1、截断 BPTT。"""
import numpy as np
import torch

from geometry import conspecific_pairs, falcon_pairs
from rollout import init_state, inject_frame, rollout_window, rollout_chunk, rk4_step

WINDOW_KEYS = ("pos", "mask", "init_pos", "init_vel", "init_active",
               "inj_mask", "inj_pos", "inj_vel", "falcon_pos", "falcon_vel",
               "falcon_valid", "dt")
FRAME_KEYS = ("pos", "vel", "active", "accel", "accel_mask",
              "falcon_pos", "falcon_vel", "falcon_valid")


def to_tensors(batch, device, keys):
    out = {}
    for k in keys:
        if k in batch:
            out[k] = torch.as_tensor(batch[k], device=device)
    return out


def masked_l1(pred, target, mask):
    m = mask.unsqueeze(-1).float()
    return ((pred - target).abs() * m).sum() / (m.sum() * 2 + 1e-8)


def window_loss(model, batch, use_falcon=True):
    pred, active, _ = rollout_window(model, batch, use_falcon=use_falcon)
    mask = batch["mask"] & active
    return masked_l1(pred, batch["pos"], mask)


def window_loss_truncated(model, batch, chunk, use_falcon=True):
    """按 chunk 帧分段反传；返回累计 loss（float）。状态在块间 detach。"""
    L = batch["pos"].shape[1]
    n_chunks = max(1, (L + chunk - 1) // chunk)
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
        pred, state = rollout_chunk(model, state, batch, k0, k1, use_falcon)
        mask = batch["mask"][:, k0:k1]
        if bool(mask.any()):
            loss = masked_l1(pred, batch["pos"][:, k0:k1], mask) / n_chunks
            loss.backward()
            total += float(loss.item())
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
