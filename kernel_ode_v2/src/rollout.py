"""逐帧 RK4 + teacher forcing 积分；整段严格 rollout、轨迹保存与评测器。

模式：
  * tf：逐鸟 teacher forcing（焦点鸟自身状态积分，邻居每帧取真值，缺失邻居剔除）——
    训练、阶段 2 早停、轨迹保存共用；
  * coupled：全群联积（所有鸟用模型输出）——评测 rollout 发散时的后备。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common.metrics import rmse
from config import ACCEL_MAX
from data import full_tensors

FALCON_KEYS = ("ok", "x", "y", "h", "vx", "vy", "vh",
               "pred_dist", "pred_rate", "pred_finite")


@dataclass
class FlockState:
    pos: torch.Tensor    # (1,N,2)
    vel: torch.Tensor    # (1,N,2)
    active: torch.Tensor  # (1,N) bool

    def detach(self):
        return FlockState(self.pos.detach(), self.vel.detach(), self.active)


def to_device(win, device):
    """numpy 窗口字典 -> 同结构 torch 张量字典。"""
    out = {}
    for k, v in win.items():
        if isinstance(v, dict):
            out[k] = to_device(v, device)
        elif isinstance(v, (np.ndarray, np.generic)):
            out[k] = torch.as_tensor(v, device=device)
        else:
            out[k] = v
    return out


def _frame(win, k):
    """窗口第 k 帧真值（falcon 按 (1,) / (1,N) 切片，与模型 (B,N) 约定一致）。"""
    return {
        "pos_t": win["pos_t"][k],
        "vel_t": win["vel_t"][k],
        "heading": win["heading"][k],
        "heading_ok": win["heading_ok"][k],
        "nbr": win["vel_ok"][k],
        "falcon": {key: win["falcon"][key][k:k + 1] for key in FALCON_KEYS},
    }


def _deriv(model, state, frame, use_falcon, mode):
    heading = frame["heading"][None]
    heading_ok = frame["heading_ok"][None]
    if mode == "tf":
        pos_t = frame["pos_t"][None]
        vel_t = frame["vel_t"][None]
        nbr = frame["nbr"][None]
    else:
        pos_t = state.pos
        vel_t = state.vel
        nbr = state.active
    acc = model.accel(state.pos, state.vel, heading, heading_ok,
                      pos_t, vel_t, nbr,
                      falcon=frame["falcon"], use_falcon=use_falcon)
    acc = torch.clamp(acc, -ACCEL_MAX, ACCEL_MAX)
    return state.vel, acc


def rk4_step(model, state, frame, dt, use_falcon, mode):
    k1v, k1a = _deriv(model, state, frame, use_falcon, mode)
    s2 = FlockState(state.pos + 0.5 * dt * k1v,
                    state.vel + 0.5 * dt * k1a, state.active)
    k2v, k2a = _deriv(model, s2, frame, use_falcon, mode)
    s3 = FlockState(state.pos + 0.5 * dt * k2v,
                    state.vel + 0.5 * dt * k2a, state.active)
    k3v, k3a = _deriv(model, s3, frame, use_falcon, mode)
    s4 = FlockState(state.pos + dt * k3v,
                    state.vel + dt * k3a, state.active)
    k4v, k4a = _deriv(model, s4, frame, use_falcon, mode)
    pos = state.pos + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    vel = state.vel + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
    return FlockState(pos, vel, state.active)


def inject_frame(state, win, k):
    m = win["inj"][k][None]
    if bool(m.any()):
        state.pos = torch.where(m.unsqueeze(-1), win["inj_pos"][k][None],
                                state.pos)
        state.vel = torch.where(m.unsqueeze(-1), win["inj_vel"][k][None],
                                state.vel)
        state.active = state.active | m


def rollout_window(model, win, use_falcon=True, mode="tf"):
    """在窗口上积分；返回逐帧位置/速度/active/inj（均为 (L,N,*)）。"""
    L = win["pos_t"].shape[0]
    N = win["pos_t"].shape[1]
    dev = win["pos_t"].device
    dt = win["dt"]
    state = FlockState(
        torch.zeros(1, N, 2, device=dev, dtype=win["pos_t"].dtype),
        torch.zeros(1, N, 2, device=dev, dtype=win["pos_t"].dtype),
        torch.zeros(1, N, dtype=torch.bool, device=dev),
    )
    pos_seq, vel_seq, act_seq, inj_seq = [], [], [], []
    for k in range(L):
        if k > 0:
            state = rk4_step(model, state, _frame(win, k - 1), dt,
                             use_falcon, mode)
        inject_frame(state, win, k)
        pos_seq.append(state.pos[0])
        vel_seq.append(state.vel[0])
        act_seq.append(state.active[0])
        inj_seq.append(win["inj"][k])
    return (torch.stack(pos_seq, 0), torch.stack(vel_seq, 0),
            torch.stack(act_seq, 0), torch.stack(inj_seq, 0), state)


def rollout_full_tf(model, fd, device, use_falcon=True, mode="tf"):
    """整段 rollout：每鸟首个观测帧注入一次、之后不重置。

    返回 (pred_pos, pred_vel, active, inj) numpy 数组与起始帧号。
    """
    win = to_device(full_tensors(fd), device)
    pred_pos, pred_vel, active, inj, _ = rollout_window(
        model, win, use_falcon=use_falcon, mode=mode)
    return (pred_pos.detach().cpu().numpy(),
            pred_vel.detach().cpu().numpy(),
            active.detach().cpu().numpy(),
            inj.detach().cpu().numpy(),
            int(win["start"]))


def save_trajectories(model, fds, out_dir, device, use_falcon=True, mode="tf"):
    """轨迹级保存清单（先训后评前提一）：test/val 每鸟每帧预测位置/速度 + 真值与掩码。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fd in fds:
        pred_pos, pred_vel, active, inj, start = rollout_full_tf(
            model, fd, device, use_falcon=use_falcon, mode=mode)
        np.savez(
            out_dir / f"flight_{fd.flight:03d}.npz",
            flight=int(fd.flight),
            condition=str(fd.condition),
            times=fd.t[start:].astype(np.float32),
            pigeon_ids=fd.pigeon_ids,
            dt=float(fd.dt),
            pred_pos=pred_pos.astype(np.float32),
            pred_vel=pred_vel.astype(np.float32),
            true_pos=np.nan_to_num(fd.pos[start:], nan=0.0).astype(np.float32),
            true_vel=np.nan_to_num(fd.vel[start:], nan=0.0).astype(np.float32),
            observed=fd.observed[start:],
            heading_ok=np.isfinite(fd.heading[start:]),
            falcon_ok=fd.falcon_ok[start:],
            injected=inj,
            active=active,
        )


def val_rollout_rmse(model, fds, device, use_falcon=True, mode="tf"):
    """阶段 2 早停：val 飞行整段 rollout 逐鸟 RMSE，p/c 中位再平均。"""
    model.eval()
    scores = {"p": [], "c": []}
    with torch.no_grad():
        for fd in fds:
            pred_pos, _, active, _, start = rollout_full_tf(
                model, fd, device, use_falcon=use_falcon, mode=mode)
            mask = (fd.observed[start:] & np.isfinite(fd.heading[start:])
                    & active & np.isfinite(pred_pos).all(-1))
            true = np.nan_to_num(fd.pos[start:], nan=0.0)
            for j in range(fd.n_birds):
                m = mask[:, j]
                if m.any():
                    scores[fd.condition].append(
                        rmse(pred_pos[:, j], true[:, j], m))
    model.train()
    med = {c: (float(np.median(v)) if v else float("nan"))
           for c, v in scores.items()}
    vals = [x for x in med.values() if np.isfinite(x)]
    return (float(np.mean(vals)) if vals else None), med


def eval_turn_1s(model, fd, device, n_steps=5):
    """0a 转弯诊断：1 s 常加速度预测转角 vs 真值（批次 2 验收用）。

    对每个加速度有效且前后速度可用的观测帧/鸟，用该帧预测加速度
    v1 = v0 + a·dt·n_steps 外推 1 s，与真值 v(t+n_steps·dt) 比转角。
    """
    from data import frame_batch

    dt = fd.dt
    obs_vel = fd.observed & np.isfinite(fd.vel).all(-1)
    pred_ang, true_ang = [], []
    frames = [k for k in range(fd.n_frames - n_steps)
              if fd.accel_mask[k].any()]
    model.eval()
    with torch.no_grad():
        for k in frames:
            batch = to_device(frame_batch([(fd, k)]), device)
            acc = model.accel(
                batch["pos"], batch["vel"], batch["heading"],
                batch["heading_ok"], batch["pos"], batch["vel"],
                batch["vel_ok"], falcon=None, use_falcon=False)[0]
            acc = acc.cpu().numpy()
            m = (fd.accel_mask[k] & np.isfinite(fd.heading[k]) & obs_vel[k]
                 & obs_vel[k + n_steps])
            for j in np.flatnonzero(m):
                v0 = fd.vel[k, j]
                vp = v0 + acc[j] * dt * n_steps
                vt = fd.vel[k + n_steps, j]
                pred_ang.append(_angle_deg(v0, vp))
                true_ang.append(_angle_deg(v0, vt))
    model.train()
    pa, ta = np.asarray(pred_ang), np.asarray(true_ang)
    if pa.size == 0:
        return {"n": 0}
    return {
        "n": int(pa.size),
        "pred_median": float(np.median(pa)),
        "true_median": float(np.median(ta)),
        "pred_p90": float(np.percentile(pa, 90)),
        "true_p90": float(np.percentile(ta, 90)),
    }


def _angle_deg(u, v):
    dot = u[0] * v[0] + u[1] * v[1]
    cross = u[0] * v[1] - u[1] * v[0]
    return float(np.degrees(np.arctan2(cross, dot)))
