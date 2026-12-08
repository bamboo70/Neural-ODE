"""固定步 RK4 整群 rollout；所有状态改写集中在这里。"""
from dataclasses import dataclass

import torch


@dataclass
class FlockState:
    pos: torch.Tensor    # (B,N,2)
    vel: torch.Tensor    # (B,N,2)
    active: torch.Tensor  # (B,N) bool

    def detach(self):
        return FlockState(self.pos.detach(), self.vel.detach(), self.active)


def init_state(batch):
    return FlockState(batch["init_pos"], batch["init_vel"], batch["init_active"])


def inject_frame(state, batch, k):
    m = batch["inj_mask"][:, k]
    if bool(m.any()):
        state.pos = torch.where(m.unsqueeze(-1), batch["inj_pos"][:, k], state.pos)
        state.vel = torch.where(m.unsqueeze(-1), batch["inj_vel"][:, k], state.vel)
        state.active = state.active | m


def _deriv(model, state, fpos, fvel, fvalid, use_falcon):
    acc = model(state.pos, state.vel, state.active, fpos, fvel, fvalid,
                use_falcon=use_falcon)
    return state.vel, acc


def rk4_step(model, state, dt, fpos, fvel, fvalid, use_falcon):
    k1v, k1a = _deriv(model, state, fpos, fvel, fvalid, use_falcon)
    s2 = FlockState(state.pos + 0.5 * dt * k1v,
                    state.vel + 0.5 * dt * k1a, state.active)
    k2v, k2a = _deriv(model, s2, fpos, fvel, fvalid, use_falcon)
    s3 = FlockState(state.pos + 0.5 * dt * k2v,
                    state.vel + 0.5 * dt * k2a, state.active)
    k3v, k3a = _deriv(model, s3, fpos, fvel, fvalid, use_falcon)
    s4 = FlockState(state.pos + dt * k3v,
                    state.vel + dt * k3a, state.active)
    k4v, k4a = _deriv(model, s4, fpos, fvel, fvalid, use_falcon)
    pos = state.pos + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    vel = state.vel + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
    return FlockState(pos, vel, state.active)


def rollout_window(model, batch, use_falcon=True):
    """从 batch 第 0 帧积分到末尾；返回逐帧位置、速度、active 与最终状态。"""
    state = init_state(batch)
    L = batch["pos"].shape[1]
    pos_seq, vel_seq, active_seq = [], [], []
    for k in range(L):
        if k > 0:
            dt = batch["dt"][:, None, None]
            state = rk4_step(model, state, dt,
                             batch["falcon_pos"][:, k - 1],
                             batch["falcon_vel"][:, k - 1],
                             batch["falcon_valid"][:, k - 1], use_falcon)
        inject_frame(state, batch, k)
        pos_seq.append(state.pos)
        vel_seq.append(state.vel)
        active_seq.append(state.active)
    return torch.stack(pos_seq, 1), torch.stack(vel_seq, 1), \
        torch.stack(active_seq, 1), state


def rollout_chunk(model, state, batch, k0, k1, use_falcon=True):
    """从已有状态在 [k0,k1) 上积分；返回位置/速度/active 序列与新状态。"""
    pos_seq, vel_seq, active_seq = [], [], []
    for k in range(k0, k1):
        if k > k0:
            dt = batch["dt"][:, None, None]
            state = rk4_step(model, state, dt,
                             batch["falcon_pos"][:, k - 1],
                             batch["falcon_vel"][:, k - 1],
                             batch["falcon_valid"][:, k - 1], use_falcon)
        inject_frame(state, batch, k)
        pos_seq.append(state.pos)
        vel_seq.append(state.vel)
        active_seq.append(state.active)
    return torch.stack(pos_seq, 1), torch.stack(vel_seq, 1), \
        torch.stack(active_seq, 1), state
