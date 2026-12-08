"""成对几何量：距离、局部系、权重与掩码（torch）。"""
import torch

EPS = 1e-8


def conspecific_pairs(pos, vel, active, R, p=2.0):
    """pos/vel: (B,N,2), active: (B,N)。返回 i 相对 j 的几何量。"""
    B, N, _ = pos.shape
    delta = pos[:, :, None, :] - pos[:, None, :, :]       # i - j
    d = torch.linalg.norm(delta, dim=-1)
    ds = d.clamp_min(EPS)
    unit = delta / ds.unsqueeze(-1)

    eye = torch.eye(N, dtype=torch.bool, device=pos.device)[None]
    pair = active[:, :, None] & active[:, None, :] & ~eye
    mask = pair & (d < R)

    rel = (d / R).clamp(max=1.0 - 1e-4)
    w = (1.0 - rel * rel).clamp_min(EPS) ** p * mask.float()

    u = vel[:, :, None, :] - vel[:, None, :, :]            # v_i - v_j
    u_par = (u * unit).sum(-1)
    u_perp = unit[..., 0] * u[..., 1] - unit[..., 1] * u[..., 0]
    w_sum = w.sum(-1)
    has = active & (w_sum > 0)
    return {"d": d, "unit": unit, "u_par": u_par, "u_perp": u_perp,
            "mask": mask, "w": w, "w_sum": w_sum, "has": has}


def falcon_pairs(pos, vel, active, fpos, fvel, fvalid, R, sigma):
    """fpos/fvel: (B,2), fvalid: (B,)。方向由天敌指向个体。"""
    delta = pos - fpos[:, None, :]
    d = torch.linalg.norm(delta, dim=-1)
    ds = d.clamp_min(EPS)
    unit = delta / ds.unsqueeze(-1)
    mask = active & fvalid[:, None] & (d < R)
    w = torch.exp(-(d / sigma) ** 2) * mask.float()
    u = vel - fvel[:, None, :]
    u_par = (u * unit).sum(-1)
    u_perp = unit[..., 0] * u[..., 1] - unit[..., 1] * u[..., 0]
    return {"d": d, "unit": unit, "u_par": u_par, "u_perp": u_perp,
            "mask": mask, "w": w}


def local_to_global(unit, acc_pair):
    """(g_parallel, g_perp) -> g_parallel * unit + g_perp * unit_perp。"""
    perp = torch.stack([-unit[..., 1], unit[..., 0]], dim=-1)
    return acc_pair[..., 0:1] * unit + acc_pair[..., 1:2] * perp


def weighted_mean(acc_pair, w, w_sum):
    return (acc_pair * w.unsqueeze(-1)).sum(1) / w_sum.clamp_min(EPS).unsqueeze(-1)
