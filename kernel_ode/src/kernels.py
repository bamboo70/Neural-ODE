"""同类交互核 f 与天敌核 f'。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from geometry import conspecific_pairs, falcon_pairs, local_to_global, weighted_mean


def _mlp(in_dim, width, depth, zero_out=False):
    layers, d = [], in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    out = nn.Linear(d, 2)
    layers.append(out)
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.1)
            nn.init.constant_(m.bias, 0.0)
    if zero_out:
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
    return net


class KernelModel(nn.Module):
    """dx/dt = v, dv/dt = 同类加权平均 f + 天敌 f'。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.f = _mlp(3, cfg.width, cfg.depth)
        self.fp = _mlp(3, cfg.width, cfg.depth, zero_out=cfg.zero_init_falcon)
        p0 = max(float(cfg.w_p_init), 1e-3)
        self.log_p = nn.Parameter(torch.tensor(math.log(math.expm1(p0))))
        self.gain = nn.Sequential(
            nn.Linear(2, cfg.gain_hidden), nn.SiLU(), nn.Linear(cfg.gain_hidden, 1))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def w_power(self):
        return F.softplus(self.log_p)

    def _gain(self, g, vel):
        m = g["mask"].float()
        n = m.sum(-1)                                       # (B,N)
        speed = torch.linalg.norm(vel, dim=-1, keepdim=True).clamp_min(1e-8)
        uv = vel / speed
        s = torch.einsum("bij,bjd->bid", m, uv)
        pol = torch.linalg.norm(s, dim=-1) / n.clamp_min(1.0)
        feat = torch.stack([n / 10.0, pol], dim=-1)
        return torch.exp(torch.clamp(self.gain(feat), -4.0, 4.0))

    def conspecific_accel(self, pos, vel, active):
        c = self.cfg
        g = conspecific_pairs(pos, vel, active, c.R, p=self.w_power())
        feat = torch.stack([g["d"] / c.R, g["u_par"] / c.U,
                            g["u_perp"] / c.U], dim=-1)
        raw = local_to_global(g["unit"], self.f(feat) * c.accel_scale)
        acc = weighted_mean(raw, g["w"], g["w_sum"])
        if c.use_gain:
            acc = acc * self._gain(g, vel)
        return torch.where(g["has"].unsqueeze(-1), acc, torch.zeros_like(acc))

    def falcon_accel(self, pos, vel, active, fpos, fvel, fvalid):
        c = self.cfg
        g = falcon_pairs(pos, vel, active, fpos, fvel, fvalid,
                         c.falcon_R, c.falcon_sigma)
        feat = torch.stack([g["d"] / c.falcon_R, g["u_par"] / c.U,
                            g["u_perp"] / c.U], dim=-1)
        raw = local_to_global(g["unit"], self.fp(feat) * c.accel_scale)
        return raw * g["w"].unsqueeze(-1)

    def forward(self, pos, vel, active, fpos=None, fvel=None, fvalid=None,
                use_falcon=True):
        acc = self.conspecific_accel(pos, vel, active)
        if use_falcon and self.cfg.use_falcon and fpos is not None:
            acc = acc + self.falcon_accel(pos, vel, active, fpos, fvel, fvalid)
        return acc


def freeze_f(model):
    for p in model.f.parameters():
        p.requires_grad_(False)
    model.log_p.requires_grad_(False)
    for p in model.gain.parameters():
        p.requires_grad_(False)


def freeze_non_f(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.f.parameters():
        p.requires_grad_(True)


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad_(True)


def set_falcon_enabled(model, enabled):
    model.cfg.use_falcon = bool(enabled)
