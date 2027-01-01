"""新 kernel_ode 模型：dv/dt = 自项 α(s) + 同类加权核 f + 天敌核 f'。

约定（设计文档 §1）：
* 输入在焦点鸟身体系：θ = 邻居/天敌方位 − 焦点鸟 heading（(cosθ, sinθ) 成对喂入）；
  u∥/u⊥ 沿连接线（从焦点指向邻居/天敌），数值与旧版连线系一致。
* f/f' 输出身体系两分量（沿朝向、垂直朝向），按 heading 转回全局，× accel_scale。
* 同类核权重 exp(−(d/σ)²) 并 ÷Σw 聚合；天敌项无显式距离权重。
* heading 只做极轴：焦点鸟缺 heading 的帧该鸟加速度为 0（调用方以 heading_ok 掩码）。
* pos_t/vel_t 为邻居真值（teacher forcing）；pos_f/vel_f 为焦点鸟自身（积分）状态。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import HSCALE, RPRIME, U, VSCALE

EPS = 1e-8
EPS_HORIZ = 0.5


def _mlp(in_dim, out_dim, width, depth, zero_out=False):
    layers, d = [], in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    out = nn.Linear(d, out_dim)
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


class FlockModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model
        self.alpha = _mlp(1, 1, mcfg.width, mcfg.depth)          # 自项 s/U -> 标量
        self.f = _mlp(5, 2, mcfg.width, mcfg.depth)              # 同类 5 维 -> 身体系 2 分量
        self.fp = _mlp(7, 2, mcfg.width, mcfg.depth,
                       zero_out=mcfg.zero_init_falcon)           # 天敌 7 维 -> 身体系 2 分量
        s0 = max(float(mcfg.sigma0), 1e-3)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(math.expm1(s0))))

    def sigma(self):
        return F.softplus(self.log_sigma).clamp_min(1e-3)

    def _head_frame(self, heading):
        e_h = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
        perp = torch.stack([-e_h[..., 1], e_h[..., 0]], dim=-1)
        return e_h, perp

    @staticmethod
    def _focal_ok(pos_f, vel_f, heading_ok):
        return (heading_ok & torch.isfinite(pos_f).all(-1)
                & torch.isfinite(vel_f).all(-1))

    def self_and_conspecific(self, pos_f, vel_f, heading, heading_ok,
                             pos_t, vel_t, nbr):
        """自项 + 同类核（全局系，m/s²）。nbr = 邻居可用掩码（观测且速度有限）。"""
        B, N, _ = pos_f.shape
        sigma = self.sigma()
        e_h, perp = self._head_frame(heading)
        focal = self._focal_ok(pos_f, vel_f, heading_ok)

        speed = torch.linalg.norm(vel_f, dim=-1, keepdim=True).clamp_min(EPS)
        acc_self = (self.alpha(speed / U) * e_h
                    * self.cfg.model.accel_scale * focal[..., None])

        delta = pos_t[:, None, :, :] - pos_f[:, :, None, :]        # (B,Ni,Nj,2): j − i
        d = torch.linalg.norm(delta, dim=-1)
        ds = d.clamp_min(EPS)
        e = delta / ds.unsqueeze(-1)
        theta = torch.atan2(delta[..., 1], delta[..., 0]) - heading[:, :, None]
        u = vel_t[:, None, :, :] - vel_f[:, :, None, :]            # v_j − v_i
        u_par = (u * e).sum(-1) / U
        u_perp = (e[..., 0] * u[..., 1] - e[..., 1] * u[..., 0]) / U
        feat = torch.stack([d / sigma, torch.cos(theta), torch.sin(theta),
                            u_par, u_perp], dim=-1)                # (B,Ni,Nj,5)
        eye = torch.eye(N, dtype=torch.bool, device=pos_f.device)[None]
        pair = focal[:, :, None] & nbr[:, None, :] & ~eye
        w = torch.exp(-(d / sigma) ** 2) * pair.float()
        wsum = w.sum(-1)                                            # (B,Ni)
        out = self.f(feat)                                          # (B,Ni,Nj,2) 身体系
        acc_c = (out * w.unsqueeze(-1)).sum(-2) / wsum.clamp_min(EPS).unsqueeze(-1)
        acc_c = acc_c * (wsum > 0).unsqueeze(-1).float()
        acc_c = (acc_c[..., 0:1] * e_h + acc_c[..., 1:2] * perp) \
            * self.cfg.model.accel_scale
        return acc_self + acc_c

    def falcon_accel(self, pos_f, vel_f, heading, heading_ok, falcon):
        """天敌核（全局系，m/s²）。falcon 为 data.frame_batch / window_tensors 的天敌字典。"""
        if not bool(falcon["ok"].any()):
            B, N, _ = pos_f.shape
            return torch.zeros(B, N, 2, device=pos_f.device,
                               dtype=pos_f.dtype)
        B, N, _ = pos_f.shape
        e_h, perp = self._head_frame(heading)
        focal = self._focal_ok(pos_f, vel_f, heading_ok)

        fx = falcon["x"][:, None]
        fy = falcon["y"][:, None]
        fh = falcon["h"][:, None]
        fvx = falcon["vx"][:, None]
        fvy = falcon["vy"][:, None]
        fvh = falcon["vh"][:, None]
        d3 = falcon["pred_dist"]
        pr = falcon["pred_rate"]
        pfin = falcon["pred_finite"]

        dx = fx - pos_f[..., 0]
        dy = fy - pos_f[..., 1]
        h2 = d3 * d3 - fh * fh
        d_h = h2.clamp_min(0.0).sqrt()
        fmask = (falcon["ok"][:, None] & focal & pfin
                 & (h2 > EPS_HORIZ * EPS_HORIZ))
        dh_safe = d_h.clamp_min(EPS)
        e_x = dx / dh_safe
        e_y = dy / dh_safe                                    # 焦点 -> 天敌
        e_tx, e_ty = -e_y, e_x                                # 视线切向（逆时针）
        theta_f = torch.atan2(dy, dx) - heading
        u_par = (d3 * pr - fh * fvh) / dh_safe / U
        u_perp = ((fvx - vel_f[..., 0]) * e_tx
                  + (fvy - vel_f[..., 1]) * e_ty) / U
        fh_n = fh.expand_as(d3)          # 天敌绝对高度/垂向速度是帧级标量，
        fvh_n = fvh.expand_as(d3)        # 逐鸟共享（设计文档：z=falcon_h/H）
        feat = torch.stack([d_h / RPRIME, torch.cos(theta_f),
                            torch.sin(theta_f), u_par, u_perp,
                            fh_n / HSCALE, fvh_n / VSCALE], dim=-1)   # (B,N,7)
        raw = self.fp(feat)
        out = torch.where(fmask.unsqueeze(-1), raw,
                          torch.zeros_like(raw))
        return (out[..., 0:1] * e_h + out[..., 1:2] * perp) \
            * self.cfg.model.accel_scale

    def accel(self, pos_f, vel_f, heading, heading_ok, pos_t, vel_t, nbr,
              falcon=None, use_falcon=True):
        acc = self.self_and_conspecific(pos_f, vel_f, heading, heading_ok,
                                        pos_t, vel_t, nbr)
        if use_falcon and falcon is not None:
            acc = acc + self.falcon_accel(pos_f, vel_f, heading, heading_ok,
                                          falcon)
        return acc


def freeze_conspecific_and_self(model):
    for p in model.f.parameters():
        p.requires_grad_(False)
    for p in model.alpha.parameters():
        p.requires_grad_(False)
    model.log_sigma.requires_grad_(False)


def freeze_all_but_falcon(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.fp.parameters():
        p.requires_grad_(True)


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad_(True)
