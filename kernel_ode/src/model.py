"""新 kernel_ode 模型：dv/dt = 自项 α(s) + 同类加权核 f + 天敌核 f'。

约定（设计文档 §1）：
* 输入在焦点鸟身体系：θ = 邻居/天敌方位 − 焦点鸟 heading（(cosθ, sinθ) 成对喂入）；
  同类 u∥/u⊥ 沿连接线（从焦点指向邻居），数值与旧版连线系一致；天敌核
  pr/u⊥/u_n 为正交系三投影（r̂、ê_t、n̂ = ê_t×r̂，设计文档 §8）。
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
    for i in range(depth):
        layers.append(nn.Linear(d, width))
        # 最后一层隐层用 tanh 收口：SiLU 正侧 ≈ 线性且输出层无激活，
        # 对 OOD 输入整网近似线性外推、f 无上界（21/38 爆炸根因）；
        # tanh 饱和把特征压进 (−1,1)，f = W·tanh(h) + b 的上界由训练出的 W 决定。
        layers.append(nn.Tanh() if i == depth - 1 else nn.SiLU())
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
        self.alpha = (_mlp(1, 1, mcfg.width, mcfg.depth)
                      if mcfg.use_self_term else None)           # 自项 s/U -> 标量
        self.f = _mlp(5, 2, mcfg.width, mcfg.depth)              # 同类 5 维 -> 身体系 2 分量
        self.fp = _mlp(7, 2, mcfg.width, mcfg.depth,
                       zero_out=mcfg.zero_init_falcon)           # 天敌 7 维 -> 身体系 2 分量
        s0 = max(float(mcfg.sigma0), 1e-3)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(math.expm1(s0))))
        self.delta = (_mlp(12, 3, mcfg.width, mcfg.depth, zero_out=True)
                      if mcfg.attn else None)                # φ12 -> 每通道 δ
        self._attn_buf = []
        self._attn_capture = False
        self._last_delta = None
        self._attn_abs = None
        self._attn_n = 0

    def sigma(self):
        return F.softplus(self.log_sigma).clamp_min(1e-3)

    def _kernel_w(self, d, sigma):
        """交互核权重 w(d)：cauchy=1/(1+(d/σ)²) 有长程尾；默认 gauss=exp(−(d/σ)²)。"""
        if self.cfg.model.kernel == "cauchy":
            return 1.0 / (1.0 + (d / sigma) ** 2)
        return torch.exp(-(d / sigma) ** 2)

    def start_attn_capture(self):
        if self.delta is not None:
            self._attn_buf.clear()
            self._attn_capture = True

    def end_attn_capture(self):
        self._attn_capture = False

    def attn_channel_report(self):
        """逐通道 mean|δ|（self/conspecific/falcon），读取并复位累计器（自上次打印累计）。"""
        if self._attn_abs is None or self._attn_n == 0:
            return None
        out = (self._attn_abs / self._attn_n).cpu().numpy()
        self._attn_abs = None
        self._attn_n = 0
        return out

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

        if self.alpha is not None:
            speed = torch.linalg.norm(vel_f, dim=-1, keepdim=True).clamp_min(EPS)
            acc_self = (self.alpha(speed / U) * e_h
                        * self.cfg.model.accel_scale * focal[..., None])
        else:
            acc_self = 0.0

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
        w = self._kernel_w(d, sigma) * pair.float()
        wsum = w.sum(-1)                                            # (B,Ni)
        out = self.f(feat)                                          # (B,Ni,Nj,2) 身体系
        acc_c = (out * w.unsqueeze(-1)).sum(-2) / wsum.clamp_min(EPS).unsqueeze(-1)
        acc_c = acc_c * (wsum > 0).unsqueeze(-1).float()
        acc_c = (acc_c[..., 0:1] * e_h + acc_c[..., 1:2] * perp) \
            * self.cfg.model.accel_scale
        return acc_self + acc_c

    def _falcon_raw(self, pos_f, vel_f, heading, heading_ok, falcon):
        """天敌核原始身体系两分量（旋转/accel_scale 之前）；无效鹰帧 → 零。"""
        B, N, _ = pos_f.shape
        focal = self._focal_ok(pos_f, vel_f, heading_ok)

        fx = falcon["x"][:, None]
        fy = falcon["y"][:, None]
        fvx = falcon["vx"][:, None]
        fvy = falcon["vy"][:, None]
        fvh = falcon["vh"][:, None]

        dx = fx - pos_f[..., 0]
        dy = fy - pos_f[..., 1]
        d_h = torch.sqrt(dx * dx + dy * dy)
        fh = falcon["h"][:, None].expand_as(d_h)   # 与其余特征同形 (B,N)
        d3 = torch.sqrt(d_h * d_h + fh * fh).clamp_min(EPS)   # ≥ h，除法天然安全
        rx = dx / d3
        ry = dy / d3
        rz = fh / d3                       # r̂ = 焦点 -> 天敌（单位向量）
        dh_safe = d_h.clamp_min(EPS_HORIZ)
        e_x = dx / dh_safe
        e_y = dy / dh_safe                 # ê 水平视线；|d_h|<0.5 m 时 |ê|<1（有界）
        e_tx, e_ty = -e_y, e_x             # 视线切向（逆时针）
        vrx = fvx - vel_f[..., 0]
        vry = fvy - vel_f[..., 1]
        pr = vrx * rx + vry * ry + fvh * rz         # 径向速度（头顶 = fvh）
        u_perp = vrx * e_tx + vry * e_ty
        # n̂ = ê_t × r̂ = (e_x·rz, e_y·rz, −(e_x·rx+e_y·ry))；u_n = v_rel·n̂
        u_n = (vrx * e_x + vry * e_y) * rz - fvh * (e_x * rx + e_y * ry)
        theta_f = torch.atan2(dy, dx) - heading
        fmask = falcon["ok"][:, None] & focal
        feat = torch.stack([d3 / RPRIME, torch.cos(theta_f),
                            torch.sin(theta_f), pr / U, u_perp / U,
                            u_n / VSCALE, fh / HSCALE], dim=-1)   # (B,N,7)
        raw = self.fp(feat)
        return torch.where(fmask.unsqueeze(-1), raw,
                           torch.zeros_like(raw))

    def falcon_accel(self, pos_f, vel_f, heading, heading_ok, falcon):
        """天敌核（全局系，m/s²）。falcon 为 data.frame_batch / window_tensors 的天敌字典。"""
        if not bool(falcon["ok"].any()):
            B, N, _ = pos_f.shape
            return torch.zeros(B, N, 2, device=pos_f.device,
                               dtype=pos_f.dtype)
        e_h, perp = self._head_frame(heading)
        raw = self._falcon_raw(pos_f, vel_f, heading, heading_ok, falcon)
        return (raw[..., 0:1] * e_h + raw[..., 1:2] * perp) \
            * self.cfg.model.accel_scale

    def _raw_components(self, pos_f, vel_f, heading, heading_ok,
                        pos_t, vel_t, nbr, falcon, use_falcon):
        """三通道原始身体系输出（旋转/accel_scale 前）：raw_self (B,N,1)、raw_c/raw_fp (B,N,2)。"""
        B, N, _ = pos_f.shape
        sigma = self.sigma()
        focal = self._focal_ok(pos_f, vel_f, heading_ok)

        if self.alpha is not None:
            speed = torch.linalg.norm(vel_f, dim=-1,
                                      keepdim=True).clamp_min(EPS)
            raw_self = self.alpha(speed / U) * focal[..., None]
        else:
            raw_self = torch.zeros(B, N, 1, device=pos_f.device,
                                   dtype=pos_f.dtype)

        delta = pos_t[:, None, :, :] - pos_f[:, :, None, :]        # (B,Ni,Nj,2)
        d = torch.linalg.norm(delta, dim=-1)
        ds = d.clamp_min(EPS)
        e = delta / ds.unsqueeze(-1)
        theta = torch.atan2(delta[..., 1], delta[..., 0]) - heading[:, :, None]
        u = vel_t[:, None, :, :] - vel_f[:, :, None, :]
        u_par = (u * e).sum(-1) / U
        u_perp = (e[..., 0] * u[..., 1] - e[..., 1] * u[..., 0]) / U
        feat = torch.stack([d / sigma, torch.cos(theta), torch.sin(theta),
                            u_par, u_perp], dim=-1)
        eye = torch.eye(N, dtype=torch.bool, device=pos_f.device)[None]
        pair = focal[:, :, None] & nbr[:, None, :] & ~eye
        w = self._kernel_w(d, sigma) * pair.float()
        wsum = w.sum(-1)
        out = self.f(feat)
        raw_c = (out * w.unsqueeze(-1)).sum(-2) / wsum.clamp_min(EPS).unsqueeze(-1)
        raw_c = raw_c * (wsum > 0).unsqueeze(-1).float()

        if use_falcon and falcon is not None and bool(falcon["ok"].any()):
            raw_fp = self._falcon_raw(pos_f, vel_f, heading, heading_ok,
                                      falcon)
        else:
            raw_fp = torch.zeros(B, N, 2, device=pos_f.device,
                                 dtype=pos_f.dtype)
        return raw_self, raw_c, raw_fp

    def _attn_features(self, pos_f, vel_f, heading, heading_ok, pos_t, vel_t,
                       nbr, falcon, use_falcon, raw_self, raw_c, raw_fp):
        """φ 12 维 = 局势 7（s/U、运动云 4、天敌 2）+ 出力 5（三通道原始输出），无 clamp。

        运动云：u_j = w_j·|u_par_j|（w 与同类核同款）；D=Σu_j，x̄=Σu_j·(d/σ)(cosθ,sinθ)/D，
        ū=Σu_j·u_par_j/D（有符号）。无邻居 → 云为零。无鹰帧哨兵 (d3/RPRIME=10, pr/U=0)。
        """
        B, N, _ = pos_f.shape
        sigma = self.sigma()
        focal = self._focal_ok(pos_f, vel_f, heading_ok)
        speed = torch.linalg.norm(vel_f, dim=-1, keepdim=True).clamp_min(EPS)
        delta = pos_t[:, None, :, :] - pos_f[:, :, None, :]
        d = torch.linalg.norm(delta, dim=-1)
        ds = d.clamp_min(EPS)
        e = delta / ds.unsqueeze(-1)
        theta = torch.atan2(delta[..., 1], delta[..., 0]) - heading[:, :, None]
        u = vel_t[:, None, :, :] - vel_f[:, :, None, :]
        u_par = (u * e).sum(-1) / U
        eye = torch.eye(N, dtype=torch.bool, device=pos_f.device)[None]
        pair = focal[:, :, None] & nbr[:, None, :] & ~eye
        w = self._kernel_w(d, sigma) * pair.float()
        um = w * u_par.abs()
        D = um.sum(-1)
        dsc = (d / sigma).unsqueeze(-1) \
            * torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
        ums = D.clamp_min(EPS)
        xbar = (um.unsqueeze(-1) * dsc).sum(-2) / ums.unsqueeze(-1)
        xbar = xbar * (D > 0).unsqueeze(-1).float()
        ubar = (um * u_par).sum(-1) / ums
        ubar = ubar * (D > 0).float()
        if use_falcon and falcon is not None and bool(falcon["ok"].any()):
            dx = falcon["x"][:, None] - pos_f[..., 0]
            dy = falcon["y"][:, None] - pos_f[..., 1]
            d_h = torch.sqrt(dx * dx + dy * dy)
            fh = falcon["h"][:, None].expand_as(d_h)
            d3 = torch.sqrt(d_h * d_h + fh * fh).clamp_min(EPS)
            vrx = falcon["vx"][:, None] - vel_f[..., 0]
            vry = falcon["vy"][:, None] - vel_f[..., 1]
            pr = (vrx * dx + vry * dy) / d3 + falcon["vh"][:, None] * fh / d3
            fok = falcon["ok"][:, None].expand_as(d_h)
            d_falcon = torch.where(fok, d3 / RPRIME,
                                   torch.full_like(d_h, 10.0))
            prn = torch.where(fok, pr / U, torch.zeros_like(pr))
        else:
            d_falcon = torch.full((B, N), 10.0, device=pos_f.device,
                                  dtype=pos_f.dtype)
            prn = torch.zeros((B, N), device=pos_f.device, dtype=pos_f.dtype)
        situ = torch.stack([speed.squeeze(-1) / U, D, xbar[..., 0],
                            xbar[..., 1], ubar, d_falcon, prn], dim=-1)
        outp = torch.stack([raw_self.squeeze(-1), raw_c[..., 0], raw_c[..., 1],
                            raw_fp[..., 0], raw_fp[..., 1]], dim=-1)
        return torch.cat([situ, outp], dim=-1)

    def accel(self, pos_f, vel_f, heading, heading_ok, pos_t, vel_t, nbr,
              falcon=None, use_falcon=True):
        if self.delta is None:
            acc = self.self_and_conspecific(pos_f, vel_f, heading, heading_ok,
                                            pos_t, vel_t, nbr)
            if use_falcon and falcon is not None:
                acc = acc + self.falcon_accel(pos_f, vel_f, heading,
                                              heading_ok, falcon)
            return acc
        raw_self, raw_c, raw_fp = self._raw_components(
            pos_f, vel_f, heading, heading_ok, pos_t, vel_t, nbr, falcon,
            use_falcon)
        phi = self._attn_features(pos_f, vel_f, heading, heading_ok, pos_t,
                                  vel_t, nbr, falcon, use_falcon, raw_self,
                                  raw_c, raw_fp)
        z = self.delta(phi)
        delta = self.cfg.model.attn_scale * torch.tanh(z)      # (B,N,3)
        if self._attn_capture:
            self._attn_buf.append(delta)
            dabs = delta.detach().abs().sum(dim=(0, 1))
            if self._attn_abs is None:
                self._attn_abs = dabs
            else:
                self._attn_abs = self._attn_abs + dabs
            self._attn_n += delta.shape[0] * delta.shape[1]
        self._last_delta = delta
        e_h, perp = self._head_frame(heading)
        d_self = 1.0 + delta[..., 0:1]
        d_c = 1.0 + delta[..., 1:2]
        d_fp = 1.0 + delta[..., 2:3]
        acc = ((d_self * raw_self + d_c * raw_c[..., 0:1]
                + d_fp * raw_fp[..., 0:1]) * e_h
               + (d_c * raw_c[..., 1:2] + d_fp * raw_fp[..., 1:2]) * perp) \
            * self.cfg.model.accel_scale
        return acc

    def decompose(self, pos_f, vel_f, heading, heading_ok, pos_t, vel_t, nbr,
                  falcon=None, use_falcon=True):
        """诊断用三通道分解：{'self','conspecific','falcon','total'}（全局系 m/s²）。

        训练路径不走此函数；无自项配置时 'self' 为 0；falcon 不可用时 'falcon' 为 None。
        """
        acc_cs = self.self_and_conspecific(pos_f, vel_f, heading, heading_ok,
                                           pos_t, vel_t, nbr)
        e_h, _ = self._head_frame(heading)
        focal = self._focal_ok(pos_f, vel_f, heading_ok)
        if self.alpha is not None:
            speed = torch.linalg.norm(vel_f, dim=-1, keepdim=True).clamp_min(EPS)
            acc_self = (self.alpha(speed / U) * e_h
                        * self.cfg.model.accel_scale * focal[..., None])
        else:
            acc_self = torch.zeros_like(pos_f)
        acc_c = acc_cs - acc_self
        acc_f = None
        if use_falcon and falcon is not None:
            acc_f = self.falcon_accel(pos_f, vel_f, heading, heading_ok,
                                      falcon)
        total = acc_cs if acc_f is None else acc_cs + acc_f
        return {"self": acc_self, "conspecific": acc_c,
                "falcon": acc_f, "total": total}


def freeze_conspecific_and_self(model):
    for p in model.f.parameters():
        p.requires_grad_(False)
    if model.alpha is not None:
        for p in model.alpha.parameters():
            p.requires_grad_(False)
    model.log_sigma.requires_grad_(False)


def freeze_attn(model):
    if model.delta is not None:
        for p in model.delta.parameters():
            p.requires_grad_(False)


def freeze_all_but_falcon(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.fp.parameters():
        p.requires_grad_(True)


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad_(True)
