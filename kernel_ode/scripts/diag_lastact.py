"""tanh 收口预检（CPU）：旧 cauchy ckpt 参数 + 新结构（末层隐层 tanh），
统计训练/测试航班真值 pair 上 tanh 输入 h3 的幅值分布与 f 输出分布。

判断：|h3| p99 明显小于 1.5 → 训练分布基本不饱和，改激活几乎无损；
      |h3| 大量 > 2.5 → tanh 饱和区内训练，收敛/精度风险高。

用法（集群，项目根目录）：
  python -u kernel_ode/scripts/diag_lastact.py \
    --run kernel_ode/results/run_base_cauchy --flights 11 21 43 46
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import U, load_config, make_split  # noqa: E402
from data import load_flight  # noqa: E402
from train import _load_ckpt  # noqa: E402


def _q(x, qs=(50, 90, 99)):
    return "  ".join(f"p{q}={float(np.percentile(x, q)):8.3f}"
                     for q in qs)


def collect_pair(fd, sigma, model, step):
    """真值 pair feat 喂 model.f，hook 拿 tanh 输入 h3（f[4] = 第 3 个 Linear）。"""
    buf_h3, buf_f = [], []

    def hook(m, inp, out):
        buf_h3.append(out.detach().cpu())

    handle = model.f[4].register_forward_hook(hook)
    with torch.no_grad():
        for k in range(0, fd.n_frames, max(1, int(step))):
            pos = fd.pos[k]
            vel = fd.vel[k]
            heading = fd.heading[k]
            ok = fd.observed[k] & np.isfinite(vel).all(-1) \
                & np.isfinite(heading)
            if ok.sum() < 2:
                continue
            delta = pos[None, :, :] - pos[:, None, :]      # [i,j] = j - i
            d = np.linalg.norm(delta, axis=-1)
            ds = np.maximum(d, 1e-8)
            e = delta / ds[..., None]
            theta = np.arctan2(delta[..., 1], delta[..., 0]) \
                - heading[:, None]
            u = vel[None, :, :] - vel[:, None, :]          # v_j - v_i
            u_par = (u * e).sum(-1) / U
            u_perp = (e[..., 0] * u[..., 1] - e[..., 1] * u[..., 0]) / U
            feat = np.stack([d / sigma, np.cos(theta), np.sin(theta),
                             u_par, u_perp], axis=-1)
            m = ok[:, None] & ok[None, :] \
                & ~np.eye(len(ok), dtype=bool)
            feat = feat[m]
            if not len(feat):
                continue
            ft = torch.as_tensor(feat, dtype=torch.float32)
            buf_f.append(model.f(ft).cpu())
    handle.remove()
    h3 = torch.cat(buf_h3, 0)
    f = torch.cat(buf_f, 0)
    return h3, f


def report(tag, h3, f):
    a = h3.abs()
    sat15 = float((a > 1.5).float().mean())
    sat25 = float((a > 2.5).float().mean())
    fn = f.norm(dim=-1)
    print(f"[{tag}] n_pair={len(h3)}")
    print(f"  h3 (tanh 输入, 64 维分量) |h3|: "
          f"med={float(a.median()):.3f} p90={float(np.percentile(a, 90)):.3f} "
          f"p99={float(np.percentile(a, 99)):.3f} max={float(a.max()):.3f}")
    print(f"  饱和占比: |h3|>1.5 = {sat15 * 100:.2f}%   "
          f"|h3|>2.5 = {sat25 * 100:.2f}%")
    print(f"  |f| (tanh 后输出): med={float(fn.median()):.3f} "
          f"p90={float(np.percentile(fn, 90)):.3f} "
          f"p99={float(np.percentile(fn, 99)):.3f} max={float(fn.max()):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--flights", nargs="+", type=int,
                    default=[11, 21, 43, 46])
    ap.add_argument("--step", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config(args.run / "config.json")
    ckpt_path = args.ckpt if args.ckpt else (args.run / "ckpt_stage2.pt")
    model, ck = _load_ckpt(ckpt_path, cfg, torch.device("cpu"))
    model.eval()
    sigma = float(model.sigma().item())
    print(f"ckpt={ckpt_path}\nsigma={sigma:.3f} m  "
          f"kernel={cfg.model.kernel}  width={cfg.model.width} "
          f"depth={cfg.model.depth}")
    print(f"model.f layers: "
          f"{[type(m).__name__ for m in model.f]}")

    fids = make_split(cfg)["train"][:3]
    h3s, fs = [], []
    for fid in fids:
        fd = load_flight(fid, cfg)
        h3, f = collect_pair(fd, sigma, model, args.step)
        h3s.append(h3)
        fs.append(f)
        report(f"train flight {fid}", h3, f)
    report("train 汇总", torch.cat(h3s, 0), torch.cat(fs, 0))
    for fid in args.flights:
        fd = load_flight(fid, cfg)
        h3, f = collect_pair(fd, sigma, model, args.step)
        report(f"test  flight {fid}", h3, f)


if __name__ == "__main__":
    main()
