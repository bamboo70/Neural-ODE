"""cauchy 单鸟爆炸诊断（CPU）：定位首爆帧，复算触发前向看 d/σ 与 f 输出。

回答三个问题：
  1) 加速度第一次飙起时，爆炸鸟离群多远？d/σ 是否超出训练分布？
  2) 触发帧 f 的输入/输出多大？Σw 多大？
  3) 其余鸟看爆炸鸟的 cauchy 权重多大？

口径：npz 预测轨迹定位（pred_vel 差分估加速度）；复算用 rollout tf 输入
（pos_f/vel_f = 预测状态，pos_t/vel_t/heading/nbr/falcon = 真值），帧 k 的导数
对应 rollout 中 _frame(win, k-1)（rk4 起点帧）。

用法（集群，项目根目录）：
  PYTHONPATH=kernel_ode/src python -u kernel_ode/scripts/diag_explode.py \
    --run kernel_ode/results/run_base_cauchy --flights 21,38,32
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

from config import KernelConfig, U, make_split
from data import load_flight, full_tensors
from rollout import _frame
from train import _load_ckpt

ACC_TH = 500.0      # m/s²，加速度首爆阈值（≈5×accel_scale）
VEL_TH = 1000.0     # m/s，速度爆炸阈值


def probe_frame(model, win, ppos, pvel, k):
    """tf 口径复算：state=pred[k-1]、frame=_frame(win,k-1)，返回诊断 dict。"""
    kk = max(k - 1, 0)
    fr = _frame(win, kk)
    pos_f = torch.as_tensor(ppos[kk], dtype=torch.float32)[None]
    vel_f = torch.as_tensor(pvel[kk], dtype=torch.float32)[None]
    heading = torch.as_tensor(fr["heading"], dtype=torch.float32)[None]
    heading_ok = torch.as_tensor(fr["heading_ok"])[None]
    pos_t = torch.as_tensor(fr["pos_t"], dtype=torch.float32)[None]
    vel_t = torch.as_tensor(fr["vel_t"], dtype=torch.float32)[None]
    nbr = torch.as_tensor(fr["nbr"])[None]
    falcon = {key: torch.as_tensor(fr["falcon"][key],
                                   dtype=torch.float32 if key != "ok" else torch.bool)
              for key in fr["falcon"]}
    with torch.no_grad():
        acc = model.accel(pos_f, vel_f, heading, heading_ok, pos_t, vel_t,
                          nbr, falcon=falcon, use_falcon=True)
        sigma = model.sigma()
        delta = pos_t[:, None, :, :] - pos_f[:, :, None, :]
        d = torch.linalg.norm(delta, dim=-1)
        ds = d.clamp_min(1e-8)
        e = delta / ds.unsqueeze(-1)
        theta = torch.atan2(delta[..., 1], delta[..., 0]) - heading[:, :, None]
        u = vel_t[:, None, :, :] - vel_f[:, :, None, :]
        u_par = (u * e).sum(-1) / U
        u_perp = (e[..., 0] * u[..., 1] - e[..., 1] * u[..., 0]) / U
        feat = torch.stack([d / sigma, torch.cos(theta), torch.sin(theta),
                            u_par, u_perp], dim=-1)
        N = pos_f.shape[1]
        focal = (heading_ok & torch.isfinite(pos_f).all(-1)
                 & torch.isfinite(vel_f).all(-1))
        eye = torch.eye(N, dtype=torch.bool)[None]
        pair = focal[:, :, None] & nbr[:, None, :] & ~eye
        w = model._kernel_w(d, sigma) * pair.float()
        wsum = w.sum(-1)
        f_out = model.f(feat)
        f_norm = f_out.norm(dim=-1)
        acc_n = acc.norm(dim=-1)
        dsc = d / sigma
    return {"d": d[0], "dsc": dsc[0], "w": w[0], "wsum": wsum[0],
            "f_norm": f_norm[0], "acc_n": acc_n[0],
            "u_par": u_par[0], "u_perp": u_perp[0],
            "v_n": torch.linalg.norm(vel_f[0], dim=-1),
            "nbr": nbr[0], "pair": pair[0]}


def train_ref(cfg, sigma, n_fids=3, n_frames=8):
    """训练航班 pair d 与 d/σ 的参考分布。"""
    fids = make_split(cfg)["train"][:n_fids]
    ds, dscs = [], []
    for fid in fids:
        fd = load_flight(fid, cfg)
        for k in np.linspace(0, fd.n_frames - 2, n_frames).astype(int):
            ok = fd.observed[k] & np.isfinite(fd.vel[k]).all(-1)
            if ok.sum() < 3:
                continue
            pos = fd.pos[k]
            d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
            m = ok[:, None] & ok[None, :] & np.triu(
                np.ones_like(ok, dtype=bool), 1)
            ds.append(d[m])
            dscs.append(d[m] / sigma)
    ds = np.concatenate(ds)
    dscs = np.concatenate(dscs)
    return ds, dscs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--flights", default="21,38,32")
    ap.add_argument("--kernel", default="cauchy")
    ap.add_argument("--tau", type=float, default=None)
    args = ap.parse_args()

    fids = [int(x) for x in args.flights.split(",")]
    cfg = KernelConfig(tag="diag")
    cfg.model.kernel = args.kernel
    if args.tau is not None:
        cfg.data.falcon_tau = args.tau

    ckpt_path = args.ckpt if args.ckpt else (args.run / "ckpt_stage2.pt")
    model, ck = _load_ckpt(ckpt_path, cfg, torch.device("cpu"))
    model.eval()
    sigma = float(model.sigma().item())
    print(f"ckpt={ckpt_path}")
    print(f"sigma={sigma:.3f} m  kernel={cfg.model.kernel}  "
          f"accel_scale={cfg.model.accel_scale}")

    ds_ref, dsc_ref = train_ref(cfg, sigma)
    print("\n[训练分布参考] 邻居 pair 距离 d(m) 与 d/sigma：")
    print(f"  d    p50={np.percentile(ds_ref, 50):6.1f}  "
          f"p90={np.percentile(ds_ref, 90):6.1f}  "
          f"p99={np.percentile(ds_ref, 99):7.1f}  "
          f"max={ds_ref.max():7.1f}")
    print(f"  d/sg p50={np.percentile(dsc_ref, 50):6.2f}  "
          f"p90={np.percentile(dsc_ref, 90):6.2f}  "
          f"p99={np.percentile(dsc_ref, 99):7.2f}  "
          f"max={dsc_ref.max():7.2f}")

    for fid in fids:
        z = np.load(args.run / "trajectories" / f"flight_{fid:03d}.npz")
        ppos = z["pred_pos"]
        pvel = z["pred_vel"]
        dt = float(z["dt"])
        L = ppos.shape[0]
        N = ppos.shape[1]
        vn = np.linalg.norm(pvel, axis=-1)
        acc_est = np.linalg.norm(np.diff(pvel, axis=0), axis=-1) / dt

        b = int(np.argmax(vn.max(axis=0)))          # 最终爆炸鸟 = 速度峰值最大者
        kv = int(np.argmax(vn[:, b] > VEL_TH)) if (vn[:, b] > VEL_TH).any() else None
        ae_b = acc_est[:, b]
        ka = int(np.argmax(ae_b > ACC_TH)) if (ae_b > ACC_TH).any() else None
        events = np.argwhere(acc_est > ACC_TH)
        k_amax = int(np.unravel_index(np.argmax(acc_est), acc_est.shape)[0])
        print(f"\n===== flight {fid}  (L={L} N={N} dt={dt}) =====")
        print(f"  最终爆炸鸟: {b}  |v|max={vn[:, b].max():.3g} m/s")
        print(f"  该鸟速度首爆: frame {kv}  (|v|>{VEL_TH:.0f})"
              if kv is not None else "  该鸟速度首爆: 无")
        print(f"  该鸟加速度首爆: frame {ka}  (|a|>{ACC_TH:.0f})"
              if ka is not None else "  该鸟加速度首爆: 无")
        print(f"  |a| 全局最大帧: {k_amax}  (max={acc_est.max():.3g} m/s^2, "
              f"全群 |v| 最大={vn.max():.3g} m/s)")
        if events.size:
            rows = [f"(frame {int(k)}, 鸟 {int(j)}, peak {acc_est[k, j]:.3g})"
                    for k, j in events[:12]]
            print(f"  |a|>{ACC_TH:.0f} 事件（前 12）: " + " ".join(rows))

        kfocus = kv if kv is not None else ka
        if kfocus is None:
            continue
        fd = load_flight(fid, cfg)
        win = full_tensors(fd)
        k0 = max(2, kfocus - 8)
        obs = z["observed"].astype(bool)
        tpos = z["true_pos"]
        tvel = z["true_vel"]
        nbr_ok = obs & (np.abs(tvel).sum(-1) > 0)
        d_true = np.linalg.norm(tpos[:, b:b + 1, :] - tpos, axis=-1)
        d_true = np.where(nbr_ok, d_true, np.inf)
        d_pred = np.linalg.norm(ppos[:, b:b + 1, :] - ppos, axis=-1)
        d_pred = np.where(nbr_ok, d_pred, np.inf)
        tv = np.linalg.norm(tvel[:, b], axis=-1)
        print(f"\n  真值 vs 预测对照（鸟 {b}，帧 {max(0, k0 - 8)}..{min(L - 1, kfocus + 1)}）:")
        print(f"  {'k':>3} {'true_min_d':>10} {'true|v|':>8} "
              f"{'pred_min_d':>10} {'pred|v|':>10}")
        for k in range(max(0, k0 - 8), min(L, kfocus + 2)):
            print(f"  {k:>3} {d_true[k].min():>10.1f} {tv[k]:>8.1f} "
                  f"{d_pred[k].min():>10.1f} {vn[k, b]:>10.2e}")
        print(f"\n  触发窗复算（state=pred[k-1], 真值邻居; 鸟 {b} 视角）:")
        print(f"  {'k':>3} {'|v_b|':>9} {'min d':>7} {'med d':>7} {'mx dsc':>7} "
              f"{'sum w':>7} {'|f|mx':>8} {'u_par':>17} {'u_perp':>17} "
              f"{'|acc_b|':>10}")
        for k in range(k0, min(L, kfocus + 3)):
            p = probe_frame(model, win, ppos, pvel, k)
            m = p["pair"][b]
            if not bool(m.any()):
                print(f"  {k:>3}  (鸟 {b} 该帧无可用邻居/heading)")
                continue
            db = p["d"][b][m]
            frow = p["f_norm"][b][m]
            up = p["u_par"][b][m]
            uq = p["u_perp"][b][m]
            print(f"  {k:>3} {p['v_n'][b]:>9.2e} {db.min():>7.1f} "
                  f"{float(db.median()):>7.1f} {float(p['dsc'][b].max()):>7.2f} "
                  f"{float(p['wsum'][b]):>7.3f} {float(frow.max()):>8.2e} "
                  f"{float(up.min()):>8.2f}..{float(up.max()):>8.2f} "
                  f"{float(uq.min()):>8.2f}..{float(uq.max()):>8.2f} "
                  f"{float(p['acc_n'][b]):>10.2e}")
        p = probe_frame(model, win, ppos, pvel, kfocus)
        wtob = p["w"][:, b]
        wtob = wtob[wtob > 0]
        print(f"\n  其余鸟看鸟 {b}（frame {kfocus}）: 距离 "
              f"min={float(p['d'][:, b].min()):.1f} "
              f"med={float(p['d'][:, b].median()):.1f} m, "
              f"cauchy 权重 med={float(wtob.median()):.4f} "
              f"max={float(wtob.max()):.4f}")
        acc_others = p["acc_n"].clone()
        acc_others[b] = 0
        print(f"  其余鸟 |acc| max={float(acc_others.max()):.2e} "
              f"med={float(acc_others[acc_others > 0].median()):.2e} m/s^2")


if __name__ == "__main__":
    main()
