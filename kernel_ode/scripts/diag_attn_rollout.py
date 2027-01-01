"""δ 门控 rollout 诊断：F 型整段 rollout 中逐帧旁路记录三通道 δ 与门控前后幅值。

口径与 final_eval 一致（rollout_full_tf 的 tf 模式：每鸟首个观测帧注入一次、
邻居取真值）。每帧积分后对当前状态额外做一次 δ 前向（确定性，等价于 rollout
中的门控序列），记录：
  mds/mdc/mdf = 活跃鸟 mean|δ|（self/conspecific/falcon 通道）
  gs/gc/gf   = 门控后通道幅值 mean|(1+δ)·raw|
  rs/rc/rf   = 门控前 raw 幅值 mean
  err        = 活跃鸟预测位置中位误差（m）
输出 CSV + 每航班一张 PNG（上：δ 三通道时间曲线；下：位置误差与门控后幅值）。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import load_config  # noqa: E402
from data import load_flight, full_tensors  # noqa: E402
from model import FlockModel  # noqa: E402
from rollout import FlockState, inject_frame, rk4_step, to_device, _frame  # noqa: E402

DEFAULT_FLIGHTS = [11, 21, 43, 46]
CKPT = {"1": "ckpt_stage1.pt", "2": "ckpt_stage2.pt"}
SMOOTH = 25


def attn_parts(model, state, frame, use_falcon):
    heading = frame["heading"][None]
    heading_ok = frame["heading_ok"][None]
    pos_t = frame["pos_t"][None]
    vel_t = frame["vel_t"][None]
    nbr = frame["nbr"][None]
    raw_self, raw_c, raw_fp = model._raw_components(
        state.pos, state.vel, heading, heading_ok, pos_t, vel_t, nbr,
        frame["falcon"], use_falcon)
    phi = model._attn_features(state.pos, state.vel, heading, heading_ok,
                               pos_t, vel_t, nbr, frame["falcon"], use_falcon,
                               raw_self, raw_c, raw_fp)
    z = model.delta(phi)
    delta = model.cfg.model.attn_scale * torch.tanh(z)
    return raw_self, raw_c, raw_fp, delta


def _med(x, m):
    v = x[m]
    return float(np.median(v)) if v.size else float("nan")


def diag_flight(model, fd, device, use_falcon):
    win = to_device(full_tensors(fd), device)
    L = win["pos_t"].shape[0]
    N = win["pos_t"].shape[1]
    dt = float(win["dt"])
    state = FlockState(
        torch.zeros(1, N, 2, device=device, dtype=win["pos_t"].dtype),
        torch.zeros(1, N, 2, device=device, dtype=win["pos_t"].dtype),
        torch.zeros(1, N, dtype=torch.bool, device=device),
    )
    true = np.nan_to_num(fd.pos[int(win["start"]):], nan=0.0)
    obs = fd.observed[int(win["start"]):]
    hok = np.isfinite(fd.heading[int(win["start"]):])
    rows = []
    with torch.no_grad():
        for k in range(L):
            if k > 0:
                state = rk4_step(model, state, _frame(win, k - 1), dt,
                                 use_falcon, "tf")
            inject_frame(state, win, k)
            m = (state.active[0] & win["heading_ok"][k]
                 & torch.isfinite(state.pos[0]).all(-1)).cpu().numpy()
            n = int(m.sum())
            if n == 0:
                continue
            raw_self, raw_c, raw_fp, delta = attn_parts(
                model, state, _frame(win, k), use_falcon)
            delta = delta[0].cpu().numpy()
            g_self = (1.0 + delta[:, 0:1]) * raw_self[0].cpu().numpy()
            g_c = (1.0 + delta[:, 1:2]) * raw_c[0].cpu().numpy()
            g_fp = (1.0 + delta[:, 2:3]) * raw_fp[0].cpu().numpy()
            err = np.linalg.norm(
                state.pos[0].cpu().numpy() - true[k], axis=-1)
            em = (m & obs[k] & hok[k])
            rows.append([
                int(fd.flight), k, k * dt, n,
                _med(np.abs(delta[:, 0]), m), _med(np.abs(delta[:, 1]), m),
                _med(np.abs(delta[:, 2]), m),
                _med(np.linalg.norm(g_self, axis=-1), m),
                _med(np.linalg.norm(g_c, axis=-1), m),
                _med(np.linalg.norm(g_fp, axis=-1), m),
                _med(np.linalg.norm(raw_self[0].cpu().numpy(), axis=-1), m),
                _med(np.linalg.norm(raw_c[0].cpu().numpy(), axis=-1), m),
                _med(np.linalg.norm(raw_fp[0].cpu().numpy(), axis=-1), m),
                _med(err, em) if em.any() else float("nan"),
            ])
    return rows


def fig(rows, out_path, fid):
    a = np.asarray(rows, dtype=float)
    t = a[:, 2]
    d = np.convolve(a[:, 3], np.ones(SMOOTH) / SMOOTH, mode="same")
    e = np.convolve(a[:, 4], np.ones(SMOOTH) / SMOOTH, mode="same")
    f = np.convolve(a[:, 5], np.ones(SMOOTH) / SMOOTH, mode="same")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(t, d, label="|delta| self")
    axes[0].plot(t, e, label="|delta| conspecific")
    axes[0].plot(t, f, label="|delta| falcon")
    axes[0].set_ylabel("mean |delta|")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(t, a[:, 13], label="pos err (m)", color="k")
    ax2 = axes[1].twinx()
    ax2.plot(t, a[:, 6], label="gated self", alpha=0.5)
    ax2.plot(t, a[:, 7], label="gated conspecific", alpha=0.5)
    ax2.plot(t, a[:, 8], label="gated falcon", alpha=0.5)
    axes[1].set_ylabel("median pos err (m)")
    ax2.set_ylabel("gated channel magnitude (pre-scale)")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"flight {fid}: delta gating during full rollout")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_int_attn")
    ap.add_argument("--stages", nargs="+", default=["2"])
    ap.add_argument("--flights", nargs="+", type=int, default=DEFAULT_FLIGHTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-falcon", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.run / "config.json")
    device = torch.device(args.device if torch.cuda.is_available()
                          and args.device == "cuda" else "cpu")
    out = args.run / "diag_attn"
    out.mkdir(parents=True, exist_ok=True)
    header = ["flight", "frame", "t", "n", "mds", "mdc", "mdf",
              "gs", "gc", "gf", "rs", "rc", "rf", "err"]
    for stage in args.stages:
        ck = torch.load(args.run / CKPT[stage], map_location="cpu",
                        weights_only=False)
        model = FlockModel(cfg).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        rows = []
        for fid in args.flights:
            fd = load_flight(fid, cfg)
            r = diag_flight(model, fd, device, not args.no_falcon)
            rows.extend(r)
            fig(r, out / f"stage{stage}_flight_{fid:03d}.png", fid)
            a = np.asarray(r, dtype=float)
            if len(a):
                half = len(a) // 2
                print(f"stage{stage} flight {fid}: "
                      f"mds {np.nanmedian(a[:, 3]):.3f}->{np.nanmedian(a[half:, 3]):.3f} "
                      f"mdc {np.nanmedian(a[:, 4]):.3f}->{np.nanmedian(a[half:, 4]):.3f} "
                      f"mdf {np.nanmedian(a[:, 5]):.3f}->{np.nanmedian(a[half:, 5]):.3f} "
                      f"err {np.nanmedian(a[:, 13]):.1f}->{np.nanmedian(a[half:, 13]):.1f} m "
                      f"(first half -> second half)", flush=True)
        with open(out / f"stage{stage}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
