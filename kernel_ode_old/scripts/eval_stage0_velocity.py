"""比较 stage0a / stage0b 的速度拟合（诊断用，不改训练结果）。

两个口径：
1. 一步速度误差：给真实状态，RK4 积分一步，比较预测速度与下一帧真实速度。
2. 20 帧窗口 rollout：复用 stage1 的验证窗口和 window_terms 速度项。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import load_config  # noqa: E402
from data import candidate_starts, load_flight_data, window_batch  # noqa: E402
from engine import load_ckpt  # noqa: E402
from objectives import WINDOW_KEYS, to_tensors, window_terms  # noqa: E402
from rollout import FlockState, rk4_step  # noqa: E402

CKPTS = {"0a": "ckpt_stage0a.pt", "0b": "ckpt_stage0b.pt"}
FLIGHTS = [11, 21, 43, 46]


def _one_step(fd, model, device, use_falcon):
    pos = torch.as_tensor(np.nan_to_num(fd.pos), device=device)
    vel = torch.as_tensor(np.nan_to_num(fd.vel), device=device)
    active = torch.as_tensor(
        fd.observed & np.isfinite(fd.pos).all(-1), device=device)
    fpos = torch.as_tensor(fd.falcon_pos, device=device)
    fvel = torch.as_tensor(fd.falcon_vel, device=device)
    fvalid = torch.as_tensor(fd.falcon_valid, device=device)

    rows = []
    with torch.no_grad():
        for k in range(fd.n_frames - 1):
            state = rk4_step(model, FlockState(
                                 pos[k:k + 1], vel[k:k + 1], active[k:k + 1]),
                             fd.dt, fpos[k:k + 1], fvel[k:k + 1],
                             fvalid[k:k + 1], use_falcon)
            vpred = state.vel[0]
            ok = (active[k] & active[k + 1]).cpu().numpy() \
                & np.isfinite(fd.vel[k]).all(-1) \
                & np.isfinite(fd.vel[k + 1]).all(-1)
            d = np.hypot(fd.pos[k, :, 0] - fd.falcon_pos[k, 0],
                         fd.pos[k, :, 1] - fd.falcon_pos[k, 1])
            near = fd.falcon_valid[k] & (d < model.cfg.falcon_R)
            for subset, sm in (("all", np.ones(fd.n_birds, bool)),
                               ("near", near), ("far", fd.falcon_valid[k] & ~near)):
                m = ok & sm
                if not m.any():
                    continue
                dv = vpred.cpu().numpy()[m] - fd.vel[k + 1, m]
                e = np.linalg.norm(dv, axis=1)
                sp = np.abs(np.linalg.norm(vpred.cpu().numpy()[m], axis=1)
                            - np.linalg.norm(fd.vel[k + 1, m], axis=1))
                rows.append((fd.flight, fd.condition, subset, int(m.sum()),
                             float(np.sqrt(np.mean(e ** 2))), float(np.mean(e)),
                             float(np.mean(sp))))
    return rows


def _window(fd, model, cfg, device, use_falcon, length=20, n=8):
    starts = candidate_starts(fd, length, "init_mask", "eval_mask", cfg,
                              min_active=1, min_obs=1)
    if not len(starts):
        return None
    idx = np.linspace(0, len(starts) - 1, num=min(n, len(starts))).round()
    samples = [(fd, int(starts[int(i)])) for i in sorted(set(idx.tolist()))]
    batch = to_tensors(window_batch(samples, length, cfg), device, WINDOW_KEYS)
    with torch.no_grad():
        pos, vel = window_terms(model, batch, use_falcon=use_falcon)
    return float(pos) * cfg.model.R, float(vel) * cfg.model.U, len(samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=SUB / "results" / "run_demo4")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    run = args.run.resolve()
    out = (args.out or (run / "eval_stage0_velocity.csv")).resolve()
    cfg = load_config(run / "config.json")
    device = torch.device(args.device)
    fds = {f: load_flight_data(f, cfg) for f in FLIGHTS}
    use_falcon = bool(cfg.model.use_falcon)

    step_rows, win_rows = [], []
    for stage, name in CKPTS.items():
        model, _ = load_ckpt(run / name, cfg, device)
        model.eval()
        for fid in FLIGHTS:
            fd = fds[fid]
            by = {}
            for flight, cond, subset, n, vr, vm, sm in _one_step(
                    fd, model, device, use_falcon):
                by.setdefault((cond, subset), []).append((n, vr, vm, sm))
            for (cond, subset), vals in sorted(by.items()):
                n = sum(v[0] for v in vals)
                vr = np.sqrt(sum(v[0] * v[1] ** 2 for v in vals) / n)
                vm = sum(v[0] * v[2] for v in vals) / n
                sm = sum(v[0] * v[3] for v in vals) / n
                step_rows.append([stage, fid, cond, subset, n, vr, vm, sm])
            w = _window(fd, model, cfg, device, use_falcon)
            if w is not None:
                win_rows.append([stage, fid, fd.condition, w[2], w[0], w[1]])

    out.parent.mkdir(parents=True, exist_ok=True)
    print("stage flight cond subset n  vel_RMSE  vel_MAE  speed_MAE")
    for r in step_rows:
        print(f"{r[0]:>5} {r[1]:>6} {r[2]:>4} {r[3]:>6} {r[4]:>3} "
              f"{r[5]:9.4f} {r[6]:8.4f} {r[7]:10.4f}")
    print("\nstage flight cond n_win win_pos_MAE_m win_vel_MAE_ms")
    for r in win_rows:
        print(f"{r[0]:>5} {r[1]:>6} {r[2]:>4} {r[3]:>5} "
              f"{r[4]:14.4f} {r[5]:15.4f}")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "stage", "flight", "condition", "subset", "n",
                    "vel_rmse", "vel_mae", "speed_mae", "win_pos_mae_m",
                    "win_vel_mae_ms"])
        for r in step_rows:
            w.writerow(["one_step", *r, "", ""])
        for r in win_rows:
            w.writerow(["window20", r[0], r[1], r[2], "all", r[3],
                        "", "", "", r[4], r[5]])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
