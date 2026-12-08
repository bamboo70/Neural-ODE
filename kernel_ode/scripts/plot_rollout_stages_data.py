"""诊断版 rollout 图：焦点鸽自由积分，其余鸽子逐帧注入真实观测。

与 plot_rollout_stages.py 的 closed-loop 版区分：后者所有鸽子都由模型积分。
本脚本在每个锚点用真实状态初始化整群；之后只对非焦点鸽中“当前帧有观测”的
个体注入真实位置和速度。缺失帧不注入，该个体继续按模型积分，直到再次有观测。
焦点鸽从锚点之后不再注入。因此这是 teacher-forced 诊断，不是正式评测口径。

输出默认 rollout_stages_data/，目录结构与 closed-loop 版相同。
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from common.metrics import direction_error_deg  # noqa: E402
from config import load_config  # noqa: E402
from data import load_flight_data, velocity_at  # noqa: E402
from engine import load_ckpt  # noqa: E402
from evaluate import rollout_flight  # noqa: E402
from objectives import WINDOW_KEYS, to_tensors  # noqa: E402
from plot_rollout_stages import (  # noqa: E402
    STAGE_CKPTS, STAGE_NAMES, _anchor_batch, _bird_slice, _limits,
    _obs_starts, _strict_metrics, collect_paths, make_gif, plot_last,
    read_picks,
)
from rollout import rollout_window  # noqa: E402


def _data_anchor_batch(fd, starts, focal_j):
    """锚点初值 + 非焦点鸽逐帧真实观测注入。"""
    batch = _anchor_batch(fd, starts)
    starts = np.asarray(sorted(int(s) for s in starts), dtype=np.int64)
    T = fd.n_frames
    for b, s in enumerate(starts):
        rem = T - int(s)
        for k in range(1, rem):
            frame = int(s) + k
            obs = fd.observed[frame] & np.isfinite(fd.pos[frame]).all(-1)
            obs[focal_j] = False
            if not obs.any():
                continue
            batch["inj_mask"][b, k, obs] = True
            batch["inj_pos"][b, k, obs] = fd.pos[frame, obs]
            for j in np.flatnonzero(obs):
                batch["inj_vel"][b, k, int(j)] = velocity_at(fd, frame, int(j))
    return batch


@torch.no_grad()
def anchor_rollout_data(model, fd, starts, focal_j, cfg, device, use_falcon):
    """一次批量积分某只焦点鸽的全部锚点。"""
    batch = _data_anchor_batch(fd, starts, focal_j)
    t = to_tensors(batch, device, WINDOW_KEYS)
    pred, _, _, _ = rollout_window(model, t, use_falcon=use_falcon)
    return pred.cpu().numpy(), np.asarray(sorted(int(s) for s in starts)), \
        int(min(starts))


def _anchor_metrics(fd, j, paths):
    """汇总所有锚点路径上的 holdout 误差，仅供诊断对照。"""
    errs, dirs = [], []
    for s, xy, _ in paths:
        true = fd.pos[s:s + len(xy), j]
        m = fd.holdout[s:s + len(xy), j] & np.isfinite(true).all(-1) \
            & np.isfinite(xy).all(-1)
        if not m.any():
            continue
        d = xy[m] - true[m]
        errs.append(np.hypot(d[:, 0], d[:, 1]))
        dirs.append(direction_error_deg(xy, true, m))
    if not errs:
        return {"rmse": float("nan"), "mae": float("nan"),
                "dir_deg": float("nan"), "n_eval": 0}
    e = np.concatenate(errs)
    dirs = np.asarray([d for d in dirs if np.isfinite(d)], dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(e)),
        "dir_deg": float(np.median(dirs)) if dirs.size else float("nan"),
        "n_eval": int(e.size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path,
                    default=SUB / "results" / "run_demo4")
    ap.add_argument("--stages", nargs="+", default=["0a", "0b", "1", "2"],
                    choices=sorted(STAGE_CKPTS))
    ap.add_argument("--flights", nargs="+", type=int, default=[11, 21, 43, 46])
    ap.add_argument("--raw-metrics", type=Path,
                    default=REPO / "raw_ode/results/stage1_s6/metrics_width256.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--anchor-stride", type=int, default=1,
                    help="每隔几个观测帧取一个 rollout 锚点")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    run = args.run.resolve()
    out = (args.out or (run / "rollout_stages_data")).resolve()
    cfg = load_config(run / "config.json")
    picks = read_picks(args.raw_metrics, args.flights)
    device = torch.device(args.device)
    use_falcon = bool(cfg.model.use_falcon)
    print(f"run={run}\nout={out}\ndevice={device} use_falcon={use_falcon}\n"
          f"neighbors=data", flush=True)

    cache = {f: load_flight_data(f, cfg) for f in args.flights}
    rows = []
    for stage in args.stages:
        ckpt = run / STAGE_CKPTS[stage]
        if not ckpt.exists():
            raise SystemExit(f"missing checkpoint: {ckpt}")
        model, _ = load_ckpt(ckpt, cfg, device)
        model.eval()
        for fid in args.flights:
            fd = cache[fid]
            t0 = time.time()
            strict = _strict_metrics(
                fd, rollout_flight(model, fd, cfg, use_falcon=use_falcon))
            lims = _limits(fd)
            for pid in picks[fid]:
                j = _bird_slice(fd, pid)
                starts = _obs_starts(fd, j, args.anchor_stride)
                pred, st, _ = anchor_rollout_data(
                    model, fd, starts, j, cfg, device, use_falcon)
                paths = collect_paths(fd, j, pred, st)
                anchor = _anchor_metrics(fd, j, paths)
                rec = strict.get(pid, {})
                rows.append({
                    "stage": stage, "flight": fid, "pigeon": pid,
                    "condition": fd.condition, "neighbors": "data",
                    "rmse_strict": rec.get("rmse", float("nan")),
                    "mae_strict": rec.get("mae", float("nan")),
                    "dir_deg_strict": rec.get("dir_deg", float("nan")),
                    "n_eval_strict": rec.get("n_eval", 0),
                    "rmse_anchor": anchor["rmse"],
                    "mae_anchor": anchor["mae"],
                    "dir_deg_anchor": anchor["dir_deg"],
                    "n_eval_anchor": anchor["n_eval"],
                })
                plot_last(fd, stage, pid, j, paths, lims, strict, out)
                make_gif(fd, stage, pid, j, paths, lims, out,
                         args.frame_step, args.fps)
                del pred
            print(f"{STAGE_NAMES[stage]} flight {fid}: "
                  f"{len(picks[fid])} focal pigeons, "
                  f"{time.time() - t0:.1f}s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "metrics_rollout_by_stage.csv"
    fields = ["stage", "flight", "pigeon", "condition", "neighbors",
              "rmse_strict", "mae_strict", "dir_deg_strict", "n_eval_strict",
              "rmse_anchor", "mae_anchor", "dir_deg_anchor", "n_eval_anchor"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
