"""逐轨迹 Neural ODE 训练驱动：所有轨迹串行、逐条独立 f，天然断点续跑。

用法：python raw_ode/scripts/train_tracks.py --width 128 [--flights 11 21 43 46]
已有 checkpoint 默认跳过；--force 重训；--max-tracks 用于小冒烟。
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

from common.tracks import flight_ids, iter_tracks
from ode_model import BenchConfig, fit_track


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", type=int, nargs="*", default=None)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-valid", type=int, default=100)
    ap.add_argument("--max-tracks", type=int, default=0)
    ap.add_argument("--sample-per-flight", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    out = args.out or (SUB / "results" / "ckpt" / f"width{args.width}")
    out.mkdir(parents=True, exist_ok=True)
    log_path = args.log or (SUB / "results" / "train_log.csv")
    log_new = not log_path.exists()

    cfg = BenchConfig(width=args.width, window=args.window, batch=args.batch, lr=args.lr,
                      max_steps=args.steps, patience=args.patience,
                      eval_every=args.eval_every, save_every=args.save_every,
                      seed=args.seed)
    fids = args.flights or flight_ids()
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit(f"bad shard {args.shard}/{args.num_shards}")

    tracks = [(fid, tr) for fid in fids
              for tr in iter_tracks(fid, min_valid=args.min_valid,
                                    holdout_frac=args.holdout_frac, seed=args.seed)]
    if args.sample_per_flight and args.sample_per_flight > 0:
        by_flight = {}
        for fid, tr in tracks:
            by_flight.setdefault(fid, []).append((fid, tr))
        picked = []
        for fid, lst in by_flight.items():
            k = min(args.sample_per_flight, len(lst))
            idx = np.linspace(0, len(lst) - 1, num=k).round().astype(int)
            picked.extend(lst[i] for i in sorted(set(idx.tolist())))
        tracks = picked
    if args.num_shards > 1:
        tracks = tracks[args.shard::args.num_shards]

    print(f"device={device} torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"width={args.width} out={out} shard={args.shard}/{args.num_shards} "
          f"tracks={len(tracks)}")

    n_done = n_skip = n_seen = 0
    stop = False
    with open(log_path, "a", newline="") as logf:
        w = csv.writer(logf)
        if log_new:
            w.writerow(["flight", "pigeon", "width", "status", "steps", "best_val",
                        "train_time", "early_stop", "device"])
        for fid, tr in tracks:
            if stop:
                break
            if args.max_tracks and n_seen >= args.max_tracks:
                break
            n_seen += 1
            ck = out / f"flight_{fid:03d}_pigeon_{tr.pigeon_id}.pt"
            res = fit_track(tr, cfg, device, ck, force=args.force)
            if res is None:
                n_skip += 1
                print(f"flight {fid:3d} pigeon {tr.pigeon_id:3d}  skip (ckpt exists)")
                continue
            n_done += 1
            w.writerow([fid, tr.pigeon_id, args.width, res["status"], res["steps"],
                        "" if res["best_val"] is None else f"{res['best_val']:.6f}",
                        f"{res['train_time']:.1f}", int(res["early_stop"]), str(device)])
            logf.flush()
            bv = "-" if res["best_val"] is None else f"{res['best_val']:.5f}"
            print(f"flight {fid:3d} pigeon {tr.pigeon_id:3d}  {res['status']:9s} "
                  f"steps={res['steps']:4d} val={bv:>8s} "
                  f"t={res['train_time']:6.1f}s early={int(res['early_stop'])}")

    print(f"\ndone={n_done} skipped={n_skip} seen={n_seen}  ckpt dir: {out}")


if __name__ == "__main__":
    main()
