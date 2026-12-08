"""四飞行 demo 训练入口；正式训练仍用 train.py。"""
import argparse
import json
import sys
from pathlib import Path

import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from common.flights import split_conditions
from config import KernelConfig, save_config
from data import load_flight_data
from engine import fit_stage0a, fit_stage0b, fit_stage1, fit_stage2

DEMO_FLIGHTS = (11, 21, 43, 46)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", type=int, nargs="+", default=list(DEMO_FLIGHTS))
    ap.add_argument("--stage", default="all", choices=["0", "0a", "0b", "1", "2", "all"])
    ap.add_argument("--tag", default="demo4")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--stage0a-steps", type=int, default=None)
    ap.add_argument("--stage0b-steps", type=int, default=None)
    ap.add_argument("--stage1-steps", type=int, default=None)
    ap.add_argument("--stage2-steps", type=int, default=None)
    ap.add_argument("--stage2-window", type=int, default=None)
    ap.add_argument("--stage2-batch", type=int, default=None)
    ap.add_argument("--stage2-chunk", type=int, default=None)
    ap.add_argument("--stage2-long-frac", type=float, default=None)
    ap.add_argument("--val-per-flight", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--no-falcon", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    cfg = KernelConfig(tag=args.tag)
    cfg.data.seed = args.seed
    cfg.train.seed = args.seed
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.width:
        cfg.model.width = args.width
    if args.depth:
        cfg.model.depth = args.depth
    if args.window:
        cfg.train.window = args.window
    if args.stage0a_steps is not None:
        cfg.train.stage0a_steps = args.stage0a_steps
    if args.stage0b_steps is not None:
        cfg.train.stage0b_steps = args.stage0b_steps
    if args.stage1_steps is not None:
        cfg.train.stage1_steps = args.stage1_steps
    if args.stage2_steps is not None:
        cfg.train.stage2_steps = args.stage2_steps
    if args.stage2_window:
        cfg.train.stage2_window = args.stage2_window
    if args.stage2_batch:
        cfg.train.stage2_batch = args.stage2_batch
    if args.stage2_chunk:
        cfg.train.stage2_chunk = args.stage2_chunk
    if args.stage2_long_frac is not None:
        cfg.train.stage2_long_frac = args.stage2_long_frac
    if args.val_per_flight:
        cfg.train.val_per_flight = args.val_per_flight
    if args.eval_every:
        cfg.train.eval_every = args.eval_every
    if args.patience:
        cfg.train.patience = args.patience
    if args.no_falcon:
        cfg.model.use_falcon = False

    fids = sorted(set(int(f) for f in args.flights))
    split = {"train": fids, "val": fids, "test": fids}
    out = args.out or (SUB / "results" / f"run_{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.json")
    (out / "split.json").write_text(json.dumps(split, indent=2))
    print(f"DEMO4 device={device} out={out} flights={fids}", flush=True)
    print("DEMO4 train=val=test; results are not formal test results", flush=True)
    for k, v in split_conditions(split, cfg.data.data_dir or None).items():
        print(f"{k:5s} flights={v['flights']:2d} birds={v['birds']:3d} "
              f"p={v['predator']:2d} c={v['control']:2d}", flush=True)

    cache = {}
    for fid in fids:
        cache[fid] = load_flight_data(fid, cfg)
    conds = {fd.condition for fd in cache.values()}
    missing = {"p", "c"} - conds
    if missing:
        raise SystemExit(f"demo4 needs both predator and control flights; missing {missing}")

    stages = ["0a", "0b", "1", "2"] if args.stage == "all" else (
        ["0a", "0b"] if args.stage == "0" else [args.stage])
    for st in stages:
        if st == "0a":
            fit_stage0a(cfg, split, out, device, cache)
        elif st == "0b":
            fit_stage0b(cfg, split, out, device, cache)
        elif st == "1":
            fit_stage1(cfg, split, out, device, cache)
        elif st == "2":
            fit_stage2(cfg, split, out, device, cache)


if __name__ == "__main__":
    main()
