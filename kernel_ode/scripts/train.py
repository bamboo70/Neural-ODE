"""kernel_ode（重写版）训练入口：阶段 0a / 0b-lite / 1 / 2。

用法（项目根目录下执行）：
  python kernel_ode/scripts/train.py --stage all --tag base
  python kernel_ode/scripts/train.py --stage 0a --tag base
  python kernel_ode/scripts/train.py --stage 2 --tag base --stage2-steps 10  # 冒烟
"""
import argparse
import sys
from pathlib import Path

import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import KernelConfig, default_out, make_split
from train import run_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["0", "0a", "0b", "1", "2", "all"])
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=None,
                    help="falcon_ok 残差阈值 (m²)，默认 7.19")
    ap.add_argument("--init-ckpt", default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--no-self-term", action="store_true",
                    help="结构上移除自项 alpha（不建 MLP、不计算）")
    ap.add_argument("--attn", action="store_true",
                    help="通道注意力 δ（零初始化 + 开门费 λ·mean(δ²)）")
    ap.add_argument("--attn-lambda", type=float, default=None)
    ap.add_argument("--attn-scale", type=float, default=None)
    ap.add_argument("--kernel", choices=["gauss", "cauchy"], default=None,
                    help="交互核形式（默认 gauss）")
    ap.add_argument("--sigma0", type=float, default=None,
                    help="同类核 σ softplus 初值 (m)")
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
    ap.add_argument("--early-stop", choices=["val", "none"], default=None,
                    help="none=固定步数跑满、不用 val（4 测试航班小实验）")
    ap.add_argument("--train-flights", default=None,
                    help="逗号分隔，覆盖 train 划分（小实验用，三个须同时给）")
    ap.add_argument("--val-flights", default=None)
    ap.add_argument("--test-flights", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    cfg = KernelConfig(tag=args.tag)
    cfg.data.seed = args.seed
    cfg.train.seed = args.seed
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.tau is not None:
        cfg.data.falcon_tau = args.tau
    if args.width:
        cfg.model.width = args.width
    if args.depth:
        cfg.model.depth = args.depth
    if args.no_self_term:
        cfg.model.use_self_term = False
    if args.attn:
        cfg.model.attn = True
    if args.attn_lambda is not None:
        cfg.model.attn_lambda = args.attn_lambda
    if args.attn_scale is not None:
        cfg.model.attn_scale = args.attn_scale
    if args.kernel:
        cfg.model.kernel = args.kernel
    if args.sigma0 is not None:
        cfg.model.sigma0 = args.sigma0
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
    if args.stage2_window is not None:
        cfg.train.stage2_window = args.stage2_window
    if args.stage2_batch is not None:
        cfg.train.stage2_batch = args.stage2_batch
    if args.stage2_chunk is not None:
        cfg.train.stage2_chunk = args.stage2_chunk
    if args.stage2_long_frac is not None:
        cfg.train.stage2_long_frac = args.stage2_long_frac
    if args.val_per_flight is not None:
        cfg.train.val_per_flight = args.val_per_flight
    if args.eval_every is not None:
        cfg.train.eval_every = args.eval_every
    if args.patience is not None:
        cfg.train.patience = args.patience
    if args.early_stop is not None:
        cfg.train.early_stop = args.early_stop

    given = [args.train_flights, args.val_flights, args.test_flights]
    if any(x is not None for x in given) and not all(x is not None for x in given):
        ap.error("--train-flights/--val-flights/--test-flights 必须同时给出")
    if args.train_flights is not None:
        split = {
            "train": [int(x) for x in args.train_flights.split(",")],
            "val": [int(x) for x in args.val_flights.split(",")],
            "test": [int(x) for x in args.test_flights.split(",")],
        }
    else:
        split = make_split(cfg)
    out = args.out if args.out is not None else default_out(cfg)
    run_pipeline(cfg, split, out, device, stage=args.stage,
                 init_ckpt=args.init_ckpt)


if __name__ == "__main__":
    main()
