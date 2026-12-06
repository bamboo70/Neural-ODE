"""kernel_ode 评测入口：严格 rollout + PCHIP 同口径。"""
import argparse
import sys
from pathlib import Path

import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import KernelConfig, default_out, load_config
from evaluate import run_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None, help="run_<tag> 目录")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--no-falcon", action="store_true")
    args = ap.parse_args()

    if args.run is not None:
        run = args.run
    elif args.config is not None:
        run = default_out(load_config(args.config))
    else:
        run = default_out(KernelConfig())
    cfg_path = args.config or (run / "config.json")
    cfg = load_config(cfg_path)
    ckpt = args.ckpt
    if ckpt is None:
        for name in ("ckpt_stage2.pt", "ckpt_stage1.pt", "ckpt_stage0b.pt", "ckpt_stage0a.pt"):
            if (run / name).exists():
                ckpt = run / name
                break
    if ckpt is None:
        raise SystemExit(f"no checkpoint under {run}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    out = args.out or run
    use_falcon = not args.no_falcon
    suffix = args.suffix or ("" if use_falcon else "_nofalcon")
    print(f"ckpt={ckpt} device={device} out={out}", flush=True)
    run_eval(cfg, ckpt, out, device, use_falcon=use_falcon, suffix=suffix)


if __name__ == "__main__":
    main()
