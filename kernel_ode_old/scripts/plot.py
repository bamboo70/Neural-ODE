"""从 run 目录的产物画图；不加载 checkpoint / torch。"""
import argparse
import sys
from pathlib import Path

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import KernelConfig, default_out
from viz import plot_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    run = args.run or default_out(KernelConfig())
    pred = args.pred or (run / f"pred_test{args.suffix}.npz")
    if not pred.exists():
        raise SystemExit(f"missing {pred}")
    out = args.out or (run / "figs")
    paths = plot_all(pred, out, args.suffix)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
