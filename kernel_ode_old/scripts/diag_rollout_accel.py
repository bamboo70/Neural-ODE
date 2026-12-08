"""检查各阶段模型在真实状态上的加速度幅值与方向，定位 rollout 近似匀速的原因。"""
import sys
from pathlib import Path

import numpy as np
import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import load_config  # noqa: E402
from data import load_flight_data  # noqa: E402
from engine import load_ckpt  # noqa: E402
from geometry import (conspecific_pairs, local_to_global,  # noqa: E402
                      weighted_mean)

CKPTS = {"0a": "ckpt_stage0a.pt", "0b": "ckpt_stage0b.pt",
         "1": "ckpt_stage1.pt", "2": "ckpt_stage2.pt"}


def main():
    run = (SUB / "results" / "run_demo4").resolve()
    cfg = load_config(run / "config.json")
    device = torch.device("cpu")
    fds = {f: load_flight_data(f, cfg) for f in (11, 21, 43, 46)}
    print("stage flight cond  n   |a_pred|  |a_true|  |err|  corr"
          "  raw_med gain_med gain_min gain_max")
    for stage, name in CKPTS.items():
        model, _ = load_ckpt(run / name, cfg, device)
        model.eval()
        for fid, fd in fds.items():
            pos = torch.as_tensor(np.nan_to_num(fd.pos), device=device)
            vel = torch.as_tensor(np.nan_to_num(fd.vel), device=device)
            active = torch.as_tensor(fd.observed & np.isfinite(fd.pos).all(-1),
                                     device=device)
            fpos = torch.as_tensor(fd.falcon_pos, device=device)
            fvel = torch.as_tensor(fd.falcon_vel, device=device)
            fvalid = torch.as_tensor(fd.falcon_valid, device=device)
            with torch.no_grad():
                acc = model(pos, vel, active, fpos, fvel, fvalid,
                            use_falcon=bool(cfg.model.use_falcon))
                g = conspecific_pairs(pos, vel, active, cfg.model.R,
                                      p=model.w_power())
                feat = torch.stack([g["d"] / cfg.model.R,
                                    g["u_par"] / cfg.model.U,
                                    g["u_perp"] / cfg.model.U], dim=-1)
                raw = local_to_global(g["unit"],
                                      model.f(feat) * cfg.model.accel_scale)
                raw = weighted_mean(raw, g["w"], g["w_sum"])
                gain = model._gain(g, vel)
            m = torch.as_tensor(fd.accel_mask & np.isfinite(fd.accel).all(-1),
                                device=device) & active & g["has"]
            ap = acc[m].cpu().numpy()
            at = fd.accel[m.cpu().numpy()]
            if not len(ap):
                continue
            npn = np.linalg.norm(ap, axis=1)
            ntn = np.linalg.norm(at, axis=1)
            err = np.linalg.norm(ap - at, axis=1)
            corr = np.corrcoef(ap.ravel(), at.ravel())[0, 1]
            raw_med = float(torch.linalg.norm(raw[m], dim=-1).median())
            gm = gain[m].cpu().numpy()
            print(f"{stage:>5} {fid:>6} {fd.condition:>3} {len(ap):>4} "
                  f"{npn.mean():9.4f} {ntn.mean():9.4f} {err.mean():6.4f} "
                  f"{corr:6.3f} {raw_med:8.4f} {np.median(gm):8.4f} "
                  f"{gm.min():8.4f} {gm.max():8.4f}")


if __name__ == "__main__":
    main()
