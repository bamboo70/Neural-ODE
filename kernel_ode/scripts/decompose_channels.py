"""三通道分解：teacher-forced 单帧分解统计 + 图（诊断，供整合方案选型）。

对每个 stage ckpt × 每个航班，逐帧在真值状态上把总加速度拆成
自项/同类/天敌三通道，按速度、距天敌距离分层统计幅值与
沿 heading/垂直分量。输出 CSV + PNG 到 <run>/decompose/。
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
from data import frame_batch, load_flight  # noqa: E402
from model import FlockModel  # noqa: E402

STAGES = ["0a", "0b", "1", "2"]
CKPT = {"0a": "ckpt_stage0a.pt", "0b": "ckpt_stage0b.pt",
        "1": "ckpt_stage1.pt", "2": "ckpt_stage2.pt"}
DEFAULT_FLIGHTS = [9, 11, 21, 22, 32, 38, 43, 46]
CHUNK = 512
SPEED_BINS = [0, 10, 15, 20, 25, 30, np.inf]
FALCON_BINS = [0, 25, 50, 100, np.inf]


def _med(a):
    return float(np.median(a)) if len(a) else float("nan")


def _corr(a, b):
    if len(a) < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den < 1e-12:
        return float("nan")
    return float((a * b).sum() / den)


def collect(run, flights, stages, every, device):
    cfg = load_config(run / "config.json")
    data = {}
    for stage in stages:
        ck = torch.load(run / CKPT[stage], map_location="cpu",
                        weights_only=False)
        model = FlockModel(cfg)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        cols = {"fid": [], "cond": [], "speed": [], "dist": [],
                "self_par": [], "c_par": [], "fp_par": [],
                "c_perp": [], "fp_perp": [], "self_mag": [], "c_mag": [],
                "fp_mag": [], "tot_mag": [], "fok": []}
        for fid in flights:
            fd = load_flight(fid, cfg)
            ks = list(range(0, fd.n_frames, every))
            for i in range(0, len(ks), CHUNK):
                b = frame_batch([(fd, k) for k in ks[i:i + CHUNK]])
                pos = torch.from_numpy(b["pos"]).to(device)
                vel = torch.from_numpy(b["vel"]).to(device)
                heading = torch.from_numpy(b["heading"]).to(device)
                hok = torch.from_numpy(b["heading_ok"]).to(device)
                vok = torch.from_numpy(b["vel_ok"]).to(device)
                falcon = {k: torch.from_numpy(v).to(device)
                          for k, v in b["falcon"].items()}
                with torch.no_grad():
                    d = model.decompose(pos, vel, heading, hok, pos, vel,
                                        vok, falcon=falcon)
                has_nbr = (vok.sum(1)[:, None] - vok.float()) >= 1.0
                mask = hok & vok & has_nbr
                e_h = torch.stack([torch.cos(heading), torch.sin(heading)],
                                  dim=-1)
                perp = torch.stack([-e_h[..., 1], e_h[..., 0]], dim=-1)
                speed = vel.norm(dim=-1)
                dist = torch.sqrt((falcon["x"][:, None] - pos[..., 0]) ** 2
                                  + (falcon["y"][:, None] - pos[..., 1]) ** 2)
                m = mask.cpu().numpy().ravel()
                n = int(m.sum())
                if n == 0:
                    continue
                cols["fid"].append(np.full(n, fid, dtype=np.int32))
                cols["cond"].append(np.full(n, fd.condition, dtype=object))
                cols["speed"].append(speed.cpu().numpy().ravel()[m])
                cols["dist"].append(dist.cpu().numpy().ravel()[m])
                cols["self_par"].append(
                    (d["self"] * e_h).sum(-1).cpu().numpy().ravel()[m])
                cols["c_par"].append(
                    (d["conspecific"] * e_h).sum(-1).cpu().numpy().ravel()[m])
                fp = d["falcon"]
                if fp is not None:
                    cols["fp_par"].append(
                        (fp * e_h).sum(-1).cpu().numpy().ravel()[m])
                    cols["fp_perp"].append(
                        (fp * perp).sum(-1).abs().cpu().numpy().ravel()[m])
                    cols["fp_mag"].append(
                        fp.norm(dim=-1).cpu().numpy().ravel()[m])
                else:
                    cols["fp_par"].append(np.zeros(n, dtype=np.float32))
                    cols["fp_perp"].append(np.zeros(n, dtype=np.float32))
                    cols["fp_mag"].append(np.zeros(n, dtype=np.float32))
                cols["c_perp"].append(
                    (d["conspecific"] * perp).sum(-1).abs()
                    .cpu().numpy().ravel()[m])
                cols["self_mag"].append(
                    d["self"].norm(dim=-1).cpu().numpy().ravel()[m])
                cols["c_mag"].append(
                    d["conspecific"].norm(dim=-1).cpu().numpy().ravel()[m])
                cols["tot_mag"].append(
                    d["total"].norm(dim=-1).cpu().numpy().ravel()[m])
                cols["fok"].append(
                    (falcon["ok"][:, None].expand_as(mask) & mask)
                    .cpu().numpy().ravel()[m])
        data[stage] = {k: np.concatenate(v) for k, v in cols.items()}
    return data


def by_flight_rows(data, stages, flights):
    header = ["stage", "flight", "cond", "split", "n",
              "med_self_mag", "med_c_mag", "med_fp_mag", "med_tot_mag",
              "med_self_par", "med_c_par", "med_fp_par",
              "med_c_perp", "med_fp_perp", "frac_c_steer",
              "corr_self_c_par", "corr_self_fp_par"]
    rows = []
    for stage in stages:
        d = data[stage]
        for fid in flights:
            mf = d["fid"] == fid
            if not mf.any():
                continue
            cond = str(d["cond"][mf][0])
            splits = {"all": mf, "falcon": mf & d["fok"],
                      "nofalcon": mf & ~d["fok"]}
            for name, sel in splits.items():
                if not sel.any():
                    continue
                frac = _med(d["c_perp"][sel] > np.abs(d["c_par"][sel]))
                rows.append([stage, fid, cond, name, int(sel.sum()),
                             _med(d["self_mag"][sel]), _med(d["c_mag"][sel]),
                             _med(d["fp_mag"][sel]), _med(d["tot_mag"][sel]),
                             _med(d["self_par"][sel]), _med(d["c_par"][sel]),
                             _med(d["fp_par"][sel]), _med(d["c_perp"][sel]),
                             _med(d["fp_perp"][sel]), frac,
                             _corr(d["self_par"][sel], d["c_par"][sel]),
                             _corr(d["self_par"][sel], d["fp_par"][sel])])
    return header, rows


def by_speed_rows(data, stages):
    header = ["stage", "bin_lo", "bin_hi", "n", "med_speed",
              "med_self_par", "med_c_par", "med_fp_par",
              "med_c_perp", "med_fp_perp"]
    rows = []
    for stage in stages:
        d = data[stage]
        s = d["speed"]
        for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
            sel = (s >= lo) & (s < hi)
            rows.append([stage, lo, "inf" if np.isinf(hi) else hi,
                         int(sel.sum()), _med(s[sel]),
                         _med(d["self_par"][sel]), _med(d["c_par"][sel]),
                         _med(d["fp_par"][sel]), _med(d["c_perp"][sel]),
                         _med(d["fp_perp"][sel])])
    return header, rows


def by_falcon_rows(data, stages):
    header = ["stage", "bin_lo", "bin_hi", "n", "med_dist",
              "med_self_mag", "med_c_mag", "med_fp_mag",
              "med_self_par", "med_c_par", "med_fp_par"]
    rows = []
    for stage in stages:
        d = data[stage]
        sel = d["fok"]
        dist = d["dist"][sel]
        for lo, hi in zip(FALCON_BINS[:-1], FALCON_BINS[1:]):
            b = (dist >= lo) & (dist < hi)
            idx = np.flatnonzero(sel)[b]
            if not len(idx):
                continue
            rows.append([stage, lo, "inf" if np.isinf(hi) else hi,
                         int(len(idx)), _med(dist[b]),
                         _med(d["self_mag"][idx]), _med(d["c_mag"][idx]),
                         _med(d["fp_mag"][idx]), _med(d["self_par"][idx]),
                         _med(d["c_par"][idx]), _med(d["fp_par"][idx])])
    return header, rows


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def fig_mag_by_stage(data, stages, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, cond in zip(axes, ["p", "c"]):
        labels, s_self, s_c, s_fp = [], [], [], []
        for stage in stages:
            d = data[stage]
            sel = d["cond"] == cond
            labels.append(stage)
            s_self.append(_med(d["self_mag"][sel]))
            s_c.append(_med(d["c_mag"][sel]))
            s_fp.append(_med(d["fp_mag"][sel]))
        x = np.arange(len(labels))
        w = 0.28
        ax.bar(x - w, s_self, w, label="self")
        ax.bar(x, s_c, w, label="conspecific")
        ax.bar(x + w, s_fp, w, label="falcon")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"condition={cond}")
        ax.set_ylabel("median |a| (m/s^2)")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("channel magnitudes by stage (teacher-forced)")
    fig.tight_layout()
    fig.savefig(out / "mag_by_stage.png", dpi=150)
    plt.close(fig)


def fig_par_by_speed(data, stages, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, stage in zip(axes.ravel(), stages):
        d = data[stage]
        s = d["speed"]
        x = []
        s_self, s_c, s_fp = [], [], []
        for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
            sel = (s >= lo) & (s < hi)
            if not sel.any():
                continue
            x.append((lo + (min(hi, 40) if np.isfinite(hi) else 35)) / 2
                     if np.isfinite(hi) else 32.5)
            s_self.append(_med(d["self_par"][sel]))
            s_c.append(_med(d["c_par"][sel]))
            s_fp.append(_med(d["fp_par"][sel]))
        ax.plot(x, s_self, "o-", label="self (along heading)")
        ax.plot(x, s_c, "s--", label="conspecific")
        ax.plot(x, s_fp, "^:", label="falcon")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(f"stage {stage}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("speed (m/s)")
    axes[1, 1].set_xlabel("speed (m/s)")
    axes[0, 0].set_ylabel("median along-heading accel (m/s^2)")
    axes[1, 0].set_ylabel("median along-heading accel (m/s^2)")
    fig.suptitle("throttle/brake balance vs speed by stage")
    fig.tight_layout()
    fig.savefig(out / "par_by_speed.png", dpi=150)
    plt.close(fig)


def fig_mag_by_falcon(data, stages, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, stage in zip(axes.ravel(), stages):
        d = data[stage]
        sel = d["fok"]
        dist = d["dist"][sel]
        x = []
        s_self, s_c, s_fp = [], [], []
        for lo, hi in zip(FALCON_BINS[:-1], FALCON_BINS[1:]):
            b = (dist >= lo) & (dist < hi)
            if not b.any():
                continue
            idx = np.flatnonzero(sel)[b]
            x.append((lo + min(hi, 150)) / 2 if np.isfinite(hi) else 125)
            s_self.append(_med(d["self_mag"][idx]))
            s_c.append(_med(d["c_mag"][idx]))
            s_fp.append(_med(d["fp_mag"][idx]))
        ax.plot(x, s_self, "o-", label="self")
        ax.plot(x, s_c, "s--", label="conspecific")
        ax.plot(x, s_fp, "^:", label="falcon")
        ax.set_title(f"stage {stage}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("falcon horizontal distance (m)")
    axes[1, 1].set_xlabel("falcon horizontal distance (m)")
    axes[0, 0].set_ylabel("median |a| (m/s^2)")
    axes[1, 0].set_ylabel("median |a| (m/s^2)")
    fig.suptitle("channel magnitudes vs falcon distance by stage")
    fig.tight_layout()
    fig.savefig(out / "mag_by_falcon_dist.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=SUB / "results" / "run_base")
    ap.add_argument("--stages", default="0a,0b,1,2")
    ap.add_argument("--flights", default=",".join(str(f) for f in DEFAULT_FLIGHTS))
    ap.add_argument("--every", type=int, default=1, help="帧抽样间隔（航班为短片段，默认全帧）")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    flights = [int(x) for x in args.flights.split(",") if x.strip()]
    out = args.run / "decompose"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"decompose run={args.run} stages={stages} flights={flights} "
          f"every={args.every} device={device}", flush=True)

    data = collect(args.run, flights, stages, args.every, device)
    for stage in stages:
        d = data[stage]
        sel20 = (d["speed"] >= 15) & (d["speed"] < 25)
        print(f"stage {stage}: n={len(d['speed'])} "
              f"med_self_par(15-25m/s)={_med(d['self_par'][sel20]):.3f} "
              f"med_c_par(15-25)={_med(d['c_par'][sel20]):.3f} "
              f"med_fp_par(15-25)={_med(d['fp_par'][sel20]):.3f} "
              f"corr(self_par,c_par)={_corr(d['self_par'], d['c_par']):.3f} "
              f"corr(self_par,fp_par)={_corr(d['self_par'], d['fp_par']):.3f} "
              f"frac_c_steer={_med(d['c_perp'] > np.abs(d['c_par'])):.3f} "
              f"med_|self|={_med(d['self_mag']):.3f} "
              f"med_|c|={_med(d['c_mag']):.3f} "
              f"med_|fp|={_med(d['fp_mag']):.3f} "
              f"med_|fp|_fok={_med(d['fp_mag'][d['fok']]):.3f} "
              f"n_fok={int(d['fok'].sum())}", flush=True)

    h1, r1 = by_flight_rows(data, stages, flights)
    write_csv(out / "by_flight_stage.csv", h1, r1)
    h2, r2 = by_speed_rows(data, stages)
    write_csv(out / "by_speed_bin.csv", h2, r2)
    h3, r3 = by_falcon_rows(data, stages)
    write_csv(out / "by_falcon_bin.csv", h3, r3)
    fig_mag_by_stage(data, stages, out)
    fig_par_by_speed(data, stages, out)
    fig_mag_by_falcon(data, stages, out)
    print("DECOMP_DONE", flush=True)


if __name__ == "__main__":
    main()
