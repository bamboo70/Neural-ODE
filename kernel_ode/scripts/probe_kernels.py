"""核审问（probe）：α 曲线、f/fp 合成扫描、数据分布、通道-接近率/距离分层、转向归因、天敌事件稀疏性。

回答的问题：
1. f 核对"正前方迎面接近"的邻居是否输出刹车（u_par<0 时沿 heading 分量）？
2. f/fp 核的形状随阶段如何演化（合成输入扫描，含 OOD 外推）？
3. "分工是数据塑形"的佐证：数据里速度、邻居 u_par、最近邻距离、转弯率的分布；
4. 通道对接近率/近距的带内响应：corr(c_par, nbr_u_par)、按 nbr_u_par / min_d 分层；
5. 高转弯帧的转向归因（各通道对法向加速度的贡献）；
6. 天敌事件稀疏性（falcon_ok 段长度、近距占比）。

输出 run_base/probe/ 下 CSV+PNG。teacher-forced，单帧。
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

from config import HSCALE, RPRIME, U, VSCALE, load_config  # noqa: E402
from data import frame_batch, load_flight  # noqa: E402
from model import FlockModel  # noqa: E402

CKPT = {"0a": "ckpt_stage0a.pt", "0b": "ckpt_stage0b.pt",
        "1": "ckpt_stage1.pt", "2": "ckpt_stage2.pt"}
FLIGHTS = [9, 11, 21, 22, 32, 38, 43, 46]
CHUNK = 512
SPEED_BINS = [0, 10, 15, 20, 25, 30, np.inf]
UPAR_BINS = [-np.inf, -0.75, -0.25, 0.25, 0.75, np.inf]
MIND_BINS = [0, 1, 2, 4, 8, np.inf]


def _med(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


def _corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den < 1e-12:
        return float("nan")
    return float((a * b).sum() / den)


def load_model(run, cfg, stage):
    ck = torch.load(run / CKPT[stage], map_location="cpu",
                    weights_only=False)
    model = FlockModel(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


# ---------- A. alpha ----------
def alpha_stages(run, cfg, stages):
    scale = float(cfg.model.accel_scale)
    s = torch.linspace(0.0, 60.0, 121)
    x = (s / U).unsqueeze(-1)
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for st in stages:
        model = load_model(run, cfg, st)
        if getattr(model, "alpha", None) is None:
            print("self-term disabled (alpha is None) — skip alpha query",
                  flush=True)
            plt.close(fig)
            return [], None
        with torch.no_grad():
            a = (model.alpha(x) * scale).squeeze(-1).numpy()
        sigma = float(model.sigma().detach())
        ax.plot(s.numpy(), a, label=f"{st} (sigma={sigma:.2f})")
        sgn = np.sign(a)
        cross = np.flatnonzero(sgn[1:] < sgn[:-1])
        s0 = float(s[cross[0]]) if len(cross) else float("nan")
        iu = int(np.argmin(np.abs(s.numpy() - U)))
        i2 = int(np.argmin(np.abs(s.numpy() - 2 * U)))
        rows.append({"stage": st, "sigma": sigma,
                     "alpha_0": float(a[0]), "alpha_U": float(a[iu]),
                     "alpha_2U": float(a[i2]), "alpha_3U": float(a[-1]),
                     "zero_cross_speed": s0})
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvline(U, color="0.6", lw=0.8, ls="--")
    ax.set_xlabel("speed s (m/s)")
    ax.set_ylabel("along-heading accel (m/s^2)")
    ax.set_title("self-term alpha(s) by stage")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return rows, fig


# ---------- B. f 核合成扫描 ----------
F_DS = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]
F_UPS = [-2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]


def f_sweep(model, cfg):
    """单邻居 θ=0（正前方），u_par × d 网格 → 身体系 (along, perp)。"""
    scale = float(cfg.model.accel_scale)
    sigma = float(model.sigma().detach())
    along = np.zeros((len(F_UPS), len(F_DS)))
    perp = np.zeros_like(along)
    with torch.no_grad():
        for i, up in enumerate(F_UPS):
            for j, d in enumerate(F_DS):
                feat = torch.tensor([[d / sigma, 1.0, 0.0, up, 0.0]])
                out = model.f(feat)[0] * scale
                along[i, j] = float(out[0])
                perp[i, j] = float(out[1])
    return along, perp


def f_bearing(model, cfg, d=1.0, up=-1.0, n=72):
    scale = float(cfg.model.accel_scale)
    sigma = float(model.sigma().detach())
    th = np.linspace(-np.pi, np.pi, n)
    along, perp = np.zeros(n), np.zeros(n)
    with torch.no_grad():
        for i, t in enumerate(th):
            feat = torch.tensor(
                [[d / sigma, float(np.cos(t)), float(np.sin(t)), up, 0.0]],
                dtype=torch.float32)
            out = model.f(feat)[0] * scale
            along[i] = float(out[0])
            perp[i] = float(out[1])
    return th, along, perp


# ---------- C. fp 核合成扫描 ----------
def fp_probe(model, cfg, d_h, theta_f, fh, pr, u_perp_t):
    """焦点鸟原点、heading=0、速度 (U,0)；天敌几何+水平速度构造 (pr,u_perp)。"""
    d3 = float(np.sqrt(d_h ** 2 + fh ** 2))
    dx, dy = d_h * np.cos(theta_f), d_h * np.sin(theta_f)
    a = pr * d3 / d_h if d_h > 1e-6 else 0.0
    vx = float(a * np.cos(theta_f) - u_perp_t * np.sin(theta_f))
    vy = float(a * np.sin(theta_f) + u_perp_t * np.cos(theta_f))
    falcon = {"ok": torch.ones(1, dtype=torch.bool),
              "x": torch.tensor([float(dx)], dtype=torch.float32),
              "y": torch.tensor([float(dy)], dtype=torch.float32),
              "h": torch.tensor([float(fh)], dtype=torch.float32),
              "vx": torch.tensor([vx], dtype=torch.float32),
              "vy": torch.tensor([vy], dtype=torch.float32),
              "vh": torch.zeros(1, dtype=torch.float32)}
    pos = torch.zeros(1, 1, 2)
    vel = torch.tensor([[[U, 0.0]]])
    heading = torch.zeros(1, 1)
    hok = torch.ones(1, 1, dtype=torch.bool)
    with torch.no_grad():
        out = model.falcon_accel(pos, vel, heading, hok, falcon)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def fp_dist_sweep(model, cfg, pr=-U):
    ds = [5, 10, 15, 20, 25, 50, 75, 100, 150, 200]
    along, perp = [], []
    for d_h in ds:
        al, pe = fp_probe(model, cfg, d_h, 0.0, 0.0, pr, 0.0)
        along.append(al)
        perp.append(pe)
    return np.asarray(ds, dtype=float), np.asarray(along), np.asarray(perp)


def fp_pr_grid(model, cfg):
    ds = [10, 25, 50, 100]
    prs = [-2 * U, -U, -0.5 * U, 0.0, 0.5 * U]
    along = np.zeros((len(prs), len(ds)))
    perp = np.zeros_like(along)
    for i, pr in enumerate(prs):
        for j, d_h in enumerate(ds):
            along[i, j], perp[i, j] = fp_probe(model, cfg, d_h, 0.0, 0.0, pr, 0.0)
    return prs, ds, along, perp


def fp_bearing_sweep(model, cfg, pr=-U, n=72):
    th = np.linspace(-np.pi, np.pi, n)
    along, perp = np.zeros(n), np.zeros(n)
    for i, t in enumerate(th):
        along[i], perp[i] = fp_probe(model, cfg, 25.0, t, 0.0, pr, 0.0)
    return th, along, perp


# ---------- D. 数据分布（与阶段无关） ----------
def turn_rates(fd):
    h = np.asarray(fd.heading, dtype=float)
    d = np.diff(h, axis=0)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    r = np.full((fd.n_frames, h.shape[1]), np.nan)
    r[:-1] = np.abs(d) / fd.dt
    return r


def data_dist(cfg, flights):
    speeds, upars, minds, turns = [], [], [], []
    for fid in flights:
        fd = load_flight(fid, cfg)
        m = fd.observed & np.isfinite(fd.heading) \
            & np.isfinite(fd.vel).all(-1)
        speeds.append(np.linalg.norm(fd.vel, axis=-1)[m])
        tr = turn_rates(fd)
        turns.append(tr[m])
        for k in range(fd.n_frames):
            vok = fd.observed[k] & np.isfinite(fd.vel[k]).all(-1)
            idx = np.flatnonzero(vok)
            if len(idx) < 2:
                continue
            posk = fd.pos[k][idx]
            velk = fd.vel[k][idx]
            delta = posk[None, :, :] - posk[:, None, :]
            d = np.linalg.norm(delta, axis=-1)
            np.fill_diagonal(d, np.inf)
            ok = np.isfinite(d)
            e = delta / (d[..., None] + 1e-8)
            u = velk[None, :, :] - velk[:, None, :]
            up = ((u * e).sum(-1) / U)[ok]
            upars.append(up)
            minds.append(np.min(d, axis=1))
    speeds = np.concatenate(speeds)
    upars = np.concatenate(upars)
    minds = np.concatenate(minds)
    turns = np.concatenate(turns)
    return speeds, upars, minds, turns


def falcon_events(cfg, flights):
    rows = []
    for fid in flights:
        fd = load_flight(fid, cfg)
        fok = np.asarray(fd.falcon_ok, dtype=bool)
        n_frames = fd.n_frames
        runs = []
        run = 0
        for v in fok:
            if v:
                run += 1
            else:
                if run:
                    runs.append(run)
                run = 0
        if run:
            runs.append(run)
        dists = []
        if fok.any():
            fx, fy = fd.falcon_x, fd.falcon_y
            for k in np.flatnonzero(fok):
                vok = fd.observed[k] & np.isfinite(fd.pos[k]).all(-1)
                if not vok.any():
                    continue
                d = np.linalg.norm(fd.pos[k][vok] - np.array([fx[k], fy[k]]),
                                   axis=-1)
                dists.append(float(d.min()))
        rows.append({"flight": fid, "cond": str(fd.condition),
                     "n_frames": n_frames, "n_fok": int(fok.sum()),
                     "n_runs": len(runs),
                     "med_run_len": _med(runs) if runs else 0.0,
                     "max_run_len": max(runs) if runs else 0.0,
                     "med_min_dist": _med(dists),
                     "min_min_dist": float(min(dists)) if dists else float("nan")})
    return rows


# ---------- E. teacher-forced 分层统计 ----------
def collect(run, cfg, flights, stages):
    data = {}
    turns_by_fid = {}
    for fid in flights:
        turns_by_fid[fid] = turn_rates(load_flight(fid, cfg))
    for stage in stages:
        model = load_model(run, cfg, stage)
        cols = {"c_par": [], "c_perp": [], "self_par": [], "self_mag": [],
                "c_mag": [], "fp_par": [], "fp_perp": [], "fp_mag": [],
                "nbr_upar": [], "min_d": [], "turn": [], "fok": []}
        for fid in flights:
            fd = load_flight(fid, cfg)
            ks = list(range(fd.n_frames))
            for i in range(0, len(ks), CHUNK):
                chunk = ks[i:i + CHUNK]
                b = frame_batch([(fd, k) for k in chunk])
                pos = torch.from_numpy(b["pos"])
                vel = torch.from_numpy(b["vel"])
                heading = torch.from_numpy(b["heading"])
                hok = torch.from_numpy(b["heading_ok"])
                vok = torch.from_numpy(b["vel_ok"])
                falcon = {k: torch.from_numpy(v) for k, v in b["falcon"].items()}
                with torch.no_grad():
                    d = model.decompose(pos, vel, heading, hok, pos, vel,
                                        vok, falcon=falcon)
                has_nbr = (vok.sum(1)[:, None] - vok.float()) >= 1.0
                mask = hok & vok & has_nbr
                e_h = torch.stack([torch.cos(heading), torch.sin(heading)],
                                  dim=-1)
                perp = torch.stack([-e_h[..., 1], e_h[..., 0]], dim=-1)
                delta = pos[:, None, :, :] - pos[:, :, None, :]
                dd = delta.norm(dim=-1)
                dds = dd.clamp_min(1e-8)
                e = delta / dds.unsqueeze(-1)
                u = vel[:, None, :, :] - vel[:, :, None, :]
                u_par = (u * e).sum(-1) / U
                sigma = model.sigma().detach()
                w = torch.exp(-(dd / sigma) ** 2)
                pair = hok[:, :, None] & vok[:, None, :] \
                    & ~torch.eye(vel.shape[1], dtype=torch.bool)[None]
                w = w * pair.float()
                wsum = w.sum(-1)
                nbr_upar = (w * u_par).sum(-1) / wsum.clamp_min(1e-8)
                nbr_upar = nbr_upar * (wsum > 0).float()
                mind = dd.masked_fill(~pair, 1e6).min(-1).values
                mind = torch.where(mind < 1e5, mind,
                                   torch.full_like(mind, float("nan")))
                m = mask.cpu().numpy().ravel()
                n = int(m.sum())
                if n == 0:
                    continue
                tc = np.stack([turns_by_fid[fid][k] for k in chunk])
                cols["c_par"].append(
                    (d["conspecific"] * e_h).sum(-1).numpy().ravel()[m])
                cols["c_perp"].append(
                    (d["conspecific"] * perp).sum(-1).abs().numpy().ravel()[m])
                cols["self_par"].append(
                    (d["self"] * e_h).sum(-1).numpy().ravel()[m])
                cols["self_mag"].append(
                    d["self"].norm(dim=-1).numpy().ravel()[m])
                cols["c_mag"].append(
                    d["conspecific"].norm(dim=-1).numpy().ravel()[m])
                fp = d["falcon"]
                if fp is not None:
                    cols["fp_par"].append(
                        (fp * e_h).sum(-1).numpy().ravel()[m])
                    cols["fp_perp"].append(
                        (fp * perp).sum(-1).abs().numpy().ravel()[m])
                    cols["fp_mag"].append(fp.norm(dim=-1).numpy().ravel()[m])
                else:
                    cols["fp_par"].append(np.zeros(n, dtype=np.float32))
                    cols["fp_perp"].append(np.zeros(n, dtype=np.float32))
                    cols["fp_mag"].append(np.zeros(n, dtype=np.float32))
                cols["nbr_upar"].append(nbr_upar.numpy().ravel()[m])
                cols["min_d"].append(mind.numpy().ravel()[m])
                cols["turn"].append(tc.ravel()[m])
                cols["fok"].append(
                    (falcon["ok"][:, None].expand_as(mask) & mask)
                    .numpy().ravel()[m])
        data[stage] = {k: np.concatenate(v) for k, v in cols.items()}
    return data


def layer_rows(data, stages, key, bins):
    header = ["stage", "bin_lo", "bin_hi", "n",
              "med_c_par", "med_c_perp", "med_self_par", "med_fp_par"]
    rows = []
    for st in stages:
        d = data[st]
        x = d[key]
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (x >= lo) & (x < hi)
            rows.append([st, lo, "inf" if np.isinf(hi) else hi, int(sel.sum()),
                         _med(d["c_par"][sel]), _med(d["c_perp"][sel]),
                         _med(d["self_par"][sel]), _med(d["fp_par"][sel])])
    return header, rows


def turn_attr_rows(data, stages):
    header = ["stage", "thresh", "n", "med_turn",
              "med_self_mag", "med_c_mag", "med_c_perp", "med_c_par",
              "med_fp_mag_fok", "med_fp_perp_fok", "med_fp_par_fok", "n_fok"]
    rows = []
    for st in stages:
        d = data[st]
        tr = d["turn"]
        for name, q in (("p90", 90), ("p99", 99)):
            thr = float(np.nanpercentile(tr, q))
            sel = tr >= thr
            fok_sel = sel & d["fok"]
            rows.append([st, name, int(sel.sum()),
                         _med(np.degrees(tr[sel])),
                         _med(d["self_mag"][sel]), _med(d["c_mag"][sel]),
                         _med(d["c_perp"][sel]), _med(d["c_par"][sel]),
                         _med(d["fp_mag"][fok_sel]),
                         _med(d["fp_perp"][fok_sel]),
                         _med(d["fp_par"][fok_sel]), int(fok_sel.sum())])
    return header, rows


def write_csv(path, header, rows):
    if rows and isinstance(rows[0], dict):
        rows = [[r[k] for k in header] for r in rows]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _heat(ax, x, y, z, title):
    im = ax.imshow(z, aspect="auto", origin="lower", cmap="RdBu_r",
                   extent=[x[0], x[-1], y[0], y[-1]],
                   vmin=-max(abs(z).max(), 1e-3), vmax=max(abs(z).max(), 1e-3))
    ax.set_title(title)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=SUB / "results" / "run_base")
    ap.add_argument("--flights", default=",".join(str(f) for f in FLIGHTS))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    flights = [int(x) for x in args.flights.split(",") if x.strip()]
    out = args.run / "probe"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.run / "config.json")
    print(f"probe run={args.run} flights={flights}", flush=True)

    # A. alpha
    rows, fig = alpha_stages(args.run, cfg, ["0a", "1", "2"])
    if rows:
        write_csv(out / "alpha_stages.csv", list(rows[0].keys()), rows)
        fig.savefig(out / "alpha_stages.png", dpi=150)
        plt.close(fig)
        for r in rows:
            print(f"alpha {r}", flush=True)

    # B. f 核
    ffig, faxes = plt.subplots(1, 3, figsize=(16, 4.2))
    frows = []
    for st, ax in zip(["0a", "1", "2"], faxes):
        model = load_model(args.run, cfg, st)
        along, perp = f_sweep(model, cfg)
        a1 = ax.imshow(along, aspect="auto", origin="lower", cmap="RdBu_r",
                       extent=[F_DS[0], F_DS[-1], F_UPS[0], F_UPS[-1]],
                       vmin=-max(abs(along).max(), 1e-3),
                       vmax=max(abs(along).max(), 1e-3))
        ax.set_title(f"stage {st}: f along (head-on, θ=0)")
        ax.set_xlabel("d (m)")
        ax.set_ylabel("u_par (×U)")
        plt.colorbar(a1, ax=ax, fraction=0.046)
        for i, up in enumerate(F_UPS):
            for j, d in enumerate(F_DS):
                frows.append([st, up, d, float(along[i, j]), float(perp[i, j])])
    ffig.suptitle("conspecific kernel f: along-heading output (m/s^2) "
                  "vs (d, u_par) for neighbor dead ahead")
    ffig.tight_layout()
    ffig.savefig(out / "f_heat_along.png", dpi=150)
    plt.close(ffig)

    ffig2, faxes2 = plt.subplots(1, 3, figsize=(16, 4.2))
    for st, ax in zip(["0a", "1", "2"], faxes2):
        model = load_model(args.run, cfg, st)
        along, perp = f_sweep(model, cfg)
        im = _heat(ax, F_DS, F_UPS, perp, f"stage {st}: f perp")
        ax.set_xlabel("d (m)")
        ax.set_ylabel("u_par (×U)")
        plt.colorbar(im, ax=ax, fraction=0.046)
    ffig2.suptitle("conspecific kernel f: perpendicular output (m/s^2)")
    ffig2.tight_layout()
    ffig2.savefig(out / "f_heat_perp.png", dpi=150)
    plt.close(ffig2)

    write_csv(out / "f_sweep.csv",
              ["stage", "u_par", "d", "f_along", "f_perp"], frows)

    ffig3, faxes3 = plt.subplots(1, 2, figsize=(12, 4.2))
    for st in ["0a", "1", "2"]:
        model = load_model(args.run, cfg, st)
        th, along, perp = f_bearing(model, cfg, d=1.0, up=-1.0)
        faxes3[0].plot(np.degrees(th), along, label=st)
        faxes3[1].plot(np.degrees(th), perp, label=st)
    for ax, yl in zip(faxes3, ["f along (m/s^2)", "f perp (m/s^2)"]):
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel("neighbor bearing θ (deg, 0=ahead)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        ax.legend()
    ffig3.suptitle("f kernel vs bearing (d=1 m, u_par=-1: head-on 1U)")
    ffig3.tight_layout()
    ffig3.savefig(out / "f_bearing.png", dpi=150)
    plt.close(ffig3)

    # C. fp 核
    fpfig, fpa = plt.subplots(1, 2, figsize=(12, 4.2))
    fprows = []
    for st in ["0b", "1", "2"]:
        model = load_model(args.run, cfg, st)
        ds, along, perp = fp_dist_sweep(model, cfg, pr=-U)
        fpa[0].plot(ds, along, "o-", label=st)
        fpa[1].plot(ds, perp, "s--", label=st)
        for j in range(len(ds)):
            fprows.append([st, "dist", ds[j], float(along[j]), float(perp[j])])
    fpa[0].axhline(0, color="0.6", lw=0.8)
    fpa[1].axhline(0, color="0.6", lw=0.8)
    for ax, yl in zip(fpa, ["fp along (m/s^2)", "fp perp (m/s^2)"]):
        ax.set_xlabel("falcon 3D distance (m)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        ax.legend()
    fpfig.suptitle("fp kernel vs falcon distance (ahead, closing at U)")
    fpfig.tight_layout()
    fpfig.savefig(out / "fp_dist.png", dpi=150)
    plt.close(fpfig)

    model2 = load_model(args.run, cfg, "2")
    prs, pds, pal, ppe = fp_pr_grid(model2, cfg)
    fpfig2, fpa2 = plt.subplots(1, 2, figsize=(12, 4.2))
    a1 = _heat(fpa2[0], pds, [p / U for p in prs], pal, "stage2 fp along")
    a2 = _heat(fpa2[1], pds, [p / U for p in prs], ppe, "stage2 fp perp")
    for ax, im in zip(fpa2, [a1, a2]):
        ax.set_xlabel("falcon distance (m)")
        ax.set_ylabel("pr (×U, <0 = approaching)")
        plt.colorbar(im, ax=ax, fraction=0.046)
    fpfig2.suptitle("fp kernel stage2 vs (distance, approach rate)")
    fpfig2.tight_layout()
    fpfig2.savefig(out / "fp_pr_heat.png", dpi=150)
    plt.close(fpfig2)
    for i, pr in enumerate(prs):
        for j, d_h in enumerate(pds):
            fprows.append(["2", "pr_grid", f"{pr:.1f}", float(pal[i, j]),
                           float(ppe[i, j])])

    fpfig3, fpa3 = plt.subplots(1, 2, figsize=(12, 4.2))
    for st in ["0b", "1", "2"]:
        model = load_model(args.run, cfg, st)
        th, along, perp = fp_bearing_sweep(model, cfg, pr=-U)
        fpa3[0].plot(np.degrees(th), along, label=st)
        fpa3[1].plot(np.degrees(th), perp, label=st)
    for ax, yl in zip(fpa3, ["fp along (m/s^2)", "fp perp (m/s^2)"]):
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel("falcon bearing θ (deg, 0=ahead)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        ax.legend()
    fpfig3.suptitle("fp kernel vs bearing (d3=25 m, closing at U)")
    fpfig3.tight_layout()
    fpfig3.savefig(out / "fp_bearing.png", dpi=150)
    plt.close(fpfig3)

    write_csv(out / "fp_sweep.csv",
              ["stage", "kind", "x", "fp_along", "fp_perp"], fprows)

    # D. 数据分布
    speeds, upars, minds, turns = data_dist(cfg, flights)
    dfig, dax = plt.subplots(2, 2, figsize=(11, 7))
    dax[0, 0].hist(speeds, bins=40)
    dax[0, 0].axvline(U, color="r", ls="--", lw=1)
    dax[0, 0].set_title("focal speed (m/s); dashed U")
    dax[0, 1].hist(upars, bins=60)
    dax[0, 1].set_title("pair u_par (×U) all valid pairs")
    dax[1, 0].hist(minds, bins=50)
    dax[1, 0].set_title("min neighbor distance (m)")
    dax[1, 1].hist(np.degrees(turns), bins=50)
    dax[1, 1].set_title("|turn rate| (deg/s)")
    dfig.suptitle("data distributions (8 flights, all stages shared)")
    dfig.tight_layout()
    dfig.savefig(out / "data_hist.png", dpi=150)
    plt.close(dfig)
    drows = [
        {"metric": "speed", "n": len(speeds), "med": _med(speeds),
         "p10": float(np.percentile(speeds, 10)),
         "p90": float(np.percentile(speeds, 90)),
         "frac_in_15_25": float(((speeds >= 15) & (speeds < 25)).mean()),
         "frac_lt_10": float((speeds < 10).mean()),
         "frac_gt_30": float((speeds >= 30).mean())},
        {"metric": "pair_u_par", "n": len(upars), "med": _med(upars),
         "p10": float(np.percentile(upars, 10)),
         "p90": float(np.percentile(upars, 90)),
         "frac_abs_gt_0.5": float((np.abs(upars) > 0.5).mean()),
         "frac_lt_-0.5": float((upars < -0.5).mean())},
        {"metric": "min_d", "n": len(minds), "med": _med(minds),
         "p10": float(np.percentile(minds, 10)),
         "p90": float(np.percentile(minds, 90)),
         "frac_lt_2": float((minds < 2).mean()),
         "frac_lt_1": float((minds < 1).mean())},
        {"metric": "turn_deg_s", "n": len(turns),
         "med": _med(np.degrees(turns)),
         "p10": float(np.percentile(np.degrees(turns), 10)),
         "p90": float(np.percentile(np.degrees(turns), 90)),
         "frac_gt_30": float((np.degrees(turns) > 30).mean()),
         "frac_gt_60": float((np.degrees(turns) > 60).mean())}]
    dkeys = []
    for r in drows:
        for k in r:
            if k not in dkeys:
                dkeys.append(k)
    drows = [{k: r.get(k, "") for k in dkeys} for r in drows]
    write_csv(out / "data_dist.csv", dkeys, drows)
    for r in drows:
        print(f"dist {r}", flush=True)

    erows = falcon_events(cfg, flights)
    write_csv(out / "falcon_events.csv", list(erows[0].keys()), erows)
    for r in erows:
        print(f"event {r}", flush=True)

    # E. 分层统计
    data = collect(args.run, cfg, flights, ["0a", "1", "2"])
    h1, r1 = layer_rows(data, ["0a", "1", "2"], "nbr_upar", UPAR_BINS)
    write_csv(out / "c_vs_upar.csv", h1, r1)
    h2, r2 = layer_rows(data, ["0a", "1", "2"], "min_d", MIND_BINS)
    write_csv(out / "c_vs_mind.csv", h2, r2)
    h3, r3 = turn_attr_rows(data, ["0a", "1", "2"])
    write_csv(out / "turn_attr.csv", h3, r3)
    for st in ["0a", "1", "2"]:
        d = data[st]
        print(f"stage {st}: n={len(d['c_par'])} "
              f"corr(c_par,nbr_upar)={_corr(d['c_par'], d['nbr_upar']):.3f} "
              f"corr(c_perp,nbr_upar)={_corr(d['c_perp'], d['nbr_upar']):.3f} "
              f"corr(c_par,min_d)={_corr(d['c_par'], d['min_d']):.3f} "
              f"corr(c_perp,min_d)={_corr(d['c_perp'], d['min_d']):.3f}",
              flush=True)
    for row in r1 + r2 + r3:
        print(row, flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
