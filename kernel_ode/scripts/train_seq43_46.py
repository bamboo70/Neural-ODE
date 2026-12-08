"""flight 43/46 逐鸽轨迹预训练 + 0a/0b/1/2 四阶段（仅 f）。

逐鸽阶段：非焦点鸽逐帧注入真实观测，焦点鸽从 anchor 后自由积分；
loss 只算焦点鸽位置；累计已训鸽，每只存 checkpoint。
阶段阶段：从最后一只的模型继续，43/46 上只训 f；gain 关闭，log_p/fp 冻结。
"""
import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUB / "src"))

from config import KernelConfig, save_config, split_hash
from data import load_flight_data, velocity_at, window_batch
from engine import fit_stage0a, fit_stage0b, fit_stage1, fit_stage2
from kernels import KernelModel, freeze_non_f
from objectives import WINDOW_KEYS, to_tensors
from rollout import rollout_window

FLIGHTS = (43, 46)
SEQUENCE = ((43, 24), (46, 24), (43, 28), (46, 43), (43, 48), (46, 53))


def _write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _save_ckpt(path, model, cfg, split, stage, steps, best_val, done, seen):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "state_dict": model.state_dict(),
        "model_cfg": asdict(cfg.model),
        "data_cfg": asdict(cfg.data),
        "train_cfg": asdict(cfg.train),
        "tag": cfg.tag,
        "split": split,
        "split_hash": split_hash(split),
        "stage": stage,
        "steps": int(steps),
        "best_val": None if best_val is None else float(best_val),
        "done": bool(done),
        "sequence": [{"flight": int(f), "pigeon": int(p)} for f, p in seen],
        "torch_version": torch.__version__,
    }, tmp)
    tmp.replace(path)


def _pidx(fd, pid):
    hits = np.flatnonzero(fd.view.pigeon_ids == int(pid))
    if hits.size != 1:
        raise ValueError(f"flight {fd.flight}: pigeon {pid} found {hits.size} times")
    return int(hits[0])


def _focal_starts(fd, j, length, loss_key, min_obs):
    obs = np.isfinite(fd.pos).all(-1)
    target_mask = getattr(fd, loss_key)
    starts = []
    for s in range(fd.n_frames - length + 1):
        if not (fd.train_mask[s, j] and obs[s, j]):
            continue
        target = target_mask[s + 1:s + length, j] & obs[s + 1:s + length, j]
        if int(target.sum()) >= min_obs:
            starts.append(s)
    return np.asarray(starts, dtype=np.int64)


def _even_subset(starts, k):
    if k <= 0 or len(starts) <= k:
        return starts
    idx = np.linspace(0, len(starts) - 1, num=k).round().astype(int)
    return starts[np.asarray(sorted(set(idx.tolist())), dtype=np.int64)]


def _seq_batch(samples, length, cfg, loss_key):
    """焦点鸽自由积分；其余个体在每帧注入 train_mask 下的真实观测。"""
    batch = window_batch([(fd, s) for fd, s, _ in samples], length, cfg,
                         init_key="train_mask", loss_key=loss_key)
    for b, (fd, s, focal) in enumerate(samples):
        n = fd.n_birds
        batch["inj_mask"][b, 1:, :] = False
        batch["inj_pos"][b, 1:, :] = 0.0
        batch["inj_vel"][b, 1:, :] = 0.0
        for k in range(1, length):
            frame = s + k
            obs = (fd.train_mask[frame, :n] & fd.observed[frame, :n]
                   & np.isfinite(fd.pos[frame, :n]).all(-1))
            obs[focal] = False
            js = np.flatnonzero(obs)
            if js.size:
                batch["inj_mask"][b, k, js] = True
                batch["inj_pos"][b, k, js] = fd.pos[frame, js]
                for j in js:
                    batch["inj_vel"][b, k, int(j)] = velocity_at(fd, frame, int(j))

        target = (getattr(fd, loss_key)[s:s + length, :n]
                  & np.isfinite(fd.pos[s:s + length, :n]).all(-1))
        batch["mask"][b, :, :] = False
        batch["mask"][b, :, focal] = target[:, focal]
        batch["vel_mask"][b, :, :] = False
        batch["vel_mask"][b, :, focal] = (
            target[:, focal]
            & np.isfinite(fd.vel[s:s + length, focal]).all(-1))
    return batch


def _focal_loss(model, batch, cfg):
    pred, _, active, _ = rollout_window(model, batch,
                                        use_falcon=cfg.model.use_falcon)
    valid = batch["mask"] & active & ~batch["inj_mask"]
    err = (pred - batch["pos"]).abs().mean(-1)
    denom = valid.sum(dim=(1, 2)).clamp_min(1)
    per = (err * valid).sum(dim=(1, 2)) / denom
    return per.mean() / cfg.model.R


@torch.no_grad()
def _eval_focal(model, batch, cfg):
    if batch is None:
        return None
    model.eval()
    val = float(_focal_loss(model, batch, cfg).item()) * cfg.model.R
    model.train()
    return val


def _sample(samples, n, rng):
    if len(samples) >= n:
        idx = rng.choice(len(samples), size=n, replace=False)
    else:
        idx = rng.integers(0, len(samples), size=n)
    return [samples[int(i)] for i in idx]


def _train_sequence(cfg, out, device, args):
    cache = {fid: load_flight_data(fid, cfg) for fid in FLIGHTS}
    seq = list(SEQUENCE)
    if args.max_pigeons > 0:
        seq = seq[:args.max_pigeons]
    if not seq:
        raise SystemExit("empty sequence")

    info = []
    for fid, pid in seq:
        fd = cache[fid]
        j = _pidx(fd, pid)
        core = _focal_starts(fd, j, cfg.train.window, "train_mask",
                             args.seq_min_obs)
        if core.size == 0:
            core = _focal_starts(fd, j, cfg.train.window, "train_mask", 1)
        val = _focal_starts(fd, j, cfg.train.window, "holdout", 1)
        val = _even_subset(val, args.val_per_focal)
        if core.size == 0:
            raise RuntimeError(f"flight {fid} pigeon {pid}: no training windows")
        info.append({"fd": fd, "j": j, "pid": pid, "train": core, "val": val})
        print(f"seq setup flight={fid} pigeon={pid} index={j} "
              f"train_windows={core.size} val_windows={val.size}", flush=True)

    model = KernelModel(cfg.model).to(device)
    freeze_non_f(model)
    seen = []
    rows = []
    total_t0 = time.time()

    for order, rec in enumerate(info, 1):
        seen.append((rec["fd"].flight, rec["pid"]))
        train_samples = [(r["fd"], int(s), r["j"])
                         for r in info[:order] for s in r["train"]]
        val_samples = [(r["fd"], int(s), r["j"])
                       for r in info[:order] for s in r["val"]]
        val_batch = None if not val_samples else to_tensors(
            _seq_batch(val_samples, cfg.train.window, cfg, "holdout"),
            device, WINDOW_KEYS)
        val0 = _eval_focal(model, val_batch, cfg)
        best = float("inf") if val0 is None else val0
        best_state = (None if val0 is None else
                      {k: t.detach().clone() for k, t in model.state_dict().items()})
        bad = 0
        early_stop = False
        t0 = time.time()

        seed = cfg.train.seed + 1000 * order
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng([cfg.train.seed, order, rec["fd"].flight,
                                     rec["pid"]])
        opt = torch.optim.Adam(model.f.parameters(), lr=args.seq_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.seq_steps), eta_min=args.seq_lr * 0.01)
        pat_evals = max(1, args.seq_patience // args.eval_every)
        local_rows = []
        step = 0

        for step in range(1, args.seq_steps + 1):
            batch = to_tensors(
                _seq_batch(_sample(train_samples, args.seq_batch, rng),
                           cfg.train.window, cfg, "train_mask"),
                device, WINDOW_KEYS)
            loss = _focal_loss(model, batch, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.f.parameters(), cfg.train.grad_clip)
            opt.step()
            sched.step()

            if step % args.eval_every == 0 or step == args.seq_steps:
                val = _eval_focal(model, val_batch, cfg)
                if val is not None:
                    if val < best - 1e-6:
                        best, bad = val, 0
                        best_state = {k: t.detach().clone()
                                      for k, t in model.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= pat_evals:
                            early_stop = True
                local_rows.append([
                    step, f"{loss.item():.6f}", f"{loss.item() * cfg.model.R:.6f}",
                    "" if val is None else f"{val:.6f}",
                    f"{best if np.isfinite(best) else float('nan'):.6f}",
                    f"{time.time() - t0:.1f}"])
                print(f"seq {order}/{len(info)} step {step:4d} "
                      f"loss={loss.item() * cfg.model.R:.3f}m "
                      f"val={'-' if val is None else f'{val:.3f}'}m "
                      f"best={best if np.isfinite(best) else float('nan'):.3f}m "
                      f"bad={bad}", flush=True)
                if early_stop:
                    break
            if step % args.save_every == 0:
                _save_ckpt(out / "ckpt_seq_latest.pt", model, cfg,
                           {"train": list(FLIGHTS), "val": list(FLIGHTS),
                            "test": list(FLIGHTS)},
                           f"seq_{order:02d}", step,
                           best if np.isfinite(best) else None, False, seen)

        if best_state is not None:
            model.load_state_dict(best_state)
        name = f"ckpt_seq_{order:02d}_{rec['fd'].flight:03d}_{rec['pid']:03d}.pt"
        _save_ckpt(out / name, model, cfg,
                   {"train": list(FLIGHTS), "val": list(FLIGHTS),
                    "test": list(FLIGHTS)},
                   f"seq_{order:02d}", step,
                   best if np.isfinite(best) else None, True, seen)
        _save_ckpt(out / "ckpt_seq_latest.pt", model, cfg,
                   {"train": list(FLIGHTS), "val": list(FLIGHTS),
                    "test": list(FLIGHTS)},
                   f"seq_{order:02d}", step,
                   best if np.isfinite(best) else None, True, seen)
        _write_csv(out / f"train_seq_{order:02d}_{rec['fd'].flight:03d}_"
                         f"{rec['pid']:03d}.csv",
                   ["step", "loss_norm", "loss_m", "val_m", "best_m", "time"],
                   local_rows)
        rows.append([order, rec["fd"].flight, rec["pid"], len(seen),
                     len(train_samples), len(val_samples),
                     "" if val0 is None else f"{val0:.6f}",
                     "" if not np.isfinite(best) else f"{best:.6f}",
                     step, int(early_stop), f"{time.time() - t0:.1f}"])
        print(f"seq {order}/{len(info)} saved {name} train_windows={len(train_samples)} "
              f"val_windows={len(val_samples)} best={best if np.isfinite(best) else '-'}m "
              f"steps={step} early={int(early_stop)}", flush=True)

    _write_csv(out / "seq_summary.csv",
               ["order", "flight", "pigeon", "n_seen", "train_windows",
                "val_windows", "val_start_m", "best_m", "steps", "early_stop",
                "time_s"], rows)
    final_steps = int(rows[-1][8]) if rows else 0
    final_best = None
    if rows and rows[-1][7]:
        final_best = float(rows[-1][7])
    _save_ckpt(out / "ckpt_seq_final.pt", model, cfg,
               {"train": list(FLIGHTS), "val": list(FLIGHTS),
                "test": list(FLIGHTS)},
               "seq_final", final_steps, final_best, True, seen)
    print(f"seq done total_t={time.time() - total_t0:.1f}s "
          f"final={out / 'ckpt_seq_final.pt'}", flush=True)
    return model, cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="seq_f3_43_46")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--seq-steps", type=int, default=1000)
    ap.add_argument("--seq-batch", type=int, default=16)
    ap.add_argument("--seq-lr", type=float, default=1e-3)
    ap.add_argument("--seq-patience", type=int, default=200)
    ap.add_argument("--seq-min-obs", type=int, default=3)
    ap.add_argument("--val-per-focal", type=int, default=16)
    ap.add_argument("--max-pigeons", type=int, default=0)
    ap.add_argument("--stages", default="0a,0b,1,2")
    ap.add_argument("--seq-only", action="store_true")
    ap.add_argument("--stage0a-steps", type=int, default=None)
    ap.add_argument("--stage1-steps", type=int, default=None)
    ap.add_argument("--stage2-steps", type=int, default=None)
    ap.add_argument("--stage2-window", type=int, default=None)
    ap.add_argument("--stage2-batch", type=int, default=None)
    ap.add_argument("--stage2-chunk", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=200)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    cfg = KernelConfig(tag=args.tag)
    cfg.model.use_gain = False
    cfg.model.use_falcon = True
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
    if args.eval_every:
        cfg.train.eval_every = args.eval_every
    if args.patience:
        cfg.train.patience = args.patience
    if args.save_every:
        cfg.train.save_every = args.save_every
    if args.eval_every is None:
        args.eval_every = cfg.train.eval_every

    stages = [] if args.seq_only else [
        s.strip() for s in args.stages.split(",") if s.strip()]
    valid = {"0a", "0b", "1", "2"}
    bad = set(stages) - valid
    if bad:
        raise SystemExit(f"bad stages: {sorted(bad)}")
    if "1" in stages and "0a" not in stages:
        raise SystemExit("stage 1 needs stage 0a as init")
    if "2" in stages and "1" not in stages:
        raise SystemExit("stage 2 needs stage 1 as init")

    out = args.out or (SUB / "results" / f"run_{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    split = {"train": list(FLIGHTS), "val": list(FLIGHTS), "test": list(FLIGHTS)}
    save_config(cfg, out / "config.json")
    (out / "split.json").write_text(json.dumps(split, indent=2))
    (out / "sequence.json").write_text(json.dumps(
        [{"flight": f, "pigeon": p} for f, p in SEQUENCE], indent=2))
    print(f"SEQ43_46 device={device} torch={torch.__version__} "
          f"cuda={torch.cuda.is_available()} out={out}", flush=True)
    print(f"use_gain={cfg.model.use_gain} stages={stages} "
          f"seq_steps={args.seq_steps} max_pigeons={args.max_pigeons}", flush=True)

    _, cache = _train_sequence(cfg, out, device, args)
    if not stages:
        print("SEQ43_46_DONE (sequence only)", flush=True)
        return

    if "0a" in stages:
        fit_stage0a(cfg, split, out, device, cache,
                    init_ckpt=out / "ckpt_seq_final.pt", only_f=True)
    if "0b" in stages:
        fit_stage0b(cfg, split, out, device, cache)
    if "1" in stages:
        init = out / "ckpt_stage0b.pt"
        if not init.exists():
            init = out / "ckpt_stage0a.pt"
        fit_stage1(cfg, split, out, device, cache,
                   init_ckpt=init, only_f=True)
    if "2" in stages:
        fit_stage2(cfg, split, out, device, cache,
                   init_ckpt=out / "ckpt_stage1.pt", only_f=True)
    print("SEQ43_46_DONE", flush=True)


if __name__ == "__main__":
    main()
