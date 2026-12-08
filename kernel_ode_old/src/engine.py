"""三阶段训练驱动与 checkpoint。"""
import csv
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from config import split_hash
from common.metrics import rmse
from data import (candidate_starts, frame_batch, full_batch, load_flight_data,
                  window_batch)
from kernels import KernelModel, freeze_f, freeze_non_f, unfreeze_all
from objectives import (FRAME_KEYS, WINDOW_KEYS, frame_samples, near_falcon_samples,
                        stage0a_loss, stage0b_loss, to_tensors, window_loss,
                        window_loss_truncated, window_terms)
from rollout import rollout_window


def _save_ckpt(path, model, cfg, split, stage, steps, best_val, done):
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
        "torch_version": torch.__version__,
    }, tmp)
    tmp.replace(path)


def load_ckpt(path, cfg, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = KernelModel(cfg.model).to(device)
    model.load_state_dict(ck["state_dict"])
    return model, ck


def _write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _fd_cache(fids, cfg, cache=None):
    cache = {} if cache is None else cache
    for fid in fids:
        if fid not in cache:
            cache[fid] = load_flight_data(fid, cfg)
    return cache


def _trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def _init_or_new_model(cfg, device, init_ckpt=None):
    if init_ckpt is not None and Path(init_ckpt).exists():
        return load_ckpt(init_ckpt, cfg, device)[0]
    return KernelModel(cfg.model).to(device)


def _sample_pairs(samples, n, rng):
    if not samples:
        return []
    if len(samples) >= n:
        idx = rng.choice(len(samples), size=n, replace=False)
    else:
        idx = rng.integers(0, len(samples), size=n)
    return [samples[int(i)] for i in idx]


def _stage0_batches(samples, cfg, rng, device, batch_size):
    pairs = _sample_pairs(samples, batch_size, rng)
    return to_tensors(frame_batch(pairs, cfg), device, FRAME_KEYS)


def fit_stage0a(cfg, split, out, device, cache=None, init_ckpt=None, only_f=False):
    cache = _fd_cache(split["train"], cfg, cache)
    fids = [f for f in split["train"] if cache[f].condition == "c"]
    samples = []
    for fid in fids:
        samples += frame_samples(cache[fid], "train_mask", require_accel=True)
    if not samples:
        raise RuntimeError("stage0a: no control frames")
    print(f"stage0a: control_flights={len(fids)} frames={len(samples)}", flush=True)

    torch.manual_seed(cfg.train.seed)
    rng = np.random.default_rng([cfg.train.seed, 11])
    model = _init_or_new_model(cfg, device, init_ckpt)
    if only_f:
        freeze_non_f(model)
    params = _trainable_params(model)
    opt = torch.optim.Adam(params, lr=cfg.train.stage0a_lr)
    t0 = time.time()
    rows = []
    for step in range(1, cfg.train.stage0a_steps + 1):
        batch = _stage0_batches(samples, cfg, rng, device, cfg.train.stage0a_batch)
        loss = stage0a_loss(model, batch, cfg.model)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        opt.step()
        if step % 50 == 0 or step == cfg.train.stage0a_steps:
            rows.append([step, f"{loss.item():.6f}", f"{time.time() - t0:.1f}"])
            print(f"stage0a step {step:4d} loss={loss.item():.4f}", flush=True)
    _write_csv(out / "train_stage0a.csv", ["step", "loss", "time"], rows)
    _save_ckpt(out / "ckpt_stage0a.pt", model, cfg, split, "0a",
               cfg.train.stage0a_steps, float(loss.item()), True)
    return model


def fit_stage0b(cfg, split, out, device, cache=None, init_ckpt=None):
    if not cfg.model.use_falcon:
        print("stage0b: skipped (use_falcon=False)", flush=True)
        return None
    model = _init_or_new_model(cfg, device, init_ckpt or out / "ckpt_stage0a.pt")
    freeze_f(model)
    for p in model.fp.parameters():
        p.requires_grad_(True)

    cache = _fd_cache(split["train"], cfg, cache)
    fids = [f for f in split["train"] if cache[f].condition == "p"]
    samples = []
    for fid in fids:
        samples += near_falcon_samples(cache[fid], cfg, "train_mask")
    print(f"stage0b: predator_flights={len(fids)} near_falcon_frames={len(samples)}",
          flush=True)
    if not samples:
        _save_ckpt(out / "ckpt_stage0b.pt", model, cfg, split, "0b", 0, None, True)
        return model

    torch.manual_seed(cfg.train.seed + 1)
    rng = np.random.default_rng([cfg.train.seed, 12])
    opt = torch.optim.Adam(model.fp.parameters(), lr=cfg.train.stage0b_lr)
    t0 = time.time()
    rows = []
    for step in range(1, cfg.train.stage0b_steps + 1):
        batch = _stage0_batches(samples, cfg, rng, device, cfg.train.stage0b_batch)
        loss = stage0b_loss(model, batch, cfg.model)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.fp.parameters(), cfg.train.grad_clip)
        opt.step()
        if step % 50 == 0 or step == cfg.train.stage0b_steps:
            rows.append([step, f"{loss.item():.6f}", f"{time.time() - t0:.1f}"])
            print(f"stage0b step {step:4d} loss={loss.item():.4f}", flush=True)
    _write_csv(out / "train_stage0b.csv", ["step", "loss", "time"], rows)
    _save_ckpt(out / "ckpt_stage0b.pt", model, cfg, split, "0b",
               cfg.train.stage0b_steps, float(loss.item()), True)
    return model


def _flight_windows(cfg, split, cache, length):
    windows = {}
    for fid in split["train"]:
        fd = cache[fid]
        starts = candidate_starts(fd, length, "train_mask", "train_mask", cfg,
                                  min_active=cfg.train.min_start_active,
                                  min_obs=cfg.train.min_window_obs)
        if len(starts):
            windows[fid] = (fd, starts)
    return windows


def _sample_per_flight(windows, fids, rng):
    pairs = []
    for fid in fids:
        fd, starts = windows[fid]
        s = int(starts[int(rng.integers(0, len(starts)))])
        pairs.append((fd, s))
    return pairs


def _calib_pairs(windows, fids):
    pairs = []
    for fid in fids:
        fd, starts = windows[fid]
        pairs.append((fd, int(starts[len(starts) // 2])))
    return pairs


def _calibrate_lambda(model, pairs, length, cfg, device, use_falcon):
    if not pairs:
        return 1.0
    batch = to_tensors(window_batch(pairs, length, cfg), device, WINDOW_KEYS)
    model.eval()
    with torch.no_grad():
        pos, vel = window_terms(model, batch, use_falcon=use_falcon)
    model.train()
    lam = float(pos / vel.clamp_min(1e-6))
    lam = float(min(max(lam, 0.0), 10.0))
    print(f"lambda_v={lam:.4f} (pos={float(pos):.5f} vel={float(vel):.5f})",
          flush=True)
    return lam


def _val_windows(cfg, split, cache, length):
    samples = []
    for fid in split["val"]:
        fd = cache[fid]
        starts = candidate_starts(fd, length, "init_mask", "eval_mask", cfg,
                                  min_active=1, min_obs=1)
        if not len(starts):
            continue
        k = min(cfg.train.val_per_flight, len(starts))
        idx = np.linspace(0, len(starts) - 1, num=k).round().astype(int)
        for i in sorted(set(idx.tolist())):
            samples.append((fd, int(starts[int(i)])))
    return samples


def _val_tensors(cfg, val_samples, length, device):
    if not val_samples:
        return None
    batch = to_tensors(window_batch(val_samples, length, cfg), device, WINDOW_KEYS)
    return batch


@torch.no_grad()
def _eval_val(model, batch, cfg, lam, use_falcon):
    if batch is None:
        return None
    model.eval()
    val = float(window_loss(model, batch, lam, use_falcon=use_falcon).item())
    model.train()
    return val


@torch.no_grad()
def _eval_val_flights(model, fds, cfg, device, use_falcon):
    """阶段 2 早停：val 飞行严格整段 rollout，holdout 逐鸟 RMSE，p/c 中位再平均。"""
    if not fds:
        return None, {}
    model.eval()
    scores = {"p": [], "c": []}
    for fd in fds:
        b = full_batch(fd, cfg)
        t = to_tensors(b, device, WINDOW_KEYS)
        pred, _, active, _ = rollout_window(model, t, use_falcon=use_falcon)
        pred = pred[0].cpu().numpy()
        active = active[0].cpu().numpy()
        start = int(b["start"])
        true = np.stack([fd.view.x[start:], fd.view.y[start:]], axis=-1)
        mask = fd.eval_mask[start:] & active & np.isfinite(pred).all(-1)
        for j in range(fd.n_birds):
            m = mask[:, j]
            if m.any():
                scores[fd.condition].append(rmse(pred[:, j], true[:, j], m))
    model.train()
    med = {c: (float(np.median(v)) if v else float("nan"))
           for c, v in scores.items()}
    vals = [x for x in med.values() if np.isfinite(x)]
    return (float(np.mean(vals)) if vals else None), med


def _load_init_model(cfg, out, device, prefer):
    for name in prefer:
        p = out / f"ckpt_{name}.pt"
        if p.exists():
            return load_ckpt(p, cfg, device)[0]
    raise FileNotFoundError(
        f"missing prerequisite checkpoint under {out}: "
        + ", ".join(f"ckpt_{n}.pt" for n in prefer))


def fit_stage1(cfg, split, out, device, cache=None, init_ckpt=None, only_f=False):
    cache = _fd_cache(split["train"] + split["val"], cfg, cache)
    windows = _flight_windows(cfg, split, cache, cfg.train.window)
    fids = list(windows.keys())
    val_samples = _val_windows(cfg, split, cache, cfg.train.window)
    val_batch = _val_tensors(cfg, val_samples, cfg.train.window, device)
    print(f"stage1: flights={len(fids)} windows={sum(len(v[1]) for v in windows.values())} "
          f"val_windows={len(val_samples)}", flush=True)

    if init_ckpt is not None:
        model = _init_or_new_model(cfg, device, init_ckpt)
    else:
        model = _load_init_model(cfg, out, device, ("stage0b", "stage0a"))
    if only_f:
        freeze_non_f(model)
    else:
        unfreeze_all(model)
    model.train()
    params = _trainable_params(model)
    lam = _calibrate_lambda(model, _calib_pairs(windows, fids), cfg.train.window,
                            cfg, device, cfg.model.use_falcon)

    torch.manual_seed(cfg.train.seed + 2)
    rng = np.random.default_rng([cfg.train.seed, 21])
    opt = torch.optim.Adam(params, lr=cfg.train.stage1_lr,
                           weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.train.stage1_steps, eta_min=cfg.train.stage1_lr * 0.01)

    t0 = time.time()
    best, best_state, bad, early_stop, steps = float("inf"), None, 0, False, 0
    pat_evals = max(1, cfg.train.patience // cfg.train.eval_every)
    rows = []
    for step in range(1, cfg.train.stage1_steps + 1):
        pairs = _sample_per_flight(windows, fids, rng)
        batch = to_tensors(window_batch(pairs, cfg.train.window, cfg),
                           device, WINDOW_KEYS)
        pos, vel = window_terms(model, batch, use_falcon=cfg.model.use_falcon)
        loss = pos + lam * vel
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        opt.step()
        sched.step()
        steps = step

        val = None
        if step % cfg.train.eval_every == 0:
            val = _eval_val(model, val_batch, cfg, lam, cfg.model.use_falcon)
            if val is not None:
                if val < best - 1e-6:
                    best, bad = val, 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= pat_evals:
                        early_stop = True
        if step % 50 == 0 or step == cfg.train.stage1_steps or early_stop:
            rows.append([step, f"{loss.item():.6f}",
                         "" if val is None else f"{val:.6f}",
                         f"{lam:.4f}", f"{time.time() - t0:.1f}"])
            print(f"stage1 step {step:4d} loss={loss.item():.4f} "
                  f"pos={float(pos.detach()):.4f} vel={float(vel.detach()):.4f} "
                  f"val={'-' if val is None else f'{val:.4f}'} bad={bad}", flush=True)
        if step % cfg.train.save_every == 0:
            _save_ckpt(out / "ckpt_stage1.pt", model, cfg, split, "1", step,
                       best if np.isfinite(best) else None, False)
        if early_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _write_csv(out / "train_stage1.csv",
               ["step", "loss", "val", "lam", "time"], rows)
    _save_ckpt(out / "ckpt_stage1.pt", model, cfg, split, "1", steps,
               best if np.isfinite(best) else None, True)
    print(f"stage1 done steps={steps} early_stop={early_stop} "
          f"best_val={best if np.isfinite(best) else '-'}", flush=True)
    return model


def fit_stage2(cfg, split, out, device, cache=None, init_ckpt=None, only_f=False):
    cache = _fd_cache(split["train"] + split["val"], cfg, cache)
    length = cfg.train.stage2_window
    windows = _flight_windows(cfg, split, cache, length)
    fids = list(windows.keys())
    val_fds = [cache[f] for f in split["val"]]
    print(f"stage2: flights={len(fids)} val_flights={len(val_fds)} "
          f"long_frac={cfg.train.stage2_long_frac}", flush=True)

    if init_ckpt is not None:
        model = _init_or_new_model(cfg, device, init_ckpt)
    else:
        model = _load_init_model(cfg, out, device, ("stage1",))
    if only_f:
        freeze_non_f(model)
    else:
        unfreeze_all(model)
    model.train()
    params = _trainable_params(model)
    calib = fids[::max(1, len(fids) // 8)][:8]
    lam = _calibrate_lambda(model, _calib_pairs(windows, calib), length,
                            cfg, device, cfg.model.use_falcon)

    torch.manual_seed(cfg.train.seed + 3)
    rng = np.random.default_rng([cfg.train.seed, 31])
    opt = torch.optim.Adam(params, lr=cfg.train.stage2_lr,
                           weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.train.stage2_steps, eta_min=cfg.train.stage2_lr * 0.01)
    anchor_offsets = list(range(cfg.train.stage2_chunk, length,
                                cfg.train.stage2_chunk))

    t0 = time.time()
    best, best_state, bad, early_stop, steps = float("inf"), None, 0, False, 0
    pat_evals = max(1, cfg.train.patience // cfg.train.eval_every)
    rows = []
    for step in range(1, cfg.train.stage2_steps + 1):
        n = min(cfg.train.stage2_batch, len(fids))
        pick = rng.choice(len(fids), size=n, replace=False)
        chosen = [fids[int(i)] for i in pick]
        pairs = _sample_per_flight(windows, chosen, rng)
        n_long = min(n, max(1, int(round(n * cfg.train.stage2_long_frac))))
        long_idx = set(rng.choice(n, size=n_long, replace=False).tolist()) \
            if n_long < n else set(range(n))
        inject_starts = [None if i in long_idx else anchor_offsets for i in range(n)]
        batch = to_tensors(window_batch(pairs, length, cfg,
                                        inject_starts=inject_starts),
                           device, WINDOW_KEYS)
        opt.zero_grad()
        loss = window_loss_truncated(model, batch, cfg.train.stage2_chunk, lam,
                                     use_falcon=cfg.model.use_falcon)
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        opt.step()
        sched.step()
        steps = step

        val, val_p, val_c = None, None, None
        if step % cfg.train.eval_every == 0:
            val, med = _eval_val_flights(model, val_fds, cfg, device,
                                         cfg.model.use_falcon)
            val_p, val_c = med.get("p"), med.get("c")
            if val is not None:
                if val < best - 1e-6:
                    best, bad = val, 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= pat_evals:
                        early_stop = True
        if step % 50 == 0 or step == cfg.train.stage2_steps or early_stop:
            rows.append([step, f"{loss:.6f}",
                         "" if val is None else f"{val:.6f}",
                         "" if val_p is None or not np.isfinite(val_p) else f"{val_p:.6f}",
                         "" if val_c is None or not np.isfinite(val_c) else f"{val_c:.6f}",
                         f"{lam:.4f}", f"{time.time() - t0:.1f}"])
            print(f"stage2 step {step:4d} loss={loss:.4f} "
                  f"val_rmse={'-' if val is None else f'{val:.4f}'} "
                  f"p={'-' if val_p is None else f'{val_p:.4f}'} "
                  f"c={'-' if val_c is None else f'{val_c:.4f}'} bad={bad}", flush=True)
        if step % cfg.train.save_every == 0:
            _save_ckpt(out / "ckpt_stage2.pt", model, cfg, split, "2", step,
                       best if np.isfinite(best) else None, False)
        if early_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _write_csv(out / "train_stage2.csv",
               ["step", "loss", "val", "val_p", "val_c", "lam", "time"], rows)
    _save_ckpt(out / "ckpt_stage2.pt", model, cfg, split, "2", steps,
               best if np.isfinite(best) else None, True)
    print(f"stage2 done steps={steps} early_stop={early_stop} "
          f"best_val_rmse={best if np.isfinite(best) else '-'}", flush=True)
    return model
