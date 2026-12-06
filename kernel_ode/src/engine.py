"""三阶段训练驱动与 checkpoint。"""
import csv
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from config import split_hash
from data import (candidate_starts, frame_batch, load_flight_data, window_batch)
from kernels import KernelModel, freeze_f, unfreeze_all
from objectives import (FRAME_KEYS, WINDOW_KEYS, frame_samples, near_falcon_samples,
                        stage0a_loss, stage0b_loss, to_tensors, window_loss,
                        window_loss_truncated)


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
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


def _fd_cache(fids, cfg, cache=None):
    cache = {} if cache is None else cache
    for fid in fids:
        if fid not in cache:
            cache[fid] = load_flight_data(fid, cfg)
    return cache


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


def fit_stage0a(cfg, split, out, device, cache=None):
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
    model = KernelModel(cfg.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.stage0a_lr)
    t0 = time.time()
    rows = []
    for step in range(1, cfg.train.stage0a_steps + 1):
        batch = _stage0_batches(samples, cfg, rng, device, cfg.train.stage0a_batch)
        loss = stage0a_loss(model, batch, cfg.model)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        if step % 50 == 0 or step == cfg.train.stage0a_steps:
            rows.append([step, f"{loss.item():.6f}", f"{time.time() - t0:.1f}"])
            print(f"stage0a step {step:4d} loss={loss.item():.4f}", flush=True)
    _write_csv(out / "train_stage0a.csv", ["step", "loss", "time"], rows)
    _save_ckpt(out / "ckpt_stage0a.pt", model, cfg, split, "0a",
               cfg.train.stage0a_steps, float(loss.item()), True)
    return model


def fit_stage0b(cfg, split, out, device, cache=None):
    if not cfg.model.use_falcon:
        print("stage0b: skipped (use_falcon=False)", flush=True)
        return None
    model = KernelModel(cfg.model).to(device)
    ck = torch.load(out / "ckpt_stage0a.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    freeze_f(model)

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


def _train_windows(cfg, split, cache, length):
    samples = []
    for fid in split["train"]:
        fd = cache[fid]
        starts = candidate_starts(fd, length, "train_mask", "train_mask", cfg,
                                  min_active=cfg.train.min_start_active,
                                  min_obs=cfg.train.min_window_obs)
        samples += [(fd, int(s)) for s in starts]
    return samples


def _val_windows(cfg, split, cache, length):
    samples = []
    for fid in split["val"]:
        fd = cache[fid]
        starts = candidate_starts(fd, length, "init_mask", "eval_mask", cfg,
                                  min_active=1, min_obs=1)
        samples += [(fd, int(s)) for s in starts]
    if not samples:
        return []
    k = min(cfg.train.val_windows, len(samples))
    idx = np.linspace(0, len(samples) - 1, num=k).round().astype(int)
    return [samples[int(i)] for i in sorted(set(idx.tolist()))]


def _val_tensors(cfg, val_samples, length, device):
    if not val_samples:
        return None
    batch = to_tensors(window_batch(val_samples, length, cfg), device, WINDOW_KEYS)
    return batch


@torch.no_grad()
def _eval_val(model, batch, cfg, use_falcon):
    if batch is None:
        return None
    model.eval()
    val = float(window_loss(model, batch, use_falcon=use_falcon).item())
    model.train()
    return val


def _load_init_model(cfg, out, device, prefer):
    for name in prefer:
        p = out / f"ckpt_{name}.pt"
        if p.exists():
            return load_ckpt(p, cfg, device)[0]
    raise FileNotFoundError(
        f"missing prerequisite checkpoint under {out}: "
        + ", ".join(f"ckpt_{n}.pt" for n in prefer))


def fit_stage1(cfg, split, out, device, cache=None):
    cache = _fd_cache(split["train"] + split["val"], cfg, cache)
    samples = _train_windows(cfg, split, cache, cfg.train.window)
    val_samples = _val_windows(cfg, split, cache, cfg.train.window)
    val_batch = _val_tensors(cfg, val_samples, cfg.train.window, device)
    print(f"stage1: windows={len(samples)} val_windows={len(val_samples)}", flush=True)

    model = _load_init_model(cfg, out, device, ("stage0b", "stage0a"))
    unfreeze_all(model)
    model.train()
    torch.manual_seed(cfg.train.seed + 2)
    rng = np.random.default_rng([cfg.train.seed, 21])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.stage1_lr,
                           weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.train.stage1_steps, eta_min=cfg.train.stage1_lr * 0.01)

    t0 = time.time()
    best, best_state, bad, early_stop, steps = float("inf"), None, 0, False, 0
    pat_evals = max(1, cfg.train.patience // cfg.train.eval_every)
    rows = []
    for step in range(1, cfg.train.stage1_steps + 1):
        pairs = _sample_pairs(samples, cfg.train.batch, rng)
        batch = to_tensors(window_batch(pairs, cfg.train.window, cfg),
                           device, WINDOW_KEYS)
        loss = window_loss(model, batch, use_falcon=cfg.model.use_falcon)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        sched.step()
        steps = step

        val = None
        if step % cfg.train.eval_every == 0:
            val = _eval_val(model, val_batch, cfg, cfg.model.use_falcon)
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
                         f"{time.time() - t0:.1f}"])
            print(f"stage1 step {step:4d} loss={loss.item():.4f} "
                  f"val={'-' if val is None else f'{val:.4f}'} bad={bad}", flush=True)
        if step % cfg.train.save_every == 0:
            _save_ckpt(out / "ckpt_stage1.pt", model, cfg, split, "1", step,
                       best if np.isfinite(best) else None, False)
        if early_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _write_csv(out / "train_stage1.csv",
               ["step", "loss", "val", "time"], rows)
    _save_ckpt(out / "ckpt_stage1.pt", model, cfg, split, "1", steps,
               best if np.isfinite(best) else None, True)
    print(f"stage1 done steps={steps} early_stop={early_stop} "
          f"best_val={best if np.isfinite(best) else '-'}", flush=True)
    return model


def fit_stage2(cfg, split, out, device, cache=None):
    cache = _fd_cache(split["train"] + split["val"], cfg, cache)
    length = cfg.train.stage2_window
    samples = _train_windows(cfg, split, cache, length)
    val_samples = _val_windows(cfg, split, cache, length)
    val_batch = _val_tensors(cfg, val_samples, length, device)
    print(f"stage2: windows={len(samples)} val_windows={len(val_samples)}", flush=True)

    model = _load_init_model(cfg, out, device, ("stage1",))
    unfreeze_all(model)
    model.train()
    torch.manual_seed(cfg.train.seed + 3)
    rng = np.random.default_rng([cfg.train.seed, 31])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.stage2_lr,
                           weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.train.stage2_steps, eta_min=cfg.train.stage2_lr * 0.01)

    t0 = time.time()
    best, best_state, bad, early_stop, steps = float("inf"), None, 0, False, 0
    pat_evals = max(1, cfg.train.patience // cfg.train.eval_every)
    rows = []
    for step in range(1, cfg.train.stage2_steps + 1):
        pairs = _sample_pairs(samples, cfg.train.stage2_batch, rng)
        batch = to_tensors(window_batch(pairs, length, cfg), device, WINDOW_KEYS)
        opt.zero_grad()
        loss = window_loss_truncated(model, batch, cfg.train.stage2_chunk,
                                     use_falcon=cfg.model.use_falcon)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        sched.step()
        steps = step

        val = None
        if step % cfg.train.eval_every == 0:
            val = _eval_val(model, val_batch, cfg, cfg.model.use_falcon)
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
                         f"{time.time() - t0:.1f}"])
            print(f"stage2 step {step:4d} loss={loss:.4f} "
                  f"val={'-' if val is None else f'{val:.4f}'} bad={bad}", flush=True)
        if step % cfg.train.save_every == 0:
            _save_ckpt(out / "ckpt_stage2.pt", model, cfg, split, "2", step,
                       best if np.isfinite(best) else None, False)
        if early_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _write_csv(out / "train_stage2.csv", ["step", "loss", "val", "time"], rows)
    _save_ckpt(out / "ckpt_stage2.pt", model, cfg, split, "2", steps,
               best if np.isfinite(best) else None, True)
    print(f"stage2 done steps={steps} early_stop={early_stop} "
          f"best_val={best if np.isfinite(best) else '-'}", flush=True)
    return model
