"""四段训练驱动（0a → 0b-lite → 阶段 1 → 阶段 2）与 checkpoint。

流程（设计文档 §5）：
  0a：单帧加速度回归（仅 c 航班）→ 0b-lite：冻结 f/σ/自项只训 f'（残差回归）
  → 阶段 1：20 帧窗、每步每训练航班 1 窗、逐鸟 teacher forcing、
    逐窗串行前向累加 ℓ_win 后 ÷B 一次 backward
  → 阶段 2：100 帧窗、每步 8 航班各 1 窗、25% 整段 + 75% 每 20 帧重锚、
    早停看 val 整段 rollout 逐鸟 RMSE（p/c 中位平均）。
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from config import KernelConfig, load_config, save_config, split_hash
from data import (candidate_starts, frame_batch, frame_samples_0a,
                  frame_samples_0b, load_flight, window_tensors)
from loss import (calibrate_lambda, stage0a_loss, stage0b_loss, window_loss,
                  window_loss_truncated)
from model import (FlockModel, freeze_all_but_falcon, freeze_attn,
                   unfreeze_all)
from rollout import (eval_turn_1s, save_trajectories, to_device,
                     val_rollout_rmse)


def _save_ckpt(path, model, cfg, split, stage, steps, best_val, done):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "state_dict": model.state_dict(),
        "cfg": {k: v for k, v in cfg.__dict__.items()
                if not k.startswith("_")},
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


def _load_ckpt(path, cfg, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = FlockModel(cfg).to(device)
    sd = ck["state_dict"]
    missing = [k for k in model.state_dict() if k not in sd]
    unexpected = [k for k in sd if k not in model.state_dict()]
    model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"load_ckpt {path}: strict=False "
              f"missing={missing[:8]}{'...' if len(missing) > 8 else ''} "
              f"unexpected={unexpected[:8]}{'...' if len(unexpected) > 8 else ''}",
              flush=True)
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
            cache[fid] = load_flight(fid, cfg)
    return cache


def _trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def _init_or_new_model(cfg, device, init_ckpt=None):
    if init_ckpt is not None and Path(init_ckpt).exists():
        return _load_ckpt(init_ckpt, cfg, device)[0]
    return FlockModel(cfg).to(device)


def fit_stage0a(cfg, split, out, device, cache=None, init_ckpt=None):
    cache = _fd_cache(split["train"], cfg, cache)
    fids = [f for f in split["train"] if cache[f].condition == "c"]
    samples = []
    for fid in fids:
        samples += frame_samples_0a(cache[fid], cfg)
    if not samples:
        raise RuntimeError("stage0a: no control frames")
    print(f"stage0a: control_flights={len(fids)} frames={len(samples)}",
          flush=True)

    torch.manual_seed(cfg.train.seed)
    rng = np.random.default_rng([cfg.train.seed, 11])
    model = _init_or_new_model(cfg, device, init_ckpt)
    freeze_attn(model)                  # δ 参数 0a/0b 冻结：起点严格恒等
    model.train()
    params = _trainable_params(model)
    opt = torch.optim.Adam(params, lr=cfg.train.stage0a_lr)
    t0 = time.time()
    rows = []
    for step in range(1, cfg.train.stage0a_steps + 1):
        idx = rng.integers(0, len(samples), size=cfg.train.stage0a_batch)
        batch = to_device(frame_batch([samples[int(i)] for i in idx]),
                          device)
        loss = stage0a_loss(model, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        opt.step()
        if step % 50 == 0 or step == cfg.train.stage0a_steps:
            rows.append([step, f"{loss.item():.6f}",
                         f"{time.time() - t0:.1f}"])
            print(f"stage0a step {step:4d} loss={loss.item():.4f}", flush=True)
    _write_csv(out / "train_stage0a.csv", ["step", "loss", "time"], rows)
    _save_ckpt(out / "ckpt_stage0a.pt", model, cfg, split, "0a",
               cfg.train.stage0a_steps, float(loss.item()), True)
    cache = _fd_cache(split["test"], cfg, cache)
    diag_fds = [cache[f] for f in split["test"] if cache[f].condition == "c"]
    for fd in diag_fds:
        print(f"stage0a turn1s flight {fd.flight}: "
              f"{eval_turn_1s(model, fd, device)}", flush=True)
    return model


def fit_stage0b(cfg, split, out, device, cache=None, init_ckpt=None):
    model = _init_or_new_model(cfg, device,
                               init_ckpt or out / "ckpt_stage0a.pt")
    freeze_all_but_falcon(model)
    model.train()

    cache = _fd_cache(split["train"], cfg, cache)
    fids = [f for f in split["train"] if cache[f].condition == "p"]
    samples = []
    for fid in fids:
        samples += frame_samples_0b(cache[fid], cfg)
    print(f"stage0b: predator_flights={len(fids)} falcon_frames={len(samples)}",
          flush=True)
    if not samples:
        _save_ckpt(out / "ckpt_stage0b.pt", model, cfg, split, "0b", 0,
                   None, True)
        return model

    torch.manual_seed(cfg.train.seed + 1)
    rng = np.random.default_rng([cfg.train.seed, 12])
    params = _trainable_params(model)
    opt = torch.optim.Adam(params, lr=cfg.train.stage0b_lr)
    t0 = time.time()
    rows = []
    for step in range(1, cfg.train.stage0b_steps + 1):
        idx = rng.integers(0, len(samples), size=cfg.train.stage0b_batch)
        batch = to_device(frame_batch([samples[int(i)] for i in idx]),
                          device)
        loss = stage0b_loss(model, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        opt.step()
        if step % 50 == 0 or step == cfg.train.stage0b_steps:
            rows.append([step, f"{loss.item():.6f}",
                         f"{time.time() - t0:.1f}"])
            print(f"stage0b step {step:4d} loss={loss.item():.4f}", flush=True)
    _write_csv(out / "train_stage0b.csv", ["step", "loss", "time"], rows)
    _save_ckpt(out / "ckpt_stage0b.pt", model, cfg, split, "0b",
               cfg.train.stage0b_steps, float(loss.item()), True)
    return model


def _window_pool(cfg, cache, fids, length, min_active, min_obs):
    windows = {}
    for fid in fids:
        fd = cache[fid]
        starts = candidate_starts(fd, length, min_active, min_obs)
        if len(starts):
            windows[fid] = (fd, starts)
    return windows


def _val_windows(cfg, cache, fids, length):
    samples = []
    for fid in fids:
        fd = cache[fid]
        starts = candidate_starts(fd, length, 1, 1)
        if not len(starts):
            continue
        k = min(cfg.train.val_per_flight, len(starts))
        idx = np.linspace(0, len(starts) - 1, num=k).round().astype(int)
        for i in sorted(set(idx.tolist())):
            samples.append((fd, int(starts[int(i)])))
    return samples


def _calib_wins(windows, fids, length, anchors=None):
    out = []
    for fid in fids:
        fd, starts = windows[fid]
        s = int(starts[len(starts) // 2])
        out.append(window_tensors(fd, s, length, anchors=anchors))
    return out


def fit_stage1(cfg, split, out, device, cache=None, init_ckpt=None):
    cache = _fd_cache(split["train"] + split["val"], cfg, cache)
    length = cfg.train.window
    windows = _window_pool(cfg, cache, split["train"], length,
                           cfg.train.min_start_active, cfg.train.min_window_obs)
    fids = list(windows.keys())
    if cfg.train.early_stop == "val":
        val_samples = _val_windows(cfg, cache, split["val"], length)
        val_batch = [to_device(window_tensors(fd, s, length), device)
                     for fd, s in val_samples]
    else:
        val_samples, val_batch = [], []
    print(f"stage1: flights={len(fids)} windows="
          f"{sum(len(v[1]) for v in windows.values())} "
          f"early_stop={cfg.train.early_stop} "
          f"val_windows={len(val_samples)}", flush=True)

    if init_ckpt is not None:
        model = _init_or_new_model(cfg, device, init_ckpt)
    else:
        model = _load_ckpt(out / "ckpt_stage0b.pt", cfg, device)[0]
    unfreeze_all(model)
    model.train()
    calib = _calib_wins(windows, fids, length)
    lam, pos0, vel0 = calibrate_lambda(model, calib, device)
    print(f"stage1 lambda_v={lam:.4f} (pos={pos0:.5f} vel={vel0:.5f})",
          flush=True)

    torch.manual_seed(cfg.train.seed + 2)
    rng = np.random.default_rng([cfg.train.seed, 21])
    params = _trainable_params(model)
    opt = torch.optim.Adam(params, lr=cfg.train.stage1_lr,
                           weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.train.stage1_steps, eta_min=cfg.train.stage1_lr * 0.01)

    t0 = time.time()
    best, best_state, bad, early_stop, steps = float("inf"), None, 0, False, 0
    pat_evals = max(1, cfg.train.patience // cfg.train.eval_every)
    rows = []
    B = len(fids)
    for step in range(1, cfg.train.stage1_steps + 1):
        opt.zero_grad()
        loss_sum, pos_sum, vel_sum, attn_sum = None, 0.0, 0.0, 0.0
        for fid in fids:
            fd, starts = windows[fid]
            s = int(starts[int(rng.integers(0, len(starts)))])
            win = to_device(window_tensors(fd, s, length), device)
            loss, pos, vel, attn = window_loss(model, win, lam)
            loss_sum = loss if loss_sum is None else loss_sum + loss
            pos_sum += float(pos.detach())
            vel_sum += float(vel.detach())
            attn_sum += attn
        (loss_sum / B).backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        opt.step()
        sched.step()
        steps = step
        loss_val = float(loss_sum.detach()) / B

        val = None
        if cfg.train.early_stop == "val" and step % cfg.train.eval_every == 0:
            model.eval()
            with torch.no_grad():
                vals = [float(window_loss(model, w, lam, with_pen=False)[0].detach())
                        for w in val_batch]
            model.train()
            val = float(np.mean(vals)) if vals else None
            if val is not None:
                if val < best - 1e-6:
                    best, bad = val, 0
                    best_state = {k: t.detach().clone()
                                  for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= pat_evals:
                        early_stop = True
        if step % 50 == 0 or step == cfg.train.stage1_steps or early_stop:
            ch = model.attn_channel_report()
            chs = "" if ch is None else " ".join(f"{c:.4f}" for c in ch)
            rows.append([step, f"{loss_val:.6f}",
                         "" if val is None else f"{val:.6f}",
                         f"{attn_sum / B:.6f}", f"{lam:.4f}",
                         f"{time.time() - t0:.1f}"])
            print(f"stage1 step {step:4d} loss={loss_val:.4f} "
                  f"pos={pos_sum / B:.4f} vel={vel_sum / B:.4f} "
                  f"attn={attn_sum / B:.6f} mdelta={chs} "
                  f"val={'-' if val is None else f'{val:.4f}'} bad={bad}",
                  flush=True)
        if step % cfg.train.save_every == 0:
            _save_ckpt(out / "ckpt_stage1.pt", model, cfg, split, "1", step,
                       best if np.isfinite(best) else None, False)
        if early_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _write_csv(out / "train_stage1.csv",
               ["step", "loss", "val", "attn", "lam", "time"], rows)
    _save_ckpt(out / "ckpt_stage1.pt", model, cfg, split, "1", steps,
               best if np.isfinite(best) else None, True)
    print(f"stage1 done steps={steps} early_stop={early_stop} "
          f"best_val={best if np.isfinite(best) else '-'}", flush=True)
    return model


def fit_stage2(cfg, split, out, device, cache=None, init_ckpt=None):
    cache = _fd_cache(split["train"] + split["val"], cfg, cache)
    length = cfg.train.stage2_window
    windows = _window_pool(cfg, cache, split["train"], length,
                           cfg.train.min_start_active, cfg.train.min_window_obs)
    fids = list(windows.keys())
    val_fds = [cache[f] for f in split["val"]]
    print(f"stage2: flights={len(fids)} val_flights={len(val_fds)} "
          f"long_frac={cfg.train.stage2_long_frac} "
          f"early_stop={cfg.train.early_stop}", flush=True)

    if init_ckpt is not None:
        model = _init_or_new_model(cfg, device, init_ckpt)
    else:
        model = _load_ckpt(out / "ckpt_stage1.pt", cfg, device)[0]
    unfreeze_all(model)
    model.train()
    calib_fids = fids[::max(1, len(fids) // 8)][:8]
    calib = _calib_wins(windows, calib_fids, length)
    lam, pos0, vel0 = calibrate_lambda(model, calib, device)
    print(f"stage2 lambda_v={lam:.4f} (pos={pos0:.5f} vel={vel0:.5f})",
          flush=True)

    torch.manual_seed(cfg.train.seed + 3)
    rng = np.random.default_rng([cfg.train.seed, 31])
    params = _trainable_params(model)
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
        n_long = min(n, max(1, int(round(n * cfg.train.stage2_long_frac))))
        long_idx = set(rng.choice(n, size=n_long, replace=False).tolist()) \
            if n_long < n else set(range(n))
        opt.zero_grad()
        total = 0.0
        attn_sum = 0.0
        for i, fid in enumerate(chosen):
            fd, starts = windows[fid]
            s = int(starts[int(rng.integers(0, len(starts)))])
            anchors = None if i in long_idx else anchor_offsets
            win = to_device(window_tensors(fd, s, length, anchors=anchors),
                            device)
            t, a = window_loss_truncated(model, win,
                                         cfg.train.stage2_chunk, lam,
                                         denom=n)
            total += t
            attn_sum += a
        torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
        opt.step()
        sched.step()
        steps = step

        val, val_p, val_c = None, None, None
        if cfg.train.early_stop == "val" and step % cfg.train.eval_every == 0:
            val, med = val_rollout_rmse(model, val_fds, device)
            val_p, val_c = med.get("p"), med.get("c")
            if val is not None:
                if val < best - 1e-6:
                    best, bad = val, 0
                    best_state = {k: t.detach().clone()
                                  for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= pat_evals:
                        early_stop = True
        if step % 50 == 0 or step == cfg.train.stage2_steps or early_stop:
            ch = model.attn_channel_report()
            chs = "" if ch is None else " ".join(f"{c:.4f}" for c in ch)
            rows.append([step, f"{total:.6f}",
                         "" if val is None else f"{val:.6f}",
                         "" if val_p is None or not np.isfinite(val_p)
                         else f"{val_p:.6f}",
                         "" if val_c is None or not np.isfinite(val_c)
                         else f"{val_c:.6f}",
                         f"{attn_sum:.6f}", f"{lam:.4f}",
                         f"{time.time() - t0:.1f}"])
            print(f"stage2 step {step:4d} loss={total:.4f} "
                  f"val_rmse={'-' if val is None else f'{val:.4f}'} "
                  f"p={'-' if val_p is None else f'{val_p:.4f}'} "
                  f"c={'-' if val_c is None else f'{val_c:.4f}'} "
                  f"attn={attn_sum:.6f} mdelta={chs} bad={bad}",
                  flush=True)
        if step % cfg.train.save_every == 0:
            _save_ckpt(out / "ckpt_stage2.pt", model, cfg, split, "2", step,
                       best if np.isfinite(best) else None, False)
        if early_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _write_csv(out / "train_stage2.csv",
               ["step", "loss", "val", "val_p", "val_c", "attn", "lam",
                "time"], rows)
    _save_ckpt(out / "ckpt_stage2.pt", model, cfg, split, "2", steps,
               best if np.isfinite(best) else None, True)
    print(f"stage2 done steps={steps} early_stop={early_stop} "
          f"best_val_rmse={best if np.isfinite(best) else '-'}", flush=True)
    return model


def run_final_eval(cfg, split, out, device, cache=None):
    """先训后评前提一：best 模型对 test+val 整段 rollout，轨迹级保存。"""
    model, ck = _load_ckpt(out / "ckpt_stage2.pt", cfg, device)
    cache = _fd_cache(split["test"] + split["val"], cfg, cache)
    fids = sorted(set(split["test"] + split["val"]))
    fds = [cache[f] for f in fids]
    best_str = "-" if ck.get("best_val") is None else f"{ck['best_val']:.4f}"
    print(f"final_eval: rolling out {len(fds)} flights "
          f"(test {len(split['test'])} + val {len(split['val'])}) "
          f"with best stage2 ckpt (val_rmse={best_str})", flush=True)
    save_trajectories(model, fds, out / "trajectories", device)
    print(f"trajectories written to {out / 'trajectories'}", flush=True)


def run_pipeline(cfg, split, out, device, stage="all", init_ckpt=None,
                 cache=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.json")
    (out / "split.json").write_text(
        json.dumps({k: [int(f) for f in v] for k, v in split.items()},
                   indent=2))
    print(f"run tag={cfg.tag} out={out} device={device} "
          f"split_hash={split_hash(split)}", flush=True)
    cache = {} if cache is None else cache

    if stage in ("0", "0a", "all"):
        fit_stage0a(cfg, split, out, device, cache=cache,
                    init_ckpt=init_ckpt if stage != "all" else None)
    if stage in ("0", "0b", "all"):
        fit_stage0b(cfg, split, out, device, cache=cache,
                    init_ckpt=init_ckpt if stage != "all" else None)
    if stage in ("1", "all"):
        fit_stage1(cfg, split, out, device, cache=cache,
                   init_ckpt=init_ckpt if stage != "all" else None)
    if stage in ("2", "all"):
        fit_stage2(cfg, split, out, device, cache=cache,
                   init_ckpt=init_ckpt if stage != "all" else None)
        run_final_eval(cfg, split, out, device, cache=cache)
    print("JOB_DONE", flush=True)
