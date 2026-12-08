"""训练损失与模型契约测试（无需真实数据）。"""
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SRC))

from config import ModelConfig
from geometry import conspecific_pairs, local_to_global, weighted_mean
from kernels import KernelModel
from objectives import (WINDOW_KEYS, cell_weights, to_tensors, window_terms,
                        window_loss, window_loss_truncated)
from data import window_batch


def test_cell_weights():
    valid = torch.zeros(2, 4, 3, dtype=torch.bool)
    valid[0, 0, 0] = True
    valid[0, 2, 0] = True
    valid[0, 1, 2] = True
    valid[1, 0, 1] = True
    w = cell_weights(valid)
    for b in (0, 1):
        assert abs(float(w[b].sum()) - 1.0) < 1e-6
    assert abs(float(w[0, :, 0].sum()) - 0.5) < 1e-6
    assert abs(float(w[0, :, 2].sum()) - 0.5) < 1e-6
    assert float(w[1, :, 1].sum()) == 1.0


def test_model_identity_init():
    cfg = ModelConfig(width=8, depth=1)
    m = KernelModel(cfg)
    assert abs(float(m.w_power().detach()) - 2.0) < 1e-6
    pos = torch.randn(2, 5, 2) * 1.5
    vel = torch.randn(2, 5, 2) * 3.0
    active = torch.ones(2, 5, dtype=torch.bool)
    got = m.conspecific_accel(pos, vel, active)

    g = conspecific_pairs(pos, vel, active, cfg.R, p=2.0)
    feat = torch.stack([g["d"] / cfg.R, g["u_par"] / cfg.U,
                        g["u_perp"] / cfg.U], dim=-1)
    raw = local_to_global(g["unit"], m.f(feat) * cfg.accel_scale)
    ref = weighted_mean(raw, g["w"], g["w_sum"])
    ref = torch.where(g["has"].unsqueeze(-1), ref, torch.zeros_like(ref))
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4)


def test_rotation_equivariance():
    cfg = ModelConfig(width=8, depth=1)
    m = KernelModel(cfg)
    pos = torch.randn(1, 6, 2) * 1.0
    vel = torch.randn(1, 6, 2) * 4.0
    active = torch.ones(1, 6, dtype=torch.bool)
    th = 0.7
    R = torch.tensor([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]],
                     dtype=pos.dtype)
    a1 = m.conspecific_accel(pos, vel, active)
    a2 = m.conspecific_accel(pos @ R.T, vel @ R.T, active)
    assert torch.allclose(a1 @ R.T, a2, atol=1e-5, rtol=1e-4)


class _Dummy:
    def __init__(self, T=12, N=2):
        self.n_frames = T
        self.n_birds = N
        t = np.arange(T, dtype=np.float32)[:, None]
        self.pos = np.zeros((T, N, 2), dtype=np.float32)
        self.pos[..., 0] = t + np.arange(N)[None, :]
        self.pos[..., 1] = 0.5 * t
        self.vel = np.ones((T, N, 2), dtype=np.float32)
        self.train_mask = np.ones((T, N), dtype=bool)
        self.init_mask = np.ones((T, N), dtype=bool)
        self.eval_mask = np.ones((T, N), dtype=bool)
        self.falcon_pos = np.zeros((T, 2), dtype=np.float32)
        self.falcon_vel = np.zeros((T, 2), dtype=np.float32)
        self.falcon_valid = np.zeros(T, dtype=bool)
        self.dt = 0.2


def _batch(dummy, length, inject_starts=None):
    return to_tensors(window_batch([(dummy, 0)], length, None,
                                   inject_starts=inject_starts),
                      "cpu", WINDOW_KEYS)


def test_chunk_sum_equals_full():
    cfg = ModelConfig(width=8, depth=1)
    m = KernelModel(cfg)
    b = _batch(_Dummy(), 10)
    lam = 0.3
    pos, vel = window_terms(m, b, use_falcon=False)
    full = float((pos + lam * vel).detach())
    parts = window_loss_truncated(m, b, 3, lam, use_falcon=False, do_backward=False)
    assert abs(parts - full) < 1e-5, (parts, full)
    assert abs(float(window_loss(m, b, lam, use_falcon=False).detach()) - full) < 1e-6


def test_injection_excluded_and_ms():
    d = _Dummy()
    b = _batch(d, 10, inject_starts=[[3, 6]])
    for k in (0, 3, 6):
        assert b["inj_mask"][0, k].all()
    for k in (1, 2, 4, 5, 7, 8, 9):
        assert not b["inj_mask"][0, k].any()
    valid = b["mask"] & ~b["inj_mask"]
    w = cell_weights(valid)
    assert float(w[0, 0].sum()) == 0.0
    assert float(w[0, 3].sum()) == 0.0
    assert abs(float(w.sum()) - 1.0) < 1e-6


def test_chunk_sum_with_anchors():
    cfg = ModelConfig(width=8, depth=1)
    m = KernelModel(cfg)
    b = _batch(_Dummy(), 10, inject_starts=[[3, 6]])
    lam = 0.3
    pos, vel = window_terms(m, b, use_falcon=False)
    full = float((pos + lam * vel).detach())
    parts = window_loss_truncated(m, b, 3, lam, use_falcon=False, do_backward=False)
    assert abs(parts - full) < 1e-5, (parts, full)


def test_injected_target_ignored_in_loss():
    cfg = ModelConfig(width=8, depth=1)
    m = KernelModel(cfg)
    b = _batch(_Dummy(), 10, inject_starts=[[3]])
    base = float(window_loss(m, b, 0.3, use_falcon=False).detach())
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    b2["pos"][0, 3] += 100.0
    b2["vel"][0, 3] += 100.0
    after = float(window_loss(m, b2, 0.3, use_falcon=False).detach())
    assert abs(after - base) < 1e-6, (base, after)


def test_velocity_target_present():
    b = _batch(_Dummy(), 5)
    assert tuple(b["vel"].shape) == (1, 5, 2, 2)
    assert bool(b["vel_mask"].all())


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok {fn.__name__}")
    print(f"{len(tests)} tests passed")
