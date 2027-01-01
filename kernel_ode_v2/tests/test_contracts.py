"""kernel_ode（重写版）契约测试：合成数据、无真实数据依赖、无 pytest 依赖。

覆盖：尺度/σ 初值、身体系旋转、同类核已知解、天敌核已知解与掩码、
falcon_ok 阈值、窗口采样与注入、损失公式、λ 标定、0a/0b 掩码与冻结、
截断 BPTT 与整段损失一致性、轨迹保存清单。

运行（集群）：
  python kernel_ode/tests/test_contracts.py
全部通过打印 PASS，任一失败打印 FAIL 并以退出码 1 结束。
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SRC))

from config import (ACCEL_MAX, HSCALE, R0, RPRIME, U, VSCALE, KernelConfig,
                    ModelConfig, TrainConfig)
from data import (FlightData, candidate_starts, compute_falcon_ok,
                  full_tensors, window_tensors)
from loss import (calibrate_lambda, stage0a_loss, stage0b_loss, window_loss,
                  window_loss_truncated, window_terms)
from model import FlockModel, freeze_all_but_falcon
from rollout import (rollout_full_tf, rollout_window, save_trajectories,
                     to_device)

ACCEL_SCALE = U * U / R0
DEV = torch.device("cpu")


def make_cfg(width=8, depth=1, sigma0=2.0):
    return KernelConfig(model=ModelConfig(width=width, depth=depth,
                                          sigma0=sigma0),
                        train=TrainConfig())


def zeroed_model(cfg):
    m = FlockModel(cfg).to(DEV)
    for p in m.parameters():
        p.data.zero_()
    return m


def make_fd(T=10, N=2, vel=None, missing_from=None):
    """合成飞行：恒定速度真值；missing_from[j] 为该鸟首个观测帧（None=全观测）。"""
    t = np.arange(T, dtype=np.float64) * 0.2
    vel = np.zeros((T, N, 2), dtype=np.float32) if vel is None else vel
    pos = np.zeros((T, N, 2), dtype=np.float32)
    for k in range(1, T):
        pos[k] = pos[k - 1] + vel[k - 1] * 0.2
    observed = np.ones((T, N), dtype=bool)
    if missing_from is not None:
        for j, mf in enumerate(missing_from):
            if mf is not None:
                observed[:mf, j] = False
    heading = np.zeros((T, N), dtype=np.float32)
    accel = np.zeros((T, N, 2), dtype=np.float32)
    nan = np.full(T, np.nan, dtype=np.float32)
    return FlightData(
        flight=999, condition="c", t=t, dt=0.2,
        pigeon_ids=np.arange(N, dtype=int),
        pos=pos, vel=vel, heading=heading, observed=observed,
        accel=accel, accel_mask=np.zeros((T, N), dtype=bool),
        falcon_ok=np.zeros(T, dtype=bool),
        falcon_x=nan, falcon_y=nan, falcon_h=nan,
        falcon_vx=nan, falcon_vy=nan, falcon_vh=nan,
        pred_dist=np.full((T, N), np.nan, dtype=np.float32),
        pred_rate=np.full((T, N), np.nan, dtype=np.float32),
    )


def t2(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=DEV)


def fb(accel, observed=None, falcon=None):
    """构造单帧 batch（B=1）。accel: (1,N,2) 目标。"""
    B, N, _ = accel.shape
    observed = np.ones((B, N), dtype=bool) if observed is None else observed
    heading = np.zeros((B, N), dtype=np.float32)
    if falcon is None:
        falcon = dict(
            ok=np.zeros(B, dtype=bool), x=np.zeros(B, np.float32),
            y=np.zeros(B, np.float32), h=np.zeros(B, np.float32),
            vx=np.zeros(B, np.float32), vy=np.zeros(B, np.float32),
            vh=np.zeros(B, np.float32),
            pred_dist=np.zeros((B, N), np.float32),
            pred_rate=np.zeros((B, N), np.float32),
            pred_finite=np.zeros((B, N), dtype=bool))
    return {
        "pos": t2(np.zeros((B, N, 2))), "vel": t2(np.zeros((B, N, 2))),
        "heading": t2(heading),
        "heading_ok": torch.ones(B, N, dtype=torch.bool),
        "observed": torch.as_tensor(observed), "vel_ok": torch.as_tensor(observed),
        "accel": t2(accel),
        "accel_mask": torch.ones(B, N, dtype=torch.bool),
        "falcon": {k: (torch.as_tensor(v) if np.asarray(v).dtype == np.bool_
                       else torch.as_tensor(np.asarray(v, dtype=np.float32)))
                   for k, v in falcon.items()},
    }


def check(name, fn):
    try:
        fn()
        print(f"PASS {name}", flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback
        print(f"FAIL {name}: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)


def test_sigma_init():
    m = FlockModel(make_cfg()).to(DEV)
    assert abs(float(m.sigma().detach()) - 2.0) < 1e-4, m.sigma()


def test_zero_model_straight_line():
    fd = make_fd(T=6, N=2, vel=np.tile(np.array([[[5.0, 0.0], [0.0, 5.0]]],
                                                 dtype=np.float32), (6, 1, 1)))
    win = to_device(window_tensors(fd, 0, 6), DEV)
    m = zeroed_model(make_cfg())
    pred_pos, pred_vel, active, inj, _ = rollout_window(m, win)
    assert bool(active.all()), "all birds should be active from frame 0"
    assert bool(inj[0].all()) and not bool(inj[1:].any()), inj
    for k in range(6):
        assert torch.allclose(pred_pos[k], win["pos_t"][k], atol=1e-4), k
        assert torch.allclose(pred_vel[k], win["vel_t"][k], atol=1e-4), k


def test_integration_accel_clamp():
    """_deriv 出口 clamp ±ACCEL_MAX：即使核输出 ~970 m/s²，窗口积分仍有限有界。"""
    cfg = make_cfg()
    m = zeroed_model(cfg)
    m.f[-1].bias.data = torch.tensor([10.0, 0.0])
    fd = make_fd(T=6, N=2, vel=np.tile(np.array([[[5.0, 0.0], [5.0, 0.0]]],
                                                 dtype=np.float32), (6, 1, 1)))
    win = to_device(window_tensors(fd, 0, 6), DEV)
    raw = m.accel(win["pos_t"][0][None], win["vel_t"][0][None],
                  win["heading"][0][None], win["heading_ok"][0][None],
                  win["pos_t"][0][None], win["vel_t"][0][None],
                  win["vel_ok"][0][None], falcon=None, use_falcon=False)
    assert float(raw.abs().max()) > 500, raw  # 原始 ~970 m/s²，clamp 必须生效
    pred_pos, pred_vel, active, inj, _ = rollout_window(m, win)
    assert bool(torch.isfinite(pred_pos).all()), pred_pos
    assert bool(torch.isfinite(pred_vel).all()), pred_vel
    assert float(pred_vel.abs().max()) <= 56, pred_vel.abs().max()
    exp1 = torch.tensor([[5.0 + ACCEL_MAX * 0.2, 0.0]] * 2)
    assert torch.allclose(pred_vel[1], exp1, atol=1e-3), pred_vel[1]


def test_conspecific_known_kernel():
    cfg = make_cfg()
    m = zeroed_model(cfg)
    m.f[-1].bias.data = torch.tensor([0.5, -0.25])
    pos = t2(np.array([[[0.0, 0.0], [2.0, 0.0]]]))       # 邻居在 (2,0)
    vel = torch.zeros(1, 2, 2)
    heading = torch.zeros(1, 2)
    hok = torch.ones(1, 2, dtype=torch.bool)
    nbr = torch.ones(1, 2, dtype=torch.bool)
    acc = m.accel(pos, vel, heading, hok, pos, vel, nbr, falcon=None,
                  use_falcon=False)
    # heading=0 -> e_h=(1,0)，rot90=(0,1)；身体系 (0.5,-0.25) -> 全局
    exp = torch.tensor([[[ACCEL_SCALE * 0.5, ACCEL_SCALE * -0.25]]])
    assert torch.allclose(acc[0, 0], exp[0, 0], atol=1e-4), acc
    heading = torch.tensor([[np.pi / 2, np.pi / 2]])
    acc2 = m.accel(pos, vel, heading, hok, pos, vel, nbr, falcon=None,
                   use_falcon=False)
    exp2 = torch.tensor([[[ACCEL_SCALE * 0.25, ACCEL_SCALE * 0.5]]])
    assert torch.allclose(acc2[0, 0], exp2[0, 0], atol=1e-4), acc2


def test_sigma_grad_flows():
    m = FlockModel(make_cfg()).to(DEV)
    pos = torch.randn(1, 4, 2)
    vel = torch.randn(1, 4, 2)
    heading = torch.zeros(1, 4)
    hok = torch.ones(1, 4, dtype=torch.bool)
    nbr = torch.ones(1, 4, dtype=torch.bool)
    acc = m.accel(pos, vel, heading, hok, pos, vel, nbr, falcon=None,
                  use_falcon=False)
    acc.sum().backward()
    assert m.log_sigma.grad is not None and float(m.log_sigma.grad.abs()) > 0


def test_falcon_known_kernel():
    cfg = make_cfg()
    m = zeroed_model(cfg)
    m.fp[-1].bias.data = torch.tensor([1.0, 0.0])
    pos = t2(np.array([[[0.0, 0.0]]]))
    vel = torch.zeros(1, 1, 2)
    heading = torch.zeros(1, 1)
    hok = torch.ones(1, 1, dtype=torch.bool)
    falcon = dict(
        ok=torch.tensor([True]), x=torch.tensor([100.0]), y=torch.tensor([0.0]),
        h=torch.tensor([0.0]), vx=torch.tensor([0.0]), vy=torch.tensor([0.0]),
        vh=torch.tensor([0.0]),
        pred_dist=torch.tensor([[100.0]]), pred_rate=torch.tensor([[5.0]]),
        pred_finite=torch.tensor([[True]]))
    acc = m.falcon_accel(pos, vel, heading, hok, falcon)
    assert torch.allclose(acc[0, 0],
                          torch.tensor([ACCEL_SCALE, 0.0]), atol=1e-4), acc
    falcon["ok"] = torch.tensor([False])
    acc = m.falcon_accel(pos, vel, heading, hok, falcon)
    assert torch.allclose(acc, torch.zeros_like(acc)), acc
    falcon["ok"] = torch.tensor([True])
    falcon["pred_finite"] = torch.tensor([[False]])
    falcon["pred_dist"] = torch.tensor([[float("nan")]])
    acc = m.falcon_accel(pos, vel, heading, hok, falcon)
    assert torch.allclose(acc, torch.zeros_like(acc)), acc
    # 回归：天敌 h/vh 是帧级标量 (B,)，须广播到逐鸟 (B,N)（demo4 首跑 N>1 时
    # stack 形状不匹配崩溃，此处 N=2 覆盖）
    pos2 = t2(np.array([[[0.0, 0.0], [50.0, 0.0]]]))
    vel2 = torch.zeros(1, 2, 2)
    heading2 = torch.zeros(1, 2)
    hok2 = torch.ones(1, 2, dtype=torch.bool)
    falcon2 = dict(
        ok=torch.tensor([True]), x=torch.tensor([100.0]), y=torch.tensor([0.0]),
        h=torch.tensor([10.0]), vx=torch.tensor([0.0]), vy=torch.tensor([0.0]),
        vh=torch.tensor([-2.0]),
        pred_dist=torch.tensor([[100.0, 60.0]]),
        pred_rate=torch.tensor([[5.0, 3.0]]),
        pred_finite=torch.tensor([[True, True]]))
    acc2 = m.falcon_accel(pos2, vel2, heading2, hok2, falcon2)
    assert acc2.shape == (1, 2, 2), acc2.shape
    assert torch.allclose(acc2[0, 0], acc2[0, 1]), acc2


def test_falcon_ok_threshold():
    valid = np.array([True, True, True, True, False])
    clip = np.array([False, True, False, False, False])
    resid = np.array([1.0, 2.0, np.nan, 10.0, 1.0])
    ok = compute_falcon_ok(valid, clip, resid, 7.19)
    assert ok.tolist() == [True, False, False, False, False], ok


def test_candidate_starts_and_injection():
    fd = make_fd(T=30, N=4, missing_from=[None, None, 3, None])
    fd.observed[:, 3] = False           # 鸟 3 全程缺失
    starts = candidate_starts(fd, 5, 2, 5)
    assert len(starts) == 26, len(starts)
    win = window_tensors(fd, 5, 5)
    assert int(win["inj"][0].sum()) == 3
    assert int(win["inj"][1:].sum()) == 0
    win2 = window_tensors(fd, 5, 5, anchors=[2])
    assert int(win2["inj"][2].sum()) == 3


def test_window_loss_formula():
    vel = np.tile(np.array([[[5.0, 0.0], [0.0, 5.0]]], dtype=np.float32),
                  (6, 1, 1))
    fd = make_fd(T=6, N=2, vel=vel)
    win = to_device(window_tensors(fd, 0, 6), DEV)
    m = zeroed_model(make_cfg())
    # 初速取真值 -> 预测 == 真值 -> 损失 0
    loss, pos, vel_term = window_loss(m, win, 1.0)
    assert abs(float(loss)) < 1e-6, loss
    # 初速置 0 -> 预测漂移；损失须与公式独立重算一致
    win2 = to_device(window_tensors(fd, 0, 6), DEV)
    win2["inj_vel"] = torch.zeros_like(win2["inj_vel"])
    pred_pos, pred_vel, active, inj, _ = rollout_window(m, win2)
    mask = active & win2["observed"] & win2["heading_ok"] & ~inj
    vmask = mask & win2["vel_ok"]
    sigma0 = m.cfg.train.loss_pos_scale
    L = 6
    n_k = mask.sum(1).clamp_min(1).float()
    pos_err = (pred_pos - win2["pos_t"]).abs().sum(-1) * 0.5 / sigma0
    vel_err = (pred_vel - win2["vel_t"]).abs().sum(-1) * 0.5 / U
    exp_pos = ((pos_err * mask.float()).sum(1) / n_k).sum() / L
    exp_vel = ((vel_err * vmask.float()).sum(1) / n_k).sum() / L
    got_pos, got_vel = window_terms(m, win2)
    assert torch.allclose(got_pos, exp_pos, atol=1e-5), (got_pos, exp_pos)
    assert torch.allclose(got_vel, exp_vel, atol=1e-5), (got_vel, exp_vel)
    assert float(pos.detach()) < 1e-6


def test_lambda_calibration():
    vel = np.tile(np.array([[[5.0, 0.0], [0.0, 5.0]]], dtype=np.float32),
                  (6, 1, 1))
    fd = make_fd(T=6, N=2, vel=vel)
    m = zeroed_model(make_cfg())
    win = window_tensors(fd, 0, 6)
    win["inj_vel"] = np.zeros_like(win["inj_vel"])
    lam, pos, vel_term = calibrate_lambda(m, [win], DEV)
    assert 0.0 <= lam <= 10.0, lam
    assert pos > 0 and vel_term > 0, (pos, vel_term)
    assert abs(lam - min(max(pos / vel_term, 0.0), 10.0)) < 1e-6
    # 预测与真值一致 -> 两项为 0 -> λ=0
    lam0, p0, v0 = calibrate_lambda(
        m, [window_tensors(fd, 0, 6)], DEV)
    assert lam0 == 0.0 and p0 < 1e-6 and v0 < 1e-6, (lam0, p0, v0)


def test_stage0a_mask_and_loss():
    cfg = make_cfg()
    m = zeroed_model(cfg)
    m.f[-1].bias.data = torch.tensor([0.5, -0.25])
    # 2 鸟互相为邻：预测加速度 = 身体系 (0.5,-0.25) 全局分量（heading=0）
    row = [ACCEL_SCALE * 0.5, ACCEL_SCALE * -0.25]
    target = np.array([[row, row]], dtype=np.float32)
    batch = fb(target)
    loss0 = stage0a_loss(m, batch)
    assert abs(float(loss0)) < 1e-4, loss0
    # 目标 +1 -> 损失 = 1（两分量均值 L1）
    batch2 = fb(target + 1.0)
    loss1 = stage0a_loss(m, batch2)
    assert abs(float(loss1) - 1.0) < 1e-3, loss1
    # 单鸟无邻居 -> 全部屏蔽 -> 损失 0
    batch3 = fb(np.array([[[1.0, 1.0]]], dtype=np.float32))
    loss3 = stage0a_loss(m, batch3)
    assert abs(float(loss3)) < 1e-6, loss3


def test_stage0b_loss_and_freeze():
    cfg = make_cfg()
    m = zeroed_model(cfg)          # f/α 零、fp 零初始化 -> base=0, pred=0
    freeze_all_but_falcon(m)
    accel = np.array([[[2.0, 0.0]]], dtype=np.float32)
    falcon = dict(
        ok=np.array([True]), x=np.array([100.0]), y=np.array([0.0]),
        h=np.array([0.0]), vx=np.array([0.0]), vy=np.array([0.0]),
        vh=np.array([0.0]),
        pred_dist=np.array([[100.0]]), pred_rate=np.array([[5.0]]),
        pred_finite=np.array([[True]]))
    batch = fb(accel, falcon=falcon)
    loss = stage0b_loss(m, batch)
    assert abs(float(loss) - 1.0) < 1e-4, loss   # 残差 = 目标, L1 均值 = 1
    loss.backward()
    assert m.fp[-1].bias.grad is not None
    assert m.f[0].weight.grad is None            # 冻结
    assert m.alpha[0].weight.grad is None
    assert m.log_sigma.grad is None
    assert not m.f[0].weight.requires_grad
    assert m.fp[-1].bias.requires_grad


def test_truncated_equals_window_loss():
    vel = np.tile(np.array([[[5.0, 0.0], [0.0, 5.0]]], dtype=np.float32),
                  (6, 1, 1))
    fd = make_fd(T=6, N=2, vel=vel)
    m = zeroed_model(make_cfg())
    win = to_device(window_tensors(fd, 0, 6), DEV)
    win["inj_vel"] = torch.zeros_like(win["inj_vel"])
    full, _, _ = window_loss(m, win, 1.0)
    win2 = to_device(window_tensors(fd, 0, 6), DEV)
    win2["inj_vel"] = torch.zeros_like(win2["inj_vel"])
    total = window_loss_truncated(m, win2, chunk=2, lam=1.0, denom=1.0)
    assert abs(total - float(full.detach())) < 1e-5, (total, float(full))


def test_anchor_reinjection():
    vel = np.tile(np.array([[[5.0, 0.0], [0.0, 5.0]]], dtype=np.float32),
                  (6, 1, 1))
    fd = make_fd(T=6, N=2, vel=vel)
    m = zeroed_model(make_cfg())
    win = to_device(window_tensors(fd, 0, 6, anchors=[2]), DEV)
    win["inj_vel"][0] = torch.zeros(2, 2)      # 初速 0，第 2 帧重锚
    pred_pos, _, active, inj, _ = rollout_window(m, win)
    assert bool(inj[2, 0]) and bool(inj[2, 1])
    assert torch.allclose(pred_pos[2], win["pos_t"][2], atol=1e-5)
    assert not torch.allclose(pred_pos[1], win["pos_t"][1], atol=1e-5)


def test_full_rollout_and_save():
    vel = np.tile(np.array([[[5.0, 0.0], [0.0, 5.0]]], dtype=np.float32),
                  (10, 1, 1))
    fd = make_fd(T=10, N=2, vel=vel, missing_from=[2, None])
    m = zeroed_model(make_cfg())
    pred_pos, pred_vel, active, inj, start = rollout_full_tf(m, fd, DEV)
    assert start == 0
    assert pred_pos.shape == fd.pos.shape
    assert not np.isnan(pred_pos).any()
    # 注入帧预测 == 真值
    for j in range(2):
        k0 = int(np.flatnonzero(inj[:, j])[0])
        assert np.allclose(pred_pos[k0, j], fd.pos[k0, j], atol=1e-5)
    # 零模型 + 真值初速 -> 恒速直线：鸟 1 从 0 帧起与真值一致；鸟 0 从
    # 首个观测帧 2 注入真值后同样与真值一致（2 之前未观测、不比较）
    assert np.allclose(pred_pos[:, 1], fd.pos[:, 1], atol=1e-4)
    for k in range(2, 10):
        assert np.allclose(pred_pos[k, 0], fd.pos[k, 0], atol=1e-4), k
    assert not bool(active[:2, 0].any()) and bool(active[2:, 0].all())
    with tempfile.TemporaryDirectory() as td:
        save_trajectories(m, [fd], td, DEV)
        z = np.load(Path(td) / "flight_999.npz")
        for key in ("pred_pos", "pred_vel", "true_pos", "true_vel",
                    "observed", "heading_ok", "falcon_ok", "injected",
                    "active", "times", "pigeon_ids"):
            assert key in z.files, key
        assert z["pred_pos"].shape == fd.pos.shape


def main():
    check("sigma 初值 = 2 m", test_sigma_init)
    check("零模型恒速直线（RK4 精确）", test_zero_model_straight_line)
    check("积分加速度 clamp", test_integration_accel_clamp)
    check("同类核已知解与身体系旋转", test_conspecific_known_kernel)
    check("σ 梯度通路", test_sigma_grad_flows)
    check("天敌核已知解与掩码", test_falcon_known_kernel)
    check("falcon_ok 阈值", test_falcon_ok_threshold)
    check("窗口起点与注入/重锚", test_candidate_starts_and_injection)
    check("窗口损失公式", test_window_loss_formula)
    check("λ 标定与 clamp", test_lambda_calibration)
    check("0a 掩码与损失", test_stage0a_mask_and_loss)
    check("0b-lite 损失与冻结", test_stage0b_loss_and_freeze)
    check("截断 BPTT 与整段损失一致", test_truncated_equals_window_loss)
    check("重锚帧注入", test_anchor_reinjection)
    check("整段 rollout 与轨迹保存", test_full_rollout_and_save)
    print("ALL_CONTRACTS_PASS", flush=True)


if __name__ == "__main__":
    main()
