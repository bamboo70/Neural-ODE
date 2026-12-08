"""系数 -> 加速度，以及严格闭环 RK4 rollout（numpy）。"""
import numpy as np

from hetero_kernel.src.kernel import frame_terms, make_layout


def hold_falcon(view):
    """天敌因果零阶保持：有效观测更新，之后沿用最近一次。"""
    T = view.n_frames
    pos = np.zeros((T, 2), dtype=float)
    vel = np.zeros((T, 2), dtype=float)
    valid = np.zeros(T, dtype=bool)
    last = None
    for k in range(T):
        ok = bool(view.falcon_valid[k]) and np.isfinite(view.falcon_x[k]) \
            and np.isfinite(view.falcon_y[k])
        if ok:
            last = (np.array([view.falcon_x[k], view.falcon_y[k]], dtype=float),
                    np.array([view.falcon_vx[k], view.falcon_vy[k]], dtype=float))
        if last is not None:
            pos[k], vel[k] = last
            valid[k] = True
    return pos, vel, valid


def velocity_at(view, k, j, reach=3):
    """优先预处理速度；NaN 时用邻近观测差分，再退化为 0。"""
    v = np.array([view.vx[k, j], view.vy[k, j]], dtype=float)
    if np.isfinite(v).all():
        return v
    t = view.t
    p = np.array([view.x[k, j], view.y[k, j]], dtype=float)
    for d in range(1, reach + 1):
        for k2 in (k - d, k + d):
            if 0 <= k2 < view.n_frames and view.observed[k2, j]:
                p2 = np.array([view.x[k2, j], view.y[k2, j]], dtype=float)
                if np.isfinite(p2).all():
                    return (p - p2) / (t[k] - t[k2])
    return np.zeros(2, dtype=float)


class KernelModel:
    def __init__(self, coeffs, spec):
        self.spec = spec
        self.slices, n_cols = make_layout(spec)
        coeffs = np.asarray(coeffs, dtype=float)
        if coeffs.shape != (n_cols,):
            raise ValueError(f"coeffs shape {coeffs.shape}, expected ({n_cols},)")
        self.coeffs = coeffs

    def accel(self, pos, vel, active, falcon_pos=None, falcon_vel=None,
              falcon_valid=False):
        active = np.asarray(active, dtype=bool)
        out = np.zeros_like(pos, dtype=float)
        if not active.any():
            return out
        nbr_mask = np.outer(active, active)
        np.fill_diagonal(nbr_mask, False)
        fmask = active & bool(falcon_valid) if self.spec.use_falcon else None
        terms = frame_terms(pos, vel, active, self.spec, self.slices,
                            nbr_mask, falcon_pos, falcon_vel, fmask)
        return np.einsum("icd,c->id", terms, self.coeffs)


def _deriv(model, pos, vel, active, fpos, fvel, fvalid):
    return vel, model.accel(pos, vel, active, fpos, fvel, fvalid)


def rk4_step(model, pos, vel, active, dt, fpos, fvel, fvalid):
    k1v, k1a = _deriv(model, pos, vel, active, fpos, fvel, fvalid)
    k2v, k2a = _deriv(model, pos + 0.5 * dt * k1v, vel + 0.5 * dt * k1a,
                      active, fpos, fvel, fvalid)
    k3v, k3a = _deriv(model, pos + 0.5 * dt * k2v, vel + 0.5 * dt * k2a,
                      active, fpos, fvel, fvalid)
    k4v, k4a = _deriv(model, pos + dt * k3v, vel + dt * k3a,
                      active, fpos, fvel, fvalid)
    pos = pos + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    vel = vel + dt / 6.0 * (k1a + 2 * k2a + 2 * k3a + k4a)
    return pos, vel


def first_frames(view, mask):
    first = np.full(view.n_birds, -1, dtype=int)
    for j in range(view.n_birds):
        hit = np.flatnonzero(mask[:, j])
        if hit.size:
            first[j] = int(hit[0])
    return first


def rollout_flight(model, view):
    """每只鸟在自身首个非 holdout 观测帧注入一次，此后闭环积分不再同化。"""
    T, N = view.n_frames, view.n_birds
    pos_obs = np.stack([view.x, view.y], axis=-1)
    init = view.observed & ~view.holdout
    first = first_frames(view, init)
    usable = first >= 0
    if not usable.any():
        raise ValueError(f"flight {view.flight}: no init observations")
    start = int(first[usable].min())
    fpos, fvel, fvalid = hold_falcon(view)
    dt = float(view.dt)

    pred = np.full((T, N, 2), np.nan, dtype=float)
    act = np.zeros((T, N), dtype=bool)
    pos = np.zeros((N, 2), dtype=float)
    vel = np.zeros((N, 2), dtype=float)
    active = np.zeros(N, dtype=bool)

    for k in range(start, T):
        if k > start:
            pos, vel = rk4_step(model, pos, vel, active, dt,
                                fpos[k - 1], fvel[k - 1], bool(fvalid[k - 1]))
        inj = np.flatnonzero(first == k)
        for j in inj:
            pos[j] = pos_obs[k, j]
            vel[j] = velocity_at(view, k, j)
            active[j] = True
        pred[k, active] = pos[active]
        act[k] = active
    return pred, act, first
