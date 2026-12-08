"""轨迹 -> 法方程，以及岭回归/平滑罚求解。拟合口径集中在这里。"""
from collections import deque

import numpy as np

from hetero_kernel.src.kernel import frame_terms, make_layout, n_columns


def _dist(pos):
    d = pos[None, :, :] - pos[:, None, :]
    return np.hypot(d[..., 0], d[..., 1])


def flight_arrays(view):
    pos = np.stack([view.x, view.y], axis=-1).astype(float)
    vel = np.stack([view.vx, view.vy], axis=-1).astype(float)
    ok = (view.observed & ~view.holdout
          & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1))
    fpos = np.stack([view.falcon_x, view.falcon_y], axis=-1).astype(float)
    fvel = np.stack([view.falcon_vx, view.falcon_vy], axis=-1).astype(float)
    fvalid = view.falcon_valid & np.isfinite(fpos).all(-1) & np.isfinite(fvel).all(-1)
    return pos, vel, ok, fpos, fvel, fvalid


def data_stats(views, stride=10):
    pp, ff = [], []
    for view in views:
        pos, _, ok, fpos, _, fvalid = flight_arrays(view)
        for m in range(0, view.n_frames, stride):
            idx = np.flatnonzero(ok[m])
            if idx.size >= 2:
                p = pos[m, idx]
                r = _dist(p)
                pp.append(r[np.triu_indices(idx.size, k=1)])
            if fvalid[m]:
                d = np.linalg.norm(fpos[m][None, :] - pos[m], axis=-1)
                ff.append(d[ok[m]])
    pp = np.concatenate(pp) if pp else np.zeros(0)
    ff = np.concatenate(ff) if ff else np.zeros(0)
    out = {"n_flights": len(views), "pp_pairs": int(pp.size),
           "falcon_frames": int(ff.size)}
    for name, arr in (("pp", pp), ("falcon", ff)):
        if arr.size:
            out[name] = {q: float(np.percentile(arr, q))
                         for q in (50, 90, 95, 99)}
            out[name]["max"] = float(arr.max())
        else:
            out[name] = {}
    return out


def auto_radii(stats):
    """数据分位给初值，再由命令行覆盖。"""
    pp = stats.get("pp", {})
    ff = stats.get("falcon", {})
    r_pp = float(np.clip(pp.get(95, 10.0), 4.0, 15.0))
    r_pf = float(np.clip(ff.get(95, 100.0), 20.0, 100.0))
    return r_pp, r_pf


def _frame_terms(pos, vel, ok, spec, slices, fpos, fvel, fvalid):
    """一帧的特征与邻居计数；邻居集合逐帧 pairwise-complete。"""
    r = _dist(pos)
    mask = np.outer(ok, ok) & (r <= spec.r_pp)
    np.fill_diagonal(mask, False)
    fmask, fp, fv = None, None, None
    if spec.use_falcon and fvalid:
        rf = np.linalg.norm(fpos[None, :] - pos, axis=-1)
        fmask = ok & (rf <= spec.r_pf)
        fp, fv = fpos, fvel
    terms = frame_terms(pos, vel, ok, spec, slices, mask, fp, fv, fmask)
    cnt_pp = mask.sum(1).astype(float)
    cnt_pf = fmask.sum(1).astype(float) if fmask is not None \
        else np.zeros_like(cnt_pp)
    return terms, cnt_pp, cnt_pf


def accumulate(views, spec, steps=1, verbose=True):
    """K 步梯形积分窗口装配法方程（流式，不存全轨迹特征）。

    窗口 [m, m+K] 的焦点鸽必须全程有观测；特征为
    0.5 dt (g_m + g_{m+K}) + dt sum_{n=m+1}^{m+K-1} g_n，
    目标为 v_{m+K} - v_m。每飞行先除以本飞行窗口行数再对飞行平均。
    """
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be >= 1")
    slices, C = make_layout(spec)
    G = np.zeros((C, C), dtype=float)
    h = np.zeros(C, dtype=float)
    per_flight, n_used = [], 0

    for view in views:
        pos, vel, ok, fpos, fvel, fvalid = flight_arrays(view)
        T = view.n_frames
        dt = float(view.dt)
        rec = {"flight": int(view.flight), "condition": view.condition,
               "rows": 0, "pairs": 0, "pf_pairs": 0}
        if T < steps + 1:
            per_flight.append(rec)
            if verbose:
                print(f"  flight {view.flight:3d} {view.condition} "
                      f"rows=0 (too short)", flush=True)
            continue

        def term_at(n):
            return _frame_terms(pos[n], vel[n], ok[n], spec, slices,
                                fpos[n], fvel[n], bool(fvalid[n]))

        buf = deque((term_at(n) for n in range(steps + 1)), maxlen=steps + 1)
        Gf = np.zeros((C, C), dtype=float)
        hf = np.zeros(C, dtype=float)
        n_rows = n_pairs = pf_pairs = 0

        for m in range(T - steps):
            t0, pp0, pf0 = buf[0]
            X = 0.5 * dt * (t0 + buf[-1][0])
            for j in range(1, steps):
                X += dt * buf[j][0]
            cnt = sum((buf[j][1] + buf[j][2]) for j in range(steps + 1))

            valid = ok[m:m + steps + 1].all(0)
            sel = np.flatnonzero(valid & (cnt > 0))
            if sel.size:
                Y = vel[m + steps] - vel[m]
                r0, r1 = X[sel, :, 0], X[sel, :, 1]
                Gf += r0.T @ r0 + r1.T @ r1
                hf += r0.T @ Y[sel, 0] + r1.T @ Y[sel, 1]
                n_rows += int(sel.size)
                n_pairs += int(pp0[sel].sum())
                pf_pairs += int(pf0[sel].sum())
            if m + steps + 1 < T:
                buf.append(term_at(m + steps + 1))

        if n_rows:
            G += Gf / n_rows
            h += hf / n_rows
            n_used += 1
        rec.update(rows=n_rows, pairs=n_pairs, pf_pairs=pf_pairs)
        per_flight.append(rec)
        if verbose:
            print(f"  flight {view.flight:3d} {view.condition} "
                  f"rows={n_rows} pairs={n_pairs} pf={pf_pairs}", flush=True)

    if n_used:
        G /= n_used
        h /= n_used
    return G, h, {"n_flights_used": n_used, "columns": C, "steps": steps,
                  "rows": int(sum(p["rows"] for p in per_flight)),
                  "per_flight": per_flight}


def second_difference(L):
    """长度为 L 的序列上的二阶差分算子 D2，形状 (L-2, L)。"""
    D = np.zeros((max(L - 2, 0), L), dtype=float)
    for i in range(L - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def smooth_penalty(spec, slices, self_factor=1.0):
    """按块组装 mu * D2^T D2；V2 的每个角度阶各一条径向序列。"""
    P = np.zeros((n_columns(spec), n_columns(spec)), dtype=float)
    for key, sl in slices.items():
        if key == ("self",):
            seqs, scale = [(sl.start, 1, spec.n_basis_self)], self_factor
        elif key[2] == "ang":
            seqs = [(sl.start + m, spec.order + 1, spec.n_basis)
                    for m in range(spec.order + 1)]
            scale = 1.0
        else:
            seqs, scale = [(sl.start, 1, spec.n_basis)], 1.0
        for start, stride, L in seqs:
            D = second_difference(L)
            if D.shape[0] == 0:
                continue
            idx = start + stride * np.arange(L)
            P[np.ix_(idx, idx)] += scale * (D.T @ D)
    return P


def lambda_vector(spec, slices, lam, pf_factor=1.0, self_factor=1.0):
    vec = np.full(n_columns(spec), float(lam))
    for key, sl in slices.items():
        if key == ("self",):
            if self_factor != 1.0:
                vec[sl] = float(lam) * float(self_factor)
        elif key[1] == "f" and pf_factor != 1.0:
            vec[sl] = float(lam) * float(pf_factor)
    return vec


def _system(G, lam_vec, P=None, mu=0.0):
    A = G.copy()
    A.flat[:: G.shape[0] + 1] += np.asarray(lam_vec, dtype=float)
    if P is not None and mu:
        A += float(mu) * P
    return A


def solve_ridge(G, h, lam_vec, P=None, mu=0.0):
    A = _system(G, lam_vec, P, mu)
    try:
        return np.linalg.solve(A, h)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, h, rcond=None)[0]


def condition_number(G, lam_vec, P=None, mu=0.0):
    return float(np.linalg.cond(_system(G, lam_vec, P, mu)))
