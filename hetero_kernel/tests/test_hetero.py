"""契约测试：无 pytest 依赖，python -m unittest 可跑。"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from common.flights import FlightView
from hetero_kernel.src.design import accumulate, smooth_penalty
from hetero_kernel.src.kernel import (PairSpec, RadialBasis, frame_terms,
                                      make_layout)
from hetero_kernel.src.model import KernelModel, rollout_flight


def make_view(x, y, vx, vy, falcon=None, condition="c", dt=0.2):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    vx = np.asarray(vx, float)
    vy = np.asarray(vy, float)
    T, N = x.shape
    valid = np.isfinite(x) & np.isfinite(y)
    if falcon is None:
        falcon = np.zeros((T, 2))
        fvalid = np.zeros(T, bool)
    else:
        falcon = np.asarray(falcon, float)
        fvalid = np.isfinite(falcon).all(-1)
    return FlightView(
        flight=1, condition=condition, t=dt * np.arange(T),
        x=x, y=y, vx=vx, vy=vy,
        valid=valid, filled=np.zeros_like(valid),
        observed=valid, holdout=np.zeros_like(valid),
        pigeon_ids=np.arange(N), falcon_valid=fvalid,
        falcon_x=falcon[:, 0], falcon_y=falcon[:, 1],
        falcon_vx=np.zeros(T), falcon_vy=np.zeros(T),
        falcon_h=np.zeros(T), falcon_vh=np.zeros(T),
        pred_dist=np.full((T, N), np.nan), pred_rate=np.full((T, N), np.nan),
        dt=dt)


class FeatureTests(unittest.TestCase):
    def test_v0_bruteforce(self):
        rng = np.random.default_rng(0)
        pos = rng.normal(scale=1.5, size=(4, 2))
        vel = rng.normal(scale=2.0, size=(4, 2))
        spec = PairSpec("A1", "V0", r_pp=4.0, n_basis=3)
        slices, C = make_layout(spec)
        alive = np.ones(4, bool)
        terms = frame_terms(pos, vel, alive, spec, slices)
        basis = RadialBasis(4.0, 3)
        ref = np.zeros((4, C, 2))
        for i in range(4):
            js = [j for j in range(4) if j != i
                  and np.linalg.norm(pos[j] - pos[i]) <= 4.0]
            if not js:
                continue
            for l in range(3):
                acc = np.zeros(2)
                for j in js:
                    r = np.linalg.norm(pos[j] - pos[i])
                    acc += basis.values(r)[l] * (vel[j] - vel[i])
                ref[i, l] = acc / len(js)
        np.testing.assert_allclose(terms, ref, atol=1e-12)

    def test_v0_equals_v1(self):
        rng = np.random.default_rng(1)
        pos = rng.normal(scale=1.5, size=(5, 2))
        vel = rng.normal(scale=2.0, size=(5, 2))
        fp = np.array([3.0, 1.0])
        fv = np.array([1.0, -2.0])
        s0 = PairSpec("B", "V0", r_pp=5.0, r_pf=50.0, n_basis=4)
        s1 = PairSpec("B", "V1", r_pp=5.0, r_pf=50.0, n_basis=4)
        sl0, n0 = make_layout(s0)
        sl1, n1 = make_layout(s1)
        c0 = rng.normal(size=n0)
        c1 = np.zeros(n1)
        for pair in (("p", "p"), ("p", "f")):
            c1[sl1[pair + ("par",)]] = c0[sl0[pair + ("iso",)]]
            c1[sl1[pair + ("perp",)]] = c0[sl0[pair + ("iso",)]]
        alive = np.ones(5, bool)
        a0 = KernelModel(c0, s0).accel(pos, vel, alive, fp, fv, True)
        a1 = KernelModel(c1, s1).accel(pos, vel, alive, fp, fv, True)
        np.testing.assert_allclose(a0, a1, atol=1e-12)

    def test_v2_order0_equals_v0(self):
        rng = np.random.default_rng(2)
        pos = rng.normal(scale=1.0, size=(4, 2))
        vel = rng.normal(scale=1.5, size=(4, 2))
        s0 = PairSpec("A1", "V0", r_pp=5.0, n_basis=3)
        s2 = PairSpec("A1", "V2", r_pp=5.0, n_basis=3, order=0)
        sl0, n0 = make_layout(s0)
        sl2, n2 = make_layout(s2)
        c0 = rng.normal(size=n0)
        c2 = c0.copy()
        alive = np.ones(4, bool)
        a0 = KernelModel(c0, s0).accel(pos, vel, alive)
        a2 = KernelModel(c2, s2).accel(pos, vel, alive)
        np.testing.assert_allclose(a0, a2, atol=1e-12)

    def test_self_bruteforce(self):
        rng = np.random.default_rng(4)
        pos = rng.normal(scale=1.0, size=(4, 2))
        vel = rng.normal(scale=3.0, size=(4, 2))
        spec = PairSpec("A1", "V0", r_pp=5.0, n_basis=3, use_self=True,
                        n_basis_self=4, v_max=10.0)
        slices, _ = make_layout(spec)
        alive = np.ones(4, bool)
        terms = frame_terms(pos, vel, alive, spec, slices)
        basis = RadialBasis(10.0, 4)
        ref = np.zeros((4, 4, 2))
        for i in range(4):
            s = np.linalg.norm(vel[i])
            for l in range(4):
                ref[i, l] = basis.values(s)[l] * vel[i]
        np.testing.assert_allclose(terms[:, slices[("self",)], :], ref,
                                   atol=1e-12)

    def test_zero_self_equals_v0(self):
        rng = np.random.default_rng(5)
        pos = rng.normal(scale=1.0, size=(4, 2))
        vel = rng.normal(scale=2.0, size=(4, 2))
        s0 = PairSpec("A1", "V0", r_pp=5.0, n_basis=3)
        s1 = PairSpec("A1", "V0", r_pp=5.0, n_basis=3, use_self=True,
                      n_basis_self=3, v_max=10.0)
        sl0, n0 = make_layout(s0)
        sl1, n1 = make_layout(s1)
        c0 = rng.normal(size=n0)
        c1 = np.zeros(n1)
        c1[sl1[("p", "p", "iso")]] = c0[sl0[("p", "p", "iso")]]
        alive = np.ones(4, bool)
        a0 = KernelModel(c0, s0).accel(pos, vel, alive)
        a1 = KernelModel(c1, s1).accel(pos, vel, alive)
        np.testing.assert_allclose(a0, a1, atol=1e-12)

    def test_masked_missing_stays_finite(self):
        rng = np.random.default_rng(3)
        pos = rng.normal(scale=1.0, size=(5, 2))
        vel = rng.normal(scale=1.0, size=(5, 2))
        pos[3] = np.nan
        vel[3] = np.nan
        alive = np.ones(5, bool)
        fp = np.array([2.0, 1.0])
        fv = np.array([0.5, 0.0])
        for spec in (PairSpec("A1", "V0", r_pp=5.0, n_basis=3),
                     PairSpec("A1", "V0", r_pp=5.0, n_basis=3, use_self=True,
                              n_basis_self=3, v_max=10.0),
                     PairSpec("A1", "V2", r_pp=5.0, n_basis=3, order=2),
                     PairSpec("B", "V2", r_pp=5.0, r_pf=50.0,
                              n_basis=3, order=2, use_self=True,
                              n_basis_self=3, v_max=10.0)):
            slices, _ = make_layout(spec)
            use_f = spec.use_falcon
            terms = frame_terms(pos, vel, alive, spec, slices,
                                falcon_pos=fp if use_f else None,
                                falcon_vel=fv if use_f else None,
                                falcon_mask=alive if use_f else None)
            self.assertTrue(np.isfinite(terms).all(), spec)


class DesignTests(unittest.TestCase):
    def test_pairwise_complete_rows(self):
        T, N = 3, 4
        x = np.zeros((T, N))
        y = np.zeros((T, N))
        vx = np.zeros((T, N))
        vy = np.zeros((T, N))
        for j in range(N):
            x[:, j] = np.array([0.0, 1.0, 2.0]) + 0.5 * j
            y[:, j] = 0.2 * j
            vx[:, j] = 1.0
        x[1, 3] = np.nan
        y[1, 3] = np.nan
        view = make_view(x, y, vx, vy)
        spec = PairSpec("A1", "V0", r_pp=5.0, n_basis=3)
        _, _, acc = accumulate([view], spec, verbose=False)
        self.assertEqual(acc["rows"], 6)
        self.assertEqual(acc["per_flight"][0]["pairs"], 15)

    def test_kstep_trapezoid_aggregation(self):
        T, N, dt, K = 5, 2, 0.2, 3
        rng = np.random.default_rng(6)
        x = rng.normal(size=(T, N))
        y = rng.normal(size=(T, N))
        vx = rng.normal(size=(T, N))
        vy = rng.normal(size=(T, N))
        view = make_view(x, y, vx, vy, dt=dt)
        spec = PairSpec("A1", "V0", r_pp=100.0, n_basis=2, use_self=True,
                        n_basis_self=2, v_max=50.0)
        slices, C = make_layout(spec)
        G, h, _ = accumulate([view], spec, steps=K, verbose=False)

        pos = np.stack([x, y], axis=-1)
        vel = np.stack([vx, vy], axis=-1)
        ok = np.ones((T, N), bool)
        terms = np.stack([frame_terms(pos[n], vel[n], ok[n], spec, slices)
                          for n in range(T)])
        Gf = np.zeros((C, C))
        hf = np.zeros(C)
        for m in range(T - K):
            X = 0.5 * dt * (terms[m] + terms[m + K])
            for j in range(1, K):
                X = X + dt * terms[m + j]
            Y = vel[m + K] - vel[m]
            Gf += X[:, :, 0].T @ X[:, :, 0] + X[:, :, 1].T @ X[:, :, 1]
            hf += X[:, :, 0].T @ Y[:, 0] + X[:, :, 1].T @ Y[:, 1]
        n_rows = (T - K) * N
        np.testing.assert_allclose(G, Gf / n_rows, atol=1e-12)
        np.testing.assert_allclose(h, hf / n_rows, atol=1e-12)

    def test_smooth_penalty_linear_null(self):
        spec = PairSpec("A1", "V2", r_pp=10.0, n_basis=5, order=2,
                        use_self=True, n_basis_self=4)
        slices, C = make_layout(spec)
        P = smooth_penalty(spec, slices, self_factor=1.0)
        c = np.zeros(C)
        M = spec.order
        sl = slices[("p", "p", "ang")]
        for m in range(M + 1):
            for l in range(spec.n_basis):
                c[sl.start + l * (M + 1) + m] = 3.0 * l + 0.5 * m
        c[slices[("self",)]] = np.arange(spec.n_basis_self, dtype=float)
        self.assertLess(float(np.abs(P @ c).max()), 1e-10)
        c[sl.start + 2 * (M + 1)] += 1.0
        self.assertGreater(float(np.abs(P @ c).max()), 1e-3)


class RolloutTests(unittest.TestCase):
    def test_zero_coeff_is_constant_velocity(self):
        T, N = 5, 3
        dt = 0.2
        v = np.array([2.0, -1.0])
        x = np.zeros((T, N))
        y = np.zeros((T, N))
        for j in range(N):
            x[:, j] = 1.0 * j + v[0] * dt * np.arange(T)
            y[:, j] = 0.5 * j + v[1] * dt * np.arange(T)
        vx = np.full((T, N), v[0])
        vy = np.full((T, N), v[1])
        view = make_view(x, y, vx, vy)
        spec = PairSpec("A1", "V0", r_pp=5.0, n_basis=3, use_self=True,
                        n_basis_self=3, v_max=10.0)
        coeff = np.zeros(make_layout(spec)[1])
        pred, active, first = rollout_flight(KernelModel(coeff, spec), view)
        self.assertTrue(active.all())
        np.testing.assert_allclose(pred[:, :, 0], x, atol=1e-9)
        np.testing.assert_allclose(pred[:, :, 1], y, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
