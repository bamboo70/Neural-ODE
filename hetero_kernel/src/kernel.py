"""固定基异质交互核：配置、基函数、列布局、单帧特征。

frame_terms 是拟合与 rollout 共用的唯一特征实现；V0/V1/V2 的差别只在这里分支。
"""
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

DESIGNS = ("A1", "B")
VARIANTS = ("V0", "V1", "V2")
BLOCKS = {"V0": ("iso",), "V1": ("par", "perp"), "V2": ("ang",)}


@dataclass(frozen=True)
class PairSpec:
    design: str = "B"
    variant: str = "V0"
    r_pp: float = 10.0
    r_pf: float = 100.0
    n_basis: int = 24
    order: int = 4
    use_self: bool = False
    n_basis_self: int = 8
    v_max: float = 25.0

    def __post_init__(self):
        if self.design not in DESIGNS:
            raise ValueError(f"design must be one of {DESIGNS}, got {self.design}")
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.variant}")
        if self.r_pp <= 0 or self.r_pf <= 0:
            raise ValueError("radii must be positive")
        if self.n_basis < 2:
            raise ValueError("n_basis must be >= 2")
        if self.order < 0:
            raise ValueError("order must be >= 0")
        if self.use_self and self.n_basis_self < 2:
            raise ValueError("n_basis_self must be >= 2")
        if self.v_max <= 0:
            raise ValueError("v_max must be positive")

    @property
    def type_pairs(self):
        """(focal type, neighbour type) 列表。"""
        return (("p", "p"),) if self.design == "A1" else (("p", "p"), ("p", "f"))

    @property
    def use_falcon(self):
        return self.design == "B"

    def to_dict(self):
        return asdict(self)


def make_layout(spec):
    """返回 ({(focal, nbr, block) 或 ("self",): slice}, n_cols)；列顺序唯一。"""
    slices, col = {}, 0
    for focal, nbr in spec.type_pairs:
        for block in BLOCKS[spec.variant]:
            n = spec.n_basis * (spec.order + 1) if block == "ang" else spec.n_basis
            slices[(focal, nbr, block)] = slice(col, col + n)
            col += n
    if spec.use_self:
        slices[("self",)] = slice(col, col + spec.n_basis_self)
        col += spec.n_basis_self
    return slices, col


def n_columns(spec):
    return make_layout(spec)[1]


@lru_cache(maxsize=None)
def _radial(R, L):
    return RadialBasis(R, L)


@lru_cache(maxsize=None)
def _angular(M):
    return AngularBasis(M)


class RadialBasis:
    """均匀节点上的高斯鼓包，支撑 [0, R]。"""

    def __init__(self, R, L):
        self.R = float(R)
        self.L = int(L)
        self.h = self.R / self.L
        self.centers = self.h * np.arange(1, self.L + 1)

    def values(self, r):
        r = np.asarray(r, dtype=float)
        z = (r[..., None] - self.centers) / self.h
        v = np.exp(-0.5 * z * z)
        return np.where(r[..., None] <= self.R, v, 0.0)


class AngularBasis:
    """cos(mθ), m=0..M；用 Chebyshev 递推。"""

    def __init__(self, M):
        self.M = int(M)

    def values(self, cos_t):
        x = np.clip(np.asarray(cos_t, dtype=float), -1.0, 1.0)
        out = [np.ones_like(x)]
        if self.M >= 1:
            out.append(x)
            t_prev, t_cur = np.ones_like(x), x
            for _ in range(2, self.M + 1):
                t_next = 2.0 * x * t_cur - t_prev
                out.append(t_next)
                t_prev, t_cur = t_cur, t_next
        return np.stack(out, axis=-1)


def _unit(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > eps, n, 1.0)


def _pair_parts(pos, vel):
    """返回 dx[i,j], r[i,j], rhat[i,j], u[i,j]=v_j-v_i。"""
    dx = pos[None, :, :] - pos[:, None, :]
    r = np.hypot(dx[..., 0], dx[..., 1])
    ok = r > 1e-12
    rhat = dx / np.where(ok, r, 1.0)[..., None]
    u = vel[None, :, :] - vel[:, None, :]
    return r, rhat, u, ok


def frame_terms(pos, vel, alive, spec, slices, nbr_mask=None,
                falcon_pos=None, falcon_vel=None, falcon_mask=None):
    """单帧每只焦点个体的逐列贡献。

    返回 terms: (N, n_cols, 2)，terms[i, c] 是该列对个体 i 加速度的 2 维贡献。
    邻居归一化 1/N_i 在内部完成；距离截断 r<=R 在此执行。
    """
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    alive = np.asarray(alive, dtype=bool)
    N = pos.shape[0]
    C = max((sl.stop for sl in slices.values()), default=0)
    terms = np.zeros((N, C, 2), dtype=float)
    if N == 0 or C == 0:
        return terms

    if nbr_mask is None:
        nbr_mask = np.outer(alive, alive)
    nbr_mask = np.asarray(nbr_mask, dtype=bool).copy()
    np.fill_diagonal(nbr_mask, False)

    r, rhat, u, ok = _pair_parts(pos, vel)
    mask = nbr_mask & ok & (r <= spec.r_pp)
    inv = np.where(mask.sum(1) > 0, 1.0 / np.maximum(mask.sum(1), 1), 0.0)

    sl = slices.get(("p", "p", BLOCKS[spec.variant][0]))
    if sl is not None:
        _fill_pp_slices(terms, slices, spec, r, rhat, u, mask, inv, vel)

    if spec.use_falcon and falcon_pos is not None and falcon_mask is not None:
        _fill_pf_slices(terms, slices, spec, pos, vel, falcon_pos,
                        falcon_vel, np.asarray(falcon_mask, dtype=bool))

    if spec.use_self:
        _fill_self(terms, slices, spec, pos, vel, alive)
    return terms


def _fill_pp_slices(terms, slices, spec, r, rhat, u, mask, inv, vel):
    r = np.where(mask, r, 0.0)
    rhat = np.where(mask[..., None], rhat, 0.0)
    u = np.where(mask[..., None], u, 0.0)
    basis = _radial(spec.r_pp, spec.n_basis)
    if spec.variant == "V0":
        w = basis.values(r) * (mask * inv[:, None])[..., None]
        terms[:, slices[("p", "p", "iso")], :] = np.einsum("ijl,ijd->ild", w, u)
    elif spec.variant == "V1":
        that = np.stack([-rhat[..., 1], rhat[..., 0]], axis=-1)
        w = basis.values(r) * (mask * inv[:, None])[..., None]
        upar = (u * rhat).sum(-1)
        uperp = (u * that).sum(-1)
        terms[:, slices[("p", "p", "par")], :] = np.einsum(
            "ijl,ij,ijd->ild", w, upar, rhat)
        terms[:, slices[("p", "p", "perp")], :] = np.einsum(
            "ijl,ij,ijd->ild", w, uperp, that)
    else:
        M = spec.order
        B = basis.values(r)                                    # (N,N,L)
        vhat = _unit(vel)                                      # (N,2)
        cos_t = (rhat * vhat[:, None, :]).sum(-1)              # (N,N)
        cos_t = np.where(mask, cos_t, 0.0)
        H = _angular(M).values(cos_t)                          # (N,N,M+1)
        w = (B[..., :, None] * H[..., None, :]) * \
            (mask * inv[:, None])[..., None, None]             # (N,N,L,M+1)
        contrib = np.einsum("ijlm,ijd->ilmd", w, u)
        terms[:, slices[("p", "p", "ang")], :] = \
            contrib.reshape(len(terms), spec.n_basis * (M + 1), 2)


def _fill_pf_slices(terms, slices, spec, pos, vel, fpos, fvel, fmask):
    fp = np.asarray(fpos, dtype=float)[None, :] - pos
    r = np.linalg.norm(fp, axis=-1)
    ok = r > 1e-12
    rhat = fp / np.where(ok, r, 1.0)[..., None]
    u = np.asarray(fvel, dtype=float)[None, :] - vel
    mask = np.asarray(fmask, dtype=bool) & ok & (r <= spec.r_pf)
    r = np.where(mask, r, 0.0)
    rhat = np.where(mask[:, None], rhat, 0.0)
    u = np.where(mask[:, None], u, 0.0)
    inv = mask.astype(float)                                   # N_i^(f) = 1
    basis = _radial(spec.r_pf, spec.n_basis)
    if spec.variant == "V0":
        w = basis.values(r) * mask[:, None]
        terms[:, slices[("p", "f", "iso")], :] = np.einsum("il,id->ild", w, u)
    elif spec.variant == "V1":
        that = np.stack([-rhat[:, 1], rhat[:, 0]], axis=-1)
        w = basis.values(r) * mask[:, None]
        upar = (u * rhat).sum(-1)
        uperp = (u * that).sum(-1)
        terms[:, slices[("p", "f", "par")], :] = \
            np.einsum("il,i,id->ild", w, upar, rhat)
        terms[:, slices[("p", "f", "perp")], :] = \
            np.einsum("il,i,id->ild", w, uperp, that)
    else:
        M = spec.order
        B = basis.values(r)                                    # (N,L)
        vhat = _unit(vel)
        cos_t = (rhat * vhat).sum(-1)                          # (N,)
        cos_t = np.where(mask, cos_t, 0.0)
        H = _angular(M).values(cos_t)                          # (N,M+1)
        w = (B[:, :, None] * H[:, None, :]) * mask[:, None, None]
        contrib = np.einsum("ilm,id->ilmd", w, u)              # (N,L,M+1,2)
        terms[:, slices[("p", "f", "ang")], :] = \
            contrib.reshape(len(terms), spec.n_basis * (M + 1), 2)


def _fill_self(terms, slices, spec, pos, vel, alive):
    """自项：特征 psi_l(|v_i|) * v_i，沿本鸽速度方向，只改速率不改方向。"""
    ok = alive & np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
    speed = np.where(ok, np.linalg.norm(vel, axis=-1), 0.0)
    v = np.where(ok[:, None], vel, 0.0)
    basis = _radial(spec.v_max, spec.n_basis_self)
    w = basis.values(speed) * ok[:, None]
    terms[:, slices[("self",)], :] = np.einsum("il,id->ild", w, v)
