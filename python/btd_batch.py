# %%
from dataclasses import dataclass
from functools import lru_cache
import functools
import time
import numpy as np
import torch as th
import btd
import utils as utils
import math
from typing import Dict, Iterable, Sequence, Tuple, List
from string import ascii_lowercase, ascii_uppercase
import gc

_LETTERS = ascii_lowercase + ascii_uppercase  # 52 symbols total


def vprint(verbose: bool, *args, **kwargs):
    if verbose:
        print(*args, **kwargs)


# -----------------------------
# small utilities
# -----------------------------
def _to_pos_feature(ndim: int, modes: Iterable[int], batch_dims: int) -> Tuple[int, ...]:
    """
    Convert feature-relative axes (0..D-1 where D = ndim - batch_dims) to absolute axes
    by offsetting with batch_dims. Supports negative feature indices.
    """
    D = ndim - batch_dims
    out = []
    for m in modes:
        mi = m if m >= 0 else D + m
        if mi < 0 or mi >= D:
            raise IndexError(
                f"Feature axis {m} out of range for D={D} (ndim={ndim}, batch_dims={batch_dims})"
            )
        out.append(batch_dims + mi)
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate contraction axes after offset: {out}")
    return tuple(out)


def _broadcast_batch_shape(s1: Sequence[int], s2: Sequence[int]) -> Tuple[int, ...]:
    """Broadcast rule for batch shapes (like PyTorch)."""
    out: List[int] = []
    L = max(len(s1), len(s2))
    for i in range(L):
        a = s1[-1 - i] if i < len(s1) else 1
        b = s2[-1 - i] if i < len(s2) else 1
        if a == 1:
            out.append(b)
        elif b == 1:
            out.append(a)
        elif a == b:
            out.append(a)
        else:
            raise RuntimeError(f"Cannot broadcast batch dims: {s1} vs {s2}")
    return tuple(reversed(out))


def _expand_batch_to(
    x: th.Tensor, target_batch: Sequence[int], feat_ndim: int
) -> th.Tensor:
    """Expand x so its leading (batch) dims match target_batch, keeping last feat_ndim intact."""
    batch = x.shape[:-feat_ndim] if feat_ndim > 0 else x.shape
    feats = x.shape[-feat_ndim:] if feat_ndim > 0 else ()
    pad = len(target_batch) - len(batch)
    if pad < 0:
        # x already has more batch dims; broadcasting may still work if those leading dims are 1
        pad = 0
    shape = (1,) * pad + tuple(batch) + tuple(feats)
    return x.reshape(shape).expand(*target_batch, *feats)


# -----------------------------
# INNER PRODUCT
# -----------------------------


def inner_product(
    x: th.Tensor,
    y: th.Tensor,
    dims_x: Iterable[int],
    dims_y: Iterable[int],
    batch_dims: int = 0,
) -> th.Tensor:
    """
    General inner product between x and y contracting x[dims_x] with y[dims_y].
    Keeps all non-contracted dims (x first, then y), with broadcasting allowed on
    any *remaining* dimensions that align.
    """
    ax = _to_pos_feature(x.ndim, tuple(dims_x), batch_dims)
    ay = _to_pos_feature(y.ndim, tuple(dims_y), batch_dims)
    if len(ax) != len(ay):
        raise ValueError("dims_x and dims_y must have the same length")
    return th.tensordot(x, y, dims=(ax, ay))


def inner_lastk(x: th.Tensor, y: th.Tensor, k: int) -> th.Tensor:
    """
    Inner product over the last k dims of x and last k dims of y.
    Broadcasts leading (batch) dims.
    """
    if k < 0 or k > x.ndim or k > y.ndim:
        raise ValueError("invalid k for inner_lastk")
    if k == 0:
        return x * y  # elementwise with broadcast
    return th.tensordot(
        x, y, dims=(tuple(range(x.ndim - k, x.ndim)), tuple(range(y.ndim - k, y.ndim)))
    )


# -----------------------------
# OUTER PRODUCT (batch-aware)
# -----------------------------


def outer_product_batched(
    x: th.Tensor, y: th.Tensor, x_feat_ndim: int, y_feat_ndim: int
) -> th.Tensor:
    """
    Outer product over the *feature* dims of x and y, preserving/broadcasting
    leading *batch* dims.

    x: (..., *Ax) where Ax has length x_feat_ndim
    y: (..., *By) where By has length y_feat_ndim
    result: broadcast_batch + Ax + By
    """
    if x_feat_ndim < 0 or y_feat_ndim < 0:
        raise ValueError("feature ndims must be >= 0")
    Ax = tuple(x.shape[-x_feat_ndim:] if x_feat_ndim else ())
    Bx = tuple(x.shape[:-x_feat_ndim] if x_feat_ndim else x.shape)
    Ay = tuple(y.shape[-y_feat_ndim:] if y_feat_ndim else ())
    By = tuple(y.shape[:-y_feat_ndim] if y_feat_ndim else y.shape)

    batch = _broadcast_batch_shape(Bx, By)
    x_exp = _expand_batch_to(x, batch, x_feat_ndim)
    y_exp = _expand_batch_to(y, batch, y_feat_ndim)

    aN = 1 if len(Ax) == 0 else math.prod(Ax)
    bN = 1 if len(Ay) == 0 else math.prod(Ay)
    x_flat = x_exp.reshape(*batch, aN)
    y_flat = y_exp.reshape(*batch, bN)
    out = th.einsum("...i,...j->...ij", x_flat, y_flat)
    return out.reshape(*batch, *Ax, *Ay)


# -----------------------------
# CONTRACTED PRODUCT (general)
# -----------------------------


@lru_cache(None)
def _get_contracted_eq(
    D: int,
    modes_a: list[int],
    modes_b: list[int],
) -> str:
    a_symb = list(_LETTERS[:D])
    b_symb = list(_LETTERS[D : D + D])

    for ia, ib in zip(modes_a, modes_b):
        b_symb[ib] = a_symb[ia]

    A_sub = "..." + "".join(a_symb)
    B_sub = "..." + "".join(b_symb)

    # out symbols are all non-contracted symbols in order
    out_symb = [a_symb[i] for i in range(len(a_symb)) if i not in modes_a]
    out_symb += [b_symb[i] for i in range(len(b_symb)) if i not in modes_b]

    out_sub = "..." + "".join(out_symb)
    return A_sub + "," + B_sub + "->" + out_sub


def contracted_product(
    A: th.Tensor,
    B: th.Tensor,
    modes_a: list[int],
    modes_b: list[int],
    batch_dims: int = 0,
) -> th.Tensor:
    """
    General contraction A x_{modes_a=modes_b} B.
    Leading batch dims can be present on either side and must be broadcastable
    among the *remaining* (non-contracted) dims if mixing.
    """
    a_symb = list(_LETTERS[: A.ndim - batch_dims])
    b_symb = list(
        _LETTERS[A.ndim - batch_dims : A.ndim - batch_dims + B.ndim - batch_dims]
    )

    for ia, ib in zip(modes_a, modes_b):
        b_symb[ib] = a_symb[ia]

    A_sub = "..." + "".join(a_symb)
    B_sub = "..." + "".join(b_symb)

    # out symbols are all non-contracted symbols in order
    out_symb = [a_symb[i] for i in range(len(a_symb)) if i not in modes_a]
    out_symb += [b_symb[i] for i in range(len(b_symb)) if i not in modes_b]

    out_sub = "..." + "".join(out_symb)
    eq = A_sub + "," + B_sub + "->" + out_sub

    return th.einsum(eq, A, B)


@lru_cache(None)
def get_contracted_product(
    D: int,
    modes_a: tuple[int, ...],
    modes_b: tuple[int, ...],
    compiled: bool = True,
):
    eq = _get_contracted_eq(D, modes_a, modes_b)

    def _fn(A: th.Tensor, B: th.Tensor):
        return th.einsum(eq, A, B)

    if not compiled:
        return _fn
    return th.compile(_fn, fullgraph=True)


# -----------------------------
# MODE-n PRODUCT (batch-aware)
# -----------------------------


@lru_cache(None)
def _get_multimode_eq(D: int, modes: tuple[int, ...]) -> str:
    """Precompute the einsum equation for contracting 'modes' with new k-dims."""
    L = len(modes)  # number of contractions
    feat_syms = list(_LETTERS[:D])  # labels for X's feature dims
    new_syms = list(_LETTERS[D : D + L])  # labels for new k-dims
    X_sub = "..." + "".join(feat_syms)
    A_subs = tuple("..." + feat_syms[d] + new_syms[j] for j, d in enumerate(modes))
    # replace labels at positions in 'modes' by new labels, immutably
    rep = {d: new_syms[j] for j, d in enumerate(modes)}
    out = "..." + "".join(rep.get(i, feat_syms[i]) for i in range(D))
    return ",".join((X_sub, *A_subs)) + "->" + out


def mode_product(
    X: th.Tensor,
    A: th.Tensor,
    mode: int,
    batch_dims: int = 0,
) -> th.Tensor:
    """
    Mode-n product: contract X along its dim=mode with A[..., n, k],
    returning a tensor where that mode is replaced by k.
    Works with arbitrary leading batch dims (ellipsis) that broadcast.

    X: (..., n0, n1, ..., n{D-1})
    A: (..., n{mode}, k)
    out: (..., n0, ..., n{mode-1}, k, n{mode+1}, ..., n{D-1})
    """
    D = X.ndim - batch_dims  # number of feature dims
    feat_syms = list(_LETTERS[:D])  # labels for X's feature dims
    new_sym = _LETTERS[D]  # label for new k-dim
    X_sub = "..." + "".join(feat_syms)
    A_sub = "..." + feat_syms[mode] + new_sym
    out_syms = feat_syms[:]
    out_syms[mode] = new_sym
    out_sub = "..." + "".join(out_syms)
    eq = X_sub + "," + A_sub + "->" + out_sub
    return th.einsum(eq, X, A)


@th.inference_mode()
def multi_mode_product(
    X: th.Tensor,
    A_list: list[th.Tensor],
    modes: tuple[int],
    batch_dims: int = 0,
) -> th.Tensor:
    """
    Contracts X over the given feature modes with A_list, each shaped (..., n_mode, k_mode),
    replacing those modes by their k_mode dims. Leading batch dims are handled via '...'.

    Example:
        X: (M,R,n0,n1,n2)
        A_list: [A0(M,R,n0,k0), A1(M,R,n1,k1)]
        modes:  [0, 1]
        batch_dims: 2  # (M,R) are batch dims
        -> (M,R,k0,k1,n2)  (order preserved; only specified modes are replaced)
    """
    # if len(A_list) != len(modes):
    #     raise ValueError("A_list and modes must have same length")
    # if len(set(modes)) != len(modes):
    #     raise ValueError("modes must be unique")

    D = X.ndim - batch_dims  # number of feature dims
    L = len(modes)  # number of contractions
    # if D + L > len(_LETTERS):
    #     raise ValueError(f"einsum index budget exceeded: need {D+L} letters (max 52)")

    feat_syms = list(_LETTERS[:D])  # labels for X's feature dims
    new_syms = list(_LETTERS[D : D + L])  # labels for new k-dims

    X_sub = "..." + "".join(feat_syms)
    A_subs = [""] * L
    for j, d in enumerate(modes):
        A_subs[j] = "..." + feat_syms[d] + new_syms[j]

    out_labels = feat_syms[:]  # start with original feature labels
    for j, d in enumerate(modes):
        out_labels[d] = new_syms[j]  # replace selected modes by k-labels
    out_sub = "..." + "".join(out_labels)

    eq = ",".join([X_sub] + A_subs) + "->" + out_sub
    return th.einsum(eq, X, *[A_list[i] for i in modes])


@functools.lru_cache(maxsize=None)
def get_multimode_product(D: int, modes: tuple[int, ...], compiled: bool = True):
    eq = _get_multimode_eq(D, modes)

    def _fn(X: th.Tensor, *A_list: th.Tensor):
        return th.einsum(eq, X, *A_list)

    if not compiled:
        return _fn
    return th.compile(_fn, fullgraph=True)


@functools.lru_cache(maxsize=None)
def get_factor_direction_diag(
    M: int,
    R: int,
    rloc_mask: th.Tensor,  # (R,) bool, constant
    rsh_mask: th.Tensor,  # (R,) bool, constant
    *,
    compiled: bool = True,
):
    rloc_mask = rloc_mask.to(th.bool).detach().clone()
    rsh_mask = rsh_mask.to(th.bool).detach().clone()

    rloc_full = rloc_mask.view(1, R, 1, 1)
    rsh_full = rsh_mask.view(1, R, 1, 1)
    rsh_row = rsh_mask.view(R, 1)
    rsh_col = rsh_mask.view(R, 1)

    def kernel(
        Phi_d: th.Tensor,
        e: th.Tensor,
        row_m2_local: th.Tensor,
        col_m2_local: th.Tensor,
        row_m2_shared: th.Tensor,
        col_m2_shared: th.Tensor,
        fac_lr: float,
        rho: float,
        beta: float,
        eps: float,
    ):
        Phi2 = Phi_d * Phi_d
        row_pow = Phi2.sum(dim=-1)
        col_pow = Phi2.sum(dim=-2)

        row_m2_local.mul_(rho).add_((1 - rho) * row_pow)
        col_m2_local.mul_(rho).add_((1 - rho) * col_pow)

        row_sum = row_pow.sum(dim=0)
        col_sum = col_pow.sum(dim=0)

        row_shared_new = rho * row_m2_shared + (1 - rho) * row_sum / M
        col_shared_new = rho * col_m2_shared + (1 - rho) * col_sum / M
        row_m2_shared.copy_(th.where(rsh_row, row_shared_new, row_m2_shared))
        col_m2_shared.copy_(th.where(rsh_col, col_shared_new, col_m2_shared))

        row_eff = row_m2_local * rloc_mask.view(1, R, 1).to(
            row_m2_local.dtype
        ) + row_m2_shared.unsqueeze(0) * rsh_mask.view(1, R, 1).to(row_m2_local.dtype)
        col_eff = col_m2_local * rloc_mask.view(1, R, 1).to(
            col_m2_local.dtype
        ) + col_m2_shared.unsqueeze(0) * rsh_mask.view(1, R, 1).to(col_m2_local.dtype)

        Phi_cond = (Phi_d / (row_eff.add(eps).unsqueeze(-1))) / (
            col_eff.add(eps).unsqueeze(-2)
        )
        denom = beta + (Phi_d * Phi_cond).sum(dim=(-2, -1)) + eps

        step = fac_lr * (e.view(M, 1) / denom)
        step = step.unsqueeze(-1).unsqueeze(-1)

        delta_all = step * Phi_cond
        delta_local = delta_all * rloc_full
        delta_shared = (delta_all * rsh_full).sum(dim=0)

        return delta_local, delta_shared

    return (th.compile(kernel, dynamic=False)) if compiled else (kernel)


@functools.lru_cache(maxsize=None)
def get_factor_direction_hier(
    num_channels: int,
    num_nodes: int,
    blocks: int,
    mic_local_mask: th.Tensor,  # (M,R) bool, constant
    node_active_mask: th.Tensor,  # (N,R) bool, constant
    node_active_idx_for_mic: th.Tensor,  # (Msh x Rsh,) long
    counts: th.Tensor,
    *,
    compiled: bool = True,
):
    # ensure boolean, detached
    mic_local_mask = mic_local_mask.to(th.bool).detach().clone()
    mic_shared_mask = ~mic_local_mask
    is_locals = mic_local_mask.sum() > 0
    is_shareds = mic_shared_mask.sum() > 0
    node_active_mask = node_active_mask.to(th.bool).detach().clone()

    node_active_idx_for_mic = node_active_idx_for_mic.detach().clone()

    def kernel(
        Phi_d: th.Tensor,  # (M, R, n_d, k_d)
        e: th.Tensor,  # (M,)
        # EMA/Hessian-like diagonals:
        row_m2_local: th.Tensor,  # (M, R, n_d)   only for non-shared slots
        col_m2_local: th.Tensor,  # (M, R, k_d)
        row_m2_node: th.Tensor,  # (N, R,  n_d)   per-node for shared slots
        col_m2_node: th.Tensor,  # (N, R,  k_d)
        # hyperparams:
        fac_lr: float,
        rho: float,
        beta: float,
        eps: float,
    ):
        # denom = beta + (Phi_d * Phi_cond).sum(dim=(-2, -1)) + eps  # (M,R)
        step = fac_lr * (e.view(num_channels, 1))  # (M,R)
        step = step.unsqueeze(-1).unsqueeze(-1)  # (M,R,1,1)

        delta_all = step * Phi_d  # (M,R,n_d,k_d)
        delta_local = delta_all[mic_local_mask]  # (Mloc x Rloc,n_d,k_d)
        # For shared: sum per node (hard-share within node)
        if is_shareds:
            delta_shared_node = th.zeros(
                (num_nodes, blocks, Phi_d.shape[2], Phi_d.shape[3])
            )[
                node_active_mask
            ]  # (Nact x Rsh,n_d,k_d)
            delta_shared_node.index_add_(
                0, node_active_idx_for_mic, delta_all[mic_shared_mask]
            )
            delta_shared_node /= counts.unsqueeze(-1)
        else:
            delta_shared_node = None

        return delta_local, delta_shared_node

    return (th.compile(kernel, dynamic=False)) if compiled else (kernel)


@functools.lru_cache(maxsize=None)
def get_factor_direction_diag_hier(
    num_channels: int,
    num_nodes: int,
    blocks: int,
    mic_local_mask: th.Tensor,
    node_active_mask: th.Tensor,
    node_active_idx_for_mic: th.Tensor,
    counts: th.Tensor,
    fac_lr: float,
    rho_col: float,
    rho_row: float,
    *,
    # hyperparams:
    beta: float = 1e-2,
    beta_decay: float = 0.99,
    beta_floor: float = 1e-6,
    beta_scale: float = 0.1,
    beta_averaging: bool = True,
    eps: float = 1e-12,
    compiled: bool = True,
):
    # ensure boolean, detached
    # mic_local_mask = mic_local_mask.to(th.bool).detach().clone()
    mic_shared_mask = ~mic_local_mask
    is_locals = mic_local_mask.sum() > 0
    is_shareds = mic_shared_mask.sum() > 0
    # node_active_mask = node_active_mask.to(th.bool).detach().clone()

    # node_active_idx_for_mic = node_active_idx_for_mic.detach().clone()
    def kernel(
        Phi_d: th.Tensor,
        e: th.Tensor,
        # EMA/Hessian-like diagonals:
        row_local_ema: th.Tensor,
        col_local_ema: th.Tensor,
        row_node_ema: th.Tensor,
        col_node_ema: th.Tensor,
        beta_ema: th.Tensor,
    ):
        Phi2 = Phi_d * Phi_d
        phi_energy = Phi2.sum(dim=(-2, -1)).clamp_min(1e-12)

        scale_col = (phi_energy / Phi_d.shape[-2]).unsqueeze(-1)
        scale_row = (phi_energy / Phi_d.shape[-1]).unsqueeze(-1)

        col_pow = Phi2.sum(dim=-1) / scale_col
        row_pow = Phi2.sum(dim=-2) / scale_row

        # split local/shared along R
        if is_locals:
            row_pow_loc = row_pow[mic_local_mask]
            col_pow_loc = col_pow[mic_local_mask]
            row_local_ema.lerp_(row_pow_loc, 1 - rho_row)
            col_local_ema.lerp_(col_pow_loc, 1 - rho_col)

        if is_shareds:
            row_pow_sh = row_pow[mic_shared_mask]
            col_pow_sh = col_pow[mic_shared_mask]
            row_sum_node = th.zeros_like(row_node_ema)
            col_sum_node = th.zeros_like(col_node_ema)
            row_sum_node.index_add_(0, node_active_idx_for_mic, row_pow_sh)
            col_sum_node.index_add_(0, node_active_idx_for_mic, col_pow_sh)
            # row_avg_node = row_sum_node / counts.view(-1, 1, 1)
            # col_avg_node = col_sum_node / counts.view(-1, 1, 1)
            row_node_ema.lerp_(row_sum_node, 1 - rho_row)
            col_node_ema.lerp_(col_sum_node, 1 - rho_col)

        # start with zeros and fill local/shared parts
        # row_eff_full: (M,R,n_d), col_eff_full: (M,R,k_d)
        row_eff_full = th.zeros_like(row_pow)
        col_eff_full = th.zeros_like(col_pow)

        # local (non-shared) positions come from per-mic EMAs
        if is_locals:
            row_eff_full[mic_local_mask] = row_local_ema
            col_eff_full[mic_local_mask] = col_local_ema

        # shared positions come from per-node EMAs, broadcast to mics via node_id
        if is_shareds:
            row_eff_full[mic_shared_mask] = row_node_ema[node_active_idx_for_mic]
            col_eff_full[mic_shared_mask] = col_node_ema[node_active_idx_for_mic]

        Phi_cond = (Phi_d / (col_eff_full.add(eps).unsqueeze(-1))) / (
            row_eff_full.add(eps).unsqueeze(-2)
        )

        phi_curv = (Phi_cond * Phi_cond).sum(
            dim=(-2, -1)
        )  # or (Phi_inv*Phi_inv).sum for full inverse
        if beta_averaging:
            curv_mean = phi_curv.mean()
            beta_ema.lerp_(curv_mean, 1.0 - beta_decay)
        else:
            beta_ema.lerp_(phi_curv, 1.0 - beta_decay)
        beta_adapt = beta_floor + beta_scale * beta_ema

        denom = beta_adapt + (Phi_d * Phi_cond).sum(dim=(-2, -1)) + eps

        step = fac_lr * (e.view(num_channels, 1) / denom)
        step = step.unsqueeze(-1).unsqueeze(-1)

        delta_all = step * Phi_cond
        delta_local = delta_all[mic_local_mask]
        # For shared: sum per node (hard-share within node)
        if is_shareds:
            delta_shared_node = th.zeros(
                (num_nodes, blocks, Phi_d.shape[2], Phi_d.shape[3]),
                dtype=Phi_d.dtype,
                device=Phi_d.device,
            )[node_active_mask]
            delta_shared_node.index_add_(
                0, node_active_idx_for_mic, delta_all[mic_shared_mask]
            )
            delta_shared_node /= counts.unsqueeze(-1)
        else:
            delta_shared_node = None

        return delta_local, delta_shared_node

    return (th.compile(kernel, dynamic=False)) if compiled else (kernel)


@functools.lru_cache(maxsize=None)
def get_factor_direction_kron_hier(
    num_channels: int,
    num_nodes: int,
    blocks: int,
    mic_local_mask: th.Tensor,
    node_active_mask: th.Tensor,
    node_active_idx_for_mic: th.Tensor,
    counts: th.Tensor,
    fac_lr: float,
    rho_col: float,
    rho_row: float,
    *,
    beta: float,
    beta_decay: float,
    beta_floor: float,
    beta_scale: float,
    beta_averaging: bool,
    eps: float,
    compiled: bool = True,
):
    # ensure boolean, detached
    mic_shared_mask = ~mic_local_mask
    is_locals = mic_local_mask.sum() > 0
    is_shareds = mic_shared_mask.sum() > 0

    # I might be recomputing stuff I already have outside, but oh well
    active_nb_ids = node_active_mask.nonzero(as_tuple=False)
    k_nb = active_nb_ids.size(0)

    nb_table = -th.ones(
        (num_nodes, blocks), dtype=th.long, device=node_active_mask.device
    )
    nb_table[active_nb_ids[:, 0], active_nb_ids[:, 1]] = th.arange(
        k_nb, device=nb_table.device
    )
    counts_compact = counts[active_nb_ids[:, 0]]

    def kernel(
        Phi_d: th.Tensor,
        e: th.Tensor,
        # EMA/Hessian-like Kronecker blocks:
        row_local_ema: th.Tensor,
        col_local_ema: th.Tensor,
        row_node_ema: th.Tensor,
        col_node_ema: th.Tensor,
        beta_ema: th.Tensor,
    ):
        Phi_t = Phi_d.transpose(-1, -2)
        phi_energy = (Phi_d * Phi_d).sum(dim=(-2, -1)).clamp_min(eps)

        scale_col = (phi_energy / Phi_d.shape[-2]).unsqueeze(-1).unsqueeze(-1)
        scale_row = (phi_energy / Phi_d.shape[-1]).unsqueeze(-1).unsqueeze(-1)

        col_pow = (Phi_d @ Phi_t) / scale_col
        row_pow = (Phi_t @ Phi_d) / scale_row

        # split local/shared along R
        if is_locals:
            row_pow_loc = row_pow[mic_local_mask]
            col_pow_loc = col_pow[mic_local_mask]
            row_local_ema.lerp_(row_pow_loc, 1 - rho_row)
            col_local_ema.lerp_(col_pow_loc, 1 - rho_col)

        if is_shareds:
            row_pow_sh = row_pow[mic_shared_mask]
            col_pow_sh = col_pow[mic_shared_mask]
            row_sum_node = th.zeros_like(row_node_ema)
            col_sum_node = th.zeros_like(col_node_ema)

            # row_sum_node.index_add_(0, node_active_idx_for_mic, row_pow_sh)
            # col_sum_node.index_add_(0, node_active_idx_for_mic, col_pow_sh)
            # need to use this because index_add_ is being discriminated against by the
            # compiler
            row_sum_node = th.index_add(
                row_sum_node, 0, node_active_idx_for_mic, row_pow_sh
            )
            col_sum_node = th.index_add(
                col_sum_node, 0, node_active_idx_for_mic, col_pow_sh
            )
            # row_avg_node = row_sum_node / counts.view(-1, 1, 1)
            # col_avg_node = col_sum_node / counts.view(-1, 1, 1)
            row_node_ema.lerp_(row_sum_node, 1 - rho_row)
            col_node_ema.lerp_(col_sum_node, 1 - rho_col)

        # start with zeros and fill local/shared parts
        # row_eff_full: (M,R,n_d), col_eff_full: (M,R,k_d)
        row_eff_full = th.zeros_like(row_pow)
        col_eff_full = th.zeros_like(col_pow)

        # local (non-shared) positions come from per-mic EMAs
        if is_locals:
            row_eff_full[mic_local_mask] = row_local_ema
            col_eff_full[mic_local_mask] = col_local_ema

        # shared positions come from per-node EMAs, broadcast to mics via node_id
        if is_shareds:
            row_eff_full[mic_shared_mask] = row_node_ema[node_active_idx_for_mic]
            col_eff_full[mic_shared_mask] = col_node_ema[node_active_idx_for_mic]

        col_eff_full = 0.5 * (col_eff_full + col_eff_full.transpose(-2, -1))
        row_eff_full = 0.5 * (row_eff_full + row_eff_full.transpose(-2, -1))

        alpha = 1e-6

        # diag_col = th.diagonal(col_eff_full, dim1=-2, dim2=-1)
        # diag_row = th.diagonal(row_eff_full, dim1=-2, dim2=-1)
        # mean_diag_col = diag_col.mean(dim=-1, keepdim=True)
        # mean_diag_row = diag_row.mean(dim=-1, keepdim=True)

        # alpha_col = (
        #     (alpha * mean_diag_col).clamp_min(1e-6).unsqueeze(-1).expand_as(col_eff_full)
        # )
        # alpha_row = (
        #     (alpha * mean_diag_row).clamp_min(1e-6).unsqueeze(-1).expand_as(row_eff_full)
        # )

        I_col = th.eye(
            col_eff_full.shape[-1],
            device=col_eff_full.device,
            dtype=col_eff_full.dtype,
        )
        I_col = I_col.reshape(
            1, 1, col_eff_full.shape[-1], col_eff_full.shape[-1]
        ).expand_as(col_eff_full)
        # L_col = th.linalg.cholesky(col_eff_full + alpha * I_col)

        I_row = th.eye(
            row_eff_full.shape[-1],
            device=row_eff_full.device,
            dtype=row_eff_full.dtype,
        )
        I_row = I_row.reshape(
            1, 1, row_eff_full.shape[-1], row_eff_full.shape[-1]
        ).expand_as(row_eff_full)

        # TODO: make special case kernels for scalar k_d
        Phi_cond = th.linalg.solve(col_eff_full + alpha * I_col, Phi_d)
        Phi_cond = th.linalg.solve(
            row_eff_full.transpose(-2, -1) + alpha * I_row,
            Phi_cond.transpose(-2, -1),
        ).transpose(-2, -1)

        phi_curv = (Phi_cond * Phi_cond).sum(
            dim=(-2, -1)
        )  # or (Phi_inv*Phi_inv).sum for full inverse
        if beta_averaging:
            curv_mean = phi_curv.mean()
            beta_ema.lerp_(curv_mean, 1.0 - beta_decay)
        else:
            beta_ema.lerp_(phi_curv, 1.0 - beta_decay)
        beta_adapt = beta_floor + beta_scale * beta_ema

        denom = beta_adapt + (Phi_d * Phi_cond).sum(dim=(-2, -1)) + eps

        step = fac_lr * (e.view(num_channels, 1) / denom)
        step = step.unsqueeze(-1).unsqueeze(-1)

        delta_all = step * Phi_cond
        delta_local = delta_all[mic_local_mask]
        # For shared: sum per node (hard-share within node)
        if is_shareds:
            # delta_shared_node = th.zeros(
            #     (num_nodes, blocks, Phi_d.shape[2], Phi_d.shape[3]),
            #     dtype=Phi_d.dtype,
            #     device=Phi_d.device,
            # )[node_active_mask]
            # delta_shared_node.index_add_(
            #     0, node_active_idx_for_mic, delta_all[mic_shared_mask]
            # )
            # delta_shared_node /= counts.view(-1, 1, 1)

            # this should compile better
            vals = delta_all[mic_shared_mask]
            delta_shared_compact = th.zeros(
                (k_nb, vals.shape[-2], vals.shape[-1]),
                dtype=vals.dtype,
                device=vals.device,
            )
            delta_shared_compact = th.index_add(
                delta_shared_compact, 0, node_active_idx_for_mic, vals
            )
            delta_shared_node = delta_shared_compact / counts_compact.view(-1, 1, 1)

        else:
            delta_shared_node = None

        return delta_local, delta_shared_node

    return (th.compile(kernel, dynamic=False)) if compiled else (kernel)


@th.inference_mode()
def build_A_eff(
    num_modes: int,
    A_local: List[th.Tensor],
    A_shared: dict,
    r_shared_per_d: List[th.Tensor],
) -> List[th.Tensor]:
    A_eff = []
    for d in range(num_modes):
        Ae = A_local[d]
        if r_shared_per_d[d].numel() > 0:
            Ae = Ae.clone()
            rsh = r_shared_per_d[d]
            tiled = th.stack([A_shared[(int(r.item()), d)] for r in rsh], dim=0)
            Ae[:, rsh] = tiled.unsqueeze(0).expand(Ae.shape[0], -1, -1, -1)
        A_eff.append(Ae)
    return A_eff


@th.inference_mode()
def build_A_eff_hier(
    num_modes,
    blocks,
    B_node,
    U_local,
    mic_local_per_d_mask,
    node_to_mic_per_d_map,
    node_map,
):
    A_eff = []
    num_channels = node_map.numel()
    for d in range(num_modes):
        nd, kd = B_node[d].shape[-2:]
        A_d = th.zeros(
            (num_channels, blocks, nd, kd), device=B_node[d].device, dtype=B_node[d].dtype
        )

        mic_shared_mask = ~mic_local_per_d_mask[d]
        if mic_local_per_d_mask[d].sum() > 0:
            A_d[mic_local_per_d_mask[d]] = U_local[d]

        if mic_shared_mask.sum() > 0:
            mic_idx, block_idx = th.nonzero(mic_shared_mask, as_tuple=True)
            p_map_full = node_to_mic_per_d_map[d].index_select(0, node_map)
            p_idx = p_map_full[mic_idx, block_idx]
            # assert (p_idx >= 0).all()
            A_d[mic_idx, block_idx] = B_node[d][p_idx]

        A_eff.append(A_d)
    return A_eff


@th.inference_mode()
def factor_update(
    A_local: list[th.Tensor],  # list[D], each (M,R,n_d,k_d)
    A_shared: dict[tuple[int, int], th.Tensor],  # {(r,d): (n_d,k_d)}
    dA_local_acc: list[th.Tensor],  # list[D], (M,R,n_d,k_d)
    dA_shared_acc: list[th.Tensor],  # list[D], (R,n_d,k_d)
    r_shared_per_d: list[th.Tensor],  # list[D], each (R_sh,)
    G: th.Tensor,  # (M,R,k0,...,k{D-1})
    qr_fn,  # callable: (B..., n, k) -> (Q, R)
):
    """
    Applies accumulated gradients to A_local and shared factors, then either:
      - orthogonalize columns via QR and absorb R^T into core, or
      - column-normalize and absorb scales into core.
    Keeps shared rows tied across M and updates A_shared dict for consistency.
    """
    num_modes = len(A_local)

    for d in range(num_modes):
        A_local[d] += dA_local_acc[d]
        dA_local_acc[d].zero_()
        rsh = r_shared_per_d[d]
        if rsh.numel() > 0:
            upd = dA_shared_acc[d][rsh]  # (Rsh,n_d,k_d)
            A_local[d][:, rsh] += upd.unsqueeze(0)  # broadcast over M
            for i, r_idx in enumerate(rsh.tolist()):
                A_shared[(r_idx, d)] += upd[i]
        dA_shared_acc[d].zero_()

    for d in range(num_modes):
        Ad = A_local[d]  # (M,R,n_d,k_d)
        if Ad.shape[-1] == 1:
            # single-column factor: just normalize columns and absorb into core
            col_norm = th.linalg.norm(Ad, dim=-2, keepdim=True).clamp_min(1e-12)
            Ad.div_(col_norm)
            G.mul_(col_norm.view(G.shape[0], G.shape[1], *([1] * (G.ndim - 2))))
            rsh = r_shared_per_d[d]
            for r_idx in rsh.tolist():
                A_shared[(r_idx, d)] /= col_norm[0, r_idx]
            continue
        Q, Rmat = qr_fn(Ad)  # Q: (M,R,n_d,k_d), R: (M,R,k_d,k_d)
        A_local[d].copy_(Q)
        U = Rmat.transpose(-2, -1).contiguous()  # (M,R,k_d,k_d)
        G[...] = mode_product(G, U, d, 2)
        rsh = r_shared_per_d[d]
        for r_idx in rsh.tolist():
            A_shared[(r_idx, d)] = A_local[d][0, r_idx].detach().clone()


@functools.lru_cache(maxsize=None)
def get_factor_update_hier(
    d: int,
    mic_local_mask: th.Tensor,
    node_active_mask: th.Tensor,
    node_active_idx_for_mic: th.Tensor,
    priors: th.Tensor,
    w_mix: th.Tensor,
    qr_fn,
    gradient_batch: int,
    mix_every: int,
    orth_every: int,
    tau: float,
    gamma: float,
    eta: float,
    compiled: bool = False,
):
    mic_shared_mask = ~mic_local_mask
    is_locals = mic_local_mask.sum() > 0
    is_shareds = mic_shared_mask.sum() > 0

    node_n, node_r = th.nonzero(node_active_mask, as_tuple=True)
    k_node = node_n.numel()

    def kernel(
        B_node: th.Tensor,
        U_local: th.Tensor,
        dB_node_acc: th.Tensor,
        dU_local_acc: th.Tensor,
        G: th.Tensor,
        iter_idx: int,
    ):
        """
        Apply accumulated steps to local and node-shared factors.
        ATC on shared blocks: adapt → (optional) combine with W → single QR → pushback.
        """

        if is_shareds and iter_idx % gradient_batch == 0:
            B_new = B_node.clone()

            # Forward step
            # Eq. (23)
            B_new.add_(dB_node_acc)

            # Backwards step
            # Proximal operator approximation for quadratic regularization terms.
            # Eq. (27)
            #
            #           B_new + gamma * B_node + eta * priors + tau * sum_j w_ij B_j
            # prox(B) = ------------------------------------------------------------
            #                          1 + gamma + eta + tau * deg_i
            #

            # denominator of proximal operator
            denom = 1.0

            # Tikhonov RALS on factors
            denom += gamma
            B_new.add_(B_node * gamma)

            # Prior regularization
            denom += eta
            B_new.add_(eta * priors)

            # Laplacian regularization
            # since this is in the gradient_batch branch, mix_every has to be a multiple
            # of it
            if iter_idx > 0 and (mix_every > 0) and (iter_idx % mix_every == 0):
                if w_mix.numel() > 0:
                    deg = (w_mix > 0).sum(dim=1).view(k_node, 1, 1)
                    B_new.add_(tau * th.einsum("ij,jab->iab", w_mix, B_node))
                    denom += tau * deg

            B_new.div_(denom)
            dB_node_acc.zero_()
            B_node.copy_(B_new)

        # Orthogonalization and core realignment
        # Eq. (29) - (31)
        # B <- prox_h(B) via QR or column-normalization
        # G <- G x_d R^T

        if (orth_every > 0) and (iter_idx % orth_every == 0):
            k_d = B_node.shape[-1]

            if k_d == 1:
                col_norm = th.linalg.norm(B_node, dim=-2, keepdim=True).clamp_min(1e-12)
                B_node.div_(col_norm)

                Rn = col_norm.transpose(-2, -1)
                Rm = Rn[node_active_idx_for_mic]
                G_sh = G[mic_shared_mask]
                G_sh = mode_product(G_sh, Rm, d, 1)
                G[mic_shared_mask] = G_sh
            else:
                Q, Rn = qr_fn(B_node)
                B_node.copy_(Q)
                Rm = Rn[node_active_idx_for_mic]
                U = Rm.transpose(-2, -1).contiguous()
                G_sh = G[mic_shared_mask]
                G_sh = mode_product(G_sh, U, d, 1)
                G[mic_shared_mask] = G_sh

        if is_locals and iter_idx % gradient_batch == 0:
            U_new = U_local.clone()

            # Forward step
            # Eq. (22)
            U_new.add_(dU_local_acc)

            # Backwards step
            # Proximal operator approximation for quadratic regularization terms.
            # Eq. (27) for local factors (without prior or mixing)
            #            U_new + gamma * U_local
            # prox(U) = -------------------------
            #                  1 + gamma

            # denominator of proximal operator
            denom = 1.0

            # Tikhonov RALS
            denom += gamma
            U_new.add_(gamma * U_local)

            U_new.div_(denom)
            dU_local_acc.zero_()
            U_local.copy_(U_new)

        # Orthogonalization and core realignment
        # Eq. (29) - (31)
        # B <- prox_h(B) via QR or column-normalization
        # G <- G x_d R^T
        if (orth_every > 0) and (iter_idx % orth_every == 0):
            k_d = U_local.shape[-1]
            if k_d == 1:
                col_norm = th.linalg.norm(U_local, dim=-2, keepdim=True).clamp_min(1e-12)
                U_local.div_(col_norm)

                Rl = col_norm.transpose(-2, -1)
                G_loc = G[mic_local_mask]
                G_loc = mode_product(G_loc, Rl, d, 1)
                G[mic_local_mask] = G_loc
            else:
                Ql, Rl = qr_fn(U_local)
                U_local.copy_(Ql)

                G_loc = G[mic_local_mask]
                U = Rl.transpose(-2, -1).contiguous()
                G_loc = mode_product(G_loc, U, d, 1)
                G[mic_local_mask] = G_loc

    return (th.compile(kernel, dynamic=False)) if compiled else (kernel)


def noop(*args, **kwargs):
    pass


@functools.lru_cache(maxsize=None)
def get_factor_updates_tangent(
    d: int,
    n_d: int,
    k_d: int,
    mic_local_mask: th.Tensor,
    node_active_mask: th.Tensor,
    node_active_idx_for_mic: th.Tensor,
    priors: th.Tensor,
    w_mix: th.Tensor,
    qr_fn,
    tau: float,
    gamma: float,
    eta: float,
    compiled: bool = False,
):
    mic_shared_mask = ~mic_local_mask
    is_locals = mic_local_mask.sum() > 0
    is_shareds = mic_shared_mask.sum() > 0

    node_n, node_r = th.nonzero(node_active_mask, as_tuple=True)
    k_node = node_n.numel()

    def node_update(
        B_node: th.Tensor,
        dB_node_acc: th.Tensor,
    ):
        """
        Apply accumulated steps to local and node-shared factors.
        ATC on shared blocks: adapt → (optional) combine with W → single QR → pushback.
        """

        B_new = B_node.clone()

        # Forward step
        # Eq. (23)
        # project the Euclidian direction onto the tangent space
        BtD = th.matmul(B_node.transpose(-2, -1), dB_node_acc)
        sym = 0.5 * (BtD + BtD.transpose(-2, -1))
        XiB = dB_node_acc - th.matmul(B_node, sym)
        B_new.add_(XiB)

        # Backwards step
        # Proximal operator approximation for quadratic regularization terms.
        # Eq. (27)
        #
        #           B_new + gamma * B_node + eta * priors + tau * sum_j w_ij B_j
        # prox(B) = ------------------------------------------------------------
        #                          1 + gamma + eta + tau * deg_i
        #

        # denominator of proximal operator
        denom = 1.0

        # Tikhonov RALS on factors
        denom += gamma
        B_new.add_(B_node * gamma)

        # Prior regularization
        denom += eta
        B_new.add_(eta * priors)

        # Laplacian regularization
        # since this is in the gradient_batch branch, mix_every has to be a multiple
        # of it
        deg = (w_mix > 0).sum(dim=1).view(k_node, 1, 1)
        B_new.add_(tau * th.einsum("ij,jab->iab", w_mix, B_node))
        denom += tau * deg

        B_new.div_(denom)
        dB_node_acc.zero_()
        B_node.copy_(B_new)

    def node_norm(
        B_node: th.Tensor,
        G: th.Tensor,
    ):
        # Orthogonalization and core realignment
        # Eq. (29) - (31)
        # B <- prox_h(B) via QR or column-normalization
        # G <- G x_d R^T

        col_norm = th.linalg.norm(B_node, dim=-2, keepdim=True).clamp_min(1e-12)
        B_node.div_(col_norm)

        Rn = col_norm.transpose(-2, -1)
        Rm = Rn[node_active_idx_for_mic]
        G_sh = G[mic_shared_mask]
        G_sh = mode_product(G_sh, Rm, d, 1)
        G[mic_shared_mask] = G_sh

    def node_orthonorm(
        B_node: th.Tensor,
        G: th.Tensor,
    ):
        # Orthogonalization and core realignment
        # Eq. (29) - (31)
        # B <- prox_h(B) via QR or column-normalization
        # G <- G x_d R^T

        Q, Rn = qr_fn(B_node)
        B_node.copy_(Q)
        Rm = Rn[node_active_idx_for_mic]
        U = Rm.transpose(-2, -1).contiguous()
        G_sh = G[mic_shared_mask]
        G_sh = mode_product(G_sh, U, d, 1)
        G[mic_shared_mask] = G_sh

    def local_update(
        U_local: th.Tensor,
        dU_local_acc: th.Tensor,
    ):
        U_new = U_local.clone()

        # Forward step
        # Eq. (22)
        # project the Euclidian direction onto the tangent space
        UtD = th.matmul(U_local.transpose(-2, -1), dU_local_acc)
        sym = 0.5 * (UtD + UtD.transpose(-2, -1))
        XiU = dU_local_acc - th.matmul(U_local, sym)
        U_new.add_(XiU)

        # Backwards step
        # Proximal operator approximation for quadratic regularization terms.
        # Eq. (27) for local factors (without prior or mixing)
        #            U_new + gamma * U_local
        # prox(U) = -------------------------
        #                  1 + gamma

        # denominator of proximal operator
        denom = 1.0

        # Tikhonov RALS
        denom += gamma
        U_new.add_(gamma * U_local)

        U_new.div_(denom)
        dU_local_acc.zero_()
        U_local.copy_(U_new)

    def local_norm(
        U_local: th.Tensor,
        G: th.Tensor,
    ):
        # Orthogonalization and core realignment
        # Eq. (29) - (31)
        # B <- prox_h(B) via QR or column-normalization
        # G <- G x_d R^T
        col_norm = th.linalg.norm(U_local, dim=-2, keepdim=True).clamp_min(1e-12)
        U_local.div_(col_norm)

        Rl = col_norm.transpose(-2, -1)
        G_loc = G[mic_local_mask]
        G_loc = mode_product(G_loc, Rl, d, 1)
        G[mic_local_mask] = G_loc

    def local_orthonorm(
        U_local: th.Tensor,
        G: th.Tensor,
    ):
        # Orthogonalization and core realignment
        # Eq. (29) - (31)
        # B <- prox_h(B) via QR or column-normalization
        # G <- G x_d R^T
        Ql, Rl = qr_fn(U_local)
        U_local.copy_(Ql)

        G_loc = G[mic_local_mask]
        U = Rl.transpose(-2, -1).contiguous()
        G_loc = mode_product(G_loc, U, d, 1)
        G[mic_local_mask] = G_loc

    if is_shareds:
        node_update_fn = (
            th.compile(node_update, dynamic=False) if compiled else node_update
        )
        if k_d == 1:
            node_orthonorm_fn = (
                th.compile(node_norm, dynamic=False) if compiled else node_norm
            )
        else:
            node_orthonorm_fn = (
                th.compile(node_orthonorm, dynamic=False) if compiled else node_orthonorm
            )
    else:
        node_update_fn = noop
        node_orthonorm_fn = noop

    if is_locals:
        local_update_fn = (
            th.compile(local_update, dynamic=False) if compiled else local_update
        )
        if k_d == 1:
            local_orthonorm_fn = (
                th.compile(local_norm, dynamic=False) if compiled else local_norm
            )
        else:
            local_orthonorm_fn = (
                th.compile(local_orthonorm, dynamic=False)
                if compiled
                else local_orthonorm
            )
    else:
        local_update_fn = noop
        local_orthonorm_fn = noop

    return (node_update_fn, local_update_fn, node_orthonorm_fn, local_orthonorm_fn)


@functools.lru_cache(maxsize=None)
def get_core_update(
    num_modes: int,
    core_lr: float,
    rho: float,
    beta: float,
    beta_decay: float,
    beta_floor: float = 1e-6,
    beta_scale: float = 0.01,
    beta_averaging: bool = False,
    eps: float = 1e-12,
    compiled: bool = True,
):
    def _fn(
        W: th.Tensor,
        e: th.Tensor,
        G: th.Tensor,
        core_ema: th.Tensor,
        beta_ema: th.Tensor,
    ) -> th.Tensor:

        core_ema.mul_(rho).add_((1 - rho) * (W * W))
        Wc = W / (core_ema + eps)

        w_curv = (Wc * Wc).sum(dim=tuple(range(-num_modes, 0)))
        if beta_averaging:
            curv_mean = w_curv.mean()
            beta_ema.lerp_(curv_mean, 1.0 - beta_decay)
        else:
            beta_ema.lerp_(w_curv, 1.0 - beta_decay)
        beta_adapt = beta_floor + beta_scale * beta_ema
        denom = beta_adapt + (W * Wc).flatten(2).sum(2) + eps

        scale = core_lr * (e.view(-1, 1) / denom)
        for _ in range(num_modes):
            scale = scale.unsqueeze(-1)
        G += scale * Wc

    if compiled:
        return th.compile(_fn, fullgraph=True)
    return _fn


@functools.lru_cache(maxsize=None)
def get_core_kron_update(
    num_modes: int,
    core_rank: List[int],
    core_lr: float,
    rho: float,
    beta_decay: float,
    beta_floor: float = 1e-6,
    beta_scale: float = 0.01,
    beta_averaging: bool = False,
    alpha: float = 1e-4,
    eps: float = 1e-12,
    compiled: bool = True,
):
    # return specialized kernel if cores are scalar
    def core_update_scalar(
        W: th.Tensor,
        e: th.Tensor,
        G: th.Tensor,
        core_hess: th.Tensor,
        beta_ema: th.Tensor,
    ) -> th.Tensor:

        core_hess.lerp_((W * W), (1 - rho))
        Wc = W / (core_hess + eps)

        w_curv = (Wc * Wc).sum(dim=(-2, -1))
        if beta_averaging:
            curv_mean = w_curv.mean()
            beta_ema.lerp_(curv_mean, 1.0 - beta_decay)
        else:
            beta_ema.lerp_(w_curv, 1.0 - beta_decay)
        beta_adapt = beta_floor + beta_scale * beta_ema
        denom = beta_adapt + (W * Wc).flatten(2).sum(2) + eps

        scale = core_lr * (e.view(-1, 1) / denom)
        for _ in range(num_modes):
            scale = scale.unsqueeze(-1)
        G += scale * Wc

    fold_kernels = [
        utils.build_fold_tensor_kernel(core_rank, d, batch_dims=2, compiled=False)
        for d in range(num_modes)
    ]

    def core_update_kron(
        W: th.Tensor,
        e: th.Tensor,
        G: th.Tensor,
        core_hess: List[th.Tensor],
        beta_ema: th.Tensor,
    ) -> th.Tensor:

        W_ = W.clone()
        for d in range(num_modes):
            W_d = utils.unfold_tensor(W, d, batch_dims=2)
            core_hess[d].lerp((W_d @ W_d.transpose(-2, -1)), (1 - rho))

        for d in range(num_modes):
            W_d = utils.unfold_tensor(
                W_, d, batch_dims=2
            )  # shape (M, R, k_d, \prod_{i \neq d} k_i)
            # I_d = th.eye(
            #     W_d.shape[-1],
            #     device=W_d.device,
            #     dtype=W_d.dtype,
            # )
            # I_d = I_d.reshape(1, 1, W_d.shape[-1], W_d.shape[-1]).expand_as(core_hess[d])
            Wc_d = th.linalg.solve(
                core_hess[d],
                # core_hess[d] + alpha * I_d,
                W_d,
            )
            # W_.copy_(Wc_d)
            W_.copy_(fold_kernels[d](Wc_d))

        w_curv = (W_ * W_).sum(dim=tuple(range(-num_modes, 0)))
        if beta_averaging:
            curv_mean = w_curv.mean()
            beta_ema.lerp_(curv_mean, 1.0 - beta_decay)
        else:
            beta_ema.lerp_(w_curv, 1.0 - beta_decay)

        beta_adapt = beta_floor + beta_scale * beta_ema
        denom = beta_adapt + (W * W_).flatten(2).sum(2) + eps

        scale = core_lr * (e.view(-1, 1) / denom)
        for _ in range(num_modes):
            scale = scale.unsqueeze(-1)
        G += scale * W_

    if all(k == 1 for k in core_rank):
        if compiled:
            fn_ = th.compile(core_update_scalar, fullgraph=True)
        else:
            fn_ = core_update_scalar
    else:
        if compiled:
            fn_ = th.compile(core_update_kron, fullgraph=True)
        else:
            fn_ = core_update_kron
    return fn_


@lru_cache(None)
def _reconstruct_eq(D: int) -> str:
    """
    G:  "... a0 a1 ... a{D-1}"
    A:  "... n_d a_d"
    out:"... n0 n1 ... n{D-1}"
    """
    a = list(_LETTERS[:D])
    n = list(_LETTERS[D : 2 * D])
    G_sub = "..." + "".join(a)
    A_subs = ["..." + n[j] + a[j] for j in range(D)]
    out = "..." + "".join(n)
    return ",".join([G_sub] + A_subs) + "->" + out


@th.inference_mode()
def reconstruct_btd_block(G: th.Tensor, *A_local: th.Tensor) -> th.Tensor:
    """
    Returns T_mk: (*B, R, n0, ..., n{D-1})
    """
    D = len(A_local)
    eq = _reconstruct_eq(D)  # cached
    X_hat_mr = th.einsum(eq, G, *A_local)  # (*B, R, n0, ..., n{D-1})
    return X_hat_mr  # (*B, R, n0, ..., n{D-1})


@th.inference_mode()
def reconstruct_btd(G: th.Tensor, *A_local: th.Tensor, batch_dims: int = 0) -> th.Tensor:
    """
    Returns X_hat: (*B, n0, ..., n{D-1})
    """
    return reconstruct_btd_block(G, *A_local).sum(dim=batch_dims)  # (M, n0, ..., n{D-1})


@th.inference_mode()
def compute_errors(
    true_tensors,  # Tensor (M,n0..)
    G: th.Tensor,
    *A_local: th.Tensor,
    batch_dims: int = 0,  # batch dims (*B)
) -> th.Tensor:
    """
    Returns per-channel relative Frobenius error: (M,)
    """
    X_true = true_tensors  # (*B, n0..)
    X_hat = reconstruct_btd(G, *A_local, batch_dims=batch_dims)  # (*B, n0..)

    batch_shape = X_true.shape[:batch_dims]
    diff = (X_true - X_hat).reshape(*batch_shape, -1)
    num = th.linalg.norm(diff, dim=-1)  # (*B,)
    den = th.linalg.norm(X_true.reshape(*batch_shape, -1), dim=-1).clamp_min(1e-12)
    return num / den  # (*B,)


def get_compute_errors(
    batch_shape: Tuple[int, ...],
    compiled: bool = True,
):
    batch_dims = len(batch_shape)

    def _fn(
        true_tensors,  # Tensor (M,n0..)
        G: th.Tensor,
        *A_local: th.Tensor,
    ) -> th.Tensor:
        X_true = true_tensors  # (*B, n0..)
        X_hat = reconstruct_btd(G, *A_local, batch_dims=batch_dims)  # (*B, n0..)

        diff = (X_true - X_hat).reshape(*batch_shape, -1)
        num = th.linalg.norm(diff, dim=-1)  # (*B,)
        den = th.linalg.norm(X_true.reshape(*batch_shape, -1), dim=-1).clamp_min(1e-12)
        return num / den  # (*B,)

    if compiled:
        return th.compile(_fn, fullgraph=True)
    return _fn


# ########################################################################################
# BLOCK TERM DECOMPOSITION


@th.inference_mode()
def block_term_decomposition(
    X: th.Tensor,
    blocks: int,
    core_rank: List[int],
    iter_outer: int = 20,
    iter_inner: int = 20,
    return_errors: bool = False,
    batch_dims: int = 0,
    compiled: bool = False,
    verbose: bool = False,
) -> Tuple[List[th.Tensor], List[List[th.Tensor]]]:
    device = X.device
    dtype = X.dtype

    batch_shape = X.shape[:batch_dims]  # leading (batch) shape
    feature_shape = X.shape[batch_dims:]  # feature shape
    num_modes = len(feature_shape)

    # precompile helpers
    residual_mode_products = []
    if compiled:
        vprint(verbose, "Compiling helpers...")
        reconstruct_btd_block_ = th.compile(reconstruct_btd_block, fullgraph=True)
    else:
        vprint(verbose, "Using non-compiled helpers...")
        reconstruct_btd_block_ = reconstruct_btd_block
    for d in range(num_modes):
        res_modes = [i for i in range(num_modes) if i != d]
        residual_mode_products.append(
            get_multimode_product(num_modes, tuple(res_modes), compiled=compiled)
        )
    multi_mode_product_D = get_multimode_product(
        num_modes, tuple(range(num_modes)), compiled=compiled
    )
    compute_errors_ = get_compute_errors(tuple(batch_shape), compiled=compiled)
    # compute_errors_ = compute_errors

    # init cores and factors
    cores = th.zeros(
        (*batch_shape, blocks, *core_rank), device=device, dtype=dtype
    )  # (..., blocks,k0,...,k{D-1})
    factors = [
        th.randn(
            (*batch_shape, blocks, feature_shape[d], core_rank[d]),
            device=device,
            dtype=dtype,
        )
        for d in range(num_modes)
    ]  # list of (D) each (...,blocks,n_d,k_d)
    errors = []
    if return_errors:
        error = compute_errors_(X, cores, *factors)
        errors.append(error.cpu().tolist())

    # main loop
    start_time = time.process_time()
    R = X.clone()
    for k in range(blocks):
        core_k = cores.select(batch_dims, k)
        A_k = [factors[j].select(batch_dims, k) for j in range(num_modes)]
        T_k = reconstruct_btd_block_(core_k, *A_k)  # same shape as X
        R -= T_k

    for _ in range(iter_outer):
        for k in range(blocks):
            core_k = cores.select(batch_dims, k)
            A_k = [factors[j].select(batch_dims, k) for j in range(num_modes)]
            T_k_old = reconstruct_btd_block_(core_k, *A_k)
            R_k = R + T_k_old
            for _ in range(iter_inner):
                for d in range(num_modes):
                    Y = residual_mode_products[d](
                        R_k, *[A_k[j] for j in range(num_modes) if j != d]
                    )
                    Y = th.moveaxis(Y, d + batch_dims, batch_dims).reshape(
                        *batch_shape, feature_shape[d], -1
                    )
                    if Y.shape[-1] == 1:
                        col_norm = th.linalg.norm(
                            Y, dim=batch_dims, keepdim=True
                        ).clamp_min(1e-12)
                        factors[d].select(batch_dims, k).copy_(Y / col_norm)
                    else:
                        U, _, _ = th.linalg.svd(Y, full_matrices=False)
                        factors[d].select(batch_dims, k).copy_(U[..., : core_rank[d]])

            cores_k = multi_mode_product_D(
                R_k,
                *[factors[j].select(batch_dims, k) for j in range(num_modes)],
            )
            cores.select(batch_dims, k).copy_(cores_k)

            T_k_new = reconstruct_btd_block_(
                cores_k,
                *[factors[j].select(batch_dims, k) for j in range(num_modes)],
            )
            R += T_k_old - T_k_new

        if return_errors:
            elapsed = time.process_time() - start_time
            start_time = time.process_time()
            elapsed *= 1000  # ms
            error = compute_errors_(X, cores, *factors)
            vprint(
                verbose,
                f"Iter {_+1}/{iter_outer}, error {error}, time {elapsed:.1f} ms/outer it",
            )
            errors.append(error.cpu().tolist())

    if return_errors:
        return cores, factors, errors
    else:
        return cores, factors


@th.inference_mode()
def prepare_coupling_masks(
    num_channels: int,
    blocks: int,
    num_modes: int,
    clusters: Dict[int, Dict[int, Dict[int, List[int]]]],
    device: th.device,
    dtype: th.dtype,
):
    """
    clusters: dict[d][r] = {cluster_id: [members], ...}
    Returns:
      cluster_ids[d][r]: (M,) long in [0..C_rd-1] or -1 for local
      S_masks[d][r]:     (C_rd, M) float {0,1} or None when no clusters
    """
    cluster_ids = [[None] * blocks for _ in range(num_modes)]
    S_masks = [[None] * blocks for _ in range(num_modes)]
    for d in range(num_modes):
        for r in range(blocks):
            has = (d in clusters) and (r in clusters[d]) and len(clusters[d][r]) > 0
            if not has:
                cluster_ids[d][r] = th.full(
                    (num_channels,), -1, dtype=th.long, device=device
                )
                S_masks[d][r] = None
                continue
            groups = list(clusters[d][r].values())  # list of lists of members
            C = len(groups)
            S = th.zeros(C, num_channels, device=device, dtype=dtype)
            cid = th.full((num_channels,), -1, dtype=th.long, device=device)
            for c, members in enumerate(groups):
                S[c, members] = 1.0
                cid[members] = c
            cluster_ids[d][r] = cid
            S_masks[d][r] = S
    return cluster_ids, S_masks


@th.inference_mode()
def coupled_block_term_decomposition(
    X: th.Tensor,  # we assume that X is (M,n0,...,n{D-1}) ... for now
    blocks: int,
    core_rank: List[int],
    clusters: Dict[int, Dict[int, Dict[int, List[int]]]],
    iter_outer: int = 20,
    iter_inner: int = 20,
    return_errors: bool = False,
    # batch_dims: int = 0,
    compiled: bool = False,
    verbose: bool = False,
) -> Tuple[List[th.Tensor], List[List[th.Tensor]]]:
    device = X.device
    dtype = X.dtype

    num_channels = X.shape[0]
    batch_dims = 1  # we assume that X is (M,n0,...,n{D-1})
    batch_shape = X.shape[:batch_dims]  # leading (batch) shape
    feature_shape = X.shape[batch_dims:]  # feature shape
    num_modes = len(feature_shape)

    # precompile helpers
    residual_mode_products = []
    if compiled:
        vprint(verbose, "Compiling helpers...")
        reconstruct_btd_block_ = th.compile(reconstruct_btd_block, fullgraph=True)
    else:
        vprint(verbose, "Using non-compiled helpers...")
        reconstruct_btd_block_ = reconstruct_btd_block
    for d in range(num_modes):
        res_modes = [i for i in range(num_modes) if i != d]
        residual_mode_products.append(
            get_multimode_product(num_modes, tuple(res_modes), compiled=compiled)
        )
    multi_mode_product_D = get_multimode_product(
        num_modes, tuple(range(num_modes)), compiled=compiled
    )
    compute_errors_ = get_compute_errors(tuple(batch_shape), compiled=compiled)

    cluster_ids, s_masks = prepare_coupling_masks(
        num_channels, blocks, num_modes, clusters, device, dtype
    )

    # init cores and factors
    cores = th.zeros(
        (*batch_shape, blocks, *core_rank), device=device, dtype=dtype
    )  # (..., blocks,k0,...,k{D-1})
    factors = [
        th.randn(
            (*batch_shape, blocks, feature_shape[d], core_rank[d]),
            device=device,
            dtype=dtype,
        )
        for d in range(num_modes)
    ]  # list of (D) each (...,blocks,n_d,k_d)
    errors = []
    if return_errors:
        error = compute_errors_(X, cores, *factors)
        errors.append(error.cpu().tolist())

    # main loop
    start_time = time.process_time()
    R = X.clone()
    for k in range(blocks):
        core_k = cores.select(batch_dims, k)
        A_k = [factors[j].select(batch_dims, k) for j in range(num_modes)]
        T_k = reconstruct_btd_block_(core_k, *A_k)  # same shape as X
        R -= T_k

    for _ in range(iter_outer):
        for k in range(blocks):
            core_k = cores.select(batch_dims, k)
            A_k = [factors[j].select(batch_dims, k) for j in range(num_modes)]
            T_k_old = reconstruct_btd_block_(core_k, *A_k)
            R_k = R + T_k_old
            for _ in range(iter_inner):
                for d in range(num_modes):
                    Y = residual_mode_products[d](
                        R_k, *[A_k[j] for j in range(num_modes) if j != d]
                    )
                    Y = th.moveaxis(Y, d + batch_dims, batch_dims).reshape(
                        *batch_shape, feature_shape[d], -1
                    )
                    P = Y.shape[-1]
                    cid = cluster_ids[d][k]  # (M,)
                    S = s_masks[d][k]  # (C,M) or None

                    shared_mask = cid >= 0  # (M,) bool
                    local_mask = ~shared_mask
                    # A_kd = factors[d].select(batch_dims, k)  # (M,n_d,k_d)
                    # shared factors
                    if S is not None:
                        Y_sh = th.einsum("cm,mnk->cnk", S, Y)  # sum over members
                        if P == 1:
                            col_norm = th.linalg.norm(
                                Y_sh, dim=batch_dims, keepdim=True
                            ).clamp_min(1e-12)
                            # factors[d].select(batch_dims, k).copy_(Y_sh / col_norm)
                            U_sh = (Y_sh / col_norm)[..., : core_rank[d]]
                        else:
                            U, _, _ = th.linalg.svd(Y_sh, full_matrices=False)
                            # factors[d].select(batch_dims, k).copy_(U[..., :
                            # core_rank[d]])
                            U_sh = U[..., : core_rank[d]]
                        A_sh = U_sh[cid.clamp(min=0)]  # (M,n_d,k_d) with repeats
                        if shared_mask.any():
                            factors[d].select(batch_dims, k)[shared_mask] = A_sh[
                                shared_mask
                            ]
                    # local factors
                    if local_mask.any():
                        Y_loc = Y[local_mask]  # (Mloc,n_d,P)
                        if P == 1:
                            col_norm = th.linalg.norm(
                                Y_loc, dim=batch_dims, keepdim=True
                            ).clamp_min(1e-12)
                            U_loc = Y_loc / col_norm
                        else:
                            U, _, _ = th.linalg.svd(Y_loc, full_matrices=False)
                            U_loc = U[..., : core_rank[d]]
                        factors[d].select(batch_dims, k)[local_mask] = U_loc

            cores_k = multi_mode_product_D(
                R_k,
                *[factors[j].select(batch_dims, k) for j in range(num_modes)],
            )
            cores.select(batch_dims, k).copy_(cores_k)

            T_k_new = reconstruct_btd_block_(
                cores_k,
                *[factors[j].select(batch_dims, k) for j in range(num_modes)],
            )
            R += T_k_old - T_k_new

        if return_errors:
            elapsed = time.process_time() - start_time
            start_time = time.process_time()
            elapsed *= 1000  # ms
            error = compute_errors_(X, cores, *factors)
            vprint(
                verbose,
                f"Iter {_+1}/{iter_outer}, error {error}, time {elapsed:.1f} ms/outer it",
            )
            errors.append(error.cpu().tolist())

    if return_errors:
        return cores, factors, errors
    else:
        return cores, factors


@th.inference_mode()
def block_term_decomposition_clustering(
    X: th.Tensor,
    blocks: int,
    core_rank: List[int],
    sigma: float,
    affinity_threshold: float,
    iter_outer: int = 10,
    iter_inner: int = 10,
    num_random_ref: int = 10,
    n_clusters_max: int = 10,
    blocks_to_cluster: List[List[int]] = None,
    return_errors: bool = False,
    verbose: bool = False,
):
    """ """

    num_channels = X.shape[0]
    num_dims = X.ndim - 1  # assume first dim is channel dim
    n_s = X.shape[1:]

    if blocks_to_cluster is None:
        blocks_to_cluster = [list(range(blocks)) for _ in range(num_dims)]

    cores_ind, factors_ind, errors_ind = block_term_decomposition(
        X,
        blocks,
        core_rank,
        iter_outer,
        iter_inner,
        return_errors,
        batch_dims=1,
        verbose=verbose,
    )
    errors = {}
    if return_errors:
        errors["ind"] = errors_ind

    _, factors_reorder, _ = utils.reorder_blocks_batched(
        cores_ind, factors_ind, num_random_references=num_random_ref, verbose=verbose
    )
    vprint(verbose, "Computing affinity matrix...")
    affinity, dist, sigma = utils.compute_affinity_matrices_batched(
        factors_reorder, sigma, blocks_to_cluster
    )

    non_isolated_nodes, affinity_non_isolated = utils.exclude_isolated_nodes(
        affinity,
        threshold=affinity_threshold,
        blocks_to_cluster=blocks_to_cluster,
    )
    vprint(verbose, "Computing spectral clustering...")
    labels, n_clusters, eigvals = utils.spectral_clustering(
        affinity_non_isolated, n_clusters_max, blocks_to_cluster
    )
    clusters = utils.labels_to_clusters(num_channels, labels, non_isolated_nodes)
    compression_ratio = btd.c_ratio_cluster_block_term_decomposition(
        n_s, [core_rank for _ in range(blocks)], num_channels, clusters
    )
    # prototype_bases, factors_prot = compute_prototype_bases(factors_reorder, clusters)
    vprint(verbose, "Computing clustered BTDs...")
    cores, factors, errors_cl = coupled_block_term_decomposition(
        X,
        blocks,
        core_rank,
        clusters,
        iter_outer,
        iter_inner,
        return_errors,
        verbose=verbose,
    )
    if return_errors:
        errors["cl"] = errors_cl

    return {
        "cores_ind": cores_ind,
        "factors_ind": factors_ind,
        "cores": cores,
        "factors": factors,
        "clusters": clusters,
        "affinity": affinity,
        "distance": dist,
        "errors": errors,
        "c_ratio_cl": compression_ratio,
    }


# ########################################################################################
# ########################################################################################
# ONLINE BTD


@th.inference_mode()
def block_term_decomposition_online_mc(
    in_signal: th.Tensor,
    out_signals: th.Tensor,  # (M, I_x)
    tensor_shape: List[int],
    blocks: int,
    core_rank: List[int],
    shared_set: List[
        Tuple[int, int]
    ],  # list of (r, d) tuples indicating which factors are shared for the set of channels
    parameters: dict = {},
    true_tensors: List[th.Tensor] = None,
):

    device = in_signal.device
    if device == th.device("cpu"):
        qr_fn = th.linalg.qr
    elif device.type == "cuda" or device.type == "mps":
        qr_fn = utils.QR_mps_batched
    else:
        raise ValueError(f"Unsupported device type: {device}")

    dtype = in_signal.dtype

    len_sig = in_signal.shape[0]
    num_channels = out_signals.shape[1]
    num_modes = len(tensor_shape)
    len_ir = np.prod(tensor_shape)

    # learning rates
    fac_lr = parameters.get("fac_lr", 0.001)
    core_lr = parameters.get("core_lr", 0.001)
    # second-order momentum parameters
    fac_hess_rho = parameters.get("fac_hess_rho", 0.9)
    core_hess_rho = parameters.get("core_hess_rho", 0.9)
    # initialization and numerical stability
    core_nu = parameters.get("core_nu", 0.01)
    pow_init = parameters.get("factor_pow_init", 1.0)
    # Levenberg-Marquardt damping
    beta = parameters.get("beta", 1e-2)
    beta_decay = parameters.get("beta_decay", 0.99)
    beta_floor = parameters.get("beta_floor", 1e-6)
    beta_scale = parameters.get("beta_scale", 0.1)
    beta_averaging = parameters.get("beta_averaging", True)

    hop = parameters["hop_size"]
    fac_lr = parameters["fac_lr"]
    core_lr = parameters["core_lr"]
    fac_hess_rho = parameters.get("fac_hess_rho", 0.9)
    core_hess_rho = parameters.get("core_hess_rho", 0.9)
    eps = parameters.get("eps", 1e-8)
    beta = parameters.get("beta", 1e-2)
    gradient_batch = parameters.get("gradient_batch", 1)
    error_every = parameters.get("error_every", 100)
    verbose = parameters.get("verbose", True)
    compiled = parameters.get("compiled", False)

    # Build shared mask + r-index lists, once
    shared_mask = th.zeros(blocks, num_modes, dtype=th.bool, device=device)  # (R,D)
    for r, d in shared_set:
        shared_mask[r, d] = True

    r_shared_per_d = [
        th.nonzero(shared_mask[:, d], as_tuple=False).flatten() for d in range(num_modes)
    ]
    r_local_per_d = [
        th.nonzero(~shared_mask[:, d], as_tuple=False).flatten() for d in range(num_modes)
    ]
    rloc_mask_per_d = []
    rsh_mask_per_d = []
    for d in range(num_modes):
        rloc_mask = th.zeros(blocks, dtype=th.bool, device=device)
        rloc_mask[r_local_per_d[d]] = True
        rsh_mask = th.zeros(blocks, dtype=th.bool, device=device)
        rsh_mask[r_shared_per_d[d]] = (
            True  # or rsh_mask = ~rloc_mask if they’re complementary
        )
        rloc_mask_per_d.append(rloc_mask)
        rsh_mask_per_d.append(rsh_mask)

    # Precompile helpers
    residual_mode_products = []
    residual_contracted_products = []
    factor_direction_diags = []
    if compiled:
        print("Compiling helpers...")
        factor_update_ = factor_update  # doesn't compile yet
    else:
        print("Using non-compiled helpers...")
        factor_update_ = factor_update

    for d in range(num_modes):
        res_modes = [i for i in range(num_modes) if i != d]
        residual_mode_products.append(
            get_multimode_product(num_modes, tuple(res_modes), compiled=compiled)
        )
        residual_contracted_products.append(
            get_contracted_product(
                num_modes, tuple(res_modes), tuple(res_modes), compiled=compiled
            )
        )
        factor_direction_diags.append(
            get_factor_direction_diag(
                M=num_channels,
                R=blocks,
                rloc_mask=rloc_mask_per_d[d],
                rsh_mask=rsh_mask_per_d[d],
                compiled=compiled,
            )
        )

    # compute_errors_ = get_compute_errors((num_channels,), compiled=compiled)
    compute_errors_ = compute_errors
    core_update_ = get_core_update(num_modes, core_lr, core_hess_rho, beta, eps, compiled)
    multi_mode_product_D = get_multimode_product(
        num_modes, tuple(range(num_modes)), compiled=compiled
    )

    print("Initializing factors and cores...")
    nu = parameters.get("core_nu", 0.01)
    pow_init = parameters.get("factor_pow_init", 1.0)
    A_shared = {
        (r, d): th.randn(tensor_shape[d], core_rank[d], device=device, dtype=dtype)
        for (r, d) in shared_set
    }
    A_local = [
        th.randn(
            num_channels,
            blocks,
            tensor_shape[d],
            core_rank[d],
            device=device,
            dtype=dtype,
        )
        for d in range(num_modes)
    ]
    G = (
        th.randn(num_channels, blocks, *core_rank, device=device, dtype=dtype)
        * nu
        / math.sqrt(len_ir)
    )
    for d in range(num_modes):
        r_loc = r_local_per_d[d]
        r_sh = r_shared_per_d[d]
        if r_loc.numel() > 0:
            Al = A_local[d][:, r_loc]  # (M, Rloc, n_d, k_d)
            if Al.shape[-1] == 1:
                # single-column factor: just normalize columns
                col_norm = th.linalg.norm(Al, dim=-2, keepdim=True).clamp_min(1e-12)
                Al.div_(col_norm)
            else:
                Ql, _ = qr_fn(Al)  # Ql:(M,Rloc,n_d,k_d), Rl:(M,Rloc,k_d,k_d)
                Al.copy_(Ql)
        if r_sh.numel() > 0:
            for r in r_sh.tolist():
                As = A_shared[(r, d)]  # (n_d,k_d)
                if As.shape[-1] == 1:
                    # single-column factor: just normalize columns
                    col_norm = th.linalg.norm(As, dim=-2, keepdim=True).clamp_min(1e-12)
                    As.div_(col_norm)
                else:
                    Qs, _ = qr_fn(As.unsqueeze(0))  # (1,n_d,k_d), (1,k_d,k_d)
                    As = Qs.squeeze(0)
                    A_shared[(r, d)] = As
                A_local[d][:, r] = As.unsqueeze(0).expand(num_channels, -1, -1)

    A_shared_hess_row_diag = [
        th.ones(blocks, tensor_shape[d], device=device, dtype=dtype) * pow_init
        for d in range(num_modes)
    ]
    A_shared_hess_col_diag = [
        th.ones(blocks, core_rank[d], device=device, dtype=dtype) * pow_init
        for d in range(num_modes)
    ]
    A_local_hess_row_diag = [
        th.ones(num_channels, blocks, tensor_shape[d], device=device, dtype=dtype)
        * pow_init
        for d in range(num_modes)
    ]
    A_local_hess_col_diag = [
        th.ones(num_channels, blocks, core_rank[d], device=device, dtype=dtype) * pow_init
        for d in range(num_modes)
    ]
    dA_local_acc = [th.zeros_like(A_local[d]) for d in range(num_modes)]
    dA_shared_acc = [
        th.zeros(blocks, tensor_shape[d], core_rank[d], device=device, dtype=dtype)
        for d in range(num_modes)
    ]
    G_hess_diag = (
        th.ones(num_channels, blocks, *core_rank, device=device, dtype=dtype) * pow_init
    )

    windows = in_signal.unfold(0, len_ir, hop)  # last dim stride is 1
    rev_idx = th.arange(len_ir - 1, -1, -1, device=in_signal.device)
    windows = windows.index_select(-1, rev_idx)  # one-time cost
    errors = []
    iter_idx = 0
    start_time = time.process_time()
    print("Starting online updates...")
    for n in range(len_ir, len_sig - hop, hop):
        t = (n - len_ir) // hop
        X = windows[t].view(*tensor_shape)  # view, not copy
        # X = in_signal[n - I : n].flip(dims=[0]).reshape(n_s)
        y_n = out_signals[n - 1, :]

        A_eff = build_A_eff(
            num_modes, A_local, A_shared, r_shared_per_d
        )  # effective factors

        # Compute current estimate and residual
        X_br = (
            X.unsqueeze(0).unsqueeze(0).expand(num_channels, blocks, *X.shape)
        )  # (M,R,n0,n1,n2) view
        W = multi_mode_product_D(X_br, *A_eff)  # (M,R,k0,k1,k2) projected
        y_mr = (W * G).flatten(2).sum(2)  # (M,R) inner product with cores
        y_hat = y_mr.sum(1)  # (M,) sum over R
        e = y_n - y_hat

        for d in range(num_modes):
            Z_d = residual_mode_products[d](
                X.unsqueeze(0).unsqueeze(0).expand(num_channels, blocks, *X.shape),
                *[A_eff[j] for j in range(num_modes) if j != d],
            )
            Phi_d = residual_contracted_products[d](Z_d, G)
            d_loc, d_sh = factor_direction_diags[d](
                Phi_d,
                e,
                row_m2_local=A_local_hess_row_diag[d],
                col_m2_local=A_local_hess_col_diag[d],
                row_m2_shared=A_shared_hess_row_diag[d],  # see note below
                col_m2_shared=A_shared_hess_col_diag[d],
                fac_lr=fac_lr,
                rho=fac_hess_rho,
                beta=beta,
                eps=eps,
            )
            dA_local_acc[d] += d_loc
            dA_shared_acc[d] += d_sh

        if iter_idx > 0 and iter_idx % gradient_batch == 0:
            factor_update_(
                A_local,
                A_shared,
                dA_local_acc,
                dA_shared_acc,
                r_shared_per_d,
                G,
                qr_fn=qr_fn,
            )

        A_eff = build_A_eff(num_modes, A_local, A_shared, r_shared_per_d)

        W = multi_mode_product_D(X_br, *A_eff)  # (M,R,k0,k1,k2) projected
        y_mr = (W * G).flatten(2).sum(2)  # (M,R) inner with cores
        y_hat = y_mr.sum(1)  # (M,) sum over R
        e = y_n - y_hat
        # e, W, y_mr, y_hat = compute_residuals(len_ir, num_channels, X, A_local, G, y_n)

        core_update_(W, e, G, G_hess_diag)

        if verbose and (iter_idx % error_every == 0):
            elapsed = time.process_time() - start_time
            elapsed /= error_every
            elapsed *= 1000  # ms per iter
            start_time = time.process_time()
            if true_tensors is not None:
                rel_err = (
                    compute_errors_(true_tensors, G, *A_eff, batch_dims=1).cpu().tolist()
                )
                print(
                    f"\rIteration {iter_idx}, rel err (per channel): {rel_err}, time: {elapsed:.2f}ms/it",
                    end="",
                )
                errors.append(rel_err)
        iter_idx += 1

    return G, A_local, errors


@th.inference_mode()
def block_term_decomposition_online_node(
    in_signal: th.Tensor,
    out_signals: th.Tensor,
    tensor_shape: List[int],
    num_blocks: int,
    core_rank: List[int],
    num_nodes: int,
    node_map: th.Tensor,
    mic_map: th.Tensor,
    mixing_matrices: Dict[Tuple[int, int], th.Tensor],
    priors: Dict[Tuple[int, int], th.Tensor] = {},
    parameters: dict = {},
    true_tensors: List[th.Tensor] = None,
    error_list: List[float] = None,
):

    device = in_signal.device
    if device == th.device("cpu"):
        qr_fn = th.linalg.qr
    elif device.type == "cuda" or device.type == "mps":
        qr_fn = utils.QR_mps_batched
    else:
        raise ValueError(f"Unsupported device type: {device}")

    # ####################################################################################
    # Initialize parameters
    ######################################################################################
    dtype = in_signal.dtype

    # general parameters
    len_sig = in_signal.shape[0]
    num_channels = out_signals.shape[1]
    num_modes = len(tensor_shape)
    len_ir = int(np.prod(tensor_shape))

    # learning rates
    fac_lr = parameters.get("fac_lr", 0.001)
    core_lr = parameters.get("core_lr", 0.001)
    # second-order momentum parameters
    fac_hess_rho = parameters.get("fac_hess_rho", 0.9)
    core_hess_rho = parameters.get("core_hess_rho", 0.9)
    # initialization and numerical stability
    core_nu = parameters.get("core_nu", 0.01)
    pow_init = parameters.get("factor_pow_init", 1.0)
    # Levenberg-Marquardt damping
    beta = parameters.get("beta", 1e-2)
    beta_decay = parameters.get("beta_decay", 0.99)
    beta_floor = parameters.get("beta_floor", 1e-6)
    beta_scale = parameters.get("beta_scale", 0.1)
    beta_averaging = parameters.get("beta_averaging", True)

    # regularization parameters
    # RALS/Tikhonov penalty weight
    gamma = parameters.get("gamma", 0.1)
    # prior penalty weight
    eta = parameters.get("eta", 0.0)
    # Laplacian penalty weight
    tau = parameters.get("tau", 0.0)

    # hop size for processing the input signal
    hop_size = parameters.get("hop_size", 1)
    # how many iterations to accumulate gradients over
    gradient_batch = parameters.get("gradient_batch", 1)
    # Consensus penalty every mix_every iterations
    mix_every = parameters.get("mix_every", 1) * gradient_batch
    # Orthogonalization of factors every orth_every iterations
    orth_every = parameters.get("orth_every", 1) * gradient_batch
    # Error computation every error_every iterations
    error_every = parameters.get("error_every", 10) * gradient_batch

    # if this is true, we initialize the factors and cores with the priors given
    init_with_priors = parameters.get("init_with_priors", False)
    # if this is true, we keep the prior factors fixed during the updates (only update others)
    fix_priors = parameters.get("fix_priors", False)
    if fix_priors:
        eta = 0.0  # no need to have prior penalty if we fix the priors

    # small constant to avoid division by zero
    eps = parameters.get("eps", 1e-8)
    # bookkeeping
    verbose = parameters.get("verbose", True)
    compiled = parameters.get("compiled", False)

    kron_hess = parameters.get("kron_hessian", (True, False))  # (factors, cores)

    # ####################################################################################
    # Initialize coupling masks and weight matrices
    ######################################################################################
    node_map = node_map.to(device).to(th.long)
    W_on = {}
    for (r, d), W in mixing_matrices.items():
        if not (0 <= r < num_blocks and 0 <= d < num_modes):
            raise ValueError(
                f"(r,d)=({r},{d}) out of range R={num_blocks}, D={num_modes}"
            )
        if W.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"w_mix[(r,d)] must be {(num_nodes, num_nodes)}, got {tuple(W.shape)}"
            )
        W_on[(r, d)] = W.to(device=device, dtype=dtype).clone()

    node_to_mic_per_d_map: List[th.Tensor] = []
    node_active_idx_for_mic_per_d: List[th.Tensor] = []
    counts_per_d: List[th.Tensor] = []

    node_active_per_d_mask: List[th.Tensor] = [
        th.zeros((num_nodes, num_blocks), dtype=th.bool, device=device)
        for _ in range(num_modes)
    ]
    node_update_per_d_mask: List[th.Tensor] = [
        th.zeros((num_nodes, num_blocks), dtype=th.bool, device=device)
        for _ in range(num_modes)
    ]
    mic_shared_per_d_mask: List[th.Tensor] = [
        th.zeros((num_channels, num_blocks), dtype=th.bool, device=device)
        for _ in range(num_modes)
    ]

    for (r, d), W in W_on.items():
        degree = W.sum(dim=1)
        for node_idx, deg in enumerate(degree):
            if deg > 0:
                node_active_per_d_mask[d][node_idx, r] = True
                mic_shared_per_d_mask[d][mic_map[node_idx], r] = True
            W[node_idx, node_idx] = 0

    # ####################################################################################
    # Initialize factors and cores
    ######################################################################################
    print("Initializing factors and cores...")
    B_node_ = [
        th.randn(
            num_nodes,
            num_blocks,
            tensor_shape[d],
            core_rank[d],
            device=device,
            dtype=dtype,
        )
        * 0.01
        for d in range(num_modes)
    ]
    for d in range(num_modes):
        # for the active nodes only, initialize properly
        if node_active_per_d_mask[d].sum() > 0:
            As = B_node_[d]
            if As.shape[-1] == 1:
                col_norm = th.linalg.norm(As, dim=-2, keepdim=True).clamp_min(1e-12)
                As = As / col_norm
            else:
                Qs, _ = qr_fn(As)  # batched QR over active nodes: Qs:(N_active,n_d,k_d)
                As = Qs
            B_node_[d] = As

    B_priors_ = [th.zeros_like(B_node_[d]) for d in range(num_modes)]

    # ####################################################################################
    # Initialize with priors if provided
    # check if the priors have the correct dimensions and set them up in appropriate
    # format for easy access in updates.
    # NO individual prior for local factors, only for node factors
    for (r, d), prior_list in priors.items():
        for prior_fac, nodes in prior_list:
            if prior_fac.shape != (tensor_shape[d], core_rank[d]):
                raise ValueError(
                    f"Prior factor for (r,d)=({r},{d}) must have shape {(tensor_shape[d], core_rank[d])},",
                    f"got {tuple(prior_fac.shape)}",
                )
            if init_with_priors:
                B_node_[d][nodes, r] = prior_fac
                if (
                    fix_priors
                ):  # we keep the prior factors fixed during updates, have to mask them out later
                    node_update_per_d_mask[d][nodes, r] = True
            if eta > 0.0:
                B_priors_[d][nodes, r] = prior_fac

    w_per_d = []
    mic_local_per_d_mask = [~ms for ms in mic_shared_per_d_mask]
    node_update_per_d_mask_flat = []
    for d in range(num_modes):
        # need a map that's between masked mics and masked nodes (Msh x Rsh <-> Nact x Rsh)
        mic_m, mic_r = th.nonzero(mic_shared_per_d_mask[d], as_tuple=True)
        node_n, node_r = th.nonzero(node_active_per_d_mask[d], as_tuple=True)
        target_n = node_map[mic_m]
        target_r = mic_r
        k_node = node_n.numel()
        node_idx_flattened = node_n * num_blocks + node_r
        node_lookup = th.full(
            (num_nodes * num_blocks,), -1, device=node_map.device, dtype=th.long
        )
        node_lookup[node_idx_flattened] = th.arange(k_node, device=node_map.device)
        mic_target_flattened = target_n * num_blocks + target_r
        node_active_idx_for_mic_per_d.append(node_lookup[mic_target_flattened])

        lin_map = th.full(
            (num_nodes, num_blocks),
            -1,
            dtype=th.long,
            device=node_active_per_d_mask[d].device,
        )
        n_idx, r_idx = th.nonzero(node_active_per_d_mask[d], as_tuple=True)  # (P,)
        lin = th.arange(n_idx.numel(), device=node_active_per_d_mask[d].device)
        lin_map[n_idx, r_idx] = lin
        node_to_mic_per_d_map.append(lin_map)

        # compute flattened mask of shared factors that are fixed due to priors
        # needs to be able to index d_shared_acc, which is (N_active x R_shared,n_d,k_d)
        if fix_priors:
            node_update_per_d_mask_flat.append(
                node_update_per_d_mask[d][node_active_per_d_mask[d]]
            )
        else:
            node_update_per_d_mask_flat.append(
                th.zeros(
                    (k_node,), dtype=th.bool, device=node_active_per_d_mask[d].device
                )
            )

        # counts per node (for normalization in updates)
        counts = (
            th.bincount(node_map, minlength=num_nodes)
            .clamp_min(1)
            .unsqueeze(1)
            .expand(num_nodes, num_blocks)[node_active_per_d_mask[d]]
        )  # count how many channels per node
        if counts.ndim == 1:
            counts = counts.unsqueeze(1)
        counts_per_d.append(counts)

        # build weight matrix per d over active nodes only
        w_d = th.zeros((k_node, k_node), device=device, dtype=dtype)
        for r in node_r.unique().tolist():
            W = W_on[(r, d)]
            idx = (node_r == r).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            nodes_r = node_n[idx]
            W_rr = W[nodes_r][:, nodes_r]
            w_d[idx[:, None], idx[None, :]] = W_rr
        w_per_d.append(w_d)

    # init final factors and priors after masking
    B_node = [B_node_[d][node_active_per_d_mask[d]].clone() for d in range(num_modes)]
    B_priors = [B_priors_[d][node_active_per_d_mask[d]].clone() for d in range(num_modes)]
    del B_node_  # free memory
    del B_priors_  # free memory

    # initialize local mic factors
    U_local__ = [
        th.randn(
            num_channels,
            num_blocks,
            tensor_shape[d],
            core_rank[d],
            device=device,
            dtype=dtype,
        )[mic_local_per_d_mask[d]]
        * 0.01
        for d in range(num_modes)
    ]
    for d in range(num_modes):
        if mic_local_per_d_mask[d].sum() > 0:
            U_local_ = U_local__[d]
            if U_local_.shape[-1] == 1:
                col_norm = th.linalg.norm(U_local_, dim=-2, keepdim=True).clamp_min(1e-12)
                U_local_.div_(col_norm)
            else:
                Ql, _ = qr_fn(U_local_)
                U_local_ = Ql
            U_local__[d] = U_local_
    U_local = [U_local__[d].clone() for d in range(num_modes)]
    del U_local__  # free memory
    gc.collect()
    if device.type == "cuda":
        th.cuda.empty_cache()

    # initialize cores
    cores = (
        th.randn(num_channels, num_blocks, *core_rank, device=device, dtype=dtype)
        * core_nu
        / math.sqrt(len_ir)
    )

    # Initialize second-order diagonal approximations
    if not kron_hess[0]:
        print("Using diagonal Hessian approximations...")
        init_ = [
            th.ones(num_nodes, num_blocks, tensor_shape[d], device=device, dtype=dtype)
            * pow_init
            for d in range(num_modes)
        ]
        col_node_ema = [
            init_[d][node_active_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

        init_ = [
            th.ones(num_nodes, num_blocks, core_rank[d], device=device, dtype=dtype)
            * pow_init
            for d in range(num_modes)
        ]
        row_node_ema = [
            init_[d][node_active_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

        init_ = [
            th.ones(num_channels, num_blocks, tensor_shape[d], device=device, dtype=dtype)
            * pow_init
            for d in range(num_modes)
        ]
        col_local_ema = [
            init_[d][mic_local_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

        init_ = [
            th.ones(num_channels, num_blocks, core_rank[d], device=device, dtype=dtype)
            * pow_init
            for d in range(num_modes)
        ]
        row_local_ema = [
            init_[d][mic_local_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

    else:
        print("Using Kronecker Hessian approximations...")
        init_ = [
            th.eye(tensor_shape[d], device=device, dtype=dtype).repeat(
                num_nodes, num_blocks, 1, 1
            )
            * pow_init
            for d in range(num_modes)
        ]
        col_node_ema = [
            init_[d][node_active_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

        init_ = [
            th.eye(core_rank[d], device=device, dtype=dtype).repeat(
                num_nodes, num_blocks, 1, 1
            )
            * pow_init
            for d in range(num_modes)
        ]
        row_node_ema = [
            init_[d][node_active_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

        init_ = [
            th.eye(tensor_shape[d], device=device, dtype=dtype).repeat(
                num_channels, num_blocks, 1, 1
            )
            * pow_init
            for d in range(num_modes)
        ]
        col_local_ema = [
            init_[d][mic_local_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

        init_ = [
            th.eye(core_rank[d], device=device, dtype=dtype).repeat(
                num_channels, num_blocks, 1, 1
            )
            * pow_init
            for d in range(num_modes)
        ]
        row_local_ema = [
            init_[d][mic_local_per_d_mask[d]].clone() for d in range(num_modes)
        ]
        init_.clear()
        del init_  # free memory
        gc.collect()
        if device.type == "cuda":
            th.cuda.empty_cache()

    if not kron_hess[1]:
        core_ema = (
            th.ones(num_channels, num_blocks, *core_rank, device=device, dtype=dtype)
            * pow_init
        )
    else:
        core_ema = [
            (th.eye(core_rank[d], device=device, dtype=dtype) * pow_init).repeat(
                num_channels, num_blocks, 1, 1
            )
            for d in range(num_modes)
        ]

    # Initialize gradient accumulators
    d_local_acc = [th.zeros_like(U_local[d]) for d in range(num_modes)]
    d_node_acc = [th.zeros_like(B_node[d]) for d in range(num_modes)]

    # Initialize EMA for LM damping
    fac_beta_ema = [
        th.ones(num_channels, num_blocks, device=device, dtype=dtype) * beta
        for d in range(num_modes)
    ]
    core_beta_ema = th.ones(num_channels, num_blocks, device=device, dtype=dtype) * beta

    # ####################################################################################
    # Initialize helper functions
    ######################################################################################
    residual_mode_products = []
    residual_contracted_products = []
    factor_direction = []
    node_updates = []
    local_updates = []
    node_orthonorm = []
    local_orthonorm = []
    if compiled:
        print("Compiling helpers...")
    else:
        print("Using non-compiled helpers...")

    for d in range(num_modes):
        res_modes = [i for i in range(num_modes) if i != d]
        residual_mode_products.append(
            get_multimode_product(num_modes, tuple(res_modes), compiled=compiled)
        )
        residual_contracted_products.append(
            get_contracted_product(
                num_modes, tuple(res_modes), tuple(res_modes), compiled=compiled
            )
        )
        if not kron_hess[0]:
            fn_ = get_factor_direction_diag_hier
        else:
            fn_ = get_factor_direction_kron_hier

        # per-mode and per-side forgetting factor
        stride = 1
        for d_ in range(d):
            stride *= tensor_shape[d_]
        fac_hess_rho_d_col = fac_hess_rho ** (1 / stride)
        fac_hess_rho_d_row = fac_hess_rho ** (1 / gradient_batch)
        factor_direction.append(
            fn_(
                num_channels=num_channels,
                num_nodes=num_nodes,
                blocks=num_blocks,
                mic_local_mask=mic_local_per_d_mask[d],
                node_active_mask=node_active_per_d_mask[d],
                node_active_idx_for_mic=node_active_idx_for_mic_per_d[d],
                counts=counts_per_d[d],
                fac_lr=fac_lr,
                rho_col=fac_hess_rho_d_col,
                rho_row=fac_hess_rho_d_row,
                beta=beta,
                beta_decay=beta_decay,
                beta_floor=beta_floor,
                beta_scale=beta_scale,
                beta_averaging=beta_averaging,
                eps=eps,
                compiled=compiled,
            )
        )
        node_updates_, local_updates_, node_orthonorm_, local_orthonorm_ = (
            get_factor_updates_tangent(
                d=d,
                n_d=tensor_shape[d],
                k_d=core_rank[d],
                mic_local_mask=mic_local_per_d_mask[d],
                node_active_mask=node_active_per_d_mask[d],
                node_active_idx_for_mic=node_active_idx_for_mic_per_d[d],
                priors=B_priors[d],
                w_mix=w_per_d[d],
                qr_fn=qr_fn,
                tau=tau,
                gamma=gamma,
                eta=eta,
                compiled=compiled,
            )
        )
        node_updates.append(node_updates_)
        local_updates.append(local_updates_)
        node_orthonorm.append(node_orthonorm_)
        local_orthonorm.append(local_orthonorm_)

    compute_errors_ = compute_errors
    if kron_hess[1]:
        core_update_ = get_core_kron_update(
            num_modes,
            core_rank,
            core_lr,
            core_hess_rho,
            beta,
            beta_decay,
            beta_floor,
            beta_scale,
            beta_averaging,
            eps,
            compiled,
        )
    else:
        core_update_ = get_core_update(
            num_modes,
            core_lr,
            core_hess_rho,
            beta,
            beta_decay,
            beta_floor,
            beta_scale,
            beta_averaging,
            eps,
            compiled,
        )
    multi_mode_product_D = get_multimode_product(
        num_modes, tuple(range(num_modes)), compiled=compiled
    )

    # ####################################################################################
    # Online updates
    ######################################################################################
    # windows = in_signal.unfold(0, len_ir, hop_size)  # last dim stride is 1
    # rev_idx = th.arange(len_ir - 1, -1, -1, device=in_signal.device)
    # windows = windows.index_select(-1, rev_idx)  # one-time cost
    errors = error_list if error_list is not None else []
    iter_idx = 0
    start_time = time.perf_counter()
    print("Starting online updates...")
    for n in range(len_ir, len_sig - hop_size, hop_size):
        t = (n - len_ir) // hop_size
        # X = windows[t].view(*tensor_shape)  # view, not copy
        X = in_signal[n - len_ir : n].flip(dims=[0]).reshape(tensor_shape)
        y_n = out_signals[n - 1, :]

        A_eff = build_A_eff_hier(
            num_modes,
            num_blocks,
            B_node,
            U_local,
            mic_local_per_d_mask,
            node_to_mic_per_d_map,
            node_map,
        )

        # Compute current estimate and residual
        X_br = X.unsqueeze(0).unsqueeze(0).expand(num_channels, num_blocks, *X.shape)
        W = multi_mode_product_D(X_br, *A_eff)
        y_mr = (W * cores).flatten(2).sum(2)
        y_hat = y_mr.sum(1)
        e = y_n - y_hat

        for d in range(num_modes):
            Z_d = residual_mode_products[d](
                X.unsqueeze(0).unsqueeze(0).expand(num_channels, num_blocks, *X.shape),
                *[A_eff[j] for j in range(num_modes) if j != d],
            )
            Phi_d = residual_contracted_products[d](Z_d, cores)
            d_loc, d_sh = factor_direction[d](
                Phi_d,
                e,
                row_local_ema=row_local_ema[d],
                col_local_ema=col_local_ema[d],
                row_node_ema=row_node_ema[d],
                col_node_ema=col_node_ema[d],
                beta_ema=fac_beta_ema[d],
            )

            d_local_acc[d] += d_loc / gradient_batch
            if d_sh is not None:
                # set the gradient to zero for fixed prior factors
                if fix_priors:
                    d_sh[node_update_per_d_mask_flat[d]] = 0.0
                d_node_acc[d] += d_sh / gradient_batch
        for d in range(num_modes):
            if (iter_idx % gradient_batch) == 0:
                node_updates[d](
                    B_node[d],
                    d_node_acc[d],
                )
                local_updates[d](
                    U_local[d],
                    d_local_acc[d],
                )
            if (iter_idx % orth_every) == 0:
                node_orthonorm[d](
                    B_node[d],
                    cores,
                )
                local_orthonorm[d](
                    U_local[d],
                    cores,
                )

        A_eff = build_A_eff_hier(
            num_modes,
            num_blocks,
            B_node,
            U_local,
            mic_local_per_d_mask,
            node_to_mic_per_d_map,
            node_map,
        )

        W = multi_mode_product_D(X_br, *A_eff)
        y_mr = (W * cores).flatten(2).sum(2)
        y_hat = y_mr.sum(1)
        e = y_n - y_hat
        core_update_(W, e, cores, core_ema, core_beta_ema)

        if verbose and (iter_idx % error_every == 0):
            elapsed = time.perf_counter() - start_time
            elapsed /= error_every
            elapsed *= 1000  # ms per iter
            start_time = time.perf_counter()
            if true_tensors is not None:
                rel_err = (
                    compute_errors_(true_tensors, cores, *A_eff, batch_dims=1)
                    .cpu()
                    .tolist()
                )
                print(
                    f"Iteration {iter_idx}, rel err (per channel): {20*np.log10(rel_err)}, time: {elapsed:.2f}ms/it"
                )
                errors.append(rel_err)
        iter_idx += 1

    return cores, A_eff, errors


# @dataclass
# class KPGNoBTDConfig:
#     tensor_shape: List[int]
#     num_blocks: int
#     core_rank: List[int]
#     num_nodes: int
#     node_map: th.Tensor
#     mic_map: th.Tensor
#     mixing_matrices: Dict[Tuple[int, int], th.Tensor]
#     priors: Dict[Tuple[int, int], th.Tensor] = {}
#     parameters: dict = {}
#     dtype: th.dtype = th.float32
#     device: th.device | None = None

#     def get_c_ratio(self):
#         pass


# class KPGNoBTD:
#     def __init__(self, cfg: KPGNoBTDConfig):
#         self.cfg = cfg
#         if self.cfg.device == th.device("cpu"):
#             self.qr_fn = th.linalg.qr
#         elif self.cfg.device.type == "cuda" or self.cfg.device.type == "mps":
#             self.qr_fn = utils.QR_mps_batched
#         else:
#             raise ValueError(f"Unsupported device type: {self.cfg.device}")
#         # len_sig = in_signal.shape[0]
#         num_channels = out_signals.shape[1]
#         num_modes = len(self.cfg.tensor_shape)
#         len_ir = int(np.prod(tensor_shape))

#     def step()
