from functools import lru_cache
from typing import List, Tuple, Dict
import time
import numpy as np

from utils import (
    compute_prototype_bases,
    exclude_isolated_nodes,
    labels_to_clusters,
    mode_product,
    mode_product_compiled,
    mode_product_batch,
    mode_product_batch_compiled,
    residual_mode_product,
    residual_mode_product_compiled,
    spectral_clustering,
    unfold_tensor,
    fold_tensor,
    reorder_factors,
    compute_affinity_matrix,
    inner_product,
    outer_product,
    inner_product_compiled,
    outer_product_compiled,
    contracted_product,
    contracted_product_compiled,
)
from tucker import reconstruct_tucker
import torch as th


def c_ratio_block_term_decomposition(
    n_s: List[int],
    block_ranks: List[List[int]],
    channels: int = 1,
    shared: List[Tuple[int, int]] = [],
) -> float:
    """
    Computes the compression ratio for the block term decomposition (BTD) given the tensor
    dimensions and block ranks.
    """
    coeffs = 0
    D = len(n_s)
    K = len(block_ranks)
    for k in range(K):
        if bool(
            np.prod(block_ranks[k]) > 1
        ):  # onlyy if not scalar (otherwise can be absorbed)
            coeffs += np.prod(block_ranks[k]) * channels  # cores
        for d in range(D):
            if (k, d) in shared:
                coeffs += n_s[d] * block_ranks[k][d]  # shared factor
            else:
                coeffs += channels * n_s[d] * block_ranks[k][d]  # non-shared factors
    return 1 - coeffs / (channels * np.prod(n_s))


def get_rank_from_c_ratio(
    c_ratio: float, n_s: List[int], core_dims: List[int], channels: int
) -> int:
    """
    Estimates the rank from the compression ratio. (no shared factors)
    """
    coeffs = 0
    # use bisection to find the rank
    low = 1
    high = 1000  # maximum possible rank
    while low < high:
        mid = (low + high) // 2
        if (
            c_ratio_block_term_decomposition(n_s, [core_dims] * mid, channels=channels)
            >= c_ratio
        ):
            low = mid + 1
        else:
            high = mid
    best_r = max(low - 1, 1)
    return best_r


def c_ratio_cluster_block_term_decomposition(
    n_s: List[int],
    block_ranks: List[List[int]],
    channels: int,
    clusters: Dict[int, Dict[int, Dict[int, List[int]]]],
) -> float:
    """
    Compute the compression rate for cluster-based block term decomposition.
    """
    coeffs = 0
    num_modes = len(n_s)
    num_blocks = len(block_ranks)
    for r in range(num_blocks):
        if bool(
            np.prod(block_ranks[r]) > 1
        ):  # if the core is scalar it can be absorbed into factors and doesn't need to be counted
            coeffs += np.prod(block_ranks[r]) * channels  # cores
    for d in range(num_modes):
        if d in clusters and len(clusters[d]) > 0:
            for r in range(num_blocks):
                if r in clusters[d] and len(clusters[d][r]) > 0:
                    for c, members in clusters[d][r].items():
                        coeffs += n_s[d] * block_ranks[r][d]  # shared factor
                for m in range(channels):
                    if r in clusters[d] and any(
                        m in members for members in clusters[d][r].values()
                    ):
                        continue
                    coeffs += n_s[d] * block_ranks[r][d]  # non-shared factors
        else:
            for r in range(num_blocks):
                coeffs += channels * n_s[d] * block_ranks[r][d]  # non-shared factors
    return 1 - coeffs / (channels * np.prod(n_s))


def reconstruct_block_term_decomposition(
    cores: List[th.Tensor], factors: List[List[th.Tensor]]
) -> th.Tensor:
    n_s = [factors[0][d].shape[0] for d in range(cores[0].ndim)]
    tensor = th.zeros(n_s, device=cores[0].device, dtype=cores[0].dtype)
    for k in range(len(cores)):
        tensor += reconstruct_tucker(cores[k], factors[k])
    return tensor


reconstruct_block_term_decomposition_compiled = th.compile(
    reconstruct_block_term_decomposition, fullgraph=True
)


def block_term_decomposition(
    tensor: th.Tensor,
    block_ranks: List[List[int]],
    iter_outer: int = 20,
    iter_inner: int = 20,
    return_errors: bool = False,
) -> Tuple[List[th.Tensor], List[List[th.Tensor]]]:
    device = tensor.device
    dtype = tensor.dtype

    D = tensor.ndim
    K = len(block_ranks)

    cores = [th.zeros(block_ranks[k], device=device, dtype=dtype) for k in range(K)]
    factors = [
        [
            th.randn(tensor.shape[d], block_ranks[k][d], device=device, dtype=dtype)
            for d in range(D)
        ]
        for k in range(K)
    ]
    errors = []
    if return_errors:
        reconstructed_tensor = reconstruct_block_term_decomposition(cores, factors)
        error = th.norm(tensor - reconstructed_tensor) / th.norm(tensor)
        errors.append(error.item())

    for outer in range(iter_outer):
        for k in range(K):
            residual_tensor = tensor.clone()
            for l in range(K):
                if k == l:
                    continue
                residual_tensor -= reconstruct_tucker(cores[l], factors[l])

            for inner in range(iter_inner):
                for d in range(D):
                    Y = unfold_tensor(
                        residual_mode_product(residual_tensor, factors[k], mode=d), mode=d
                    )
                    U, _, _ = th.linalg.svd(Y, full_matrices=False)
                    factors[k][d] = U[:, : block_ranks[k][d]]

            cores[k] = mode_product_batch(residual_tensor, factors[k], list(range(D)))

        if return_errors:
            reconstructed_tensor = reconstruct_block_term_decomposition(cores, factors)
            error = th.norm(tensor - reconstructed_tensor) / th.norm(tensor)
            errors.append(error.item())

    if return_errors:
        return cores, factors, errors
    else:
        return cores, factors


def mc_block_term_decomposition(
    tensors: List[th.Tensor],
    block_ranks: List[List[int]],
    shared: List[Tuple[int, int]],
    iter_outer: int = 10,
    iter_inner: int = 10,
    return_errors: bool = False,
) -> Tuple[List[List[th.Tensor]], List[List[List[th.Tensor]]]]:
    device = tensors[0].device
    dtype = tensors[0].dtype

    assert np.all(
        [tensors[0].shape == tensor.shape for tensor in tensors]
    ), "All tensors must have the same shape"

    M = len(tensors)
    D = tensors[0].ndim
    K = len(block_ranks)

    cores = [
        [th.zeros(block_ranks[k], device=device, dtype=dtype) for k in range(K)]
        for _ in range(M)
    ]
    factors = [
        [
            [
                th.randn(tensor.shape[d], block_ranks[k][d], device=device, dtype=dtype)
                for d in range(D)
            ]
            for k in range(K)
        ]
        for tensor in tensors
    ]
    errors = []
    if return_errors:
        errors.append([])
        for tensor_, cores_, factors_ in zip(tensors, cores, factors):
            reconstructed_tensor = reconstruct_block_term_decomposition(cores_, factors_)
            error = th.norm(tensor_ - reconstructed_tensor) / th.norm(tensor_)
            errors[-1].append(error.item())

    for _ in range(iter_outer):
        for k in range(K):
            residuals_m = []
            for m in range(M):
                residual_tensor = tensors[m].clone()
                for l in range(K):
                    if k == l:
                        continue
                    residual_tensor -= reconstruct_tucker(cores[m][l], factors[m][l])
                residuals_m.append(residual_tensor)

            for _ in range(iter_inner):
                for d in range(D):
                    if (k, d) in shared:
                        Y = sum(
                            unfold_tensor(
                                residual_mode_product(
                                    residuals_m[m], factors[m][k], mode=d
                                ),
                                mode=d,
                            )
                            for m in range(M)
                        )
                        U, _, _ = th.linalg.svd(Y, full_matrices=False)
                        shared_factors = U[:, : block_ranks[k][d]]
                        for m in range(M):
                            factors[m][k][d] = shared_factors
                    else:
                        for m in range(M):
                            Y = unfold_tensor(
                                residual_mode_product(
                                    residuals_m[m], factors[m][k], mode=d
                                ),
                                mode=d,
                            )
                            U, _, _ = th.linalg.svd(Y, full_matrices=False)
                            factors[m][k][d] = U[:, : block_ranks[k][d]]

            for m in range(M):
                cores[m][k] = mode_product_batch(
                    residuals_m[m], factors[m][k], list(range(D))
                )

        if return_errors:
            errors.append([])
            for tensor_, cores_, factors_ in zip(tensors, cores, factors):
                reconstructed_tensor = reconstruct_block_term_decomposition(
                    cores_, factors_
                )
                error = th.norm(tensor_ - reconstructed_tensor) / th.norm(tensor_)
                errors[-1].append(error.item())

    if return_errors:
        return cores, factors, errors
    else:
        return cores, factors


def mc_block_term_decomposition_prot(
    tensors: List[th.Tensor],
    block_ranks: List[List[int]],
    clusters: Dict[int, Dict[int, Dict[int, List[int]]]],
    factors: List[List[List[th.Tensor]]],
    cores: List[List[th.Tensor]],
    iter_outer: int = 10,
    iter_inner: int = 10,
    return_errors: bool = False,
) -> Tuple[List[List[th.Tensor]], List[List[List[th.Tensor]]]]:

    assert np.all(
        [tensors[0].shape == tensor.shape for tensor in tensors]
    ), "All tensors must have the same shape"

    M = len(tensors)
    D = tensors[0].ndim
    R = len(block_ranks)

    errors = []
    if return_errors:
        errors.append([])
        for tensor_, cores_, factors_ in zip(tensors, cores, factors):
            reconstructed_tensor = reconstruct_block_term_decomposition(cores_, factors_)
            error = th.norm(tensor_ - reconstructed_tensor) / th.norm(tensor_)
            errors[-1].append(error.item())

    for _ in range(iter_outer):
        for r in range(R):
            residuals_m = []
            for m in range(M):
                residual_tensor = tensors[m].clone()
                for l in range(R):
                    if r == l:
                        continue
                    residual_tensor -= reconstruct_tucker(cores[m][l], factors[m][l])
                residuals_m.append(residual_tensor)

            for _ in range(iter_inner):
                for d in range(D):
                    if r in clusters[d] and len(clusters[d][r]) > 0:
                        for c, members in clusters[d][r].items():
                            Y = sum(
                                unfold_tensor(
                                    residual_mode_product(
                                        residuals_m[m], factors[m][r], mode=d
                                    ),
                                    mode=d,
                                )
                                for m in members
                            )
                            U, _, _ = th.linalg.svd(Y, full_matrices=False)
                            shared_factors = U[:, : block_ranks[r][d]]
                            for m in members:
                                factors[m][r][d] = shared_factors
                    else:
                        for m in range(M):
                            if r in clusters[d] and any(
                                m in members for members in clusters[d][r].values()
                            ):
                                continue
                            Y = unfold_tensor(
                                residual_mode_product(
                                    residuals_m[m], factors[m][r], mode=d
                                ),
                                mode=d,
                            )
                            U, _, _ = th.linalg.svd(Y, full_matrices=False)
                            factors[m][r][d] = U[:, : block_ranks[r][d]]

            for m in range(M):
                cores[m][r] = mode_product_batch(
                    residuals_m[m], factors[m][r], list(range(D))
                )

        if return_errors:
            errors.append([])
            for tensor_, cores_, factors_ in zip(tensors, cores, factors):
                reconstructed_tensor = reconstruct_block_term_decomposition(
                    cores_, factors_
                )
                error = th.norm(tensor_ - reconstructed_tensor) / th.norm(tensor_)
                errors[-1].append(error.item())

    if return_errors:
        return cores, factors, errors
    else:
        return cores, factors


def mc_block_term_decomposition_clustering(
    tensors: List[th.Tensor],
    block_ranks: List[List[int]],
    sigma: float,
    affinity_threshold: float,
    iter_outer: int = 10,
    iter_inner: int = 10,
    num_random_ref: int = 10,
    n_clusters_max: int = 10,
    blocks_to_cluster: List[List[int]] = None,
    return_errors: bool = False,
):
    """ """

    M = len(tensors)
    D = tensors[0].ndim
    R = len(block_ranks)

    if blocks_to_cluster is None:
        blocks_to_cluster = [list(range(R)) for _ in range(D)]

    factors_ind = []
    cores_ind = []
    errors = {}
    errors["ind"] = []
    print("Computing individual BTDs...")
    for idx, tensor in enumerate(tensors):
        print(f"\rProcessing tensor {idx + 1}/{M}...", end="")
        cores, factors, errors_ind = block_term_decomposition(
            tensor, block_ranks, iter_outer, iter_inner, return_errors
        )
        factors_ind.append(factors)
        cores_ind.append(cores)
        errors["ind"].append(errors_ind)

    cores_reorder, factors_reorder = reorder_factors(
        cores_ind, factors_ind, num_random_ref
    )
    print("Computing affinity matrix...")
    affinity, sigma = compute_affinity_matrix(factors_reorder, sigma, blocks_to_cluster)

    non_isolated_nodes, affinity_non_isolated = exclude_isolated_nodes(
        affinity,
        threshold=affinity_threshold,
        blocks_to_cluster=blocks_to_cluster,
    )
    print("Computing spectral clustering...")
    labels, n_clusters, eigvals = spectral_clustering(
        affinity_non_isolated, n_clusters_max, blocks_to_cluster
    )
    clusters = labels_to_clusters(M, labels, non_isolated_nodes)
    compression_ratio = c_ratio_cluster_block_term_decomposition(
        tensor.shape, block_ranks, M, clusters
    )
    prototype_bases, factors_prot = compute_prototype_bases(factors_reorder, clusters)
    print("Computing clustered BTDs...")
    cores, factors, errors_cl = mc_block_term_decomposition_prot(
        tensors,
        block_ranks,
        clusters,
        factors_prot,
        cores_reorder,
        iter_outer,
        iter_inner,
        return_errors,
    )
    if return_errors:
        errors["cl"] = []
        errors["cl"].append(errors_cl)

        return cores, factors, compression_ratio, errors
    else:
        return cores, factors, compression_ratio


# ########################################################################################
# ########################################################################################
# ########################################################################################
# ONLINE BTD ESTIMATION


def factors_init(
    n_s: List[int],
    block_ranks: List[List[int]],
    device: th.device,
    dtype: th.dtype,
):
    D = len(n_s)
    R = len(block_ranks)

    factors = [
        [
            th.randn(n_s[d], block_ranks[r][d], device=device, dtype=dtype)
            for d in range(D)
        ]
        for r in range(R)
    ]
    for r in range(R):
        for d in range(D):
            Q, _ = th.linalg.qr(factors[r][d])
            factors[r][d] = Q[:, : block_ranks[r][d]]
    return factors


def cores_init(
    block_ranks: List[List[int]],
    device: th.device,
    dtype: th.dtype,
    nu: float = 0.1,
    alpha: float = 1e-2,
):
    R = len(block_ranks)
    cores = []
    for r in range(R):
        I_c = np.prod(block_ranks[r])
        cores.append(
            th.randn(block_ranks[r], device=device, dtype=dtype) * nu / np.sqrt(I_c)
        )

    return cores


def core_nlms_update(r, iter_idx, variables: dict, params: dict):
    """
    NLMS update for the core tensor. (Works by-reference!)
    """
    denom = params["lm_beta"] + th.norm(variables["W_r"][r]) ** 2
    variables["cores"][r] += (
        params["core_lr"] * variables["e_n"] / denom * variables["W_r"][r]
    )


def core_rls_update(
    core: th.Tensor,
    core_covar: th.Tensor,
    W: th.Tensor,
    e_n: float,
    forgetting_factor: float,
):
    """
    RLS update for the core tensor. (Works by-reference!)
    """
    D = core.ndim
    V = contracted_product(
        core_covar,
        W,
        modes_a=list(range(D, 2 * D)),
        modes_b=list(range(D)),
    )
    denom = forgetting_factor + inner_product(W, V)
    K = V / denom
    core += forgetting_factor * e_n / denom * W
    core_covar = (core_covar - outer_product(K, V)) / forgetting_factor


def core_diag_update(r, iter_idx, variables, params):
    variables["core_hess_diag"][r] = params["core_hess_rho"] * variables[
        "core_hess_diag"
    ][r] + (1.0 - params["core_hess_rho"]) * (variables["W_r"][r] * variables["W_r"][r])
    Z = variables["W_r"][r] / (variables["core_hess_diag"][r] + params["eps"])
    denom = params["lm_beta"] + inner_product(variables["W_r"][r], Z) + params["eps"]
    dG = (variables["e_n"] / denom) * Z
    if params["core_trust"] is not None:
        norm = th.linalg.norm(dG)
        if norm > params["core_trust"]:
            dG = dG * (params["core_trust"] / (norm + 1e-12))
    variables["cores"][r] += params["core_lr"] * dG


def core_kfac_update(r, iter_idx, variables, params):
    """
    Per-mode (Kronecker) inverse Hessian for the core:
      H ≈ ⊗_d H_d,  Z = (⊗_d H_d^{-1}) W,  ΔG = μ * (e / (β + ⟨W,Z⟩)) * Z
    """
    W = variables["W_r"][r]  # shape (r1,...,rD)
    D = W.ndim
    lam = params["core_kron_lambda"]
    eta = params["core_kron_eta"]

    # --- EW update of H_d and its Cholesky ---
    for d in range(D):
        Wd = unfold_tensor(W, mode=d)  # (r_d, Π_{i≠d} r_i)
        cols = max(1, Wd.shape[1])
        Hd = (
            lam * variables["core_H"][r][d]
            + (1 - lam) * (Wd @ Wd.T) / cols
            + eta * th.eye(Wd.shape[0], device=Wd.device, dtype=Wd.dtype)
        )
        variables["core_H"][r][d] = Hd
        variables["core_L"][r][d] = th.linalg.cholesky(Hd)

    # --- Apply inverse Kronecker to W via mode-wise solves: Z = (⊗ H_d^{-1}) W ---
    Z = W
    for d in range(D):
        Z_d = unfold_tensor(Z, mode=d)  # (r_d, Π_{i≠d} r_i)
        Z_d = th.cholesky_solve(Z_d, variables["core_L"][r][d])
        Z = fold_tensor(Z_d, mode=d, shape=W.shape)

    # --- Damped GN step ---
    quad = inner_product(W, Z)
    denom = params["lm_beta"] + quad + params["eps"]
    dG = params["core_lr"] * (variables["e_n"] / denom) * Z

    if params["core_trust"] is not None:
        nrm = th.linalg.norm(dG)
        if nrm > params["core_trust"]:
            dG = dG * (params["core_trust"] / (nrm + 1e-12))

    variables["cores"][r] += dG


def factor_batch_gd_update(
    r: int, d: int, X: th.Tensor, iter_idx: int, variables: dict, params: dict
):
    D = X.ndim
    res_modes = [d_ for d_ in range(D) if d_ != d]
    Z_rd = residual_mode_product(X, variables["factors"][r], mode=d)
    Phi_rd = contracted_product(
        Z_rd, variables["cores"][r], modes_a=res_modes, modes_b=res_modes
    )
    phi2 = (Phi_rd * Phi_rd).sum()
    delta = (params["fac_lr"] / phi2) * variables["e_n"] * Phi_rd
    if params["fac_trust"] is not None:
        norm = th.linalg.norm(delta)
        if norm > params["fac_trust"]:
            delta = delta * (params["fac_trust"] / (norm + 1e-12))
    variables["gradients"][r][d] += delta
    if iter_idx > 0 and iter_idx % params["gradient_batch"] == 0:
        variables["factors"][r][d] += variables["gradients"][r][d]
        variables["gradients"][r][d] = th.zeros_like(variables["factors"][r][d])
        if iter_idx % params["orth_every"] == 0:  # orthogonalize factors
            Q_, R_ = th.linalg.qr(variables["factors"][r][d])
            variables["factors"][r][d] = Q_[:, : params["block_ranks"][r][d]]
            R_ = R_[: params["block_ranks"][r][d], : params["block_ranks"][r][d]]
            variables["cores"][r] = mode_product(variables["cores"][r], R_, mode=d)
        else:  # normalize factors
            col = th.linalg.norm(variables["factors"][r][d], dim=0, keepdim=True) + 1e-12
            S = th.diagflat(col.squeeze())
            variables["factors"][r][d] /= col
            variables["cores"][r] = mode_product(variables["cores"][r], S, mode=d)


def factor_diag_update(
    r: int, d: int, X: th.Tensor, iter_idx: int, variables: dict, params: dict
):
    D = X.ndim
    res_modes = [d_ for d_ in range(D) if d_ != d]
    Z_rd = residual_mode_product(X, variables["factors"][r], mode=d)
    Phi_rd = contracted_product(
        Z_rd, variables["cores"][r], modes_a=res_modes, modes_b=res_modes
    )

    Phi_2 = Phi_rd * Phi_rd
    row_pow = Phi_2.sum(dim=1)
    col_pow = Phi_2.sum(dim=0)

    variables["fac_hess_row_diag"][r][d] = (
        params["fac_hess_rho"] * variables["fac_hess_row_diag"][r][d]
        + (1.0 - params["fac_hess_rho"]) * row_pow
    )
    variables["fac_hess_col_diag"][r][d] = (
        params["fac_hess_rho"] * variables["fac_hess_col_diag"][r][d]
        + (1.0 - params["fac_hess_rho"]) * col_pow
    )

    r_inv = 1.0 / (variables["fac_hess_row_diag"][r][d] + params["eps"])
    c_inv = 1.0 / (variables["fac_hess_col_diag"][r][d] + params["eps"])

    Phi_cond = (r_inv[:, None] * Phi_rd) * c_inv[None, :]

    denom = params["lm_beta"] + (Phi_rd * Phi_cond).sum() + params["eps"]
    delta = (params["fac_lr"] / denom) * variables["e_n"] * Phi_cond

    if params["fac_trust"] is not None:
        norm = th.linalg.norm(delta)
        if norm > params["fac_trust"]:
            delta = delta * (params["fac_trust"] / (norm + 1e-12))
    variables["gradients"][r][d] += delta
    if iter_idx > 0 and iter_idx % params["gradient_batch"] == 0:
        variables["factors"][r][d] += variables["gradients"][r][d]
        variables["gradients"][r][d] = th.zeros_like(variables["factors"][r][d])
        if iter_idx % params["orth_every"] == 0:  # orthogonalize factors
            Q_, R_ = th.linalg.qr(variables["factors"][r][d])
            variables["factors"][r][d] = Q_[:, : params["block_ranks"][r][d]]
            R_ = R_[: params["block_ranks"][r][d], : params["block_ranks"][r][d]]
            variables["cores"][r] = mode_product(variables["cores"][r], R_, mode=d)
            variables["fac_hess_row_diag"][r][d].fill_(1.0)
            variables["fac_hess_col_diag"][r][d].fill_(1.0)
        else:  # normalize factors
            col = th.linalg.norm(variables["factors"][r][d], dim=0, keepdim=True) + 1e-12
            S = th.diagflat(col.squeeze())
            variables["factors"][r][d] /= col
            variables["cores"][r] = mode_product(variables["cores"][r], S, mode=d)
            variables["fac_hess_col_diag"][r][d] /= col.squeeze() ** 2


def factor_kfac_update(
    r: int, d: int, X: th.Tensor, iter_idx: int, variables: dict, params: dict
):
    D = X.ndim
    res_modes = [d_ for d_ in range(D) if d_ != d]
    Z_rd = residual_mode_product(X, variables["factors"][r], mode=d)
    Phi_rd = contracted_product(
        Z_rd, variables["cores"][r], modes_a=res_modes, modes_b=res_modes
    )

    Phi_2 = Phi_rd * Phi_rd
    row_pow = Phi_2.sum(dim=1)
    col_pow = Phi_2.sum(dim=0)

    variables["fac_hess_row_diag"][r][d] = (
        params["fac_hess_rho"] * variables["fac_hess_row_diag"][r][d]
        + (1.0 - params["fac_hess_rho"]) * row_pow
    )
    variables["fac_hess_col_diag"][r][d] = (
        params["fac_hess_rho"] * variables["fac_hess_col_diag"][r][d]
        + (1.0 - params["fac_hess_rho"]) * col_pow
    )

    r_inv = 1.0 / (variables["fac_hess_row_diag"][r][d] + params["eps"])
    c_inv = 1.0 / (variables["fac_hess_col_diag"][r][d] + params["eps"])

    Phi_cond = (r_inv[:, None] * Phi_rd) * c_inv[None, :]

    denom = params["lm_beta"] + (Phi_rd * Phi_cond).sum() + params["eps"]
    delta = (params["fac_lr"] / denom) * variables["e_n"] * Phi_cond

    if params["fac_trust"] is not None:
        norm = th.linalg.norm(delta)
        if norm > params["fac_trust"]:
            delta = delta * (params["fac_trust"] / (norm + 1e-12))
    variables["gradients"][r][d] += delta
    if iter_idx > 0 and iter_idx % params["gradient_batch"] == 0:
        variables["factors"][r][d] += variables["gradients"][r][d]
        variables["gradients"][r][d] = th.zeros_like(variables["factors"][r][d])
        if iter_idx % params["orth_every"] == 0:  # orthogonalize factors
            Q_, R_ = th.linalg.qr(variables["factors"][r][d])
            variables["factors"][r][d] = Q_[:, : params["block_ranks"][r][d]]
            R_ = R_[: params["block_ranks"][r][d], : params["block_ranks"][r][d]]
            sgn = th.sign(th.diag(R_))
            sgn[sgn == 0] = 1
            Dsgn = th.diag(sgn)
            R_ = Dsgn @ R_
            Q_ = Q_ @ Dsgn
            variables["cores"][r] = mode_product(variables["cores"][r], R_, mode=d)
            variables["fac_hess_row_diag"][r][d].fill_(1.0)
            variables["fac_hess_col_diag"][r][d].fill_(1.0)
        else:  # normalize factors
            col = th.linalg.norm(variables["factors"][r][d], dim=0, keepdim=True) + 1e-12
            S = th.diagflat(col.squeeze())
            variables["factors"][r][d] /= col
            variables["cores"][r] = mode_product(variables["cores"][r], S, mode=d)
            variables["fac_hess_col_diag"][r][d] /= col.squeeze() ** 2


def factor_full_rowcol_update(
    r: int, d: int, X: th.Tensor, iter_idx: int, variables: dict, params: dict
):
    """
    Full row/col (Kronecker) preconditioned GN step for A_{r,d}:
      Z = Σ_in^{-1} Φ Σ_out^{-1},  ΔA = μ * (e / (β + <Φ,Z>)) * Z
    where Σ_in ≈ EW[Φ Φ^T / r_d], Σ_out ≈ EW[Φ^T Φ / I_d].
    """
    D = X.ndim
    res_modes = [i for i in range(D) if i != d]

    Z_rd = residual_mode_product(X, variables["factors"][r], mode=d)
    Phi_rd = contracted_product(
        Z_rd, variables["cores"][r], modes_a=res_modes, modes_b=res_modes
    )  # (I_d, r_d)
    Id, rd = Phi_rd.shape

    lam, eta = params["fac_cov_lambda"], params["fac_cov_eta"]
    Row = variables["fac_row_cov"][r][d]
    Col = variables["fac_col_cov"][r][d]
    Row = (
        lam * Row
        + (1.0 - lam) * (Phi_rd @ Phi_rd.T) / max(1, rd)
        + (1.0 - lam) * eta * th.eye(Id, device=Row.device, dtype=Row.dtype)
    )
    Col = (
        lam * Col
        + (1.0 - lam) * (Phi_rd.T @ Phi_rd) / max(1, Id)
        + (1.0 - lam) * eta * th.eye(rd, device=Col.device, dtype=Col.dtype)
    )
    variables["fac_row_cov"][r][d] = Row
    variables["fac_col_cov"][r][d] = Col
    variables["fac_row_chol"][r][d] = cholesky_pd(Row)
    variables["fac_col_chol"][r][d] = cholesky_pd(Col)

    Tmp = th.cholesky_solve(Phi_rd, variables["fac_row_chol"][r][d])  # (I_d, r_d)
    Z = th.cholesky_solve(Tmp.T, variables["fac_col_chol"][r][d]).T  # (I_d, r_d)

    beta, eps = params["lm_beta"], params["eps"]
    den = beta + (Phi_rd * Z).sum() + eps
    delta = params["fac_lr"] * (variables["e_n"] / den) * Z

    max_step = params.get("fac_trust", None)
    if max_step is not None:
        nrm = th.linalg.norm(delta)
        if nrm > max_step:
            delta = delta * (max_step / (nrm + 1e-12))

    # if params.get("stiefel_tangent", False):
    #     A = variables["factors"][r][d]
    #     delta = delta - A @ (A.T @ delta)

    variables["gradients"][r][d] += delta
    if iter_idx > 0 and iter_idx % params["gradient_batch"] == 0:
        variables["factors"][r][d] += variables["gradients"][r][d]
        variables["gradients"][r][d] = th.zeros_like(variables["factors"][r][d])

        if iter_idx % params["orth_every"] == 0:
            Q_, R_ = th.linalg.qr(variables["factors"][r][d], mode="reduced")
            rk = params["block_ranks"][r][d]
            Q_, R_ = Q_[:, :rk], R_[:rk, :rk]
            sgn = th.sign(th.diag(R_))
            sgn[sgn == 0] = 1
            Dsgn = th.diag(sgn)
            R_ = Dsgn @ R_
            Q_ = Q_ @ Dsgn

            variables["factors"][r][d] = Q_
            variables["cores"][r] = mode_product(variables["cores"][r], R_, mode=d)

            # covariances are defined in Φ-space (independent of A_{r,d}),
            # so no pushback required; keep EW updates and they'll readapt.

        else:
            # Column-norm gauge + core pushback (no need to transform covariances;
            # they live in Φ-space)
            col = th.linalg.norm(variables["factors"][r][d], dim=0, keepdim=True) + 1e-12
            S = th.diagflat(col.squeeze())
            variables["factors"][r][d] /= col
            variables["cores"][r] = mode_product(variables["cores"][r], S, mode=d)


def factor_kfac_update(
    r: int, d: int, X: th.Tensor, iter_idx: int, variables: dict, params: dict
):
    """
    Full row/col (Kronecker) preconditioned GN step for A_{r,d}:
      Z = Σ_in^{-1} Φ Σ_out^{-1},  ΔA = μ * (e / (β + <Φ,Z>)) * Z
    where Σ_in ≈ EW[Φ Φ^T / r_d], Σ_out ≈ EW[Φ^T Φ / I_d].
    """
    D = X.ndim
    res_modes = [i for i in range(D) if i != d]

    Z_rd = residual_mode_product(X, variables["factors"][r], mode=d)
    U_d = unfold_tensor(Z_rd, mode=d)  # (I_d, Π_{i≠d} I_i)
    G_d = unfold_tensor(variables["cores"][r], mode=d)  # (r_d, Π_{i≠d} r_i)
    Phi_rd = contracted_product(
        Z_rd, variables["cores"][r], modes_a=res_modes, modes_b=res_modes
    )  # (I_d, r_d)
    Id, rd = Phi_rd.shape
    q = max(1, G_d.shape[1])

    lam, eta = params["fac_cov_lambda"], params["fac_cov_eta"]
    Row = variables["fac_row_cov"][r][d]
    Col = variables["fac_col_cov"][r][d]
    Row = (
        lam * Row
        + (1.0 - lam) * (U_d @ U_d.T) / q
        + (1.0 - lam) * eta * th.eye(Id, device=Row.device, dtype=Row.dtype)
    )
    if "fac_e2" not in variables:
        variables["fac_e2"] = 1.0
    variables["fac_e2"] = lam * variables["fac_e2"] + (1.0 - lam) * (
        variables["e_n"] ** 2
    )
    s_e2 = variables["fac_e2"]
    Col = (
        lam * Col
        + (1.0 - lam) * s_e2 * (G_d @ G_d.T) / q
        + (1.0 - lam) * eta * th.eye(rd, device=Col.device, dtype=Col.dtype)
    )
    Row = Row / (Row.trace() / Id + 1e-12)
    Col = Col / (Col.trace() / rd + 1e-12)

    variables["fac_row_cov"][r][d] = Row
    variables["fac_col_cov"][r][d] = Col
    variables["fac_row_chol"][r][d] = cholesky_pd(Row)
    variables["fac_col_chol"][r][d] = cholesky_pd(Col)

    Tmp = th.cholesky_solve(Phi_rd, variables["fac_row_chol"][r][d])  # (I_d, r_d)
    Z = th.cholesky_solve(Tmp.T, variables["fac_col_chol"][r][d]).T  # (I_d, r_d)

    beta, eps = params["lm_beta"], params["eps"]
    den = beta + (Phi_rd * Z).sum() + eps
    delta = params["fac_lr"] * (variables["e_n"] / den) * Z

    max_step = params.get("fac_trust", None)
    if max_step is not None:
        nrm = th.linalg.norm(delta)
        if nrm > max_step:
            delta = delta * (max_step / (nrm + 1e-12))

    # if params.get("stiefel_tangent", False):
    # A = variables["factors"][r][d]
    # delta = delta - A @ (A.T @ delta)

    variables["gradients"][r][d] += delta
    if iter_idx > 0 and iter_idx % params["gradient_batch"] == 0:
        variables["factors"][r][d] += variables["gradients"][r][d]
        variables["gradients"][r][d] = th.zeros_like(variables["factors"][r][d])

        if iter_idx % params["orth_every"] == 0:
            Q_, R_ = th.linalg.qr(variables["factors"][r][d], mode="reduced")
            rk = params["block_ranks"][r][d]
            Q_, R_ = Q_[:, :rk], R_[:rk, :rk]
            sgn = th.sign(th.diag(R_))
            sgn[sgn == 0] = 1
            Dsgn = th.diag(sgn)
            R_ = Dsgn @ R_
            Q_ = Q_ @ Dsgn

            variables["factors"][r][d] = Q_
            variables["cores"][r] = mode_product(variables["cores"][r], R_, mode=d)

            Col = variables["fac_col_cov"][r][d]
            Col = R_ @ Col @ R_.T
            if params.get("fac_cov_norm", True):
                Col = Col / (Col.trace() / rd + 1e-12)
            variables["fac_col_cov"][r][d] = Col
            variables["fac_col_chol"][r][d] = cholesky_pd(Col)

        else:
            # Column-norm gauge + core pushback (no need to transform covariances;
            # they live in Φ-space)
            col = th.linalg.norm(variables["factors"][r][d], dim=0, keepdim=True) + 1e-12
            S = th.diagflat(col.squeeze())
            variables["factors"][r][d] /= col
            variables["cores"][r] = mode_product(variables["cores"][r], S, mode=d)


def compute_residuals(
    X: th.Tensor,
    variables: dict,
    y_n: float,
):
    D = X.ndim
    R = len(variables["cores"])
    W_r = []
    y_r = []
    for r in range(R):
        W_r.append(mode_product_batch(X, variables["factors"][r], list(range(D))))
        y_r.append(inner_product(variables["cores"][r], W_r[r]))
    y_hat = sum(y_r)
    e_n = y_n - y_hat
    return e_n, W_r, y_r, y_hat


def cholesky_pd(H, jitter=1e-8):
    # robust Cholesky with tiny jitter fallback
    try:
        return th.linalg.cholesky(H)
    except RuntimeError:
        I = th.eye(H.shape[0], device=H.device, dtype=H.dtype)
        return th.linalg.cholesky(H + jitter * I)


def block_term_decomposition_online(
    in_signal: th.Tensor,
    out_signal: th.Tensor,
    n_s: List[int],
    block_ranks: List[List[int]],
    params: dict = {},
    true_tensor: th.Tensor = None,
    algorithm: str = "diag",
):
    device = in_signal.device
    dtype = in_signal.dtype
    I_x = in_signal.shape[0]
    D = len(n_s)
    R = len(block_ranks)
    I = np.prod(n_s)
    variables = {}  # for stuff like batched gradients, rls covariances, ...
    variables["factors"] = factors_init(n_s, block_ranks, device, dtype)
    variables["cores"] = cores_init(
        block_ranks, device, dtype, nu=params["core_nu"], alpha=params["core_alpha"]
    )
    variables["gradients"] = [
        [th.zeros_like(variables["factors"][r][d]) for d in range(D)] for r in range(R)
    ]
    match algorithm:
        case "nlms":
            factor_update = factor_batch_gd_update
            core_update = core_nlms_update
        case "diag":
            factor_update = factor_diag_update
            core_update = core_diag_update
            variables["core_hess_diag"] = [
                th.ones_like(variables["cores"][r]) for r in range(R)
            ]
            variables["fac_hess_row_diag"] = [
                [th.ones(n_s[d], device=device, dtype=dtype) for d in range(D)]
                for r in range(R)
            ]
            variables["fac_hess_col_diag"] = [
                [th.ones(block_ranks[r][d], device=device, dtype=dtype) for d in range(D)]
                for r in range(R)
            ]
        case "frc":
            core_update = core_diag_update
            factor_update = factor_full_rowcol_update
            variables["core_hess_diag"] = [
                th.ones_like(variables["cores"][r]) for r in range(R)
            ]
            variables["fac_row_cov"] = [
                [th.eye(n_s[d], device=device, dtype=dtype) for d in range(len(n_s))]
                for _ in range(len(variables["factors"]))
            ]
            variables["fac_col_cov"] = [
                [
                    th.eye(params["block_ranks"][r][d], device=device, dtype=dtype)
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_row_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_row_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_col_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_col_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
        case "kfac":
            core_update = core_diag_update
            factor_update = factor_kfac_update
            variables["core_hess_diag"] = [
                th.ones_like(variables["cores"][r]) for r in range(R)
            ]
            variables["fac_row_cov"] = [
                [th.eye(n_s[d], device=device, dtype=dtype) for d in range(len(n_s))]
                for _ in range(len(variables["factors"]))
            ]
            variables["fac_col_cov"] = [
                [
                    th.eye(params["block_ranks"][r][d], device=device, dtype=dtype)
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_row_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_row_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_col_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_col_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
        case _:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    errors = []
    iter_idx = 0
    for n in range(I, I_x - params["hop_size"], params["hop_size"]):
        X = in_signal[n - I : n].flip(dims=[0]).reshape(n_s)
        y_n = out_signal[n - 1]

        variables["e_n"], variables["W_r"], y_r, y_hat = compute_residuals(
            X, variables, y_n
        )

        for r in range(R):
            for d in range(D):
                factor_update(r, d, X, iter_idx, variables, params)

        variables["e_n"], variables["W_r"], y_r, y_hat = compute_residuals(
            X, variables, y_n
        )

        for r in range(R):
            core_update(r, iter_idx, variables, params)

        if true_tensor is not None and (iter_idx % params["error_every"] == 0):
            reconstructed_tensor = reconstruct_block_term_decomposition(
                variables["cores"], variables["factors"]
            )
            error = th.norm(true_tensor - reconstructed_tensor) / th.norm(true_tensor)
            errors.append(error.item())
            if params["verbose"]:
                print(
                    f"\rIteration {iter_idx}, Error: {errors[-1] if errors else 0:.4e}",
                    end="",
                )
        iter_idx += 1

    return variables["cores"], variables["factors"], errors


def block_term_decomposition_online_parallel(
    in_signal: th.Tensor,
    out_signal: th.Tensor,
    n_s: List[int],
    block_ranks: List[List[int]],
    params: dict = {},
    true_tensor: th.Tensor = None,
    algorithm: str = "diag",
):
    device = in_signal.device
    dtype = in_signal.dtype
    I_x = in_signal.shape[0]
    D = len(n_s)
    R = len(block_ranks)
    I = np.prod(n_s)
    variables = {}  # for stuff like batched gradients, rls covariances, ...
    variables["factors"] = factors_init(n_s, block_ranks, device, dtype)
    variables["cores"] = cores_init(
        block_ranks, device, dtype, nu=params["core_nu"], alpha=params["core_alpha"]
    )
    variables["gradients"] = [
        [th.zeros_like(variables["factors"][r][d]) for d in range(D)] for r in range(R)
    ]
    match algorithm:
        case "nlms":
            factor_update = factor_batch_gd_update
            core_update = core_nlms_update
        case "diag":
            factor_update = factor_diag_update
            core_update = core_diag_update
            variables["core_hess_diag"] = [
                th.ones_like(variables["cores"][r]) for r in range(R)
            ]
            variables["fac_hess_row_diag"] = [
                [th.ones(n_s[d], device=device, dtype=dtype) for d in range(D)]
                for r in range(R)
            ]
            variables["fac_hess_col_diag"] = [
                [th.ones(block_ranks[r][d], device=device, dtype=dtype) for d in range(D)]
                for r in range(R)
            ]
        case "frc":
            core_update = core_diag_update
            factor_update = factor_full_rowcol_update
            variables["core_hess_diag"] = [
                th.ones_like(variables["cores"][r]) for r in range(R)
            ]
            variables["fac_row_cov"] = [
                [th.eye(n_s[d], device=device, dtype=dtype) for d in range(len(n_s))]
                for _ in range(len(variables["factors"]))
            ]
            variables["fac_col_cov"] = [
                [
                    th.eye(params["block_ranks"][r][d], device=device, dtype=dtype)
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_row_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_row_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_col_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_col_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
        case "kfac":
            core_update = core_diag_update
            factor_update = factor_kfac_update
            variables["core_hess_diag"] = [
                th.ones_like(variables["cores"][r]) for r in range(R)
            ]
            variables["fac_row_cov"] = [
                [th.eye(n_s[d], device=device, dtype=dtype) for d in range(len(n_s))]
                for _ in range(len(variables["factors"]))
            ]
            variables["fac_col_cov"] = [
                [
                    th.eye(params["block_ranks"][r][d], device=device, dtype=dtype)
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_row_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_row_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
            variables["fac_col_chol"] = [
                [
                    th.linalg.cholesky(variables["fac_col_cov"][r][d])
                    for d in range(len(n_s))
                ]
                for r in range(len(variables["factors"]))
            ]
        case _:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    errors = []
    iter_idx = 0

    max_rand_delay = params.get("max_rand_delay", 0)
    new_delay_prob = params.get("new_delay_prob", 0.1)
    delay = [0] * R
    for n in range(I, I_x - params["hop_size"], params["hop_size"]):
        X = in_signal[n - I : n].flip(dims=[0]).reshape(n_s)
        y_n = out_signal[n - 1]

        variables["e_n"], variables["W_r"], y_r, y_hat = compute_residuals(
            X, variables, y_n
        )

        for r in range(R):
            if max_rand_delay > 0:  # simulate random delays in updates
                if delay[r] > 0:
                    delay[r] -= 1
                    continue
                else:
                    if np.random.rand() < new_delay_prob:
                        delay[r] = np.random.randint(0, max_rand_delay + 1)
            for d in range(D):
                factor_update(r, d, X, iter_idx, variables, params)
            core_update(r, iter_idx, variables, params)

        if true_tensor is not None and (iter_idx % params["error_every"] == 0):
            reconstructed_tensor = reconstruct_block_term_decomposition(
                variables["cores"], variables["factors"]
            )
            error = th.norm(true_tensor - reconstructed_tensor) / th.norm(true_tensor)
            errors.append(error.item())
            if params["verbose"]:
                print(
                    f"\rIteration {iter_idx}, Error: {errors[-1] if errors else 0:.4e}",
                    end="",
                )
        iter_idx += 1

    return variables["cores"], variables["factors"], errors


def get_block_factors(
    m: int,
    r: int,
    n_s: List[int],
    shared_factors: Dict[int, Dict[int, th.Tensor]],
    factors: List[List[List[th.Tensor]]],
    shared_set: List[Tuple[int, int]],
) -> List[th.Tensor]:
    f = []
    for d in range(len(n_s)):
        if (r, d) in shared_set:
            f.append(shared_factors[r][d])
        else:
            f.append(factors[m][r][d])
    return f


get_block_factors_compiled = th.compile(get_block_factors, fullgraph=True)


def compute_residuals_mc(
    M: int,
    R: int,
    D: int,
    n_s: List[int],
    X: th.Tensor,
    cores: List[List[th.Tensor]],
    shared_factors: Dict[int, Dict[int, th.Tensor]],
    factors: List[List[List[th.Tensor]]],
    shared_set: List[Tuple[int, int]],
    y_n: List[float],
):
    W = [[None] * R for _ in range(M)]
    y_r = [[None] * R for _ in range(M)]
    y_hat = [0.0] * M
    e = [0.0] * M

    for m in range(M):
        for r in range(R):
            fr = get_block_factors(m, r, n_s, shared_factors, factors, shared_set)
            W[m][r] = mode_product_batch(X, fr, list(range(D)))
            y_r[m][r] = inner_product(cores[m][r], W[m][r])
            y_hat[m] += y_r[m][r]
        e[m] = y_n[m] - y_hat[m]
    return e, W, y_r, y_hat


compute_residuals_mc_compiled = th.compile(compute_residuals_mc, fullgraph=True)


def factors_init_mc(
    M: int,
    n_s: List[int],
    block_ranks: List[List[int]],
    device: th.device,
    dtype: th.dtype,
    shared: List[Tuple[int, int]] = None,
):
    D = len(n_s)
    R = len(block_ranks)

    shared_factors = {}
    for r, d in shared:
        if r not in shared_factors:
            shared_factors[r] = {}
        fac_ = th.randn(n_s[d], block_ranks[r][d], device=device, dtype=dtype)
        Q, _ = th.linalg.qr(fac_)
        shared_factors[r][d] = Q[:, : block_ranks[r][d]]
    factors = [
        [
            [
                (
                    th.randn(n_s[d], block_ranks[r][d], device=device, dtype=dtype)
                    if (r, d) not in shared
                    else shared_factors[r][d]
                )
                for d in range(D)
            ]
            for r in range(R)
        ]
        for _ in range(M)
    ]
    return factors, shared_factors


def init_gradients_mc(M, D, R, factors, shared_factors, cores, shared_set):
    dA_shared = {}
    for r, d in shared_set:
        if r not in dA_shared:
            dA_shared[r] = {}
        dA_shared[r][d] = th.zeros_like(shared_factors[r][d])
    dA_local = [
        [
            [
                (th.zeros_like(factors[m][r][d]) if (r, d) not in shared_set else None)
                for d in range(D)
            ]
            for r in range(R)
        ]
        for m in range(M)
    ]
    dG = [[th.zeros_like(cores[m][r]) for r in range(R)] for m in range(M)]

    return dA_shared, dA_local, dG


@th.no_grad()
def block_term_decomposition_online_mc(
    in_signal: th.Tensor,
    out_signals: th.Tensor,  # (M, I_x)
    n_s: List[int],
    block_ranks: List[List[int]],
    shared_set: List[
        Tuple[int, int]
    ],  # list of (r, d) tuples indicating which factors are shared for the set of channels
    params: dict = {},
    true_tensors: List[th.Tensor] = None,
    algorithm: str = "diag",
):
    device = in_signal.device
    dtype = in_signal.dtype
    I_x = in_signal.shape[0]
    M = out_signals.shape[1]
    D = len(n_s)
    R = len(block_ranks)
    I = np.prod(n_s)

    print("Initializing factors and cores...")
    factors, shared_factors = factors_init_mc(
        M, n_s, block_ranks, device, dtype, shared=shared_set
    )
    cores = [
        cores_init(
            block_ranks, device, dtype, nu=params["core_nu"], alpha=params["core_alpha"]
        )
        for _ in range(M)
    ]

    dA_shared, dA_local, dG = init_gradients_mc(
        M, D, R, factors, shared_factors, cores, shared_set
    )

    shared_factors_stacked = stack_factors_across_MR(
        M, R, D, factors, shared_factors, shared_set
    )

    match algorithm:
        case "nlms":
            pass
        case "diag":
            core_hess_diag = [
                [th.ones_like(cores[m][r]) for r in range(R)] for m in range(M)
            ]
            fac_hess_row_diag = [
                [
                    [th.ones(n_s[d], device=device, dtype=dtype) for d in range(D)]
                    for r in range(R)
                ]
                for _ in range(M)
            ]
            fac_hess_col_diag = [
                [
                    [
                        th.ones(block_ranks[r][d], device=device, dtype=dtype)
                        for d in range(D)
                    ]
                    for r in range(R)
                ]
                for _ in range(M)
            ]
            fac_sh_hess_row_diag = {
                (r, d): th.ones(n_s[d], device=device, dtype=dtype)
                for (r, d) in shared_set
            }
            fac_sh_hess_col_diag = {
                (r, d): th.ones(block_ranks[r][d], device=device, dtype=dtype)
                for (r, d) in shared_set
            }
        case _:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    errors = []
    # before the loop
    I = int(np.prod(n_s))
    hop = params["hop_size"]
    fac_lr = params["fac_lr"]
    core_lr = params["core_lr"]
    fac_hess_rho = params.get("fac_hess_rho", 0.9)
    core_hess_rho = params.get("core_hess_rho", 0.9)
    eps = params.get("eps", 1e-8)
    lm_beta = params.get("lm_beta", 1e-2)
    gradient_batch = params.get("gradient_batch", 1)
    orth_every = params.get("orth_every", 20)
    error_every = params.get("error_every", 100)
    verbose = params.get("verbose", True)

    # shape (T, I); each row is a window view (no copy)
    windows = in_signal.unfold(0, I, hop)  # last dim stride is 1

    # if you really need the reversed tap order, do it once for all windows:
    rev_idx = th.arange(I - 1, -1, -1, device=in_signal.device)
    windows = windows.index_select(-1, rev_idx)  # one-time cost
    iter_idx = 0
    start_time = time.process_time()
    print("Starting online updates...")
    for n in range(I, I_x - hop, hop):
        t = (n - I) // hop
        X = windows[t].view(*n_s)  # view, not copy
        # X = in_signal[n - I : n].flip(dims=[0]).reshape(n_s)
        y_n = out_signals[n - 1, :]

        e_n, W_r, y_r, y_hat = compute_residuals_mc(
            M, R, D, n_s, X, cores, shared_factors, factors, shared_set, y_n
        )

        for m in range(M):
            for r in range(R):
                fr = get_block_factors(m, r, n_s, shared_factors, factors, shared_set)
                for d in range(D):
                    res_modes = [d_ for d_ in range(D) if d_ != d]
                    Z_rd = residual_mode_product(X, fr, mode=d)
                    Phi_rd = contracted_product(
                        Z_rd,
                        cores[m][r],
                        modes_a=res_modes,
                        modes_b=res_modes,
                    )
                    Phi_2 = Phi_rd * Phi_rd
                    match algorithm:
                        case "nlms":
                            phi2 = Phi_2.sum()
                            delta = (fac_lr / phi2) * e_n[m] * Phi_rd
                        case "diag":
                            row_pow = Phi_2.sum(dim=1)
                            col_pow = Phi_2.sum(dim=0)
                            if (r, d) in shared_set:
                                row_m2 = fac_sh_hess_row_diag[(r, d)]
                                col_m2 = fac_sh_hess_col_diag[(r, d)]
                            else:
                                row_m2 = fac_hess_row_diag[m][r][d]
                                col_m2 = fac_hess_col_diag[m][r][d]
                            row_m2.mul_(fac_hess_rho).add_((1 - fac_hess_rho) * row_pow)
                            col_m2.mul_(fac_hess_rho).add_((1 - fac_hess_rho) * col_pow)

                            rinv = 1.0 / (row_m2 + eps)
                            cinv = 1.0 / (col_m2 + eps)
                            Phi_cond = (rinv[:, None] * Phi_rd) * cinv[None, :]
                            denom = (
                                lm_beta + inner_product_compiled(Phi_rd, Phi_cond) + eps
                            )
                            delta = fac_lr * (e_n[m] / denom) * Phi_cond

                    if (r, d) in shared_set:
                        dA_shared[r][d] += delta  # aggregate across channels
                    else:
                        dA_local[m][r][d] += delta  # per-channel factor

        # apply the accumulated gradients
        if iter_idx > 0 and iter_idx % gradient_batch == 0:
            # shared factor update
            for r, d in shared_set:
                ptr0 = shared_factors[r][d].data_ptr()
                shared_factors[r][d] += dA_shared[r][d]
                if iter_idx % orth_every == 0:  # orthogonalize factors
                    orthogonalize_factors(
                        d,
                        shared_factors[r][d],
                        [cores[m_][r] for m_ in range(M)],
                    )
                else:  # normalize factors
                    normalize_factors(
                        d,
                        shared_factors[r][d],
                        [cores[m_][r] for m_ in range(M)],
                    )
                assert shared_factors[r][d].data_ptr() == ptr0
                for m in range(M):
                    assert factors[m][r][d].data_ptr() == ptr0
            for m in range(M):
                for r in range(R):
                    for d in range(D):
                        if (r, d) not in shared_set:
                            factors[m][r][d] += dA_local[m][r][d]
                            if iter_idx % orth_every == 0:  # orthogonalize factors
                                orthogonalize_factors(
                                    d,
                                    factors[m][r][d],
                                    cores[m][r],
                                )
                            else:  # normalize factors
                                normalize_factors(
                                    d,
                                    factors[m][r][d],
                                    cores[m][r],
                                )

            # reset gradients
            for r, d in shared_set:
                dA_shared[r][d].zero_()
            for m in range(M):
                for r in range(R):
                    for d in range(D):
                        if (r, d) not in shared_set:
                            dA_local[m][r][d].zero_()

        e_n, W_r, y_r, y_hat = compute_residuals_mc(
            M, R, D, n_s, X, cores, shared_factors, factors, shared_set, y_n
        )

        # core updates
        for m in range(M):
            for r in range(R):
                if algorithm == "nlms":
                    denom = lm_beta + th.norm(W_r[m][r]) ** 2
                    delta = core_lr * e_n[m] / denom * W_r[m][r]
                elif algorithm == "diag":
                    core_hess_diag[m][r].mul_(core_hess_rho).add_(
                        (1 - core_hess_rho) * (W_r[m][r] ** 2)
                    )
                    W_cond = W_r[m][r] / (core_hess_diag[m][r] + eps)
                    denom = lm_beta + inner_product_compiled(W_r[m][r], W_cond) + eps
                    delta = core_lr * (e_n[m] / denom) * W_cond

                cores[m][r] += delta
        if true_tensors is not None and (iter_idx % error_every == 0):
            elapsed_time = time.process_time() - start_time
            elapsed_time /= error_every
            elapsed_time *= 1000  # ms per iteration
            error = []
            for m in range(M):
                reconstructed_tensor = reconstruct_block_term_decomposition(
                    cores[m], factors[m]
                )
                error.append(
                    (
                        th.norm(true_tensors[m] - reconstructed_tensor)
                        / th.norm(true_tensors[m])
                    ).item()
                )
            errors.append(error)
            if verbose:
                print(
                    f"\rIteration {iter_idx}, Error: {errors[-1]}, elapsed time: {elapsed_time:.1f} ms/it",
                    end="",
                )
        iter_idx += 1

    return cores, factors, errors


def stack_factors_across_MR(
    M: int,
    R: int,
    D: int,
    factors: List[List[List[th.Tensor]]],  # factors[m][r][d] : (n_d, k_d)
    shared_factors: Dict[int, Dict[int, th.Tensor]],  # shared_factors[r][d] : (n_d, k_d)
    shared_set: List[Tuple[int, int]],
) -> List[th.Tensor]:
    """
    Returns A_stack[d] with shape (M, R, n_d, k_d) for each mode d.
    Assumes ranks (k_d) are identical across r and m.
    """
    A_stack: List[th.Tensor] = [None] * D
    for d in range(D):
        mats_r: List[th.Tensor] = []
        for r in range(R):
            if (r, d) in shared_set:
                A = shared_factors[r][d]  # (n_d, k_d)
                A = A.unsqueeze(0).expand(M, -1, -1)  # (M, n_d, k_d), view
            else:
                A = th.stack([factors[m][r][d] for m in range(M)], dim=0)  # (M, n_d, k_d)
            mats_r.append(A)
        # stack over R -> (M, R, n_d, k_d)
        A_stack[d] = th.stack(mats_r, dim=1)
    return A_stack


def stack_cores_across_MR(
    cores: List[List[th.Tensor]],  # cores[m][r] : (k0, ..., k{D-1})
) -> th.Tensor:
    """
    Returns G_stack with shape (M, R, k0, ..., k{D-1}).
    Assumes the core shape is identical across r and m.
    """
    return th.stack([th.stack(cm, dim=0) for cm in cores], dim=0)


@lru_cache(None)
def _einsum_eq_W_stacked(D: int):
    # labels: b=batch(M), r=block(R), a_i=input mode i, k_i=rank mode i
    a = [f"a{i}" for i in range(D)]
    k = [f"k{i}" for i in range(D)]
    X_lbl = "br" + "".join(a)  # X: (M,R,n0,...,n{D-1})
    Aj_lbls = ["br" + a[j] + k[j] for j in range(D)]  # A[d]: (M,R,n_d,k_d)
    out_lbl = "br" + "".join(k)  # W: (M,R,k0,...,k{D-1})
    eq = ",".join([X_lbl] + Aj_lbls) + "->" + out_lbl
    return eq


def compute_residuals_mc_stacked(
    M: int,
    R: int,
    D: int,
    X: th.Tensor,  # (n0, ..., n{D-1})
    cores: List[List[th.Tensor]],  # cores[m][r]: (k0,...,k{D-1})
    shared_factors: Dict[int, Dict[int, th.Tensor]],
    factors: List[List[List[th.Tensor]]],  # factors[m][r][d]: (n_d, k_d)
    shared_set: List[Tuple[int, int]],
    y_n,  # (M,) tensor or list/np array
):
    """
    Returns:
      e     : (M,)
      W     : (M, R, k0, ..., k{D-1})
      y_r   : (M, R)
      y_hat : (M,)
    Assumes rank tuple (k0,...,k{D-1}) is the same for all r and m.
    """
    device = X.device
    dtype = cores[0][0].dtype

    shared_mask = set(shared_set)  # ensure O(1) membership

    # Stack factors & cores across (M,R)
    A_stack = stack_factors_across_MR(
        M, R, D, factors, shared_factors, shared_mask
    )  # list[D] of (M,R,n_d,k_d)
    G_stack = stack_cores_across_MR(cores)  # (M,R,*k)

    # Broadcast X over (M,R) without copy: (M,R,n0,...,n{D-1})
    X_br = X
    for _ in range(2):  # add M and R leading dims
        X_br = X_br.unsqueeze(0)
    X_br = X_br.expand(M, R, *X.shape)

    # Project to all rank modes in one go
    eq = _einsum_eq_W_stacked(D)
    W = th.einsum(eq, X_br, *A_stack)  # (M, R, k0, ..., k{D-1})

    # Per-(m,r) inner products with cores -> y_r
    y_r = (W * G_stack).flatten(start_dim=2).sum(dim=2)  # (M, R)

    # Aggregate
    y_hat = y_r.sum(dim=1)  # (M,)

    y_n_t = (
        y_n
        if isinstance(y_n, th.Tensor)
        else th.as_tensor(y_n, device=device, dtype=dtype)
    )
    if y_n_t.device != device:
        y_n_t = y_n_t.to(device)
    if y_n_t.dtype != dtype:
        y_n_t = y_n_t.to(dtype)

    e = y_n_t - y_hat  # (M,)

    return e, W, y_r, y_hat


def orthogonalize_factors(d: int, factor: th.Tensor, core):
    """Orthogonalize factor matrix and pushback to core(s)."""
    Q, R = th.linalg.qr(factor)
    rk = Q.shape[1]
    Q, R = Q[:, :rk], R[:rk, :rk]
    sgn = th.sign(th.diag(R))
    sgn[sgn == 0] = 1
    Dsgn = th.diag(sgn)
    R = Dsgn @ R
    factor[...] = Q @ Dsgn
    if type(core) is list:
        for m in range(len(core)):
            core[m][...] = mode_product(core[m], R, mode=d)
    else:
        core[...] = mode_product(core, R, mode=d)


def normalize_factors(d, factor, core):
    """Normalize factor matrix and pushback to core(s)."""
    col = th.linalg.norm(factor, dim=0, keepdim=True) + 1e-12
    S = th.diagflat(col.squeeze())
    factor /= col
    if type(core) is list:
        for m in range(len(core)):
            core[m][...] = mode_product(core[m], S, mode=d)
    else:
        core[...] = mode_product(core, S, mode=d)


# def inv_kron(W: th.Tensor, L: List[th.Tensor]) -> th.Tensor:
#     Z = W
#     for d, L_d in enumerate(L):
#         Z_d = unfold_tensor(Z, mode=d)
#         V = th.cholesky_solve(Z_d, L_d)
#         Z = fold_tensor(V, mode=d, shape=Z.shape)
#     return Z

# def kfac_pushback_QR(variables, r, d, R_):
#     """H_d ← R^{-T} H_d R^{-1}, update its chol."""
#     Hd = variables["kfac_H"][r][d]
#     Rinv = th.linalg.inv(R_)
#     Hnp = Rinv.T @ Hd @ Rinv
#     variables["kfac_H"][r][d] = Hnp
#     variables["kfac_chol"][r][d] = cholesky_pd(Hnp)


# def kfac_pushback_diag(variables, r, d, Sd):
#     """For a positive diagonal Sd: H_d ← S^{-T} H_d S^{-1}."""
#     s = Sd.diag()
#     Sinv = th.diag(1.0 / s)
#     Hd = variables["kfac_H"][r][d]
#     Hnp = Sinv.T @ Hd @ Sinv
#     variables["kfac_H"][r][d] = Hnp
#     variables["kfac_chol"][r][d] = cholesky_pd(Hnp)
