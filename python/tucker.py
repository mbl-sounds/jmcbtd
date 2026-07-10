from typing import List, Tuple
import numpy as np

from utils import (
    contracted_product,
    hard_thresholding,
    mode_product,
    mode_product_batch,
    residual_mode_product,
    soft_thresholding,
    unfold_tensor,
    unfolded_svd,
)
import torch as th


def c_ratio_tucker(n_s, ranks, nr_nz=None):
    """
    Calculate the compression ratio for Tucker decomposition.
    Args:
        n_s (list): List of tensor dimensions.
        ranks (list): List of ranks for each mode.
        nr_nz (int, optional): Number of non-zero elements in the tensor. If provided, it
        will be used to calculate the compression ratio. If not provided, the core is
        assumed to be dense.
    Returns:
        float: Compression ratio.
    """
    assert len(n_s) == len(ranks), "Number of dimensions must match number of ranks"
    if nr_nz is None:
        core_coefficients = np.prod(ranks)
    else:
        core_coefficients = nr_nz
    c_ratio = 1 - (np.sum(np.multiply(n_s, ranks)) + core_coefficients) / np.prod(n_s)
    return c_ratio


def get_tucker_rank_from_c_ratio(c_ratio: float, n_s: List[int]) -> List[int]:
    """
    Get the Tucker rank from the compression ratio.
    Note, this gives the same rank for all modes.
    Args:
        c_ratio (float): Compression ratio.
        n_s (List[int]): List of tensor dimensions.
    Returns:
        List[int]: List of Tucker ranks for each mode.
    """
    A = np.prod(n_s)
    D = len(n_s)
    B = np.sum(n_s)
    coeffs = [1] + [0] * (D - 2) + [B, -A * (1 - c_ratio)]
    roots = np.roots(coeffs)
    real_roots = roots[np.isclose(np.imag(roots), 0)].real
    return [int(np.ceil(real_roots)[0])] * len(n_s)


def reconstruct_tucker(
    core_tensor: th.Tensor, factor_matrices: List[th.Tensor]
) -> th.Tensor:
    """Reconstruct a tensor from its Tucker decomposition.
    Args:
        core_tensor (th.Tensor): Core tensor of shape (r_1, r_2, ..., r_D).
        factor_matrices (List[th.Tensor]): List of factor matrices, each of shape (n_d, r_d) for d in range(D).
    Returns:
        th.Tensor: Reconstructed tensor of shape (n_1, n_2, ..., n_D).
    """
    reconstructed_tensor = core_tensor.clone()
    for mode, factor_matrix in enumerate(factor_matrices):
        reconstructed_tensor = mode_product(reconstructed_tensor, factor_matrix.T, mode)
    return reconstructed_tensor


def c_ratio_mc_tucker(n_s, ranks, shared, channels, nr_nz=None):
    assert len(n_s) == len(ranks), "Number of dimensions must match number of ranks"
    if nr_nz is None:
        core_coefficients = np.prod(ranks)
    else:
        core_coefficients = nr_nz
    base_coeffs = 0
    for mode in range(len(n_s)):
        if mode in shared:
            base_coeffs += n_s[mode] * ranks[mode]
        else:
            base_coeffs += n_s[mode] * ranks[mode] * channels
    c_ratio = 1 - (base_coeffs + channels * core_coefficients) / (channels * np.prod(n_s))
    return c_ratio


def smooth_bracket_threshold(
    tensor: th.Tensor, target_nz: int, threshold: float, alpha: float = 0.5
) -> float:
    flat = th.abs(tensor).view(-1)
    if flat.numel() > target_nz:
        tN = flat.kthvalue(flat.numel() - target_nz + 1).values
        tNp1 = flat.kthvalue(flat.numel() - target_nz + 2).values
    else:
        tN, tNp1 = flat.min(), 0.0
    lambda_exact = (
        tN + tNp1
    )  # because bracketing (/2) and then multiplied by 2 due to the soft thresholding formulation
    threshold = (1 - alpha) * threshold + alpha * lambda_exact
    return threshold


def HOSVD(
    tensor: th.Tensor, ranks: List[int] = None
) -> Tuple[th.Tensor, List[th.Tensor]]:
    """Perform Higher-Order Singular Value Decomposition (HOSVD) on a tensor.
    Args:
        tensor (th.Tensor): Input tensor of shape (n_1, n_2, ..., n_D).
        ranks (List[int]): List of ranks for each mode, length must match tensor's number
        of modes. [r_1, r_2, ..., r_D].
    Returns:
        Tuple[th.Tensor, List[th.Tensor]]: Core tensor of shape (r_1, r_2, ..., r_D) and a
        list of factor matrices, each of shape (n_d, r_d) for d in range(D).
    """
    if ranks is None:
        ranks = list(tensor.shape)
    factor_matrices = []
    for mode in range(tensor.ndim):
        U, _, _ = unfolded_svd(tensor, mode)
        factor_matrices.append(U[:, : ranks[mode]])
    core_tensor = mode_product_batch(tensor, factor_matrices, list(range(tensor.ndim)))
    return core_tensor, factor_matrices


def tucker_decomposition(
    tensor: th.Tensor, ranks: List[int], iters: int = 10, return_errors: bool = False
) -> Tuple[th.Tensor, List[th.Tensor]]:
    """Perform Tucker decomposition on a tensor.
    Args:
        tensor (th.Tensor): Input tensor of shape (n_1, n_2, ..., n_D).
        ranks (List[int]): List of ranks for each mode, length must match tensor's number of modes.
    Returns:
        Tuple[th.Tensor, List[th.Tensor]]: Core tensor of shape (r_1, r_2, ..., r_D) and a
        list of factor matrices, each of shape (n_d, r_d) for d in range(D).
    """

    assert len(ranks) == tensor.ndim, "Ranks must match the number of modes in the tensor"
    errors = []
    core_tensor, factor_matrices = HOSVD(tensor, ranks)
    if return_errors:
        reconstructed_tensor = reconstruct_tucker(core_tensor, factor_matrices)
        error = th.norm(tensor - reconstructed_tensor) / th.norm(tensor)
        errors.append(error.item())

    for _ in range(iters):
        for mode in range(tensor.ndim):
            Y = unfold_tensor(residual_mode_product(tensor, factor_matrices, mode), mode)
            U, _, _ = th.linalg.svd(Y, full_matrices=False)
            factor_matrices[mode] = U[:, : ranks[mode]]
        if return_errors:
            core_tensor = mode_product_batch(
                tensor, factor_matrices, list(range(tensor.ndim))
            )
            reconstructed_tensor = reconstruct_tucker(core_tensor, factor_matrices)
            error = th.norm(tensor - reconstructed_tensor) / th.norm(tensor)
            errors.append(error.item())

    core_tensor = mode_product_batch(tensor, factor_matrices, list(range(tensor.ndim)))
    if return_errors:
        return core_tensor, factor_matrices, errors
    else:
        return core_tensor, factor_matrices


def tucker_decomposition_sparse(
    tensor: th.Tensor,
    ranks: List[int],
    soft_iters: int = 5,
    soft_threshold: float = 0.01,
    hard_iters: int = 5,
    nz_core_coeffs: int = 10,
    return_errors: bool = False,
    return_nz: bool = False,
) -> Tuple[th.Tensor, List[th.Tensor]]:
    """Perform sparse Tucker decomposition on a tensor.
    Args:
        tensor (th.Tensor): Input tensor of shape (n_1, n_2, ..., n_D).
        ranks (List[int]): List of ranks for each mode, length must match tensor's number
        of modes.
        soft_iters (int): Number of iterations for soft thresholding.
        soft_threshold (float, float): start and end threshold for soft thresholding.
        hard_iters (int): Number of iterations for hard thresholding.
        nz_core_coeffs (int): Number of non-zero elements in core.
        return_errors (bool): Whether to return reconstruction errors.
        return_nz (bool): Whether to return the number of non-zero elements in the core
        tensor.
    Returns:
        Tuple[th.Tensor, List[th.Tensor]]: Core tensor of shape (r_1, r_2, ..., r_D) and a
        list of factor matrices, each of shape (n_d, r_d) for d in range(D).
    """
    assert len(ranks) == tensor.ndim, "Ranks must match the number of modes in the tensor"
    errors = []
    nz_count = []
    core_tensor, factor_matrices = HOSVD(tensor, ranks)
    for iter in range(soft_iters + hard_iters):
        for mode in range(tensor.ndim):
            res_modes = [d for d in range(tensor.ndim) if d != mode]
            Y = contracted_product(
                residual_mode_product(tensor, factor_matrices, mode),
                core_tensor,
                res_modes,
                res_modes,
            )
            U, _, _ = th.linalg.svd(Y, full_matrices=False)
            factor_matrices[mode] = U[:, : ranks[mode]]
        if iter < soft_iters:
            core_tensor_ = mode_product_batch(
                tensor, factor_matrices, list(range(tensor.ndim))
            )
            soft_threshold = smooth_bracket_threshold(
                core_tensor_,
                nz_core_coeffs,
                soft_threshold,
            )
            core_tensor = soft_thresholding(
                core_tensor_,
                soft_threshold,
            )
        else:
            core_tensor = hard_thresholding(
                mode_product_batch(tensor, factor_matrices, list(range(tensor.ndim))),
                nz_core_coeffs,
            )

        if return_errors:
            reconstructed_tensor = reconstruct_tucker(core_tensor, factor_matrices)
            error = th.norm(tensor - reconstructed_tensor) / th.norm(tensor)
            errors.append(error.item())
        if return_nz:
            nz_count.append(th.count_nonzero(core_tensor).item())

    match (return_errors, return_nz):
        case (True, True):
            return core_tensor, factor_matrices, errors, nz_count
        case (True, False):
            return core_tensor, factor_matrices, errors
        case (False, True):
            return core_tensor, factor_matrices, nz_count
        case (False, False):
            return core_tensor, factor_matrices


def tucker_decomposition_sparse_autograd(
    tensor: th.Tensor,
    ranks: List[int],
    soft_iters: int = 5,
    soft_threshold: float = 0.01,
    hard_iters: int = 5,
    nz_core_coeffs: int = 10,
    return_errors: bool = False,
    return_nz: bool = False,
) -> Tuple[th.Tensor, List[th.Tensor]]:
    core_tensor = th.randn(
        ranks, dtype=tensor.dtype, device=tensor.device, requires_grad=True
    )
    factor_matrices = [
        th.randn(
            tensor.shape[mode],
            ranks[mode],
            dtype=tensor.dtype,
            device=tensor.device,
            requires_grad=True,
        )
        for mode in range(tensor.ndim)
    ]
    # opt = th.optim.LBFGS(
    #     [core] + factor_matrices,
    #     lr=1,
    #     max_iter=20,
    # )

    # def closure():
    #     opt.zero_grad()
    #     reconstructed_tensor = mode_product_batch(
    #         core, [factor.T for factor in factor_matrices], list(range(tensor.ndim))
    #     )
    #     loss = (tensor - reconstructed_tensor).pow(2).sum()
    #     loss.backward()
    #     return loss

    errors = []
    nz_count = []
    for iter in range(soft_iters + hard_iters):
        # opt.step(closure)
        core_tensor.grad = None
        for mode in range(tensor.ndim):
            factor_matrices[mode].grad = None
        reconstructed_tensor = mode_product_batch(
            core_tensor,
            [factor.T for factor in factor_matrices],
            list(range(tensor.ndim)),
        )
        loss = (tensor - reconstructed_tensor).pow(2).mean()
        loss.backward()

        with th.no_grad():
            core_tensor.data = core_tensor.data - core_tensor.grad * 0.001
            for mode in range(tensor.ndim):
                factor_matrices[mode].data = (
                    factor_matrices[mode].data - factor_matrices[mode].grad * 0.001
                )

            # if iter < soft_iters:
            #     soft_threshold = smooth_bracket_threshold(
            #         core_tensor.data,
            #         nz_core_coeffs,
            #         soft_threshold,
            #     )
            #     core_tensor.data = soft_thresholding(core_tensor.data, soft_threshold)
            # elif iter >= soft_iters:
            #     core_tensor.data = hard_thresholding(core_tensor.data, nz_core_coeffs)
        if return_errors:
            error = th.norm(tensor - reconstructed_tensor) / th.norm(tensor)
            errors.append(error.item())
        if return_nz:
            nz_count.append(th.count_nonzero(core_tensor).item())

    match (return_errors, return_nz):
        case (True, True):
            return core_tensor, factor_matrices, errors, nz_count
        case (True, False):
            return core_tensor, factor_matrices, errors
        case (False, True):
            return core_tensor, factor_matrices, nz_count
        case (False, False):
            return core_tensor, factor_matrices


def mc_tucker_decomposition(
    tensors: List[th.Tensor],
    ranks: List[int],
    shared: List[int],
    iters: int = 10,
    return_errors: bool = False,
) -> List[Tuple[th.Tensor, List[th.Tensor]]]:
    """Perform joint Tucker decomposition on a set of tensors, where some of the modoes
    are shared.
    Args:
        tensors (List[th.Tensor]): List of input tensors of shape (n_1, n_2, ..., n_D).
        ranks (List[int]): List of ranks for each mode, length must match tensor's number
        of modes.
        shared (List[int]): List of modes that are shared across tensors.
        iters (int): Number of iterations for the decomposition.
        return_errors (bool): Whether to return reconstruction errors.
    Returns:
        List[Tuple[th.Tensor, List[th.Tensor]]]: A list of tuples, each containing a core
        tensor of shape (r_1, r_2, ..., r_D) and a list of factor matrices, each of shape
        (n_d, r_d) for d in range(D).
    """

    assert np.all(
        [len(ranks) == tensors[i].ndim for i in range(len(tensors))]
    ), "Ranks must match the number of modes in the tensor"
    M = len(tensors)
    errors = []
    core_tensors = []
    factor_matrices_s = {}  # shared factor matrices
    for mode in shared:
        factor_matrices_s[mode] = th.zeros(
            tensors[0].shape[mode],
            ranks[mode],
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        )
    factor_matrices_t = [
        [None] * tensors[m].ndim for m in range(M)
    ]  # per-tensor factor matrices
    for mode in range(tensors[0].ndim):
        if mode in shared:
            mats = []
            for m in range(M):
                mats.append(unfold_tensor(tensors[m], mode))
            Y = th.cat(mats, dim=1)
            U, _, _ = th.linalg.svd(Y, full_matrices=False)
            factor_matrices_s[mode] = U[:, : ranks[mode]]
            for m in range(M):
                factor_matrices_t[m][mode] = factor_matrices_s[
                    mode
                ]  # unnecessary copy but whatever
        else:
            for m in range(M):
                Y = unfold_tensor(tensors[m], mode)
                U, _, _ = th.linalg.svd(Y, full_matrices=False)
                factor_matrices_t[m][mode] = U[:, : ranks[mode]]

    if return_errors:
        errors_ = []
        for m in range(M):
            core_tensor = mode_product_batch(
                tensors[m], factor_matrices_t[m], list(range(tensors[m].ndim))
            )
            reconstructed_tensor = reconstruct_tucker(core_tensor, factor_matrices_t[m])
            error = th.norm(tensors[m] - reconstructed_tensor) / th.norm(tensors[m])
            errors_.append(error.item())
        errors.append(errors_)

    for _ in range(iters):
        for mode in range(tensors[0].ndim):
            if mode in shared:
                Y = 0
                for m in range(M):
                    Y += unfold_tensor(
                        residual_mode_product(tensors[m], factor_matrices_t[m], mode),
                        mode,
                    )
                U, _, _ = th.linalg.svd(Y, full_matrices=False)
                factor_matrices_s[mode] = U[:, : ranks[mode]]
                for m in range(M):
                    # overwrite shared columns
                    factor_matrices_t[m][mode] = factor_matrices_s[mode]
            else:
                for m in range(M):
                    Y = unfold_tensor(
                        residual_mode_product(tensors[m], factor_matrices_t[m], mode),
                        mode,
                    )
                    U, _, _ = th.linalg.svd(Y, full_matrices=False)
                    factor_matrices_t[m][mode] = U[:, : ranks[mode]]
        if return_errors:
            errors_ = []
            for m in range(M):
                core_tensor = mode_product_batch(
                    tensors[m], factor_matrices_t[m], list(range(tensors[m].ndim))
                )
                reconstructed_tensor = reconstruct_tucker(
                    core_tensor, factor_matrices_t[m]
                )
                error = th.norm(tensors[m] - reconstructed_tensor) / th.norm(tensors[m])
                errors_.append(error.item())
            errors.append(errors_)

    for m in range(M):
        core_tensor = mode_product_batch(
            tensors[m], factor_matrices_t[m], list(range(tensors[m].ndim))
        )
        core_tensors.append(core_tensor)

    out_list = []  # awkward return value
    for m in range(M):
        out_list.append((core_tensors[m], factor_matrices_t[m]))
    if return_errors:
        return out_list, errors
    else:
        return out_list


def mc_tucker_decomposition_sparse(
    tensors: List[th.Tensor],
    ranks: List[int],
    shared: List[int],
    soft_iters: int = 5,
    soft_threshold: float = 0.01,
    hard_iters: int = 5,
    nz_core_coeffs: int = 10,
    return_errors: bool = False,
    return_nz: bool = False,
) -> List[Tuple[th.Tensor, List[th.Tensor]]]:
    """Perform joint Tucker decomposition on a set of tensors, where some of the modoes
    are shared.
    Args:
        tensors (List[th.Tensor]): List of input tensors of shape (n_1, n_2, ..., n_D).
        ranks (List[int]): List of ranks for each mode, length must match tensor's number
        of modes.
        shared (List[int]): List of modes that are shared across tensors.
        iters (int): Number of iterations for the decomposition.
        return_errors (bool): Whether to return reconstruction errors.
    Returns:
        List[Tuple[th.Tensor, List[th.Tensor]]]: A list of tuples, each containing a core
        tensor of shape (r_1, r_2, ..., r_D) and a list of factor matrices, each of shape
        (n_d, r_d) for d in range(D).
    """

    assert np.all(
        [len(ranks) == tensors[i].ndim for i in range(len(tensors))]
    ), "Ranks must match the number of modes in the tensor"
    M = len(tensors)
    errors = []
    nz_count = []
    core_tensors = []
    factor_matrices_s = {}  # shared factor matrices
    for mode in shared:
        factor_matrices_s[mode] = th.zeros(
            tensors[0].shape[mode],
            ranks[mode],
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        )
    factor_matrices_t = [
        [None] * tensors[m].ndim for m in range(M)
    ]  # per-tensor factor matrices
    for mode in range(tensors[0].ndim):
        if mode in shared:
            mats = []
            for m in range(M):
                mats.append(unfold_tensor(tensors[m], mode))
            Y = th.cat(mats, dim=1)
            U, _, _ = th.linalg.svd(Y, full_matrices=False)
            factor_matrices_s[mode] = U[:, : ranks[mode]]
            for m in range(M):
                factor_matrices_t[m][mode] = factor_matrices_s[
                    mode
                ]  # unnecessary copy but whatever
        else:
            for m in range(M):
                Y = unfold_tensor(tensors[m], mode)
                U, _, _ = th.linalg.svd(Y, full_matrices=False)
                factor_matrices_t[m][mode] = U[:, : ranks[mode]]

    if return_errors:
        errors_ = []
        for m in range(M):
            core_tensor = mode_product_batch(
                tensors[m], factor_matrices_t[m], list(range(tensors[m].ndim))
            )
            core_tensors.append(core_tensor)
            reconstructed_tensor = reconstruct_tucker(core_tensor, factor_matrices_t[m])
            error = th.norm(tensors[m] - reconstructed_tensor) / th.norm(tensors[m])
            errors_.append(error.item())
        errors.append(errors_)
    if return_nz:
        nz_count_ = []
        for m in range(M):
            nz_count_.append(th.count_nonzero(core_tensors[m]).item())
        nz_count.append(nz_count_)

    for iter in range(soft_iters + hard_iters):
        for mode in range(tensors[0].ndim):
            if mode in shared:
                res_modes = [d for d in range(tensors[0].ndim) if d != mode]
                Y = 0
                for m in range(M):
                    Y += contracted_product(
                        residual_mode_product(tensors[m], factor_matrices_t[m], mode),
                        core_tensors[m],
                        res_modes,
                        res_modes,
                    )
                U, _, _ = th.linalg.svd(Y, full_matrices=False)
                factor_matrices_s[mode] = U[:, : ranks[mode]]
                for m in range(M):
                    # overwrite shared columns
                    factor_matrices_t[m][mode] = factor_matrices_s[mode]
            else:
                for m in range(M):
                    Y = contracted_product(
                        residual_mode_product(tensors[m], factor_matrices_t[m], mode),
                        core_tensors[m],
                        res_modes,
                        res_modes,
                    )
                    U, _, _ = th.linalg.svd(Y, full_matrices=False)
                    factor_matrices_t[m][mode] = U[:, : ranks[mode]]
            for m in range(M):
                if iter < soft_iters:
                    core_tensor_ = mode_product_batch(
                        tensors[m], factor_matrices_t[m], list(range(tensors[m].ndim))
                    )
                    soft_threshold = smooth_bracket_threshold(
                        core_tensor_,
                        nz_core_coeffs,
                        soft_threshold,
                    )
                    core_tensors[m] = soft_thresholding(
                        core_tensor_,
                        soft_threshold,
                    )
                else:
                    core_tensors[m] = hard_thresholding(
                        mode_product_batch(
                            tensors[m], factor_matrices_t[m], list(range(tensors[m].ndim))
                        ),
                        nz_core_coeffs,
                    )
        if return_errors:
            errors_ = []
            for m in range(M):
                reconstructed_tensor = reconstruct_tucker(
                    core_tensors[m], factor_matrices_t[m]
                )
                error = th.norm(tensors[m] - reconstructed_tensor) / th.norm(tensors[m])
                errors_.append(error.item())
            errors.append(errors_)
        if return_nz:
            nz_count_ = []
            for m in range(M):
                nz_count_.append(th.count_nonzero(core_tensors[m]).item())
            nz_count.append(nz_count_)

    out_list = []  # awkward return value
    for m in range(M):
        out_list.append((core_tensors[m], factor_matrices_t[m]))

    match (return_errors, return_nz):
        case (True, True):
            return out_list, errors, nz_count
        case (True, False):
            return out_list, errors
        case (False, True):
            return out_list, nz_count
        case (False, False):
            return out_list
