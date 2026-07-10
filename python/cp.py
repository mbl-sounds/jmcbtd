from itertools import product
import numpy as np


from typing import Dict, List

from utils import (
    DEVICE,
    DTYPE,
    fold_tensor,
    khatri_rao,
    rank1_inverse_update_exp,
    rankM_inverse_update_exp,
    unfold_tensor,
)

import torch as th


def c_ratio_cp(n_s: List[int], R: int) -> float:
    """
    Calculate the compression ratio for a CP decomposition.
    Args:
        n_s (List[int]): List of dimensions for each mode.
        R (int): Number of components.
    Returns:
        float: Compression ratio.
    """
    return 1 - (np.sum(n_s) * R) / (np.prod(n_s))


def c_ratio_coupled_cp(
    n_s: List[int], R: int, common_factors: Dict[int, List[int]], nr_mics: int
):
    """Calculate the compression ratio for a coupled CP decomposition.
    Args:
        n_s (List[int]): List of dimensions for each mode.
        R (int): Number of components.
        common_factors (Dict[int, List[int]]): Dictionary where keys are mode indices and
            values are lists of component indices that are shared across channels.
        nr_mics (int): Number of microphones (channels).
    Returns:
        float: Compression ratio.
    """
    nr_coefficients = 0
    n_h = np.prod(n_s)
    for d in range(len(n_s)):
        for r in range(R):
            if d in common_factors.keys() and r in common_factors[d]:
                # common factor
                nr_coefficients += n_s[d]
            else:
                # non-common factor
                nr_coefficients += n_s[d] * nr_mics
    c_ratio = 1 - nr_coefficients / (nr_mics * n_h)
    return c_ratio


def generate_random_decompositions(
    n_s: List[int], R: int, M: int = 1, common_factors: List[tuple] = []
) -> List[List[th.Tensor]]:
    """Generate random CP decomposition factors.
    Args:
        n_s (List[int]): List of dimensions for each mode.
        R (int): Number of components.
        M (int): Number of channels (default is 1).
        common_factors (List[tuple]): List of tuples (r, d) indicating common factors
            across channels, where r is the component index and d is the mode index.
    Returns:
        List[List[th.Tensor]]: A list of lists containing the factor matrices for each
        channel.
    """
    S = []
    for m in range(M):
        S.append([])
        for i, d in enumerate(n_s):
            S_ = th.randn(d, R, dtype=DTYPE, device=DEVICE)
            S_ /= th.norm(S_)
            S[-1].append(S_)
    for r, d in common_factors:
        for m in range(M):
            S[m][d][:, r] = S[0][d][:, r].clone()
    return S


def reconstruct_tensor_rank(S: List[th.Tensor], dims: List[int], rank: int) -> th.Tensor:
    """
    Reconstruct a tensor of a specific rank from its CP decomposition factors.
    Args:
        S (List[th.Tensor]): List of factor matrices, where each matrix corresponds to a mode.
        dims (List[int]): List of dimensions for each mode of the tensor.
        rank (int): The rank of the tensor to reconstruct.
    Returns:
        th.Tensor: Reconstructed tensor of the specified rank.
    """
    D = len(dims)
    f = th.outer(S[0][:, rank], S[1][:, rank])
    for i in range(2, D):
        f = f.unsqueeze(-1) * S[i][:, rank].reshape(*([1] * f.dim()), -1)
    return f


def reconstruct_cp(S: List[th.Tensor], dims: List[int]) -> th.Tensor:
    """
    Reconstruct a tensor from its CP decomposition factors.
    Args:
        S (List[th.Tensor]): List of factor matrices, where each matrix corresponds to a mode.
        dims (List[int]): List of dimensions for each mode of the tensor.
    Returns:
        th.Tensor: Reconstructed tensor.
    """
    R = S[0].shape[1]
    D = len(dims)
    H = th.zeros(dims, dtype=S[0].dtype, device=S[0].device)
    for r in range(R):
        # f = th.outer(S[0][:, r], S[1][:, r])
        # for i in range(2, D):
        #     f = f.unsqueeze(-1) * S[i][:, r].reshape(*([1] * f.dim()), -1)
        # H += f
        H += reconstruct_tensor_rank(S, dims, r)
    return H


def norm_factors(A: List[th.Tensor]) -> float:
    """
    Calculate the norm of the factors in a CP decomposition.
    Args:
        A (List[th.Tensor]): List of factor matrices, where each matrix corresponds to a
        mode.
    Returns:
        float: Norm of the factors.
    """
    D = len(A)
    R = A[0].shape[1]
    n = 0
    for r in range(R):
        for s in range(R):
            n_ = 1
            for i in range(D):
                n_ *= th.dot(A[i][:, r], A[i][:, s])
            n += n_
    return th.sqrt(n)


def cp_als(
    tensor: th.Tensor,
    R: int,
    iterations: int = 2000,
    normalize_dims: List[int] = None,
    regularization: float = 0.0,
) -> List[th.Tensor]:
    """
    Perform CP decomposition using Alternating Least Squares (ALS).
    Args:
        tensor (th.Tensor): Input tensor to decompose.
        R (int): Number of components (rank).
        iterations (int): Number of iterations for ALS (default is 2000).
        normalize_dims (List[int]): List of dimensions to normalize (default is None).
        regularization (float): Regularization parameter (default is 0.0).
    Returns:
        List[th.Tensor]: List of factor matrices, where each matrix corresponds to a mode.
    """
    dims = tensor.shape
    if len(dims) == len(normalize_dims):
        print(
            "Warning: All dimensions are being normalized. This will probably lead to nonsense results."
        )
    D = len(dims)
    A = [th.randn(l_d, R, dtype=tensor.dtype, device=tensor.device) for l_d in dims]
    for iter in range(iterations):
        for d in range(D):
            V = th.ones((R, R), dtype=tensor.dtype, device=tensor.device)
            for i in range(D):
                if i != d:
                    V = V * th.matmul(A[i].T, A[i])
            V = V + regularization * th.eye(R, device=tensor.device, dtype=tensor.dtype)
            A[d] = (
                unfold_tensor(tensor, d)
                @ khatri_rao([a for i, a in enumerate(A) if i != d])
                @ th.pinverse(V)
            )
            if normalize_dims is not None and d in normalize_dims:
                A[d] = A[d] / th.linalg.norm(A[d], axis=0)
    return A


def mc_cp_als_common(
    tensors: List[th.Tensor],
    R: int,
    common_factors: Dict[int, List[int]] = None,
    iterations: int = 2000,
    normalize_dims: List[int] = None,
    regularization: float = 0.0,
) -> List[th.Tensor]:
    """
    Perform a multi-channel CP decomposition with common factors across channels.
    Args:
        tensors (List[th.Tensor]): List of input tensors to decompose.
        R (int): Number of components (rank).
        common_factors (Dict[int, List[int]]): Dictionary where keys are mode indices and
            values are lists of component indices that are shared across channels.
        iterations (int): Number of iterations for ALS (default is 2000).
        normalize_dims (List[int]): List of dimensions to normalize (default is None).
        regularization (float): Regularization parameter (default is 0.0).
    Returns:
        Tuple[Dict[int, th.Tensor], List[List[th.Tensor]]]: A tuple containing:
            - A dictionary of shared factor matrices for each mode.
            - A list of lists containing the factor matrices for each tensor.
    """
    M = len(tensors)
    dims = tensors[0].shape
    D = len(dims)
    if len(dims) == len(normalize_dims):
        print(
            "Warning: All dimensions are being normalized. This will probably lead to nonsense results."
        )
    shared_idxs = {d: sorted(common_factors.get(d, [])) for d in range(D)}
    private_idxs = {d: [r for r in range(R) if r not in shared_idxs[d]] for d in range(D)}

    # A = [th.randn(l_d, R, dtype=DTYPE, device=DEVICE) for l_d in dims]
    # shared factor blocks
    A_shared = {
        d: th.randn(
            dims[d], len(shared_idxs[d]), dtype=tensors[0].dtype, device=tensors[0].device
        )
        for d in range(D)
    }

    # full factors per tensor m
    A_all = [[None for d in range(D)] for _ in range(M)]
    for m in range(M):
        for d in range(D):
            A_all[m][d] = th.randn(
                dims[d], R, dtype=tensors[0].dtype, device=tensors[0].device
            )
            # overwrite shared columns
            if shared_idxs[d]:
                A_all[m][d][:, shared_idxs[d]] = A_shared[d]

    for iter in range(iterations):
        for d in range(D):
            Vm = [None] * M
            MKTm = [None] * M
            for m in range(M):
                V = th.ones((R, R), dtype=tensors[0].dtype, device=tensors[0].device)
                for i in range(D):
                    if i != d:
                        V = V * th.matmul(A_all[m][i].T, A_all[m][i])

                # V = V + regularization * th.eye(R, device=DEVICE, dtype=DTYPE)
                MKT = unfold_tensor(tensors[m], d) @ khatri_rao(
                    [A_all[m][i] for i in range(D) if i != d]
                )
                Vm[m] = V
                MKTm[m] = MKT

            # compute shared factors
            C = shared_idxs[d]
            P = private_idxs[d]
            if C:
                V_sum = sum(Vm[m][C][:, C] for m in range(M))
                MKT_sum = 0
                for m in range(M):
                    V_pc = Vm[m][P][:, C]
                    A_p = A_all[m][d][:, P]
                    MKT_sum += MKTm[m][:, C] - A_p @ V_pc

                V_sum += regularization * th.eye(
                    len(C), device=tensors[0].device, dtype=tensors[0].dtype
                )

                A_shared[d] = MKT_sum @ th.linalg.pinv(V_sum)
                for m in range(M):
                    # overwrite shared columns
                    A_all[m][d][:, C] = A_shared[d]

            # compute private factors
            if P:
                for m in range(M):
                    V_pp = Vm[m][P][:, P]
                    MKT_p = MKTm[m][:, P]
                    V_cp = Vm[m][C][:, P]
                    A_c = A_shared[d]
                    MKT_p = MKT_p - A_c @ V_cp
                    V_pp += regularization * th.eye(
                        len(P), device=tensors[0].device, dtype=tensors[0].dtype
                    )
                    A_all[m][d][:, P] = MKT_p @ th.linalg.pinv(V_pp)

            if normalize_dims is not None and d in normalize_dims:
                A_shared[d] = A_shared[d] / th.linalg.norm(
                    A_shared[d], axis=0, keepdim=True
                )
                for m in range(M):
                    A_all[m][d] = A_all[m][d] / th.linalg.norm(
                        A_all[m][d], axis=0, keepdim=True
                    )
    return A_shared, A_all


def ip_nofold(X: th.Tensor, S: List[th.Tensor]) -> th.Tensor:
    R = S[0].shape[1]
    D = len(S)
    y_k_no_folding = 0
    for r in range(R):
        for d in range(D):
            if d == 0:
                X_ = X
            a_r_d = S[d][:, r, None]
            X_ = th.tensordot(X_, a_r_d, dims=([d], [0])).moveaxis(-1, d)
        y_k_no_folding += X_[0, 0]
    return y_k_no_folding


def ip_fold_r(
    X: th.Tensor, S: List[th.Tensor], D: int, dims: List[int], r: int
) -> th.Tensor:
    dims_ = dims.copy()
    for d in range(D):
        if d == 0:
            X_ = X
        a_r_d = S[d][:, r, None]
        X_ = unfold_tensor(X_, d)
        X_ = a_r_d.T @ X_
        dims_[d] = 1
        X_ = fold_tensor(X_, d, dims_)
    return X_


def ip_fold(X: th.Tensor, S: List[th.Tensor]) -> th.Tensor:
    R = S[0].shape[1]
    D = len(S)
    dims = [S[d].shape[0] for d in range(D)]
    y_k_folding = 0
    for r in range(R):
        y_k_folding += ip_fold_r(X, S, D, dims, r)[0, 0]
    return y_k_folding


def ip_loops(X: th.Tensor, S: List[th.Tensor], d: int) -> th.Tensor:
    R = S[0].shape[1]
    D = len(S)
    dims = [S[d].shape[0] for d in range(D)]
    y_k_loops = 0
    for r in range(R):
        a_r_d = S[d][:, r]
        prod = product(*[range(n) for d_, n in enumerate(dims) if d_ != d])
        for tensor_index_ in prod:
            tensor_index = tensor_index_[:d] + (slice(None),) + tensor_index_[d:]
            p = th.dot(X[tensor_index], a_r_d)
            for d_ in range(D):
                if d_ != d:
                    p *= S[d_][tensor_index[d_], r]
            y_k_loops += p
    return y_k_loops


def phi_rd(X: th.Tensor, S: List[th.Tensor], r: int, d: int) -> th.Tensor:
    D = len(S)
    dims = [S[d].shape[0] for d in range(D)]
    for d_ in range(D):
        if d_ == d:
            continue
        a_r_d = S[d_][:, r, None]
        X = unfold_tensor(X, d_)
        X = a_r_d.T @ X
        dims[d_] = 1
        X = fold_tensor(X, d_, dims)
    return X.squeeze()


def lr_conv(x: th.Tensor, S: List[th.Tensor]) -> th.Tensor:
    n_x = len(x)
    n_s = [S[i].shape[0] for i in range(len(S))]
    n_h = th.prod(th.tensor(n_s))
    y = th.zeros(n_x + n_h - 1, device=x.device, dtype=x.dtype)
    x_ = th.concatenate(
        (
            th.zeros(n_h - 1, device=x.device, dtype=x.dtype),
            x,
            th.zeros(n_h - 1, device=x.device, dtype=x.dtype),
        )
    )
    for n in range(n_h, n_x + 2 * n_h - 1):
        X = x_[n - n_h : n].flip([0]).reshape(n_s)
        y[n - n_h] = ip_fold(X, S)
    return y[: n_x + n_h - 1]


def online_est_cp(
    x,
    y,
    n_s,
    R,
    mu,
    alpha=0.98,
    cov_init=1.0,
    sc_init=0.000001,
    common_factors_est=[],
    common_factors_known=[],
    common_factors_true=[],
    rirs_true=None,
    verbose=False,
):
    """
    Estimates the low-rank tensor decomposition using online estimation.
    Args:
        x (th.Tensor): Input signal.
        y (List[th.Tensor]): List of output signals from microphones.
        n_s (List[int]): List of dimensions for each mode of the tensor(s).
        R (int): Number of components (rank).
        mu (float or tuple): Learning rate for common and non-common factors.
        alpha (float): Forgetting factor for the inverse update (default is 0.98).
        cov_init (float): Initial covariance value for the inverse update (default is 1.0).
        sc_init (float): Initial scaling value for the inverse update (default is 0.000001).
        common_factors_est (List[tuple]): List of tuples (r, d) indicating common factors to estimate, where r is the component index and d is the mode index.
        common_factors_known (List[tuple]): List of tuples (r, d) indicating common factors that are known, where r is the component index and d is the mode index.
        common_factors_true (List[th.Tensor]): List of true common factors if known.
        rirs_true (List[th.Tensor]): List of true RIRs for error calculation.
        verbose (bool): If True, prints progress information.
    Returns:
        Tuple[List[List[th.Tensor]], List[float], List[th.Tensor]]:
            - A: List of estimated factor matrices for each mode.
            - errors: List of errors for each sample.
            - h_est: List of estimated impulse responses for each microphone.
    """
    n_h = th.prod(th.tensor(n_s))
    n_x = len(x)
    nr_mics = len(y)
    D = len(n_s)
    if isinstance(mu, tuple):
        mu_common, mu_noncommon = mu
    else:
        mu_common = mu_noncommon = mu

    Q = [
        [
            [cov_init * th.eye(d, dtype=x.dtype, device=x.device) for d in n_s]
            for r in range(R)
        ]
        for m in range(nr_mics)
    ]
    A = []
    for m in range(nr_mics):
        A_ = [th.zeros(n_s[d], R, dtype=x.dtype, device=x.device) for d in range(D)]
        A.append(A_)

    A_bar = [th.randn(n_s[d], R, dtype=x.dtype, device=x.device) * 0.01 for d in range(D)]

    for m in range(nr_mics):
        for d in range(D):
            for r in range(R):
                A[m][d][:, r] = th.randn(n_s[d], dtype=x.dtype, device=x.device)
            A[m][d] /= th.norm(A[m][d])

    # Initialize common factors
    for r_, d_ in common_factors_known:
        # if the common factor is known, use it
        # jesus christ this is a hacky way to do it
        A_bar[d_][:, r_] = common_factors_true[0][d_][:, r_].clone()
        for m in range(nr_mics):
            A[m][d_][:, r_] = A_bar[d_][:, r_]

    errors = []
    h_est = [None for m in range(nr_mics)]

    for n in range(n_h, n_x):
        error_ = []
        if verbose:
            print(
                f"\rSample {n}/{n_x}, error: {None if n==n_h else 20*np.log10(np.mean(errors[-1]))} dB",
                end="",
            )
        X = x[n - n_h : n].flip(dims=[0]).reshape(n_s)

        # compute error
        e = []
        for m in range(nr_mics):
            y_rs = [ip_fold_r(X, A[m], D, n_s, r) for r in range(R)]
            e.append(y[m][n - 1] - sum(y_r_.squeeze() for y_r_ in y_rs))

        # update common factors
        for r_, d_ in common_factors_est:
            if (r_, d_) in common_factors_known:
                continue
            grad = 0
            hess = []
            for m in range(nr_mics):
                phi_rd_ = phi_rd(X, A[m], r_, d_)
                grad += -phi_rd_ * e[m]
                hess.append(phi_rd_)
            U = th.stack(hess, dim=1)
            Q[0][r_][d_] = rankM_inverse_update_exp(Q[0][r_][d_], U, alpha=alpha)
            A_bar[d_][:, r_] -= mu_common * Q[0][r_][d_] @ grad
            for m in range(nr_mics):
                A[m][d_][:, r_] = A_bar[d_][:, r_]

        # update non-common factors
        for m in range(nr_mics):
            for d_ in range(D):
                for r_ in range(R):
                    if (r_, d_) in common_factors_est:
                        continue
                    phi_rd_ = phi_rd(X, A[m], r_, d_)
                    grad = -phi_rd_ * e[m]

                    Q[m][r_][d_] = rank1_inverse_update_exp(
                        Q[m][r_][d_], phi_rd_, phi_rd_, alpha=alpha
                    )
                    A[m][d_][:, r_] -= mu_noncommon * Q[m][r_][d_] @ grad

        if rirs_true is not None:
            for m in range(nr_mics):
                h_est[m] = reconstruct_cp(A[m], n_s).flatten()
                error_.append(th.norm(rirs_true[m] - h_est[m]) / th.norm(rirs_true[m]))
            errors.append(error_)
    return A, errors, h_est


def online_est_cp_u(
    x,
    y,
    n_s,
    R,
    mu,
    alpha=0.98,
    cov_init=1.0,
    sc_init=0.000001,
    common_factors_est=[],
    rirs_true=None,
    verbose=False,
):
    """
    Estimates the low-rank tensor decomposition using online estimation with a
    simplified update rule.
    Args:
        x (th.Tensor): Input signal.
        y (List[th.Tensor]): List of output signals from microphones.
        n_s (List[int]): List of dimensions for each mode of the tensor(s).
        R (int): Number of components (rank).
        mu (float or tuple): Learning rate for common and non-common factors.
        alpha (float): Forgetting factor for the inverse update (default is 0.98).
        cov_init (float): Initial covariance value for the inverse update (default is 1.0).
        sc_init (float): Initial scaling value for the inverse update (default is 0.000001).
        common_factors_est (List[tuple]): List of tuples (r, d) indicating common factors to estimate, where r is the component index and d is the mode index.
        rirs_true (List[th.Tensor]): List of true RIRs for error calculation.
        verbose (bool): If True, prints progress information.
    Returns:
        Tuple[List[List[th.Tensor]], List[float], List[th.Tensor]]:
            - A: List of estimated factor matrices for each mode.
            - errors: List of errors for each sample.
            - h_est: List of estimated impulse responses for each microphone.
    """
    n_h = th.prod(th.tensor(n_s))
    n_x = len(x)
    nr_mics = len(y)
    D = len(n_s)
    if isinstance(mu, tuple):
        mu_common, mu_noncommon = mu
    else:
        mu_common = mu_noncommon = mu

    Q = [
        [
            [cov_init * th.eye(d, dtype=x.dtype, device=x.device) for d in n_s]
            for r in range(R)
        ]
        for m in range(nr_mics)
    ]
    A = []
    for m in range(nr_mics):
        A_ = [th.zeros(n_s[d], R, dtype=x.dtype, device=x.device) for d in range(D)]
        A.append(A_)

    A_bar = [th.randn(n_s[d], R, dtype=x.dtype, device=x.device) * 0.01 for d in range(D)]

    Deltas = []
    for m in range(nr_mics):
        Deltas_ = [th.zeros(n_s[d], R, dtype=x.dtype, device=x.device) for d in range(D)]
        Deltas.append(Deltas_)

    Deltas_bar = [
        th.zeros(n_s[d], R, dtype=x.dtype, device=x.device) * 0.01 for d in range(D)
    ]

    for m in range(nr_mics):
        for d in range(D):
            for r in range(R):
                A[m][d][:, r] = th.randn(n_s[d], dtype=x.dtype, device=x.device)
            A[m][d] /= th.norm(A[m][d])

    errors = []
    h_est = [None for m in range(nr_mics)]

    for n in range(n_h, n_x):
        error_ = []
        if verbose:
            print(
                f"\rSample {n}/{n_x}, error: {None if n==n_h else 20*np.log10(np.mean(errors[-1]))} dB",
                end="",
            )
        X = x[n - n_h : n].flip(dims=[0]).reshape(n_s)

        # compute error
        e = []
        for m in range(nr_mics):
            y_rs = [ip_fold_r(X, A[m], D, n_s, r) for r in range(R)]
            e.append(y[m][n - 1] - sum(y_r_.squeeze() for y_r_ in y_rs))

        # update common factors
        for r_, d_ in common_factors_est:
            grad = 0
            hess = []
            for m in range(nr_mics):
                phi_rd_ = phi_rd(X, A[m], r_, d_)
                grad += -phi_rd_ * e[m]
                hess.append(phi_rd_)
            U = th.stack(hess, dim=1)
            Deltas_bar[d_][:, r_] = -mu_common * grad

        # update non-common factors
        for m in range(nr_mics):
            for d_ in range(D):
                for r_ in range(R):
                    if (r_, d_) in common_factors_est:
                        continue
                    phi_rd_ = phi_rd(X, A[m], r_, d_)
                    grad = -phi_rd_ * e[m]
                    Deltas[m][d_][:, r_] = -mu_noncommon * grad

        for m in range(nr_mics):
            for d_ in range(D):
                A[m][d_] += Deltas[m][d_]
        for r_, d_ in common_factors_est:
            A_bar[d_][:, r_] += Deltas_bar[d_][:, r_]
            for m in range(nr_mics):
                A[m][d_][:, r_] = A_bar[d_][:, r_]

        if rirs_true is not None:
            for m in range(nr_mics):
                h_est[m] = reconstruct_cp(A[m], n_s).flatten()
                error_.append(th.norm(rirs_true[m] - h_est[m]) / th.norm(rirs_true[m]))
            errors.append(error_)
    return A, errors, h_est
