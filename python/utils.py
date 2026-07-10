import numpy as np
import torch as th
from scipy.optimize import linear_sum_assignment
import kmeans as thkmeans
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Tuple, Dict
import functools
import random

DEVICE = th.device("cpu")
DTYPE = th.float32

# ########################################################################################
# ########################################################################################
# ERROR MEASURES
# ########################################################################################


def NPM(a: th.Tensor, b: th.Tensor) -> float:
    """
    Computes the Normalized Projection Misalignment (NPM) for two vectors a and b.

    Parameters
    ----------
    a: th.Tensor
            Column vector
    b: th.Tensor
            Column vector

    Returns
    -------
    NPM: th.float64
            Normalized Projection Misalignment
    """
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if b.ndim == 1:
        b = b.reshape(-1, 1)
    if b.shape[1] > 1:
        b = b.T.reshape(-1, 1)
    e = b - (b.conj().T @ a) / (a.conj().T @ a) * a
    return th.norm(e) / th.norm(b)


def NM(a: th.Tensor, b: th.Tensor) -> th.Tensor:
    """
    Computes the Normalized Mean (NM) for two vectors a and b.
    Args:
        a (th.Tensor): First vector.
        b (th.Tensor): Second vector.
    Returns:
        float: Normalized Mean (NM) between a and b."""
    return th.norm(a - b) / th.norm(a)


def align_misalign_err(h_hat, h_true, eps=1e-12):
    # normalize energies
    h_hat = h_hat / (h_hat.norm() + eps)
    h_true = h_true / (h_true.norm() + eps)
    # best circular (or do linear) shift
    xcorr = th.fft.ifft(th.fft.fft(h_hat) * th.conj(th.fft.fft(h_true))).real
    s = int(th.argmax(xcorr))
    h_true_s = th.roll(h_true, shifts=s)
    return (h_hat - h_true_s).norm() / (h_true_s.norm() + eps)


@th.no_grad()
def ls_rir_estimate(
    x: th.Tensor, y: th.Tensor, n_h: int, lam: float = 0.0  # (L + n_h - 1, M)
):  # ridge (0 = plain LS)
    """
    Returns h_hat with shape (M, n_h) — one LS (or ridge) solution per channel.
    """
    device, dtype = x.device, x.dtype
    L = x.numel()
    T = L + n_h - 1
    assert y.shape[0] == T

    # Build Toeplitz design for 'full' conv: y[t] = sum_k h[k] * x[t-k]
    # X[t, k] = x_pad[t + n_h - 1 - k], with zero padding on both sides.
    x_pad = F.pad(x, (n_h - 1, n_h - 1))  # (L + 2*(n_h-1),)
    # Sliding windows (T, n_h), then reverse last dim to implement t-k
    X = x_pad.as_strided(size=(T, n_h), stride=(1, 1)).flip(-1).contiguous()

    # Normal equations: (X^T X + lam I) H = X^T Y, solved for all M jointly.
    Xt = X.transpose(0, 1)  # (n_h, T)
    A = Xt @ X  # (n_h, n_h)
    if lam > 0:
        A = A + lam * th.eye(n_h, device=device, dtype=dtype)
    B = Xt @ y  # (n_h, M)

    H = th.linalg.solve(A, B)  # (n_h, M)
    return H.transpose(0, 1)  # (M, n_h)


def get_linear_array(center, d, nr_mics, rotation=None):
    """Generate a linear microphone array centered at 'center' with 'nr_mics' microphones
    spaced by 'd' meters. Optionally rotate the array by 'rotation' radians around the z-axis.
    """
    array_len = d * (nr_mics - 1)
    base_position = np.array(
        [center[0] - array_len / 2, center[1], center[2]]
    )  # Base position of the microphone array [x, y, z]
    mic_positions = [base_position + i * np.array([d, 0, 0]) for i in range(nr_mics)]
    if rotation is not None:
        # Rotation matrix around z-axis
        R = np.array(
            [
                [np.cos(rotation), -np.sin(rotation), 0],
                [np.sin(rotation), np.cos(rotation), 0],
                [0, 0, 1],
            ]
        )
        mic_positions = [R @ (pos - center) + center for pos in mic_positions]
    return np.array(mic_positions)


def get_circular_array(center, radius, nr_mics, rotation=None):
    """Generate a circular microphone array centered at 'center' with 'nr_mics' microphones
    spaced evenly on a circle of 'radius' meters. Optionally rotate the array by 'rotation'
    radians around the z-axis.
    """
    mic_positions = []
    for i in range(nr_mics):
        angle = 2 * np.pi * i / nr_mics
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        z = center[2]
        mic_positions.append(np.array([x, y, z]))
    if rotation is not None:
        # Rotation matrix around z-axis
        R = np.array(
            [
                [np.cos(rotation), -np.sin(rotation), 0],
                [np.sin(rotation), np.cos(rotation), 0],
                [0, 0, 1],
            ]
        )
        mic_positions = [R @ (pos - center) + center for pos in mic_positions]
    return np.array(mic_positions)


# ########################################################################################
# ########################################################################################
# SVD DECOMPOSITION
# ########################################################################################


def c_ratio_glram(
    n_s: List[int], l_1: int, l_2: int, nr_mics: int, n_R: int, n_L: int
) -> float:
    """
    Calculate the compression ratio for a Generalized Low-Rank Approximation Model
    (GLRAM).
    Args:
        n_s (List[int]): List of tensor dimensions.
        l_1 (int): Rank for the first mode.
        l_2 (int): Rank for the second mode.
        nr_mics (int): Number of microphones (channels).
        n_R (int): Number of right factors.
        n_L (int): Number of left factors.
    Returns:
        float: Compression ratio.
    """
    return 1 - (n_L * n_s[0] * l_1 + nr_mics * l_1 * l_2 + n_R * n_s[1] * l_2) / (
        nr_mics * n_s[0] * n_s[1]
    )


def svd_decomp(matrix: th.Tensor, R: int) -> List[th.Tensor]:
    # Perform SVD
    U, S, V = th.linalg.svd(matrix)

    # Truncate to R singular values
    U_truncated = U[:, :R]
    S_truncated = S[:R]
    Vh_truncated = V[:R, :].T

    return U_truncated * S_truncated, Vh_truncated


@th.no_grad()
def QR_mps_batched(
    A: th.Tensor,
    reorth_steps: int = 2,
    shift: float = 1e-8,
) -> Tuple[th.Tensor, th.Tensor]:
    """
    Batched, MPS-friendly Modified Gram-Schmidt QR with reorthogonalization.

    Args:
        A: (*B, m, n) with m >= n
        reorth_steps: number of MGS reorth passes (>=1)
        shift: minimum column norm / regularization

    Returns:
        Q: (*B, m, n) with (approx) orthonormal columns
        R: (*B, n, n) upper triangular
    """
    device = A.device
    dtype = A.dtype
    *B, m, n = A.shape
    if m < n:
        raise ValueError(f"QR requires m >= n; got m={m}, n={n}")

    # Work on a copy (like your original)
    # A_work = A.clone()

    # Allocate outputs
    Q = th.zeros(*B, m, n, device=device, dtype=dtype)
    R = th.zeros(*B, n, n, device=device, dtype=dtype)

    # Precompute some helpers
    def t(x):  # transpose last two dims
        return x.transpose(-2, -1)

    # Modified Gram–Schmidt, batched
    for k in range(n):
        # Take k-th column (vector) across the batch
        # v = A_work[..., :, k].clone()  # (*B, m)
        v = A[..., :, k]

        if k > 0:
            # Previous Q columns: (*B, m, k)
            Q_prev = Q[..., :, :k]

            # First orthogonalization pass
            # r = Q_prev^T v  -> (*B, k)
            r = (t(Q_prev) @ v.unsqueeze(-1)).squeeze(-1)
            R[..., :k, k] = r
            # v = v - Q_prev r
            v = v - (Q_prev @ r.unsqueeze(-1)).squeeze(-1)

            # Reorthogonalization passes
            for _ in range(max(0, reorth_steps - 1)):
                proj = (t(Q_prev) @ v.unsqueeze(-1)).squeeze(-1)  # (*B, k)
                R[..., :k, k] = R[..., :k, k] + proj
                v = v - (Q_prev @ proj.unsqueeze(-1)).squeeze(-1)

        # Column norm and regularization (batched)
        v_norm = th.linalg.norm(v, dim=-1)  # (*B,)
        small = v_norm < shift

        if small.any():
            # Build a random replacement, orthogonalize it to previous columns
            v_rand = th.randn(*B, m, device=device, dtype=dtype) * shift
            if k > 0:
                Q_prev = Q[..., :, :k]
                proj = (t(Q_prev) @ v_rand.unsqueeze(-1)).squeeze(-1)  # (*B, k)
                v_rand = v_rand - (Q_prev @ proj.unsqueeze(-1)).squeeze(-1)

            # Selectively replace the small-norm entries
            v = th.where(small.unsqueeze(-1), v_rand, v)
            v_norm = th.linalg.norm(v, dim=-1)
            # Enforce a hard floor
            v_norm = th.maximum(v_norm, th.full_like(v_norm, shift))

        # Normalize and write out
        R[..., k, k] = v_norm
        Q[..., :, k] = v / v_norm.unsqueeze(-1)

    # A couple of refinement steps (batched)
    Q, R = refinement_step_batched(Q, R, A)
    Q, R = refinement_step_batched(Q, R, A)

    return Q, R


@th.no_grad()
def refinement_step_batched(Q: th.Tensor, R: th.Tensor, A: th.Tensor):
    """
    One batched refinement sweep:
      residual := A - Q R
      residual := residual - Q(Q^T residual)  # orthogonalize residual vs Q
      dR := Q^T residual
      R <- R + dR
    """
    # residual: (*B, m, n)
    residual = A - (Q @ R)

    # Orthogonalize residual columns against Q in one shot:
    # P = Q^T residual  -> (*B, n, n)
    P = Q.transpose(-2, -1) @ residual
    residual = residual - (Q @ P)

    # Update R
    dR = Q.transpose(-2, -1) @ residual
    return Q, R + dR


# ########################################################################################
# ########################################################################################
# GENERAL UTILITY FUNCTIONS
# ########################################################################################


@th.jit.script
def rank1_inverse_update(
    matrix_inv: th.Tensor, u: th.Tensor, v: th.Tensor = None
) -> th.Tensor:
    if v is None:
        v = u
    uvT = th.outer(u, v)
    return matrix_inv - (matrix_inv @ uvT @ matrix_inv) / (1 + th.dot(v, matrix_inv @ u))


@th.jit.script
def rankM_update(matrix: th.Tensor, U: th.Tensor) -> th.Tensor:
    matrix = matrix + U @ U.T
    return matrix


@th.jit.script
def rankM_inverse_update(
    matrix_inv: th.Tensor,
    U: th.Tensor,
    device: th.device = DEVICE,
    dtype: th.dtype = DTYPE,
) -> th.Tensor:
    P = th.linalg.inv(
        th.eye(U.shape[1], device=device, dtype=dtype) + U.T @ matrix_inv @ U
    )
    return matrix_inv - matrix_inv @ U @ P @ U.T @ matrix_inv


@th.jit.script
def rank1_inverse_update_exp(
    Q_inv: th.Tensor, u: th.Tensor, v: th.Tensor = None, alpha: float = 0.98
) -> th.Tensor:
    if v is None:
        v = u
    uvT = th.outer(u, v)
    return 1 / alpha * Q_inv - (1 - alpha) / alpha**2 * (Q_inv @ uvT @ Q_inv) / (
        1 + (1 - alpha) / alpha * th.dot(v, Q_inv @ u)
    )


@th.jit.script
def rankM_inverse_update_exp(
    Q_inv: th.Tensor,
    U: th.Tensor,
    alpha: float = 0.98,
    device: th.device = DEVICE,
    dtype: th.dtype = DTYPE,
) -> th.Tensor:
    P = th.linalg.inv(
        alpha / (1 - alpha) * th.eye(U.shape[1], device=device, dtype=dtype)
        + U.T @ Q_inv @ U
    )
    return 1 / alpha * (Q_inv - Q_inv @ U @ P @ U.T @ Q_inv)


def soft_thresholding(x: th.Tensor, threshold: float) -> th.Tensor:
    """
    Apply soft thresholding to a tensor element-wise.
    sign(x) * max(|x| - threshold/2, 0)
    Args:
        x (th.Tensor): Input tensor.
        threshold (float): Threshold value.
    Returns:
        th.Tensor: Tensor after applying soft thresholding.
    """
    return th.sign(x) * th.clamp(th.abs(x) - threshold / 2, min=0.0)


st = functools.wraps(soft_thresholding)(soft_thresholding)


def hard_thresholding(x: th.Tensor, K: int) -> th.Tensor:
    """
    Apply hard thresholding to a tensor.
    Keeps the K largest elements and sets the rest to zero.
    Args:
        x (th.Tensor): Input tensor.
        K (int): Number of largest elements to keep.
    Returns:
        th.Tensor: Tensor after applying hard thresholding.
    """
    if K <= 0:
        return th.zeros_like(x)
    flat = x.abs().view(-1)
    if flat.numel() > K:
        cutoff = flat.kthvalue(flat.numel() - K + 1).values
    else:
        cutoff = 0.0
    mask = flat >= cutoff
    mask = mask.view(x.shape)
    x *= mask
    return x


ht = functools.wraps(hard_thresholding)(hard_thresholding)


def shared_list_to_dict(shared_list: List[Tuple[int, int]]) -> Dict[int, List[int]]:
    shared_dict = {}
    for r, d in shared_list:
        if d not in shared_dict:
            shared_dict[d] = []
        shared_dict[d].append(r)
    return shared_dict


def shared_dict_to_list(shared_dict: Dict[int, List[int]]) -> List[Tuple[int, int]]:
    shared_list = []
    for d, rs in shared_dict.items():
        for r in rs:
            shared_list.append((r, d))
    return shared_list


def compute_principal_angles(A: th.Tensor, B: th.Tensor, n: int = None) -> th.Tensor:
    """
    Compute the principal angles between the subspaces spanned by the columns of A and B.
    A and B are assumed to be matrices with shape (n, p) and (n, q) respectively.
    """
    if n is None:
        n = min(A.shape[1], B.shape[1])
    _, S, _ = th.linalg.svd(A.T @ B)
    principal_angles = th.arccos(S[:n])
    return principal_angles


def compute_grassmann_distance(principal_angles: th.Tensor) -> float:
    """
    Compute the Grassmann distance from the principal angles. The Grassmann distance is
    defined as the square root of the sum of the squares of the principal angles.
    """
    return th.sqrt(th.sum(principal_angles**2))


def compute_affinity_matrix(
    factors: List[List[List[th.Tensor]]],
    sigma: float = None,
    blocks_to_cluster: List[List[int]] = None,
) -> th.Tensor:
    """
    Compute the affinity matrix for a set of decompositions. Args:
        factors (List[List[List[th.Tensor]]]): List (channels) of lists (ranks/blocks) of
        lists (modes) factor matrices for each decomposition.
    Returns:
        th.Tensor: Affinity tensor of shape (D, R, M, M).
    """
    M = len(factors)
    R = len(factors[0])
    D = len(factors[0][0])

    if blocks_to_cluster is None:
        blocks_to_cluster = [list(range(R)) for _ in range(D)]

    dist = th.zeros((D, R, M, M), device=DEVICE, dtype=DTYPE)
    for d in range(D):  # could be optimized, but M and R are usually smallish
        for r in blocks_to_cluster[d]:
            for m1 in range(M):
                for m2 in range(M):
                    if m1 == m2:
                        continue
                    A = factors[m1][r][d]
                    B = factors[m2][r][d]
                    dist[d, r, m1, m2] = compute_grassmann_distance(
                        compute_principal_angles(A, B, n=6)
                    )
    # nz_dist = dist[0][dist[0] > 0]
    # if sigma is None:
    #     sigma = th.median(nz_dist).item()
    affinity = th.exp(-dist / (2 * sigma**2))
    return affinity, sigma


@th.no_grad()
def _pairwise_chordal_cost_one_block(
    Q: th.Tensor,  # (M, n_d, k_d)
    assume_orthonormal: bool = True,
) -> th.Tensor:
    """
    Squared chordal distance between channel subspaces for a fixed (d,r):
      d^2(i,j) = k_d - ||Q_i^T Q_j||_F^2
    Returns C: (M, M) with zeros on the diagonal.
    """
    if not assume_orthonormal:
        Q, _ = th.linalg.qr(Q, mode="reduced")  # (M,n_d,k_d)

    # X[i,j] = Q[i]^T @ Q[j] -> (M,M,k_d,k_d)
    X = th.einsum("ink,jnl->ijkl", Q, Q)
    frob2 = (X * X).sum(dim=(-2, -1))  # (M,M)
    k = Q.shape[-1]
    C = (k - frob2).clamp_min_(0.0)
    C.fill_diagonal_(0.0)
    return C


@th.no_grad()
def _pairwise_grassmann_cost_one_block(
    Q: th.Tensor,  # (M, n_d, k_d)
    assume_orthonormal: bool = True,
) -> th.Tensor:
    """
    Sum of squared principal angles between channel subspaces for a fixed (d,r).
    Returns C: (M, M) with zeros on the diagonal.
    """
    if not assume_orthonormal:
        Q, _ = th.linalg.qr(Q, mode="reduced")

    M, _, k = Q.shape
    X = th.einsum("ink,jnl->ijkl", Q, Q).reshape(M * M, k, k)  # (M*M,k,k)
    S = th.linalg.svdvals(X).clamp_(0, 1)  # (M*M,k)
    theta2 = (th.arccos(S) ** 2).sum(dim=-1).view(M, M)  # (M,M)
    theta2.fill_diagonal_(0.0)
    return theta2


@th.no_grad()
def compute_affinity_matrices_batched(
    A: list[th.Tensor],  # list[D], each (M, R, n_d, k_d)
    sigma: float | None = None,
    blocks_to_cluster: list[list[int]] | None = None,  # per-mode list of r's
    metric: str = "chordal",  # "chordal" (fast) or "grassmann"
    assume_orthonormal: bool = True,
) -> tuple[th.Tensor, float]:
    """
    Returns:
      affinity: (D, R, M, M) with per-(d,r) channel×channel affinities
      sigma:    the scale used (median of off-diagonals if sigma=None)

    Notes:
      • A[d] is your batched factor tensor for mode d: (M, R, n_d, k_d).
      • We compute distances only for r in blocks_to_cluster[d]; others stay zero
        (with affinity 1 on diagonal).
    """
    D = len(A)
    M, R = A[0].shape[:2]
    device, dtype = A[0].device, A[0].dtype

    if blocks_to_cluster is None:
        blocks_to_cluster = [list(range(R)) for _ in range(D)]

    # choose distance function
    pair_cost = (
        _pairwise_chordal_cost_one_block
        if metric == "chordal"
        else _pairwise_grassmann_cost_one_block
    )

    dist = th.zeros((D, R, M, M), device=device, dtype=dtype)
    mask = th.zeros((D, R), dtype=th.bool, device=device)

    # fill distances
    for d in range(D):
        A_d = A[d]  # (M,R,n_d,k_d)
        for r in blocks_to_cluster[d]:
            C = pair_cost(A_d[:, r], assume_orthonormal=assume_orthonormal)  # (M,M)
            dist[d, r].copy_(C)
            mask[d, r] = True

    # pick sigma from off-diagonals of included blocks
    if sigma is None:
        if mask.any():
            # collect off-diagonals for selected (d,r)
            Dsel = dist[mask].view(-1, M, M)
            off = Dsel[..., ~th.eye(M, dtype=th.bool, device=device)].reshape(-1)
            sigma = off.median().item() if off.numel() > 0 else 1.0
        else:
            sigma = 1.0

    # convert to affinities
    aff = th.exp(-dist / (2.0 * (sigma**2)))
    # ensure perfect self-affinity
    eyeM = th.eye(M, device=device, dtype=dtype)
    aff += (1 - aff) * eyeM  # sets diagonal to 1.0

    return aff, dist, sigma


def exclude_isolated_nodes(
    affinity: th.Tensor,
    threshold=0.1,
    blocks_to_cluster: List[List[int]] = None,
) -> Tuple[List[int], List[List[th.Tensor]]]:
    """
    Exclude isolated nodes from the affinity matrix based on a threshold.
    Returns the indices of the non-isolated nodes and the modified affinity matrix.
    """
    D = affinity.shape[0]
    R = affinity.shape[1]
    if blocks_to_cluster is None:
        blocks_to_cluster = [list(range(R)) for _ in range(D)]
    affinity_not_isolated = []
    indices_not_isolated = []
    affinity[affinity < threshold] = 0.0
    for d in range(D):
        affinity_not_isolated.append([])
        indices_not_isolated.append([])
        for r in blocks_to_cluster[d]:
            aff_sum = affinity[d][r].sum(dim=1) - 1  # subtract self-loops
            non_isolated_nodes = th.where(aff_sum > threshold)[0]
            if non_isolated_nodes.numel() == 0:
                affinity_not_isolated[-1].append(None)
                indices_not_isolated[-1].append(None)
                continue  # Skip if there are no non-isolated nodes
            affinity_non_iso_d = affinity[d][r][non_isolated_nodes][:, non_isolated_nodes]
            affinity_not_isolated[-1].append(affinity_non_iso_d)
            indices_not_isolated[-1].append(non_isolated_nodes.tolist())
    return indices_not_isolated, affinity_not_isolated


def spectral_clustering(
    affinity: List[List[th.Tensor]],
    n_clusters_max: int = 10,
    blocks_to_cluster: List[List[int]] = None,
) -> Tuple[List[List[List[int]]], List[th.Tensor]]:
    """
    Perform spectral clustering on the affinity matrices (slices of the tensor).
    Args:
        affinity (th.Tensor): List of affinity matrices of shape (N, N) where N is the
        number of non-isolated nodes.
        n_clusters_max (int): Maximum number of clusters to form.
    Returns:
        Tuple[List[th.Tensor], List[th.Tensor]]: Cluster labels and eigenvalues for each
        mode.
    """
    D = len(affinity)
    R = len(affinity[0])
    if blocks_to_cluster is None:
        blocks_to_cluster = [list(range(R)) for _ in range(D)]
    labels = []
    n_clusterss = []
    eigvals = []
    for d in range(D):
        labels.append({})
        n_clusterss.append({})
        eigvals.append({})
        for r in blocks_to_cluster[d]:
            if affinity[d][r] is None:  # Skip if there are no non-isolated nodes
                labels[-1][r] = None
                n_clusterss[-1][r] = None
                eigvals[-1][r] = None
                continue  # Skip if there are no non-isolated nodes
            N = affinity[d][r].shape[0]
            if N <= 2:  # Not enough nodes to form clusters
                labels[-1][r] = None
                n_clusterss[-1][r] = None
                eigvals[-1][r] = None
                continue
            deg = affinity[d][r].sum(dim=1)
            deg_inv_sqrt = th.diag(1.0 / th.sqrt(deg))
            L = (
                th.eye(N, dtype=DTYPE, device=DEVICE)
                - deg_inv_sqrt @ affinity[d][r] @ deg_inv_sqrt
            )  # Normalized Laplacian

            eigvals_, eigvecs = th.linalg.eigh(L)
            gaps = th.abs(eigvals_[:-1] - eigvals_[1:])
            n_clusters = th.argmax(gaps).item() + 1
            if n_clusters > n_clusters_max:
                n_clusters = n_clusters_max
            n_clusterss[-1][r] = n_clusters
            if n_clusters == 1:
                labels[-1][r] = [0] * N
                eigvals[-1][r] = eigvals_[:1]
            else:
                eigvecs = eigvecs[:, :n_clusters]
                # row normalize the eigenvectors
                eigvecs = eigvecs / th.norm(eigvecs, dim=1, keepdim=True)
                # Perform k-means clustering on the rows of the eigenvector matrix
                labels_, _ = thkmeans.kmeans(
                    X=eigvecs, num_clusters=n_clusters, device=DEVICE
                )
                eigvals[-1][r] = eigvals_[:n_clusters]
                labels[-1][r] = labels_.tolist()
    return labels, n_clusterss, eigvals


def labels_to_clusters(
    M: int,
    labels: List[Dict[int, List[int]]],
    indices: List[List[int]],
    blocks_to_cluster: List[List[int]] = None,
) -> Dict[int, Dict[int, Dict[int, List[int]]]]:
    """
    Convert labels to a dictionary of clusters.
    Args:
        M (int): Number of microphones (channels).
        labels (List[Dict[int, List[int]]]): Cluster labels for each mode.
        indices (List[List[int]]): Indices of the non-isolated nodes for each mode.
    Returns:
        Dict[int, Dict[int, Dict[int, List[int]]]]: Dictionary mapping mode indices to
        cluster assignments. The structure is {mode: {rank: {cluster_label: [list of
        channels in the cluster]}}}}.
    """
    clusters = {}
    D = len(labels)
    R = len(labels[0])
    if blocks_to_cluster is None:
        blocks_to_cluster = [list(range(R)) for _ in range(D)]
    for d in range(D):
        clusters[d] = {}
        for r in blocks_to_cluster[d]:
            clusters[d][r] = {}
            if r not in labels[d] or labels[d][r] is None:
                continue  # skip if there are no non-isolated nodes
            for m in range(M):
                if m not in indices[d][r]:
                    continue  # skip if this factor is not in the non-isolated nodes
                idx = indices[d][r].index(m)
                label = labels[d][r][idx]
                if label not in clusters[d][r]:
                    clusters[d][r][label] = []
                clusters[d][r][label].append(m)
    return clusters


def node_clusters_from_mixing_matrix_rd(W):
    degree = W.sum(dim=1)
    node_shared = degree > 0
    clusters = []
    # this gives a cluster for each shared node
    for node_idx, shared in enumerate(node_shared):
        if shared:
            cluster = [node_idx]
            links = th.where(W[node_idx] > 0)[0]
            for link in links:
                if link != node_idx and link not in cluster:
                    cluster.append(link.item())
            clusters.append(cluster)
    # merge clusters that share links
    merged_clusters = []
    for cluster in clusters:
        merged = False
        for merged_cluster in merged_clusters:
            if any(node in merged_cluster for node in cluster):
                merged_cluster.extend(
                    node for node in cluster if node not in merged_cluster
                )
                merged = True
                break
        if not merged:
            merged_clusters.append(cluster)
    return merged_clusters


def get_node_clusters_from_mixing_matrices(
    matrices: Dict[Tuple[int, int], th.Tensor],
) -> Dict[int, Dict[int, Dict[int, List[int]]]]:
    """
    Get node clusters of shared factors from the mixing matrices.
    Args:
        matrices (Dict[Tuple[int, int], th.Tensor]): Dictionary mapping pairs of (rank,
        mode) to the corresponding mixing matrix.
    Returns:
        Dict[int, Dict[int, Dict[int, List[int]]]]: Dictionary mapping mode indices to cluster
        assignments. The structure is {mode: {rank: {cluster_label: [list of channels in the cluster]}}}}.
    """
    clusters = {}
    for (r, d), W in matrices.items():
        clusters[d] = clusters.get(d, {})
        clusters[d][r] = clusters[d].get(r, {})
        node_clusters = node_clusters_from_mixing_matrix_rd(W)
        for cluster_label, cluster in enumerate(node_clusters):
            clusters[d][r][cluster_label] = cluster
    return clusters


def get_channel_clusters_from_node_clusters(
    node_clusters: Dict[int, Dict[int, Dict[int, List[int]]]],
    mic_map: List[th.Tensor],
) -> Dict[int, Dict[int, Dict[int, List[int]]]]:
    """
    Get channel clusters of shared factors from the node clusters and mic map.
    Args:
        node_clusters (Dict[int, Dict[int, Dict[int, List[int]]]]): Dictionary mapping
        mode indices to cluster assignments for nodes. The structure is {mode: {rank:
        {cluster_label: [list of nodes in the cluster]}}}}.
        mic_map (List[th.Tensor]): List of tensors mapping node indices to channel
        indices.
    Returns:
        Dict[int, Dict[int, Dict[int, List[int]]]]: Dictionary mapping mode indices
        to cluster assignments for channels. The structure is {mode: {rank: {cluster_label: [list of channels in the cluster]}}}}.
    """
    channel_clusters = {}
    for d, ranks in node_clusters.items():
        channel_clusters[d] = {}
        for r, clusters in ranks.items():
            channel_clusters[d][r] = {}
            for cluster_label, nodes in clusters.items():
                channels = set()
                for node in nodes:
                    channels.update(mic_map[node].tolist())
                channel_clusters[d][r][cluster_label] = list(channels)
    return channel_clusters


def get_channel_clusters_from_mixing_matrices(
    matrices: Dict[Tuple[int, int], th.Tensor],
    mic_map: List[th.Tensor],
) -> Dict[int, Dict[int, Dict[int, List[int]]]]:
    """
    Get channel clusters of shared factors from the mixing matrices and mic map.
    Args:
        matrices (Dict[Tuple[int, int], th.Tensor]): Dictionary mapping pairs of (rank,
        mode) to the corresponding mixing matrix.
        mic_map (List[th.Tensor]): List of tensors mapping node indices to channel
        indices.
    Returns:
        Dict[int, Dict[int, Dict[int, List[int]]]]: Dictionary mapping mode indices
        to cluster assignments for channels. The structure is {mode: {rank: {cluster_label: [list of channels in the cluster]}}}}.
    """
    node_clusters = get_node_clusters_from_mixing_matrices(matrices)
    channel_clusters = get_channel_clusters_from_node_clusters(node_clusters, mic_map)
    return channel_clusters


def reorder_factors(
    cores: List[List[th.Tensor]],
    factors: List[List[List[th.Tensor]]],
    num_random_references: int = 0,  # if 0 → use medoid; if >0 → sample this many refs
) -> Tuple[List[List[th.Tensor]], List[List[List[th.Tensor]]]]:
    """
    Align the R block-terms across M channels by matching each channel's blocks
    to a chosen reference channel (either the medoid or a random pick among samples).
    Args:
        cores:    list of M lists of R core-tensors
        factors:  list of M lists of R lists of D factor-matrices
        num_random_references: if 0, choose medoid over all M; if >0, pick that many
            distinct random channels, find best among them.
    Returns:
        (new_cores, new_factors) permuted so that block r in every channel best
        matches block r of the chosen reference.
    """
    M = len(factors)
    R = len(factors[0])
    D = len(factors[0][0])

    def alignment_cost(p: int, q: int) -> float:
        C = np.zeros((R, R), dtype=float)
        for r0 in range(R):
            for r1 in range(R):
                tot = 0.0
                for d in range(D):
                    angles = compute_principal_angles(
                        factors[p][r0][d], factors[q][r1][d], 6
                    )
                    tot += compute_grassmann_distance(angles)
                C[r0, r1] = tot
        row, col = linear_sum_assignment(C)
        return C[row, col].sum()

    if num_random_references == 0:
        total_costs = np.zeros(M)
        for p in range(M):
            for q in range(M):
                if q == p:
                    continue
                total_costs[p] += alignment_cost(p, q)
        ref = int(np.argmin(total_costs))
    else:
        # sample some references plus ensure at least one true sample
        candidates = np.random.choice(
            list(range(M)), min(num_random_references, M), replace=False
        ).tolist()
        total_costs = {}
        for p in candidates:
            tot = 0.0
            for q in range(M):
                if q == p:
                    continue
                tot += alignment_cost(p, q)
            total_costs[p] = tot
        # pick best among sampled
        ref = min(total_costs, key=total_costs.get)
    print(
        f"Using channel {ref} as reference for alignment with cost {total_costs[ref]:.4f}."
    )

    return _reorder_factors(cores, factors, ref)


def _reorder_factors(
    cores: List[List[th.Tensor]],
    factors: List[List[List[th.Tensor]]],
    ref: int = 0,
) -> List[List[List[th.Tensor]]]:
    """
    Reorder the factors such that the ranks are aligned across different channels. This
    uses the Hungarian algorithm to find the best permutation of the ranks.
    NOTE: This uses scipy's linear_sum_assignment to find the optimal permutation of the
    ranks, therefore it will not run on the GPU and will not be part of the JIT
    Args:
        cores (List[List[th.Tensor]]): List (channels) of lists (ranks/blocks) of cores
        factors (List[List[List[th.Tensor]]]): List (channels) of lists (ranks/blocks) of
        lists (modes) factor matrices for each decomposition.
    Returns:
        Tuple[List[List[th.Tensor]], List[List[List[th.Tensor]]]]: reordered cores and factors.
    """
    M = len(factors)
    R = len(factors[0])
    D = len(factors[0][0])

    aligned_factors = [None] * M
    aligned_cores = [None] * M
    aligned_factors[ref] = factors[ref]
    aligned_cores[ref] = cores[ref]

    ref_factors = factors[ref]

    for m in range(M):
        if m == ref:
            continue
        C = th.zeros((R, R), dtype=th.float64)
        for r0 in range(R):
            for r1 in range(R):
                tot = 0.0
                for d in range(D):
                    angles = compute_principal_angles(
                        ref_factors[r0][d], factors[m][r1][d], 6
                    )
                    tot += compute_grassmann_distance(angles)
                C[r0, r1] = tot
        C_np = C.cpu().numpy()
        row, col = linear_sum_assignment(C_np)
        perm = np.empty(R, dtype=int)
        perm[row] = col

        cost_orig = np.trace(C_np)
        cost_aligned = C_np[np.arange(R), perm].sum()
        print(
            f"[channel {m}] align to {ref}: before={cost_orig:.4f}, after={cost_aligned:.4f}"
        )

        aligned_factors[m] = [factors[m][perm[r]] for r in range(R)]
        aligned_cores[m] = [cores[m][perm[r]] for r in range(R)]

    return aligned_cores, aligned_factors


@th.no_grad()
def chordal_cost_matrix(
    A_ref: list[th.Tensor],  # list over D: each (R, n_d, k_d)
    A_m: list[th.Tensor],  # list over D: each (R, n_d, k_d)
    assume_orthonormal: bool = True,
) -> th.Tensor:
    """
    Returns C: (R, R) with chordal^2 distances summed over modes.
    If columns are not orthonormal, we QR them first (batched).
    """
    D = len(A_ref)
    R = A_ref[0].shape[0]
    device, dtype = A_ref[0].device, A_ref[0].dtype

    C = th.zeros(R, R, device=device, dtype=dtype)

    for d in range(D):
        Qr = A_ref[d]  # (R, n_d, k_d)
        Qm = A_m[d]  # (R, n_d, k_d)

        if not assume_orthonormal:
            # batched thin-QR per rank; QR can be on GPU
            Qr, _ = th.linalg.qr(Qr, mode="reduced")  # (R,n_d,k_d)
            Qm, _ = th.linalg.qr(Qm, mode="reduced")

        X = th.einsum("rnk,snl->rskl", Qr, Qm)
        frob2 = (X * X).sum(dim=(-2, -1))  # (R, R)
        p = Qr.shape[-1]
        q = Qm.shape[-1]
        C += p + q - 2.0 * frob2

    return C


@th.no_grad()
def grassmann_cost_matrix(A_ref, A_m, assume_orthonormal=True) -> th.Tensor:
    D = len(A_ref)
    R = A_ref[0].shape[0]
    device = A_ref[0].device
    dtype = A_ref[0].dtype
    C = th.zeros(R, R, device=device, dtype=dtype)
    for d in range(D):
        Qr, Qm = A_ref[d], A_m[d]
        if not assume_orthonormal:
            Qr, _ = th.linalg.qr(Qr, mode="reduced")
            Qm, _ = th.linalg.qr(Qm, mode="reduced")
        X = th.einsum("rnk,snk->rskk", Qr, Qm)  # (R,R,k,k)
        k = X.shape[-1]
        # batched SVD over (R*R) blocks
        U, S, Vh = th.linalg.svd(X.reshape(-1, k, k), full_matrices=False)
        S = S.clamp_(0, 1)  # numerical safety
        theta = th.arccos(S)  # (R*R, k)
        C += (theta * theta).sum(dim=-1).view(R, R)  # geodesic^2
    return C


@th.no_grad()
def auction_min(
    cost: th.Tensor, eps: float = None, max_rounds: int = 10_000
) -> th.Tensor:
    """
    Solve min-cost assignment for a square cost matrix using the Auction algorithm.

    cost: (R, R) tensor (float32/64), CPU or CUDA.
    returns: perm (R,) where row i is assigned to column perm[i].
    """
    assert cost.ndim == 2 and cost.shape[0] == cost.shape[1]
    R = cost.shape[0]
    device = cost.device
    dtype = cost.dtype

    # transform to a max-reward problem: reward = -cost
    reward = -cost

    # prices for items (columns)
    p = th.zeros(R, device=device, dtype=dtype)

    # -1 means unassigned
    assign_row_to_col = th.full((R,), -1, device=device, dtype=th.long)
    assign_col_to_row = th.full((R,), -1, device=device, dtype=th.long)

    # epsilon-scaling: small positive value to ensure progress
    if eps is None:
        # heuristic: 1e-6 of mean absolute reward magnitude (with fallback)
        scale = reward.abs().mean()
        eps = (scale * 1e-6).clamp_min(th.finfo(dtype).eps)

    rounds = 0
    # list of currently unassigned rows
    unassigned = th.arange(R, device=device)

    while unassigned.numel() > 0 and rounds < max_rounds:
        rounds += 1
        i = unassigned  # (B,) rows to process this round

        # reduced reward: a_ij = r_ij - p_j
        a = reward[i][:, :] - p.unsqueeze(0)  # (B,R)

        # best and second-best columns for each row
        best_vals, best_cols = a.max(dim=1)  # (B,), (B,)
        a_scatter = a.scatter(1, best_cols.view(-1, 1), -th.inf)
        second_vals, _ = a_scatter.max(dim=1)  # (B,)

        # bid increments
        bids = best_vals - second_vals + eps  # (B,)

        # process each row's bid
        for bi, row in enumerate(i.tolist()):
            col = int(best_cols[bi].item())
            bid = bids[bi]
            # increase price for that column
            p[col] = p[col] + bid
            # evict previous owner if any
            prev = assign_col_to_row[col].item()
            assign_col_to_row[col] = row
            assign_row_to_col[row] = col
            if prev != -1:
                assign_row_to_col[prev] = -1  # becomes unassigned

        # update unassigned list
        unassigned = (assign_row_to_col == -1).nonzero(as_tuple=False).flatten()

    if unassigned.numel() > 0:
        # Fallback (shouldn’t happen for reasonable eps/max_rounds)
        # Greedy fill remaining rows
        for row in unassigned.tolist():
            j = th.argmin(cost[row]).item()
            prev = assign_col_to_row[j].item()
            if prev != -1:
                assign_row_to_col[prev] = -1
            assign_col_to_row[j] = row
            assign_row_to_col[row] = j

    return assign_row_to_col


@th.no_grad()
def reorder_blocks_batched(
    G: th.Tensor,  # (M, R, *k)
    A: list[th.Tensor],  # list[D], each (M, R, n_d, k_d)
    *,
    num_random_references: int = 0,  # 0: medoid over all M; >0: sample that many refs
    assume_orthonormal: bool = True,
    solver: str = "auction",  # "auction" or "greedy"
    verbose: bool = True,
):
    device = G.device
    M, R = G.shape[0], G.shape[1]
    D = len(A)

    def solve_perm(C: th.Tensor) -> th.Tensor:
        if solver == "auction":
            return auction_min(C)
        else:
            # greedy fallback: not optimal but OK if R small
            perm = th.full((R,), -1, dtype=th.long, device=C.device)
            used = th.zeros(R, dtype=th.bool, device=C.device)
            for r in range(R):
                j = th.argmin(C[r] + (used.float() * 1e9)).item()
                perm[r] = j
                used[j] = True
            return perm

    # --- choose reference channel ---
    def align_cost(p: int, q: int) -> float:
        A_p = [A[d][p] for d in range(D)]  # each (R, n_d, k_d)
        A_q = [A[d][q] for d in range(D)]
        C = chordal_cost_matrix(A_p, A_q, assume_orthonormal)
        perm = solve_perm(C)
        return float(C[th.arange(R, device=device), perm].sum().item())

    if num_random_references == 0:
        # medoid: channel minimizing total alignment cost to others
        tot = th.zeros(M, device=device, dtype=th.float64)
        for p in range(M):
            s = 0.0
            for q in range(M):
                if q == p:
                    continue
                s += align_cost(p, q)
            tot[p] = s
        ref = int(th.argmin(tot).item())
        if verbose:
            print(f"[reorder] Using medoid channel {ref} (total cost {tot[ref]:.4f})")
    else:
        # sample some refs, pick best among them
        cand = th.randperm(M, device=device)[: min(num_random_references, M)].tolist()
        best_ref, best_cost = cand[0], float("inf")
        for p in cand:
            s = 0.0
            for q in range(M):
                if q == p:
                    continue
                s += align_cost(p, q)
            if s < best_cost:
                best_cost, best_ref = s, p
        ref = int(best_ref)
        if verbose:
            print(f"[reorder] Using sampled ref {ref} (total cost {best_cost:.4f})")

    perms = th.empty(M, R, dtype=th.long, device=device)
    A_ref = [A[d][ref] for d in range(D)]
    for m in range(M):
        if m == ref:
            perms[m] = th.arange(R, device=device)
            continue
        C = chordal_cost_matrix(A_ref, [A[d][m] for d in range(D)], assume_orthonormal)
        perm = solve_perm(C)
        if verbose:
            cost_before = C.trace().item()
            cost_after = C[th.arange(R, device=device), perm].sum().item()
            print(
                f"[reorder] ch {m}→{ref}: before={cost_before:.4f}, after={cost_after:.4f}"
            )
        perms[m] = perm

    arangeM = th.arange(M, device=device)[:, None]  # (M,1)
    G_reord = G[arangeM, perms, ...]  # (M,R,*k)
    A_reord = [A[d][arangeM, perms, ...] for d in range(D)]  # list[D] with (M,R,n_d,k_d)

    return G_reord, A_reord, perms


def compute_prototype_bases(
    factors: List[List[List[th.Tensor]]],
    clusters: Dict[int, Dict[int, Dict[int, List[int]]]],
) -> List[th.Tensor]:
    """
    Compute the prototype bases for each cluster.
    Args:
        factors (List[List[List[th.Tensor]]]): List (channels) of lists (ranks/blocks) of
        lists (modes) factor matrices for each decomposition.
        clusters (Dict[int, Dict[int, List[Tuple[int, int]]]]): Clusters mapping mode indices
    Returns:
        List[th.Tensor]: List of prototype bases for each cluster.
    """
    prototype_bases = {}
    dims = {}
    for d in clusters:
        prototype_bases[d] = {}
        dims[d] = {}
        for r in clusters[d]:
            prototype_bases[d][r] = {}
            dims[d][r] = {}
            for label in clusters[d][r]:
                prototype_bases[d][r][label] = []
                dims[d][r][label] = []
                for m in clusters[d][r][label]:
                    factor = factors[m][r][d]
                    prototype_bases[d][r][label].append(factor @ factor.T)
                    dims[d][r][label].append(factor.shape[1])
    # Average the prototype bases for each cluster
    for d in prototype_bases:
        for r in prototype_bases[d]:
            for label in prototype_bases[d][r]:
                dim = min(dims[d][r][label])
                P_c = th.mean(th.stack(prototype_bases[d][r][label]), dim=0)
                U, _, _ = th.linalg.svd(P_c)
                prototype_bases[d][r][label] = U[:, :dim]
    # replace the factors with the prototype bases for the corresponding clusters
    for d in clusters:
        for r in clusters[d]:
            for label in clusters[d][r]:
                for m in clusters[d][r][label]:
                    factors[m][r][d] = prototype_bases[d][r][label]
    return prototype_bases, factors


def principal_angles(A: th.Tensor, B: th.Tensor, eps: float = 1e-12) -> th.Tensor:
    """
    Compute the principal angles between the column spaces of A and B using Pyth.

    Args:
        A (th.Tensor): Tensor of shape (n, r1), columns span subspace A.
        B (th.Tensor): Tensor of shape (n, r2), columns span subspace B.
        eps (float): Small regularization constant to clamp singular values.

    Returns:
        th.Tensor: 1D tensor of length min(r1, r2) containing principal angles in radians,
        sorted in ascending order.
    """
    # Orthonormalize columns of A and B via reduced QR
    # Q_A: (n, r1), Q_B: (n, r2)
    Q_A, _ = th.linalg.qr(A)
    Q_B, _ = th.linalg.qr(B)

    # Compute the matrix of cosines between the bases
    M = Q_A.T @ Q_B  # shape (r1, r2)

    # Compute singular values of M
    # U: (r1, r1), S: (min(r1,r2),), Vh: (r2, r2)
    _, S, _ = th.linalg.svd(M, full_matrices=False)

    # Clamp singular values to [0, 1] for numeric stability
    S_clamped = S.clamp(min=-1.0, max=1.0)

    # Principal angles: arccos of singular values
    angles = th.acos(S_clamped)

    return angles


def grassman_geodesic(
    A: th.Tensor, B: th.Tensor, weighted: bool = False, N: int = None
) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    Q_A, L_A, _ = th.linalg.svd(A, full_matrices=False)
    Q_B, L_B, _ = th.linalg.svd(B, full_matrices=False)

    # Select the first N singular vectors
    if N is not None:
        Q_A = Q_A[:, :N]
        Q_B = Q_B[:, :N]
        L_A = L_A[:N]
        L_B = L_B[:N]

    # Compute the matrix of cosines between the bases
    M = Q_A.T @ Q_B  # shape (r1, r2)

    # Compute singular values of M
    # U: (r1, r1), S: (min(r1,r2),), Vh: (r2, r2)
    _, S, _ = th.linalg.svd(M, full_matrices=False)

    # Clamp singular values to [0, 1] for numeric stability
    S_clamped = S.clamp(min=-1.0, max=1.0)

    # Principal angles: arccos of singular values
    angles = th.acos(S_clamped)

    # Compute the geodesic distance
    if weighted:
        # Compute the weights based on the singular values of the initial decompositions
        weights = th.sqrt(L_A) * th.sqrt(L_B)
        weights = weights / th.sum(weights)
        # Compute the weighted geodesic distance
        geodesic_distance = th.sqrt(th.sum(weights * angles**2))
    else:
        geodesic_distance = th.sqrt(th.sum(angles**2))
    return geodesic_distance, Q_A, Q_B


def compute_subspace_distance(
    As: List[List[th.Tensor]],
    ref_mic: int,
    weighted: bool = False,
    N: int = None,
) -> Tuple[List[List[th.Tensor]], List[th.Tensor]]:
    D = len(As[0])
    nr_mics = len(As)
    subspace_distance = []
    bases = []
    for d in range(D):
        bases.append([])
        subspace_distance_d = []
        A_ref = As[ref_mic][d]
        for i in range(nr_mics):
            A_others = As[i][d]
            # Compute the principal subspace_distance between A_ref and A_others
            subspace_distance_i, basis_ref, basis_other = grassman_geodesic(
                A_ref, A_others, weighted, N  # n_s[d] // 2
            )
            bases[-1].append(basis_other)
            subspace_distance_d.append(subspace_distance_i)
        subspace_distance_d = np.array(subspace_distance_d)
        subspace_distance.append(subspace_distance_d)
    return subspace_distance, bases


def chordal_distance(A: th.Tensor, B: th.Tensor, weighted: bool = False) -> th.Tensor:
    Q_A, L_A, P_A = th.linalg.svd(A, full_matrices=False)
    Q_B, L_B, P_B = th.linalg.svd(B, full_matrices=False)

    # Compute the matrix of cosines between the bases
    M = Q_A.T @ Q_B  # shape (r1, r2)

    # Compute singular values of M
    # U: (r1, r1), S: (min(r1,r2),), Vh: (r2, r2)
    _, S, _ = th.linalg.svd(M, full_matrices=False)

    # Clamp singular values to [0, 1] for numeric stability
    S_clamped = S.clamp(min=-1.0, max=1.0)

    # Principal angles: arccos of singular values
    angles = th.acos(S_clamped)

    # Compute the chordal distance
    if weighted:
        # Compute the weights based on the singular values of the initial decompositions
        weights = th.sqrt(L_A) * th.sqrt(L_B)
        weights = weights / th.sum(weights)
        # Compute the weighted chordal distance
        geodesic_distance = th.sqrt(th.sum(weights * th.sin(angles) ** 2))
    else:
        geodesic_distance = th.sqrt(th.sum(th.sin(angles) ** 2))
    return geodesic_distance


# ########################################################################################
# ########################################################################################
# GENERAL TENSOR UTILITY FUNCTIONS
# ########################################################################################


def get_smallest_squarest(n: int, num_modes: int) -> List[int]:
    """
    Get the smallest squarest shape for a tensor with n elements and num_modes modes.
    Args:
        n (int): Number of elements in the tensor.
        num_modes (int): Number of modes in the tensor.
    Returns:
        List[int]: Shape of the tensor.
    """
    n_s = [1 for _ in range(num_modes)]
    while True:
        for mode in reversed(range(num_modes)):  # increment last mode first
            n_s[mode] += 1
            curr_h = np.prod(n_s)
            if curr_h >= n:
                break
        if curr_h >= n:
            break
    return n_s


def tensor_identity_2(
    shape: List[int],
    scale: float = 1.0,
    device: th.device = DEVICE,
    dtype: th.dtype = DTYPE,
) -> th.Tensor:
    """
    Create a tensor that corresponds to the identity initialization of a matrix.
    Note that is is specifically for matrices where we want a "squared" tensor.
    Args:
        shape (List[int]): Shape of the tensor being squared.
    Returns:
        th.Tensor: Tensor of shape (shape[0], shape[1], ..., shape[0], shape[1], ...)
        that corresponds to the identity matrix.
    """
    M = int(th.prod(th.tensor(shape)))
    matrix = th.eye(M, dtype=dtype, device=device) * scale
    return matrix.view(*shape, *shape)


ti2 = functools.wraps(tensor_identity_2)(tensor_identity_2)


def khatri_rao(matrices: List[th.Tensor]) -> th.Tensor:
    """
    Compute the Khatri-Rao product of a list of matrices. It is the column-wise Kronecker
    product of the input matrices.
    Args:
        matrices (List[th.Tensor]): List of matrices to compute the Khatri-Rao product.
    Returns:
        th.Tensor: The Khatri-Rao product of the input matrices.
    """
    result = matrices[0]
    for matrix in matrices[1:]:
        result = th.einsum("ik,jk->ijk", result, matrix).reshape(-1, matrix.shape[1])
    return result


khatri_rao_compiled = th.compile(khatri_rao, fullgraph=True)


def unfold_tensor(tensor: th.Tensor, mode: int, batch_dims: int = 0) -> th.Tensor:
    """
    Unfold a tensor along a specified mode.
    Args:
        tensor (th.Tensor): Input tensor to unfold.
        mode (int): The mode along which to unfold the tensor.
        batch_dims (int): Number of leading batch dimensions to keep fixed.
    Returns:
        th.Tensor: The unfolded tensor, where the specified mode is moved to the first
        dimension and the other dimensions are flattened.
    """
    return th.moveaxis(tensor, batch_dims + mode, batch_dims).reshape(
        *tensor.shape[:batch_dims], tensor.shape[batch_dims + mode], -1
    )


unfold_tensor_compiled = th.compile(unfold_tensor, fullgraph=True)


def fold_tensor(matrix: th.Tensor, mode: int, shape: List[int]) -> th.Tensor:
    """
    Fold a matrix back into a tensor along a specified mode.
    Args:
        matrix (th.Tensor): Input matrix to fold.
        mode (int): The mode along which to fold the matrix.
        shape (tuple): The original shape of the tensor before unfolding.
    Returns:
        th.Tensor: The folded tensor, where the specified mode is moved back to its
        original position and the other dimensions are reshaped accordingly.
    """
    new_shape = [shape[mode]]
    for i in range(len(shape)):
        if i != mode:
            new_shape += [shape[i]]
    tensor = matrix.reshape(new_shape)
    return th.moveaxis(tensor, 0, mode)


@th.no_grad()
def build_fold_tensor_kernel(
    shape: List[int],  # original non-batch shape, e.g. (I1, I2, ..., ID)
    mode: int,  # which mode was moved to the front during unfold
    batch_dims: int = 0,  # number of leading batch dims preserved during unfold
    compiled: bool = True,
):
    """
    Returns a kernel folding a matrix back into the original tensor shape along `mode`,
    with `batch_dims` leading dimensions kept as batch dims.

    Assumes the input `matrix` had been created by something like:
        unfolded = moveaxis(tensor, batch_dims + mode, batch_dims)  # put mode first
        unfolded = unfolded.reshape(*tensor.shape[:batch_dims], shape[mode], -1)

    So here we invert that: reshape to (*batch, shape[mode], *other_modes) and move
    axis at `batch_dims` back to `batch_dims + mode`.
    """
    shape = tuple(int(s) for s in shape)
    D = len(shape)
    assert 0 <= mode < D, "mode must be a valid mode index"
    assert batch_dims >= 0, "batch_dims must be >= 0"

    # Prebuild the non-batch target shape tuple parts (no loops in the kernel)
    # target = (*batch, shape[mode], *shape[:mode], *shape[mode+1:])
    head = shape[:mode]
    tail = shape[mode + 1 :]
    mode_size = shape[mode]

    def _kernel(matrix: th.Tensor) -> th.Tensor:
        # matrix shape is expected: (*batch, shape[mode], -1)
        batch_shape = matrix.shape[:batch_dims]  # works with dynamic batch sizes
        # Construct final reshape target (tuple concatenation only)
        target_shape = (*batch_shape, mode_size, *head, *tail)
        tensor = matrix.reshape(target_shape)
        # Move the axis back from position `batch_dims` to `batch_dims + mode`
        return th.movedim(tensor, batch_dims, batch_dims + mode)

    return th.compile(_kernel, fullgraph=True) if compiled else _kernel


def mode_product(tensor: th.Tensor, matrix: th.Tensor, mode: int) -> th.Tensor:
    """
    Perform mode product of a tensor with a matrix along a specified mode.

    Args:
        tensor (th.Tensor): Input tensor of shape (..., n, ...).
        matrix (th.Tensor): Matrix of shape (n, m).
        mode (int): The mode along which to perform the product.

    Returns:
        th.Tensor: Resulting tensor after mode product.
    """
    assert 0 <= mode < tensor.ndim, "Mode index out of range"
    assert (
        tensor.shape[mode] == matrix.shape[0]
    ), "Matrix size does not match tensor mode size"
    tensor = th.moveaxis(tensor, mode, -1)
    result = th.matmul(tensor, matrix)
    return th.moveaxis(result, -1, mode)


mode_product_compiled = th.compile(mode_product, fullgraph=True)


def mode_product_batch(
    tensor: th.Tensor, matrices: List[th.Tensor], modes: List[int]
) -> th.Tensor:
    """
    Perform mode products of a tensor with multiple matrices along specified modes.

    Args:
        tensor (th.Tensor): Input tensor of shape (..., n, ...).
        matrices (List[th.Tensor]): List of matrices to multiply with the tensor.
        modes (List[int]): List of modes corresponding to each matrix.

    Returns:
        th.Tensor: Resulting tensor after mode products.
    """
    assert len(matrices) == len(modes), "Number of matrices must match number of modes"
    for i, matrix in zip(modes, matrices):
        tensor = mode_product(tensor, matrix, i)
    return tensor


mode_product_batch_compiled = th.compile(mode_product_batch, fullgraph=True)


def residual_mode_product(
    tensor: th.Tensor, matrices: List[th.Tensor], mode: int
) -> th.Tensor:
    """
    Perform mode products along all modes except the specified mode."""
    assert mode < len(matrices), "Mode index out of range"
    assert len(matrices) == tensor.ndim, "Number of matrices must match tensor modes"
    for i, matrix in enumerate(matrices):
        if i != mode:
            tensor = mode_product(tensor, matrix, i)
    return tensor


residual_mode_product_compiled = th.compile(residual_mode_product, fullgraph=True)


def contracted_product(
    tensor_a: th.Tensor, tensor_b: th.Tensor, modes_a: List[int], modes_b: List[int]
) -> th.Tensor:
    """
    Perform a contracted tensor product between two tensors.
    The dimensions modes_a and modes_b specify the modes to contract over, where they
    must match in size, i.e. tensor_a.shape[modes_a[i]] == tensor_b.shape[modes_b[i]] for
    all i in len(modes_a) = len(modes_b).
    Args:
        tensor_a (th.Tensor): First tensor of shape (..., n_a, ...).
        tensor_b (th.Tensor): Second tensor of shape (..., n_b, ...).
        modes_a (List[int]): List of modes in tensor_a to contract over.
        modes_b (List[int]): List of modes in tensor_b to contract over.
    Returns:
        th.Tensor: Resulting tensor after contraction.
    """
    assert len(modes_a) == len(modes_b), "Number of modes to contract must match"
    assert all(
        tensor_a.shape[modes_a[i]] == tensor_b.shape[modes_b[i]]
        for i in range(len(modes_a))
    ), "Tensor dimensions do not match for contraction"
    return th.tensordot(tensor_a, tensor_b, dims=(modes_a, modes_b))


contracted_product_compiled = th.compile(contracted_product, fullgraph=True)


def inner_product(tensor_a: th.Tensor, tensor_b: th.Tensor) -> th.Tensor:
    """
    Compute the inner product of two tensors.
    Args:
        tensor_a (th.Tensor): First tensor.
        tensor_b (th.Tensor): Second tensor.
    Returns:
        th.Tensor: Inner product of the two tensors (scalar).
    """
    assert (
        tensor_a.shape == tensor_b.shape
    ), "Tensors must have the same shape for inner product"
    return th.sum(tensor_a * tensor_b)


inner_product_compiled = th.compile(inner_product, fullgraph=True)


def outer_product(tensor_a: th.Tensor, tensor_b: th.Tensor) -> th.Tensor:
    """
    Compute the outer product of two tensors.
    Args:
        tensor_a (th.Tensor): First tensor of shape (n_a, ...).
        tensor_b (th.Tensor): Second tensor of shape (n_b, ...).
    Returns:
        th.Tensor: Outer product of the two tensors of shape (n_a, ..., n_b, ...).
    """
    a_size = list(tensor_a.size())
    b_size = list(tensor_b.size())
    a_view = a_size + [1] * tensor_b.dim()
    b_view = [1] * tensor_a.dim() + b_size

    tensor_a_exp = tensor_a.view(a_view)
    tensor_b_exp = tensor_b.view(b_view)
    outer_product = tensor_a_exp * tensor_b_exp
    return outer_product


outer_product_compiled = th.compile(outer_product, fullgraph=True)


def unfolded_svd(tensor: th.Tensor, mode: int) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """Perform SVD on the unfolded tensor along a specified mode.
    Args:
        tensor (th.Tensor): Input tensor of shape (n_1, n_2, ..., n_D).
        mode (int): The mode along which to perform the unfolding.
    Returns:
        Tuple[th.Tensor, th.Tensor, th.Tensor]: U, S, Vh matrices
        where U is the left singular vectors, S is the singular values,
        and Vh is the right singular vectors.
    """
    assert 0 <= mode < tensor.ndim, "Mode index out of range"
    # Unfold the tensor along the specified mode
    unfolded_tensor = unfold_tensor(tensor, mode)
    # Perform SVD on the unfolded tensor
    U, S, Vh = th.linalg.svd(unfolded_tensor, full_matrices=False)
    return U, S, Vh


# ########################################################################################
# ########################################################################################
# PLOTTING FUNCTIONS
# ########################################################################################


def plot_details(
    true_rir,
    reconstructed_rir,
    windows=[
        (0.1, 0.2, -0.5, 0.5, "Early Reflections"),
        (0.5, 0.6, -0.1, 0.1, "Late Reverberation"),
    ],
) -> plt.Figure:
    """
    Plot the details of the true and reconstructed RIRs.
    Args:
        true_rirs (List[th.Tensor]): List of true RIRs.
        reconstructed_rirs (List[th.Tensor]): List of reconstructed RIRs.
        index (int): Index of the RIR to plot.
        windows (List[Tuple[float, float, float, float, str]]): List of tuples defining the windows to plot.
            Each tuple contains (start, end, ymin, ymax, label).
    Returns:
        plt.Figure: The figure containing the plots.
    """
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    from matplotlib.patches import ConnectionPatch
    from matplotlib.patheffects import withStroke

    n_h = true_rir.shape[0]
    n_h_recon = reconstructed_rir.shape[0]
    fig = plt.figure(figsize=(6, 5))

    gs = GridSpec(2, 2)
    linewidth = 1.0

    ax = plt.subplot(
        gs[0, :],
        xlim=[0, n_h_recon],
        xticks=[],
        ylim=[-1.0, +1.0],
        yticks=[],
    )
    ax.spines["bottom"].set_position("zero")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # scale both RIRs by the max value of the true RIR
    scale = true_rir.abs().max()
    true_rir = true_rir / scale
    reconstructed_rir = reconstructed_rir / scale

    ax.plot(true_rir, label="Original RIR", linewidth=linewidth)
    ax.plot(reconstructed_rir, label="Reconstructed RIR", linewidth=linewidth)
    ax.set_xlim([0, n_h_recon])
    npm_value = NPM(true_rir[:n_h_recon], reconstructed_rir)
    npm_value = 20 * np.log10(npm_value)
    ax.text(
        0.95,
        0.5,
        f"NPM: {npm_value:.2f}dB",
        transform=ax.transAxes,
        fontsize=7,
        ha="right",
        va="top",
        bbox=dict(facecolor="white", alpha=0.5),
    )

    for i, (start, end, ymin, ymax, label) in enumerate(windows):
        sax = plt.subplot(
            gs[1, i],
            xlim=[start * n_h_recon, end * n_h_recon],
            xticks=[],
            ylim=[ymin, ymax],
            yticks=[],
        )
        sax.set_facecolor("lightgray")
        for spine in sax.spines.values():
            spine.set_linestyle("--")
        sax.plot(true_rir, label=label, linewidth=linewidth)
        sax.plot(reconstructed_rir, linewidth=linewidth)
        sax.axhline(
            0, color="black", linewidth=ax.spines["bottom"].get_linewidth(), linestyle="-"
        )

        sax.text(
            0.5,
            0.05,
            label,
            size=8,
            ha="center",
            va="center",
            transform=sax.transAxes,
            # family="serif"
        )
        rect = Rectangle(
            (start * n_h_recon, ymin),
            end * n_h_recon - start * n_h_recon,
            ymax - ymin,
            edgecolor="black",
            facecolor="lightgray",
            linestyle="--",
            linewidth=0.75,
            zorder=0,
        )
        ax.add_patch(rect)

        con = ConnectionPatch(
            xyA=(start * n_h_recon, ymin),
            coordsA=ax.transData,
            xyB=(0, 1.0),
            coordsB=sax.transAxes,
            linestyle="--",
            linewidth=0.75,
            patchA=rect,
            arrowstyle="-",
        )
        fig.add_artist(con)
        con = ConnectionPatch(
            xyA=(end * n_h_recon, ymin),
            coordsA=ax.transData,
            xyB=(1.0, 1.0),
            coordsB=sax.transAxes,
            linestyle="--",
            linewidth=0.75,
            patchA=rect,
            arrowstyle="-",
        )
        fig.add_artist(con)

    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        bbox_transform=ax.transAxes,
        frameon=False,
        # prop={'family': 'serif', 'size': 8}
        prop={"size": 8},
    )
    plt.tight_layout()
    # plt.show()
    return fig


def plot_reconstruction_error(
    reconstruction_error, mic_positions, room_dim, source_position, nx, ny
) -> plt.Figure:
    """
    Plot the reconstruction error of a room (top view).
    Args:
        reconstruction_error (List[float]): List of reconstruction errors.
        mic_positions (np.ndarray): Array of microphone positions of shape (nr_mics, 2).
        room_dim (tuple): Dimensions of the room (width, height).
        source_position (tuple): Position of the sound source (x, y).
        nx (int): Number of points in the x-direction.
        ny (int): Number of points in the y-direction.
    Returns:
        plt.Figure: The figure containing the plot.
    """
    scale = 0.7
    fig = plt.figure(figsize=(scale * (room_dim[0] + 0.5), scale * room_dim[1]))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 0.05], wspace=0)
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, -1])
    ax.tricontourf(
        mic_positions[:, 0],
        mic_positions[:, 1],
        20 * np.log10(np.asarray(reconstruction_error)),
        levels=10,
        origin="lower",
        # extent=[
        #     mic_positions[:, 0].min(),
        #     mic_positions[:, 0].max(),
        #     mic_positions[:, 1].min(),
        #     mic_positions[:, 1].max(),
        # ],
        cmap="viridis",
    )
    cbar = plt.colorbar(
        ax.collections[0],
        cax=cax,
    )
    cbar.set_label("Reconstruction Error [dB]")
    ax.scatter(
        mic_positions[:, 0],
        mic_positions[:, 1],
        marker=".",
        color="k",
        s=1,
        label="Microphone",
    )
    ax.scatter(
        source_position[0],
        source_position[1],
        marker="+",
        color="red",
        s=100,
        label="Source",
    )
    # Draw the room outline
    room_outline = np.array(
        [
            [0, 0],
            [room_dim[0], 0],
            [room_dim[0], room_dim[1]],
            [0, room_dim[1]],
            [0, 0],
        ]
    )
    ax.plot(room_outline[:, 0], room_outline[:, 1], "k-", linewidth=1.5)
    ax.axis("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    return fig


def plot_bases_hist(bases, n_s, ref_mic, nr_mics, room_dim) -> plt.Figure:
    """
    Plot the bases of the subspaces as a histogram.
    Args:
        bases (List[List[th.Tensor]]): List of bases for each subspace, where
            each subspace is a list of tensors for each microphone.
        n_s (List[int]): List of dimensions for each subspace.
        ref_mic (int): Index of the reference microphone.
        nr_mics (int): Number of microphones.
        room_dim (tuple): Dimensions of the room (width, height).
    Returns:
        plt.Figure: The figure containing the histogram plot.
    """
    D = len(n_s)
    scale = 0.7
    fig = plt.figure(figsize=((scale * room_dim[0] + 0.2) * D, scale * room_dim[1]))
    gs = gridspec.GridSpec(1, D, width_ratios=[1] * D, wspace=0.2)
    axs = [fig.add_subplot(gs[0, i]) for i in range(D)]
    for d in range(D):
        N = bases[d][0].shape[1]
        bases_data = np.concatenate(bases[d], axis=1)
        index_data = np.tile(np.arange(n_s[d]), nr_mics * N)
        # Create a 2D histogram
        Hist, xe, ye = np.histogram2d(
            index_data,
            bases_data.flatten(),
            bins=(n_s[d], 100),
        )
        axs[d].pcolormesh(
            xe,
            ye,
            Hist.T,
            cmap="Greys_r",
            shading="auto",
        )
        axs[d].plot(bases[d][ref_mic])
    return fig


def plot_bases_nearest(bases, n_s, ref_mic, mic_indices, ds=None) -> plt.Figure:
    """
    Plot the nearest bases for each subspace.
    Args:
        bases (List[List[th.Tensor]]): List of bases for each subspace, where
            each subspace is a list of tensors for each microphone.
        n_s (List[int]): List of dimensions for each subspace.
        ref_mic (int): Index of the reference microphone.
        mic_indices (List[int]): List of indices of microphones to plot.
        ds (List[int], optional): List of subspace indices to plot. If None,
            all subspaces will be plotted.
    Returns:
        plt.Figure: The figure containing the nearest bases plot.
    """
    D = len(n_s)
    if ds is None:
        ds = list(range(D))
    scale = 2.5
    R = bases[0][0].shape[1]
    fig = plt.figure(figsize=(scale * len(ds), scale * 0.6 * R))
    gs = gridspec.GridSpec(R, len(ds), width_ratios=[1] * len(ds), wspace=0.1, hspace=0.1)
    axs = [[fig.add_subplot(gs[r, i]) for i in range(len(ds))] for r in range(R)]
    for j, d in enumerate(ds):
        ref_basis = bases[d][ref_mic]  # shape (n_s[d], R)
        for i in mic_indices:
            basis_i = bases[d][i].clone()  # shape (n_s[d], R)
            for k in range(R):
                ref_vec = ref_basis[:, k]
                if i == ref_mic:
                    continue
                # ref_norm = np.linalg.norm(ref_vec)
                # basis_norms = np.linalg.norm(basis_i, axis=0)
                cosines = np.abs(ref_vec @ basis_i)  # / (ref_norm * basis_norms)
                j_best = int(np.argmax(cosines))
                axs[k][j].plot(
                    basis_i[:, j_best], color="tab:blue", alpha=0.02, linewidth=0.4
                )
                np.delete(basis_i, j_best, axis=1)
        for k in range(R):
            ref_vec = ref_basis[:, k]
            # overlay the reference vector
            axs[k][j].plot(ref_vec, color="k", linewidth=1.0, label=f"Comp {k+1}")
            if k == 0:
                axs[k][j].set_title(f"Mode {d+1}", fontsize=9)
            axs[k][j].set_xlim(0, ref_basis.shape[0] - 1)
            axs[k][j].set_xticks([])
            axs[k][j].set_yticks([])
            axs[k][j].spines["bottom"].set_position(("data", 0))
            axs[k][j].spines["left"].set_visible(False)
            axs[k][j].spines["top"].set_visible(False)
            axs[k][j].spines["right"].set_visible(False)
            if d == 0:
                axs[k][j].text(
                    -0.09,
                    0.5,
                    f"Basis vector {k+1}",
                    transform=axs[k][0].transAxes,
                    fontsize=9,
                    rotation=90,
                    ha="center",
                    va="center",
                )
    return fig


def plot_distance(
    subspace_distance,
    n_s,
    ref_mic,
    mic_positions,
    source_position,
    mic_indices,
    room_dim,
    nx,
    ny,
    fs,
    c=343,
) -> plt.Figure:
    """
    Plot the distance of the subspaces from the reference microphone.
    Args:
        subspace_distance (List[np.ndarray]): List of distance matrices for each subspace.
        n_s (List[int]): List of dimensions for each subspace.
        ref_mic (int): Index of the reference microphone.
        mic_positions (np.ndarray): Array of microphone positions of shape (nr_mics, 2).
        source_position (tuple): Position of the sound source (x, y).
        mic_indices (List[int]): List of indices of microphones to plot.
        room_dim (tuple): Dimensions of the room (width, height).
        nx (int): Number of points in the x-direction.
        ny (int): Number of points in the y-direction.
        fs (float): Sampling frequency.
        c (float): Speed of sound (default is 343 m/s).
    Returns:
        plt.Figure: The figure containing the distance plot.
    """
    D = len(n_s)
    vmin = min(np.min(a) for a in subspace_distance)
    vmax = max(np.max(a) for a in subspace_distance)
    scale = 0.7
    fig = plt.figure(
        figsize=((scale * room_dim[0] + 0.1) * (D + 0.05), scale * room_dim[1])
    )
    gs = gridspec.GridSpec(1, D + 1, width_ratios=[1] * D + [0.05], wspace=0.1)
    axs = [fig.add_subplot(gs[0, i]) for i in range(D)]
    cax = plt.subplot(gs[0, -1])
    room_means = []
    for d, subspace_distance_d in enumerate(subspace_distance):
        plot_data = subspace_distance_d.reshape((nx, ny))
        room_mean = np.mean(plot_data)
        room_means.append(room_mean)
        # Use the common scale defined by vmin and vmax.
        axs[d].contourf(
            plot_data.T,
            levels=20,
            origin="lower",
            extent=[0, room_dim[0], 0, room_dim[1]],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        axs[d].scatter(
            mic_positions[mic_indices, 0],
            mic_positions[mic_indices, 1],
            marker=".",
            color="grey",
            s=1,
            label="Microphone",
        )
        axs[d].scatter(
            mic_positions[ref_mic, 0],
            mic_positions[ref_mic, 1],
            marker="o",
            # color="blue",
            edgecolors="red",
            facecolor="none",
            s=20,
            label="Reference microphone",
        )
        axs[d].scatter(
            source_position[0],
            source_position[1],
            marker="+",
            color="red",
            s=100,
            label="Source",
        )
        if d == 0:
            # rad = (
            #     c * (n_s[2] - 1) * (n_s[1] - 1) / fs
            # )  # [m] distance covered by one slice of the tensor mode
            rad = c * np.prod(np.subtract(n_s[1:], 1)) / fs
            for iii in range(1, 3):
                circle = plt.Circle(
                    (source_position[0], source_position[1]),
                    rad * iii,
                    color="white",
                    fill=False,
                    linestyle="--",
                    linewidth=1,
                )
                axs[d].add_patch(circle)
        room_outline = np.array(
            [
                [0, 0],
                [room_dim[0], 0],
                [room_dim[0], room_dim[1]],
                [0, room_dim[1]],
                [0, 0],
            ]
        )
        axs[d].plot(room_outline[:, 0], room_outline[:, 1], "k-", linewidth=1.5)
        axs[d].set_xlabel("x [m]")
        if d == 0:
            axs[d].set_ylabel("y [m]")
        axs[d].axis("equal")
        for spine in axs[d].spines.values():
            spine.set_visible(False)
        axs[d].set_xlim(0, room_dim[0])
        axs[d].set_ylim(0, room_dim[1])
        axs[d].set_title(f"d = {d + 1}, l_d = {n_s[d]}")
    cbar = fig.colorbar(
        axs[-1].collections[0],
        cax=cax,
    )
    # cbar.ax.set_aspect(15)
    for d in range(D):
        cbar.ax.axhline(
            room_means[d],
            color="white",
            linewidth=3,
        )
        cbar.ax.text(
            -0.25,
            room_means[d],
            f"{d+1}",
            va="center",
            ha="right",
            transform=cbar.ax.get_yaxis_transform(),
        )
    cbar.ax.axhline(
        np.mean(room_means),
        color="red",
        linewidth=3,
    )
    return fig


def plot_clusters_topdown_affinity(
    mic_positions,
    source_position,
    clusters,
    k_to_plot,
    room_dim,
    background_color="white",
):
    D = len(clusters)
    scale = 0.7
    fig = plt.figure(
        figsize=((scale * room_dim[0] + 0.1) * (D + 0.05), scale * room_dim[1])
    )
    gs = gridspec.GridSpec(1, D, width_ratios=[1] * D, wspace=0.1)
    axs = [fig.add_subplot(gs[0, i]) for i in range(D)]
    for d in range(D):
        axs[d].set_facecolor(background_color)
        axs[d].scatter(
            mic_positions[:, 0],
            mic_positions[:, 1],
            marker=".",
            color="grey",
            s=1,
            label="Microphone",
        )
        axs[d].scatter(
            source_position[0],
            source_position[1],
            marker="+",
            color="red",
            s=100,
            label="Source",
        )
        room_outline = np.array(
            [
                [0, 0],
                [room_dim[0], 0],
                [room_dim[0], room_dim[1]],
                [0, room_dim[1]],
                [0, 0],
            ]
        )
        axs[d].plot(room_outline[:, 0], room_outline[:, 1], "k-", linewidth=1.5)
        axs[d].set_xlabel("x [m]")
        if d == 0:
            axs[d].set_ylabel("y [m]")
        axs[d].set_aspect("equal", adjustable="box")
        for spine in axs[d].spines.values():
            spine.set_visible(False)
        axs[d].set_xlim(0, room_dim[0])
        axs[d].set_ylim(0, room_dim[1])
        axs[d].set_title(f"d = {d}")

        # A = affinity[d][k_to_plot]

        clusters_dk = clusters[d][k_to_plot]
        cids = sorted(list(clusters_dk.keys()))
        cmap = plt.get_cmap("tab20", 20)
        colors = [cmap(i) for i in range(len(cids))]
        random.shuffle(colors)
        cid_to_color = {cid: colors[i] for i, cid in enumerate(cids)}

        in_any_cluster = set()

        # Draw edges first (so nodes are on top)
        for cid in cids:
            col = cid_to_color[cid]
            mics = clusters_dk[cid]
            in_any_cluster.update(mics)
            # draw edges where affinity >= edge_threshold
            # for ii in range(len(mics)):
            #     for jj in range(ii + 1, len(mics)):
            #         i_idx, j_idx = mics[ii], mics[jj]
            #         if i_idx < A_np.shape[0] and j_idx < A_np.shape[1]:
            #             if A_np[i_idx, j_idx] >= edge_threshold:
            #                 p1 = mic_positions[i_idx, :2]
            #                 p2 = mic_positions[j_idx, :2]
            #                 plt.plot(
            #                     [p1[0], p2[0]],
            #                     [p1[1], p2[1]],
            #                     "-",
            #                     linewidth=0.9,
            #                     color=col,
            #                     alpha=0.9,
            #                 )

        # Draw nodes per cluster
        for cid in cids:
            mics = clusters_dk[cid]
            if len(mics) > 0:
                pts = mic_positions[mics, :2]
                axs[d].scatter(
                    pts[:, 0],
                    pts[:, 1],
                    s=14,
                    color=cid_to_color[cid],
                    label=f"Cluster {cid}",
                )

    return fig


def figureSizeFromPt(width_pt, fraction=1, subplots=(1, 1), ratio=(5**0.5 - 1) / 2):
    """Set figure dimensions to sit nicely in our document.

    Parameters
    ----------
    width_pt: float
            Document width in points
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy
    subplots: array-like, optional
            The number of rows and columns of subplots.
    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    # Width of figure (in pts)
    fig_width_pt = width_pt * fraction
    # Convert from pt to inches (this is not DPI!!)
    latex_inches_per_pt = 1 / 72.27

    # # Golden ratio to set aesthetic figure height
    # golden_ratio =

    # Figure width in inches
    fig_width_in = fig_width_pt * latex_inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * ratio * (subplots[0] / subplots[1])

    return (fig_width_in, fig_height_in)


def get_linear_array(center, d, nr_mics, rotation=None):
    """Generate a linear microphone array centered at 'center' with 'nr_mics' microphones
    spaced by 'd' meters. Optionally rotate the array by 'rotation' radians around the z-axis.
    """
    array_len = d * (nr_mics - 1)
    base_position = np.array(
        [center[0] - array_len / 2, center[1], center[2]]
    )  # Base position of the microphone array [x, y, z]
    mic_positions = [base_position + i * np.array([d, 0, 0]) for i in range(nr_mics)]
    if rotation is not None:
        # Rotation matrix around z-axis
        R = np.array(
            [
                [np.cos(rotation), -np.sin(rotation), 0],
                [np.sin(rotation), np.cos(rotation), 0],
                [0, 0, 1],
            ]
        )
        mic_positions = [R @ (pos - center) + center for pos in mic_positions]
    return np.array(mic_positions)


def get_circular_array(center, radius, nr_mics, rotation=None):
    """Generate a circular microphone array centered at 'center' with 'nr_mics' microphones
    spaced evenly on a circle of 'radius' meters. Optionally rotate the array by 'rotation'
    radians around the z-axis.
    """
    mic_positions = []
    for i in range(nr_mics):
        angle = 2 * np.pi * i / nr_mics
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        z = center[2]
        mic_positions.append(np.array([x, y, z]))
    if rotation is not None:
        # Rotation matrix around z-axis
        R = np.array(
            [
                [np.cos(rotation), -np.sin(rotation), 0],
                [np.sin(rotation), np.cos(rotation), 0],
                [0, 0, 1],
            ]
        )
        mic_positions = [R @ (pos - center) + center for pos in mic_positions]
    return np.array(mic_positions)


def distance_based_communication_matrix(positions, rho):
    C = np.zeros((num_nodes, num_nodes))  # communication matrix
    for i in range(num_nodes):
        for j in range(num_nodes):
            dist = np.linalg.norm(positions[i] - positions[j])
            if dist <= rho and i != j:
                C[i, j] = 1
            else:
                C[i, j] = 0
    return C


def kNN_communication_matrix(positions, k):
    C = np.zeros((num_nodes, num_nodes))  # communication matrix
    for i in range(num_nodes):
        dists = [
            np.linalg.norm(positions[i] - positions[j])
            for j in range(num_nodes)
            if i != j
        ]
        knn_indices = np.argsort(dists)[:k]
        for idx in knn_indices:
            j = idx if idx < i else idx + 1  # adjust index due to exclusion of i
            C[i, j] = 1
    return C
