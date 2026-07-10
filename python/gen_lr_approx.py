"""
This module contains the functions for applying generalized low-rank
approximation to a given matrix. The functions are based on the paper
"Generalized Low-Rank Approximations of Matrices" by Jieping Ye, 2005.

This code was translated from a MATLAB implementation by Martin Jalmby. The
original code can be found at: `github.com/m-jalmby/multichannel_conv_example`.

References:
-----------

[1] Ye, J. Generalized Low Rank Approximations of Matrices. Mach. Learn. 61,
    167-191 (2005). https://doi.org/10.1007/s10994-005-3561-6
"""

import numpy as np

# from .lrricc_rs import (
#     gen_low_rank_matrix_approx as __gen_low_rank_matrix_approx_rs,  # noqa: F401
# )
# from LRRICC.parameters import USE_RUST


def __check_input(
    tensor: np.ndarray,
    l_1: int,
    l_2: int,
    L: np.ndarray = None,
    R: np.ndarray = None,
):
    if not isinstance(tensor, np.ndarray):
        raise TypeError("Input tensor has to be of type np.ndarray")

    # Check that the input tensor is three-dimensional
    if tensor.ndim != 3:
        if tensor.ndim == 2:
            # Reshape the input tensor to be three-dimensional
            tensor = tensor[:, :, None]
        else:
            raise ValueError(
                "Input tensor must be three-dimensional with " "shape (r, c, n)"
            )

    num_rows, num_cols, _ = tensor.shape

    # Validate input parameters l_1 and l_2
    if not (l_1 > 0 and l_1 <= num_rows):
        raise ValueError(f"Reduced row count should lie in [1 {num_rows}]")
    if not (l_2 > 0 and l_2 <= num_cols):
        raise ValueError("Reduced column count should lie in " f"[1 {num_cols}]")

    if L is not None:
        if not isinstance(L, np.ndarray):
            raise TypeError("L has to be of type np.ndarray")
        if L.shape != (num_rows, l_1):
            raise ValueError(f"L must have dimensions ({num_rows}, {l_1})")

    if R is not None:
        if not isinstance(R, np.ndarray):
            raise TypeError("R has to be of type np.ndarray")
        if R.shape != (num_cols, l_2):
            raise ValueError(f"R must have dimensions ({num_cols}, {l_2})")


def __calculate_transformation(
    input_tensor: np.ndarray, X: np.ndarray, side: str, num_eigv: int
) -> np.ndarray:
    """Calculate a transformation matrix for the generalized
    low-rank approximation. Here, X is the other transformation matrix on
    either the 'left' or 'right' side.

    Parameters
    ----------
    input_tensor : np.ndarray
        Input tensor with shape (r, c, n), where r is the number of rows,
        c is the number of columns, and n is the number of matrices contained
        in the tensor.
    X : np.ndarray
        Other transformation matrix. If X is on the left, it has shape
        (r, l_1). If X is on the right, it has shape (c, l_2).
    side : str
        Transformation side to calculate. Can be either 'left' or 'right'.
    num_eigv : int
        Number of eigenvectors to keep for the transformation matrix.
    """
    num_rows, num_cols, num_matrices = input_tensor.shape

    # Calculate R
    if side == "right":
        M = np.zeros((num_cols, num_cols))
        for j in range(num_matrices):
            M += np.linalg.multi_dot(
                [input_tensor[:, :, j].T, X, X.T, input_tensor[:, :, j]]
            )
    # Calculate L
    elif side == "left":
        M = np.zeros((num_rows, num_rows))
        for j in range(num_matrices):
            M += np.linalg.multi_dot(
                [input_tensor[:, :, j], X, X.T, input_tensor[:, :, j].T]
            )
    else:
        raise ValueError("Side must be either 'left' or 'right'")

    # Compute the eigenvalues and eigenvectors of M_R. The eigenvalues
    # are sorted in ascending order.
    _, eig_vecs = np.linalg.eigh(M)
    # Only keep the specified number of eigenvectors. Rearrange the
    # eigenvectors in descending order.
    return eig_vecs[:, : -num_eigv - 1 : -1]


def __gen_low_rank_matrix_approx_py(
    tensor: np.ndarray,
    l_1: int,
    l_2: int,
    iters: int = 5,
    L: np.ndarray = None,
    R: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_rows, _, num_matrices = tensor.shape
    L_known = L is not None
    R_known = R is not None

    # if either L or R are known then only one iteration is necessary
    if L_known or R_known:
        iters = 1

    # Define D as a three-dimensional array with shape (l_1, l_2, n)
    D = np.zeros((l_1, l_2, num_matrices))

    if not L_known:
        # Initialize L_0 as an identity matrix with shape (r, l_1), as in [1]
        L = np.concatenate([np.eye(l_1), np.zeros((num_rows - l_1, l_1))])

    for _ in range(iters):
        if not R_known:
            R = __calculate_transformation(tensor, L, "right", l_2)
        if not L_known:
            L = __calculate_transformation(tensor, R, "left", l_1)

    # For j from 1 to n
    # $M_j \leftarrow L^T A_j R$
    for j in range(num_matrices):
        D[:, :, j] = np.linalg.multi_dot([L.T, tensor[:, :, j], R])

    return L, D, R


def gen_low_rank_matrix_approx(
    tensor: np.ndarray,
    l_1: int,
    l_2: int,
    iters: int = 5,
    L: np.ndarray = None,
    R: np.ndarray = None,
    # USE_RUST: bool = USE_RUST,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approximate each slice of the input tensor by applying the
    generalized low-rank matrix approximation method. The function is
    based on the paper by Jieping Ye, 2005 [1].

    Parameters
    ----------
    tensor : np.ndarray
        Input tensor where the slices are the matrices to be approximated. The
        tensor must be three-dimensional with shape (r, c, n), where r is the
        number of rows, c is the number of columns, and n is the number of
        matrices.
    l_1 : int
        Number of rows for the reduced representation of the matrices.
        According to [1], the approximation is best when l_1 = l_2. When these
        values are chosen large, the approximations represent the original
        matrices closely.
    l_2 : int
        Number of columns for the reduced representation of the matrices.
        According to [1], the approximation is best when l_2 = l_1. When these
        values are chosen large, the approximations represent the original
        matrices closely.
    max_iter : int
        Number of iterations to perform.
    L : np.ndarray, optional
        Transformation from the left. L has shape (r, l_1). If not given, it
        is estimated.
    R : np.ndarray, optional
        Transformation from the right. R has shape (c, l_2). If not given, it
        is estimated.

    Returns
    -------
    L : np.ndarray
        Transformation from the left. L has shape (r, l_1).
    D : np.ndarray
        Tensor where the slices are the reduced representations of the input
        matrices. D has shape (l_1, l_2, n).
    R : np.ndarray
        Transformation from the right. R has shape (c, l_2).
    """
    __check_input(tensor, l_1, l_2, L, R)
    # if USE_RUST:
    #     return __gen_low_rank_matrix_approx_rs(tensor, l_1, l_2, iters, L, R)
    # else:
    return __gen_low_rank_matrix_approx_py(tensor, l_1, l_2, iters, L, R)
