"""
Matrix decomposition utilities.

This module provides matrix decomposition functions that wrap numpy/scipy
with consistent APIs matching the MATLAB TrackerComponentLibrary conventions.
"""

import warnings
from typing import Literal, Optional, Tuple

import numpy as np
import scipy.linalg as la
from numpy.typing import ArrayLike, NDArray


def chol_semi_def(
    A: ArrayLike,
    upper: bool = False,
    tol: float = 1e-10,
) -> NDArray[np.floating]:
    """
    Compute Cholesky decomposition of a positive semi-definite matrix.

    For positive semi-definite matrices that may be singular or near-singular,
    this function uses eigenvalue decomposition with thresholding to produce
    a valid Cholesky-like factor.

    Parameters
    ----------
    A : array_like
        Symmetric positive semi-definite matrix of shape (n, n).
    upper : bool, optional
        If True, return upper triangular factor R such that A ≈ R.T @ R.
        If False (default), return lower triangular factor L such that A ≈ L @ L.T.
    tol : float, optional
        Eigenvalues within ``tol * max(abs(eigenvalues))`` of zero are treated
        as zero; eigenvalues below ``-tol * max(abs(eigenvalues))`` mean the
        matrix is indefinite. Default is 1e-10.

    Returns
    -------
    L_or_R : ndarray
        Lower (or upper if upper=True) triangular Cholesky factor with a
        non-negative diagonal. Shape is (n, n).

    Raises
    ------
    numpy.linalg.LinAlgError
        If ``A`` has an eigenvalue below the negative tolerance, i.e. is not
        positive semi-definite. Earlier versions silently factored such
        input into a ``L @ L.T`` that differed from ``A``.

    Notes
    -----
    **Deliberate deviation from MATLAB cholSemiDef.** ``cholSemiDef.m``
    never raises: it floors small or negative pivots and returns a factor
    "close" to ``A`` for any symmetric input. Here eigenvalues in
    ``[-tol * max(abs(eigenvalues)), 0)`` (``-1e-10`` relative at the
    default ``tol``) are rounding error and are floored to exactly 0, so a
    filter covariance that is slightly indefinite from finite precision
    (the case ``cholSemiDef.m`` exists for) still factors, to that floored
    matrix. An eigenvalue below that band raises ``LinAlgError``:
    ``diag(1, -1)`` used to return a factor with
    ``norm(L L' - A, inf) = 1.0``.

    MATLAB's default is the upper factor; this function's default is the
    lower one. A rank-deficient matrix has several valid lower factors; here
    the pivots of the null directions are about ``sqrt(eps * max eig)``
    (3e-7 measured) rather than MATLAB's exact 0, and ``L L'`` still equals
    ``A`` to rounding. Compared against ``cholSemiDef(A, 'lower')`` on
    matrices up to 10 x 10.

    Examples
    --------
    >>> A = np.array([[4, 2], [2, 1]])  # Singular but positive semi-definite
    >>> L = chol_semi_def(A)
    >>> np.allclose(L @ L.T, A)
    True

    See Also
    --------
    numpy.linalg.cholesky : Standard Cholesky for positive definite matrices.
    scipy.linalg.cholesky : Standard Cholesky with more options.
    """
    A = np.asarray(A, dtype=np.float64)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {A.shape}")

    # Try standard Cholesky first (faster for well-conditioned matrices)
    try:
        L = la.cholesky(A, lower=not upper)
        return L
    except la.LinAlgError:
        pass

    # Fall back to eigenvalue decomposition for semi-definite case
    eigenvalues, eigenvectors = la.eigh(A)

    max_eig = np.max(np.abs(eigenvalues))
    if np.min(eigenvalues) < -tol * max_eig:
        raise np.linalg.LinAlgError(
            "Matrix is not positive semi-definite: smallest eigenvalue "
            f"{np.min(eigenvalues):.6g} (largest magnitude {max_eig:.6g})"
        )
    # Floor at exactly 0: a positive floor would break L @ L.T == A for
    # rank-deficient input.
    eigenvalues = np.maximum(eigenvalues, 0.0)

    # Construct factor: A ≈ V @ diag(λ) @ V.T = (V @ diag(√λ)) @ (V @ diag(√λ)).T
    sqrt_eig = np.sqrt(eigenvalues)
    factor = eigenvectors @ np.diag(sqrt_eig)

    # Convert to triangular form: factor.T = Q R gives
    # A = factor @ factor.T = R.T @ R, so R is the upper factor
    Q, R = la.qr(factor.T)
    signs = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    R = signs[:, None] * R
    if upper:
        return R
    return R.T


def tria(A: ArrayLike) -> NDArray[np.floating]:
    """
    Lower triangular square root of ``A @ A.T`` (MATLAB TCL ``tria``).

    Given a square-root matrix ``A`` of shape ``(n, m)``, any ``m``, returns
    the lower triangular ``S`` of shape ``(n, n)`` with a non-negative
    diagonal and ``S @ S.T = A @ A.T``. Square-root filters use it to
    combine factors: ``tria(np.hstack([A, B]))`` is a triangular square root
    of ``A @ A.T + B @ B.T``.

    Parameters
    ----------
    A : array_like
        Matrix of shape ``(n, m)``.

    Returns
    -------
    S : ndarray
        Lower triangular matrix of shape ``(n, n)`` with
        ``S @ S.T = A @ A.T``.

    Notes
    -----
    As in ``tria.m``: the economy QR decomposition ``A.T = Q R`` gives
    ``A @ A.T = R.T @ R``, so ``S = R.T``, with the columns whose diagonal
    element is negative negated.

    **Deliberate deviation from MATLAB tria (shape only).** For ``m < n``
    ``tria.m`` returns the ``(n, m)`` factor ``R.T``; here it is padded
    with zero columns to ``(n, n)`` (gh-26), which leaves ``S @ S.T``
    unchanged.

    Before v2.13.0 ``tria(A)`` was ``chol_semi_def(A)``, a factor of ``A``
    itself (``S @ S.T = A``), although the migration map paired it with
    MATLAB ``tria``; ``tria_sqrt(A, B)`` held MATLAB's algorithm and is
    removed: use ``tria(np.hstack([A, B]))``. For a factor of a covariance
    ``P`` use :func:`chol_semi_def`.

    Examples
    --------
    >>> A = np.array([[2.0, 5.0], [1.0, 3.0]])
    >>> S = tria(A)
    >>> np.allclose(S @ S.T, A @ A.T)
    True
    >>> B = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])
    >>> S = tria(np.hstack([A, B]))
    >>> np.allclose(S @ S.T, A @ A.T + B @ B.T)
    True

    See Also
    --------
    chol_semi_def : Triangular factor ``L`` with ``L @ L.T = A``.
    """
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"Expected a 2-D matrix, got shape {A.shape}")

    _, R = la.qr(A.T, mode="economic")
    n = A.shape[0]
    S = np.zeros((n, n), dtype=np.float64)
    S[:, : R.shape[0]] = R.T
    S[:, np.diag(S) < 0.0] *= -1.0
    return S


def pinv_truncated(
    A: ArrayLike,
    tol: Optional[float] = None,
    rank: Optional[int] = None,
) -> NDArray[np.floating]:
    """
    Compute truncated pseudo-inverse using SVD.

    Computes the Moore-Penrose pseudo-inverse with explicit control over
    which singular values are retained.

    Parameters
    ----------
    A : array_like
        Input matrix of shape (m, n).
    tol : float, optional
        Singular values below tol * max(singular values) are set to zero.
        Default is max(m, n) * eps * max(singular values).
    rank : int, optional
        If provided, only the largest `rank` singular values are used.
        Overrides tol if specified. Exactly zero singular values among them
        are dropped, as in the pseudo-inverse (``pinv_truncated(diag([1, 0]),
        rank=2)`` returned inf/NaN before v2.13.0).

    Returns
    -------
    A_pinv : ndarray
        Pseudo-inverse of A with shape (n, m).

    Examples
    --------
    >>> A = np.array([[1, 2], [3, 4], [5, 6]])
    >>> A_pinv = pinv_truncated(A)
    >>> np.allclose(A @ A_pinv @ A, A)
    True

    See Also
    --------
    numpy.linalg.pinv : Standard pseudo-inverse.
    scipy.linalg.pinv : Scipy version with rcond parameter.
    """
    A = np.asarray(A, dtype=np.float64)

    U, s, Vh = la.svd(A, full_matrices=False)

    if rank is not None:
        # Use only the top `rank` singular values, and of those only the
        # nonzero ones: a zero singular value has no inverse to keep.
        effective_rank = min(rank, len(s))
        s_inv = np.zeros_like(s)
        kept = s[:effective_rank]
        s_inv[:effective_rank] = np.divide(
            1.0, kept, out=np.zeros_like(kept), where=kept > 0.0
        )
    else:
        # Use tolerance-based truncation
        if tol is None:
            tol = max(A.shape) * np.finfo(A.dtype).eps * s[0]
        s_inv = np.where(s > tol, 1.0 / s, 0.0)

    return (Vh.T * s_inv) @ U.T


def matrix_sqrt(
    A: ArrayLike,
    method: Literal["schur", "eigenvalue", "denman_beavers"] = "schur",
) -> NDArray[np.floating]:
    """
    Compute the principal matrix square root.

    Finds matrix S such that S @ S = A. This is different from the Cholesky
    factor which satisfies L @ L.T = A.

    Parameters
    ----------
    A : array_like
        Square matrix of shape (n, n).
    method : {'schur', 'eigenvalue', 'denman_beavers'}, optional
        Algorithm to use:
        - 'schur': Uses Schur decomposition (default, most stable).
        - 'eigenvalue': Uses eigenvalue decomposition (faster for normal matrices).
        - 'denman_beavers': Iterative method (good for ill-conditioned cases).

    Returns
    -------
    S : ndarray
        Principal square root matrix of shape (n, n).

    Raises
    ------
    numpy.linalg.LinAlgError
        If ``A`` has a negative real eigenvalue: its principal square root
        is not real. Earlier versions returned the real part of the complex
        root, with ``S @ S != A`` (error 4.0 for ``diag(-4, 9)``; for the
        non-symmetric ``[[-4, 1], [0, 9]]``, 4.0 with ``'schur'`` and
        ``'eigenvalue'`` and 7.57 with ``'denman_beavers'``, until v2.13.0).
        Use ``scipy.linalg.sqrtm`` for the complex root.

    Warns
    -----
    RuntimeWarning
        If ``method='denman_beavers'`` exhausts its 50 iterations without
        converging.

    Notes
    -----
    The principal square root has eigenvalues with positive real parts.

    Examples
    --------
    >>> A = np.array([[4, 0], [0, 9]])
    >>> S = matrix_sqrt(A)
    >>> np.allclose(S @ S, A)
    True
    >>> S
    array([[2., 0.],
           [0., 3.]])
    """
    A = np.asarray(A, dtype=np.float64)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {A.shape}")

    eps = np.finfo(float).eps
    if np.allclose(A, A.T):
        eigs = np.linalg.eigvalsh(0.5 * (A + A.T)).astype(complex)
        imag_tol = 0.0
    else:
        eigs = la.eigvals(A)
        # A negative eigenvalue of a nontrivial Jordan block comes back from
        # LAPACK as a conjugate pair split by about sqrt(eps).
        imag_tol = np.sqrt(eps)
    scale = np.max(np.abs(eigs)) if eigs.size else 0.0
    negative = (eigs.real < -A.shape[0] * eps * scale) & (
        np.abs(eigs.imag) <= imag_tol * scale
    )
    if np.any(negative):
        raise np.linalg.LinAlgError(
            "Matrix has a negative real eigenvalue "
            f"({eigs[negative].real.min():.6g}); no real principal square "
            "root exists"
        )

    if method == "schur":
        return la.sqrtm(A).real

    elif method == "eigenvalue":
        eigenvalues, eigenvectors = la.eig(A)
        sqrt_eig = np.sqrt(eigenvalues.astype(complex))
        S = eigenvectors @ np.diag(sqrt_eig) @ la.inv(eigenvectors)
        return S.real

    elif method == "denman_beavers":
        # Denman-Beavers iteration
        n = A.shape[0]
        Y = A.copy()
        Z = np.eye(n)

        for _ in range(50):  # Max iterations
            Y_new = 0.5 * (Y + la.inv(Z))
            Z_new = 0.5 * (Z + la.inv(Y))

            converged = np.allclose(Y, Y_new, rtol=1e-12, atol=0.0)
            Y, Z = Y_new, Z_new
            if converged:
                break
        else:
            warnings.warn(
                "matrix_sqrt: Denman-Beavers iteration did not converge in 50 "
                "iterations; the result may not satisfy S @ S == A",
                RuntimeWarning,
                stacklevel=2,
            )

        return Y

    else:
        raise ValueError(f"Unknown method: {method}")


def rank_revealing_qr(
    A: ArrayLike,
    tol: Optional[float] = None,
) -> Tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.intp], int]:
    """
    Compute rank-revealing QR decomposition with column pivoting.

    Computes A[:, P] = Q @ R where P is a permutation that reveals the
    numerical rank of A through the diagonal of R.

    Parameters
    ----------
    A : array_like
        Input matrix of shape (m, n).
    tol : float, optional
        Tolerance for determining numerical rank. Diagonal elements of R
        below ``tol * |R[0,0]|`` indicate rank deficiency.
        Default is ``max(m, n) * eps * |R[0,0]|``.

    Returns
    -------
    Q : ndarray
        Orthogonal matrix of shape (m, k) where k = min(m, n).
    R : ndarray
        Upper triangular matrix of shape (k, n).
    P : ndarray
        Permutation indices such that A[:, P] = Q @ R.
    rank : int
        Numerical rank determined by tolerance.

    Examples
    --------
    >>> A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])  # Rank 2
    >>> Q, R, P, rank = rank_revealing_qr(A)
    >>> rank
    2
    """
    A = np.asarray(A, dtype=np.float64)
    m, n = A.shape

    Q, R, P = la.qr(A, pivoting=True, mode="economic")

    # Determine numerical rank
    diag_R = np.abs(np.diag(R))
    if tol is None:
        tol = max(m, n) * np.finfo(A.dtype).eps * diag_R[0] if diag_R[0] > 0 else 0

    rank = np.sum(diag_R > tol)

    return Q, R, P, int(rank)


def null_space(
    A: ArrayLike,
    tol: Optional[float] = None,
) -> NDArray[np.floating]:
    """
    Compute orthonormal basis for the null space of A.

    Parameters
    ----------
    A : array_like
        Input matrix of shape (m, n).
    tol : float, optional
        Singular values below tol are considered zero.
        Default is max(m, n) * eps * max(singular values).

    Returns
    -------
    N : ndarray
        Orthonormal basis for null(A) with shape (n, k) where k is the
        dimension of the null space.

    Notes
    -----
    The default tolerance is MATLAB TCL ``matrixRank`` algorithm 3, not its
    default algorithm 0 (``eps(norm(A, 1))``), so a matrix whose smallest
    singular value is near ``eps`` can have a larger null space here than in
    ``nullspace(A)``. MATLAB's left null space is ``null_space(A.T)``.
    ``nullspace`` itself errors for a single-row or single-column matrix
    (``matrixRank.m`` line 41); this function handles them.

    Examples
    --------
    >>> A = np.array([[1, 2, 3], [4, 5, 6]])
    >>> N = null_space(A)
    >>> np.allclose(A @ N, 0, atol=1e-10)
    True
    """
    A = np.asarray(A, dtype=np.float64)

    U, s, Vh = la.svd(A, full_matrices=True)

    if tol is None:
        tol = max(A.shape) * np.finfo(A.dtype).eps * s[0] if len(s) > 0 else 0

    rank = np.sum(s > tol)

    return Vh[rank:].T.conj()


def range_space(
    A: ArrayLike,
    tol: Optional[float] = None,
) -> NDArray[np.floating]:
    """
    Compute orthonormal basis for the range (column space) of A.

    Parameters
    ----------
    A : array_like
        Input matrix of shape (m, n).
    tol : float, optional
        Singular values below tol are considered zero.
        Default is max(m, n) * eps * max(singular values).

    Returns
    -------
    R : ndarray
        Orthonormal basis for range(A) with shape (m, r) where r is the rank.

    Examples
    --------
    >>> A = np.array([[1, 2], [3, 6], [5, 10]])  # Rank 1
    >>> R = range_space(A)
    >>> R.shape
    (3, 1)
    """
    A = np.asarray(A, dtype=np.float64)

    U, s, Vh = la.svd(A, full_matrices=False)

    if tol is None:
        tol = max(A.shape) * np.finfo(A.dtype).eps * s[0] if len(s) > 0 else 0

    rank = np.sum(s > tol)

    return U[:, :rank]


__all__ = [
    "chol_semi_def",
    "tria",
    "pinv_truncated",
    "matrix_sqrt",
    "rank_revealing_qr",
    "null_space",
    "range_space",
]
