"""
Matrix utility functions for Kalman filter implementations.

This module provides numerically stable matrix operations used across
multiple Kalman filter implementations. Separating these utilities prevents
circular imports between filter implementations.

Functions include:
- Cholesky factor update/downdate (Numba JIT optimized)
- QR-based covariance propagation
- Matrix symmetry enforcement
- Matrix square root computation
- Innovation likelihood computation

Performance Notes
-----------------
Critical functions use Numba JIT compilation:
- _cholesky_update_core: Rank-1 Cholesky update inner loop
- _cholesky_downdate_core: Rank-1 Cholesky downdate inner loop

Measured 2026-08-17 (n=6, 20000 calls, warmed-up JIT, CPython 3.x on the
CI-representative dev machine): the jitted ``_cholesky_update_core`` ran
~15.6x faster than the equivalent pure-Python loop. The exact ratio is
size- and machine-dependent; re-measure before relying on a specific
number.
"""

import warnings
from functools import lru_cache
from typing import Any, Optional, Tuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

# Relative bound on how negative an eigenvalue from the eigh fallback is
# allowed to be before it is treated as a genuinely non-PSD input rather
# than roundoff. Measured worst-case negative-eigenvalue noise from
# np.linalg.eigh on matrices that are mathematically PSD (random and
# explicit-spectrum constructions, n=2..50, condition numbers up to
# 1e16, scales 1e-15..1e6, ~45000 trials): 8.4e-16 relative to the
# matrix's own largest-magnitude eigenvalue, i.e. essentially machine
# epsilon. 1e-10 sits ~5 orders of magnitude above that measured floor
# (a deliberate margin, not ten) while still sitting 4 orders below the
# -1e-14 relative case this module's tests require to clamp silently,
# and 10 orders below an eigenvalue genuinely comparable in magnitude to
# the matrix's largest.
_EIG_NEGATIVE_REL_TOL = 1e-10

# Relative floor for eigenvalues clamped in the eigh fallbacks, scaled to
# the matrix's own largest-magnitude eigenvalue. An absolute 1e-10 inflated
# any covariance whose scale is below it (diag(1e-12, 0) came back as
# diag(1e-10, 1e-10)). Measured eigh noise on rank-deficient PSD matrices
# (20000 trials, n=2..8, scales 1e-15..1e6) was 1.94 eps = 4.3e-16
# relative; 1e-10 is ~2.3e5 times that, and at unit scale reproduces the
# old absolute value exactly.
_EIG_FLOOR_REL = 1e-10


@njit(cache=True)
def _cholesky_update_core(
    S: NDArray[np.floating[Any]], v: NDArray[np.floating[Any]], n: int
) -> Tuple[NDArray[np.floating[Any]], bool]:
    """
    Numba-optimized core loop for Cholesky update.

    Parameters
    ----------
    S : ndarray
        Lower triangular Cholesky factor (modified in place).
    v : ndarray
        Update vector (modified in place).
    n : int
        Dimension.

    Returns
    -------
    S : ndarray
        Updated Cholesky factor.
    success : bool
        Always True for update.
    """
    for k in range(n):
        r = np.sqrt(S[k, k] ** 2 + v[k] ** 2)
        c = r / S[k, k]
        s = v[k] / S[k, k]
        S[k, k] = r
        if k < n - 1:
            for i in range(k + 1, n):
                S[i, k] = (S[i, k] + s * v[i]) / c
                v[i] = c * v[i] - s * S[i, k]
    return S, True


@njit(cache=True)
def _cholesky_downdate_core(
    S: NDArray[np.floating[Any]], v: NDArray[np.floating[Any]], n: int
) -> Tuple[NDArray[np.floating[Any]], bool]:
    """
    Numba-optimized core loop for Cholesky downdate.

    Parameters
    ----------
    S : ndarray
        Lower triangular Cholesky factor (modified in place).
    v : ndarray
        Downdate vector (modified in place).
    n : int
        Dimension.

    Returns
    -------
    S : ndarray
        Updated Cholesky factor.
    success : bool
        False if downdate would make matrix non-positive definite.
    """
    for k in range(n):
        r_sq = S[k, k] ** 2 - v[k] ** 2
        if r_sq < 0:
            return S, False
        r = np.sqrt(r_sq)
        c = r / S[k, k]
        s = v[k] / S[k, k]
        S[k, k] = r
        if k < n - 1:
            for i in range(k + 1, n):
                S[i, k] = (S[i, k] - s * v[i]) / c
                v[i] = c * v[i] - s * S[i, k]
    return S, True


def cholesky_update(
    S: NDArray[np.floating], v: NDArray[np.floating], sign: float = 1.0
) -> NDArray[np.floating]:
    """
    Rank-1 Cholesky update/downdate.

    Computes the Cholesky factor of P ± v @ v.T given S where P = S @ S.T.

    Parameters
    ----------
    S : ndarray
        Lower triangular Cholesky factor, shape (n, n).
    v : ndarray
        Vector for rank-1 update, shape (n,).
    sign : float
        +1 for update (addition), -1 for downdate (subtraction).

    Returns
    -------
    S_new : ndarray
        Updated lower triangular Cholesky factor.

    Notes
    -----
    Uses the efficient O(n²) algorithm from [1].

    References
    ----------
    - P. E. Gill, G. H. Golub, W. Murray, and M. A. Saunders,
      "Methods for modifying matrix factorizations,"
      Mathematics of Computation, vol. 28, pp. 505-535, 1974.

    Examples
    --------
    >>> import numpy as np
    >>> S = np.linalg.cholesky(np.eye(2))
    >>> v = np.array([0.5, 0.5])
    >>> S_updated = cholesky_update(S, v, sign=1.0)
    >>> P_updated = S_updated @ S_updated.T
    >>> np.allclose(P_updated, np.eye(2) + np.outer(v, v))
    True
    """
    S = np.asarray(S, dtype=np.float64).copy()
    v = np.asarray(v, dtype=np.float64).flatten().copy()
    n = len(v)

    if sign > 0:
        # Cholesky update (Numba JIT optimized)
        S, _ = _cholesky_update_core(S, v, n)
    else:
        # Cholesky downdate (Numba JIT optimized)
        S, success = _cholesky_downdate_core(S, v, n)
        if not success:
            raise ValueError("Downdate would make matrix non-positive definite")

    return S


def qr_update(
    S_x: NDArray[np.floating],
    S_noise: NDArray[np.floating],
    F: Optional[NDArray[np.floating]] = None,
) -> NDArray[np.floating]:
    """
    QR-based covariance square root update.

    Computes the Cholesky factor of F @ P @ F.T + Q given S_x (where P = S_x @ S_x.T)
    and S_noise (where Q = S_noise @ S_noise.T).

    Parameters
    ----------
    S_x : ndarray
        Lower triangular Cholesky factor of state covariance, shape (n, n).
    S_noise : ndarray
        Lower triangular Cholesky factor of noise covariance, shape (n, n).
    F : ndarray, optional
        State transition matrix, shape (n, n). If None, uses identity.

    Returns
    -------
    S_new : ndarray
        Lower triangular Cholesky factor of the updated covariance.

    Notes
    -----
    Uses QR decomposition for numerical stability. The compound matrix
    [F @ S_x, S_noise].T is QR decomposed, and R.T gives the new Cholesky factor.

    Examples
    --------
    >>> import numpy as np
    >>> S_x = np.linalg.cholesky(np.eye(2) * 0.1)
    >>> S_noise = np.linalg.cholesky(np.eye(2) * 0.01)
    >>> F = np.array([[1, 1], [0, 1]])
    >>> S_new = qr_update(S_x, S_noise, F)
    """
    S_x = np.asarray(S_x, dtype=np.float64)
    S_noise = np.asarray(S_noise, dtype=np.float64)
    n = S_x.shape[0]

    if F is not None:
        F = np.asarray(F, dtype=np.float64)
        FS = F @ S_x
    else:
        FS = S_x

    # Stack the matrices: [F @ S_x; S_noise]
    compound = np.vstack([FS.T, S_noise.T])

    # QR decomposition
    _, R = np.linalg.qr(compound)

    # The upper triangular R gives us the new Cholesky factor
    # Take absolute values on diagonal to ensure positive
    S_new = R[:n, :n].T
    for i in range(n):
        if S_new[i, i] < 0:
            S_new[i:, i] = -S_new[i:, i]

    return S_new


def ensure_symmetric(P: NDArray[np.floating]) -> NDArray[np.floating]:
    """
    Enforce symmetry of a covariance matrix.

    Computes (P + P.T) / 2 to ensure the matrix is exactly symmetric,
    which can be lost due to numerical precision issues in matrix operations.

    Parameters
    ----------
    P : ndarray
        Square matrix to symmetrize, shape (n, n).

    Returns
    -------
    P_sym : ndarray
        Symmetric matrix.

    Examples
    --------
    >>> import numpy as np
    >>> P = np.array([[1.0, 0.5 + 1e-15], [0.5, 1.0]])
    >>> P_sym = ensure_symmetric(P)
    >>> np.allclose(P_sym, P_sym.T)
    True
    """
    P = np.asarray(P, dtype=np.float64)
    return (P + P.T) / 2


def compute_matrix_sqrt(
    P: NDArray[np.floating],
    scale: float = 1.0,
    use_eigh_fallback: bool = True,
) -> NDArray[np.floating]:
    """
    Compute the matrix square root using Cholesky or eigendecomposition.

    Attempts Cholesky decomposition first (faster, but requires positive definiteness).
    If that fails and use_eigh_fallback is True, falls back to eigendecomposition
    which is more robust for nearly singular matrices.

    Parameters
    ----------
    P : ndarray
        Symmetric positive semi-definite matrix, shape (n, n).
    scale : float, optional
        Scale factor to multiply P by before taking square root. Default is 1.0.
    use_eigh_fallback : bool, optional
        If True, fall back to eigendecomposition if Cholesky fails. Default is True.

    Returns
    -------
    sqrt_P : ndarray
        Lower triangular matrix such that sqrt_P @ sqrt_P.T ≈ scale * P.

    Raises
    ------
    np.linalg.LinAlgError
        If Cholesky fails and use_eigh_fallback is False, or if the eigh
        fallback finds a negative eigenvalue too large to be roundoff on
        a positive semi-definite matrix.

    Examples
    --------
    >>> import numpy as np
    >>> P = np.array([[4.0, 2.0], [2.0, 3.0]])
    >>> sqrt_P = compute_matrix_sqrt(P)
    >>> np.allclose(sqrt_P @ sqrt_P.T, P)
    True
    """
    P = np.asarray(P, dtype=np.float64)

    try:
        sqrt_P = np.linalg.cholesky(scale * P)
    except np.linalg.LinAlgError as err:
        if not use_eigh_fallback:
            raise
        # Eigendecomposition fallback for near-singular matrices
        eigvals, eigvecs = np.linalg.eigh(P)
        # A negative eigenvalue past _EIG_NEGATIVE_REL_TOL is too large to
        # be eigh roundoff on a PSD matrix -- P itself is not PSD, and
        # clamping it would silently turn an impossible covariance into an
        # ordinary-looking one.
        max_abs_eig = np.max(np.abs(eigvals))
        most_neg_eig = eigvals.min()
        if most_neg_eig < -_EIG_NEGATIVE_REL_TOL * max_abs_eig:
            raise np.linalg.LinAlgError(
                f"matrix is not positive semi-definite: eigenvalue "
                f"{most_neg_eig:.6e} is too negative to be eigh roundoff"
            ) from err
        eigvals = np.maximum(eigvals, _EIG_FLOOR_REL * max_abs_eig)
        sqrt_P = eigvecs @ np.diag(np.sqrt(scale * eigvals))

    return sqrt_P


def compute_innovation_likelihood(
    innovation: NDArray[np.floating],
    S: NDArray[np.floating],
    S_is_cholesky: bool = False,
) -> float:
    """
    Compute the likelihood of an innovation (measurement residual).

    Computes the multivariate Gaussian probability density for the innovation,
    which is used for track scoring and association in multi-target tracking.

    Parameters
    ----------
    innovation : ndarray
        Innovation (measurement residual) vector, shape (m,).
    S : ndarray
        Innovation covariance matrix, shape (m, m), or its lower triangular
        Cholesky factor if S_is_cholesky is True.
    S_is_cholesky : bool, optional
        If True, S is treated as the lower triangular Cholesky factor.
        Default is False.

    Returns
    -------
    likelihood : float
        Probability density value. Returns 0.0 if covariance is singular.

    Examples
    --------
    >>> import numpy as np
    >>> y = np.array([0.1, -0.2])
    >>> S = np.array([[0.5, 0.1], [0.1, 0.4]])
    >>> likelihood = compute_innovation_likelihood(y, S)
    >>> likelihood > 0
    True
    """
    innovation = np.asarray(innovation, dtype=np.float64).flatten()
    S = np.asarray(S, dtype=np.float64)
    m = len(innovation)

    if S_is_cholesky:
        # S is already the lower triangular Cholesky factor
        S_chol = S
        # det(S @ S.T) = det(S)^2
        det_S = np.prod(np.diag(S_chol)) ** 2
        if det_S <= 0:
            return 0.0
        # Solve S @ x = innovation for x, then compute x.T @ x
        import scipy.linalg

        y_normalized = scipy.linalg.solve_triangular(S_chol, innovation, lower=True)
        mahal_sq = np.sum(y_normalized**2)
    else:
        # Compute Cholesky factorization
        try:
            S_chol = np.linalg.cholesky(S)
            det_S = np.prod(np.diag(S_chol)) ** 2
            if det_S <= 0:
                return 0.0
            import scipy.linalg

            y_normalized = scipy.linalg.solve_triangular(S_chol, innovation, lower=True)
            mahal_sq = np.sum(y_normalized**2)
        except np.linalg.LinAlgError:
            # det(S) > 0 does not imply positive-definiteness: an even
            # number of negative eigenvalues multiplies to a positive
            # determinant, so Cholesky failure is the PD verdict.
            warnings.warn(
                "compute_innovation_likelihood: innovation covariance is not "
                "positive definite; likelihood set to 0.0 (numerical failure, "
                "not evidence). Check R and the covariance conditioning.",
                RuntimeWarning,
                stacklevel=2,
            )
            return 0.0

    likelihood = np.exp(-0.5 * mahal_sq) / np.sqrt((2 * np.pi) ** m * det_S)
    return float(likelihood)


def _mahalanobis_squared(
    diffs: NDArray[np.floating],
    S: NDArray[np.floating],
    S_is_cholesky: bool = False,
) -> NDArray[np.floating]:
    """Squared Mahalanobis distance of each row of ``diffs``, factoring S once.

    The one Cholesky-based body behind the trackers' gates and likelihoods
    and :func:`compute_mahalanobis_distance`: ``||L^-1 d||^2`` with
    ``S = L L'``. A non-positive-definite S gives NaN for every row and a
    ``RuntimeWarning``.
    """
    import scipy.linalg

    S = np.asarray(S, dtype=np.float64)
    if S_is_cholesky:
        L = S
    else:
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            # Without PD, innovation @ solve(S, innovation) is either
            # negative (sqrt gives nan) or a meaningless positive number.
            warnings.warn(
                "compute_mahalanobis_distance: innovation covariance is not "
                "positive definite; distance is undefined and returned as "
                "nan (numerical failure, not evidence). Check R and the "
                "covariance conditioning.",
                RuntimeWarning,
                stacklevel=3,
            )
            return np.full(diffs.shape[0], np.nan)
    y = scipy.linalg.solve_triangular(L, diffs.T, lower=True)
    return np.sum(y**2, axis=0)


def _mahalanobis_distances(
    diffs: NDArray[np.floating],
    S: NDArray[np.floating],
    S_is_cholesky: bool = False,
) -> NDArray[np.floating]:
    """Mahalanobis distance of each row of ``diffs``, factoring S once."""
    return np.sqrt(_mahalanobis_squared(diffs, S, S_is_cholesky))


def compute_mahalanobis_distance(
    innovation: NDArray[np.floating],
    S: NDArray[np.floating],
    S_is_cholesky: bool = False,
) -> float:
    """
    Compute the Mahalanobis distance of an innovation (not squared).

    The Mahalanobis distance is sqrt(y.T @ S^{-1} @ y), which measures
    how many standard deviations the innovation is from zero. For the
    squared distance use
    `pytcl.assignment_algorithms.gating.mahalanobis_distance`.

    Parameters
    ----------
    innovation : ndarray
        Innovation (measurement residual) vector, shape (m,).
    S : ndarray
        Innovation covariance matrix, shape (m, m), or its lower triangular
        Cholesky factor if S_is_cholesky is True.
    S_is_cholesky : bool, optional
        If True, S is treated as the lower triangular Cholesky factor.
        Default is False.

    Returns
    -------
    distance : float
        Mahalanobis distance (not squared).

    Notes
    -----
    This function deliberately does not delegate to
    `pytcl.assignment_algorithms.gating.mahalanobis_distance`: their
    contracts differ. Gating returns the squared distance, raises
    ``ValueError`` on a mismatched shape and ``numpy.linalg.LinAlgError`` on
    a non-positive-definite S; this function returns the (unsquared)
    distance and gives nan (with a RuntimeWarning) for a non-positive-definite
    S.

    Examples
    --------
    >>> import numpy as np
    >>> y = np.array([1.0, 0.0])
    >>> S = np.eye(2)
    >>> dist = compute_mahalanobis_distance(y, S)
    >>> np.isclose(dist, 1.0)
    True
    """
    innovation = np.asarray(innovation, dtype=np.float64).flatten()
    S_shape = np.shape(S)
    if S_shape != (innovation.size, innovation.size):
        raise ValueError(
            f"innovation has {innovation.size} elements but S has shape {S_shape}; "
            f"expected ({innovation.size}, {innovation.size})"
        )
    return float(_mahalanobis_distances(innovation[np.newaxis, :], S, S_is_cholesky)[0])


@lru_cache(maxsize=128)
def _compute_merwe_weights_cached(
    n: int, alpha: float, beta: float, kappa: float
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """
    Cached computation of Merwe weights.

    Returns tuples for hashability in cache.
    """
    lam = alpha**2 * (n + kappa) - n

    W_m = [0.0] * (2 * n + 1)
    W_c = [0.0] * (2 * n + 1)

    W_m[0] = lam / (n + lam)
    W_c[0] = lam / (n + lam) + (1 - alpha**2 + beta)

    weight = 1 / (2 * (n + lam))
    for i in range(1, 2 * n + 1):
        W_m[i] = weight
        W_c[i] = weight

    return tuple(W_m), tuple(W_c)


def compute_merwe_weights(
    n: int, alpha: float = 1e-3, beta: float = 2.0, kappa: float = 0.0
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Compute sigma point weights for the Van der Merwe scaled UKF.

    Parameters
    ----------
    n : int
        State dimension.
    alpha : float, optional
        Spread of sigma points around mean. Default is 1e-3.
    beta : float, optional
        Prior knowledge about distribution. Default is 2.0 (Gaussian).
    kappa : float, optional
        Secondary scaling parameter. Default is 0.0.

    Returns
    -------
    W_m : ndarray
        Mean weights, shape (2n+1,).
    W_c : ndarray
        Covariance weights, shape (2n+1,).

    Examples
    --------
    >>> W_m, W_c = compute_merwe_weights(4, alpha=1e-3, beta=2.0, kappa=0.0)
    >>> np.isclose(W_m.sum(), 1.0)
    True
    """
    # Use cached computation and convert to arrays
    W_m_tuple, W_c_tuple = _compute_merwe_weights_cached(n, alpha, beta, kappa)
    return np.array(W_m_tuple), np.array(W_c_tuple)


__all__ = [
    "cholesky_update",
    "qr_update",
    "ensure_symmetric",
    "compute_matrix_sqrt",
    "compute_innovation_likelihood",
    "compute_mahalanobis_distance",
    "compute_merwe_weights",
]
