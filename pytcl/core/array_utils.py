"""
Array utility functions for the Tracker Component Library.

This module provides array manipulation functions that mirror MATLAB behavior,
making it easier to port algorithms while maintaining Pythonic interfaces.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.core.constants import PI, TWO_PI


def wrap_to_pi(angle: ArrayLike) -> NDArray[np.floating[Any]]:
    """
    Wrap angles to the interval [-π, π].

    A port of MATLAB's ``wrapToPi`` (Mapping Toolbox): angles already in
    [-π, π] are returned unchanged, and every other angle is reduced by a
    multiple of 2π, with positive odd multiples of π mapping to π and
    negative odd multiples to -π.

    Parameters
    ----------
    angle : array_like
        Angle(s) in radians.

    Returns
    -------
    NDArray
        Angle(s) wrapped to [-π, π]. Both endpoints occur: π maps to π and
        -π to -π. Use ``wrap_to_range(angle, -np.pi, np.pi)`` for the
        half-open [-π, π), which names each direction exactly once.

    Examples
    --------
    >>> wrap_to_pi(3 * np.pi)
    3.141592653589793

    >>> wrap_to_pi(-3 * np.pi)
    -3.141592653589793

    >>> wrap_to_pi([-4, -3, -2, -1, 0, 1, 2, 3, 4])
    array([ 2.28318531, -3.        , -2.        , -1.        ,  0.        ,
            1.        ,  2.        ,  3.        , -2.28318531])

    Notes
    -----
    Before v2.13.0 this computed ``mod(angle + π, 2π) - π``, which maps π
    (and every positive odd multiple of π) to -π, contradicting the
    ``wrapToPi`` behavior it claimed, and which could move an in-range angle
    one ulp below π to -π through the rounding of ``angle + π``.
    """
    angle = np.asarray(angle, dtype=np.float64)
    outside = (angle < -PI) | (angle > PI)
    return np.where(outside, wrap_to_2pi(angle + PI) - PI, angle)[()]


def wrap_to_2pi(angle: ArrayLike) -> NDArray[np.floating[Any]]:
    """
    Wrap angles to the interval [0, 2π].

    A port of MATLAB's ``wrapTo2Pi`` (Mapping Toolbox): ``mod(angle, 2π)``,
    except that positive multiples of 2π map to 2π rather than 0. Zero and
    negative multiples of 2π map to 0.

    Parameters
    ----------
    angle : array_like
        Angle(s) in radians.

    Returns
    -------
    NDArray
        Angle(s) wrapped to [0, 2π]. A negative angle smaller in magnitude
        than half an ulp of 2π (about 4.4e-16), such as -1e-17, returns 2π:
        the exact result 2π - 1e-17 rounds to 2π, as it does in MATLAB.
        Use ``wrap_to_range(angle, 0, 2 * np.pi)`` for the half-open
        [0, 2π).

    Examples
    --------
    >>> wrap_to_2pi(-np.pi/2)
    4.71238898038469

    >>> wrap_to_2pi(3 * np.pi)
    3.141592653589793

    >>> wrap_to_2pi(2 * np.pi)
    6.283185307179586

    Notes
    -----
    Before v2.13.0 this returned ``mod(angle, 2π)`` and documented [0, 2π)
    while claiming ``wrapTo2Pi`` equivalence; it mapped 2π to 0, where
    ``wrapTo2Pi`` returns 2π, and still returned 2π for tiny negative
    angles, outside its documented range.
    """
    angle = np.asarray(angle, dtype=np.float64)
    wrapped = np.mod(angle, TWO_PI)
    return np.where((wrapped == 0) & (angle > 0), TWO_PI, wrapped)[()]


def wrap_to_range(
    value: ArrayLike,
    low: float,
    high: float,
) -> NDArray[np.floating[Any]]:
    """
    Wrap values to a specified interval [low, high).

    A port of MATLAB TCL's ``wrapRange`` with ``mirrorWrap=false``: values
    already in [low, high) are returned unchanged, and every other value is
    reduced by a multiple of ``high - low``.

    Parameters
    ----------
    value : array_like
        Value(s) to wrap.
    low : float
        Lower bound of the interval (inclusive).
    high : float
        Upper bound of the interval (exclusive).

    Returns
    -------
    NDArray
        Value(s) wrapped to [low, high). Every result satisfies
        ``low <= result < high``.

    Examples
    --------
    >>> wrap_to_range(370, 0, 360)
    10.0

    >>> wrap_to_range(-10, 0, 360)
    350.0

    >>> wrap_to_range(-1e-14, 0, 360)
    0.0

    Notes
    -----
    Deliberate deviation from MATLAB: for a value just below `low`, such as
    -1e-14 with ``[0, 360)``, the exact result ``360 - 1e-14`` rounds to
    `high`, and ``wrapRange`` returns `high` -- outside the interval its own
    documentation promises. pytcl returns `low` there, the in-range value
    congruent to `high`. Before v2.13.0 pytcl also lacked ``wrapRange``'s
    pass-through of in-range values, so one ulp below `high` (for example
    ``np.nextafter(np.pi, 0)`` in ``[-np.pi, np.pi)``) wrapped to `low`.

    ``wrapRange`` uses MATLAB's ``mod``, which snaps a remainder within an
    ulp of the period to 0: one ulp above ``2*pi`` in ``[0, 2*pi)`` gives 0
    there and 8.9e-16 here, the exact remainder.
    """
    value = np.asarray(value, dtype=np.float64)
    wrapped = np.mod(value - low, high - low) + low
    wrapped = np.where(wrapped >= high, low, wrapped)
    in_range = (value >= low) & (value < high)
    return np.where(in_range, value, wrapped)[()]


def wrap_to_pm180(angle: ArrayLike) -> NDArray[np.floating[Any]]:
    """
    Wrap angles in degrees to the interval [-180, 180).

    Parameters
    ----------
    angle : array_like
        Angle(s) in degrees.

    Returns
    -------
    NDArray
        Angle(s) wrapped to [-180, 180) degrees.

    Examples
    --------
    >>> wrap_to_pm180(270)
    -90.0
    """
    return wrap_to_range(np.asarray(angle, dtype=np.float64), -180.0, 180.0)


def wrap_to_360(angle: ArrayLike) -> NDArray[np.floating[Any]]:
    """
    Wrap angles in degrees to the interval [0, 360).

    Parameters
    ----------
    angle : array_like
        Angle(s) in degrees.

    Returns
    -------
    NDArray
        Angle(s) wrapped to [0, 360) degrees.

    Examples
    --------
    >>> wrap_to_360(-90)
    270.0
    """
    return wrap_to_range(np.asarray(angle, dtype=np.float64), 0.0, 360.0)


def column_vector(arr: ArrayLike) -> NDArray[Any]:
    """
    Convert an array-like to a column vector (n, 1).

    Parameters
    ----------
    arr : array_like
        Input array.

    Returns
    -------
    NDArray
        Column vector with shape (n, 1).

    Examples
    --------
    >>> column_vector([1, 2, 3])
    array([[1],
           [2],
           [3]])

    >>> column_vector([[1, 2, 3]])
    array([[1],
           [2],
           [3]])
    """
    arr = np.asarray(arr)
    return arr.flatten().reshape(-1, 1)


def row_vector(arr: ArrayLike) -> NDArray[Any]:
    """
    Convert an array-like to a row vector (1, n).

    Parameters
    ----------
    arr : array_like
        Input array.

    Returns
    -------
    NDArray
        Row vector with shape (1, n).

    Examples
    --------
    >>> row_vector([1, 2, 3])
    array([[1, 2, 3]])

    >>> row_vector([[1], [2], [3]])
    array([[1, 2, 3]])
    """
    arr = np.asarray(arr)
    return arr.flatten().reshape(1, -1)


def vec(arr: ArrayLike, order: Literal["F", "C"] = "F") -> NDArray[Any]:
    """
    Vectorize a matrix (stack columns or rows into a single column).

    This mirrors MATLAB's vec operator which stacks columns.

    Parameters
    ----------
    arr : array_like
        Input matrix.
    order : {'F', 'C'}, optional
        'F' (default): Stack columns (MATLAB-style, column-major).
        'C': Stack rows (row-major).

    Returns
    -------
    NDArray
        Column vector with shape (m*n, 1).

    Examples
    --------
    >>> A = np.array([[1, 2], [3, 4]])
    >>> vec(A)  # Stack columns: [1, 3, 2, 4]
    array([[1],
           [3],
           [2],
           [4]])

    >>> vec(A, order='C')  # Stack rows: [1, 2, 3, 4]
    array([[1],
           [2],
           [3],
           [4]])
    """
    arr = np.asarray(arr)
    return arr.flatten(order=order).reshape(-1, 1)


def unvec(
    v: ArrayLike,
    shape: tuple[int, int],
    order: Literal["F", "C"] = "F",
) -> NDArray[Any]:
    """
    Reshape a vector back into a matrix.

    Inverse of the vec operation.

    Parameters
    ----------
    v : array_like
        Input vector.
    shape : tuple of int
        Target shape (rows, cols).
    order : {'F', 'C'}, optional
        'F' (default): Unstack to columns (MATLAB-style).
        'C': Unstack to rows.

    Returns
    -------
    NDArray
        Matrix with specified shape.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.core.array_utils import unvec
    >>> v = np.array([1, 2, 3, 4, 5, 6])
    >>> M = unvec(v, (2, 3))
    >>> M
    array([[1, 3, 5],
           [2, 4, 6]])
    """
    v = np.asarray(v).flatten()
    return v.reshape(shape, order=order)


def block_diag(*arrays: ArrayLike) -> NDArray[Any]:
    """
    Create a block diagonal matrix from provided arrays.

    Equivalent to MATLAB's blkdiag function.

    Parameters
    ----------
    *arrays : array_like
        Input arrays to place on the diagonal.

    Returns
    -------
    NDArray
        Block diagonal matrix.

    Examples
    --------
    >>> A = np.array([[1, 2], [3, 4]])
    >>> B = np.array([[5]])
    >>> block_diag(A, B)
    array([[1, 2, 0],
           [3, 4, 0],
           [0, 0, 5]])
    """
    from scipy.linalg import block_diag as scipy_block_diag

    arrays = [np.atleast_2d(np.asarray(a)) for a in arrays]  # ty: ignore[invalid-assignment]
    return scipy_block_diag(*arrays)


def skew_symmetric(v: ArrayLike) -> NDArray[np.floating[Any]]:
    """
    Create a 3x3 skew-symmetric matrix from a 3D vector.

    The skew-symmetric matrix [v]× satisfies: [v]× @ u = v × u (cross product).

    Parameters
    ----------
    v : array_like
        3-element vector.

    Returns
    -------
    NDArray
        3x3 skew-symmetric matrix.

    Examples
    --------
    >>> v = [1, 2, 3]
    >>> S = skew_symmetric(v)
    >>> S
    array([[ 0., -3.,  2.],
           [ 3.,  0., -1.],
           [-2.,  1.,  0.]])

    >>> u = [4, 5, 6]
    >>> np.allclose(S @ u, np.cross(v, u))
    True
    """
    v = np.asarray(v, dtype=np.float64).flatten()
    if v.size != 3:
        raise ValueError(f"Input must be a 3-element vector, got size {v.size}")

    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )


def unskew(S: ArrayLike) -> NDArray[np.floating[Any]]:
    """
    Extract the vector from a 3x3 skew-symmetric matrix.

    Inverse of skew_symmetric.

    Parameters
    ----------
    S : array_like
        3x3 skew-symmetric matrix.

    Returns
    -------
    NDArray
        3-element vector.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.core.array_utils import unskew, skew_symmetric
    >>> v = np.array([1, 2, 3])
    >>> S = skew_symmetric(v)
    >>> v_recovered = unskew(S)
    >>> np.allclose(v, v_recovered)
    True
    """
    S = np.asarray(S, dtype=np.float64)
    if S.shape != (3, 3):
        raise ValueError(f"Input must be 3x3, got shape {S.shape}")

    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def normalize_vector(
    v: ArrayLike,
    axis: int | None = None,
    return_norm: bool = False,
) -> (
    NDArray[np.floating[Any]]
    | tuple[
        NDArray[np.floating[Any]],
        Union[float, NDArray[np.floating[Any]]],
    ]
):
    """
    Normalize vector(s) to unit length.

    Parameters
    ----------
    v : array_like
        Vector(s) to normalize.
    axis : int, optional
        Axis along which to compute norms. If None, normalize the flattened array.
    return_norm : bool, optional
        If True, also return the original norm(s). Default is False.

    Returns
    -------
    v_normalized : NDArray
        Unit vector(s).
    norm : float or NDArray, optional
        Original norm(s), only returned if return_norm=True. A scalar float
        when ``v`` is 1-D and ``axis`` is None, otherwise an array.

    Examples
    --------
    >>> normalize_vector([3, 4])
    array([0.6, 0.8])

    >>> v_unit, norm = normalize_vector([3, 4], return_norm=True)
    >>> norm
    5.0
    """
    v = np.asarray(v, dtype=np.float64)

    if axis is None and v.ndim == 1:
        norm: Union[float, NDArray[np.floating[Any]]] = float(np.linalg.norm(v))
    else:
        norm = np.linalg.norm(v, axis=axis, keepdims=True)

    # Handle zero vectors
    with np.errstate(divide="ignore", invalid="ignore"):
        v_normalized = np.where(norm > 0, v / norm, 0.0)

    if axis is not None:
        norm = np.squeeze(norm, axis=axis)

    if return_norm:
        return v_normalized, norm
    return v_normalized


def outer_product(a: ArrayLike, b: ArrayLike) -> NDArray[Any]:
    """
    Compute the outer product of two vectors.

    Parameters
    ----------
    a : array_like
        First vector (m,).
    b : array_like
        Second vector (n,).

    Returns
    -------
    NDArray
        Outer product matrix (m, n).

    Examples
    --------
    >>> outer_product([1, 2], [3, 4, 5])
    array([[ 3,  4,  5],
           [ 6,  8, 10]])
    """
    a = np.asarray(a).flatten()
    b = np.asarray(b).flatten()
    return np.outer(a, b)


def repmat(arr: ArrayLike, m: int, n: int) -> NDArray[Any]:
    """
    Replicate and tile an array.

    Equivalent to MATLAB's repmat function.

    Parameters
    ----------
    arr : array_like
        Input array.
    m : int
        Number of times to replicate along rows.
    n : int
        Number of times to replicate along columns.

    Returns
    -------
    NDArray
        Tiled array.

    Examples
    --------
    >>> repmat([1, 2], 2, 3)
    array([[1, 2, 1, 2, 1, 2],
           [1, 2, 1, 2, 1, 2]])
    """
    arr = np.atleast_2d(np.asarray(arr))
    return np.tile(arr, (m, n))


def meshgrid_ij(
    *xi: ArrayLike,
    indexing: Literal["ij", "xy"] = "ij",
) -> tuple[NDArray[Any], ...]:
    """
    Create coordinate matrices from coordinate vectors.

    Wrapper around np.meshgrid with 'ij' indexing as default (MATLAB-style).

    Parameters
    ----------
    *xi : array_like
        1-D arrays representing coordinates.
    indexing : {'ij', 'xy'}, optional
        Cartesian ('xy', default numpy) or matrix ('ij', MATLAB-style) indexing.
        Default is 'ij'.

    Returns
    -------
    tuple of NDArray
        Coordinate matrices.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.core.array_utils import meshgrid_ij
    >>> x = np.array([1, 2, 3])
    >>> y = np.array([4, 5])
    >>> X, Y = meshgrid_ij(x, y)
    >>> X
    array([[1, 1],
           [2, 2],
           [3, 3]])
    >>> Y
    array([[4, 5],
           [4, 5],
           [4, 5]])
    """
    return np.meshgrid(*xi, indexing=indexing)


def _symmetric_eigenvalues(
    A: ArrayLike, tol: float
) -> Optional[NDArray[np.floating[Any]]]:
    """Eigenvalues of a square symmetric matrix, or None if it is neither.

    Symmetry is judged relative to the matrix's largest entry, so the verdict
    does not depend on its units: ``1e-12 * [[1, 50], [0, 1]]`` is as
    asymmetric as ``[[1, 50], [0, 1]]``.
    """
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return None
    if not np.max(np.abs(A - A.T), initial=0.0) <= tol * np.max(np.abs(A), initial=0.0):
        return None
    try:
        return np.asarray(np.linalg.eigvalsh(A))
    except np.linalg.LinAlgError:
        return None


def make_readonly(*arrays: NDArray[Any]) -> None:
    """Mark arrays read-only so they can be shared between callers safely.

    Use this on anything handed out from behind a cache. A cached loader gives
    every caller the same object, so a writable array means one caller can
    silently change what every other holder sees. Marking it read-only turns
    that into an immediate ``ValueError`` at the assignment instead of a wrong
    answer discovered much later, or not at all.

    Two cached DEM loaders had exactly this defect: two callers loading the
    same region received the same grid, and one write changed an elevation from
    1287 m to -99999 m for the other, with no exception raised (gh-51).

    A caller that needs to modify the data copies it first, which costs nothing
    for the majority who only read. Copying inside the loader instead would be
    correct but would duplicate a potentially large array on every call, which
    is most of what a cache exists to avoid.

    Parameters
    ----------
    *arrays : ndarray
        Arrays to mark. Modified in place; nothing is returned, to make it
        obvious at the call site that this is not a copy.

    Examples
    --------
    >>> import numpy as np
    >>> shared = np.array([1.0, 2.0, 3.0])
    >>> make_readonly(shared)
    >>> shared.flags.writeable
    False

    A caller that needs to modify it works on a copy:

    >>> working = shared.copy()
    >>> working[0] = 99.0
    >>> float(shared[0])
    1.0
    """
    for array in arrays:
        array.flags.writeable = False


def is_positive_definite(
    A: ArrayLike,
    tol: float = 1e-10,
) -> bool:
    """
    Check if a matrix is positive definite.

    Every eigenvalue must be strictly positive. A singular matrix is positive
    *semi*-definite, not positive definite -- use :func:`is_positive_semidefinite`
    for that.

    Parameters
    ----------
    A : array_like
        Square matrix to check.
    tol : float, optional
        Relative tolerance on the eigenvalues, scaled by the largest magnitude
        eigenvalue, and on symmetry, scaled by the largest magnitude entry
        (``max|A - A.T| <= tol * max|A|``). Default is 1e-10.

    Returns
    -------
    bool
        True if the matrix is symmetric and every eigenvalue is positive.

    Examples
    --------
    >>> A = np.array([[4, 2], [2, 5]])
    >>> is_positive_definite(A)
    True

    A singular matrix is not positive definite:

    >>> is_positive_definite(np.diag([1.0, 0.0]))
    False

    Notes
    -----
    This previously tested ``eigenvalues > -tol * max|lambda|``, which admits
    zero and small negative eigenvalues, so ``diag(1, 0)`` returned True. The
    name promises a stronger guarantee than that test provided.

    The symmetry check used to be absolute (``tol`` added to the relative
    one), so any matrix with entries below about ``tol`` passed it:
    ``1e-12 * [[1, 50], [0, 1]]``, whose symmetric part has eigenvalues
    ``-2.4e-11`` and ``2.6e-11``, was reported positive definite.
    """
    eigenvalues = _symmetric_eigenvalues(A, tol)
    if eigenvalues is None:
        return False
    scale = float(np.max(np.abs(eigenvalues)))
    if scale == 0.0:
        return False  # the zero matrix is semidefinite, not definite
    return bool(np.all(eigenvalues > tol * scale))


def is_positive_semidefinite(
    A: ArrayLike,
    tol: float = 1e-10,
) -> bool:
    """
    Check if a matrix is positive semidefinite.

    Every eigenvalue must be non-negative to within a relative tolerance. This
    is the right check for a covariance, which may legitimately be singular --
    a perfectly known state component gives a zero eigenvalue.

    Parameters
    ----------
    A : array_like
        Square matrix to check.
    tol : float, optional
        Relative tolerance on the eigenvalues, scaled by the largest magnitude
        eigenvalue, and on symmetry, scaled by the largest magnitude entry
        (``max|A - A.T| <= tol * max|A|``). Default is 1e-10.

    Returns
    -------
    bool
        True if the matrix is symmetric and has no negative eigenvalue.

    Examples
    --------
    >>> is_positive_semidefinite(np.diag([1.0, 0.0]))
    True
    >>> is_positive_semidefinite(np.diag([1.0, -1.0]))
    False
    """
    eigenvalues = _symmetric_eigenvalues(A, tol)
    if eigenvalues is None:
        return False
    scale = float(np.max(np.abs(eigenvalues)))
    if scale == 0.0:
        return True  # the zero matrix is positive semidefinite
    return bool(np.all(eigenvalues > -tol * scale))


def nearest_positive_definite(A: ArrayLike) -> NDArray[np.floating[Any]]:
    """
    Find a positive definite matrix nearest to `A`.

    Computes Higham's [1]_ nearest symmetric positive semidefinite matrix
    in the Frobenius norm, then, while a Cholesky factorization of it fails,
    shifts its diagonal up by the most negative eigenvalue plus a growing
    multiple of ``eps * ||H||_2`` -- the standard ``nearestPD`` completion.
    The result is symmetric and ``np.linalg.cholesky`` succeeds on it.

    Parameters
    ----------
    A : array_like
        Square input matrix. Only its symmetric part ``(A + A.T) / 2`` is
        used.

    Returns
    -------
    NDArray
        Symmetric positive definite matrix. Its Frobenius distance from
        Higham's positive semidefinite projection (computed independently by
        clipping the eigenvalues of the symmetric part at zero) was at most
        ``29 * eps * ||A||_F`` over 3882 random rank-deficient, singular,
        indefinite and nonsymmetric matrices of size 1 to 30 with entries
        scaled by 1e-12 to 1e12.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.core.array_utils import nearest_positive_definite
    >>> A = np.array([[1.0, 1.0], [1.0, 1.0]])  # singular, PSD but not PD
    >>> L = np.linalg.cholesky(nearest_positive_definite(A))  # succeeds
    >>> bool(np.all(np.diag(L) > 0))
    True

    Notes
    -----
    Higham's projection alone is only semidefinite: for a singular or
    indefinite input it has eigenvalues at zero, which rounding leaves on
    either side of it. This function used to return that projection with a
    one-shot shift applied only when the smallest computed eigenvalue was
    negative, so ``[[1, 1], [1, 1]]`` came back with smallest eigenvalue
    ``5.6e-17`` and ``np.linalg.cholesky`` failed on it.

    The result is positive definite in the Cholesky sense, which keeps it
    within rounding of Higham's projection. :func:`is_positive_definite`
    demands a margin of ``tol * max|lambda|`` (default 1e-10) and returns
    False for this function's output on singular input such as
    ``[[1, 1], [1, 1]]``; ``is_positive_definite(..., tol=0)`` returns True.

    References
    ----------
    .. [1] N. J. Higham, "Computing a nearest symmetric positive semidefinite
       matrix," Linear Algebra Appl., vol. 103, pp. 103-118, 1988.
    """
    A = np.asarray(A, dtype=np.float64)
    B = (A + A.T) / 2
    _, s, Vt = np.linalg.svd(B)
    H = Vt.T @ np.diag(s) @ Vt
    A_pd = (B + H) / 2
    A_pd = (A_pd + A_pd.T) / 2

    spacing = np.spacing(np.linalg.norm(A_pd, 2))
    identity = np.eye(A_pd.shape[0])
    k = 1
    while True:
        try:
            np.linalg.cholesky(A_pd)
            return A_pd
        except np.linalg.LinAlgError:
            min_eig = np.min(np.linalg.eigvalsh(A_pd))
            A_pd = A_pd + identity * (-min_eig * k**2 + spacing)
            k += 1


def safe_cholesky(
    A: ArrayLike,
    max_attempts: int = 10,
) -> NDArray[np.floating[Any]]:
    """
    Compute Cholesky decomposition with fallback for near-singular matrices.

    If standard Cholesky fails, attempts to find nearest positive definite matrix.

    Parameters
    ----------
    A : array_like
        Positive definite matrix.
    max_attempts : int, optional
        Maximum regularization attempts. Default is 10.

    Returns
    -------
    NDArray
        Lower triangular Cholesky factor L such that A = L @ L.T

    Raises
    ------
    np.linalg.LinAlgError
        If Cholesky decomposition fails after all attempts.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.core.array_utils import safe_cholesky
    >>> A = np.array([[4, 2], [2, 3]])  # PD matrix
    >>> L = safe_cholesky(A)
    >>> np.allclose(L @ L.T, A)
    True
    """
    A = np.asarray(A, dtype=np.float64)

    # Ensure symmetry
    A = (A + A.T) / 2

    for attempt in range(max_attempts):
        try:
            return np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            if attempt == max_attempts - 1:
                raise
            # Add small diagonal perturbation
            jitter = 10 ** (attempt - 6) * np.trace(A) / A.shape[0]
            A = A + jitter * np.eye(A.shape[0])

    raise np.linalg.LinAlgError("Cholesky decomposition failed")
