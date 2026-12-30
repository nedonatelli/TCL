"""
Information filter implementations.

The information filter is an alternative formulation of the Kalman filter
that uses the information matrix Y = P^{-1} and information vector y = Y @ x
instead of the state covariance P and state x.

Advantages
----------

- Update step is additive (easy to incorporate multiple measurements)
- Natural initialization for unknown initial state (Y = 0)
- Multi-sensor fusion is simpler
- Better for some numerical conditioning

This module provides
--------------------

- Information filter (standard form)
- Square-Root Information Filter (SRIF) -- the name notwithstanding, only
  ``srif_update`` propagates the square root directly via QR/Householder
  transformations; ``srif_predict`` (and therefore ``srif_filter``) routes
  through explicit matrix inversions and does not deliver the square-root
  conditioning the SRIF name implies (see ``srif_predict`` Notes, gh-25)
"""

import warnings
from collections.abc import Callable
from typing import NamedTuple, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.dynamic_estimation.kalman.linear import (
    information_filter_predict,
    information_filter_update,
)
from pytcl.dynamic_estimation.kalman.matrix_utils import (
    _EIG_FLOOR_REL,
    _EIG_NEGATIVE_REL_TOL,
)

# P_pred is treated as numerically singular when its smallest singular value
# is at or below n * eps of its largest (numpy.linalg.matrix_rank's default).
# Measured worst-case s_min/s_max on exactly rank-deficient PSD matrices
# (20000 trials, n=2..8) was 0.93 eps, so this is 2.1x above SVD roundoff at
# n=2 and grows with n; conditioning below 1/(n eps) (4.5e15 at n=2) passes.
_EPS = float(np.finfo(np.float64).eps)


def _state_from_singular_information(
    v: NDArray[np.floating], Y: NDArray[np.floating]
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """State and covariance from an information pair ``(v, Y)``, ``Y`` singular.

    The CONTRIBUTING unidentifiable-covariance convention: ``inf`` variance on
    the state components the information does not identify, NaN on their
    cross terms, the identified block intact. The state is the minimum-norm
    solution of ``Y x = v``.
    """
    from pytcl.static_estimation.maximum_likelihood import (
        _covariance_from_information,
    )

    P, _ = _covariance_from_information(Y, len(Y) * _EPS)
    return np.linalg.pinv(Y) @ v, P


def _warn_unidentified(func: str, steps: list[int]) -> None:
    if steps:
        warnings.warn(
            f"{func}: the information matrix is singular at {len(steps)} "
            f"step(s) (first: {steps[0]}); x_filt there is the minimum-norm "
            "estimate and P_filt has inf variance on the unidentified state "
            "components and NaN on their cross terms",
            RuntimeWarning,
            stacklevel=3,
        )


class InformationState(NamedTuple):
    """State in information form.

    Attributes
    ----------
    y : ndarray
        Information vector (Y @ x).
    Y : ndarray
        Information matrix (P^{-1}).
    """

    y: NDArray[np.floating]
    Y: NDArray[np.floating]


class InformationFilterResult(NamedTuple):
    """Result of running an information filter.

    Attributes
    ----------
    y_filt : list of ndarray
        Filtered information vectors at each time step.
    Y_filt : list of ndarray
        Filtered information matrices at each time step.
    x_filt : list of ndarray
        Filtered state estimates (converted from information form).
    P_filt : list of ndarray
        Filtered covariances (converted from information form).
    """

    y_filt: list[NDArray[np.floating]]
    Y_filt: list[NDArray[np.floating]]
    x_filt: list[NDArray[np.floating]]
    P_filt: list[NDArray[np.floating]]


class SRIFState(NamedTuple):
    """State for Square-Root Information Filter.

    Attributes
    ----------
    r : ndarray
        Information vector (R @ x where Y = R.T @ R).
    R : ndarray
        Upper triangular square root of information matrix (Y = R.T @ R).
    """

    r: NDArray[np.floating]
    R: NDArray[np.floating]


class SRIFResult(NamedTuple):
    """Result of Square-Root Information Filter.

    Attributes
    ----------
    r_filt : list of ndarray
        Filtered information vectors.
    R_filt : list of ndarray
        Filtered square-root information matrices.
    x_filt : list of ndarray
        Filtered state estimates.
    P_filt : list of ndarray
        Filtered covariances.
    """

    r_filt: list[NDArray[np.floating]]
    R_filt: list[NDArray[np.floating]]
    x_filt: list[NDArray[np.floating]]
    P_filt: list[NDArray[np.floating]]


def information_to_state(
    y: ArrayLike,
    Y: ArrayLike,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Convert information form to state form.

    Parameters
    ----------
    y : array_like
        Information vector.
    Y : array_like
        Information matrix.

    Returns
    -------
    x : ndarray
        State estimate.
    P : ndarray
        State covariance.

    Examples
    --------
    >>> import numpy as np
    >>> # Information form: Y = inv(P), y = Y @ x
    >>> x_true = np.array([1.0, 2.0])
    >>> P_true = np.eye(2) * 0.5
    >>> Y = np.linalg.inv(P_true)  # Information matrix
    >>> y = Y @ x_true              # Information vector
    >>> x_recovered, P_recovered = information_to_state(y, Y)
    >>> np.allclose(x_recovered, x_true)
    True
    >>> np.allclose(P_recovered, P_true)
    True
    """
    y = np.asarray(y, dtype=np.float64).flatten()
    Y = np.asarray(Y, dtype=np.float64)

    P = np.linalg.inv(Y)
    x = P @ y

    return x, P


def state_to_information(
    x: ArrayLike,
    P: ArrayLike,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Convert state form to information form.

    Parameters
    ----------
    x : array_like
        State estimate.
    P : array_like
        State covariance.

    Returns
    -------
    y : ndarray
        Information vector.
    Y : ndarray
        Information matrix.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([1.0, 2.0])
    >>> P = np.eye(2) * 0.5  # Covariance
    >>> y, Y = state_to_information(x, P)
    >>> Y  # Should be inv(P) = 2*I
    array([[2., 0.],
           [0., 2.]])
    >>> y  # Should be Y @ x = [2, 4]
    array([2., 4.])
    """
    x = np.asarray(x, dtype=np.float64).flatten()
    P = np.asarray(P, dtype=np.float64)

    Y = np.linalg.inv(P)
    y = Y @ x

    return y, Y


def _information_predict_singular(
    y: NDArray[np.floating],
    Y: NDArray[np.floating],
    F: NDArray[np.floating],
    Q: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Information prediction that inverts neither ``Y`` nor ``Q``.

    Transcribes MATLAB TCL ``infoFilterDiscPred.m:47-58``::

        DInv=F'+PInvPrev/(F)*Q;
        PInvPred=DInv\\PInvPrev/(F);
        PInvPred=(PInvPred+PInvPred')/2;
        yPred=DInv\\yPrev;
    """
    try:
        F_inv = np.linalg.inv(F)
    except np.linalg.LinAlgError as exc:
        # Previously swallowed ("F singular: leave information unchanged"):
        # y and Y came back untouched, a confident prediction of a state the
        # filter never propagated.
        raise np.linalg.LinAlgError(
            "information_filter: state transition matrix F is "
            "singular, so the singular-Y prediction step "
            "(F^-T Y F^-1) cannot be formed. F must be invertible "
            "whenever Y is singular (unknown or partially unknown "
            "state). esrif_predict/esrif_update cannot help here "
            "either -- they also require an invertible F (plus "
            "nonsingular R_prev and s_q). Use the covariance-form "
            "Kalman filter instead (kf_predict/kf_update, which "
            "never inverts F), representing the unknown state with "
            "a large finite initial covariance rather than a "
            "singular Y."
        ) from exc
    Y_F_inv = Y @ F_inv
    D_inv = F.T + Y_F_inv @ Q
    Y_pred = np.linalg.solve(D_inv, Y_F_inv)
    Y_pred = (Y_pred + Y_pred.T) / 2
    y_pred = np.linalg.solve(D_inv, y)
    return y_pred, Y_pred


def information_filter(
    y0: ArrayLike,
    Y0: ArrayLike,
    measurements: list[ArrayLike],
    F: ArrayLike,
    Q: ArrayLike,
    H: ArrayLike,
    R: ArrayLike,
    F_list: Optional[list[ArrayLike]] = None,
    Q_list: Optional[list[ArrayLike]] = None,
    H_list: Optional[list[ArrayLike]] = None,
    R_list: Optional[list[ArrayLike]] = None,
) -> InformationFilterResult:
    """
    Run information filter on a sequence of measurements.

    Parameters
    ----------
    y0 : array_like
        Initial information vector.
    Y0 : array_like
        Initial information matrix.
    measurements : list of array_like
        List of measurements. Use None for missing measurements.
    F : array_like
        State transition matrix.
    Q : array_like
        Process noise covariance.
    H : array_like
        Measurement matrix.
    R : array_like
        Measurement noise covariance.
    F_list : list of array_like, optional
        Time-varying transition matrices.
    Q_list : list of array_like, optional
        Time-varying process noise.
    H_list : list of array_like, optional
        Time-varying measurement matrices.
    R_list : list of array_like, optional
        Time-varying measurement noise.

    Returns
    -------
    result : InformationFilterResult
        Information filter results including both information form
        and state form estimates.

    Warns
    -----
    RuntimeWarning
        Once per call, if the information matrix is singular at any step
        (for example a diffuse ``Y0`` before every state component is
        observed). At those steps ``x_filt`` is the minimum-norm estimate
        and ``P_filt`` has ``inf`` variance on the unidentified components
        and NaN on their cross terms (CONTRIBUTING, unidentifiable
        covariance); v2.12.0 returned ``pinv(Y)``, zero variance there.

    Examples
    --------
    >>> import numpy as np
    >>> # Start with unknown state (zero information)
    >>> n = 2
    >>> y0 = np.zeros(n)
    >>> Y0 = np.zeros((n, n))  # Unknown initial state
    >>> F = np.array([[1, 1], [0, 1]])
    >>> Q = np.eye(2) * 0.1
    >>> H = np.array([[1, 0]])
    >>> R = np.array([[1.0]])
    >>> measurements = [np.array([1.0]), np.array([2.1]), np.array([3.3])]
    >>> result = information_filter(y0, Y0, measurements, F, Q, H, R)
    >>> len(result.x_filt)
    3

    Notes
    -----
    The information filter is particularly useful when:
    - The initial state is completely unknown (set Y0 = 0)
    - Fusing measurements from multiple sensors
    - Measurements arrive from distributed sources

    References
    ----------
    - Mutambara, A.G.O., "Decentralized Estimation and Control for
      Multisensor Systems", CRC Press, 1998.
    """
    y0 = np.asarray(y0, dtype=np.float64).flatten()
    Y0 = np.asarray(Y0, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    n_steps = len(measurements)

    # Storage
    y_filt: list[NDArray[np.floating]] = []
    Y_filt: list[NDArray[np.floating]] = []
    x_filt: list[NDArray[np.floating]] = []
    P_filt: list[NDArray[np.floating]] = []

    y = y0.copy()
    Y = Y0.copy()
    unidentified: list[int] = []

    for k in range(n_steps):
        # Get time-varying matrices
        F_k = np.asarray(F_list[k], dtype=np.float64) if F_list else F
        Q_k = np.asarray(Q_list[k], dtype=np.float64) if Q_list else Q
        H_k = np.asarray(H_list[k], dtype=np.float64) if H_list else H
        R_k = np.asarray(R_list[k], dtype=np.float64) if R_list else R

        if np.linalg.matrix_rank(Y) == Y.shape[0]:
            y, Y = information_filter_predict(y, Y, F_k, Q_k)
        else:
            y, Y = _information_predict_singular(y, Y, F_k, Q_k)

        # Update if measurement available
        z = measurements[k]
        if z is not None:
            z = np.asarray(z, dtype=np.float64).flatten()
            y, Y = information_filter_update(y, Y, z, H_k, R_k)

        y_filt.append(y.copy())
        Y_filt.append(Y.copy())

        # Convert to state form for output
        if np.linalg.matrix_rank(Y) == Y.shape[0]:
            x, P = information_to_state(y, Y)
        else:
            x, P = _state_from_singular_information(y, Y)
            unidentified.append(k)
        x_filt.append(x)
        P_filt.append(P)

    _warn_unidentified("information_filter", unidentified)
    return InformationFilterResult(
        y_filt=y_filt,
        Y_filt=Y_filt,
        x_filt=x_filt,
        P_filt=P_filt,
    )


def _srif_predict_qr(
    r: NDArray[np.floating],
    R: NDArray[np.floating],
    F: NDArray[np.floating],
    Q: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    r"""Square-root information prediction by QR, for a singular ``R``.

    Transcribes MATLAB TCL ``sqrtInfoFilterDiscPred.m`` (``u = 0``,
    ``Gamma = I``)::

        PInvSqrtTilde=PInvSqrtPrev/F;
        A=[inv(SQ),               zeros(QDim,xDim), SQ\u;
           -PInvSqrtTilde*Gamma,  PInvSqrtTilde,    ySqrtPrev];
        [~,T]=qr(A);
        ySqrtPred=T((QDim+1):end,end);
        PInvSqrtPred=T((QDim+1):end,(end-xDim):(end-1));

    It never inverts ``R``, so state components ``R`` says nothing about
    stay unknown. The covariance route this replaces took ``pinv(R' R)``,
    which gives them zero variance: one step with ``R = diag(1, 0)``,
    ``F = I``, ``Q = 0.01 I`` came back claiming the unknown component was
    known to a variance of 0.01.
    """
    n = len(r)
    try:
        F_inv = np.linalg.inv(F)
        SQ = np.linalg.cholesky(Q)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "srif_predict: with a singular square-root information matrix R "
            "(partly unknown state) the prediction needs an invertible F and "
            "a positive definite Q (sqrtInfoFilterDiscPred). Use the "
            "covariance-form Kalman filter for singular dynamics or noise."
        ) from exc
    R_tilde = R @ F_inv
    A = np.block(
        [
            [np.linalg.inv(SQ), np.zeros((n, n)), np.zeros((n, 1))],
            [-R_tilde, R_tilde, r[:, np.newaxis]],
        ]
    )
    T = np.linalg.qr(A, mode="r")
    return T[n:, -1].copy(), T[n:, n : 2 * n].copy()


def srif_predict(
    r: ArrayLike,
    R: ArrayLike,
    F: ArrayLike,
    Q: ArrayLike,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Square-Root Information Filter prediction step.

    Uses QR decomposition to maintain numerical stability.

    Parameters
    ----------
    r : array_like
        Information vector (related to R @ x).
    R : array_like
        Upper triangular square root of information matrix.
    F : array_like
        State transition matrix.
    Q : array_like
        Process noise covariance.

    Returns
    -------
    r_pred : ndarray
        Predicted information vector.
    R_pred : ndarray
        Predicted square root information matrix.

    Examples
    --------
    >>> import numpy as np
    >>> n = 2
    >>> # Initialize with known state
    >>> P0 = np.eye(n)
    >>> R0 = np.linalg.cholesky(np.linalg.inv(P0)).T
    >>> x0 = np.array([1.0, 0.5])
    >>> r0 = R0 @ x0
    >>> # Prediction step
    >>> F = np.array([[1, 1], [0, 1]])
    >>> Q = np.eye(2) * 0.1
    >>> r_pred, R_pred = srif_predict(r0, R0, F, Q)
    >>> r_pred.shape
    (2,)
    >>> R_pred.shape
    (2, 2)

    Notes
    -----
    The prediction step converts to covariance space, propagates there, and
    factorizes back::

        P      = inv(Y)
        P_pred = F P F' + Q
        R_pred = chol(inv(P_pred))

    **This is not the square-root algorithm the name implies.** A true SRIF
    prediction propagates the information square root directly, by QR or
    Householder triangularization of a stacked array, and never forms ``P`` or
    inverts anything -- which is the entire numerical point of the square-root
    formulation. Routing through two explicit inversions gives an
    algebraically correct answer with the conditioning the square-root form
    exists to avoid (gh-25).

    So the result is right; the numerical robustness advertised by "square
    root information filter" is not delivered by this step. For an
    ill-conditioned ``Y`` the ordinary information filter would do no worse.

    A singular ``R`` (a partly unknown state) takes the QR prediction of MATLAB
    ``sqrtInfoFilterDiscPred`` instead, which needs an invertible ``F`` and a
    positive definite ``Q``. v2.12.0 used ``pinv(R' R)`` there, which gives
    the unknown components zero variance: one step with ``R = diag(1, 0)``
    came back claiming component 1 was known to a variance of ``Q[1, 1]``.
    """
    r = np.asarray(r, dtype=np.float64).flatten()
    R = np.asarray(R, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    n = len(r)

    if np.linalg.matrix_rank(R) < n:
        return _srif_predict_qr(r, R, F, Q)

    # Convert to state form
    Y = R.T @ R
    P = np.linalg.inv(Y)
    x = np.linalg.solve(R.T @ R, R.T @ r)

    # Predict in state space
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q

    # An exact-zero singular value is not the only way P_pred is singular:
    # with F = [[1, 1], [0, 1e-18]] the smallest is ~1e-37, inv() succeeds,
    # and R_pred came back with entries ~1e18 and no warning. A genuinely
    # singular P_pred divided by zero in 1/sqrt(s) and returned nan/inf as an
    # ordinary result, which np.linalg.qr tolerates, so srif_update ran to
    # completion and srif_filter failed several steps later with the
    # misleading "SVD did not converge".
    s_pred = np.linalg.svd(P_pred, compute_uv=False)
    if s_pred[-1] <= len(P_pred) * _EPS * s_pred[0]:
        raise np.linalg.LinAlgError(
            "srif_predict: predicted covariance F @ P @ F.T + Q is "
            "singular (smallest singular value is zero or roundoff-sized "
            "relative to the largest); it has no square-root information "
            "form."
        )

    # Convert back to square root information form
    # Y_pred = inv(P_pred), R_pred s.t. R_pred.T @ R_pred = Y_pred
    try:
        Y_pred = np.linalg.inv(P_pred)
        Y_pred = (Y_pred + Y_pred.T) / 2
        R_pred = np.linalg.cholesky(Y_pred).T  # Upper triangular
    except np.linalg.LinAlgError:
        U, s, Vt = np.linalg.svd(P_pred)
        S_sqrt_inv = np.diag(1.0 / np.sqrt(s))
        R_pred = S_sqrt_inv @ Vt

    r_pred = R_pred @ x_pred

    return r_pred, R_pred


def srif_update(
    r: ArrayLike,
    R: ArrayLike,
    z: ArrayLike,
    H: ArrayLike,
    R_meas: ArrayLike,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Square-Root Information Filter update step.

    Uses Householder or Givens rotations for numerical stability.

    Parameters
    ----------
    r : array_like
        Predicted information vector.
    R : array_like
        Predicted square root information matrix.
    z : array_like
        Measurement.
    H : array_like
        Measurement matrix.
    R_meas : array_like
        Measurement noise covariance.

    Returns
    -------
    r_upd : ndarray
        Updated information vector.
    R_upd : ndarray
        Updated square root information matrix.

    Examples
    --------
    >>> import numpy as np
    >>> n = 2
    >>> # Prior in SRIF form
    >>> P_prior = np.eye(n) * 2.0
    >>> R_prior = np.linalg.cholesky(np.linalg.inv(P_prior)).T  # see srif_filter
    >>> x_prior = np.array([1.0, 0.5])
    >>> r_prior = R_prior @ x_prior
    >>> # Measurement update
    >>> z = np.array([1.2])  # Position measurement
    >>> H = np.array([[1, 0]])
    >>> R_meas = np.array([[0.5]])  # Measurement noise covariance
    >>> r_upd, R_upd = srif_update(r_prior, R_prior, z, H, R_meas)
    >>> r_upd.shape
    (2,)
    >>> # Updated information matrix has more information (higher values)
    >>> np.linalg.det(R_upd.T @ R_upd) > np.linalg.det(R_prior.T @ R_prior)
    True

    Raises
    ------
    numpy.linalg.LinAlgError
        If ``R_meas`` has no positive variance (its largest eigenvalue is
        zero or negative), or any variance is negative beyond roundoff (an
        eigenvalue below ``-1e-10`` times the largest-magnitude one). A zero
        variance beside a positive one does not raise; it is floored at
        ``1e-10`` times the largest.

    Notes
    -----
    The update uses QR decomposition to combine the prior information
    with the measurement information while maintaining numerical stability.

    A positive-definite ``R_meas = L L'`` is whitened by ``inv(L)``, as in
    MATLAB TCL's ``sqrtInfoFilterUpdate.m`` (``SR\\H``). A positive
    semi-definite one is whitened from its eigendecomposition, with
    eigenvalues floored at ``1e-10`` times the largest, so the result does
    not depend on the units ``R_meas`` is expressed in. So is one whose
    correlation matrix ``D^-1/2 R_meas D^-1/2`` (``D`` its diagonal) is
    singular at roundoff scale, smallest eigenvalue at most ``m * eps``
    times the largest for ``m`` measurements, on which Cholesky can succeed
    through a roundoff pivot. The test is on the correlation matrix because
    Cholesky's accuracy depends on its conditioning, not on the units: a
    positive-definite ``R_meas`` with standard deviations 1e3 and 1e-6 and
    correlation 0.1 (condition number 1e18) keeps its exact information. A
    diagonal one with positive variances always takes the Cholesky path.
    Only the lower triangle of ``R_meas`` is read, as by
    ``np.linalg.cholesky``.

    v2.11.1 whitened with ``inv(L).T``, which is wrong for a correlated
    ``R_meas`` (corrected earlier in v2.12.0, PR #210).
    """
    r = np.asarray(r, dtype=np.float64).flatten()
    R = np.asarray(R, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64).flatten()
    H = np.asarray(H, dtype=np.float64)
    R_meas = np.asarray(R_meas, dtype=np.float64)

    n = len(r)

    # Get square root of measurement information
    eig = None
    try:
        # R_meas = L L', so inv(L) whitens (sqrtInfoFilterUpdate.m:67-68,
        # SR\H). v2.11.1 used inv(L).T, which carries inv(L' L) instead of
        # inv(R_meas) whenever R_meas is not diagonal.
        R_meas_inv = np.linalg.inv(np.linalg.cholesky(R_meas))
        # Cholesky can succeed on a singular R_meas through a roundoff pivot
        # (s [[1, 1], [1, 1]] at s = 0.1 gave 4e18 of information). Then the
        # whitener is huge: sum(W**2) * trace(R_meas) is at least
        # cond(L L'), so only a near-singular R_meas is examined further.
        # Cholesky's error is relative to sqrt(R_ii R_jj), so singularity at
        # roundoff scale is judged on the correlation matrix, not on R_meas:
        # diag(1e6, 1e-12) with a tiny cross term is well determined. Like
        # cholesky and eigh, only the lower triangle is read; a diagonal
        # R_meas skips the test.
        m = len(R_meas)
        whitened_cond = np.vdot(R_meas_inv, R_meas_inv) * R_meas.trace()
        if not whitened_cond * (2 * (m + 1) ** 2 * _EPS) <= 1.0 and np.any(
            np.tril(R_meas, -1)
        ):
            d = np.sqrt(np.diagonal(R_meas))
            c = np.linalg.eigvalsh(R_meas / np.outer(d, d))
            if c[0] <= m * _EPS * c[-1]:
                eig = np.linalg.eigh(R_meas)
    except np.linalg.LinAlgError:
        eig = np.linalg.eigh(R_meas)
    if eig is not None:
        eigvals, eigvecs = eig
        max_eig = eigvals.max()
        most_neg_eig = eigvals.min()
        if max_eig <= 0 or most_neg_eig < -_EIG_NEGATIVE_REL_TOL * np.max(
            np.abs(eigvals)
        ):
            raise np.linalg.LinAlgError(
                "srif_update: measurement covariance R_meas has no positive "
                "variance, or a variance negative beyond roundoff (most "
                f"negative eigenvalue {most_neg_eig:.6e}, largest "
                f"{max_eig:.6e}); it has no square-root information form."
            )
        eigvals = np.maximum(eigvals, _EIG_FLOOR_REL * max_eig)
        R_meas_inv = np.diag(eigvals**-0.5) @ eigvecs.T

    # Form the information from measurement
    H_bar = R_meas_inv @ H
    z_bar = R_meas_inv @ z

    # Stack for QR decomposition
    # [R   r  ]     [R_upd   r_upd]
    # [H_bar z_bar] -> [0      e    ]
    # where e is the residual

    # Build augmented matrix
    A = np.vstack([R, H_bar])
    b = np.concatenate([r, z_bar])

    # QR decomposition
    Q, R_aug = np.linalg.qr(A, mode="reduced")

    # Extract updated values
    R_upd = R_aug[:n, :n]
    r_upd = Q[:, :n].T @ b

    return r_upd, R_upd


def srif_filter(
    r0: ArrayLike,
    R0: ArrayLike,
    measurements: list[ArrayLike],
    F: ArrayLike,
    Q: ArrayLike,
    H: ArrayLike,
    R_meas: ArrayLike,
) -> SRIFResult:
    """
    Run Square-Root Information Filter on a sequence of measurements.

    The SRIF maintains the square root of the information matrix,
    providing better numerical stability than the standard information
    filter, especially for large or ill-conditioned problems.

    Parameters
    ----------
    r0 : array_like
        Initial information vector (R0 @ x0).
    R0 : array_like
        Initial square root information matrix (upper triangular,
        such that R0.T @ R0 = Y0 = P0^{-1}).

        Build it as ``cholesky(inv(P0)).T``. The natural-looking
        ``inv(cholesky(P0)).T`` is *not* equivalent: it satisfies the identity
        only when ``P0`` is diagonal, and silently gives a different factor for
        any correlated prior (gh-25). Both forms passed the doctests here
        because every example used a diagonal ``P0``.
    measurements : list of array_like
        List of measurements. Use None for missing measurements.
    F : array_like
        State transition matrix.
    Q : array_like
        Process noise covariance.
    H : array_like
        Measurement matrix.
    R_meas : array_like
        Measurement noise covariance.

    Returns
    -------
    result : SRIFResult
        SRIF results including square root information form
        and state form estimates.

    Warns
    -----
    RuntimeWarning
        Once per call, if ``R.T @ R`` is singular at any step; ``x_filt`` and
        ``P_filt`` there follow the same convention as
        :func:`information_filter`.

    Examples
    --------
    >>> import numpy as np
    >>> n = 2
    >>> # Initialize with some prior knowledge
    >>> P0 = np.eye(n) * 10.0
    >>> R0 = np.linalg.cholesky(np.linalg.inv(P0)).T
    >>> x0 = np.array([0.0, 0.0])
    >>> r0 = R0 @ x0
    >>> F = np.array([[1, 1], [0, 1]])
    >>> Q = np.eye(2) * 0.1
    >>> H = np.array([[1, 0]])
    >>> R_meas = np.array([[1.0]])
    >>> measurements = [np.array([1.0]), np.array([2.0])]
    >>> result = srif_filter(r0, R0, measurements, F, Q, H, R_meas)
    >>> len(result.x_filt)
    2

    Notes
    -----
    The SRIF is algebraically equivalent to the standard Kalman filter.
    ``srif_update`` combines prior and measurement information via QR
    decomposition and delivers the square-root conditioning the SRIF name
    implies. ``srif_predict``, however, converts to covariance space,
    propagates there, and re-factorizes -- two explicit matrix inversions
    per step -- so the filter as a whole (predict + update) does **not**
    deliver square-root numerical stability; for an ill-conditioned
    information matrix, the ordinary information filter would do no worse.
    See ``srif_predict`` Notes for the details (gh-25).

    References
    ----------
    - Bierman, G.J., "Factorization Methods for Discrete Sequential
      Estimation", Academic Press, 1977.
    - Kaminski, P.G., Bryson, A.E., and Schmidt, S.F., "Discrete
      Square Root Filtering: A Survey of Current Techniques",
      IEEE Trans. Automatic Control, 1971.
    """
    r0 = np.asarray(r0, dtype=np.float64).flatten()
    R0 = np.asarray(R0, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    R_meas = np.asarray(R_meas, dtype=np.float64)

    n = len(r0)
    n_steps = len(measurements)

    # Storage
    r_filt: list[NDArray[np.floating]] = []
    R_filt: list[NDArray[np.floating]] = []
    x_filt: list[NDArray[np.floating]] = []
    P_filt: list[NDArray[np.floating]] = []

    r = r0.copy()
    R = R0.copy()
    unidentified: list[int] = []

    for k in range(n_steps):
        # Predict
        r, R = srif_predict(r, R, F, Q)

        # Update if measurement available
        z = measurements[k]
        if z is not None:
            z = np.asarray(z, dtype=np.float64).flatten()
            r, R = srif_update(r, R, z, H, R_meas)

        r_filt.append(r.copy())
        R_filt.append(R.copy())

        # Convert to state form
        Y = R.T @ R
        if np.linalg.matrix_rank(Y) == n:
            P = np.linalg.inv(Y)
            x = np.linalg.solve(Y, R.T @ r)
        else:
            x, P = _state_from_singular_information(R.T @ r, Y)
            unidentified.append(k)

        x_filt.append(x)
        P_filt.append(P)

    _warn_unidentified("srif_filter", unidentified)
    return SRIFResult(
        r_filt=r_filt,
        R_filt=R_filt,
        x_filt=x_filt,
        P_filt=P_filt,
    )


def fuse_information(
    info_states: list[InformationState],
) -> InformationState:
    """
    Fuse multiple information states.

    This is useful for multi-sensor fusion where each sensor produces
    its own information contribution.

    Parameters
    ----------
    info_states : list of InformationState
        List of information states to fuse.

    Returns
    -------
    fused : InformationState
        Fused information state.

    Examples
    --------
    >>> import numpy as np
    >>> # Two sensors with different measurements
    >>> state1 = InformationState(
    ...     y=np.array([1.0, 0.5]),
    ...     Y=np.array([[0.5, 0], [0, 0.1]])
    ... )
    >>> state2 = InformationState(
    ...     y=np.array([0.8, 0.6]),
    ...     Y=np.array([[0.3, 0], [0, 0.2]])
    ... )
    >>> fused = fuse_information([state1, state2])
    >>> fused.Y[0, 0]  # Should be 0.5 + 0.3 = 0.8
    0.8

    Notes
    -----
    Information fusion is additive:
        Y_fused = Y_1 + Y_2 + ... + Y_n
        y_fused = y_1 + y_2 + ... + y_n

    This is a major advantage of the information form for multi-sensor
    systems - each sensor can independently compute its contribution,
    and fusion is simply addition.
    """
    if not info_states:
        raise ValueError("At least one information state required")

    n = len(info_states[0].y)

    Y_fused = np.zeros((n, n))
    y_fused = np.zeros(n)

    for state in info_states:
        Y_fused += state.Y
        y_fused += state.y

    return InformationState(y=y_fused, Y=Y_fused)


class ESRIFPrediction(NamedTuple):
    """Result of :func:`esrif_predict`.

    Attributes
    ----------
    y_sqrt : ndarray
        Predicted square-root information state (``R_pred @ x_pred``).
    R : ndarray
        Predicted square-root information matrix
        (``P_pred^-1 = R.T @ R`` up to orthogonal factors).
    rw : ndarray
        Process-noise block of the QR factorization, for smoothing.
    rwx : ndarray
        Cross block of the QR factorization, for smoothing.
    """

    y_sqrt: NDArray[np.floating]
    R: NDArray[np.floating]
    rw: NDArray[np.floating]
    rwx: NDArray[np.floating]


class ESRIFUpdateResult(NamedTuple):
    """Result of :func:`esrif_update`.

    Attributes
    ----------
    y_sqrt : ndarray
        Updated square-root information state.
    R : ndarray
        Updated square-root information matrix.
    """

    y_sqrt: NDArray[np.floating]
    R: NDArray[np.floating]


def esrif_predict(
    y_sqrt_prev: ArrayLike,
    R_prev: ArrayLike,
    f: Callable,
    f_jacob: Optional[Callable],
    s_q: ArrayLike,
    u: Optional[ArrayLike] = None,
    gamma: Optional[ArrayLike] = None,
) -> ESRIFPrediction:
    """
    Extended square-root information filter prediction step.

    Parameters
    ----------
    y_sqrt_prev : array_like
        (n,) previous square-root information state.
    R_prev : array_like
        (n, n) previous square-root information matrix.
    f : callable
        Nonlinear state transition ``f(x)``.
    f_jacob : callable or None
        Jacobian of ``f``; None uses a numerical Jacobian.
    s_q : array_like
        (n, n) lower-triangular square root of the process noise
        covariance. Must be nonsingular.
    u : array_like, optional
        (n,) control input. Default zeros.
    gamma : array_like, optional
        (n, n) noise-gain matrix. Default identity.

    Returns
    -------
    result : ESRIFPrediction

    Examples
    --------
    >>> import numpy as np
    >>> F = np.array([[1.0, 0.5], [0.0, 1.0]])
    >>> R0 = np.eye(2)
    >>> x0 = np.array([1.0, -0.4])
    >>> pred = esrif_predict(R0 @ x0, R0, lambda x: F @ x, lambda x: F,
    ...                      0.2 * np.eye(2))
    >>> x_pred = np.linalg.solve(pred.R, pred.y_sqrt)
    >>> np.allclose(x_pred, F @ x0)
    True

    Notes
    -----
    Port of ``ESRIFDiscPred.m`` (the extended square-root information
    filter of Crouse's tracking-basics survey). The square-root
    factors carry the usual QR sign ambiguity: compare
    ``R.T @ R`` and the recovered state, not raw factors.
    """
    y_prev = np.asarray(y_sqrt_prev, dtype=np.float64).ravel()
    R_p = np.asarray(R_prev, dtype=np.float64)
    s_q = np.asarray(s_q, dtype=np.float64)
    x_dim = len(y_prev)
    if u is None:
        u = np.zeros(x_dim)
    else:
        u = np.asarray(u, dtype=np.float64).ravel()
    if gamma is None:
        gamma = np.eye(x_dim)
    else:
        gamma = np.asarray(gamma, dtype=np.float64)

    x_prev = np.linalg.solve(R_p, y_prev)

    if f_jacob is None:
        from pytcl.dynamic_estimation.kalman.extended import numerical_jacobian

        F = numerical_jacobian(f, x_prev)
    else:
        F = np.asarray(f_jacob(x_prev), dtype=np.float64)

    # PInvSqrtPrev / F in MATLAB.
    r_tilde = np.linalg.solve(F.T, R_p.T).T

    s_q_inv = np.linalg.inv(s_q)
    A = np.block(
        [
            [s_q_inv, np.zeros((x_dim, x_dim)), np.linalg.solve(s_q, u)[:, np.newaxis]],
            [-r_tilde @ gamma, r_tilde, y_prev[:, np.newaxis]],
        ]
    )
    T = np.linalg.qr(A, mode="r")

    R_pred = T[x_dim:, x_dim:-1]
    y_pred = R_pred @ f(x_prev)
    rw = T[:x_dim, :x_dim]
    rwx = T[:x_dim, x_dim:-1]
    return ESRIFPrediction(y_pred, R_pred, rw, rwx)


def esrif_update(
    y_sqrt_pred: ArrayLike,
    R_pred: ArrayLike,
    z: ArrayLike,
    s_r: ArrayLike,
    h: Callable,
    h_jacob: Optional[Callable] = None,
    innov_trans: Optional[Callable] = None,
) -> ESRIFUpdateResult:
    """
    Extended square-root information filter measurement update.

    Parameters
    ----------
    y_sqrt_pred : array_like
        (n,) predicted square-root information state.
    R_pred : array_like
        (n, n) predicted square-root information matrix.
    z : array_like
        (m,) measurement.
    s_r : array_like
        (m, m) lower-triangular square root of the measurement noise
        covariance. Must be nonsingular.
    h : callable
        Nonlinear measurement function ``h(x)``.
    h_jacob : callable, optional
        Jacobian of ``h``; None uses a numerical Jacobian. (The MATLAB
        original's default references an undefined variable and
        crashes; fixed here.)
    innov_trans : callable, optional
        Difference function for the innovation (wraps circular
        components). Default plain subtraction.

    Returns
    -------
    result : ESRIFUpdateResult

    Examples
    --------
    >>> import numpy as np
    >>> R0 = np.eye(2)
    >>> x0 = np.array([1.0, -0.4])
    >>> H = np.array([[1.0, 0.0]])
    >>> upd = esrif_update(R0 @ x0, R0, np.array([1.3]), np.eye(1) * 0.5,
    ...                    lambda x: H @ x, lambda x: H)
    >>> x_up = np.linalg.solve(upd.R, upd.y_sqrt)
    >>> bool(1.0 < x_up[0] < 1.3)
    True

    Notes
    -----
    Port of ``ESRIFUpdate.m``, with its default-Jacobian bug fixed and
    documented (the original builds the fallback with ``zDim`` before
    any such variable exists, so omitting ``HJacob`` crashes; here the
    measurement length is used).
    """
    y_pred = np.asarray(y_sqrt_pred, dtype=np.float64).ravel()
    R_p = np.asarray(R_pred, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64).ravel()
    s_r = np.asarray(s_r, dtype=np.float64)
    x_dim = len(y_pred)

    if innov_trans is None:
        innov_trans = lambda a, b: a - b  # noqa: E731

    x_pred = np.linalg.solve(R_p, y_pred)

    if h_jacob is None:
        from pytcl.dynamic_estimation.kalman.extended import numerical_jacobian

        H = numerical_jacobian(h, x_pred)
    else:
        H = np.asarray(h_jacob(x_pred), dtype=np.float64)
    H = np.atleast_2d(H)

    z_adj = H @ x_pred + innov_trans(z, np.atleast_1d(h(x_pred)))

    A = np.block(
        [
            [R_p, y_pred[:, np.newaxis]],
            [np.linalg.solve(s_r, H), np.linalg.solve(s_r, z_adj)[:, np.newaxis]],
        ]
    )
    T = np.linalg.qr(A, mode="r")
    R_up = T[:x_dim, :x_dim]
    y_up = T[:x_dim, x_dim]
    return ESRIFUpdateResult(y_up, R_up)


__all__ = [
    "InformationState",
    "InformationFilterResult",
    "SRIFState",
    "SRIFResult",
    "information_to_state",
    "state_to_information",
    "information_filter",
    "ESRIFPrediction",
    "ESRIFUpdateResult",
    "esrif_predict",
    "esrif_update",
    "srif_predict",
    "srif_update",
    "srif_filter",
    "fuse_information",
]
