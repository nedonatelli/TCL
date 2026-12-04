"""
Interacting Multiple Model (IMM) estimator.

The IMM estimator handles targets with multiple possible motion modes
(e.g., constant velocity, coordinated turn, acceleration) by maintaining
a bank of filters and mixing their outputs based on mode probabilities.

The IMM algorithm consists of four steps:
1. Mode probability mixing (interaction)
2. Mode-matched filtering (prediction/update per mode)
3. Mode probability update
4. Output combination

Ordering relative to the MATLAB TCL
------------------------------------
This module follows the textbook cycle (Bar-Shalom, Li and Kirubarajan,
Ch. 11.6.6): :func:`imm_predict` mixes the previous posteriors and *then*
propagates each mode. MATLAB's ``multipleModelPred`` / ``multipleModelUpdate``
pair deliberately does the opposite -- every mode is propagated from its own
unmixed posterior and the mixing is applied to the *predicted* states inside
the update ("model swaps only occur at the measurement update"). The two are
not numerically equivalent: the mixed covariance carries ``Q_j`` here versus
``sum_i mu_ij Q_i`` in MATLAB. On MATLAB's ``demoMultipleModelFiltering``
two-model scenario the merged position differs by up to 32 m and a mode
probability by up to 0.27 between the two orderings, with essentially equal
RMS error against truth. To reproduce MATLAB's sequence exactly, compose the
primitives in its order: :func:`~pytcl.dynamic_estimation.kalman.linear.kf_predict`
per mode, :func:`compute_mixing_probabilities` + :func:`mix_states`, then
:func:`~pytcl.dynamic_estimation.kalman.linear.kf_update` per mode and
:func:`combine_estimates` (verified to 1e-11 against MATLAB), or use
:func:`multiple_model_pred` / :func:`multiple_model_update`, the direct ports
of the MATLAB pair. Those also provide the AMM, GPB1 and GPB2 estimators and
mix models of unequal state dimension.
"""

import warnings
from typing import Any, List, NamedTuple, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.core.exceptions import ConfigurationError
from pytcl.dynamic_estimation.configs import IMMConfig
from pytcl.dynamic_estimation.kalman.linear import kf_predict, kf_update


class IMMState(NamedTuple):
    """State of an IMM estimator.

    Attributes
    ----------
    x : ndarray
        Combined state estimate, shape (n,).
    P : ndarray
        Combined state covariance, shape (n, n).
    mode_states : list of ndarray
        State estimates for each mode, each shape (n,).
    mode_covs : list of ndarray
        Covariances for each mode, each shape (n, n).
    mode_probs : ndarray
        Mode probabilities, shape (r,) where r is number of modes.
    """

    x: NDArray[np.floating]
    P: NDArray[np.floating]
    mode_states: List[NDArray[np.floating]]
    mode_covs: List[NDArray[np.floating]]
    mode_probs: NDArray[np.floating]


class IMMPrediction(NamedTuple):
    """Result of IMM prediction step.

    Attributes
    ----------
    x : ndarray
        Combined predicted state estimate.
    P : ndarray
        Combined predicted state covariance.
    mode_states : list of ndarray
        Predicted state estimates for each mode.
    mode_covs : list of ndarray
        Predicted covariances for each mode.
    mode_probs : ndarray
        PREDICTED mode probabilities, ``Pi.T @ mode_probs`` -- the transition
        matrix has already been applied. (This read "unchanged during
        prediction", which was wrong in the dangerous direction: a caller
        re-applying ``Pi`` would double-predict, and ``imm_update`` relies on
        these being the predicted values.)
    mixing_probs : ndarray
        Mixing probabilities used, shape (r, r).
    """

    x: NDArray[np.floating]
    P: NDArray[np.floating]
    mode_states: List[NDArray[np.floating]]
    mode_covs: List[NDArray[np.floating]]
    mode_probs: NDArray[np.floating]
    mixing_probs: NDArray[np.floating]


class IMMUpdate(NamedTuple):
    """Result of IMM update step.

    Attributes
    ----------
    x : ndarray
        Combined updated state estimate.
    P : ndarray
        Combined updated state covariance.
    mode_states : list of ndarray
        Updated state estimates for each mode.
    mode_covs : list of ndarray
        Updated covariances for each mode.
    mode_probs : ndarray
        Updated mode probabilities.
    mode_likelihoods : ndarray
        Measurement likelihoods for each mode.
    """

    x: NDArray[np.floating]
    P: NDArray[np.floating]
    mode_states: List[NDArray[np.floating]]
    mode_covs: List[NDArray[np.floating]]
    mode_probs: NDArray[np.floating]
    mode_likelihoods: NDArray[np.floating]


def compute_mixing_probabilities(
    mode_probs: ArrayLike,
    transition_matrix: ArrayLike,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """
    Compute mixing probabilities and predicted mode probabilities.

    Parameters
    ----------
    mode_probs : array_like
        Current mode probabilities, shape (r,).
    transition_matrix : array_like
        Mode transition probability matrix, shape (r, r).
        Element [i, j] is P(mode_j at k | mode_i at k-1).

    Returns
    -------
    mixing_probs : ndarray
        Mixing probabilities, shape (r, r).
        Element [i, j] is P(mode_i at k-1 | mode_j at k).
    c_bar : ndarray
        Predicted mode probabilities, shape (r,).
    """
    mode_probs = np.asarray(mode_probs, dtype=np.float64)
    Pi = np.asarray(transition_matrix, dtype=np.float64)
    r = len(mode_probs)

    # Predicted mode probabilities: c_bar[j] = sum_i Pi[i,j] * mu[i]
    c_bar = Pi.T @ mode_probs

    # Mixing probabilities: mu[i|j] = Pi[i,j] * mu[i] / c_bar[j] (vectorized)
    # Compute numerator: Pi[i,j] * mu[i] for all i,j
    numerator = Pi * mode_probs[:, np.newaxis]
    # Divide by c_bar (with safe division for near-zero values)
    safe_c_bar = np.where(c_bar > 1e-15, c_bar, 1.0)
    mixing_probs = numerator / safe_c_bar
    # Set uniform for columns where c_bar was too small
    zero_mask = c_bar <= 1e-15
    if np.any(zero_mask):
        mixing_probs[:, zero_mask] = 1.0 / r

    return mixing_probs, c_bar


def mix_states(
    mode_states: List[NDArray[Any]],
    mode_covs: List[NDArray[Any]],
    mixing_probs: NDArray[Any],
) -> tuple[List[NDArray[Any]], List[NDArray[Any]]]:
    """
    Mix states and covariances for interaction step.

    Parameters
    ----------
    mode_states : list of ndarray
        State estimates for each mode, each shape (n,).
    mode_covs : list of ndarray
        Covariances for each mode, each shape (n, n).
    mixing_probs : ndarray
        Mixing probabilities, shape (r, r).

    Returns
    -------
    mixed_states : list of ndarray
        Mixed state estimates for each mode.
    mixed_covs : list of ndarray
        Mixed covariances for each mode.
    """
    r = len(mode_states)

    # Stack states and covariances for vectorized operations
    states_array = np.array(mode_states)  # shape (r, n)
    covs_array = np.array(mode_covs)  # shape (r, n, n)

    mixed_states = []
    mixed_covs = []

    for j in range(r):
        # Mixed state: x_0j = sum_i mu[i|j] * x_i (vectorized)
        x_mixed = mixing_probs[:, j] @ states_array

        # Mixed covariance: P_0j = sum_i mu[i|j] * (P_i + (x_i - x_0j)(x_i - x_0j)^T)
        # Compute differences for all modes at once
        diffs = states_array - x_mixed  # shape (r, n)
        # Weighted covariances + outer products (vectorized)
        weights = mixing_probs[:, j]
        # Weighted sum of covariances
        P_mixed = np.tensordot(weights, covs_array, axes=([0], [0]))
        # Add weighted outer products: sum_i w_i * outer(diff_i, diff_i)
        weighted_diffs = np.sqrt(weights)[:, np.newaxis] * diffs
        P_mixed += weighted_diffs.T @ weighted_diffs

        mixed_states.append(x_mixed)
        mixed_covs.append(P_mixed)

    return mixed_states, mixed_covs


def combine_estimates(
    mode_states: List[NDArray[Any]],
    mode_covs: List[NDArray[Any]],
    mode_probs: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any]]:
    """
    Combine mode-conditioned estimates into overall estimate.

    Parameters
    ----------
    mode_states : list of ndarray
        State estimates for each mode.
    mode_covs : list of ndarray
        Covariances for each mode.
    mode_probs : ndarray
        Mode probabilities.

    Returns
    -------
    x : ndarray
        Combined state estimate.
    P : ndarray
        Combined covariance.
    """
    # Stack states and covariances for vectorized operations
    states_array = np.array(mode_states)  # shape (r, n)
    covs_array = np.array(mode_covs)  # shape (r, n, n)

    # Combined state: x = sum_j mu_j * x_j (vectorized)
    x = mode_probs @ states_array

    # Combined covariance: P = sum_j mu_j * (P_j + (x_j - x)(x_j - x)^T) (vectorized)
    diffs = states_array - x  # shape (r, n)
    # Weighted sum of covariances
    P = np.tensordot(mode_probs, covs_array, axes=([0], [0]))
    # Add weighted outer products
    weighted_diffs = np.sqrt(mode_probs)[:, np.newaxis] * diffs
    P += weighted_diffs.T @ weighted_diffs

    # Ensure symmetry
    P = (P + P.T) / 2

    return x, P


def imm_predict(
    mode_states: List[ArrayLike],
    mode_covs: List[ArrayLike],
    mode_probs: ArrayLike,
    transition_matrix: ArrayLike,
    F_list: List[ArrayLike],
    Q_list: List[ArrayLike],
) -> IMMPrediction:
    """
    IMM prediction step.

    Performs:
    1. Compute mixing probabilities
    2. Mix states and covariances
    3. Mode-matched prediction for each filter

    Parameters
    ----------
    mode_states : list of array_like
        Current state estimates for each mode, each shape (n,).
    mode_covs : list of array_like
        Current covariances for each mode, each shape (n, n).
    mode_probs : array_like
        Current mode probabilities, shape (r,).
    transition_matrix : array_like
        Mode transition probability matrix, shape (r, r).
    F_list : list of array_like
        State transition matrices for each mode.
    Q_list : list of array_like
        Process noise covariances for each mode.

    Returns
    -------
    result : IMMPrediction
        Predicted states, covariances, and mode probabilities.

    Notes
    -----
    Mixes first, then predicts (textbook order). MATLAB's
    ``multipleModelPred`` predicts unmixed and leaves the mixing to
    ``multipleModelUpdate``; see the module docstring for why the results
    differ and how to reproduce MATLAB's sequence.

    Examples
    --------
    >>> import numpy as np
    >>> # Two modes: constant velocity and coordinated turn
    >>> x1 = np.array([0., 1., 0., 0.])  # Mode 1 state
    >>> x2 = np.array([0., 1., 0., 0.])  # Mode 2 state
    >>> P1 = np.eye(4) * 0.1
    >>> P2 = np.eye(4) * 0.1
    >>> mu = np.array([0.9, 0.1])  # Mostly CV
    >>> Pi = np.array([[0.95, 0.05], [0.05, 0.95]])  # Transition matrix
    >>> F1 = np.eye(4)  # CV transition
    >>> F2 = np.eye(4)  # CT transition
    >>> Q1 = np.eye(4) * 0.01
    >>> Q2 = np.eye(4) * 0.01
    >>> pred = imm_predict([x1, x2], [P1, P2], mu, Pi, [F1, F2], [Q1, Q2])
    """
    # Convert inputs
    mode_states = [np.asarray(x, dtype=np.float64).flatten() for x in mode_states]
    mode_covs = [np.asarray(P, dtype=np.float64) for P in mode_covs]
    mode_probs = np.asarray(mode_probs, dtype=np.float64)
    transition_matrix = np.asarray(transition_matrix, dtype=np.float64)
    F_list = [np.asarray(F, dtype=np.float64) for F in F_list]
    Q_list = [np.asarray(Q, dtype=np.float64) for Q in Q_list]

    r = len(mode_states)

    # Step 1: Compute mixing probabilities
    mixing_probs, c_bar = compute_mixing_probabilities(mode_probs, transition_matrix)

    # Step 2: Mix states and covariances
    mixed_states, mixed_covs = mix_states(mode_states, mode_covs, mixing_probs)

    # Step 3: Mode-matched prediction
    pred_states = []
    pred_covs = []

    for j in range(r):
        pred = kf_predict(mixed_states[j], mixed_covs[j], F_list[j], Q_list[j])
        pred_states.append(pred.x)
        pred_covs.append(pred.P)

    # Step 4: Combine estimates
    x_combined, P_combined = combine_estimates(pred_states, pred_covs, c_bar)

    return IMMPrediction(
        x=x_combined,
        P=P_combined,
        mode_states=pred_states,
        mode_covs=pred_covs,
        mode_probs=c_bar,
        mixing_probs=mixing_probs,
    )


def imm_update(
    mode_states: List[ArrayLike],
    mode_covs: List[ArrayLike],
    mode_probs: ArrayLike,
    z: ArrayLike,
    H_list: List[ArrayLike],
    R_list: List[ArrayLike],
) -> IMMUpdate:
    """
    IMM update step.

    Performs:
    1. Mode-matched measurement update for each filter
    2. Mode probability update using measurement likelihoods
    3. Output combination

    Parameters
    ----------
    mode_states : list of array_like
        Predicted state estimates for each mode.
    mode_covs : list of array_like
        Predicted covariances for each mode.
    mode_probs : array_like
        Predicted mode probabilities.
    z : array_like
        Measurement.
    H_list : list of array_like
        Measurement matrices for each mode.
    R_list : list of array_like
        Measurement noise covariances for each mode.

    Returns
    -------
    result : IMMUpdate
        Updated states, covariances, and mode probabilities.

    Examples
    --------
    >>> import numpy as np
    >>> # After prediction
    >>> x1 = np.array([1., 1., 0., 0.])
    >>> x2 = np.array([1., 1., 0., 0.])
    >>> P1 = np.eye(4) * 0.2
    >>> P2 = np.eye(4) * 0.2
    >>> mu = np.array([0.9, 0.1])
    >>> z = np.array([1.1, 0.1])  # Position measurement
    >>> H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
    >>> R = np.eye(2) * 0.1
    >>> upd = imm_update([x1, x2], [P1, P2], mu, z, [H, H], [R, R])
    """
    # Convert inputs
    mode_states = [np.asarray(x, dtype=np.float64).flatten() for x in mode_states]
    mode_covs = [np.asarray(P, dtype=np.float64) for P in mode_covs]
    mode_probs = np.asarray(mode_probs, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64).flatten()
    H_list = [np.asarray(H, dtype=np.float64) for H in H_list]
    R_list = [np.asarray(R, dtype=np.float64) for R in R_list]

    r = len(mode_states)

    # Step 1: Mode-matched update
    upd_states = []
    upd_covs = []
    likelihoods = np.zeros(r)

    for j in range(r):
        upd = kf_update(mode_states[j], mode_covs[j], z, H_list[j], R_list[j])
        upd_states.append(upd.x)
        upd_covs.append(upd.P)
        likelihoods[j] = upd.likelihood

    # Step 2: Mode probability update
    # mu_j = c_j * Lambda_j / sum_i(c_i * Lambda_i)
    weighted_likelihoods = mode_probs * likelihoods
    total_likelihood = np.sum(weighted_likelihoods)

    if total_likelihood > 1e-300:
        upd_probs = weighted_likelihoods / total_likelihood
    else:
        # Since v2.11, kf_update itself warns and zeros the likelihood on
        # a non-PD innovation covariance, so an all-zero weighted sum
        # here is now the expected symptom of a numerical failure
        # upstream, not merely an implausible measurement or a zero
        # prior -- make it audible instead of silently keeping the prior
        # probabilities.
        warnings.warn(
            "imm_update: the prior-weighted likelihood sum (mode_probs @ "
            "likelihoods) is at or below 1e-300 (effectively underflowed "
            "to zero); mode probabilities are unchanged from the prior. "
            "Most often this is plain likelihood underflow "
            "(exp(-mahalanobis_sq / 2) hitting zero in float64) from a "
            "large miss distance or a lost track -- expected behavior for "
            "a bad enough miss, not necessarily an upstream fault. It can "
            "also mean a non-PD innovation covariance upstream zeroed a "
            "mode's own likelihood (check kf_update's own warning, if one "
            "fired), or that the mode(s) with nonzero likelihood "
            "currently have zero prior probability. Check the miss "
            "distance, R, the mode covariances' conditioning, and "
            "mode_probs.",
            RuntimeWarning,
            stacklevel=2,
        )
        upd_probs = mode_probs.copy()

    # Normalize to ensure sum = 1
    upd_probs = upd_probs / np.sum(upd_probs)

    # Step 3: Combine estimates
    x_combined, P_combined = combine_estimates(upd_states, upd_covs, upd_probs)

    return IMMUpdate(
        x=x_combined,
        P=P_combined,
        mode_states=upd_states,
        mode_covs=upd_covs,
        mode_probs=upd_probs,
        mode_likelihoods=likelihoods,
    )


def imm_predict_update(
    mode_states: List[ArrayLike],
    mode_covs: List[ArrayLike],
    mode_probs: ArrayLike,
    transition_matrix: ArrayLike,
    z: ArrayLike,
    F_list: List[ArrayLike],
    Q_list: List[ArrayLike],
    H_list: List[ArrayLike],
    R_list: List[ArrayLike],
) -> IMMUpdate:
    """
    Combined IMM prediction and update step.

    Parameters
    ----------
    mode_states : list of array_like
        Current state estimates for each mode.
    mode_covs : list of array_like
        Current covariances for each mode.
    mode_probs : array_like
        Current mode probabilities.
    transition_matrix : array_like
        Mode transition probability matrix.
    z : array_like
        Measurement.
    F_list : list of array_like
        State transition matrices for each mode.
    Q_list : list of array_like
        Process noise covariances for each mode.
    H_list : list of array_like
        Measurement matrices for each mode.
    R_list : list of array_like
        Measurement noise covariances for each mode.

    Returns
    -------
    result : IMMUpdate
        Updated states, covariances, and mode probabilities.

    Examples
    --------
    Track a target with 2 motion modes (CV and CA):

    >>> import numpy as np
    >>> # Two modes: constant velocity and constant acceleration
    >>> states = [np.array([0, 1, 0, 1]), np.array([0, 1, 0, 1])]
    >>> covs = [np.eye(4) * 0.1, np.eye(4) * 0.1]
    >>> probs = np.array([0.9, 0.1])  # likely CV mode
    >>> # Mode transition matrix (90% stay, 10% switch)
    >>> trans = np.array([[0.9, 0.1], [0.1, 0.9]])
    >>> # Dynamics and measurement matrices for each mode
    >>> F_cv = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
    >>> F_ca = F_cv.copy()  # simplified
    >>> H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
    >>> Q = np.eye(4) * 0.01
    >>> R = np.eye(2) * 0.1
    >>> z = np.array([1.0, 1.0])
    >>> result = imm_predict_update(states, covs, probs, trans, z,
    ...                             [F_cv, F_ca], [Q, Q], [H, H], [R, R])
    >>> len(result.mode_probs)
    2

    See Also
    --------
    imm_predict : IMM prediction step only.
    imm_update : IMM update step only.
    IMMEstimator : Object-oriented interface.
    """
    pred = imm_predict(
        mode_states, mode_covs, mode_probs, transition_matrix, F_list, Q_list
    )
    return imm_update(
        pred.mode_states, pred.mode_covs, pred.mode_probs, z, H_list, R_list
    )


class IMMEstimator:
    """
    Interacting Multiple Model (IMM) estimator class.

    Provides an object-oriented interface for IMM filtering with
    automatic state management.

    Parameters
    ----------
    n_modes : int
        Number of motion modes.
    state_dim : int
        Dimension of state vector.
    transition_matrix : array_like
        Mode transition probability matrix, shape (n_modes, n_modes).
    initial_mode_probs : array_like, optional
        Initial mode probabilities. Default is uniform.

    Attributes
    ----------
    mode_states : list of ndarray
        Current state estimates for each mode.
    mode_covs : list of ndarray
        Current covariances for each mode.
    mode_probs : ndarray
        Current mode probabilities.
    x : ndarray
        Combined state estimate.
    P : ndarray
        Combined covariance.

    Examples
    --------
    >>> import numpy as np
    >>> # 2-mode IMM (CV and CT) for 4D state [x, vx, y, vy]
    >>> Pi = np.array([[0.95, 0.05], [0.05, 0.95]])
    >>> imm = IMMEstimator(n_modes=2, state_dim=4, transition_matrix=Pi)
    >>> # Initialize
    >>> x0 = np.array([0., 1., 0., 0.])
    >>> P0 = np.eye(4) * 0.1
    >>> imm.initialize(x0, P0)
    >>> # Set models
    >>> F1 = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
    >>> Q1 = np.eye(4) * 0.01
    >>> imm.set_mode_model(0, F1, Q1)
    >>> imm.set_mode_model(1, F1, Q1)  # Same F for simplicity
    """

    def __init__(
        self,
        n_modes: Optional[int] = None,
        state_dim: Optional[int] = None,
        transition_matrix: Optional[ArrayLike] = None,
        initial_mode_probs: Optional[ArrayLike] = None,
        *,
        config: Optional[IMMConfig] = None,
    ):
        if config is not None:
            if any(
                v is not None
                for v in (n_modes, state_dim, transition_matrix, initial_mode_probs)
            ):
                raise ConfigurationError(
                    "pass either config= or individual arguments, not both"
                )
            n_modes = config.n_modes
            state_dim = config.state_dim
            transition_matrix = config.transition_matrix
            initial_mode_probs = config.initial_mode_probs
        if n_modes is None or state_dim is None or transition_matrix is None:
            raise ConfigurationError(
                "n_modes, state_dim and transition_matrix are required"
            )
        self.n_modes = n_modes
        self.state_dim = state_dim
        self.transition_matrix = np.asarray(transition_matrix, dtype=np.float64)

        if initial_mode_probs is None:
            self.mode_probs = np.ones(n_modes) / n_modes
        else:
            self.mode_probs = np.asarray(initial_mode_probs, dtype=np.float64)

        # Initialize mode-conditioned estimates
        self.mode_states = [np.zeros(state_dim) for _ in range(n_modes)]
        self.mode_covs = [np.eye(state_dim) for _ in range(n_modes)]

        # Mode-specific models (must be set by user)
        self.F_list: List[NDArray[Any]] = [np.eye(state_dim) for _ in range(n_modes)]
        self.Q_list: List[NDArray[Any]] = [np.eye(state_dim) for _ in range(n_modes)]
        self.H_list: List[NDArray[Any]] = []
        self.R_list: List[NDArray[Any]] = []

        # Combined estimates
        self.x = np.zeros(state_dim)
        self.P = np.eye(state_dim)

    def initialize(
        self,
        x: ArrayLike,
        P: ArrayLike,
        mode_probs: Optional[ArrayLike] = None,
    ) -> None:
        """
        Initialize all modes with the same state.

        Parameters
        ----------
        x : array_like
            Initial state estimate.
        P : array_like
            Initial covariance.
        mode_probs : array_like, optional
            Initial mode probabilities.
        """
        x = np.asarray(x, dtype=np.float64).flatten()
        P = np.asarray(P, dtype=np.float64)

        for j in range(self.n_modes):
            self.mode_states[j] = x.copy()
            self.mode_covs[j] = P.copy()

        if mode_probs is not None:
            self.mode_probs = np.asarray(mode_probs, dtype=np.float64)

        self.x = x.copy()
        self.P = P.copy()

    def set_mode_model(
        self,
        mode_idx: int,
        F: ArrayLike,
        Q: ArrayLike,
    ) -> None:
        """
        Set the dynamic model for a specific mode.

        Parameters
        ----------
        mode_idx : int
            Mode index.
        F : array_like
            State transition matrix.
        Q : array_like
            Process noise covariance.
        """
        self.F_list[mode_idx] = np.asarray(F, dtype=np.float64)
        self.Q_list[mode_idx] = np.asarray(Q, dtype=np.float64)

    def set_measurement_model(
        self,
        H: ArrayLike,
        R: ArrayLike,
        mode_specific: bool = False,
    ) -> None:
        """
        Set the measurement model.

        Parameters
        ----------
        H : array_like or list of array_like
            Measurement matrix. If mode_specific=True, should be a list.
        R : array_like or list of array_like
            Measurement noise covariance. If mode_specific=True, should be a list.
        mode_specific : bool
            If True, H and R are lists with different models per mode.
        """
        if mode_specific:
            self.H_list = [
                np.asarray(h, dtype=np.float64)
                for h in H  # ty: ignore[not-iterable]
            ]
            self.R_list = [
                np.asarray(r, dtype=np.float64)
                for r in R  # ty: ignore[not-iterable]
            ]
        else:
            H = np.asarray(H, dtype=np.float64)
            R = np.asarray(R, dtype=np.float64)
            self.H_list = [H for _ in range(self.n_modes)]
            self.R_list = [R for _ in range(self.n_modes)]

    def predict(self) -> IMMPrediction:
        """
        Perform IMM prediction step.

        Returns
        -------
        result : IMMPrediction
            Prediction result.
        """
        result = imm_predict(
            self.mode_states,
            self.mode_covs,
            self.mode_probs,
            self.transition_matrix,
            self.F_list,
            self.Q_list,
        )

        # Update internal state
        self.mode_states = result.mode_states
        self.mode_covs = result.mode_covs
        self.mode_probs = result.mode_probs
        self.x = result.x
        self.P = result.P

        return result

    def update(self, z: ArrayLike) -> IMMUpdate:
        """
        Perform IMM update step.

        Parameters
        ----------
        z : array_like
            Measurement.

        Returns
        -------
        result : IMMUpdate
            Update result.
        """
        if not self.H_list:
            raise ValueError(
                "Measurement model not set. Call set_measurement_model first."
            )

        result = imm_update(
            self.mode_states,
            self.mode_covs,
            self.mode_probs,
            z,
            self.H_list,
            self.R_list,
        )

        # Update internal state
        self.mode_states = result.mode_states
        self.mode_covs = result.mode_covs
        self.mode_probs = result.mode_probs
        self.x = result.x
        self.P = result.P

        return result

    def predict_update(self, z: ArrayLike) -> IMMUpdate:
        """
        Combined prediction and update.

        Parameters
        ----------
        z : array_like
            Measurement.

        Returns
        -------
        result : IMMUpdate
            Update result.
        """
        self.predict()
        return self.update(z)

    def get_state(self) -> IMMState:
        """
        Get current IMM state.

        Returns
        -------
        state : IMMState
            Current state.
        """
        return IMMState(
            x=self.x.copy(),
            P=self.P.copy(),
            mode_states=[s.copy() for s in self.mode_states],
            mode_covs=[p.copy() for p in self.mode_covs],
            mode_probs=self.mode_probs.copy(),
        )


_MM_ALGORITHMS = ("IMM", "AMM", "GPB1", "GPB2")


class MultipleModelUpdate(NamedTuple):
    """Result of :func:`multiple_model_update`.

    Attributes
    ----------
    x_post : ndarray
        Updated states, ``(x_dim_max, num_models)`` zero-padded columns;
        for GPB1, the single merged state ``(x_dim,)``.
    P_post : ndarray
        Updated covariances, ``(x_dim_max, x_dim_max, num_models)``; for
        GPB1, ``(x_dim, x_dim)``.
    mu_post : ndarray
        Updated model probabilities, ``(num_models,)``.
    x_merged : ndarray
        Merged estimate over the first ``min(num_mix_dims)`` state
        elements, the output one would display.
    P_merged : ndarray
        Covariance of ``x_merged``.
    """

    x_post: NDArray[np.floating]
    P_post: NDArray[np.floating]
    mu_post: NDArray[np.floating]
    x_merged: NDArray[np.floating]
    P_merged: NDArray[np.floating]


def _mm_dims(num_models, x_dim_max, num_state_dims, num_mix_dims):
    if num_state_dims is None:
        num_state_dims = [x_dim_max] * num_models
    num_state_dims = [int(d) for d in np.ravel(num_state_dims)]
    if num_mix_dims is None:
        num_mix_dims = num_state_dims
    num_mix_dims = [int(d) for d in np.ravel(num_mix_dims)]
    return num_state_dims, num_mix_dims


def _mm_algorithm(algorithm):
    if algorithm not in _MM_ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm {algorithm!r}; expected one of {_MM_ALGORITHMS}."
        )


def multiple_model_pred(
    algorithm: str,
    x_set: ArrayLike,
    P_set: ArrayLike,
    trans_funs: List[Any],
    num_state_dims: Optional[ArrayLike] = None,
    num_mix_dims: Optional[ArrayLike] = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Predict a multiple-model state set (IMM, AMM, GPB1 or GPB2).

    Port of MATLAB TCL ``multipleModelPred``. Each model's state is
    propagated by its own transition function; no mixing happens here --
    the IMM mixes the *predicted* states inside
    :func:`multiple_model_update`, as MATLAB does (see the module
    docstring for how that differs from :func:`imm_predict`).

    Parameters
    ----------
    algorithm : {"IMM", "AMM", "GPB1", "GPB2"}
        The multiple-model algorithm; use the same one in the update.
    x_set : array_like
        ``(x_dim_max, num_models)`` states, models with fewer elements
        zero-padded. For GPB1, the single merged state ``(x_dim,)``: all
        GPB1 models share one state space.
    P_set : array_like
        ``(x_dim_max, x_dim_max, num_models)`` covariances, zero-padded;
        for GPB1, ``(x_dim, x_dim)``.
    trans_funs : list of callable
        One per model, ``x_pred, P_pred = f(x, P)`` on that model's
        unpadded state.
    num_state_dims : array_like of int, optional
        Elements in each model's state. Default: all ``x_dim_max``.
    num_mix_dims : array_like of int, optional
        Leading elements of each state that mix across models (GPB2 only
        uses them here). Default: ``num_state_dims``.

    Returns
    -------
    x_pred, P_pred : ndarray
        ``(x_dim_max, num_models)`` and ``(x_dim_max, x_dim_max,
        num_models)``; for GPB2, every transition hypothesis,
        ``(x_dim_max, num_models, num_models)`` and ``(x_dim_max, x_dim_max,
        num_models, num_models)`` indexed ``[..., from_model, to_model]``.

    Notes
    -----
    GPB2 predicts each prior model's state through each model's dynamics.
    When model ``j`` has state elements that model ``i`` lacks (or does not
    mix), they are filled from model ``j``'s own state, with zero cross
    covariance, the unbiased-mixing device of Glass, Blair and
    Bar-Shalom (2013).

    Examples
    --------
    >>> import numpy as np
    >>> F = np.array([[1.0, 1.0], [0.0, 1.0]])
    >>> f = lambda x, P: (F @ x, F @ P @ F.T + 0.01 * np.eye(2))
    >>> x, P = multiple_model_pred(
    ...     "IMM", np.zeros((2, 2)), np.stack([np.eye(2)] * 2, axis=2), [f, f])
    >>> x.shape, P.shape
    ((2, 2), (2, 2, 2))
    """
    _mm_algorithm(algorithm)
    num_models = len(trans_funs)
    x_set = np.array(x_set, dtype=np.float64)
    P_set = np.array(P_set, dtype=np.float64)

    if algorithm == "GPB1":
        x_dim = x_set.shape[0]
        x_pred = np.zeros((x_dim, num_models))
        P_pred = np.zeros((x_dim, x_dim, num_models))
        for k, f in enumerate(trans_funs):
            xk, Pk = f(x_set.copy(), P_set.copy())
            x_pred[:, k] = xk
            P_pred[:, :, k] = Pk
        return x_pred, P_pred

    nsd, nmd = _mm_dims(num_models, x_set.shape[0], num_state_dims, num_mix_dims)

    if algorithm in ("IMM", "AMM"):
        for k, f in enumerate(trans_funs):
            d = nsd[k]
            xk, Pk = f(x_set[:d, k].copy(), P_set[:d, :d, k].copy())
            x_set[:d, k] = xk
            P_set[:d, :d, k] = Pk
        return x_set, P_set

    x_dim_max = x_set.shape[0]
    x_pred = np.zeros((x_dim_max, num_models, num_models))
    P_pred = np.zeros((x_dim_max, x_dim_max, num_models, num_models))
    for out in range(num_models):
        d_out = nsd[out]
        x_out = x_set[:, out]
        P_out = P_set[:, :, out]
        f = trans_funs[out]
        for inp in range(num_models):
            if inp == out:
                x2 = x_out[:d_out].copy()
                P2 = P_out[:d_out, :d_out].copy()
            else:
                m = min(nmd[inp], nmd[out])
                x2 = np.concatenate([x_set[:m, inp], x_out[m:d_out]])
                P2 = np.zeros((d_out, d_out))
                P2[:m, :m] = P_set[:m, :m, inp]
                P2[m:, m:] = P_out[m:d_out, m:d_out]
            xk, Pk = f(x2, P2)
            x_pred[:d_out, inp, out] = xk
            P_pred[:d_out, :d_out, inp, out] = Pk
    return x_pred, P_pred


def _mm_likelihood(innov, S):
    from pytcl.dynamic_estimation.kalman.matrix_utils import _mahalanobis_squared

    innov = np.atleast_1d(np.asarray(innov, dtype=np.float64))
    S = np.atleast_2d(np.asarray(S, dtype=np.float64))
    quad = _mahalanobis_squared(innov[np.newaxis, :], S)[0]
    return np.linalg.det(2 * np.pi * S) ** -0.5 * np.exp(-0.5 * quad)


def _mm_update_models(x_set, P_set, funs, z, R, nsd):
    num_models = x_set.shape[1]
    lik = np.zeros(num_models)
    for k in range(num_models):
        d = nsd[k]
        xk, Pk, innov, S = funs[k](x_set[:d, k].copy(), P_set[:d, :d, k].copy(), z, R)
        x_set[:d, k] = xk
        P_set[:d, :d, k] = Pk
        lik[k] = _mm_likelihood(innov, S)
    return x_set, P_set, lik


def _mm_moments(x, w, P, num_merge_dims):
    # MATLAB calcMixtureMoments with numMergeDims.
    w = np.ravel(w) / np.sum(w)
    xs = x[:num_merge_dims, :]
    mu = np.sum(xs * w, axis=1)
    diff = xs - mu[:, np.newaxis]
    Pm = np.zeros((num_merge_dims, num_merge_dims))
    for k in range(xs.shape[1]):
        Pm = Pm + w[k] * (
            P[:num_merge_dims, :num_merge_dims, k] + np.outer(diff[:, k], diff[:, k])
        )
    return mu, Pm


def _mm_uniform_if_nonfinite(mu):
    if not np.all(np.isfinite(mu)):
        return np.full(mu.shape, 1.0 / mu.size)
    return mu


def _imm_mixing(mu_merge, x_set, P_set, nsd, nmd):
    num_models = x_set.shape[1]
    x_dim_max = x_set.shape[0]
    x_out = np.zeros((x_dim_max, num_models))
    P_out = np.zeros((x_dim_max, x_dim_max, num_models))

    for out in range(num_models):
        x_cur = x_set[:, out]
        d_out, m_out = nsd[out], nmd[out]
        x_out[m_out:d_out, out] = x_cur[m_out:d_out]
        for inp in range(num_models):
            m = min(m_out, nmd[inp])
            x_out[:m_out, out] = x_out[:m_out, out] + mu_merge[
                inp, out
            ] * np.concatenate([x_set[:m, inp], x_cur[m:m_out]])

    for out in range(num_models):
        x_cur = x_set[:, out]
        P_cur = P_set[:, :, out]
        d_out, m_out = nsd[out], nmd[out]
        P_out[m_out:d_out, m_out:d_out, out] = P_cur[m_out:d_out, m_out:d_out]
        # Cross terms scaled by the stay-probability keep P_out positive
        # definite (MATLAB's comment; [1] of multipleModelUpdate).
        P_out[:m_out, m_out:d_out, out] = (
            P_cur[:m_out, m_out:d_out] * mu_merge[out, out]
        )
        P_out[m_out:d_out, :m_out, out] = (
            P_cur[m_out:d_out, :m_out] * mu_merge[out, out]
        )
        x_mix = x_out[:m_out, out].copy()
        for inp in range(num_models):
            m = min(m_out, nmd[inp])
            P_mix = np.zeros((m_out, m_out))
            P_mix[:m, :m] = P_set[:m, :m, inp]
            P_mix[m:, m:] = P_cur[m:m_out, m:m_out]
            diff = np.concatenate([x_set[:m, inp], x_cur[m:m_out]]) - x_mix
            P_out[:m_out, :m_out, out] = P_out[:m_out, :m_out, out] + mu_merge[
                inp, out
            ] * (P_mix + np.outer(diff, diff))
    return x_out, P_out


def multiple_model_update(
    algorithm: str,
    x_pred: ArrayLike,
    P_pred: ArrayLike,
    z: Optional[ArrayLike],
    R: Optional[ArrayLike],
    meas_update_funs: Any,
    mu_prev: ArrayLike,
    transition_matrix: Optional[ArrayLike] = None,
    num_state_dims: Optional[ArrayLike] = None,
    num_mix_dims: Optional[ArrayLike] = None,
) -> MultipleModelUpdate:
    """
    Update a multiple-model state set (IMM, AMM, GPB1 or GPB2).

    Port of MATLAB TCL ``multipleModelUpdate``, the counterpart of
    :func:`multiple_model_pred`. Supports models of unequal state
    dimension for IMM, AMM and GPB2: only the leading ``num_mix_dims``
    elements of each state mix, with the unbiased mixing of Glass, Blair
    and Bar-Shalom (2013), Yuan et al. (2012) and Granstroem, Willett and
    Bar-Shalom (2015).

    Parameters
    ----------
    algorithm : {"IMM", "AMM", "GPB1", "GPB2"}
        IMM (Bar-Shalom, Li and Kirubarajan 11.6.6), AMM (the static
        multiple-model estimator, 11.6.2; no model transitions), GPB1
        (11.6.4; all models share one state space) or GPB2 (11.6.5).
    x_pred, P_pred : array_like
        The prediction from :func:`multiple_model_pred` with the same
        ``algorithm``.
    z : array_like or None
        Measurement. ``None`` for a missed detection: the models are mixed
        (IMM, GPB1, GPB2) but not updated.
    R : array_like or None
        Measurement covariance, passed to the update functions.
    meas_update_funs : callable or list of callable
        ``x, P, innov, S = h(x, P, z, R)`` on a model's unpadded state; one
        for all models or one per model. The innovation and its covariance
        give the Gaussian likelihood.
    mu_prev : array_like
        ``(num_models,)`` prior model probabilities.
    transition_matrix : array_like, optional
        ``(num_models, num_models)`` Markov matrix, ``[i, j]`` the
        probability of switching from model ``i`` to ``j``. Unused by AMM.
    num_state_dims, num_mix_dims : array_like of int, optional
        As in :func:`multiple_model_pred`. Omit both for GPB1.

    Returns
    -------
    MultipleModelUpdate
        Posterior states, covariances and model probabilities, and the
        merged estimate over the first ``min(num_mix_dims)`` elements.

    Notes
    -----
    Model probabilities that underflow to a non-finite value are reset to
    uniform, as in MATLAB.

    **Deliberate deviation from MATLAB (IMM missed detection).** With
    ``z=None`` MATLAB's IMM mixes the states through the transition matrix
    but returns ``mu_prev`` unchanged, so every missed detection drops one
    Markov transition from the model probabilities while the states take
    it. This port returns the predicted probabilities
    ``c_bar = transition_matrix.T @ mu_prev`` (normalized), which is what
    MATLAB's own GPB1 and GPB2 branches return with no measurement and the
    textbook posterior when the likelihoods are uninformative. The fixture
    tests pin this against a MATLAB run with that one assignment corrected.

    Examples
    --------
    Two identical linear models: the probabilities stay put and the merged
    estimate is the Kalman update.

    >>> import numpy as np
    >>> H = np.array([[1.0, 0.0]])
    >>> def h(x, P, z, R):
    ...     S = H @ P @ H.T + R
    ...     K = P @ H.T @ np.linalg.inv(S)
    ...     innov = z - H @ x
    ...     return x + K @ innov, P - K @ S @ K.T, innov, S
    >>> res = multiple_model_update(
    ...     "IMM", np.zeros((2, 2)), np.stack([np.eye(2)] * 2, axis=2),
    ...     np.array([1.0]), np.eye(1), h, [0.5, 0.5],
    ...     np.array([[0.9, 0.1], [0.1, 0.9]]))
    >>> res.mu_post.tolist(), res.x_merged.tolist()
    ([0.5, 0.5], [0.5, 0.0])
    """
    _mm_algorithm(algorithm)
    x_pred = np.array(x_pred, dtype=np.float64)
    P_pred = np.array(P_pred, dtype=np.float64)
    mu_prev = np.ravel(np.asarray(mu_prev, dtype=np.float64))
    num_models = x_pred.shape[1]
    nsd, nmd = _mm_dims(num_models, x_pred.shape[0], num_state_dims, num_mix_dims)
    num_merge_dims = min(nmd)
    funs = (
        list(meas_update_funs)
        if isinstance(meas_update_funs, (list, tuple))
        else [meas_update_funs] * num_models
    )
    Lam = None if transition_matrix is None else np.asarray(transition_matrix, float)

    if algorithm == "AMM":
        if z is None:
            x_post, P_post, mu_post = x_pred, P_pred, mu_prev.copy()
        else:
            x_post, P_post, lik = _mm_update_models(x_pred, P_pred, funs, z, R, nsd)
            mu_post = mu_prev * lik
            with np.errstate(invalid="ignore", divide="ignore"):
                mu_post = mu_post / np.sum(mu_post)
            mu_post = _mm_uniform_if_nonfinite(mu_post)
        x_m, P_m = _mm_moments(x_post, mu_post, P_post, num_merge_dims)
        return MultipleModelUpdate(x_post, P_post, mu_post, x_m, P_m)

    if Lam is None:
        raise ValueError(f"{algorithm} needs transition_matrix.")

    if algorithm == "GPB1":
        if z is None:
            x_post, P_post, lik = x_pred, P_pred, np.ones(num_models)
        else:
            x_post, P_post, lik = _mm_update_models(x_pred, P_pred, funs, z, R, nsd)
        mu_post = np.array([lik[k] * (Lam[:, k] @ mu_prev) for k in range(num_models)])
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_post = mu_post / np.sum(mu_post)
        mu_post = _mm_uniform_if_nonfinite(mu_post)
        x_m, P_m = _mm_moments(x_post, mu_post, P_post, num_merge_dims)
        return MultipleModelUpdate(x_m, P_m, mu_post, x_m, P_m)

    if algorithm == "IMM":
        mu_merge = Lam * mu_prev[:, np.newaxis]
        c_bar = np.sum(mu_merge, axis=0)
        mu_merge = mu_merge / c_bar
        x_mixed, P_mixed = _imm_mixing(mu_merge, x_pred, P_pred, nsd, nmd)
        if z is None:
            # Deliberate deviation: MATLAB returns muPrev here. See Notes.
            x_post, P_post, mu_post = x_mixed, P_mixed, c_bar / np.sum(c_bar)
        else:
            x_post, P_post, lik = _mm_update_models(x_mixed, P_mixed, funs, z, R, nsd)
            mu_post = c_bar * lik
            with np.errstate(invalid="ignore", divide="ignore"):
                mu_post = mu_post / np.sum(mu_post)
            mu_post = _mm_uniform_if_nonfinite(mu_post)
        x_m, P_m = _mm_moments(x_post, mu_post, P_post, num_merge_dims)
        return MultipleModelUpdate(x_post, P_post, mu_post, x_m, P_m)

    # GPB2
    if z is None:
        x_hyp, P_hyp, lik = x_pred, P_pred, np.ones((num_models, num_models))
    else:
        x_hyp, P_hyp = x_pred, P_pred
        lik = np.zeros((num_models, num_models))
        for i in range(num_models):
            for j in range(num_models):
                d = nsd[j]
                xk, Pk, innov, S = funs[j](
                    x_hyp[:d, i, j].copy(), P_hyp[:d, :d, i, j].copy(), z, R
                )
                x_hyp[:d, i, j] = xk
                P_hyp[:d, :d, i, j] = Pk
                lik[i, j] = _mm_likelihood(innov, S)
    mu_merge = lik * Lam * mu_prev[:, np.newaxis]
    c_bar = np.zeros(num_models)
    for j in range(num_models):
        c_bar[j] = np.sum(mu_merge[:, j])
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_merge[:, j] = mu_merge[:, j] / c_bar[j]
        if not np.all(np.isfinite(mu_merge[:, j])):
            c_bar[j] = 1.0 / num_models
            mu_merge[:, j] = c_bar[j]
    x_dim_max = x_hyp.shape[0]
    x_post = np.zeros((x_dim_max, num_models))
    P_post = np.zeros((x_dim_max, x_dim_max, num_models))
    for j in range(num_models):
        d = nsd[j]
        x_post[:d, j] = np.sum(mu_merge[:, j] * x_hyp[:d, :, j], axis=1)
    for j in range(num_models):
        d = nsd[j]
        for i in range(num_models):
            diff = x_hyp[:d, i, j] - x_post[:d, j]
            P_post[:d, :d, j] = P_post[:d, :d, j] + mu_merge[i, j] * (
                P_hyp[:d, :d, i, j] + np.outer(diff, diff)
            )
    with np.errstate(invalid="ignore", divide="ignore"):
        mu_post = c_bar / np.sum(c_bar)
    mu_post = _mm_uniform_if_nonfinite(mu_post)
    x_m, P_m = _mm_moments(x_post, mu_post, P_post, num_merge_dims)
    return MultipleModelUpdate(x_post, P_post, mu_post, x_m, P_m)


__all__ = [
    "IMMState",
    "IMMPrediction",
    "IMMUpdate",
    "compute_mixing_probabilities",
    "mix_states",
    "combine_estimates",
    "imm_predict",
    "imm_update",
    "imm_predict_update",
    "IMMEstimator",
    "MultipleModelUpdate",
    "multiple_model_pred",
    "multiple_model_update",
]
