"""
Particle filter (Sequential Monte Carlo) implementations.

This module provides particle filtering algorithms for nonlinear/non-Gaussian
state estimation.
"""

import warnings
from collections.abc import Callable
from typing import Any, NamedTuple, Optional

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp


class ParticleState(NamedTuple):
    """State of a particle filter.

    Attributes
    ----------
    particles : ndarray
        Particle states, shape (N, n).
    weights : ndarray
        Normalized particle weights, shape (N,).
    """

    particles: NDArray[np.floating]
    weights: NDArray[np.floating]


def _validate_normalized_weights(weights: NDArray[np.floating]) -> None:
    """Raise if weights do not sum to 1 within ``sqrt(eps)``.

    Shared by all three resamplers. The band, ``sqrt(eps)`` = 1.4901e-8 for
    float64, is the one ``numpy.random.Generator.choice`` applies to ``p``,
    so all three resamplers accept and reject the same inputs as
    ``resample_multinomial`` always did.
    """
    atol = np.sqrt(np.finfo(np.float64).eps)
    if not np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=atol):
        raise ValueError(
            "Probabilities do not sum to 1 (tolerance sqrt(eps) = 1.49e-08). "
            "See the Notes section of the docstring."
        )


def resample_multinomial(
    particles: NDArray[np.floating],
    weights: NDArray[np.floating],
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.floating]:
    """
    Multinomial resampling.

    Parameters
    ----------
    particles : ndarray
        Particle states, shape (N, n).
    weights : ndarray
        Normalized weights, shape (N,).
    rng : Generator, optional
        Random number generator.

    Returns
    -------
    resampled : ndarray
        Resampled particles with uniform weights.

    Raises
    ------
    ValueError
        If `weights` does not sum to 1 within ``sqrt(eps)``.

    Notes
    -----
    The sum must be within ``sqrt(eps)`` = 1.4901e-8 (float64) of 1, the
    tolerance ``numpy.random.Generator.choice`` applies to its ``p``
    argument, and rejects sums such as 0.5, 2.0 and 0.0, which would
    otherwise give a silently biased sample. Weights normalized in float32
    can miss this band (measured ``|sum - 1|`` of 2.2e-8 at N=4 and 3.9e-8 at
    N=1000); renormalize them in float64 first.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> particles = np.array([[1.0], [2.0], [3.0], [4.0]])
    >>> weights = np.array([0.1, 0.1, 0.1, 0.7])  # particle 4 dominant
    >>> resampled = resample_multinomial(particles, weights, rng)
    >>> resampled.shape
    (4, 1)
    """
    _validate_normalized_weights(weights)

    if rng is None:
        rng = np.random.default_rng()

    N = len(weights)
    indices = rng.choice(N, size=N, replace=True, p=weights)
    return particles[indices].copy()


def resample_systematic(
    particles: NDArray[np.floating],
    weights: NDArray[np.floating],
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.floating]:
    """
    Systematic (stratified) resampling.

    More efficient than multinomial resampling with lower variance.

    Parameters
    ----------
    particles : ndarray
        Particle states, shape (N, n).
    weights : ndarray
        Normalized weights, shape (N,).
    rng : Generator, optional
        Random number generator.

    Returns
    -------
    resampled : ndarray
        Resampled particles.

    Raises
    ------
    ValueError
        If `weights` does not sum to 1 within ``sqrt(eps)``.

    Notes
    -----
    The sum must be within ``sqrt(eps)`` = 1.4901e-8 (float64) of 1, the
    tolerance ``numpy.random.Generator.choice`` applies to its ``p``
    argument, and rejects sums such as 0.5, 2.0 and 0.0, which would
    otherwise give a silently biased sample. Weights normalized in float32
    can miss this band (measured ``|sum - 1|`` of 2.2e-8 at N=4 and 3.9e-8 at
    N=1000); renormalize them in float64 first.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> particles = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> weights = np.array([0.25, 0.25, 0.25, 0.25])
    >>> resampled = resample_systematic(particles, weights, rng)
    >>> resampled.shape
    (4, 1)
    """
    _validate_normalized_weights(weights)

    if rng is None:
        rng = np.random.default_rng()

    N = len(weights)

    # Cumulative sum of weights
    cumsum = np.cumsum(weights)

    # Systematic sampling positions
    u0 = rng.uniform(0, 1 / N)
    u = u0 + np.arange(N) / N

    # Find indices
    indices = np.searchsorted(cumsum, u)
    indices = np.clip(indices, 0, N - 1)

    return particles[indices].copy()


@njit(cache=True)
def _resample_residual_deterministic(
    particles: np.ndarray[Any, Any],
    floor_Nw: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], int]:
    """JIT-compiled deterministic copy portion of residual resampling."""
    N = particles.shape[0]
    n = particles.shape[1]
    resampled = np.zeros((N, n), dtype=np.float64)

    idx = 0
    for i in range(N):
        count = floor_Nw[i]
        for _ in range(count):
            for k in range(n):
                resampled[idx, k] = particles[i, k]
            idx += 1

    return resampled, idx


def resample_residual(
    particles: NDArray[np.floating],
    weights: NDArray[np.floating],
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.floating]:
    """
    Residual resampling.

    Deterministically copies particles with weight > 1/N, then uses
    multinomial resampling for the remainder.

    Parameters
    ----------
    particles : ndarray
        Particle states, shape (N, n).
    weights : ndarray
        Normalized weights, shape (N,).
    rng : Generator, optional
        Random number generator.

    Returns
    -------
    resampled : ndarray
        Resampled particles.

    Raises
    ------
    ValueError
        If `weights` does not sum to 1 within ``sqrt(eps)``.

    Notes
    -----
    The sum must be within ``sqrt(eps)`` = 1.4901e-8 (float64) of 1, the
    tolerance ``numpy.random.Generator.choice`` applies to its ``p``
    argument, and rejects sums such as 0.5, 2.0 and 0.0, which would
    otherwise give a silently biased sample. Weights normalized in float32
    can miss this band (measured ``|sum - 1|`` of 2.2e-8 at N=4 and 3.9e-8 at
    N=1000); renormalize them in float64 first.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> particles = np.array([[1.0], [2.0], [3.0], [4.0]])
    >>> weights = np.array([0.1, 0.2, 0.3, 0.4])
    >>> resampled = resample_residual(particles, weights, rng)
    >>> resampled.shape
    (4, 1)
    >>> # High-weight particles are copied deterministically
    >>> np.sum(resampled == 4.0) >= 1
    True
    """
    _validate_normalized_weights(weights)

    if rng is None:
        rng = np.random.default_rng()

    N = len(weights)

    # Integer and fractional parts
    Nw = N * weights
    floor_Nw = np.floor(Nw).astype(np.int64)
    residual = Nw - floor_Nw

    # Deterministic copies (JIT-compiled)
    resampled, idx = _resample_residual_deterministic(
        particles.astype(np.float64), floor_Nw
    )

    # Multinomial resampling of residuals
    if idx < N:
        residual_weights = residual / np.sum(residual)
        residual_indices = rng.choice(N, size=N - idx, replace=True, p=residual_weights)
        resampled[idx:] = particles[residual_indices]

    return resampled


def effective_sample_size(weights: NDArray[np.floating]) -> float:
    """
    Compute effective sample size (ESS) of particle weights.

    Parameters
    ----------
    weights : ndarray
        Normalized particle weights.

    Returns
    -------
    ess : float
        Effective sample size, in range [1, N].

    Examples
    --------
    >>> # Uniform weights -> ESS = N
    >>> weights = np.array([0.25, 0.25, 0.25, 0.25])
    >>> effective_sample_size(weights)
    4.0
    >>> # Degenerate weights -> ESS approaches 1
    >>> weights = np.array([0.97, 0.01, 0.01, 0.01])
    >>> effective_sample_size(weights)
    1.06...

    Notes
    -----
    ESS = 1 / sum(w_i^2)

    ESS = N means all weights are equal (no degeneracy).
    ESS = 1 means one particle has all the weight.
    """
    return 1.0 / np.sum(weights**2)


def bootstrap_pf_predict(
    particles: NDArray[np.floating],
    f: Callable[[NDArray[Any]], NDArray[Any]],
    Q_sample: Callable[[int, Optional[np.random.Generator]], NDArray[Any]],
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.floating]:
    """
    Bootstrap particle filter prediction step.

    Propagates particles through dynamics with process noise.

    Parameters
    ----------
    particles : ndarray
        Current particles, shape (N, n).
    f : callable
        Dynamics function f(x) -> x_next (operates on single particle).
    Q_sample : callable
        Function to sample process noise: Q_sample(N, rng) -> noise (N, n).
    rng : Generator, optional
        Random number generator.

    Returns
    -------
    particles_pred : ndarray
        Predicted particles.

    Examples
    --------
    Predict particles through constant velocity dynamics:

    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> # 50 particles for 2D state [position, velocity]
    >>> particles = np.column_stack([
    ...     np.zeros(50),  # position
    ...     np.ones(50)    # velocity = 1
    ... ])
    >>> dt = 0.1
    >>> # x_next = [pos + vel*dt, vel]
    >>> f = lambda x: np.array([x[0] + x[1] * dt, x[1]])
    >>> # Process noise sampler
    >>> Q_sample = lambda n, r: r.normal(0, 0.01, (n, 2))
    >>> pred = bootstrap_pf_predict(particles, f, Q_sample, rng)
    >>> pred.shape
    (50, 2)
    >>> # Positions moved forward by ~0.1
    >>> float(np.round(np.mean(pred[:, 0]), 2))
    0.1
    """
    if rng is None:
        rng = np.random.default_rng()

    N = len(particles)
    n = particles.shape[1]

    # Sample process noise
    noise = Q_sample(N, rng)

    # Propagate each particle
    particles_pred = np.zeros((N, n), dtype=np.float64)
    for i in range(N):
        particles_pred[i] = f(particles[i]) + noise[i]

    return particles_pred


def _normalize_log_weights(
    prior: NDArray[np.floating],
    log_lik: NDArray[np.floating],
    caller: str,
) -> tuple[NDArray[np.floating], float]:
    """Bayes-update weights in the log domain.

    Returns the normalized posterior weights and log sum_i prior_i lik_i.
    Normalizing in the log domain keeps the relative weights when every
    likelihood underflows in linear form. When every prior-weighted
    likelihood is genuinely zero (log -inf), no measurement information
    survives: warn and return the prior, renormalized.
    """
    with np.errstate(divide="ignore"):
        log_w = np.log(prior) + log_lik
    log_norm = float(logsumexp(log_w))
    if not np.isfinite(log_norm):
        warnings.warn(
            f"{caller}: every prior-weighted likelihood is zero (log -inf), "
            "so the measurement is impossible under every hypothesis; "
            "weights are unchanged from the prior. Check the measurement, "
            "its noise covariance, and whether the hypotheses have lost the "
            "target.",
            RuntimeWarning,
            stacklevel=3,
        )
        return prior / np.sum(prior), -np.inf
    return np.exp(log_w - log_norm), log_norm


def gaussian_log_likelihood(
    z: ArrayLike,
    z_pred: ArrayLike,
    R: ArrayLike,
) -> float:
    """
    Gaussian measurement log-likelihood.

    Parameters
    ----------
    z : array_like
        Measurement.
    z_pred : array_like
        Predicted measurement (the Gaussian's mean).
    R : array_like
        Covariance (measurement noise, or innovation covariance).

    Returns
    -------
    log_likelihood : float
        log N(z; z_pred, R); ``-inf`` if ``R`` is not positive definite.
        Finite far into the tails where :func:`gaussian_likelihood`
        underflows to 0.

    Examples
    --------
    >>> import numpy as np
    >>> R = np.eye(1)
    >>> float(gaussian_log_likelihood(np.array([0.0]), np.array([0.0]), R))
    -0.9189385332046727
    >>> float(gaussian_log_likelihood(np.array([-60.0]), np.array([0.0]), R))
    -1800.9189385332047
    """
    innovation = np.atleast_1d(np.asarray(z, dtype=np.float64)) - np.atleast_1d(
        np.asarray(z_pred, dtype=np.float64)
    )
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    try:
        L = np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        return -np.inf
    u = np.linalg.solve(L, innovation)
    m = len(innovation)
    return float(-0.5 * (u @ u + m * np.log(2 * np.pi)) - np.sum(np.log(np.diag(L))))


def bootstrap_pf_update(
    particles: NDArray[np.floating],
    weights: NDArray[np.floating],
    z: ArrayLike,
    likelihood_func: Callable[[NDArray[Any], NDArray[Any]], float],
    log_domain: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """
    Bootstrap particle filter update step.

    Updates weights based on measurement likelihood. Normalization is done
    in the log domain, so with ``log_domain=True`` the relative weights
    survive measurements far enough out that every linear likelihood
    underflows to 0. If every prior-weighted likelihood is exactly zero,
    a ``RuntimeWarning`` is raised and the prior weights are returned
    with log-likelihood ``-inf``.

    Parameters
    ----------
    particles : ndarray
        Predicted particles, shape (N, n).
    weights : ndarray
        Current weights, shape (N,).
    z : array_like
        Measurement.
    likelihood_func : callable
        Function computing p(z|x) for a particle: likelihood_func(z, x) -> float,
        or log p(z|x) when ``log_domain`` is True.
    log_domain : bool, optional
        If True, ``likelihood_func`` returns log-likelihoods (e.g. via
        :func:`gaussian_log_likelihood`). Default False.

    Returns
    -------
    weights_new : ndarray
        Updated normalized weights.
    log_likelihood : float
        Log marginal likelihood of measurement.

    Examples
    --------
    Update particle weights with a position measurement:

    >>> import numpy as np
    >>> # 4 particles at different positions
    >>> particles = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> weights = np.ones(4) / 4  # uniform initial weights
    >>> z = np.array([2.0])  # measured position
    >>> # Gaussian likelihood centered on measurement
    >>> def likelihood(z, x):
    ...     return np.exp(-0.5 * (z[0] - x[0])**2)
    >>> new_weights, log_lik = bootstrap_pf_update(particles, weights, z, likelihood)
    >>> # Particle at x=2 should have highest weight
    >>> np.argmax(new_weights)
    2
    >>> np.sum(new_weights)  # weights sum to 1
    1.0
    """
    z = np.asarray(z, dtype=np.float64)
    N = len(particles)

    # Compute likelihoods
    likelihoods = np.array(
        [likelihood_func(z, particles[i]) for i in range(N)], dtype=np.float64
    )

    if not log_domain:
        with np.errstate(divide="ignore"):
            likelihoods = np.log(likelihoods)

    # The returned log normalizer is the marginal likelihood estimate
    # log p(z) ~= log sum_i w_i p(z|x_i) (weights normalized on input).
    return _normalize_log_weights(
        np.asarray(weights, dtype=np.float64), likelihoods, "bootstrap_pf_update"
    )


def gaussian_likelihood(
    z: NDArray[np.floating],
    z_pred: NDArray[np.floating],
    R: NDArray[np.floating],
) -> float:
    """
    Gaussian measurement likelihood.

    Parameters
    ----------
    z : ndarray
        Measurement.
    z_pred : ndarray
        Predicted measurement for a particle.
    R : ndarray
        Measurement noise covariance.

    Returns
    -------
    likelihood : float
        p(z|x) = N(z; z_pred, R).

    Examples
    --------
    >>> z = np.array([1.0, 2.0])  # actual measurement
    >>> z_pred = np.array([1.0, 2.0])  # perfect prediction
    >>> R = np.eye(2) * 0.1  # measurement noise covariance
    >>> lik = gaussian_likelihood(z, z_pred, R)
    >>> lik > 0
    True
    >>> # Zero innovation -> maximum likelihood
    >>> z_off = np.array([10.0, 10.0])
    >>> gaussian_likelihood(z_off, z_pred, R) < lik
    True
    """
    m = len(z)
    innovation = z - z_pred
    det_R = np.linalg.det(R)

    if det_R <= 0:
        return 0.0

    mahal_sq = innovation @ np.linalg.solve(R, innovation)
    return np.exp(-0.5 * mahal_sq) / np.sqrt((2 * np.pi) ** m * det_R)


def bootstrap_pf_step(
    particles: NDArray[np.floating],
    weights: NDArray[np.floating],
    z: ArrayLike,
    f: Callable[[NDArray[Any]], NDArray[Any]],
    h: Callable[[NDArray[Any]], NDArray[Any]],
    Q_sample: Callable[[int, Optional[np.random.Generator]], NDArray[Any]],
    R: ArrayLike,
    resample_threshold: float = 0.5,
    resample_method: str = "systematic",
    rng: Optional[np.random.Generator] = None,
) -> ParticleState:
    """
    Complete bootstrap particle filter step (predict + update + resample).

    Parameters
    ----------
    particles : ndarray
        Current particles, shape (N, n).
    weights : ndarray
        Current weights, shape (N,).
    z : array_like
        Measurement.
    f : callable
        Dynamics function.
    h : callable
        Measurement function h(x) -> z_pred.
    Q_sample : callable
        Process noise sampler.
    R : array_like
        Measurement noise covariance.
    resample_threshold : float, optional
        Resample when ESS/N < threshold (default: 0.5).
    resample_method : str, optional
        'multinomial', 'systematic', or 'residual'.
    rng : Generator, optional
        Random number generator.

    Returns
    -------
    state : ParticleState
        Updated particles and weights.

    Examples
    --------
    Track a 1D random walk with position measurements:

    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> # 100 particles for 1D state
    >>> particles = rng.normal(0, 1, (100, 1))
    >>> weights = np.ones(100) / 100
    >>> # Simple dynamics: x_k+1 = x_k + w
    >>> f = lambda x: x
    >>> h = lambda x: x  # measure position directly
    >>> Q_sample = lambda n, r: r.normal(0, 0.1, (n, 1))
    >>> R = np.array([[0.5]])  # measurement noise
    >>> z = np.array([0.5])  # measurement
    >>> state = bootstrap_pf_step(particles, weights, z, f, h, Q_sample, R, rng=rng)
    >>> state.particles.shape
    (100, 1)

    See Also
    --------
    bootstrap_pf_predict : Prediction step only.
    bootstrap_pf_update : Update step only.
    """
    if rng is None:
        rng = np.random.default_rng()

    z = np.asarray(z, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    N = len(particles)

    # Predict
    particles_pred = bootstrap_pf_predict(particles, f, Q_sample, rng)

    # Update
    def log_likelihood_func(z: NDArray[Any], x: NDArray[Any]) -> float:
        return gaussian_log_likelihood(z, h(x), R)

    weights_new, _ = bootstrap_pf_update(
        particles_pred, weights, z, log_likelihood_func, log_domain=True
    )

    # Resample if needed
    ess = effective_sample_size(weights_new)
    if ess / N < resample_threshold:
        if resample_method == "multinomial":
            particles_new = resample_multinomial(particles_pred, weights_new, rng)
        elif resample_method == "systematic":
            particles_new = resample_systematic(particles_pred, weights_new, rng)
        elif resample_method == "residual":
            particles_new = resample_residual(particles_pred, weights_new, rng)
        else:
            raise ValueError(f"Unknown resample method: {resample_method}")
        weights_new = np.ones(N) / N
    else:
        particles_new = particles_pred

    return ParticleState(particles=particles_new, weights=weights_new)


def particle_mean(
    particles: NDArray[np.floating],
    weights: NDArray[np.floating],
) -> NDArray[np.floating]:
    """
    Compute weighted mean of particles.

    Parameters
    ----------
    particles : ndarray
        Particles, shape (N, n).
    weights : ndarray
        Weights, shape (N,).

    Returns
    -------
    mean : ndarray
        Weighted mean estimate.

    Examples
    --------
    >>> particles = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> weights = np.array([0.1, 0.2, 0.3, 0.4])
    >>> particle_mean(particles, weights)
    array([2.])
    """
    return np.sum(weights[:, np.newaxis] * particles, axis=0)


@njit(cache=True)
def _particle_covariance_core(
    particles: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any],
    mean: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """JIT-compiled core for particle covariance computation."""
    N = particles.shape[0]
    n = particles.shape[1]
    cov = np.zeros((n, n), dtype=np.float64)

    for i in range(N):
        w = weights[i]
        for j in range(n):
            diff_j = particles[i, j] - mean[j]
            for k in range(j, n):
                diff_k = particles[i, k] - mean[k]
                val = w * diff_j * diff_k
                cov[j, k] += val
                if j != k:
                    cov[k, j] += val

    return cov


def particle_covariance(
    particles: NDArray[np.floating],
    weights: NDArray[np.floating],
    mean: Optional[NDArray[np.floating]] = None,
) -> NDArray[np.floating]:
    """
    Compute weighted covariance of particles.

    Parameters
    ----------
    particles : ndarray
        Particles, shape (N, n).
    weights : ndarray
        Weights, shape (N,).
    mean : ndarray, optional
        Precomputed mean.

    Returns
    -------
    cov : ndarray
        Weighted covariance.

    Examples
    --------
    >>> particles = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    >>> weights = np.array([0.25, 0.25, 0.25, 0.25])
    >>> cov = particle_covariance(particles, weights)
    >>> cov.shape
    (2, 2)
    """
    if mean is None:
        mean = particle_mean(particles, weights)

    return _particle_covariance_core(
        particles.astype(np.float64),
        weights.astype(np.float64),
        mean.astype(np.float64),
    )


def initialize_particles(
    x0: ArrayLike,
    P0: ArrayLike,
    N: int,
    rng: Optional[np.random.Generator] = None,
) -> ParticleState:
    """
    Initialize particles from Gaussian prior.

    Parameters
    ----------
    x0 : array_like
        Prior mean.
    P0 : array_like
        Prior covariance.
    N : int
        Number of particles.
    rng : Generator, optional
        Random number generator.

    Returns
    -------
    state : ParticleState
        Initial particles with uniform weights.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> x0 = np.array([0.0, 0.0])
    >>> P0 = np.eye(2) * 0.1
    >>> state = initialize_particles(x0, P0, N=100, rng=rng)
    >>> state.particles.shape
    (100, 2)
    >>> np.allclose(state.weights, 0.01)  # uniform 1/N
    True
    """
    if rng is None:
        rng = np.random.default_rng()

    x0 = np.asarray(x0, dtype=np.float64).flatten()
    P0 = np.asarray(P0, dtype=np.float64)

    particles = rng.multivariate_normal(x0, P0, size=N)
    weights = np.ones(N) / N

    return ParticleState(particles=particles, weights=weights)


__all__ = [
    "ParticleState",
    "resample_multinomial",
    "resample_systematic",
    "resample_residual",
    "effective_sample_size",
    "bootstrap_pf_predict",
    "bootstrap_pf_update",
    "gaussian_likelihood",
    "gaussian_log_likelihood",
    "bootstrap_pf_step",
    "particle_mean",
    "particle_covariance",
    "initialize_particles",
]
