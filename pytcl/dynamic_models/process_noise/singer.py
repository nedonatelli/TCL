"""
Process noise covariance matrices for Singer acceleration model.

This module provides functions to construct process noise covariance matrices
(Q matrices) for the Singer acceleration motion model. The Singer model
treats target acceleration as a first-order Gauss-Markov process, making it
well-suited for tracking maneuvering targets with random accelerations.

The Singer model is characterized by:

- A maneuver time constant (tau) that controls how quickly acceleration
  correlations decay
- An RMS maneuver level (sigma_m) that sets the expected acceleration magnitude
- State vector [position, velocity, acceleration] per dimension

The model dynamics are::

    da/dt = -a/tau + w(t)

where w(t) is white noise with spectral density 2*sigma_m²/tau.

Available functions:

- ``q_singer``: Generic N-dimensional Singer process noise
- ``q_singer_2d``: 2D Singer model (6x6 state)
- ``q_singer_3d``: 3D Singer model (9x9 state)

These Q matrices are designed to work with the corresponding state transition
matrices in :mod:`pytcl.dynamic_models.discrete_time.singer`.

Examples
--------
Create process noise for tracking a maneuvering aircraft:

>>> from pytcl.dynamic_models.process_noise import q_singer
>>> Q = q_singer(T=1.0, tau=20.0, sigma_m=3.0)  # tau=20s, 3 m/s^2 (~0.3g) RMS
>>> Q.shape
(3, 3)

For 3D tracking:

>>> Q = q_singer_3d(T=0.1, tau=10.0, sigma_m=2.0)
>>> Q.shape
(9, 9)

See Also
--------
pytcl.dynamic_models.discrete_time.singer : State transition matrices
pytcl.dynamic_models.process_noise.polynomial : CV/CA process noise

References
----------
- Singer, R.A., "Estimating Optimal Tracking Filter Performance for
  Manned Maneuvering Targets", IEEE Trans. Aerospace and Electronic
  Systems, Vol. AES-6, No. 4, July 1970, pp. 473-483.
- Bar-Shalom, Y., Li, X.R., and Kirubarajan, T., "Estimation with
  Applications to Tracking and Navigation", Wiley, 2001, Chapter 6.
"""

from math import factorial

import numpy as np
from numpy.polynomial.polynomial import polyval
from numpy.typing import NDArray

# Maclaurin coefficients (index k multiplies beta**k) of the bracketed
# factors in q_singer, built from those of exp(-beta), exp(-2 beta) and
# beta exp(-beta). The leading coefficients cancel exactly; they are zeroed
# rather than left to roundoff. With 25 terms below beta = 1 and the closed
# forms above it, Q matched 120-digit mpmath to 4.7e-15 relative over
# beta = T/tau in [1e-10, 10] (400 points).
_K = np.arange(25)
_EXP1 = np.array([(-1.0) ** k / factorial(k) for k in _K])
_EXP2 = np.array([(-2.0) ** k / factorial(k) for k in _K])
_BEXP1 = np.concatenate([[0.0], _EXP1[:-1]])
_B00 = np.where(_K >= 5, -_EXP2 - 4 * _BEXP1, 0.0)
_B01 = np.where(_K >= 4, _EXP2 - 2 * _EXP1 + 2 * _BEXP1, 0.0)
_B02 = np.where(_K >= 3, -_EXP2 - 2 * _BEXP1, 0.0)
_B11 = np.where(_K >= 3, 4 * _EXP1 - _EXP2, 0.0)
_SERIES_BETA = 1.0


def q_singer(
    T: float,
    tau: float,
    sigma_m: float,
    num_dims: int = 1,
) -> NDArray[np.floating]:
    """
    Create process noise covariance matrix for Singer acceleration model.

    Parameters
    ----------
    T : float
        Time step in seconds.
    tau : float
        Maneuver time constant in seconds.
    sigma_m : float
        Standard deviation of target acceleration [m/s²].
        This is the RMS maneuver level.
    num_dims : int, optional
        Number of spatial dimensions (default: 1).

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix of shape (3*num_dims, 3*num_dims).

    Examples
    --------
    >>> Q = q_singer(T=1.0, tau=10.0, sigma_m=1.0)
    >>> Q.shape
    (3, 3)

    Notes
    -----
    The Singer model assumes acceleration is a first-order Gauss-Markov process:
        da/dt = -a/tau + w(t)

    where w(t) is white noise with spectral density 2*sigma_m²/tau.

    The discrete-time process noise covariance is computed by integrating
    the continuous-time dynamics.

    See Also
    --------
    f_singer : State transition matrix for Singer model.

    References
    ----------
    - Singer, R.A., "Estimating Optimal Tracking Filter Performance
      for Manned Maneuvering Targets", IEEE Trans. AES, 1970.
    """
    # Standard formulas from Bar-Shalom, Li, Kirubarajan,
    # "Estimation with Applications to Tracking", Ch. 8 (with alpha = 1/tau),
    # verified against Van Loan discretization of the continuous-time model.
    beta = T / tau
    alpha = np.exp(-beta)
    alpha2 = alpha * alpha
    q_c = 2 * sigma_m**2 / tau

    if beta < _SERIES_BETA:
        # The closed forms of b00..b11 cancel to O(beta^3..beta^5) from O(1)
        # terms; use their Maclaurin series in beta instead.
        b00, b01, b02, b11 = (float(polyval(beta, c)) for c in (_B00, _B01, _B02, _B11))
    else:
        b00 = 1 - alpha2 + 2 * beta + 2 * beta**3 / 3 - 2 * beta**2 - 4 * beta * alpha
        b01 = alpha2 + 1 - 2 * alpha + 2 * beta * alpha - 2 * beta + beta**2
        b02 = 1 - alpha2 - 2 * beta * alpha
        b11 = 4 * alpha - alpha2 - 3 + 2 * beta
    one_minus_alpha = -np.expm1(-beta)

    Q_1d = np.zeros((3, 3), dtype=np.float64)
    Q_1d[0, 0] = q_c * tau**5 / 2 * b00
    Q_1d[0, 1] = Q_1d[1, 0] = q_c * tau**4 / 2 * b01
    Q_1d[0, 2] = Q_1d[2, 0] = q_c * tau**3 / 2 * b02
    Q_1d[1, 1] = q_c * tau**3 / 2 * b11
    Q_1d[1, 2] = Q_1d[2, 1] = q_c * tau**2 / 2 * one_minus_alpha**2
    Q_1d[2, 2] = q_c * tau / 2 * -np.expm1(-2 * beta)

    if num_dims == 1:
        return Q_1d

    # Build block diagonal for multiple dimensions
    n = 3
    Q = np.zeros((n * num_dims, n * num_dims), dtype=np.float64)
    for d in range(num_dims):
        start = d * n
        end = start + n
        Q[start:end, start:end] = Q_1d

    return Q


def q_singer_2d(T: float, tau: float, sigma_m: float) -> NDArray[np.floating]:
    """
    Create process noise covariance for 2D Singer model.

    Parameters
    ----------
    T : float
        Time step in seconds.
    tau : float
        Maneuver time constant in seconds.
    sigma_m : float
        Standard deviation of target acceleration [m/s²].

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix of shape (6, 6).
    """
    return q_singer(T=T, tau=tau, sigma_m=sigma_m, num_dims=2)


def q_singer_3d(T: float, tau: float, sigma_m: float) -> NDArray[np.floating]:
    """
    Create process noise covariance for 3D Singer model.

    Parameters
    ----------
    T : float
        Time step in seconds.
    tau : float
        Maneuver time constant in seconds.
    sigma_m : float
        Standard deviation of target acceleration [m/s²].

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix of shape (9, 9).
    """
    return q_singer(T=T, tau=tau, sigma_m=sigma_m, num_dims=3)


__all__ = [
    "q_singer",
    "q_singer_2d",
    "q_singer_3d",
]
