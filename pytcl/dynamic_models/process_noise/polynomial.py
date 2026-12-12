"""
Process noise covariance matrices for polynomial motion models.

This module provides Q matrices for constant velocity, constant acceleration,
and higher-order polynomial models.
"""

import math
from math import factorial

import numpy as np
from numpy.typing import NDArray


def q_poly_kal(
    order: int,
    T: float,
    q: float,
    num_dims: int = 1,
) -> NDArray[np.floating]:
    """
    Create process noise covariance matrix for polynomial Kalman filter model.

    Parameters
    ----------
    order : int
        Order of the model:
        - 0: Random walk
        - 1: Constant velocity (discrete white noise acceleration)
        - 2: Constant acceleration (discrete white noise jerk)
    T : float
        Time step in seconds.
    q : float
        Power spectral density of the continuous white noise driving the
        highest derivative (not a variance).
        For order=0: velocity noise PSD [m²/s]
        For order=1: acceleration noise PSD [m²/s³]
        For order=2: jerk noise PSD [m²/s⁵]
    num_dims : int, optional
        Number of spatial dimensions (default: 1).

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix.

    Examples
    --------
    >>> # 1D constant velocity with power spectral density of 1 m²/s³
    >>> Q = q_poly_kal(order=1, T=0.1, q=1.0)
    >>> Q
    array([[0.00033333, 0.005     ],
           [0.005     , 0.1       ]])

    Notes
    -----
    This is the discretization of continuous white noise on the highest
    derivative (e.g., Q = q*[[T³/3, T²/2], [T²/2, T]] for order=1). For the
    discrete white noise model, use q_discrete_white_noise.

    **State layout differs from MATLAB.** This is the same model as
    ``QPolyKal`` in the MATLAB Tracker Component Library, but under a
    permutation of the state. For ``num_dims > 1`` this function is
    block-diagonal with one block per spatial dimension, so the state is
    interleaved: ``[x, vx, y, vy]``. ``QPolyKal`` is ``kron(Q1, diag(q0))``,
    which is derivative-major: ``[x, y, vx, vy]``. The two are not equal
    elementwise; for ``order=1, T=1, q=1, num_dims=2`` the largest
    elementwise difference is 0.6667. They agree after reordering the
    state (``Q_matlab = Q[p][:, p]`` with ``p = [0, 2, 1, 3]``). Neither is
    wrong, so do not change the numbers to make them match; the layout must
    agree with the state vector you propagate.

    ``q`` is a scalar shared by all dimensions here, whereas ``QPolyKal``
    accepts a per-dimension vector ``q0``.

    :func:`pytcl.dynamic_estimation.batch_estimation.two_point_diff_init`
    returns the derivative-major layout, so its output cannot be fed to this
    function's companion :func:`pytcl.dynamic_models.f_poly_kal` without
    reordering.
    """
    n = order + 1

    # Build 1D process noise matrix
    Q_1d = np.zeros((n, n), dtype=np.float64)

    # Using discrete white noise acceleration/jerk model
    # Q_ij = q * integral of (T^(n-1-i) / (n-1-i)!) * (T^(n-1-j) / (n-1-j)!) dt
    # This gives the standard polynomial Q matrix

    for i in range(n):
        for j in range(n):
            # Powers in Taylor expansion
            pi = n - 1 - i
            pj = n - 1 - j

            # Q[i,j] = q * T^(pi+pj+1) / ((pi+pj+1) * pi! * pj!)
            power = pi + pj + 1
            Q_1d[i, j] = (
                q * T**power / (power * math.factorial(pi) * math.factorial(pj))
            )

    if num_dims == 1:
        return Q_1d

    # Build block diagonal for multiple dimensions
    Q = np.zeros((n * num_dims, n * num_dims), dtype=np.float64)
    for d in range(num_dims):
        start = d * n
        end = start + n
        Q[start:end, start:end] = Q_1d

    return Q


def q_discrete_white_noise(
    dim: int,
    T: float,
    var: float,
    block_size: int = 1,
) -> NDArray[np.floating]:
    """
    Create discrete white noise process noise matrix.

    This is a general-purpose function for creating Q matrices where
    the noise enters at a specific derivative level.

    Parameters
    ----------
    dim : int
        Dimension of the noise (2 for CV, 3 for CA, etc.).
    T : float
        Time step in seconds.
    var : float
        Variance of the white noise.
    block_size : int, optional
        Number of independent dimensions (default: 1).

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix.

    Examples
    --------
    >>> # 2D state (position, velocity) with acceleration noise
    >>> Q = q_discrete_white_noise(dim=2, T=1.0, var=1.0)
    >>> Q
    array([[0.25, 0.5 ],
           [0.5 , 1.  ]])
    """
    # Discrete gain-vector model: a single random acceleration increment of
    # variance `var` enters at the highest derivative and integrates down, so
    # G[i] = T^(dim-i)/(dim-i)! and Q = var * G G^T.
    #
    # Dimensions 2 through 4 used to be written out as literal matrices and
    # anything above fell through to q_poly_kal -- which discretizes
    # *continuous* white noise and is a different model, off by about a factor
    # of four in the leading term at dim=5 (gh-26). This expression reproduces
    # the three literal blocks exactly and extends the same model upward.
    if dim < 2:
        raise ValueError(f"dim must be at least 2, got {dim}")

    gain = np.array(
        [T ** (dim - i) / factorial(dim - i) for i in range(dim)], dtype=np.float64
    )
    Q_1d = var * np.outer(gain, gain)

    if block_size == 1:
        return Q_1d

    # Build block diagonal
    Q = np.zeros((dim * block_size, dim * block_size), dtype=np.float64)
    for b in range(block_size):
        start = b * dim
        end = start + dim
        Q[start:end, start:end] = Q_1d

    return Q


def q_constant_velocity(
    T: float,
    sigma_a: float,
    num_dims: int = 3,
) -> NDArray[np.floating]:
    """
    Create process noise covariance for constant velocity model.

    Parameters
    ----------
    T : float
        Time step in seconds.
    sigma_a : float
        Standard deviation of acceleration noise [m/s²].
    num_dims : int, optional
        Number of spatial dimensions (default: 3).

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix.

    Examples
    --------
    >>> Q = q_constant_velocity(T=1.0, sigma_a=0.1, num_dims=2)
    >>> Q.shape
    (4, 4)

    See Also
    --------
    f_constant_velocity : State transition matrix for CV model.
    """
    var = sigma_a**2
    return q_discrete_white_noise(dim=2, T=T, var=var, block_size=num_dims)


def q_constant_acceleration(
    T: float,
    sigma_j: float,
    num_dims: int = 3,
) -> NDArray[np.floating]:
    """
    Create process noise covariance for constant acceleration model.

    Parameters
    ----------
    T : float
        Time step in seconds.
    sigma_j : float
        Standard deviation of jerk noise [m/s³].
    num_dims : int, optional
        Number of spatial dimensions (default: 3).

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix.

    Examples
    --------
    >>> Q = q_constant_acceleration(T=1.0, sigma_j=0.1, num_dims=2)
    >>> Q.shape
    (6, 6)

    See Also
    --------
    f_constant_acceleration : State transition matrix for CA model.
    """
    var = sigma_j**2
    return q_discrete_white_noise(dim=3, T=T, var=var, block_size=num_dims)


def q_continuous_white_noise(
    dim: int,
    T: float,
    spectral_density: float,
    block_size: int = 1,
) -> NDArray[np.floating]:
    """
    Create process noise matrix from continuous-time white noise model.

    This assumes the continuous-time process noise has spectral density q,
    and computes the discrete-time covariance via integration.

    Parameters
    ----------
    dim : int
        Dimension of the state per block.
    T : float
        Time step in seconds.
    spectral_density : float
        Spectral density of the continuous white noise.
    block_size : int, optional
        Number of independent dimensions (default: 1).

    Returns
    -------
    Q : ndarray
        Process noise covariance matrix.

    Notes
    -----
    For a continuous-time model with process noise spectral density q,
    the discrete-time process noise covariance is::

        Q = integral_0^T exp(A*t) * G * q * G' * exp(A'*t) dt

    This function computes this integral analytically for polynomial models.
    For dim=2 (constant velocity) this gives q*[[T^3/3, T^2/2], [T^2/2, T]],
    matching the Van Loan discretization. For the discrete white noise model
    (q*[[T^4/4, T^3/2], [T^3/2, T^2]]), use q_discrete_white_noise.
    """
    return q_poly_kal(order=dim - 1, T=T, q=spectral_density, num_dims=block_size)


__all__ = [
    "q_poly_kal",
    "q_discrete_white_noise",
    "q_constant_velocity",
    "q_constant_acceleration",
    "q_continuous_white_noise",
]
