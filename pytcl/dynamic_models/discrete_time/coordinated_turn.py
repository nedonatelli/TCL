"""
Coordinated turn motion models.

This module provides state transition matrices for 2D and 3D coordinated
turn models, commonly used for tracking maneuvering aircraft.
"""

import math

import numpy as np
from numpy.typing import NDArray

# (sin(x) - x) / x**2 = sum_{k>=1} (-1)**k x**(2k-1) / (2k+1)!; below
# |x| = 1 the direct quotient loses about log10(1/x**2) digits to cancellation.
_SIN_MINUS_X_SERIES = np.array(
    [(-1.0) ** k / math.factorial(2 * k + 1) for k in range(10, 0, -1)]
)


def _sin_minus_x_over_x_squared(x: float) -> float:
    """``(sin(x) - x) / x**2``, accurate for every ``x`` (0 at ``x = 0``)."""
    if abs(x) < 1.0:
        # Truncation after k = 10 is below 1e-22 relative at |x| = 1.
        return float(x * np.polyval(_SIN_MINUS_X_SERIES, x * x)) + 0.0
    return float((np.sin(x) - x) / (x * x))


def _position_quotients(T: float, omega: float) -> tuple[float, float]:
    """``sin(wT)/w`` and ``(1 - cos(wT))/w``, accurate for every ``omega``.

    Written through ``sinc`` so they are finite and exact down to
    ``omega == 0``, where they are ``T`` and ``0``.
    """
    half = omega * T / 2.0
    s_over_w = T * np.sinc(omega * T / np.pi)
    c_over_w = T * np.sin(half) * np.sinc(half / np.pi)
    # + 0.0 turns the -0.0 that omega == -0.0 would give into +0.0
    return float(s_over_w) + 0.0, float(c_over_w) + 0.0


def f_coord_turn_2d(
    T: float,
    omega: float,
    state_type: str = "position_velocity",
) -> NDArray[np.floating]:
    """
    Create state transition matrix for 2D coordinated turn model.

    In a coordinated turn, the target moves in a circular arc with constant
    turn rate (angular velocity omega).

    Parameters
    ----------
    T : float
        Time step in seconds.
    omega : float
        Turn rate in radians per second.
        Positive = counterclockwise, negative = clockwise.
    state_type : str, optional
        State vector composition:
        - 'position_velocity': [x, vx, y, vy] (default)
        - 'position_velocity_omega': [x, vx, y, vy, omega]

    Returns
    -------
    F : ndarray
        State transition matrix.

    Examples
    --------
    >>> import numpy as np
    >>> # Constant velocity (omega=0) reduces to CV model
    >>> F = f_coord_turn_2d(T=1.0, omega=0.0)
    >>> F
    array([[1., 1., 0., 0.],
           [0., 1., 0., 0.],
           [0., 0., 1., 1.],
           [0., 0., 0., 1.]])

    >>> # 90 deg/s turn rate
    >>> F = f_coord_turn_2d(T=1.0, omega=np.pi/2)

    Notes
    -----
    For the 2D coordinated turn, the dynamics are:
        x' = x + (sin(omega*T)/omega)*vx - ((1-cos(omega*T))/omega)*vy
        vx' = cos(omega*T)*vx - sin(omega*T)*vy
        y' = y + ((1-cos(omega*T))/omega)*vx + (sin(omega*T)/omega)*vy
        vy' = sin(omega*T)*vx + cos(omega*T)*vy

    At ``omega == 0`` the position coupling terms reduce to ``T`` and ``0``
    (the CV model). MATLAB's ``FCoordTurn2D`` evaluates ``sin(wT)/w`` and
    ``(1-cos(wT))/w`` directly, and the latter cancels catastrophically for
    small ``omega*T`` (it returns 0 at ``omega=1e-9``, ``T=3.7``, where the
    value is 6.8e-9). Here they are computed as ``T*sinc(wT/pi)`` and
    ``T*sin(wT/2)*sinc(wT/(2*pi))``, which are accurate for every ``omega``.
    The velocity block rotates by ``omega*T`` however small.

    See Also
    --------
    f_coord_turn_3d : 3D coordinated turn model.
    """
    sin_wT = np.sin(omega * T)
    cos_wT = np.cos(omega * T)

    s_over_w, c_minus_1_over_w = _position_quotients(T, omega)

    # 0.0 - x rather than -x keeps the omega == 0 entries +0.0
    neg_c = 0.0 - c_minus_1_over_w
    neg_sin = 0.0 - sin_wT

    if state_type == "position_velocity_omega":
        # State: [x, vx, y, vy, omega]
        F = np.array(
            [
                [1, s_over_w, 0, neg_c, 0],
                [0, cos_wT, 0, neg_sin, 0],
                [0, c_minus_1_over_w, 1, s_over_w, 0],
                [0, sin_wT, 0, cos_wT, 0],
                [0, 0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
    else:
        # State: [x, vx, y, vy]
        F = np.array(
            [
                [1, s_over_w, 0, neg_c],
                [0, cos_wT, 0, neg_sin],
                [0, c_minus_1_over_w, 1, s_over_w],
                [0, sin_wT, 0, cos_wT],
            ],
            dtype=np.float64,
        )

    return F


def f_coord_turn_3d(
    T: float,
    omega: float,
    state_type: str = "position_velocity",
) -> NDArray[np.floating]:
    """
    Create state transition matrix for 3D coordinated turn model.

    In the 3D case, the turn occurs in the x-y plane while z motion
    follows constant velocity dynamics.

    Parameters
    ----------
    T : float
        Time step in seconds.
    omega : float
        Turn rate in radians per second (in x-y plane).
    state_type : str, optional
        State vector composition:
        - 'position_velocity': [x, vx, y, vy, z, vz] (default)
        - 'position_velocity_omega': [x, vx, y, vy, z, vz, omega]

    Returns
    -------
    F : ndarray
        State transition matrix.

    Examples
    --------
    >>> F = f_coord_turn_3d(T=1.0, omega=0.1)
    >>> F.shape
    (6, 6)

    See Also
    --------
    f_coord_turn_2d : 2D coordinated turn model.
    """
    # Get 2D coordinated turn matrix
    if state_type == "position_velocity_omega":
        F_2d = f_coord_turn_2d(T, omega, "position_velocity_omega")
        # Expand to 3D: insert z, vz before omega
        n = 7
        F = np.zeros((n, n), dtype=np.float64)

        # Copy x, vx, y, vy block (4x4 from top-left of F_2d, excluding omega)
        F[:2, :2] = F_2d[:2, :2]  # x, vx
        F[:2, 2:4] = F_2d[:2, 2:4]  # coupling to y, vy
        F[2:4, :2] = F_2d[2:4, :2]  # y, vy coupling to x, vx
        F[2:4, 2:4] = F_2d[2:4, 2:4]  # y, vy

        # z dynamics (constant velocity)
        F[4, 4] = 1.0
        F[4, 5] = T
        F[5, 5] = 1.0

        # omega unchanged
        F[6, 6] = 1.0
    else:
        F_2d = f_coord_turn_2d(T, omega, "position_velocity")
        # Expand to 3D
        n = 6
        F = np.zeros((n, n), dtype=np.float64)

        # Copy 2D turn model for x, vx, y, vy
        F[:4, :4] = F_2d

        # z dynamics (constant velocity)
        F[4, 4] = 1.0
        F[4, 5] = T
        F[5, 5] = 1.0

    return F


def f_coord_turn_polar(
    T: float,
    omega: float,
    speed: float,
) -> NDArray[np.floating]:
    """
    Create state transition matrix for coordinated turn in polar form.

    State vector is [x, y, heading, speed, turn_rate].

    Parameters
    ----------
    T : float
        Time step in seconds.
    omega : float
        Turn rate in radians per second.
    speed : float
        Speed magnitude in m/s.

    Returns
    -------
    F : ndarray
        State transition matrix of shape (5, 5).

    Notes
    -----
    The state is [x, y, psi, v, omega] where:
    - psi is heading angle
    - v is speed magnitude
    - omega is turn rate

    **This is not the Jacobian of the polar coordinated-turn propagation.**
    The true Jacobian depends on heading, and this function is not given one --
    ``psi`` is absent from the signature, so no such matrix can be produced
    (gh-25). The turn-rate column is where it shows. At T=1 s, v=100 m/s,
    omega=0.1 rad/s, against numerical differentiation of the exact
    propagation::

        heading    d(x')/d(omega)        d(y')/d(omega)
                   true     returned     true     returned
          0 deg    -3.33     -49.96      49.88     -1.67
         30 deg   -27.82     -49.96      41.53     -1.67
         90 deg   -49.88     -49.96      -3.33     -1.67

    The returned values are close to the truth at 90 degrees and wrong
    elsewhere, which is the signature of a Jacobian frozen at one heading
    rather than evaluated at the current one.

    Use it as a coarse transition matrix, not as an EKF linearization. For a
    filter, differentiate the nonlinear propagation at the current state.

    Every entry uses a cancellation-free form: ``sin(wT)/w`` and
    ``(1-cos(wT))/w`` through ``sinc``, ``(cos(wT)-1)/w**2`` as
    ``-(T**2/2)*sinc(wT/2pi)**2``, and ``(sin(wT)-wT)/w**2`` from its Taylor
        series for ``|wT| < 1``. The entries match mpmath to 3e-16 relative for
    ``omega`` from 0 to 1 (tested down to 1e-300), and are finite with no
    ``-0.0`` at subnormal ``omega``, where ``omega*T`` is quantized and the
    entries are only a few bits accurate. At ``omega == 0`` the speed-coupling entry
    ``F[0, 4]`` is ``-speed*T**2/2``, the limit of the formula; an earlier
    ``|omega| < 1e-10`` cutoff returned 0 there.

    Examples
    --------
    >>> F = f_coord_turn_polar(T=1.0, omega=0.1, speed=100.0)
    >>> F.shape
    (5, 5)
    """
    s_over_w, c_over_w = _position_quotients(T, omega)
    # (cos(wT)-1)/w**2 and (sin(wT)-wT)/w**2, both finite at omega == 0
    # (-T**2/2 and 0). 0.0 - x keeps the zero entries +0.0.
    half_sinc = np.sinc(omega * T / (2.0 * np.pi))
    d_x_d_omega = 0.0 - speed * (T * T / 2.0) * half_sinc**2
    d_y_d_omega = speed * T * T * _sin_minus_x_over_x_squared(omega * T) + 0.0

    # Position changes due to curved path
    # This is a simplified linearization
    F = np.array(
        [
            [1, 0, 0, s_over_w, d_x_d_omega],
            [0, 1, 0, c_over_w, d_y_d_omega],
            [0, 0, 1, 0, T],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ],
        dtype=np.float64,
    )

    return F


__all__ = [
    "f_coord_turn_2d",
    "f_coord_turn_3d",
    "f_coord_turn_polar",
]
