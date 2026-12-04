"""
Lambert's problem solver.

Lambert's problem determines the orbit connecting two position vectors
given the time of flight. This is fundamental for orbital transfer
calculations, trajectory design, and orbit determination.

References
----------
- Vallado, D. A., "Fundamentals of Astrodynamics and Applications,"
  4th ed., Microcosm Press, 2013.
- Izzo, D., "Revisiting Lambert's problem," Celestial Mechanics and
  Dynamical Astronomy, 2015.
- Gooding, R. H., "A procedure for the solution of Lambert's
  orbital boundary-value problem," Celestial Mechanics, 1990.
"""

from typing import NamedTuple, Tuple

import numpy as np
from numpy.typing import NDArray

from pytcl.astronomical.orbital_mechanics import GM_EARTH

# |sin(dnu)| below which lambert_universal rejects a transfer angle near pi.
# The transfer plane and the chord term there carry a relative error of
# about eps / sin(dnu); see the Notes of lambert_universal.
_ANTIPODAL_SIN_TOL = 1e-7


class LambertSolution(NamedTuple):
    """Solution to Lambert's problem.

    Attributes
    ----------
    v1 : ndarray
        Velocity at first position (km/s), shape (3,).
    v2 : ndarray
        Velocity at second position (km/s), shape (3,).
    a : float
        Semi-major axis of transfer orbit (km).
    e : float
        Eccentricity of transfer orbit.
    tof : float
        Time of flight (seconds).
    """

    v1: NDArray[np.floating]
    v2: NDArray[np.floating]
    a: float
    e: float
    tof: float


def _stumpff_c2(psi: float) -> float:
    """Stumpff function c2(psi)."""
    if psi > 1e-6:
        # 1 - cos(x) = 2 sin^2(x / 2): no cancellation near x = 0 or 2 pi.
        return 2.0 * np.sin(np.sqrt(psi) / 2.0) ** 2 / psi
    elif psi < -1e-6:
        sqrt_neg_psi = np.sqrt(-psi)
        return (1 - np.cosh(sqrt_neg_psi)) / psi
    else:
        # Taylor series for small psi
        return 1 / 2 - psi / 24 + psi * psi / 720


def _stumpff_c3(psi: float) -> float:
    """Stumpff function c3(psi)."""
    if psi > 1e-6:
        sqrt_psi = np.sqrt(psi)
        return (sqrt_psi - np.sin(sqrt_psi)) / (psi * sqrt_psi)
    elif psi < -1e-6:
        sqrt_neg_psi = np.sqrt(-psi)
        return (np.sinh(sqrt_neg_psi) - sqrt_neg_psi) / ((-psi) * sqrt_neg_psi)
    else:
        # Taylor series for small psi
        return 1 / 6 - psi / 120 + psi * psi / 5040


def _long_way_y_tof(
    u: float, r1_mag: float, r2_mag: float, half_theta: float, A: float, mu: float
) -> Tuple[float, float]:
    """``y`` and the time of flight on the long way, for ``psi > pi^2``.

    ``u = pi - sqrt(psi) / 2``. For ``psi > 0``,
    ``y = r1 + r2 + 2 sqrt(r1 r2) cos(theta / 2) cos(sqrt(psi) / 2)`` on the
    long way, which cancels as ``psi -> 4 pi^2``; with
    ``1 - cos(a) cos(b) = sin^2((a + b) / 2) + sin^2((a - b) / 2)`` it is a
    sum of non-negative terms in ``u``. The Stumpff functions are likewise
    written in ``u``, so nothing is lost however close ``psi`` is to
    ``4 pi^2``.
    """
    s = 2.0 * (np.pi - u)
    sqrt_r1, sqrt_r2 = np.sqrt(r1_mag), np.sqrt(r2_mag)
    y = (r1_mag - r2_mag) ** 2 / (sqrt_r1 + sqrt_r2) ** 2 + 2.0 * sqrt_r1 * sqrt_r2 * (
        np.sin((half_theta + u) / 2.0) ** 2 + np.sin((half_theta - u) / 2.0) ** 2
    )
    c2 = 2.0 * np.sin(u) ** 2 / (s * s)
    c3 = (s + np.sin(2.0 * u)) / s**3
    with np.errstate(divide="ignore", over="ignore"):
        chi = np.sqrt(y / c2)
        tof = (chi**3 * c3 + A * np.sqrt(y)) / np.sqrt(mu)
    return float(y), float(tof)


def _solve_long_way_in_u(
    r1_mag: float,
    r2_mag: float,
    half_theta: float,
    A: float,
    mu: float,
    tof: float,
    tol: float,
    max_iter: int,
) -> float:
    """``y`` at the long-way root with ``psi > pi^2``, bisecting in ``u``.

    The time of flight decreases with ``u`` and is infinite at ``u = 0``;
    the bracket is halved geometrically while it spans more than a factor
    of 2, so roots down to ``u ~ 1e-300`` cost about 70 evaluations.
    """
    u_low, u_high = 1e-300, np.pi / 2.0
    for _ in range(max_iter):
        if u_high > 2.0 * u_low:
            u = np.sqrt(u_low * u_high)
        else:
            u = (u_low + u_high) / 2.0
        y, tof_calc = _long_way_y_tof(u, r1_mag, r2_mag, half_theta, A, mu)
        if abs(tof_calc - tof) < tol * tof:
            return y
        if tof_calc > tof:
            u_low = u
        else:
            u_high = u
    raise ValueError(f"Lambert's problem did not converge after {max_iter} iterations")


def lambert_universal(
    r1: NDArray[np.floating],
    r2: NDArray[np.floating],
    tof: float,
    mu: float = GM_EARTH,
    prograde: bool = True,
    low_path: bool = True,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> LambertSolution:
    """
    Solve Lambert's problem using universal variables.

    Given two position vectors and time of flight, determine the
    transfer orbit connecting them.

    Parameters
    ----------
    r1 : ndarray
        Initial position vector (km), shape (3,).
    r2 : ndarray
        Final position vector (km), shape (3,).
    tof : float
        Time of flight (seconds). Must be positive and finite.
    mu : float, optional
        Gravitational parameter (km^3/s^2). Default is Earth.
    prograde : bool, optional
        If True, use prograde (counterclockwise) transfer.
        If False, use retrograde transfer. Default True.
    low_path : bool, optional
        If True, use low energy (short way) transfer.
        If False, use high energy (long way) transfer. Default True.
    max_iter : int, optional
        Maximum iterations. Default 100.
    tol : float, optional
        Convergence tolerance on the time of flight, relative to ``tof``.
        Default 1e-12.

    Returns
    -------
    solution : LambertSolution
        Solution containing velocities and orbital parameters.

    Raises
    ------
    ValueError
        If ``r1`` or ``r2`` is not a 3-vector, ``tof`` is not positive and
        finite, ``r1`` and ``r2`` are collinear or nearly antipodal (see
        Notes), or the solution does not converge.

    Notes
    -----
    Exactly collinear ``r1`` and ``r2`` (``r1 x r2 = 0``) are rejected: the
    transfer plane is undefined. Nearly antipodal positions
    (``|sin(dnu)| = |r1 x r2| / (|r1| |r2|) < 1e-7`` with ``dnu`` near pi)
    are rejected too: the transfer plane and the chord term then carry a
    relative error of about ``eps / sin(dnu)``. The transfer angle comes
    from ``atan2(|r1 x r2|, r1 . r2)`` and the chord term from
    ``sqrt(2 |r1| |r2|) cos(dnu / 2)``, so nothing worse than that is lost.

    Accuracy was measured by propagating the returned ``v1`` with Kepler's
    equation in 60-digit arithmetic, for ``|r1| = 7000`` km,
    ``|r2| / |r1|`` from 0.8 to 2 and ``tof`` from 1500 to 8000 s. The worst
    relative miss of ``r2`` near pi (either ``low_path``) is 8.4e-8 at
    ``sin(dnu) = 1e-7``, 8.9e-9 at 1e-6, 9.4e-10 at 1e-5 and 6.4e-11 at
    1e-4. The short way near 0 and the long way near 2 pi are solved down
    to ``sin(dnu) = 1e-12``, with worst misses of 1.4e-11 and 3.4e-11. The
    long way near 2 pi is a nearly rectilinear orbit through the close
    neighborhood of the center (a periapsis of a few millimeters at
    ``sin(dnu) = 1e-5``): correct, though in practice it would hit the
    central body.

    On the long way with ``dnu > 3 pi / 2``, a root with ``psi > pi^2`` is
    found in ``u = pi - sqrt(psi) / 2``, where ``y`` and the Stumpff
    functions are sums without cancellation. Before v2.13 the ``psi`` iteration lost
    every digit of ``y`` there and raised "did not converge" for long-way
    transfers near 2 pi between nearly equal radii (166 of 484 cases with
    ``|r2| / |r1|`` from 0.9 to 1.1). Over ``|r2| / |r1|`` from 0.8 to 2,
    ``sin(dnu)`` from 1e-12 to 0.3 and ``tof`` from 1500 to 8000 s, all
    616 long-way cases now converge, with a worst Kepler miss of 1.2e-11.

    Fast hyperbolic transfers have their root below ``psi = -4 pi^2``, and
    the lower end of the bracket is widened until it contains it. Over 600
    random transfers with ``|r2|`` up to 40000 km and ``tof`` from 10 to
    1000 s, every case whose chord / ``tof`` is below 200 km/s converges.
    The worst Kepler miss is 6.0e-11. Above that speed, some 20 times
    Earth's escape speed, the time of flight cancels and some raise
    "did not converge".

    The solver covers a single revolution.

    Examples
    --------
    >>> r1 = np.array([5000, 10000, 2100])  # km
    >>> r2 = np.array([-14600, 2500, 7000])  # km
    >>> tof = 3600  # 1 hour
    >>> sol = lambert_universal(r1, r2, tof)
    >>> bool(np.allclose(sol.v1, [-5.9925, 1.9254, 3.2456], atol=1e-3))  # Curtis Ex. 5.2
    True
    """
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    if r1.shape != (3,) or r2.shape != (3,):
        raise ValueError(
            f"r1 and r2 must be 3-vectors, got shapes {r1.shape} and {r2.shape}"
        )

    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)

    cross = np.cross(r1, r2)
    cross_mag = np.linalg.norm(cross)
    # The angle between r1 and r2 in [0, pi]. atan2 keeps its relative
    # accuracy near 0 and pi, where arccos of the rounded cosine loses half
    # its digits.
    theta = np.arctan2(cross_mag, np.dot(r1, r2))

    # The transfer goes the short way (dnu = theta) or around the other
    # side (dnu = 2 pi - theta).
    short_way = (cross[2] >= 0) if prograde else (cross[2] < 0)
    if not low_path:
        short_way = not short_way

    if theta == 0.0:
        raise ValueError(
            "Cannot solve Lambert problem: transfer angle is zero (degenerate case)"
        )
    if cross_mag == 0.0:
        raise ValueError(
            "Cannot solve Lambert problem: r1 and r2 are collinear, so the "
            "transfer plane is undefined"
        )
    if cross_mag < _ANTIPODAL_SIN_TOL * r1_mag * r2_mag and theta > np.pi / 2:
        raise ValueError(
            "Cannot solve Lambert problem: r1 and r2 are within "
            "|sin(transfer angle)| < 1e-7 of antipodal, where the transfer "
            "plane has too few correct digits"
        )

    if not (np.isfinite(tof) and tof > 0):
        raise ValueError(f"tof must be positive and finite, got {tof}")

    # A = sin(dnu) sqrt(r1 r2 / (1 - cos(dnu))) = sqrt(2 r1 r2) cos(dnu / 2),
    # and cos(dnu / 2) = +-cos(theta / 2): no cancellation near dnu = pi.
    A = np.sqrt(2.0 * r1_mag * r2_mag) * np.cos(theta / 2.0)
    if not short_way:
        A = -A

    # Bisection on the universal variable psi over one revolution. On the
    # long way with theta < pi / 2, a root above psi = pi^2 is found in
    # u = pi - sqrt(psi) / 2 instead (see _long_way_y_tof): there y cancels
    # as psi approaches 4 pi^2. For theta >= pi / 2, cos(theta / 2) <= 0.71
    # bounds that cancellation to about 2 bits and psi is kept.
    psi = 0.0
    psi_low = -4 * np.pi * np.pi
    psi_high = 4 * np.pi * np.pi
    half_theta = theta / 2.0
    solved_in_u = False
    if not short_way and theta < np.pi / 2:
        psi_high = np.pi * np.pi
        if _long_way_y_tof(np.pi / 2.0, r1_mag, r2_mag, half_theta, A, mu)[1] < tof:
            y = _solve_long_way_in_u(
                r1_mag, r2_mag, half_theta, A, mu, tof, tol, max_iter
            )
            solved_in_u = True

    if not solved_in_u:
        # Fast hyperbolic transfers have their root below -4 pi^2; the time
        # of flight falls to 0 as psi -> -inf (or y turns negative on the
        # short way, which the bisection handles), so widen the bracket
        # until it contains the root. Doubling ends by psi ~ -5e5 at the
        # latest, where cosh overflows and the time of flight is NaN.
        while True:
            c2 = _stumpff_c2(psi_low)
            c3 = _stumpff_c3(psi_low)
            with np.errstate(over="ignore", invalid="ignore"):
                y = r1_mag + r2_mag + A * (psi_low * c3 - 1) / np.sqrt(c2)
                tof_low = (np.sqrt(y / c2) ** 3 * c3 + A * np.sqrt(y)) / np.sqrt(mu)
            if y < 0 or not tof_low > tof:
                break
            psi_high = psi_low
            psi_low *= 2.0
        psi = (psi_low + psi_high) / 2

        for _ in range(max_iter):
            c2 = _stumpff_c2(psi)
            c3 = _stumpff_c3(psi)

            y = r1_mag + r2_mag + A * (psi * c3 - 1) / np.sqrt(c2)

            if y < 0:
                psi_low = psi
                psi = (psi_low + psi_high) / 2
                continue

            chi = np.sqrt(y / c2)
            tof_calc = (chi**3 * c3 + A * np.sqrt(y)) / np.sqrt(mu)

            if abs(tof_calc - tof) < tol * tof:
                break

            if tof_calc <= tof:
                psi_low = psi
            else:
                psi_high = psi

            psi = (psi_low + psi_high) / 2

        else:
            raise ValueError(
                f"Lambert's problem did not converge after {max_iter} iterations"
            )

    # Compute f, g, f_dot, g_dot
    f = 1 - y / r1_mag
    g = A * np.sqrt(y / mu)
    g_dot = 1 - y / r2_mag

    # Compute velocities
    v1 = (r2 - f * r1) / g
    v2 = (g_dot * r2 - r1) / g

    # Compute orbital elements of transfer orbit
    # Semi-major axis from energy
    v1_mag = np.linalg.norm(v1)
    energy = v1_mag * v1_mag / 2 - mu / r1_mag
    if abs(energy) > 1e-10:
        a = -mu / (2 * energy)
    else:
        a = np.inf

    # Eccentricity from angular momentum and energy
    h = np.cross(r1, v1)
    h_mag = np.linalg.norm(h)
    if abs(energy) > 1e-10:
        ecc = np.sqrt(1 + 2 * energy * h_mag * h_mag / (mu * mu))
    else:
        ecc = 1.0

    return LambertSolution(v1=v1, v2=v2, a=a, e=ecc, tof=tof)


def lambert_izzo(
    r1: NDArray[np.floating],
    r2: NDArray[np.floating],
    tof: float,
    mu: float = GM_EARTH,
    prograde: bool = True,
    multi_rev: int = 0,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> LambertSolution:
    """
    Solve Lambert's problem using Izzo's algorithm.

    This is a more robust algorithm that handles multi-revolution
    transfers and edge cases better than the universal variable method.

    Parameters
    ----------
    r1 : ndarray
        Initial position vector (km), shape (3,).
    r2 : ndarray
        Final position vector (km), shape (3,).
    tof : float
        Time of flight (seconds).
    mu : float, optional
        Gravitational parameter (km^3/s^2). Default is Earth.
    prograde : bool, optional
        If True, use prograde transfer. Default True.
    multi_rev : int, optional
        Number of complete revolutions. Default 0 (direct transfer).
    max_iter : int, optional
        Maximum iterations. Default 100.
    tol : float, optional
        Convergence tolerance. Default 1e-10.

    Returns
    -------
    solution : LambertSolution
        Solution containing velocities and orbital parameters.

    Notes
    -----
    For multi-revolution transfers, there may be two solutions
    (low and high energy). This returns the low energy solution.

    Raises
    ------
    ValueError
        If the iteration does not converge (e.g. the requested time of
        flight is below the minimum for the requested number of
        revolutions).
    """
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)

    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)

    # Unit vectors
    r1_hat = r1 / r1_mag
    r2_hat = r2 / r2_mag

    # Cross product for angular momentum direction
    cross = np.cross(r1, r2)
    cross_mag = np.linalg.norm(cross)
    if cross_mag < 1e-10:
        raise ValueError("Cannot solve Lambert problem: collinear positions")
    h_hat = cross / cross_mag

    # Transfer angle
    cos_dnu = np.dot(r1_hat, r2_hat)
    cos_dnu = np.clip(cos_dnu, -1, 1)

    # Determine direction and actual orbit normal
    if prograde:
        if h_hat[2] >= 0:
            dnu = np.arccos(cos_dnu)
            n_hat = h_hat
        else:
            dnu = 2 * np.pi - np.arccos(cos_dnu)
            n_hat = -h_hat
    else:
        if h_hat[2] < 0:
            dnu = np.arccos(cos_dnu)
            n_hat = h_hat
        else:
            dnu = 2 * np.pi - np.arccos(cos_dnu)
            n_hat = -h_hat

    # Geometry parameters
    c = np.sqrt(r1_mag * r1_mag + r2_mag * r2_mag - 2 * r1_mag * r2_mag * np.cos(dnu))
    s = (r1_mag + r2_mag + c) / 2

    # Lambda parameter (negative for transfer angles > pi)
    lam = np.sqrt(r1_mag * r2_mag) * np.cos(dnu / 2) / s

    # Non-dimensional time of flight
    T = np.sqrt(2 * mu / s**3) * tof

    def tof_from_x(x: float) -> Tuple[float, float]:
        """Izzo (2015) time-of-flight equation. Returns (T(x), y(x))."""
        y = np.sqrt(1.0 - lam * lam * (1.0 - x * x))
        if abs(1.0 - x) < 1e-13 and multi_rev == 0:
            # Parabolic limit
            return (2.0 / 3.0) * (1.0 - lam**3), y
        if x < 1.0:
            psi = np.arccos(np.clip(x * y + lam * (1.0 - x * x), -1.0, 1.0))
        else:
            psi = np.arccosh(x * y - lam * (x * x - 1.0))
        one_m_x2 = 1.0 - x * x
        T_x = ((psi + multi_rev * np.pi) / np.sqrt(abs(one_m_x2)) - x + lam * y) / (
            one_m_x2
        )
        return T_x, y

    # Initial guess (Izzo 2015)
    T00 = np.arccos(lam) + lam * np.sqrt(1.0 - lam * lam)
    T0 = T00 + multi_rev * np.pi
    T1 = (2.0 / 3.0) * (1.0 - lam**3)
    if multi_rev == 0:
        if T >= T0:
            x = (T0 / T) ** (2.0 / 3.0) - 1.0
        elif T < T1:
            x = 2.5 * T1 * (T1 - T) / (T * (1.0 - lam**5)) + 1.0
        else:
            x = (T0 / T) ** (np.log2(T1 / T0)) - 1.0
    else:
        # Low-energy (left branch) starter for multi-revolution transfers
        tmp = ((multi_rev * np.pi + np.pi) / (8.0 * T)) ** (2.0 / 3.0)
        x = (tmp - 1.0) / (tmp + 1.0)

    # Householder third-order iteration (Izzo 2015, eq. 22 derivatives)
    converged = False
    y = np.sqrt(1.0 - lam * lam * (1.0 - x * x))
    for _ in range(max_iter):
        T_x, y = tof_from_x(x)
        delta = T_x - T
        if abs(delta) < tol:
            converged = True
            break

        one_m_x2 = 1.0 - x * x
        dT = (3.0 * T_x * x - 2.0 + 2.0 * lam**3 * x / y) / one_m_x2
        ddT = (3.0 * T_x + 5.0 * x * dT + 2.0 * (1.0 - lam * lam) * lam**3 / y**3) / (
            one_m_x2
        )
        dddT = (
            7.0 * x * ddT + 8.0 * dT - 6.0 * (1.0 - lam * lam) * lam**5 * x / y**5
        ) / one_m_x2

        dT2 = dT * dT
        denom = dT * (dT2 - delta * ddT) + dddT * delta * delta / 6.0
        if denom == 0.0:
            break
        x_new = x - delta * (dT2 - delta * ddT / 2.0) / denom
        if multi_rev > 0 or x_new <= -1.0:
            # Keep elliptic for multi-rev; never allow x <= -1
            x_new = max(x_new, -1.0 + 1e-12)
        if multi_rev > 0:
            x_new = min(x_new, 1.0 - 1e-12)
        if abs(x_new - x) < 1e-14:
            x = x_new
            T_x, y = tof_from_x(x)
            converged = abs(T_x - T) < max(tol, 1e-9 * T)
            break
        x = x_new
    else:
        T_x, y = tof_from_x(x)
        converged = abs(T_x - T) < max(tol, 1e-9 * T)

    if not converged:
        raise ValueError(
            f"Izzo Lambert solver did not converge after {max_iter} iterations"
        )

    # Compute velocities (Izzo 2015)
    gamma = np.sqrt(mu * s / 2)

    rho = (r1_mag - r2_mag) / c
    sigma = np.sqrt(1 - rho * rho)

    # Radial and transverse velocity components
    v_r1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / r1_mag
    v_r2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / r2_mag

    v_t1 = gamma * sigma * (y + lam * x) / r1_mag
    v_t2 = gamma * sigma * (y + lam * x) / r2_mag

    # Construct velocity vectors using the actual orbit normal
    t1_hat = np.cross(n_hat, r1_hat)
    t2_hat = np.cross(n_hat, r2_hat)

    v1 = v_r1 * r1_hat + v_t1 * t1_hat
    v2 = v_r2 * r2_hat + v_t2 * t2_hat

    # Compute orbital elements
    energy = np.linalg.norm(v1) ** 2 / 2 - mu / r1_mag
    if abs(energy) > 1e-10:
        a = -mu / (2 * energy)
    else:
        a = np.inf

    h_vec = np.cross(r1, v1)
    h_mag = np.linalg.norm(h_vec)
    if abs(energy) > 1e-10:
        ecc = np.sqrt(1 + 2 * energy * h_mag * h_mag / (mu * mu))
    else:
        ecc = 1.0

    return LambertSolution(v1=v1, v2=v2, a=a, e=ecc, tof=tof)


def minimum_energy_transfer(
    r1: NDArray[np.floating],
    r2: NDArray[np.floating],
    mu: float = GM_EARTH,
    prograde: bool = True,
) -> Tuple[float, LambertSolution]:
    """
    Compute minimum energy transfer between two positions.

    Parameters
    ----------
    r1 : ndarray
        Initial position vector (km).
    r2 : ndarray
        Final position vector (km).
    mu : float, optional
        Gravitational parameter (km^3/s^2).
    prograde : bool, optional
        If True, use prograde transfer.

    Returns
    -------
    tof_min : float
        Minimum energy time of flight (seconds).
    solution : LambertSolution
        Lambert solution at minimum energy.
    """
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)

    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)

    # Chord
    cross = np.cross(r1, r2)
    cos_dnu = np.dot(r1, r2) / (r1_mag * r2_mag)
    c = np.sqrt(r1_mag**2 + r2_mag**2 - 2 * r1_mag * r2_mag * cos_dnu)

    # Semi-perimeter
    s = (r1_mag + r2_mag + c) / 2

    # Minimum energy semi-major axis
    a_min = s / 2

    # Transfer-angle sense, mirrored from lambert_universal's own dnu
    # convention (which this function calls below at its default
    # low_path=True) so beta's branch matches the orbit that solve will
    # actually return.
    long_way = (cross[2] < 0) if prograde else (cross[2] >= 0)

    # Minimum energy time of flight (parabolic-referenced ellipse).
    # beta_e's sign flips for a transfer angle > pi: Vallado, "Fundamentals
    # of Astrodynamics and Applications," 4th ed., Sec. 7.6.1 (Eq. 7-38);
    # Battin, "Astronautical Guidance," Ch. 3.3 (Eq. 3.23). The MATLAB TCL
    # counterpart (Astronomical_Code/orbVelDet2PtMinEng.m) only ever solves
    # the short-way (dnu < pi) case, so it has no such branch to transcribe.
    alpha = 2 * np.arcsin(np.sqrt(s / (2 * a_min)))
    beta = 2 * np.arcsin(np.sqrt((s - c) / (2 * a_min)))
    if long_way:
        beta = -beta

    tof_min = np.sqrt(a_min**3 / mu) * (alpha - np.sin(alpha) - (beta - np.sin(beta)))

    # Solve Lambert at minimum energy TOF
    solution = lambert_universal(r1, r2, tof_min, mu, prograde)

    return tof_min, solution


def hohmann_transfer(
    r1: float,
    r2: float,
    mu: float = GM_EARTH,
) -> Tuple[float, float, float]:
    """
    Compute Hohmann transfer between two circular orbits.

    Parameters
    ----------
    r1 : float
        Initial orbit radius (km).
    r2 : float
        Final orbit radius (km).
    mu : float, optional
        Gravitational parameter (km^3/s^2).

    Returns
    -------
    dv1 : float
        Delta-v at first burn (km/s).
    dv2 : float
        Delta-v at second burn (km/s).
    tof : float
        Transfer time of flight (seconds).

    Examples
    --------
    >>> dv1, dv2, tof = hohmann_transfer(6678, 42164)  # LEO to GEO
    >>> print(f"Total dv = {dv1 + dv2:.3f} km/s")
    Total dv = 3.893 km/s
    """
    # Transfer orbit semi-major axis
    a_transfer = (r1 + r2) / 2

    # Circular velocities
    v1_circ = np.sqrt(mu / r1)
    v2_circ = np.sqrt(mu / r2)

    # Transfer orbit velocities at periapsis and apoapsis
    v1_transfer = np.sqrt(mu * (2 / r1 - 1 / a_transfer))
    v2_transfer = np.sqrt(mu * (2 / r2 - 1 / a_transfer))

    # Delta-v's
    dv1 = abs(v1_transfer - v1_circ)
    dv2 = abs(v2_circ - v2_transfer)

    # Transfer time (half orbital period)
    tof = np.pi * np.sqrt(a_transfer**3 / mu)

    return dv1, dv2, tof


def bi_elliptic_transfer(
    r1: float,
    r2: float,
    r_intermediate: float,
    mu: float = GM_EARTH,
) -> Tuple[float, float, float, float]:
    """
    Compute bi-elliptic transfer between two circular orbits.

    Parameters
    ----------
    r1 : float
        Initial orbit radius (km).
    r2 : float
        Final orbit radius (km).
    r_intermediate : float
        Intermediate apoapsis radius (km). Must be > max(r1, r2).
    mu : float, optional
        Gravitational parameter (km^3/s^2).

    Returns
    -------
    dv1 : float
        Delta-v at first burn (km/s).
    dv2 : float
        Delta-v at intermediate apoapsis (km/s).
    dv3 : float
        Delta-v at final circularization (km/s).
    tof : float
        Total transfer time (seconds).
    """
    if r_intermediate < max(r1, r2):
        raise ValueError("Intermediate radius must be greater than both orbit radii")

    # First transfer ellipse
    a1 = (r1 + r_intermediate) / 2
    v1_circ = np.sqrt(mu / r1)
    v1_transfer = np.sqrt(mu * (2 / r1 - 1 / a1))
    v_int_1 = np.sqrt(mu * (2 / r_intermediate - 1 / a1))

    # Second transfer ellipse
    a2 = (r_intermediate + r2) / 2
    v_int_2 = np.sqrt(mu * (2 / r_intermediate - 1 / a2))
    v2_transfer = np.sqrt(mu * (2 / r2 - 1 / a2))
    v2_circ = np.sqrt(mu / r2)

    # Delta-v's
    dv1 = abs(v1_transfer - v1_circ)
    dv2 = abs(v_int_2 - v_int_1)
    dv3 = abs(v2_circ - v2_transfer)

    # Transfer times
    tof1 = np.pi * np.sqrt(a1**3 / mu)
    tof2 = np.pi * np.sqrt(a2**3 / mu)
    tof = tof1 + tof2

    return dv1, dv2, dv3, tof


__all__ = [
    "LambertSolution",
    "lambert_universal",
    "lambert_izzo",
    "minimum_energy_transfer",
    "hohmann_transfer",
    "bi_elliptic_transfer",
]
