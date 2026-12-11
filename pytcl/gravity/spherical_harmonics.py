"""
Spherical harmonic functions for geophysical models.

Spherical harmonics are used to represent gravitational and magnetic
fields on a sphere. This module provides functions for evaluating
associated Legendre polynomials and spherical harmonic expansions.

References
----------
- W. A. Heiskanen and H. Moritz, "Physical Geodesy," W. H. Freeman, 1967.
- O. Montenbruck and E. Gill, "Satellite Orbits," Springer, 2000.
"""

import logging
import math
from functools import lru_cache
from typing import Any, Optional, Tuple

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from pytcl.coordinate_systems import geodetic2ecef
from pytcl.core.constants import WGS84

# Module logger
_logger = logging.getLogger("pytcl.gravity.spherical_harmonics")

# Max cached (n_max, m_max, x) combinations. Keys use x exactly: rounding
# it (12 decimals before v2.13) cost up to ~1e-12 relative everywhere and
# snapped x within 5e-13 of +-1 onto the pole.
_LEGENDRE_CACHE_MAXSIZE = 64


@lru_cache(maxsize=_LEGENDRE_CACHE_MAXSIZE)
def _associated_legendre_cached(
    n_max: int,
    m_max: int,
    x: float,
    normalized: bool,
) -> tuple[tuple[np.ndarray[Any, Any], ...], ...]:
    """Cached Legendre polynomial computation (internal).

    Returns tuple of tuples for hashability.
    """
    P = np.zeros((n_max + 1, m_max + 1))
    u = np.sqrt(1 - x * x)

    P[0, 0] = 1.0

    for m in range(1, m_max + 1):
        if normalized:
            # Geodesy full normalization includes sqrt(2 - delta_0m); the
            # sectoral recursion factor is sqrt(3) for m = 1 and
            # sqrt((2m+1)/(2m)) for m > 1 (Holmes & Featherstone 2002).
            factor = np.sqrt(3.0) if m == 1 else np.sqrt((2 * m + 1) / (2 * m))
            P[m, m] = u * factor * P[m - 1, m - 1]
        else:
            P[m, m] = (2 * m - 1) * u * P[m - 1, m - 1]

    for m in range(m_max):
        if m + 1 <= n_max:
            if normalized:
                P[m + 1, m] = x * np.sqrt(2 * m + 3) * P[m, m]
            else:
                P[m + 1, m] = x * (2 * m + 1) * P[m, m]

    for m in range(m_max + 1):
        for n in range(m + 2, n_max + 1):
            if normalized:
                a_nm = np.sqrt((4 * n * n - 1) / (n * n - m * m))
                b_nm = np.sqrt(((n - 1) ** 2 - m * m) / (4 * (n - 1) ** 2 - 1))
                P[n, m] = a_nm * (x * P[n - 1, m] - b_nm * P[n - 2, m])
            else:
                P[n, m] = (
                    (2 * n - 1) * x * P[n - 1, m] - (n + m - 1) * P[n - 2, m]
                ) / (n - m)

    # Convert to tuple of tuples for hashability
    return tuple(tuple(row) for row in P)


def associated_legendre(
    n_max: int,
    m_max: int,
    x: float,
    normalized: bool = True,
) -> NDArray[np.floating]:
    """
    Compute associated Legendre polynomials P_n^m(x).

    Uses the recursive algorithm for numerical stability.

    Parameters
    ----------
    n_max : int
        Maximum degree.
    m_max : int
        Maximum order (must be <= n_max).
    x : float
        Argument, typically cos(colatitude). Must be in [-1, 1].
    normalized : bool, optional
        If True, return fully normalized (geodetic) coefficients.
        Default True.

    Returns
    -------
    P : ndarray
        Array of shape (n_max+1, m_max+1) containing P_n^m(x).

    Notes
    -----
    The fully normalized (geodesy convention) associated Legendre
    functions include the factor sqrt((2 - delta_0m)(2n+1)(n-m)!/(n+m)!)
    and satisfy:

    .. math::

        \\int_{-1}^{1} [\\bar{P}_n^m(x)]^2 dx = 2(2 - \\delta_{0m})

    Results are cached for repeated queries with the same parameters;
    the cache key uses ``x`` exactly.

    Examples
    --------
    >>> P = associated_legendre(2, 2, 0.5)
    >>> float(round(P[2, 0], 6))  # Fully normalized: sqrt(5) * (3x^2 - 1)/2
    -0.279508
    """
    if m_max > n_max:
        raise ValueError("m_max must be <= n_max")
    if not -1 <= x <= 1:
        raise ValueError("x must be in [-1, 1]")

    cached = _associated_legendre_cached(n_max, m_max, float(x), normalized)
    return np.array(cached)


def associated_legendre_derivative(
    n_max: int,
    m_max: int,
    x: float,
    P: Optional[NDArray[np.floating]] = None,
    normalized: bool = True,
) -> NDArray[np.floating]:
    """
    Compute derivatives of associated Legendre polynomials dP_n^m/dx.

    Parameters
    ----------
    n_max : int
        Maximum degree.
    m_max : int
        Maximum order.
    x : float
        Argument in [-1, 1].
    P : ndarray, optional
        Precomputed P_n^m values. If None, computed internally.
    normalized : bool, optional
        If True, use fully normalized functions. Default True.

    Returns
    -------
    dP : ndarray
        Array of shape (n_max+1, m_max+1) containing dP_n^m/dx.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.cos(np.radians(45))  # cos of 45 degrees
    >>> dP = associated_legendre_derivative(2, 2, x)
    >>> dP.shape
    (3, 3)
    >>> abs(dP[0, 0]) < 1e-10  # dP_0^0/dx = 0
    True
    """
    if P is None:
        P = associated_legendre(n_max, m_max, x, normalized)

    dP = np.zeros((n_max + 1, m_max + 1))

    # Handle x = ±1 specially (poles)
    if abs(abs(x) - 1) < 1e-14:
        # At poles, derivatives need special handling
        # For now, return zeros (valid for m > 0)
        return dP

    u2 = 1 - x * x  # sin^2(theta)

    for n in range(n_max + 1):
        for m in range(min(n, m_max) + 1):
            if n == 0:
                dP[n, m] = 0.0
            elif normalized:
                # (1-x^2) dP_nm/dx = f_nm * P_(n-1)m - n*x*P_nm with
                # f_nm = sqrt((n^2-m^2)(2n+1)/(2n-1)); f_nn = 0 covers m == n
                f_nm = np.sqrt((n * n - m * m) * (2 * n + 1) / (2 * n - 1))
                P_prev = P[n - 1, m] if m <= n - 1 else 0.0
                dP[n, m] = (f_nm * P_prev - n * x * P[n, m]) / u2
            else:
                # (1-x^2) dP_nm/dx = (n+m) P_(n-1)m - n*x*P_nm
                P_prev = P[n - 1, m] if m <= n - 1 else 0.0
                dP[n, m] = ((n + m) * P_prev - n * x * P[n, m]) / u2

    return dP


def spherical_harmonic_sum(
    lat: float,
    lon: float,
    r: float,
    C: NDArray[np.floating],
    S: NDArray[np.floating],
    R: float,
    GM: float,
    n_max: Optional[int] = None,
) -> Tuple[float, float, float]:
    """
    Evaluate spherical harmonic expansion for a scalar field.

    Computes the value and gradient of a field represented by
    spherical harmonic coefficients C_nm and S_nm.

    Parameters
    ----------
    lat : float
        Geocentric latitude in radians.
    lon : float
        Longitude in radians.
    r : float
        Radial distance from center of mass.
    C : ndarray
        Cosine coefficients C_nm, shape (n_max+1, n_max+1).
    S : ndarray
        Sine coefficients S_nm, shape (n_max+1, n_max+1).
    R : float
        Reference radius (e.g., Earth's equatorial radius).
    GM : float
        Gravitational parameter (G * M).
    n_max : int, optional
        Maximum degree to use. Default uses full coefficient array.

    Returns
    -------
    V : float
        Potential value.
    dV_r : float
        Radial derivative dV/dr.
    dV_lat : float
        Latitudinal derivative (1/r) * dV/dlat.

    Notes
    -----
    .. warning::
       This routine forms ``Pbar_nm`` directly, so the ``sin(theta)**m`` factor
       underflows at very high order. It is reliable through ``n_max = 1600``
       but becomes unstable at EGM2008's degree 2190 -- at colatitude 30
       degrees on the reference sphere it returns a value twelve orders of
       magnitude too large. Use
       :func:`spherical_harmonic_sum_high_degree` for models above about
       degree 1600; it is also roughly four times faster there.

    The spherical harmonic expansion of the gravitational potential is:

    .. math::

        V = \\frac{GM}{r} \\sum_{n=0}^{N} \\left(\\frac{R}{r}\\right)^n
            \\sum_{m=0}^{n} \\bar{P}_n^m(\\sin\\phi)
            (C_{nm}\\cos m\\lambda + S_{nm}\\sin m\\lambda)

    Examples
    --------
    >>> import numpy as np
    >>> # Simple monopole (degree 0 only)
    >>> C = np.array([[1.0]])
    >>> S = np.array([[0.0]])
    >>> R = 6.378e6  # meters
    >>> GM = 3.986e14  # m^3/s^2
    >>> V, dV_r, dV_lat = spherical_harmonic_sum(0, 0, R, C, S, R, GM, n_max=0)
    >>> abs(V - GM/R) / (GM/R) < 1e-10  # V = GM/r for degree 0
    True
    """
    if n_max is None:
        n_max = C.shape[0] - 1

    _logger.debug(
        "spherical_harmonic_sum: lat=%.4f, lon=%.4f, r=%.1f, n_max=%d",
        lat,
        lon,
        r,
        n_max,
    )

    # Colatitude for Legendre polynomials
    colat = np.pi / 2 - lat
    cos_colat = np.cos(colat)
    sin_colat = np.sin(colat)

    # Compute Legendre polynomials and derivatives
    P = associated_legendre(n_max, n_max, cos_colat, normalized=True)
    dP = associated_legendre_derivative(n_max, n_max, cos_colat, P, normalized=True)

    # Initialize sums
    V = 0.0
    dV_r = 0.0
    dV_colat = 0.0
    dV_lon = 0.0

    # Compute (R/r)^n factors
    r_ratio = R / r
    r_power = 1.0  # (R/r)^0

    for n in range(n_max + 1):
        r_power_n = r_power  # (R/r)^n

        for m in range(n + 1):
            cos_m_lon = np.cos(m * lon)
            sin_m_lon = np.sin(m * lon)

            # Coefficient combination
            Cnm = C[n, m] if n < C.shape[0] and m < C.shape[1] else 0.0
            Snm = S[n, m] if n < S.shape[0] and m < S.shape[1] else 0.0

            coeff = Cnm * cos_m_lon + Snm * sin_m_lon
            coeff_lon = m * (-Cnm * sin_m_lon + Snm * cos_m_lon)

            # Potential contribution
            V += r_power_n * P[n, m] * coeff

            # Radial derivative contribution:
            # d/dr [(R/r)^n / r] = -(n+1) (R/r)^n / r^2
            dV_r += -(n + 1) * r_power_n * P[n, m] * coeff

            # Colatitude derivative contribution
            # dP/d(colat) = -sin(colat) * dP/d(cos(colat))
            dV_colat += r_power_n * (-sin_colat) * dP[n, m] * coeff

            # Longitude derivative contribution
            dV_lon += r_power_n * P[n, m] * coeff_lon

        r_power *= r_ratio  # Update for next n

    # Scale by GM/r
    scale = GM / r
    V *= scale
    dV_r *= GM / (r * r)

    # Convert colatitude derivative to latitude derivative
    dV_lat = -dV_colat * scale / r  # (1/r) dV/dlat

    return V, dV_r, dV_lat


def gravity_acceleration(
    lat: float,
    lon: float,
    h: float,
    C: NDArray[np.floating],
    S: NDArray[np.floating],
    R: float,
    GM: float,
    n_max: Optional[int] = None,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> Tuple[float, float, float]:
    """
    Compute the gravitational acceleration of a spherical-harmonic field.

    The point is given in geodetic coordinates on the ellipsoid ``(a, f)``
    and converted to its true Earth-centered position before the field is
    evaluated; the result is the gradient of the supplied potential (no
    centrifugal term), resolved in the local geodetic up/north/east frame.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians.
    h : float
        Height above the ellipsoid ``(a, f)`` in meters.
    C : ndarray
        Cosine coefficients (4pi fully normalized).
    S : ndarray
        Sine coefficients (4pi fully normalized).
    R : float
        Reference radius of the coefficients in meters.
    GM : float
        Gravitational parameter of the coefficients in m^3/s^2.
    n_max : int, optional
        Maximum degree.
    a : float, optional
        Semi-major axis of the ellipsoid that ``lat`` and ``h`` refer to.
        Default WGS84.
    f : float, optional
        Flattening of that ellipsoid. Default WGS84.

    Returns
    -------
    g_up : float
        Component along the outward ellipsoid normal (negative: gravity
        pulls down).
    g_north : float
        Northward component, along the local geodetic meridian.
    g_east : float
        Eastward component.

    Notes
    -----
    Before v2.13 ``lat`` was documented as geocentric latitude, the field
    was evaluated at radius ``R + h`` (up to 21.4 km below the true point
    away from the equator) and the components were resolved in the
    geocentric spherical frame. Against GeographicLib's ``Gravity`` (EGM2008
    to degree 30, centrifugal term removed) the magnitude was off by
    -3.3e-3 relative at 45 degrees; the current version agrees to 1e-15
    relative at the latitudes and heights in
    ``tests/unit/test_gravity_acceleration.py``.

    Examples
    --------
    >>> import numpy as np
    >>> # Simple monopole field
    >>> C = np.array([[1.0]])
    >>> S = np.array([[0.0]])
    >>> R = 6.378e6
    >>> GM = 3.986e14
    >>> g_up, g_north, g_east = gravity_acceleration(0, 0, 0, C, S, R, GM, n_max=0)
    >>> g_up < 0  # Gravity points down
    True
    """
    x = geodetic2ecef(lat, lon, h, a, f)
    p = float(np.hypot(x[0], x[1]))
    r = float(np.hypot(p, x[2]))
    lat_gc = float(np.arctan2(x[2], p))

    if n_max is None:
        n_max = C.shape[0] - 1
    # spher_harmonic_eval needs degree >= 3; the padding terms are zero.
    size = max(n_max, 3) + 1
    C_pad = np.zeros((size, size))
    S_pad = np.zeros((size, size))
    C_pad[: n_max + 1, : n_max + 1] = np.asarray(C)[: n_max + 1, : n_max + 1]
    S_pad[: n_max + 1, : n_max + 1] = np.asarray(S)[: n_max + 1, : n_max + 1]

    # The Cartesian gradient comes from Pines' method near the poles, where
    # the spherical-coordinate derivatives are singular; projecting it on
    # the local unit vectors keeps east and north finite there.
    _, grad, _ = spher_harmonic_eval(C_pad, S_pad, [r, lon, lat_gc], R, GM)
    g = grad[:, 0]
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    g_horizontal = cos_lon * g[0] + sin_lon * g[1]
    g_up = float(cos_lat * g_horizontal + sin_lat * g[2])
    g_north = float(-sin_lat * g_horizontal + cos_lat * g[2])
    g_east = float(-sin_lon * g[0] + cos_lon * g[1])

    return g_up, g_north, g_east


# Cumulative sectoral seed ratios Pbar_mm / u**m (u = sin(colatitude)),
# extended on demand. Entry m is sqrt(3) * prod_{k=2}^{m} sqrt((2k+1)/(2k))
# for m >= 1, and 1.0 for m = 0. Grows only like ~m**(1/4), so it is
# representable at any practical degree; the u**m envelope that underflows
# is handled separately by the callers.
_sectoral_ratio_cache = [1.0]


def _sectoral_ratio(m: int) -> float:
    """Sectoral seed with the ``u**m`` envelope divided out: ``Pbar_mm / u**m``.

    Shared between :func:`associated_legendre_scaled` and the Clenshaw
    summation in :mod:`pytcl.gravity.clenshaw`, so both use the identical
    Holmes & Featherstone (2002) sectoral seeding.
    """
    cache = _sectoral_ratio_cache
    while len(cache) <= m:
        k = len(cache)
        factor = math.sqrt(3.0) if k == 1 else math.sqrt((2 * k + 1) / (2 * k))
        cache.append(factor * cache[-1])
    return cache[m]


@lru_cache(maxsize=64)
def _legendre_scaling_factors_cached(n_max: int) -> Tuple[float, ...]:
    """Cached computation of Legendre scaling factors.

    Returns tuple for hashability.
    """
    if n_max <= 150:
        return tuple([1.0] * (n_max + 1))

    scale = []
    for n in range(n_max + 1):
        exponent = -280.0 * n / n_max
        scale.append(10.0**exponent)
    return tuple(scale)


def legendre_scaling_factors(n_max: int) -> NDArray[np.floating]:
    """Precompute scaling factors to prevent overflow in Legendre recursion.

    For degrees > ~150, standard Legendre recursion can overflow in
    double precision. These scaling factors keep intermediate values
    in a representable range.

    The scaling follows the approach of Holmes & Featherstone (2002),
    using a factor that grows with degree to counteract the natural
    growth of the Legendre functions.

    Parameters
    ----------
    n_max : int
        Maximum degree.

    Returns
    -------
    scale : ndarray
        Scaling factors of shape (n_max+1,). The factor for degree n
        is 10^(-280 * n / n_max) for n_max > 150, else 1.0.

    References
    ----------
    - Holmes, S.A. and Featherstone, W.E. "A unified approach to the
      Clenshaw summation and the recursive computation of very high
      degree and order normalized associated Legendre functions."
      Journal of Geodesy 76.5 (2002): 279-299.

    Examples
    --------
    >>> scale = legendre_scaling_factors(100)
    >>> len(scale)
    101
    >>> scale[0]  # No scaling for low degrees
    1.0

    >>> scale_high = legendre_scaling_factors(200)
    >>> scale_high[200] < scale_high[0]  # Higher degrees scaled down
    True
    """
    return np.array(_legendre_scaling_factors_cached(n_max))


def associated_legendre_scaled(
    n_max: int,
    m_max: int,
    x: float,
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Compute scaled associated Legendre functions for ultra-high degrees.

    Implements the Holmes & Featherstone (2002) order-wise scaling. The
    quantity that underflows in the ordinary recursion is ``u**m`` (with
    ``u = sin(theta)``), not anything degree-dependent: at degree 2190 and
    colatitude 20 degrees the ordinary functions flush to zero for every
    ``m > 696``, discarding roughly a quarter of the addition-theorem norm.

    This routine therefore recurses on ``Pbar_nm / u**m``, in which ``u``
    cancels from every recursion relation, and applies a global ``1e-280``
    factor so the peak near ``m ~ n * u`` stays inside double range.

    Parameters
    ----------
    n_max : int
        Maximum degree.
    m_max : int
        Maximum order (must be <= n_max).
    x : float
        Argument in [-1, 1], typically cos(colatitude).
    scale : ndarray, optional
        Unused; retained for backward compatibility.

    Returns
    -------
    P_scaled : ndarray
        Scaled values, shape (n_max+1, m_max+1), equal to
        ``Pbar_nm / u**m * 1e-280``.
    scale_exp : ndarray
        Base-10 log of the per-order reconstruction factor, shape
        (m_max+1,), so that ``Pbar_nm == P_scaled[n, m] * 10**scale_exp[m]``.

    Notes
    -----
    The reconstruction factor is per **order**, not per degree. Reconstructing
    individual values is only meaningful where ``Pbar_nm`` is representable;
    the point of the scaling is to feed a summation that applies ``u**m``
    progressively (Horner's scheme), which never forms the underflowing factor
    explicitly. See :func:`spherical_harmonic_sum_high_degree`.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.cos(np.radians(45))
    >>> P_scaled, scale_exp = associated_legendre_scaled(10, 10, x)
    >>> P_scaled.shape
    (11, 11)
    >>> # Reconstruct and compare against the direct computation
    >>> P_direct = associated_legendre(10, 10, x, normalized=True)
    >>> recon = P_scaled[10, 3] * 10.0 ** scale_exp[3]
    >>> bool(abs(recon - P_direct[10, 3]) < 1e-10)
    True

    References
    ----------
    - Holmes, S.A. and Featherstone, W.E. "A unified approach to the
      Clenshaw summation and the recursive computation of very high
      degree and order normalized associated Legendre functions."
      Journal of Geodesy 76.5 (2002): 279-299.
    """
    if m_max > n_max:
        raise ValueError("m_max must be <= n_max")
    if not -1 <= x <= 1:
        raise ValueError("x must be in [-1, 1]")

    u = np.sqrt(max(0.0, 1.0 - x * x))

    P_scaled = np.zeros((n_max + 1, m_max + 1))

    # Global scale keeping the peak of Pbar/u**m inside double range.
    global_scale = 1e-280
    log_global = -280.0

    # Sectoral seeds. In Pbar_mm / u**m the u factor cancels entirely, so the
    # seeds grow only like sqrt(m) instead of collapsing like u**m.
    for m in range(m_max + 1):
        P_scaled[m, m] = global_scale * _sectoral_ratio(m)

    # First off-diagonal.
    for m in range(m_max + 1):
        if m + 1 <= n_max:
            P_scaled[m + 1, m] = x * np.sqrt(2 * m + 3) * P_scaled[m, m]

    # Standard degree recursion; identical in form because u**m divides out.
    for m in range(m_max + 1):
        for n in range(m + 2, n_max + 1):
            a_nm = np.sqrt((4 * n * n - 1) / (n * n - m * m))
            b_nm = np.sqrt(((n - 1) ** 2 - m * m) / (4 * (n - 1) ** 2 - 1))
            P_scaled[n, m] = a_nm * (x * P_scaled[n - 1, m] - b_nm * P_scaled[n - 2, m])

    # Per-order reconstruction exponent: Pbar_nm = P_scaled[n,m] * 10**exp[m].
    orders = np.arange(m_max + 1, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_u = np.log10(u) if u > 0.0 else -np.inf
    scale_exp = orders * log_u - log_global

    return P_scaled, scale_exp


def spherical_harmonic_sum_high_degree(
    lat: float,
    lon: float,
    r: float,
    C: NDArray[np.floating],
    S: NDArray[np.floating],
    R: float,
    GM: float,
    n_max: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Harmonic synthesis for ultra-high degree models (e.g. EGM2008).

    Uses the Holmes & Featherstone (2002) order-wise scaling together with
    Horner's scheme in ``u = sin(theta)``. Because the ``u**m`` factor is
    applied progressively rather than formed explicitly, no intermediate
    underflows -- which is what limits :func:`spherical_harmonic_sum` at high
    degree, where ``u**m`` flushes to zero and silently discards the
    corresponding orders.

    Parameters
    ----------
    lat : float
        Geocentric latitude in radians.
    lon : float
        Longitude in radians.
    r : float
        Radial distance in meters.
    C, S : ndarray
        Fully normalized cosine and sine coefficients, shape (n_max+1, n_max+1).
    R : float
        Reference radius in meters.
    GM : float
        Gravitational parameter in m^3/s^2.
    n_max : int, optional
        Maximum degree to evaluate. Defaults to the coefficient array size.

    Returns
    -------
    V : float
        Potential (geodesy-positive convention, V = +GM/r for a point mass).
    dV_r : float
        Radial derivative dV/dr.
    dV_lat : float
        Latitudinal derivative (1/r) dV/dlat.

    Notes
    -----
    Validated against :func:`spherical_harmonic_sum` at degrees where both are
    reliable, and used beyond that. At degree 2190 (EGM2008) the ordinary
    routine loses every order above ``m ~ 700`` at mid colatitudes; this one
    preserves the addition-theorem norm to ten significant figures.

    References
    ----------
    - Holmes, S.A. and Featherstone, W.E. "A unified approach to the
      Clenshaw summation and the recursive computation of very high
      degree and order normalized associated Legendre functions."
      Journal of Geodesy 76.5 (2002): 279-299.
    """
    if n_max is None:
        n_max = C.shape[0] - 1

    colat = np.pi / 2 - lat
    x = np.cos(colat)
    u = np.sin(colat)

    P_scaled, _ = associated_legendre_scaled(n_max, n_max, x)
    unscale = 1e280

    r_ratio = R / r
    r_pow = r_ratio ** np.arange(n_max + 1)

    orders = np.arange(n_max + 1)
    cos_m = np.cos(orders * lon)
    sin_m = np.sin(orders * lon)

    # Horner accumulators over decreasing order: after the loop each holds
    # sum_m inner_m * u**m without ever forming u**m directly.
    acc_v = 0.0
    acc_r = 0.0
    acc_t = 0.0

    for m in range(n_max, -1, -1):
        degrees = np.arange(m, n_max + 1)
        coeff = C[m:, m] * cos_m[m] + S[m:, m] * sin_m[m]
        weight = r_pow[m:] * coeff

        column = P_scaled[m:, m]
        inner_v = float(np.sum(weight * column))
        inner_r = float(np.sum(weight * (degrees + 1.0) * column))

        # dPbar_nm/dtheta = u**(m-1) * (n x Ptilde_nm - f_nm Ptilde_{n-1,m}),
        # so this accumulator carries one fewer power of u; the factor is
        # restored after the Horner loop.
        f_nm = np.sqrt(
            (2.0 * degrees + 1.0)
            / np.maximum(2.0 * degrees - 1.0, 1.0)
            * (degrees**2 - m**2)
        )
        shifted = np.zeros_like(column)
        shifted[1:] = P_scaled[m:n_max, m]
        inner_t = float(np.sum(weight * (degrees * x * column - f_nm * shifted)))

        acc_v = acc_v * u + inner_v
        acc_r = acc_r * u + inner_r
        acc_t = acc_t * u + inner_t

    V = GM / r * acc_v * unscale
    dV_r = -GM / (r * r) * acc_r * unscale
    if u > 1e-15:
        dV_theta = GM / r * (acc_t / u) * unscale
    else:
        dV_theta = 0.0
    dV_lat = -dV_theta / r

    return float(V), float(dV_r), float(dV_lat)


def clear_legendre_cache() -> None:
    """Clear cached Legendre polynomial results.

    Call this function to clear the cached associated Legendre
    polynomial arrays. Useful when memory is constrained or after
    processing a batch with different colatitude values.

    Examples
    --------
    >>> _ = associated_legendre(10, 10, 0.5)  # Populate cache
    >>> info = get_legendre_cache_info()
    >>> clear_legendre_cache()
    >>> info_after = get_legendre_cache_info()
    >>> info_after.currsize
    0
    """
    _associated_legendre_cached.cache_clear()
    _logger.debug("Legendre polynomial cache cleared")


def get_legendre_cache_info() -> Any:
    """Get cache statistics for Legendre polynomials.

    Returns
    -------
    CacheInfo
        Named tuple with hits, misses, maxsize, currsize.

    Examples
    --------
    >>> clear_legendre_cache()  # Start fresh
    >>> _ = associated_legendre(5, 5, 0.5)
    >>> info = get_legendre_cache_info()
    >>> info.currsize >= 1  # At least one entry cached
    True
    """
    return _associated_legendre_cached.cache_info()


@njit(cache=True, error_model="numpy")
def _na_legendre_cos_rat_kernel(
    theta: float, M: int, scal: float
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    # NumPy scalars: at theta = 0 or pi the derivative ratios divide by
    # u = 0 and become inf/NaN, as in MATLAB, with or without the JIT.
    u = np.float64(math.sin(theta))
    t = np.float64(math.cos(theta))
    P = np.zeros((M + 1, M + 1))
    dP = np.zeros((M + 1, M + 1))
    d2P = np.zeros((M + 1, M + 1))

    P[0, 0] = scal
    if M > 0:
        P[1, 1] = math.sqrt(3.0) * scal
        j_term = 1.0 / math.sqrt(2.0)
        g = 2.0 / math.sqrt(2.0)
        P[1, 0] = j_term * g * t * P[1, 1]
        for m in range(2, M + 1):
            P[m, m] = math.sqrt((2 * m + 1) / (2 * m)) * P[m - 1, m - 1]
        for n in range(2, M + 1):
            m = n - 1
            g = 2 * (m + 1) / math.sqrt((n - m) * (n + m + 1))
            P[n, m] = g * t * P[n, m + 1]
            for m in range(n - 2, 0, -1):
                g = 2 * (m + 1) / math.sqrt((n - m) * (n + m + 1))
                h = math.sqrt((n + m + 2) * (n - m - 1) / ((n - m) * (n + m + 1)))
                P[n, m] = g * t * P[n, m + 1] - h * (u * u) * P[n, m + 2]
            m = 0
            g = 2 * (m + 1) / math.sqrt((n - m) * (n + m + 1))
            h = math.sqrt((n + m + 2) * (n - m - 1) / ((n - m) * (n + m + 1)))
            P[n, m] = j_term * (g * t * P[n, m + 1] - h * (u * u) * P[n, m + 2])

        dP[1, 1] = (t / u) * P[1, 1]
        dP[1, 0] = -math.sqrt(1.0) * u * P[1, 1]
        for m in range(2, M + 1):
            dP[m, m] = m * (t / u) * P[m, m]
        for n in range(2, M + 1):
            for m in range(n - 1, 0, -1):
                e = math.sqrt((n + m + 1) * (n - m))
                dP[n, m] = m * (t / u) * P[n, m] - e * u * P[n, m + 1]
            e = math.sqrt((n + 1) * n / 2)
            dP[n, 0] = -e * u * P[n, 1]

    for n in range(M + 1):
        for m in range(n + 1):
            d2P[n, m] = (m * m / (u * u) - n * (n + 1)) * P[n, m] - (t / u) * dP[n, m]
    return P, dP, d2P


def na_legendre_cos_rat(
    theta: float, M: int, scal_factor: float
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Fully normalized associated Legendre ratios ``Pbar_nm(cos theta) / u**m``.

    Port of MATLAB TCL ``NALegendreCosRat``: the modified forward row
    algorithm of Holmes and Featherstone (2002) for
    ``scal_factor * Pbar_nm(cos(theta)) / u**m`` with ``u = sin(theta)``,
    and the same ratios for the first and second derivatives with respect
    to ``theta``. Dividing out ``u**m`` is what lets very high degrees be
    summed without underflow; :func:`spher_harmonic_eval` restores it by
    Horner's method in ``u``.

    Parameters
    ----------
    theta : float
        Angle in radians (a colatitude in spherical-harmonic synthesis).
    M : int
        Maximum degree and order, ``M >= 0``.
    scal_factor : float
        Scale applied to every output to prevent overflow at high degree;
        Holmes and Featherstone use ``1e-280``.

    Returns
    -------
    P, dP, d2P : ndarray
        ``(M + 1, M + 1)`` arrays indexed ``[n, m]`` holding the ratio, its
        first and its second ``theta`` derivative (each divided by
        ``u**m``); entries with ``m > n`` are zero.

    Notes
    -----
    The derivative ratios divide by ``u``, so they are infinite or NaN at
    ``theta = 0`` and ``pi``. The normalization is the one NGA uses for
    EGM96 and EGM2008: ``Pbar_nm = P_nm sqrt(k (2n+1) (n-m)! / (n+m)!)``
    with ``k = 1`` for ``m = 0`` and ``2`` otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> P, dP, d2P = na_legendre_cos_rat(0.3, 3, 1.0)
    >>> bool(np.isclose(P[1, 0], np.sqrt(3) * np.cos(0.3)))
    True
    """
    if M < 0:
        raise ValueError("M must be >= 0.")
    return _na_legendre_cos_rat_kernel(float(theta), int(M), float(scal_factor))


@njit(cache=True, error_model="numpy")
def _norm_helmholtz_kernel(
    u: float, M: int, scal: float
) -> Tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    H = np.zeros((M + 1, M + 1))
    dH = np.zeros((M + 1, M + 1))
    d2H = np.zeros((M + 1, M + 1))
    d3H = np.zeros((M + 1, M + 1))

    H[0, 0] = scal
    if M > 0:
        H[1, 1] = math.sqrt(3.0) * scal
        H[1, 0] = math.sqrt(3.0) * u * scal
        for n in range(2, M + 1):
            f = math.sqrt((2 * n + 1) / (2 * n))
            H[n, n] = f * H[n - 1, n - 1]
            H[n, n - 1] = u * math.sqrt(2 * n) * H[n, n]
        for m in range(M + 1):
            for n in range(m + 2, M + 1):
                g = math.sqrt((2 * n + 1) * (2 * n - 1) / ((n + m) * (n - m)))
                h = math.sqrt(
                    (2 * n + 1)
                    * (n - m - 1)
                    * (n + m - 1)
                    / ((2 * n - 3) * (n + m) * (n - m))
                )
                H[n, m] = u * g * H[n - 1, m] - h * H[n - 2, m]

        for n in range(1, M + 1):
            dH[n, 0] = math.sqrt(n * (n + 1) / 2) * H[n, 1]
        for n in range(2, M + 1):
            for m in range(1, n):
                dH[n, m] = math.sqrt((n - m) * (n + m + 1)) * H[n, m + 1]

    # d^k H_nm / du^k = prod_{i<k} kappa_{n,m+i} H_{n,m+k}, where
    # kappa_{n,0} = sqrt(n(n+1)/2) and kappa_{n,m} = sqrt((n-m)(n+m+1));
    # MATLAB's case-by-case loops fill exactly the m + k <= n entries.
    for n in range(M + 1):
        for m in range(n - 1):
            k = (
                math.sqrt(n * (n + 1) / 2)
                if m == 0
                else math.sqrt((n - m) * (n + m + 1))
            )
            kp = math.sqrt((n - (m + 1)) * (n + (m + 1) + 1))
            d2H[n, m] = k * kp * H[n, m + 2]
        for m in range(n - 2):
            k = (
                math.sqrt(n * (n + 1) / 2)
                if m == 0
                else math.sqrt((n - m) * (n + m + 1))
            )
            kp1 = math.sqrt((n - (m + 1)) * (n + (m + 1) + 1))
            kp2 = math.sqrt((n - (m + 2)) * (n + (m + 2) + 1))
            d3H[n, m] = k * kp1 * kp2 * H[n, m + 3]
    return H, dH, d2H, d3H


def norm_helmholtz(
    u: float, M: int, scal_factor: float = 1.0
) -> Tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    r"""
    Fully normalized Helmholtz polynomials and their first three derivatives.

    Port of MATLAB TCL ``normHelmholtz``: ``scal_factor * Hbar^m_n(u)`` for
    ``0 <= m <= n <= M`` by the recursions of Fantino and Casotto (2009),
    with the derivatives ``d^k Hbar^m_n / du^k`` for ``k = 1, 2, 3``. These
    are the polynomials of Pines' singularity-free spherical-harmonic
    synthesis, which :func:`spher_harmonic_eval` uses near the poles.

    Parameters
    ----------
    u : float
        Evaluation point (``z / r`` in Pines' method).
    M : int
        Maximum degree and order, ``M >= 0``.
    scal_factor : float, optional
        Scale applied to every output to prevent overflow. Default 1.

    Returns
    -------
    H, dH, d2H, d3H : ndarray
        ``(M + 1, M + 1)`` arrays indexed ``[n, m]``; entries with
        ``m > n`` are zero.

    Notes
    -----
    ``H^m_n(u) = D^{n+m}[(u^2 - 1)^n] / (n! 2^n)`` and
    ``Hbar^m_n = H^m_n sqrt(k (2n+1) (n-m)! / (n+m)!)`` with ``k = 1`` for
    ``m = 0`` and ``2`` otherwise, the EGM96/EGM2008 normalization.

    Examples
    --------
    >>> import numpy as np
    >>> H, dH, d2H, d3H = norm_helmholtz(0.5, 2)
    >>> bool(np.isclose(H[2, 0], np.sqrt(5) * (3 * 0.5**2 - 1) / 2))
    True
    """
    if M < 0:
        raise ValueError("M must be >= 0.")
    return _norm_helmholtz_kernel(float(u), int(M), float(scal_factor))


@njit(cache=True, error_model="numpy")
def _sin_cos_terms(
    lam: float, M: int
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    sin_vec = np.zeros(M + 1)
    cos_vec = np.zeros(M + 1)
    cos_vec[0] = 1.0
    sin_vec[1] = math.sin(lam)
    cos_vec[1] = math.cos(lam)
    sin_vec[2] = 2 * sin_vec[1] * cos_vec[1]
    cos_vec[2] = 1 - 2 * sin_vec[1] ** 2
    for m in range(3, M + 1):
        sin_vec[m] = 2 * cos_vec[1] * sin_vec[m - 1] - sin_vec[m - 2]
        cos_vec[m] = 2 * cos_vec[1] * cos_vec[m - 1] - cos_vec[m - 2]
    return sin_vec, cos_vec


@njit(cache=True, error_model="numpy")
def _legendre_lumps(nc, C, S, P, dP, d2P, M):  # type: ignore[no-untyped-def]
    # Rows: A, B, Ar, Br, ATheta, BTheta, Arr, Brr, AThetar, BThetar,
    # AThetaTheta, BThetaTheta (Fantino and Casotto 2009, Tables 4 and 5
    # with the erratum's (n+1)(n+2) radial factor).
    L = np.zeros((12, M + 1), dtype=C.dtype)
    for m in range(M + 1):
        for n in range(m, M + 1):
            c_s = nc[n] * C[n, m]
            s_s = nc[n] * S[n, m]
            L[0, m] += c_s * P[n, m]
            L[1, m] += s_s * P[n, m]
            L[2, m] += (n + 1) * c_s * P[n, m]
            L[3, m] += (n + 1) * s_s * P[n, m]
            L[4, m] += c_s * dP[n, m]
            L[5, m] += s_s * dP[n, m]
            L[6, m] += (n + 1) * (n + 2) * c_s * P[n, m]
            L[7, m] += (n + 1) * (n + 2) * s_s * P[n, m]
            L[8, m] += (n + 1) * c_s * dP[n, m]
            L[9, m] += (n + 1) * s_s * dP[n, m]
            L[10, m] += c_s * d2P[n, m]
            L[11, m] += s_s * d2P[n, m]
    return L


@njit(cache=True, error_model="numpy")
def _legendre_horner(L, u, sin_vec, cos_vec, M):  # type: ignore[no-untyped-def]
    # Rows: V, dVdr, dVdLambda, dVdTheta, d2VdLambdadLambda,
    # d2VdLambdadTheta, d2VdrdLambda, d2VdThetadTheta, d2VdrdTheta,
    # d2Vdrdr (Fantino and Casotto 2009, Tables 1 and 2), unscaled.
    h = np.zeros(10, dtype=L.dtype)
    for m in range(M, -1, -1):
        A, B = L[0, m], L[1, m]
        Ar, Br = L[2, m], L[3, m]
        At, Bt = L[4, m], L[5, m]
        cm, sm = cos_vec[m], sin_vec[m]
        h[0] = h[0] * u + (A * cm + B * sm)
        h[1] = h[1] * u - (Ar * cm + Br * sm)
        h[2] = h[2] * u - m * (A * sm - B * cm)
        h[3] = h[3] * u + (At * cm + Bt * sm)
        h[4] = h[4] * u - m * m * (A * cm + B * sm)
        h[5] = h[5] * u + m * (At * sm - Bt * cm)
        h[6] = h[6] * u + m * (Ar * sm - Br * cm)
        h[7] = h[7] * u + (L[10, m] * cm + L[11, m] * sm)
        h[8] = h[8] * u - (L[8, m] * cm + L[9, m] * sm)
        h[9] = h[9] * u + (L[6, m] * cm + L[7, m] * sm)
    return h


@njit(cache=True, error_model="numpy")
def _pines_sums(s, t, u, nc, C, S, H, dH, d2H, M):  # type: ignore[no-untyped-def]
    # Returns [V, a1, a2, a3, a4, a11, a12, a13, a14, a23, a24, a33, a34,
    # a44] before the 1/r and 1/r^2 factors (Fantino and Casotto 2009,
    # equations 44 and 49 and Tables 13 and 14).
    rm = np.zeros(M + 1)
    im = np.zeros(M + 1)
    rm[0] = 1.0
    for m in range(1, M + 1):
        rm[m] = s * rm[m - 1] - t * im[m - 1]
        im[m] = s * im[m - 1] + t * rm[m - 1]

    out = np.zeros(14, dtype=C.dtype)
    for n in range(M + 1):
        inner = 0.0 * C[0, 0]
        for m in range(n + 1):
            inner += (C[n, m] * rm[m] + S[n, m] * im[m]) * H[n, m]
        out[0] += nc[n] * inner

    for m in range(M + 1):
        A1 = A2 = A3 = A4 = A5 = A6 = 0.0 * C[0, 0]
        B1 = B2 = B3 = B4 = B5 = B6 = 0.0 * C[0, 0]
        for n in range(m, M + 1):
            hv = H[n, m]
            dhv = dH[n, m]
            d2hv = d2H[n, m]
            Lmn = (n + m + 1) * hv + u * dhv
            dLmn = (n + m + 2) * dhv + u * d2hv
            Omn = (
                (n + m + 1) * (n + m + 2) * hv + 2 * u * (n + m + 2) * dhv + u**2 * d2hv
            )
            rho_c = nc[n] * C[n, m]
            rho_s = nc[n] * S[n, m]
            A1 += rho_c * hv
            A2 += rho_c * dhv
            A3 += rho_c * Lmn
            A4 += rho_c * d2hv
            A5 += rho_c * dLmn
            A6 += rho_c * Omn
            B1 += rho_s * hv
            B2 += rho_s * dhv
            B3 += rho_s * Lmn
            B4 += rho_s * d2hv
            B5 += rho_s * dLmn
            B6 += rho_s * Omn
        if m >= 1:
            out[1] += m * (A1 * rm[m - 1] + B1 * im[m - 1])
            out[2] += m * (B1 * rm[m - 1] - A1 * im[m - 1])
        out[3] += A2 * rm[m] + B2 * im[m]
        out[4] -= A3 * rm[m] + B3 * im[m]
        if m >= 2:
            out[5] += m * (m - 1) * (A1 * rm[m - 2] + B1 * im[m - 2])
            out[6] += m * (m - 1) * (B1 * rm[m - 2] - A1 * im[m - 2])
        if m >= 1:
            out[7] += m * (A2 * rm[m - 1] + B2 * im[m - 1])
            out[8] -= m * (A3 * rm[m - 1] + B3 * im[m - 1])
            out[9] += m * (B2 * rm[m - 1] - A2 * im[m - 1])
            out[10] -= m * (B3 * rm[m - 1] - A3 * im[m - 1])
        out[11] += A4 * rm[m] + B4 * im[m]
        out[12] -= A5 * rm[m] + B5 * im[m]
        out[13] += A6 * rm[m] + B6 * im[m]
    return out


def spher_harmonic_eval(
    C: ArrayLike,
    S: ArrayLike,
    point: ArrayLike,
    a: Optional[complex] = None,
    c: Optional[complex] = None,
    system_type: int = 0,
    spher_derivs: bool = False,
    scal_factor: float = 1e-280,
    algorithm: int = 0,
) -> Tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    r"""
    Spherical-harmonic potential with its gradient and Hessian.

    Port of MATLAB TCL ``spherHarmonicEval``. Evaluates

    .. math::

        V = \frac{c}{r} \sum_{n=0}^{M} \left(\frac{a}{r}\right)^n
            \sum_{m=0}^{n} \bar{P}_{nm}(\sin\phi)
            (C_{nm}\cos m\lambda + S_{nm}\sin m\lambda)

    and its first and second derivatives at points given in spherical
    coordinates, by Legendre's method with Horner summation in
    ``u = cos(phi)`` (Holmes and Featherstone 2002; Fantino and Casotto
    2009) and, within 2 degrees of a pole, Pines' singularity-free method.

    Parameters
    ----------
    C, S : array_like
        Real or complex fully normalized coefficients (EGM2008
        normalization) as ``(M + 1, M + 1)`` arrays indexed ``[n, m]``;
        entries with ``m > n`` are ignored. ``M >= 3`` (pad with zeros for
        a lower-degree model). NGA EGM files omit ``C[0, 0] = 1``.
    point : array_like
        ``(3, N)`` points ``[r; azimuth; elevation]`` in radians, or
        ``(2, N)`` ``[azimuth; elevation]`` for a terrain-height series,
        where ``r = 1``. A 1-D input is one point.
    a : float or complex, optional
        Numerator of ``(a/r)^n``. Default: the EGM2008 semi-major axis
        6378136.3 m for 3-row points, 1 for 2-row points.
    c : float or complex, optional
        Constant multiplying the series (``GM`` for gravity). Default: the
        EGM2008 ``GM`` 3.986004415e14 m^3/s^2 for 3-row points, 1 for
        2-row points.
    system_type : {0, 2}, optional
        0 (default): elevation is measured up from the x-y plane. 2: the
        angle is measured down from the z axis (colatitude).
    spher_derivs : bool, optional
        If True, the gradient and Hessian are with respect to
        ``(r, azimuth, angle)`` in the chosen ``system_type``; otherwise
        (default) with respect to Cartesian ``(x, y, z)``.
    scal_factor : float, optional
        Scaling of the Legendre functions against overflow. Default
        ``1e-280`` (Holmes and Featherstone).
    algorithm : {0, 1, 2}, optional
        0 (default): Pines' method above 88 degrees of latitude, Legendre's
        elsewhere. 1: Legendre's method only (its derivatives are singular
        at the poles). 2: Pines' method only.

    Returns
    -------
    V : ndarray
        ``(N,)`` potentials.
    grad : ndarray
        ``(3, N)`` gradients, ``[dV/dx; dV/dy; dV/dz]`` or
        ``[dV/dr; dV/daz; dV/del]``. For a gravitational potential this is
        the gravitational acceleration; for a magnetic potential it is
        ``-B``.
    hessian : ndarray
        ``(3, 3, N)`` Hessians in the same coordinates.

    Notes
    -----
    MATLAB chooses the algorithm from ``nargout``: when only ``V`` is
    requested it always uses Legendre's method. This port always returns
    all three outputs, so ``algorithm=0`` switches to Pines' method near
    the poles for ``V`` as well; the two agree there to rounding.

    MATLAB takes ``C`` and ``S`` as ``CountingClusterSet`` vectors of
    length ``(M + 1)(M + 2) / 2``; this port takes the square arrays the
    rest of :mod:`pytcl.gravity` uses.

    Points sorted by range and then latitude reuse the per-order sums, as
    in MATLAB, so a longitude sweep costs ``O(M)`` per point after the
    first.

    Examples
    --------
    A degree-3 field with only ``C[0, 0] = 1`` is a point mass:

    >>> import numpy as np
    >>> C = np.zeros((4, 4)); C[0, 0] = 1.0
    >>> S = np.zeros((4, 4))
    >>> V, g, Hess = spher_harmonic_eval(C, S, [2.0, 0.3, 0.2], a=1.0, c=1.0)
    >>> float(V[0])
    0.5
    >>> x = 2.0 * np.array([np.cos(0.3) * np.cos(0.2),
    ...                     np.sin(0.3) * np.cos(0.2), np.sin(0.2)])
    >>> bool(np.allclose(g[:, 0], -x / 8.0))
    True
    """
    from pytcl.coordinate_systems.hessians.measurement_hessians import (
        calc_spher_conv_hessian,
        calc_spher_inv_hessian,
    )
    from pytcl.coordinate_systems.jacobians.measurement_jacobians import (
        calc_spher_conv_jacob,
        calc_spher_inv_jacob,
    )

    if system_type not in (0, 2):
        raise ValueError("An unsupported system_type was specified.")
    if algorithm not in (0, 1, 2):
        raise ValueError("Unknown algorithm option specified.")

    pts = np.asarray(point, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, np.newaxis]
    if pts.shape[0] == 2:
        default_a, default_c = 1.0, 1.0
        pts = np.vstack([np.ones((1, pts.shape[1])), pts])
    elif pts.shape[0] == 3:
        default_a, default_c = 6378136.3, 3986004.415e8
    else:
        raise ValueError("Invalid point length")
    a_val = default_a if a is None else a
    c_val = default_c if c is None else c

    C_arr = np.asarray(C)
    S_arr = np.asarray(S)
    M = C_arr.shape[0] - 1
    if M < 3:
        raise ValueError(
            "The coefficients must be provided to at least degree 3. To use a "
            "lower degree, one can insert zero coefficients."
        )
    is_complex = (
        np.iscomplexobj(C_arr)
        or np.iscomplexobj(S_arr)
        or isinstance(a_val, complex)
        or isinstance(c_val, complex)
    )
    dtype = np.complex128 if is_complex else np.float64
    C_arr = np.ascontiguousarray(np.tril(C_arr[: M + 1, : M + 1]), dtype=dtype)
    S_arr = np.ascontiguousarray(np.tril(S_arr[: M + 1, : M + 1]), dtype=dtype)

    num_points = pts.shape[1]
    V = np.zeros(num_points, dtype=dtype)
    grad = np.zeros((3, num_points), dtype=dtype)
    hess = np.zeros((3, 3, num_points), dtype=dtype)

    r_prev = np.inf
    nc = np.zeros(M + 1, dtype=dtype)
    cr_scal: Any = 0.0
    legendre_key: Optional[Tuple[float, float]] = None
    legendre_lumps: Any = None
    pines_theta: Optional[float] = None
    pines_H: Any = None

    # Legendre's derivative ratios are inf/NaN at the poles (u = 0), as in
    # MATLAB; the potential there is unaffected.
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(num_points):
            r = float(pts[0, k])
            lam = float(pts[1, k])
            el = float(pts[2, k])
            if system_type == 2:
                el = np.pi / 2 - el
            sph = np.array([r, lam, el])

            if r != r_prev:
                cr_scal = (c_val / r) / scal_factor
                nc[0] = 1.0
                for n in range(1, M + 1):
                    nc[n] = nc[n - 1] * (a_val / r)
                r_prev = r

            use_legendre = algorithm == 1 or (
                algorithm == 0 and abs(el) < 88 * (np.pi / 180)
            )

            if use_legendre:
                theta = np.pi / 2 - el
                u = math.sin(theta)
                if legendre_key != (r, el):
                    P, dP, d2P = _na_legendre_cos_rat_kernel(theta, M, scal_factor)
                    legendre_lumps = _legendre_lumps(nc, C_arr, S_arr, P, dP, d2P, M)
                    legendre_key = (r, el)
                sin_vec, cos_vec = _sin_cos_terms(lam, M)
                h = _legendre_horner(legendre_lumps, u, sin_vec, cos_vec, M)

                V[k] = cr_scal * h[0]
                g_s = np.array([cr_scal * h[1] / r, cr_scal * h[2], -cr_scal * h[3]])
                d2rr = cr_scal * h[9] / r**2
                d2ll = cr_scal * h[4]
                d2tt = cr_scal * h[7]
                d2rl = cr_scal * h[6] / r
                d2rt = -cr_scal * h[8] / r
                d2lt = cr_scal * h[5]
                H_s = np.array(
                    [[d2rr, d2rl, d2rt], [d2rl, d2ll, d2lt], [d2rt, d2lt, d2tt]]
                )

                if spher_derivs:
                    grad[:, k] = g_s
                    hess[:, :, k] = H_s
                else:
                    J = calc_spher_conv_jacob(sph)
                    Hj = calc_spher_conv_hessian(sph)
                    grad[:, k] = J.T @ g_s
                    hess[:, :, k] = J.T @ H_s @ J + np.tensordot(
                        Hj, g_s, axes=([2], [0])
                    )
            else:
                s = (r * (math.cos(lam) * math.cos(el))) / r
                t = (r * (math.sin(lam) * math.cos(el))) / r
                u = (r * math.sin(el)) / r
                if pines_theta != el:
                    pines_H = _norm_helmholtz_kernel(u, M, scal_factor)
                    pines_theta = el
                Hb, dHb, d2Hb, _ = pines_H
                o = _pines_sums(s, t, u, nc, C_arr, S_arr, Hb, dHb, d2Hb, M)

                V[k] = cr_scal * o[0]
                a1, a2, a3, a4 = o[1] / r, o[2] / r, o[3] / r, o[4] / r
                r2 = r**2
                a11, a12, a13, a14 = o[5] / r2, o[6] / r2, o[7] / r2, o[8] / r2
                a23, a24, a33, a34, a44 = (
                    o[9] / r2,
                    o[10] / r2,
                    o[11] / r2,
                    o[12] / r2,
                    o[13] / r2,
                )
                a22 = -a11

                g_c = cr_scal * np.array([a1 + s * a4, a2 + t * a4, a3 + u * a4])
                dxx = cr_scal * (
                    a11 + 2 * s * a14 + a4 / r + s**2 * a44 - s**2 * a4 / r
                )
                dyy = cr_scal * (
                    a22 + 2 * t * a24 + a4 / r + t**2 * a44 - t**2 * a4 / r
                )
                dzz = cr_scal * (
                    a33 + 2 * u * a34 + a4 / r + u**2 * a44 - u**2 * a4 / r
                )
                dxy = cr_scal * (a12 + s * t * a44 + s * a24 + t * a14 - s * t * a4 / r)
                dxz = cr_scal * (a13 + s * u * a44 + s * a34 + u * a14 - s * u * a4 / r)
                dyz = cr_scal * (a23 + t * u * a44 + t * a34 + u * a24 - t * u * a4 / r)
                H_c = np.array([[dxx, dxy, dxz], [dxy, dyy, dyz], [dxz, dyz, dzz]])

                if spher_derivs:
                    Ji = calc_spher_inv_jacob(sph)
                    Hi = calc_spher_inv_hessian(sph)
                    grad[:, k] = Ji.T @ g_c
                    hess[:, :, k] = Ji.T @ H_c @ Ji + np.tensordot(
                        Hi, g_c, axes=([2], [0])
                    )
                else:
                    grad[:, k] = g_c
                    hess[:, :, k] = H_c

    if spher_derivs and system_type == 2:
        grad[2, :] = -grad[2, :]
        for i, j in ((0, 2), (2, 0), (1, 2), (2, 1)):
            hess[i, j, :] = -hess[i, j, :]

    return V, grad, hess


__all__ = [
    "associated_legendre",
    "associated_legendre_derivative",
    "spherical_harmonic_sum",
    "spherical_harmonic_sum_high_degree",
    "gravity_acceleration",
    "legendre_scaling_factors",
    "associated_legendre_scaled",
    "clear_legendre_cache",
    "get_legendre_cache_info",
    "na_legendre_cos_rat",
    "norm_helmholtz",
    "spher_harmonic_eval",
]
