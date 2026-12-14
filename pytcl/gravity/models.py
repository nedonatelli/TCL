"""
Gravity field models.

This module provides implementations of standard gravity models including
WGS84 normal gravity and spherical harmonic gravity models.

References
----------
- NIMA, "Department of Defense World Geodetic System 1984," TR8350.2, 2000.
- Pavlis et al., "The development and evaluation of the Earth
  Gravitational Model 2008 (EGM2008)," JGR, 2012.
"""

from functools import lru_cache
from typing import NamedTuple, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.coordinate_systems import geodetic2ecef
from pytcl.core.array_utils import make_readonly
from pytcl.core.exceptions import ConvergenceError
from pytcl.gravity.spherical_harmonics import spherical_harmonic_sum


class GravityConstants(NamedTuple):
    """Constants for a gravity model.

    Attributes
    ----------
    GM : float
        Gravitational parameter (m^3/s^2).
    a : float
        Semi-major axis / equatorial radius (m).
    f : float
        Flattening.
    omega : float
        Angular velocity (rad/s).
    J2 : float
        Second degree zonal harmonic (unnormalized).
    """

    GM: float
    a: float
    f: float
    omega: float
    J2: float


# WGS84 constants
WGS84 = GravityConstants(
    GM=3.986004418e14,  # m^3/s^2
    a=6378137.0,  # m
    f=1 / 298.257223563,
    omega=7.292115e-5,  # rad/s
    J2=1.08263e-3,
)

# GRS80 constants (used in some applications)
GRS80 = GravityConstants(
    GM=3.986005e14,
    a=6378137.0,
    f=1 / 298.257222101,
    omega=7.292115e-5,
    J2=1.08263e-3,
)


class GravityResult(NamedTuple):
    """Result of gravity computation.

    The local frame's "down" axis depends on the producing function: the
    ellipsoid normal for :func:`gravity_wgs84`, the direction to Earth's
    center for :func:`gravity_j2`. See each function's Returns section.

    Attributes
    ----------
    magnitude : float
        Total gravity magnitude (m/s^2).
    g_down : float
        Downward component (positive down) (m/s^2).
    g_north : float
        Northward component, perpendicular to down in the meridian plane
        (m/s^2).
    g_east : float
        Eastward component (m/s^2).
    """

    magnitude: float
    g_down: float
    g_north: float
    g_east: float


def normal_gravity_somigliana(
    lat: float,
    constants: GravityConstants = WGS84,
) -> float:
    """
    Compute normal gravity on the ellipsoid using Somigliana's formula.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    constants : GravityConstants, optional
        Gravity model constants. Default WGS84.

    Returns
    -------
    gamma : float
        Normal gravity on the ellipsoid surface (m/s^2).

    Notes
    -----
    Somigliana's closed formula gives the exact normal gravity on the
    reference ellipsoid without iteration.

    Examples
    --------
    >>> gamma = normal_gravity_somigliana(0)  # At equator
    >>> abs(gamma - 9.7803) < 0.001
    True

    >>> gamma = normal_gravity_somigliana(np.pi/2)  # At pole
    >>> abs(gamma - 9.8322) < 0.001
    True
    """
    a = constants.a
    f = constants.f
    GM = constants.GM
    omega = constants.omega

    # Derived quantities
    b = a * (1 - f)  # Semi-minor axis
    e2 = 2 * f - f * f  # First eccentricity squared

    m = omega * omega * a * a * b / GM
    # Closed-form equatorial and polar gravity (Hofmann-Wellenhof and
    # Moritz 2-141, 2-142); first-order series in m and e^2 are 2.4e-7 and
    # 4.9e-7 m/s^2 off for WGS84.
    E = np.sqrt(a * a - b * b)
    ep = E / b  # Second eccentricity.
    q0 = 0.5 * ((1 + 3 / ep**2) * np.arctan(ep) - 3 / ep)
    q0p = 3 * (1 + 1 / ep**2) * (1 - np.arctan(ep) / ep) - 1
    gamma_a = GM / (a * b) * (1 - m - m / 6 * ep * q0p / q0)
    gamma_b = GM / (a * a) * (1 + m / 3 * ep * q0p / q0)

    # Somigliana formula
    sin_lat = np.sin(lat)
    k = (b * gamma_b - a * gamma_a) / (a * gamma_a)

    gamma = gamma_a * (1 + k * sin_lat * sin_lat) / np.sqrt(1 - e2 * sin_lat * sin_lat)

    return gamma


def _normal_gravity_ned(
    lat: ArrayLike, h: ArrayLike, constants: GravityConstants
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Exact normal gravity at geodetic ``(lat, h)``: (north, down) components."""
    lat = np.asarray(lat, dtype=np.float64)
    x = geodetic2ecef(lat, np.zeros_like(lat), h, constants.a, constants.f)
    _, g = ellips_param_to_grav(
        x, constants.omega, constants.a, constants.f, constants.GM
    )
    g = np.asarray(g).reshape(3, -1)
    sin_lat, cos_lat = np.sin(lat).ravel(), np.cos(lat).ravel()
    # Longitude 0: east is +y, so the vector lies in the x-z meridian plane.
    g_north = -sin_lat * g[0] + cos_lat * g[2]
    g_down = -(cos_lat * g[0] + sin_lat * g[2])
    return g_north, g_down


def normal_gravity(
    lat: ArrayLike,
    h: ArrayLike = 0.0,
    constants: GravityConstants = WGS84,
) -> Union[float, NDArray[np.floating]]:
    """
    Compute the magnitude of normal gravity at a latitude and height.

    Normal gravity is the gradient of the reference ellipsoid's normal
    potential (gravitational plus centrifugal), evaluated in closed form at
    the point by :func:`ellips_param_to_grav`; it is exact at any height,
    not a series in ``h``.

    Parameters
    ----------
    lat : array_like
        Geodetic latitude in radians.
    h : array_like, optional
        Height above the ellipsoid in meters. Default 0.
    constants : GravityConstants, optional
        Gravity model constants. Default WGS84.

    Returns
    -------
    g : float or ndarray
        Magnitude of normal gravity (m/s^2); a float for scalar input.

    Notes
    -----
    Until v2.13 this applied the second-order free-air series
    ``gamma_0 (1 - 2 (1 + f + m - 2 f sin^2(lat)) h / a + 3 h^2 / a^2)`` at
    every height. Against the closed form it was 0.02-0.07 mGal off at
    10 km, 11-15 mGal at 100 km, 824-907 mGal at 400 km and 0.12 m/s^2 at
    1000 km (latitudes 0, 45 and 89 degrees).

    Above the surface the normal gravity vector is not exactly along the
    ellipsoid normal (the normal plumb line is curved);
    :func:`gravity_wgs84` returns its components.

    Examples
    --------
    >>> g = normal_gravity(0, 0)  # On the equator: WGS84's gamma_e
    >>> round(float(g), 10)
    9.7803253359

    >>> g = normal_gravity(np.radians(45), 1000)  # 1 km above 45 degrees
    >>> bool(g < normal_gravity(np.radians(45), 0))
    True
    """
    scalar = np.ndim(lat) == 0 and np.ndim(h) == 0
    lat_b, h_b = np.broadcast_arrays(
        np.asarray(lat, dtype=np.float64), np.asarray(h, dtype=np.float64)
    )
    g_north, g_down = _normal_gravity_ned(lat_b, h_b, constants)
    g = np.hypot(g_north, g_down).reshape(lat_b.shape)
    if scalar:
        return float(g)
    return g


def gravity_wgs84(
    lat: float,
    lon: float,
    h: float = 0.0,
) -> GravityResult:
    """
    Compute normal gravity using the WGS84 model.

    This computes the full normal gravity vector including the centrifugal
    acceleration due to Earth's rotation, exactly at any height.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians.
    h : float, optional
        Height above WGS84 ellipsoid in meters. Default 0.

    Returns
    -------
    result : GravityResult
        Gravity components and magnitude in the geodetic local level:
        ``g_down`` is along the ellipsoid normal. Normal gravity has no
        east component; its north component is zero on the ellipsoid and
        grows with height as the normal plumb line curves (it is
        ``-8.1e-5`` m/s^2 at 45 degrees and 10 km).

    Examples
    --------
    >>> result = gravity_wgs84(0, 0, 0)
    >>> abs(result.magnitude - 9.78) < 0.01
    True
    """
    g_north, g_down = _normal_gravity_ned(lat, h, WGS84)
    gn = float(g_north[0])
    gd = float(g_down[0])
    return GravityResult(
        magnitude=float(np.hypot(gn, gd)),
        g_down=gd,
        g_north=gn,
        g_east=0.0,
    )


def gravity_j2(
    lat: float,
    lon: float,
    h: float = 0.0,
    constants: GravityConstants = WGS84,
) -> GravityResult:
    """
    Compute gravity using J2 (oblateness) model.

    This simplified model includes only the J2 zonal harmonic,
    which accounts for Earth's equatorial bulge.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians. The result is independent of longitude by
        rotational symmetry: it is read (passed to ``geodetic2ecef`` to
        get the true geocentric radius and latitude), but its x, y
        contribution cancels there via ``cos**2(lon) + sin**2(lon) = 1``,
        so it never affects the returned value.
    h : float, optional
        Height above ellipsoid in meters. Default 0.
    constants : GravityConstants, optional
        Model constants. Default WGS84.

    Returns
    -------
    result : GravityResult
        Gravity components and magnitude in a geocentric local frame:
        ``g_down`` is along the line to Earth's center, not the ellipsoid
        normal, and ``g_north`` is perpendicular to it toward geocentric
        north. The axes differ from the geodetic local level by the
        geodetic-minus-geocentric latitude angle (largest, about 0.19 deg,
        at 45 deg latitude). That tilt is nearly all of ``g_north``
        (about -0.033 m/s^2 at 45 deg), so the components are not
        comparable to :func:`gravity_wgs84`'s; ``magnitude`` is.

    Examples
    --------
    >>> result = gravity_j2(0, 0, 0)  # At equator, sea level
    >>> abs(result.magnitude - 9.78) < 0.01
    True
    """
    GM = constants.GM
    a = constants.a
    f = constants.f
    J2 = constants.J2
    omega = constants.omega

    # The J2 potential below is defined in geocentric latitude at the
    # true radius under the point, not geodetic latitude at r = a + h.
    ecef = geodetic2ecef(lat, lon, h, a, f)
    r = float(np.linalg.norm(ecef))
    lat_gc = float(np.arctan2(ecef[2], np.hypot(ecef[0], ecef[1])))

    sin_lat = np.sin(lat_gc)
    cos_lat = np.cos(lat_gc)

    # J2 gravity in spherical coordinates
    r2 = r * r
    a2_r2 = (a / r) ** 2

    # Radial component (positive outward)
    g_r = -GM / r2 * (1 - 3 / 2 * J2 * a2_r2 * (3 * sin_lat**2 - 1))

    # Latitudinal component (northward): (1/r) dV/dlat with
    # V = GM/r * (1 - J2 (a/r)^2 P2(sin(lat)))
    g_lat = -GM / r2 * 3 * J2 * a2_r2 * sin_lat * cos_lat

    # Centrifugal acceleration (points away from the rotation axis):
    # local up component +centrifugal*cos_lat, north component
    # -centrifugal*sin_lat (toward the equator)
    centrifugal = omega**2 * r * cos_lat

    # Convert to local level frame (down, north, east)
    g_down = -g_r - centrifugal * cos_lat
    g_north = g_lat - centrifugal * sin_lat

    magnitude = np.sqrt(g_down**2 + g_north**2)

    return GravityResult(
        magnitude=magnitude,
        g_down=g_down,
        g_north=g_north,
        g_east=0.0,  # J2 is zonally symmetric
    )


def geoid_height_j2(
    lat: float,
    constants: GravityConstants = WGS84,
) -> float:
    """
    Compute approximate geoid height using J2 model.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    constants : GravityConstants, optional
        Model constants. Default WGS84.

    Returns
    -------
    N : float
        Deviation of the J2 equipotential surface from a mean sphere,
        in meters (equal to -a * J2 * P2(sin(lat))).

    Examples
    --------
    >>> N = geoid_height_j2(0)  # At equator
    >>> N > 0  # Equator bulges outward
    True

    Notes
    -----
    This is a simplified model: it gives the shape of the J2-only
    (non-rotating) level surface relative to a sphere of radius a, NOT
    the geoid height above the reference ellipsoid (which is what full
    geoid models like EGM2008 provide; those values are within ~±100 m).
    """
    a = constants.a
    J2 = constants.J2

    sin_lat = np.sin(lat)

    # J2 contribution to geoid height
    N = -a * J2 * (3 * sin_lat**2 - 1) / 2

    return N


def gravitational_potential(
    lat: float,
    lon: float,
    r: float,
    constants: GravityConstants = WGS84,
    n_max: int = 2,
) -> float:
    """
    Compute gravitational potential.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians.
    r : float
        Radial distance from Earth's center in meters.
    constants : GravityConstants, optional
        Model constants. Default WGS84.
    n_max : int, optional
        Maximum spherical harmonic degree. Default 2.

    Returns
    -------
    U : float
        Gravitational potential (m^2/s^2).

    Examples
    --------
    >>> U = gravitational_potential(0, 0, 6.4e6)  # Near Earth surface
    >>> bool(6.1e7 < U < 6.4e7)  # Positive ~GM/r (geodesy sign convention)
    True
    """
    GM = constants.GM
    a = constants.a
    J2 = constants.J2

    # Zonal harmonics only (simplified)
    # C_20 = -J2 / sqrt(5) for normalized coefficients
    C = np.zeros((n_max + 1, n_max + 1))
    S = np.zeros((n_max + 1, n_max + 1))

    C[0, 0] = 1.0  # Central term
    if n_max >= 2:
        C[2, 0] = -J2 / np.sqrt(5)  # Normalized J2

    V, _, _ = spherical_harmonic_sum(lat, lon, r, C, S, a, GM, n_max)

    return V


def free_air_anomaly(
    g_observed: float,
    lat: float,
    h: float,
    constants: GravityConstants = WGS84,
) -> float:
    """
    Compute free-air gravity anomaly.

    Parameters
    ----------
    g_observed : float
        Observed gravity in m/s^2.
    lat : float
        Geodetic latitude in radians.
    h : float
        Height above geoid in meters.
    constants : GravityConstants, optional
        Model constants. Default WGS84.

    Returns
    -------
    delta_g : float
        Free-air anomaly in m/s^2 (or mGal if multiplied by 1e5).

    Examples
    --------
    >>> import numpy as np
    >>> # Observed gravity slightly higher than normal
    >>> delta_g = free_air_anomaly(9.81, np.radians(45), 100)
    >>> isinstance(delta_g, float)
    True

    Notes
    -----
    The free-air anomaly is the difference between observed gravity
    and normal gravity at the observation point.
    """
    gamma = normal_gravity(lat, h, constants)
    return float(g_observed - gamma)


def bouguer_anomaly(
    g_observed: float,
    lat: float,
    h: float,
    rho: float = 2670.0,
    constants: GravityConstants = WGS84,
) -> float:
    """
    Compute simple Bouguer gravity anomaly.

    Parameters
    ----------
    g_observed : float
        Observed gravity in m/s^2.
    lat : float
        Geodetic latitude in radians.
    h : float
        Height above geoid in meters.
    rho : float, optional
        Crustal density in kg/m^3. Default 2670 (average crustal density).
    constants : GravityConstants, optional
        Model constants. Default WGS84.

    Returns
    -------
    delta_g : float
        Bouguer anomaly in m/s^2.

    Examples
    --------
    >>> import numpy as np
    >>> # Bouguer anomaly at mountain location
    >>> delta_g = bouguer_anomaly(9.81, np.radians(45), 1000)
    >>> isinstance(delta_g, float)
    True

    Notes
    -----
    The Bouguer anomaly removes the gravitational effect of the
    topographic mass between the observation point and the geoid.
    """
    G = 6.67430e-11  # Gravitational constant

    # Free-air anomaly
    fa = free_air_anomaly(g_observed, lat, h, constants)

    # Bouguer plate correction
    bouguer_correction = 2 * np.pi * G * rho * h

    return fa - bouguer_correction


def alt_ellips_param_to_flattening(
    omega: float,
    a: float,
    c20_bar: float,
    gm: float,
) -> float:
    """
    Flattening from the alternative ellipsoid parameter set.

    Port of ``altEllipsParam2Flattening``. Some reference ellipsoids
    (EGM2008 among them) are defined by ``(omega, a, C20bar, GM)`` --
    a fully normalized second-degree zonal harmonic coefficient instead
    of a flattening. This converts to the flattening ``f`` of the
    standard parameterization by Moritz's iterative method. The
    unnormalized ``J2 = -C20bar * sqrt(5)``.

    Parameters
    ----------
    omega : float
        Average rotation rate of the planet in rad/s.
    a : float
        Semi-major axis of the reference ellipsoid in meters.
    c20_bar : float
        Fully normalized second-degree zonal coefficient.
    gm : float
        Universal gravitational constant times planet mass, m^3/s^2.

    Returns
    -------
    f : float
        Flattening factor of the reference ellipsoid.

    References
    ----------
    - H. Moritz, "Geodetic reference system 1980," Bulletin geodesique
      54(3):395-405, 1980.

    Examples
    --------
    >>> # EGM2008's defining constants recover (nearly) the WGS84 flattening
    >>> f = alt_ellips_param_to_flattening(
    ...     7292115e-11, 6378136.3, -484.1654767e-6, 3986004.415e8
    ... )
    >>> round(1.0 / f, 3)
    298.258
    """
    j2 = -c20_bar * np.sqrt(5.0)

    # The MATLAB original iterates with no cap under a tolerance of
    # 1e3 ulps; for some parameter sets the fixed-point map settles
    # into a 2-cycle a few hundred ulps wide, just above that
    # tolerance, and the original then loops forever. This port runs
    # the same criterion for 500 iterations, then accepts an ulp-scale
    # cycle (relative amplitude below 1e-10 -- physically nothing) and
    # fails loudly on anything else.
    e = 0.8
    e_old = np.inf
    for _ in range(500):
        if abs(e_old - e) <= 1e3 * np.spacing(e):
            return float(1 - np.sqrt(1 - e**2))
        e_tilde = e / np.sqrt(1 - e**2)  # The second eccentricity.
        q0 = 0.5 * ((1 + 3 / e_tilde**2) * np.arctan(e_tilde) - 3 / e_tilde)
        e_old = e
        e = np.sqrt(3 * j2 + (4 / 15) * (omega**2 * a**3 / gm) * (e**3 / (2 * q0)))

    if np.isfinite(e) and abs(e_old - e) <= 1e-10 * abs(e):
        return float(1 - np.sqrt(1 - e**2))

    raise ConvergenceError(
        "alt_ellips_param_to_flattening: Moritz's eccentricity iteration "
        "did not converge in 500 iterations (the MATLAB original loops "
        "forever on such inputs). Check that the parameter set describes "
        "a physically plausible rotating oblate ellipsoid."
    )


def ellips_grav_coeffs(
    max_order: int = 2,
    is_normalized: bool = True,
    omega: float = WGS84.omega,
    a: float = WGS84.a,
    f: float = WGS84.f,
    gm: float = WGS84.GM,
) -> tuple:
    """
    Spherical harmonic coefficients of the ellipsoidal gravity field.

    Port of ``ellipsGravCoeffs``: the (unnormalized or fully
    normalized) spherical harmonic coefficients implied by an
    ellipsoidal approximation to the geoid with rotation rate
    ``omega``. Only the even zonal terms ``C_{2n,0}`` are nonzero; all
    sine coefficients are zero by symmetry. ``max_order=2`` is the J2
    model, ``max_order=4`` the J4 model. The returned ``(C, S, a, c)``
    plug directly into :func:`pytcl.gravity.spherical_harmonics.
    spherical_harmonic_sum` (``R=a``, ``GM=c``).

    Parameters
    ----------
    max_order : int, optional
        Maximum degree of the coefficients. Default 2.
    is_normalized : bool, optional
        If True (default), return fully normalized coefficients (for
        fully normalized associated Legendre functions).
    omega : float, optional
        Rotation rate in rad/s. Default WGS84.
    a : float, optional
        Semi-major axis in meters. Default WGS84.
    f : float, optional
        Flattening. Default WGS84.
    gm : float, optional
        GM in m^3/s^2. Default WGS84.

    Returns
    -------
    C : ndarray
        Cosine coefficients, shape (max_order+1, max_order+1);
        ``C[n, m]`` is the degree-n order-m coefficient.
    S : ndarray
        Sine coefficients, same shape, all zero.
    a : float
        The numerator of the ``(a/r)^n`` term, meters (the input ``a``).
    c : float
        The multiplier of the series, m^3/s^2 (equals ``gm``).

    References
    ----------
    - B. Hofmann-Wellenhof and H. Moritz, Physical Geodesy, 2nd ed.,
      Springer, 2006 (Chapters 2.5, 2.7-2.9).

    Examples
    --------
    >>> C, S, R, GM = ellips_grav_coeffs()
    >>> round(C[2, 0] * 1e6, 4)  # the WGS84-derived normalized C20
    -484.1668
    >>> bool(np.all(S == 0))
    True
    """
    C = np.zeros((max_order + 1, max_order + 1))
    S = np.zeros((max_order + 1, max_order + 1))

    b = a * (1 - f)  # Semi-minor axis.
    E = np.sqrt(a**2 - b**2)  # Linear eccentricity (Eq. 2-174).
    e = E / a  # First numerical eccentricity.
    epsilon = E / b  # Second numerical eccentricity.

    # Equations 2-137 and 2-113.
    m = omega**2 * a**2 * b / gm
    q0 = 0.5 * ((1 + 3 * b**2 / E**2) * np.arctan(E / b) - 3 * b / E)

    inner_term = (1 / 3) * (1 - (2 / 15) * (m * epsilon / q0))
    for n in range(max_order // 2 + 1):
        # Equations 2-170 and 2-167.
        C[2 * n, 0] = (
            (-1) ** n
            * 3
            * e ** (2 * n)
            / ((2 * n + 1) * (2 * n + 3))
            * (1 - n + 5 * n * inner_term)
        )
        if is_normalized:
            # Normalization per Equation 2-80.
            C[2 * n, 0] /= np.sqrt(2 * (2 * n) + 1)

    return C, S, float(a), float(gm)


@lru_cache(maxsize=16)
def _reference_zonals(n_max: int, GM: float, R: float) -> NDArray[np.floating]:
    """Fully normalized even zonals of the WGS84 normal field, in the
    model's ``(GM, R)`` frame.

    Port of the reference-field half of ``getEGMWGS84TCoeffs``: the
    ellipsoid's coefficients come from :func:`ellips_grav_coeffs` with
    the WGS84 ``omega``, ``a``, ``f`` and ``GM`` (including the
    atmosphere), then degree ``n`` is rescaled by
    ``(GM_WGS84 / GM) * (a_WGS84 / R)**n`` so it sums against the
    model's own ``GM / r * (R / r)**n`` series.
    """
    C_ell, _, a_ell, gm_ell = ellips_grav_coeffs(
        max_order=n_max,
        is_normalized=True,
        omega=WGS84.omega,
        a=WGS84.a,
        f=WGS84.f,
        gm=WGS84.GM,
    )
    degrees = np.arange(n_max + 1)
    zonals = (gm_ell / GM) * (a_ell / R) ** degrees * C_ell[:, 0]
    make_readonly(zonals)
    return zonals


def ellips_param_to_grav(
    cart_points: Optional[ArrayLike] = None,
    omega: float = WGS84.omega,
    a: float = WGS84.a,
    f: float = WGS84.f,
    gm: float = WGS84.GM,
) -> Tuple[Union[float, NDArray[np.floating]], Optional[NDArray[np.floating]]]:
    """
    Normal potential and normal gravity vector of a reference ellipsoid.

    Port of MATLAB TCL ``ellipsParam2Grav``: the closed-form potential ``U``
    (gravitational plus centrifugal) of the level ellipsoid with semi-major
    axis ``a``, flattening ``f``, rotation rate ``omega`` and gravitational
    parameter ``gm``, and its gradient, at points outside the ellipsoid, in
    ellipsoidal harmonic coordinates (Hofmann-Wellenhof and Moritz,
    *Physical Geodesy*, 2nd ed., Equations 2-126 and 2-151 to 2-153).

    Parameters
    ----------
    cart_points : array_like, optional
        ``(3, N)`` Cartesian (ECEF) points in meters, or one ``(3,)`` point.
        Omitted, the function returns the potential on the ellipsoid
        surface, ``U0 = gm / E * atan(E / b) + omega^2 a^2 / 3``.
    omega, a, f, gm : float, optional
        Rotation rate (rad/s), semi-major axis (m), flattening and
        gravitational parameter (m^3/s^2). Default: WGS84, ``gm`` including
        the atmosphere.

    Returns
    -------
    U : float or ndarray
        Normal potential (m^2/s^2), ``(N,)`` for ``(3, N)`` input, a float
        for one point or none.
    g : ndarray or None
        Normal gravity vector in ECEF (m/s^2), ``(3, N)`` or ``(3,)``;
        ``None`` when no point was given.

    Notes
    -----
    Where the ``q`` functions overflow (very far from the ellipsoid) the
    radial component uses their asymptotic form, as in MATLAB. The
    longitude component of normal gravity is zero.

    Examples
    --------
    On the WGS84 equator normal gravity is 9.7803253359 m/s^2:

    >>> import numpy as np
    >>> U, g = ellips_param_to_grav(np.array([6378137.0, 0.0, 0.0]))
    >>> round(float(np.linalg.norm(g)), 10)
    9.7803253359
    """
    from pytcl.coordinate_systems.conversions.geodetic import (
        cart2ellips_harmon,
        get_ellips_harm_axes,
    )

    b = a * (1 - f)
    E = np.sqrt(a**2 - b**2)
    if cart_points is None:
        return float(gm / E * np.arctan(E / b) + (1 / 3) * omega**2 * a**2), None

    pts = np.asarray(cart_points, dtype=np.float64)
    single = pts.ndim == 1
    pts = pts.reshape(3, -1)
    harmon = cart2ellips_harmon(pts, E)
    beta = harmon[0]
    u = harmon[2]
    w = np.sqrt((u**2 + E**2 * np.sin(beta) ** 2) / (u**2 + E**2))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        qp = 3 * (1 + u**2 / E**2) * (1 - u / E * np.arctan(E / u)) - 1
        q0 = 0.5 * ((1 + 3 * b**2 / E**2) * np.arctan(E / b) - 3 * b / E)
        q = 0.5 * ((1 + 3 * u**2 / E**2) * np.arctan(E / u) - 3 * u / E)
        U = (
            (gm / E) * np.arctan(E / u)
            + 0.5 * omega**2 * a**2 * (q / q0) * (np.sin(beta) ** 2 - 1 / 3)
            + 0.5 * omega**2 * (u**2 + E**2) * np.cos(beta) ** 2
        )
        q_rat = q / q0
        qp_rat = qp / q0
    # MATLAB's asymptotic branch: q is non-finite only for u = inf, which
    # finite coordinates reach only when their squares overflow, in a batch
    # that also holds finite points (all-non-finite u is reset to 0 above).
    if not (
        np.all(np.isfinite(q_rat)) and np.all(np.isfinite(qp_rat))
    ):  # pragma: no cover
        q_rat = b**3 / u**3
        gamma_u = (
            -(
                gm / u**2
                + (omega**2 * a**2 * 3 * b**3 / u**4)
                * (0.5 * np.sin(beta) ** 2 - 1 / 6)
                - omega**2 * u * np.cos(beta) ** 2
            )
            / w
        )
    else:
        gamma_u = (
            -(
                gm / (u**2 + E**2)
                + (omega**2 * a**2 * E / (u**2 + E**2))
                * qp_rat
                * (0.5 * np.sin(beta) ** 2 - 1 / 6)
                - omega**2 * u * np.cos(beta) ** 2
            )
            / w
        )
    gamma_beta = (
        -(
            (
                -(omega**2) * a**2 / np.sqrt(u**2 + E**2) * q_rat
                + omega**2 * np.sqrt(u**2 + E**2)
            )
            * np.sin(beta)
            * np.cos(beta)
        )
        / w
    )
    g = np.zeros((3, pts.shape[1]))
    for k in range(pts.shape[1]):
        axes, _ = get_ellips_harm_axes(harmon[:, k], E)
        g[:, k] = axes[:, 0] * gamma_beta[k] + axes[:, 2] * gamma_u[k]
    if single:
        return float(U[0]), g[:, 0]
    return U, g


def _subtract_reference_field(
    C: NDArray[np.floating], n_max: int, GM: float, R: float
) -> None:
    """Subtract the WGS84 normal field's even zonal harmonics in place.

    The disturbing potential T = W - U requires removing the reference
    ellipsoid's normal potential U, whose only nonzero coefficients are
    the even zonal harmonics (:func:`_reference_zonals`). Without this
    step the geoid height / gravity disturbance would be dominated by
    the full C20 term (a ~3 km false zonal signal). Degree 0 is left to
    the caller, which drops it.
    """
    C[2 : n_max + 1, 0] -= _reference_zonals(n_max, GM, R)[2:]


__all__ = [
    "GravityConstants",
    "GravityResult",
    "WGS84",
    "GRS80",
    "normal_gravity_somigliana",
    "normal_gravity",
    "gravity_wgs84",
    "gravity_j2",
    "geoid_height_j2",
    "gravitational_potential",
    "free_air_anomaly",
    "bouguer_anomaly",
    "alt_ellips_param_to_flattening",
    "ellips_grav_coeffs",
    "ellips_param_to_grav",
]
