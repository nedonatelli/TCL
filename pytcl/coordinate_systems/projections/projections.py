"""
Map Projections for Tracking and Navigation.

This module provides map projection functions commonly used in tracking,
navigation, and geospatial applications. All projections convert between
geodetic coordinates (latitude, longitude) and planar map coordinates (x, y).

Projections included:
- Mercator: Conformal cylindrical projection, good for small-scale maps
- Transverse Mercator: Conformal projection for UTM zones
- UTM: Universal Transverse Mercator with zone handling
- Stereographic: Conformal azimuthal projection, good for polar regions
- Lambert Conformal Conic: Conformal conic projection for mid-latitudes
- Azimuthal Equidistant: Preserves distances from center point

All angles are in radians unless otherwise noted.

References
----------
- Snyder, J. P. "Map Projections: A Working Manual." U.S. Geological
  Survey Professional Paper 1395, 1987.
- NIMA Technical Report 8350.2, "Department of Defense World Geodetic
  System 1984," Third Edition, 2000.
- Karney, C. F. F. "Transverse Mercator with an accuracy of a few
  nanometers." Journal of Geodesy 85.8 (2011): 475-485.
"""

from typing import Any, NamedTuple, Optional, Tuple, Union, cast

import numpy as np
from numpy.typing import NDArray

from pytcl.coordinate_systems.conversions.geodetic import _meridional_radius_e2
from pytcl.core.array_utils import wrap_to_pi, wrap_to_range

# WGS84 ellipsoid parameters
WGS84_A = 6378137.0  # Semi-major axis (m)
WGS84_F = 1.0 / 298.257223563  # Flattening
WGS84_B = WGS84_A * (1 - WGS84_F)  # Semi-minor axis (m)
WGS84_E = np.sqrt(2 * WGS84_F - WGS84_F**2)  # First eccentricity
WGS84_E2 = WGS84_E**2  # First eccentricity squared
WGS84_EP2 = WGS84_E2 / (1 - WGS84_E2)  # Second eccentricity squared


class ProjectionResult(NamedTuple):
    """Result of a map projection.

    Parameters
    ----------
    x : float
        Easting coordinate in meters.
    y : float
        Northing coordinate in meters.
    scale : float
        Scale factor at the point (ratio of map distance to ground distance).
    convergence : float
        Grid convergence angle in radians (angle from true north to grid north).
    """

    x: float
    y: float
    scale: float
    convergence: float


class UTMResult(NamedTuple):
    """Result of UTM projection.

    Parameters
    ----------
    easting : float
        UTM easting coordinate in meters.
    northing : float
        UTM northing coordinate in meters.
    zone : int
        UTM zone number (1-60).
    hemisphere : str
        'N' for northern hemisphere, 'S' for southern.
    scale : float
        Scale factor at the point.
    convergence : float
        Grid convergence angle in radians.
    """

    easting: float
    northing: float
    zone: int
    hemisphere: str
    scale: float
    convergence: float


def _float_or_array(value: Any) -> Any:
    """A Python ``float`` for a 0-d value, otherwise the array unchanged.

    Keeps the builtin ``float`` that scalar calls of the projections
    returned before they accepted arrays.
    """
    return float(value) if np.ndim(value) == 0 else value


def _iterate_masked(
    start: NDArray[np.floating[Any]],
    step: Any,
    tol: float,
    max_iter: int,
    accept_converged_step: bool = False,
) -> NDArray[np.floating[Any]]:
    """Iteration where each element stops at its own convergence.

    An element whose update changes it by less than `tol` keeps its
    current value from then on (or takes that final update, if
    `accept_converged_step`); one that never gets there takes the last
    update, as a scalar loop that breaks on convergence does. An array
    therefore stops each element where a loop of scalar calls would, and
    non-convergence is silent for each element as it is for a scalar.
    """
    value = start
    active = np.ones(value.shape, dtype=bool)
    for _ in range(max_iter):
        value_new = step(value)
        converged = np.abs(value_new - value) < tol
        take = active if accept_converged_step else active & ~converged
        value = np.where(take, value_new, value)
        active &= ~converged
        if not active.any():
            break
    return value


# =============================================================================
# Mercator Projection
# =============================================================================


def _wrap_longitude_difference(
    lon: Union[float, NDArray[np.floating[Any]]],
    lon0: Union[float, NDArray[np.floating[Any]]],
) -> Union[float, NDArray[np.floating[Any]]]:
    """Longitude difference ``lon - lon0``, wrapped into [-pi, pi).

    Cylindrical and transverse projections compute their easting and
    series terms from this difference; without wrapping, a central
    meridian near +-180 degrees and a point on the far side of the
    antimeridian produce a difference near +-360 degrees instead of near
    zero (gh-25 follow-up).

    ``[()]`` rather than ``float()``: indexing a 0-d array with the empty
    tuple returns a ``np.float64`` scalar (a ``float`` subclass) without
    forcing array input through ``float()``, which raises for anything but
    a 0-d array. An array `lon` therefore still comes back as an array.

    Half-open, not `wrap_to_pi`'s closed [-pi, pi]: +180 and -180 degrees
    must map to one canonical difference so both name the same meridian.
    """
    return wrap_to_range(lon - lon0, -np.pi, np.pi)[()]


def mercator(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    lon0: float = 0.0,
    a: float = WGS84_A,
    e: float = WGS84_E,
) -> ProjectionResult:
    """
    Ellipsoidal Mercator projection (forward).

    The Mercator projection is a conformal cylindrical projection where
    rhumb lines (lines of constant bearing) appear as straight lines.
    Scale increases with latitude, becoming infinite at the poles.

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    lon0 : float, optional
        Central meridian in radians. Default is 0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e : float, optional
        First eccentricity. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates with scale and convergence; arrays of the
        broadcast shape of `lat` and `lon` for array input.

    Notes
    -----
    The Mercator projection is conformal, meaning it preserves local angles.
    However, it distorts areas, especially at high latitudes.

    The scale is ``inf`` where ``cos(lat) <= 1e-10``.

    Examples
    --------
    >>> import numpy as np
    >>> result = mercator(np.radians(45), np.radians(-75))
    >>> print(f"x={result.x:.1f}, y={result.y:.1f}")
    x=-8348961.8, y=5591295.9
    """
    lat, lon = np.broadcast_arrays(lat, lon)

    # Easting
    x = a * _wrap_longitude_difference(lon, lon0)

    # Northing using isometric latitude
    sin_lat = np.sin(lat)
    y = a * np.log(
        np.tan(np.pi / 4 + lat / 2) * ((1 - e * sin_lat) / (1 + e * sin_lat)) ** (e / 2)
    )

    # Scale factor. Uses the caller's eccentricity: this read the global
    # WGS84_E2 regardless of the `e` argument, so a custom ellipsoid was
    # honored in the projected coordinates and ignored in the scale (gh-25).
    cos_lat = np.cos(lat)
    w = np.sqrt(1 - e**2 * (sin_lat * sin_lat))
    scale = np.where(
        cos_lat > 1e-10, w / np.where(cos_lat > 1e-10, cos_lat, 1.0), np.inf
    )[()]

    # Convergence is zero for Mercator
    convergence = np.zeros(lat.shape)[()] if lat.ndim else 0.0

    return ProjectionResult(x, y, scale, convergence)


def mercator_inverse(
    x: Union[float, NDArray[np.floating[Any]]],
    y: Union[float, NDArray[np.floating[Any]]],
    lon0: float = 0.0,
    a: float = WGS84_A,
    e: float = WGS84_E,
    tol: float = 1e-12,
    max_iter: int = 10,
) -> Tuple[
    Union[float, NDArray[np.floating[Any]]], Union[float, NDArray[np.floating[Any]]]
]:
    """
    Ellipsoidal Mercator projection (inverse).

    Parameters
    ----------
    x : float or ndarray
        Easting coordinate in meters.
    y : float or ndarray
        Northing coordinate in meters. Broadcast against `x`.
    lon0 : float, optional
        Central meridian in radians. Default is 0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e : float, optional
        First eccentricity. Default is WGS84.
    tol : float, optional
        Convergence tolerance. Default is 1e-12.
    max_iter : int, optional
        Maximum iterations. Default is 10.

    Returns
    -------
    Tuple[float or ndarray, float or ndarray]
        (latitude, longitude) in radians; arrays of the broadcast shape of
        `x` and `y` for array input.

    Examples
    --------
    >>> import numpy as np
    >>> lat, lon = mercator_inverse(1000000, 5000000)
    """
    x, y = np.broadcast_arrays(x, y)

    # Longitude, canonicalized into [-pi, pi): lon0 + offset can otherwise
    # land just past the antimeridian for a central meridian near +-180
    # degrees (gh-25 follow-up).
    lon = _wrap_longitude_difference(x / a + lon0, 0.0)

    # Latitude using iterative solution. Each element stops at its own
    # convergence, so an array gives what a loop of scalar calls gives.
    t = np.exp(-y / a)
    lat = np.pi / 2 - 2 * np.arctan(t)

    active = np.ones(lat.shape, dtype=bool)
    for _ in range(max_iter):
        sin_lat = np.sin(lat)
        lat_new = np.pi / 2 - 2 * np.arctan(
            t * ((1 - e * sin_lat) / (1 + e * sin_lat)) ** (e / 2)
        )
        converged = np.abs(lat_new - lat) < tol
        lat = np.where(active & ~converged, lat_new, lat)
        active &= ~converged
        if not active.any():
            break

    lat = lat[()]
    return lat, lon


# =============================================================================
# Transverse Mercator Projection
# =============================================================================


def transverse_mercator(
    lat: float,
    lon: float,
    lat0: float = 0.0,
    lon0: float = 0.0,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> ProjectionResult:
    """
    Transverse Mercator projection (forward).

    The Transverse Mercator is a conformal projection that rotates the
    cylinder to be tangent along a meridian. It's the basis for UTM.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians.
    lat0 : float, optional
        Origin latitude in radians. Default is 0.
    lon0 : float, optional
        Central meridian in radians. Default is 0.
    k0 : float, optional
        Scale factor at central meridian. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates with scale and convergence.

    Notes
    -----
    This implementation uses the Redfearn series expansion. Measured against
    PROJ's ``+proj=tmerc`` on WGS84, worst case over latitudes 0-75 degrees:

    ==================  ==========
    From the meridian   Difference
    ==================  ==========
    2 degrees           < 0.1 mm
    3 degrees           0.1 mm
    4 degrees           0.7 mm
    5 degrees           3.3 mm
    6 degrees           11.5 mm
    ==================  ==========

    The docstring previously said "about 1 meter within 4 degrees", which
    understated it by three orders of magnitude and could have led a caller to
    reject the function as too coarse (gh-25 follow-up).

    Examples
    --------
    >>> import numpy as np
    >>> result = transverse_mercator(np.radians(45), np.radians(-75),
    ...                              lon0=np.radians(-75))
    """
    # Derived constants
    ep2 = e2 / (1 - e2)  # Second eccentricity squared
    # Third flattening, from the caller's own ellipsoid. The semi-minor axis
    # was taken from the global WGS84_B even when a custom `a` and `e2` were
    # supplied, which silently mixed two ellipsoids (gh-25). The inverse
    # sibling below (`transverse_mercator_inverse`) had the identical bug,
    # missed by the original gh-25 fix; it is now fixed the same way.
    b = a * np.sqrt(1 - e2)
    n = (a - b) / (a + b)

    # Compute meridian arc length from equator (Helmert series in
    # geodetic latitude: M = A*(lat - a1*sin2lat + a2*sin4lat - a3*sin6lat))
    A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    alpha = [
        0,  # alpha[0] unused
        3 * n / 2 - 9 * n**3 / 16,
        -(15 * n**2 / 16 - 15 * n**4 / 32),
        35 * n**3 / 48,
    ]

    # Conformal latitude
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    tan_lat = np.tan(lat)
    eta2 = ep2 * (cos_lat * cos_lat)

    # Longitude difference, wrapped so a central meridian near +-180 degrees
    # doesn't see a point on the far side of the antimeridian as ~360
    # degrees away (gh-25 follow-up).
    dlon = _wrap_longitude_difference(lon, lon0)

    # Compute projection using series
    t = tan_lat
    t2 = t * t
    t4 = t**4

    c = eta2
    c2 = c * c

    cos2 = cos_lat * cos_lat
    cos4 = cos_lat**4
    cos6 = cos_lat**6

    dl = dlon
    dl2 = dl * dl
    dl4 = dl**4
    dl6 = dl**6

    # Meridian arc length
    N = a / np.sqrt(
        1 - e2 * (sin_lat * sin_lat)
    )  # Radius of curvature in prime vertical

    # Arc length from equator to latitude. `sigma = sigma - ...` (not `-=`)
    # so the series is computed out of place: `sigma = lat` aliases the
    # caller's array, and an in-place `-=` would mutate it through that
    # alias across successive loop iterations (gh-25 follow-up).
    sigma = lat
    for i in range(1, 4):
        sigma = sigma - alpha[i] * np.sin(2 * i * lat)
    M = A * sigma

    # Arc length from origin latitude (same aliasing hazard as above).
    sigma0 = lat0
    for i in range(1, 4):
        sigma0 = sigma0 - alpha[i] * np.sin(2 * i * lat0)
    M0 = A * sigma0

    # Easting
    x = (
        k0
        * N
        * (
            dl * cos_lat
            + dl**3 * cos_lat**3 / 6 * (1 - t2 + c)
            + dl**5 * cos_lat**5 / 120 * (5 - 18 * t2 + t4 + 14 * c - 58 * t2 * c)
        )
    )

    # Northing
    y = k0 * (
        (M - M0)
        + N * tan_lat * (dl2 * cos2 / 2 + dl4 * cos4 / 24 * (5 - t2 + 9 * c + 4 * c2))
        + N * tan_lat * dl6 * cos6 / 720 * (61 - 58 * t2 + t4 + 270 * c - 330 * t2 * c)
    )

    # Scale factor
    scale = k0 * (
        1
        + dl2 * cos2 / 2 * (1 + c)
        + dl4 * cos4 / 24 * (5 - 4 * t2 + 14 * c + 13 * c2 - 28 * t2 * c)
    )

    # Convergence
    convergence = (
        dl * sin_lat
        + dl**3 * sin_lat * cos2 / 3 * (1 + 3 * c + 2 * c2)
        + dl**5 * sin_lat * cos4 / 15 * (2 - t2)
    )

    return ProjectionResult(x, y, scale, convergence)


def transverse_mercator_inverse(
    x: float,
    y: float,
    lat0: float = 0.0,
    lon0: float = 0.0,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> Tuple[float, float]:
    """
    Transverse Mercator projection (inverse).

    Parameters
    ----------
    x : float
        Easting coordinate in meters.
    y : float
        Northing coordinate in meters.
    lat0 : float, optional
        Origin latitude in radians. Default is 0.
    lon0 : float, optional
        Central meridian in radians. Default is 0.
    k0 : float, optional
        Scale factor at central meridian. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    Tuple[float, float]
        (latitude, longitude) in radians.
    """
    # Derived constants
    ep2 = e2 / (1 - e2)
    # Third flattening, from the caller's own ellipsoid (mirrors the forward
    # function's gh-25 fix): b must come from the caller's a/e2, not the
    # global WGS84_B, or a non-WGS84 caller silently mixes two ellipsoids.
    b = a * np.sqrt(1 - e2)
    n = (a - b) / (a + b)

    A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    # Rectifying -> geodetic (footpoint) latitude series
    beta = [
        0,
        3 * n / 2 - 27 * n**3 / 32,
        21 * n**2 / 16 - 55 * n**4 / 32,
        151 * n**3 / 96,
    ]

    # Arc length from origin latitude (must match the forward series).
    # `sigma0 = sigma0 - ...` (not `-=`): `sigma0 = lat0` aliases the
    # caller's array, and an in-place `-=` would mutate it through that
    # alias (gh-25 follow-up).
    sigma0 = lat0
    alpha = [
        0,
        3 * n / 2 - 9 * n**3 / 16,
        -(15 * n**2 / 16 - 15 * n**4 / 32),
        35 * n**3 / 48,
    ]
    for i in range(1, 4):
        sigma0 = sigma0 - alpha[i] * np.sin(2 * i * lat0)
    M0 = A * sigma0

    # Footprint latitude
    M = M0 + y / k0
    mu = M / A

    # `lat_fp = lat_fp + ...` (not `+=`): `lat_fp = mu` aliases mu, and the
    # loop reads mu on every iteration, so in-place accumulation feeds each
    # term a mu already corrupted by the previous one for array input.
    lat_fp = mu
    for i in range(1, 4):
        lat_fp = lat_fp + beta[i] * np.sin(2 * i * mu)

    # Parameters at footprint latitude
    sin_fp = np.sin(lat_fp)
    cos_fp = np.cos(lat_fp)
    tan_fp = np.tan(lat_fp)

    N_fp = a / np.sqrt(1 - e2 * (sin_fp * sin_fp))
    # Not _meridional_radius_e2: its `sin ** 2` squares a scalar with libm pow
    # and an array with a plain product, which differ in the last bit.
    R_fp = a * (1 - e2) / (1 - e2 * (sin_fp * sin_fp)) ** 1.5

    t = tan_fp
    t2 = t * t
    t4 = t**4

    c = ep2 * (cos_fp * cos_fp)
    c2 = c * c

    d = x / (k0 * N_fp)
    d2 = d * d
    d4 = d**4
    d6 = d**6

    # Latitude
    lat = lat_fp - N_fp * tan_fp / R_fp * (
        d2 / 2
        - d4 / 24 * (5 + 3 * t2 + 10 * c - 4 * c2 - 9 * ep2)
        + d6 / 720 * (61 + 90 * t2 + 298 * c + 45 * t4 - 252 * ep2 - 3 * c2)
    )

    # Longitude, canonicalized into [-pi, pi): for a central meridian near
    # +-180 degrees (a forced UTM zone across the antimeridian), lon0 +
    # offset can otherwise land just past the antimeridian (gh-25
    # follow-up). Cast: narrows the helper's wider Union return back to
    # this function's own unchanged scalar-only declared type.
    lon = cast(
        float,
        _wrap_longitude_difference(
            lon0
            + (
                d
                - d**3 / 6 * (1 + 2 * t2 + c)
                + d**5 / 120 * (5 - 2 * c + 28 * t2 - 3 * c2 + 8 * ep2 + 24 * t4)
            )
            / cos_fp,
            0.0,
        ),
    )

    return lat, lon


# =============================================================================
# UTM Projection
# =============================================================================


def utm_zone(
    lon: Union[float, NDArray[np.floating[Any]]],
    lat: Union[float, NDArray[np.floating[Any]]] = 0.0,
) -> Union[int, NDArray[np.intp]]:
    """
    Determine UTM zone number from longitude.

    Parameters
    ----------
    lon : float or ndarray
        Longitude in radians.
    lat : float or ndarray, optional
        Latitude in radians (used for Norway/Svalbard exceptions).
        Broadcast against `lon`.

    Returns
    -------
    int or ndarray
        UTM zone number (1-60); an integer array of the broadcast shape of
        `lon` and `lat` for array input.

    Raises
    ------
    ValueError
        If a longitude is NaN or infinite.

    Notes
    -----
    Standard zones are 6 degrees wide. Special zones exist for Norway
    and Svalbard, decided per element.
    """
    lon, lat = np.broadcast_arrays(lon, lat)
    bad = ~np.isfinite(lon)
    if bad.any():
        where = (
            f" at index {tuple(int(i) for i in np.argwhere(bad)[0])}"
            if bad.ndim
            else ""
        )
        raise ValueError(f"Longitude is not finite{where}")

    # Above about 3e306 rad the conversion overflows; such an angle carries no
    # information about its zone, so reduce it in radians first.
    with np.errstate(over="ignore"):
        lon_deg = np.degrees(lon)
    lon_deg = np.where(np.isinf(lon_deg), np.degrees(np.fmod(lon, 2 * np.pi)), lon_deg)
    lat_deg = np.degrees(lat)

    # fmod is exact, so reducing first leaves the 360 degree steps below
    # identical to taking them one at a time, but bounded for huge angles.
    lon_deg = np.fmod(lon_deg, 360.0)

    # Normalize longitude to -180 to 180
    while (low := lon_deg < -180).any():
        lon_deg = np.where(low, lon_deg + 360, lon_deg)
    while (high := lon_deg >= 180).any():
        lon_deg = np.where(high, lon_deg - 360, lon_deg)

    # Standard zone calculation
    zone = ((lon_deg + 180) / 6).astype(np.intp) + 1

    # Norway exception (zone 32 extended)
    zone = np.where(
        (56 <= lat_deg) & (lat_deg < 64) & (3 <= lon_deg) & (lon_deg < 12), 32, zone
    )

    # Svalbard exceptions
    svalbard = (72 <= lat_deg) & (lat_deg < 84)
    for lo, hi, special in ((0, 9, 31), (9, 21, 33), (21, 33, 35), (33, 42, 37)):
        zone = np.where(svalbard & (lo <= lon_deg) & (lon_deg < hi), special, zone)

    return int(zone) if zone.ndim == 0 else zone


def utm_central_meridian(
    zone: Union[int, NDArray[np.integer[Any]]],
) -> Union[float, NDArray[np.floating[Any]]]:
    """
    Get central meridian for UTM zone.

    Parameters
    ----------
    zone : int or ndarray
        UTM zone number (1-60).

    Returns
    -------
    float or ndarray
        Central meridian in radians; an array of the shape of `zone` for
        array input.

    Raises
    ------
    ValueError
        If ``zone`` is outside 1..60 (for an array, if any element is).
    """
    zone_arr = np.asarray(zone)
    outside = ~((1 <= zone_arr) & (zone_arr <= 60))
    if outside.any():
        raise ValueError(f"UTM zone must be in 1..60, got {zone_arr[outside].flat[0]}")
    return np.radians((zone_arr - 1) * 6 - 180 + 3)


def geodetic2utm(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    zone: Optional[Union[int, NDArray[np.integer[Any]]]] = None,
) -> UTMResult:
    """
    Convert geodetic coordinates to UTM.

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    zone : int or ndarray, optional
        Force specific UTM zone. If None, computed from longitude and
        latitude per element (including the Norway and Svalbard zones).

    Returns
    -------
    UTMResult
        UTM coordinates with zone information; for array input the fields
        are arrays of the broadcast shape (``hemisphere`` an array of
        ``'N'``/``'S'``). Each element matches the scalar call to within rounding.

    Examples
    --------
    >>> import numpy as np
    >>> result = geodetic2utm(np.radians(45.0), np.radians(-75.5))
    >>> print(f"Zone {result.zone}{result.hemisphere}: "
    ...       f"E={result.easting:.1f}, N={result.northing:.1f}")
    Zone 18N: E=460592.4, N=4983072.0
    """
    if zone is None:
        lat, lon = np.broadcast_arrays(lat, lon)
        zone = utm_zone(lon, lat)
    else:
        lat, lon, zone_b = np.broadcast_arrays(lat, lon, zone)
        if lat.ndim:
            zone = zone_b.copy()

    # Central meridian
    lon0 = utm_central_meridian(zone)

    # UTM scale factor
    k0 = 0.9996

    # Project
    result = transverse_mercator(lat, lon, lat0=0.0, lon0=lon0, k0=k0)

    # Apply false easting/northing
    easting = result.x + 500000.0

    north = lat >= 0
    northing = np.where(north, result.y, result.y + 10000000.0)[()]
    hemisphere = np.where(north, "N", "S")[()]
    if lat.ndim == 0:
        hemisphere = str(hemisphere)

    return UTMResult(
        easting, northing, zone, hemisphere, result.scale, result.convergence
    )


def utm2geodetic(
    easting: float,
    northing: float,
    zone: int,
    hemisphere: str = "N",
) -> Tuple[float, float]:
    """
    Convert UTM coordinates to geodetic.

    Parameters
    ----------
    easting : float
        UTM easting in meters.
    northing : float
        UTM northing in meters.
    zone : int
        UTM zone number (1-60).
    hemisphere : str, optional
        'N' for northern, 'S' for southern hemisphere.

    Returns
    -------
    Tuple[float, float]
        (latitude, longitude) in radians.

    Examples
    --------
    >>> lat, lon = utm2geodetic(500000, 5000000, 18, 'N')
    >>> print(f"Lat: {np.degrees(lat):.4f}, Lon: {np.degrees(lon):.4f}")
    Lat: 45.1535, Lon: -75.0000
    """
    # Remove false easting/northing
    x = easting - 500000.0

    if hemisphere.upper() == "S":
        y = northing - 10000000.0
    else:
        y = northing

    # Central meridian
    lon0 = utm_central_meridian(zone)

    # UTM scale factor
    k0 = 0.9996

    return transverse_mercator_inverse(x, y, lat0=0.0, lon0=lon0, k0=k0)


# =============================================================================
# Stereographic Projection
# =============================================================================


def stereographic(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> ProjectionResult:
    """
    Oblique stereographic projection (forward).

    The stereographic projection is conformal and azimuthal. It's commonly
    used for polar regions and local surveys.

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    lat0 : float
        Center latitude in radians.
    lon0 : float
        Center longitude in radians.
    k0 : float, optional
        Scale factor at center. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates with scale and convergence; arrays of the
        broadcast shape of `lat` and `lon` for array input.

    Notes
    -----
    Three cases, by ellipsoid and center:

    - Ellipsoidal oblique (``e2 > 0`` and ``|lat0| < pi/2``): delegates to
      :func:`oblique_stereographic`, EPSG method 9809, which matches PROJ's
      ``+proj=sterea`` to sub-micrometer precision for origins up to
      89 degrees latitude, away from the tear described in its Notes.
      ``scale`` is the point scale on the ellipsoid. Before v2.12.0 this
      case used a
      Gaussian-radius conformal sphere with a plain conformal-latitude
      substitution and differed from ``sterea`` by up to kilometers
      (gh-25).
    - Sphere (``e2 == 0``): the spherical stereographic projection, which
      matches ``+proj=stere +R=a``.
    - Polar (``lat0 = +-pi/2`` with ``e2 > 0``): a conformal-latitude
      substitution that diverges from PROJ's polar stereographic by 5.7 km
      at 85 degrees latitude and 34.7 km at 60 degrees (measured against
      ``+proj=stere`` on WGS84). Use :func:`polar_stereographic` instead,
      which matches PROJ/UPS to sub-nanometer precision.

    Examples
    --------
    >>> import numpy as np
    >>> # Polar stereographic centered at North Pole
    >>> result = stereographic(np.radians(85), np.radians(45),
    ...                        np.radians(90), 0)
    """
    if e2 > 0 and abs(lat0) < np.pi / 2:
        return oblique_stereographic(lat, lon, lat0, lon0, k0, a, e2)

    lat, lon = np.broadcast_arrays(lat, lon)
    e = np.sqrt(e2)

    # Conformal latitudes
    def conformal_lat(phi: Any) -> Any:
        sin_phi = np.sin(phi)
        return (
            2
            * np.arctan(
                np.tan(np.pi / 4 + phi / 2)
                * ((1 - e * sin_phi) / (1 + e * sin_phi)) ** (e / 2)
            )
            - np.pi / 2
        )

    chi = conformal_lat(lat)
    chi0 = conformal_lat(lat0)

    # Radius of curvature
    sin_lat0 = np.sin(lat0)
    N0 = a / np.sqrt(1 - e2 * sin_lat0**2)
    R = N0 * np.sqrt(1 - e2) / (1 - e2 * sin_lat0**2)

    # Projection
    sin_chi = np.sin(chi)
    cos_chi = np.cos(chi)
    sin_chi0 = np.sin(chi0)
    cos_chi0 = np.cos(chi0)

    dlon = lon - lon0
    cos_dlon = np.cos(dlon)
    sin_dlon = np.sin(dlon)

    k_denom = 1 + sin_chi0 * sin_chi + cos_chi0 * cos_chi * cos_dlon
    k = 2 * k0 / k_denom

    x = k * R * cos_chi * sin_dlon
    y = k * R * (cos_chi0 * sin_chi - sin_chi0 * cos_chi * cos_dlon)

    # Scale factor
    scale = k

    # Grid convergence: the angle from true north to grid north. The
    # stereographic projection is conformal, so this is exactly the
    # difference between the grid and true bearings of any one direction;
    # taking the direction from the point back to the projection center,
    # whose grid bearing is ``azimuth + pi`` because that ray is straight in
    # the map, gives ``back_azimuth - azimuth - pi``. Both azimuths are on
    # the conformal sphere, matching the projection above.
    azimuth = np.arctan2(
        cos_chi * sin_dlon,
        cos_chi0 * sin_chi - sin_chi0 * cos_chi * cos_dlon,
    )
    back_azimuth = np.arctan2(
        -cos_chi0 * sin_dlon,
        cos_chi * sin_chi0 - sin_chi * cos_chi0 * cos_dlon,
    )
    convergence = _float_or_array(wrap_to_pi(back_azimuth - azimuth - np.pi))

    return ProjectionResult(x, y, scale, convergence)


def stereographic_inverse(
    x: Union[float, NDArray[np.floating[Any]]],
    y: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
    tol: float = 1e-12,
    max_iter: int = 10,
) -> Tuple[
    Union[float, NDArray[np.floating[Any]]], Union[float, NDArray[np.floating[Any]]]
]:
    """
    Oblique stereographic projection (inverse).

    Parameters
    ----------
    x : float or ndarray
        Easting in meters.
    y : float or ndarray
        Northing in meters. Broadcast against `x`.
    lat0 : float
        Center latitude in radians.
    lon0 : float
        Center longitude in radians.
    k0 : float, optional
        Scale factor at center. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.
    tol : float, optional
        Convergence tolerance of the polar case's latitude iteration.
        Default is 1e-12.
    max_iter : int, optional
        Maximum iterations of the polar case's latitude iteration. Default
        is 10.

    Returns
    -------
    Tuple[float or ndarray, float or ndarray]
        (latitude, longitude) in radians; arrays of the broadcast shape of
        `x` and `y` for array input.

    Notes
    -----
    Inverts :func:`stereographic` case by case: the ellipsoidal oblique case
    (``e2 > 0`` and ``|lat0| < pi/2``) delegates to
    :func:`oblique_stereographic_inverse` (EPSG method 9809, PROJ
    ``+proj=sterea``), which ignores ``tol`` and ``max_iter``.

    Each element of an array iterates to its own convergence and takes the
    last iterate if it does not converge within `max_iter`, silently, as a
    scalar call does.
    """
    if e2 > 0 and abs(lat0) < np.pi / 2:
        return oblique_stereographic_inverse(x, y, lat0, lon0, k0, a, e2)

    x, y = np.broadcast_arrays(x, y)
    e = np.sqrt(e2)

    # Conformal latitude of center
    sin_lat0 = np.sin(lat0)
    chi0 = (
        2
        * np.arctan(
            np.tan(np.pi / 4 + lat0 / 2)
            * ((1 - e * sin_lat0) / (1 + e * sin_lat0)) ** (e / 2)
        )
        - np.pi / 2
    )

    sin_chi0 = np.sin(chi0)
    cos_chi0 = np.cos(chi0)

    # Radius
    N0 = a / np.sqrt(1 - e2 * sin_lat0**2)
    R = N0 * np.sqrt(1 - e2) / (1 - e2 * sin_lat0**2)

    # Distance from center
    rho = np.sqrt(x * x + y * y)

    # The center itself has no direction; 1.0 keeps its lanes finite and
    # its result is replaced below.
    at_center = rho < 1e-10
    rho = np.where(at_center, 1.0, rho)

    c = 2 * np.arctan(rho / (2 * k0 * R))
    sin_c = np.sin(c)
    cos_c = np.cos(c)

    # Conformal latitude
    chi = np.arcsin(cos_c * sin_chi0 + y * sin_c * cos_chi0 / rho)

    # Longitude, canonicalized into [-pi, pi): lon0 + offset can otherwise
    # land just past the antimeridian for a center near +-180 degrees
    # (gh-25 follow-up).
    lon = _wrap_longitude_difference(
        lon0 + np.arctan2(x * sin_c, rho * cos_chi0 * cos_c - y * sin_chi0 * sin_c),
        0.0,
    )

    # Invert conformal latitude
    def _conformal_lat_step(lat: Any) -> Any:
        sin_lat = np.sin(lat)
        return (
            2
            * np.arctan(
                np.tan(np.pi / 4 + chi / 2)
                * ((1 + e * sin_lat) / (1 - e * sin_lat)) ** (e / 2)
            )
            - np.pi / 2
        )

    lat = _iterate_masked(chi, _conformal_lat_step, tol, max_iter)

    return np.where(at_center, lat0, lat)[()], np.where(at_center, lon0, lon)[()]


def polar_stereographic(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    north: bool = True,
    k0: float = 0.994,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> ProjectionResult:
    """
    Polar stereographic projection (forward).

    Standard polar stereographic used for polar regions.

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    north : bool, optional
        True for North Pole center, False for South Pole. Default is True.
    k0 : float, optional
        Scale factor at pole. Default is 0.994 (UPS standard).
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates with scale and convergence; arrays of the
        broadcast shape of `lat` and `lon` for array input.

    Notes
    -----
    Uses the exact ellipsoidal polar stereographic equations
    (Snyder 1987, eqs. 15-9 and 21-33/21-34), matching standard
    UPS/EPSG implementations.

    Examples
    --------
    >>> import numpy as np
    >>> # Arctic location
    >>> result = polar_stereographic(np.radians(80), np.radians(45))
    """
    lat, lon = np.broadcast_arrays(lat, lon)
    e = np.sqrt(e2)

    # Work in the north-polar aspect; mirror for the south
    if north:
        phi, lam = lat, lon
    else:
        phi, lam = -lat, -lon

    sin_phi = np.sin(phi)
    t = np.tan(np.pi / 4 - phi / 2) * ((1 + e * sin_phi) / (1 - e * sin_phi)) ** (e / 2)
    rho = 2 * a * k0 * t / np.sqrt((1 + e) ** (1 + e) * (1 - e) ** (1 - e))

    x = rho * np.sin(lam)
    y = -rho * np.cos(lam)
    if not north:
        x, y = -x, -y

    # Scale factor k = rho / (a * m); at the pole the limit is k0
    cos_phi = np.cos(phi)
    off_pole = cos_phi > 1e-12
    m = np.where(off_pole, cos_phi, 1.0) / np.sqrt(1 - e2 * (sin_phi * sin_phi))
    scale = np.where(off_pole, rho / (a * m), k0)[()]

    # Grid convergence: +dlon (north aspect), -dlon (south aspect)
    convergence = lam[()]

    return ProjectionResult(x, y, scale, convergence)


# =============================================================================
# Lambert Conformal Conic Projection
# =============================================================================


def lambert_conformal_conic(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    lat1: float,
    lat2: float,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> ProjectionResult:
    """
    Lambert Conformal Conic projection (forward).

    A conformal conic projection with two standard parallels where
    scale is exact. Good for mid-latitude regions with east-west extent.

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    lat0 : float
        Origin latitude in radians.
    lon0 : float
        Central meridian in radians.
    lat1 : float
        First standard parallel in radians.
    lat2 : float
        Second standard parallel in radians.
    k0 : float, optional
        Scale factor. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates with scale and convergence; arrays of the
        broadcast shape of `lat` and `lon` for array input.

    Examples
    --------
    >>> import numpy as np
    >>> # Continental US projection
    >>> result = lambert_conformal_conic(
    ...     np.radians(40), np.radians(-100),
    ...     lat0=np.radians(39), lon0=np.radians(-96),
    ...     lat1=np.radians(33), lat2=np.radians(45)
    ... )
    """
    lat, lon = np.broadcast_arrays(lat, lon)
    e = np.sqrt(e2)

    # Compute m and t for each latitude
    def compute_m(phi: Any) -> Any:
        sin_phi = np.sin(phi)
        return np.cos(phi) / np.sqrt(1 - e2 * (sin_phi * sin_phi))

    def compute_t(phi: Any) -> Any:
        sin_phi = np.sin(phi)
        return np.tan(np.pi / 4 - phi / 2) / (
            ((1 - e * sin_phi) / (1 + e * sin_phi)) ** (e / 2)
        )

    m1 = compute_m(lat1)
    m2 = compute_m(lat2)
    t0 = compute_t(lat0)
    t1 = compute_t(lat1)
    t2 = compute_t(lat2)
    t = compute_t(lat)

    # Cone constant
    if abs(lat1 - lat2) < 1e-10:
        n = np.sin(lat1)
    else:
        n = (np.log(m1) - np.log(m2)) / (np.log(t1) - np.log(t2))

    # Projection constants
    F = m1 / (n * t1**n)
    rho0 = a * F * t0**n * k0
    rho = a * F * t**n * k0

    # Coordinates. The longitude difference is wrapped into [-pi, pi)
    # before scaling by the cone constant n: for n != 1, sin/cos of
    # n * (lon - lon0) is not 2*pi-periodic in the unwrapped difference, so
    # a central meridian near +-180 degrees and a point across the
    # antimeridian produced a scaled angle far from the true small-angle
    # value (gh-25 follow-up; same defect class as oblique_stereographic).
    theta = n * _wrap_longitude_difference(lon, lon0)
    x = rho * np.sin(theta)
    y = rho0 - rho * np.cos(theta)

    # Scale factor
    m = compute_m(lat)
    scale = k0 * n * F * t**n / m

    # Convergence
    convergence = theta

    return ProjectionResult(x, y, scale, convergence)


def lambert_conformal_conic_inverse(
    x: Union[float, NDArray[np.floating[Any]]],
    y: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    lat1: float,
    lat2: float,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
    tol: float = 1e-12,
    max_iter: int = 10,
) -> Tuple[
    Union[float, NDArray[np.floating[Any]]], Union[float, NDArray[np.floating[Any]]]
]:
    """
    Lambert Conformal Conic projection (inverse).

    Parameters
    ----------
    x : float or ndarray
        Easting in meters.
    y : float or ndarray
        Northing in meters. Broadcast against `x`.
    lat0 : float
        Origin latitude in radians.
    lon0 : float
        Central meridian in radians.
    lat1 : float
        First standard parallel in radians.
    lat2 : float
        Second standard parallel in radians.
    k0 : float, optional
        Scale factor. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.
    tol : float, optional
        Convergence tolerance. Default is 1e-12.
    max_iter : int, optional
        Maximum iterations. Default is 10.

    Returns
    -------
    Tuple[float or ndarray, float or ndarray]
        (latitude, longitude) in radians; arrays of the broadcast shape of
        `x` and `y` for array input.

    Notes
    -----
    Each element of an array iterates to its own convergence and takes the
    last iterate if it does not converge within `max_iter`, silently, as a
    scalar call does.
    """
    x, y = np.broadcast_arrays(x, y)
    e = np.sqrt(e2)

    def compute_m(phi: float) -> float:
        sin_phi = np.sin(phi)
        return np.cos(phi) / np.sqrt(1 - e2 * (sin_phi * sin_phi))

    def compute_t(phi: float) -> float:
        sin_phi = np.sin(phi)
        return np.tan(np.pi / 4 - phi / 2) / (
            ((1 - e * sin_phi) / (1 + e * sin_phi)) ** (e / 2)
        )

    m1 = compute_m(lat1)
    m2 = compute_m(lat2)
    t0 = compute_t(lat0)
    t1 = compute_t(lat1)
    t2 = compute_t(lat2)

    if abs(lat1 - lat2) < 1e-10:
        n = np.sin(lat1)
    else:
        n = (np.log(m1) - np.log(m2)) / (np.log(t1) - np.log(t2))

    F = m1 / (n * t1**n)
    rho0 = a * F * t0**n * k0

    # Compute rho and theta
    rho_prime = rho0 - y
    rho = np.sign(n) * np.sqrt(x * x + rho_prime * rho_prime)
    theta = np.arctan2(np.sign(n) * x, np.sign(n) * rho_prime)

    # Compute t from rho
    t = (rho / (a * F * k0)) ** (1 / n)

    # Compute latitude iteratively
    def _latitude_step(lat: Any) -> Any:
        sin_lat = np.sin(lat)
        return np.pi / 2 - 2 * np.arctan(
            t * ((1 - e * sin_lat) / (1 + e * sin_lat)) ** (e / 2)
        )

    lat = _iterate_masked(np.pi / 2 - 2 * np.arctan(t), _latitude_step, tol, max_iter)

    # Longitude, canonicalized into [-pi, pi): lon0 + offset can otherwise
    # land just past the antimeridian for a central meridian near +-180
    # degrees (gh-25 follow-up).
    lon = _wrap_longitude_difference(theta / n + lon0, 0.0)

    return lat[()], lon


# =============================================================================
# Azimuthal Equidistant Projection
# =============================================================================


def _authalic_radius(a: float, e2: float) -> float:
    """Radius of the sphere with the same surface area as the ellipsoid."""
    if e2 == 0:
        return a
    e = np.sqrt(e2)
    q_p = 1 + (1 - e2) / (2 * e) * np.log((1 + e) / (1 - e))
    return a * np.sqrt(q_p / 2)


def azimuthal_equidistant(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> ProjectionResult:
    """
    Azimuthal equidistant projection (forward).

    Distances from the center point are preserved. Useful for showing
    distances from a specific location (e.g., radio coverage).

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    lat0 : float
        Center latitude in radians.
    lon0 : float
        Center longitude in radians.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates with scale and convergence; arrays of the
        broadcast shape of `lat` and `lon` for array input.

    Notes
    -----
    This implementation uses the spherical approximation for simplicity.
    For exact ellipsoidal distances (matching PROJ's ``+proj=aeqd``), use
    :func:`azimuthal_equidistant_exact`.

    This projection is not conformal, so there is no single scale factor.
    The radial scale is exactly 1 by construction and is what
    ``ProjectionResult.scale`` reports; the tangential scale is
    ``c / sin(c)`` for angular distance ``c`` from the center, reaching
    about 1.005 at 1,000 km and 1.11 at 5,000 km. ``convergence`` accounts
    for this and is the true grid convergence, not the conformal
    approximation.

    Examples
    --------
    >>> import numpy as np
    >>> result = azimuthal_equidistant(np.radians(40), np.radians(-75),
    ...                                np.radians(38.9), np.radians(-77))
    """
    lat, lon = np.broadcast_arrays(lat, lon)

    # Use spherical approximation with authalic radius
    R = _authalic_radius(a, e2)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lat0 = np.sin(lat0)
    cos_lat0 = np.cos(lat0)

    dlon = lon - lon0
    cos_dlon = np.cos(dlon)
    sin_dlon = np.sin(dlon)

    # Angular distance from center
    cos_c = sin_lat0 * sin_lat + cos_lat0 * cos_lat * cos_dlon
    cos_c = np.clip(cos_c, -1, 1)
    c = np.arccos(cos_c)

    # The center has no direction; c = 1 keeps its lanes finite and its
    # result is replaced below.
    at_center = c < 1e-10
    c = np.where(at_center, 1.0, c)

    # Azimuth from center
    k = R * c / np.sin(c)

    x = k * cos_lat * sin_dlon
    y = k * (cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon)

    # Radial scale is exactly 1 by construction; this projection is not
    # conformal, so there is no single scale factor -- the tangential scale
    # is c / sin(c), which grows without bound away from the center (about
    # 1.11 at 5,000 km). ``ProjectionResult.scale`` reports the radial one.
    scale = _float_or_array(np.ones(c.shape)[()])

    # Grid convergence: the angle from true north to grid north. Unlike the
    # conformal projections above, the projected meridian here is not simply
    # rotated -- decomposed in the map's polar frame at this point it has a
    # radial component -cos(back_azimuth) and a tangential component
    # (c / sin c) * sin(back_azimuth), and the convergence follows from their
    # ratio. The two agree in the small-c limit, where c / sin c -> 1.
    azimuth = np.arctan2(
        cos_lat * sin_dlon,
        cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon,
    )
    back_azimuth = np.arctan2(
        -cos_lat0 * sin_dlon,
        cos_lat * sin_lat0 - sin_lat * cos_lat0 * cos_dlon,
    )
    convergence = wrap_to_pi(
        -azimuth
        - np.arctan2(
            (c / np.sin(c)) * np.sin(back_azimuth),
            -np.cos(back_azimuth),
        )
    )

    return ProjectionResult(
        np.where(at_center, 0.0, x)[()],
        np.where(at_center, 0.0, y)[()],
        scale,
        _float_or_array(np.where(at_center, 0.0, convergence)[()]),
    )


def azimuthal_equidistant_inverse(
    x: Union[float, NDArray[np.floating[Any]]],
    y: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> Tuple[
    Union[float, NDArray[np.floating[Any]]], Union[float, NDArray[np.floating[Any]]]
]:
    """
    Azimuthal equidistant projection (inverse).

    Parameters
    ----------
    x : float or ndarray
        Easting in meters.
    y : float or ndarray
        Northing in meters. Broadcast against `x`.
    lat0 : float
        Center latitude in radians.
    lon0 : float
        Center longitude in radians.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    Tuple[float or ndarray, float or ndarray]
        (latitude, longitude) in radians; arrays of the broadcast shape of
        `x` and `y` for array input.
    """
    x, y = np.broadcast_arrays(x, y)
    R = _authalic_radius(a, e2)

    rho = np.sqrt(x * x + y * y)

    # The center has no direction; 1.0 keeps its lanes finite and its
    # result is replaced below.
    at_center = rho < 1e-10
    rho = np.where(at_center, 1.0, rho)

    c = rho / R
    sin_c = np.sin(c)
    cos_c = np.cos(c)

    sin_lat0 = np.sin(lat0)
    cos_lat0 = np.cos(lat0)

    lat = np.arcsin(cos_c * sin_lat0 + y * sin_c * cos_lat0 / rho)
    # Canonicalize into [-pi, pi): lon0 + offset can otherwise land just
    # past the antimeridian for a center near +-180 degrees (gh-25
    # follow-up).
    lon = _wrap_longitude_difference(
        lon0 + np.arctan2(x * sin_c, rho * cos_lat0 * cos_c - y * sin_lat0 * sin_c),
        0.0,
    )

    return np.where(at_center, lat0, lat)[()], np.where(at_center, lon0, lon)[()]


def _sterea_constants(
    lat0: float, k0: float, a: float, e2: float
) -> Tuple[float, float, float, float, float]:
    """Conformal-sphere constants of EPSG method 9809 at the origin.

    Returns (R, n, c, chi0, e) where R is the conformal sphere radius,
    n and c the latitude-mapping constants, and chi0 the conformal
    latitude of the origin on that sphere.
    """
    e = np.sqrt(e2)
    sin_lat0 = np.sin(lat0)
    cos_lat0 = np.cos(lat0)
    rho0 = _meridional_radius_e2(lat0, a, e2)
    nu0 = a / np.sqrt(1 - e2 * sin_lat0**2)
    R = np.sqrt(rho0 * nu0)
    n2_minus_1 = e2 * cos_lat0**4 / (1 - e2)
    n = np.sqrt(1 + n2_minus_1)

    # The EPSG formulas use S1 = (1 + sin)/(1 - sin) and recover angles from
    # sin = (w - 1)/(w + 1), which overflow or lose all digits near the pole.
    # Same quantities, stably: S1 = tan(pi/4 + lat/2)^2, sin(chi) =
    # (w - 1)/(w + 1) is chi = 2 atan(sqrt(w)) - pi/2, and since
    # (1 - sin chi0')/(1 + sin chi0') = 1/w1, EPSG's c * w1 is exactly
    # (n + sin lat0)/(n - sin lat0). Writing n -+ sin lat0 as
    # (n - 1) + (1 -+ sin lat0) avoids cancelling two numbers near 1.
    s1 = _tan_quarter_squared(lat0)
    s2 = (1 - e * sin_lat0) / (1 + e * sin_lat0)
    w1 = (s1 * s2**e) ** n
    if sin_lat0 >= 0:
        one_minus_sin = cos_lat0**2 / (1 + sin_lat0)
        one_plus_sin = 1 + sin_lat0
    else:
        one_minus_sin = 1 - sin_lat0
        one_plus_sin = cos_lat0**2 / (1 - sin_lat0)
    n_minus_1 = n2_minus_1 / (n + 1)
    w2 = (n_minus_1 + one_plus_sin) / (n_minus_1 + one_minus_sin)
    c = w2 / w1
    chi0 = _chi_from_w(w2)
    return R, n, c, chi0, e


def _tan_quarter(phi: Any) -> Any:
    """tan(pi/4 + phi/2), accurate up to either pole.

    Evaluating the tangent directly rounds ``pi/4 + phi/2``, an absolute
    error of about 1e-16 that is a large relative error when ``phi`` is
    within a few ulps of pi/2. ``(1 + sin phi) / cos phi`` and its
    reciprocal form ``cos phi / (1 - sin phi)`` are the same value; each is
    free of cancellation in its own hemisphere.
    """
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    # Both forms are evaluated; the one for the other hemisphere may divide
    # by zero at a pole and is discarded.
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sin_phi >= 0, (1 + sin_phi) / cos_phi, cos_phi / (1 - sin_phi))[
            ()
        ]


def _tan_quarter_squared(phi: Any) -> Any:
    """(1 + sin phi) / (1 - sin phi), finite and accurate up to the pole."""
    tan_quarter = _tan_quarter(phi)
    return tan_quarter * tan_quarter


def _chi_from_w(w: float) -> float:
    """chi with sin(chi) = (w - 1) / (w + 1), accurate as w -> 0 or inf."""
    return 2 * np.arctan(np.sqrt(w)) - np.pi / 2


def oblique_stereographic(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> ProjectionResult:
    """
    Oblique (double) stereographic projection, EPSG method 9809 (forward).

    The ellipsoid is first mapped conformally onto a sphere of Gaussian
    radius at the origin using the full EPSG latitude mapping (constants
    ``n`` and ``c``), then that sphere is projected stereographically.
    This is the algorithm PROJ implements as ``+proj=sterea`` (the
    projection of the Dutch RD grid, EPSG:28992), so coordinates from this
    function are interchangeable with PROJ output. :func:`stereographic`
    delegates here for an ellipsoid and a non-polar origin.

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    lat0 : float
        Origin latitude in radians.
    lon0 : float
        Origin longitude in radians.
    k0 : float, optional
        Scale factor at the origin. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates with scale and convergence; arrays of the
        broadcast shape of `lat` and `lon` for array input.

    Notes
    -----
    Accuracy: within 6.1e-9 m of EPSG 9809 evaluated at 60 digits on 3000
    random origins with ``|lat0| <= 1.55`` rad and points within 0.3 rad of
    them, and finite for an origin or a point at either pole. PROJ's
    ``sterea`` agrees to sub-micrometer for origins up to 89 degrees, but
    itself drifts closer to the pole (1.03e-3 m at ``lat0`` = 89.99 deg).

    The map tears along the origin's antimeridian beyond the pole. The
    longitude difference is scaled by ``n > 1`` (any real ellipsoid), so
    ``lon - lon0`` just below +180 and just above -180 map to different
    points: with ``lat0`` = 75 deg and ``lat`` = 85 deg, ``x`` tends to
    -27.32 m from one side and +27.32 m from the other, a 55 m jump (at
    0.001 deg either side, -17.28 m and +17.28 m). PROJ's ``sterea`` tears
    the same way; exactly on the line it takes the +180 branch and this
    function the -180 branch.

    References
    ----------
    - IOGP Publication 373-7-2, "Coordinate Conversions and
      Transformations including Formulas", EPSG method code 9809.

    Examples
    --------
    >>> import numpy as np
    >>> res = oblique_stereographic(np.radians(53.0), np.radians(6.0),
    ...                             np.radians(52.156161), np.radians(5.387639),
    ...                             k0=0.9999079)
    >>> bool(abs(res.scale - 0.9999079) < 1e-3)
    True
    """
    lat, lon = np.broadcast_arrays(lat, lon)
    R, n, c, chi0, e = _sterea_constants(lat0, k0, a, e2)

    sin_lat = np.sin(lat)
    sa = _tan_quarter_squared(lat)
    sb = (1 - e * sin_lat) / (1 + e * sin_lat)
    w = c * (sa * sb**e) ** n
    chi = _chi_from_w(w)
    # Wrap the longitude difference into [-pi, pi) before scaling by n: for
    # n != 1 (any real ellipsoid), sin/cos of n * (lon - lon0) is not
    # 2*pi-periodic in the unwrapped difference, so an origin near +-180
    # degrees and a point on the far side of the antimeridian produced a
    # scaled angle far from the true small-angle value (gh-25 follow-up).
    dlam = n * _wrap_longitude_difference(lon, lon0)

    sin_chi = np.sin(chi)
    cos_chi = np.cos(chi)
    sin_chi0 = np.sin(chi0)
    cos_chi0 = np.cos(chi0)
    cos_dlam = np.cos(dlam)
    sin_dlam = np.sin(dlam)

    B = 1 + sin_chi * sin_chi0 + cos_chi * cos_chi0 * cos_dlam
    x = 2 * R * k0 * cos_chi * sin_dlam / B
    y = 2 * R * k0 * (sin_chi * cos_chi0 - cos_chi * sin_chi0 * cos_dlam) / B

    # Composite conformal scale: ellipsoid -> conformal sphere
    # (n R cos(chi) / (nu cos(lat))) times sphere -> plane (2 k0 / B).
    nu = a / np.sqrt(1 - e2 * (sin_lat * sin_lat))
    scale = _float_or_array(2 * n * R * k0 * cos_chi / (B * nu * np.cos(lat)))

    # Grid convergence via the ray back to the projection center, which is
    # straight in the map; conformality transfers sphere bearings to
    # ellipsoid bearings unchanged (meridians map to meridians).
    azimuth = np.arctan2(
        cos_chi * sin_dlam,
        cos_chi0 * sin_chi - sin_chi0 * cos_chi * cos_dlam,
    )
    back_azimuth = np.arctan2(
        -cos_chi0 * sin_dlam,
        cos_chi * sin_chi0 - sin_chi * cos_chi0 * cos_dlam,
    )
    convergence = _float_or_array(wrap_to_pi(back_azimuth - azimuth - np.pi))

    return ProjectionResult(_float_or_array(x), _float_or_array(y), scale, convergence)


def oblique_stereographic_inverse(
    x: Union[float, NDArray[np.floating[Any]]],
    y: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    k0: float = 1.0,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> Tuple[
    Union[float, NDArray[np.floating[Any]]], Union[float, NDArray[np.floating[Any]]]
]:
    """
    Oblique (double) stereographic projection, EPSG method 9809 (inverse).

    Parameters
    ----------
    x : float or ndarray
        Easting in meters.
    y : float or ndarray
        Northing in meters. Broadcast against `x`.
    lat0 : float
        Origin latitude in radians.
    lon0 : float
        Origin longitude in radians.
    k0 : float, optional
        Scale factor at the origin. Default is 1.0.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    Tuple[float or ndarray, float or ndarray]
        (latitude, longitude) in radians; arrays of the broadcast shape of
        `x` and `y` for array input.

    Examples
    --------
    >>> import numpy as np
    >>> lat0, lon0 = np.radians(52.156161), np.radians(5.387639)
    >>> fwd = oblique_stereographic(np.radians(53.0), np.radians(6.0),
    ...                             lat0, lon0, k0=0.9999079)
    >>> lat, lon = oblique_stereographic_inverse(fwd.x, fwd.y, lat0, lon0,
    ...                                          k0=0.9999079)
    >>> bool(abs(np.degrees(lat) - 53.0) < 1e-9)
    True
    """
    x, y = np.broadcast_arrays(x, y)
    if lat0 < 0:
        # The projection is symmetric under (lat, lat0, y) -> -(lat, lat0, y).
        # Solve in the northern aspect: the EPSG inverse's h = 4 R k0
        # tan(chi0) + g cancels catastrophically as chi0 -> -pi/2.
        lat_north, lon = oblique_stereographic_inverse(x, -y, -lat0, lon0, k0, a, e2)
        return -lat_north, lon

    R, n, c, chi0, e = _sterea_constants(lat0, k0, a, e2)

    g = 2 * R * k0 * np.tan(np.pi / 4 - chi0 / 2)
    h = 4 * R * k0 * np.tan(chi0) + g
    i = np.arctan2(x, h + y)
    j = np.arctan2(x, g - y) - i
    chi = chi0 + 2 * np.arctan((y - x * np.tan(j / 2)) / (2 * R * k0))
    dlam = j + 2 * i
    # Canonicalize into [-pi, pi): lon0 + offset can otherwise land just
    # past the antimeridian for an origin near +-180 degrees (gh-25
    # follow-up).
    lon = _wrap_longitude_difference(dlam / n + lon0, 0.0)

    # Invert the conformal-latitude mapping for the geodetic latitude:
    # psi is the sphere's isometric latitude log(tan(pi/4 + chi/2)) pulled
    # back through n and c; _tan_quarter keeps it finite at the poles.
    psi = (np.log(_tan_quarter(chi)) - 0.5 * np.log(c)) / n

    def _newton_step(lat: Any) -> Any:
        sin_lat = np.sin(lat)
        psi_i = np.log(
            _tan_quarter(lat) * ((1 - e * sin_lat) / (1 + e * sin_lat)) ** (e / 2)
        )
        return lat - (psi_i - psi) * np.cos(lat) * (1 - e2 * (sin_lat * sin_lat)) / (
            1 - e2
        )

    lat = _iterate_masked(
        2 * np.arctan(np.exp(psi)) - np.pi / 2,
        _newton_step,
        1e-14,
        25,
        accept_converged_step=True,
    )

    return _float_or_array(lat[()]), _float_or_array(lon)


def azimuthal_equidistant_exact(
    lat: Union[float, NDArray[np.floating[Any]]],
    lon: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> ProjectionResult:
    """
    Exact ellipsoidal azimuthal equidistant projection (forward).

    The map coordinates are the true geodesic distance and azimuth from
    the projection center: ``x = s12 sin(az1)``, ``y = s12 cos(az1)``,
    computed with Karney's algorithm (geographiclib). This is what PROJ's
    ``+proj=aeqd`` computes on an ellipsoid, so unlike
    :func:`azimuthal_equidistant` -- a spherical approximation on the
    authalic sphere -- distances from the center are exact everywhere,
    antipodes included.

    Requires the ``geodesy`` extra (geographiclib).

    Parameters
    ----------
    lat : float or ndarray
        Geodetic latitude in radians.
    lon : float or ndarray
        Longitude in radians. Broadcast against `lat`.
    lat0 : float
        Center latitude in radians.
    lon0 : float
        Center longitude in radians.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    ProjectionResult
        Projected coordinates. ``scale`` is the radial scale, exactly 1
        by construction; ``convergence`` is the true grid convergence,
        computed from the geodesic azimuths and reduced length. Arrays of
        the broadcast shape of `lat` and `lon` for array input.

    Raises
    ------
    DependencyError
        If geographiclib is not installed.

    Examples
    --------
    >>> import numpy as np
    >>> res = azimuthal_equidistant_exact(np.radians(40), np.radians(-75),
    ...                                   np.radians(38.9), np.radians(-77))
    >>> bool(np.hypot(res.x, res.y) > 0)
    True
    >>> res.scale
    1.0
    """
    geod = _karney_geodesic(a, e2)
    from geographiclib.geodesic import Geodesic

    lat, lon = np.broadcast_arrays(lat, lon)

    def _project(lat_i: float, lon_i: float) -> Tuple[float, float, float]:
        g = geod.Inverse(
            np.degrees(lat0),
            np.degrees(lon0),
            np.degrees(lat_i),
            np.degrees(lon_i),
            Geodesic.STANDARD | Geodesic.REDUCEDLENGTH,
        )
        s12 = g["s12"]
        if s12 < 1e-9:
            return 0.0, 0.0, 0.0

        az1 = np.radians(g["azi1"])
        az2 = np.radians(g["azi2"])
        m12 = g["m12"]

        x = s12 * np.sin(az1)
        y = s12 * np.cos(az1)

        # Radial scale is exactly 1 by construction. The tangential scale is
        # s12 / m12 (map arc over the geodesic's reduced length), which the
        # convergence must account for, exactly as the spherical version
        # accounts for c / sin(c) -- its special case with m12 = R sin(s/R).
        back_azimuth = wrap_to_pi(az2 + np.pi)
        convergence = float(
            wrap_to_pi(
                -az1
                - np.arctan2((s12 / m12) * np.sin(back_azimuth), -np.cos(back_azimuth))
            )
        )
        return float(x), float(y), convergence

    # geographiclib solves one geodesic at a time.
    if lat.ndim == 0:
        x, y, convergence = _project(float(lat), float(lon))
        return ProjectionResult(x, y, 1.0, convergence)
    solved = np.array(
        [_project(la, lo) for la, lo in zip(lat.flat, lon.flat, strict=True)]
    )
    x, y, convergence = solved.reshape(lat.shape + (3,)).transpose(
        (-1,) + tuple(range(lat.ndim))
    )
    return ProjectionResult(x, y, np.ones(lat.shape), convergence)


def azimuthal_equidistant_exact_inverse(
    x: Union[float, NDArray[np.floating[Any]]],
    y: Union[float, NDArray[np.floating[Any]]],
    lat0: float,
    lon0: float,
    a: float = WGS84_A,
    e2: float = WGS84_E2,
) -> Tuple[
    Union[float, NDArray[np.floating[Any]]], Union[float, NDArray[np.floating[Any]]]
]:
    """
    Exact ellipsoidal azimuthal equidistant projection (inverse).

    Solves the direct geodesic problem from the projection center with
    azimuth ``atan2(x, y)`` and distance ``hypot(x, y)`` (Karney's
    algorithm, geographiclib). Requires the ``geodesy`` extra.

    Parameters
    ----------
    x : float or ndarray
        Easting in meters.
    y : float or ndarray
        Northing in meters. Broadcast against `x`.
    lat0 : float
        Center latitude in radians.
    lon0 : float
        Center longitude in radians.
    a : float, optional
        Semi-major axis in meters. Default is WGS84.
    e2 : float, optional
        First eccentricity squared. Default is WGS84.

    Returns
    -------
    Tuple[float or ndarray, float or ndarray]
        (latitude, longitude) in radians; arrays of the broadcast shape of
        `x` and `y` for array input.

    Raises
    ------
    DependencyError
        If geographiclib is not installed.

    Examples
    --------
    >>> import numpy as np
    >>> lat0, lon0 = np.radians(38.9), np.radians(-77)
    >>> fwd = azimuthal_equidistant_exact(np.radians(40), np.radians(-75),
    ...                                   lat0, lon0)
    >>> lat, lon = azimuthal_equidistant_exact_inverse(fwd.x, fwd.y,
    ...                                                lat0, lon0)
    >>> bool(abs(np.degrees(lat) - 40.0) < 1e-9)
    True
    """
    geod = _karney_geodesic(a, e2)
    x, y = np.broadcast_arrays(x, y)

    def _unproject(x_i: float, y_i: float) -> Tuple[float, float]:
        s = float(np.hypot(x_i, y_i))
        if s < 1e-9:
            return float(lat0), float(lon0)
        az = np.degrees(np.arctan2(x_i, y_i))
        g = geod.Direct(np.degrees(lat0), np.degrees(lon0), az, s)
        return float(np.radians(g["lat2"])), float(np.radians(g["lon2"]))

    # geographiclib solves one geodesic at a time.
    if x.ndim == 0:
        return _unproject(float(x), float(y))
    solved = np.array(
        [_unproject(xi, yi) for xi, yi in zip(x.flat, y.flat, strict=True)]
    )
    lat, lon = solved.reshape(x.shape + (2,)).transpose((-1,) + tuple(range(x.ndim)))
    return lat, lon


def _karney_geodesic(a: float, e2: float):
    """A geographiclib Geodesic for (a, e2), or a loud DependencyError."""
    try:
        from geographiclib.geodesic import Geodesic
    except ImportError:
        from pytcl.core.exceptions import DependencyError

        raise DependencyError(
            "azimuthal_equidistant_exact requires geographiclib. "
            "Install the `geodesy` extra: pip install nrl-tracker[geodesy]."
        ) from None
    f = 1.0 - np.sqrt(1.0 - e2)
    return Geodesic(a, f)


# =============================================================================
# Batch Operations
# =============================================================================


def geodetic2utm_batch(
    lats: NDArray[np.floating],
    lons: NDArray[np.floating],
    zone: Optional[int] = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.intp], NDArray[Any]]:
    """
    Batch convert geodetic coordinates to UTM.

    Parameters
    ----------
    lats : ndarray
        Geodetic latitudes in radians.
    lons : ndarray
        Longitudes in radians.
    zone : int, optional
        Force specific UTM zone. If None, computed per point.

    Returns
    -------
    eastings : ndarray
        UTM eastings in meters.
    northings : ndarray
        UTM northings in meters.
    zones : ndarray
        UTM zone numbers.
    hemispheres : ndarray
        Hemisphere characters ('N' or 'S').
    """
    n = len(lats)
    eastings = np.zeros(n)
    northings = np.zeros(n)
    zones = np.zeros(n, dtype=np.int_)
    hemispheres = np.empty(n, dtype="U1")

    for i in range(n):
        result = geodetic2utm(lats[i], lons[i], zone)
        eastings[i] = result.easting
        northings[i] = result.northing
        zones[i] = result.zone
        hemispheres[i] = result.hemisphere

    return eastings, northings, zones, hemispheres


__all__ = [
    # Constants
    "WGS84_A",
    "WGS84_B",
    "WGS84_F",
    "WGS84_E",
    "WGS84_E2",
    "WGS84_EP2",
    # Result types
    "ProjectionResult",
    "UTMResult",
    # Mercator
    "mercator",
    "mercator_inverse",
    # Transverse Mercator
    "transverse_mercator",
    "transverse_mercator_inverse",
    # UTM
    "utm_zone",
    "utm_central_meridian",
    "geodetic2utm",
    "utm2geodetic",
    "geodetic2utm_batch",
    # Stereographic
    "stereographic",
    "stereographic_inverse",
    "oblique_stereographic",
    "oblique_stereographic_inverse",
    "polar_stereographic",
    # Lambert Conformal Conic
    "lambert_conformal_conic",
    "lambert_conformal_conic_inverse",
    # Azimuthal Equidistant
    "azimuthal_equidistant",
    "azimuthal_equidistant_inverse",
    "azimuthal_equidistant_exact",
    "azimuthal_equidistant_exact_inverse",
]
