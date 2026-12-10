"""
Rhumb line (loxodrome) navigation algorithms.

This module provides rhumb line navigation functions for computing
constant-bearing paths on a sphere and ellipsoid, including:
- Rhumb line distance and bearing
- Direct and inverse rhumb problems
- Rhumb line intersection
- Spherical and ellipsoidal formulations
"""

from typing import NamedTuple, Tuple

import numpy as np
from numpy.typing import NDArray

from pytcl.coordinate_systems.conversions.geodetic import _meridional_radius_e2
from pytcl.core.constants import EARTH_MEAN_RADIUS
from pytcl.navigation.geodesy import WGS84, Ellipsoid


class RhumbResult(NamedTuple):
    """
    Result of rhumb line computation.

    Attributes
    ----------
    distance : float
        Rhumb line distance in meters.
    bearing : float
        Constant bearing in radians (from north, clockwise).
    """

    distance: float
    bearing: float


class RhumbDirectResult(NamedTuple):
    """
    Result of direct rhumb problem.

    Attributes
    ----------
    lat : float
        Destination latitude in radians.
    lon : float
        Destination longitude in radians.
    """

    lat: float
    lon: float


class RhumbIntersectionResult(NamedTuple):
    """
    Result of rhumb line intersection.

    Attributes
    ----------
    lat : float
        Intersection latitude in radians.
    lon : float
        Intersection longitude in radians.
    valid : bool
        True if intersection exists.
    """

    lat: float
    lon: float
    valid: bool


EARTH_RADIUS = EARTH_MEAN_RADIUS


def _isometric_latitude(lat: float, e2: float = 0.0) -> float:
    """
    Compute isometric latitude (Mercator projection latitude).

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    e2 : float, optional
        First eccentricity squared (0 for sphere).

    Returns
    -------
    float
        Isometric latitude.
    """
    if e2 == 0:
        # Spherical case
        return np.log(np.tan(np.pi / 4 + lat / 2))
    else:
        # Ellipsoidal case
        e = np.sqrt(e2)
        sin_lat = np.sin(lat)
        return np.log(np.tan(np.pi / 4 + lat / 2)) - e / 2 * np.log(
            (1 + e * sin_lat) / (1 - e * sin_lat)
        )


def _inverse_isometric_latitude(
    psi: float, e2: float = 0.0, max_iter: int = 20
) -> float:
    """
    Compute geodetic latitude from isometric latitude.

    Parameters
    ----------
    psi : float
        Isometric latitude.
    e2 : float, optional
        First eccentricity squared (0 for sphere).
    max_iter : int, optional
        Maximum iterations for ellipsoidal case.

    Returns
    -------
    float
        Geodetic latitude in radians.
    """
    if e2 == 0:
        # Spherical case
        return 2 * np.arctan(np.exp(psi)) - np.pi / 2
    else:
        # Ellipsoidal case - iterative solution
        e = np.sqrt(e2)
        lat = 2 * np.arctan(np.exp(psi)) - np.pi / 2

        for _ in range(max_iter):
            sin_lat = np.sin(lat)
            lat_new = (
                2
                * np.arctan(
                    ((1 + e * sin_lat) / (1 - e * sin_lat)) ** (e / 2) * np.exp(psi)
                )
                - np.pi / 2
            )
            if abs(lat_new - lat) < 1e-12:
                break
            lat = lat_new

        return lat


# Gauss-Legendre rule for the meridian arc. 24 nodes reproduce the arc
# integral to rounding (measured against 40-digit mpmath quadrature) for
# e2 <= 0.2 over any latitude interval in [-pi/2, pi/2].
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(24)


def _wrap_dlon(dlon: float) -> float:
    if abs(dlon) > np.pi:
        dlon = dlon - np.sign(dlon) * 2 * np.pi
    return dlon


def _meridian_dd(lat1: float, lat2: float, e2: float) -> float:
    """
    Divided difference of the meridian arc on a unit-semi-major-axis ellipsoid.

    Returns ``(m(lat2) - m(lat1)) / (lat2 - lat1)`` where ``m`` is the meridian
    arc length from the equator, i.e. the mean meridional radius of curvature
    over the interval (the meridional radius itself when ``lat1 == lat2``).
    Quadrature of the integrand keeps full relative precision for any
    interval width, where differencing two arc lengths would not.
    """
    mid = 0.5 * (lat1 + lat2)
    half = 0.5 * (lat2 - lat1)
    radii = _meridional_radius_e2(mid + half * _GL_NODES, 1.0, e2)
    return 0.5 * float(np.dot(_GL_WEIGHTS, radii))


def _isometric_dd(lat1: float, lat2: float, e2: float) -> float:
    """
    Divided difference ``(psi(lat2) - psi(lat1)) / (lat2 - lat1)`` of the
    isometric latitude, with the derivative ``dpsi/dlat`` when equal.

    Uses ``asinh(x) - asinh(y) = asinh(x sqrt(1+y^2) - y sqrt(1+x^2))`` and
    ``atanh(x) - atanh(y) = atanh((x - y) / (1 - x y))`` with
    ``sin(lat2) - sin(lat1) = 2 cos(mid) sin(dlat / 2)`` so that no
    difference of nearly equal numbers is formed.
    """
    dlat = lat2 - lat1
    s1, s2 = np.sin(lat1), np.sin(lat2)
    c1, c2 = np.cos(lat1), np.cos(lat2)
    if dlat == 0.0:
        return float((1 - e2) / ((1 - e2 * s1 * s1) * c1))
    e = np.sqrt(e2)
    dsin = 2 * np.cos(0.5 * (lat1 + lat2)) * np.sin(0.5 * dlat)
    dpsi = np.arcsinh(dsin / (c1 * c2)) - e * np.arctanh(e * dsin / (1 - e2 * s1 * s2))
    return float(dpsi / dlat)


def _rhumb_inverse(
    lat1: float, lon1: float, lat2: float, lon2: float, a: float, e2: float
) -> RhumbResult:
    dlat = lat2 - lat1
    dlon = _wrap_dlon(lon2 - lon1)
    dm = _meridian_dd(lat1, lat2, e2)
    dpsi = _isometric_dd(lat1, lat2, e2)
    # distance = sqrt(dM^2 + (mu dlon)^2) with mu = dM/dpsi the mean radius of
    # the parallel; written with divided differences it has no cancellation
    # as the leg approaches constant latitude.
    distance = a * dm * np.hypot(dlat, dlon / dpsi)
    bearing = np.arctan2(dlon, dlat * dpsi) % (2 * np.pi)
    return RhumbResult(float(distance), float(bearing))


def _rhumb_direct(
    lat1: float, lon1: float, bearing: float, distance: float, a: float, e2: float
) -> RhumbDirectResult:
    arc = distance * np.cos(bearing) / a
    quarter = 0.5 * np.pi * _meridian_dd(0.0, 0.5 * np.pi, e2)
    m2 = lat1 * _meridian_dd(0.0, lat1, e2) + arc
    if abs(m2) > quarter:
        return RhumbDirectResult(np.nan, np.nan)

    # Newton on the latitude increment, started from the rectifying latitude.
    dlat = 0.5 * np.pi * m2 / quarter - lat1
    for _ in range(10):
        lat2 = lat1 + dlat
        step = (dlat * _meridian_dd(lat1, lat2, e2) - arc) / _meridional_radius_e2(
            lat2, 1.0, e2
        )
        dlat -= step
        if abs(step) < 1e-15:
            break
    lat2 = float(np.clip(lat1 + dlat, -0.5 * np.pi, 0.5 * np.pi))

    dlon = (
        distance
        * np.sin(bearing)
        / a
        * _isometric_dd(lat1, lat2, e2)
        / _meridian_dd(lat1, lat2, e2)
    )
    lon2 = ((lon1 + dlon + np.pi) % (2 * np.pi)) - np.pi
    return RhumbDirectResult(lat2, float(lon2))


def rhumb_distance_spherical(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    radius: float = EARTH_RADIUS,
) -> float:
    """
    Compute rhumb line distance on a sphere.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.
    radius : float, optional
        Sphere radius in meters (default: 6371 km).

    Returns
    -------
    float
        Rhumb line distance in meters.

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)
    >>> lat2, lon2 = np.radians(51), np.radians(0)
    >>> dist = rhumb_distance_spherical(lat1, lon1, lat2, lon2)

    Notes
    -----
    The distance is ``R sqrt(dlat^2 + (q dlon)^2)`` with ``q = dlat / dpsi``.
    ``q`` is evaluated as a divided difference of the isometric latitude, so it
    keeps full precision as the leg approaches constant latitude, where
    ``dlat / (psi2 - psi1)`` cancels (MATLAB's ``indirectRhumbSpherProblem``
    forms that ratio directly). Measured against 40-digit mpmath on a
    30-degree-latitude, 90-degree-longitude leg with ``dlat`` from 1e-14 to
    1e-2 rad, the relative error is below 5e-16.
    """
    return _rhumb_inverse(lat1, lon1, lat2, lon2, radius, 0.0).distance


def rhumb_bearing(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """
    Compute rhumb line bearing from point 1 to point 2.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.

    Returns
    -------
    float
        Constant bearing in radians (from north, clockwise, 0 to 2π).

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)
    >>> lat2, lon2 = np.radians(51), np.radians(0)
    >>> bearing = rhumb_bearing(lat1, lon1, lat2, lon2)
    >>> print(f"Bearing: {np.degrees(bearing):.1f}°")
    Bearing: 78.0°
    """
    return _rhumb_inverse(lat1, lon1, lat2, lon2, 1.0, 0.0).bearing


def indirect_rhumb_spherical(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    radius: float = EARTH_RADIUS,
) -> RhumbResult:
    """
    Solve the indirect rhumb problem on a sphere.

    Given two points, find the rhumb line distance and bearing.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.
    radius : float, optional
        Sphere radius in meters (default: 6371 km).

    Returns
    -------
    RhumbResult
        Distance and constant bearing.

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)  # New York
    >>> lat2, lon2 = np.radians(51), np.radians(0)   # London
    >>> result = indirect_rhumb_spherical(lat1, lon1, lat2, lon2)
    >>> result.distance > 5000000  # Over 5000 km
    True

    Notes
    -----
    See :func:`rhumb_distance_spherical` for the formulation and its measured
    accuracy on nearly east-west legs.
    """
    return _rhumb_inverse(lat1, lon1, lat2, lon2, radius, 0.0)


def direct_rhumb_spherical(
    lat1: float,
    lon1: float,
    bearing: float,
    distance: float,
    radius: float = EARTH_RADIUS,
) -> RhumbDirectResult:
    """
    Solve the direct rhumb problem on a sphere.

    Given starting point, bearing, and distance, find destination.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    bearing : float
        Constant bearing in radians (from north, clockwise).
    distance : float
        Distance in meters.
    radius : float, optional
        Sphere radius in meters (default: 6371 km).

    Returns
    -------
    RhumbDirectResult
        Destination latitude and longitude. Both are NaN when the leg would
        pass a pole: a rhumb line spirals into the pole after a finite
        distance and does not continue past it (GeographicLib's convention).

    Examples
    --------
    >>> import numpy as np
    >>> lat, lon = np.radians(40), np.radians(-74)
    >>> bearing = np.radians(90)  # Due east
    >>> dest = direct_rhumb_spherical(lat, lon, bearing, 1000000)

    Notes
    -----
    The longitude change is ``distance sin(bearing) / (R q)`` with ``q`` the
    divided difference of :func:`rhumb_distance_spherical`, so there is no
    switch between a general and an east-west branch.

    Deliberate deviation from MATLAB: ``directRhumbSpherProblem`` does not
    check for the pole and returns latitudes beyond +-pi/2.
    """
    lat2 = lat1 + distance / radius * np.cos(bearing)
    if abs(lat2) > 0.5 * np.pi:
        return RhumbDirectResult(np.nan, np.nan)
    return _rhumb_direct(lat1, lon1, bearing, distance, radius, 0.0)


def rhumb_distance_ellipsoidal(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    ellipsoid: Ellipsoid = WGS84,
) -> float:
    """
    Compute rhumb line distance on an ellipsoid.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.
    ellipsoid : Ellipsoid, optional
        Reference ellipsoid (default: WGS84).

    Returns
    -------
    float
        Rhumb line distance in meters.

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)
    >>> lat2, lon2 = np.radians(51), np.radians(0)
    >>> dist = rhumb_distance_ellipsoidal(lat1, lon1, lat2, lon2)
    >>> dist > 5000000  # Over 5000 km
    True

    Notes
    -----
    Port of ``indirectRhumbProblem`` (MATLAB TCL) without its height
    options: the distance is the exact meridian arc between the endpoints
    divided by ``|cos(azimuth)|``. MATLAB evaluates that arc as a difference
    of incomplete elliptic integrals of the second kind in reduced colatitude;
    here the same integral is evaluated by Gauss-Legendre quadrature of the
    meridional radius over the leg.

    Deliberate deviation from MATLAB: ``a |sec(az)| |E(nu2) - E(nu1)|``
    cancels catastrophically as the leg approaches constant latitude (the arc
    difference and ``sec(az)`` are both ill-conditioned until MATLAB's
    ``|az -+ pi/2| <= 2e-8`` switch to the parallel-arc formula). pytcl writes
    the distance as ``sqrt(dM^2 + (mu dlon)^2)`` with ``mu = dM / dpsi``
    evaluated from divided differences, which is exact on the parallel and
    smooth across it.

    Measured against 40-digit mpmath quadrature of the meridian arc and exact
    isometric latitudes (WGS84): relative error below 5e-16 over random legs
    in -89..89 degrees latitude, and over a 30-degree-latitude,
    90-degree-longitude leg with ``dlat`` from 1e-14 to 1e-2 rad.
    """
    return _rhumb_inverse(lat1, lon1, lat2, lon2, ellipsoid.a, ellipsoid.e2).distance


def indirect_rhumb(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    ellipsoid: Ellipsoid = WGS84,
) -> RhumbResult:
    """
    Solve the indirect rhumb problem on an ellipsoid.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.
    ellipsoid : Ellipsoid, optional
        Reference ellipsoid (default: WGS84).

    Returns
    -------
    RhumbResult
        Distance and constant bearing.

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)  # New York
    >>> lat2, lon2 = np.radians(51), np.radians(0)   # London
    >>> result = indirect_rhumb(lat1, lon1, lat2, lon2)
    >>> 0 < result.bearing < np.pi  # Eastward bearing
    True

    Notes
    -----
    Port of ``indirectRhumbProblem`` (MATLAB TCL); see
    :func:`rhumb_distance_ellipsoidal` for the formulation, its deliberate
    deviation from MATLAB on nearly east-west legs, and its measured accuracy.
    """
    return _rhumb_inverse(lat1, lon1, lat2, lon2, ellipsoid.a, ellipsoid.e2)


def direct_rhumb(
    lat1: float,
    lon1: float,
    bearing: float,
    distance: float,
    ellipsoid: Ellipsoid = WGS84,
) -> RhumbDirectResult:
    """
    Solve the direct rhumb problem on an ellipsoid.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    bearing : float
        Constant bearing in radians (from north, clockwise).
    distance : float
        Distance in meters.
    ellipsoid : Ellipsoid, optional
        Reference ellipsoid (default: WGS84).

    Returns
    -------
    RhumbDirectResult
        Destination latitude and longitude. Both are NaN when the meridian
        arc ``distance cos(bearing)`` would carry the leg past a pole: a rhumb
        line spirals into the pole after a finite distance and does not
        continue past it (GeographicLib's convention).

    Examples
    --------
    >>> import numpy as np
    >>> lat, lon = np.radians(40), np.radians(-74)
    >>> bearing = np.radians(90)  # Due east
    >>> dest = direct_rhumb(lat, lon, bearing, 100000)  # 100 km
    >>> np.degrees(dest.lon) > -74  # Moved east
    True

    Notes
    -----
    Port of ``directRhumbProblem`` (MATLAB TCL, default algorithm 0): the
    end latitude solves ``M(lat2) = M(lat1) + distance cos(bearing)`` for the
    exact meridian arc ``M`` by Newton iteration (MATLAB iterates on the
    incomplete elliptic integral in reduced colatitude; the integral is the
    same), and the longitude change is ``tan(bearing) (psi2 - psi1)``.

    Deliberate deviations from MATLAB: the longitude change is evaluated as
    ``distance sin(bearing) / mu`` with ``mu`` the divided-difference parallel
    radius of :func:`rhumb_distance_ellipsoidal`, which is the same quantity
    without the cancellation of ``tan(bearing) (psi2 - psi1)`` near
    east-west bearings (MATLAB switches formulas at ``|az -+ pi/2| <= 1e-8``);
    and a leg past the pole returns NaN, where MATLAB's iteration returns a
    latitude beyond +-pi/2.

    Measured against 40-digit mpmath (exact meridian arc inverted by root
    finding, exact isometric latitudes; WGS84) over random starts in -89..89
    degrees, bearings in [0, 2 pi) and distances up to 2e7 m: end-point error
    below 5e-9 m, including bearings within 1e-14..1e-2 rad of east-west.
    """
    return _rhumb_direct(lat1, lon1, bearing, distance, ellipsoid.a, ellipsoid.e2)


def rhumb_intersect(
    lat1: float,
    lon1: float,
    bearing1: float,
    lat2: float,
    lon2: float,
    bearing2: float,
) -> RhumbIntersectionResult:
    """
    Find intersection of two rhumb lines.

    Parameters
    ----------
    lat1, lon1 : float
        First point coordinates in radians.
    bearing1 : float
        Bearing from first point in radians.
    lat2, lon2 : float
        Second point coordinates in radians.
    bearing2 : float
        Bearing from second point in radians.

    Returns
    -------
    RhumbIntersectionResult
        Intersection point and validity flag.

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)
    >>> lat2, lon2 = np.radians(51), np.radians(0)
    >>> bearing1 = np.radians(45)
    >>> bearing2 = np.radians(270)
    >>> result = rhumb_intersect(lat1, lon1, bearing1, lat2, lon2, bearing2)
    >>> result.valid  # May or may not intersect
    True

    Notes
    -----
    Unlike great circles, two rhumb lines may not intersect (if bearings
    are parallel or if the lines diverge before meeting).
    """
    # Convert to isometric coordinates
    psi1 = _isometric_latitude(lat1)
    psi2 = _isometric_latitude(lat2)

    # Rhumb lines in isometric coordinates are straight lines:
    # psi = psi0 + (lon - lon0) / tan(bearing)
    # or lon = lon0 + (psi - psi0) * tan(bearing)

    tan_b1 = np.tan(bearing1)
    tan_b2 = np.tan(bearing2)

    # Check for parallel lines
    if abs(tan_b1 - tan_b2) < 1e-12:
        return RhumbIntersectionResult(0.0, 0.0, False)

    # Check for meridional lines (bearing = 0 or π)
    if abs(np.cos(bearing1)) > 0.99999:
        # First rhumb is nearly meridional (north-south)
        lon_i = lon1
        if abs(np.cos(bearing2)) > 0.99999:
            # Both are meridional - no intersection unless same longitude
            if abs(lon1 - lon2) < 1e-12:
                # Same meridian, infinite intersections
                return RhumbIntersectionResult((lat1 + lat2) / 2, lon1, True)
            return RhumbIntersectionResult(0.0, 0.0, False)
        psi_i = psi2 + (lon_i - lon2) / tan_b2
    elif abs(np.cos(bearing2)) > 0.99999:
        # Second rhumb is nearly meridional
        lon_i = lon2
        psi_i = psi1 + (lon_i - lon1) / tan_b1
    else:
        # General case
        # lon = lon1 + (psi - psi1) * tan_b1
        # lon = lon2 + (psi - psi2) * tan_b2
        # lon1 + (psi - psi1) * tan_b1 = lon2 + (psi - psi2) * tan_b2
        # psi * (tan_b1 - tan_b2) = lon2 - lon1 + psi1*tan_b1 - psi2*tan_b2

        psi_i = (lon2 - lon1 + psi1 * tan_b1 - psi2 * tan_b2) / (tan_b1 - tan_b2)
        lon_i = lon1 + (psi_i - psi1) * tan_b1

    # Convert back to geodetic latitude
    lat_i = _inverse_isometric_latitude(psi_i)

    # Check if valid (within reasonable range)
    if abs(lat_i) > np.pi / 2:
        return RhumbIntersectionResult(0.0, 0.0, False)

    # Normalize longitude
    lon_i = ((lon_i + np.pi) % (2 * np.pi)) - np.pi

    return RhumbIntersectionResult(float(lat_i), float(lon_i), True)


def rhumb_midpoint(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> RhumbDirectResult:
    """
    Compute midpoint along a rhumb line.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.

    Returns
    -------
    RhumbDirectResult
        Midpoint latitude and longitude.

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(0), np.radians(0)
    >>> lat2, lon2 = np.radians(10), np.radians(10)
    >>> mid = rhumb_midpoint(lat1, lon1, lat2, lon2)
    >>> np.isclose(np.degrees(mid.lat), 5, atol=0.1)
    True
    """
    result = indirect_rhumb_spherical(lat1, lon1, lat2, lon2)
    return direct_rhumb_spherical(lat1, lon1, result.bearing, result.distance / 2)


def rhumb_waypoints(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    n_points: int,
    radius: float = EARTH_RADIUS,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute multiple waypoints along a rhumb line.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.
    n_points : int
        Number of waypoints (including start and end).
    radius : float, optional
        Sphere radius in meters (default: 6371 km).

    Returns
    -------
    lats, lons : ndarray
        Arrays of waypoint latitudes and longitudes in radians.

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)
    >>> lat2, lon2 = np.radians(51), np.radians(0)
    >>> lats, lons = rhumb_waypoints(lat1, lon1, lat2, lon2, 5)
    >>> len(lats)
    5
    """
    result = indirect_rhumb_spherical(lat1, lon1, lat2, lon2, radius)

    distances = np.linspace(0, result.distance, n_points)
    lats = np.zeros(n_points)
    lons = np.zeros(n_points)

    for i, d in enumerate(distances):
        wp = direct_rhumb_spherical(lat1, lon1, result.bearing, d, radius)
        lats[i] = wp.lat
        lons[i] = wp.lon

    return lats, lons


def compare_great_circle_rhumb(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    radius: float = EARTH_RADIUS,
) -> Tuple[float, float, float]:
    """
    Compare great circle and rhumb line paths.

    Parameters
    ----------
    lat1, lon1 : float
        Starting point coordinates in radians.
    lat2, lon2 : float
        Destination point coordinates in radians.
    radius : float, optional
        Sphere radius in meters (default: 6371 km).

    Returns
    -------
    gc_distance : float
        Great circle distance in meters.
    rhumb_distance : float
        Rhumb line distance in meters.
    difference_percent : float
        Percentage difference (rhumb is longer).

    Examples
    --------
    >>> import numpy as np
    >>> lat1, lon1 = np.radians(40), np.radians(-74)  # NYC
    >>> lat2, lon2 = np.radians(51), np.radians(0)   # London
    >>> gc, rhumb, diff = compare_great_circle_rhumb(lat1, lon1, lat2, lon2)
    >>> rhumb > gc  # Rhumb is always longer
    True
    """
    from pytcl.navigation.great_circle import great_circle_distance

    gc_dist = great_circle_distance(lat1, lon1, lat2, lon2, radius)
    rhumb_dist = rhumb_distance_spherical(lat1, lon1, lat2, lon2, radius)

    diff_pct = (rhumb_dist - gc_dist) / gc_dist * 100 if gc_dist > 0 else 0.0

    return gc_dist, rhumb_dist, diff_pct


__all__ = [
    # Constants
    "EARTH_RADIUS",
    # Result types
    "RhumbResult",
    "RhumbDirectResult",
    "RhumbIntersectionResult",
    # Spherical
    "rhumb_distance_spherical",
    "rhumb_bearing",
    "indirect_rhumb_spherical",
    "direct_rhumb_spherical",
    # Ellipsoidal
    "rhumb_distance_ellipsoidal",
    "indirect_rhumb",
    "direct_rhumb",
    # Intersection
    "rhumb_intersect",
    # Waypoints
    "rhumb_midpoint",
    "rhumb_waypoints",
    # Comparison
    "compare_great_circle_rhumb",
]
