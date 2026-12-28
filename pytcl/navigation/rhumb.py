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
    # Steps fall below 1e-15 rad within 5 iterations for e2 <= 0.2 (measured
    # over 20,000 random legs per ellipsoid), so 6 leave one step of margin.
    dlat = 0.5 * np.pi * m2 / quarter - lat1
    for _ in range(6):
        lat2 = lat1 + dlat
        dlat -= (dlat * _meridian_dd(lat1, lat2, e2) - arc) / _meridional_radius_e2(
            lat2, 1.0, e2
        )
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


def _mercator_y(lat: float, a: float, e: float) -> float:
    """Ellipsoidal Mercator northing (MATLAB ``ellips2Mercator``)."""
    s = np.sin(lat)
    return a * (np.arctanh(s) - e * np.arctanh(e * s))


def _conformal_to_geodetic_lat(sin_chi: float, cos_chi: float, e: float) -> float:
    """Geodetic latitude from a conformal latitude (MATLAB
    ``sinCosConformLat2EllipsLat``: fixed-point iteration on the sine)."""
    s = sin_chi
    # The iteration contracts by about e**2 per step (WGS84: 0.0067), so it
    # reaches the one-ulp stop within 10 steps; 64 is never reached.
    for _ in range(64):
        p = np.exp(e * np.arctanh(e * s))
        term1 = (1 + sin_chi) * p * p
        term2 = 1 - sin_chi
        s_new = (term1 - term2) / (term1 + term2)
        if abs(s - s_new) <= np.spacing(abs(s)):
            break
        s = s_new
    p = np.exp(e * np.arctanh(e * s))
    c = 0.5 * ((1 + s) / p + (1 - s) * p) * cos_chi
    return float(np.arctan2(s, c))


def rhumb_intersect(
    lat1: float,
    lon1: float,
    bearing1: float,
    lat2: float,
    lon2: float,
    bearing2: float,
    ellipsoid: Ellipsoid = WGS84,
) -> RhumbIntersectionResult:
    """
    Find where two rhumb lines, followed forward, first meet.

    Port of MATLAB ``rhumbIntersect``. Rhumb lines are straight in
    ellipsoidal Mercator coordinates, and the projection repeats every
    ``2*pi*a`` in x, so the line from point 2 is tried shifted by -1, 0
    and +1 repeats. Of the meetings both lines reach going forward
    (positive distance along each heading), the one with the smallest
    summed Mercator path length is returned.

    Parameters
    ----------
    lat1, lon1 : float
        First point's geodetic coordinates in radians. Not a pole.
    bearing1 : float
        Heading from the first point in radians East of North.
    lat2, lon2 : float
        Second point's geodetic coordinates in radians. Not a pole.
    bearing2 : float
        Heading from the second point in radians East of North.
    ellipsoid : Ellipsoid, optional
        Reference ellipsoid. Default WGS84.

    Returns
    -------
    RhumbIntersectionResult
        Intersection latitude and longitude (in [-pi, pi)) and a validity
        flag. ``valid`` is False, with zero coordinates, when the lines do
        not meet going forward within one revolution of the Earth (MATLAB
        returns an empty matrix), which includes parallel headings.

    Examples
    --------
    >>> import numpy as np
    >>> result = rhumb_intersect(0.0, 0.0, np.radians(45),
    ...                          0.0, np.radians(10), np.radians(-45))
    >>> result.valid
    True
    >>> round(float(np.degrees(result.lon)), 6)
    5.0
    """
    a = ellipsoid.a
    e = np.sqrt(ellipsoid.e2)
    x1, y1 = a * lon1, _mercator_y(lat1, a, e)
    x2, y2 = a * lon2, _mercator_y(lat2, a, e)
    s1, c1 = np.sin(bearing1), np.cos(bearing1)
    s2, c2 = np.sin(bearing2), np.cos(bearing2)

    term11 = c2 * (x2 - x1) + s2 * (y1 - y2)
    term12 = c1 * (x2 - x1) + s1 * (y1 - y2)
    denom = s1 * c2 - s2 * c1
    delta_x = 2 * np.pi * a

    best = None
    if denom != 0:
        for k2 in (-1, 0, 1):
            r1 = (term11 + k2 * c2 * delta_x) / denom
            r2 = (term12 + k2 * c1 * delta_x) / denom
            if r1 > 0 and r2 > 0 and (best is None or r1 + r2 < best[0] + best[1]):
                best = (r1, r2)
    if best is None or best[0] > delta_x or best[1] > delta_x:
        return RhumbIntersectionResult(0.0, 0.0, False)

    x = best[0] * s1 + x1
    y = best[0] * c1 + y1
    chi = 2 * np.arctan(np.tanh(y / (2 * a)))
    lat = _conformal_to_geodetic_lat(np.sin(chi), np.cos(chi), e)
    lon = x / a
    if not -np.pi <= lon < np.pi:
        lon = np.mod(lon + np.pi, 2 * np.pi) - np.pi
    return RhumbIntersectionResult(lat, float(lon), True)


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
