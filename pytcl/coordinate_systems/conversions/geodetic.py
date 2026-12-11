"""
Geodetic coordinate conversions.

This module provides functions for converting between geodetic (latitude,
longitude, altitude) and Earth-centered coordinate systems (ECEF), as well
as local tangent plane coordinates (ENU, NED).
"""

from typing import Any, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.core.constants import WGS84
from pytcl.core.exceptions import MethodError


def geodetic2ecef(
    lat: ArrayLike,
    lon: ArrayLike,
    alt: ArrayLike,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> NDArray[np.floating]:
    """
    Convert geodetic coordinates to ECEF (Earth-Centered Earth-Fixed).

    Parameters
    ----------
    lat : array_like
        Geodetic latitude in radians.
    lon : array_like
        Geodetic longitude in radians.
    alt : array_like
        Altitude above the reference ellipsoid in meters.
    a : float, optional
        Semi-major axis of the reference ellipsoid in meters.
        Default is WGS84 value.
    f : float, optional
        Flattening of the reference ellipsoid.
        Default is WGS84 value.

    Returns
    -------
    ecef : ndarray
        ECEF coordinates [x, y, z] in meters.
        Shape is (3,) for single point or (3, n) for multiple points.

    Examples
    --------
    >>> lat, lon, alt = np.radians(45), np.radians(-75), 100.0
    >>> ecef = geodetic2ecef(lat, lon, alt)
    >>> np.round(ecef / 1e6, 3)  # In millions of meters
    array([ 1.169, -4.364,  4.487])

    See Also
    --------
    ecef2geodetic : Inverse conversion.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    alt = np.asarray(alt, dtype=np.float64)
    # A pre-existing (buggy) input pattern returned a flat (3,) array
    # whenever lat alone had size 1, regardless of lon/alt: a size-1-array
    # lat with scalar lon/alt got squeezed to (3,) even though
    # np.broadcast_shapes((1,), (), ()) is (1,), not () -- (3,1) would be
    # the principled shape. That squeeze is preserved below exactly as it
    # was, so this patch stays additive on the crash path (lat scalar
    # paired with a larger lon/alt, which always raised) instead of also
    # changing a shape that previously worked. Normalizing the size-1
    # case to (3,1) is a v2.12 change, not this one -- see CHANGELOG.
    lat_was_size_one = lat.size == 1
    lat, lon, alt = np.broadcast_arrays(lat, lon, alt)

    # Eccentricity squared
    e2 = 2 * f - f**2

    # Prime vertical radius of curvature
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    N = a / np.sqrt(1 - e2 * sin_lat**2)

    # ECEF coordinates
    x = (N + alt) * cos_lat * np.cos(lon)
    y = (N + alt) * cos_lat * np.sin(lon)
    z = (N * (1 - e2) + alt) * sin_lat

    if lat_was_size_one and x.size == 1:
        # .item() rather than float(): float() on a (1,)-shaped array
        # raises under NumPy >= 2.
        return np.array(
            [x.item(), y.item(), z.item()],
            dtype=np.float64,
        )

    return np.array([x, y, z], dtype=np.float64)


# Radius, as a multiple of e2 * a (42.7 km for WGS84), inside which 'direct'
# and 'iterative' hand a point to Fukushima's method. The forward residual on
# WGS84, WGS84 scaled to a = 1 and f = 1/50 puts the 'direct' failure edge
# at 1.00 to 1.02 e2 * a and the 'iterative' 1 mm edge at 7.35 e2 * a (10.5
# at f = 1/50); the radii are about 10x and 3x those.
_INTERIOR_E2A = {"direct": 10.0, "iterative": 30.0}


def _fukushima(p, z, a, e2):
    """Fukushima's Halley iteration for geodetic latitude and altitude.

    Port of ``FukishimaAlg`` in MATLAB ``Cart2Ellipse.m`` (T. Fukushima,
    "Transformation from Cartesian to geodetic coordinates accelerated by
    Halley's method", J. Geodesy 79 (2006) 689-693), vectorized. As in
    MATLAB, ``C`` is renormalized to 1 after each step, and a point stops
    when ``S`` becomes non-finite (on the z axis) or after 500 steps.
    MATLAB also stops when ``S`` repeats exactly; here it stops when a step
    moves ``S`` by at most 1e-12 relative, because about 10% of surface
    points cycle between neighboring floats and never repeat, running all
    500 steps (inside the evolute some cycle 4 ulp wide). Halley's step
    converges cubically, so the step that passes this test leaves ``S`` at
    float accuracy. ``A`` is recomputed from the final ``S`` and ``C``
    (MATLAB keeps the one from before the last step, which an exact repeat
    makes equal). Returns latitude and altitude; on the z axis
    (including the origin, where ``sign(z) = 0``) latitude is
    ``sign(z) pi / 2`` and altitude ``|z| - b``.
    """
    ec = np.sqrt(1.0 - e2)
    b = a * ec
    zp = np.abs(z)
    P = p / a
    Z = (ec / a) * zp
    S = Z.copy()
    C = ec * P
    active = np.ones(S.shape, dtype=bool)
    steps = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        while active.any() and steps < 500:
            steps += 1
            Si, Ci, Pi, Zi = S[active], C[active], P[active], Z[active]
            Ai = np.sqrt(Si**2 + Ci**2)
            Bi = 1.5 * e2 * Si * Ci**2 * ((Pi * Si - Zi * Ci) * Ai - e2 * Si * Ci)
            Fi = Pi * Ai**3 - e2 * Ci**3
            Di = Zi * Ai**3 + e2 * Si**3
            S_new = (Di * Fi - Bi * Si) / (Fi**2 - Bi * Ci)
            finite = np.isfinite(S_new)
            S[active] = S_new
            C[active] = np.where(finite, 1.0, Ci)
            settled = np.abs(S_new - Si) <= 1e-12 * np.abs(S_new)
            active[active] = finite & ~(settled & (Ci == 1.0))
        A = np.sqrt(S**2 + C**2)
        Cc = ec * C
        on_axis = ~np.isfinite(S)
        lat = np.where(on_axis, np.pi / 2, np.arctan(S / Cc)) * np.sign(z)
        alt = np.where(
            on_axis, zp - b, (p * Cc + zp * S - b * A) / np.sqrt(Cc**2 + S**2)
        )
    # In the equatorial plane S stays 0 and the result is lat = 0,
    # alt = p - a, except where the step's denominator is exactly 0 (p = e2 a
    # for some directions, or p so small that C^3 underflows): MATLAB then
    # takes the point for one on the z axis and returns alt = -b, up to
    # 2.1e4 m wrong for WGS84. Use the closed form there.
    equatorial = (z == 0) & (p > 0)
    lat = np.where(equatorial, 0.0, lat)
    alt = np.where(equatorial, p - a, alt)
    return lat, alt


def _vermeille(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
    z: NDArray[np.floating],
    p: NDArray[np.floating],
    a: float,
    e2: float,
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    e4 = e2**2
    p_n = (x**2 + y**2) / a**2
    q = (1 - e2) * z**2 / a**2
    r = (p_n + q - e4) / 6
    s = e4 * p_n * q / (4 * r**3)
    t = np.cbrt(1 + s + np.sqrt(s * (2 + s)))
    u = r * (1 + t + 1 / t)
    v = np.sqrt(u**2 + e4 * q)
    w = e2 * (u + v - q) / (2 * v)
    k = np.sqrt(u + v + w**2) - w
    D = k * p / (k + e2)
    dist = np.sqrt(D**2 + z**2)
    return 2 * np.arctan2(z, D + dist), (k + e2 - 1) / k * dist


def ecef2geodetic(
    ecef: ArrayLike,
    a: float = WGS84.a,
    f: float = WGS84.f,
    method: str = "iterative",
) -> Tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """
    Convert ECEF coordinates to geodetic coordinates.

    Parameters
    ----------
    ecef : array_like
        ECEF coordinates [x, y, z] in meters.
    a : float, optional
        Semi-major axis of the reference ellipsoid.
    f : float, optional
        Flattening of the reference ellipsoid.
    method : str, optional
        Algorithm to use, matched exactly (case-sensitive):

        - ``'iterative'``: Bowring-style fixed-point iteration (default)
        - ``'direct'``: Closed-form solution (Vermeille's method)
        - ``'fukushima'``: Fukushima's Halley iteration, the method MATLAB
          ``Cart2Ellipse`` uses for large flattening and near the center

        Measured against a 40-digit oracle on 20000 seeded points per band,
        ``'direct'`` is more accurate in altitude than ``'iterative'`` by
        about 90x for altitudes of -10 km to 100 km, about 55x for 100 km to
        2000 km, and about 5x near GEO (35000 km to 36000 km). For altitudes
        of -6300 km to -1000 km (deep inside the Earth) ``'direct'`` is
        within 3.6e-9 m and ``'iterative'`` within 2.0e-8 m (its points near
        the center are computed with ``'fukushima'``; see Notes).
        ``'fukushima'`` is within 2.1e-8 m in every band, ``'direct'``
        within 1.7e-8 m.

        Above 2000 km, by the forward residual (see Notes) on 400 seeded
        points per band, ``'iterative'`` degrades with altitude: within
        0.20 mm for 2000 km to 5000 km, 0.61 mm for 5000 km to 20000 km,
        1.07 mm for 20000 km to 35000 km, 5.6 mm for 36000 km to 4e5 km and
        0.28 m for 4e5 km to 1e8 km. ``'direct'`` and ``'fukushima'`` stay
        within 1.7e-8 m up to 35000 km, 1.2e-7 m up to 4e5 km and 3.2e-5 m
        up to 1e8 km, about the rounding of the input coordinates. Prefer
        either for points well above the Earth.

    Returns
    -------
    lat : ndarray
        Geodetic latitude in radians.
    lon : ndarray
        Geodetic longitude in radians.
    alt : ndarray
        Altitude above the ellipsoid in meters.

    Raises
    ------
    MethodError
        If ``method`` is not exactly ``'iterative'``, ``'direct'`` or
        ``'fukushima'``.

    Notes
    -----
    Near the Earth's center ``'direct'`` returns NaN or values wrong by
    many orders of magnitude (within about ``e2 a``, 42.7 km for WGS84, with
    ``e2`` the first eccentricity squared), and ``'iterative'`` is off by up
    to about ``e2 a`` and by more than 1 mm out to about ``7 e2 a``. Points
    within ``10 e2 a`` (``'direct'``) or ``30 e2 a`` (``'iterative'``) of the
    center are therefore computed with ``'fukushima'``; the rest are
    unchanged. Measured by the forward residual (the distance between the
    input and the point rebuilt from the result, in 40-digit arithmetic)
    over 309 directions at 70 radii from 1e-300 m to ``60 e2 a``,
    ``'fukushima'`` stays within 2.6e-9 m on WGS84, 4.9e-9 m at
    ``f = 1/50`` and 3.6e-9 m on a sphere. Inside ``e2 a`` the geodetic
    coordinates of a point are not unique (several ellipsoid normals pass
    through it); any of them gives a zero residual.

    ``'fukushima'`` departs from MATLAB in two places. MATLAB stops when
    ``S`` repeats exactly, which about 10% of surface points never do (they
    cycle between neighboring floats), so they run all 500 steps; here a
    point stops when a step moves ``S`` by at most 1e-12 relative, which
    Halley's cubic convergence makes a float-accurate stop. And in the
    equatorial
    plane (``z = 0``), where the step's denominator can be exactly zero
    (``p = e2 a`` along some directions, or ``p`` so small that it
    underflows), MATLAB treats the point as on the z axis and returns
    ``alt = -b``, up to 2.1e4 m wrong; here such points get the exact
    ``lat = 0``, ``alt = p - a``.

    The exact ECEF origin, where latitude is undefined, gives
    ``(pi/2, 0, -b)`` for every method, with ``b`` the semi-minor axis.

    Examples
    --------
    >>> ecef = geodetic2ecef(np.radians(45), np.radians(-75), 100.0)
    >>> lat, lon, alt = ecef2geodetic(ecef)
    >>> round(float(np.degrees(lat)), 6), round(float(np.degrees(lon)), 6)
    (45.0, -75.0)
    >>> round(float(alt), 3)
    100.0

    See Also
    --------
    geodetic2ecef : Inverse conversion.
    """
    if method not in ("iterative", "direct", "fukushima"):
        raise MethodError(
            f"unknown method {method!r}: expected 'iterative', 'direct' or 'fukushima'"
        )

    ecef = np.asarray(ecef, dtype=np.float64)

    if ecef.ndim == 1:
        ecef = ecef.reshape(3, 1)
    elif ecef.shape[0] != 3 and ecef.shape[1] == 3:
        ecef = ecef.T

    x = ecef[0]
    y = ecef[1]
    z = ecef[2]

    # Derived constants
    e2 = 2 * f - f**2  # First eccentricity squared
    b = a * (1 - f)  # Semi-minor axis
    ep2 = (a**2 - b**2) / b**2  # Second eccentricity squared

    # Longitude is straightforward
    lon = np.arctan2(y, x)

    # Distance from z-axis
    p = np.sqrt(x**2 + y**2)

    if method == "fukushima":
        # hypot: x**2 + y**2 underflows to 0 for |x|, |y| below about 1e-154.
        lat, alt = _fukushima(np.hypot(x, y), z, a, e2)
        at_origin = (x == 0) & (y == 0) & (z == 0)
        lat = np.where(at_origin, np.pi / 2, lat)
    elif method == "iterative":
        # Bowring's iterative method
        # Initial estimate
        theta = np.arctan2(z * a, p * b)
        lat = np.arctan2(
            z + ep2 * b * np.sin(theta) ** 3, p - e2 * a * np.cos(theta) ** 3
        )

        # Iterate for improved accuracy
        for _ in range(5):
            sin_lat = np.sin(lat)
            N = a / np.sqrt(1 - e2 * sin_lat**2)
            lat_new = np.arctan2(z + e2 * N * sin_lat, p)
            if np.all(np.abs(lat_new - lat) < 1e-12):
                break
            lat = lat_new

        sin_lat = np.sin(lat)
        cos_lat = np.cos(lat)
        N = a / np.sqrt(1 - e2 * sin_lat**2)

        # Altitude
        # Use cos_lat when available, otherwise use sin_lat with guard against division by zero
        with np.errstate(divide="ignore", invalid="ignore"):
            alt = np.where(
                np.abs(cos_lat) > 1e-10,
                p / cos_lat - N,
                np.abs(z) / np.abs(sin_lat) - N * (1 - e2),
            )
    else:
        # Direct/closed-form method (Vermeille 2002)
        with np.errstate(divide="ignore", invalid="ignore"):
            lat, alt = _vermeille(x, y, z, p, a, e2)
        at_origin = (p == 0) & (z == 0)
        lat = np.where(at_origin, np.pi / 2, lat)
        alt = np.where(at_origin, -b, alt)

    if method != "fukushima":
        p_exact = np.hypot(x, y)
        radius = np.hypot(p_exact, z)
        interior = (radius < _INTERIOR_E2A[method] * e2 * a) & (radius > 0)
        if interior.any():
            lat = np.where(interior, 0.0, lat)
            alt = np.where(interior, 0.0, alt)
            lat[interior], alt[interior] = _fukushima(
                p_exact[interior], z[interior], a, e2
            )

    if lat.size == 1:
        return lat.item(), lon.item(), alt.item()

    return lat, lon, alt


def geodetic2enu(
    lat: ArrayLike,
    lon: ArrayLike,
    alt: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    alt_ref: float,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> NDArray[np.floating]:
    """
    Convert geodetic coordinates to local ENU (East-North-Up) coordinates.

    Parameters
    ----------
    lat : array_like
        Geodetic latitude in radians.
    lon : array_like
        Geodetic longitude in radians.
    alt : array_like
        Altitude in meters.
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    alt_ref : float
        Reference point altitude in meters.
    a : float, optional
        Semi-major axis of the reference ellipsoid.
    f : float, optional
        Flattening of the reference ellipsoid.

    Returns
    -------
    enu : ndarray
        Local ENU coordinates [east, north, up] in meters.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.coordinate_systems import geodetic2enu
    >>> # Reference point: San Francisco Airport (-122.375°, 37.615°)
    >>> lat_ref = np.radians(37.615)
    >>> lon_ref = np.radians(-122.375)
    >>> alt_ref = 0
    >>> # Target point: 2 km north, 1 km east of reference
    >>> # Approximate location using small offsets
    >>> lat_target = lat_ref + np.radians(0.01)
    >>> lon_target = lon_ref + np.radians(0.01)
    >>> alt_target = 100  # 100 m elevation
    >>> enu = geodetic2enu(lat_target, lon_target, alt_target,
    ...                      lat_ref, lon_ref, alt_ref)
    >>> # ENU coordinates should show positive north and east offsets
    >>> enu[0] > 0 and enu[1] > 0  # East > 0, North > 0
    True
    >>> bool(abs(enu[2] - 100) < 1)  # Up approximately the altitude difference
    True

    See Also
    --------
    enu2geodetic : Inverse conversion.
    ecef2enu : ECEF to ENU conversion.
    """
    # Convert both to ECEF
    ecef = geodetic2ecef(lat, lon, alt, a, f)
    ecef_ref = geodetic2ecef(lat_ref, lon_ref, alt_ref, a, f)

    # Get ENU from ECEF difference
    return ecef2enu(ecef, lat_ref, lon_ref, ecef_ref)


def ecef2enu(
    ecef: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    ecef_ref: Optional[ArrayLike] = None,
) -> NDArray[np.floating]:
    """
    Convert ECEF coordinates to local ENU coordinates.

    Parameters
    ----------
    ecef : array_like
        ECEF coordinates [x, y, z] in meters.
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    ecef_ref : array_like, optional
        Reference point ECEF coordinates. If None, computed from lat_ref, lon_ref.

    Returns
    -------
    enu : ndarray
        Local ENU coordinates [east, north, up] in meters.

    Examples
    --------
    Convert an aircraft position from ECEF to local ENU frame:

    >>> import numpy as np
    >>> from pytcl.coordinate_systems.conversions import ecef2enu, geodetic2ecef
    >>> # Reference point (airport at 38.9°N, 77.0°W)
    >>> lat_ref = np.radians(38.9)
    >>> lon_ref = np.radians(-77.0)
    >>> # Aircraft ECEF position
    >>> ecef_aircraft = np.array([1130000.0, -4830000.0, 3990000.0])
    >>> enu = ecef2enu(ecef_aircraft, lat_ref, lon_ref)
    >>> enu.shape
    (3,)

    See Also
    --------
    enu2ecef : Inverse conversion.
    ecef2ned : Convert to NED (North-East-Down) frame.
    """
    ecef = np.asarray(ecef, dtype=np.float64)

    if ecef.ndim == 1:
        ecef = ecef.reshape(3, 1)
    elif ecef.shape[0] != 3:
        ecef = ecef.T

    if ecef_ref is None:
        ecef_ref = geodetic2ecef(lat_ref, lon_ref, 0.0)
    ecef_ref = np.asarray(ecef_ref, dtype=np.float64).reshape(3, 1)

    # Difference vector
    d = ecef - ecef_ref

    # Rotation matrix from ECEF to ENU
    sin_lat = np.sin(lat_ref)
    cos_lat = np.cos(lat_ref)
    sin_lon = np.sin(lon_ref)
    cos_lon = np.cos(lon_ref)

    # ENU = R @ (ECEF - ECEF_ref)
    east = -sin_lon * d[0] + cos_lon * d[1]
    north = -sin_lat * cos_lon * d[0] - sin_lat * sin_lon * d[1] + cos_lat * d[2]
    up = cos_lat * cos_lon * d[0] + cos_lat * sin_lon * d[1] + sin_lat * d[2]

    if east.size == 1:
        return np.array(
            [
                east.item() if hasattr(east, "item") else east,
                north.item() if hasattr(north, "item") else north,
                up.item() if hasattr(up, "item") else up,
            ],
            dtype=np.float64,
        )

    return np.array([east.flatten(), north.flatten(), up.flatten()], dtype=np.float64)


def enu2ecef(
    enu: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    ecef_ref: Optional[ArrayLike] = None,
) -> NDArray[np.floating]:
    """
    Convert local ENU coordinates to ECEF coordinates.

    Parameters
    ----------
    enu : array_like
        Local ENU coordinates [east, north, up] in meters.
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    ecef_ref : array_like, optional
        Reference point ECEF coordinates.

    Returns
    -------
    ecef : ndarray
        ECEF coordinates [x, y, z] in meters.

    Examples
    --------
    Convert local ENU offset to ECEF coordinates:

    >>> import numpy as np
    >>> from pytcl.coordinate_systems.conversions import enu2ecef
    >>> # Reference point (airport at 38.9°N, 77.0°W)
    >>> lat_ref = np.radians(38.9)
    >>> lon_ref = np.radians(-77.0)
    >>> # Aircraft 1km east, 2km north, 500m up
    >>> enu = np.array([1000.0, 2000.0, 500.0])
    >>> ecef = enu2ecef(enu, lat_ref, lon_ref)
    >>> ecef.shape
    (3,)

    See Also
    --------
    ecef2enu : Inverse conversion.
    """
    enu = np.asarray(enu, dtype=np.float64)

    if enu.ndim == 1:
        enu = enu.reshape(3, 1)
    elif enu.shape[0] != 3:
        enu = enu.T

    if ecef_ref is None:
        ecef_ref = geodetic2ecef(lat_ref, lon_ref, 0.0)
    ecef_ref = np.asarray(ecef_ref, dtype=np.float64).reshape(3, 1)

    east = enu[0]
    north = enu[1]
    up = enu[2]

    sin_lat = np.sin(lat_ref)
    cos_lat = np.cos(lat_ref)
    sin_lon = np.sin(lon_ref)
    cos_lon = np.cos(lon_ref)

    # ECEF = R^T @ ENU + ECEF_ref
    x = (
        -sin_lon * east
        - sin_lat * cos_lon * north
        + cos_lat * cos_lon * up
        + ecef_ref[0]
    )
    y = (
        cos_lon * east
        - sin_lat * sin_lon * north
        + cos_lat * sin_lon * up
        + ecef_ref[1]
    )
    z = cos_lat * north + sin_lat * up + ecef_ref[2]

    if x.size == 1:
        return np.array(
            [
                x.item() if hasattr(x, "item") else x,
                y.item() if hasattr(y, "item") else y,
                z.item() if hasattr(z, "item") else z,
            ],
            dtype=np.float64,
        )

    return np.array([x.flatten(), y.flatten(), z.flatten()], dtype=np.float64)


def ecef2ned(
    ecef: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    ecef_ref: Optional[ArrayLike] = None,
) -> NDArray[np.floating]:
    """
    Convert ECEF coordinates to local NED (North-East-Down) coordinates.

    Parameters
    ----------
    ecef : array_like
        ECEF coordinates [x, y, z] in meters.
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    ecef_ref : array_like, optional
        Reference point ECEF coordinates.

    Returns
    -------
    ned : ndarray
        Local NED coordinates [north, east, down] in meters.

    Examples
    --------
    Convert aircraft ECEF position to local NED frame:

    >>> import numpy as np
    >>> from pytcl.coordinate_systems.conversions import ecef2ned, geodetic2ecef
    >>> # Reference point (airport)
    >>> lat_ref = np.radians(38.9)
    >>> lon_ref = np.radians(-77.0)
    >>> # Aircraft ECEF position
    >>> ecef_aircraft = np.array([1130000.0, -4830000.0, 3990000.0])
    >>> ned = ecef2ned(ecef_aircraft, lat_ref, lon_ref)
    >>> ned.shape  # [north, east, down]
    (3,)

    See Also
    --------
    ned2ecef : Inverse conversion.
    ecef2enu : Similar, but ENU frame.
    """
    enu = ecef2enu(ecef, lat_ref, lon_ref, ecef_ref)

    if enu.ndim == 1:
        return np.array([enu[1], enu[0], -enu[2]], dtype=np.float64)

    return np.array([enu[1], enu[0], -enu[2]], dtype=np.float64)


def ned2ecef(
    ned: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    ecef_ref: Optional[ArrayLike] = None,
) -> NDArray[np.floating]:
    """
    Convert local NED coordinates to ECEF coordinates.

    Parameters
    ----------
    ned : array_like
        Local NED coordinates [north, east, down] in meters.
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    ecef_ref : array_like, optional
        Reference point ECEF coordinates.

    Returns
    -------
    ecef : ndarray
        ECEF coordinates [x, y, z] in meters.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.coordinate_systems import ned2ecef, geodetic2ecef
    >>> # Reference point: Kennedy Space Center (28.5°N, 80.65°W)
    >>> lat_ref = np.radians(28.5)
    >>> lon_ref = np.radians(-80.65)
    >>> # NED offset from reference: 5 km north, 3 km east, 1 km down
    >>> ned = np.array([5000.0, 3000.0, 1000.0])
    >>> # Convert to ECEF coordinates
    >>> ecef = ned2ecef(ned, lat_ref, lon_ref)
    >>> ecef.shape
    (3,)
    >>> # Verify roundtrip conversion
    >>> from pytcl.coordinate_systems import ecef2ned
    >>> ned_back = ecef2ned(ecef, lat_ref, lon_ref)
    >>> np.allclose(ned, ned_back, atol=0.1)  # Allow small numerical error
    True

    See Also
    --------
    ecef2ned : Inverse conversion.
    """
    ned = np.asarray(ned, dtype=np.float64)

    if ned.ndim == 1:
        enu = np.array([ned[1], ned[0], -ned[2]], dtype=np.float64)
    else:
        if ned.shape[0] != 3:
            ned = ned.T
        enu = np.array([ned[1], ned[0], -ned[2]], dtype=np.float64)

    return enu2ecef(enu, lat_ref, lon_ref, ecef_ref)


def enu2ned(enu: ArrayLike) -> NDArray[np.floating]:
    """
    Convert ENU coordinates to NED coordinates.

    Parameters
    ----------
    enu : array_like
        ENU coordinates [east, north, up].

    Returns
    -------
    ned : ndarray
        NED coordinates [north, east, down].
    """
    enu = np.asarray(enu, dtype=np.float64)

    if enu.ndim == 1:
        return np.array([enu[1], enu[0], -enu[2]], dtype=np.float64)

    if enu.shape[0] != 3:
        enu = enu.T
    return np.array([enu[1], enu[0], -enu[2]], dtype=np.float64)


def ned2enu(ned: ArrayLike) -> NDArray[np.floating]:
    """
    Convert NED coordinates to ENU coordinates.

    Parameters
    ----------
    ned : array_like
        NED coordinates [north, east, down].

    Returns
    -------
    enu : ndarray
        ENU coordinates [east, north, up].
    """
    ned = np.asarray(ned, dtype=np.float64)

    if ned.ndim == 1:
        return np.array([ned[1], ned[0], -ned[2]], dtype=np.float64)

    if ned.shape[0] != 3:
        ned = ned.T
    return np.array([ned[1], ned[0], -ned[2]], dtype=np.float64)


def geodetic2sez(
    lat: ArrayLike,
    lon: ArrayLike,
    alt: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    alt_ref: float,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> NDArray[np.floating]:
    """
    Convert geodetic coordinates to local SEZ (South-East-Zenith) coordinates.

    SEZ is a horizon-relative coordinate frame where:
    - S (South) points in the southward direction
    - E (East) points in the eastward direction
    - Z (Zenith) points upward (away from Earth center)

    Parameters
    ----------
    lat : array_like
        Geodetic latitude in radians.
    lon : array_like
        Geodetic longitude in radians.
    alt : array_like
        Altitude in meters.
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    alt_ref : float
        Reference point altitude in meters.
    a : float, optional
        Semi-major axis of the reference ellipsoid.
    f : float, optional
        Flattening of the reference ellipsoid.

    Returns
    -------
    sez : ndarray
        Local SEZ coordinates [south, east, zenith] in meters.

    See Also
    --------
    sez2geodetic : Inverse conversion.
    ecef2sez : ECEF to SEZ conversion.

    Notes
    -----
    Standard SEZ convention (Vallado): S points south, E east, Z up.
    Relative to NED: SEZ = [S, E, Z] = [-NED[0], NED[1], -NED[2]]

    Examples
    --------
    >>> import numpy as np
    >>> # A target 0.1 deg NORTH of the reference has a NEGATIVE S component
    >>> sez = geodetic2sez(
    ...     np.radians(45.1), np.radians(-75.0), 0.0,
    ...     np.radians(45.0), np.radians(-75.0), 0.0)
    >>> bool(sez[0] < 0)
    True
    >>> round(float(sez[1]), 6)  # Due north: no east component
    0.0
    """
    # Convert both to ECEF
    ecef = geodetic2ecef(lat, lon, alt, a, f)
    ecef_ref = geodetic2ecef(lat_ref, lon_ref, alt_ref, a, f)

    # Get SEZ from ECEF difference
    return ecef2sez(ecef, lat_ref, lon_ref, ecef_ref)


def ecef2sez(
    ecef: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    ecef_ref: Optional[ArrayLike] = None,
) -> NDArray[np.floating]:
    """
    Convert ECEF coordinates to local SEZ coordinates.

    Parameters
    ----------
    ecef : array_like
        ECEF coordinates [X, Y, Z] in meters, shape (3,) or (3, N).
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    ecef_ref : array_like, optional
        Reference ECEF position. If None, the reference point is
        at (lat_ref, lon_ref) with zero altitude.

    Returns
    -------
    sez : ndarray
        SEZ coordinates [south, east, zenith] in meters.

    See Also
    --------
    sez2ecef : Inverse conversion.
    """
    ecef = np.asarray(ecef, dtype=np.float64)

    if ecef_ref is None:
        ecef_ref = geodetic2ecef(lat_ref, lon_ref, 0.0)
    else:
        ecef_ref = np.asarray(ecef_ref, dtype=np.float64)

    # Relative position in ECEF
    if ecef.ndim == 1:
        delta_ecef = ecef - ecef_ref
    else:
        if ecef.shape[0] != 3:
            ecef = ecef.T
        # ecef_ref is always 1-D here -- either caller-supplied as a single
        # point or derived from lat/lon above. A previous if/else on its
        # ndim had byte-identical branches, one of them unreachable.
        delta_ecef = ecef - ecef_ref[:, np.newaxis]

    # Rotation matrix from ECEF to SEZ
    sin_lat = np.sin(lat_ref)
    cos_lat = np.cos(lat_ref)
    sin_lon = np.sin(lon_ref)
    cos_lon = np.cos(lon_ref)

    # SEZ rotation matrix (transforms ECEF delta to SEZ)
    # Standard SEZ (Vallado): S points SOUTH, E east, Z up (zenith)
    # S = sin(lat)*cos(lon)*dX + sin(lat)*sin(lon)*dY - cos(lat)*dZ
    # E = -sin(lon)*dX + cos(lon)*dY
    # Z = cos(lat)*cos(lon)*dX + cos(lat)*sin(lon)*dY + sin(lat)*dZ

    if delta_ecef.ndim == 1:
        s = (
            sin_lat * cos_lon * delta_ecef[0]
            + sin_lat * sin_lon * delta_ecef[1]
            - cos_lat * delta_ecef[2]
        )
        e = -sin_lon * delta_ecef[0] + cos_lon * delta_ecef[1]
        z = (
            cos_lat * cos_lon * delta_ecef[0]
            + cos_lat * sin_lon * delta_ecef[1]
            + sin_lat * delta_ecef[2]
        )
        return np.array([s, e, z], dtype=np.float64)
    else:
        s = (
            sin_lat * cos_lon * delta_ecef[0, :]
            + sin_lat * sin_lon * delta_ecef[1, :]
            - cos_lat * delta_ecef[2, :]
        )
        e = -sin_lon * delta_ecef[0, :] + cos_lon * delta_ecef[1, :]
        z = (
            cos_lat * cos_lon * delta_ecef[0, :]
            + cos_lat * sin_lon * delta_ecef[1, :]
            + sin_lat * delta_ecef[2, :]
        )
        return np.array([s, e, z], dtype=np.float64)


def sez2ecef(
    sez: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    ecef_ref: Optional[ArrayLike] = None,
) -> NDArray[np.floating]:
    """
    Convert local SEZ coordinates to ECEF coordinates.

    Parameters
    ----------
    sez : array_like
        SEZ coordinates [south, east, zenith] in meters, shape (3,) or (3, N).
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    ecef_ref : array_like, optional
        Reference ECEF position. If None, the reference point is
        at (lat_ref, lon_ref) with zero altitude.

    Returns
    -------
    ecef : ndarray
        ECEF coordinates [X, Y, Z] in meters.

    See Also
    --------
    ecef2sez : Forward conversion.
    """
    sez = np.asarray(sez, dtype=np.float64)

    if ecef_ref is None:
        ecef_ref = geodetic2ecef(lat_ref, lon_ref, 0.0)
    else:
        ecef_ref = np.asarray(ecef_ref, dtype=np.float64)

    # Rotation matrix from SEZ to ECEF (transpose of ECEF to SEZ)
    sin_lat = np.sin(lat_ref)
    cos_lat = np.cos(lat_ref)
    sin_lon = np.sin(lon_ref)
    cos_lon = np.cos(lon_ref)

    # Inverse rotation: ECEF = ECEF_ref + R_inv @ SEZ
    if sez.ndim == 1:
        dX = sin_lat * cos_lon * sez[0] - sin_lon * sez[1] + cos_lat * cos_lon * sez[2]
        dY = sin_lat * sin_lon * sez[0] + cos_lon * sez[1] + cos_lat * sin_lon * sez[2]
        dZ = -cos_lat * sez[0] + sin_lat * sez[2]
        return ecef_ref + np.array([dX, dY, dZ], dtype=np.float64)
    else:
        if sez.shape[0] != 3:
            sez = sez.T
        dX = (
            sin_lat * cos_lon * sez[0, :]
            - sin_lon * sez[1, :]
            + cos_lat * cos_lon * sez[2, :]
        )
        dY = (
            sin_lat * sin_lon * sez[0, :]
            + cos_lon * sez[1, :]
            + cos_lat * sin_lon * sez[2, :]
        )
        dZ = -cos_lat * sez[0, :] + sin_lat * sez[2, :]
        return ecef_ref[:, np.newaxis] + np.array([dX, dY, dZ], dtype=np.float64)


def sez2geodetic(
    sez: ArrayLike,
    lat_ref: float,
    lon_ref: float,
    alt_ref: float,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> Tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """
    Convert local SEZ coordinates to geodetic coordinates.

    Parameters
    ----------
    sez : array_like
        SEZ coordinates [south, east, zenith] in meters.
    lat_ref : float
        Reference point latitude in radians.
    lon_ref : float
        Reference point longitude in radians.
    alt_ref : float
        Reference point altitude in meters.
    a : float, optional
        Semi-major axis.
    f : float, optional
        Flattening.

    Returns
    -------
    lat : ndarray
        Geodetic latitude in radians.
    lon : ndarray
        Geodetic longitude in radians.
    alt : ndarray
        Altitude in meters.

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.coordinate_systems.conversions.geodetic import (
    ...     sez2geodetic, geodetic2sez)
    >>> # Observer location: Arecibo Observatory (18.3°N, 66.75°W)
    >>> lat_ref = np.radians(18.3)
    >>> lon_ref = np.radians(-66.75)
    >>> alt_ref = 500  # m
    >>> # Observed satellite: 30 km south, 20 km east, 35 km zenith
    >>> sez = np.array([-30000.0, 20000.0, 35000.0])
    >>> # Convert to geodetic coordinates
    >>> lat, lon, alt = sez2geodetic(sez, lat_ref, lon_ref, alt_ref)
    >>> # Verify roundtrip conversion
    >>> sez_back = geodetic2sez(lat, lon, alt, lat_ref, lon_ref, alt_ref)
    >>> bool(np.allclose(sez, sez_back, atol=1.0))  # Allow ~1m numerical error
    True

    See Also
    --------
    geodetic2sez : Forward conversion.
    """
    ecef_ref = geodetic2ecef(lat_ref, lon_ref, alt_ref, a, f)
    ecef = sez2ecef(sez, lat_ref, lon_ref, ecef_ref)
    return ecef2geodetic(ecef, a, f)


def geocentric_radius(
    lat: ArrayLike,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> NDArray[np.floating]:
    """
    Compute the geocentric radius at a given geodetic latitude.

    Parameters
    ----------
    lat : array_like
        Geodetic latitude in radians.
    a : float, optional
        Semi-major axis.
    f : float, optional
        Flattening.

    Returns
    -------
    r : ndarray
        Geocentric radius in meters.
    """
    lat = np.asarray(lat, dtype=np.float64)

    b = a * (1 - f)
    cos_lat = np.cos(lat)
    sin_lat = np.sin(lat)

    num = (a**2 * cos_lat) ** 2 + (b**2 * sin_lat) ** 2
    den = (a * cos_lat) ** 2 + (b * sin_lat) ** 2

    return np.sqrt(num / den)


def prime_vertical_radius(
    lat: ArrayLike,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> NDArray[np.floating]:
    """
    Compute the prime vertical radius of curvature.

    Parameters
    ----------
    lat : array_like
        Geodetic latitude in radians.
    a : float, optional
        Semi-major axis.
    f : float, optional
        Flattening.

    Returns
    -------
    N : ndarray
        Prime vertical radius of curvature in meters.
    """
    lat = np.asarray(lat, dtype=np.float64)
    e2 = 2 * f - f**2
    sin_lat = np.sin(lat)
    return a / np.sqrt(1 - e2 * sin_lat**2)


def _meridional_radius_e2(lat: Any, a: Any, e2: Any) -> Any:
    """Meridional radius from the eccentricity squared, in the caller's dtype.

    The one body of the formula. Callers that hold ``e2`` rather than ``f``
    (``Ellipsoid.e2`` is ``f * (2 - f)``, which is not always bit-equal to
    ``2 * f - f**2``) call this directly so their values do not move.
    """
    return a * (1 - e2) / (1 - e2 * np.sin(lat) ** 2) ** 1.5


def meridional_radius(
    lat: ArrayLike,
    a: float = WGS84.a,
    f: float = WGS84.f,
) -> NDArray[np.floating]:
    """
    Compute the meridional radius of curvature.

    Parameters
    ----------
    lat : array_like
        Geodetic latitude in radians.
    a : float, optional
        Semi-major axis.
    f : float, optional
        Flattening.

    Returns
    -------
    M : ndarray
        Meridional radius of curvature in meters.
    """
    return _meridional_radius_e2(np.asarray(lat, dtype=np.float64), a, 2 * f - f**2)


def _linear_eccentricity(E: Optional[float]) -> float:
    if E is not None:
        return float(E)
    b = WGS84.a * (1.0 - WGS84.f)
    return float(np.sqrt(WGS84.a**2 - b**2))


def cart2ellips_harmon(
    cart_points: ArrayLike, E: Optional[float] = None
) -> NDArray[np.floating]:
    """
    Cartesian points to ellipsoidal harmonic coordinates.

    Port of MATLAB TCL ``Cart2EllipsHarmon``. Ellipsoidal harmonic
    coordinates ``(beta, lambda, u)`` are the reduced latitude, the
    longitude and the semi-minor axis of the confocal ellipsoid through the
    point (Hofmann-Wellenhof and Moritz, *Physical Geodesy*, 2nd ed.,
    Section 1.15). They are the natural coordinates of the normal gravity
    field, see :func:`pytcl.gravity.models.ellips_param_to_grav`.

    Parameters
    ----------
    cart_points : array_like
        ``(3, N)`` Cartesian points, or a single ``(3,)`` point.
    E : float, optional
        Linear eccentricity ``sqrt(a^2 - b^2)`` of the reference ellipsoid.
        Default: that of WGS84.

    Returns
    -------
    ndarray
        ``(3, N)`` (or ``(3,)``) ``[beta; lambda; u]``, angles in radians.

    Notes
    -----
    Inside the focal disk (``x^2 + y^2 + z^2 <= E^2``) ``u`` is taken from
    ``z / cos(phi)``, as in MATLAB. MATLAB clamps a rounded ``|z / u| > 1``
    with ``sign(z)`` of the whole point set, which errors for more than one
    point; this port clamps with the point's own sign.

    Examples
    --------
    On the ellipsoid itself ``u`` is the semi-minor axis:

    >>> import numpy as np
    >>> from pytcl.coordinate_systems import geodetic2ecef
    >>> x = geodetic2ecef(0.7, 0.2, 0.0)
    >>> beta, lam, u = cart2ellips_harmon(x)
    >>> round(float(u), 3)
    6356752.314
    """
    E_val = _linear_eccentricity(E)
    pts = np.asarray(cart_points, dtype=np.float64)
    single = pts.ndim == 1
    pts = pts.reshape(3, -1)
    x, y, z = pts
    t = x**2 + y**2 + z**2 - E_val**2
    with np.errstate(divide="ignore", invalid="ignore"):
        u_possible = np.sqrt(
            (np.abs(t) / 2) * (1 + np.sqrt(1 + 4 * E_val**2 * z**2 / t**2))
        )
    if not np.any(np.isfinite(u_possible)):
        u_possible = np.zeros_like(u_possible)
    lam = np.arctan2(y, x)
    u = np.zeros(pts.shape[1])
    phi = np.zeros(pts.shape[1])
    for k in range(pts.shape[1]):
        if t[k] > 0:
            u[k] = u_possible[k]
            rat = z[k] / u[k]
            if abs(rat) > 1.0:
                rat = np.sign(z[k])
            phi[k] = np.arccos(rat)
        else:
            phi[k] = np.arccos(np.sign(z[k]) * u_possible[k] / E_val)
            u[k] = z[k] / np.cos(phi[k])
    out = np.vstack([np.pi / 2 - phi, lam, u])
    return out[:, 0] if single else out


def get_ellips_harm_axes(
    point_harmon: ArrayLike, E: Optional[float] = None
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Local unit axes of ellipsoidal harmonic coordinates.

    Port of MATLAB TCL ``getEllipsHarmAxes``: the unit vectors in the
    directions of increasing ``beta``, ``lambda`` and ``u`` at a point
    given as ``[beta, lambda, u]`` (see :func:`cart2ellips_harmon`), and
    the magnitudes of the unnormalized coordinate derivatives.

    Parameters
    ----------
    point_harmon : array_like
        ``(3,)`` point ``[beta, lambda, u]``.
    E : float, optional
        Linear eccentricity of the reference ellipsoid. Default: WGS84's.

    Returns
    -------
    axes : ndarray
        ``(3, 3)`` matrix whose columns are the ``beta``, ``lambda`` and
        ``u`` unit vectors. As in MATLAB, the ``lambda`` axis is the cross
        product of the ``beta`` and ``u`` axes.
    c : ndarray
        ``(3,)`` norms of ``d(x)/d(beta)``, ``d(x)/d(lambda)`` and
        ``d(x)/d(u)``.

    Examples
    --------
    >>> import numpy as np
    >>> axes, c = get_ellips_harm_axes([0.3, 1.1, 6.4e6])
    >>> bool(np.allclose(axes.T @ axes, np.eye(3)))
    True
    """
    E_val = _linear_eccentricity(E)
    beta, lam, u = (float(v) for v in np.asarray(point_harmon, dtype=np.float64))
    root = np.sqrt(E_val**2 + u**2)
    d_beta = np.array(
        [
            -root * np.sin(beta) * np.cos(lam),
            -root * np.sin(beta) * np.sin(lam),
            u * np.cos(beta),
        ]
    )
    c1 = np.linalg.norm(d_beta)
    d_beta = d_beta / c1
    d_u = np.array(
        [
            u * np.cos(beta) * np.cos(lam) / root,
            u * np.cos(beta) * np.sin(lam) / root,
            np.sin(beta),
        ]
    )
    c3 = np.linalg.norm(d_u)
    d_u = d_u / c3
    d_lambda = np.array(
        [-root * np.cos(beta) * np.sin(lam), root * np.cos(beta) * np.cos(lam), 0.0]
    )
    c2 = np.linalg.norm(d_lambda)
    d_lambda = np.cross(d_beta, d_u)
    return np.column_stack([d_beta, d_lambda, d_u]), np.array([c1, c2, c3])


__all__ = [
    "geodetic2ecef",
    "ecef2geodetic",
    "geodetic2enu",
    "ecef2enu",
    "enu2ecef",
    "ecef2ned",
    "ned2ecef",
    "enu2ned",
    "ned2enu",
    "geodetic2sez",
    "ecef2sez",
    "sez2ecef",
    "sez2geodetic",
    "geocentric_radius",
    "prime_vertical_radius",
    "meridional_radius",
    "cart2ellips_harmon",
    "get_ellips_harm_axes",
]
