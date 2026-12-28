"""MATLAB TCL comparison for rhumb lines and great circles.

Fixtures from ``scripts/matlab_capture/capture_navigation.m`` (R2026a,
matlab-tcl a9acd8f). pytcl agrees with MATLAB to rounding except in three
places where MATLAB is wrong and pytcl is not (#323): a due-west heading
written as 270 degrees in ``directRhumbSpherProblem``, cancellation just
outside MATLAB's east-west rhumb branch, and ``greatCircleIntersect`` when
the two bearings point to opposite sides of the line between the sensors.
"""

import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.navigation.great_circle import (
    great_circle_distance,
    great_circle_intersect,
    great_circle_inverse,
)
from pytcl.navigation.rhumb import (
    direct_rhumb,
    direct_rhumb_spherical,
    indirect_rhumb,
    indirect_rhumb_spherical,
    rhumb_intersect,
)

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"
SPHERE_R = 6371000.0

# Measured at most 9.6e-15 rad over every angle compared here.
ANGLE_TOL = 5e-14
# Measured at most 1.5e-14 relative (great circles, spherical rhumbs).
DIST_RTOL = 8e-14
# Measured 6.3e-13 relative on rinv8, a nearly east-west line whose length is
# the meridian arc over cos(azimuth); the rest are at most 5.4e-14.
ELLIPSOIDAL_RHUMB_DIST_RTOL = 3e-12
# rdir6 heads 89.9999 degrees, just outside MATLAB's |az| = pi/2 branch, where
# MATLAB's tan(az) * (difference of isometric latitudes) cancels. Measured
# MATLAB - pytcl: 1.6e-10 rad (ellipsoidal), 9.5e-11 rad (spherical).
NEAR_EAST_WEST_TOL = 1e-9


@lru_cache(maxsize=None)
def _load(name):
    cases = defaultdict(dict)
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        parts = line.split(",")
        rows, cols = int(parts[2]), int(parts[3])
        values = np.array([float(v) for v in parts[4:]]).reshape(rows, cols)
        cases[parts[0]][parts[1]] = values.ravel() if values.size else None
    return dict(cases)


def _cases(name, prefix, expected):
    found = sorted(k for k in _load(name) if k.rstrip("0123456789") == prefix)
    assert len(found) == expected
    return found


def _angle_close(got, want, tol=ANGLE_TOL):
    assert abs(math.remainder(got - want, 2 * math.pi)) <= tol


RHUMB_DIRECT = _cases("nav_rhumb.csv", "rdir", 7)
RHUMB_INVERSE = _cases("nav_rhumb.csv", "rinv", 8)
GC_INVERSE = _cases("nav_great_circle.csv", "gc", 8)
GC_INTERSECT = _cases("nav_great_circle.csv", "gcx", 5)
RHUMB_INTERSECT = _cases("nav_rhumb_intersect.csv", "rx", 8)


@pytest.mark.parametrize("case", RHUMB_DIRECT)
def test_direct_rhumb(case):
    c = _load("nav_rhumb.csv")[case]
    got = direct_rhumb(*c["in"])
    tol = NEAR_EAST_WEST_TOL if case == "rdir6" else ANGLE_TOL
    _angle_close(got.lat, c["carlton"][0], tol)
    _angle_close(got.lon, c["carlton"][1], tol)


@pytest.mark.parametrize("case", [k for k in RHUMB_DIRECT if k != "rdir5"])
def test_direct_rhumb_spherical(case):
    c = _load("nav_rhumb.csv")[case]
    got = direct_rhumb_spherical(*c["in"], radius=SPHERE_R)
    tol = NEAR_EAST_WEST_TOL if case == "rdir6" else ANGLE_TOL
    _angle_close(got.lat, c["spher"][0], tol)
    _angle_close(got.lon, c["spher"][1], tol)


def test_direct_rhumb_spherical_270_degrees_diverges():
    """Due west as 270 degrees: MATLAB stays at the start longitude."""
    c = _load("nav_rhumb.csv")["rdir5"]
    lat0, lon0, az, dist = c["in"]
    assert az == pytest.approx(1.5 * math.pi, abs=1e-15)
    # MATLAB tests |az| against pi/2 without wrapping, so 3*pi/2 takes the
    # general branch: tan(az) times a rounding-sized change in latitude.
    assert abs(c["spher"][1] - lon0) < 1e-12
    got = direct_rhumb_spherical(lat0, lon0, az, dist, radius=SPHERE_R)
    assert got.lat == pytest.approx(lat0, abs=1e-15)
    _angle_close(got.lon, lon0 - dist / (SPHERE_R * math.cos(lat0)))


def test_direct_rhumb_spherical_near_east_west_matches_closed_form():
    """At rdir6 pytcl is at the exact value; MATLAB is 9.5e-11 rad off."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 40
    lat0, lon0, az, dist = _load("nav_rhumb.csv")["rdir6"]["in"]
    lat = mp.mpf(lat0) + mp.mpf(dist) / SPHERE_R * mp.cos(mp.mpf(az))

    def psi(x):
        return mp.log(mp.tan(mp.pi / 4 + x / 2))

    lon = mp.mpf(lon0) + mp.tan(mp.mpf(az)) * (psi(lat) - psi(mp.mpf(lat0)))
    got = direct_rhumb_spherical(lat0, lon0, az, dist, radius=SPHERE_R)
    assert abs(got.lat - float(lat)) <= 1e-15
    assert abs(got.lon - float(lon)) <= 1e-15


@pytest.mark.parametrize("case", RHUMB_INVERSE)
def test_indirect_rhumb(case):
    c = _load("nav_rhumb.csv")[case]
    got = indirect_rhumb(*c["in"])
    _angle_close(got.bearing, c["az"][0])
    assert got.distance == pytest.approx(
        c["dist"][0], rel=ELLIPSOIDAL_RHUMB_DIST_RTOL, abs=0
    )


@pytest.mark.parametrize("case", RHUMB_INVERSE)
def test_indirect_rhumb_spherical(case):
    c = _load("nav_rhumb.csv")[case]
    got = indirect_rhumb_spherical(*c["in"], radius=SPHERE_R)
    _angle_close(got.bearing, c["sphAz"][0])
    assert got.distance == pytest.approx(c["sphDist"][0], rel=DIST_RTOL, abs=0)


@pytest.mark.parametrize("case", GC_INVERSE)
def test_great_circle_inverse_and_distance(case):
    c = _load("nav_great_circle.csv")[case]
    got = great_circle_inverse(*c["in"], radius=SPHERE_R)
    _angle_close(got.azimuth1, c["azStart"][0])
    _angle_close(got.azimuth2, c["azEnd"][0])
    assert got.distance == pytest.approx(c["dist"][0], rel=DIST_RTOL, abs=0)
    assert great_circle_distance(*c["in"], radius=SPHERE_R) == pytest.approx(
        c["dist"][0], rel=DIST_RTOL, abs=0
    )


@pytest.mark.parametrize("case", [k for k in GC_INTERSECT if k != "gcx2"])
def test_great_circle_intersect(case):
    c = _load("nav_great_circle.csv")[case]
    got = great_circle_intersect(*c["in"])
    assert got.valid
    _angle_close(got.lat1, c["latLon"][0])
    _angle_close(got.lon1, c["latLon"][1])


def _unit(lat, lon):
    return np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    )


def _circle_normal(lat, lon, az):
    p = _unit(lat, lon)
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.cross(p, east)
    n = np.cross(p, math.sin(az) * east + math.cos(az) * north)
    return n / np.linalg.norm(n)


def test_great_circle_intersect_opposite_sides_diverges():
    """gcx2: the bearings point to opposite sides of the sensor baseline.

    MATLAB's spherical-triangle formula assumes both point to the same side;
    here its point is 0.062 rad off the second great circle. pytcl's point
    lies on both.
    """
    c = _load("nav_great_circle.csv")["gcx2"]
    lat1, lon1, az1, lat2, lon2, az2 = c["in"]
    n1 = _circle_normal(lat1, lon1, az1)
    n2 = _circle_normal(lat2, lon2, az2)
    matlab_point = _unit(*c["latLon"])
    assert abs(n1 @ matlab_point) < 1e-8
    assert abs(n2 @ matlab_point) > 0.05
    got = great_circle_intersect(*c["in"])
    for lat, lon in ((got.lat1, got.lon1), (got.lat2, got.lon2)):
        assert abs(n1 @ _unit(lat, lon)) < 1e-15
        assert abs(n2 @ _unit(lat, lon)) < 1e-15


@pytest.mark.parametrize("case", RHUMB_INTERSECT)
def test_rhumb_intersect(case):
    c = _load("nav_rhumb_intersect.csv")[case]
    got = rhumb_intersect(*c["in"])
    if c["latLon"] is None:
        assert not got.valid
        return
    assert got.valid
    _angle_close(got.lat, c["latLon"][0])
    _angle_close(got.lon, c["latLon"][1])
