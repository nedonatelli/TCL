"""Tests for rhumb line navigation functions."""

import mpmath as mp
import numpy as np
import pytest
from scipy.special import ellipeinc

from pytcl.navigation.geodesy import WGS84
from pytcl.navigation.rhumb import (
    compare_great_circle_rhumb,
    direct_rhumb,
    direct_rhumb_spherical,
    indirect_rhumb,
    indirect_rhumb_spherical,
    rhumb_bearing,
    rhumb_distance_ellipsoidal,
    rhumb_distance_spherical,
    rhumb_intersect,
    rhumb_midpoint,
    rhumb_waypoints,
)


class TestRhumbDistanceSpherical:
    """Tests for rhumb_distance_spherical."""

    def test_zero_distance(self):
        """Same point should have zero distance."""
        lat, lon = np.radians(40), np.radians(-74)
        dist = rhumb_distance_spherical(lat, lon, lat, lon)
        assert dist == pytest.approx(0.0, abs=1e-6)

    def test_due_north(self):
        """Due north rhumb should equal great circle distance."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(50), np.radians(-74)

        rhumb_dist = rhumb_distance_spherical(lat1, lon1, lat2, lon2)

        # For same longitude, rhumb = great circle
        from pytcl.navigation.great_circle import great_circle_distance

        gc_dist = great_circle_distance(lat1, lon1, lat2, lon2)

        assert rhumb_dist == pytest.approx(gc_dist, rel=0.001)

    def test_due_east_at_equator(self):
        """Due east at equator rhumb equals great circle."""
        lat1, lon1 = np.radians(0), np.radians(0)
        lat2, lon2 = np.radians(0), np.radians(10)

        rhumb_dist = rhumb_distance_spherical(lat1, lon1, lat2, lon2)

        from pytcl.navigation.great_circle import great_circle_distance

        gc_dist = great_circle_distance(lat1, lon1, lat2, lon2)

        assert rhumb_dist == pytest.approx(gc_dist, rel=0.001)

    def test_rhumb_longer_than_great_circle(self):
        """Rhumb line should be longer than great circle for diagonal paths."""
        # New York to London
        lat1, lon1 = np.radians(40.7128), np.radians(-74.0060)
        lat2, lon2 = np.radians(51.5074), np.radians(-0.1278)

        rhumb_dist = rhumb_distance_spherical(lat1, lon1, lat2, lon2)

        from pytcl.navigation.great_circle import great_circle_distance

        gc_dist = great_circle_distance(lat1, lon1, lat2, lon2)

        assert rhumb_dist > gc_dist

    def test_wraparound_longitude(self):
        """Should handle longitude wraparound."""
        lat1, lon1 = np.radians(0), np.radians(170)
        lat2, lon2 = np.radians(0), np.radians(-170)

        dist = rhumb_distance_spherical(lat1, lon1, lat2, lon2)

        # Should cross date line (20 degrees), not go around (340 degrees)
        expected_approx = 6371000 * np.radians(20)  # ~2200 km
        assert dist == pytest.approx(expected_approx, rel=0.01)


class TestRhumbBearing:
    """Tests for rhumb_bearing."""

    def test_due_north(self):
        """Due north should have bearing 0."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(50), np.radians(-74)

        bearing = rhumb_bearing(lat1, lon1, lat2, lon2)
        assert bearing == pytest.approx(0.0, abs=1e-6)

    def test_due_east(self):
        """Due east should have bearing π/2."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(40), np.radians(-64)

        bearing = rhumb_bearing(lat1, lon1, lat2, lon2)
        assert bearing == pytest.approx(np.pi / 2, abs=1e-6)

    def test_due_south(self):
        """Due south should have bearing π."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(30), np.radians(-74)

        bearing = rhumb_bearing(lat1, lon1, lat2, lon2)
        assert bearing == pytest.approx(np.pi, abs=1e-6)

    def test_due_west(self):
        """Due west should have bearing 3π/2."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(40), np.radians(-84)

        bearing = rhumb_bearing(lat1, lon1, lat2, lon2)
        assert bearing == pytest.approx(3 * np.pi / 2, abs=1e-6)

    def test_normalized_range(self):
        """Bearing should be in [0, 2π)."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(51), np.radians(-0.1)

        bearing = rhumb_bearing(lat1, lon1, lat2, lon2)
        assert 0 <= bearing < 2 * np.pi


class TestDirectRhumbSpherical:
    """Tests for direct_rhumb_spherical."""

    def test_zero_distance(self):
        """Zero distance should return starting point."""
        lat, lon = np.radians(40), np.radians(-74)
        bearing = np.radians(45)

        dest = direct_rhumb_spherical(lat, lon, bearing, 0.0)

        assert dest.lat == pytest.approx(lat, abs=1e-10)
        assert dest.lon == pytest.approx(lon, abs=1e-10)

    def test_due_north(self):
        """Moving north should increase latitude only."""
        lat, lon = np.radians(40), np.radians(-74)
        bearing = 0.0

        dest = direct_rhumb_spherical(lat, lon, bearing, 1000000)

        assert dest.lat > lat
        assert dest.lon == pytest.approx(lon, abs=1e-6)

    def test_due_east(self):
        """Moving east should change longitude only."""
        lat, lon = np.radians(40), np.radians(-74)
        bearing = np.pi / 2

        dest = direct_rhumb_spherical(lat, lon, bearing, 1000000)

        assert dest.lat == pytest.approx(lat, abs=1e-6)
        assert dest.lon > lon


mp.mp.dps = 40
_A, _F = WGS84.a, WGS84.f
_E2 = mp.mpf(_F) * (2 - mp.mpf(_F))
_R_SPH = 6371008.8


def _mp_psi(lat, e2):
    s = mp.sin(lat)
    e = mp.sqrt(e2)
    return mp.atanh(s) - e * mp.atanh(e * s)


def _mp_arc(lat1, lat2, e2):
    """Meridian arc on the unit-semi-major-axis ellipsoid, 40 digits."""
    return mp.quad(lambda t: (1 - e2) / (1 - e2 * mp.sin(t) ** 2) ** 1.5, [lat1, lat2])


def _mp_inverse(lat1, lon1, lat2, lon2, a, e2):
    """Exact rhumb distance and bearing: arc / |cos(az)|, az from dpsi."""
    lat1, lat2 = mp.mpf(lat1), mp.mpf(lat2)
    dlon = mp.mpf(lon2) - mp.mpf(lon1)
    if abs(dlon) > mp.pi:
        dlon -= mp.sign(dlon) * 2 * mp.pi
    if lat1 == lat2:
        dist = a * mp.cos(lat1) / mp.sqrt(1 - e2 * mp.sin(lat1) ** 2) * abs(dlon)
        return float(dist), float(mp.atan2(dlon, 0) % (2 * mp.pi))
    az = mp.atan2(dlon, _mp_psi(lat2, e2) - _mp_psi(lat1, e2))
    dist = a * abs(_mp_arc(lat1, lat2, e2)) / abs(mp.cos(az))
    return float(dist), float(az % (2 * mp.pi))


def _mp_direct(lat1, lon1, brg, dist, a, e2):
    """Exact direct rhumb: invert the arc by root finding, lon from dpsi."""
    lat1, brg = mp.mpf(lat1), mp.mpf(brg)
    arc = mp.mpf(dist) * mp.cos(brg) / a
    if arc == 0:
        n = mp.cos(lat1) / mp.sqrt(1 - e2 * mp.sin(lat1) ** 2)
        return float(lat1), float(lon1 + mp.mpf(dist) * mp.sin(brg) / (a * n))
    guess = lat1 + arc / (1 - e2)
    lat2 = mp.findroot(lambda p: _mp_arc(lat1, p, e2) - arc, guess)
    dlon = mp.tan(brg) * (_mp_psi(lat2, e2) - _mp_psi(lat1, e2))
    return float(lat2), float(mp.mpf(lon1) + dlon)


def _near_east_west_legs():
    lat = np.radians(30.0)
    dlats = np.concatenate([[0.0], np.geomspace(1e-14, 1e-2, 61)])
    return lat, np.concatenate([-dlats[::-1], dlats])


class TestRhumbExactOracle:
    """Rhumb lines vs 40-digit mpmath: exact meridian arc and isometric
    latitudes. The leg sweeps include nearly constant-latitude legs, where the
    v2.12 ratio ``dlat / dpsi`` cancelled (2.6 km error on an 8,684 km leg at
    ``dlat`` = 1.2e-12 rad), and pole-to-pole legs, where the v2.12 midpoint
    meridional radius was 98.7 km off."""

    @pytest.mark.independent_oracle
    def test_distance_near_east_west_ellipsoidal(self):
        """Reference: 40-digit mpmath meridian arc and isometric latitude; inputs: nearly constant-latitude legs."""
        lat, dlats = _near_east_west_legs()
        dlon = np.radians(90.0)
        worst = 0.0
        for dl in dlats:
            got = rhumb_distance_ellipsoidal(lat, 0.0, lat + dl, dlon)
            ref, _ = _mp_inverse(lat, 0.0, lat + dl, dlon, _A, _E2)
            worst = max(worst, abs(got - ref) / ref)
        # measured 4.3e-16
        assert worst < 1e-15

    @pytest.mark.independent_oracle
    def test_distance_near_east_west_spherical(self):
        """Reference: 40-digit mpmath isometric latitude; inputs: nearly constant-latitude legs."""
        lat, dlats = _near_east_west_legs()
        dlon = np.radians(90.0)
        worst = 0.0
        for dl in dlats:
            got = rhumb_distance_spherical(lat, 0.0, lat + dl, dlon, _R_SPH)
            ref, _ = _mp_inverse(lat, 0.0, lat + dl, dlon, _R_SPH, 0)
            worst = max(worst, abs(got - ref) / ref)
        # measured 4.3e-16
        assert worst < 1e-15

    @pytest.mark.independent_oracle
    @pytest.mark.parametrize("ellipsoidal", [True, False])
    def test_inverse_random_legs(self, ellipsoidal):
        """Reference: 40-digit mpmath rhumb inverse; inputs: 40 random legs within 89 deg of the equator, ellipsoid and sphere."""
        rng = np.random.default_rng(11)
        a, e2 = (_A, _E2) if ellipsoidal else (_R_SPH, 0)
        worst_d = worst_b = 0.0
        for _ in range(40):
            la1, la2 = rng.uniform(-np.radians(89), np.radians(89), 2)
            lo1, lo2 = rng.uniform(-np.pi, np.pi, 2)
            if ellipsoidal:
                got = indirect_rhumb(la1, lo1, la2, lo2)
            else:
                got = indirect_rhumb_spherical(la1, lo1, la2, lo2, _R_SPH)
            ref_d, ref_b = _mp_inverse(la1, lo1, la2, lo2, a, e2)
            worst_d = max(worst_d, abs(got.distance - ref_d) / ref_d)
            db = (got.bearing - ref_b + np.pi) % (2 * np.pi) - np.pi
            worst_b = max(worst_b, abs(db))
        # measured 4.4e-16 relative and 8.9e-16 rad
        assert worst_d < 2e-15
        assert worst_b < 2e-15

    def test_distance_matches_matlab_elliptic_formula(self):
        """MATLAB indirectRhumbProblem: a |sec(az)| |E(nu2) - E(nu1)| with nu
        the reduced colatitude, transcribed with scipy's ellipeinc, on legs
        well away from east-west where that formula is well conditioned."""
        f, a, e2 = _F, _A, WGS84.e2
        rng = np.random.default_rng(12)
        worst = 0.0
        for _ in range(40):
            la1, la2 = rng.uniform(-np.radians(89), np.radians(89), 2)
            lo1, lo2 = rng.uniform(-np.pi, np.pi, 2)
            nu1 = np.pi / 2 - np.arctan((1 - f) * np.tan(la1))
            nu2 = np.pi / 2 - np.arctan((1 - f) * np.tan(la2))
            az = indirect_rhumb(la1, lo1, la2, lo2).bearing
            if abs(np.cos(az)) < 0.1:
                continue
            ref = a / abs(np.cos(az)) * abs(ellipeinc(nu2, e2) - ellipeinc(nu1, e2))
            got = rhumb_distance_ellipsoidal(la1, lo1, la2, lo2)
            worst = max(worst, abs(got - ref) / ref)
        # measured 6.7e-15 (the elliptic difference loses a few digits)
        assert worst < 2e-14

    @pytest.mark.independent_oracle
    @pytest.mark.parametrize("ellipsoidal", [True, False])
    def test_direct_random_legs(self, ellipsoidal):
        """Reference: 40-digit mpmath rhumb direct problem; inputs: random legs, ellipsoid and sphere."""
        rng = np.random.default_rng(13)
        a, e2 = (_A, _E2) if ellipsoidal else (_R_SPH, 0)
        worst = 0.0
        n = 0
        while n < 40:
            la1 = rng.uniform(-np.radians(89), np.radians(89))
            lo1 = rng.uniform(-np.pi, np.pi)
            brg = rng.uniform(0, 2 * np.pi)
            dist = rng.uniform(1e3, 2e7)
            if ellipsoidal:
                got = direct_rhumb(la1, lo1, brg, dist)
            else:
                got = direct_rhumb_spherical(la1, lo1, brg, dist, _R_SPH)
            if np.isnan(got.lat):
                continue
            n += 1
            ref_lat, ref_lon = _mp_direct(la1, lo1, brg, dist, a, e2)
            dlon = (got.lon - ref_lon + np.pi) % (2 * np.pi) - np.pi
            err = a * np.hypot(got.lat - ref_lat, dlon * np.cos(ref_lat))
            worst = max(worst, err)
        # measured 4.4e-9 m (last-bit rounding of the output radians)
        assert worst < 2e-8

    @pytest.mark.independent_oracle
    @pytest.mark.parametrize("ellipsoidal", [True, False])
    def test_direct_near_east_west(self, ellipsoidal):
        """Reference: 40-digit mpmath rhumb direct problem; inputs: nearly constant-latitude legs, ellipsoid and sphere."""
        lat = np.radians(30.0)
        a, e2 = (_A, _E2) if ellipsoidal else (_R_SPH, 0)
        worst = 0.0
        for off in np.concatenate([[0.0], np.geomspace(1e-14, 1e-2, 25)]):
            for brg in (np.pi / 2 - off, np.pi / 2 + off):
                if ellipsoidal:
                    got = direct_rhumb(lat, 0.0, brg, 8.6e6)
                else:
                    got = direct_rhumb_spherical(lat, 0.0, brg, 8.6e6, _R_SPH)
                ref_lat, ref_lon = _mp_direct(lat, 0.0, brg, 8.6e6, a, e2)
                err = a * np.hypot(got.lat - ref_lat, (got.lon - ref_lon) * 0.87)
                worst = max(worst, err)
        # measured 4.9e-9 m
        assert worst < 2e-8

    @pytest.mark.parametrize("ellipsoidal", [True, False])
    def test_direct_past_pole_is_nan(self, ellipsoidal):
        """A rhumb line reaches the pole after a finite distance and ends
        there; v2.12 reflected it back and returned (55.9, -12.7) degrees for
        this leg."""
        fn = direct_rhumb if ellipsoidal else direct_rhumb_spherical
        got = fn(np.radians(80.0), 0.0, np.radians(10.0), 5e6)
        assert np.isnan(got.lat) and np.isnan(got.lon)
        got = fn(np.radians(-80.0), 0.0, np.radians(170.0), 5e6)
        assert np.isnan(got.lat) and np.isnan(got.lon)
        # Just short of the pole is still a real point.
        assert np.isfinite(fn(np.radians(80.0), 0.0, np.radians(10.0), 1e6).lat)

    def test_constant_latitude_leg_exact(self):
        lat = np.radians(45.0)
        got = rhumb_distance_ellipsoidal(lat, 0.0, lat, np.radians(170.0))
        ref, _ = _mp_inverse(lat, 0.0, lat, np.radians(170.0), _A, _E2)
        assert got == pytest.approx(ref, rel=1e-15)


class TestRhumbIntersect:
    """Tests for rhumb_intersect."""

    def test_perpendicular_rhumbs(self):
        """Perpendicular rhumb lines should intersect."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        bearing1 = np.radians(45)  # Northeast

        lat2, lon2 = np.radians(40), np.radians(-70)
        bearing2 = np.radians(315)  # Northwest

        result = rhumb_intersect(lat1, lon1, bearing1, lat2, lon2, bearing2)

        # Should intersect somewhere
        assert result.valid

    def test_crossing_rhumbs(self):
        """Two crossing rhumb lines."""
        lat1, lon1 = np.radians(0), np.radians(0)
        bearing1 = np.radians(45)  # Northeast

        lat2, lon2 = np.radians(10), np.radians(0)
        bearing2 = np.radians(135)  # Southeast

        result = rhumb_intersect(lat1, lon1, bearing1, lat2, lon2, bearing2)

        assert result.valid

    def test_parallel_rhumbs_no_intersect(self):
        """Parallel rhumb lines should not intersect."""
        lat1, lon1 = np.radians(0), np.radians(0)
        bearing1 = np.radians(45)

        lat2, lon2 = np.radians(0), np.radians(10)
        bearing2 = np.radians(45)  # Same bearing

        result = rhumb_intersect(lat1, lon1, bearing1, lat2, lon2, bearing2)

        assert not result.valid


class TestRhumbMidpoint:
    """Tests for rhumb_midpoint."""

    def test_midpoint(self):
        """Midpoint should be at half distance."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(50), np.radians(-64)

        mid = rhumb_midpoint(lat1, lon1, lat2, lon2)

        # Distance from start to mid should equal mid to end
        d1 = rhumb_distance_spherical(lat1, lon1, mid.lat, mid.lon)
        d2 = rhumb_distance_spherical(mid.lat, mid.lon, lat2, lon2)

        assert d1 == pytest.approx(d2, rel=0.01)


class TestRhumbWaypoints:
    """Tests for rhumb_waypoints."""

    def test_n_points(self):
        """Should return correct number of points."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(50), np.radians(-64)

        lats, lons = rhumb_waypoints(lat1, lon1, lat2, lon2, 10)

        assert len(lats) == 10
        assert len(lons) == 10

    def test_endpoints(self):
        """First and last points should match endpoints."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(50), np.radians(-64)

        lats, lons = rhumb_waypoints(lat1, lon1, lat2, lon2, 5)

        assert lats[0] == pytest.approx(lat1, abs=1e-6)
        assert lons[0] == pytest.approx(lon1, abs=1e-6)
        assert lats[-1] == pytest.approx(lat2, abs=1e-4)
        assert lons[-1] == pytest.approx(lon2, abs=1e-4)


class TestCompareGreatCircleRhumb:
    """Tests for compare_great_circle_rhumb."""

    def test_returns_three_values(self):
        """Should return gc_distance, rhumb_distance, difference."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(51), np.radians(-0.1)

        gc, rhumb, diff = compare_great_circle_rhumb(lat1, lon1, lat2, lon2)

        assert gc > 0
        assert rhumb > 0
        assert diff >= 0  # Rhumb should be >= great circle

    def test_meridional_path_equal(self):
        """Along meridian, both should be equal."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(50), np.radians(-74)

        gc, rhumb, diff = compare_great_circle_rhumb(lat1, lon1, lat2, lon2)

        assert diff == pytest.approx(0.0, abs=0.1)

    def test_equatorial_path_equal(self):
        """Along equator, both should be equal."""
        lat1, lon1 = np.radians(0), np.radians(0)
        lat2, lon2 = np.radians(0), np.radians(30)

        gc, rhumb, diff = compare_great_circle_rhumb(lat1, lon1, lat2, lon2)

        assert diff == pytest.approx(0.0, abs=0.1)

    def test_diagonal_path_rhumb_longer(self):
        """Diagonal path should have rhumb > great circle."""
        lat1, lon1 = np.radians(40), np.radians(-74)
        lat2, lon2 = np.radians(51), np.radians(-0.1)

        gc, rhumb, diff = compare_great_circle_rhumb(lat1, lon1, lat2, lon2)

        assert rhumb > gc
        assert diff > 0
