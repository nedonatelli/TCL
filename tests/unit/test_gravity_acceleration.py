"""``gravity_acceleration`` against closed-form fields and GeographicLib.

The primary entry point of the gravity package, and until gh-47 no test
referenced it. Spherical-harmonic synthesis is exactly where this library has
been wrong before without anything noticing: `associated_legendre_scaled` was
off by 1e199 at degree 2000 while the suite stayed green, and the ordinary
synthesis returned 3.6e20 where the potential is 6.25e7 at EGM2008's degree.

Two fields have closed forms and are used as the reference here: a point mass,
and a point mass plus J2, both written in Cartesian coordinates at an Earth-
centered position computed in this file from the geodetic input (prime-
vertical radius formula), then resolved in the local up/north/east frame. The
comparisons are to machine precision rather than to a tolerance chosen to
make them pass. Until v2.13 the function evaluated the field at radius
``R + h`` rather than at the true point, which these tests reject at any
latitude away from the equator.

Coefficients are 4pi (geodesy) normalized, which is what the function expects:
supplying an unnormalized ``C[2, 0] = -J2`` disagrees with the closed form by
2e-3 relative, while ``-J2 / sqrt(5)`` matches to 3e-15.
"""

import numpy as np
import pytest

from pytcl.core.exceptions import DependencyError
from pytcl.gravity import gravity_acceleration

_data_skip = (FileNotFoundError, DependencyError)

GM = 3.986004418e14  # WGS84
R = 6378137.0  # WGS84 equatorial radius
J2 = 1.08262668e-3  # WGS84
A = 6378137.0
F = 1.0 / 298.257223563
E2 = F * (2.0 - F)


def _monopole():
    C = np.zeros((3, 3))
    S = np.zeros((3, 3))
    C[0, 0] = 1.0
    return C, S


def _monopole_plus_j2():
    C, S = _monopole()
    C[2, 0] = -J2 / np.sqrt(5.0)  # 4pi-normalized zonal term
    return C, S


def _ecef(lat, lon, h):
    n = A / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    return np.array(
        [
            (n + h) * np.cos(lat) * np.cos(lon),
            (n + h) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - E2) + h) * np.sin(lat),
        ]
    )


def _enu(vec, lat, lon):
    """Resolve an ECEF vector into (up, north, east) at geodetic (lat, lon)."""
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    horizontal = co * vec[0] + so * vec[1]
    return (
        cl * horizontal + sl * vec[2],
        -sl * horizontal + cl * vec[2],
        -so * vec[0] + co * vec[1],
    )


def _closed_form(lat, lon, h, j2):
    """Point mass plus J2 gradient, in Cartesian form, resolved in ENU."""
    x, y, z = _ecef(lat, lon, h)
    r = np.sqrt(x * x + y * y + z * z)
    k = 1.5 * j2 * (R / r) ** 2
    zz = 5.0 * z * z / (r * r)
    g = (
        -GM
        / r**3
        * np.array(
            [x * (1 + k * (1 - zz)), y * (1 + k * (1 - zz)), z * (1 + k * (3 - zz))]
        )
    )
    return _enu(g, lat, lon)


LATITUDES = [-90.0, -60.0, -45.0, 0.0, 23.5, 45.0, 70.0, 89.0, 90.0]
HEIGHTS = [0.0, 10e3, 400e3, 35_786e3]


class TestPointMass:
    """A single C[0,0] term is Newtonian gravity, which has an exact answer."""

    @pytest.mark.parametrize("lat_deg", LATITUDES)
    @pytest.mark.parametrize("h", HEIGHTS)
    def test_matches_inverse_square_at_the_true_point(self, lat_deg, h):
        C, S = _monopole()
        lat, lon = np.radians(lat_deg), 1.0
        got = gravity_acceleration(lat, lon, h, C, S, R, GM)
        expected = _closed_form(lat, lon, h, 0.0)
        scale = GM / float(np.linalg.norm(_ecef(lat, lon, h))) ** 2
        assert np.allclose(got, expected, rtol=0.0, atol=1e-14 * scale)

    def test_magnitude_at_45_degrees_uses_the_ellipsoid_radius(self):
        """At 45 degrees the surface is 10.7 km inside the equatorial radius,
        so |g| is 0.34% larger than GM / a**2 (the old r = R + h answer)."""
        C, S = _monopole()
        lat = np.radians(45.0)
        r = float(np.linalg.norm(_ecef(lat, 0.0, 0.0)))
        got = np.linalg.norm(gravity_acceleration(lat, 0.0, 0.0, C, S, R, GM))
        assert got == pytest.approx(GM / r**2, rel=1e-14, abs=0)

    def test_obeys_the_inverse_square_law_on_the_equator(self):
        C, S = _monopole()
        g_at_r, _, _ = gravity_acceleration(0.0, 0.0, 0.0, C, S, R, GM)
        g_at_2r, _, _ = gravity_acceleration(0.0, 0.0, R, C, S, R, GM)
        assert g_at_2r == pytest.approx(g_at_r / 4.0, rel=1e-14, abs=0)


class TestJ2Oblateness:
    """C[2,0] reproduces the closed-form point-mass-plus-J2 field."""

    @pytest.mark.parametrize("lat_deg", LATITUDES)
    @pytest.mark.parametrize("h", HEIGHTS)
    def test_matches_closed_form(self, lat_deg, h):
        C, S = _monopole_plus_j2()
        lat, lon = np.radians(lat_deg), np.radians(-130.0)
        got = gravity_acceleration(lat, lon, h, C, S, R, GM)
        expected = _closed_form(lat, lon, h, J2)
        scale = float(np.linalg.norm(expected))
        assert np.allclose(got, expected, rtol=0.0, atol=1e-14 * scale)

    def test_zonal_term_is_independent_of_longitude(self):
        C, S = _monopole_plus_j2()
        lat = np.radians(35.0)
        values = [
            gravity_acceleration(lat, np.radians(lon), 0.0, C, S, R, GM)
            for lon in (0.0, 45.0, 180.0, 300.0)
        ]
        for component in range(3):
            column = [v[component] for v in values]
            assert np.allclose(column, column[0], rtol=1e-12, atol=1e-14)


class TestSectoralTerms:
    """A tesseral/sectoral term must introduce longitude dependence."""

    def test_c22_varies_with_longitude(self):
        C, S = _monopole()
        C[2, 2] = 1e-6
        lat = np.radians(10.0)
        values = [
            gravity_acceleration(lat, np.radians(lon), 0.0, C, S, R, GM)[0]
            for lon in (0.0, 45.0, 90.0)
        ]
        assert not np.allclose(values, values[0], rtol=1e-12), (
            "a sectoral coefficient produced no longitude dependence"
        )

    def test_s22_shifts_the_pattern_a_quarter_period_in_longitude(self):
        """The sine coefficient must act, and be a quarter period out of phase.

        Compared over a profile rather than at one longitude: C and S agree
        exactly wherever cos(m*lon) == sin(m*lon), which for m = 2 happens at
        lon = 22.5 degrees. A single sample there proves nothing.
        """
        C_cos, S_cos = _monopole()
        C_cos[2, 2] = 1e-6
        C_sin, S_sin = _monopole()
        S_sin[2, 2] = 1e-6

        lat = np.radians(10.0)
        longitudes = np.radians(np.arange(0.0, 180.0, 15.0))
        cos_profile = np.array(
            [
                gravity_acceleration(lat, lon, 0.0, C_cos, S_cos, R, GM)[0]
                for lon in longitudes
            ]
        )
        sin_profile = np.array(
            [
                gravity_acceleration(lat, lon, 0.0, C_sin, S_sin, R, GM)[0]
                for lon in longitudes
            ]
        )

        assert not np.allclose(cos_profile, sin_profile, rtol=1e-12), (
            "the S coefficient produced the same field as the C coefficient, "
            "so the sine term is being dropped"
        )

        at_zero_cos = gravity_acceleration(lat, 0.0, 0.0, C_cos, S_cos, R, GM)[0]
        at_zero_sin = gravity_acceleration(lat, 0.0, 0.0, C_sin, S_sin, R, GM)[0]
        monopole_C, monopole_S = _monopole()
        plain = gravity_acceleration(lat, 0.0, 0.0, monopole_C, monopole_S, R, GM)[0]

        assert at_zero_sin == pytest.approx(plain, rel=1e-12)
        assert at_zero_cos != pytest.approx(plain, rel=1e-12)


def test_n_max_truncates_the_expansion():
    """Passing n_max must actually drop the higher-degree terms."""
    C, S = _monopole_plus_j2()
    lat = np.radians(45.0)
    full = gravity_acceleration(lat, 0.0, 0.0, C, S, R, GM)[0]
    truncated = gravity_acceleration(lat, 0.0, 0.0, C, S, R, GM, n_max=0)[0]

    monopole_C, monopole_S = _monopole()
    monopole = gravity_acceleration(lat, 0.0, 0.0, monopole_C, monopole_S, R, GM)[0]

    assert truncated == pytest.approx(monopole, rel=1e-14, abs=0)
    assert truncated != pytest.approx(full, rel=1e-9)


# GeographicLib 2.x ``Gravity -n egm2008 -N 30 -p 15``: input "lat lon h"
# (geodetic degrees, meters above WGS84), output gx gy gz (east, north, up)
# in m/s^2 including the centrifugal acceleration of omega = 7292115e-11.
GEOGRAPHICLIB_EGM2008_N30 = [
    (0, 10, 0, [-8.6973016048e-05, 0.000132263970436, -9.780361492952574]),
    (45, 10, 0, [-3.4851934081e-05, 1.4308351864e-05, -9.806549214769504]),
    (-60, 200, 0, [9.6115848684e-05, 0.000157227212579, -9.81897347874747]),
    (89, 10, 0, [-6.9691912056e-05, -0.000152780659643, -9.832333124115266]),
    (45, 10, 10000, [-3.5236406254e-05, -6.7558590809e-05, -9.775760660218005]),
    (-30, -75, 400000, [0.000111536602035, 0.002711809597956, -8.665795132355692]),
    (90, 0, 0, [-3.8074825215e-05, -0.000168058959659, -9.832330013350399]),
    (-89.9, 33, 1000, [-2.1862108661e-05, 0.000251121045529, -9.828954232415711]),
]


@pytest.fixture(scope="module")
def egm2008_n30():
    from pytcl.gravity.egm import load_egm_coefficients

    try:
        return load_egm_coefficients("EGM2008", n_max=30)
    except _data_skip as exc:
        pytest.skip(f"EGM2008 coefficients unavailable: {exc}")


@pytest.mark.parametrize("lat_deg, lon_deg, h, enu", GEOGRAPHICLIB_EGM2008_N30)
def test_matches_geographiclib_egm2008(egm2008_n30, lat_deg, lon_deg, h, enu):
    """Measured agreement 6e-16 relative; 1e-13 leaves room for platforms."""
    co = egm2008_n30
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    omega = 7292115e-11
    p = float(np.hypot(*_ecef(lat, lon, h)[:2]))
    east, north, up = np.asarray(enu) - omega**2 * p * np.array(
        [0.0, -np.sin(lat), np.cos(lat)]
    )
    got = gravity_acceleration(lat, lon, h, co.C, co.S, co.R, co.GM)
    scale = float(np.linalg.norm([up, north, east]))
    assert np.allclose(got, (up, north, east), rtol=0.0, atol=1e-13 * scale)
