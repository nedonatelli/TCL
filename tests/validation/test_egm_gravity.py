"""EGM gravity disturbance, anomaly and deflection of the vertical.

REFERENCE, two independent sources:

- ``tests/fixtures/matlab/egm_gravity.csv``: the quantities composed from
  MATLAB TCL primitives (``spherHarmonicEval``, ``getEGMWGS84TCoeffs``,
  ``ellipsParam2Grav``, ``getENUAxes``; see
  ``scripts/matlab_capture/capture_egm_gravity.m``). Degree 10 runs on CI
  from the coefficients in ``egm_wgs84_t_coeffs.csv``; degree 2190 needs
  ``EGM2008.cof``.
- ``tests/fixtures/geographiclib/egm2008_gravity.csv``: GeographicLib 2.7's
  ``Gravity -D`` and ``-A`` for EGM2008 at the same points, sharing no code
  with MATLAB or pytcl. Its deflections are in spherical approximation
  against the normal gravity direction; the test accounts for both
  differences explicitly.

Closed form (CI): for a single degree-n disturbing term the spherical
anomaly is ``(n - 1) T / r``.
"""

from pathlib import Path

import numpy as np
import pytest

from pytcl.coordinate_systems import geodetic2ecef
from pytcl.core.exceptions import DependencyError
from pytcl.gravity.egm import (
    EGM_PARAMETERS,
    EGMCoefficients,
    deflection_of_vertical,
    gravity_anomaly,
    gravity_disturbance,
    load_egm_coefficients,
)
from pytcl.gravity.models import (
    WGS84,
    ellips_param_to_grav,
    normal_gravity_somigliana,
)

FIXTURES = Path(__file__).parent.parent / "fixtures"
_data_skip = (FileNotFoundError, DependencyError)
_MATLAB = np.loadtxt(FIXTURES / "matlab" / "egm_gravity.csv", delimiter=",")
_GL = np.loadtxt(FIXTURES / "geographiclib" / "egm2008_gravity.csv", delimiter=",")
_ARCSEC = 3600.0 * 180.0 / np.pi


def _degree10():
    rows = np.loadtxt(FIXTURES / "matlab" / "egm_wgs84_t_coeffs.csv", delimiter=",")
    rows = rows[(rows[:, 0] == 0) & (rows[:, 1] == 0)]
    C = np.zeros((11, 11))
    S = np.zeros((11, 11))
    for _, _, n, m, c_in, s_in, _, _ in rows:
        C[int(n), int(m)], S[int(n), int(m)] = c_in, s_in
    p = EGM_PARAMETERS["EGM2008"]
    return EGMCoefficients(C, S, p["GM"], p["R"], 10, "EGM2008")


@pytest.fixture(scope="module")
def egm2008():
    try:
        return load_egm_coefficients("EGM2008")
    except _data_skip as exc:
        pytest.skip(f"EGM2008 coefficients unavailable: {exc}")


def _point(row):
    return np.radians(row[1]), np.radians(row[2]), row[3]


def _check_matlab_rows(coef, rows):
    for row in rows:
        lat, lon, h = _point(row)
        d = gravity_disturbance(lat, lon, h, coefficients=coef)
        # Measured 1.2e-16 m/s^2 (vector), 1.8e-15 (scalar: a difference
        # of two 9.8 m/s^2 magnitudes), 9e-17 (anomaly), 1.5e-8 arcsec.
        np.testing.assert_allclose(d[:3], row[5:8], rtol=0, atol=1e-15)
        assert d.delta_g == pytest.approx(row[8], rel=0, abs=1e-14)
        anomaly = gravity_anomaly(lat, lon, h, coefficients=coef)
        assert anomaly == pytest.approx(row[9], rel=0, abs=1e-15)
        xi, eta = deflection_of_vertical(lat, lon, coefficients=coef, h=h)
        assert xi == pytest.approx(row[10], rel=0, abs=1e-7)
        assert eta == pytest.approx(row[11], rel=0, abs=1e-7)


class TestMatchesMatlabComposition:
    @pytest.mark.matlab_validated
    def test_degree_10(self):
        _check_matlab_rows(_degree10(), _MATLAB[_MATLAB[:, 0] == 10])

    def test_full_degree(self, egm2008):
        _check_matlab_rows(egm2008, _MATLAB[_MATLAB[:, 0] == 2190])


class TestMatchesGeographicLib:
    def test_disturbance_vector_and_anomaly(self, egm2008):
        """GeographicLib's -D and -A in mGal; measured 1.6e-7 and 5.4e-8."""
        for row in _GL:
            lat, lon, h = np.radians(row[0]), np.radians(row[1]), row[2]
            d = gravity_disturbance(lat, lon, h, coefficients=egm2008)
            np.testing.assert_allclose(
                np.array(d[:3]) * 1e5, row[3:6], rtol=0, atol=1e-6
            )
            anomaly = gravity_anomaly(lat, lon, h, coefficients=egm2008)
            assert anomaly * 1e5 == pytest.approx(row[6], rel=0, abs=1e-6)

    def test_deflection(self, egm2008):
        """GeographicLib's xi compares g with the normal gravity direction
        and projects on geocentric north (spherical approximation). Adding
        the normal plumb line's tilt and that frame rotation to it gives the
        exact xi to first order in delta / gamma: measured 0.020 arcsec at
        Everest (663 mGal anomaly), under 0.006 elsewhere; eta 0.0025."""
        for row in _GL:
            lat, lon, h = np.radians(row[0]), np.radians(row[1]), row[2]
            xi, eta = deflection_of_vertical(lat, lon, coefficients=egm2008, h=h)
            d = gravity_disturbance(lat, lon, h, coefficients=egm2008)
            cart = np.asarray(geodetic2ecef(lat, lon, h))
            _, gamma = ellips_param_to_grav(cart)
            sp, cp, sl, cl = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
            g_north = np.array([-sp * cl, -sp * sl, cp]) @ gamma
            g_up = np.array([cp * cl, cp * sl, sp]) @ gamma
            tilt = np.arctan2(-g_north, -g_up) * _ARCSEC
            lat_gc = np.arctan2(cart[2], np.hypot(cart[0], cart[1]))
            frame = (
                d.delta_g_up * np.sin(lat - lat_gc) / np.linalg.norm(gamma) * _ARCSEC
            )
            assert xi == pytest.approx(row[7] + tilt + frame, rel=0, abs=0.03)
            assert eta == pytest.approx(row[8], rel=0, abs=0.003)


class TestClosedForms:
    def test_degree_2_anomaly_is_T_over_r(self):
        """A C20 perturbation over the WGS84 field: the anomaly of a
        degree-n term is (n - 1) T / r, so here T / r with T the
        perturbation's potential, independent of any pytcl synthesis."""
        from pytcl.gravity.models import ellips_grav_coeffs

        n_max = 4
        C_ref = ellips_grav_coeffs(
            n_max, True, WGS84.omega, WGS84.a, WGS84.f, WGS84.GM
        )[0]
        p = EGM_PARAMETERS["EGM2008"]
        gm_rat, a_rat = WGS84.GM / p["GM"], WGS84.a / p["R"]
        C = np.zeros((n_max + 1, n_max + 1))
        for n in range(n_max + 1):
            C[n, 0] = gm_rat * a_rat**n * C_ref[n, 0]
        delta = 1e-7
        C[2, 0] += delta
        coef = EGMCoefficients(C, np.zeros_like(C), p["GM"], p["R"], n_max, "TEST")
        for lat_deg, h in [(30.0, 0.0), (-60.0, 2000.0), (75.0, 500.0)]:
            lat = np.radians(lat_deg)
            cart = np.asarray(geodetic2ecef(lat, 0.4, h))
            r = np.linalg.norm(cart)
            x = cart[2] / r
            T = (
                p["GM"]
                / r
                * (p["R"] / r) ** 2
                * delta
                * np.sqrt(5)
                * (3 * x * x - 1)
                / 2
            )
            anomaly = gravity_anomaly(lat, 0.4, h, coefficients=coef)
            assert anomaly == pytest.approx(T / r, rel=1e-9, abs=0)

    def test_normal_gravity_is_wgs84s_published_values(self):
        """TR8350.2: gamma_e = 9.7803253359, gamma_p = 9.8321849378 m/s^2.
        The first-order series used before v2.13 were 2.4e-7 and 4.9e-7
        off."""
        assert normal_gravity_somigliana(0.0, WGS84) == pytest.approx(
            9.7803253359, abs=1e-10
        )
        assert normal_gravity_somigliana(np.pi / 2, WGS84) == pytest.approx(
            9.8321849378, abs=1e-10
        )

    def test_somigliana_matches_the_closed_form_field(self):
        for lat in np.radians(np.linspace(-90.0, 90.0, 19)):
            cart = np.asarray(geodetic2ecef(lat, 0.3, 0.0))
            gamma = np.linalg.norm(ellips_param_to_grav(cart)[1])
            assert normal_gravity_somigliana(lat, WGS84) == pytest.approx(
                gamma, rel=0, abs=5e-12
            )
