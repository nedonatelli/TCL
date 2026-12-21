"""Tests for EGM (Earth Gravitational Model) support.

Tests Clenshaw summation, coefficient loading, geoid height computation,
and gravity disturbance calculations.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pytcl.coordinate_systems import geodetic2ecef
from pytcl.gravity import (  # Clenshaw summation; EGM functions; Scaling factors; Existing functions for comparison
    EGMCoefficients,
    GravityDisturbance,
    associated_legendre,
    associated_legendre_scaled,
    clenshaw_gravity,
    clenshaw_potential,
    clenshaw_sum_order,
    clenshaw_sum_order_derivative,
    create_test_coefficients,
    deflection_of_vertical,
    geoid_height,
    geoid_heights,
    get_data_dir,
    gravity_anomaly,
    gravity_disturbance,
    legendre_scaling_factors,
    spherical_harmonic_sum,
)


def _no_zeta(coef):
    """Zero zeta-to-N coefficients: geoid_height then gives the height
    anomaly, all these structural checks need."""
    return np.zeros_like(coef.C), np.zeros_like(coef.S)


class TestClenshawSumOrder:
    """Tests for Clenshaw summation for fixed order m."""

    def test_returns_two_values(self):
        """clenshaw_sum_order returns (s_c, s_s) tuple."""
        coef = create_test_coefficients(n_max=10)
        cos_theta = 0.5
        sin_theta = np.sqrt(1 - cos_theta**2)

        result = clenshaw_sum_order(0, cos_theta, sin_theta, coef.C, coef.S, 10)

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)

    def test_m0_no_nan(self):
        """Order m=0 produces no NaN values."""
        coef = create_test_coefficients(n_max=20)
        cos_theta = 0.3
        sin_theta = np.sqrt(1 - cos_theta**2)

        s_c, s_s = clenshaw_sum_order(0, cos_theta, sin_theta, coef.C, coef.S, 20)

        assert not np.isnan(s_c)
        assert not np.isnan(s_s)

    def test_higher_order(self):
        """Higher orders m > 0 compute without error."""
        coef = create_test_coefficients(n_max=15)
        cos_theta = 0.6
        sin_theta = np.sqrt(1 - cos_theta**2)

        for m in range(1, 10):
            s_c, s_s = clenshaw_sum_order(m, cos_theta, sin_theta, coef.C, coef.S, 15)
            assert not np.isnan(s_c)
            assert not np.isnan(s_s)

    def test_pole_cos_theta_1(self):
        """Computation at cos(theta)=1 (north pole) succeeds."""
        coef = create_test_coefficients(n_max=10)
        cos_theta = 1.0
        sin_theta = 0.0

        # Should not raise or produce NaN
        s_c, s_s = clenshaw_sum_order(0, cos_theta, sin_theta, coef.C, coef.S, 10)
        assert not np.isnan(s_c)

    def test_pole_cos_theta_minus1(self):
        """Computation at cos(theta)=-1 (south pole) succeeds."""
        coef = create_test_coefficients(n_max=10)
        cos_theta = -1.0
        sin_theta = 0.0

        s_c, s_s = clenshaw_sum_order(0, cos_theta, sin_theta, coef.C, coef.S, 10)
        assert not np.isnan(s_c)


class TestClenshawSumOrderDerivative:
    """Tests for Clenshaw summation with derivatives."""

    def test_returns_four_values(self):
        """clenshaw_sum_order_derivative returns 4-tuple."""
        coef = create_test_coefficients(n_max=10)
        cos_theta = 0.5
        sin_theta = np.sqrt(1 - cos_theta**2)

        result = clenshaw_sum_order_derivative(
            0, cos_theta, sin_theta, coef.C, coef.S, 10
        )

        assert isinstance(result, tuple)
        assert len(result) == 4

    def test_no_nan_values(self):
        """Derivatives produce no NaN values."""
        coef = create_test_coefficients(n_max=15)
        cos_theta = 0.4
        sin_theta = np.sqrt(1 - cos_theta**2)

        for m in range(5):
            s_c, s_s, ds_c, ds_s = clenshaw_sum_order_derivative(
                m, cos_theta, sin_theta, coef.C, coef.S, 15
            )
            assert not np.isnan(s_c)
            assert not np.isnan(s_s)
            assert not np.isnan(ds_c)
            assert not np.isnan(ds_s)


class TestClenshawPotential:
    """Tests for gravitational potential using Clenshaw summation."""

    def test_returns_float(self):
        """clenshaw_potential returns a float."""
        coef = create_test_coefficients(n_max=10)
        lat = np.radians(45)
        lon = np.radians(-75)
        r = 6378137.0  # WGS84 semi-major axis

        V = clenshaw_potential(lat, lon, r, coef.C, coef.S, coef.R, coef.GM, 10)

        assert isinstance(V, float)
        assert not np.isnan(V)

    def test_potential_decreases_with_radius(self):
        """Gravitational potential decreases with distance."""
        coef = create_test_coefficients(n_max=10)
        lat = np.radians(30)
        lon = 0

        V_close = clenshaw_potential(
            lat, lon, coef.R, coef.C, coef.S, coef.R, coef.GM, 10
        )
        V_far = clenshaw_potential(
            lat, lon, coef.R * 1.1, coef.C, coef.S, coef.R, coef.GM, 10
        )

        # Potential magnitude should decrease with distance
        assert abs(V_far) < abs(V_close)

    def test_potential_approximately_symmetric(self):
        """Potential is approximately symmetric about equator."""
        coef = create_test_coefficients(n_max=10)
        lon = 0
        r = coef.R

        V_north = clenshaw_potential(
            np.radians(45), lon, r, coef.C, coef.S, coef.R, coef.GM, 10
        )
        V_south = clenshaw_potential(
            np.radians(-45), lon, r, coef.C, coef.S, coef.R, coef.GM, 10
        )

        # For Earth's gravity field (with small asymmetries), should be close
        # The potential is dominated by the central term, so relative difference is small
        assert_allclose(V_north, V_south, rtol=1e-4)


class TestClenshawGravity:
    """Tests for gravity disturbance using Clenshaw summation."""

    def test_returns_three_values(self):
        """clenshaw_gravity returns (g_r, g_lat, g_lon) tuple."""
        coef = create_test_coefficients(n_max=10)
        lat = np.radians(45)
        lon = np.radians(-75)
        r = coef.R

        result = clenshaw_gravity(lat, lon, r, coef.C, coef.S, coef.R, coef.GM, 10)

        assert isinstance(result, tuple)
        assert len(result) == 3
        for g in result:
            assert isinstance(g, float)
            assert not np.isnan(g)

    def test_matches_closed_form_j2_in_geocentric_coordinates(self):
        """The inputs are geocentric latitude and the true radius: a point
        mass plus C20 matches its closed form there, at a geodetic point
        converted with geodetic2ecef (the geodetic latitude would be off
        by 1.6e-5 m/s^2 radially at 45 degrees)."""
        GM, R = 3.986004415e14, 6378136.3
        C20 = -4.84165143790815e-4
        C = np.zeros((3, 3))
        S = np.zeros((3, 3))
        C[0, 0] = 1.0
        C[2, 0] = C20
        x = geodetic2ecef(np.radians(45.0), 0.3, 0.0)
        r = float(np.linalg.norm(x))
        lat_gc = float(np.arctan2(x[2], np.hypot(x[0], x[1])))
        s = np.sin(lat_gc)
        k = C20 * (R / r) ** 2 * np.sqrt(5.0)
        V = GM / r * (1 + k * (3 * s * s - 1) / 2)
        g_r = -GM / r**2 * (1 + 3 * k * (3 * s * s - 1) / 2)
        g_lat = GM / r**2 * k * 3 * s * np.cos(lat_gc)

        assert clenshaw_potential(lat_gc, 0.3, r, C, S, R, GM) == pytest.approx(
            V, rel=1e-14
        )
        got = clenshaw_gravity(lat_gc, 0.3, r, C, S, R, GM)
        assert got == pytest.approx((g_r, g_lat, 0.0), rel=1e-12, abs=1e-15)

    def test_point_mass_at_the_pole(self):
        """Degree 0 only: GM / r^2 straight down, nothing east (the pole
        branch with no order-1 terms)."""
        GM, R, r = 3.986004415e14, 6378136.3, 6356752.0
        C = np.array([[1.0]])
        S = np.array([[0.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g = clenshaw_gravity(np.pi / 2, 0.7, r, C, S, R, GM)
        assert g == pytest.approx((-GM / r**2, 0.0, 0.0), rel=1e-14, abs=1e-18)

    @pytest.mark.parametrize("lat", [np.pi / 2, -np.pi / 2])
    @pytest.mark.parametrize("lon_deg", [0.0, 40.0, 200.0])
    def test_finite_east_component_at_the_pole(self, lat, lon_deg):
        """At a pole the east component is the limit along the meridian.

        Oracle: a degree-1 sectoral field V = GM R sqrt(3) C11 x / r^3 has
        the east component -GM R sqrt(3) C11 sin(lon) / r^3 everywhere;
        C20 and C22 add none at the pole. Before the fix the exact north
        pole divided by sin(colatitude) = 0: RuntimeWarning and NaN.
        """
        GM, R = 3.986004415e14, 6378136.3
        C = np.zeros((3, 3))
        S = np.zeros((3, 3))
        C[0, 0] = 1.0
        C[1, 1] = 1e-3
        C[2, 0] = -4.84165143790815e-4
        C[2, 2] = 2.43938357328313e-6
        S[2, 2] = -1.40027370385934e-6
        r = 6356752.0
        lon = np.radians(lon_deg)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g = clenshaw_gravity(lat, lon, r, C, S, R, GM)
        expected = -GM * R * np.sqrt(3.0) * 1e-3 * np.sin(lon) / r**3
        assert np.all(np.isfinite(g))
        assert g[2] == pytest.approx(expected, rel=1e-12, abs=1e-18)


class TestLegendreScalingFactors:
    """Tests for Legendre polynomial scaling factors."""

    def test_low_degree_unity(self):
        """Scaling factors are 1.0 for low degrees."""
        scale = legendre_scaling_factors(50)

        # For n_max <= 150, all factors should be 1.0
        assert_allclose(scale, np.ones(51))

    def test_high_degree_scaling(self):
        """Scaling factors are < 1 for high degrees."""
        scale = legendre_scaling_factors(500)

        # First factor should still be 1
        assert scale[0] == 1.0

        # Higher degrees should have smaller scale factors
        assert scale[500] < scale[250]
        assert scale[250] < scale[100]

    def test_shape(self):
        """Scaling factors have correct shape."""
        for n_max in [10, 100, 500]:
            scale = legendre_scaling_factors(n_max)
            assert scale.shape == (n_max + 1,)


class TestAssociatedLegendreScaled:
    """Tests for scaled associated Legendre polynomials."""

    def test_returns_two_arrays(self):
        """associated_legendre_scaled returns (P, exponents)."""
        P, exponents = associated_legendre_scaled(10, 10, 0.5)

        assert isinstance(P, np.ndarray)
        assert isinstance(exponents, np.ndarray)
        assert P.shape == (11, 11)
        # exponents is 1D, one per ORDER (the u**m factor is order-wise)
        assert exponents.shape == (11,)

    def test_matches_unscaled_low_degree(self):
        """Scaled results reconstruct to the unscaled values.

        ``exp`` is indexed by ORDER: Pbar_nm == P_scaled[n, m] * 10**exp[m]
        (gh-16 replaced the old per-degree scheme, which violated the
        addition theorem at high degree).
        """
        x = 0.6
        P_scaled, exp = associated_legendre_scaled(10, 10, x)
        P_unscaled = associated_legendre(10, 10, x, normalized=True)

        for n in range(11):
            for m in range(n + 1):
                P_reconstructed = P_scaled[n, m] * (10.0 ** exp[m])
                assert_allclose(
                    P_reconstructed, P_unscaled[n, m], rtol=1e-8, atol=1e-12
                )

    def test_no_overflow_high_degree(self):
        """High degree computation doesn't overflow."""
        # This would overflow without scaling
        P, exp = associated_legendre_scaled(300, 300, 0.5)

        # Should not have any NaN or Inf
        assert not np.any(np.isnan(P))
        assert not np.any(np.isinf(P))


class TestCreateTestCoefficients:
    """Tests for test coefficient generation."""

    def test_returns_egm_coefficients(self):
        """create_test_coefficients returns EGMCoefficients."""
        coef = create_test_coefficients(n_max=10)

        assert isinstance(coef, EGMCoefficients)
        assert coef.n_max == 10
        assert coef.C.shape == (11, 11)
        assert coef.S.shape == (11, 11)

    def test_c00_is_one(self):
        """C[0,0] = 1 for normalized coefficients."""
        coef = create_test_coefficients(n_max=10)
        assert coef.C[0, 0] == 1.0

    def test_s_diagonal_zero(self):
        """S[n,0] = 0 for all n (sine of zonal harmonics)."""
        coef = create_test_coefficients(n_max=10)
        for n in range(11):
            assert coef.S[n, 0] == 0.0

    def test_j2_present(self):
        """J2 (C[2,0]) is non-zero and negative."""
        coef = create_test_coefficients(n_max=10)
        # J2 ≈ -1.08263e-3 (unnormalized), normalized is different
        assert coef.C[2, 0] != 0
        assert coef.C[2, 0] < 0


class TestGeoidHeight:
    """Tests for geoid height computation."""

    def test_returns_float(self):
        """geoid_height returns a float."""
        # Use test coefficients
        coef = create_test_coefficients(n_max=10)
        N = geoid_height(
            np.radians(45),
            np.radians(0),
            coefficients=coef,
            zeta_to_n=_no_zeta(coef),
            n_max=10,
        )
        assert isinstance(N, float)
        assert not np.isnan(N)

    def test_geoid_not_nan_or_inf(self):
        """Geoid height computation produces finite values."""
        coef = create_test_coefficients(n_max=36)

        # Test several locations
        for lat in [0, 45, -45, 90]:
            for lon in [0, 90, -90, 180]:
                N = geoid_height(
                    np.radians(lat),
                    np.radians(lon),
                    coefficients=coef,
                    zeta_to_n=_no_zeta(coef),
                    n_max=36,
                )
                assert not np.isnan(N)
                assert not np.isinf(N)


class TestGeoidHeights:
    """Tests for batch geoid height computation."""

    def test_returns_array(self):
        """geoid_heights returns numpy array."""
        coef = create_test_coefficients(n_max=10)
        lats = np.radians([0, 30, 45, 60, 90])
        lons = np.radians([0, 0, 0, 0, 0])

        N = geoid_heights(
            lats, lons, coefficients=coef, zeta_to_n=_no_zeta(coef), n_max=10
        )

        assert isinstance(N, np.ndarray)
        assert N.shape == (5,)

    def test_matches_single_point(self):
        """Batch results match single-point computation."""
        coef = create_test_coefficients(n_max=10)
        lat = np.radians(45)
        lon = np.radians(-75)

        N_single = geoid_height(
            lat, lon, coefficients=coef, zeta_to_n=_no_zeta(coef), n_max=10
        )
        N_batch = geoid_heights(
            np.array([lat]),
            np.array([lon]),
            coefficients=coef,
            zeta_to_n=_no_zeta(coef),
            n_max=10,
        )

        assert_allclose(N_batch[0], N_single)


class TestGravityDisturbance:
    """Tests for gravity disturbance computation."""

    def test_returns_gravity_disturbance(self):
        coef = create_test_coefficients(n_max=10)
        result = gravity_disturbance(
            np.radians(45), np.radians(-75), h=0.0, coefficients=coef, n_max=10
        )
        assert isinstance(result, GravityDisturbance)
        assert result._fields == (
            "delta_g_east",
            "delta_g_north",
            "delta_g_up",
            "delta_g",
        )

    def test_scalar_is_minus_up_to_first_order(self):
        """|g| - |gamma| = -delta_up plus the horizontal components'
        second-order term."""
        coef = create_test_coefficients(n_max=10)
        r = gravity_disturbance(np.radians(30), np.radians(60), coefficients=coef)
        horizontal = np.hypot(r.delta_g_east, r.delta_g_north)
        assert abs(r.delta_g + r.delta_g_up) <= horizontal**2 / 9.0

    def test_disturbance_decreases_with_altitude(self):
        coef = create_test_coefficients(n_max=20)
        lat = np.radians(45)
        lon = np.radians(0)

        def size(d):
            return np.linalg.norm(d[:3])

        result_0 = gravity_disturbance(lat, lon, h=0.0, coefficients=coef, n_max=20)
        result_10km = gravity_disturbance(
            lat, lon, h=10000.0, coefficients=coef, n_max=20
        )
        assert size(result_10km) < size(result_0)


class TestGravityAnomaly:
    """Tests for gravity anomaly computation."""

    def test_returns_float(self):
        """gravity_anomaly returns a float."""
        coef = create_test_coefficients(n_max=10)

        anom = gravity_anomaly(
            np.radians(45), np.radians(-75), h=0.0, coefficients=coef, n_max=10
        )

        assert isinstance(anom, float)
        assert not np.isnan(anom)

    def test_anomaly_returns_finite(self):
        """Gravity anomaly computation produces finite values."""
        coef = create_test_coefficients(n_max=36)

        anom = gravity_anomaly(
            np.radians(45), np.radians(0), h=0.0, coefficients=coef, n_max=36
        )

        # Note: With test coefficients (including full J2), values are large
        # because J2 represents the equatorial bulge which is part of the
        # reference ellipsoid. Real EGM files subtract the reference ellipsoid.
        assert not np.isnan(anom)
        assert not np.isinf(anom)


class TestDeflectionOfVertical:
    """Tests for deflection of the vertical."""

    def test_returns_two_values(self):
        """deflection_of_vertical returns (xi, eta)."""
        coef = create_test_coefficients(n_max=10)

        xi, eta = deflection_of_vertical(
            np.radians(45), np.radians(-75), coefficients=coef, n_max=10
        )

        assert isinstance(xi, float)
        assert isinstance(eta, float)
        assert not np.isnan(xi)
        assert not np.isnan(eta)

    def test_deflection_returns_finite(self):
        """Deflection values are finite."""
        coef = create_test_coefficients(n_max=36)

        xi, eta = deflection_of_vertical(
            np.radians(45), np.radians(0), coefficients=coef, n_max=36
        )

        # Note: Test coefficients include full J2, so deflections are larger
        # than real-world values which are typically < 60 arcseconds.
        # Real EGM files subtract the reference ellipsoid contribution.
        assert not np.isnan(xi)
        assert not np.isnan(eta)
        assert not np.isinf(xi)
        assert not np.isinf(eta)


class TestGetDataDir:
    """Tests for data directory management."""

    def test_returns_path(self):
        """get_data_dir returns a Path object."""
        data_dir = get_data_dir()
        assert isinstance(data_dir, Path)

    def test_path_in_home(self):
        """Data directory is under user's home."""
        data_dir = get_data_dir()
        home = Path.home()
        # Should be somewhere under home
        assert str(home) in str(data_dir)


class TestNumericalStability:
    """Tests for numerical stability at high degrees."""

    def test_no_overflow_degree_100(self):
        """Degree 100 computation doesn't overflow."""
        coef = create_test_coefficients(n_max=100)

        N = geoid_height(
            np.radians(45),
            np.radians(0),
            coefficients=coef,
            zeta_to_n=_no_zeta(coef),
            n_max=100,
        )

        assert not np.isnan(N)
        assert not np.isinf(N)

    def test_no_overflow_degree_200(self):
        """Degree 200 computation doesn't overflow."""
        coef = create_test_coefficients(n_max=200)

        N = geoid_height(
            np.radians(45),
            np.radians(0),
            coefficients=coef,
            zeta_to_n=_no_zeta(coef),
            n_max=200,
        )

        assert not np.isnan(N)
        assert not np.isinf(N)

    @pytest.mark.slow
    def test_no_overflow_degree_360(self):
        """Degree 360 (EGM96 full) computation doesn't overflow."""
        coef = create_test_coefficients(n_max=360)

        N = geoid_height(
            np.radians(45),
            np.radians(0),
            coefficients=coef,
            zeta_to_n=_no_zeta(coef),
            n_max=360,
        )

        assert not np.isnan(N)
        assert not np.isinf(N)


class TestClenshawVsNaive:
    """Tests comparing Clenshaw summation to naive approach."""

    def test_low_degree_matches_naive(self):
        """Clenshaw matches naive summation for low degrees."""
        coef = create_test_coefficients(n_max=10)
        lat = np.radians(45)
        lon = np.radians(30)
        r = coef.R

        # Compute potential using Clenshaw
        V_clenshaw = clenshaw_potential(
            lat, lon, r, coef.C, coef.S, coef.R, coef.GM, 10
        )

        # Compute using naive spherical harmonic sum
        # spherical_harmonic_sum takes (lat, lon, r, C, S, R, GM, n_max)
        # and returns (V, dV_r, dV_lat)
        V_naive, _, _ = spherical_harmonic_sum(
            lat, lon, r, coef.C, coef.S, coef.R, coef.GM, 10
        )

        # Should match to reasonable precision
        # (Clenshaw and naive may have different numerical properties)
        assert_allclose(V_clenshaw, V_naive, rtol=1e-6)


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_north_pole(self):
        """Computation at north pole succeeds."""
        coef = create_test_coefficients(n_max=20)

        N = geoid_height(
            np.radians(90), 0, coefficients=coef, zeta_to_n=_no_zeta(coef), n_max=20
        )

        assert not np.isnan(N)
        assert not np.isinf(N)

    def test_south_pole(self):
        """Computation at south pole succeeds."""
        coef = create_test_coefficients(n_max=20)

        N = geoid_height(
            np.radians(-90), 0, coefficients=coef, zeta_to_n=_no_zeta(coef), n_max=20
        )

        assert not np.isnan(N)
        assert not np.isinf(N)

    def test_equator_prime_meridian(self):
        """Computation at (0, 0) succeeds."""
        coef = create_test_coefficients(n_max=20)

        N = geoid_height(0, 0, coefficients=coef, zeta_to_n=_no_zeta(coef), n_max=20)

        assert not np.isnan(N)

    def test_date_line(self):
        """Computation at date line (lon=180) succeeds."""
        coef = create_test_coefficients(n_max=20)

        N = geoid_height(
            np.radians(45), np.pi, coefficients=coef, zeta_to_n=_no_zeta(coef), n_max=20
        )

        assert not np.isnan(N)

    def test_negative_longitude(self):
        """Negative longitude works correctly."""
        coef = create_test_coefficients(n_max=20)

        N_pos = geoid_height(
            np.radians(45),
            np.radians(90),
            coefficients=coef,
            zeta_to_n=_no_zeta(coef),
            n_max=20,
        )
        N_neg = geoid_height(
            np.radians(45),
            np.radians(-270),
            coefficients=coef,
            zeta_to_n=_no_zeta(coef),
            n_max=20,
        )

        # 90° and -270° are the same longitude
        assert_allclose(N_pos, N_neg, rtol=1e-10)


class TestZetaToNLoading:
    """The zeta-to-N loader and geoid_height's argument checks, on a small
    file in a temporary data directory (no NGA download needed)."""

    @pytest.fixture
    def data_dir(self, tmp_path, monkeypatch):
        from pytcl.gravity import egm

        monkeypatch.setenv("PYTCL_DATA_DIR", str(tmp_path))
        egm._load_zeta_cached.cache_clear()
        yield tmp_path
        egm._load_zeta_cached.cache_clear()

    def test_reads_ngas_format(self, data_dir):
        from pytcl.gravity.egm import load_egm_zeta_to_n_coefficients

        (data_dir / "corrcoef").write_text(
            "0 0 1.5D+00 0.0\n\n1 0 -2.0 0.0\n1 1 0.25 -0.5\n2 0 9.0 0.0\n"
        )
        C, S = load_egm_zeta_to_n_coefficients("EGM96", n_max=1)
        np.testing.assert_array_equal(C, [[1.5, 0.0], [-2.0, 0.25]])
        np.testing.assert_array_equal(S, [[0.0, 0.0], [0.0, -0.5]])
        # A file shorter than the requested degree leaves the rest zero.
        C5, _ = load_egm_zeta_to_n_coefficients("EGM96", n_max=5)
        assert C5.shape == (6, 6)
        assert C5[2, 0] == 9.0 and not C5[3:].any()

    def test_missing_file_raises(self, data_dir):
        from pytcl.gravity.egm import load_egm_zeta_to_n_coefficients

        with pytest.raises(FileNotFoundError, match="Zeta-to-N_to2160_egm2008"):
            load_egm_zeta_to_n_coefficients("EGM2008")

    def test_unknown_model_raises(self, data_dir):
        from pytcl.gravity.egm import load_egm_zeta_to_n_coefficients

        with pytest.raises(ValueError, match="Unknown model"):
            load_egm_zeta_to_n_coefficients("EGM84")

    def test_custom_coefficients_need_zeta_to_n(self):
        coef = create_test_coefficients(n_max=6)
        with pytest.raises(ValueError, match="pass zeta_to_n"):
            geoid_height(0.3, 0.2, coefficients=coef)

    def test_tide_system_checked(self):
        coef = create_test_coefficients(n_max=6)
        with pytest.raises(ValueError, match="tide_system"):
            geoid_height(
                0.3, 0.2, coefficients=coef, zeta_to_n=_no_zeta(coef), tide_system=3
            )

    @pytest.mark.parametrize("tide_system", [1, 2])
    def test_tide_conversions(self, tide_system):
        """(1 + k) or k times (9.9 - 29.6 sin^2(lat)) cm, k = 0.3."""
        coef = create_test_coefficients(n_max=6)
        lat = np.radians(40.0)
        zeros = _no_zeta(coef)
        free = geoid_height(lat, 0.2, coefficients=coef, zeta_to_n=zeros)
        other = geoid_height(
            lat, 0.2, coefficients=coef, zeta_to_n=zeros, tide_system=tide_system
        )
        k = 0.3 + (1.0 if tide_system == 1 else 0.0)
        expected = k * (9.9 - 29.6 * np.sin(lat) ** 2) * 1e-2
        assert other - free == pytest.approx(expected, rel=0, abs=1e-12)

    def test_truncation_matches_truncated_coefficients(self):
        coef = create_test_coefficients(n_max=10)
        small = create_test_coefficients(n_max=6)
        zeros = (np.zeros((7, 7)), np.zeros((7, 7)))
        a = geoid_height(0.4, 1.1, coefficients=coef, n_max=6, zeta_to_n=zeros)
        b = geoid_height(0.4, 1.1, coefficients=small, zeta_to_n=zeros)
        assert a == b

    def test_model_from_file_needs_coefficients_file(self, data_dir):
        with pytest.raises(FileNotFoundError):
            geoid_height(0.4, 1.1, model="EGM2008")

    @pytest.mark.parametrize(
        "func", [gravity_disturbance, gravity_anomaly, deflection_of_vertical]
    )
    def test_gravity_functions_load_the_model_file(self, data_dir, func):
        with pytest.raises(FileNotFoundError):
            func(0.4, 1.1, model="EGM2008")

    def test_file_model_coefficients_load_zeta_to_n(self, data_dir):
        """Coefficients named EGM2008 load the zeta-to-N file by default."""
        test = create_test_coefficients(n_max=6)
        coef = EGMCoefficients(test.C, test.S, test.GM, test.R, 6, "EGM2008")
        with pytest.raises(FileNotFoundError, match="Zeta-to-N"):
            geoid_height(0.4, 1.1, coefficients=coef)

    def test_nga_approx_swaps_the_zero_degree_term(self):
        """NGA's -0.41 m against the W0-derived term; the difference is
        closed-form (tests/validation/_normal_field.py)."""
        from tests.validation._normal_field import (
            GEOID_A,
            GEOID_F,
            WGS84_GM,
            normal_gravity,
            surface_potential,
        )

        coef = create_test_coefficients(n_max=6)
        zeros = _no_zeta(coef)
        lat = np.radians(35.0)
        default = geoid_height(lat, 0.7, coefficients=coef, zeta_to_n=zeros)
        nga = geoid_height(
            lat, 0.7, coefficients=coef, zeta_to_n=zeros, use_nga_approx=True
        )
        r = float(np.linalg.norm(geodetic2ecef(lat, 0.7, 0.0)))
        gamma = float(normal_gravity(lat))
        c00 = 1.0 - WGS84_GM / coef.GM
        w0_u0 = float(surface_potential(GEOID_A, GEOID_F) - surface_potential())
        # NGA mode drops the synthesized C00 term and adds -0.41 m; the
        # default keeps C00 and subtracts (W0 - U0) / gamma.
        expected = -0.41 - c00 * coef.GM / (gamma * r) + w0_u0 / gamma
        # Measured 5.6e-9 m: float rounding of 1 - GM_e / GM and of W0 - U0
        # (a difference of two 6.3e7 m^2/s^2 potentials).
        assert nga - default == pytest.approx(expected, rel=0, abs=2e-8)

    def test_egm96_zeta_to_n_is_in_centimeters(self):
        test = create_test_coefficients(n_max=6)
        coef96 = EGMCoefficients(test.C, test.S, test.GM, test.R, 6, "EGM96_TEST")
        coef08 = EGMCoefficients(test.C, test.S, test.GM, test.R, 6, "EGM2008_TEST")
        zeros = _no_zeta(test)
        one = (np.zeros((7, 7)), np.zeros((7, 7)))
        one[0][0, 0] = 1.0
        for coef, scale in ((coef96, 0.01), (coef08, 1.0)):
            base = geoid_height(0.4, 1.1, coefficients=coef, zeta_to_n=zeros)
            plus = geoid_height(0.4, 1.1, coefficients=coef, zeta_to_n=one)
            # plus - base cancels two -65 m heights (ulp 1.4e-14); measured 5.1e-15.
            assert plus - base == pytest.approx(scale, rel=1e-12, abs=3e-14)
