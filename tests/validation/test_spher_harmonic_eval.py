"""``spher_harmonic_eval`` and its Legendre/Helmholtz helpers.

REFERENCE: 26 MATLAB ``spherHarmonicEval`` calls (225 points) captured from
the ``.m`` file, covering real and complex coefficients, both system types,
spherical and Cartesian derivatives, all three algorithms, the terrain form
and the EGM2008 defaults (``scripts/matlab_capture/
capture_spher_harmonic_eval.m``).

Independent of MATLAB: Legendre's and Pines' methods share no code below the
coefficient loop, so their agreement away from the poles checks both; finite
differences check the gradient and Hessian; ``scipy.special.lpmv`` checks
the Legendre ratios and Helmholtz polynomials; a degree-1 sectoral field has a closed-form east
component, including at the poles.
"""

from math import factorial
from pathlib import Path

import numpy as np
import pytest
from scipy.special import lpmv

from pytcl.gravity import gravity_acceleration
from pytcl.gravity.clenshaw import clenshaw_gravity
from pytcl.gravity.spherical_harmonics import (
    na_legendre_cos_rat,
    norm_helmholtz,
    spher_harmonic_eval,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "matlab"


def _load_matlab():
    co = np.loadtxt(FIXTURES / "spher_harmonic_eval_coeffs.csv", delimiter=",")
    rows = np.loadtxt(FIXTURES / "spher_harmonic_eval.csv", delimiter=",")
    M = int(co[:, 1].max())
    sets = {}
    for s in (1, 2):
        C = np.zeros((M + 1, M + 1), complex)
        S = np.zeros((M + 1, M + 1), complex)
        for r in co[co[:, 0] == s]:
            n, m = int(r[1]), int(r[2])
            C[n, m] = r[3] + 1j * r[4]
            S[n, m] = r[5] + 1j * r[6]
        sets[s] = (C.real.copy(), S.real.copy()) if s == 1 else (C, S)
    cases = [rows[rows[:, 0] == k] for k in np.unique(rows[:, 0])]
    return sets, cases


_SETS, _CASES = _load_matlab()


def _random_field(M, seed, scale=1e-3):
    rng = np.random.default_rng(seed)
    C = np.tril(rng.standard_normal((M + 1, M + 1))) * scale
    S = np.tril(rng.standard_normal((M + 1, M + 1))) * scale
    C[0, 0] = 1.0
    S[:, 0] = 0.0
    return C, S


@pytest.mark.matlab_validated
class TestMatchesMatlab:
    @pytest.mark.parametrize("rows", _CASES, ids=lambda R: f"case{int(R[0, 0])}")
    def test_case(self, rows):
        coeff_set, n_rows, ac_given = int(rows[0, 1]), int(rows[0, 2]), rows[0, 3]
        a, c = rows[0, 4], rows[0, 5]
        system_type, spher_derivs, algorithm = (
            int(rows[0, 6]),
            bool(rows[0, 7]),
            int(rows[0, 8]),
        )
        pts = rows[:, 9:12].T
        if n_rows == 2:
            pts = pts[1:]
        kwargs = {"a": a, "c": c} if ac_given else {}
        V, grad, hess = spher_harmonic_eval(
            *_SETS[coeff_set],
            pts,
            system_type=system_type,
            spher_derivs=spher_derivs,
            algorithm=algorithm,
            **kwargs,
        )
        ref = rows[:, 12:25] + 1j * rows[:, 25:38]
        got = np.column_stack([V, grad.T, hess.transpose(2, 1, 0).reshape(len(V), 9)])
        # Each block against its own scale: V dwarfs the Hessian at
        # Earth-scale ranges.
        for block in (slice(0, 1), slice(1, 4), slice(4, 13)):
            scale = np.abs(ref[:, block]).max(axis=1, keepdims=True)
            err = np.abs(got[:, block] - ref[:, block]) / scale
            assert err.max() < 3e-14

    def test_real_coefficients_give_real_outputs(self):
        V, grad, hess = spher_harmonic_eval(*_SETS[1], [1.3, 0.2, 0.4], 1.2, 2.5)
        assert V.dtype == grad.dtype == hess.dtype == np.float64


class TestLegendreAgreesWithPines:
    """Two methods with no shared summation code, away from the poles."""

    @pytest.mark.parametrize("system_type", [0, 2])
    @pytest.mark.parametrize("spher_derivs", [False, True])
    @pytest.mark.parametrize("el", [-1.2, -0.3, 0.0, 0.5, 1.4])
    def test_agree(self, system_type, spher_derivs, el):
        C, S = _random_field(15, seed=7)
        angle = el if system_type == 0 else np.pi / 2 - el
        pt = [1.4, 0.9, angle]
        leg = spher_harmonic_eval(
            C, S, pt, 1.0, 1.0, system_type, spher_derivs, algorithm=1
        )
        pin = spher_harmonic_eval(
            C, S, pt, 1.0, 1.0, system_type, spher_derivs, algorithm=2
        )
        for x, y in zip(leg, pin, strict=True):
            assert np.abs(x - y).max() <= 5e-15 * np.abs(x).max()


def _pbar(M, x):
    """Geodesy-normalized Pbar_nm(x) from scipy, Condon-Shortley phase removed.

    Not pytcl's ``associated_legendre``: its cache rounds x to 12 decimals.
    """
    out = np.zeros((M + 1, M + 1))
    for n in range(M + 1):
        for m in range(n + 1):
            k = 1 if m == 0 else 2
            norm = np.sqrt(k * (2 * n + 1) * factorial(n - m) / factorial(n + m))
            out[n, m] = (-1) ** m * lpmv(m, n, x) * norm
    return out


def _cart2sph(x):
    r = np.linalg.norm(x)
    return np.array([r, np.arctan2(x[1], x[0]), np.arcsin(x[2] / r)])


class TestFiniteDifferences:
    @pytest.mark.parametrize("el", [0.4, -1.0, np.radians(89.5), np.radians(-89.95)])
    def test_cartesian(self, el):
        C, S = _random_field(12, seed=1)
        x0 = 1.3 * np.array(
            [np.cos(0.7) * np.cos(el), np.sin(0.7) * np.cos(el), np.sin(el)]
        )
        V, g, H = spher_harmonic_eval(C, S, _cart2sph(x0), 1.0, 1.0)
        h = 1e-6
        g_fd = np.zeros(3)
        H_fd = np.zeros((3, 3))
        for i in range(3):
            e = np.zeros(3)
            e[i] = h
            Vp, gp, _ = spher_harmonic_eval(C, S, _cart2sph(x0 + e), 1.0, 1.0)
            Vm, gm, _ = spher_harmonic_eval(C, S, _cart2sph(x0 - e), 1.0, 1.0)
            g_fd[i] = (Vp[0] - Vm[0]) / (2 * h)
            H_fd[:, i] = (gp[:, 0] - gm[:, 0]) / (2 * h)
        assert np.abs(g_fd - g[:, 0]).max() < 1e-8 * np.abs(g).max()
        assert np.abs(H_fd - H[:, :, 0]).max() < 1e-7 * np.abs(H).max()
        assert np.allclose(
            H[:, :, 0], H[:, :, 0].T, rtol=0, atol=1e-14 * np.abs(H).max()
        )

    @pytest.mark.parametrize("system_type", [0, 2])
    def test_spherical(self, system_type):
        C, S = _random_field(12, seed=2)
        p0 = np.array([1.3, 0.7, 0.4])
        V, g, H = spher_harmonic_eval(C, S, p0, 1.0, 1.0, system_type, True)
        h = 1e-6
        g_fd = np.zeros(3)
        H_fd = np.zeros((3, 3))
        for i in range(3):
            e = np.zeros(3)
            e[i] = h
            Vp, gp, _ = spher_harmonic_eval(C, S, p0 + e, 1.0, 1.0, system_type, True)
            Vm, gm, _ = spher_harmonic_eval(C, S, p0 - e, 1.0, 1.0, system_type, True)
            g_fd[i] = (Vp[0] - Vm[0]) / (2 * h)
            H_fd[:, i] = (gp[:, 0] - gm[:, 0]) / (2 * h)
        assert np.abs(g_fd - g[:, 0]).max() < 1e-8 * np.abs(g).max()
        assert np.abs(H_fd - H[:, :, 0]).max() < 1e-7 * np.abs(H).max()


class TestPointMass:
    def test_potential_gradient_hessian(self):
        C = np.zeros((4, 4))
        C[0, 0] = 1.0
        S = np.zeros((4, 4))
        x = np.array([0.6, -1.1, 0.8])
        V, g, H = spher_harmonic_eval(C, S, _cart2sph(x), a=1.0, c=3.0)
        r = np.linalg.norm(x)
        assert V[0] == pytest.approx(3.0 / r, rel=1e-15, abs=0)
        assert np.allclose(g[:, 0], -3.0 * x / r**3, rtol=1e-14, atol=0)
        H_ref = 3.0 * (3 * np.outer(x, x) / r**5 - np.eye(3) / r**3)
        assert np.allclose(H[:, :, 0], H_ref, rtol=1e-13, atol=1e-15)


class TestBatchReuse:
    def test_batch_equals_single_calls(self):
        """The per-order sums reused along a longitude sweep change nothing."""
        C, S = _random_field(10, seed=4)
        pts = np.array(
            [
                [1.2, 1.2, 1.2, 1.5, 1.5, 1.2],
                [0.1, 1.7, -2.0, -2.0, 0.4, 0.1],
                [0.3, 0.3, 0.3, 0.3, 1.56, 1.56],
            ]
        )
        batch = spher_harmonic_eval(C, S, pts, 1.0, 1.0)
        for k in range(pts.shape[1]):
            single = spher_harmonic_eval(C, S, pts[:, k], 1.0, 1.0)
            for b, s in zip(batch, single, strict=True):
                assert np.allclose(b[..., k], s[..., 0], rtol=1e-15, atol=0)


class TestValidation:
    def test_degree_below_three(self):
        with pytest.raises(ValueError, match="at least degree 3"):
            spher_harmonic_eval(np.ones((3, 3)), np.zeros((3, 3)), [1.0, 0.0, 0.0])

    def test_system_type(self):
        with pytest.raises(ValueError, match="system_type"):
            spher_harmonic_eval(
                np.ones((4, 4)), np.zeros((4, 4)), [1.0, 0, 0], system_type=1
            )

    def test_algorithm(self):
        with pytest.raises(ValueError, match="algorithm"):
            spher_harmonic_eval(
                np.ones((4, 4)), np.zeros((4, 4)), [1.0, 0, 0], algorithm=3
            )

    def test_point_rows(self):
        with pytest.raises(ValueError, match="point length"):
            spher_harmonic_eval(np.ones((4, 4)), np.zeros((4, 4)), [1.0, 0, 0, 0])

    def test_helpers_reject_negative_degree(self):
        with pytest.raises(ValueError, match=r"M must be >= 0\."):
            na_legendre_cos_rat(0.3, -1, 1.0)
        with pytest.raises(ValueError, match=r"M must be >= 0\."):
            norm_helmholtz(0.3, -1)

    def test_helpers_at_degree_zero(self):
        """Pbar_00 = Hbar_00 = 1, scaled; every derivative is 0."""
        P, dP, d2P = na_legendre_cos_rat(0.7, 0, 1e-3)
        assert P.tolist() == [[1e-3]]
        assert dP.tolist() == d2P.tolist() == [[0.0]]
        H, dH, d2H, d3H = norm_helmholtz(0.4, 0, 2.0)
        assert H.tolist() == [[2.0]]
        assert dH.tolist() == d2H.tolist() == d3H.tolist() == [[0.0]]


class TestLegendreRatios:
    @pytest.mark.independent_oracle
    @pytest.mark.parametrize("theta", [0.2, 1.0, 2.5])
    def test_against_scipy(self, theta):
        """Reference: scipy.special.lpmv; inputs: every order at u in {-0.7, 0.1, 0.95} and theta in {0.2, 1.0, 2.5}."""
        M = 12
        P, dP, d2P = na_legendre_cos_rat(theta, M, 1e-5)
        u = np.sin(theta)
        ref = _pbar(M, np.cos(theta))
        m = np.arange(M + 1)
        assert np.allclose(P * 1e5 * u**m, ref, rtol=1e-13, atol=1e-15)

    def test_derivatives_by_finite_differences(self):
        M, theta, h = 10, 0.9, 1e-6
        m = np.arange(M + 1)

        def full(t):
            P, dP, _ = na_legendre_cos_rat(t, M, 1.0)
            return P * np.sin(t) ** m, dP * np.sin(t) ** m

        P0, dP0, d2P0 = na_legendre_cos_rat(theta, M, 1.0)
        u_m = np.sin(theta) ** m
        Pp, dPp = full(theta + h)
        Pm, dPm = full(theta - h)
        assert np.allclose((Pp - Pm) / (2 * h), dP0 * u_m, atol=1e-8)
        assert np.allclose((dPp - dPm) / (2 * h), d2P0 * u_m, atol=1e-7)


class TestHelmholtz:
    @pytest.mark.independent_oracle
    @pytest.mark.parametrize("u", [-0.7, 0.1, 0.95])
    def test_relation_to_legendre(self, u):
        """Pbar_nm(u) = (1 - u^2)^(m/2) Hbar^m_n(u).

        Reference: scipy.special.lpmv; inputs: every order at u in {-0.7, 0.1, 0.95} and theta in {0.2, 1.0, 2.5}.
        """
        M = 10
        H = norm_helmholtz(u, M)[0]
        m = np.arange(M + 1)
        ref = _pbar(M, u)
        assert np.allclose(H * (1 - u * u) ** (m / 2), ref, rtol=1e-13, atol=1e-15)

    def test_derivatives_by_finite_differences(self):
        M, u, h = 9, 0.35, 1e-6
        out = norm_helmholtz(u, M, 2.0)
        plus = norm_helmholtz(u + h, M, 2.0)
        minus = norm_helmholtz(u - h, M, 2.0)
        for k in range(3):
            fd = (plus[k] - minus[k]) / (2 * h)
            assert np.allclose(fd, out[k + 1], atol=1e-6 * np.abs(out[k + 1]).max())


class TestGravityAccelerationEast:
    GM = 3.986004415e14
    R = 6378136.3

    @staticmethod
    def _true_point(lat, lon, h):
        a, f = 6378137.0, 1.0 / 298.257223563
        e2 = f * (2.0 - f)
        n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        return np.array(
            [
                (n + h) * np.cos(lat) * np.cos(lon),
                (n + h) * np.cos(lat) * np.sin(lon),
                (n * (1.0 - e2) + h) * np.sin(lat),
            ]
        )

    @pytest.mark.parametrize("lat_deg", [-90.0, -40.0, 0.0, 65.0, 90.0])
    @pytest.mark.parametrize("lon_deg", [0.0, 70.0, 200.0])
    def test_degree_one_sectoral_closed_form(self, lat_deg, lon_deg):
        """V = GM R sqrt(3) C11 x / r^3 has gradient
        k (e_x - 3 x p / r^2) / r^3; resolved on the local geodetic frame,
        including at the poles."""
        C = np.zeros((2, 2))
        S = np.zeros((2, 2))
        C[1, 1] = 1e-3
        lat, lon = np.radians(lat_deg), np.radians(lon_deg)
        p = self._true_point(lat, lon, 500.0)
        r = float(np.linalg.norm(p))
        k = self.GM * self.R * np.sqrt(3.0) * 1e-3
        grad = k * (np.array([1.0, 0.0, 0.0]) - 3.0 * p[0] * p / r**2) / r**3
        east = -np.sin(lon) * grad[0] + np.cos(lon) * grad[1]
        north = (
            -np.sin(lat) * (np.cos(lon) * grad[0] + np.sin(lon) * grad[1])
            + np.cos(lat) * grad[2]
        )
        _, g_north, g_east = gravity_acceleration(
            lat, lon, 500.0, C, S, self.R, self.GM
        )
        scale = k / r**3
        assert g_east == pytest.approx(east, abs=1e-14 * scale)
        assert g_north == pytest.approx(north, abs=1e-14 * scale)

    def test_matches_clenshaw(self):
        C, S = _random_field(20, seed=3, scale=1e-6)
        worst = 0.0
        for lat in np.radians([-80.0, -10.0, 0.0, 60.0, 87.0]):
            for lon in np.radians([-170.0, 45.0, 200.0]):
                _, _, east = gravity_acceleration(lat, lon, 1e3, C, S, self.R, self.GM)
                p = self._true_point(lat, lon, 1e3)
                r = float(np.linalg.norm(p))
                lat_gc = float(np.arctan2(p[2], np.hypot(p[0], p[1])))
                ref = clenshaw_gravity(lat_gc, lon, r, C, S, self.R, self.GM)[2]
                worst = max(worst, abs(east - ref))
        assert worst < 1e-14
