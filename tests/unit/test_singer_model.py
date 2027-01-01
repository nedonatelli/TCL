"""
Tests for Singer discrete-time acceleration model.

Tests cover:
- 1D, 2D, 3D Singer transition matrices
- State propagation behavior
"""

import numpy as np
import pytest

from pytcl.dynamic_models.discrete_time.singer import (
    f_singer,
    f_singer_2d,
    f_singer_3d,
)
from pytcl.dynamic_models.process_noise.singer import q_singer


class TestSingerModel:
    """Tests for Singer acceleration model."""

    def test_f_singer_1d(self):
        """Test 1D Singer model."""
        T = 1.0
        tau = 10.0
        F = f_singer(T, tau)

        assert F.shape == (3, 3)
        assert F[0, 0] == 1.0
        assert F[0, 1] == T
        assert F[1, 0] == 0.0
        assert F[1, 1] == 1.0

        alpha = np.exp(-T / tau)
        assert np.isclose(F[2, 2], alpha)

    def test_f_singer_2d(self):
        """Test 2D Singer model."""
        T = 0.5
        tau = 5.0
        F = f_singer_2d(T, tau)
        F_expected = f_singer(T, tau, num_dims=2)

        assert F.shape == (6, 6)
        assert np.allclose(F, F_expected)
        assert np.allclose(F[:3, :3], F[3:6, 3:6])
        assert np.allclose(F[:3, 3:6], 0)
        assert np.allclose(F[3:6, :3], 0)

    def test_f_singer_3d(self):
        """Test 3D Singer model."""
        T = 0.1
        tau = 20.0
        F = f_singer_3d(T, tau)
        F_expected = f_singer(T, tau, num_dims=3)

        assert F.shape == (9, 9)
        assert np.allclose(F, F_expected)

    def test_f_singer_state_propagation(self):
        """Test state propagation with Singer model."""
        T = 0.1
        tau = 5.0
        F = f_singer(T, tau)

        x = np.array([0.0, 10.0, 2.0])
        x_next = F @ x

        expected_pos_approx = x[0] + x[1] * T + 0.5 * x[2] * T**2
        assert x_next[0] > x[0]
        assert np.isclose(x_next[0], expected_pos_approx, atol=0.1)

        expected_vel_approx = x[1] + x[2] * T
        assert np.isclose(x_next[1], expected_vel_approx, atol=0.5)

        assert abs(x_next[2]) < abs(x[2])


RTOL = 1e-14


class TestSingerSmallBetaAccuracy:
    """F and Q against 120-digit mpmath across beta = T/tau in [1e-10, 10].

    The closed forms cancel catastrophically as beta -> 0: Q[1, 2] was off
    by 11% and F[0, 2] by 122% at beta = 1e-8. Oracle: the same closed
    forms (Van Loan integrals of the Singer model) evaluated in mpmath at
    120 digits, which absorbs the cancellation; one point is cross-checked
    against direct quadrature of the Van Loan integrand.
    """

    @staticmethod
    def _exact(T, tau, sigma_m):
        import mpmath as mp

        with mp.workdps(120):
            T, tau = mp.mpf(T), mp.mpf(tau)
            b = T / tau
            a = mp.exp(-b)
            qc = 2 * mp.mpf(sigma_m) ** 2 / tau
            q = mp.matrix(3, 3)
            q[0, 0] = (
                qc
                * tau**5
                / 2
                * (1 - a**2 + 2 * b + 2 * b**3 / 3 - 2 * b**2 - 4 * b * a)
            )
            q[0, 1] = qc * tau**4 / 2 * (a**2 + 1 - 2 * a + 2 * b * a - 2 * b + b**2)
            q[0, 2] = qc * tau**3 / 2 * (1 - a**2 - 2 * b * a)
            q[1, 1] = qc * tau**3 / 2 * (4 * a - a**2 - 3 + 2 * b)
            q[1, 2] = qc * tau**2 / 2 * (1 - a) ** 2
            q[2, 2] = qc * tau / 2 * (1 - a**2)
            for i in range(3):
                for j in range(i):
                    q[i, j] = q[j, i]
            col = [tau**2 * (b - 1 + a), tau * (1 - a), a]
            return (
                np.array(q.tolist(), dtype=float),
                np.array([float(c) for c in col]),
            )

    def test_closed_form_oracle_matches_quadrature(self):
        import mpmath as mp

        T, tau = 1e-3, 10.0
        Q_ref, _ = self._exact(T, tau, 1.0)
        with mp.workdps(40):
            tau_m = mp.mpf(tau)

            def phi(t):
                a = mp.exp(-t / tau_m)
                return [tau_m**2 * (t / tau_m - 1 + a), tau_m * (1 - a), a]

            qc = 2 / tau_m
            for i in range(3):
                for j in range(3):
                    v = qc * mp.quad(lambda t, i=i, j=j: phi(t)[i] * phi(t)[j], [0, T])
                    assert float(v) == pytest.approx(Q_ref[i, j], rel=1e-14, abs=0)

    @pytest.mark.independent_oracle
    @pytest.mark.parametrize("beta", np.logspace(-10, 1, 45))
    def test_relative_accuracy(self, beta):
        """Reference: mpmath closed forms; inputs: small beta*T where the double-precision formula cancels."""
        tau = 7.0
        T = beta * tau
        Q_ref, col_ref = self._exact(T, tau, 1.3)
        Q = q_singer(T, tau, 1.3)
        F = f_singer(T, tau)
        np.testing.assert_allclose(Q, Q_ref, rtol=RTOL, atol=0)
        np.testing.assert_allclose(F[:, 2], col_ref, rtol=RTOL, atol=0)
