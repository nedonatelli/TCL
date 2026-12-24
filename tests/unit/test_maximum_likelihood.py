"""Tests for maximum likelihood estimation module."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pytcl.static_estimation import (
    aic,
    aicc,
    bic,
    cramer_rao_bound,
    cramer_rao_bound_biased,
    efficiency,
    fisher_information_gaussian,
    fisher_information_numerical,
    mle_gaussian,
    mle_newton_raphson,
    mle_scoring,
)


class TestFisherInformation:
    """Tests for Fisher information computation."""

    def test_numerical_gaussian(self):
        """Fisher info for Gaussian mean estimation."""
        # For N(mu, sigma^2), I(mu) = n/sigma^2
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sigma = 1.0

        def log_lik(theta):
            return -0.5 * np.sum((data - theta[0]) ** 2) / sigma**2

        F = fisher_information_numerical(log_lik, np.array([3.0]))

        # Expected: n/sigma^2 = 5
        assert_allclose(F[0, 0], 5.0, rtol=0.1)

    def test_gaussian_linear_model(self):
        """Fisher info for linear Gaussian model."""
        H = np.array([[1, 0], [0, 1], [1, 1]])
        R = np.eye(3) * 0.5

        F = fisher_information_gaussian(H, R)

        # F = H^T R^{-1} H
        expected = H.T @ np.linalg.inv(R) @ H
        assert_allclose(F, expected)

    def test_fisher_positive_definite(self):
        """Fisher info should be positive semi-definite."""
        H = np.random.randn(5, 3)
        R = np.eye(5)

        F = fisher_information_gaussian(H, R)

        eigenvalues = np.linalg.eigvalsh(F)
        assert np.all(eigenvalues >= -1e-10)


class TestCramerRaoBound:
    """Tests for Cramer-Rao bound."""

    def test_basic_crb(self):
        """Basic CRB computation."""
        F = np.array([[10, 0], [0, 5]])

        result = cramer_rao_bound(F)

        assert_allclose(result.variances, [0.1, 0.2])
        assert_allclose(result.std_bounds, [np.sqrt(0.1), np.sqrt(0.2)])

    def test_crb_matrix_inverse(self):
        """CRB is inverse of Fisher info."""
        F = np.array([[4, 1], [1, 2]])

        result = cramer_rao_bound(F)

        assert_allclose(result.crb_matrix, np.linalg.inv(F))

    def test_efficiency_computation(self):
        """Efficiency relative to CRB."""
        var_est = np.array([0.12, 0.25])
        crb_vals = np.array([0.1, 0.2])

        eff = efficiency(var_est, crb_vals)

        # Efficiency = CRB / actual variance
        assert_allclose(eff, crb_vals / var_est)
        assert np.all(eff <= 1.0)

    def test_biased_crb(self):
        """CRB for biased estimator."""
        F = np.array([[10, 0], [0, 5]])
        bias_grad = np.array([[0.1, 0], [0, 0.2]])

        crb = cramer_rao_bound_biased(F, bias_grad)

        assert crb.shape == (2, 2)


class TestMLEGaussian:
    """Tests for Gaussian MLE."""

    def test_mean_estimation(self):
        """MLE estimates mean correctly."""
        rng = np.random.default_rng(42)
        true_mean = 5.0
        data = rng.normal(true_mean, 1.0, 1000)

        result = mle_gaussian(data, estimate_variance=False)

        assert_allclose(result.theta[0], true_mean, atol=0.1)
        assert result.converged

    def test_variance_estimation(self):
        """MLE estimates variance correctly."""
        rng = np.random.default_rng(42)
        true_var = 4.0
        data = rng.normal(0, np.sqrt(true_var), 1000)

        result = mle_gaussian(data)

        assert_allclose(result.theta[1], true_var, atol=0.5)

    def test_fisher_info_returned(self):
        """MLE returns Fisher information."""
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 100)

        result = mle_gaussian(data)

        assert result.fisher_info.shape[0] == len(result.theta)


class TestMLENewtonRaphson:
    """Tests for Newton-Raphson MLE."""

    def test_convergence(self):
        """Newton-Raphson converges."""
        rng = np.random.default_rng(42)
        data = rng.normal(5.0, 1.0, 100)

        def log_lik(theta):
            return -0.5 * np.sum((data - theta[0]) ** 2)

        def score(theta):
            return np.array([np.sum(data - theta[0])])

        result = mle_newton_raphson(log_lik, score, np.array([0.0]), max_iter=50)

        assert_allclose(result.theta[0], np.mean(data), atol=0.1)

    def test_returns_covariance(self):
        """Returns covariance estimate."""
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 100)

        def log_lik(theta):
            return -0.5 * np.sum((data - theta[0]) ** 2)

        def score(theta):
            return np.array([np.sum(data - theta[0])])

        result = mle_newton_raphson(log_lik, score, np.array([0.0]))

        assert result.covariance.shape == (1, 1)
        assert result.covariance[0, 0] > 0


@pytest.mark.parametrize("fit", ["newton_raphson", "scoring"])
def test_zero_iteration_budget_returns_the_initial_estimate(fit):
    """``max_iter=0`` raised UnboundLocalError instead of returning theta_init."""
    data = np.array([1.0, 2.0, 3.0])

    def log_lik(theta):
        return -0.5 * np.sum((data - theta[0]) ** 2)

    def score(theta):
        return np.array([np.sum(data - theta[0])])

    theta0 = np.array([0.5])
    if fit == "newton_raphson":
        result = mle_newton_raphson(log_lik, score, theta0, max_iter=0)
    else:
        result = mle_scoring(
            log_lik, score, lambda t: np.array([[3.0]]), theta0, max_iter=0
        )
    assert result.n_iter == 0
    assert not result.converged
    np.testing.assert_array_equal(result.theta, theta0)


@pytest.mark.parametrize("fit", ["newton_raphson", "scoring"])
def test_negative_iteration_budget_raises(fit):
    def ll(t):
        return -float(t @ t)

    def sc(t):
        return -2.0 * t

    with pytest.raises(ValueError, match="max_iter must be non-negative"):
        if fit == "newton_raphson":
            mle_newton_raphson(ll, sc, np.zeros(1), max_iter=-1)
        else:
            mle_scoring(ll, sc, lambda t: 2.0 * np.eye(1), np.zeros(1), max_iter=-1)


def _ll(t):
    return -0.5 * (t[0] + t[1] - 1.0) ** 2


def _score(t):
    return -(t[0] + t[1] - 1.0) * np.ones(2)


def _fit_with_analytic_hessian(H):
    """Quadratic log-likelihood ``0.5 t' H t`` with its optimum at the start."""
    return mle_newton_raphson(
        lambda t: 0.5 * t @ H @ t, lambda t: H @ t, np.zeros(2), hessian=lambda t: H
    )


def test_numerical_hessian_on_an_unidentified_model_is_flagged():
    """Only ``t0 + t1`` is identified. The four-point Hessian's roundoff
    gave the flat direction an eigenvalue of 2.8e-12 (1.4e-12 of the largest),
    which v2.11.1 inverted into a variance of 1.8e11 with converged=True."""
    with pytest.warns(RuntimeWarning, match="not positive definite"):
        r = mle_newton_raphson(_ll, _score, np.zeros(2))
    assert not r.converged and np.all(np.isinf(np.diag(r.covariance)))


@pytest.mark.parametrize(
    "eps, flagged",
    [(1e-6, False), (1e-10, False), (1e-14, False), (4e-16, True), (1e-16, True)],
)
def test_analytic_near_singular_threshold(eps, flagged):
    """REFERENCE: ``inv([[1, 1], [1, 1 + e]])[0, 0] = (1 + e) / e``, with
    ``e`` the stored ``(1 + eps) - 1`` (9.992e-15 at eps = 1e-14, so
    ``1 / eps`` itself is off by 8e-4). A caller's analytic Hessian is
    trusted down to ``n * eps`` of its largest eigenvalue; at eps = 4e-16
    (stored 4.4e-16) the small eigenvalue is roundoff, which v2.11.1
    inverted because it was positive."""
    H = -np.array([[1.0, 1.0], [1.0, 1.0 + eps]])
    if flagged:
        with pytest.warns(RuntimeWarning, match="not positive definite"):
            r = _fit_with_analytic_hessian(H)
        assert not r.converged and np.all(np.isinf(np.diag(r.covariance)))
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = _fit_with_analytic_hessian(H)
        e = (1.0 + eps) - 1.0
        assert r.converged
        assert r.covariance[0, 0] == pytest.approx((1.0 + e) / e, rel=1e-6, abs=0)


def test_unidentified_model_with_a_nonzero_optimum_is_flagged():
    """Only ``t0 + t1`` is identified. The stencil's roundoff scales with
    ``abs(log_likelihood)``, here 22.8 at the optimum (residuals plus the
    normalizing constant), so the flat direction's numerical eigenvalue is
    roundoff far above any fixed ratio of the largest."""
    x = np.random.default_rng(3).normal(3.0, 1.0, 10)

    def ll(t):
        return -0.5 * np.sum((x - t[0] - t[1]) ** 2) - 10 * 0.9189385332046727

    def score(t):
        return np.sum(x - t[0] - t[1]) * np.ones(2)

    with pytest.warns(RuntimeWarning, match="not positive definite"):
        r = mle_newton_raphson(ll, score, np.array([0.4, -1.3]))
    assert not r.converged and np.all(np.isinf(np.diag(r.covariance)))


def test_identified_model_in_disparate_units_is_not_flagged():
    """REFERENCE: curvatures 1e4 and 1e-6, so the covariance is
    ``diag(1e-4, 1e6)``. A ratio test on the unscaled information (1e-10)
    called the second parameter unidentified."""

    def ll(t):
        return -0.5 * (1e4 * (t[0] - 1) ** 2 + 1e-6 * (t[1] - 2) ** 2)

    def score(t):
        return -np.array([1e4 * (t[0] - 1), 1e-6 * (t[1] - 2)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = mle_newton_raphson(ll, score, np.zeros(2))
    assert r.converged
    assert_allclose(np.diag(r.covariance), [1e-4, 1e6], rtol=1e-6, atol=0)


def test_analytic_badly_scaled_fisher_keeps_v2111_covariance():
    """A TOA-like Fisher ``D [[1, .3], [.3, 1]] D``, ``D = diag(1e9, 0.1)``
    (1 ns clock, 10 m position; condition number 1.1e20) is identified, and
    its covariance is v2.11.1's ``inv`` bit for bit."""
    from tests.validation._v2111 import shipped_module

    D = np.diag([1e9, 1e-1])
    H = -(D @ np.array([[1.0, 0.3], [0.3, 1.0]]) @ D)
    args = (lambda t: 0.5 * t @ H @ t, lambda t: H @ t, np.zeros(2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = mle_newton_raphson(*args, hessian=lambda t: H)
    old = shipped_module(
        "pytcl/static_estimation/maximum_likelihood.py"
    ).mle_newton_raphson(*args, hessian=lambda t: H)
    assert r.converged
    assert np.array_equal(r.covariance, old.covariance)
    assert r.covariance[1, 1] == pytest.approx(1e2 / 0.91, rel=1e-9, abs=0)


def _quadratic_score(t):
    return -np.array([2.0 * (t[0] - 1), 0.5 * (t[1] - 2)])


def _quadratic_ll(t):
    return -0.5 * (2.0 * (t[0] - 1) ** 2 + 0.5 * (t[1] - 2) ** 2)


@pytest.mark.parametrize(
    "ll",
    [
        lambda t: np.nan if np.array_equal(t, [1.0, 2.0]) else _quadratic_ll(t),
        lambda t: np.nan,
        lambda t: -np.inf,
    ],
    ids=["nan-at-optimum", "nan-everywhere", "minus-inf-everywhere"],
)
def test_non_finite_log_likelihood_returns_v2111_result(ll):
    """No error model exists for a non-finite log-likelihood or Fisher
    matrix; the result is v2.11.1's (it raised from the SVD of a NaN
    bound before)."""
    from tests.validation._v2111 import shipped_module

    old = shipped_module(
        "pytcl/static_estimation/maximum_likelihood.py"
    ).mle_newton_raphson
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = mle_newton_raphson(ll, _quadratic_score, np.zeros(2))
        o = old(ll, _quadratic_score, np.zeros(2))
    assert r.converged == o.converged and r.n_iter == o.n_iter
    for got, want in [
        (r.theta, o.theta),
        (r.fisher_info, o.fisher_info),
        (r.covariance, o.covariance),
        (r.log_likelihood, o.log_likelihood),
    ]:
        assert np.array_equal(got, want, equal_nan=True)


class TestMLEScoring:
    """Tests for Fisher scoring MLE."""

    def test_convergence(self):
        """Fisher scoring converges."""
        rng = np.random.default_rng(42)
        data = rng.normal(3.0, 1.0, 100)

        def log_lik(theta):
            return -0.5 * np.sum((data - theta[0]) ** 2)

        def score(theta):
            return np.array([np.sum(data - theta[0])])

        def fisher(theta):
            return np.array([[len(data)]])

        result = mle_scoring(log_lik, score, fisher, np.array([0.0]))

        assert_allclose(result.theta[0], np.mean(data), atol=0.1)


class TestInformationCriteria:
    """Tests for information criteria."""

    def test_aic_formula(self):
        """AIC follows correct formula."""
        log_lik = -100.0
        k = 3

        result = aic(log_lik, k)

        assert_allclose(result, -2 * log_lik + 2 * k)

    def test_bic_formula(self):
        """BIC follows correct formula."""
        log_lik = -100.0
        k = 3
        n = 50

        result = bic(log_lik, k, n)

        assert_allclose(result, -2 * log_lik + k * np.log(n))

    def test_aicc_correction(self):
        """AICc adds small-sample correction."""
        log_lik = -100.0
        k = 3
        n = 50

        aic_val = aic(log_lik, k)
        aicc_val = aicc(log_lik, k, n)

        # AICc should be larger than AIC
        assert aicc_val > aic_val

    def test_aicc_small_sample(self):
        """AICc handles edge cases."""
        # When n - k - 1 <= 0, should return inf
        result = aicc(-100.0, 10, 10)
        assert result == np.inf

    def test_model_selection(self):
        """Lower AIC/BIC indicates better model."""
        # Better model has higher log-likelihood
        aic1 = aic(-100.0, 2)  # Good model
        aic2 = aic(-150.0, 2)  # Worse model

        assert aic1 < aic2  # Lower is better


def test_nan_noise_bound_is_rejected():
    from pytcl.static_estimation.maximum_likelihood import _covariance_from_information

    with pytest.raises(ValueError, match="noise_bound is NaN"):
        _covariance_from_information(np.eye(2), 1e-12, noise_bound=np.nan)
