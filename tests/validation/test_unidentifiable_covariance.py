"""One convention for a covariance whose information matrix is singular.

When a point estimate exists but the information is singular in some
directions, the estimate is returned with ``inf`` variance on the
unidentified parameters, NaN on their cross terms, the identified block
intact, and a ``RuntimeWarning``. v2.11.1 returned a finite pseudo-inverse
from ``mle_scoring`` and ``cramer_rao_bound`` (0.25 on every entry of the
model below). Where no point estimate exists, ``total_least_squares``
raises for an infeasible rank. ``range_only_static_loc_est_np`` with
coplanar sensors, a geometry outside MATLAB's domain, returns MATLAB's
in-plane estimate with a ``RuntimeWarning`` that it is not a valid
location, and raises if covariances are requested.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pytcl.static_estimation import (
    cramer_rao_bound,
    mle_scoring,
    range_only_static_loc_est_np,
    total_least_squares,
)
from tests.validation._v2111 import shipped_module

# ll = -0.5 (t0 + t1 - 1)^2 identifies t0 + t1 only.
FLAT_FISHER = np.ones((2, 2))

# Receiver and transmitters all on the plane z = 0, outside MATLAB's domain.
RX = np.array([100.0, 200.0, 0.0])
TX = np.array(
    [
        [0.0, 8e3, -6e3, 2e3, -3e3],
        [0.0, 1e3, 5e3, -7e3, 2e3],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)
TARGET = np.array([4e3, -2e3, 0.0])
R_COV = np.diag([9.0, 25.0, 4.0, 1.0, 16.0])
R_BI = np.linalg.norm(TARGET[:, None] - TX, axis=0) + np.linalg.norm(TARGET - RX)


def _assert_unidentified(cov, unidentified):
    unidentified = np.asarray(unidentified)
    identified = ~unidentified
    assert np.all(np.isposinf(np.diag(cov)[unidentified]))
    cross = cov[np.ix_(unidentified, unidentified)]
    assert np.all(np.isnan(cross[~np.eye(len(cross), dtype=bool)]))
    assert np.all(np.isnan(cov[np.ix_(unidentified, identified)]))
    assert np.all(np.isnan(cov[np.ix_(identified, unidentified)]))
    assert np.all(np.isfinite(cov[np.ix_(identified, identified)]))


class TestMleScoring:
    @staticmethod
    def _run():
        return mle_scoring(
            lambda t: -0.5 * (t[0] + t[1] - 1.0) ** 2,
            lambda t: -(t[0] + t[1] - 1.0) * np.ones(2),
            lambda t: FLAT_FISHER,
            np.zeros(2),
        )

    def test_unidentified_model_has_infinite_variance_and_warns(self):
        with pytest.warns(RuntimeWarning, match="mle_scoring"):
            res = self._run()
        assert res.theta[0] + res.theta[1] == pytest.approx(1.0, rel=1e-15, abs=0)
        assert not res.converged
        _assert_unidentified(res.covariance, [True, True])

    def test_v2111_returned_a_finite_pseudo_inverse(self):
        old = shipped_module("pytcl/static_estimation/maximum_likelihood.py")
        res = old.mle_scoring(
            lambda t: -0.5 * (t[0] + t[1] - 1.0) ** 2,
            lambda t: -(t[0] + t[1] - 1.0) * np.ones(2),
            lambda t: FLAT_FISHER,
            np.zeros(2),
        )
        np.testing.assert_allclose(res.covariance, np.full((2, 2), 0.25), rtol=1e-12)


class TestCramerRaoBound:
    def test_unidentified_model_has_infinite_variance_and_warns(self):
        with pytest.warns(RuntimeWarning, match="cramer_rao_bound"):
            res = cramer_rao_bound(FLAT_FISHER)
        _assert_unidentified(res.crb_matrix, [True, True])
        assert np.all(np.isposinf(res.variances))
        assert np.all(np.isposinf(res.std_bounds))

    def test_identified_block_is_intact(self):
        F = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
        with pytest.warns(RuntimeWarning, match="cramer_rao_bound"):
            res = cramer_rao_bound(F)
        _assert_unidentified(res.crb_matrix, [False, True, True])
        assert res.variances[0] == 0.5

    def test_identified_model_keeps_v2111_bits(self):
        old = shipped_module("pytcl/static_estimation/maximum_likelihood.py")
        F = np.array([[4.0, 1.0, 0.5], [1.0, 2.0, 0.3], [0.5, 0.3, 3.0]])
        np.testing.assert_array_equal(
            cramer_rao_bound(F).crb_matrix, old.cramer_rao_bound(F).crb_matrix
        )


_COPLANAR_WARNING = "coplanar.*mirror image.*not a valid target location"


class TestRangeOnlyCoplanar:
    """MATLAB returns its in-plane pseudo-inverse estimate for coplanar
    sensors; so does the port, with a warning saying what it is. v2.12
    raised; v2.11.1 returned the same estimate silently."""

    @pytest.mark.parametrize("height", [0.0, 3e3], ids=["in_plane", "off_plane"])
    @pytest.mark.parametrize("method", [0, 1])
    def test_warns_and_returns_the_v2111_estimate(self, height, method):
        old = shipped_module("pytcl/static_estimation/localization.py")
        target = np.array([4e3, -2e3, height])
        r = np.linalg.norm(target[:, None] - TX, axis=0) + np.linalg.norm(target - RX)
        with pytest.warns(RuntimeWarning, match=_COPLANAR_WARNING):
            new = range_only_static_loc_est_np(r, TX, RX, method)
        ref = old.range_only_static_loc_est_np(r, TX, RX, method)
        np.testing.assert_array_equal(new.x_est, ref.x_est)
        assert new.x_est[2] == 0.0

    @pytest.mark.parametrize("height", [0.0, 3e3], ids=["in_plane", "off_plane"])
    def test_covariances_requested_raise(self, height):
        target = np.array([4e3, -2e3, height])
        r = np.linalg.norm(target[:, None] - TX, axis=0) + np.linalg.norm(target - RX)
        with pytest.raises(np.linalg.LinAlgError, match="covariance is undefined"):
            range_only_static_loc_est_np(r, TX, RX, 1, R_COV)

    @staticmethod
    def _ecef_scene(lift):
        # Fixed rotation and a 6.27e6 m offset: rounding the rotated
        # coordinates leaves exactly coplanar sensors with a smallest singular
        # value ~1e-13 of the largest, which matrix_rank's default S-relative
        # tolerance (5 eps s_max) accepts as rank 3.
        q = Rotation.from_rotvec([0.3, -0.5, 0.8]).as_matrix()
        off = np.array([3.2e6, -4.1e6, 3.5e6])
        tx = TX.copy()
        tx[2, 1] = lift
        target = np.array([4e3, -2e3, 3e3])
        rx, tx, target = q @ RX + off, q @ tx + off[:, None], q @ target + off
        r = np.linalg.norm(target[:, None] - tx, axis=0) + np.linalg.norm(target - rx)
        return r, tx, rx, target

    def test_coplanar_sensors_at_ecef_scale_warn(self):
        r, tx, rx, _ = self._ecef_scene(0.0)
        with pytest.warns(RuntimeWarning, match=_COPLANAR_WARNING):
            range_only_static_loc_est_np(r, tx, rx, 1)

    @pytest.mark.independent_oracle
    def test_sensor_lifted_one_meter_at_ecef_scale_is_accepted(self):
        # Measured error 5.0e-4 m here (2.8e-3 m for the same layout at the
        # origin); the estimator amplifies rounding by the near-coplanarity.
        """Reference: known synthetic truth from noise-free ranges; inputs: near-coplanar sensors at ECEF scale."""
        r, tx, rx, target = self._ecef_scene(1.0)
        x_est = range_only_static_loc_est_np(r, tx, rx, 1).x_est
        assert np.linalg.norm(x_est - target) < 5e-3

    @pytest.mark.parametrize("seed", range(5))
    def test_non_coplanar_outputs_keep_v2111_bits(self, seed):
        old = shipped_module("pytcl/static_estimation/localization.py")
        rng = np.random.default_rng(seed)
        tx = rng.uniform(-1e4, 1e4, (3, 5))
        rx = rng.uniform(-1e3, 1e3, 3)
        target = rng.uniform(-1e4, 1e4, 3)
        r = np.linalg.norm(target[:, None] - tx, axis=0) + np.linalg.norm(target - rx)
        r = r + rng.normal(0.0, 3.0, 5)
        r_cov = np.diag(rng.uniform(1.0, 25.0, 5))
        cases = [(r, tx, 0, None), (r, tx, 1, None), (r, tx, 1, r_cov)]
        cases.append((r[:3], tx[:, :3], 1, r_cov[:3, :3]))
        for r_k, tx_k, method, cov in cases:
            new = range_only_static_loc_est_np(r_k, tx_k, rx, method, cov)
            ref = old.range_only_static_loc_est_np(r_k, tx_k, rx, method, cov)
            for a, b in zip(new, ref, strict=True):
                if b is None:
                    assert a is None
                else:
                    np.testing.assert_array_equal(a, b)

    def test_docstring_scene_keeps_v2111_bits(self):
        old = shipped_module("pytcl/static_estimation/localization.py")
        t = np.array([4e3, -2e3, 3e3])
        rx = np.array([100.0, 200.0, -50.0])
        tx = np.array(
            [
                [0.0, 8e3, -6e3, 2e3, -3e3],
                [0.0, 1e3, 5e3, -7e3, 2e3],
                [0.0, -2e3, 1e3, 4e3, 9e3],
            ]
        )
        r = np.linalg.norm(t[:, None] - tx, axis=0) + np.linalg.norm(t - rx)
        new = range_only_static_loc_est_np(r, tx, rx, 1, 4.0 * np.eye(5))
        ref = old.range_only_static_loc_est_np(r, tx, rx, 1, 4.0 * np.eye(5))
        for a, b in zip(new, ref, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_v2111_returned_a_biased_estimate_without_r_cov(self):
        # Why the geometry is rejected: the pseudo-inverse confines the
        # estimate to the plane and the Rt = |x| constraint then biases y.
        old = shipped_module("pytcl/static_estimation/localization.py")
        target = np.array([4e3, -2e3, 3e3])
        r = np.linalg.norm(target[:, None] - TX, axis=0) + np.linalg.norm(target - RX)
        x_est = old.range_only_static_loc_est_np(r, TX, RX, 1).x_est
        assert x_est[2] == 0.0
        assert abs(x_est[1] - target[1]) > 100.0


class TestTotalLeastSquaresStillRaises:
    def test_infeasible_rank_raises(self):
        # [A | b] has orthogonal columns with singular values 3 (b), 2, 1:
        # the trailing right singular vector for rank 2 is e_2, whose last
        # entry is zero, so no rank-2 TLS solution exists.
        A = np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        b = np.array([0.0, 0.0, 3.0])
        with pytest.raises(ValueError, match="does not exist"):
            total_least_squares(A, b, rank=2)


def _assert_convention(P, unidentified):
    """inf variance on the unidentified components, NaN on their cross
    terms, finite elsewhere."""
    P = np.asarray(P)
    for i in range(len(P)):
        for j in range(len(P)):
            if i == j and i in unidentified:
                assert P[i, j] == np.inf
            elif i in unidentified or j in unidentified:
                assert np.isnan(P[i, j])
            else:
                assert np.isfinite(P[i, j])


class TestWeightedLeastSquares:
    """A^T W A singular: v2.12.0 fell back to pinv(A^T W A), a finite
    covariance for parameters the data cannot separate."""

    A = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 1.0], [1.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
    b = np.array([1.0, 2.5, 0.2, 0.7])

    def test_unidentified_parameters_have_infinite_variance(self):
        from pytcl.static_estimation import weighted_least_squares

        with pytest.warns(RuntimeWarning, match="2 parameter"):
            res = weighted_least_squares(self.A, self.b, weights=[1.0, 2.0, 1.0, 3.0])
        _assert_convention(res.covariance, {0, 1})
        # The identified parameter keeps its exact variance: x2 alone,
        # after eliminating the x0 + x1 direction.
        W = np.diag([1.0, 2.0, 1.0, 3.0])
        u = self.A[:, 0]
        proj = W - np.outer(W @ u, u @ W) / (u @ W @ u)
        assert res.covariance[2, 2] == pytest.approx(
            1.0 / (self.A[:, 2] @ proj @ self.A[:, 2])
        )
        # Minimum-norm estimate: x0 = x1.
        assert res.x[0] == pytest.approx(res.x[1])

    def test_full_rank_keeps_v2111_bits(self):
        from pytcl.static_estimation import weighted_least_squares

        old = shipped_module("pytcl/static_estimation/least_squares.py")
        A = self.A[:, 1:]
        new_res = weighted_least_squares(A, self.b)
        old_res = old.weighted_least_squares(A, self.b)
        assert np.array_equal(new_res.covariance, old_res.covariance)
        assert np.array_equal(new_res.x, old_res.x)


# A 2-state random walk with no prior information that only ever measures
# component 0: component 1 is never identified.
F2 = np.eye(2)
Q2 = np.diag([0.01, 0.02])
H2 = np.array([[1.0, 0.0]])
R2 = np.array([[0.25]])
Z2 = [np.array([1.0]), np.array([1.1]), np.array([0.9])]


class TestInformationFilterOutputs:
    def test_information_filter_reports_the_unknown_component(self):
        from pytcl.dynamic_estimation.information_filter import information_filter

        with pytest.warns(RuntimeWarning, match="singular at 3 step"):
            res = information_filter(np.zeros(2), np.zeros((2, 2)), Z2, F2, Q2, H2, R2)
        for P in res.P_filt:
            _assert_convention(P, {1})

    def test_srif_filter_reports_the_unknown_component(self):
        """v2.12.0's srif_predict took pinv of the singular information, so
        after one step component 1 was 'known' to a variance of Q[1, 1]."""
        from pytcl.dynamic_estimation.information_filter import srif_filter

        with pytest.warns(RuntimeWarning, match="singular at 3 step"):
            res = srif_filter(np.zeros(2), np.zeros((2, 2)), Z2, F2, Q2, H2, R2)
        for P in res.P_filt:
            _assert_convention(P, {1})


_SRIF_PREDICT_CASES = {
    "2state": (
        np.array([[1.0, 0.0], [0.0, 0.0]]),
        np.array([2.0, 0.0]),
        np.array([[1.0, 0.5], [0.0, 1.0]]),
        np.diag([0.01, 0.02]),
    ),
    "3state": (
        np.array([[2.0, 0.5, 0.0], [0.0, 1.0, -0.3], [0.0, 0.0, 0.0]]),
        np.array([1.0, -0.5, 0.0]),
        np.array([[1.0, 0.1, 0.0], [0.0, 1.0, 0.1], [0.05, 0.0, 1.0]]),
        np.array([[0.04, 0.01, 0.0], [0.01, 0.03, 0.005], [0.0, 0.005, 0.02]]),
    ),
}


class TestSrifPredictSingular:
    """The singular-R branch is MATLAB sqrtInfoFilterDiscPred (QR)."""

    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("name", list(_SRIF_PREDICT_CASES))
    def test_matches_matlab(self, name):
        """REFERENCE: scripts/matlab_capture/capture_srif_predict.m, a9acd8f;
        row 1 is T' ySqrt, the rest T' T (sign-invariant)."""
        from pathlib import Path

        from pytcl.dynamic_estimation.information_filter import srif_predict

        path = (
            Path(__file__).parent.parent
            / "fixtures"
            / "matlab"
            / f"srif_predict_{name}.csv"
        )
        ref = np.loadtxt(path, delimiter=",", ndmin=2)
        R, r, F, Q = _SRIF_PREDICT_CASES[name]
        r_pred, R_pred = srif_predict(r, R, F, Q)
        np.testing.assert_allclose(R_pred.T @ r_pred, ref[0], rtol=0, atol=1e-15)
        np.testing.assert_allclose(R_pred.T @ R_pred, ref[1:], rtol=0, atol=1e-15)

    @pytest.mark.parametrize("name", list(_SRIF_PREDICT_CASES))
    def test_matches_the_information_form_prediction(self, name):
        """REFERENCE: MATLAB infoFilterDiscPred, a different algorithm."""
        from pytcl.dynamic_estimation.information_filter import (
            _information_predict_singular,
            srif_predict,
        )

        R, r, F, Q = _SRIF_PREDICT_CASES[name]
        r_pred, R_pred = srif_predict(r, R, F, Q)
        y, Y = _information_predict_singular(R.T @ r, R.T @ R, F, Q)
        np.testing.assert_allclose(R_pred.T @ R_pred, Y, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(R_pred.T @ r_pred, y, rtol=1e-12, atol=1e-15)

    def test_singular_noise_raises(self):
        from pytcl.dynamic_estimation.information_filter import srif_predict

        R, r, F, _ = _SRIF_PREDICT_CASES["2state"]
        with pytest.raises(np.linalg.LinAlgError, match="positive definite Q"):
            srif_predict(r, R, F, np.diag([0.01, 0.0]))


def test_two_filter_smoother_keeps_its_pseudo_inverse():
    """Not migrated, deliberately. The fused information there is singular
    only when a filter's covariance is (a component known exactly), so the
    true fused covariance is 0 in that direction, which pinv(pinv(P)) gives:
    two diag(1, 0) estimates fuse to diag(0.5, 0)."""
    from pytcl.dynamic_estimation.smoothers import two_filter_smoother

    P = np.diag([1.0, 0.0])
    with pytest.warns(RuntimeWarning):
        res = two_filter_smoother(
            np.zeros(2),
            P,
            np.zeros(2),
            P,
            [None],
            np.eye(2),
            np.zeros((2, 2)),
            np.eye(2),
            0.1 * np.eye(2),
        )
    np.testing.assert_allclose(res.P_smooth[0], np.diag([0.5, 0.0]), atol=1e-15)
