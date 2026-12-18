"""Monte-Carlo ("QMC") Kalman family validation.

The deterministic parts (update-with-prediction, gain) are validated
against MATLAB fixtures captured via
scripts/matlab_capture/capture_qmc_parts.m with a hand-built
measurement-prediction struct (mirrored verbatim here). The sampling
functions are validated against MATLAB two ways. The fixtures from
scripts/matlab_capture/capture_qmc_samplers.m hold the exact
``randn(xDim, numSamples)`` matrix each MATLAB call consumed, which is passed
to pytcl as ``normal_draws``, so the outputs are compared sample for sample.
Separately, on a linear-Gaussian problem their moments must converge to the
exact Kalman filter's.

Fixture format: one line per quantity, ``case,key,nRow,nCol,v1,v2,...`` with
values row-major; a hypermatrix is one key per slice (``PPred_1``, ...).
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.dynamic_estimation.kalman import (
    QMCMeasPredInfo,
    calc_qmc_kalman_gain,
    qmc_kf_meas_pred,
    qmc_kf_predict,
    qmc_kf_update,
    qmc_kf_update_with_pred,
)
from pytcl.dynamic_estimation.kalman.linear import kf_predict, kf_update
from pytcl.dynamic_estimation.kalman.qmc import _ldl_sqrt

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Literal transcriptions of the deterministic parts: measured max
# disagreement 3.1e-15.
ATOL = 1e-12

# Sampling functions on MATLAB's own draws, absolute tolerance (rtol=0).
PREDICT_TOL = 2e-15  # measured max disagreement 6.7e-16 (3.3e-16 rank-deficient)
UPDATE_TOL = 1e-13  # measured max disagreement 3.6e-14 (range/bearing)
MEAS_PRED_TOL = 5e-14  # measured max disagreement 2.1e-14 (two-component bank)
PIVOT_TOL = 2e-15  # measured max disagreement 6.7e-16
# Measured disagreement is exactly 0 (same LAPACK pivots and arithmetic), so this
# near-bitwise bound is intended: a different pivot choice would miss by O(1).
FACTOR_TOL = 1e-15
# Method 0 (ldl then tria): measured 0 locally on Accelerate and 3.8e-15 on CI
# OpenBLAS/MKL, from QR rounding in tria. A different pivot choice would miss by
# O(1), so this still pins the pivots.
TRIA_FACTOR_TOL = 1e-14


def _load(name):
    return np.loadtxt(FIXTURE_DIR / name, delimiter=",", ndmin=2)


# The hand-built two-component measurement-prediction scene from the
# capture script.
X_PRED = np.array([[1.0, -0.6], [-0.4, 0.9], [0.3, 1.2]])
P_PRED = np.stack(
    [
        np.array([[0.5, 0.1, 0.0], [0.1, 0.8, 0.05], [0.0, 0.05, 0.3]]),
        np.array([[0.9, -0.2, 0.1], [-0.2, 0.6, 0.0], [0.1, 0.0, 0.4]]),
    ],
    axis=2,
)
Z_PRED = np.array([[0.95, -0.55], [-0.35, 0.85]])
PZ_PRED = np.stack(
    [
        np.array([[0.45, 0.08], [0.08, 0.7]]),
        np.array([[0.85, -0.15], [-0.15, 0.55]]),
    ],
    axis=2,
)
PXZ = np.stack(
    [
        np.array([[0.4, 0.05], [0.12, 0.65], [0.02, 0.08]]),
        np.array([[0.8, -0.1], [-0.18, 0.5], [0.09, 0.03]]),
    ],
    axis=2,
)
INFO = QMCMeasPredInfo(
    Z_PRED, PZ_PRED, PXZ, X_PRED, P_PRED, lambda a, b: a - b, lambda x: x
)
Z = np.array([1.15, -0.25])
R = 0.2 * np.eye(2)


@pytest.mark.matlab_validated
class TestDeterministicPartsAgainstMatlab:
    def test_update_with_pred_matches_matlab(self):
        up = qmc_kf_update_with_pred(Z, R, INFO)
        np.testing.assert_allclose(up.x, _load("qmc_upwp_x.csv"), atol=ATOL)
        np.testing.assert_allclose(
            np.vstack([up.P[:, :, 0], up.P[:, :, 1]]),
            _load("qmc_upwp_P.csv"),
            atol=ATOL,
        )
        np.testing.assert_allclose(up.innov, _load("qmc_upwp_innov.csv"), atol=ATOL)
        np.testing.assert_allclose(
            np.vstack([up.pzz[:, :, 0], up.pzz[:, :, 1]]),
            _load("qmc_upwp_Pzz.csv"),
            atol=ATOL,
        )
        np.testing.assert_allclose(
            np.vstack([up.gain[:, :, 0], up.gain[:, :, 1]]),
            _load("qmc_upwp_W.csv"),
            atol=ATOL,
        )

    def test_gain_matches_matlab(self):
        g = calc_qmc_kalman_gain(R, PZ_PRED[:, :, 0], INFO)
        np.testing.assert_allclose(g, _load("qmc_gain.csv"), atol=ATOL)


@lru_cache(maxsize=None)
def _load_cases(name):
    out = {}
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        case, key, nrow, ncol, *vals = line.split(",")
        arr = np.array([float(v) for v in vals], dtype=np.float64)
        out.setdefault(case, {})[key] = arr.reshape(int(nrow), int(ncol))
    return out


# A dropped capture case must fail here, not shrink the parametrization.
_EXPECTED_CASES = {
    "qmc_samplers_predict.csv": 5,
    "qmc_samplers_update.csv": 6,
    "qmc_samplers_meas_pred.csv": 7,
    "qmc_samplers_pivot.csv": 4,
    "qmc_samplers_factors.csv": 21,
}


def _cases(name):
    cases = sorted(_load_cases(name))
    assert len(cases) == _EXPECTED_CASES[name], (
        f"{name}: {len(cases)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return cases


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _wrap_row1(x):
    x = np.array(x, dtype=np.float64)
    x[0] = _wrap(x[0])
    return x


def _circ_mean(points, w):
    w = np.asarray(w).ravel()
    return np.concatenate(
        [[np.arctan2(np.sin(points[0]) @ w, np.cos(points[0]) @ w)], points[1:] @ w]
    )


def _bearing_avg(points, w):
    w = np.asarray(w).ravel()
    return np.array(
        [points[0] @ w, np.arctan2(np.sin(points[1]) @ w, np.cos(points[1]) @ w)]
    )


def _bearing_innov(a, b):
    out = np.array(a - b, dtype=np.float64)
    out[1] = _wrap(out[1])
    return out


def _h_rb(x):
    return np.array([np.hypot(x[0], x[2]), np.arctan2(x[2], x[0])])


def _h_wrap(x):
    return np.array([np.sin(x[0]), x[1]])


_F2 = np.array([[1.0, 0.5], [0.0, 1.0]])
_F3 = np.array([[1.0, 0.5, 0.125], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])


def _f_n4(x):
    return np.array(
        [x[0] + 0.5 * x[1] * np.cos(x[2]), 0.98 * x[1], x[2] + 0.1 * x[3], x[3]]
    )


def _f_wrap(x):
    return np.array([x[0] + 0.5 * x[1] + 0.1 * np.sin(x[0]), 0.95 * x[1]])


# Function handles and hooks of each fixture case, mirroring the capture
# script. Hooks are keyword names of the pytcl functions.
_PREDICT = {
    "lin2": dict(f=lambda x: _F2 @ x),
    "nonlin4": dict(f=_f_n4),
    "wrap2": dict(
        f=_f_wrap,
        state_diff_trans=_wrap_row1,
        state_avg_fun=_circ_mean,
        state_trans=_wrap_row1,
    ),
    "semidef3": dict(f=lambda x: _F3 @ x),
    "default100": dict(f=lambda x: _F2 @ x),
}
_UPDATE = {
    "lin2": dict(h=lambda x: np.array([x[0]])),
    "rb4": dict(h=_h_rb),
    "rbwrap": dict(h=_h_rb, innov_trans=_bearing_innov, meas_avg_fun=_bearing_avg),
    "wrap2": dict(h=_h_wrap, state_diff_trans=_wrap_row1, state_trans=_wrap_row1),
    "semidef3": dict(h=lambda x: np.array([x[0], x[1]])),
    "default100": dict(h=lambda x: np.array([x[0] + x[1] ** 2])),
}
_MEAS_PRED = {
    "lin2": dict(h=lambda x: np.array([x[0]])),
    "rb4": dict(h=_h_rb),
    "rbwrap": dict(h=_h_rb, innov_trans=_bearing_innov, meas_avg_fun=_bearing_avg),
    "wrap2": dict(h=_h_wrap, state_diff_trans=_wrap_row1, state_trans=_wrap_row1),
    "semidef3": dict(h=lambda x: np.array([x[0], x[1]])),
    "bank2": dict(h=_h_rb),
    "default100": dict(h=lambda x: np.array([x[0] + x[1] ** 2])),
}
# `default100` omits numSamples in MATLAB, which then uses 100; pytcl's default
# is 100 too, so it is left out of the call there as well.
_DEFAULT_N = {"default100"}


def _num_samples_kwargs(case, n):
    return {} if case in _DEFAULT_N else {"num_samples": int(n)}


def _slices(d, key):
    out = []
    while f"{key}_{len(out) + 1}" in d:
        out.append(d[f"{key}_{len(out) + 1}"])
    return out


@pytest.mark.matlab_validated
class TestDiscQMCKalPredAgainstMatlab:
    @pytest.mark.parametrize("case", _cases("qmc_samplers_predict.csv"))
    def test_matches_matlab(self, case):
        d = _load_cases("qmc_samplers_predict.csv")[case]
        hooks = dict(_PREDICT[case])
        f = hooks.pop("f")
        res = qmc_kf_predict(
            d["xPrev"].ravel(),
            d["PPrev"],
            f,
            d["Q"],
            **_num_samples_kwargs(case, d["N"][0, 0]),
            normal_draws=d["U"],
            **hooks,
        )
        np.testing.assert_allclose(res.x, d["xPred"].ravel(), atol=PREDICT_TOL, rtol=0)
        np.testing.assert_allclose(res.P, d["PPred"], atol=PREDICT_TOL, rtol=0)


@pytest.mark.matlab_validated
class TestQMCKalUpdateAgainstMatlab:
    @pytest.mark.parametrize("case", _cases("qmc_samplers_update.csv"))
    def test_matches_matlab(self, case):
        d = _load_cases("qmc_samplers_update.csv")[case]
        hooks = dict(_UPDATE[case])
        h = hooks.pop("h")
        res = qmc_kf_update(
            d["xPred"].ravel(),
            d["PPred"],
            d["z"].ravel(),
            d["R"],
            h,
            **_num_samples_kwargs(case, d["N"][0, 0]),
            normal_draws=d["U"],
            **hooks,
        )
        np.testing.assert_allclose(res.x, d["xUpdate"].ravel(), atol=UPDATE_TOL, rtol=0)
        np.testing.assert_allclose(res.P, d["PUpdate"], atol=UPDATE_TOL, rtol=0)
        np.testing.assert_allclose(
            res.innov, d["innov"].ravel(), atol=UPDATE_TOL, rtol=0
        )
        np.testing.assert_allclose(res.pzz, d["Pzz"], atol=UPDATE_TOL, rtol=0)
        np.testing.assert_allclose(res.gain, d["W"], atol=UPDATE_TOL, rtol=0)


@pytest.mark.matlab_validated
class TestQMCKalMeasPredAgainstMatlab:
    @pytest.mark.parametrize("case", _cases("qmc_samplers_meas_pred.csv"))
    def test_matches_matlab(self, case):
        d = _load_cases("qmc_samplers_meas_pred.csv")[case]
        hooks = dict(_MEAS_PRED[case])
        h = hooks.pop("h")
        z_dim = int(d["zDim"][0, 0])
        p_slices = _slices(d, "PPred")
        draws = _slices(d, "U")
        pz_slices = _slices(d, "PzPred")
        pxz_slices = _slices(d, "Pxz")
        res = qmc_kf_meas_pred(
            d["xPred"],
            np.stack(p_slices, axis=2),
            z_dim,
            h,
            **_num_samples_kwargs(case, d["N"][0, 0]),
            normal_draws=np.stack(draws, axis=2),
            **hooks,
        )
        tol = MEAS_PRED_TOL
        np.testing.assert_allclose(res.z_pred, d["zPred"], atol=tol, rtol=0)
        np.testing.assert_allclose(
            res.pz_pred, np.stack(pz_slices, axis=2), atol=tol, rtol=0
        )
        np.testing.assert_allclose(
            res.pxz, np.stack(pxz_slices, axis=2), atol=tol, rtol=0
        )


def _h_pivot(x):
    return np.array([x[0] + x[1] ** 2])


def _h_pivot3(x):
    return np.array([x[0] + x[1] * x[2]])


_H_PIVOT = {"": _h_pivot, "3": _h_pivot3}


@pytest.mark.matlab_validated
class TestLdlFactorAgainstMatlab:
    """The factor QMCKalUpdate and QMCKalMeasPred multiply the draws by is
    ``cholSemiDef(P, 'lower', 1)``; scipy's ldl must pivot as MATLAB's does."""

    @pytest.mark.parametrize("case", _cases("qmc_samplers_factors.csv"))
    def test_ldl_sqrt_matches_matlab(self, case):
        d = _load_cases("qmc_samplers_factors.csv")[case]
        np.testing.assert_allclose(_ldl_sqrt(d["P"]), d["S1"], atol=FACTOR_TOL, rtol=0)

    @pytest.mark.parametrize("case", _cases("qmc_samplers_factors.csv"))
    def test_ldl_sqrt_method0_matches_matlab(self, case):
        d = _load_cases("qmc_samplers_factors.csv")[case]
        np.testing.assert_allclose(
            _ldl_sqrt(d["P"], triangularize=True),
            d["S0"],
            atol=TRIA_FACTOR_TOL,
            rtol=0,
        )

    @pytest.mark.parametrize("case", ["pivot", "pivot3"])
    def test_pivot_case_is_not_triangular(self, case):
        s = _load_cases("qmc_samplers_factors.csv")[case]["S1"]
        assert np.any(np.triu(s, 1) != 0.0)


class TestIndefiniteCovariance:
    """MATLAB's cholSemiDef floors a negative pivot; pytcl raises, as
    chol_semi_def does."""

    P_BAD = np.diag([1.0, -1.0])

    def test_predict_raises(self):
        with pytest.raises(np.linalg.LinAlgError, match="not positive semi-definite"):
            qmc_kf_predict(
                np.zeros(2),
                self.P_BAD,
                lambda x: x,
                0.1 * np.eye(2),
                20,
                rng=np.random.default_rng(0),
            )

    def test_update_raises(self):
        with pytest.raises(np.linalg.LinAlgError, match="not positive semi-definite"):
            qmc_kf_update(
                np.zeros(2),
                self.P_BAD,
                np.array([0.1]),
                0.1 * np.eye(1),
                lambda x: x[:1],
                20,
                rng=np.random.default_rng(0),
            )

    def test_meas_pred_raises(self):
        with pytest.raises(np.linalg.LinAlgError, match="not positive semi-definite"):
            qmc_kf_meas_pred(
                np.zeros(2),
                self.P_BAD,
                1,
                lambda x: x[:1],
                20,
                rng=np.random.default_rng(0),
            )

    def test_roundoff_pivot_is_floored_not_rejected(self):
        p = _load_cases("qmc_samplers_factors.csv")["update_semidef3"]["P"]
        s = _ldl_sqrt(p)
        np.testing.assert_allclose(s @ s.T, p, atol=1e-12, rtol=0)


@pytest.mark.matlab_validated
class TestPivotingLdlAgainstMatlab:
    """P = [0.1 0.2; 0.2 1] and a 3x3 covariance make MATLAB's ldl pivot, so
    its factor is not the Cholesky factor; the raw MATLAB draws still
    reproduce its run."""

    @pytest.mark.parametrize("suffix", ["", "3"])
    def test_update_matches_matlab(self, suffix):
        d = _load_cases("qmc_samplers_pivot.csv")[f"update_pivot{suffix}"]
        res = qmc_kf_update(
            d["xPred"].ravel(),
            d["PPred"],
            d["z"].ravel(),
            d["R"],
            _H_PIVOT[suffix],
            int(d["N"][0, 0]),
            normal_draws=d["U"],
        )
        for got, key in [
            (res.x, "xUpdate"),
            (res.P, "PUpdate"),
            (res.innov, "innov"),
            (res.pzz, "Pzz"),
            (res.gain, "W"),
        ]:
            np.testing.assert_allclose(
                got, d[key].reshape(np.shape(got)), atol=PIVOT_TOL, rtol=0
            )

    @pytest.mark.parametrize("suffix", ["", "3"])
    def test_meas_pred_matches_matlab(self, suffix):
        d = _load_cases("qmc_samplers_pivot.csv")[f"meas_pred_pivot{suffix}"]
        res = qmc_kf_meas_pred(
            d["xPred"].ravel(),
            d["PPred"],
            1,
            _H_PIVOT[suffix],
            int(d["N"][0, 0]),
            normal_draws=d["U"],
        )
        np.testing.assert_allclose(res.z_pred, d["zPred"], atol=PIVOT_TOL, rtol=0)
        np.testing.assert_allclose(
            res.pz_pred[:, :, 0], d["PzPred"], atol=PIVOT_TOL, rtol=0
        )
        np.testing.assert_allclose(res.pxz[:, :, 0], d["Pxz"], atol=PIVOT_TOL, rtol=0)


class TestSamplingFunctionsConvergeToKalman:
    """The sampling steps must reproduce the exact KF moments on a
    linear-Gaussian problem as the sample count grows."""

    F = np.array([[1.0, 0.5, 0.125], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    Q = 0.01 * np.eye(3)
    R2 = 0.04 * np.eye(2)
    X0 = np.array([1.0, -0.5, 0.25])
    P0 = np.diag([0.4, 0.9, 0.2])
    Z2 = np.array([1.6, -0.7])

    def test_predict_tracks_kf(self):
        rng = np.random.default_rng(42)
        kf = kf_predict(self.X0, self.P0, self.F, self.Q)
        mc = qmc_kf_predict(
            self.X0, self.P0, lambda x: self.F @ x, self.Q, 40000, rng=rng
        )
        # Monte-Carlo error ~1/sqrt(n); bounds sit ~5x above observed.
        np.testing.assert_allclose(mc.x, kf.x, atol=0.03)
        np.testing.assert_allclose(mc.P, kf.P, atol=0.03)

    def test_update_tracks_kf(self):
        rng = np.random.default_rng(43)
        kf_p = kf_predict(self.X0, self.P0, self.F, self.Q)
        kf_u = kf_update(kf_p.x, kf_p.P, self.Z2, self.H, self.R2)
        mc = qmc_kf_update(
            kf_p.x, kf_p.P, self.Z2, self.R2, lambda x: self.H @ x, 40000, rng=rng
        )
        np.testing.assert_allclose(mc.x, kf_u.x, atol=0.03)
        np.testing.assert_allclose(mc.P, kf_u.P, atol=0.03)

    def test_meas_pred_plus_update_matches_direct_update_statistically(self):
        rng = np.random.default_rng(44)
        info = qmc_kf_meas_pred(
            self.X0, self.P0, 2, lambda x: self.H @ x, 40000, rng=rng
        )
        up = qmc_kf_update_with_pred(self.Z2, self.R2, info)
        kf_u = kf_update(self.X0, self.P0, self.Z2, self.H, self.R2)
        np.testing.assert_allclose(up.x[:, 0], kf_u.x, atol=0.03)
        np.testing.assert_allclose(up.P[:, :, 0], kf_u.P, atol=0.03)

    def test_multi_component_bank(self):
        rng = np.random.default_rng(45)
        x_bank = np.column_stack([self.X0, self.X0 + 0.5])
        p_bank = np.stack([self.P0, 2.0 * self.P0], axis=2)
        info = qmc_kf_meas_pred(x_bank, p_bank, 2, lambda x: self.H @ x, 20000, rng=rng)
        up = qmc_kf_update_with_pred(self.Z2, self.R2, info)
        assert up.x.shape == (3, 2)
        for c, (x0, p0) in enumerate(
            [(self.X0, self.P0), (self.X0 + 0.5, 2.0 * self.P0)]
        ):
            kf_u = kf_update(x0, p0, self.Z2, self.H, self.R2)
            np.testing.assert_allclose(up.x[:, c], kf_u.x, atol=0.05)

    def test_reproducible_with_seeded_generator(self):
        a = qmc_kf_predict(
            self.X0,
            self.P0,
            lambda x: self.F @ x,
            self.Q,
            500,
            rng=np.random.default_rng(7),
        )
        b = qmc_kf_predict(
            self.X0,
            self.P0,
            lambda x: self.F @ x,
            self.Q,
            500,
            rng=np.random.default_rng(7),
        )
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.P, b.P)


class TestDefaultRngPaths:
    """The rng=None defaults draw from a fresh generator; with a large
    sample the Monte-Carlo estimates still track the exact Kalman
    posterior, just at unseeded (looser) tolerance."""

    F = np.array([[1.0, 0.5, 0.125], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    Q = 0.01 * np.eye(3)
    R2 = 0.04 * np.eye(2)
    X0 = np.array([1.0, -0.5, 0.25])
    P0 = np.diag([0.4, 0.9, 0.2])
    Z2 = np.array([1.6, -0.7])

    def test_all_steps_run_and_track_kf_without_explicit_rng(self):
        kf_p = kf_predict(self.X0, self.P0, self.F, self.Q)
        mc_p = qmc_kf_predict(self.X0, self.P0, lambda x: self.F @ x, self.Q, 40000)
        np.testing.assert_allclose(mc_p.x, kf_p.x, atol=0.1)

        kf_u = kf_update(kf_p.x, kf_p.P, self.Z2, self.H, self.R2)
        mc_u = qmc_kf_update(
            kf_p.x, kf_p.P, self.Z2, self.R2, lambda x: self.H @ x, 40000
        )
        np.testing.assert_allclose(mc_u.x, kf_u.x, atol=0.1)

        info = qmc_kf_meas_pred(self.X0, self.P0, 2, lambda x: self.H @ x, 40000)
        np.testing.assert_allclose(np.ravel(info.z_pred), self.H @ self.X0, atol=0.1)


class TestNormalDraws:
    """``normal_draws`` replaces the internal standard-normal draw."""

    F = np.array([[1.0, 0.5], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    X0 = np.array([1.0, -0.5])
    P0 = np.array([[0.6, 0.1], [0.1, 0.3]])
    Q = 0.01 * np.eye(2)
    R1 = 0.04 * np.eye(1)
    N = 50

    def _draws(self):
        return np.random.default_rng(3).standard_normal((2, self.N))

    def test_normal_draws_reproduce_rng_path(self):
        u = self._draws()
        f = lambda x: self.F @ x  # noqa: E731
        h = lambda x: self.H @ x  # noqa: E731

        a = qmc_kf_predict(
            self.X0, self.P0, f, self.Q, self.N, rng=np.random.default_rng(3)
        )
        b = qmc_kf_predict(self.X0, self.P0, f, self.Q, self.N, normal_draws=u)
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.P, b.P)

        a = qmc_kf_update(
            self.X0,
            self.P0,
            np.array([1.2]),
            self.R1,
            h,
            self.N,
            rng=np.random.default_rng(3),
        )
        b = qmc_kf_update(
            self.X0, self.P0, np.array([1.2]), self.R1, h, self.N, normal_draws=u
        )
        for got, want in zip(b, a, strict=True):
            np.testing.assert_array_equal(got, want)

        a = qmc_kf_meas_pred(
            self.X0, self.P0, 1, h, self.N, rng=np.random.default_rng(3)
        )
        b = qmc_kf_meas_pred(self.X0, self.P0, 1, h, self.N, normal_draws=u)
        np.testing.assert_array_equal(a.z_pred, b.z_pred)
        np.testing.assert_array_equal(a.pz_pred, b.pz_pred)
        np.testing.assert_array_equal(a.pxz, b.pxz)

    def test_rng_and_draws_conflict(self):
        u = self._draws()
        rng = np.random.default_rng(3)
        f = lambda x: self.F @ x  # noqa: E731
        h = lambda x: self.H @ x  # noqa: E731
        with pytest.raises(ValueError, match="pass rng or normal_draws, not both"):
            qmc_kf_predict(self.X0, self.P0, f, self.Q, self.N, rng=rng, normal_draws=u)
        with pytest.raises(ValueError, match="pass rng or normal_draws, not both"):
            qmc_kf_update(
                self.X0,
                self.P0,
                np.array([1.2]),
                self.R1,
                h,
                self.N,
                rng=rng,
                normal_draws=u,
            )
        with pytest.raises(ValueError, match="pass rng or normal_draws, not both"):
            qmc_kf_meas_pred(self.X0, self.P0, 1, h, self.N, rng=rng, normal_draws=u)

    @pytest.mark.parametrize("shape", [(3, 50), (2, 49), (50, 2), (2,)])
    def test_draws_wrong_shape(self, shape):
        bad = np.zeros(shape)
        f = lambda x: self.F @ x  # noqa: E731
        h = lambda x: self.H @ x  # noqa: E731
        with pytest.raises(ValueError, match=r"normal_draws must have shape \(2, 50\)"):
            qmc_kf_predict(self.X0, self.P0, f, self.Q, self.N, normal_draws=bad)
        with pytest.raises(ValueError, match=r"normal_draws must have shape \(2, 50\)"):
            qmc_kf_update(
                self.X0,
                self.P0,
                np.array([1.2]),
                self.R1,
                h,
                self.N,
                normal_draws=bad,
            )
        with pytest.raises(
            ValueError, match=r"normal_draws must have shape \(2, 50, 1\)"
        ):
            qmc_kf_meas_pred(self.X0, self.P0, 1, h, self.N, normal_draws=bad)

    def test_meas_pred_bank_draws_reproduce_rng_path(self):
        h = lambda x: self.H @ x  # noqa: E731
        x_bank = np.column_stack([self.X0, self.X0 + 0.5, self.X0 - 0.2])
        p_bank = np.stack([self.P0, 2.0 * self.P0, 0.5 * self.P0], axis=2)
        rng = np.random.default_rng(3)
        u = np.stack([rng.standard_normal((2, self.N)) for _ in range(3)], axis=2)
        a = qmc_kf_meas_pred(x_bank, p_bank, 1, h, self.N, rng=np.random.default_rng(3))
        b = qmc_kf_meas_pred(x_bank, p_bank, 1, h, self.N, normal_draws=u)
        np.testing.assert_array_equal(a.z_pred, b.z_pred)
        np.testing.assert_array_equal(a.pz_pred, b.pz_pred)
        np.testing.assert_array_equal(a.pxz, b.pxz)

    def test_meas_pred_single_component_accepts_2d_or_3d(self):
        u = self._draws()
        h = lambda x: self.H @ x  # noqa: E731
        a = qmc_kf_meas_pred(self.X0, self.P0, 1, h, self.N, normal_draws=u)
        b = qmc_kf_meas_pred(
            self.X0, self.P0, 1, h, self.N, normal_draws=u[:, :, np.newaxis]
        )
        np.testing.assert_array_equal(a.pxz, b.pxz)

    def test_meas_pred_bank_rejects_wrong_draw_shapes(self):
        h = lambda x: self.H @ x  # noqa: E731
        x_bank = np.column_stack([self.X0, self.X0 + 0.5])
        p_bank = np.stack([self.P0, 2.0 * self.P0], axis=2)
        match = r"normal_draws must have shape \(2, 50, 2\)"
        with pytest.raises(ValueError, match=match):
            qmc_kf_meas_pred(x_bank, p_bank, 1, h, self.N, normal_draws=self._draws())
        with pytest.raises(ValueError, match=match):
            qmc_kf_meas_pred(
                x_bank,
                p_bank,
                1,
                h,
                self.N,
                normal_draws=np.zeros((2, self.N, 3)),
            )
