"""Kalman-family filters against MATLAB fixtures.

Reference values captured from the Tracker Component Library (commit
a9acd8f) by scripts/matlab_capture/capture_filters.m, which also writes the
inputs next to the outputs; only the h/f function handles are mirrored here.
Every function ran its .m implementation (no MEX).

Fixture format: one line per quantity, ``case,key,nRow,nCol,v1,v2,...`` with
values row-major; a hypermatrix is one key per slice (``H_1``, ``H_2``, ...).
Square-root factors are unique only up to an orthogonal transform, so they
are compared through ``S @ S.T``.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.dynamic_estimation import (
    kalman_fir_smoother_coeffs,
    sqrt_info_batch_smoother,
)
from pytcl.dynamic_estimation.kalman.extended import ekf_predict, ekf_update
from pytcl.dynamic_estimation.kalman.h_infinity import hinf_update
from pytcl.dynamic_estimation.kalman.linear import (
    information_filter_predict,
    information_filter_update,
    kf_predict,
    kf_update,
)
from pytcl.dynamic_estimation.kalman.square_root import srkf_predict, srkf_update
from pytcl.dynamic_estimation.kalman.unscented import (
    ckf_predict,
    ckf_spherical_cubature_points,
    ckf_update,
)

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Tolerances sit a few ULPs above the measured max disagreement (pytcl minus
# MATLAB, absolute, all outputs of a function over all cases), leaving
# headroom for other BLAS builds.
KF_UPDATE_TOL = 2e-15  # measured max disagreement 4.4e-16
KF_PREDICT_TOL = 2e-15  # measured max disagreement 4.4e-16
EKF_UPDATE_TOL = 1e-13  # measured max disagreement 1.8e-14 (range/bearing)
EKF_PREDICT_TOL = 1e-15  # measured max disagreement 5.6e-17
SRKF_UPDATE_TOL = 2e-15  # measured max disagreement 4.4e-16
SRKF_PREDICT_TOL = 1e-15  # measured max disagreement 0.0
INFO_UPDATE_TOL = 4e-15  # measured max disagreement 8.9e-16
INFO_PREDICT_TOL = 1e-14  # measured max disagreement 1.8e-15
HINF_TOL = 1e-15  # measured max disagreement 2.2e-16
CKF_UPDATE_TOL = 5e-13  # measured max disagreement 8.5e-14 (range/bearing)
CKF_PREDICT_TOL = 3e-15  # measured max disagreement 6.7e-16
FIR_COEFFS_TOL = 1e-15  # measured max disagreement 2.5e-16
SMOOTHER_TOL = 1e-12  # measured max disagreement 1.4e-13
# Measured disagreement of the index-only MATLAB shim from the corrected
# recursion when a control input is present: 2.2e-2 (cv2_u), 1.7e-1 (tv3).
CONTROL_DEFECT_FLOOR = 1e-3


@lru_cache(maxsize=None)
def _load(name):
    out = {}
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        case, key, nrow, ncol, *vals = line.split(",")
        arr = np.array([float(v) for v in vals], dtype=np.float64)
        out.setdefault(case, {})[key] = arr.reshape(int(nrow), int(ncol))
    return out


# A dropped capture case must fail here, not shrink the parametrization.
_EXPECTED_CASES = {
    "filters_kf_update.csv": 4,
    "filters_kf_predict.csv": 3,
    "filters_ekf_update.csv": 3,
    "filters_ekf_predict.csv": 2,
    "filters_sqrt_update.csv": 6,
    "filters_sqrt_predict.csv": 6,
    "filters_info_update.csv": 3,
    "filters_info_predict.csv": 4,
    "filters_hinf.csv": 4,
    "filters_cub_update.csv": 5,
    "filters_cub_predict.csv": 4,
    "filters_fir_coeffs.csv": 6,
    "filters_sqrt_info_smoother.csv": 3,
}


def _cases(name, keep=lambda case: True):
    cases = sorted(_load(name))
    assert len(cases) == _EXPECTED_CASES[name], (
        f"{name}: {len(cases)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return [c for c in cases if keep(c)]


def _vec(a):
    return a.ravel()


def _gram(s):
    return s @ s.T


def _slices(data, key):
    """Stack the ``key_1 .. key_n`` slices of a hypermatrix on axis 2."""
    parts = []
    while f"{key}_{len(parts) + 1}" in data:
        parts.append(data[f"{key}_{len(parts) + 1}"])
    return np.stack(parts, axis=2)


def _max_gap(pairs):
    return max(float(np.max(np.abs(a - e))) for a, e in pairs)


def _assert_pairs(pairs, atol):
    for actual, expected in pairs:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


# ---------------------------------------------------------------- KalmanUpdate


def _kf_update_pairs(case):
    d = _load("filters_kf_update.csv")[case]
    r = kf_update(_vec(d["xPred"]), d["PPred"], _vec(d["z"]), d["H"], d["R"])
    return [
        (r.x, _vec(d["xUpdate"])),
        (r.P, d["PUpdate"]),
        (r.y, _vec(d["innov"])),
        (r.S, d["Pzz"]),
        (r.K, d["W"]),
    ]


class TestKalmanUpdateAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_kf_update.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_kf_update_pairs(case), KF_UPDATE_TOL)


# ----------------------------------------------------------------- discKalPred


def _kf_predict_pairs(case):
    d = _load("filters_kf_predict.csv")[case]
    n = d["F"].shape[0]
    if d["u"].size:
        r = kf_predict(
            _vec(d["xPrev"]), d["PPrev"], d["F"], d["Q"], np.eye(n), _vec(d["u"])
        )
    else:
        r = kf_predict(_vec(d["xPrev"]), d["PPrev"], d["F"], d["Q"])
    return [(r.x, _vec(d["xPred"])), (r.P, d["PPred"])]


class TestKalPredAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_kf_predict.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_kf_predict_pairs(case), KF_PREDICT_TOL)


# ------------------------------------------------------------------- EKFUpdate


def _h_range_bearing(x):
    return np.array([np.hypot(x[0], x[2]), np.arctan2(x[2], x[0])])


def _jac_range_bearing(x):
    r2 = x[0] ** 2 + x[2] ** 2
    r = np.sqrt(r2)
    return np.array([[x[0] / r, 0, x[2] / r, 0], [-x[2] / r2, 0, x[0] / r2, 0]])


def _h_quad(x):
    return np.array([x[0] ** 2 / 20 + x[1] * x[0] / 10])


def _jac_quad(x):
    return np.array([[x[0] / 10 + x[1] / 10, x[0] / 10]])


_EKF_MEAS = {
    "rangeBearingA": (_h_range_bearing, _jac_range_bearing),
    "rangeBearingB": (_h_range_bearing, _jac_range_bearing),
    "quadScalar": (_h_quad, _jac_quad),
}


def _ekf_update_pairs(case):
    d = _load("filters_ekf_update.csv")[case]
    h, jac = _EKF_MEAS[case]
    x = _vec(d["xPred"])
    r = ekf_update(x, d["PPred"], _vec(d["z"]), h, jac(x), d["R"])
    return [
        (r.x, _vec(d["xUpdate"])),
        (r.P, d["PUpdate"]),
        (r.y, _vec(d["innov"])),
        (r.S, d["Pzz"]),
        (r.K, d["W"]),
    ]


class TestEKFUpdateAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_ekf_update.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_ekf_update_pairs(case), EKF_UPDATE_TOL)


# ----------------------------------------------------------------- discEKFPred

_T = 0.5


def _f3(x):
    return np.array(
        [x[0] + _T * x[1], x[1] + 0.1 * np.sin(x[2]), 0.9 * x[2] + 0.05 * x[0] * x[1]]
    )


def _jac_f3(x):
    return np.array(
        [[1, _T, 0], [0, 1, 0.1 * np.cos(x[2])], [0.05 * x[1], 0.05 * x[0], 0.9]]
    )


def _f2(x):
    return np.array(
        [
            x[0] + _T * x[1] * np.exp(-0.1 * x[0]),
            x[1] * np.cos(0.2) - 0.05 * x[0] ** 2,
        ]
    )


def _jac_f2(x):
    return np.array(
        [
            [1 - _T * 0.1 * x[1] * np.exp(-0.1 * x[0]), _T * np.exp(-0.1 * x[0])],
            [-0.1 * x[0], np.cos(0.2)],
        ]
    )


_EKF_DYN = {"nl3": (_f3, _jac_f3), "nl2": (_f2, _jac_f2)}


def _ekf_predict_pairs(case):
    d = _load("filters_ekf_predict.csv")[case]
    f, jac = _EKF_DYN[case]
    x = _vec(d["xPrev"])
    r = ekf_predict(x, d["PPrev"], f, jac(x), d["Q"])
    return [(r.x, _vec(d["xPred"])), (r.P, d["PPred"])]


class TestDiscEKFPredAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_ekf_predict.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_ekf_predict_pairs(case), EKF_PREDICT_TOL)


# ----------------------------------------------------------- sqrtKalmanUpdate


def _is_rank_deficient(case):
    return case.startswith("rank")


def _srkf_update_pairs(case):
    d = _load("filters_sqrt_update.csv")[case]
    r = srkf_update(_vec(d["xPred"]), d["SPred"], _vec(d["z"]), d["H"], d["SR"])
    return [
        (r.x, _vec(d["xUpdate"])),
        (_gram(r.S), _gram(d["SUpdate"])),
        (r.y, _vec(d["innov"])),
        (_gram(r.S_y), _gram(d["Szz"])),
        (r.K, d["W"]),
    ]


class TestSqrtKalmanUpdateAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize(
        "case",
        _cases("filters_sqrt_update.csv", lambda c: not _is_rank_deficient(c)),
    )
    def test_matches_matlab(self, case):
        _assert_pairs(_srkf_update_pairs(case), SRKF_UPDATE_TOL)

    @pytest.mark.matlab_validated
    @pytest.mark.parametrize(
        "case", _cases("filters_sqrt_update.csv", _is_rank_deficient)
    )
    def test_rank_deficient_P(self, case):
        # MATLAB's tria-based update returns a factor of the same rank as the
        # prior; srkf_update used to raise ZeroDivisionError/ValueError here.
        _assert_pairs(_srkf_update_pairs(case), SRKF_UPDATE_TOL)
        d = _load("filters_sqrt_update.csv")[case]
        r = srkf_update(_vec(d["xPred"]), d["SPred"], _vec(d["z"]), d["H"], d["SR"])
        assert np.linalg.matrix_rank(r.S, tol=1e-12) == np.linalg.matrix_rank(
            d["SUpdate"], tol=1e-12
        )


# ---------------------------------------------------------- sqrtDiscKalPred


def _srkf_predict_pairs(case):
    d = _load("filters_sqrt_predict.csv")[case]
    n = d["F"].shape[0]
    if d["u"].size:
        r = srkf_predict(
            _vec(d["xPrev"]), d["SPrev"], d["F"], d["SQ"], np.eye(n), _vec(d["u"])
        )
    else:
        r = srkf_predict(_vec(d["xPrev"]), d["SPrev"], d["F"], d["SQ"])
    return [(r.x, _vec(d["xPred"])), (_gram(r.S), _gram(d["SPred"]))]


class TestSqrtDiscKalPredAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize(
        "case",
        _cases("filters_sqrt_predict.csv", lambda c: not _is_rank_deficient(c)),
    )
    def test_matches_matlab(self, case):
        _assert_pairs(_srkf_predict_pairs(case), SRKF_PREDICT_TOL)

    @pytest.mark.matlab_validated
    @pytest.mark.parametrize(
        "case", _cases("filters_sqrt_predict.csv", _is_rank_deficient)
    )
    def test_rank_deficient_P(self, case):
        _assert_pairs(_srkf_predict_pairs(case), SRKF_PREDICT_TOL)


# ------------------------------------------------------------ infoFilterUpdate


def _info_update_pairs(case):
    d = _load("filters_info_update.csv")[case]
    y, Y = information_filter_update(
        _vec(d["yPred"]), d["PInvPred"], _vec(d["z"]), d["H"], d["R"]
    )
    return [(y, _vec(d["yUpdate"])), (Y, d["PInvUpdate"])]


class TestInfoFilterUpdateAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_info_update.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_info_update_pairs(case), INFO_UPDATE_TOL)


# ---------------------------------------------------------- infoFilterDiscPred


def _info_predict_pairs(case):
    # information_filter_predict has no control input. MATLAB's
    # yPred = DInv\yPrev + PInvPred*u is the zero-control prediction plus
    # PInvPred*u (the prediction of F*x + u), so the control case is checked
    # as that identity.
    d = _load("filters_info_predict.csv")[case]
    y, Y = information_filter_predict(_vec(d["yPrev"]), d["PInvPrev"], d["F"], d["Q"])
    if d["u"].size:
        y = y + Y @ _vec(d["u"])
    return [(y, _vec(d["yPred"])), (Y, d["PInvPred"])]


class TestInfoFilterDiscPredAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_info_predict.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_info_predict_pairs(case), INFO_PREDICT_TOL)


# --------------------------------------------------------------- HInfinityUpdate


def _hinf_args(d):
    # MATLAB: PUpdateInv = inv(PPred) - gammaVal*QBar + H'*RInv*H. pytcl:
    # inv(P) - gamma^-2 * L'L + H'R^-1H, so gamma = gammaVal^-1/2 and
    # L'L = QBar (any factor of QBar; the default is the identity).
    gamma = 1.0 / np.sqrt(d["gammaVal"][0, 0])
    if d["QBar"].size:
        w, v = np.linalg.eigh(d["QBar"])
        L = (v * np.sqrt(np.clip(w, 0, None))).T
    else:
        L = None
    return gamma, L


def _hinf_pairs(case):
    d = _load("filters_hinf.csv")[case]
    gamma, L = _hinf_args(d)
    r = hinf_update(
        _vec(d["xPred"]),
        d["PPred"],
        _vec(d["z"]),
        d["H"],
        np.linalg.inv(d["RInv"]),
        gamma,
        L,
    )
    return r, [
        (r.x, _vec(d["xUpdate"])),
        (r.P, d["PUpdate"]),
        (r.y, _vec(d["innov"])),
        (r.K, d["W"]),
    ]


class TestHInfinityUpdateAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize(
        "case", _cases("filters_hinf.csv", lambda c: c != "infeasible")
    )
    def test_matches_matlab(self, case):
        r, pairs = _hinf_pairs(case)
        assert r.feasible
        _assert_pairs(pairs, HINF_TOL)

    @pytest.mark.matlab_validated
    def test_infeasible_regularizes_where_matlab_inverts_indefinite(self):
        # Here inv(PPred) - gammaVal*QBar + H'*RInv*H = diag(60, -40). MATLAB
        # inverts it anyway and returns an indefinite "covariance"; pytcl
        # flags feasible=False and regularizes, so only the innovation (which
        # does not depend on the branch) is compared.
        d = _load("filters_hinf.csv")["infeasible"]
        info = np.linalg.inv(d["PUpdate"])
        assert np.linalg.eigvalsh(info).min() < 0
        r, pairs = _hinf_pairs("infeasible")
        assert not r.feasible
        assert np.linalg.eigvalsh(r.P).min() > 0
        _assert_pairs([pairs[2]], HINF_TOL)


# ------------------------------------------------------------------ cubKalUpdate


def _h_cub(case):
    return _h_quad if "quad" in case else _h_range_bearing


def _ckf_update_pairs(case):
    d = _load("filters_cub_update.csv")[case]
    points, weights = d["xi"].T, _vec(d["w"])
    if case.startswith("third"):
        # MATLAB passes thirdOrderCubPoints(n,1); pytcl's default rule is the
        # same 2n-point set.
        unit, wts = ckf_spherical_cubature_points(len(d["xPred"]))
        np.testing.assert_allclose(unit, points, rtol=0, atol=1e-15)
        np.testing.assert_allclose(wts, weights, rtol=0, atol=1e-15)
        kwargs = {}
    else:
        kwargs = {"points": points, "weights": weights}
    r = ckf_update(
        _vec(d["xPred"]), d["PPred"], _vec(d["z"]), _h_cub(case), d["R"], **kwargs
    )
    return [
        (r.x, _vec(d["xUpdate"])),
        (r.P, d["PUpdate"]),
        (r.y, _vec(d["innov"])),
        (r.S, d["Pzz"]),
        (r.K, d["W"]),
    ]


class TestCubKalUpdateAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_cub_update.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_ckf_update_pairs(case), CKF_UPDATE_TOL)


# ---------------------------------------------------------------- discCubKalPred


def _f4(x):
    return np.array(
        [
            x[0] + _T * x[1] + 0.01 * x[0] ** 2,
            x[1] - 0.02 * x[0],
            x[2] + _T * x[3],
            x[3] + 0.05 * np.sin(x[2]),
        ]
    )


def _ckf_predict_pairs(case):
    d = _load("filters_cub_predict.csv")[case]
    f = _f4 if "nl4" in case else _f2
    points, weights = d["xi"].T, _vec(d["w"])
    if case.startswith("third"):
        unit, wts = ckf_spherical_cubature_points(len(d["xPrev"]))
        np.testing.assert_allclose(unit, points, rtol=0, atol=1e-15)
        np.testing.assert_allclose(wts, weights, rtol=0, atol=1e-15)
        kwargs = {}
    else:
        kwargs = {"points": points, "weights": weights}
    r = ckf_predict(_vec(d["xPrev"]), d["PPrev"], f, d["Q"], **kwargs)
    return [(r.x, _vec(d["xPred"])), (r.P, d["PPred"])]


class TestDiscCubKalPredAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_cub_predict.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_ckf_predict_pairs(case), CKF_PREDICT_TOL)


# -------------------------------------------------------- KalmanFIRSmootherCoeffs


def _fir_pairs(case):
    d = _load("filters_fir_coeffs.csv")[case]
    kd = int(d["kD"][0, 0])
    r = kalman_fir_smoother_coeffs(
        _slices(d, "H"), _slices(d, "F"), _slices(d, "R"), _slices(d, "Q"), kd - 1
    )
    return [(r.a, _slices(d, "A")), (r.b, _slices(d, "B")), (r.p_kn, d["PkN"])]


class TestKalmanFIRSmootherCoeffsAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_fir_coeffs.csv"))
    def test_matches_matlab(self, case):
        _assert_pairs(_fir_pairs(case), FIR_COEFFS_TOL)


# ------------------------------------------------------- sqrtInfoBatchSmoother


def _smoother_inputs(d):
    """pytcl arguments for the smoother, plus the 1-based kD (or None)."""
    kd = int(d["kD"][0, 0]) if d["kD"].size else None
    gamma = _slices(d, "Gamma") if "Gamma_1" in d else None
    u = None if d["u"].size == 0 else d["u"]
    return (
        (
            _vec(d["ySqrtPred"]),
            d["PInvSqrtPred"],
            d["z"],
            u,
            _slices(d, "H") if "H_2" in d else d["H_1"],
            _slices(d, "F") if "F_2" in d else d["F_1"],
            _slices(d, "SR") if "SR_2" in d else d["SR_1"],
            _slices(d, "SQ") if "SQ_2" in d else d["SQ_1"],
        ),
        gamma,
        kd,
    )


def _info_form(y_sqrt, p_inv_sqrt):
    """State and information matrix, invariant to the orthogonal ambiguity."""
    x = np.linalg.solve(p_inv_sqrt, y_sqrt)
    return x, p_inv_sqrt.T @ p_inv_sqrt


def _smoother_columns(d, variant, kd):
    y = d[f"{variant}_y"]
    if kd is not None:
        return [(y.ravel(), d[f"{variant}_PInv_1"])]
    return [(y[:, k], d[f"{variant}_PInv_{k + 1}"]) for k in range(y.shape[1])]


def _smoother_pairs(case, variant):
    d = _load("filters_sqrt_info_smoother.csv")[case]
    args, gamma, kd = _smoother_inputs(d)
    r = sqrt_info_batch_smoother(*args, gamma=gamma, k_d=None if kd is None else kd - 1)
    if kd is not None:
        ys, ps = [r.y_sqrt], [r.p_inv_sqrt]
    else:
        n = r.y_sqrt.shape[1]
        ys = [r.y_sqrt[:, k] for k in range(n)]
        ps = [r.p_inv_sqrt[:, :, k] for k in range(n)]
    pairs = []
    for y, p, (y_m, p_m) in zip(ys, ps, _smoother_columns(d, variant, kd), strict=True):
        x_py, info_py = _info_form(y, p)
        x_m, info_m = _info_form(y_m, p_m)
        pairs += [(x_py, x_m), (info_py, info_m)]
    return pairs


class TestSqrtInfoBatchSmootherAgainstMatlab:
    # The shipped sqrtInfoBatchSmoother.m has two defects (see the port's
    # Notes). capture_filters.m generates two shims from its text: 'idx' fixes
    # the Rw/Rwx index only, 'idxu' also drops u from the smoothing step.
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("filters_sqrt_info_smoother.csv"))
    def test_matches_matlab_with_upstream_defects_fixed(self, case):
        _assert_pairs(_smoother_pairs(case, "idxu"), SMOOTHER_TOL)

    @pytest.mark.matlab_validated
    def test_index_fix_alone_suffices_without_control(self):
        _assert_pairs(_smoother_pairs("cv2_nou", "idx"), SMOOTHER_TOL)

    @pytest.mark.matlab_validated
    def test_control_entry_defect_in_matlab(self):
        # With control, the index-only shim disagrees with the corrected
        # recursion that pytcl (and MATLAB 'idxu') implement.
        gap = _max_gap(_smoother_pairs("cv2_u", "idx"))
        assert gap > CONTROL_DEFECT_FLOOR

    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", ["cv2_nou", "cv2_u"])
    def test_shipped_matlab_is_degenerate_before_the_last_step(self, case):
        # The shipped file's first smoothed step consumes never-written zeros,
        # which makes its information root singular (NaN state at step 1); the
        # last step is the plain forward update and agrees.
        d = _load("filters_sqrt_info_smoother.csv")[case]
        assert np.isnan(d["shipped_y"][:, 0]).all()
        args, gamma, kd = _smoother_inputs(d)
        r = sqrt_info_batch_smoother(*args, gamma=gamma, k_d=kd)
        x_py, info_py = _info_form(r.y_sqrt[:, -1], r.p_inv_sqrt[:, :, -1])
        x_m, info_m = _info_form(d["shipped_y"][:, -1], d["shipped_PInv_5"])
        _assert_pairs([(x_py, x_m), (info_py, info_m)], SMOOTHER_TOL)
