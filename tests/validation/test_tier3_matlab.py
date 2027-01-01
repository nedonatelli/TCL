"""Special functions, polynomials and matrix routines against MATLAB fixtures.

Reference values captured from the Tracker Component Library (commit
a9acd8f) by scripts/matlab_capture/capture_tier3.m. No MEX file was involved:
``wrapRange``, ``NALegendreCosRat``, ``normHelmholtz`` and ``matrixRank`` have
C++ sources but no compiled MEX in ``0_Compiled_Code``, so the ``.m`` files ran.

Fixture format: one line per quantity, ``case,key,nRow,nCol,v1,v2,...`` with
values row-major.
"""

import importlib.util
import math
import warnings
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from pytcl.core.array_utils import wrap_to_range
from pytcl.gravity.spherical_harmonics import na_legendre_cos_rat, norm_helmholtz
from pytcl.mathematical_functions.basic_matrix.decompositions import (
    chol_semi_def,
    null_space,
)
from pytcl.mathematical_functions.basic_matrix.special_matrices import (
    commutation_matrix,
    duplication_matrix,
    elimination_matrix,
)
from pytcl.mathematical_functions.combinatorics.combinatorics import (
    bell_number,
    catalan_number,
    subfactorial,
)
from pytcl.mathematical_functions.geometry.geometry import triangle_area
from pytcl.mathematical_functions.special_functions.debye import debye
from pytcl.mathematical_functions.special_functions.elliptic import jacobi_elliptic
from pytcl.mathematical_functions.special_functions.marcum_q import marcum_q
from pytcl.performance_evaluation.estimation_metrics import nees, rmse
from pytcl.static_estimation.least_squares import total_least_squares
from pytcl.transponders.ais import nmea_checksum

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

_HAS_MPMATH = importlib.util.find_spec("mpmath") is not None


@cache
def _load(name):
    out = {}
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        case, key, nrow, ncol, *vals = line.split(",")
        arr = np.array([float(v) for v in vals], dtype=np.float64)
        out.setdefault(case, {})[key] = arr.reshape(int(nrow), int(ncol))
    return out


# A dropped capture case must fail here, not shrink the parametrization.
_EXPECTED_CASES = {
    "tier3_jacobi.csv": 11,
    "tier3_na_legendre.csv": 12,
    "tier3_norm_helmholtz.csv": 10,
    "tier3_wrap_range.csv": 7,
    "tier3_marcum_q.csv": 1,
    "tier3_debye.csv": 7,
    "tier3_chol_semi_def.csv": 15,
    "tier3_nullspace.csv": 8,
    "tier3_tls.csv": 5,
    "tier3_matrix_ops.csv": 24,
    "tier3_combinatorics.csv": 3,
    "tier3_triangle_area.csv": 10,
    "tier3_nmea.csv": 17,
    "tier3_nees_rmse.csv": 4,
}


def _cases(name):
    data = _load(name)
    assert len(data) == _EXPECTED_CASES[name], (
        f"{name}: {len(data)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return data


class TestJacobiEllipticAgainstMatlab:
    # MATLAB's m is the parameter (modulus squared), the same as pytcl's and
    # scipy's: kc = 1 - m in the Bulirsch algorithm. Measured max disagreement
    # 2.9e-15 over x in [-5, 5] and 11 values of m from -3 to 4 (including
    # m = 1 and the reciprocal and imaginary modulus regimes).
    ATOL = 1.5e-14

    def test_matches_for_every_real_parameter(self):
        cases = _cases("tier3_jacobi.csv").values()
        assert any(c["m"][0, 0] < 0 for c in cases)
        assert any(c["m"][0, 0] > 1 for c in cases)
        for case in cases:
            sn, cn, dn = jacobi_elliptic(case["x"][0], case["m"][0, 0])
            np.testing.assert_allclose(sn, case["sn"][0], rtol=0, atol=self.ATOL)
            np.testing.assert_allclose(cn, case["cn"][0], rtol=0, atol=self.ATOL)
            np.testing.assert_allclose(dn, case["dn"][0], rtol=0, atol=self.ATOL)

    def test_array_mixing_regimes_matches_scalar_calls(self):
        cases = list(_cases("tier3_jacobi.csv").values())
        m = np.array([c["m"][0, 0] for c in cases])
        x = np.full(m.shape, 0.7)
        sn, cn, dn = jacobi_elliptic(x, m)
        for k, c in enumerate(cases):
            i = int(np.flatnonzero(c["x"][0] == 0.7)[0])
            assert sn[k] == pytest.approx(c["sn"][0, i], rel=0, abs=self.ATOL)
            assert cn[k] == pytest.approx(c["cn"][0, i], rel=0, abs=self.ATOL)
            assert dn[k] == pytest.approx(c["dn"][0, i], rel=0, abs=self.ATOL)

    def test_scalar_inputs_return_scalars(self):
        for m in (-0.5, 0.3, 1.5):
            for out in jacobi_elliptic(0.4, m):
                assert np.ndim(out) == 0


def _check_lower_triangular(name, args_fn, fn, keys):
    # Measured max disagreement 0.0 (bit-identical) on every case. A one-ulp
    # change in sin/cos moves entries that cancel (d2P[1, 1] at theta = 1e-3)
    # by 2.7e-10 relative, but by 5e-16 relative to the array maximum, so the
    # absolute floor is scaled by the array's largest entry.
    for case in _cases(name).values():
        args = args_fn(case["args"][0])
        for key, got in zip(keys, fn(*args), strict=True):
            ref = case[key]
            np.testing.assert_allclose(
                got, ref, rtol=1e-11, atol=1e-13 * np.abs(ref).max()
            )


class TestNALegendreCosRatAgainstMatlab:
    def test_matches_all_derivative_orders(self):
        _check_lower_triangular(
            "tier3_na_legendre.csv",
            lambda a: (a[0], int(a[1]), a[2]),
            na_legendre_cos_rat,
            ("P", "dP", "d2P"),
        )

    def test_scaled_high_degree_case_is_present(self):
        scaled = [
            c
            for c in _cases("tier3_na_legendre.csv").values()
            if c["args"][0, 2] == 1e-280
        ]
        assert len(scaled) == 2


class TestNormHelmholtzAgainstMatlab:
    def test_matches_all_derivative_orders(self):
        _check_lower_triangular(
            "tier3_norm_helmholtz.csv",
            lambda a: (a[0], int(a[1]), a[2]),
            norm_helmholtz,
            ("H", "dH", "d2H", "d3H"),
        )


class TestWrapRangeAgainstMatlab:
    def test_matches_except_documented_cases(self):
        deviations = 0
        snapped = 0
        for case in _cases("tier3_wrap_range.csv").values():
            lo, hi = case["range"][0]
            vals, expected = case["vals"][0], case["out"][0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                got = wrap_to_range(vals, lo, hi)
            for v, g, e in zip(vals, got, expected, strict=True):
                if np.isnan(e):
                    assert np.isnan(g)
                    continue
                assert lo <= g < hi, (lo, hi, v, g)
                if g == e:
                    continue
                if e >= hi:
                    # Documented deviation: MATLAB returns `high` for a value
                    # just below `low`; pytcl returns `low`.
                    assert g == lo, (lo, hi, v, g)
                    deviations += 1
                else:
                    # MATLAB's mod snaps a result within an ulp of the period
                    # to 0; pytcl keeps the exact remainder.
                    assert abs(g - e) <= np.spacing(hi - lo), (lo, hi, v, g, e)
                    snapped += 1
        assert deviations == 6
        assert snapped == 1


def _marcum():
    case = _cases("tier3_marcum_q.csv")["grid"]
    return tuple(case[k][0] for k in ("mu", "alpha", "beta", "Q", "oneMinus", "warned"))


def _marcum_pytcl(mu, alpha, beta):
    return np.array(
        [marcum_q(a, b, int(m)) for m, a, b in zip(mu, alpha, beta, strict=True)]
    )


class TestMarcumQAgainstMatlab:
    # Measured max absolute disagreement 3.2e-12 on every row where MATLAB did
    # not warn (Benton's series stops at eps(1 - Q)), so MATLAB is accurate
    # only to ~1e-12 absolute: its relative error is 2.3e-9 at Q > 1e-3 and
    # 4.5e-4 near Q = 1e-8.
    ATOL = 2e-11

    def test_grid_has_expected_size(self):
        assert _marcum()[0].size == 342

    def test_matches_where_matlab_converged(self):
        mu, alpha, beta, q, one_minus, warned = _marcum()
        ok = (warned == 0) & (beta > 0)
        got = _marcum_pytcl(mu[ok], alpha[ok], beta[ok])
        np.testing.assert_allclose(got, q[ok], rtol=0, atol=self.ATOL)
        np.testing.assert_allclose(1.0 - got, one_minus[ok], rtol=0, atol=self.ATOL)

    def test_alpha_zero_is_relatively_exact(self):
        # Both sides reduce to the regularized gamma function; measured max
        # relative disagreement 4.4e-14 (including values near 1e-310).
        mu, alpha, beta, q, _, _ = _marcum()
        sel = (alpha == 0) & (beta > 0)
        assert sel.sum() > 30
        got = _marcum_pytcl(mu[sel], alpha[sel], beta[sel])
        np.testing.assert_allclose(got, q[sel], rtol=2e-13, atol=0)

    def test_matlab_loses_the_deep_tail(self):
        # MATLAB computes Q as 1 - P, so below ~1e-16 it returns 0 or noise.
        # pytcl's value there is checked against mpmath in the next test.
        mu, alpha, beta, q, _, warned = _marcum()
        sel = (warned == 0) & (alpha > 0) & (beta > 0)
        got = _marcum_pytcl(mu[sel], alpha[sel], beta[sel])
        deep = (got < 1e-17) & (got > 1e-300)
        assert deep.sum() == 93
        assert np.all(q[sel][deep] < 2e-15)
        wrong = np.abs(q[sel][deep] - got[deep]) > 0.5 * got[deep]
        assert wrong.all()

    @pytest.mark.independent_oracle
    def test_matlab_warns_for_large_alpha_and_pytcl_stays_accurate(self):
        # Benton's loop is capped at 5000 iterations, so alpha >= 200 warns.
        """Reference: scipy.stats.ncx2; inputs: alpha >= 200, where MATLAB warns."""
        mu, alpha, beta, q, _, warned = _marcum()
        big = (warned == 1) & (alpha >= 200)
        assert big.sum() == 80
        assert np.all(alpha[(warned == 1) & (beta > 0)] >= 200)
        from scipy.stats import ncx2

        sel = big & (beta - alpha <= 6) & (beta - alpha >= -8)
        got = _marcum_pytcl(mu[sel], alpha[sel], beta[sel])
        ref = ncx2.sf(beta[sel] ** 2, 2 * mu[sel], alpha[sel] ** 2)
        # Measured max relative disagreement with scipy: 4.0e-14 for pytcl,
        # 1.4e-3 for MATLAB's (capped) series.
        np.testing.assert_allclose(got, ref, rtol=2e-13, atol=0)
        assert np.max(np.abs(q[sel] - ref) / ref) > 1e-4

    def test_beta_zero_matlab_returns_zero(self):
        # Q_mu(alpha, 0) = 1. MATLAB's MarcumQ returns 0 (with a warning)
        # for alpha > 0 and beta = 0; with alpha = 0 it returns 1.
        mu, alpha, beta, q, _, warned = _marcum()
        sel = (beta == 0) & (alpha > 0)
        assert sel.sum() == 2
        assert np.all(q[sel] == 0.0)
        assert np.all(warned[sel] == 1)
        np.testing.assert_array_equal(
            _marcum_pytcl(mu[sel], alpha[sel], beta[sel]), 1.0
        )

    @pytest.mark.independent_oracle
    @pytest.mark.skipif(not _HAS_MPMATH, reason="mpmath not installed")
    def test_pytcl_matches_mpmath_in_the_deep_tail(self):
        """Reference: 40-digit mpmath; inputs: 180 deep-tail points."""
        import mpmath

        mu, alpha, beta, q, _, warned = _marcum()
        sel = (alpha > 0) & (alpha <= 30) & (beta > 0) & (warned == 0)
        assert sel.sum() == 180
        with mpmath.workdps(40):
            for m, a, b, mq in zip(mu[sel], alpha[sel], beta[sel], q[sel], strict=True):
                exact = _mp_marcum_q(int(m), a, b)
                if exact < mpmath.mpf("1e-300"):
                    assert marcum_q(a, b, int(m)) < 1e-300
                    continue
                got = float(marcum_q(a, b, int(m)))
                # Measured max relative error 3.8e-14 over 180 grid rows.
                assert abs(got - float(exact)) <= 2e-13 * float(exact), (m, a, b)
                if exact < mpmath.mpf("1e-16"):
                    assert abs(mq - float(exact)) > 0.5 * float(exact)


def _mp_marcum_q(m, a, b):
    import mpmath

    lam = mpmath.mpf(a) ** 2 / 2
    x = mpmath.mpf(b) ** 2 / 2
    total = mpmath.mpf(0)
    k = 0
    kmin = int(mpmath.sqrt(lam * x) + lam) + 50
    while True:
        weight = mpmath.exp(-lam + k * mpmath.log(lam) - mpmath.loggamma(k + 1))
        term = weight * mpmath.gammainc(m + k, x, mpmath.inf, regularized=True)
        total += term
        k += 1
        if k > kmin and term < mpmath.mpf(10) ** -45 * total:
            return total


class TestDebyeAgainstMatlab:
    # MATLAB's Debye returns the raw integral int_0^x t^n/(exp(t)-1) dt;
    # pytcl's is normalized, D_n = n/x^n * integral. Overlap: kind 1,
    # n = 1..12, x from -20 to 700. kind 2 and ulim are not ported.
    # Measured max relative disagreement 9.7e-15 for |x| >= 0.01.
    RTOL = 5e-14
    # MATLAB's adaptive integral loses accuracy for small x (measured max
    # relative disagreement 3.2e-11 at x = 1e-6, n = 1).
    SMALL_RTOL = 2e-10

    def test_matches_after_normalization(self):
        for case in _cases("tier3_debye.csv").values():
            n = int(case["n"][0, 0])
            x, raw = case["x"][0], case["raw"][0]
            nonzero = x != 0
            got = debye(n, x[nonzero]) * x[nonzero] ** n / n
            small = np.abs(x[nonzero]) < 0.01
            np.testing.assert_allclose(
                got[~small], raw[nonzero][~small], rtol=self.RTOL, atol=0
            )
            np.testing.assert_allclose(
                got[small], raw[nonzero][small], rtol=self.SMALL_RTOL, atol=0
            )

    def test_zero_argument_conventions_differ(self):
        # MATLAB defines Debye(0) = 0 (the raw integral); pytcl's normalized
        # D_n(0) = 1.
        for case in _cases("tier3_debye.csv").values():
            n = int(case["n"][0, 0])
            x, raw = case["x"][0], case["raw"][0]
            assert raw[x == 0][0] == 0.0
            assert debye(n, 0.0)[0] == 1.0

    @pytest.mark.independent_oracle
    @pytest.mark.skipif(not _HAS_MPMATH, reason="mpmath not installed")
    def test_pytcl_is_closer_to_mpmath_at_small_x(self):
        """Reference: 30-digit mpmath quadrature; inputs: x = 1e-6."""
        import mpmath

        case = _cases("tier3_debye.csv")["debye1"]
        x = case["x"][0]
        i = int(np.flatnonzero(x == 1e-6)[0])
        with mpmath.workdps(30):
            exact = mpmath.quad(lambda t: t / mpmath.expm1(t), [0, mpmath.mpf(1e-6)])
        exact = float(exact)
        matlab_err = abs(case["raw"][0][i] - exact) / exact
        pytcl_err = abs(debye(1, 1e-6)[0] * 1e-6 - exact) / exact
        assert matlab_err > 1e-11
        assert pytcl_err < 1e-14


_WELL_CONDITIONED = ("pd1", "zero1", "pd3", "pivot2", "pd5", "zero3", "lead_zero")
_RANK_DEFICIENT = ("rank2of4", "rank2of3", "rank1of3", "lead_zero", "zero3")


class TestCholSemiDefAgainstMatlab:
    # cholSemiDef(A, 'lower') (method 0: ldl then tria). pytcl returns the
    # lower factor by default; MATLAB's default is 'upper'. Same contract on
    # positive semi-definite input, different algorithm (Cholesky, falling
    # back to an eigendecomposition and QR). Measured max |L - L_matlab|:
    # 1.1e-16 (well conditioned), 5.9e-15 (hilb6, cond 1.5e7) and 6.1e-11
    # (hilb10, cond 1.6e13) on an Apple M-series machine; 3.7e-14 (hilb6) on
    # every CI runner. The ill-conditioned factors are only determined to
    # about cond(A) * eps, so their bounds leave room for BLAS differences;
    # the reconstruction check is the tight one. Max |L L' - A|: 1.1e-14
    # (pytcl) and 1.3e-14 (MATLAB).
    L_ATOL = 1e-13
    L_ATOL_ILL: ClassVar[dict] = {"hilb6": 2e-13, "hilb10": 2e-9}
    RECON_ATOL = 5e-14

    def test_well_conditioned_factor_is_identical(self):
        data = _cases("tier3_chol_semi_def.csv")
        for name in _WELL_CONDITIONED:
            got = chol_semi_def(data[name]["A"])
            np.testing.assert_allclose(
                got, data[name]["lower"], rtol=0, atol=self.L_ATOL
            )
            up = chol_semi_def(data[name]["A"], upper=True)
            np.testing.assert_allclose(
                up, data[name]["upper"], rtol=0, atol=self.L_ATOL
            )

    @pytest.mark.parametrize("name", ["hilb6", "hilb10"])
    def test_ill_conditioned_factor(self, name):
        data = _cases("tier3_chol_semi_def.csv")
        a = data[name]["A"]
        got = chol_semi_def(a)
        np.testing.assert_allclose(
            got, data[name]["lower"], rtol=0, atol=self.L_ATOL_ILL[name]
        )
        np.testing.assert_allclose(got @ got.T, a, rtol=0, atol=self.RECON_ATOL)

    def test_chol_semi_def_rank_deficient(self):
        # A rank-deficient factor is not unique, so compare the contract:
        # lower triangular, non-negative diagonal, L L' = A, on both sides.
        # pytcl's near-zero pivots are eigenvalue noise (measured max 4.0e-7),
        # where MATLAB's are exactly 0.
        data = _cases("tier3_chol_semi_def.csv")
        for name in _RANK_DEFICIENT:
            a = data[name]["A"]
            ref = data[name]["lower"]
            got = chol_semi_def(a)
            for factor in (got, ref):
                assert np.max(np.abs(np.triu(factor, 1))) == 0.0
                assert np.all(np.diag(factor) >= 0.0)
                np.testing.assert_allclose(
                    factor @ factor.T, a, rtol=0, atol=self.RECON_ATOL
                )
            rank = np.linalg.matrix_rank(a)
            assert np.sum(np.diag(got) > 1e-5) <= rank
            assert np.max(np.abs(got @ got.T - ref @ ref.T)) <= self.RECON_ATOL
            assert np.max(np.diag(got)[np.diag(got) <= 1e-5], initial=0.0) < 5e-6

    def test_slightly_indefinite_is_floored_like_matlab(self):
        # neg_tiny = B B' - 1e-14 I: eigenvalue -1e-14, inside pytcl's
        # tolerance band, floored by both. Measured max |L L'_pytcl - L L'_matlab| 8.0e-15.
        case = _cases("tier3_chol_semi_def.csv")["neg_tiny"]
        got = chol_semi_def(case["A"])
        ref = case["lower"]
        np.testing.assert_allclose(
            got @ got.T, ref @ ref.T, rtol=0, atol=self.RECON_ATOL
        )

    @pytest.mark.independent_oracle
    def test_indefinite_raises_where_matlab_returns_a_wrong_factor(self):
        """Reference: scipy.linalg.eigvalsh (a negative eigenvalue means no
        real factor exists); inputs: two indefinite matrices MATLAB factors."""
        # Deliberate deviation: MATLAB floors a negative pivot and returns a
        # factor with L L' far from A; pytcl raises.
        from scipy.linalg import eigvalsh

        data = _cases("tier3_chol_semi_def.csv")
        for name, matlab_error in (("indef_diag", 1.0), ("indef_2", 3.5)):
            a, ref = data[name]["A"], data[name]["lower"]
            assert eigvalsh(a).min() < 0
            assert np.max(np.abs(ref @ ref.T - a)) == pytest.approx(
                matlab_error, abs=1e-12
            )
            with pytest.raises(np.linalg.LinAlgError):
                chol_semi_def(a)


class TestNullspaceAgainstMatlab:
    # Projector N N' (unique) is compared, not the basis. Measured max
    # disagreement 3.3e-16.
    ATOL = 2e-15

    @pytest.mark.parametrize("algorithm", ["default", "algorithm3"])
    def test_nullspace_invariant(self, algorithm):
        right, left = ("R", "L") if algorithm == "default" else ("R3", "L3")
        for name, case in _cases("tier3_nullspace.csv").items():
            if algorithm == "default" and name == "near_tol":
                continue
            a = case["A"]
            n_right = null_space(a)
            n_left = null_space(a.T)
            ref_r, ref_l = case[right], case[left]
            assert n_right.shape[1] == ref_r.shape[1], name
            assert n_left.shape[1] == ref_l.shape[0], name
            np.testing.assert_allclose(
                n_right @ n_right.T, ref_r @ ref_r.T, rtol=0, atol=self.ATOL
            )
            np.testing.assert_allclose(
                n_left @ n_left.T, ref_l.T @ ref_l, rtol=0, atol=self.ATOL
            )
            np.testing.assert_allclose(a @ n_right, 0.0, rtol=0, atol=1e-13)

    def test_default_rank_tolerance_differs_from_matlab_default(self):
        # matrixRank's default (algorithm 0) uses eps(norm(A, 1)); pytcl uses
        # max(m, n) * eps * s_max, which is matrixRank algorithm 3. For
        # diag([1, 3e-16]) the default counts rank 2, algorithm 3 and pytcl
        # rank 1.
        case = _cases("tier3_nullspace.csv")["near_tol"]
        assert case["R"].shape[1] == 0
        assert case["R3"].shape[1] == 1
        assert null_space(case["A"]).shape[1] == 1

    def test_single_row_matrix_matlab_errors(self):
        # nullspace([1 2 3]) errors in MATLAB (matrixRank.m line 41); pytcl
        # returns the orthogonal complement.
        v = np.array([[1.0, 2.0, 3.0]])
        n = null_space(v)
        np.testing.assert_allclose(
            n @ n.T, np.eye(3) - v.T @ v / 14.0, rtol=0, atol=self.ATOL
        )


class TestTotalLeastSquaresAgainstMatlab:
    # Single right-hand side, no weights (MATLAB's d and t are not ported).
    # Measured max disagreement 6.7e-16 in x and 2.8e-17 in the corrections.
    X_ATOL = 3e-15
    E_ATOL = 2e-15

    def test_solution_and_corrections(self):
        for case in _cases("tier3_tls.csv").values():
            result = total_least_squares(case["A"], case["b"][:, 0])
            np.testing.assert_allclose(
                result.x, case["X"][:, 0], rtol=0, atol=self.X_ATOL
            )
            np.testing.assert_allclose(
                result.residuals_A, case["E0"], rtol=0, atol=self.E_ATOL
            )
            np.testing.assert_allclose(
                result.residuals_b, case["R0"][:, 0], rtol=0, atol=self.E_ATOL
            )
            corrected = (case["A"] + result.residuals_A) @ result.x
            np.testing.assert_allclose(
                corrected, case["b"][:, 0] + result.residuals_b, rtol=0, atol=1e-13
            )


class TestSpecialMatricesAgainstMatlab:
    def _matrices(self, prefix):
        return {
            name: next(iter(case.values()))
            for name, case in _cases("tier3_matrix_ops.csv").items()
            if name.startswith(prefix)
        }

    def test_commutation_matrix(self):
        mats = self._matrices("K_")
        assert len(mats) == 8
        for name, ref in mats.items():
            _, m, n = name.split("_")
            np.testing.assert_array_equal(commutation_matrix(int(m), int(n)), ref)

    def test_duplication_matrix(self):
        mats = self._matrices("D_")
        assert len(mats) == 8
        for name, ref in mats.items():
            np.testing.assert_array_equal(
                duplication_matrix(int(name.split("_")[1])), ref
            )

    def test_elimination_matrix(self):
        mats = self._matrices("L_")
        assert len(mats) == 8
        for name, ref in mats.items():
            np.testing.assert_array_equal(
                elimination_matrix(int(name.split("_")[1])), ref
            )


def _row(case, key):
    return case[key][0]


class TestBellNumberAgainstMatlab:
    # MATLAB returns literal table entries (parsed to the nearest double) for
    # n <= 218, so it equals float(exact) there; from n = 219 the value passes
    # realmax and MATLAB returns Inf, including via its recurrence branch.
    def test_matches_table(self):
        case = _cases("tier3_combinatorics.csv")["bell"]
        n, val = _row(case, "n"), _row(case, "val")
        assert len(n) == 49
        for ni, vi in zip(n.astype(int), val, strict=True):
            exact = bell_number(int(ni))
            if exact < 2**53:
                assert vi == exact
            elif exact < 2**1024:
                assert vi == float(exact)
            else:
                assert np.isinf(vi)

    def test_beyond_double_exact(self):
        # Aitken's triangle is an independent exact computation.
        row = [1]
        triangle = {0: 1}
        for n in range(1, 61):
            new = [row[-1]]
            for v in row:
                new.append(new[-1] + v)
            row = new
            triangle[n] = row[0]
        assert triangle[22] < 2**53 < triangle[23]
        for n in (23, 30, 40, 60):
            assert bell_number(n) == triangle[n]
            assert float(bell_number(n)) != bell_number(n)


class TestCatalanNumberAgainstMatlab:
    # MATLAB multiplies a rounded ratio by binomial(2n, n), so it is exact only
    # while the product is below 2^53 (n <= 30). Measured max relative
    # disagreement 1.1e-15 over n up to 150 against pytcl's exact integer.
    # The two-argument ballot form C(p, q) is not ported.
    RTOL = 4e-15

    def test_matches(self):
        case = _cases("tier3_combinatorics.csv")["catalan"]
        n, val = _row(case, "n"), _row(case, "val")
        assert len(n) == 44
        for ni, vi in zip(n.astype(int), val, strict=True):
            exact = catalan_number(int(ni))
            if exact < 2**53:
                assert vi == exact
            else:
                assert vi == pytest.approx(float(exact), rel=self.RTOL, abs=0)

    def test_beyond_double_exact(self):
        for n in (31, 40, 60, 100, 150):
            exact = math.comb(2 * n, n) // (n + 1)
            assert catalan_number(n) == exact
            assert catalan_number(n) * (n + 1) == math.comb(2 * n, n)
            assert exact > 2**53


class TestSubfactorialAgainstMatlab:
    # MATLAB evaluates round(exp(gammaln(n+1) - 1)): exact through n = 17, off
    # by up to a few 1e-14 relative from n = 18 even while the value is below
    # 2^53 (measured max 2.6e-14 over the captured n up to 170). It returns 0
    # for n = 0 where the subfactorial is 1; pytcl keeps the standard value.
    RTOL = 1e-13

    def test_matches(self):
        case = _cases("tier3_combinatorics.csv")["subfactorial"]
        n, val = _row(case, "n"), _row(case, "val")
        assert len(n) == 45
        for ni, vi in zip(n.astype(int), val, strict=True):
            exact = subfactorial(int(ni))
            if ni == 0:
                assert exact == 1
                assert vi == 0
            elif ni <= 17:
                assert vi == exact
            else:
                assert vi == pytest.approx(float(exact), rel=self.RTOL, abs=0)

    def test_beyond_double_exact(self):
        for n in (18, 19, 20, 25, 40, 100):
            inclusion_exclusion = sum(
                (-1) ** k * (math.factorial(n) // math.factorial(k))
                for k in range(n + 1)
            )
            assert subfactorial(n) == inclusion_exclusion
        assert subfactorial(19) == 44750731559645106
        case = _cases("tier3_combinatorics.csv")["subfactorial"]
        n, val = _row(case, "n"), _row(case, "val")
        matlab19 = int(val[list(n.astype(int)).index(19)])
        assert matlab19 != subfactorial(19)


class TestTriangleAreaAgainstMatlab:
    # MATLAB sums the six rounded products x*y with accurateSum, so it loses
    # the area when the vertices sit far from the origin (cases tri5, tri6 and
    # tri8); pytcl differences the vertices first and is checked against exact
    # rational arithmetic. MATLAB is two-dimensional only. Measured max relative
    # disagreement on the well conditioned cases 1.4e-16; the gradient dAdv1 is
    # bit-identical.
    RTOL = 6e-16
    WELL_CONDITIONED = ("tri0", "tri1", "tri2", "tri3", "tri4", "tri7", "tri9")

    @staticmethod
    def _exact(case):
        (x1, y1), (x2, y2), (x3, y3) = (
            [Fraction(float(c)) for c in case[k][:, 0]] for k in ("v1", "v2", "v3")
        )
        return (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)) / 2

    def test_signed_and_positive(self):
        data = _cases("tier3_triangle_area.csv")
        for name in self.WELL_CONDITIONED:
            case = data[name]
            v = [case[k][:, 0] for k in ("v1", "v2", "v3")]
            assert triangle_area(*v) == pytest.approx(
                case["A"][0, 0], rel=self.RTOL, abs=0
            )
            assert triangle_area(*v, only_positive=True) == pytest.approx(
                case["Apos"][0, 0], rel=self.RTOL, abs=0
            )

    @pytest.mark.independent_oracle
    def test_far_from_origin_matches_exact_not_matlab(self):
        """Reference: exact rational arithmetic; inputs: triangles far from the origin."""
        data = _cases("tier3_triangle_area.csv")
        for name in ("tri5", "tri6", "tri8"):
            case = data[name]
            v = [case[k][:, 0] for k in ("v1", "v2", "v3")]
            exact = self._exact(case)
            # measured max disagreement 1.0e-16 against the exact value
            assert triangle_area(*v) == pytest.approx(float(exact), rel=5e-16, abs=0)
            assert abs(case["A"][0, 0] - float(exact)) > 1e-5 * abs(float(exact))

    def test_gradient(self):
        for name, case in _cases("tier3_triangle_area.csv").items():
            v = [case[k][:, 0] for k in ("v1", "v2", "v3")]
            area, grad = triangle_area(*v, return_gradient=True)
            assert area == triangle_area(*v)
            np.testing.assert_array_equal(grad, case["dAdv1"][0])
            _, grad_pos = triangle_area(*v, only_positive=True, return_gradient=True)
            if name == "tri5":
                # MATLAB's lost area has sign 0, which zeroes its gradient
                np.testing.assert_array_equal(case["dAdv1pos"][0], [0.0, 0.0])
                np.testing.assert_array_equal(grad_pos, [-0.5, -0.5])
            else:
                np.testing.assert_array_equal(grad_pos, case["dAdv1pos"][0])

    def test_gradient_requires_2d(self):
        with pytest.raises(ValueError, match="2-D"):
            triangle_area([0, 0, 0], [1, 0, 0], [0, 1, 0], return_gradient=True)


def _xor_hex(body):
    value = 0
    for byte in body:
        value ^= byte
    return format(value, "02X")


class TestNmeaChecksumAgainstMatlab:
    @staticmethod
    def _text(case, key):
        return "".join(chr(int(c)) for c in case[key].ravel())

    def test_first_star_and_trailing_text(self):
        # Trailing '*', text and further markers after the checksum are ignored
        data = _cases("tier3_nmea.csv")
        for name, expected in (
            ("nmea13", "41"),
            ("nmea14", "1D"),
            ("nmea15", "5C"),
            ("nmea16", "4B"),
        ):
            assert self._text(data[name], "checksum") == expected
            assert nmea_checksum(self._text(data[name], "sentence")) == expected

    def test_valid_sentences(self):
        checked = 0
        for name, case in _cases("tier3_nmea.csv").items():
            if case["checksum"].size == 0:
                continue
            assert nmea_checksum(self._text(case, "sentence")) == self._text(
                case, "checksum"
            ), name
            checked += 1
        assert checked == 13

    def test_matlab_rejects_pytcl_computes(self):
        # MATLAB returns [] without a leading $ or !, without a '*', under 3
        # characters, or with a '\' TAG block in front; pytcl is lenient by
        # design (a sentence "with or without its trailing *hh", and NMEA 4.10
        # TAG blocks).
        data = _cases("tier3_nmea.csv")
        for name in ("nmea8", "nmea9", "nmea10", "nmea11"):
            assert data[name]["checksum"].size == 0
        assert nmea_checksum(self._text(data["nmea8"], "sentence")) == _xor_hex(
            b"GPGGA,1"
        )
        assert nmea_checksum(self._text(data["nmea9"], "sentence")) == _xor_hex(
            b"GPGGA,1"
        )
        assert nmea_checksum(self._text(data["nmea10"], "sentence")) == "00"
        assert nmea_checksum(self._text(data["nmea11"], "sentence")) == "5C"


class TestNeesAgainstMatlab:
    # calcNEES = mean(nees over samples) / xDim with pinv(P); pytcl.nees is one
    # sample, unnormalized, with inv(P). Measured max relative disagreement
    # 1.5e-15 (per-run case); the bound leaves room for BLAS differences in the
    # inverse-based quadratic form.
    RTOL = 6e-15

    def test_one_run_constant_covariance(self):
        case = _cases("tier3_nees_rmse.csv")["col"]
        x_true, x_est, p = case["xTrue"][:, 0], case["xEst"], case["PEst"]
        per_sample = [nees(x_true, x_est[:, s], p) for s in range(x_est.shape[1])]
        assert np.mean(per_sample) / 3 == pytest.approx(
            case["nees"][0, 0], rel=self.RTOL, abs=0
        )

    def test_one_run_per_sample_covariance(self):
        case = _cases("tier3_nees_rmse.csv")["per"]
        n_samp = case["xEst"].shape[1]
        per_sample = [
            nees(
                case["xTrue"][:, s],
                case["xEst"][:, s],
                case["PEst"][:, 3 * s : 3 * s + 3],
            )
            for s in range(n_samp)
        ]
        assert np.mean(per_sample) / 3 == pytest.approx(
            case["nees"][0, 0], rel=self.RTOL, abs=0
        )

    def test_multiple_runs(self):
        case = _cases("tier3_nees_rmse.csv")["runs"]
        n_runs = case["xTrue"].shape[1]
        n_samp = case["xEst"].shape[1] // n_runs
        for k in range(n_runs):
            per_sample = [
                nees(
                    case["xTrue"][:, k],
                    case["xEst"][:, s * n_runs + k],
                    case["PEst"][:, 3 * k : 3 * k + 3],
                )
                for s in range(n_samp)
            ]
            assert np.mean(per_sample) / 3 == pytest.approx(
                case["nees"][0, k], rel=self.RTOL, abs=0
            )

    def test_singular_covariance_raises(self):
        # MATLAB's pinv returns a finite value for a singular covariance
        case = _cases("tier3_nees_rmse.csv")["singular"]
        assert np.isfinite(case["nees"][0, 0])
        with pytest.raises(np.linalg.LinAlgError):
            nees(case["xTrue"][:, 0], case["xEst"][:, 0], case["PEst"])


class TestRmseAgainstMatlab:
    # calcRMSE sums the mean squared error over the state dimension, so for a
    # (samples, xDim) array pytcl's axis=None RMSE is calcRMSE / sqrt(xDim).
    # Measured max relative disagreement 2.2e-16 after the factor.
    RTOL = 2e-15

    def test_one_run_column_truth(self):
        case = _cases("tier3_nees_rmse.csv")["col"]
        est = case["xEst"].T
        truth = np.broadcast_to(case["xTrue"][:, 0], est.shape)
        assert rmse(truth, est) * np.sqrt(3) == pytest.approx(
            case["rmse"][0, 0], rel=self.RTOL, abs=0
        )

    def test_one_run_per_sample_truth(self):
        case = _cases("tier3_nees_rmse.csv")["per"]
        assert rmse(case["xTrue"].T, case["xEst"].T) * np.sqrt(3) == pytest.approx(
            case["rmse"][0, 0], rel=self.RTOL, abs=0
        )

    def test_multiple_runs(self):
        case = _cases("tier3_nees_rmse.csv")["runs"]
        n_runs = case["xTrue"].shape[1]
        est = case["xEst"].reshape(3, -1, n_runs)
        for k in range(n_runs):
            truth = np.broadcast_to(case["xTrue"][:, k], (est.shape[1], 3))
            assert rmse(truth, est[:, :, k].T) * np.sqrt(3) == pytest.approx(
                case["rmse"][0, k], rel=self.RTOL, abs=0
            )
