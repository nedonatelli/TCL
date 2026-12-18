"""Special functions, polynomials and matrix routines against MATLAB fixtures.

Reference values captured from the Tracker Component Library (commit
a9acd8f) by scripts/matlab_capture/capture_tier3.m. No MEX file was involved:
``wrapRange``, ``NALegendreCosRat``, ``normHelmholtz`` and ``matrixRank`` have
C++ sources but no compiled MEX in ``0_Compiled_Code``, so the ``.m`` files ran.

Fixture format: one line per quantity, ``case,key,nRow,nCol,v1,v2,...`` with
values row-major.
"""

import importlib.util
import warnings
from functools import lru_cache
from pathlib import Path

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
from pytcl.mathematical_functions.special_functions.debye import debye
from pytcl.mathematical_functions.special_functions.elliptic import jacobi_elliptic
from pytcl.mathematical_functions.special_functions.marcum_q import marcum_q
from pytcl.static_estimation.least_squares import total_least_squares

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

_HAS_MPMATH = importlib.util.find_spec("mpmath") is not None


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


def _check_triangle(name, args_fn, fn, keys):
    # Measured max disagreement 0.0 (bit-identical) on every case; the
    # relative bound covers a platform that fuses multiply-adds differently.
    for case in _cases(name).values():
        args = args_fn(case["args"][0])
        for key, got in zip(keys, fn(*args), strict=True):
            np.testing.assert_allclose(got, case[key], rtol=1e-11, atol=0)


class TestNALegendreCosRatAgainstMatlab:
    def test_matches_all_derivative_orders(self):
        _check_triangle(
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
        _check_triangle(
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

    def test_matlab_warns_for_large_alpha_and_pytcl_stays_accurate(self):
        # Benton's loop is capped at 5000 iterations, so alpha >= 200 warns.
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

    @pytest.mark.skipif(not _HAS_MPMATH, reason="mpmath not installed")
    def test_pytcl_matches_mpmath_in_the_deep_tail(self):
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

    @pytest.mark.skipif(not _HAS_MPMATH, reason="mpmath not installed")
    def test_pytcl_is_closer_to_mpmath_at_small_x(self):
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
    # 1.1e-16 (well conditioned), 5.9e-15 (hilb6), 6.1e-11 (hilb10, cond
    # 1.6e13); max |L L' - A|: 1.1e-14 (pytcl) and 1.3e-14 (MATLAB).
    L_ATOL = 1e-13
    L_ATOL_HILB6 = 3e-14
    L_ATOL_HILB10 = 3e-10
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

    def test_ill_conditioned_factor(self):
        data = _cases("tier3_chol_semi_def.csv")
        for name, atol in (
            ("hilb6", self.L_ATOL_HILB6),
            ("hilb10", self.L_ATOL_HILB10),
        ):
            a = data[name]["A"]
            got = chol_semi_def(a)
            np.testing.assert_allclose(got, data[name]["lower"], rtol=0, atol=atol)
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
            assert np.max(np.diag(got)[np.diag(got) <= 1e-5], initial=0.0) < 1e-6

    def test_slightly_indefinite_is_floored_like_matlab(self):
        # neg_tiny = B B' - 1e-14 I: eigenvalue -1e-14, inside pytcl's
        # tolerance band, floored by both. Measured max |L L'_pytcl - L L'_matlab| 8.0e-15.
        case = _cases("tier3_chol_semi_def.csv")["neg_tiny"]
        got = chol_semi_def(case["A"])
        ref = case["lower"]
        np.testing.assert_allclose(
            got @ got.T, ref @ ref.T, rtol=0, atol=self.RECON_ATOL
        )

    def test_indefinite_raises_where_matlab_returns_a_wrong_factor(self):
        # Deliberate deviation: MATLAB floors a negative pivot and returns a
        # factor with L L' far from A; pytcl raises.
        data = _cases("tier3_chol_semi_def.csv")
        for name, matlab_error in (("indef_diag", 1.0), ("indef_2", 3.5)):
            a, ref = data[name]["A"], data[name]["lower"]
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
        for name, case in _cases("tier3_tls.csv").items():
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
