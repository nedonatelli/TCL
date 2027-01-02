"""
Tests for matrix decomposition functions.

Tests cover:
- chol_semi_def (semi-definite Cholesky)
- tria (MATLAB tria: triangular square root of A @ A.T)
- pinv_truncated (truncated pseudo-inverse)
- matrix_sqrt (principal matrix square root)
- rank_revealing_qr
- null_space
- range_space
"""

import os
from pathlib import Path

import numpy as np
import pytest

from pytcl.mathematical_functions.basic_matrix.decompositions import (
    chol_semi_def,
    matrix_sqrt,
    null_space,
    pinv_truncated,
    range_space,
    rank_revealing_qr,
    tria,
)

MATLAB_FIXTURES = Path(__file__).parent.parent / "fixtures" / "matlab"
REQUIRE_MATLAB = os.environ.get("PYTCL_REQUIRE_MATLAB_FIXTURES") == "1"


class TestCholSemiDef:
    """Tests for semi-definite Cholesky decomposition."""

    def test_positive_definite(self):
        """Test with positive definite matrix."""
        A = np.array([[4, 2], [2, 3]])
        L = chol_semi_def(A)
        np.testing.assert_allclose(L @ L.T, A, rtol=1e-10)

    def test_positive_semidefinite(self):
        """Test with positive semi-definite (nearly singular) matrix."""
        A = np.array([[4, 2, 0], [2, 1.0001, 0], [0, 0, 1]])
        L = chol_semi_def(A)
        reconstructed = L @ L.T
        np.testing.assert_allclose(reconstructed, A, rtol=1e-3)

    def test_upper_triangular(self):
        """Test upper triangular output."""
        A = np.array([[4, 2], [2, 3]])
        R = chol_semi_def(A, upper=True)
        np.testing.assert_allclose(R.T @ R, A, rtol=1e-10)

    def test_non_square_raises(self):
        """Test non-square matrix raises error."""
        with pytest.raises(
            ValueError, match=r"Expected square matrix, got shape \(2, 3\)"
        ):
            chol_semi_def(np.array([[1, 2, 3], [4, 5, 6]]))


def _tria_fixture_cases():
    path = MATLAB_FIXTURES / "tria.csv"
    if not path.exists():
        if REQUIRE_MATLAB:
            pytest.fail("required MATLAB fixture missing: tria.csv")
        pytest.skip("MATLAB fixture not captured: tria.csv")
    rows = [
        [float(v) for v in line.split(",") if v]
        for line in path.read_text().splitlines()
        if line
    ]
    cases, i = [], 0
    while i < len(rows):
        n, m = int(rows[i][0]), int(rows[i][1])
        A = np.array([r[:m] for r in rows[i + 1 : i + 1 + n]])
        S = np.array([r[: min(n, m)] for r in rows[i + 1 + n : i + 1 + 2 * n]])
        cases.append((A, S))
        i += 1 + 2 * n
    return cases


class TestTria:
    """tria is MATLAB TCL tria: lower triangular S with S @ S.T = A @ A.T."""

    @pytest.mark.matlab_validated
    def test_matches_matlab(self):
        # scripts/matlab_capture/capture_tria.m, MATLAB R2026a, TCL a9acd8f.
        # Before v2.13.0 tria(A) factored A itself: for [[2, 5], [1, 3]] it
        # gave S @ S.T = [[2, 1], [1, 3]] where MATLAB gives A @ A.T.
        for A, S_ref in _tria_fixture_cases():
            S = tria(A)
            n, k = S_ref.shape
            assert S.shape == (n, n)
            np.testing.assert_allclose(S[:, :k], S_ref, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(S[:, k:], 0.0, atol=0)

    @pytest.mark.parametrize("shape", [(2, 2), (3, 5), (4, 7), (5, 5)])
    def test_full_row_rank_is_cholesky_of_product(self, shape):
        # A lower triangular factor with a positive diagonal is unique, so
        # for full row rank A it must be the Cholesky factor of A @ A.T.
        A = np.random.default_rng(5).standard_normal(shape)
        np.testing.assert_allclose(
            tria(A), np.linalg.cholesky(A @ A.T), rtol=1e-12, atol=1e-13
        )

    @pytest.mark.independent_oracle
    def test_single_column(self):
        # tria.m errors here (diag of its n x 1 factor builds a matrix).
        """Reference: the closed form S S' = A A' with S = |A| for one column; inputs: a 3 x 1 matrix MATLAB's tria rejects."""
        A = np.array([[-1.0], [2.0], [-3.0]])
        S = tria(A)
        np.testing.assert_allclose(S @ S.T, A @ A.T, atol=1e-14)
        np.testing.assert_allclose(S[:, 0], [1.0, -2.0, 3.0], atol=1e-15)
        np.testing.assert_allclose(S[:, 1:], 0.0, atol=0)

    def test_stacked_blocks(self):
        rng = np.random.default_rng(6)
        A = rng.standard_normal((3, 4))
        B = rng.standard_normal((3, 2))
        S = tria(np.hstack([A, B]))
        np.testing.assert_allclose(S @ S.T, A @ A.T + B @ B.T, rtol=1e-12)
        assert np.allclose(S, np.tril(S))

    def test_rejects_non_matrix(self):
        with pytest.raises(ValueError, match="2-D"):
            tria(np.ones(3))


class TestPinvTruncated:
    """Tests for truncated pseudo-inverse."""

    def test_full_rank(self):
        """Test with full rank matrix."""
        A = np.array([[1, 2], [3, 4], [5, 6]])
        A_pinv = pinv_truncated(A)
        np.testing.assert_allclose(A @ A_pinv @ A, A, rtol=1e-10)

    def test_rank_truncation(self):
        """Test with explicit rank truncation."""
        A = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]])
        A_pinv = pinv_truncated(A, rank=1)
        assert A_pinv.shape == (3, 3)

    def test_tolerance_truncation(self):
        """Test with tolerance-based truncation."""
        A = np.diag([1, 0.1, 0.001])
        A_pinv = pinv_truncated(A, tol=0.01)
        assert A_pinv.shape == (3, 3)


class TestMatrixSqrt:
    """Tests for principal matrix square root."""

    def test_diagonal_matrix(self):
        """Test with diagonal matrix."""
        A = np.diag([4, 9, 16])
        S = matrix_sqrt(A, method="schur")
        np.testing.assert_allclose(S @ S, A, rtol=1e-10)
        np.testing.assert_allclose(np.diag(S), [2, 3, 4], rtol=1e-10)

    def test_eigenvalue_method(self):
        """Test eigenvalue-based method."""
        A = np.array([[4, 0], [0, 9]])
        S = matrix_sqrt(A, method="eigenvalue")
        np.testing.assert_allclose(S @ S, A, rtol=1e-10)

    def test_denman_beavers_method(self):
        """Test Denman-Beavers iterative method."""
        A = np.array([[4, 0], [0, 9]])
        S = matrix_sqrt(A, method="denman_beavers")
        np.testing.assert_allclose(S @ S, A, rtol=1e-6)

    def test_invalid_method_raises(self):
        """Test invalid method raises error."""
        with pytest.raises(ValueError, match=r"Unknown method: invalid"):
            matrix_sqrt(np.eye(2), method="invalid")

    def test_non_square_raises(self):
        """Test non-square matrix raises error."""
        with pytest.raises(
            ValueError, match=r"Expected square matrix, got shape \(2, 3\)"
        ):
            matrix_sqrt(np.array([[1, 2, 3], [4, 5, 6]]))


class TestRankRevealingQR:
    """Tests for rank-revealing QR decomposition."""

    def test_full_rank(self):
        """Test with full rank matrix."""
        A = np.random.randn(4, 3)
        Q, R, P, rank = rank_revealing_qr(A)
        assert rank == 3
        np.testing.assert_allclose(A[:, P], Q @ R, rtol=1e-10)

    def test_rank_deficient(self):
        """Test with rank-deficient matrix."""
        A = np.array([[1, 2, 3], [2, 4, 6], [1, 1, 1], [2, 2, 2]])
        Q, R, P, rank = rank_revealing_qr(A)
        assert rank == 2


class TestNullSpace:
    """Tests for null space computation."""

    def test_null_space_basic(self):
        """Test basic null space."""
        A = np.array([[1, 2, 3], [4, 5, 6]])
        N = null_space(A)
        assert N.shape[1] == 1
        np.testing.assert_allclose(A @ N, 0, atol=1e-10)

    def test_full_rank_empty_nullspace(self):
        """Test full rank matrix has empty null space."""
        A = np.eye(3)
        N = null_space(A)
        assert N.shape[1] == 0


class TestRangeSpace:
    """Tests for range space computation."""

    def test_range_space_basic(self):
        """Test basic range space."""
        A = np.array([[1, 2], [2, 4], [3, 6]])
        R = range_space(A)
        assert R.shape == (3, 1)
        np.testing.assert_allclose(R.T @ R, np.eye(1), rtol=1e-10)
