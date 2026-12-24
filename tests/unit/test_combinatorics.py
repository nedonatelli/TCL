"""
Tests for combinatorics utilities.

Tests cover:
- Factorial and binomial coefficients
- Permutations and combinations
- Permutation ranking/unranking
- Integer partitions
- Multinomial coefficient
- Stirling and Bell numbers
- Catalan numbers
- Derangements
"""

import itertools
from pathlib import Path

import numpy as np
import pytest

from pytcl.mathematical_functions.combinatorics.combinatorics import (
    bell_number,
    catalan_number,
    combinations,
    combinations_with_replacement,
    derangements_count,
    factorial,
    matrix_permanent,
    multinomial_coefficient,
    n_choose_k,
    n_permute_k,
    next_permutation,
    partition_count,
    partitions,
    permutation_rank,
    permutation_unrank,
    permutations,
    stirling_second,
    subfactorial,
)

# =============================================================================
# Tests for factorial
# =============================================================================


class TestFactorial:
    """Tests for factorial function."""

    def test_factorial_zero(self):
        """Test 0! = 1."""
        assert factorial(0) == 1

    def test_factorial_one(self):
        """Test 1! = 1."""
        assert factorial(1) == 1

    def test_factorial_five(self):
        """Test 5! = 120."""
        assert factorial(5) == 120

    def test_factorial_ten(self):
        """Test 10! = 3628800."""
        assert factorial(10) == 3628800

    def test_factorial_negative_raises(self):
        """Test negative n raises ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            factorial(-1)


# =============================================================================
# Tests for binomial coefficient
# =============================================================================


class TestNChooseK:
    """Tests for binomial coefficient."""

    def test_n_choose_0(self):
        """Test C(n, 0) = 1."""
        for n in range(10):
            assert n_choose_k(n, 0) == 1

    def test_n_choose_n(self):
        """Test C(n, n) = 1."""
        for n in range(10):
            assert n_choose_k(n, n) == 1

    def test_5_choose_2(self):
        """Test C(5, 2) = 10."""
        assert n_choose_k(5, 2) == 10

    def test_10_choose_3(self):
        """Test C(10, 3) = 120."""
        assert n_choose_k(10, 3) == 120

    def test_symmetry(self):
        """Test C(n, k) = C(n, n-k)."""
        for n in range(10):
            for k in range(n + 1):
                assert n_choose_k(n, k) == n_choose_k(n, n - k)

    def test_k_greater_than_n(self):
        """Test C(n, k) = 0 when k > n."""
        assert n_choose_k(5, 6) == 0

    def test_negative_k(self):
        """Test C(n, k) = 0 when k < 0."""
        assert n_choose_k(5, -1) == 0


# =============================================================================
# Tests for k-permutations count
# =============================================================================


class TestNPermuteK:
    """Tests for k-permutations count."""

    def test_n_permute_n(self):
        """Test P(n, n) = n!."""
        for n in range(1, 8):
            assert n_permute_k(n, n) == factorial(n)

    def test_5_permute_2(self):
        """Test P(5, 2) = 20."""
        assert n_permute_k(5, 2) == 20

    def test_n_permute_0(self):
        """Test P(n, 0) = 1."""
        for n in range(10):
            assert n_permute_k(n, 0) == 1

    def test_k_greater_than_n(self):
        """Test P(n, k) = 0 when k > n."""
        assert n_permute_k(3, 5) == 0

    def test_negative_k(self):
        """Test P(n, k) = 0 when k < 0."""
        assert n_permute_k(5, -1) == 0


# =============================================================================
# Tests for permutations generator
# =============================================================================


class TestPermutations:
    """Tests for permutations generator."""

    def test_permutations_all(self):
        """Test all permutations of [1, 2, 3]."""
        result = list(permutations([1, 2, 3]))
        assert len(result) == 6
        assert (1, 2, 3) in result
        assert (3, 2, 1) in result

    def test_permutations_k(self):
        """Test 2-permutations of [1, 2, 3]."""
        result = list(permutations([1, 2, 3], 2))
        assert len(result) == 6
        assert (1, 2) in result
        assert (2, 1) in result

    def test_permutations_empty(self):
        """Test permutations of empty list."""
        result = list(permutations([]))
        assert result == [()]


# =============================================================================
# Tests for combinations generator
# =============================================================================


class TestCombinations:
    """Tests for combinations generator."""

    def test_combinations_basic(self):
        """Test 2-combinations of [1, 2, 3, 4]."""
        result = list(combinations([1, 2, 3, 4], 2))
        assert len(result) == 6
        assert (1, 2) in result
        assert (3, 4) in result
        # Order matters - should be in order
        assert (2, 1) not in result

    def test_combinations_all(self):
        """Test n-combinations of n items."""
        result = list(combinations([1, 2, 3], 3))
        assert result == [(1, 2, 3)]

    def test_combinations_one(self):
        """Test 1-combinations."""
        result = list(combinations([1, 2, 3], 1))
        assert len(result) == 3


class TestCombinationsWithReplacement:
    """Tests for combinations with replacement."""

    def test_combinations_with_replacement_basic(self):
        """Test 2-combinations with replacement of [1, 2]."""
        result = list(combinations_with_replacement([1, 2], 2))
        assert len(result) == 3
        assert (1, 1) in result
        assert (1, 2) in result
        assert (2, 2) in result

    def test_combinations_with_replacement_count(self):
        """Test count of combinations with replacement."""
        # C(n+k-1, k) = C(3+2-1, 2) = C(4, 2) = 6
        result = list(combinations_with_replacement([1, 2, 3], 2))
        assert len(result) == 6


# =============================================================================
# Tests for permutation ranking
# =============================================================================


class TestPermutationRank:
    """Tests for permutation ranking."""

    def test_first_permutation(self):
        """Test first permutation has rank 0."""
        assert permutation_rank([0, 1, 2]) == 0

    def test_last_permutation(self):
        """Test last permutation has rank n!-1."""
        assert permutation_rank([2, 1, 0]) == 5

    def test_middle_permutation(self):
        """Test middle permutation."""
        assert permutation_rank([1, 0, 2]) == 2

    def test_larger_permutation(self):
        """Test with larger permutation."""
        # [3, 2, 1, 0] is the last permutation of 4 elements
        assert permutation_rank([3, 2, 1, 0]) == 23


class TestPermutationUnrank:
    """Tests for permutation unranking."""

    def test_unrank_zero(self):
        """Test rank 0 gives first permutation."""
        assert permutation_unrank(0, 3) == [0, 1, 2]

    def test_unrank_last(self):
        """Test last rank gives last permutation."""
        assert permutation_unrank(5, 3) == [2, 1, 0]

    def test_unrank_middle(self):
        """Test middle rank."""
        assert permutation_unrank(2, 3) == [1, 0, 2]

    def test_roundtrip(self):
        """Test rank and unrank are inverses."""
        for n in range(1, 5):
            for rank in range(factorial(n)):
                perm = permutation_unrank(rank, n)
                assert permutation_rank(perm) == rank

    def test_invalid_rank_raises(self):
        """Test invalid rank raises ValueError."""
        with pytest.raises(ValueError, match=r"Rank must be in \[0, 5\]"):
            permutation_unrank(10, 3)  # Only 6 permutations

        with pytest.raises(ValueError, match=r"Rank must be in \[0, 5\]"):
            permutation_unrank(-1, 3)


# =============================================================================
# Tests for next permutation
# =============================================================================


class TestNextPermutation:
    """Tests for next permutation in lexicographic order."""

    def test_next_permutation_basic(self):
        """Test basic next permutation."""
        assert next_permutation([1, 2, 3]) == [1, 3, 2]

    def test_next_permutation_sequence(self):
        """Test sequence of next permutations."""
        perm = [1, 2, 3]
        expected = [[1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]]
        for exp in expected:
            perm = next_permutation(perm)
            assert perm == exp

    def test_last_permutation_returns_none(self):
        """Test last permutation returns None."""
        assert next_permutation([3, 2, 1]) is None


# =============================================================================
# Tests for partition count
# =============================================================================


class TestPartitionCount:
    """Tests for partition counting."""

    def test_partition_count_5(self):
        """Test partition count of 5."""
        assert partition_count(5) == 7

    def test_partition_count_10(self):
        """Test partition count of 10."""
        assert partition_count(10) == 42

    def test_partition_count_with_parts(self):
        """Test partition count with specific number of parts."""
        assert partition_count(5, 2) == 2  # 4+1, 3+2

    def test_partition_count_one(self):
        """Test partition count of 1."""
        assert partition_count(1) == 1

    @staticmethod
    def _pentagonal(n_max):
        # Euler's pentagonal number theorem, an independent recurrence.
        p = [1] + [0] * n_max
        for n in range(1, n_max + 1):
            total, j = 0, 1
            while True:
                g1 = j * (3 * j - 1) // 2
                if g1 > n:
                    break
                sign = 1 if j % 2 else -1
                total += sign * p[n - g1]
                g2 = j * (3 * j + 1) // 2
                if g2 <= n:
                    total += sign * p[n - g2]
                j += 1
            p[n] = total
        return p

    @staticmethod
    def _exactly_k(n, k):
        # p(n, k) = p(n - 1, k - 1) + p(n - k, k), tabulated.
        t = [[0] * (k + 1) for _ in range(n + 1)]
        t[0][0] = 1
        for m in range(1, n + 1):
            for j in range(1, min(m, k) + 1):
                t[m][j] = t[m - 1][j - 1] + t[m - j][j]
        return t[n][k]

    def test_large_n_without_recursion_limit(self):
        # Used to raise RecursionError (memoized recursion of depth ~n).
        p = self._pentagonal(1200)
        assert partition_count(1200) == p[1200]
        assert partition_count(1200, 5) == self._exactly_k(1200, 5)

    def test_small_values_against_enumeration(self):
        for n in range(0, 16):
            parts = [
                c
                for r in range(n + 1)
                for c in itertools.combinations_with_replacement(range(1, n + 1), r)
                if sum(c) == n
            ]
            assert partition_count(n) == len(parts), n
            for k in range(0, n + 2):
                assert partition_count(n, k) == sum(len(c) == k for c in parts)


# =============================================================================
# Tests for partitions generator
# =============================================================================


class TestPartitions:
    """Tests for partitions generator."""

    def test_partitions_4(self):
        """Test partitions of 4."""
        result = list(partitions(4))
        expected = [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
        assert result == expected

    def test_partitions_with_k(self):
        """Test partitions with k parts."""
        result = list(partitions(5, 2))
        assert (4, 1) in result
        assert (3, 2) in result
        assert len(result) == 2

    def test_partitions_count_matches(self):
        """Test generator count matches partition_count."""
        for n in range(1, 10):
            assert len(list(partitions(n))) == partition_count(n)


# =============================================================================
# Tests for multinomial coefficient
# =============================================================================


class TestMultinomialCoefficient:
    """Tests for multinomial coefficient."""

    def test_multinomial_basic(self):
        """Test multinomial(2, 3, 1) = 60."""
        assert multinomial_coefficient(2, 3, 1) == 60

    def test_multinomial_equals_binomial(self):
        """Test multinomial with 2 args equals binomial."""
        assert multinomial_coefficient(3, 2) == n_choose_k(5, 3)

    def test_multinomial_single_arg(self):
        """Test multinomial with single arg is 1."""
        assert multinomial_coefficient(5) == 1


# =============================================================================
# Tests for Stirling numbers
# =============================================================================


class TestStirlingSecond:
    """Tests for Stirling numbers of the second kind."""

    def test_stirling_diagonal(self):
        """Test S(n, n) = 1."""
        for n in range(1, 8):
            assert stirling_second(n, n) == 1

    def test_stirling_4_2(self):
        """Test S(4, 2) = 7."""
        assert stirling_second(4, 2) == 7

    def test_stirling_n_1(self):
        """Test S(n, 1) = 1."""
        for n in range(1, 8):
            assert stirling_second(n, 1) == 1

    def test_stirling_boundary_cases(self):
        """Test boundary cases."""
        assert stirling_second(0, 0) == 1
        assert stirling_second(0, 1) == 0
        assert stirling_second(5, 0) == 0
        assert stirling_second(3, 5) == 0

    def test_explicit_formula_including_large_n(self):
        # S(n, k) = sum_j (-1)^j C(k, j) (k - j)^n / k!, exact integers.
        # stirling_second(1500, 3) used to raise RecursionError.
        from math import comb
        from math import factorial as mfact

        def explicit(n, k):
            return sum(
                (-1) ** j * comb(k, j) * (k - j) ** n for j in range(k + 1)
            ) // mfact(k)

        for n in range(0, 25):
            for k in range(0, n + 2):
                assert stirling_second(n, k) == explicit(n, k), (n, k)
        assert stirling_second(1500, 3) == explicit(1500, 3)
        assert stirling_second(2000, 40) == explicit(2000, 40)


# =============================================================================
# Tests for Bell numbers
# =============================================================================


class TestBellNumber:
    """Tests for Bell numbers."""

    def test_bell_sequence(self):
        """Test first Bell numbers."""
        expected = [1, 1, 2, 5, 15, 52, 203]
        for n, exp in enumerate(expected):
            assert bell_number(n) == exp


# =============================================================================
# Tests for Catalan numbers
# =============================================================================


class TestCatalanNumber:
    """Tests for Catalan numbers."""

    def test_catalan_sequence(self):
        """Test first Catalan numbers."""
        expected = [1, 1, 2, 5, 14, 42, 132]
        for n, exp in enumerate(expected):
            assert catalan_number(n) == exp


# =============================================================================
# Tests for derangements
# =============================================================================


class TestDerangements:
    """Tests for derangements count."""

    def test_derangements_sequence(self):
        """Test first derangement numbers."""
        expected = [1, 0, 1, 2, 9, 44, 265]
        for n, exp in enumerate(expected):
            assert derangements_count(n) == exp

    def test_subfactorial_alias(self):
        """Test subfactorial is alias for derangements_count."""
        for n in range(10):
            assert subfactorial(n) == derangements_count(n)


# =============================================================================
# Integration tests
# =============================================================================


class TestCombinatoricsIntegration:
    """Integration tests for combinatorics functions."""

    def test_pascals_triangle(self):
        """Test Pascal's triangle relation."""
        for n in range(1, 10):
            for k in range(1, n):
                assert n_choose_k(n, k) == n_choose_k(n - 1, k - 1) + n_choose_k(
                    n - 1, k
                )

    def test_permutation_combination_relation(self):
        """Test P(n,k) = k! * C(n,k)."""
        for n in range(1, 8):
            for k in range(n + 1):
                assert n_permute_k(n, k) == factorial(k) * n_choose_k(n, k)

    def test_bell_stirling_relation(self):
        """Test B(n) = sum of S(n, k) for k = 0 to n."""
        for n in range(8):
            assert bell_number(n) == sum(stirling_second(n, k) for k in range(n + 1))

    def test_all_permutations_count(self):
        """Test permutations generator gives correct count."""
        for n in range(1, 6):
            items = list(range(n))
            count = len(list(permutations(items)))
            assert count == factorial(n)

    def test_all_combinations_count(self):
        """Test combinations generator gives correct count."""
        for n in range(1, 8):
            for k in range(n + 1):
                items = list(range(n))
                count = len(list(combinations(items, k)))
                assert count == n_choose_k(n, k)


class TestMatrixPermanent:
    """``matrix_permanent``: port of MATLAB TCL ``perm.m``."""

    FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "matlab" / "perm.csv"

    @staticmethod
    def _cases():
        for line in TestMatrixPermanent.FIXTURE.read_text().splitlines():
            v = [float(x) for x in line.split(",")]
            m, n, given, nr, nc = (int(x) for x in v[:5])
            want = complex(v[5], v[6])
            k = 7
            rows = [int(x) - 1 for x in v[k : k + nr]]
            k += nr
            cols = [int(x) - 1 for x in v[k : k + nc]]
            k += nc
            re = np.array(v[k : k + m * n])
            im = np.array(v[k + m * n : k + 2 * m * n])
            A = (re + 1j * im).reshape((n, m)).T if im.any() else re.reshape((n, m)).T
            skip = None
            if given:
                r = np.zeros(m, dtype=bool)
                r[rows] = True
                c = np.zeros(n, dtype=bool)
                c[cols] = True
                skip = (r, c)
            yield A, skip, want

    @pytest.mark.matlab_validated
    def test_matches_matlab(self):
        """REFERENCE: scripts/matlab_capture/capture_perm.m (a9acd8f): square
        (PERMAN) and rectangular (Ryser) real matrices up to 8x8, complex
        ones, and skip lists including perm.m's own example 2 (494938)."""
        count = 0
        for A, skip, want in self._cases():
            got = matrix_permanent(A) if skip is None else matrix_permanent(A, *skip)
            assert abs(got - want) <= 1e-14 * max(1.0, abs(want))
            count += 1
        assert count == 20

    @pytest.mark.parametrize(
        "shape", [(2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (2, 5), (4, 6), (6, 3)]
    )
    def test_matches_the_definition(self, shape):
        """REFERENCE: the sum over injections of rows into columns."""
        A = np.random.default_rng(sum(shape)).standard_normal(shape)
        B = A if shape[0] <= shape[1] else A.T
        m, n = B.shape
        want = sum(
            np.prod([B[i, c[i]] for i in range(m)])
            for c in itertools.permutations(range(n), m)
        )
        assert matrix_permanent(A) == pytest.approx(want, rel=1e-13, abs=1e-13)

    def test_counts_assignments(self):
        assert matrix_permanent(np.ones((6, 6))) == pytest.approx(720.0)
        assert matrix_permanent(np.ones((3, 5))) == pytest.approx(60.0)

    def test_empty_scalar_and_fully_skipped(self):
        assert matrix_permanent(np.zeros((0, 0))) == 1.0
        assert matrix_permanent([[2.5]]) == 2.5
        A = np.ones((3, 3))
        assert matrix_permanent(A, np.ones(3, dtype=bool), None) == 1.0

    def test_skip_lists_select_the_submatrix(self):
        A = np.random.default_rng(5).standard_normal((5, 6))
        rows = np.array([False, True, False, False, True])
        cols = np.array([True, False, False, True, False, False])
        assert matrix_permanent(A, rows, cols) == pytest.approx(
            matrix_permanent(A[~rows][:, ~cols]), rel=1e-13, abs=0
        )
