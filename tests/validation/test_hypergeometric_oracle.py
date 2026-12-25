"""Independent mpmath oracle for generalized_hypergeometric."""

import math
import subprocess
import sys
import warnings
from fractions import Fraction
from typing import ClassVar

import mpmath
import numpy as np
import pytest

from pytcl.mathematical_functions.special_functions.hypergeometric import (
    _CERTIFIED_SUM_MAX_TERMS,
    _certified_overflow,
    _pole_distance,
    generalized_hypergeometric,
    hyp1f1,
    hyp1f1_regularized,
)

CASES = [
    ([], [], -40.0),
    ([], [], -100.0),
    ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -10.0),
    ([1.0], [2.0], -50.0),
    ([1.0], [2.0], 5.0),
]


@pytest.mark.parametrize("p,q,z", CASES)
def test_generalized_hypergeometric_matches_mpmath(p, q, z):
    want = float(mpmath.hyper(p, q, z))
    got = generalized_hypergeometric(p, q, z)
    assert got == pytest.approx(want, rel=1e-10, abs=0)


@pytest.mark.parametrize(
    "p,q,z",
    [
        ([-2.9999999999999996, 1.0], [2.0, 3.0], 40.0),
        ([-4.999999999999999, 2.0], [3.0, 4.5], -25.0),
        ([1.0000000000000002, -0.9999999999999999, 3.0], [2.0, 4.0, 5.0], 30.0),
        ([0.5, 1.5, 2.0], [2.5, 3.0], 0.9),
    ],
)
def test_near_integer_parameter_does_not_stop_the_sum_early(p, q, z):
    # A numerator one ulp from -3 makes term 4 about 1e-16 of its
    # neighbors, which the old stopping test took for convergence although
    # the terms after it grow again: 2F2 here was 1.25e-10 off.
    with mpmath.workdps(50):
        want = float(mpmath.hyper([mpmath.mpf(x) for x in p], q, z))
    got = generalized_hypergeometric(p, q, z)
    assert got == pytest.approx(want, rel=1e-14, abs=0)


def test_total_cancellation_is_summed_again(recwarn):
    # Largest term ~1e40 against a sum of 0.199: the double sum has no digit
    # left, so it is summed again in decimal. Measured 3.5e-17 off.
    p, q, z = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -100.0
    with mpmath.workdps(60):
        want = float(mpmath.hyper(p, q, z))
    got = generalized_hypergeometric(p, q, z)
    assert got == pytest.approx(want, rel=1e-15, abs=0)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_partial_cancellation_is_summed_again(recwarn):
    # It kept the double sum, 1.6e-6 off, with a warning before #308.
    p, q, z = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -50.0
    with mpmath.workdps(60):
        want = float(mpmath.hyper(p, q, z))
    got = generalized_hypergeometric(p, q, z)
    assert got == pytest.approx(want, rel=1e-15, abs=0)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_terminating_exact_root_is_zero_not_nan(recwarn):
    # 3F2([-1,1,1],[1,1],z) = 1 - z, exactly 0 at z = 1.
    got = generalized_hypergeometric([-1.0, 1.0, 1.0], [1.0, 1.0], [0.5, 1.0, 2.0])
    assert list(got) == [0.5, 0.0, -1.0]
    assert generalized_hypergeometric([-1.0, 1.0, 1.0], [1.0, 1.0], 1.0) == 0.0
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_terminating_total_cancellation_recovered_exactly():
    # Laguerre L_80(20): summed in floats it is 4.2e12 (largest term 3.7e28);
    # the exact polynomial value is -1986.4165.
    p, q, z = [-80.0, 1.0], [1.0, 1.0], 20.0
    want = float(mpmath.hyper(p, q, z))
    assert generalized_hypergeometric(p, q, z) == pytest.approx(want, rel=1e-12, abs=0)


def test_terminating_nan_z_returns_nan_without_cancellation_warning(recwarn):
    got = generalized_hypergeometric([-1.0, 1.0, 1.0], [1.0, 1.0], math.nan)
    assert math.isnan(got)
    assert not [w for w in recwarn if "cancellation" in str(w.message)]


def test_nonterminating_nan_z_is_nan_without_cancellation_warning(recwarn):
    p, q = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    got = generalized_hypergeometric(p, q, [math.nan, 1.0])
    assert math.isnan(got[0])
    assert got[1] == pytest.approx(float(mpmath.hyper(p, q, 1.0)), rel=1e-13, abs=0)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_nan_parameter_is_nan_without_cancellation_warning(recwarn):
    got = generalized_hypergeometric([math.nan, 1.0, 1.0], [1.0, 1.0], 0.5)
    assert math.isnan(got)
    assert not [w for w in recwarn if "cancellation" in str(w.message)]


def test_terminating_past_the_exact_bound_is_summed_in_decimal(recwarn):
    # (1 - 0.37)^5000 = 5.04e-1004, below the double range; 5000 terms is
    # past the exact-arithmetic bound (it took ~64 s unbounded).
    got = generalized_hypergeometric(
        [-5000.0, 1.0, 1.0], [1.0, 1.0], 0.37, max_terms=5001
    )
    assert got == 0.0
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_terminating_past_the_decimal_budget_returns_nan_with_warning():
    # (1 - 1.37)^5000 = 1.02e-2159 against terms summing to 1e1874: about
    # 4000 digits over 5000 terms, past the budget.
    with pytest.warns(RuntimeWarning, match="budget"):
        got = generalized_hypergeometric(
            [-5000.0, 1.0, 1.0], [1.0, 1.0], 1.37, max_terms=5002
        )
    assert math.isnan(got)


def test_terminating_longer_than_max_terms_is_a_partial_sum():
    # The degree-5000 polynomial in 500 terms: the partial sum overflows,
    # flagged as not converged.
    with pytest.warns(RuntimeWarning, match="did not reach tol"):
        got = generalized_hypergeometric([-5000.0, 1.0, 1.0], [1.0, 1.0], 0.37)
    assert got == -math.inf


class TestOverflowAndResum:
    """#308: terms past the double range, and sums that are pure noise."""

    @staticmethod
    def _want(p, q, z):
        with mpmath.workdps(80):
            return mpmath.hyper(
                [mpmath.mpf(x) for x in p], [mpmath.mpf(x) for x in q], z
            )

    @pytest.mark.parametrize(
        "p,q,z",
        [
            # Terms near 1e318 cancel to -1.11e306 and -5.56e305.
            ([1.0, 1.0], [3e-308, 2.0], -30.0),
            ([1.0, 1.0], [3e-308, 2.0], -60.0),
            # 1/b is past the double range; the value is -1.01e23.
            ([1.0, 1.0], [5e-324, 2.0], -1e-300),
            # The double sum is noise: 3.9e8, -179 and NaN before #308.
            ([1.0, 1.0], [0.5, 2.0], -60.0),
            ([1.0, 1.0], [0.5, 2.0], -45.0),
            ([0.5, 1.0], [1.5, 2.0], -80.0),
        ],
    )
    def test_value_in_range(self, p, q, z, recwarn):
        # Measured at most 4.9e-17 off.
        got = generalized_hypergeometric(p, q, z)
        assert got == pytest.approx(float(self._want(p, q, z)), rel=1e-15, abs=0)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_cancelling_sum_past_max_terms_is_nan(self):
        # The 500-term partial sum is -1.5e15 against -0.01314: it says
        # nothing about the value.
        with pytest.warns(RuntimeWarning, match="max_terms=500"):
            got = generalized_hypergeometric([1.0, 1.0], [0.5, 2.0], -200.0)
        assert math.isnan(got)
        got = generalized_hypergeometric([1.0, 1.0], [0.5, 2.0], -200.0, max_terms=5000)
        want = float(self._want([1.0, 1.0], [0.5, 2.0], -200.0))
        assert got == pytest.approx(want, rel=1e-15, abs=0)

    def test_decimal_sum_ending_on_its_last_allowed_term(self, recwarn):
        # The decimal tail bound first holds at term 276, the last that
        # max_terms=277 allows.
        p, q, z = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -100.0
        got = generalized_hypergeometric(p, q, z, max_terms=277)
        assert got == pytest.approx(float(self._want(p, q, z)), rel=1e-15, abs=0)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
        with pytest.warns(RuntimeWarning, match="max_terms=276"):
            assert math.isnan(generalized_hypergeometric(p, q, z, max_terms=276))

    def test_zero_argument_is_one(self, recwarn):
        # 1/b overflowed the term ratio and 0 * inf gave NaN.
        assert generalized_hypergeometric([1.0, 1.0], [5e-324, 2.0], 0.0) == 1.0
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    @pytest.mark.parametrize(
        "p,q,z",
        [
            ([1.0, 1.0], [5e-324, 2.0], 1.0),  # 2.02e323
            ([-500.0, 1.0], [5e-324, 2.0], -3.3),  # 3.42e356
            ([-450.0, 1.5], [1e-300, 1.0], 80.0),  # 1.27e319
            ([-480.0, 1.0], [3e-306, 1.0], 100.0),  # -2.90e326
        ],
    )
    def test_value_past_range_is_signed_inf(self, p, q, z, recwarn):
        got = generalized_hypergeometric(p, q, z)
        assert got == (math.inf if self._want(p, q, z) > 0 else -math.inf)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_costly_operands_skip_the_rational_sum(self, monkeypatch):
        # n^3 L^2 is 7e13 here, past the cost gate: it took 15.5 s in
        # rational arithmetic before #308.
        from pytcl.mathematical_functions.special_functions import hypergeometric

        def refuse(*args):
            raise AssertionError("rational sum called")

        monkeypatch.setattr(hypergeometric, "_exact_polynomial_value", refuse)
        p, q, z = [-400.0, 1.0], [1e-290, 1.0], 60.0
        got = generalized_hypergeometric(p, q, z)
        assert got == pytest.approx(float(self._want(p, q, z)), rel=1e-15, abs=0)

    def test_nonterminating_past_the_budget_is_nan(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        monkeypatch.setattr(hypergeometric, "_DECIMAL_MAX_WORK", 1e5)
        with pytest.warns(RuntimeWarning, match="budget"):
            got = generalized_hypergeometric([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -100.0)
        assert math.isnan(got)

    def test_round_cap_has_its_own_warning(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        monkeypatch.setattr(hypergeometric, "_TERMINATING_MAX_ROUNDS", 0)
        with pytest.warns(RuntimeWarning, match="decimal precisions"):
            got = generalized_hypergeometric([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -100.0)
        assert math.isnan(got)

    def test_budget_too_small_for_one_term_is_nan(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        monkeypatch.setattr(hypergeometric, "_DECIMAL_MAX_WORK", 1.0)
        with pytest.warns(RuntimeWarning, match="budget"):
            got = generalized_hypergeometric([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -100.0)
        assert math.isnan(got)

    @pytest.mark.parametrize("rational", [True, False])
    def test_precision_raised_to_what_the_sum_needs(self, monkeypatch, rational):
        # Below the 500-digit floor the first round's 41 (40 for the
        # polynomial) digits are short of the 54 (49) the sum shows it needs.
        from pytcl.mathematical_functions.special_functions import hypergeometric

        monkeypatch.setattr(hypergeometric, "_TERMINATING_MIN_PRECISION", 10)
        if rational:
            monkeypatch.setattr(hypergeometric, "_EXACT_MAX_WORK", 0.0)
            p, q, z = [-80.0, 1.0], [1.0, 1.0], 20.0
        else:
            p, q, z = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -100.0
        got = generalized_hypergeometric(p, q, z)
        assert got == pytest.approx(float(self._want(p, q, z)), rel=1e-15, abs=0)

    def test_precision_doubled_when_the_sum_has_no_digit(self, monkeypatch):
        # A loss estimate of 1e-8 gives 33 digits; the sum cancels 31, more
        # than that precision can show, so it is summed again at 66.
        from pytcl.mathematical_functions.special_functions import hypergeometric

        monkeypatch.setattr(hypergeometric, "_TERMINATING_MIN_PRECISION", 10)
        p, q, z = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -100.0
        got = hypergeometric._series_value(p, q, z, 1e-8, 500)
        assert got == pytest.approx(float(self._want(p, q, z)), rel=1e-15, abs=0)

    def test_array_mixes_plain_and_rescued_entries(self):
        p, q = [1.0, 1.0], [3e-308, 2.0]
        z = np.array([0.5, -30.0, -1e-300])
        got = generalized_hypergeometric(p, q, z)
        for zi, gi in zip(z, got, strict=True):
            assert gi == pytest.approx(float(self._want(p, q, zi)), rel=1e-15, abs=0)


def _sinhc_sqrt(z):
    """0F1(; 3/2; z) = sinh(2 sqrt z) / (2 sqrt z); sin(...)/... for z < 0."""
    if z < 0:
        r = 2.0 * math.sqrt(-z)
        return math.sin(r) / r
    r = 2.0 * math.sqrt(z)
    return np.sinh(r) / r


def _limit(f, z):
    """Read the limit of a closed form off its value at 1e30 in z's direction."""
    with np.errstate(over="ignore"):
        v = float(f(math.copysign(1e30, z)))
    if abs(v) > 1e12:
        return math.copysign(math.inf, v)
    assert abs(v) < 1e-12, f"closed form has no limit here ({v})"
    return 0.0


class TestInfiniteArgument:
    """pFq at z = +-inf against closed forms and DLMF 16.11 asymptotics."""

    CLOSED: ClassVar[list] = [
        (([], []), np.exp),
        (([0.5], [0.5]), np.exp),
        (([-1.0], [2.0]), lambda z: 1 - z / 2),
        (([-2.0], [3.0]), lambda z: 1 - 2 * z / 3 + z**2 / 12),
        (([-1.0], [-3.0]), lambda z: 1 + z / 3),
        (([-1.0, 1.0, 1.0], [1.0, 1.0]), lambda z: 1 - z),
        (([], [1.5]), _sinhc_sqrt),
    ]

    @pytest.mark.parametrize("params, f", CLOSED)
    @pytest.mark.parametrize("z", [math.inf, -math.inf])
    def test_infinite_z_matches_the_closed_form_limit(self, params, f, z):
        assert generalized_hypergeometric(*params, z) == _limit(f, z)

    @pytest.mark.parametrize("a, b", [([], [0.5]), ([], [0.25]), ([], [1.0, 2.0])])
    def test_oscillating_limit_is_nan(self, a, b):
        # 0F1(; 1/2; -x) = cos(2 sqrt x); 0F1(; 1/4; -x) grows as x^(1/8);
        # 0F2 (p <= q - 2) grows oscillating.
        big = [float(mpmath.hyper(a, b, z)) for z in (-1e2, -1e4)]
        assert abs(big[1]) > 0.1 and abs(big[1]) > 0.5 * abs(big[0])
        assert np.isnan(generalized_hypergeometric(a, b, -np.inf))

    @pytest.mark.parametrize(
        "a, b, plus, minus",
        [
            ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], math.inf, 0.0),
            ([1.0, 2.0], [3.0], math.nan, 0.0),
            ([-2.0, 1.0, 1.0], [2.0, 3.0], math.inf, math.inf),
            ([-1.0, 1.0, 1.0], [2.0, 3.0], -math.inf, math.inf),
            ([1.0], [2.0, 3.0], math.inf, 0.0),
            ([2.0], [1.0, 2.0], math.inf, 0.0),
            ([], [1.0, 2.0], math.inf, math.nan),
        ],
    )
    def test_limits_without_a_closed_form(self, a, b, plus, minus):
        if minus == 0.0:
            trend = [
                abs(complex(mpmath.hyper(a, b, z, maxterms=10**6)))
                for z in (-1e2, -1e4)
            ]
            assert trend[1] < 0.1 * trend[0]
        got = [generalized_hypergeometric(a, b, z) for z in (math.inf, -math.inf)]
        np.testing.assert_array_equal(got, [plus, minus])

    def test_zero_numerator_parameter_is_one(self):
        got = [
            generalized_hypergeometric([0.0, 1.0, 1.0], [2.0, 3.0], z)
            for z in (math.inf, -math.inf)
        ]
        assert got == [1.0, 1.0]

    @pytest.mark.parametrize(
        "a, b",
        [
            ([-2.0, 1.0, 1.0], [-1.0, 3.0]),
            ([1.0, 1.0], [-0.5]),
            ([-0.5, 1.0], [2.0, 3.0]),
        ],
    )
    def test_negative_or_pole_parameter_beyond_1f1_is_nan(self, a, b):
        for z in (math.inf, -math.inf):
            assert np.isnan(generalized_hypergeometric(a, b, z))

    @pytest.mark.parametrize(
        "a, b, plus, minus",
        [
            # DLMF 13.7.2: e^z z^(a-b) Gamma(b)/Gamma(a) dominates at +inf;
            # Gamma(b)/Gamma(b-a) (-z)^(-a) at -inf.
            (-0.5, 1.0, -math.inf, math.inf),
            (1.0, -1.5, math.inf, 0.0),
            (0.5, -0.5, -math.inf, 0.0),
            (-2.0000001, 3.0, -math.inf, math.inf),
        ],
    )
    def test_1f1_limits_from_dlmf_13_7_2(self, a, b, plus, minus):
        got = [generalized_hypergeometric([a], [b], z) for z in (math.inf, -math.inf)]
        assert got == [plus, minus]

    def test_1f1_agrees_with_hyp1f1_at_infinity(self):
        for a in (-0.5, 1.0, 0.5, -2.0000001, 2.5, -1.0, 0.0, -3.0):
            for b in (1.0, -1.5, -0.5, 3.0, 0.5, -2.0000001, -2.0):
                for z in (math.inf, -math.inf):
                    np.testing.assert_array_equal(
                        generalized_hypergeometric([a], [b], z), hyp1f1(a, b, z)
                    )
        z = np.array([math.inf, 1e15, -math.inf])
        np.testing.assert_array_equal(
            generalized_hypergeometric([-0.5], [1.0], z),
            [-math.inf, -math.inf, math.inf],
        )

    @pytest.mark.parametrize(
        "a, b", [([1.0, 1.0, 1.0], [2.0]), ([1.0] * 3, [2.0, 3.0])]
    )
    def test_divergent_series_still_raises(self, a, b):
        for z in (math.inf, -math.inf):
            with pytest.raises(ValueError, match="diverges"):
                generalized_hypergeometric(a, b, z)

    def test_array_mixes_limits_with_finite_and_nan_entries(self):
        a, b = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
        got = generalized_hypergeometric(a, b, [math.inf, -math.inf, math.nan, 1.0])
        np.testing.assert_array_equal(got[:3], [math.inf, 0.0, math.nan])
        want = float(mpmath.hyper(a, b, 1.0))
        assert got[3] == pytest.approx(want, rel=1e-13, abs=0)


def _mp_double(v):
    """mpmath value rounded to a double, with overflow kept as a signed inf."""
    if abs(v) > mpmath.mpf(np.finfo(np.float64).max):
        return math.copysign(math.inf, float(mpmath.sign(v)))
    return float(v)


def _series_sum(a, b, z, dps):
    """The 1F1 series summed term by term in mpmath, with exact parameters.

    mpmath's own hyp1f1 stops once early terms are negligible, which misses
    the terms past b + k = 0 that grow again when b is a large negative
    number (it returns 53.36 for the first case below, whose sum is
    -5.5e522)."""
    with mpmath.workdps(dps):
        a, b, z = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(z)
        term = total = mpmath.mpf(1)
        tiny = mpmath.mpf(10) ** -dps
        k = 0
        while k < 2 * abs(b) + 2 * abs(z) or abs(term) > abs(total) * tiny:
            term *= (a + k) * z / ((b + k) * (k + 1))
            total += term
            k += 1
        return total


@pytest.mark.timeout(60, method="thread")
class TestLargeFiniteArgument:
    """scipy's hyp1f1 takes time proportional to abs(z) (14 s at 1e13, past
    60 s from 1e14) for non-terminating 1F1 at z > 0, and at z < 0 when
    b - a is a non-positive integer; large abs(z) goes through DLMF 13.7.2
    instead. Values are checked against mpmath.

    Termination: the thread-method timeout ends the process and fails
    loudly on a Python-level loop, but it cannot interrupt scipy's C loop,
    which holds the GIL (neither can the signal method). The cases that
    hung in scipy therefore also run in a subprocess with a 60 s timeout
    (``test_hung_cases_return_in_a_subprocess``)."""

    HUNG_IN_SCIPY: ClassVar[list] = [  # killed after 60 s
        (-0.5, 1.0, 1e15),
        (1.0, -1.5, 1e15),
        (0.5, 1.5, 1e15),
        (0.5, 1.5, 1e300),
        (2.5, -1.5, -1e16),
        (2.5, 1.5, -1e15),
    ]
    SLOW_IN_SCIPY: ClassVar[list] = [
        (1.0, 1.0, 1e13),
        (0.5, 0.5, -1e13),
    ]  # 14 s and 36 s
    EXPANSION_REGION: ClassVar[
        list
    ] = [  # scipy returns at once; the first is 0.0 there
        (0.5, 1.5, -1e300),
        (-10.5, 3.0, -1e20),
        (25.5, 40.25, -1e13),
        (3.7, -2.2, -1e100),
    ]

    @pytest.mark.parametrize(
        "a, b, z", HUNG_IN_SCIPY + SLOW_IN_SCIPY + EXPANSION_REGION
    )
    def test_returns_and_matches_mpmath(self, a, b, z, recwarn):
        want = _mp_double(mpmath.hyp1f1(a, b, z))
        for got in (hyp1f1(a, b, z), generalized_hypergeometric([a], [b], z)):
            if math.isfinite(want) and want != 0.0:
                assert got == pytest.approx(want, rel=5e-14, abs=0)
            else:
                assert got == want
        assert not recwarn

    @pytest.mark.parametrize("a, b, z", HUNG_IN_SCIPY)
    def test_hung_cases_return_in_a_subprocess(self, a, b, z):
        code = (
            "from pytcl.mathematical_functions.special_functions import hyp1f1;"
            f"print(float(hyp1f1({a!r}, {b!r}, {z!r})))"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        assert done.returncode == 0, done.stderr

    @pytest.mark.parametrize(
        "a, b, z",
        [(1000.0, 1025.0, -1e5), (2000.0, 2030.0, -1e6), (9999.5, -22.99, -1e9)],
    )
    def test_value_below_the_double_range_is_zero(self, a, b, z):
        # 52f4cec raised ValueError here (a Stirling mantissa underflowed);
        # 1F1(1000; 1025; -1e5) is 6.86e-2385.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = hyp1f1(a, b, z)
        assert got == 0.0 and not math.copysign(1.0, got) < 0

    def test_array_with_an_underflowing_element(self):
        got = hyp1f1([1.0, 9999.5], [2.0, -22.99], -1e9)
        want = float(mpmath.hyp1f1(1, 2, -1e9))
        assert got[0] == pytest.approx(want, rel=5e-14, abs=0)
        assert got[1] == 0.0

    @pytest.mark.parametrize(
        "a, b, z, dps",
        [
            (-0.5, -1000.5, 900.0, 900),
            (4.8699, -264.582, 1307.64, 1000),
            (-390.574, 109.530, -1724.15, 1200),
        ],
    )
    def test_scipy_overflow_proven_by_the_series(self, a, b, z, dps):
        # 52f4cec returned NaN for all three; v2.11.1's +inf had the wrong
        # sign for the second.
        want = _series_sum(a, b, z, dps)
        assert abs(want) > mpmath.mpf(np.finfo(np.float64).max)
        assert hyp1f1(a, b, z) == math.copysign(math.inf, float(mpmath.sign(want)))

    @pytest.mark.parametrize(
        "a, b, z, dps",
        [
            (-14.5, -8129.0587257028, 2564.876787104456, 600),
            (-14.5, -8129.0587257028, 3000.0, 1350),
        ],
    )
    def test_overflow_past_a_large_negative_b(self, a, b, z, dps):
        # scipy returns +inf; the series sums to -5.5e522 and -5.4e1264.
        want = _series_sum(a, b, z, dps)
        assert want < 0 and abs(want) > mpmath.mpf(np.finfo(np.float64).max)
        assert hyp1f1(a, b, z) == -math.inf

    @pytest.mark.parametrize(
        "a, b, z",
        [
            # b < 0 beyond 1e9: scipy was off by 1.4e-12 and 2.4e-12.
            (0.5, -3000.25, -1e9),
            (-0.5, -3000.25, -1e9),
            # b - a just past a pole of Gamma; stays with scipy below 1e9.
            (16.5, -20.00941712517169, -9347.412609871704),
            (-27.6795, -5430.66, -2.86e9),
            (44.5, -17.49997441131839, -1e10),
        ],
    )
    def test_negative_b_matches_mpmath(self, a, b, z):
        with mpmath.workdps(100):
            want = float(mpmath.hyp1f1(a, b, z))
        assert hyp1f1(a, b, z) == pytest.approx(want, rel=5e-14, abs=0)

    def test_underflow_without_a_coefficient_is_zero(self):
        # Gamma(1)/Gamma(-9998.5) (1e9)^(-9999.5) is far below the double
        # range; this used to emit numpy's "invalid value" warning.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert hyp1f1(9999.5, 1.0, -1e9) == 0.0

    @pytest.mark.parametrize(
        "a, b, z",
        [(-9999.5, 1.5, 1e6), (9999.5, -9999.5, 1e6), (1e4, -9999.5, 1e6)],
    )
    def test_overflow_past_the_old_term_cap_is_proven(self, a, b, z, recwarn):
        # v2.12.0 returned NaN: the certified sum needs 6.1e6 terms, past its
        # 1e6 cap. The series summed term by term at 40 digits is +e^944,040,
        # +e^1,112,300 and +e^1,112,302 (log10 409989.26, 483063.64,
        # 483064.65); mpmath.hyp1f1 did not finish in 500 s.
        assert hyp1f1(a, b, z) == math.inf
        assert not recwarn

    def test_unproven_scipy_overflow_past_the_term_cap_is_nan_with_warning(self):
        # 1.6e7 terms, past _CERTIFIED_SUM_MAX_TERMS (1e7), and no other proof.
        with pytest.warns(RuntimeWarning, match="could not be proven"):
            assert np.isnan(hyp1f1(0.5, -2000000.5, 2e6))

    @pytest.mark.parametrize(
        "a, b, z",
        [
            (-0.5, 1.0, 800.0),
            (-2.5, 0.5, 800.0),
            (-10.5, 1e5, 1e6),
            (1e4, -1.5, 100.0),
            (1.0, -1.5, 800.0),
        ],
    )
    def test_overflow_has_the_true_sign(self, a, b, z):
        # scipy returns +inf for every overflow; the first three are -inf.
        want = _mp_double(mpmath.hyp1f1(a, b, z))
        assert math.isinf(want)
        assert hyp1f1(a, b, z) == want

    @pytest.mark.parametrize(
        "a, b", [(0.5, 1.5), (2.5, 1.0), (-0.5, 3.0), (10.0, 0.5), (3.7, -2.2)]
    )
    @pytest.mark.parametrize("edge", [-1e2, -1e9])
    def test_continuous_across_the_switch(self, a, b, edge):
        for z in (np.nextafter(edge, 0.0), edge):
            want = float(mpmath.hyp1f1(a, b, z))
            assert hyp1f1(a, b, z) == pytest.approx(want, rel=5e-14, abs=0)

    def test_array_routes_elementwise(self):
        z = np.array([-1e15, -10.0, 1e15, np.nan, -np.inf, np.inf])
        got = hyp1f1(0.5, 1.5, z)
        want = [_mp_double(mpmath.hyp1f1(0.5, 1.5, x)) for x in z[:3]]
        np.testing.assert_allclose(got[:3], want, rtol=5e-14, atol=0)
        np.testing.assert_array_equal(got[3:], [np.nan, 0.0, np.inf])

    def test_infinite_z_in_hyp1f1_is_the_limit(self):
        # 1F1(-0.5; 1; z) ~ e^z z^(-3/2) / Gamma(-1/2); 1F1(-1; 2; z) = 1 - z/2.
        assert hyp1f1(-0.5, 1.0, np.inf) == -np.inf
        assert hyp1f1(-1.0, 2.0, np.inf) == -np.inf
        assert hyp1f1(-1.0, 2.0, -np.inf) == np.inf

    def test_regularized_returns_at_large_z(self):
        want = float(mpmath.hyp1f1(0.5, 1.5, -1e15) / mpmath.gamma(1.5))
        got = hyp1f1_regularized(0.5, 1.5, -1e15)
        assert got == pytest.approx(want, rel=5e-14, abs=0)

    def test_expansion_out_of_range_is_nan_with_warning(self):
        # Neither series of DLMF 13.7.2 settles for |a| ~ 1e4, b ~ 1e5 at 1e9.
        with pytest.warns(RuntimeWarning, match="asymptotic expansion"):
            assert np.isnan(hyp1f1(-9999.5, 1e5, 1e9))

    @pytest.mark.parametrize(
        "a, b, z, want",
        [
            ([-5.0], [], 1e100, -math.inf),  # (1 - z)^5
            ([-5.0], [], -1e100, math.inf),
            ([-80.0, 1.0], [1.0, 1.0], 1e20, math.inf),  # L_80, leading 1/80!
        ],
    )
    def test_terminating_overflow_is_signed_inf(self, a, b, z, want, recwarn):
        assert generalized_hypergeometric(a, b, z) == want


def _kummer_sum(a, b, z, dps):
    """e^z 1F1(b - a; b; -z) summed term by term with exact parameters.

    ``b - a`` is formed in mpmath, so a difference that rounds to an
    integer in double precision keeps its fractional part here."""
    with mpmath.workdps(dps):
        a, b, z = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(z)
        c, x = b - a, -z
        term = total = mpmath.mpf(1)
        tiny = mpmath.mpf(10) ** -dps
        k = 0
        while k < 2 * abs(b) + 2 * abs(x) or abs(term) > abs(total) * tiny:
            term *= (c + k) * x / ((b + k) * (k + 1))
            total += term
            k += 1
        return mpmath.exp(z) * total


def _mp_exact_params(a, b, z, dps=50):
    """mpmath's hyp1f1 with the doubles taken exactly (b - a never rounded)."""
    with mpmath.workdps(dps):
        return mpmath.hyp1f1(mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(z))


@pytest.mark.timeout(60, method="thread")
class TestExactIntegerTests:
    """The integer tests on b - a use the exact difference. 7e1e8c9 rounded
    it first and returned 0.0 for every value below: fl(-400.3 - -100.3)
    is -300 while the exact difference is -300 - 1.4e-14, so the algebraic
    term Gamma(b)/Gamma(b - a) z^(-a), which is the whole value, was
    dropped."""

    def test_pole_distance_matches_exact_rational_arithmetic(self):
        rng = np.random.default_rng(0)
        for _ in range(3000):
            a = rng.choice([-1.0, 1.0]) * 10 ** rng.uniform(-3, 8)
            step = rng.choice([0.0, 1e-16, 1e-14, 1e-12, 1e-9, 0.3])
            b = a + rng.integers(-500, 500) + rng.choice([-1.0, 1.0]) * step
            exact = Fraction(b) - Fraction(a)
            n = min(0, round(exact))
            want = abs(exact - n)
            got = _pole_distance(b, a)
            assert (got == 0.0) == (want == 0)
            assert got == pytest.approx(float(want), rel=1e-15, abs=0)

    @pytest.mark.parametrize(
        "a, b, z",
        [
            (-100.3, -400.3, -1e10),
            (-100.3, -400.3, -1e12),
            (-60.7, -210.7, -1e12),
            (-100.3, -400.3 + 1e-12, -1e10),  # the other side of the pole
            (-100.3, -400.3 - 1e-12, -1e10),
        ],
    )
    def test_near_integer_b_minus_a_overflow_beyond_1e9(self, a, b, z, recwarn):
        assert _pole_distance(b, a) != 0.0 and Fraction(b) - Fraction(a) != round(b - a)
        want = _mp_exact_params(a, b, z)
        assert abs(want) > mpmath.mpf(np.finfo(np.float64).max)
        for got in (hyp1f1(a, b, z), generalized_hypergeometric([a], [b], z)):
            assert got == math.copysign(math.inf, float(mpmath.sign(want)))
        assert not recwarn

    def test_near_integer_b_minus_a_finite_beyond_1e9(self, recwarn):
        a, b, z = 0.5000000000000001, -4.5, -1e10
        want = float(_mp_exact_params(a, b, z))  # -7.996e-21
        assert want != 0.0
        for got in (hyp1f1(a, b, z), generalized_hypergeometric([a], [b], z)):
            assert got == pytest.approx(want, rel=5e-14, abs=0)
        assert not recwarn

    @pytest.mark.parametrize(
        "a, b, want",
        [
            (-100.3, -400.3, math.inf),
            (-100.3, -400.3 + 1e-12, -math.inf),
            (-60.7, -210.7, -math.inf),
            (0.5000000000000001, -4.5, 0.0),  # a > 0: z^(-a) -> 0
            (2.5, -0.5, 0.0),  # exact b - a = -3: the term vanishes
        ],
    )
    def test_near_integer_b_minus_a_at_minus_infinity(self, a, b, want, recwarn):
        assert hyp1f1(a, b, -np.inf) == want
        assert generalized_hypergeometric([a], [b], -np.inf) == want
        assert not recwarn

    @pytest.mark.parametrize(
        "a, b, z, dps",
        [
            (-60.7, -210.7, -2e4, 60),  # -5.25e110; scipy gives 0.0
            (0.5000000000000001, -4.5, -5000.0, 60),  # -1.13e-17; scipy 0.0
        ],
    )
    def test_near_pole_in_the_scipy_band_uses_the_expansion(self, a, b, z, dps):
        assert 0.0 < _pole_distance(b, a) < 1e-6
        want = float(_kummer_sum(a, b, z, dps))
        assert want != 0.0
        assert hyp1f1(a, b, z) == pytest.approx(want, rel=5e-14, abs=0)

    @pytest.mark.parametrize(
        "a, b, z, dps",
        [
            (15.7, -84.3, -150.0, 60),  # -574373.13432876; b - a = -100 - 3.6e-15
            (117.17471070022194, 0.17471117939940314, -183.93047506716982, 250),
        ],
    )
    def test_near_pole_without_the_expansion_keeps_scipy(self, a, b, z, dps, recwarn):
        # 1fbe3f5 returned NaN here; scipy is accurate at these points.
        assert 0.0 < _pole_distance(b, a) < 1e-6
        want = float(_kummer_sum(a, b, z, dps))
        assert hyp1f1(a, b, z) == pytest.approx(want, rel=1e-13, abs=0)
        assert not recwarn

    def test_parameters_at_infinity_warn_nothing(self):
        # 1fbe3f5 ran the TwoSum over infinite parameters (inf - inf).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for f in (hyp1f1, lambda a, b, z: generalized_hypergeometric([a], [b], z)):
                assert np.isnan(f(np.inf, 1.0, 1.0))
                assert f(1.0, np.inf, 1.0) == 1.0
                assert np.isnan(f(-np.inf, 2.0, -200.0))

    def test_exact_pole_in_the_scipy_band_stays_with_scipy(self, recwarn):
        # b - a = -1 exactly: the algebraic term vanishes and scipy is right.
        want = float(_mp_exact_params(2.5, 1.5, -100.0))
        assert hyp1f1(2.5, 1.5, -100.0) == pytest.approx(want, rel=5e-14, abs=0)
        assert hyp1f1(-0.5, -0.5, -100.0) == pytest.approx(
            math.exp(-100.0), rel=5e-14, abs=0
        )
        assert not recwarn

    @pytest.mark.parametrize(
        "a, b, z",
        [
            (1.0000000000000002, -3.0, -1e10),  # -5.33e-25; was 0.0
            (1.0000000000000002, -3.0, -60.0),  # -9.69e-17; was 1.1e-19
            (1.0000000000000002, -3.0, -25.0),  # v2.11.1 off by 5e-11
            (1.0000001, -3.0, -500.0),  # v2.11.1 off by 2.2e-9
        ],
    )
    def test_regularized_at_a_pole_with_a_rounded_shift_is_nan(self, a, b, z):
        # a + m + 1 rounds (5.0000000000000002 to 5) and 1 - a is within
        # 1e-6 of a pole of Gamma(1 - a); the sin(pi a) part is lost.
        with pytest.warns(RuntimeWarning, match="sin\\(pi a\\)"):
            assert np.isnan(hyp1f1_regularized(a, b, z))

    @pytest.mark.parametrize(
        "a, b, z",
        [
            (1.0000000000000002, -3.0, 1.0),  # e
            (1.0000000000000002, -3.0, -1.0),
            (1.0000000000000002, -3.0, -10.0),
            (1.0000001, -3.0, 0.5),
            (2.0000001, -1.0, 2.0),
            (0.9999999, -2.0, 1.0),
            (1.0000001, 0.0, 1.0),
            (1.0000001, -3.0, 50.0),
        ],
    )
    def test_regularized_at_a_pole_with_a_rounded_shift_at_small_z(
        self, a, b, z, recwarn
    ):
        # 1fbe3f5 returned NaN for all of these; the rounding of a + m + 1
        # is harmless where the sin(pi a) part is negligible.
        m = int(-b)
        with mpmath.workdps(60):
            want = float(
                mpmath.rf(mpmath.mpf(a), m + 1)
                * mpmath.mpf(z) ** (m + 1)
                / mpmath.factorial(m + 1)
                * mpmath.hyp1f1(mpmath.mpf(a) + m + 1, m + 2, mpmath.mpf(z))
            )
        assert hyp1f1_regularized(a, b, z) == pytest.approx(want, rel=1e-14, abs=0)
        assert not recwarn

    def test_regularized_at_a_pole_with_an_exact_shift(self, recwarn):
        a, m, z = 2.5, 3, -1e10
        with mpmath.workdps(50):
            want = float(
                mpmath.rf(a, m + 1)
                * mpmath.mpf(z) ** (m + 1)
                / mpmath.factorial(m + 1)
                * mpmath.hyp1f1(a + m + 1, m + 2, mpmath.mpf(z))
            )
        assert hyp1f1_regularized(a, -float(m), z) == pytest.approx(
            want, rel=5e-14, abs=0
        )
        assert not recwarn


@pytest.mark.timeout(60, method="thread")
class TestCertifiedOverflow:
    CAP_CASE = (-80.725, -2418.98)  # expansion and tail proof both fail here

    @staticmethod
    def _terms(a, b, z):
        return math.ceil(2.0 * max(abs(a), abs(b)) + 6.0 * abs(z) + 100.0)

    def test_sum_at_the_term_cap_is_proven(self, recwarn):
        a, b = self.CAP_CASE
        z = 165843.0
        assert self._terms(a, b, z) <= _CERTIFIED_SUM_MAX_TERMS
        # Past k = 2419 every term has the sign of Gamma(b) Gamma(a) > 0
        # (both arguments lie in an interval (-odd, -even)).
        assert hyp1f1(a, b, z) == math.inf
        assert not recwarn

    def test_sum_past_the_term_cap_is_nan_with_warning(self, monkeypatch):
        # The cap itself (1e7 terms) is too long a sum for the no-JIT coverage
        # run, so the boundary is tested at v2.12.0's cap of 1e6.
        import pytcl.mathematical_functions.special_functions.hypergeometric as H

        monkeypatch.setattr(H, "_CERTIFIED_SUM_MAX_TERMS", 1_000_000)
        a, b = self.CAP_CASE
        z = 165844.0
        assert self._terms(a, b, z) > H._CERTIFIED_SUM_MAX_TERMS
        with pytest.warns(RuntimeWarning, match="could not be proven"):
            assert np.isnan(hyp1f1(a, b, z))

    def test_seed_43_past_old_cap_point_is_proven(self, recwarn):
        # NaN in v2.12.0 (1.07e6 terms, past its cap). The series summed term
        # by term at 40 digits is +10^82892.70.
        assert hyp1f1(-80.725, -2418.98, 178743.4) == math.inf
        assert not recwarn

    @pytest.mark.parametrize(
        "a, z",
        [
            (-1375.3019969147488, 1932.0649875745569),  # 0.99999998 DBL_MAX
            (-1375.3019969067489, 1932.064987578126),  # 0.99999999 DBL_MAX
        ],
    )
    def test_finite_value_just_below_the_double_range_is_not_proven(self, a, z):
        # The certified sum is within a factor of about 1.5 of the value;
        # 7e1e8c9 decided on the sum and returned inf for these.
        assert np.isnan(_certified_overflow(a, -3092.1991021034255, z))


@pytest.mark.timeout(60, method="thread")
class TestExpansionAndProofPaths:
    """Each branch of the DLMF 13.7.2 evaluation and of the overflow proofs,
    against mpmath with exact parameters, the exact series, or the
    documented NaN with its warning."""

    def test_log_gamma_of_the_difference(self):
        from pytcl.mathematical_functions.special_functions.hypergeometric import (
            _lgamma_diff,
        )

        assert _lgamma_diff(-0.5, 2.5) == (math.inf, 0.0)  # Gamma(-3): a pole
        log_abs, sign = _lgamma_diff(-0.5, 2.0)  # Gamma(-2.5) = -0.9453
        # The oracle itself is the looser value: math.lgamma(-2.5) is 5.2e-16
        # from mpmath, _lgamma_diff 7.3e-17; their measured gap is 4.4e-16.
        assert sign == -1.0 and log_abs == pytest.approx(
            math.lgamma(-2.5), rel=0, abs=3e-15
        )
        assert _lgamma_diff(2.5, -0.5) == (pytest.approx(math.lgamma(3.0)), 1.0)

    def test_coefficient_by_reflection_with_negative_b(self, recwarn):
        # Gamma(-0.5)/Gamma(2.8): the b < 0, b - a > 0 branch of _gamma_ratio.
        want = float(_mp_exact_params(-3.3, -0.5, -1e10))
        assert hyp1f1(-3.3, -0.5, -1e10) == pytest.approx(want, rel=5e-14, abs=0)
        assert not recwarn

    @pytest.mark.parametrize(
        "a, b, z, rel",
        [
            # Gamma(200)/Gamma(5): no shift fits, the logarithms place the
            # value inside the double range and scipy is used (1.1e-14).
            (195.0, 200.0, -1000.0, 5e-14),
            # scipy's value where the exponential term is not negligible
            # against the algebraic one at -z = 1e2 (scipy is 2.9e-12 off).
            (40.0, 41.0, -100.0, 1e-11),
            # z > 0, 1e2 <= z < 1e9: the expansion settles but does not
            # overflow, so scipy's value is returned.
            (0.5, 1.5, 200.0, 5e-14),
            # z > 0 with Gamma(a) = 1e28: the algebraic term is within eps of
            # the exponential one, so the expansion declines and scipy is used.
            (1e-28, 0.5, 100.0, 5e-14),
        ],
    )
    def test_values_where_the_expansion_hands_over_to_scipy(
        self, a, b, z, rel, recwarn
    ):
        want = float(_mp_exact_params(a, b, z))
        assert hyp1f1(a, b, z) == pytest.approx(want, rel=rel, abs=0)
        assert not recwarn

    def test_underflow_without_a_coefficient_shift(self, recwarn):
        # Gamma(10200)/Gamma(10): the shift would need 10,030 steps; the
        # logarithms prove the value (1e-34879) is below the double range.
        with mpmath.workdps(50):
            assert (
                mpmath.log10(abs(mpmath.hyp1f1(10190, 10200, mpmath.mpf(-1e7)))) < -3e4
            )
        assert hyp1f1(10190.0, 10200.0, -1e7) == 0.0
        assert not recwarn

    @pytest.mark.parametrize(
        "a, b, z",
        [
            (-195.5, 5.0, -1e5),  # Gamma(5)/Gamma(200.5): no shift fits
            (-10190.5, 10.0, -2e8),  # more than 10,000 shift steps
            (-190.3, -200.5, -1e5),  # reflected: Gamma(11.2)/Gamma(201.5)
            (-190.3, -200.5, -1e10),
        ],
    )
    def test_overflow_without_a_coefficient_shift(self, a, b, z, recwarn):
        # The leading algebraic term Gamma(b)/Gamma(b - a) (-z)^-a with exact
        # parameters is far beyond the double range; its sign is the result.
        with mpmath.workdps(50):
            A, B, x = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(-z)
            lead = mpmath.gamma(B) * mpmath.rgamma(B - A) * x ** (-A)
        assert abs(lead) > mpmath.mpf(np.finfo(np.float64).max) * 1e100
        assert hyp1f1(a, b, z) == math.copysign(math.inf, float(mpmath.sign(lead)))
        assert not recwarn

    def test_overflow_proven_from_the_tail_with_no_head(self, recwarn):
        # a, b > 0: every term has one sign; the expansion diverges (ratio
        # 125) so the largest term alone proves the overflow (1.75e598).
        with mpmath.workdps(30):
            assert mpmath.hyp1f1(500.5, 1000.5, 2000) > mpmath.mpf(
                np.finfo(np.float64).max
            )
        assert hyp1f1(500.5, 1000.5, 2000.0) == math.inf
        assert not recwarn

    def test_overflow_too_marginal_for_the_tail_is_proven_by_the_series(self, recwarn):
        # scipy overflows from z = 1134.9284963691885 on; there the largest
        # term is below DBL_MAX and the certified sum decides.
        z = 1135.0284963691884
        with mpmath.workdps(30):
            value = mpmath.hyp1f1(500.5, 1000.5, z) / mpmath.mpf(
                np.finfo(np.float64).max
            )
        assert float(value) == pytest.approx(1.0752834, rel=1e-6)
        assert hyp1f1(500.5, 1000.5, z) == math.inf
        assert not recwarn

    def test_overflow_by_one_ulp_is_nan_with_warning(self):
        # 1.0000000000002 DBL_MAX: within the factor the certified sum
        # leaves undecided, so neither inf nor a finite value is returned.
        z = 1134.9284963691885
        with mpmath.workdps(30):
            ratio = mpmath.hyp1f1(500.5, 1000.5, z) / mpmath.mpf(
                np.finfo(np.float64).max
            )
            assert 1.0 < ratio < 1.0 + 1e-12
        with pytest.warns(RuntimeWarning, match="could not be proven"):
            assert np.isnan(hyp1f1(500.5, 1000.5, z))

    def test_overflow_dominated_by_the_head_is_proven_by_the_series(self, recwarn):
        # k0 = 501: the terms before it carry the value, so the tail proof
        # declines and the certified sum gives the sign (-1.68e741).
        want = _series_sum(-500.5, 0.5, 3000.0, 600)
        assert want < 0 and abs(want) > mpmath.mpf(np.finfo(np.float64).max)
        assert hyp1f1(-500.5, 0.5, 3000.0) == -math.inf
        assert not recwarn

    def test_overflow_past_the_tail_cap_is_proven_by_the_series(self, recwarn):
        # scipy returns +inf; the exponential series of the expansion decays
        # too slowly to settle in 200 terms and the tail proof needs k0 > 1e6,
        # but the certified sum (8e6 terms) now runs: the value is
        # -10^868588.66 (the series summed term by term at 40 digits).
        assert hyp1f1(0.5, -1000000.5, 1e6) == -math.inf
        assert not recwarn

    def test_expansion_whose_exponential_series_diverges_is_nan_with_warning(self):
        # 1F1(1e-17; 5e9; -1e9) = 1 - 2e-18, but the exponential series has
        # ratio 5 at |z| = 1e9 where scipy is not called.
        with pytest.warns(RuntimeWarning, match="asymptotic expansion"):
            assert np.isnan(hyp1f1(1e-17, 5e9, -1e9))

    def test_terminating_overflow_in_hyp1f1_is_summed_exactly(self, recwarn):
        # (-5)_5 z^5 / (5! 5!) = -z^5 / 120 leads: scipy gives +inf.
        assert hyp1f1(-5.0, 1.0, 1e100) == -math.inf
        assert generalized_hypergeometric([-5.0], [1.0], 1e100) == -math.inf
        assert not recwarn

    def test_limit_at_infinity_with_a_non_finite_parameter_is_nan(self, recwarn):
        assert np.isnan(generalized_hypergeometric([np.inf], [2.0, 3.0], np.inf))
        assert np.isnan(generalized_hypergeometric([1.0], [np.nan, 3.0], -np.inf))
        assert not recwarn

    def test_certified_series_at_a_zero_crossing_needs_the_decimal_sum(self):
        from pytcl.mathematical_functions.special_functions.hypergeometric import (
            _certified_series,
        )

        a, b, z0 = -1401.3019969167487, -3092.1991021034255, 1950.0466930916314
        # The double sum cancels below its error bound here; the decimal
        # repeat certifies it. The series summed term by term at 100 and 200
        # digits is +e^714.4728655 (mpmath.hyp1f1 returns e^742.92 here at
        # 50 to 400 digits, which is wrong).
        sign, log_lower = _certified_series(a, b, z0)
        assert sign == 1.0
        assert 714.4728655 - 1e-6 < log_lower <= 714.472865504
        assert _certified_overflow(a, b, z0) == math.inf
        # 1e-4 away the value is +-e^(709.8 + 24.6) with signs -/+.
        for dz, sign in ((1e-4, -1.0), (-1e-4, 1.0)):
            want = _series_sum(a, b, z0 + dz, 120)
            assert mpmath.sign(want) == sign
            got_sign, log_lower = _certified_series(a, b, z0 + dz)
            assert got_sign == sign
            assert log_lower < float(mpmath.log(abs(want))) < log_lower + 1e-6
            assert _certified_overflow(a, b, z0 + dz) == sign * math.inf

    def test_certified_series_with_a_rounded_parameter(self):
        from pytcl.mathematical_functions.special_functions.hypergeometric import (
            _certified_series,
        )

        b, x = -500.3, 2e4
        # a rounded onto a non-positive integer: the exact and the rounded
        # series differ in kind, so any rounding error declines.
        assert _certified_series(-300.0, b, x, 1e-14) is None
        # a within 1e-10 of it: the perturbation bound P = err / 1e-10 is
        # 0.1 for err = 1e-11 (declined) and 1e-3 for 1e-13 (certified).
        a = -299.9999999999
        assert _certified_series(a, b, x, 1e-11) is None
        want = _series_sum(a, b, x, 80)  # -1.787e9016
        for err in (1e-13, 0.0):
            sign, log_lower = _certified_series(a, b, x, err)
            assert sign == -1.0 == mpmath.sign(want)
            assert log_lower < float(mpmath.log(abs(want))) < log_lower + 1e-2


class TestCertifiedSumParts:
    """The two-pass numba sum and its decimal repeat, against closed forms."""

    def test_short_series_brackets_the_closed_form(self):
        # 1F1(1; 2; 1) = e - 1; 108 terms, no block-end early stop.
        from pytcl.mathematical_functions.special_functions.hypergeometric import (
            _certified_series,
        )

        sign, log_lower = _certified_series(1.0, 2.0, 1.0)
        true = float(mpmath.log(mpmath.e - 1))
        assert sign == 1.0
        # The returned log is rounded to a double: it may sit one ulp above.
        assert true - 1e-12 < log_lower <= true + 2.3e-16

    def test_decimal_sum_brackets_the_closed_form(self):
        from pytcl.mathematical_functions.special_functions.hypergeometric import (
            _certified_series_decimal,
        )

        sign, log_lower = _certified_series_decimal(1.0, 2.0, 1.0, 0.0, 40)
        true = float(mpmath.log(mpmath.e - 1))
        assert sign == 1.0
        assert true - 2.3e-16 <= log_lower <= true + 2.3e-16

    def test_decimal_sum_too_short_for_the_cancellation_declines(self):
        # The zero-crossing point cancels by about 12.6 digits; 20 digits
        # certify it, 18 do not (the bound carries (10 n + 20) u).
        from pytcl.mathematical_functions.special_functions.hypergeometric import (
            _certified_series_decimal,
        )

        a, b, z0 = -1401.3019969167487, -3092.1991021034255, 1950.0466930916314
        assert _certified_series_decimal(a, b, z0, 0.0, 18) is None

    def test_cancellation_past_the_decimal_work_budget_declines(self, monkeypatch):
        import pytcl.mathematical_functions.special_functions.hypergeometric as H

        monkeypatch.setattr(H, "_DECIMAL_MAX_WORK", 1000)
        a, b, z0 = -1401.3019969167487, -3092.1991021034255, 1950.0466930916314
        assert H._certified_series(a, b, z0) is None

    def test_inverse_distance_sum_is_infinite_at_a_non_positive_integer(self):
        from pytcl.mathematical_functions.special_functions.hypergeometric import (
            _inverse_distance_sum,
        )

        assert _inverse_distance_sum(-3.0, 10) == math.inf
        assert _inverse_distance_sum(0.5, 3) == pytest.approx(2 + 2 / 3 + 2 / 5)


class TestRegularizedBeyondGammaRange:
    """1F1(a; b; z) / Gamma(b) where Gamma(b) or 1F1 leaves the double range.

    Gamma(b) overflows from b = 171.6 on, so the quotient was 0 or inf/inf =
    NaN for representable values: (200, 200, 600) gave 0.0 for 9.57e-113 and
    (400, 180, 800) NaN for 6.93e155. Oracle: mpmath at 50 digits.
    """

    @staticmethod
    def _ref(a, b, z):
        with mpmath.workdps(50):
            f = mpmath.hyp1f1(a, b, z, maxprec=200000, maxterms=10**6)
            return f / mpmath.gamma(b)

    @pytest.mark.parametrize(
        "a,b,z",
        [
            (200.0, 200.0, 600.0),
            (1.0, 180.0, 700.0),
            (400.0, 180.0, 800.0),
            (200.0, 175.0, 900.0),
            (1.0, -200.5, 1.0),
            (3.0, -180.25, -2.0),
        ],
    )
    def test_audit_cases(self, a, b, z):
        assert hyp1f1_regularized(a, b, z) == pytest.approx(
            float(self._ref(a, b, z)), rel=1e-12, abs=0
        )

    @pytest.mark.parametrize("b", [172.0, 500.0, 3000.0, 1e4])
    @pytest.mark.parametrize("log_value", [-600.0, 0.0, 600.0])
    def test_closed_forms_up_to_b_1e4(self, b, log_value):
        # 1F1(b; b; z) = e^z, and 1F1(1; b; z) / Gamma(b) =
        # e^z z^(1-b) P(b-1, z) (DLMF 13.6.5 with 8.2.4). z is chosen so the
        # value is exp(log_value), inside the double range. The value's
        # condition number is about |z| + b log(b) (Gamma(b) and e^z), so
        # one ulp of the inputs moves it by eps times that: the tolerance is
        # twice it (measured: at most 0.48 times it).
        from scipy.optimize import brentq

        def tol(z):
            return 2 * np.finfo(float).eps * (abs(z) + b * np.log(b))

        with mpmath.workdps(50):
            z = float(mpmath.loggamma(b)) + log_value
            want = mpmath.exp(z - mpmath.loggamma(b))
            assert hyp1f1_regularized(b, b, z) == pytest.approx(
                float(want), rel=tol(z), abs=0
            )
            z = brentq(lambda t: t - (b - 1) * np.log(t) - log_value, b, 50 * b)
            want = mpmath.exp(z + (1 - b) * mpmath.log(z)) * mpmath.gammainc(
                b - 1, 0, z, regularized=True
            )
            assert hyp1f1_regularized(1.0, b, z) == pytest.approx(
                float(want), rel=tol(z), abs=0
            )

    def test_scaled_series_length_limit_is_nan(self):
        # 1F1(1; 200; 2e6) overflows and its scaled series would need more
        # than 1e7 terms, so the documented result is NaN (mpmath: the
        # quotient is 1.1e867335, beyond the double range either way).
        assert np.isnan(hyp1f1_regularized(1.0, 200.0, 2e6))


class TestTerminatingCancellation:
    """1F1(-n; b; z) cancels at z > 0, and at z < 0 with b < 0, and scipy
    loses digits silently there (#302).

    (-58, 3, 3) was off by 1.1e-7, (-98, 3, 3) by 1.3e-4 and (-198, 3, 3)
    was NaN. Oracle: mpmath at 60 digits, which sums a terminating series
    exactly.
    """

    GRID_A: ClassVar[list] = [-20, -58, -98, -198, -500, -1000, -2000, -5000]
    GRID_B: ClassVar[list] = [0.5, 1, 3, 10, 100, -0.5, -300.5]
    GRID_Z: ClassVar[list] = [1e-3, 0.5, 3, 30, 300, -3]

    @staticmethod
    def _relative_error(got, want):
        if want == 0:
            return 0.0 if got == 0 else math.inf
        if abs(want) >= mpmath.mpf(np.finfo(float).max):
            return 0.0 if got == math.copysign(math.inf, float(want)) else math.inf
        if abs(want) < mpmath.mpf(np.finfo(float).smallest_subnormal):
            return 0.0 if got == 0 else math.inf
        if not np.isfinite(got):
            return math.inf
        return float(abs((mpmath.mpf(float(got)) - want) / want))

    @pytest.fixture
    def spy(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        calls = []
        real = hypergeometric._terminating_value

        def spied(a, b, z, scipy_value):
            value = real(a, b, z, scipy_value)
            calls.append((a, b, z, value))
            return value

        monkeypatch.setattr(hypergeometric, "_terminating_value", spied)
        return calls

    def test_grid_against_mpmath(self, recwarn):
        a, b, z = np.meshgrid(self.GRID_A, self.GRID_B, self.GRID_Z, indexing="ij")
        got = hyp1f1(a.ravel(), b.ravel(), z.ravel())
        worst = 0.0
        with mpmath.workdps(60):
            for ai, bi, zi, gi in zip(
                a.ravel(), b.ravel(), z.ravel(), got, strict=True
            ):
                want = mpmath.hyp1f1(int(ai), bi, zi)
                worst = max(worst, self._relative_error(gi, want))
        # Measured max 1.3e-15 over these 336 points: the 147 left to scipy
        # (within 4 ulps of the double-double sum) carry its error, the 189
        # recomputed are within 1.0e-16. scipy alone: 18 non-finite (17 of them wrong), 30 more
        # finite points off by more than 1e-13 (three by 9.0e188, 7.2e217
        # and 5.1e246), and 1.3e-4 off at (-98, 3, 3).
        assert worst < 5e-15
        assert not recwarn

    @pytest.mark.parametrize("a", [-58.0, -98.0, -198.0])
    def test_issue_302_points(self, a, recwarn):
        with mpmath.workdps(60):
            want = mpmath.hyp1f1(int(a), 3, 3)
        # Measured 7.7e-17, 3.8e-17 and 4.8e-17 (the exact sum is rounded
        # once, so at most 1.1e-16).
        assert hyp1f1(a, 3.0, 3.0) == pytest.approx(float(want), rel=5e-16, abs=0)
        assert not recwarn

    def test_the_value_scipy_returns_nan_for_is_right_in_an_array(self):
        got = hyp1f1(
            np.array([-198.0, -198.0, -500.0]),
            np.array([3.0, 3.0, 3.0]),
            np.array([3.0, -3.0, 3.0]),
        )
        with mpmath.workdps(60):
            want = [mpmath.hyp1f1(-198, 3, 3), mpmath.hyp1f1(-198, 3, -3)]
            want.append(mpmath.hyp1f1(-500, 3, 3))
        for g, w in zip(got, want, strict=True):
            assert g == pytest.approx(float(w), rel=1e-15, abs=0)

    def test_unflagged_entries_are_scipys_bit_for_bit(self, spy):
        import scipy.special as sp

        rng = np.random.default_rng(302)
        n = 400
        # Terms of one sign (z < 0, b > 0): nothing to cancel.
        a1 = -np.floor(rng.uniform(1, 400, n))
        b1 = rng.uniform(0.5, 50, n)
        z1 = -rng.uniform(0.01, 30, n)
        # z > 0 with a few small terms: the sum keeps all its digits.
        a2 = -np.floor(rng.uniform(1, 3, n))
        b2 = rng.uniform(5, 50, n)
        z2 = rng.uniform(0.01, 0.3, n)
        a = np.concatenate([a1, a2])
        b = np.concatenate([b1, b2])
        z = np.concatenate([z1, z2])
        got = hyp1f1(a, b, z)
        want = sp.hyp1f1(a, b, z)
        # scipy's non-finite values are replaced (on macOS arm64 one NaN, at
        # (-12, 23.15, -29.25), true 8694.17); every finite value is kept
        # bit for bit.
        finite = np.isfinite(want)
        assert np.array_equal(got[finite].view(np.int64), want[finite].view(np.int64))
        assert np.isfinite(got).all()
        replaced = [call[:3] for call in spy if call[3] is not None]
        assert replaced == list(zip(a[~finite], b[~finite], z[~finite], strict=True))

    def test_only_the_canceling_entries_are_summed_again(self, spy):
        a = np.array([-20.0, -20.0, -98.0, -98.0, 0.0, -98.5])
        b = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
        z = np.array([-3.0, 0.0, -3.0, 3.0, 3.0, 3.0])
        hyp1f1(a, b, z)
        assert [call[:3] for call in spy] == [(-98.0, 3.0, 3.0)]
        assert spy[0][3] is not None

    def test_exact_zeros_stay_exact(self, recwarn):
        # 1F1(-1; b; b) = 1 - 1 = 0, and scipy's 0.0 must not become
        # rounding noise.
        got = hyp1f1(
            np.array([-1.0, -1.0, -1.0]),
            np.array([1.0, 0.5, 7.0]),
            np.array([1.0, 0.5, 7.0]),
        )
        assert np.array_equal(got, np.zeros(3))
        assert not recwarn

    def test_budget_bounds_the_decimal_sum(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        monkeypatch.setattr(hypergeometric, "_DECIMAL_MAX_WORK", 100_000)
        with pytest.warns(RuntimeWarning, match="budget"):
            assert np.isnan(hyp1f1(-5000.0, 3.0, 3.0))
        # Within the exact range the budget does not apply.
        assert np.isfinite(hyp1f1(-198.0, 3.0, 3.0))

    def test_series_too_long_to_scan_keeps_scipys_value(self, spy):
        import scipy.special as sp

        a, b, z = -2.0e7, 3.0, 1e-3
        want = sp.hyp1f1(a, b, z)
        # Past 1e7 terms the series is not summed, so scipy's finite value is
        # unverified (#307).
        with pytest.warns(RuntimeWarning, match="unverified"):
            got = hyp1f1(a, b, z)
        assert np.isfinite(want) and got == want
        assert not spy

    def test_terminating_overflow_past_the_exact_range_is_decimal(self, recwarn):
        # scipy gives inf for the 600-term series; its sign is +, from
        # z^600 > 0 and (-600)_600 > 0.
        assert hyp1f1(-600.0, 1.0, 1e300) == math.inf
        assert hyp1f1(-601.0, 1.0, 1e300) == -math.inf
        assert not recwarn

    @pytest.mark.parametrize(
        "a,b,z", [(-60.0, -1.0, 3.0), (-100.0, -1.0, 3.0), (-200.0, -1.0, 3.0)]
    )
    def test_regularized_at_a_pole_no_longer_inherits_the_error(self, a, b, z):
        # #300 listed these as off by 1.1e-7, 1.3e-4 and NaN. Closed form
        # (a)_{m+1} z^{m+1} / (m+1)! 1F1(a+m+1; m+2; z) at 150 digits.
        m = int(-b)
        with mpmath.workdps(150):
            want = (
                mpmath.rf(a, m + 1)
                * mpmath.mpf(z) ** (m + 1)
                / mpmath.factorial(m + 1)
                * mpmath.hyp1f1(a + m + 1, m + 2, z)
            )
        # Measured max 8.8e-17 over the three.
        assert hyp1f1_regularized(a, b, z) == pytest.approx(
            float(want), rel=4e-16, abs=0
        )

    @pytest.mark.parametrize(
        "a,b,z",
        [
            (-267.0, -32.252816398540539, 2.5222879591028673),
            (-40.0, -26.325512104927565, 2.446893114564336),
        ],
    )
    def test_scipy_garbage_at_negative_b_is_not_kept(self, a, b, z):
        # Terms to 8e25 sum to -1.2e11 here and scipy returned -7.3e27
        # (6e16 relative); the second is a wrong sign (-227.1 for 45.93).
        with mpmath.workdps(150):
            want = mpmath.hyp1f1(int(a), b, z)
        # Measured 3.1e-17 and 7.0e-18.
        assert hyp1f1(a, b, z) == pytest.approx(float(want), rel=2e-16, abs=0)

    def test_degree_100000_value_scipy_gets_2e_12_wrong(self, recwarn):
        # 1F1(-1e5; 3; 30): scipy -0.008913113650792576, off by 2.4e-12.
        with mpmath.workdps(60):
            want = float(mpmath.hyp1f1(-100000, 3, 30))
        assert hyp1f1(-1e5, 3.0, 30.0) == pytest.approx(want, rel=1e-15, abs=0)
        assert not recwarn

    @pytest.mark.parametrize(
        "a,b,z",
        [
            (-4.0, 29.776985532259882, -30.992745095355872),
            (-2.0, 853.0372963676124, -1528.8855749378417),
        ],
    )
    def test_silent_scipy_nan_at_negative_z_is_summed(self, a, b, z):
        # scipy returns NaN for these low-degree polynomials (no
        # cancellation, so the finite values there are not examined).
        with mpmath.workdps(60):
            want = mpmath.hyp1f1(int(a), b, z)
        # Measured 4.8e-17 and 3.1e-17.
        assert hyp1f1(a, b, z) == pytest.approx(float(want), rel=2e-16, abs=0)

    def test_budget_refuses_before_a_round_it_cannot_afford(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        calls = []
        real = hypergeometric._terminating_sum_decimal
        monkeypatch.setattr(
            hypergeometric,
            "_terminating_sum_decimal",
            lambda *args: calls.append(args) or real(*args),
        )
        with pytest.warns(RuntimeWarning, match="budget"):
            assert np.isnan(hyp1f1(-6.0e6, 3.0, 3.0))
        assert not calls

    def test_round_cap_has_its_own_warning(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        monkeypatch.setattr(hypergeometric, "_TERMINATING_MIN_PRECISION", 30)
        monkeypatch.setattr(hypergeometric, "_TERMINATING_MAX_ROUNDS", 1)
        with pytest.warns(RuntimeWarning, match="precisions"):
            assert np.isnan(hyp1f1(-5000.0, 3.0, 3.0))

    def test_kept_error_is_a_few_ulps_where_it_was_1e_11(self):
        # Round 1 kept scipy's value here within a 1e-11 tolerance: 6.2e-12
        # off. The double-double sum puts the keep test at 4 ulps.
        a, b, z = -106.0, -2.0958422875075695, 0.06326983209079101
        with mpmath.workdps(150):
            want = mpmath.hyp1f1(int(a), b, z)
        # Measured 2.8e-17.
        assert hyp1f1(a, b, z) == pytest.approx(float(want), rel=1.5e-16, abs=0)

    def test_double_double_certifies_without_a_rational_sum(self, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        def refuse(*args):
            raise AssertionError("rational sum")

        monkeypatch.setattr(hypergeometric, "_exact_polynomial_value", refuse)
        rng = np.random.default_rng(3)
        a = -np.floor(rng.uniform(1, 51, 300))
        b = rng.uniform(5, 50, 300)
        z = rng.uniform(0.01, 0.3, 300)
        got = hyp1f1(a, b, z)
        with mpmath.workdps(40):
            for ai, bi, zi, gi in zip(a, b, z, got, strict=True):
                want = mpmath.hyp1f1(int(ai), bi, zi)
                assert gi == pytest.approx(float(want), rel=1e-15, abs=0)

    @pytest.mark.parametrize(
        "a,b,z", [(-1e4, 0.5, 1e4), (-1.2e4, 0.5, 1.2e4), (-1e4, 3.0, 3e3)]
    )
    def test_overflowing_polynomial_returns_a_value_or_nan(self, a, b, z):
        # 3.1e2171 for the first (mpmath): beyond the double range. These
        # took 9.1 s, 9.1 s and 2.6 s in decimal logarithms; no timing is
        # asserted, only that the call returns inf or a finite value.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = hyp1f1(a, b, z)
        with mpmath.workdps(30):
            want = mpmath.hyp1f1(int(a), b, z)
        if abs(want) > mpmath.mpf(np.finfo(float).max):
            assert np.isinf(value) and (value > 0) == (want > 0)
        else:
            assert value == pytest.approx(float(want), rel=1e-15, abs=0)

    def test_tiny_b_and_z_are_not_a_decimal_sum(self, recwarn):
        # z / b = 1, so the value is 1 - 3.9e5 to the double; it took 6 to
        # 11 s when |b| and |z| outside 1e-100..1e100 went to decimal.
        a, b = -3.9e5, 1.2345678901234568e-150
        assert hyp1f1(a, b, b) == -389999.0
        assert not recwarn

    @pytest.mark.parametrize(
        "b,z",
        [
            (3.0, 1.5e-323),
            (1.2345678901234567e101, 3.0),
            (3.0, 1.2345678901234567e-101),
        ],
    )
    def test_subnormal_and_extreme_parameters(self, b, z, recwarn):
        # 1 - n z / b to the double is 1.0 in all three.
        assert hyp1f1(-3.9e5, b, z) == 1.0
        assert not recwarn

    @pytest.mark.parametrize("a", [-2e4, -5e4])
    def test_underflowing_polynomial_is_zero_with_a_warning(self, a):
        # (1 - z / b)^n = 0.5^n underflows; the terms cancel by 3^n, past
        # the budget, so scipy's 0.0 stands (v2.13.0 returned it too), but
        # unverified. b > 0 is outside the scipy crash cut (#306).
        with pytest.warns(RuntimeWarning, match="unverified"):
            got = hyp1f1(a, 1.2345678901234567e101, 6.1728394506172835e100)
        assert got == 0.0

    @pytest.mark.parametrize(
        "a,b,z",
        [
            (-500.0, 5e-324, 3.3),
            (-300.0, 5e-324, 3.3),
            (-500.0, 1.2345678901234568e-150, 33.3),
        ],
    )
    def test_long_operands_skip_the_rational_sum(self, a, b, z, monkeypatch):
        from pytcl.mathematical_functions.special_functions import hypergeometric

        # 5e-324 is 1076 bits as a rational: the rational sum took 25 s at
        # n = 500 and 5.7 s at n = 300, so the decimal sum is used.
        def refuse(*args):
            raise AssertionError("rational sum")

        monkeypatch.setattr(hypergeometric, "_exact_polynomial_value", refuse)
        got = hyp1f1(a, b, z)
        with mpmath.workdps(80):
            want = mpmath.hyp1f1(int(a), b, z)
        if abs(want) > mpmath.mpf(np.finfo(float).max):
            # 3.59e324 and 2.18e324.
            assert np.isinf(got) and (got > 0) == (want > 0)
        else:
            assert got == pytest.approx(float(want), rel=2e-16, abs=0)

    def test_budget_refusal_flags_scipys_finite_value(self):
        import scipy.special as sp

        # Past the budget at 527,688 terms. scipy gives -493.0403065551114;
        # the value is -493.43274904317121 (mpmath at 40 digits), 8e-4 off.
        a, b, z = -527687.0, -2.5, 0.00018556499307905919
        with pytest.warns(RuntimeWarning, match="unverified"):
            got = hyp1f1(a, b, z)
        assert got == sp.hyp1f1(a, b, z)

    @pytest.mark.parametrize("a", [-20, -40, -60])
    def test_extreme_exponents_against_an_exact_sum(self, a):
        from fractions import Fraction

        def exact(b, z):
            term = total = Fraction(1)
            for k in range(1, -a + 1):
                term = term * (a + k - 1) * Fraction(z) / ((Fraction(b) + k - 1) * k)
                total += term
            return total

        worst = 0.0
        for b in (1e-300, 1e-20, 0.5, -0.5, 3.0, 1e20, 1e101, 1e300):
            for z in (1e-320, -1e-150, 3.0, -3.0, 1e20, 1e101, -1e300):
                want = exact(b, z)
                got = float(hyp1f1(float(a), b, z))
                try:
                    want_f = float(want)
                except OverflowError:
                    assert got == math.copysign(math.inf, float(want > 0) - 0.5)
                    continue
                if want_f == 0.0 or abs(want_f) == math.inf:
                    assert got == want_f
                    continue
                worst = max(worst, float(abs((Fraction(got) - want) / want)))
        # Measured max 6.9e-16 over 224 points (a to -120, a kept scipy value
        # 3.1 ulp from the exact sum).
        assert worst < 3e-15


_CALL_IN_A_SUBPROCESS = """
import json, warnings
from math import inf
from pytcl.mathematical_functions.special_functions import hyp1f1
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    value = float(hyp1f1({a!r}, {b!r}, {z!r}))
print(json.dumps({{"value": repr(value), "warnings": [str(w.message) for w in caught]}}))
"""


def _hyp1f1_in_a_subprocess(a, b, z):
    """hyp1f1(a, b, z) and its warning messages, from a fresh interpreter."""
    import json

    done = subprocess.run(
        [sys.executable, "-c", _CALL_IN_A_SUBPROCESS.format(a=a, b=b, z=z)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, (done.returncode, done.stderr)
    out = json.loads(done.stdout)
    return float(out["value"]), out["warnings"]


class TestScipyCrashRegion:
    """scipy's hyp1f1 crashes the interpreter (SIGSEGV) on some terminating
    series (#306): measured in subprocesses (scipy 1.17.1, macOS arm64), at
    a <= -50 with b at or below about -4.51e15 and z below about b / 100,
    and at none of 240 points with b above -1e15 and abs(z) up to 1e300;
    also at b = -inf with z = -inf. Terminating entries with b <= -1e15
    are summed without calling scipy, and b = -inf is its series limit.
    Every call that could reach scipy there runs in a subprocess or behind
    a spy that refuses it, so a regression fails a test instead of killing
    pytest. Oracle: mpmath with its precision cap raised
    (these values are 1e-24780 to 1e23880, from terms that cancel by
    thousands of digits)."""

    # The first four are #306's; the last three are inside the region found
    # while fixing it, below the 1e101 the issue measured.
    CRASHED_SCIPY: ClassVar[list] = [
        (-501.0, -1e101, -1e101),
        (-60.0, -1e101, -1e101),
        (-60.0, -1e300, -1e300),
        (-120.0, -1e101, -1e300),
        (-50.0, -1e16, -1e16),
        (-60.0, -1e16, -1e14),
        (-501.0, -1e20, -1e20),
    ]
    # Past the 1e7 summed terms; the last is terminating (every double past
    # 2^53 is an integer) and crashed scipy.
    UNSUMMED: ClassVar[list] = [
        (-2e7, -1e101, -1e101),
        (-1e8, -1e300, -1e300),
        (-1e101, -1e300, -1e300),
    ]

    @staticmethod
    def _want(a, b, z):
        with mpmath.workdps(30):
            return _mp_double(mpmath.hyp1f1(int(a), b, z, maxprec=400_000))

    @staticmethod
    def _assert_matches(got, want):
        if math.isfinite(want) and want != 0.0:
            # Measured: 0.5471566423907614 exactly (the one finite value).
            assert got == pytest.approx(want, rel=5e-16, abs=0)
        else:
            assert got == want and math.copysign(1.0, got) == math.copysign(1.0, want)

    @pytest.fixture
    def scipy_calls(self, monkeypatch):
        import scipy.special as sp

        calls = []
        real = sp.hyp1f1

        def spied(a, b, z):
            a, b, z = np.broadcast_arrays(a, b, z)
            calls.extend(zip(a.ravel(), b.ravel(), z.ravel(), strict=True))
            if np.any(b <= -1e15):
                raise AssertionError("scipy's hyp1f1 called past the cut")
            return real(a, b, z)

        monkeypatch.setattr(sp, "hyp1f1", spied)
        return calls

    @pytest.mark.parametrize("a, b, z", CRASHED_SCIPY)
    def test_crash_inputs_return_in_a_subprocess(self, a, b, z):
        got, caught = _hyp1f1_in_a_subprocess(a, b, z)
        self._assert_matches(got, self._want(a, b, z))
        assert not caught

    @pytest.mark.parametrize("a", [-50.0, -1e300])
    def test_minus_infinite_b_and_z_return_nan_in_a_subprocess(self, a):
        # z / b has no limit; scipy crashed here.
        got, caught = _hyp1f1_in_a_subprocess(a, -math.inf, -math.inf)
        assert np.isnan(got)
        assert not caught

    def test_minus_infinite_b_is_the_series_limit(self, scipy_calls, recwarn):
        z = np.array([3.0, -1e300, 0.0, math.inf])
        got = hyp1f1(-50.0, -math.inf, z)
        assert np.array_equal(got[:3], np.ones(3)) and np.isnan(got[3])
        assert not scipy_calls
        assert not recwarn

    @pytest.mark.parametrize("a, b, z", UNSUMMED)
    def test_unsummed_inputs_are_nan_in_a_subprocess(self, a, b, z):
        got, caught = _hyp1f1_in_a_subprocess(a, b, z)
        assert np.isnan(got)
        assert len(caught) == 1 and "budget" in caught[0]

    def test_scipy_is_not_called_past_the_cut(self, scipy_calls, recwarn):
        kept = [(-58.0, 3.0, 3.0), (-60.0, -9.99e14, 3.0), (-60.0, 1e101, 3.0)]
        a, b, z = (np.array(c) for c in zip(*(self.CRASHED_SCIPY + kept), strict=True))
        got = hyp1f1(a, b, z)
        assert scipy_calls == kept
        for gi, ai, bi, zi in zip(got, a, b, z, strict=True):
            self._assert_matches(gi, self._want(ai, bi, zi))
        assert not recwarn

    def test_refused_sum_past_the_cut_is_nan_with_warning(self, scipy_calls):
        # 5,001 terms of 1F1(-5000; -1e16; -1e16) cancel past the budget.
        with pytest.warns(RuntimeWarning, match="budget"):
            assert np.isnan(hyp1f1(-5000.0, -1e16, -1e16))
        assert not scipy_calls


class TestZeroNumeratorParameter:
    """1F1(0; b; z) = 1; scipy returns inf at any negative integer b."""

    def test_is_one_for_any_b_and_z(self, recwarn):
        b = np.array([-math.inf, -1e300, -1e16, -3.0, -0.5, 3.0, 1e300, math.inf])
        z = np.array([-1e300, -1e16, 0.0, 3.0, 1e300, math.inf, -math.inf])
        bb, zz = np.meshgrid(b, z)
        assert np.array_equal(hyp1f1(0.0, bb, zz), np.ones(bb.shape))
        assert not recwarn

    def test_nan_argument_stays_nan(self):
        assert np.isnan(hyp1f1(0.0, -3.0, math.nan))
        assert np.isnan(hyp1f1(0.0, math.nan, 3.0))


class TestPastTheSummedRange:
    """Past 1e7 terms a terminating series is not summed, and scipy's value
    was returned unchecked and silently (#307); it now carries the warnings
    of a series refused by the budget."""

    def test_finite_scipy_value_is_flagged_unverified(self):
        import scipy.special as sp

        # #307 measured scipy's value 3.4e-13 off (mpmath).
        a, b, z = -49411108.0, -0.5, 2.4382233129238437e-06
        with pytest.warns(RuntimeWarning, match="unverified"):
            got = hyp1f1(a, b, z)
        assert got == sp.hyp1f1(a, b, z)

    @pytest.mark.parametrize(
        "a, b, z",
        [
            (-10000001.0, 3.0, 3.0),
            (-22493905.0, 1.0, 5.813236948981702e-07),
            (-10000000.0, 3.0, 3.0),
        ],
    )
    def test_non_finite_scipy_value_is_nan_with_warning(self, a, b, z):
        # The last is the summed range's own limit, refused by the budget:
        # the warning no longer stops at abs(a) = 1e7.
        with pytest.warns(RuntimeWarning, match="budget"):
            assert np.isnan(hyp1f1(a, b, z))


class TestTailBoundAndUnderflow:
    """#317 and #318: what may end a series sum."""

    @staticmethod
    def _exact(p, q, z, n):
        term = total = Fraction(1)
        for k in range(1, n + 1):
            num = Fraction(1)
            for x in p:
                num *= Fraction(x) + k - 1
            den = Fraction(k)
            for x in q:
                den *= Fraction(x) + k - 1
            term = term * num * Fraction(z) / den
            total += term
        return float(total)

    @pytest.mark.parametrize("z", [1e-5, -1e-5])
    def test_no_early_stop_for_p_above_q_plus_one(self, z):
        # The terms fall to about 1e-60 near k = 113 and grow to 1e130 and
        # past: the sum stopped at 0.990. Measured 0 and 7.4e-16 off.
        p, q = [-1000.0, 1.0, 1.0, 1.0], [1.0]
        got = generalized_hypergeometric(p, q, z, max_terms=1002)
        assert got == pytest.approx(self._exact(p, q, z, 1000), rel=4e-15, abs=0)

    @pytest.mark.parametrize(
        "p,q",
        [
            ([1e-170, 1e-170], [1e-300, 2.0]),  # product underflows to 0
            ([1e-160, 1e-160], [1e-300, 2.0]),  # product is subnormal
            ([1e-170, 1e-170, 1e200], [1e-300, 2.0, 1e200]),  # and recovers
        ],
    )
    def test_underflowed_product_does_not_end_the_sum(self, p, q, recwarn):
        # It was 1.0, 2.0757776e278 and 1.0. Measured at most 3.6e-15 off.
        with mpmath.workdps(60):
            want = float(mpmath.hyper(p, q, 700.0))
        got = generalized_hypergeometric(p, q, 700.0, max_terms=3000)
        assert got == pytest.approx(want, rel=2e-14, abs=0)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_underflowed_product_short_of_max_terms_warns(self):
        # The series needs about 1000 terms; 500 used to "converge" at 1.0.
        with pytest.warns(RuntimeWarning, match="did not reach tol"):
            generalized_hypergeometric([1e-170, 1e-170], [1e-300, 2.0], 700.0)

    def test_underflowed_denominator_is_not_a_pole(self):
        # (1e-200)^2 underflows to 0: ZeroDivisionError before.
        p, q = [1.5, 2.0], [1e-200, 1e-200]
        assert generalized_hypergeometric(p, q, 3.0) == math.inf  # 3.8e403
        with mpmath.workdps(60):
            want = float(mpmath.hyper(p, q, 1e-300))
        got = generalized_hypergeometric(p, q, 1e-300)
        assert got == pytest.approx(want, rel=1e-15, abs=0)
        with pytest.raises(ZeroDivisionError):
            generalized_hypergeometric([-5.0, 1.0], [-2.0, 1.0], 1.0)

    @pytest.mark.parametrize(
        "p,q,z",
        [
            ([1.0, 1.0], [1e300, 2.0], 1.0),  # large b: 1 / (k + b) bounds it
            ([1.0, 1.0], [-99999.5, 2.0], 1e-3),  # k + b <= 0: 1 / 0.5 does
        ],
    )
    def test_bound_holds_where_k_is_below_abs_b(self, p, q, z, recwarn):
        with mpmath.workdps(60):
            want = float(mpmath.hyper(p, q, z))
        got = generalized_hypergeometric(p, q, z)
        assert got == pytest.approx(want, rel=1e-15, abs=0)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_array_with_an_entry_that_underflows_after_converging(self):
        p, q = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
        got = generalized_hypergeometric(p, q, [1e-300, 5.0])
        assert got[0] == 1.0
        assert got[1] == pytest.approx(float(mpmath.hyper(p, q, 5.0)), rel=1e-15, abs=0)

    def test_stop_is_relative_to_a_cancelling_sum(self):
        # Stopping against the largest term left it 7e-14 off.
        p, q, z = [], [3.2, 1.49], -35.391762064464174
        with mpmath.workdps(60):
            want = float(mpmath.hyper(p, q, z))
        got = generalized_hypergeometric(p, q, z)
        assert got == pytest.approx(want, rel=2e-14, abs=0)

    def test_bound_does_not_underflow_to_zero(self, recwarn):
        # 1 / (k + 1e200)^2 underflowed the bound to 0, certifying the sum
        # after one term (101 and 2.0). The value is about exp(z / 1e100).
        p, q = [1e300], [1e200, 1e200]
        for z in (1e102, 1e100):
            with mpmath.workdps(60):
                want = float(mpmath.hyper(p, q, z))
            got = generalized_hypergeometric(p, q, z)
            assert got == pytest.approx(want, rel=1e-13, abs=0)
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_certified_entries_are_not_summed_again(self, monkeypatch):
        # Converged entries kept being multiplied while one slow entry ran,
        # underflowed and were all re-summed.
        from pytcl.mathematical_functions.special_functions import hypergeometric

        seen = []
        real = hypergeometric._hypergeometric_series_scaled
        monkeypatch.setattr(
            hypergeometric,
            "_hypergeometric_series_scaled",
            lambda a, b, z, *rest: seen.append(len(z)) or real(a, b, z, *rest),
        )
        z = np.append(np.linspace(-1.0, 1.0, 200), -60.0)
        got = generalized_hypergeometric([1.0, 2.0], [3.0, 4.0], z)
        assert not seen
        assert got[-1] == pytest.approx(
            float(mpmath.hyper([1, 2], [3, 4], -60.0)), rel=1e-12, abs=0
        )

    def test_no_bound_with_more_low_offsets_than_slots(self):
        # Two b with k + b <= 0 and one unpaired slot: no bound until k
        # passes 99999.5, so 500 terms warn; the value is still the sum.
        from pytcl.mathematical_functions.special_functions import hypergeometric

        p, q = [1.0, 1.0], [-99999.5, -3.5]
        params = hypergeometric._tail_bound_parameters(np.array(p), np.array(q))
        assert hypergeometric._tail_ratio_bound(*params, 1) == math.inf
        with mpmath.workdps(60):
            want = float(mpmath.hyper(p, q, -2.0))
        with pytest.warns(RuntimeWarning, match="did not reach tol"):
            got = generalized_hypergeometric(p, q, -2.0)
        assert got == pytest.approx(want, rel=1e-14, abs=0)

    def test_no_bound_before_a_negative_integer_b(self):
        # b = -500 is a pole the terminating series never reaches; before
        # k = 500 its distance to an integer is 0, so there is no bound, and
        # the sum ends on its zero term.
        from pytcl.mathematical_functions.special_functions import hypergeometric

        p, q, z = [-10.0, 1.0], [-500.0, 2.0], 1.5
        params = hypergeometric._tail_bound_parameters(np.array(p), np.array(q))
        assert hypergeometric._tail_ratio_bound(*params, 1) == math.inf
        got = generalized_hypergeometric(p, q, z)
        assert got == pytest.approx(self._exact(p, q, z, 10), rel=1e-15, abs=0)
