"""
Hypergeometric functions.

This module provides hypergeometric functions commonly used in
mathematical physics, probability theory, and special function evaluation.

Performance
-----------
The generalized hypergeometric function uses Numba JIT compilation for
the series summation loop, providing significant speedup for the general
case (p > 2 or q > 1).
"""

import math
import warnings
from fractions import Fraction
from typing import Any

import numpy as np
import scipy.special as sp
from numba import njit
from numpy.typing import ArrayLike, NDArray

_DOUBLE_TINY = float(np.finfo(np.float64).tiny)
_DOUBLE_EPS = float(np.finfo(np.float64).eps)


@njit(cache=True)
def _tail_bound_parameters(
    a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """For ``_tail_ratio_bound``: the numerator offsets ``|a_i|`` and the
    denominator offsets ``b_i`` and 1 (the ``j + 1`` of ``j!``), each in
    descending order, and each denominator offset's distance to the nearest
    integer.
    """
    alpha = np.sort(np.abs(a))[::-1].copy()
    beta = np.empty(len(b) + 1, dtype=np.float64)
    beta[: len(b)] = b
    beta[len(b)] = 1.0
    beta = np.sort(beta)[::-1].copy()
    distance = np.abs(beta - np.round(beta))
    return alpha, beta, distance


@njit(cache=True)
def _tail_ratio_bound(
    alpha: np.ndarray[Any, Any],
    beta: np.ndarray[Any, Any],
    distance: np.ndarray[Any, Any],
    k: int,
) -> float:
    """A bound R(k) with |t_(j+1) / t_j| <= |z| R(k) for every j >= k.

    The ratio is |z| prod |a_i + j| / ((j + 1) prod |b_i + j|), with p
    numerator and q + 1 denominator factors. Each numerator factor is at
    most j + alpha_i. A denominator offset with k + beta > 0 has
    |j + beta| = j + beta for j >= k; one with k + beta <= 0 is at least its
    distance to the nearest integer for every j. The q + 1 - p unpaired
    denominators are the latter (each bounded by 1 / distance) and then the
    largest of the former (1 / (k + beta), decreasing); the rest are paired
    in descending order with the numerators, and a paired factor
    (j + alpha) / (j + beta) is at most max(1, (k + alpha) / (k + beta))
    for every j >= k (it decreases in j when alpha > beta and stays below 1
    otherwise). Any pairing is valid; this one keeps a large ``b_i`` as a
    whole factor 1 / (k + b_i). Infinite where no bound exists: p > q + 1
    (the ratio grows with j), more offsets with k + beta <= 0 than unpaired
    slots, or such an offset at an integer (a pole).
    """
    p = len(alpha)
    slots = len(beta) - p
    if slots < 0:
        return np.inf
    low = 0
    for i in range(len(beta)):
        if k + beta[i] <= 0.0:
            low += 1
    if low > slots:
        return np.inf
    r = 1.0
    for i in range(p):
        f = (k + alpha[i]) / (k + beta[slots - low + i])
        if f > 1.0:
            r *= f
    # Divisions last, each floored at the smallest normal double: a bound
    # that underflowed to 0 would certify any sum after one term
    # (pFq(1e300; 1e200, 1e200; 1e102) = 2.7e43 stopped at 101).
    for i in range(len(beta) - low, len(beta)):
        if distance[i] == 0.0:
            return np.inf
        r = max(r / distance[i], _DOUBLE_TINY)
    for i in range(slots - low):
        r = max(r / (k + beta[i]), _DOUBLE_TINY)
    return r


@njit(cache=True)
def _hypergeometric_series(
    a: np.ndarray[Any, Any],
    b: np.ndarray[Any, Any],
    z: np.ndarray[Any, Any],
    max_terms: int,
    tol: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], bool]:
    """
    Numba-optimized series summation for generalized hypergeometric function.

    Parameters
    ----------
    a : ndarray
        Numerator parameters (1D array).
    b : ndarray
        Denominator parameters (1D array).
    z : ndarray
        Argument values (1D array).
    max_terms : int
        Maximum number of series terms.
    tol : float
        Convergence tolerance.

    Returns
    -------
    result : ndarray
        Computed pFq values for each z.
    max_term : ndarray
        Largest term magnitude seen for each z; the rounding error of
        ``result`` scales with it, not with ``result``.
    converged : bool
        False when max_terms was exhausted before the tolerance held.
    """
    n_z = len(z)
    p = len(a)
    q = len(b)

    result = np.ones(n_z, dtype=np.float64)
    term = np.ones(n_z, dtype=np.float64)
    max_term = np.ones(n_z, dtype=np.float64)

    # A small term ends the sum only with a bound on everything after it: a
    # parameter one ulp from -3 makes term 4 tiny, but the terms after it
    # grow again (2F2(-3 + ulp, 1; 2, 3; 40) stopped 1.25e-10 off). Every
    # later term ratio is at most r = |z| R(k) (``_tail_ratio_bound``), so
    # the rest of the sum is at most |term| r / (1 - r) once r < 1. For
    # p > q + 1 (terminating series only) there is no such bound and the
    # sum runs to its zero term.
    alpha, beta, distance = _tail_bound_parameters(a, b)
    abs_z = np.abs(z)
    first_open = 0
    resumable = p <= q + 1

    for k in range(1, max_terms):
        # A product that underflows (to 0 or into the subnormals, where its
        # digits go) can be followed by terms that grow back:
        # 2F2(1e-170, 1e-170; 1e-300, 2; 700) = 2.1e258 stopped at 1.0 when
        # its numerator product underflowed to 0, and with 1e-160 the
        # subnormal product left it 1.1e-5 off. Only an exact zero factor or
        # z ends a series; an entry with an underflowed step is summed again
        # with ``_hypergeometric_series_scaled``.
        num_factor = 1.0
        zero_factor = False
        underflow = False
        for i in range(p):
            f = a[i] + (k - 1)
            if f == 0.0:
                zero_factor = True
            num_factor *= f
            if abs(num_factor) < _DOUBLE_TINY and not zero_factor:
                underflow = True
        den_factor = float(k)
        pole = False
        for i in range(q):
            g = b[i] + (k - 1)
            if g == 0.0:
                pole = True
            den_factor *= g
            if abs(den_factor) < _DOUBLE_TINY:
                underflow = True
        # A pole of the denominator still raises ZeroDivisionError; a
        # product that underflowed to 0 (two b near 1e-200) is summed again.
        if den_factor == 0.0 and not pole:
            ratio = np.inf
        else:
            ratio = num_factor / den_factor
        if abs(ratio) < _DOUBLE_TINY and not zero_factor:
            underflow = True
        bound = _tail_ratio_bound(alpha, beta, distance, k)
        for j in range(n_z):
            tz = term[j] * z[j]
            t = tz * ratio
            # An entry the scan already certified (j < first_open) needs no
            # further terms, so its underflow does not send it to be summed
            # again.
            if (
                term[j] != 0.0
                and z[j] != 0.0
                and not zero_factor
                and not (resumable and j < first_open)
                and (underflow or abs(tz) < _DOUBLE_TINY or abs(t) < _DOUBLE_TINY)
            ):
                t = np.nan
            term[j] = t
            result[j] += t
            # Relative to the largest term, not the partial sum: an
            # alternating series cancels the sum far below its terms.
            at = abs(t)
            if at > max_term[j]:
                max_term[j] = at

        # Convergence scan, kept out of the update loop so that loop stays
        # cheap. For p <= q + 1 an element that met the tail bound has its
        # whole remaining sum bounded, so the scan resumes at the first
        # element that failed last time;
        # for p > q + 1 there is no bound and only zero terms end the sum.
        # A non-finite term can change nothing further and is skipped: a NaN
        # z or parameter, or a term past the double range or underflowed,
        # which the caller sums again with ``_hypergeometric_series_scaled``.
        converged = True
        for j in range(first_open, n_z):
            t = term[j]
            if not math.isfinite(t):
                continue
            r = abs_z[j] * bound
            # abs(t) * r / (1 - r) < tol * scale, without the division. The
            # scale is the largest term, or the sum where it cancels below
            # that (no lower than the eps * largest term its rounding
            # already costs): 0F2(; 3.2, 1.49; -35.4) stopped 7e-14 off
            # against the largest term and 4e-15 off against the sum.
            scale = min(max_term[j], max(abs(result[j]), _DOUBLE_EPS * max_term[j]))
            if not (r < 1.0 and abs(t) * r < tol * scale * (1.0 - r)):
                converged = False
                if resumable:
                    first_open = j
                break
        if not converged:
            # An exactly zero term (a terminating series) stays zero.
            converged = True
            for j in range(n_z):
                t = term[j]
                if math.isfinite(t) and t != 0.0:
                    converged = False
                    break
        if converged:
            break

    return result, max_term, converged


@njit(cache=True)
def _hypergeometric_series_scaled(
    a: np.ndarray[Any, Any],
    b: np.ndarray[Any, Any],
    z: np.ndarray[Any, Any],
    max_terms: int,
    tol: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], bool]:
    """``_hypergeometric_series`` for sums whose terms leave the double range.

    A tiny ``b`` (``1/b`` past the double range) or terms that grow past it
    while the sum cancels back into range (2F2(1, 1; 3e-308, 2; -30) =
    -1.11e306 with terms near 1e318) overflow the plain sum to inf or NaN.
    Here each term is carried as a mantissa in [0.5, 1) and an integer
    exponent (``frexp``), and the sum and the largest term in units of 2^E,
    E the largest term exponent so far, so no term overflows or underflows
    to 0. Scaling by a power of 2 is exact and the mantissa products round
    as products of doubles do. A partial sum or term shifted down past the
    double range loses at most 2^-1075 in units where the largest term is
    at least 1/2, far below its rounding error. Each entry is summed on its
    own, with the stopping rule of ``_hypergeometric_series``.

    Returns
    -------
    result, max_term : ndarray
        The sum and the largest term magnitude, in units of ``2**exponent``.
    exponent : ndarray of int64
    converged : bool
        False when some entry exhausted ``max_terms``.
    """
    n_z = len(z)
    p = len(a)
    q = len(b)
    result = np.empty(n_z, dtype=np.float64)
    max_term = np.empty(n_z, dtype=np.float64)
    exponent = np.empty(n_z, dtype=np.int64)
    alpha, beta, distance = _tail_bound_parameters(a, b)
    all_converged = True
    for j in range(n_z):
        zm, ze = math.frexp(z[j])
        abs_z = abs(z[j])
        tm, te = 0.5, 1
        top = 1
        total = 0.5
        largest = 0.5
        converged = False
        for k in range(1, max_terms):
            num, num_e = zm, ze
            for i in range(p):
                fm, fe = math.frexp(a[i] + (k - 1))
                num, e = math.frexp(num * fm)
                num_e += fe + e
            den, den_e = math.frexp(float(k))
            for i in range(q):
                fm, fe = math.frexp(b[i] + (k - 1))
                den, e = math.frexp(den * fm)
                den_e += fe + e
            tm, e = math.frexp(tm * num / den)
            te += num_e - den_e + e
            if tm == 0.0:
                converged = True
                break
            if te > top:
                total = math.ldexp(total, top - te)
                largest = math.ldexp(largest, top - te)
                top = te
            t = math.ldexp(tm, te - top)
            total += t
            at = abs(t)
            if at > largest:
                largest = at
            r = abs_z * _tail_ratio_bound(alpha, beta, distance, k)
            scale = min(largest, max(abs(total), _DOUBLE_EPS * largest))
            if r < 1.0 and at * r < tol * scale * (1.0 - r):
                converged = True
                break
        if not converged:
            all_converged = False
        result[j] = total
        max_term[j] = largest
        exponent[j] = top
    return result, max_term, exponent, all_converged


# scipy's hyp1f1 takes time proportional to |z| for non-terminating 1F1 at
# z > 0 (14 s at 1e13, over 60 s at 1e14; scipy 1.17.1) and at z < 0 when
# b - a is a non-positive integer (4 s at -1e12, 36 s at -1e13). From 1e9 on
# it is not called: non-terminating 1F1 uses the DLMF 13.7.2 expansion. From
# 1e2 on the expansion is also used where it is at least as accurate as
# scipy: always for z > 0 (where it only ever returns an overflow), and for
# z < 0 when b > 0 and b - a > 0.
_HYP1F1_ASYMPTOTIC_MIN_ABS_Z = 1e2
_HYP1F1_SCIPY_MAX_ABS_Z = 1e9
# scipy's hyp1f1 crashes the interpreter (SIGSEGV, #306) on terminating
# series; on grids run in subprocesses (scipy 1.17.1, macOS arm64) only with
# a <= -50, b at or below -4.51e15 (-4503599627370497 did not) and z below
# about b / 100, and never with b above -1e15 (240 points with z to +-1e300).
# The boundary is measured, not derived, so the cut is a conservative one
# below the measured region, on b alone and 4.5 times inside the smallest
# crashing b; entries at or below it are summed without calling scipy.
_HYP1F1_SCIPY_MIN_B = -1e15
_LOG_DOUBLE_MAX = math.log(np.finfo(np.float64).max)
_LOG_DOUBLE_TINY = math.log(np.finfo(np.float64).smallest_subnormal)
_LOG_EPS = math.log(np.finfo(np.float64).eps)
_LN2 = math.log(2.0)
_LN10 = math.log(10.0)
_CERTIFIED_SUM_MAX_TERMS = 10_000_000
# Work budget of the decimal fallback for series that cancel past double
# precision, in digits times terms: about 2 ns each at 800 digits (819 digits
# over 7,680 terms took 14 ms) plus about 0.8 us per term of interpreter
# overhead at any precision, so a certified-series element takes at most about
# half a second; a terminating series is charged at least
# ``_TERMINATING_MIN_PRECISION`` digits per term, more for long operands; the
# worst of 1,106 inputs tried (a to -3.9e5, b and z from 1e-320 to 1e300) took
# 0.62 s.
_DECIMAL_MAX_WORK = 200_000_000
# A non-terminating series summed in decimal stops once the bound on its
# remaining terms is at most this fraction of the sum: a ten-thousandth of
# the 0.1 * 2^-53 the decimal sums are held to.
_SERIES_TAIL_TOL = 1e-21
_TERM_FLOOR = 2.0**-64
_ASYMPTOTIC_MAX_TERMS = 200
# scipy's hyp1f1 at 1e2 <= -z < 1e9 loses up to eps * abs(b - a) / d of its
# relative accuracy when the exact b - a is a distance d from a pole of
# Gamma(b - a) (a non-positive integer), b - a not being carried exactly
# inside it. Inside this distance the expansion is used where it certifies.
_POLE_DISTANCE = 1e-6


def _asymptotic_sum(p: float, q: float, x: float) -> float | None:
    """Sum (p)_s (q)_s / (s! x^s) to double precision, or None.

    None when the terms start to grow before they fall below half an ulp
    of the sum: the expansion is then not accurate at this ``x``.
    """
    total, term = 1.0, 1.0
    for s in range(_ASYMPTOTIC_MAX_TERMS):
        nxt = term * (p + s) * (q + s) / ((s + 1) * x)
        if nxt == 0.0:
            return total
        if abs(nxt) >= abs(term):
            return None
        total += nxt
        if abs(nxt) <= 0.5 * np.finfo(np.float64).eps * abs(total):
            return total
        term = nxt
    return None


def _xmul(*factors: float) -> tuple[float, int]:
    """Product as (mantissa, exponent) so intermediates cannot overflow."""
    m, e = 1.0, 0
    for f in factors:
        fm, fe = math.frexp(f)
        m, de = math.frexp(m * fm)
        e += fe + de
    return m, e


def _xpow(x: float, p: float) -> tuple[float, int]:
    """x**p as (mantissa, exponent); p is halved exactly until x**p fits."""
    k = 0
    while abs(p * math.log2(x)) / 2.0**k > 1000.0:
        k += 1
    m, e = math.frexp(x ** (p / 2.0**k))
    for _ in range(k):
        m, de = math.frexp(m * m)
        e = 2 * e + de
    return m, e


def _sinpi(x: float) -> float:
    """sin(pi x) with the argument reduced exactly."""
    n = round(x)
    r = math.sin(math.pi * (x - n))
    return -r if n % 2 else r


def _sinpi_diff(b: float, a: float) -> float:
    """sin(pi (b - a)) without rounding ``b - a`` first.

    Near a pole of Gamma(b - a) the rounding of ``b - a`` is amplified by
    1/sin; here both arguments are reduced exactly and their fractional
    difference is carried with its rounding error (TwoSum).
    """
    nb, na = round(b), round(a)
    rb, ra = b - nb, a - na
    d = rb - ra
    t = d - rb
    err = (rb - (d - t)) + (-ra - t)
    n = round(d)
    r = math.sin(math.pi * ((d - n) + err))
    return -r if (nb - na + n) % 2 else r


def _two_diff(b: Any, a: Any) -> tuple[Any, Any]:
    """``b - a`` as the rounded difference and its exact error (TwoSum)."""
    c = b - a
    t = c - b
    return c, (b - (c - t)) + (-a - t)


def _pole_distance(b: Any, a: Any) -> Any:
    """Distance from the exact ``b - a`` to the nearest non-positive integer.

    Zero exactly when the exact difference is a non-positive integer, a
    pole of Gamma(b - a): the rounded difference alone says -300 for
    -400.3 - (-100.3), whose exact value is -300 - 1.4e-14. Exact for
    abs(b - a) < 2**53; beyond that the TwoSum error can itself be an
    integer and the distance is only approximate (never a false zero).
    Scalars and arrays alike.
    """
    c, err = _two_diff(b, a)
    n = np.minimum(0.0, np.round(c))
    return np.abs((c - n) + err)


def _lgamma_diff(b: float, a: float) -> tuple[float, float]:
    """log(abs(Gamma(b - a))) and the sign of Gamma(b - a), ``b - a`` exact.

    Below 1/2 the reflection formula is used with sin(pi (b - a)) from the
    exactly reduced difference, so a near-pole value is right; at a pole
    the result is (inf, 0.0).
    """
    c = b - a
    if c >= 0.5:
        return float(sp.gammaln(c)), 1.0
    s = _sinpi_diff(b, a)
    if s == 0.0:
        return math.inf, 0.0
    log_abs = math.log(math.pi) - math.log(abs(s)) - float(sp.gammaln(1.0 - c))
    return log_abs, math.copysign(1.0, s)


_STIRLING_COEFFS = tuple(
    bn / (2 * k * (2 * k - 1))
    for k, bn in enumerate(
        (1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6, -3617 / 510),
        start=1,
    )
)


def _gamma_ratio_stirling(b: float, a: float) -> tuple[float, int]:
    """Gamma(b) / Gamma(b - a) for b, b - a >= 20, as (mantissa, exponent).

    The difference of Stirling series, b^a exp(R) with
    R = -(b - a - 1/2) log1p(-a/b) - a + sum_k c_k (b^(1-2k) - (b-a)^(1-2k)),
    never feeds the rounded ``b - a`` to a Gamma function, so the error
    stays near eps * abs(a) instead of growing with b.
    """
    c = b - a
    r = -(c - 0.5) * math.log1p(-a / b) - a
    r += sum(
        ck * (b ** (1 - 2 * k) - c ** (1 - 2 * k))
        for k, ck in enumerate(_STIRLING_COEFFS, start=1)
    )
    m, e = _xpow(b, a)
    k = math.floor(r / _LN2)
    m, de = math.frexp(m * math.exp(r - k * _LN2))
    return m, e + k + de


def _gamma_ratio(b: float, a: float) -> tuple[float, int] | None:
    """Gamma(b) / Gamma(b - a) as (mantissa, exponent), or None.

    Positive arguments are shifted down to about 10 (near 170 an ulp of
    ``b - a`` is 3e-14, which digamma turns into 1e-13 in Gamma, and
    scipy's ``poch`` is no better); negative ones are reflected with an
    exactly reduced sin(pi x). None when no shift fits in 10,000 steps.
    """
    c = b - a
    if b > 0 and c > 0 and min(b, c) >= 20.0:
        return _gamma_ratio_stirling(b, a)
    if b > 0 and c > 0:
        hi, lo = max(b, c), min(b, c)
        n = max(0, math.ceil(hi - 170.0), math.floor(lo - 10.0))
        if lo - n <= 0 or n > 10_000:
            return None
        m, e = _xmul(sp.gamma(b - n), sp.rgamma(b - n - a))
        for k in range(1, n + 1):
            bk = b - k
            fm, fe = math.frexp(bk / (bk - a))
            m, de = math.frexp(m * fm)
            e += fe + de
        return m, e
    if b < 0 and c < 0:
        inner = _gamma_ratio(1.0 - c, a)
        if inner is None:
            return None
        m, e = _xmul(inner[0], _sinpi_diff(b, a) / _sinpi(b))
        return m, e + inner[1]
    if max(b, 1.0 - b) > 170.0 or max(c, 1.0 - c) > 170.0:
        return None
    if b > 0:
        return _xmul(sp.gamma(b), _sinpi_diff(b, a) / math.pi, sp.gamma(1.0 - c))
    return _xmul(math.pi / _sinpi(b), sp.rgamma(1.0 - b), sp.rgamma(c))


def _xvalue(m: float, e: int) -> float:
    with np.errstate(over="ignore", under="ignore"):
        return float(np.ldexp(m, e))


def _proven_overflow(log_mag: float, scale: float) -> bool:
    """Whether ``log_mag`` exceeds the double range beyond its rounding
    error (about ``eps * scale``)."""
    return log_mag > _LOG_DOUBLE_MAX + 1e-12 * scale + 1e-9


def _overflow_from_tail(a: float, b: float, z: float) -> float:
    """``+-inf`` when the 1F1 series at z > 0 provably overflows, else NaN.

    From k0 = max(0, ceil(-a), ceil(-b)) on, every term has the sign of
    Gamma(b)/Gamma(a), so the tail is at least its largest term in
    magnitude. The overflow is proven when that term less a bound on the
    sum of the terms before k0 (k0 times the largest of them, which must
    stay under half the tail term) exceeds the double range.
    """
    k0 = max(0, math.ceil(-a), math.ceil(-b))
    if k0 > 1_000_000:
        return np.nan
    log_z = math.log(z)
    log_head_bound = -math.inf
    if k0:
        k = np.arange(k0, dtype=np.float64)
        with np.errstate(divide="ignore"):
            log_ratio = np.log(np.abs((a + k) / (b + k))) + log_z - np.log(k + 1)
        log_head = np.concatenate(([0.0], np.cumsum(log_ratio)[:-1]))
        log_head_bound = math.log(k0) + float(np.max(log_head))
        if log_head_bound > _LOG_DOUBLE_MAX - 10.0:
            return np.nan

    def _log_term(k: float) -> float:
        return (
            sp.gammaln(a + k)
            - sp.gammaln(a)
            - sp.gammaln(b + k)
            + sp.gammaln(b)
            + k * log_z
            - sp.gammaln(k + 1.0)
        )

    # The terms peak where (a + k) z = (b + k)(k + 1).
    q = b + 1.0 - z
    disc = q * q - 4.0 * (b - a * z)
    peak = (-q + math.sqrt(disc)) / 2.0 if disc >= 0 else float(k0)
    candidates = {float(k0)} | {
        float(k) for k in (math.floor(peak), math.ceil(peak)) if k >= k0
    }
    best = max(_log_term(k) for k in candidates)
    scale = abs(best) + max(candidates) * (abs(log_z) + 50.0)
    if log_head_bound > best - _LN2:
        return np.nan
    log_lower = best + math.log1p(-math.exp(log_head_bound - best))
    if _proven_overflow(log_lower, scale):
        return sp.gammasgn(b) * sp.gammasgn(a) * np.inf
    return np.nan


_SERIES_BLOCK = 512


@njit(cache=True)
def _series_pass1(a, b, z, n):
    """Stream the 1F1 term-ratio recurrence in mantissa/exponent form.

    Returns the number of terms actually needed (the block-end early stop
    of ``_certified_series``), the largest term exponent, and the last
    term's mantissa and exponent. Never stores the terms.
    """
    m, e = 0.5, 1
    top = 1
    for k in range(n):
        rm, re = math.frexp((a + k) * z / ((b + k) * (k + 1.0)))
        m, de = math.frexp(m * rm)
        e = e + re + de
        if m != 0.0 and e > top:
            top = e
        stop = k + 1
        if (
            stop % _SERIES_BLOCK == 0
            and stop < n
            and stop > abs(b)
            and (stop + abs(a)) * abs(z) <= 0.5 * (stop - abs(b)) * (stop + 1.0)
            and (m == 0.0 or e < top - 70)
        ):
            return stop, top, m, e
    return n, top, m, e


@njit(cache=True)
def _series_pass2(a, b, z, n, top):
    """Sum the terms scaled by 2^-top (Ogita-Rump-Oishi Sum2).

    Terms below 2^-64 are counted, not summed. Returns the compensated sum,
    the plain sum of the kept magnitudes, the number of kept and dropped
    terms, and the scaled last term.
    """
    m, e = 0.5, 1
    s = 0.0
    c = 0.0
    mag = 0.0
    kept = 0
    dropped = 0
    x = math.ldexp(m, e - top)
    for k in range(n + 1):
        if k:
            rm, re = math.frexp((a + (k - 1)) * z / ((b + (k - 1)) * k))
            m, de = math.frexp(m * rm)
            e = e + re + de
            x = math.ldexp(m, e - top) if e - top > -1100 else 0.0
        if abs(x) >= 2.0**-64:
            t = s + x
            bp = t - s
            c += (s - (t - bp)) + (x - bp)
            s = t
            mag += abs(x)
            kept += 1
        else:
            dropped += 1
    return s + c, mag, kept, dropped, x


def _certified_series(
    a: float, b: float, z: float, a_err: float = 0.0
) -> tuple[float, float] | None:
    """Sign of 1F1(a; b; z) and the log of a lower bound on its magnitude
    from its series, or None.

    Terms are formed by the term-ratio recurrence in mantissa/exponent form
    (relative error under 8 k eps in term k), up to
    N = 2 max(abs(a), abs(b)) + 6 abs(z) + 100 or, earlier, the first block
    end N > abs(b) with r <= 1/2 below and a term under 2^-70 of the
    largest. Past N each ratio is at most
    r = (N + abs(a)) abs(z) / ((N - abs(b)) (N + 1)) < 1 (r decreases in N
    for N > abs(b)), so the rest is at most abs(t_N) r / (1 - r). The terms
    are scaled by the largest; those at or above 2^-64 are summed with
    Ogita-Rump-Oishi Sum2 (error at most u abs(s) + gamma_n^2 sum abs(t),
    u = 2^-53) and the others are bounded by their count times 2^-63. Two
    streamed passes (numba) keep the memory constant. With E the rounding
    bound plus those, the sign is certified only when abs(sum) > 2 E, and
    the magnitude is then at least abs(sum) - E, which is what is returned
    (the sum itself is known only to within a factor of about 1.5). None
    when the full N exceeds ``_CERTIFIED_SUM_MAX_TERMS``. Where it fails
    from cancellation instead, the sum is repeated in decimal arithmetic at
    the precision the cancellation needs (``_certified_series_decimal``).

    ``a_err`` is the rounding error of ``a`` when it is a rounded difference
    (Kummer's form), so the exact parameter is ``a + a_err``: term k of the
    exact series is term k here times prod_{j<k} (1 + err / (a + j)), within a factor
    exp(+-P) of it with P = a_err sum_{j<N} 1 / abs(a + j). P is added to
    the rounding bound (e^P - 1 < 2 P for P <= 1e-2) and is None beyond
    that, which includes every ``a`` within ``a_err`` of a non-positive
    integer, where the exact and the rounded series differ in kind.
    """
    n = math.ceil(2.0 * max(abs(a), abs(b)) + 6.0 * abs(z) + 100.0)
    if n > _CERTIFIED_SUM_MAX_TERMS:
        return None
    n, top, _, _ = _series_pass1(a, b, z, n)
    perturbation = 0.0
    if a_err:
        perturbation = abs(a_err) * _inverse_distance_sum(a, n)
        if not perturbation <= 1e-2:
            return None
    total, magnitude, kept, dropped, last = _series_pass2(a, b, z, n, top)
    eps = np.finfo(np.float64).eps
    u = eps / 2.0
    gamma = kept * u / (1.0 - kept * u)
    magnitude *= 1.0 + 2.0 * gamma
    # The tail starts from the exact t_n (its rounding and the perturbation
    # included) and, in Kummer's form, from the exact a.
    term_error = 8.0 * (n + 2) * eps + 2.0 * perturbation
    r = (n + abs(a) + abs(a_err)) * abs(z) / ((n - abs(b)) * (n + 1.0))
    remainder = abs(last) * (1.0 + term_error) * r / (1.0 - r)
    error = (
        term_error * magnitude
        + remainder
        + dropped * 2.0 * _TERM_FLOOR
        + u * abs(total)
        + gamma * gamma * magnitude
    )
    if abs(total) > 2.0 * error:
        return math.copysign(1.0, total), math.log(abs(total) - error) + top * _LN2
    # Repeat in decimal at the precision that resolves the double range in
    # units of 2^top, which is what proving an overflow needs (it declines
    # too if the remainder, not rounding, is what fell short).
    digits = math.log10(magnitude) + (top * _LN2 - _LOG_DOUBLE_MAX) / math.log(10.0)
    # At least 40 digits so that a + a_err, two doubles, is exact.
    prec = max(40, math.ceil(digits + math.log10(10.0 * n + 20.0)) + 20)
    if prec * n > _DECIMAL_MAX_WORK:
        return None
    return _certified_series_decimal(a, b, z, a_err, prec)


@njit(cache=True)
def _inverse_distance_sum(a, n):
    """sum_{k<n} 1 / abs(a + k), inf at a non-positive integer a."""
    total = 0.0
    for k in range(n):
        d = abs(a + k)
        if d == 0.0:
            return math.inf
        total += 1.0 / d
    return total


def _certified_series_decimal(
    a: float, b: float, z: float, a_err: float, prec: int
) -> tuple[float, float] | None:
    """``_certified_series`` in ``prec``-digit decimal arithmetic.

    For the series that cancel too deeply for double precision. The inputs
    are doubles, so they convert to decimal exactly, and in Kummer's form
    the exact parameter ``a + a_err`` is used, so no perturbation term is
    needed. With u = 10^(1 - prec) / 2, term k carries a relative error
    under 8 (k + 2) u and the recursive sums add under (n + 2) u times the
    sum of magnitudes, so the rounding bound is (10 n + 20) u times that
    sum (inflated by 1%); the remainder past n is bounded as in double
    precision, with its ratio bound inflated by 1e-12 and doubled for the
    rounding of the last term. Same early stop as the double sum.
    """
    import decimal

    ctx = decimal.Context(prec=prec, Emax=10**9, Emin=-(10**9))
    exact = ctx.create_decimal_from_float
    ad = ctx.add(exact(a), exact(a_err))
    bd, zd = exact(b), exact(z)
    n = math.ceil(2.0 * max(abs(a), abs(b)) + 6.0 * abs(z) + 100.0)
    one = ctx.create_decimal(1)
    negligible = ctx.power(ctx.create_decimal(2), -70)
    term = total = magnitude = largest = one
    for k in range(n):
        kd = ctx.create_decimal(k)
        term = ctx.divide(
            ctx.multiply(ctx.multiply(term, ctx.add(ad, kd)), zd),
            ctx.multiply(ctx.add(bd, kd), ctx.add(kd, one)),
        )
        total = ctx.add(total, term)
        size = abs(term)
        magnitude = ctx.add(magnitude, size)
        largest = max(largest, size)
        stop = k + 1
        if (
            stop % _SERIES_BLOCK == 0
            and stop < n
            and stop > abs(b)
            and (stop + abs(a)) * abs(z) <= 0.5 * (stop - abs(b)) * (stop + 1.0)
            and size < ctx.multiply(largest, negligible)
        ):
            n = stop
            break
    u = ctx.power(ctx.create_decimal(10), 1 - prec) / 2
    r = (n + abs(a) + abs(a_err)) * abs(z) / ((n - abs(b)) * (n + 1.0)) * (1.0 + 1e-12)
    remainder = 2 * abs(term) * exact(r / (1.0 - r))
    error = (10 * n + 20) * u * magnitude * ctx.create_decimal("1.01") + remainder
    if abs(total) <= 2 * error:
        return None
    return (1.0 if total > 0 else -1.0), float(ctx.ln(abs(total) - error))


def _log_hyp1f1_positive(a: float, b: float, z: float) -> float:
    """log 1F1(a; b; z) for a, b > 0 and z >= 0, where every term is positive.

    The terms are summed scaled by the largest, as in ``_certified_series``,
    so a 1F1 beyond the double range still has an accurate logarithm. NaN
    when the series needs more than ``_CERTIFIED_SUM_MAX_TERMS`` terms.
    """
    n = math.ceil(2.0 * max(a, b) + 6.0 * z + 100.0)
    if n > _CERTIFIED_SUM_MAX_TERMS:
        return np.nan
    n, top, _, _ = _series_pass1(a, b, z, n)
    total = _series_pass2(a, b, z, n, top)[0]
    return math.log(total) + top * _LN2


def _certified_overflow(a: float, b: float, z: float) -> float:
    """``+-inf`` when a certified series sum proves 1F1 overflows, else NaN.

    The overflow is proven when the certified lower bound on the magnitude
    exceeds the double range. For z < 0 Kummer's form
    e^z 1F1(b - a; b; -z) is tried first (with b > 0 and b - a > 0 its
    terms are all positive); the rounding error of ``b - a`` is passed on
    to the certification, which accounts for it or declines.
    """
    forms = [(a, b, z, 0.0, 0.0)]
    if z < 0:
        c, err = _two_diff(b, a)
        forms.insert(0, (c, b, -z, z, err))
    for p, q, w, shift, p_err in forms:
        certified = _certified_series(p, q, w, p_err)
        if certified is None:
            continue
        sign, log_lower = certified
        if _proven_overflow(log_lower + shift, abs(log_lower) + abs(shift)):
            return sign * np.inf
        return np.nan
    return np.nan


def _hyp1f1_large_z(a: float, b: float, z: float, overflowed: bool = False) -> float:
    """Non-terminating 1F1(a; b; z), b not a pole, at large ``abs(z)``.

    DLMF 13.7.2 is the sum of an exponential term Gamma(b)/Gamma(a)
    e^z z^(a-b) S_e and an algebraic term Gamma(b)/Gamma(b-a) z^(-a) S_a
    (moduli; the phase factor has modulus 1). Each series must reach half
    an ulp before its terms grow, and the other term must be below an ulp
    of the dominant one; otherwise NaN. For z > 0 only a proven overflow is
    returned (as ``+-inf``): a finite value from the logarithms would lose
    about ``z * eps``. ``overflowed`` marks a z where scipy returned
    ``+-inf``; that is passed on only once proven, here or from the series
    tail (``_overflow_from_tail``).
    """
    if z > 0:
        sign = sp.gammasgn(b) * sp.gammasgn(a)
        if np.isinf(z):
            return sign * np.inf
        fallback = _overflow_from_tail(a, b, z) if overflowed else np.nan
        series = _asymptotic_sum(b - a, 1.0 - a, z)
        if series is None:
            return fallback
        log_z = math.log(z)
        lg_a, lg_b = sp.gammaln(a), sp.gammaln(b)
        log_mag = z + (a - b) * log_z + lg_b - lg_a + math.log(abs(series))
        if _pole_distance(b, a) > 0.0:
            alg_series = _asymptotic_sum(a, a - b + 1.0, z)
            if alg_series is None:
                return fallback
            lg_c = _lgamma_diff(b, a)[0]
            log_alg = lg_b - lg_c - a * log_z + math.log(abs(alg_series))
            if log_alg >= log_mag + _LOG_EPS - 1.0:
                return fallback
        scale = z + abs(a - b) * abs(log_z) + abs(lg_a) + abs(lg_b)
        if _proven_overflow(log_mag, scale):
            return math.copysign(np.inf, sign * series)
        return np.nan

    x = -z
    # The exact b - a decides whether the algebraic term vanishes: the
    # rounded difference is an integer for (-100.3, -400.3), where the term
    # is 4.4e734 at z = -1e10 (fl(b - a) = -300, exact -300 - 1.4e-14).
    algebraic_zero = _pole_distance(b, a) == 0.0
    if np.isinf(x):
        if algebraic_zero or a > 0:
            return 0.0
        return sp.gammasgn(b) * _lgamma_diff(b, a)[1] * np.inf
    if algebraic_zero:
        value, log_alg = 0.0, -np.inf
    else:
        series = _asymptotic_sum(a, a - b + 1.0, x)
        if series is None:
            return np.nan
        coef = _gamma_ratio(b, a)
        if coef is None:
            # Only a result provably out of the double range is returned.
            lg_b = sp.gammaln(b)
            lg_c, sign_c = _lgamma_diff(b, a)
            log_alg = lg_b - lg_c - a * math.log(x) + math.log(abs(series))
            scale = abs(lg_b) + abs(lg_c) + abs(a * math.log(x))
            sign = sp.gammasgn(b) * sign_c * math.copysign(1.0, series)
            if _proven_overflow(log_alg, scale):
                value = sign * np.inf
            elif log_alg < _LOG_DOUBLE_TINY - 1e-12 * scale - 1.0:
                value = sign * 0.0
            else:
                return np.nan
        else:
            pm, pe = _xpow(x, -a)
            m, e = _xmul(coef[0], pm, series)
            e += coef[1] + pe
            value = _xvalue(m, e)
            log_alg = math.log(abs(m)) + e * math.log(2.0)
    floor = max(_LOG_DOUBLE_TINY, log_alg + _LOG_EPS - 1.0)
    log_exp = -x + (a - b) * math.log(x) + sp.gammaln(b) - sp.gammaln(a)
    exp_series = _asymptotic_sum(b - a, 1.0 - a, x)
    if exp_series is None or log_exp + math.log(abs(exp_series)) >= floor:
        return np.nan
    return value


# A terminating series 1F1(-n; b; z) is a polynomial of n + 1 terms that
# cancels when the largest term exceeds the value. scipy's error there is
# not a function of that ratio (it reached 6e16 relative at
# hyp1f1(-267, -32.25, 2.52), where the terms sum to 1e11 against a largest
# term of 8e25), so scipy's value is checked against the sum of the terms
# in double-double arithmetic (~106 bits) with a rounding bound
# (``_terminating_double_double``). Where that bound is at most
# _TERMINATING_RETURN_TOL of the sum, scipy's value is kept when it is
# within _TERMINATING_KEEP_ULPS ulps of the sum and the sum rounded to
# double is returned otherwise; where it is not (the terms exceed the sum by
# more than about 5.6e13 / n), the polynomial is summed again, in exact
# rational arithmetic or in decimal arithmetic (``_terminating_value``).
_TERMINATING_RETURN_TOL = float(np.finfo(np.float64).eps) / 8.0
_TERMINATING_KEEP_ULPS = 4
_TERMINATING_MAX_ROUNDS = 8
# Per-term cost of a Decimal sum is mostly interpreter overhead below a few
# hundred digits (0.8 us per term at 30 digits, 1.3 us at 300, 2.4 us at
# 1000), so no round is run, or charged, below this many digits: the 2e8
# digits-times-terms budget then caps a round at 4e5 terms.
_TERMINATING_MIN_PRECISION = 500
# The rational sum's numerators and denominators grow by the bit lengths of
# b and z (as exact rationals) each term, and the gcds that normalize them
# are quadratic in their size, so its time is about c n^3 L^2 for n terms and
# L bits of b and z together. Measured c (n 100 to 500, L 6 to 2101): 1.3e-13
# to 1.95e-13 at L above 1000 and below 8e-14 at L up to 274; 2e-13 s is
# taken, so this caps the rational sum at about a second. Past it the
# decimal sum, charged by operand digits, is used instead.
_EXACT_MAX_WORK = 5e12
_DD_U2 = 2.0**-106
_DD_DROP_EXPONENT = -900


class _SumRefused(Exception):
    """A terminating series that could not be summed within the budget."""


@njit(cache=True)
def _dd_two_sum(x, y):
    s = x + y
    v = s - x
    return s, (x - (s - v)) + (y - v)


@njit(cache=True)
def _dd_quick_two_sum(x, y):
    s = x + y
    return s, y - (s - x)


@njit(cache=True)
def _dd_two_prod(x, y):
    p = x * y
    tx = 134217729.0 * x
    xh = tx - (tx - x)
    xl = x - xh
    ty = 134217729.0 * y
    yh = ty - (ty - y)
    yl = y - yh
    return p, ((xh * yh - p) + xh * yl + xl * yh) + xl * yl


@njit(cache=True)
def _dd_add(xh, xl, yh, yl):
    sh, sl = _dd_two_sum(xh, yh)
    th, tl = _dd_two_sum(xl, yl)
    vh, vl = _dd_quick_two_sum(sh, sl + th)
    return _dd_quick_two_sum(vh, tl + vl)


@njit(cache=True)
def _dd_mul_d(xh, xl, y):
    ch, cl = _dd_two_prod(xh, y)
    return _dd_quick_two_sum(ch, cl + xl * y)


@njit(cache=True)
def _dd_mul(xh, xl, yh, yl):
    ch, cl = _dd_two_prod(xh, yh)
    return _dd_quick_two_sum(ch, cl + (xh * yl + (xl * yh + xl * yl)))


@njit(cache=True)
def _dd_div(xh, xl, yh, yl):
    q1 = xh / yh
    ph, pl = _dd_mul_d(yh, yl, q1)
    rh, rl = _dd_add(xh, xl, -ph, -pl)
    q2 = rh / yh
    ph, pl = _dd_mul_d(yh, yl, q2)
    rh, rl = _dd_add(rh, rl, -ph, -pl)
    q3 = rh / yh
    qh, ql = _dd_quick_two_sum(q1, q2)
    return _dd_add(qh, ql, q3, 0.0)


@njit(cache=True)
def _terminating_top(a, b, z, n):
    """The largest term exponent of 1F1(a; b; z): ``_series_pass1`` with the
    parameters split into mantissa and exponent, so that no ratio overflows
    or underflows for any finite b and z (b may be 1e-300, z subnormal).
    """
    zm, ze = math.frexp(z)
    m, e = 0.5, 1
    top = 1
    for k in range(n):
        dm, de = math.frexp(b + k)
        rm, re = math.frexp((a + k) * zm / (dm * (k + 1.0)))
        m, de2 = math.frexp(m * rm)
        e = e + re + de2 + ze - de
        if e > top:
            top = e
    return top


@njit(cache=True)
def _dd_series(a, b, z, n, top):
    """The n + 1 terms of 1F1(a; b; z), a an integer, summed in double-double.

    Terms are carried as a double-double mantissa in [0.5, 1) and an integer
    exponent, and scaled by 2^-top; those below 2^-900 are counted, not
    summed. Each factor of the ratio is split into a mantissa and a power of
    two (z once, b + k per step), so the arithmetic stays between 1e-8 and
    1e8 whatever the exponents of b and z. Returns the sum (high, low), the
    sum of the magnitudes of the kept terms, and the number dropped.
    """
    zm, ze = math.frexp(z)
    th, tl = 0.5, 0.0
    e = 1
    sh, sl = 0.0, 0.0
    mag = 0.0
    dropped = 0
    for k in range(n + 1):
        if k:
            kk = k - 1.0
            nh, nl = _dd_two_prod(a + kk, zm)
            dh, dl = _dd_two_sum(b, kk)
            _, de = math.frexp(dh)
            dh = math.ldexp(dh, -de)
            dl = math.ldexp(dl, -de)
            dh, dl = _dd_mul_d(dh, dl, k * 1.0)
            rh, rl = _dd_div(nh, nl, dh, dl)
            th, tl = _dd_mul(th, tl, rh, rl)
            _, dt = math.frexp(th)
            th = math.ldexp(th, -dt)
            tl = math.ldexp(tl, -dt)
            e += dt + ze - de
        if e - top > _DD_DROP_EXPONENT:
            xh = math.ldexp(th, e - top)
            xl = math.ldexp(tl, e - top)
            sh, sl = _dd_add(sh, sl, xh, xl)
            mag += abs(xh)
        else:
            dropped += 1
    return sh, sl, mag, dropped


def _terminating_double_double(
    a: float, b: float, z: float, n: int, top: int
) -> tuple[float, float, float, float]:
    """Sum of the terms of 1F1(a; b; z) for a negative integer ``a``, as
    ``(high, low, error, magnitude)`` in units of 2^top, with a bound
    ``error`` on the absolute error.

    ``_terminating_top`` gives ``top``. Each recurrence step is one product
    (exact, Dekker), one sum (exact, TwoSum), a double-double times double
    product (at most 3 u^2 without an FMA), a double-double quotient (the
    three-term Newton form: the residual is formed by that product and an
    accurate addition, so about 6 to 7 u^2 to first order; taken as 16) and
    a double-double product (about 7 u^2), with u = 2^-53: about 17 u^2 by
    first-order analysis, 25 u^2 assumed, so term k is off by at most
    25 k u^2 of itself. Each of the n + 1 accurate additions (Joldes,
    Muller and Popescu, ACM TOMS 44(2), 2017, Algorithm 6) adds at most
    3 u^2 times a partial sum, which is at most the sum of the magnitudes
    ``mag``. The bound used is 40 (n + 2) u^2 mag, with ``mag`` inflated for
    its own rounding, plus 2^-899 for each term dropped. Powers of two are
    exact, so the scaling adds no error.
    """
    sh, sl, mag, dropped = _dd_series(a, b, z, n, top)
    mag *= 1.0 + 4.0 * (n + 2) * 2.0**-53
    error = 40.0 * (n + 2) * _DD_U2 * mag + dropped * 2.0 ** (_DD_DROP_EXPONENT + 1)
    return sh, sl, error, mag


def _terminating_sum_decimal(
    a: tuple[float, ...],
    b: tuple[float, ...],
    z: float,
    n: int,
    prec: int,
    stop: bool = False,
) -> tuple[Any, Any, int, bool]:
    """The first n + 1 terms of pFq(a; b; z) summed in ``prec``-digit decimal.

    Returns the sum, the sum of the term magnitudes, the number of terms
    summed after the first and whether the tail bound ended the sum. With
    ``stop`` (a non-terminating series, p <= q + 1) the sum ends after term
    k once the bound on all later terms, |t_k| r / (1 - r) with
    r = |z| ``_tail_ratio_bound``, is at most ``_SERIES_TAIL_TOL`` of the
    sum; r is rounded up by a factor
    1 + 1e-12 against its own rounding. Each parameter is
    rounded to ``prec`` digits and term k by the recurrence, 2 (p + q) + 2
    roundings a step, which with u = 10^(1 - prec) / 2 is an error under
    c (k + 2) u in term k for c = 2 (p + q) + 4 (8 for 1F1, as in
    ``_certified_series_decimal``); the sum of the rounding errors of the
    additions is under (n + 2) u times the sum of magnitudes, so the sum is
    off by under (c + 2) (n + 2) u times the magnitudes, inflated by 1%.
    """
    import decimal

    ctx = decimal.Context(prec=prec, Emax=10**9, Emin=-(10**9))
    exact = ctx.create_decimal_from_float
    ad = [exact(x) for x in a]
    bd = [exact(x) for x in b]
    zd = exact(z)
    one = ctx.create_decimal(1)
    term = total = magnitude = one
    alpha, beta, distance = _tail_bound_parameters(
        np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    )
    tail_tol = ctx.create_decimal_from_float(_SERIES_TAIL_TOL)
    for k in range(n):
        kd = ctx.create_decimal(k)
        num = term
        for x in ad:
            num = ctx.multiply(num, ctx.add(x, kd))
        den = ctx.add(kd, one)
        for x in bd:
            den = ctx.multiply(ctx.add(x, kd), den)
        term = ctx.divide(ctx.multiply(num, zd), den)
        total = ctx.add(total, term)
        magnitude = ctx.add(magnitude, abs(term))
        if stop:
            r = abs(z) * _tail_ratio_bound(alpha, beta, distance, k + 1)
            r *= 1.0 + 1e-12
            if r < 1.0:
                tail = ctx.multiply(
                    abs(term), ctx.create_decimal_from_float(r / (1.0 - r))
                )
                if tail <= ctx.multiply(abs(total), tail_tol):
                    return total, magnitude, k + 1, True
    return total, magnitude, n, False


def _decimal_polynomial_value(
    a: tuple[float, ...],
    b: tuple[float, ...],
    z: float,
    n: int,
    ratio_digits: float,
    operand_digits: int,
) -> float:
    """A terminating pFq(a; b; z) of degree n summed in decimal to double
    precision, starting from an estimate ``ratio_digits`` of the digits the
    sum of the term magnitudes exceeds the value by.

    The precision p must make the bound of ``_terminating_sum_decimal`` at
    most a tenth of half an ulp of the result, so that the conversion to
    double is the only rounding, to within a tenth of an ulp. After each sum
    p is recomputed from the sum just formed and the sum repeated until the
    p used reaches it. The digit counts come from the exponents of the
    decimal numbers (over by at most one digit), not from logarithms. A sum
    no larger than its own rounding bound (which includes an exact 0) says
    nothing about the value and doubles p instead. Raises ``_SumRefused``
    before a round whose cost would take the total past
    ``_DECIMAL_MAX_WORK``, or after ``_TERMINATING_MAX_ROUNDS`` rounds, so a
    polynomial whose value is exactly 0 is refused, not returned as 0.
    """
    spread = math.log10((2.0 * (len(a) + len(b)) + 6.0) * (n + 2.0))
    margin = spread + 17.7
    prec = max(_TERMINATING_MIN_PRECISION, math.ceil(ratio_digits + margin) + 3)
    # A step costs about one 1F1 step per four of its p + q + 2 products.
    step_cost = (len(a) + len(b) + 2) / 4.0
    work = 0.0
    for _ in range(_TERMINATING_MAX_ROUNDS):
        # Multiplying by the exact decimal expansion of the operands costs
        # more per digit than by a short operand: 3 ns per digit-term at 1
        # digit, about 3 + 0.0135 L ns at L digits of b and z together
        # (measured for 1F1 at 500 to 2000 digits). Charged at 3 + 0.03 L.
        work += step_cost * prec * n * (1.0 + 0.01 * min(operand_digits, 2 * prec))
        if work > _DECIMAL_MAX_WORK:
            raise _SumRefused("budget")
        total, magnitude, _, _ = _terminating_sum_decimal(a, b, z, n, prec)
        digits = (
            math.inf
            if total == 0
            else float(magnitude.adjusted() - total.adjusted() + 1)
        )
        if digits > prec - spread - 1.0:
            prec *= 2
            continue
        needed = math.ceil(digits + margin) + 1
        if prec >= needed:
            return float(total)
        prec = needed
    raise _SumRefused("rounds")


def _terminating_value(
    a: float, b: float, z: float, scipy_value: float
) -> float | None:
    """The value of 1F1(a; b; z) for a negative integer ``a``, or None where
    ``scipy_value`` stands.

    The terms are summed in double-double arithmetic with a rounding bound
    (``_terminating_double_double``). If the bound is at most
    ``_TERMINATING_RETURN_TOL`` (eps / 8, so a quarter ulp at most) of the
    sum, ``scipy_value`` stands when it is finite and within
    ``_TERMINATING_KEEP_ULPS`` ulps of the sum, and otherwise the sum rounded
    to double is returned (within 0.75 ulp of the value). If it is not, the
    polynomial is summed again: exactly in rational arithmetic up to
    ``_EXACT_MAX_TERMS`` terms if n^3 times the square of the bit lengths
    of b and z is at most ``_EXACT_MAX_WORK``, otherwise in decimal
    arithmetic.

    The decimal sum (``_decimal_polynomial_value``, which can raise
    ``_SumRefused``) starts from the digits the double-double sum and its
    bound show the sum of magnitudes exceeding the value by.
    """
    n = int(-a)
    top = _terminating_top(a, b, z, n)
    sh, sl, error, magnitude = _terminating_double_double(a, b, z, n, top)
    if error <= _TERMINATING_RETURN_TOL * abs(sh):
        if math.isfinite(scipy_value):
            gap = abs((math.ldexp(scipy_value, -top) - sh) - sl)
            if gap <= _TERMINATING_KEEP_ULPS * math.ulp(sh):
                return None
        try:
            return math.ldexp(sh, top)
        except OverflowError:
            return math.copysign(math.inf, sh)
    operand_bits = sum(
        p.bit_length() + q.bit_length()
        for p, q in (b.as_integer_ratio(), z.as_integer_ratio())
    )
    if n <= _EXACT_MAX_TERMS and n**3 * operand_bits**2 <= _EXACT_MAX_WORK:
        return _exact_polynomial_value(np.array([a]), np.array([b]), z)
    # Digits the sum of magnitudes exceeds the value by: from the
    # double-double sum where it is above its own bound; else from the larger
    # of that bound and scipy's value (a scipy value above the sum of
    # magnitudes adds nothing).
    floor = max(abs(sh), error)
    ratio_digits = max(0.0, (math.log(magnitude) - math.log(floor)) / _LN10)
    if abs(sh) <= error and math.isfinite(scipy_value) and scipy_value != 0.0:
        log_magnitude = math.log(magnitude) + top * _LN2
        ratio_digits = max(
            ratio_digits, (log_magnitude - math.log(abs(scipy_value))) / _LN10
        )
    import decimal

    operand_digits = sum(len(decimal.Decimal(x).as_tuple().digits) for x in (b, z))
    return _decimal_polynomial_value((a,), (b,), z, n, ratio_digits, operand_digits)


def _hyp1f1(a: ArrayLike, b: ArrayLike, z: ArrayLike) -> NDArray[np.floating]:
    """scipy's hyp1f1, routed away from where it hangs or overflows wrongly."""
    a, b, z = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    finite_params = np.isfinite(a) & np.isfinite(b)
    terminating = finite_params & (a <= 0) & (a == np.round(a))
    general = finite_params & ~terminating & ~((b <= 0) & (b == np.round(b)))
    beyond = np.abs(z) >= _HYP1F1_SCIPY_MAX_ABS_Z
    large = general & (np.abs(z) >= _HYP1F1_ASYMPTOTIC_MIN_ABS_Z)
    # At a pole itself (b - a exactly a non-positive integer) the algebraic
    # term vanishes and scipy is right; it is the near miss that it rounds.
    # Where the expansion does not certify, scipy's value is kept there as
    # everywhere else: its near-pole error cannot be estimated pointwise
    # (see the docstring).
    pole_distance = np.full(z.shape, np.inf)
    pole_distance[finite_params] = _pole_distance(b[finite_params], a[finite_params])
    near_pole = (
        large & (z < 0) & (pole_distance > 0.0) & (pole_distance < _POLE_DISTANCE)
    )
    far = large & (beyond | (z > 0) | ((b > 0) & (b - a > 0)) | near_pole)
    b_pole = (b <= 0) & (b == np.round(b)) & (b > a)
    in_range = a >= -_CERTIFIED_SUM_MAX_TERMS
    routed = (
        terminating
        & ~b_pole
        & (a < 0)
        & np.isfinite(z)
        & (z != 0)
        & (b <= _HYP1F1_SCIPY_MIN_B)
    )
    # scipy returns inf for 1F1(0; b; z) at a negative integer b, z = 0
    # included; the series is 1 whatever b and z are.
    unit = (a == 0) & ~np.isnan(b) & ~np.isnan(z)
    # At b = -inf every term of 1F1(-n; b; z) past the first is 0 for finite
    # z, and z / b has no limit at infinite z. scipy crashes at z = -inf.
    b_minus_inf = np.isfinite(a) & (a < 0) & (a == np.round(a)) & (b == -np.inf)
    result = np.full(z.shape, np.nan)
    # For 0 < z < 1e9 the expansion can only return a proven overflow, so the
    # call is made only where scipy did not return a finite value (inf, or NaN
    # for large |a|); a finite scipy value is kept and the call skipped.
    scipy_first = far & (z > 0) & ~beyond
    scipy_overflowed = np.zeros(z.shape, dtype=bool)
    if np.any(scipy_first):
        scipy_overflowed[scipy_first] = ~np.isfinite(
            sp.hyp1f1(a[scipy_first], b[scipy_first], z[scipy_first])
        )
    expand = (far & ~scipy_first) | scipy_overflowed
    for i in np.flatnonzero(expand):
        result.flat[i] = _hyp1f1_large_z(a.flat[i], b.flat[i], z.flat[i])
    polynomial_limit = terminating & np.isinf(z)
    for i in np.flatnonzero(polynomial_limit):
        result.flat[i] = _pfq_limit_at_infinity(
            a.flat[i : i + 1], b.flat[i : i + 1], z.flat[i]
        )
    uncertified = far & np.isnan(result)
    unanswered = uncertified & beyond
    use_scipy = (~far & ~polynomial_limit) | (uncertified & ~beyond)
    use_scipy &= ~routed & ~unit & ~b_minus_inf
    result[unit] = 1.0
    result[b_minus_inf & np.isfinite(z)] = 1.0
    result[use_scipy] = sp.hyp1f1(a[use_scipy], b[use_scipy], z[use_scipy])
    scipy_inf = use_scipy & np.isinf(result) & np.isfinite(z)
    overflowed = scipy_inf & general
    for i in np.flatnonzero(overflowed):
        ai, bi, zi = a.flat[i], b.flat[i], z.flat[i]
        value = _hyp1f1_large_z(ai, bi, zi, overflowed=True)
        if np.isnan(value):
            value = _certified_overflow(ai, bi, zi)
        result.flat[i] = value
    # Where the series has a pole in its denominator there is no value to
    # recompute: an overflow stays unproven.
    result[scipy_inf & terminating & b_pole] = np.nan
    # At z < 0 with b > 0 every term has one sign and nothing cancels, so
    # scipy's finite values are not examined; its non-finite ones are.
    examined = (use_scipy | routed) & terminating & ~b_pole & np.isfinite(z)
    examined &= (z != 0) & (a < 0) & ~((z < 0) & (b > 0) & np.isfinite(result))
    refused: set[str] = set()
    for i in np.flatnonzero(examined & in_range):
        try:
            value = _terminating_value(a.flat[i], b.flat[i], z.flat[i], result.flat[i])
        except _SumRefused as why:
            # Past the budget a finite scipy value stands (it is what v2.13.0
            # returned), flagged as unverified; a non-finite one cannot.
            if str(why) == "rounds" or not np.isfinite(result.flat[i]):
                result.flat[i] = np.nan
                refused.add(str(why))
            else:
                refused.add("unverified")
        else:
            if value is not None:
                result.flat[i] = value
    # Past _CERTIFIED_SUM_MAX_TERMS terms the series is not summed (from about
    # 4e5 terms on no decimal round fits the budget) and is treated as refused.
    unsummed = examined & ~in_range
    if np.any(unsummed & np.isfinite(result)):
        refused.add("unverified")
    if np.any(unsummed & ~np.isfinite(result)):
        result[unsummed & ~np.isfinite(result)] = np.nan
        refused.add("budget")
    unproven = scipy_inf & general & np.isnan(result)
    if "budget" in refused:
        warnings.warn(
            "hyp1f1: returning NaN. Summing a terminating series to double "
            "precision needs more digits times terms than the budget of "
            f"{_DECIMAL_MAX_WORK:.0e} allows.",
            RuntimeWarning,
            stacklevel=3,
        )
    if "unverified" in refused:
        warnings.warn(
            "hyp1f1: returning scipy's value unverified. A terminating series "
            "can cancel, and summing it to double precision needs more digits "
            f"times terms than the budget of {_DECIMAL_MAX_WORK:.0e} allows; "
            "scipy's value there can be wrong.",
            RuntimeWarning,
            stacklevel=3,
        )
    if "rounds" in refused:
        warnings.warn(
            "hyp1f1: returning NaN. A terminating series did not reach a "
            "sum known to double precision within "
            f"{_TERMINATING_MAX_ROUNDS} decimal precisions (its value may be "
            "exactly 0).",
            RuntimeWarning,
            stacklevel=3,
        )
    if np.any(unanswered) or np.any(unproven | (scipy_inf & terminating & b_pole)):
        warnings.warn(
            "hyp1f1: returning NaN. Either the large-|z| asymptotic "
            "expansion (DLMF 13.7.2) does not reach double precision here "
            "and scipy's hyp1f1 is not used at |z| >= 1e9 (its run time "
            "grows with |z|), or scipy overflowed and the overflow could "
            "not be proven.",
            RuntimeWarning,
            stacklevel=3,
        )
    return result


def hyp0f1(
    b: ArrayLike,
    z: ArrayLike,
) -> NDArray[np.floating]:
    """
    Confluent hypergeometric limit function 0F1(b; z).

    The function 0F1(b; z) is defined by the series:
    0F1(b; z) = sum_{k=0}^inf z^k / ((b)_k * k!)

    where (b)_k is the Pochhammer symbol (rising factorial).

    Parameters
    ----------
    b : array_like
        Numerator parameter. Must not be a non-positive integer.
    z : array_like
        Argument of the function.

    Returns
    -------
    F : ndarray
        Values of 0F1(b; z).

    Notes
    -----
    Related to Bessel functions:
    J_n(x) = (x/2)^n / Gamma(n+1) * 0F1(n+1; -x^2/4)
    I_n(x) = (x/2)^n / Gamma(n+1) * 0F1(n+1; x^2/4)

    Examples
    --------
    >>> float(hyp0f1(1, 0))  # 0F1(1; 0) = 1
    1.0
    >>> round(float(hyp0f1(1, 1)), 6)
    2.279585

    References
    ----------
    - NIST Digital Library of Mathematical Functions, Chapter 16.
    """
    b = np.asarray(b, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    return np.asarray(sp.hyp0f1(b, z), dtype=np.float64)


def hyp1f1(
    a: ArrayLike,
    b: ArrayLike,
    z: ArrayLike,
) -> NDArray[np.floating]:
    """
    Confluent hypergeometric function 1F1(a; b; z) (Kummer's function M).

    The function 1F1(a; b; z) is defined by the series:
    1F1(a; b; z) = sum_{k=0}^inf (a)_k * z^k / ((b)_k * k!)

    Parameters
    ----------
    a : array_like
        Numerator parameter.
    b : array_like
        Denominator parameter. Must not be a non-positive integer.
    z : array_like
        Argument of the function.

    Returns
    -------
    F : ndarray
        Values of 1F1(a; b; z).

    Notes
    -----
    Also known as Kummer's function M(a, b, z).

    scipy's ``hyp1f1`` takes time proportional to ``abs(z)`` (about 14 s at
    ``z = 1e13``, over 60 s beyond) and is not called at ``abs(z) >= 1e9``:
    non-terminating 1F1 there uses the DLMF 13.7.2 asymptotic expansion.
    From ``abs(z) = 1e2`` the expansion replaces scipy at ``z < 0`` when
    ``b > 0`` and ``b - a > 0``; at ``1e2 <= z < 1e9`` it is used only to
    prove an overflow, and scipy's finite values are kept. Measured against mpmath (an exact series
    sum where ``b < 0``), ``a`` in [-60, 60], ``abs(b)`` up to 1e4; every
    figure is the maximum measured over the stated random sample, not a
    bound:

    - expansion at ``1e2 <= -z < 1e9``: 3.1e-14 relative over 939 points,
      where scipy reached 2.6e-11; scipy was better at 34 of them, by
      about 1e-14;
    - expansion at ``-z >= 1e9``, either sign of ``b``: 1.4e-14 over two
      samples of 600 and 1,000 points up to 1e13;
    - across ``z = +-1e2`` and ``+-1e9`` the value moved 2.4e-14 more
      than mpmath's over 20 parameter sets;
    - near a pole of Gamma(b - a), that is when the exact ``b - a`` is
      within 1e-6 of a non-positive integer but not at one, at
      ``1e2 <= -z < 1e9``: the expansion where it certifies (1.1e-14 over
      150 random points at ``-z`` to 2e4; ``hyp1f1(25.6, 0.6, -1000)`` is
      1.047e-66 where scipy gives -0.0), else scipy's value. scipy does
      not carry ``b - a`` exactly there and its relative error reaches
      ``eps * abs(b - a) / d`` with ``d`` the distance to the pole (the
      maximum over 150 random points at ``-z`` to 2e4: 2.3e-7 at ``d`` in
      [1e-8, 1e-6), 2.0e-1 below 1e-12), but it is often accurate: on
      2,182 random points with ``abs(a) <= 150``, ``-z`` from 1e2 to 3e3
      and the expansion not certifying, scipy was within 1e-12 at 1,440
      and worse at 742 (its error is not predictable from the inputs: a
      one-ulp shift of ``a`` often leaves it unchanged, and the bound
      above is exceeded at every one of the 1,440 too). Unfixed scipy
      values of this kind: ``hyp1f1(-100.3, -400.3, -5000)`` is 0.0 (exact
      9.366e99; ``fl(b - a) = -300``, exact -300 - 1.4e-14),
      ``hyp1f1(12.3, 2.3, -100)`` is off by 45%, ``hyp1f1(20.1, 0.1, -150)``
      and ``hyp1f1(30.1, 10.1, -300)`` have the wrong sign. The expansion's
      own integer tests use the exact difference (TwoSum), so
      ``hyp1f1(-100.3, -400.3, -1e10)`` is ``+inf`` (4.4e734) where it was
      0.0.
    - elsewhere the value is scipy's, unchanged, including its errors: up
      to 3.4e-11 at ``z < 0`` (b near 6e3) and 1.4e-11 at finite ``z > 0``
      in the samples above; its near-pole loss at ``-z < 1e2`` (5.0e-3 at
      ``d`` below 1e-12 over 150 points) and at ``z > 0`` (3.4e-13 at
      ``hyp1f1(-100.3, -400.3, 500)``); and its silent NaN for large
      parameters (``max(abs(a), abs(b))`` above about 150) at ``abs(z)``
      from 1e-300 to 1e4: 14 of the 150,000 points above (all with
      ``max(abs(a), abs(b)) >= 277`` and ``abs(z)`` from 10 to 1e4),
      ``hyp1f1(116.18, -146.25, 11.66)``, ``hyp1f1(-1401.302,
      -3092.199, 1950.047)`` (an overflow), ``hyp1f1(1, 9999.5, -1e-300)``
      and ``hyp1f1(9999.5, 0.5, -1)`` return NaN without a warning; the
      values of the last two are 1 and 0.29107. A terminating series
      (``a`` a negative integer) is the exception, below.

    A ``+-inf`` is returned only when a lower bound on the magnitude is
    proven to exceed the double range: from the expansion's logarithm,
    from the series tail (past ``k = max(-a, -b)`` every term has one
    sign, so the tail is at least its largest term, less a bound on the
    terms before), or from the whole series summed with a certified sign
    and error bound (term magnitudes in mantissa/exponent form, streamed
    through two compiled passes, directly or in Kummer's form
    e^z 1F1(b - a; b; -z) for ``z < 0``, whose rounded ``b - a`` is
    accounted for), which needs at most 1e7 terms
    (``2 max(abs(a), abs(b)) + 6 abs(z) + 100``); a sum that cancels past
    double precision is repeated in decimal arithmetic at the precision it
    needs, within a budget of 2e8 digits times terms. A value below the double range
    is a signed 0.0. Otherwise the result is NaN with a ``RuntimeWarning``:
    past those limits, and at ``abs(z) >= 1e9`` when the expansion does not
    reach double precision. With ``a`` and ``b`` uniform on [-m, m] for
    m = 200, 500 and 1000 and ``abs(z)`` log-uniform on [1e2, 1e6] with a
    random sign (three samples of 1,500 points each), every one of the
    2,127, 2,367 and 2,443 scipy overflows was proven (v2.12.0 left 0, 15
    and 92 of the first sample as NaN), in 0.1, 0.2 and 0.7 to 1.0 s per
    1,500-point array. scipy returns ``+inf`` for every overflow whatever
    its sign. At ``z = +-inf`` the limit is returned.

    A terminating series (``a`` a negative integer with ``abs(a)`` at most
    1e7, ``b`` not a pole of it) is a polynomial whose terms cancel at
    ``z > 0`` or at ``z < 0`` with ``b < 0``, and scipy's value there can be
    wrong without a warning, by an amount that is not a function of the
    cancellation (``hyp1f1(-58, 3, 3)`` was off by 1.1e-7, ``(-98, 3, 3)`` by
    1.3e-4, ``(-198, 3, 3)`` was NaN, ``(-267, -32.25, 2.52)`` was off by
    6e16 and ``(-40, -26.33, 2.45)`` had the wrong sign). Each such entry
    is summed in double-double arithmetic (about 106 bits) with a rounding
    bound of ``40 (n + 2) 2^-106`` times the sum of the term magnitudes. If
    that bound is at most eps/8 of the sum, scipy's value is kept, bit for
    bit, when it is finite and within 4 ulps of the sum; otherwise the sum
    rounded to double is returned (within 0.75 ulp of the value). If the
    bound is larger (the terms exceed the sum by more than about 5.6e13 / n),
    the polynomial is summed again: in exact rational arithmetic up to 500
    terms where its predicted time is under about a second (it grows as
    n^3 times the square of the bit lengths of ``b`` and ``z`` as exact
    rationals: ``b = 5e-324`` is 1076 bits, and ``hyp1f1(-500, 5e-324,
    3.3)`` took 25 s that way; the worst of 60 inputs at the limit, ``b``
    and ``z`` from 5e-324 to 1e300, took 1.06 s, a sample, not a bound),
    and otherwise in decimal arithmetic at a precision of at least 500
    digits, set from the double-double sum and scipy's value so that
    the rounding is under a tenth of half an ulp of the result, raised and
    repeated as the sum shows it needs (at most 8 rounds). The work of all
    rounds, digits times terms, with each charged by the digit length of
    ``b`` and ``z`` (their exact decimal expansions: a multiplication by a
    400-digit operand costs about 5 times one by a short operand), is
    limited to the budget above and checked before each round. Past it the
    result is NaN with a ``RuntimeWarning`` if scipy's value is not finite;
    if it is finite, scipy's value is returned with a ``RuntimeWarning``
    that it is unverified. It can be wrong: ``hyp1f1(-527687, -2.5,
    0.00018556499307905919)`` is -493.0403065551114 from scipy and
    -493.43274904317121 by mpmath (8e-4 relative). It can also be right
    where it cannot be checked: ``hyp1f1(-2e4, 1.2345678901234567e101,
    6.1728394506172835e100)`` (``z = b / 2``) is 0.5^20000, which
    underflows to 0.0, and the terms cancel by 3^20000. A series of more
    than 4e5 terms always goes past the budget.
    The double-double step carries every parameter as a mantissa and an
    exponent, so it has no limit on the size of ``b`` or ``z`` (``z`` may be
    subnormal). Time per element, measured: the worst of 810 inputs
    (``a`` in -501, -2000, -1e4, -1e5, -3.9e5; ``b`` in 1e-300, 1e-150,
    1e-20, 0.5, -0.5, 3, 1e20, 1e101, 1e300; ``z`` of either sign at 1e-320,
    1e-300, 1e-150, 1e-20, 3, 3e3, 1e20, 1e101, 1e300) was 0.61 s, and of
    296 more (``a`` from -501 to -3.9e5, ``b`` of 0.5, 3, -0.5, -300.5, 1e3
    and -1000.5, ``z`` from -300 to 1e5, and four overflow inputs that took
    9 s in an earlier version) 0.62 s, both ``hyp1f1(-3.9e5, 3, 3)`` (NaN,
    refused after a first round); these are samples, not a bound.
    ``hyp1f1(-1e5, 3, 30)`` is -0.008913113650814071 in 0.4 s, and
    ``hyp1f1(-1e6, 3, 3)`` and ``hyp1f1(-6e6, 3, 3)`` are refused after
    the double-double pass, before any decimal round, in under half a
    second.
    scipy's ``hyp1f1`` crashes the interpreter (SIGSEGV, #306) on some
    terminating series: ``hyp1f1(-60, -1e101, -1e101)``, ``(-501, -1e101,
    -1e101)``, ``(-50, -1e16, -1e16)`` and ``(-60, -1e16, -1e14)`` among
    them. On grids run in subprocesses (scipy 1.17.1, macOS arm64) it
    crashed only with ``a <= -50`` (none of the 12 values of ``a`` from -2
    to -49 tried did), ``b`` at or below -4.51e15 (-4503599627370497 did not)
    and ``z`` below about ``b / 100``; it did not crash at 78 points where
    ``b`` is a pole, nor at 160 non-terminating points with ``b`` from
    -1e16 to -1e300, nor at 240 points with ``b`` above -1e15 (3, 0.5,
    1e15, 1e101, 1e300, -1e3, -1e14, -0.5) and ``z`` at +-1e16, +-1e101
    and +-1e300. That boundary is a sample, not derived, so a terminating
    series (other than at a pole of ``b``) with ``b <= -1e15``, a
    conservative cut below the measured region, is never passed to scipy:
    it is summed as above with no scipy value to keep, and is NaN with the
    budget ``RuntimeWarning`` where the sum is refused. The crash inputs
    above are 0.0, -0.0, 0.0 and 0.5471566423907614, matching mpmath.
    scipy also crashes at ``b = -inf`` with ``z = -inf`` (``hyp1f1(-50,
    -inf, -inf)``, ``(-1e300, -inf, -inf)``); with ``a`` a negative integer
    and ``b = -inf``, scipy is not called and the value is the limit of the
    series, 1, at finite ``z`` and NaN at infinite ``z`` (``z / b`` has no
    limit there). At
    ``z < 0`` with ``b > 0`` every term has one sign: finite scipy values
    are not examined and non-finite ones are summed again
    (``hyp1f1(-4, 29.78, -30.99)`` is 16.508, scipy gives NaN). Measured
    against mpmath (60 to 150 digits): on ``a`` in {-20, -58, -98, -198,
    -500, -1000, -2000, -5000}, ``b`` in {0.5, 1, 3, 10, 100, -0.5,
    -300.5} and ``z`` in {1e-3, 0.5, 3, 30, 300, -3} (336
    points) the 189 points that differ from scipy are within 1.0e-16 and
    the 147 kept are within 1.3e-15 (scipy alone: 18 non-finite, 30 more
    off by over 1e-13, three by 9.0e188 to 5.1e246). On three random
    samples (numpy seeds 1, 2 and 11, 4,524 points in all, with ``a`` from
    -1 to -400, ``abs(b)`` from 0.1 to 1e3 of either sign, ``abs(z)`` from
    1e-3 to 1e3, and not ``z < 0`` with ``b > 0``), the maximum error was
    1.1e-16 over the 1,338 that differ from scipy and 8.0e-16 over the
    3,186 kept (scipy alone: 96 points over 1e-12, up to 1.9e34, and
    non-finite values). Not examined, and so not claimed: the finite values
    scipy returns at ``z < 0``, ``b > 0`` (3.0e-13 at most over 961 random
    points of the same ranges, seed 7), and ``abs(a)`` above 400 at random
    ``b`` and ``z``, and scipy's finite values past the budget, which are
    returned with the unverified ``RuntimeWarning`` above. At ``abs(a)``
    above 1e7 the series is not summed (#307) and is treated as past the
    budget: a finite scipy value is returned with the unverified
    ``RuntimeWarning`` (``hyp1f1(-49411108, -0.5, 2.4382233129238437e-06)``
    is 3.4e-13 off) and a non-finite one is NaN with the budget
    ``RuntimeWarning`` (``hyp1f1(-10000001, 3, 3)``); with ``b <= -1e15``
    it is NaN with that warning and scipy is not
    called. Finite values at ``z < 0`` with ``b > 0`` are not examined
    there either. An exact zero
    stays 0 (``hyp1f1(-1, 1, 1)``) up to 500 terms when the rational sum is
    predicted under a second; where the decimal sum is used it is NaN with
    a ``RuntimeWarning`` (the decimal sum cannot tell it from rounding). ``hyp1f1_regularized`` inherits the
    repair. For 1,000 elements of ``a`` in -1..-50, ``b`` in 5..50 and ``z``
    in 0.01..0.3 the call takes 2.4 to 2.5 ms (four seeds) against 0.047 ms
    for scipy alone and 0.096 ms before, with no rational sum, and 34 to 52
    values differ from scipy's, none less accurate.

    Special cases:

    - 1F1(0; b; z) = 1 for any non-NaN ``b`` and ``z``, infinite ones
      included (scipy returns ``inf`` at a negative integer ``b`` and at
      ``b = -inf``, ``z = 0`` included)
    - 1F1(a; a; z) = exp(z)
    - 1F1(1; 2; 2z) = sinh(z) * exp(z) / z

    Related to incomplete gamma:
    gammainc(a, z) = z^a * exp(-z) * 1F1(1; 1+a; z) / (a * Gamma(a))

    Examples
    --------
    >>> round(float(hyp1f1(1, 1, 1)), 6)  # exp(1)
    2.718282
    >>> round(float(hyp1f1(0.5, 1.5, -1)), 6)  # erf(1) * sqrt(pi) / 2
    0.746824

    References
    ----------
    - Abramowitz & Stegun, "Handbook of Mathematical Functions", Ch. 13.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    return _hyp1f1(a, b, z)


def hyp2f1(
    a: ArrayLike,
    b: ArrayLike,
    c: ArrayLike,
    z: ArrayLike,
) -> NDArray[np.floating]:
    """
    Gauss hypergeometric function 2F1(a, b; c; z).

    The function 2F1(a, b; c; z) is defined by the series::

        2F1(a, b; c; z) = sum_{k=0}^inf (a)_k * (b)_k * z^k / ((c)_k * k!)

    converging for ``|z| < 1``.

    Parameters
    ----------
    a : array_like
        First numerator parameter.
    b : array_like
        Second numerator parameter.
    c : array_like
        Denominator parameter. Must not be a non-positive integer.
    z : array_like
        Argument of the function. For ``|z| >= 1``, analytic continuation
        is used.

    Returns
    -------
    F : ndarray
        Values of 2F1(a, b; c; z).

    Notes
    -----
    Many elementary and special functions are special cases:
    - (1-z)^(-a) = 2F1(a, b; b; z)
    - log(1+z)/z = 2F1(1, 1; 2; -z)
    - arcsin(z)/z = 2F1(1/2, 1/2; 3/2; z^2)
    - Complete elliptic integrals K(k) and E(k)

    Examples
    --------
    >>> round(float(hyp2f1(1, 1, 2, 0.5)), 6)  # -log(1-0.5)/0.5 = 2*log(2)
    1.386294
    >>> round(float(hyp2f1(0.5, 0.5, 1.5, 0.25)), 6)  # arcsin(0.5)/0.5 = pi/3
    1.047198

    References
    ----------
    - NIST DLMF, Chapter 15.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    return np.asarray(sp.hyp2f1(a, b, c, z), dtype=np.float64)


def hyperu(
    a: ArrayLike,
    b: ArrayLike,
    z: ArrayLike,
) -> NDArray[np.floating]:
    """
    Confluent hypergeometric function U(a, b, z) (Tricomi function).

    The function U(a, b, z) is defined as::

        U(a, b, z) = Gamma(1-b)/Gamma(a-b+1) * 1F1(a; b; z)
                     + Gamma(b-1)/Gamma(a) * z^(1-b) * 1F1(a-b+1; 2-b; z)

    Parameters
    ----------
    a : array_like
        First parameter.
    b : array_like
        Second parameter.
    z : array_like
        Argument of the function (must be positive for real result).

    Returns
    -------
    U : ndarray
        Values of U(a, b, z).

    Notes
    -----
    Also known as Tricomi's function or Kummer's function of the second kind.

    Asymptotic behavior for large z:
    U(a, b, z) ~ z^(-a) as z -> inf

    Examples
    --------
    >>> round(float(hyperu(1, 1, 1)), 6)
    0.596347
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    return np.asarray(sp.hyperu(a, b, z), dtype=np.float64)


def _hyp1f1_over_gamma(
    a: NDArray[np.floating], b: NDArray[np.floating], z: NDArray[np.floating]
) -> NDArray[np.floating]:
    """1F1(a; b; z) / Gamma(b) for b not a pole, out of range or not.

    Gamma(b) overflows from b = 171.6 on and 1F1 itself can overflow while
    the quotient is representable; there the quotient is formed from the
    logarithms (for an overflowed 1F1 only where its series has positive
    terms: a, b > 0, z >= 0).
    """
    f = _hyp1f1(a, b, z)
    g = sp.gamma(b)
    result = f / g
    via_log = np.isfinite(f) & (f != 0.0) & ~(np.isfinite(g) & (g != 0.0))
    via_log &= np.isfinite(b)
    bl = b[via_log]
    result[via_log] = (
        np.sign(f[via_log])
        * sp.gammasgn(bl)
        * np.exp(np.log(np.abs(f[via_log])) - sp.gammaln(bl))
    )
    positive_series = np.isinf(f) & (a > 0) & (b > 0) & (z >= 0) & np.isfinite(z)
    for i in np.flatnonzero(positive_series):
        log_f = _log_hyp1f1_positive(a.flat[i], b.flat[i], z.flat[i])
        result.flat[i] = np.exp(log_f - sp.gammaln(b.flat[i]))
    return result


def _pole_term(
    a: NDArray[np.floating],
    m1: NDArray[np.floating],
    z: NDArray[np.floating],
    f: NDArray[np.floating],
) -> NDArray[np.floating]:
    """``(a)_m1 z^m1 / m1! * f`` for integer ``m1 >= 1``, without intermediate overflow.

    The product is formed directly where that is finite and non-zero; where
    it overflows or underflows while the factors are finite it is rebuilt
    from logarithms, with the sign tracked separately.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        value = sp.poch(a, m1) * z**m1 * sp.rgamma(m1 + 1.0) * f
        pochhammer_zero = (a == np.round(a)) & (a <= 0.0) & (a > -m1)
        redo = (
            ~(np.isfinite(value) & (value != 0.0))
            & ~pochhammer_zero
            & (z != 0.0)
            & np.isfinite(z)
            & np.isfinite(f)
            & (f != 0.0)
        )
        value = np.where(pochhammer_zero, 0.0, value)
        if not np.any(redo):
            return value
        ar, mr, zr, fr = a[redo], m1[redo], z[redo], f[redo]
        a_pole = (ar == np.round(ar)) & (ar <= 0.0)
        # For a <= -m1 (a negative integer) Gamma(a) is a pole; use
        # (a)_n = (-1)^n Gamma(1 - a) / Gamma(1 - a - n) instead.
        log_poch = np.where(
            a_pole,
            sp.gammaln(1.0 - ar) - sp.gammaln(1.0 - ar - mr),
            sp.gammaln(ar + mr) - sp.gammaln(ar),
        )
        sign_poch = np.where(
            a_pole,
            np.where(mr % 2 == 1, -1.0, 1.0),
            sp.gammasgn(ar + mr) * sp.gammasgn(ar),
        )
        sign_z = np.where((zr < 0.0) & (mr % 2 == 1), -1.0, 1.0)
        log_abs = (
            log_poch
            + mr * np.log(np.abs(zr))
            - sp.gammaln(mr + 1.0)
            + np.log(np.abs(fr))
        )
        value[redo] = sign_poch * sign_z * np.sign(fr) * np.exp(log_abs)
    return value


def hyp1f1_regularized(
    a: ArrayLike,
    b: ArrayLike,
    z: ArrayLike,
) -> NDArray[np.floating]:
    """
    Regularized confluent hypergeometric function 1F1(a; b; z) / Gamma(b).

    This is useful when b may be near a non-positive integer.

    Parameters
    ----------
    a : array_like
        Numerator parameter.
    b : array_like
        Denominator parameter.
    z : array_like
        Argument of the function.

    Returns
    -------
    F : ndarray
        Values of 1F1(a; b; z) / Gamma(b).

    Examples
    --------
    >>> import numpy as np
    >>> from pytcl.mathematical_functions.special_functions import hyp1f1_regularized
    >>> # Regularized form avoids overflow for problematic b values
    >>> a, b, z = 0.5, 1.5, 1.0
    >>> f_reg = hyp1f1_regularized(a, b, z)
    >>> # Should give finite, non-overflowing result
    >>> np.isfinite(f_reg)
    True
    >>> # Compare to regular hypergeometric computation
    >>> from pytcl.mathematical_functions.special_functions import hyp1f1
    >>> import scipy.special as sp
    >>> f_normal = hyp1f1(a, b, z) / sp.gamma(b)
    >>> np.allclose(f_reg, f_normal)
    True

    Notes
    -----
    This function remains finite even when b is a non-positive integer,
    unlike the standard 1F1. For b = -m (m = 0, 1, ...) the limit is

        (a)_{m+1} z^{m+1} / (m+1)! * 1F1(a+m+1; m+2; z)

    so that ``hyp1f1_regularized(1, 0, 1)`` is e (it was nan, from
    ``hyp1f1/gamma`` evaluating inf/inf). Large ``abs(z)`` is evaluated as
    in :func:`hyp1f1`. The shifted parameter ``a + m + 1`` is rounded. At
    ``z < 0`` the value has a part proportional to sin(pi a), which is
    sensitive to that rounding when ``1 - a`` is within 1e-6 of a
    non-positive integer; the sensitivity is measured with a one-ulp
    shift of the parameter, and when the rounding moves the value by more
    than 1e-12 NaN with a ``RuntimeWarning`` is returned
    (``hyp1f1_regularized(1.0000000000000002, -3, -1e10)``, whose value is
    -5.33e-25, was 0.0; at ``b = -3`` and ``a = 1 + 2 ulp`` the refusal
    starts at ``z = -25``, where the rounded value was off by 5e-11, and
    ``z = -10`` keeps its 2.4e-15; at ``z >= 0`` and at small ``abs(z)``
    nothing changes, ``hyp1f1_regularized(1.0000000000000002, -3, 1)`` is
    e to 3.9e-16). Where the prefactor ``(a)_{m+1} z^{m+1} / (m+1)!`` times
    the 1F1 factor overflows or underflows in double precision, it is
    rebuilt from logarithms (``gammaln``, ``log abs(z)``, sign tracked
    separately), so ``hyp1f1_regularized(0.5, -150, 3)`` is 1.01e72 and
    a value outside the double range is ``+-inf``. Measured against the
    closed form in mpmath at 150 digits on a grid of ``a`` in {-200, -60, -5,
    -3.5, -2, -1, -0.5, 0, 0.5, 1, 2.5}, ``m`` in {0, 1, 2, 50, 150, 300} and
    ``z`` in {+-3, +-40, +-300, 0.01} (462 points), the relative error is
    below 3e-13 (measured max 2.83e-13, at ``(-3.5, -150, 0.01)``). A large
    negative integer ``a + m + 1`` used to inherit the cancellation of
    ``hyp1f1`` (#302: ``(-60, -1, 3)`` was off by 1.1e-7, ``(-100, -1, 3)``
    by 1.3e-4 and ``(-200, -1, 3)`` was NaN); these are now within 9e-17.
    Between the grid points the error is not
    measured. Where the 1F1 factor underflows
    to zero while the prefactor overflows (``hyp1f1_regularized(
    32.000000000000007, -33, -1e9)``, 5.9e-212) the product is not
    recoverable from the double 1F1 and stays NaN.

    Where ``Gamma(b)`` leaves the double range (``b > 171.6``, or a large
    negative non-integer ``b``) or ``1F1`` itself overflows, the quotient is
    formed from logarithms: ``log abs(1F1) - gammaln(b)``, with an
    overflowed ``1F1`` summed in scaled form from its series (only where its
    terms are positive: ``a, b > 0``, ``z >= 0``; elsewhere it stays NaN,
    as it does when that series would need more than 1e7 terms, from about
    ``2 max(a, b) + 6 z > 1e7``). Before v2.13.0 ``(200, 200, 600)`` returned 0.0 for 9.57e-113 and
    ``(400, 180, 800)`` NaN for 6.93e155. Against mpmath on
    ``1F1(b; b; z) = e^z`` and ``1F1(1; b; z)`` (an incomplete gamma) for
    ``b`` from 172 to 1e4 and values from e^-600 to e^600, the relative
    error is below ``0.5 eps (abs(z) + b log b)``, the conditioning of the
    value in ``z`` and ``Gamma(b)`` (1e-11 at ``b = 1e4``).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    a, b, z = np.broadcast_arrays(a, b, z)
    pole = (b <= 0.0) & (b == np.round(b))
    result = np.empty(z.shape)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result[~pole] = _hyp1f1_over_gamma(a[~pole], b[~pole], z[~pole])
        a, m1, z = a[pole], 1.0 - b[pole], z[pole]
        shifted, shift_err = _two_diff(a, -m1)
        at_pole = _pole_term(a, m1, z, _hyp1f1(shifted, m1 + 1.0, z))
        # The shifted parameter a + m + 1 is rounded. At z < 0 the value has
        # a part proportional to sin(pi a), which 1 - a near a pole of
        # Gamma(1 - a) makes sensitive to that rounding: the sensitivity is
        # measured by a one-ulp shift and the value refused when it moves
        # by more than 1e-12 (from z = -25 on for a = 1 + 2 ulp, b = -3).
        check = np.isfinite(a) & (shift_err != 0.0) & (z < 0.0)
        check[check] &= _pole_distance(1.0, a[check]) < _POLE_DISTANCE
        unsafe = np.zeros(z.shape, dtype=bool)
        for i in np.flatnonzero(check):
            v0, step = float(at_pole.flat[i]), float(np.spacing(shifted.flat[i]))
            v1 = float(
                _pole_term(
                    a[i : i + 1],
                    m1[i : i + 1],
                    z[i : i + 1],
                    _hyp1f1(
                        shifted[i : i + 1] + step,
                        m1[i : i + 1] + 1.0,
                        z[i : i + 1],
                    ),
                )[0]
            )
            if v0 == 0.0 or not np.isfinite(v1):
                unsafe.flat[i] = True
                continue
            shift = abs(v1 - v0) / abs(v0) * abs(float(shift_err.flat[i])) / step
            unsafe.flat[i] = shift > 1e-12
        result[pole] = np.where(unsafe, np.nan, at_pole)
    if np.any(unsafe):
        warnings.warn(
            "hyp1f1_regularized: returning NaN at a non-positive integer b "
            "where a + 1 - b is rounded, 1 - a is within 1e-6 of a "
            "non-positive integer, and the rounding moves the value by more "
            "than 1e-12 (its sin(pi a) part is lost in it).",
            RuntimeWarning,
            stacklevel=2,
        )
    return result[()]


def pochhammer(
    a: ArrayLike,
    n: ArrayLike,
) -> NDArray[np.floating]:
    """
    Pochhammer symbol (rising factorial) (a)_n.

    The Pochhammer symbol is defined as:
    (a)_n = a * (a+1) * (a+2) * ... * (a+n-1) = Gamma(a+n) / Gamma(a)

    Parameters
    ----------
    a : array_like
        Base value.
    n : array_like
        Number of terms (can be non-integer for generalization).

    Returns
    -------
    p : ndarray
        Values of (a)_n.

    Notes
    -----
    Special cases:
    - (a)_0 = 1
    - (1)_n = n!
    - (a)_1 = a

    Examples
    --------
    >>> float(pochhammer(1, 5))  # 5!
    120.0
    >>> float(pochhammer(3, 4))  # 3*4*5*6
    360.0
    """
    a = np.asarray(a, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)

    return np.asarray(sp.poch(a, n), dtype=np.float64)


def falling_factorial(
    a: ArrayLike,
    n: ArrayLike,
) -> NDArray[np.floating]:
    """
    Falling factorial (a)_n (Pochhammer symbol variant).

    The falling factorial is defined as:
    (a)_n = a * (a-1) * (a-2) * ... * (a-n+1)

    Parameters
    ----------
    a : array_like
        Base value.
    n : array_like
        Number of terms.

    Returns
    -------
    f : ndarray
        Values of the falling factorial.

    Notes
    -----
    Related to rising factorial:
    (a)_n (falling) = (-1)^n * (-a)_n (rising)

    Examples
    --------
    >>> float(falling_factorial(5, 3))  # 5*4*3
    60.0
    """
    a = np.asarray(a, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)

    # (a)_n falling = a!/(a-n)! = Gamma(a+1)/Gamma(a-n+1)
    return np.asarray(sp.poch(a - n + 1, n), dtype=np.float64)


_EPS = float(np.finfo(np.float64).eps)
# Entries whose largest term exceeds the sum by more than 1e8 / eps (half of
# the digits) are summed again; see ``_flag_cancellation``.
_RESUM_LOSS = 1e-8
_EXACT_MAX_TERMS = 500


def _exact_polynomial_value(a: Any, b: Any, z: float) -> float:
    """Evaluate a terminating pFq in exact rational arithmetic.

    Floats are exact rationals, so the only rounding is the final
    conversion, which gives ``+-inf`` past the double range. Returns NaN
    when an input is not finite, a denominator
    parameter hits a pole, or the series has more than
    ``_EXACT_MAX_TERMS`` terms. The time grows as about n^3 times the
    square of the bit lengths of the parameters as exact rationals
    (measured: 0.12 s at 500 terms with b = 1.3 and z = 3.3, 25 s at 500
    terms with b = 5e-324 and z = 3.3).
    """
    if not (np.isfinite(z) and np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    n = int(min(-ai for ai in a if ai <= 0 and float(ai).is_integer()))
    if n > _EXACT_MAX_TERMS:
        return float("nan")
    zf = Fraction(float(z))
    term = Fraction(1)
    total = Fraction(1)
    for k in range(1, n + 1):
        den = Fraction(k)
        for ai in a:
            term *= Fraction(float(ai)) + (k - 1)
        for bi in b:
            den *= Fraction(float(bi)) + (k - 1)
        if den == 0:
            return float("nan")
        term = term * zf / den
        total += term
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def _polynomial_value(a: Any, b: Any, z: float, loss: float) -> float:
    """The value of a terminating pFq(a; b; z) whose double sum cancelled
    (``loss``, eps times its largest term over the sum, above
    ``_RESUM_LOSS``).

    Summed exactly in rational arithmetic when the cost model of
    ``_EXACT_MAX_WORK`` (n^3 times the square of the bit lengths of the
    parameters and z) allows it, otherwise in decimal arithmetic
    (``_decimal_polynomial_value``, which can raise ``_SumRefused``),
    starting from the digits ``loss`` shows lost.
    """
    import decimal

    n = int(min(-ai for ai in a if ai <= 0 and float(ai).is_integer()))
    operands = [float(x) for x in (*a, *b, z)]
    operand_bits = sum(
        p.bit_length() + q.bit_length()
        for p, q in (x.as_integer_ratio() for x in operands)
    )
    if n <= _EXACT_MAX_TERMS and n**3 * operand_bits**2 <= _EXACT_MAX_WORK:
        return _exact_polynomial_value(a, b, z)
    ratio_digits = math.log10(loss / _EPS) if math.isfinite(loss) else -math.log10(_EPS)
    operand_digits = sum(len(decimal.Decimal(x).as_tuple().digits) for x in operands)
    return _decimal_polynomial_value(
        tuple(float(x) for x in a),
        tuple(float(x) for x in b),
        float(z),
        n,
        ratio_digits,
        operand_digits,
    )


def _series_value(a: Any, b: Any, z: float, loss: float, max_terms: int) -> float:
    """The value of a non-terminating pFq(a; b; z) (p <= q + 1) whose double
    sum cancelled, summed in decimal arithmetic.

    Each round sums until the tail bound of ``_terminating_sum_decimal``
    holds, and its precision is checked and raised as in
    ``_decimal_polynomial_value``, with n the terms the round used. A round
    is given only as many terms as the rest of ``_DECIMAL_MAX_WORK`` pays
    for. Raises ``_SumRefused("terms")`` when ``max_terms`` terms do not
    reach the tail bound (the partial sum of a series that cancels says
    nothing about its value), ``_SumRefused("budget")`` when the affordable
    terms, fewer than ``max_terms``, do not, and ``_SumRefused("rounds")``
    after ``_TERMINATING_MAX_ROUNDS`` rounds.
    """
    import decimal

    af = tuple(float(x) for x in a)
    bf = tuple(float(x) for x in b)
    zf = float(z)
    operand_digits = sum(
        len(decimal.Decimal(x).as_tuple().digits) for x in (*af, *bf, zf)
    )
    ratio_digits = math.log10(loss / _EPS) if math.isfinite(loss) else -math.log10(_EPS)
    terms = max_terms - 1
    c = 2.0 * (len(af) + len(bf)) + 6.0
    prec = max(
        _TERMINATING_MIN_PRECISION,
        math.ceil(ratio_digits + math.log10(c * (terms + 2.0)) + 17.7) + 3,
    )
    step_cost = (len(af) + len(bf) + 2) / 4.0
    work = 0.0
    for _ in range(_TERMINATING_MAX_ROUNDS):
        per_term = step_cost * prec * (1.0 + 0.01 * min(operand_digits, 2 * prec))
        affordable = int((_DECIMAL_MAX_WORK - work) / per_term)
        cap = min(terms, affordable)
        if cap < 1:
            raise _SumRefused("budget")
        total, magnitude, used, stopped = _terminating_sum_decimal(
            af, bf, zf, cap, prec, stop=True
        )
        work += per_term * used
        if not stopped:
            raise _SumRefused("terms" if cap == terms else "budget")
        spread = math.log10(c * (used + 2.0))
        digits = (
            math.inf
            if total == 0
            else float(magnitude.adjusted() - total.adjusted() + 1)
        )
        if digits > prec - spread - 1.0:
            prec *= 2
            continue
        needed = math.ceil(digits + spread + 17.7) + 1
        if prec >= needed:
            return float(total)
        prec = needed
    raise _SumRefused("rounds")


def _flag_cancellation(
    result: NDArray[np.floating],
    loss: NDArray[np.floating],
    a: Any,
    b: Any,
    z: NDArray[np.floating],
    terminates: bool,
    max_terms: int,
) -> NDArray[np.floating]:
    """Sum again the entries whose double sum cancelled.

    ``loss`` is eps times the largest series term over the sum. Summing
    terms that large leaves an error of about eps times the largest term
    (measured 0.5 to 1.5 times it in 2F2 and 3F3 sums that cancel), so once
    the value is below that error the sum is noise of about that size and
    ``loss`` comes out near 1 whatever the value: 2F2(1, 1; 0.5, 2; -60) =
    -0.0336 summed to 3.9e8, at a ``loss`` of 0.75. No test on ``loss``
    near 1 can tell those entries apart, so every entry above
    ``_RESUM_LOSS`` is summed again: a terminating series by
    ``_polynomial_value``, a non-terminating one by ``_series_value``. Noise
    cannot bring ``loss`` that low: the first-order rounding error of the
    recurrence is at most (m n + n) eps times the sum of term magnitudes,
    under 2e6 eps times the largest term for n = 500 terms and m = 8
    roundings a step (n is ``max_terms``, 500 by default, and m is
    2 (p + q) + 4). An entry that cannot be summed within the decimal
    budget or within ``max_terms`` terms is NaN with a warning. Entries with a non-finite ``z`` or
    parameter are NaN without a warning: their NaN comes from the input,
    not from cancellation.
    """
    bad = ~np.isfinite(z)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        bad[:] = True
    result = np.where(bad, np.nan, result)
    resum = ~bad & ~(loss <= _RESUM_LOSS)
    refused: set[str] = set()
    for j in np.flatnonzero(resum):
        try:
            if terminates:
                result[j] = _polynomial_value(a, b, z[j], loss[j])
            else:
                result[j] = _series_value(a, b, z[j], loss[j], max_terms)
        except _SumRefused as why:
            result[j] = np.nan
            refused.add(str(why))
    if "budget" in refused:
        warnings.warn(
            "generalized_hypergeometric: returning NaN. The series cancels, "
            "and summing it to double precision needs more digits times "
            f"terms than the budget of {_DECIMAL_MAX_WORK:.0e} allows.",
            RuntimeWarning,
            stacklevel=3,
        )
    if "terms" in refused:
        warnings.warn(
            "generalized_hypergeometric: returning NaN. The series cancels, "
            "and its remaining terms are not provably negligible within "
            f"max_terms={max_terms}. Increase max_terms.",
            RuntimeWarning,
            stacklevel=3,
        )
    if "rounds" in refused:
        warnings.warn(
            "generalized_hypergeometric: returning NaN. The series did not "
            "reach a sum known to double precision within "
            f"{_TERMINATING_MAX_ROUNDS} decimal precisions (its value may be "
            "exactly 0).",
            RuntimeWarning,
            stacklevel=3,
        )
    return result


def _negative_factors(x: float, n: int) -> int:
    """Number of negative factors in the Pochhammer symbol (x)_n."""
    return 0 if x >= 0 else min(n, math.ceil(-x))


def _pfq_limit_at_infinity(
    a: NDArray[np.floating], b: NDArray[np.floating], z: float
) -> float:
    """Limit of pFq(a; b; z) as z -> +inf or -inf (DLMF 16.11).

    The caller has already rejected the divergent non-terminating cases
    (p = q + 1 other than 2F1, and p > q + 1).
    """
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return np.nan
    p, q = len(a), len(b)
    degrees = [int(-ai) for ai in a if ai <= 0 and float(ai).is_integer()]
    if degrees:
        n = min(degrees)
        if any(-n < bj <= 0 and float(bj).is_integer() for bj in b):
            return np.nan
        if n == 0:
            return 1.0
        negatives = sum(_negative_factors(x, n) for x in (*a, *b))
        if z < 0:
            negatives += n
        return -np.inf if negatives % 2 else np.inf
    if not (np.all(a > 0) and np.all(b > 0)):
        return np.nan
    if (p, q) == (2, 1):
        return np.nan if z > 0 else 0.0
    if z > 0:
        return np.inf
    if p == q:
        return 0.0
    if p == q - 1 and a.sum() - b.sum() + 0.5 < 0:
        return 0.0
    return np.nan


def generalized_hypergeometric(
    a: ArrayLike,
    b: ArrayLike,
    z: ArrayLike,
    max_terms: int = 500,
    tol: float = 1e-15,
) -> NDArray[np.floating]:
    """
    Generalized hypergeometric function pFq(a; b; z).

    Computes the generalized hypergeometric function with p numerator
    and q denominator parameters.

    Parameters
    ----------
    a : array_like
        Numerator parameters (1D array of length p).
    b : array_like
        Denominator parameters (1D array of length q).
    z : array_like
        Argument of the function.
    max_terms : int, optional
        Maximum number of series terms. Default is 500.
    tol : float, optional
        Tolerance for series convergence. Default is 1e-15.

    Returns
    -------
    F : ndarray
        Values of pFq(a; b; z).

    Notes
    -----
    The series converges for::

        - p <= q: all z
        - p = q + 1: |z| < 1
        - p > q + 1: diverges except for polynomial cases

    Uses Numba JIT compilation for the general case (p > 2 or q > 1),
    providing 5-10x speedup over pure Python loops.

    Outside the convergence domain (p = q + 1 with ``|z| >= 1``, or
    p > q + 1 with ``z != 0``) a ``ValueError`` is raised unless the
    series terminates (some ``a[i]`` a non-positive integer). A
    ``RuntimeWarning`` is emitted when ``max_terms`` is exhausted
    before the tolerance holds.

    Convergence is judged against the largest term seen, not the partial
    sum. An alternating series (negative ``z``) sums to a value far below
    its terms, and the old test against the partial sum stopped on a term
    still enormous relative to the true value (``0F0(-40)`` returned
    -2.23 against ``exp(-40) = 4.2e-18``; ``3F3([1,2,3],[4,5,6],-100)``
    returned 3.2e12 against 0.1993). The rounding error of the sum is about
    ``eps`` times the largest term, so a sum whose largest term exceeds it
    by more than ``1e-8 / eps`` (half of the digits lost) is summed again,
    to double precision: a terminating series (some ``a[i]`` a non-positive
    integer) exactly in rational arithmetic where that is cheap and
    otherwise in decimal arithmetic, a non-terminating one in decimal
    arithmetic until its remaining terms are provably negligible
    (``3F3([1,2,3],[4,5,6],-100)`` gives 0.19929438662187598; Laguerre
    ``L_80(20)`` gives -1986.4165). The result is NaN with a
    ``RuntimeWarning`` only where that sum needs more than a fixed work
    budget of digits times terms. Terms past the double range (from a
    ``b`` near 1e-308, or terms that cancel back into range) are carried
    with a separate exponent, so they no longer overflow a value in range
    to ``inf`` or NaN.
    A NaN ``z`` or a non-finite parameter gives NaN without a cancellation
    warning. ``0F0(z)`` is evaluated as ``exp(z)``.

    At ``z = +inf`` or ``z = -inf`` the limit is returned where one exists
    (DLMF 16.11). Parameters are real: they are cast to float64, so a
    complex parameter raises ``TypeError``. 1F1 (``p == q == 1``) is
    :func:`hyp1f1` at every ``z``, so its infinite-``z`` value is the true
    limit from DLMF 13.7.2 (for example ``-inf`` for 1F1(-0.5; 1; +inf)); a
    non-positive integer ``b`` follows scipy's ``inf``. For every other
    ``(p, q)``, with ``n`` the smallest ``abs(a[i])`` over the non-positive
    integer ``a[i]`` and ``c_n = prod (a_i)_n / (prod (b_j)_n * n!)`` the
    leading coefficient of the terminating polynomial:

    ======================================  ===================  ===========================================
    Case                                    ``z = +inf``         ``z = -inf``
    ======================================  ===================  ===========================================
    terminating                             ``sign(c_n) * inf``  ``sign(c_n) * (-1)**n * inf``
    terminating, ``n = 0``                  1.0                  1.0
    non-terminating, ``p == q``             ``+inf``             0.0
    non-terminating, ``p == q - 1``         ``+inf``             0.0 if ``sum(a) - sum(b) + 1/2 < 0``, else NaN (oscillates)
    non-terminating, ``p <= q - 2``         ``+inf``             NaN (oscillating growth)
    non-terminating, ``(p, q) == (2, 1)``   NaN (branch cut)     0.0
    non-terminating, other ``p >= q + 1``   ``ValueError``       ``ValueError``
    anything else                           NaN                  NaN
    ======================================  ===================  ===========================================

    The non-terminating rows other than the ``ValueError`` one require
    every ``a[i] > 0`` and every ``b[j] > 0``; a negative non-integer
    ``a[i]``, a non-positive ``b[j]``, or a terminating series with a pole
    (``(b_j)_n = 0``) is "anything else".

    Examples
    --------
    >>> round(float(generalized_hypergeometric([1], [2], 1)), 6)  # 1F1(1; 2; 1) = e - 1
    1.718282
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    p = len(a)
    q = len(b)

    # The series terminates (is a polynomial) when any numerator
    # parameter is a non-positive integer; only then does it converge
    # outside the |z| < 1 (p = q+1) / z = 0 (p > q+1) domains. 2F1 is
    # analytically continued by scipy instead.
    z_arr = np.atleast_1d(z)
    terminates = any(ai <= 0 and float(ai).is_integer() for ai in a)
    if not terminates and (p, q) != (2, 1):
        if p == q + 1 and np.any(np.abs(z_arr) >= 1.0):
            raise ValueError(
                "pFq with p = q + 1 diverges for |z| >= 1 (the series "
                "is not a polynomial); no value exists to return."
            )
        if p > q + 1 and np.any(z_arr != 0.0):
            raise ValueError(
                "pFq with p > q + 1 diverges for z != 0 (the series "
                "is not a polynomial); no value exists to return."
            )

    if p == 1 and q == 1:
        return hyp1f1(a[0], b[0], z)

    infinite = np.isinf(z)
    if np.any(infinite):
        out = np.empty(z.shape)
        if not np.all(infinite):
            out[...] = generalized_hypergeometric(
                a, b, np.where(infinite, 0.0, z), max_terms, tol
            )
        out[infinite] = [_pfq_limit_at_infinity(a, b, zi) for zi in z[infinite]]
        return out if out.ndim else out[()]

    # For special cases, use scipy's optimized functions
    if p == 0 and q == 0:
        return np.exp(z)
    if p == 0 and q == 1:
        return hyp0f1(b[0], z)
    elif p == 2 and q == 1:
        return hyp2f1(a[0], a[1], b[0], z)

    # General case: use Numba-optimized series summation
    # Overflow in the plain sum is handled below; without the JIT (coverage
    # runs) numpy would also warn about it.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result, max_term, converged = _hypergeometric_series(
            a, b, z_arr, max_terms, tol
        )
        loss = _EPS * max_term / np.abs(result)
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            past_range = np.isfinite(z_arr) & ~(
                np.isfinite(result) & np.isfinite(max_term)
            )
            if np.any(past_range):
                scaled, largest, exponent, rest_converged = (
                    _hypergeometric_series_scaled(
                        a, b, z_arr[past_range], max_terms, tol
                    )
                )
                converged = converged and rest_converged
                result[past_range] = np.ldexp(scaled, exponent)
                loss[past_range] = _EPS * largest / np.abs(scaled)
    if not converged:
        warnings.warn(
            f"generalized_hypergeometric did not reach tol={tol:g} "
            f"within max_terms={max_terms}; the returned partial sum "
            "may be inaccurate. Increase max_terms.",
            RuntimeWarning,
            stacklevel=2,
        )

    result = _flag_cancellation(result, loss, a, b, z_arr, terminates, max_terms)
    return result if result.size > 1 else result[0]


__all__ = [
    "hyp0f1",
    "hyp1f1",
    "hyp2f1",
    "hyperu",
    "hyp1f1_regularized",
    "pochhammer",
    "falling_factorial",
    "generalized_hypergeometric",
]
