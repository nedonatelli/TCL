"""
Gamma and related functions.

This module provides gamma functions, factorials, and related special
functions used in statistics and probability calculations.
"""

from typing import Any, Union

import numpy as np
import scipy.special as sp
from numpy.typing import ArrayLike, NDArray


def gamma(x: ArrayLike) -> NDArray[np.floating]:
    """
    Gamma function.

    Computes Γ(x) = ∫_0^∞ t^(x-1) * e^(-t) dt.

    Parameters
    ----------
    x : array_like
        Argument of the gamma function.

    Returns
    -------
    Γ : ndarray
        Values of Γ(x).

    Notes
    -----
    For positive integers, Γ(n) = (n-1)!

    Examples
    --------
    >>> float(gamma(5))  # 4! = 24
    24.0
    >>> round(float(gamma(0.5)), 6)  # sqrt(pi)
    1.772454

    See Also
    --------
    scipy.special.gamma : Gamma function.
    """
    return np.asarray(sp.gamma(x), dtype=np.float64)


def gammaln(x: ArrayLike) -> NDArray[np.floating]:
    """
    Natural logarithm of the absolute value of the gamma function.

    Computes ln|Γ(x)|. This is more numerically stable than computing
    log(gamma(x)) for large x.

    Parameters
    ----------
    x : array_like
        Argument of the function.

    Returns
    -------
    lng : ndarray
        Values of ln|Γ(x)|.

    Examples
    --------
    >>> round(float(gammaln(100)), 6)  # log(99!)
    359.134205

    See Also
    --------
    scipy.special.gammaln : Log of gamma function.
    """
    return np.asarray(sp.gammaln(x), dtype=np.float64)


def gammainc(a: ArrayLike, x: ArrayLike) -> NDArray[np.floating]:
    """
    Regularized lower incomplete gamma function.

    Computes P(a, x) = gamma(a, x) / Γ(a), where gamma(a, x) = ∫_0^x t^(a-1) * e^(-t) dt.

    Parameters
    ----------
    a : array_like
        Parameter of the function (must be positive).
    x : array_like
        Upper limit of integration (must be non-negative).

    Returns
    -------
    P : ndarray
        Values of the regularized lower incomplete gamma function.

    Notes
    -----
    This is the CDF of the gamma distribution.

    Examples
    --------
    >>> round(float(gammainc(1, 1)), 6)  # 1 - exp(-1)
    0.632121

    See Also
    --------
    scipy.special.gammainc : Regularized lower incomplete gamma function.
    gammaincc : Upper incomplete gamma (complement).
    """
    return np.asarray(sp.gammainc(a, x), dtype=np.float64)


def gammaincc(a: ArrayLike, x: ArrayLike) -> NDArray[np.floating]:
    """
    Regularized upper incomplete gamma function.

    Computes Q(a, x) = Γ(a, x) / Γ(a) = 1 - P(a, x).

    Parameters
    ----------
    a : array_like
        Parameter of the function (must be positive).
    x : array_like
        Lower limit of integration (must be non-negative).

    Returns
    -------
    Q : ndarray
        Values of the regularized upper incomplete gamma function.

    Examples
    --------
    >>> round(float(gammaincc(1, 1)), 6)  # exp(-1)
    0.367879

    See Also
    --------
    scipy.special.gammaincc : Regularized upper incomplete gamma function.
    """
    return np.asarray(sp.gammaincc(a, x), dtype=np.float64)


def gammaincinv(a: ArrayLike, y: ArrayLike) -> NDArray[np.floating]:
    """
    Inverse of the regularized lower incomplete gamma function.

    Finds x such that P(a, x) = y.

    Parameters
    ----------
    a : array_like
        Parameter of the function.
    y : array_like
        Target probability (between 0 and 1).

    Returns
    -------
    x : ndarray
        Values where P(a, x) = y.

    Examples
    --------
    >>> round(float(gammaincinv(1, 0.5)), 6)  # Median of exponential distribution
    0.693147

    See Also
    --------
    scipy.special.gammaincinv : Inverse of lower incomplete gamma.
    """
    return np.asarray(sp.gammaincinv(a, y), dtype=np.float64)


def digamma(x: ArrayLike) -> NDArray[np.floating]:
    """
    Digamma (psi) function.

    Computes ψ(x) = d/dx ln(Γ(x)) = Γ'(x) / Γ(x).

    Parameters
    ----------
    x : array_like
        Argument of the function.

    Returns
    -------
    ψ : ndarray
        Values of the digamma function.

    Examples
    --------
    >>> round(float(digamma(1)), 6)  # -gamma (negative Euler-Mascheroni constant)
    -0.577216

    See Also
    --------
    scipy.special.digamma : Digamma function.
    polygamma : Higher derivatives.
    """
    return np.asarray(sp.digamma(x), dtype=np.float64)


def polygamma(n: int, x: ArrayLike) -> NDArray[np.floating]:
    """
    Polygamma function.

    Computes ψ^(n)(x) = d^(n+1)/dx^(n+1) ln(Γ(x)).

    Parameters
    ----------
    n : int
        Order of the derivative (n=0 gives digamma, n=1 gives trigamma, etc.).
    x : array_like
        Argument of the function.

    Returns
    -------
    ψn : ndarray
        Values of the n-th polygamma function.

    Examples
    --------
    >>> round(float(polygamma(0, 1)), 6)  # Digamma at 1 = -gamma
    -0.577216
    >>> round(float(polygamma(1, 1)), 6)  # Trigamma at 1 = π²/6
    1.644934

    See Also
    --------
    scipy.special.polygamma : Polygamma function.
    """
    return np.asarray(sp.polygamma(n, x), dtype=np.float64)


def beta(a: ArrayLike, b: ArrayLike) -> NDArray[np.floating]:
    """
    Beta function.

    Computes B(a, b) = Γ(a) * Γ(b) / Γ(a + b).

    Parameters
    ----------
    a : array_like
        First parameter.
    b : array_like
        Second parameter.

    Returns
    -------
    B : ndarray
        Values of the beta function.

    Examples
    --------
    >>> float(beta(1, 1))
    1.0
    >>> round(float(beta(0.5, 0.5)), 6)  # pi
    3.141593

    See Also
    --------
    scipy.special.beta : Beta function.
    """
    return np.asarray(sp.beta(a, b), dtype=np.float64)


def betaln(a: ArrayLike, b: ArrayLike) -> NDArray[np.floating]:
    """
    Natural logarithm of the beta function.

    Computes ln(B(a, b)) = ln(Γ(a)) + ln(Γ(b)) - ln(Γ(a + b)).

    Parameters
    ----------
    a : array_like
        First parameter.
    b : array_like
        Second parameter.

    Returns
    -------
    lnB : ndarray
        Values of ln(B(a, b)).

    Examples
    --------
    >>> import numpy as np
    >>> round(float(betaln(100, 100)), 6)  # More stable than log(beta(100, 100))
    -139.665259

    See Also
    --------
    scipy.special.betaln : Log of beta function.
    """
    return np.asarray(sp.betaln(a, b), dtype=np.float64)


def betainc(a: ArrayLike, b: ArrayLike, x: ArrayLike) -> NDArray[np.floating]:
    """
    Regularized incomplete beta function.

    Computes I_x(a, b) = B(x; a, b) / B(a, b), where
    B(x; a, b) = ∫_0^x t^(a-1) * (1-t)^(b-1) dt.

    Parameters
    ----------
    a : array_like
        First parameter (must be positive).
    b : array_like
        Second parameter (must be positive).
    x : array_like
        Upper limit of integration (between 0 and 1).

    Returns
    -------
    I : ndarray
        Values of the regularized incomplete beta function.

    Notes
    -----
    This is the CDF of the beta distribution.

    Examples
    --------
    >>> round(float(betainc(1, 1, 0.5)), 6)  # Uniform distribution CDF at 0.5
    0.5

    See Also
    --------
    scipy.special.betainc : Regularized incomplete beta function.
    """
    return np.asarray(sp.betainc(a, b, x), dtype=np.float64)


def betaincinv(a: ArrayLike, b: ArrayLike, y: ArrayLike) -> NDArray[np.floating]:
    """
    Inverse of the regularized incomplete beta function.

    Finds x such that I_x(a, b) = y.

    Parameters
    ----------
    a : array_like
        First parameter.
    b : array_like
        Second parameter.
    y : array_like
        Target probability (between 0 and 1).

    Returns
    -------
    x : ndarray
        Values where I_x(a, b) = y.

    Examples
    --------
    >>> round(float(betaincinv(1, 1, 0.5)), 6)  # Median of uniform distribution
    0.5

    See Also
    --------
    scipy.special.betaincinv : Inverse of incomplete beta function.
    """
    return np.asarray(sp.betaincinv(a, b, y), dtype=np.float64)


def _exact_result(result: Any) -> Any:
    if isinstance(result, np.ndarray) and result.ndim == 0:
        return int(result.item())
    return result


def factorial(
    n: ArrayLike, exact: bool = False
) -> Union[int, NDArray[np.integer], NDArray[np.object_], NDArray[np.floating]]:
    """
    Factorial function.

    Computes n! = n * (n-1) * ... * 2 * 1.

    Parameters
    ----------
    n : array_like
        Input values (non-negative integers).
    exact : bool, optional
        If True, compute exact integers (no overflow, any size). If False
        (default), use the gamma function and return float64.

    Returns
    -------
    nfact : int or ndarray
        Values of n!. With ``exact=False``, a float64 array. With
        ``exact=True``, a Python ``int`` for scalar or 0-d input, an
        ``int64`` array when every value fits, and otherwise an ``object``
        array of Python ints. Negative ``n`` gives 0. A non-integer ``n``
        raises ``ValueError`` with ``exact=True``; with ``exact=False`` it
        returns ``gamma(n + 1)``.

    Examples
    --------
    >>> float(factorial(5))
    120.0
    >>> factorial(np.array([1, 2, 3, 4, 5]))
    array([  1.,   2.,   6.,  24., 120.])

    See Also
    --------
    scipy.special.factorial : Factorial function.
    pytcl.mathematical_functions.combinatorics.factorial : Scalar exact
        ``int`` via ``math.factorial``; raises ``ValueError`` for negative
        ``n`` instead of returning 0.
    """
    if exact:
        return _exact_result(sp.factorial(n, exact=True))
    return np.asarray(sp.factorial(n, exact=False), dtype=np.float64)


def factorial2(
    n: ArrayLike, exact: bool = False
) -> Union[int, NDArray[np.integer], NDArray[np.object_], NDArray[np.floating]]:
    """
    Double factorial.

    Computes n!! = n * (n-2) * (n-4) * ... * (2 or 1).

    Parameters
    ----------
    n : array_like
        Input values (non-negative integers).
    exact : bool, optional
        If True, compute exact integers (no overflow, any size). If False
        (default), return float64.

    Returns
    -------
    nfact2 : int or ndarray
        Values of n!!. With ``exact=False``, a float64 array. With
        ``exact=True``, a Python ``int`` for scalar or 0-d input, an
        ``int64`` array when every value fits, and otherwise an ``object``
        array of Python ints. Negative ``n`` gives 0; non-integer ``n``
        raises ``ValueError``.

    Examples
    --------
    >>> round(float(factorial2(5)), 6)  # 5 * 3 * 1 = 15
    15.0
    >>> round(float(factorial2(6)), 6)  # 6 * 4 * 2 = 48
    48.0

    See Also
    --------
    scipy.special.factorial2 : Double factorial.
    """
    if exact:
        return _exact_result(sp.factorial2(n, exact=True))
    return np.asarray(sp.factorial2(n, exact=False), dtype=np.float64)


def comb(
    n: ArrayLike,
    k: ArrayLike,
    exact: bool = False,
    repetition: bool = False,
) -> NDArray[np.floating]:
    """
    Binomial coefficient (combinations).

    Computes C(n, k) = n! / (k! * (n-k)!).

    Parameters
    ----------
    n : array_like
        Number of elements to choose from.
    k : array_like
        Number of elements to choose.
    exact : bool, optional
        If True, compute exact integer result.
    repetition : bool, optional
        If True, compute combinations with repetition.

    Returns
    -------
    C : ndarray
        Values of C(n, k).

    Examples
    --------
    >>> float(comb(5, 2))
    10.0
    >>> float(comb(10, 3))
    120.0

    See Also
    --------
    scipy.special.comb : Combinations.
    """
    return np.asarray(
        sp.comb(n, k, exact=exact, repetition=repetition), dtype=np.float64
    )


def perm(n: ArrayLike, k: ArrayLike, exact: bool = False) -> NDArray[np.floating]:
    """
    Permutation coefficient.

    Computes P(n, k) = n! / (n-k)!.

    Parameters
    ----------
    n : array_like
        Number of elements to arrange.
    k : array_like
        Number of elements in arrangement.
    exact : bool, optional
        If True, compute exact integer result.

    Returns
    -------
    P : ndarray
        Values of P(n, k).

    Examples
    --------
    >>> float(perm(5, 2))
    20.0

    See Also
    --------
    scipy.special.perm : Permutations.
    """
    return np.asarray(sp.perm(n, k, exact=exact), dtype=np.float64)


__all__ = [
    "gamma",
    "gammaln",
    "gammainc",
    "gammaincc",
    "gammaincinv",
    "digamma",
    "polygamma",
    "beta",
    "betaln",
    "betainc",
    "betaincinv",
    "factorial",
    "factorial2",
    "comb",
    "perm",
]
