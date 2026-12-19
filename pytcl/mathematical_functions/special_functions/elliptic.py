"""
Elliptic integrals and functions.

This module provides elliptic integrals used in various physical
applications including orbits, pendulums, and electromagnetic calculations.
"""

from typing import Tuple

import numpy as np
import scipy.special as sp
from numpy.typing import ArrayLike, NDArray


def ellipk(m: ArrayLike) -> NDArray[np.floating]:
    """
    Complete elliptic integral of the first kind.

    Computes K(m) = ∫_0^(π/2) (1 - m*sin²(θ))^(-1/2) dθ.

    Parameters
    ----------
    m : array_like
        Parameter m (not the modulus k). Note: m = k².
        Must be in [0, 1).

    Returns
    -------
    K : ndarray
        Values of the complete elliptic integral of the first kind.

    Notes
    -----
    As m → 1, K(m) → ∞.

    Examples
    --------
    >>> round(float(ellipk(0)), 6)  # K(0) = π/2
    1.570796
    >>> round(float(ellipk(0.5)), 6)
    1.854075

    See Also
    --------
    scipy.special.ellipk : Complete elliptic integral of first kind.
    """
    return np.asarray(sp.ellipk(m), dtype=np.float64)


def ellipkm1(p: ArrayLike) -> NDArray[np.floating]:
    """
    Complete elliptic integral of the first kind around m = 1.

    Computes K(1 - p) for small p, more accurate than ellipk(1 - p).

    Parameters
    ----------
    p : array_like
        Parameter p = 1 - m.

    Returns
    -------
    K : ndarray
        Values of K(1 - p).

    Examples
    --------
    >>> round(float(ellipkm1(0.1)), 6)  # K(0.9)
    2.578092

    See Also
    --------
    scipy.special.ellipkm1 : Elliptic integral near m = 1.
    """
    return np.asarray(sp.ellipkm1(p), dtype=np.float64)


def ellipe(m: ArrayLike) -> NDArray[np.floating]:
    """
    Complete elliptic integral of the second kind.

    Computes E(m) = ∫_0^(π/2) (1 - m*sin²(θ))^(1/2) dθ.

    Parameters
    ----------
    m : array_like
        Parameter m (not the modulus k). Note: m = k².
        Must be in [0, 1].

    Returns
    -------
    E : ndarray
        Values of the complete elliptic integral of the second kind.

    Examples
    --------
    >>> round(float(ellipe(0)), 6)  # E(0) = π/2
    1.570796
    >>> float(ellipe(1))  # E(1) = 1
    1.0

    See Also
    --------
    scipy.special.ellipe : Complete elliptic integral of second kind.
    """
    return np.asarray(sp.ellipe(m), dtype=np.float64)


def ellipeinc(phi: ArrayLike, m: ArrayLike) -> NDArray[np.floating]:
    """
    Incomplete elliptic integral of the second kind.

    Computes E(φ, m) = ∫_0^φ (1 - m*sin²(θ))^(1/2) dθ.

    Parameters
    ----------
    phi : array_like
        Amplitude (in radians).
    m : array_like
        Parameter m = k².

    Returns
    -------
    E : ndarray
        Values of the incomplete elliptic integral of the second kind.

    Examples
    --------
    >>> import numpy as np
    >>> round(float(ellipeinc(np.pi/2, 0)), 6)  # Same as ellipe(0) = π/2
    1.570796

    See Also
    --------
    scipy.special.ellipeinc : Incomplete elliptic integral of second kind.
    """
    return np.asarray(sp.ellipeinc(phi, m), dtype=np.float64)


def ellipkinc(phi: ArrayLike, m: ArrayLike) -> NDArray[np.floating]:
    """
    Incomplete elliptic integral of the first kind.

    Computes F(φ, m) = ∫_0^φ (1 - m*sin²(θ))^(-1/2) dθ.

    Parameters
    ----------
    phi : array_like
        Amplitude (in radians).
    m : array_like
        Parameter m = k².

    Returns
    -------
    F : ndarray
        Values of the incomplete elliptic integral of the first kind.

    Examples
    --------
    >>> import numpy as np
    >>> round(float(ellipkinc(np.pi/2, 0)), 6)  # Same as ellipk(0) = π/2
    1.570796

    See Also
    --------
    scipy.special.ellipkinc : Incomplete elliptic integral of first kind.
    """
    return np.asarray(sp.ellipkinc(phi, m), dtype=np.float64)


def elliprd(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> NDArray[np.floating]:
    """
    Carlson symmetric elliptic integral R_D.

    Computes the symmetric elliptic integral:
    R_D(x, y, z) = (3/2) ∫_0^∞ [(t+x)(t+y)]^(-1/2) (t+z)^(-3/2) dt

    Parameters
    ----------
    x : array_like
        First argument (non-negative).
    y : array_like
        Second argument (non-negative).
    z : array_like
        Third argument (positive).

    Returns
    -------
    R_D : ndarray
        Values of the Carlson R_D integral.

    Examples
    --------
    >>> round(float(elliprd(1, 2, 3)), 6)
    0.29046

    See Also
    --------
    scipy.special.elliprd : Carlson R_D integral.
    """
    return np.asarray(sp.elliprd(x, y, z), dtype=np.float64)


def elliprf(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> NDArray[np.floating]:
    """
    Carlson symmetric elliptic integral R_F.

    Computes the symmetric elliptic integral:
    R_F(x, y, z) = (1/2) ∫_0^∞ [(t+x)(t+y)(t+z)]^(-1/2) dt

    Parameters
    ----------
    x : array_like
        First argument (non-negative).
    y : array_like
        Second argument (non-negative).
    z : array_like
        Third argument (non-negative).
        At most one of x, y, z can be zero.

    Returns
    -------
    R_F : ndarray
        Values of the Carlson R_F integral.

    Notes
    -----
    The complete elliptic integral of the first kind is:
    K(m) = R_F(0, 1-m, 1)

    Examples
    --------
    >>> float(elliprf(1, 1, 1))  # R_F(a, a, a) = 1/sqrt(a)
    1.0

    See Also
    --------
    scipy.special.elliprf : Carlson R_F integral.
    """
    return np.asarray(sp.elliprf(x, y, z), dtype=np.float64)


def elliprg(x: ArrayLike, y: ArrayLike, z: ArrayLike) -> NDArray[np.floating]:
    """
    Carlson symmetric elliptic integral R_G.

    Computes the symmetric elliptic integral R_G(x, y, z).

    Parameters
    ----------
    x : array_like
        First argument (non-negative).
    y : array_like
        Second argument (non-negative).
    z : array_like
        Third argument (non-negative).

    Returns
    -------
    R_G : ndarray
        Values of the Carlson R_G integral.

    Notes
    -----
    The complete elliptic integral of the second kind is:
    E(m) = 2 * R_G(0, 1-m, 1)

    Examples
    --------
    >>> float(elliprg(1, 1, 1))  # R_G(a, a, a) = sqrt(a)
    1.0

    See Also
    --------
    scipy.special.elliprg : Carlson R_G integral.
    """
    return np.asarray(sp.elliprg(x, y, z), dtype=np.float64)


def elliprj(
    x: ArrayLike, y: ArrayLike, z: ArrayLike, p: ArrayLike
) -> NDArray[np.floating]:
    """
    Carlson symmetric elliptic integral R_J.

    Computes the symmetric elliptic integral:
    R_J(x, y, z, p) = (3/2) ∫_0^∞ [(t+x)(t+y)(t+z)]^(-1/2) (t+p)^(-1) dt

    Parameters
    ----------
    x : array_like
        First argument (non-negative).
    y : array_like
        Second argument (non-negative).
    z : array_like
        Third argument (non-negative).
    p : array_like
        Fourth argument (non-zero).

    Returns
    -------
    R_J : ndarray
        Values of the Carlson R_J integral.

    Notes
    -----
    The complete elliptic integral of the third kind can be computed using R_J.

    Examples
    --------
    >>> round(float(elliprj(1, 2, 3, 4)), 6)
    0.239848

    See Also
    --------
    scipy.special.elliprj : Carlson R_J integral.
    """
    return np.asarray(sp.elliprj(x, y, z, p), dtype=np.float64)


def elliprc(x: ArrayLike, y: ArrayLike) -> NDArray[np.floating]:
    """
    Carlson degenerate elliptic integral R_C.

    Computes R_C(x, y) = R_F(x, y, y).

    Parameters
    ----------
    x : array_like
        First argument (non-negative).
    y : array_like
        Second argument (non-zero).

    Returns
    -------
    R_C : ndarray
        Values of the Carlson R_C integral.

    Notes
    -----
    - R_C(x, y) = arctanh(sqrt((x-y)/x)) / sqrt(x-y) for x > y
    - R_C(x, y) = arctan(sqrt((y-x)/x)) / sqrt(y-x) for x < y

    Examples
    --------
    >>> float(elliprc(1, 1))  # R_C(a, a) = 1/sqrt(a)
    1.0

    See Also
    --------
    scipy.special.elliprc : Carlson R_C integral.
    """
    return np.asarray(sp.elliprc(x, y), dtype=np.float64)


def jacobi_elliptic(
    u: ArrayLike, m: ArrayLike
) -> Tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """
    Jacobi elliptic functions sn(u|m), cn(u|m), dn(u|m).

    Port of ``JacobiEllipticFuncVals``. Delegates to
    :func:`scipy.special.ellipj` for ``0 <= m <= 1`` and maps any other real
    parameter into that range with the reciprocal- and imaginary-modulus
    transformations (Abramowitz and Stegun 16.10 and 16.11), as MATLAB's
    algorithm does for ``m > 1`` and ``m < 0``.

    Parameters
    ----------
    u : array_like
        Argument.
    m : array_like
        Real parameter (the modulus squared). ``u`` and ``m`` broadcast.

    Returns
    -------
    sn, cn, dn : ndarray or numpy.float64
        The three Jacobi elliptic function values; NumPy scalars for scalar
        inputs.

    Notes
    -----
    Compared against ``JacobiEllipticFuncVals`` for ``|u| <= 5`` and ``m`` in
    {-3, -0.5, 0, 0.1, 0.5, 0.9, 0.999, 1 - 1e-9, 1, 1.5, 4}. For large
    ``|m|`` the transforms evaluate ``scipy.special.ellipj`` at
    ``u * sqrt(|m|)``, so accuracy degrades as that product grows.

    Examples
    --------
    >>> import numpy as np
    >>> sn, cn, dn = jacobi_elliptic(0.5, 0.3)
    >>> bool(abs(sn**2 + cn**2 - 1.0) < 1e-12)
    True
    >>> sn, cn, dn = jacobi_elliptic(0.5, 4.0)
    >>> bool(abs(4.0 * sn**2 + dn**2 - 1.0) < 1e-12)
    True

    See Also
    --------
    scipy.special.ellipj : Underlying implementation (also returns phi).
    """
    u, m = np.broadcast_arrays(
        np.asarray(u, dtype=np.float64), np.asarray(m, dtype=np.float64)
    )
    big = m > 1.0
    neg = m < 0.0
    m_eff = np.where(big, 1.0 / np.where(big, m, 1.0), m)
    m_eff = np.where(neg, -m / np.where(neg, 1.0 - m, 1.0), m_eff)
    scale = np.where(big, np.sqrt(np.where(big, m, 1.0)), 1.0)
    scale = np.where(neg, np.sqrt(np.where(neg, 1.0 - m, 1.0)), scale)
    sn, cn, dn, _ = sp.ellipj(u * scale, m_eff)
    sn_out = np.where(big, sn / scale, np.where(neg, sn / (scale * dn), sn))
    cn_out = np.where(big, dn, np.where(neg, cn / dn, cn))
    dn_out = np.where(big, cn, np.where(neg, 1.0 / dn, dn))
    return (
        np.asarray(sn_out, dtype=np.float64)[()],
        np.asarray(cn_out, dtype=np.float64)[()],
        np.asarray(dn_out, dtype=np.float64)[()],
    )


__all__ = [
    "ellipk",
    "ellipkm1",
    "ellipe",
    "ellipeinc",
    "ellipkinc",
    "elliprd",
    "elliprf",
    "elliprg",
    "elliprj",
    "elliprc",
    "jacobi_elliptic",
]
