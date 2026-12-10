"""Closed-form WGS84 normal-field quantities for geoid oracles.

Typed from Hofmann-Wellenhof and Moritz, *Physical Geodesy* (2nd ed.),
evaluated in mpmath, and independent of every piece of pytcl gravity code,
so tests can check :func:`pytcl.gravity.egm.geoid_height` (a port of
MATLAB's ``getEGMGeoidHeight``) against a from-scratch construction:

    N = (T + (GM - GM_e) / r) / gamma - (W0 - U0) / gamma

with ``T`` the disturbing potential from degree 2 up, ``GM_e`` WGS84's
``GM``, ``gamma`` exact normal gravity on the ellipsoid, ``U0`` the WGS84
surface potential and ``W0`` that of the EGM2008 geoid ellipsoid
(``a = 6378136.58``, ``f = 1/298.257686``), when no zeta-to-N term is used.
"""

import mpmath as mp

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_GM = 3.986004418e14
WGS84_OMEGA = 7.292115e-5
GEOID_A = 6378136.58
GEOID_F = 1 / 298.257686


def surface_potential(a=WGS84_A, f=WGS84_F, gm=WGS84_GM, omega=WGS84_OMEGA):
    """Normal potential on a level ellipsoid's surface (H&M 2-61)."""
    with mp.workdps(40):
        a, f = mp.mpf(a), mp.mpf(f)
        b = a * (1 - f)
        E = mp.sqrt(a**2 - b**2)
        return gm / E * mp.atan(E / b) + mp.mpf(omega) ** 2 * a**2 / 3


def normal_gravity(lat):
    """Exact normal gravity on the WGS84 ellipsoid at geodetic latitude
    ``lat``: Somigliana's formula with the closed-form equatorial and polar
    values (H&M 2-141, 2-142, 2-146)."""
    with mp.workdps(40):
        a, f = mp.mpf(WGS84_A), mp.mpf(WGS84_F)
        gm, omega = mp.mpf(WGS84_GM), mp.mpf(WGS84_OMEGA)
        b = a * (1 - f)
        E = mp.sqrt(a**2 - b**2)
        ep = E / b
        m = omega**2 * a**2 * b / gm
        q0 = ((1 + 3 / ep**2) * mp.atan(ep) - 3 / ep) / 2
        q0p = 3 * (1 + 1 / ep**2) * (1 - mp.atan(ep) / ep) - 1
        gamma_a = gm / (a * b) * (1 - m - m / 6 * ep * q0p / q0)
        gamma_b = gm / a**2 * (1 + m / 3 * ep * q0p / q0)
        c2, s2 = mp.cos(lat) ** 2, mp.sin(lat) ** 2
        return (a * gamma_a * c2 + b * gamma_b * s2) / mp.sqrt(a**2 * c2 + b**2 * s2)


def geoid_from_disturbing_potential(T, lat, r, gm):
    """``geoid_height`` with zero zeta-to-N for a model with ``GM = gm``:
    ``T`` (m^2/s^2, degrees 2 and up) at the surface point at geodetic
    latitude ``lat`` and geocentric radius ``r``."""
    with mp.workdps(40):
        gamma = normal_gravity(lat)
        zero_degree = (mp.mpf(gm) - WGS84_GM) / mp.mpf(r)
        w0_minus_u0 = surface_potential(GEOID_A, GEOID_F) - surface_potential()
        return float((mp.mpf(T) + zero_degree) / gamma - w0_minus_u0 / gamma)
