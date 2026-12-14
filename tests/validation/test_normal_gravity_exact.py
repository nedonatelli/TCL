"""Normal gravity at height against the level ellipsoid's potential.

REFERENCE: the WGS84 normal potential U (Hofmann-Wellenhof and Moritz,
*Physical Geodesy*, 2-126, in ellipsoidal harmonic coordinates) written out
here in mpmath at 40 digits and differentiated by central differences in
Cartesian (p, z). It shares no code with ``ellips_param_to_grav``, which
evaluates the analytic gradient.

Before v2.13 ``pytcl.gravity.normal_gravity`` applied a truncated
second-order height series (0.02-0.07 mGal off at 10 km, 11-15 mGal at
100 km, 824-907 mGal at 400 km), and ``pytcl.navigation.normal_gravity``
was a second implementation that also dropped the -2 f sin^2(lat) term and
the h^2 term (-17.5 mGal at 45 degrees and 10 km, -127 mGal at the pole and
30 km). There is now one implementation.
"""

import mpmath as mp
import numpy as np
import pytest

import pytcl.navigation as navigation
from pytcl.gravity import gravity_wgs84, normal_gravity
from pytcl.navigation.ins import gravity_ned

mp.mp.dps = 40
_A = mp.mpf(6378137)
_F = 1 / mp.mpf("298.257223563")
_GM = mp.mpf("3.986004418e14")
_W = mp.mpf("7.292115e-5")
_B = _A * (1 - _F)
_E = mp.sqrt(_A * _A - _B * _B)
_E2 = 2 * _F - _F * _F


def _q(u):
    return ((1 + 3 * u * u / _E**2) * mp.atan(_E / u) - 3 * u / _E) / 2


_Q0 = _q(_B)


def _potential(p, z):
    s = p * p + z * z - _E * _E
    u = mp.sqrt((s + mp.sqrt(s * s + 4 * _E * _E * z * z)) / 2)
    sin_beta = z / u
    return (
        _GM / _E * mp.atan(_E / u)
        + _W * _W * _A * _A / 2 * _q(u) / _Q0 * (sin_beta**2 - mp.mpf(1) / 3)
        + _W * _W / 2 * p * p
    )


def _oracle(lat_deg, h):
    """(north, down) components of normal gravity at geodetic (lat, h)."""
    lat = mp.radians(lat_deg)
    h = mp.mpf(h)
    n = _A / mp.sqrt(1 - _E2 * mp.sin(lat) ** 2)
    p = (n + h) * mp.cos(lat)
    z = (n * (1 - _E2) + h) * mp.sin(lat)
    d = mp.mpf("1e-12")
    gp = (_potential(p + d, z) - _potential(p - d, z)) / (2 * d)
    gz = (_potential(p, z + d) - _potential(p, z - d)) / (2 * d)
    north = -mp.sin(lat) * gp + mp.cos(lat) * gz
    down = -(mp.cos(lat) * gp + mp.sin(lat) * gz)
    return float(north), float(down)


_TOL = 5000 * np.finfo(float).eps * 9.84

LATITUDES = [0.0, 30.0, 45.0, 89.0]
HEIGHTS = [0.0, 1e3, 1e4, 3e4, 1e5, 4e5, 1e6]


@pytest.mark.parametrize("lat_deg", LATITUDES)
@pytest.mark.parametrize("h", HEIGHTS)
def test_magnitude_matches_the_potential_gradient(lat_deg, h):
    """Measured within 2.2e-12 m/s^2 (1000 eps * |g|, worst at 89 degrees);
    the bound is 5000 eps * |g| (1.1e-11) so other platforms' rounding of
    the ellipsoidal-harmonic coordinates fits."""
    north, down = _oracle(lat_deg, h)
    got = normal_gravity(np.radians(lat_deg), h)
    assert got == pytest.approx(np.hypot(north, down), abs=_TOL)


@pytest.mark.parametrize("lat_deg", LATITUDES)
@pytest.mark.parametrize("h", [0.0, 1e4, 1e6])
def test_gravity_wgs84_components(lat_deg, h):
    north, down = _oracle(lat_deg, h)
    result = gravity_wgs84(np.radians(lat_deg), 0.3, h)
    assert result.g_north == pytest.approx(north, abs=_TOL)
    assert result.g_down == pytest.approx(down, abs=_TOL)
    assert result.g_east == 0.0


def test_ins_uses_the_same_normal_gravity():
    """One source of truth: the INS name is the gravity module's function,
    and gravity_ned carries its exact components."""
    assert navigation.normal_gravity is normal_gravity
    north, down = _oracle(45.0, 1e4)
    np.testing.assert_allclose(
        gravity_ned(np.radians(45.0), 1e4), [north, 0.0, down], rtol=0, atol=_TOL
    )


def test_vectorized_input_matches_scalar_calls():
    lats = np.radians([0.0, 45.0, 89.0])
    heights = np.array([0.0, 1e4, 4e5])
    expected = [normal_gravity(la, h) for la, h in zip(lats, heights, strict=True)]
    np.testing.assert_allclose(normal_gravity(lats, heights), expected, rtol=1e-15)
