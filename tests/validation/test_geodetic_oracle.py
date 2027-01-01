"""Oracle tests for ``ecef2geodetic`` (v2.12.0 Task 3.5; v2.13 Tier 1b).

The oracle solves ``p = (N + h) cos(lat)``, ``z = (N (1 - e2) + h) sin(lat)``
by 2-D Newton in mpmath at 40 digits. Measured on 20000 seeded points per
band. This file samples 2000 points per band to stay fast, but the
tolerances are 1.5x the 20000-point maxima below.

Maximum error, latitude (rad) / altitude (m), 20000 points per band:

    band       direct            iterative         fukushima
    surface    3.0e-16 / 3.2e-09  5.0e-14 / 2.8e-07  3.8e-16 / 2.7e-09
    leo        3.0e-16 / 2.7e-09  2.4e-14 / 1.5e-07  3.6e-16 / 3.2e-09
    geo        2.9e-16 / 1.7e-08  2.6e-15 / 8.8e-08  3.2e-16 / 2.1e-08
    interior   2.9e-16 / 3.6e-09  3.0e-14 / 2.0e-08  3.6e-16 / 2.7e-09

Near the Earth's center ``direct`` and ``iterative`` fail on their own
(v2.12.0, forward residual over 309 directions: ``direct`` NaN or up to
3.5e159 m wrong within 1.00 e2 a, ``iterative`` above 1 mm out to
7.35 e2 a on WGS84 and 10.5 e2 a at f = 1/50, up to 42501 m), so since
v2.13 they hand every point within 10 e2 a (``direct``) or 30 e2 a
(``iterative``) of the center to ``fukushima``; v2.12.0 only warned. In the
interior band that takes ``iterative`` from 6.1 m to 2.0e-8 m.

``fukushima`` is a port of MATLAB ``Cart2Ellipse`` algorithm 2. Its forward
residual (distance between the input and the point rebuilt from the result,
mpmath at 40 digits) over the same 309 directions at 70 radii from
1e-300 m to 60 e2 a: at most 2.6e-9 m on WGS84, 4.9e-9 m at f = 1/50 and
3.6e-9 m on a sphere. MATLAB's own code returns ``alt = -b`` (2.1e4 m
wrong on WGS84) in the equatorial plane where its step divides 0 by 0;
the port uses the exact ``lat = 0``, ``alt = p - a`` there.
"""

import warnings
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

from pytcl.coordinate_systems import ecef2geodetic, geodetic2ecef
from pytcl.core.constants import WGS84
from pytcl.core.exceptions import MethodError
from pytcl.navigation.geodesy import SPHERE
from tests.validation._v2111 import shipped_module

mp.mp.dps = 40
_A = mp.mpf(float(WGS84.a))
_F = mp.mpf(float(WGS84.f))
_E2 = 2 * _F - _F * _F

BANDS = {
    "surface": (-10e3, 100e3),
    "leo": (100e3, 2000e3),
    "geo": (35_000e3, 36_000e3),
    "interior": (-6.3e6, -1e6),
}
N_POINTS = 2000
LAT_TOL = {"direct": 4.5e-16, "fukushima": 5.7e-16}
H_TOL = {
    "direct": {"surface": 4.8e-9, "leo": 4.1e-9, "geo": 2.6e-8, "interior": 8e-9},
    "fukushima": {"surface": 6.6e-9, "leo": 6.3e-9, "geo": 3.2e-8, "interior": 8e-9},
}


def _geodetic_mp(x, y, z, lat0, h0):
    p = mp.sqrt(mp.mpf(x) ** 2 + mp.mpf(y) ** 2)
    z = mp.mpf(z)
    lat, h = mp.mpf(lat0), mp.mpf(h0)
    for _ in range(30):
        s, c = mp.sin(lat), mp.cos(lat)
        n = _A / mp.sqrt(1 - _E2 * s * s)
        dn = n**3 * _E2 * s * c / _A**2
        f1 = (n + h) * c - p
        f2 = (n * (1 - _E2) + h) * s - z
        j11, j12 = dn * c - (n + h) * s, c
        j21, j22 = dn * (1 - _E2) * s + (n * (1 - _E2) + h) * c, s
        det = j11 * j22 - j12 * j21
        dl = (f1 * j22 - j12 * f2) / det
        dh = (j11 * f2 - j21 * f1) / det
        lat -= dl
        h -= dh
        if abs(dl) < mp.mpf(10) ** -35 and abs(dh) < mp.mpf(10) ** -30:
            break
    return lat, h


def _max_errors(method, band):
    rng = np.random.default_rng(0)
    lo, hi = BANDS[band]
    lat = np.arcsin(rng.uniform(-1, 1, N_POINTS))
    lon = rng.uniform(-np.pi, np.pi, N_POINTS)
    h = rng.uniform(lo, hi, N_POINTS)
    ecef = np.array(
        [geodetic2ecef(a, b, c) for a, b, c in zip(lat, lon, h, strict=True)]
    ).T
    lat_out, _, h_out = ecef2geodetic(ecef, method=method)
    lat_err = h_err = 0.0
    for i in range(N_POINTS):
        ml, mh = _geodetic_mp(ecef[0, i], ecef[1, i], ecef[2, i], lat[i], h[i])
        lat_err = max(lat_err, float(abs(mp.mpf(float(lat_out[i])) - ml)))
        h_err = max(h_err, float(abs(mp.mpf(float(h_out[i])) - mh)))
    return lat_err, h_err


@pytest.mark.independent_oracle
@pytest.mark.parametrize("method", ["direct", "fukushima"])
@pytest.mark.parametrize("band", BANDS)
def test_matches_the_oracle(method, band):
    """Reference: 40-digit mpmath Newton solve; inputs: 2000 seeded points per band (surface, LEO, GEO, interior)."""
    lat_err, h_err = _max_errors(method, band)
    assert lat_err <= LAT_TOL[method]
    assert h_err <= H_TOL[method][band]


@pytest.mark.independent_oracle
def test_iterative_is_accurate_deep_inside():
    """v2.12.0: off by up to 6.1 m in this band; its points near the center
    now go to fukushima (2.0e-8 m worst on 20000 points).

    Reference: 40-digit mpmath Newton solve; inputs: the interior band near the Earth's center.
    """
    _, h_err = _max_errors("iterative", "interior")
    assert h_err <= 3e-8


def test_direct_handles_origin_inside_an_array(recwarn):
    ecef = np.array([[0.0, 0.0, 0.0], [6378137.0, 0.0, 0.0]]).T
    lat, lon, h = ecef2geodetic(ecef, method="direct")
    assert lat[0] == pytest.approx(np.pi / 2, rel=1e-15, abs=0)
    assert lon[0] == 0.0
    assert h[0] == pytest.approx(-WGS84.b, rel=1e-15, abs=0)
    assert lat[1] == 0.0 and h[1] == pytest.approx(0.0, abs=1e-9)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_origin_matches_between_methods():
    origin = np.zeros(3)
    assert ecef2geodetic(origin, method="direct") == ecef2geodetic(origin)


@pytest.mark.parametrize("method", ["Direct", "ITERATIVE", "closed", "iterativ", ""])
def test_method_is_case_sensitive(method):
    with pytest.raises(MethodError, match="'iterative', 'direct' or 'fukushima'"):
        ecef2geodetic(np.array([7e6, 0.0, 0.0]), method=method)


_E2A = (2 * WGS84.f - WGS84.f**2) * WGS84.a
R = {"direct": 10.0 * _E2A, "iterative": 30.0 * _E2A}
METHODS = ["iterative", "direct"]


def _shipped():
    return shipped_module("pytcl/coordinate_systems/conversions/geodetic.py")


def _no_warning(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return ecef2geodetic(*args, **kwargs)


@pytest.mark.independent_oracle
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scale", [0.99, 0.5, 1e-3])
@pytest.mark.parametrize("axis", [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.6, -0.48, 0.64)])
def test_rows_inside_the_radius_use_fukushima(method, scale, axis):
    """Reference: 40-digit mpmath forward residual; inputs: points inside the fukushima hand-off radius."""
    point = scale * R[method] * np.array(axis)
    got = _no_warning(point, method=method)
    assert got == ecef2geodetic(point, method="fukushima")
    assert _residual(point, got) < 1e-8


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("axis", [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.6, -0.48, 0.64)])
def test_rows_just_outside_the_radius_do_not_warn_and_match_v2_11_1(method, axis):
    point = 1.01 * R[method] * np.array(axis)
    got = _no_warning(point, method=method)
    want = _shipped().ecef2geodetic(point, method=method)
    assert tuple(float(v).hex() for v in got) == tuple(float(v).hex() for v in want)


@pytest.mark.parametrize("method", METHODS)
def test_every_row_outside_the_radius_is_bit_identical_to_v2_11_1(method):
    rng = np.random.default_rng(7)
    lat = np.arcsin(rng.uniform(-1, 1, 500))
    lon = rng.uniform(-np.pi, np.pi, 500)
    r = np.exp(rng.uniform(np.log(R[method]), np.log(4.2e7), 500))
    ecef = np.array(
        [r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)]
    )
    shipped = _shipped().ecef2geodetic
    for layout in (ecef, ecef.T, ecef[:, 0].copy()):
        got = _no_warning(layout, method=method)
        want = shipped(layout, method=method)
        for g, w in zip(got, want, strict=True):
            assert np.array_equal(g, w)


@pytest.mark.parametrize("method", [*METHODS, "fukushima"])
@pytest.mark.parametrize(
    "point", [(3e5, 2e5, 4e5), (1.0, 2.0, 3.0), (SPHERE.a, 0.0, 0.0)]
)
def test_sphere_never_warns_and_is_accurate(method, point):
    lat, lon, h = _no_warning(np.array(point), SPHERE.a, SPHERE.f, method=method)
    x, y, z = point
    r = np.sqrt(x**2 + y**2 + z**2)
    assert lat == pytest.approx(np.arcsin(z / r), rel=0, abs=1e-15)
    assert lon == pytest.approx(np.arctan2(y, x), rel=0, abs=1e-15)
    assert h == pytest.approx(r - SPHERE.a, rel=0, abs=2e-8)


@pytest.mark.parametrize("method", METHODS)
def test_radius_scales_with_the_ellipsoid(method):
    a, f = 1.0, WGS84.f
    point = np.array([0.05, 0.0, 0.01])
    inside = _no_warning(point, a, f, method=method)
    assert inside == ecef2geodetic(point, a, f, method="fukushima")
    surface = np.array([1.0, 0.0, 0.0])
    assert _no_warning(surface, a, f, method=method) == (
        _shipped().ecef2geodetic(surface, a, f, method=method)
    )


@pytest.mark.parametrize("method", [*METHODS, "fukushima"])
def test_exact_origin_does_not_warn(method):
    lat, lon, h = _no_warning(np.zeros(3), method=method)
    assert (lat, lon) == (np.pi / 2, 0.0)
    assert h == pytest.approx(-WGS84.b, rel=1e-15, abs=0)


@pytest.mark.parametrize("method", METHODS)
def test_mixed_array_surface_rows_are_unchanged(method):
    surface = np.array(
        [geodetic2ecef(0.3, 0.4, 100.0), geodetic2ecef(-0.9, 2.0, 5e5)]
    ).T
    alone = ecef2geodetic(surface, method=method)
    mixed = np.column_stack(
        [surface[:, 0], [1e5, 2e5, 1e5], np.zeros(3), surface[:, 1]]
    )
    out = _no_warning(mixed, method=method)
    inside = ecef2geodetic(mixed[:, 1], method="fukushima")
    assert (out[0][1], out[2][1]) == (inside[0], inside[2])
    # 'iterative' stops when every row has converged, so its rows are coupled
    # (as in v2.11.1): the altitude moves by up to 5e-6 m, not bitwise.
    tol = 0.0 if method == "direct" else 1e-5
    for got, want in zip(out, alone, strict=True):
        assert abs(got[0] - want[0]) <= tol and abs(got[3] - want[1]) <= tol


def _residual(point, geodetic, a=WGS84.a, f=WGS84.f):
    """Distance between ``point`` and the point rebuilt from ``geodetic``,
    in 40-digit arithmetic."""
    lat, lon, h = (mp.mpf(float(v)) for v in geodetic)
    a, f = mp.mpf(a), mp.mpf(f)
    e2 = 2 * f - f * f
    n = a / mp.sqrt(1 - e2 * mp.sin(lat) ** 2)
    rebuilt = (
        (n + h) * mp.cos(lat) * mp.cos(lon),
        (n + h) * mp.cos(lat) * mp.sin(lon),
        (n * (1 - e2) + h) * mp.sin(lat),
    )
    return float(
        mp.sqrt(
            sum(
                (r - mp.mpf(float(c))) ** 2 for r, c in zip(rebuilt, point, strict=True)
            )
        )
    )


def _directions():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(60, 3))
    axes = [[1, 0, 0], [0, 0, 1], [0, 0, -1], [1, 0, 1e-12], [1, 1, 0], [1, 0, -1e-300]]
    d = np.vstack([d, axes])
    return d / np.linalg.norm(d, axis=1)[:, None]


@pytest.mark.independent_oracle
@pytest.mark.parametrize(
    ("a", "f"), [(WGS84.a, WGS84.f), (WGS84.a, 1 / 50), (SPHERE.a, SPHERE.f)]
)
def test_fukushima_forward_residual_from_the_center_out(a, f):
    """Every radius from 1e-300 m to 60 e2 a (1.5 a on a sphere), in 66
    directions: within 2e-8 m (measured over 309 directions: 2.6e-9 m on
    WGS84, 4.9e-9 m at f = 1/50, 3.6e-9 m on the sphere).

    Reference: 40-digit mpmath forward map; inputs: radii from 1e-300 m to 60 e2 a in 66 directions.
    """
    e2a = (2 * f - f * f) * a or a / 40
    radii = np.concatenate(
        [np.geomspace(1e-300, 1e-3, 6), np.geomspace(1e-3, 60 * e2a, 14)]
    )
    worst = 0.0
    for r in radii:
        pts = r * _directions()
        lat, lon, h = ecef2geodetic(pts.T, a, f, method="fukushima")
        for k, pt in enumerate(pts):
            worst = max(worst, _residual(pt, (lat[k], lon[k], h[k]), a, f))
    assert worst < 2e-8


@pytest.mark.independent_oracle
@pytest.mark.parametrize(
    "point",
    [(1e-300, 0.0, 0.0), (1e-100, 1e-100, 0.0), (30191.81391213, 30191.81391213, 0.0)],
)
def test_fukushima_equatorial_plane_is_exact(point):
    """MATLAB's Cart2Ellipse returns alt = -b at these points (its step
    divides 0 by 0 and it takes them for z-axis points), 2.1e4 m wrong.

    Reference: the exact equatorial solution lat = 0, alt = p - a; inputs: equatorial-plane points where MATLAB divides 0 by 0.
    """
    lat, _, h = ecef2geodetic(np.array(point), method="fukushima")
    assert lat == 0.0
    assert h == np.hypot(point[0], point[1]) - WGS84.a


@pytest.mark.matlab_validated
class TestFukushimaMatlabFixtures:
    """REFERENCE: MATLAB Cart2Ellipse algorithm 2 at commit a9acd8f
    (scripts/matlab_capture/capture_cart2ellipse.m). 182 of 270 rows are
    bit-identical. The rest differ where MATLAB stops on an exact repeat of
    S and the port on a 1e-12 relative step, and where MATLAB's altitude
    uses A from before its last step (measured: 1.7e-15 rad, 1.5e-8 m)."""

    FIXTURE = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "matlab"
        / "cart2ellipse_fukushima.csv"
    )

    def test_matches_matlab(self):
        data = np.loadtxt(self.FIXTURE, delimiter=",")
        for f in np.unique(data[:, 0]):
            rows = data[data[:, 0] == f]
            lat, lon, h = ecef2geodetic(rows[:, 1:4].T, WGS84.a, f, method="fukushima")
            np.testing.assert_allclose(lat, rows[:, 4], rtol=0, atol=1e-14)
            np.testing.assert_allclose(lon, rows[:, 5], rtol=0, atol=4e-16)
            np.testing.assert_allclose(h, rows[:, 6], rtol=0, atol=3e-8)


@pytest.mark.independent_oracle
def test_fukushima_settles_inside_the_evolute():
    """This point cycled 4 ulp wide under a 4-ulp stopping rule and ran all
    500 steps on macOS (not on Linux, so CI's coverage never saw it). Its
    root is the negative-S one, a valid solution inside the evolute.

    Reference: 40-digit mpmath forward residual; inputs: a point inside the evolute where the iteration cycled.
    """
    point = np.array([13652.03339893, 0.0, 10580.85886523])
    got = ecef2geodetic(point, method="fukushima")
    assert _residual(point, got) < 1e-8
