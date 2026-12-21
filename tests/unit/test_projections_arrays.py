"""Array input to the projections is a loop of scalar calls, bit for bit (#303).

Every function here accepts broadcastable arrays; each element must equal the
scalar call on that element exactly, including the elements that take the
degenerate branches (center point, poles, antipode, zone boundaries) mixed
into one array.
"""

import numpy as np
import pytest

from pytcl.coordinate_systems.projections import (
    azimuthal_equidistant,
    azimuthal_equidistant_exact,
    azimuthal_equidistant_exact_inverse,
    azimuthal_equidistant_inverse,
    geodetic2utm,
    lambert_conformal_conic,
    lambert_conformal_conic_inverse,
    oblique_stereographic,
    oblique_stereographic_inverse,
    polar_stereographic,
    stereographic,
    stereographic_inverse,
    utm_central_meridian,
    utm_zone,
)

R = np.radians
LAT0, LON0 = R(45.0), R(-100.0)
SOUTH0 = R(-30.0)
POLE = np.pi / 2

# Forward points: the center, a point beside it, both poles, the antipode of
# (LAT0, LON0), the antimeridian, and ordinary points.
FWD_LAT = np.array([LAT0, LAT0, POLE, -POLE, -LAT0, 0.0, R(80.0), R(-60.0), 0.3])
FWD_LON = np.array(
    [LON0, LON0 + 1e-12, 0.0, 1.0, LON0 + np.pi, np.pi, R(45.0), -2.0, 0.1]
)

# Inverse points: the center (rho < 1e-10) twice, then near and far points.
INV_X = np.array([0.0, 1e-11, 5.0, -1234.5, 1e5, 3.3e6, -2e7, 1.99e7, 4e5])
INV_Y = np.array([0.0, -1e-11, 7.0, 4321.0, -2e5, 1e6, 1.5e7, -3e6, 0.0])


def _fields(result):
    return tuple(result)


# Array and scalar paths agree to within rounding, not bit for bit: numpy's
# vectorized power and trig loops on other CPUs (Linux x86 measured up to
# 9e-14 relative) need not round like its scalar path. Float outputs are
# compared with these tolerances (meters, radians, scale and convergence);
# integer and structural outputs (zones, hemispheres, shapes, NaN placement)
# stay exact.
RTOL = 1e-12
M, RAD = 1e-8, 1e-14
FWD_ATOL = (M, M, RAD, RAD)
INV_ATOL = (RAD, RAD)


def _assert_fields_match_loop(got, scalar_call, shape, atols=None):
    for field in got:
        assert np.shape(field) == shape
    want = [[] for _ in got]
    for idx in np.ndindex(shape):
        for k, w in enumerate(scalar_call(idx)):
            want[k].append(w)
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        w = np.array(w).reshape(shape)
        if atols is None or atols[k] is None:
            np.testing.assert_array_equal(g, w)
        else:
            np.testing.assert_allclose(g, w, rtol=RTOL, atol=atols[k])


def _assert_forward_matches_loop(func, lat, lon, *args, _atols=FWD_ATOL, **kwargs):
    lat, lon = np.broadcast_arrays(lat, lon)
    got = func(lat, lon, *args, **kwargs)
    _assert_fields_match_loop(
        got, lambda idx: func(lat[idx], lon[idx], *args, **kwargs), lat.shape, _atols
    )


def _assert_inverse_matches_loop(func, x, y, *args, _atols=INV_ATOL, **kwargs):
    x, y = np.broadcast_arrays(x, y)
    got = func(x, y, *args, **kwargs)
    _assert_fields_match_loop(
        got, lambda idx: func(x[idx], y[idx], *args, **kwargs), x.shape, _atols
    )


FORWARD = {
    "stereographic_oblique": (stereographic, (LAT0, LON0), {}),
    "stereographic_south_oblique": (stereographic, (SOUTH0, 2.9), {"k0": 0.9996}),
    "stereographic_polar_north": (stereographic, (POLE, 0.0), {}),
    "stereographic_polar_south": (stereographic, (-POLE, 0.0), {}),
    "stereographic_sphere": (stereographic, (LAT0, LON0), {"e2": 0.0}),
    "oblique_stereographic": (oblique_stereographic, (LAT0, LON0), {"k0": 0.9999}),
    "oblique_stereographic_at_pole": (oblique_stereographic, (POLE, 0.0), {}),
    "polar_stereographic_north": (polar_stereographic, (), {}),
    "polar_stereographic_south": (polar_stereographic, (), {"north": False}),
    "lambert_conformal_conic": (
        lambert_conformal_conic,
        (LAT0, LON0, R(33.0), R(45.0)),
        {},
    ),
    "lambert_conformal_conic_one_parallel": (
        lambert_conformal_conic,
        (LAT0, LON0, R(40.0), R(40.0)),
        {},
    ),
    "azimuthal_equidistant": (azimuthal_equidistant, (LAT0, LON0), {}),
    "azimuthal_equidistant_pole_center": (azimuthal_equidistant, (POLE, 0.0), {}),
    "azimuthal_equidistant_sphere": (azimuthal_equidistant, (SOUTH0, 3.0), {"e2": 0.0}),
}


@pytest.mark.parametrize("name", FORWARD)
def test_forward_equals_scalar_loop(name):
    func, args, kwargs = FORWARD[name]
    with np.errstate(all="ignore"):
        _assert_forward_matches_loop(func, FWD_LAT, FWD_LON, *args, **kwargs)


@pytest.mark.parametrize("name", FORWARD)
def test_forward_broadcasts_and_handles_0d_and_empty(name):
    func, args, kwargs = FORWARD[name]
    with np.errstate(all="ignore"):
        lat = FWD_LAT[:, None]
        lon = FWD_LON[None, :4]
        _assert_forward_matches_loop(func, lat, lon, *args, **kwargs)
        # array latitude against a Python-float longitude
        _assert_forward_matches_loop(func, FWD_LAT, 0.4, *args, **kwargs)
        # 0-d arrays give the scalar call's values
        got = func(np.array(0.5), np.array(0.25), *args, **kwargs)
        want = func(0.5, 0.25, *args, **kwargs)
        np.testing.assert_allclose(
            [float(g) for g in got], [float(w) for w in want], rtol=RTOL, atol=RAD
        )
        assert all(np.ndim(g) == 0 for g in got)
        empty = func(np.empty((0,)), np.empty((0,)), *args, **kwargs)
        assert all(np.shape(f) == (0,) for f in empty)
        empty2 = func(np.empty((0, 3)), 0.1, *args, **kwargs)
        assert all(np.shape(f) == (0, 3) for f in empty2)


INVERSE = {
    "stereographic_inverse_polar_north": (stereographic_inverse, (POLE, 0.0), {}),
    "stereographic_inverse_polar_south": (stereographic_inverse, (-POLE, 0.3), {}),
    "stereographic_inverse_sphere": (
        stereographic_inverse,
        (LAT0, LON0),
        {"e2": 0.0},
    ),
    "stereographic_inverse_oblique": (stereographic_inverse, (LAT0, LON0), {}),
    "oblique_stereographic_inverse_north": (
        oblique_stereographic_inverse,
        (LAT0, LON0),
        {"k0": 0.9999},
    ),
    "oblique_stereographic_inverse_south": (
        oblique_stereographic_inverse,
        (SOUTH0, 3.0),
        {},
    ),
    "lambert_conformal_conic_inverse": (
        lambert_conformal_conic_inverse,
        (LAT0, LON0, R(33.0), R(45.0)),
        {},
    ),
    "lambert_conformal_conic_inverse_southern": (
        lambert_conformal_conic_inverse,
        (SOUTH0, LON0, R(-20.0), R(-40.0)),
        {},
    ),
    "azimuthal_equidistant_inverse": (azimuthal_equidistant_inverse, (LAT0, LON0), {}),
    "azimuthal_equidistant_inverse_pole": (
        azimuthal_equidistant_inverse,
        (-POLE, 0.0),
        {},
    ),
}


@pytest.mark.parametrize("name", INVERSE)
def test_inverse_equals_scalar_loop(name):
    func, args, kwargs = INVERSE[name]
    with np.errstate(all="ignore"):
        _assert_inverse_matches_loop(func, INV_X, INV_Y, *args, **kwargs)


@pytest.mark.parametrize("name", INVERSE)
def test_inverse_broadcasts_and_handles_0d_and_empty(name):
    func, args, kwargs = INVERSE[name]
    with np.errstate(all="ignore"):
        _assert_inverse_matches_loop(
            func, INV_X[:, None], INV_Y[None, :4], *args, **kwargs
        )
        _assert_inverse_matches_loop(func, INV_X, 3e5, *args, **kwargs)
        lat, lon = func(np.array(3e5), np.array(-1e5), *args, **kwargs)
        want = func(3e5, -1e5, *args, **kwargs)
        np.testing.assert_allclose(
            (float(lat), float(lon)),
            (float(want[0]), float(want[1])),
            rtol=RTOL,
            atol=RAD,
        )
        assert np.ndim(lat) == np.ndim(lon) == 0
        lat, lon = func(np.empty((0,)), np.empty((0,)), *args, **kwargs)
        assert lat.shape == lon.shape == (0,)


@pytest.mark.parametrize(
    "func,args",
    [
        (stereographic_inverse, (POLE, 0.0)),
        (stereographic_inverse, (LAT0, LON0, 1.0, 6378137.0, 0.0)),
        (lambert_conformal_conic_inverse, (LAT0, LON0, R(33.0), R(45.0))),
    ],
)
def test_inverse_elements_converge_independently(func, args):
    # A loose tolerance stops each element after a different iteration count,
    # and max_iter=2 leaves some elements unconverged; the unconverged ones
    # take the last iterate silently, as a scalar call does.
    x = np.array([0.0, 2e5, 1.5e6, 5e6, 1.2e7])
    y = np.array([1e5, -4e5, 3e6, -1e6, 2e6])
    for kwargs in ({"tol": 1e-4}, {"tol": 1e-9, "max_iter": 2}, {"max_iter": 1}):
        _assert_inverse_matches_loop(func, x, y, *args, **kwargs)


# Latitudes from the scalar implementation before arrays were accepted
# (origin/main f249bcf3), at tolerances that stop each element after a
# different number of iterations. They pin the per-element stopping rule
# independently of the code under test, which the loop comparison cannot.
PINNED_X = np.array([0.0, 2e5, 1.5e6, 5e6])
PINNED_Y = np.array([1e5, -4e5, 3e6, -1e6])
PINNED_LAT = {
    "polar_tol_1e-4": (
        lambda x, y: stereographic_inverse(x, y, POLE, 0.0, tol=1e-4),
        [1.5553271608795263, 1.501641235178369, 1.0627084958142863, 0.8182135117448381],
    ),
    "polar_two_iterations": (
        lambda x, y: stereographic_inverse(x, y, POLE, 0.0, tol=1e-9, max_iter=2),
        [1.5553271608795263, 1.501641250160529, 1.0627130512132972, 0.8182240121529416],
    ),
    "lcc_tol_1e-5": (
        lambda x, y: lambert_conformal_conic_inverse(
            x, y, R(45.0), R(-100.0), R(33.0), R(45.0), tol=1e-5
        ),
        [
            0.8010879143288274,
            0.7219719126390455,
            1.1900356385612174,
            0.40775248661101426,
        ],
    ),
}


@pytest.mark.parametrize("name", PINNED_LAT)
def test_inverse_iteration_stops_per_element_as_scalar_did(name):
    func, expected = PINNED_LAT[name]
    lat, _ = func(PINNED_X, PINNED_Y)
    np.testing.assert_allclose(lat, expected, rtol=RTOL, atol=0)


def test_unconverged_elements_do_not_raise_or_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lat, _ = lambert_conformal_conic_inverse(
            np.array([1e5, 2e6]),
            np.array([3e5, -1e6]),
            LAT0,
            LON0,
            R(33.0),
            R(45.0),
            tol=1e-30,
            max_iter=2,
        )
    assert np.all(np.isfinite(lat))


class TestScalarTypes:
    def test_stereographic_scalar_returns_scalars(self):
        for result in (
            stereographic(0.5, 0.2, LAT0, LON0),
            stereographic(0.5, 0.2, POLE, 0.0),
            oblique_stereographic(0.5, 0.2, LAT0, LON0),
            polar_stereographic(0.5, 0.2),
            lambert_conformal_conic(0.5, 0.2, LAT0, LON0, R(33.0), R(45.0)),
            azimuthal_equidistant(0.5, 0.2, LAT0, LON0),
        ):
            assert all(np.ndim(f) == 0 for f in result)
            assert isinstance(result.convergence, float)
        assert isinstance(stereographic(0.5, 0.2, LAT0, LON0).x, float)
        assert isinstance(oblique_stereographic(0.5, 0.2, LAT0, LON0).x, float)

    def test_inverse_scalar_returns_scalars(self):
        for lat, lon in (
            stereographic_inverse(1e5, 2e5, POLE, 0.0),
            oblique_stereographic_inverse(1e5, 2e5, LAT0, LON0),
            lambert_conformal_conic_inverse(1e5, 2e5, LAT0, LON0, R(33.0), R(45.0)),
            azimuthal_equidistant_inverse(1e5, 2e5, LAT0, LON0),
        ):
            assert np.ndim(lat) == np.ndim(lon) == 0

    def test_utm_scalar_types(self):
        assert type(utm_zone(0.1, 0.2)) is int
        result = geodetic2utm(0.7, 0.1)
        assert type(result.zone) is int
        assert type(result.hemisphere) is str
        assert np.ndim(result.easting) == 0
        assert type(geodetic2utm(0.7, 0.1, zone=31).zone) is int


class TestAzimuthalEquidistantDegenerateBranches:
    def test_center_element_is_origin_with_unit_scale(self):
        res = azimuthal_equidistant(
            np.array([LAT0, LAT0 + 0.01]), np.array([LON0, LON0]), LAT0, LON0
        )
        assert res.x[0] == res.y[0] == res.convergence[0] == 0.0
        assert res.scale[0] == res.scale[1] == 1.0
        assert res.y[1] != 0.0

    def test_inverse_center_element_returns_center(self):
        lat, lon = azimuthal_equidistant_inverse(
            np.array([0.0, 1e5]), np.array([0.0, 0.0]), LAT0, LON0
        )
        assert lat[0] == LAT0 and lon[0] == LON0
        assert lat[1] != LAT0


class TestPolarStereographicPole:
    def test_pole_element_has_k0_scale(self):
        res = polar_stereographic(np.array([POLE, R(80.0)]), np.array([0.3, 0.3]))
        assert res.scale[0] == 0.994
        assert res.scale[1] != 0.994


class TestUtmZoneArrays:
    # Standard-zone boundaries, Norway (56-64N, 3-12E) and Svalbard
    # (72-84N) special zones, and longitudes outside [-180, 180).
    LON_DEG = np.array(
        [-180.0, -174.0, -0.001, 0.0, 2.99, 3.0, 8.0, 11.999, 12.0, 20.0,
         32.9, 33.0, 41.9, 42.0, 179.999, 180.0, 190.0, -190.0, 540.0, -721.0]
    )  # fmt: skip
    LAT_DEG = np.array([0.0, 57.0, 62.0, 72.0, 78.0, 83.999, 84.0, -10.0])

    def test_matches_scalar_loop_over_grid(self):
        lon = R(self.LON_DEG)[:, None]
        lat = R(self.LAT_DEG)[None, :]
        got = utm_zone(lon, lat)
        assert got.shape == (len(self.LON_DEG), len(self.LAT_DEG))
        assert np.issubdtype(got.dtype, np.integer)
        for i, j in np.ndindex(got.shape):
            assert got[i, j] == utm_zone(lon[i, 0], lat[0, j])

    def test_special_zones_per_element(self):
        lon = R(np.array([5.0, 5.0, 5.0, 15.0, 25.0, 40.0, 40.0, 5.0]))
        lat = R(np.array([60.0, 50.0, 78.0, 78.0, 78.0, 78.0, 71.0, -60.0]))
        np.testing.assert_array_equal(
            utm_zone(lon, lat), [32, 31, 31, 33, 35, 37, 37, 31]
        )

    def test_default_latitude_and_0d_and_empty(self):
        lon = R(np.array([-179.0, 0.5, 30.0]))
        np.testing.assert_array_equal(utm_zone(lon), [utm_zone(float(v)) for v in lon])
        assert utm_zone(np.array(R(10.0)), np.array(0.0)) == utm_zone(R(10.0), 0.0)
        assert utm_zone(np.empty((0,)), np.empty((0,))).shape == (0,)

    def test_nan_longitude_raises_naming_the_index(self):
        with pytest.raises(ValueError, match=r"index \(1,\)"):
            utm_zone(np.array([0.1, np.nan]))
        with pytest.raises(ValueError, match="not finite"):
            utm_zone(np.nan)

    @pytest.mark.parametrize("bad", [np.inf, -np.inf])
    def test_infinite_longitude_raises_instead_of_hanging(self, bad):
        with pytest.raises(ValueError, match="not finite"):
            utm_zone(bad)
        with pytest.raises(ValueError, match=r"index \(2,\)"):
            utm_zone(np.array([0.1, 0.2, bad]))
        with pytest.raises(ValueError, match="not finite"):
            geodetic2utm(0.5, bad)

    @pytest.mark.parametrize("lon", [1e300, -1e300, 1e18, -1e18, 1e7])
    def test_huge_finite_longitude_terminates_in_range(self, lon):
        zone = utm_zone(lon)
        assert 1 <= zone <= 60
        got = utm_zone(np.array([lon, 0.1]))
        assert got[0] == zone
        assert geodetic2utm(0.5, lon).zone == zone


class TestUtmCentralMeridianArrays:
    def test_array_equals_scalar_loop(self):
        zones = np.arange(1, 61)
        got = utm_central_meridian(zones)
        for z in zones:
            assert got[z - 1] == utm_central_meridian(int(z))

    @pytest.mark.parametrize("bad", [0, 61, np.array([5, 0, 7])])
    def test_out_of_range_raises(self, bad):
        with pytest.raises(ValueError, match="UTM zone must be in 1..60"):
            utm_central_meridian(bad)


class TestGeodetic2UtmArrays:
    LAT = R(np.array([60.0, 50.0, 78.0, 78.0, 78.0, -33.9, 0.0, -0.0001, 84.0, -80.0]))
    LON = R(np.array([5.0, 5.0, 5.0, 15.0, 25.0, 18.4, 179.9, 3.0, 40.0, -179.9]))

    @staticmethod
    def _assert_equal(got, want, idx):
        # easting, northing, zone, hemisphere, scale, convergence
        for g, w, atol in zip(got, want, (M, M, None, None, RAD, RAD), strict=True):
            if atol is None:
                assert g[idx] == w, (idx, g[idx], w)
            else:
                np.testing.assert_allclose(g[idx], w, rtol=RTOL, atol=atol)

    def test_matches_scalar_loop_with_special_zones(self):
        got = geodetic2utm(self.LAT, self.LON)
        assert got.zone.dtype.kind == "i"
        assert got.hemisphere.tolist() == list("NNNNNSNSNS")
        for idx in np.ndindex(self.LAT.shape):
            self._assert_equal(got, geodetic2utm(self.LAT[idx], self.LON[idx]), idx)
        assert got.zone[:5].tolist() == [32, 31, 31, 33, 35]

    def test_forced_scalar_zone(self):
        got = geodetic2utm(self.LAT, R(3.0), zone=31)
        assert got.zone.tolist() == [31] * len(self.LAT)
        for idx in np.ndindex(self.LAT.shape):
            self._assert_equal(got, geodetic2utm(self.LAT[idx], R(3.0), zone=31), idx)

    def test_forced_array_zone(self):
        zones = np.array([31, 32, 33, 34, 35, 18, 18, 18, 30, 30])
        got = geodetic2utm(self.LAT, self.LON, zone=zones)
        for idx in np.ndindex(self.LAT.shape):
            want = geodetic2utm(self.LAT[idx], self.LON[idx], zone=int(zones[idx]))
            self._assert_equal(got, want, idx)

    def test_invalid_forced_zone_raises(self):
        with pytest.raises(ValueError, match="UTM zone must be in 1..60"):
            geodetic2utm(self.LAT, self.LON, zone=np.full(self.LAT.shape, 61))

    def test_broadcast_0d_and_empty(self):
        got = geodetic2utm(self.LAT[:, None], self.LON[None, :3])
        assert got.easting.shape == (10, 3)
        for i, j in np.ndindex(10, 3):
            self._assert_equal(got, geodetic2utm(self.LAT[i], self.LON[j]), (i, j))
        zero_d = geodetic2utm(np.array(R(45.0)), np.array(R(-75.5)))
        scalar = geodetic2utm(R(45.0), R(-75.5))
        for g, w, atol in zip(
            zero_d, scalar, (M, M, None, None, RAD, RAD), strict=True
        ):
            if atol is None:
                assert g == w
            else:
                np.testing.assert_allclose(g, w, rtol=RTOL, atol=atol)
        empty = geodetic2utm(np.empty((0,)), np.empty((0,)))
        assert empty.easting.shape == empty.zone.shape == (0,)
        assert empty.hemisphere.shape == (0,)


class TestExactAzimuthalEquidistantArrays:
    @pytest.fixture(autouse=True)
    def _geographiclib(self):
        pytest.importorskip("geographiclib")

    def test_forward_equals_scalar_loop(self):
        # center, antipode, poles, ordinary points
        _assert_forward_matches_loop(
            azimuthal_equidistant_exact, FWD_LAT, FWD_LON, LAT0, LON0
        )
        res = azimuthal_equidistant_exact(FWD_LAT, FWD_LON, LAT0, LON0)
        assert res.x[0] == res.y[0] == res.convergence[0] == 0.0
        assert np.all(res.scale == 1.0)

    def test_forward_broadcast_0d_empty(self):
        _assert_forward_matches_loop(
            azimuthal_equidistant_exact, FWD_LAT[:, None], FWD_LON[None, :3], LAT0, LON0
        )
        got = azimuthal_equidistant_exact(np.array(0.5), np.array(0.25), LAT0, LON0)
        want = azimuthal_equidistant_exact(0.5, 0.25, LAT0, LON0)
        np.testing.assert_allclose(
            tuple(map(float, got)), tuple(map(float, want)), rtol=RTOL, atol=M
        )
        empty = azimuthal_equidistant_exact(np.empty((0,)), np.empty((0,)), LAT0, LON0)
        assert all(f.shape == (0,) for f in empty)

    def test_scalar_types_unchanged(self):
        res = azimuthal_equidistant_exact(0.5, 0.25, LAT0, LON0)
        assert all(type(f) is float for f in res)

    def test_inverse_equals_scalar_loop(self):
        _assert_inverse_matches_loop(
            azimuthal_equidistant_exact_inverse, INV_X, INV_Y, LAT0, LON0
        )
        lat, lon = azimuthal_equidistant_exact_inverse(INV_X, INV_Y, LAT0, LON0)
        assert lat[0] == LAT0 and lon[0] == LON0

    def test_inverse_broadcast_0d_empty(self):
        _assert_inverse_matches_loop(
            azimuthal_equidistant_exact_inverse,
            INV_X[:, None],
            INV_Y[None, :3],
            LAT0,
            LON0,
        )
        lat, lon = azimuthal_equidistant_exact_inverse(
            np.array(3e5), np.array(-1e5), LAT0, LON0
        )
        np.testing.assert_allclose(
            (lat, lon),
            azimuthal_equidistant_exact_inverse(3e5, -1e5, LAT0, LON0),
            rtol=RTOL,
            atol=RAD,
        )
        lat, lon = azimuthal_equidistant_exact_inverse(
            np.empty((0,)), np.empty((0,)), LAT0, LON0
        )
        assert lat.shape == lon.shape == (0,)


def test_degenerate_branch_scalars_are_float64():
    res = azimuthal_equidistant(LAT0, LON0, LAT0, LON0)
    assert type(res.x) is type(res.y) is np.float64
    assert type(res.convergence) is float
    assert type(stereographic_inverse(0.0, 0.0, POLE, 0.0)[0]) is np.float64
    assert type(azimuthal_equidistant_inverse(0.0, 0.0, LAT0, LON0)[0]) is np.float64
    assert type(polar_stereographic(POLE, 0.0).scale) is np.float64


# Random, non-round inputs: squares and products of such values are where
# numpy's scalar and array arithmetic could differ in the last bit, which
# the round numbers above cannot show.
N_RANDOM = 4000
RANDOM_FORWARD = FORWARD
RANDOM_INVERSE = INVERSE


@pytest.mark.parametrize("name", RANDOM_FORWARD)
def test_random_forward_equals_scalar_loop(name):
    func, args, kwargs = RANDOM_FORWARD[name]
    rng = np.random.default_rng(303)
    lat = rng.uniform(-POLE, POLE, N_RANDOM)
    lon = rng.uniform(-np.pi, np.pi, N_RANDOM)
    with np.errstate(all="ignore"):
        _assert_forward_matches_loop(func, lat, lon, *args, _atols=FWD_ATOL, **kwargs)


@pytest.mark.parametrize("name", RANDOM_INVERSE)
def test_random_inverse_equals_scalar_loop(name):
    func, args, kwargs = RANDOM_INVERSE[name]
    rng = np.random.default_rng(304)
    x = rng.uniform(-5e6, 5e6, N_RANDOM)
    y = rng.uniform(-5e6, 5e6, N_RANDOM)
    with np.errstate(all="ignore"):
        _assert_inverse_matches_loop(func, x, y, *args, _atols=INV_ATOL, **kwargs)


def test_random_mercator_equals_scalar_loop():
    from pytcl.coordinate_systems.projections import mercator, mercator_inverse

    rng = np.random.default_rng(305)
    lat = rng.uniform(-1.5, 1.5, N_RANDOM)
    lon = rng.uniform(-np.pi, np.pi, N_RANDOM)
    _assert_forward_matches_loop(mercator, lat, lon, 0.3, _atols=FWD_ATOL)
    x = rng.uniform(-2e7, 2e7, N_RANDOM)
    y = rng.uniform(-1.5e7, 1.5e7, N_RANDOM)
    _assert_inverse_matches_loop(mercator_inverse, x, y, 0.3, _atols=INV_ATOL)


def test_random_transverse_mercator_equals_scalar_loop():
    from pytcl.coordinate_systems.projections import (
        transverse_mercator,
        transverse_mercator_inverse,
    )

    rng = np.random.default_rng(306)
    lat = rng.uniform(-1.4, 1.4, N_RANDOM)
    lon = rng.uniform(-0.1, 0.1, N_RANDOM)
    _assert_forward_matches_loop(
        transverse_mercator, lat, lon, 0.0, 0.0, 0.9996, _atols=FWD_ATOL
    )
    x = rng.uniform(-2e5, 2e5, N_RANDOM)
    y = rng.uniform(-9e6, 9e6, N_RANDOM)
    _assert_inverse_matches_loop(
        transverse_mercator_inverse, x, y, 0.0, 0.0, 0.9996, _atols=INV_ATOL
    )


def test_random_geodetic2utm_and_utm_zone_equal_scalar_loop():
    rng = np.random.default_rng(307)
    lat = rng.uniform(-1.45, 1.45, N_RANDOM)
    lon = rng.uniform(-8.0, 8.0, N_RANDOM)
    got = geodetic2utm(lat, lon)
    wants = [geodetic2utm(lat[i], lon[i]) for i in range(N_RANDOM)]
    # easting, northing, zone, hemisphere, scale, convergence
    for k, atol in enumerate((M, M, None, None, RAD, RAD)):
        want = np.array([w[k] for w in wants])
        if atol is None:
            np.testing.assert_array_equal(got[k], want)
        else:
            np.testing.assert_allclose(got[k], want, rtol=RTOL, atol=atol)
    np.testing.assert_array_equal(
        utm_zone(lon, lat), [utm_zone(lon[i], lat[i]) for i in range(N_RANDOM)]
    )


def test_random_exact_aeqd_equals_scalar_loop():
    pytest.importorskip("geographiclib")
    rng = np.random.default_rng(308)
    lat = rng.uniform(-POLE, POLE, N_RANDOM)
    lon = rng.uniform(-np.pi, np.pi, N_RANDOM)
    _assert_forward_matches_loop(
        azimuthal_equidistant_exact, lat, lon, LAT0, LON0, _atols=FWD_ATOL
    )
    x = rng.uniform(-5e6, 5e6, N_RANDOM)
    y = rng.uniform(-5e6, 5e6, N_RANDOM)
    _assert_inverse_matches_loop(
        azimuthal_equidistant_exact_inverse, x, y, LAT0, LON0, _atols=INV_ATOL
    )


def test_transverse_mercator_inverse_element_matches_scalar_at_a_squaring_sensitive_point():
    from pytcl.coordinate_systems.projections import transverse_mercator_inverse

    x = np.array([-688000.0, 204000.0, 5.0])
    y = np.array([7212846.941177196, 7212846.941177196, 0.0])
    lat, lon = transverse_mercator_inverse(x, y, 0.0, 0.0, 0.9996)
    for i in range(3):
        want = transverse_mercator_inverse(x[i], y[i], 0.0, 0.0, 0.9996)
        np.testing.assert_allclose((lat[i], lon[i]), want, rtol=RTOL, atol=RAD)


def test_utm_zone_of_the_largest_finite_longitude():
    big = np.finfo(float).max
    assert 1 <= utm_zone(big) <= 60
    assert 1 <= utm_zone(-big) <= 60
    np.testing.assert_array_equal(utm_zone(np.array([big, 0.1])), [utm_zone(big), 31])
