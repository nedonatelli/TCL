"""
Tests for the EGM (Earth Gravitational Model) geoid-height evaluation.

Needs ``EGM2008.cof`` and ``Zeta-to-N_to2160_egm2008`` in the data directory
(NGA's EGM2008 distribution, or the export in
``scripts/matlab_capture/capture_egm_geoid.m``); skips without them.

REFERENCE: GeographicLib's EGM2008 geoid heights, which come from NGA's own
grids and so carry NGA's definition: zero-degree term -0.41 m and the
zeta-to-N correction. ``geoid_height`` with ``use_nga_approx=True`` uses
the same zero-degree term and matches them to under 5e-5 m at every point,
the Antarctic one on 3.7 km of ice included. With the zero-degree term
computed from ``W0`` (the default) it is 1.9 to 3.9 mm lower.
"""

import numpy as np
import pytest

from pytcl.core.exceptions import DependencyError
from pytcl.gravity.egm import geoid_height, geoid_heights

_data_skip = (FileNotFoundError, DependencyError)

# Geoid height N (m) above WGS84 at (geodetic latitude deg, east longitude
# deg), N from the EGM2008 "egm2008-1-height" column of GeographicLib's
# GeoidHeights.dat (https://sourceforge.net/projects/geographiclib/files/testdata/).
# GeographicLib states its EGM2008 grids come from NGA's binary gridded files
# (https://geographiclib.sourceforge.io/C++/doc/geoid.html); the rows are
# transcribed from the copy in PyGeodesy 26.10.26 test/testGeoids.py. The
# first four are open ocean, the next three land at 0.9-1.2 km, the last
# Antarctic ice at 3735 m.
CASES = [
    (79.695484, 88.805571, 0.749472),
    (-15.244804, 168.747961, 65.108852),
    (43.377784, 229.448418, -29.55705),
    (69.016564, 344.078885, 60.69041),
    (-19.379357, 15.85511, 24.888926),
    (-16.074554, 21.79547, 9.741516),
    (-11.256389, 286.249745, 30.058864),
    (-76.981466, 34.17016, 12.63629),
]

# Measured: under 5e-5 m with NGA's zero-degree term; 1.9-3.9 mm below the
# reference with the W0-derived one.
_NGA_TOLERANCE_M = 1e-4
_W0_OFFSET_M = (1.5e-3, 4.5e-3)

# EGM2008 degree-2 zonal in the tide-free system (the published C-bar(2,0) of
# EGM2008_to2190_TideFree). The reference N is tide-free.
_C20_TIDE_FREE = -0.484165143790815e-3


@pytest.fixture(scope="module")
def egm2008():
    from pytcl.gravity.egm import load_egm_coefficients

    try:
        coefficients = load_egm_coefficients("EGM2008")
    except _data_skip as exc:
        pytest.skip(f"EGM2008 coefficients unavailable: {exc}")
    if abs(coefficients.C[2, 0] - _C20_TIDE_FREE) > 1e-11:
        pytest.skip(
            "installed EGM2008 coefficients are not the tide-free set "
            f"(C20 = {coefficients.C[2, 0]!r}); reference heights are tide-free"
        )
    return coefficients


def _geoid(*args, **kwargs):
    try:
        return geoid_height(*args, **kwargs)
    except _data_skip as exc:
        pytest.skip(f"Zeta-to-N coefficients unavailable: {exc}")


class TestGeoidHeightAgainstNGA:
    """geoid_height against NGA's published EGM2008 geoid heights."""

    @pytest.mark.parametrize("lat_deg,lon_deg,n_ref", CASES)
    def test_nga_zero_degree_term(self, egm2008, lat_deg, lon_deg, n_ref):
        h = _geoid(
            np.radians(lat_deg),
            np.radians(lon_deg),
            coefficients=egm2008,
            use_nga_approx=True,
        )
        assert abs(h - n_ref) < _NGA_TOLERANCE_M

    @pytest.mark.parametrize("lat_deg,lon_deg,n_ref", CASES)
    def test_w0_zero_degree_term(self, egm2008, lat_deg, lon_deg, n_ref):
        h = _geoid(np.radians(lat_deg), np.radians(lon_deg), coefficients=egm2008)
        assert _W0_OFFSET_M[0] < n_ref - h < _W0_OFFSET_M[1]

    def test_geoid_heights_array_matches_nga(self, egm2008):
        lats = np.radians([p[0] for p in CASES])
        lons = np.radians([p[1] for p in CASES])
        expected = np.array([p[2] for p in CASES])
        try:
            heights = geoid_heights(
                lats, lons, coefficients=egm2008, use_nga_approx=True
            )
        except _data_skip as exc:
            pytest.skip(f"Zeta-to-N coefficients unavailable: {exc}")
        assert np.all(np.abs(heights - expected) < _NGA_TOLERANCE_M)

    def test_longitude_periodicity(self, egm2008):
        lat = np.radians(45.0)
        h1 = _geoid(lat, 0.0, coefficients=egm2008)
        h2 = _geoid(lat, 2.0 * np.pi, coefficients=egm2008)

        assert h1 == pytest.approx(h2, rel=1e-6, abs=0)

    def test_north_pole_independent_of_longitude(self, egm2008):
        h0 = _geoid(np.pi / 2, 0.0, coefficients=egm2008)
        h1 = _geoid(np.pi / 2, np.radians(137.0), coefficients=egm2008)

        assert h0 == pytest.approx(h1, rel=1e-6, abs=0)
