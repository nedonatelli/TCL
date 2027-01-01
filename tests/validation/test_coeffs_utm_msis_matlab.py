"""MATLAB TCL comparison for geomagnetic coefficients, UTM zones and the
NRLMSISE-00 pressure altitude.

Fixtures from ``scripts/matlab_capture/capture_coeffs_utm_msis.m`` (R2026a,
matlab-tcl a9acd8f). The IGRF and WMM coefficients agree to within 2e-18
relative and the UTM zones exactly. Two MATLAB defects are not copied (#329):
the ``NRLMSISE00Alt4Pres`` MEX multiplies Pascals by 100 for millibars,
solving for 10,000 times the given pressure, and ignores F107 and F107A; and
``findUTMZone`` applies the Svalbard exception at 84 degrees and above,
outside UTM, where it also flags ``invalidLat``.
"""

import math
import warnings
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.atmosphere.nrlmsise00 import nrlmsise00_pressure_altitude
from pytcl.coordinate_systems.projections import utm_zone
from pytcl.core.exceptions import DependencyError
from pytcl.magnetism.emm import load_emm_coefficients
from pytcl.magnetism.igrf import create_igrf14_coefficients
from pytcl.magnetism.wmm import create_wmm2025_coefficients

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"
_data_skip = (FileNotFoundError, DependencyError)

# Measured at most 1.8e-18 relative to the largest coefficient.
COEFF_TOL = 1e-17
# Measured at most 3.0e-15 relative (number densities).
MSIS_RTOL = 2e-14


@cache
def _load(name):
    cases = defaultdict(dict)
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        parts = line.split(",")
        cases[parts[0]][parts[1]] = np.array([float(v) for v in parts[4:]])
    return dict(cases)


def _cases(name, prefix, expected):
    found = sorted(
        (k for k in _load(name) if k.rstrip("0123456789") == prefix),
        key=lambda k: int(k[len(prefix) :]),
    )
    assert len(found) == expected
    return found


def _cluster_order(g, n_max):
    """Flatten an (n, m) table into MATLAB's ClusterSet order, n then m."""
    return np.array([g[n, m] for n in range(n_max + 1) for m in range(n + 1)])


def _at_year(coeffs, year, n_max_sv=None):
    dt = year - coeffs.epoch
    g = coeffs.g.copy()
    h = coeffs.h.copy()
    sv = g.shape[0] if n_max_sv is None else n_max_sv + 1
    g[:sv, :sv] += dt * coeffs.g_dot[:sv, :sv]
    h[:sv, :sv] += dt * coeffs.h_dot[:sv, :sv]
    return g, h


def _assert_coefficients(case, g, h, n_max):
    scale = np.max(np.abs(case["C"]))
    keep = (case["idx"].astype(int) - 1) if "idx" in case else slice(None)
    c_got = 1e-9 * _cluster_order(g, n_max)[keep]
    s_got = 1e-9 * _cluster_order(h, n_max)[keep]
    assert np.max(np.abs(c_got - case["C"])) <= COEFF_TOL * scale
    assert np.max(np.abs(s_got - case["S"])) <= COEFF_TOL * scale


@pytest.mark.parametrize("case", _cases("magnetic_coeffs.csv", "igrf", 10))
def test_igrf14_coefficients(case):
    c = _load("magnetic_coeffs.csv")[case]
    year = float(c["year"][0])
    with warnings.catch_warnings():
        # 1895 and 2031 are outside the published window; pytcl warns there
        # (MATLAB warns before 1900 only) and extrapolates the same way.
        warnings.simplefilter("ignore")
        coeffs = create_igrf14_coefficients(year)
    g, h = _at_year(coeffs, year)
    _assert_coefficients(c, g, h, coeffs.n_max)


@pytest.mark.parametrize("case", _cases("magnetic_coeffs.csv", "wmm", 3))
def test_wmm2025_coefficients(case):
    c = _load("magnetic_coeffs.csv")[case]
    coeffs = create_wmm2025_coefficients()
    g, h = _at_year(coeffs, float(c["year"][0]))
    _assert_coefficients(c, g, h, coeffs.n_max)


@pytest.mark.parametrize("case", _cases("magnetic_coeffs.csv", "wmmhr", 2))
def test_wmmhr2025_coefficients(case):
    """Secular variation through degree 15, as MATLAB's file supplies."""
    try:
        coeffs = load_emm_coefficients("WMMHR2025")
    except _data_skip as exc:
        pytest.skip(f"data file unavailable: {exc}")
    c = _load("magnetic_coeffs.csv")[case]
    g, h = _at_year(coeffs, float(c["year"][0]), coeffs.n_max_sv)
    _assert_coefficients(c, g, h, coeffs.n_max)


UTM = _cases("utm_zone.csv", "utm", 30)


@pytest.mark.parametrize("case", UTM)
def test_utm_zone(case):
    c = _load("utm_zone.csv")[case]
    lat, lon = c["latLon"]
    if math.degrees(lat) >= 84:
        pytest.skip("outside UTM; see test_utm_zone_above_84_degrees_diverges")
    zone = utm_zone(lon, lat)
    assert zone == int(c["zone"][0])
    flipped = int(c["zoneFlip"][0])
    assert abs(flipped) == zone
    assert (flipped < 0) == (lat < 0)


@pytest.mark.independent_oracle
def test_utm_zone_above_84_degrees_diverges():
    """MATLAB flags these invalidLat yet applies the Svalbard exception;
    pytcl's band X is 72 <= lat < 84 as in the standard.

    Reference: the UTM standard's band X (72 <= lat < 84); inputs: latitudes of 84 deg and above.
    """
    rows = [_load("utm_zone.csv")[k] for k in UTM]
    high = [r for r in rows if math.degrees(r["latLon"][0]) >= 84]
    assert len(high) == 2
    for r in high:
        lat, lon = r["latLon"]
        assert r["invalidLat"][0] == 1.0
        assert int(r["zone"][0]) == 33
        assert utm_zone(lon, lat) == 32


MSIS = _cases("nrlmsise_alt4pres.csv", "msis", 5)


@pytest.mark.parametrize("case", MSIS)
def test_pressure_altitude_on_matlab_effective_inputs(case):
    """MATLAB's MEX passes Pa * 100 to ghp7 as millibars, i.e. 1e4 times the
    pressure, and leaves F107 and F107A at 150. Given those inputs pytcl
    reproduces it, including where ghp7 does not converge (pytcl warns)."""
    c = _load("nrlmsise_alt4pres.csv")[case]
    day, second, pressure, lat, lon, ap, _, _ = c["in"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        altitude, _, t, d = nrlmsise00_pressure_altitude(
            int(day), second, pressure * 1e4, [lat, lon], ap=ap, f107=150, f107a=150
        )
    assert altitude == pytest.approx(c["altitude"][0], rel=MSIS_RTOL, abs=0)
    np.testing.assert_allclose(t, c["t"], rtol=MSIS_RTOL, atol=0)
    np.testing.assert_allclose(d, c["d"], rtol=MSIS_RTOL, atol=0)


@pytest.mark.independent_oracle
def test_pressure_altitude_diverges_at_sea_level():
    """At 101325 Pa MATLAB returns -24986 m (ghp7 fed 1.01325e7 mbar); pytcl
    puts sea-level pressure within a few hundred meters of the surface.

    Reference: the physical bound that sea-level pressure lies near the surface (loose); inputs: 101325 Pa.
    """
    c = _load("nrlmsise_alt4pres.csv")["msis1"]
    day, second, pressure, lat, lon, ap, f107, f107a = c["in"]
    assert pressure == 101325.0
    assert c["altitude"][0] < -20e3
    altitude, _, _, _ = nrlmsise00_pressure_altitude(
        int(day), second, pressure, [lat, lon], ap=ap, f107=f107, f107a=f107a
    )
    assert abs(altitude) < 500.0
