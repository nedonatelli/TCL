"""MATLAB TCL comparison for the two-part time-scale conversions.

Fixtures from ``scripts/matlab_capture/capture_time_scales.m`` (R2026a,
matlab-tcl a9acd8f, MEX files compiled from the in-tree SOFA sources). Both
sides run SOFA, so most conversions are bit-identical. The exception is the
topocentric part of TT <-> TDB, where MATLAB counts UT1 from noon (#321).
"""

import math
import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pytest

erfa = pytest.importorskip("erfa")

from pytcl.astronomical.time_scales import (  # noqa: E402
    besselian_epoch2tdb,
    cal2utc,
    gps2tai,
    gps2utc,
    jul_date2jul_epoch,
    jul_epoch2jul_date,
    tai2gps,
    tai2tt,
    tai2utc,
    tcb2tdb,
    tcg2tt,
    tdb2besselian_epoch,
    tdb2tcb,
    tdb2tt,
    tt2tai,
    tt2tcg,
    tt2tdb,
    tt2utc,
    utc2gps,
    utc2tai,
    utc2tt,
)

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Measured 3.4e-14 s: MATLAB's TT2TDB evaluates TDB - TT a second time at
# its TDB estimate; pytcl evaluates it once, at TT.
GEOCENTRIC_TDB_TOL_S = 2e-13
# Measured 0 to 1.2e-12 s between MATLAB - pytcl and the effect of counting
# UT1 from noon, which pytcl does not (#321).
NOON_EFFECT_TOL_S = 1e-11

# A dropped capture case must fail here, not shrink the parametrization.
_EXPECTED_CASES = {
    "time_utc_chain.csv": 14,
    "time_tai_tt_gps.csv": 7,
    "time_relativistic.csv": 49,
    "time_epochs.csv": 17,
    "time_cal2utc.csv": 8,
}


@cache
def _load(name):
    out = {}
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        case, key, nrow, ncol, *vals = line.split(",")
        arr = np.array([float(v) for v in vals], dtype=np.float64)
        out.setdefault(case, {})[key] = arr.reshape(int(nrow), int(ncol))
    data = list(out.items())
    assert len(data) == _EXPECTED_CASES[name], (
        f"{name}: {len(data)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return data


def _ids(name):
    return [case for case, _ in _load(name)]


def _pair(arr):
    return float(arr[0, 0]), float(arr[0, 1])


def _seconds(a, b):
    return ((a[0] - b[0]) + (a[1] - b[1])) * 86400.0


def _clock(row):
    """MATLAB's TIRS clock position (m) as SOFA's (east lon, u km, v km)."""
    if row.size == 0:
        return None
    x, y, z = row.ravel()
    return math.atan2(y, x), math.hypot(x, y) / 1000.0, z / 1000.0


class TestUTCChain:
    @pytest.mark.parametrize(
        "case", _load("time_utc_chain.csv"), ids=_ids("time_utc_chain.csv")
    )
    def test_bit_identical(self, case):
        _, c = case
        utc = _pair(c["utc"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", erfa.ErfaWarning)
            assert utc2tai(*utc) == _pair(c["tai"])
            assert utc2tt(*utc) == _pair(c["tt"])
            assert utc2gps(*utc) == _pair(c["gps"])
            assert tai2utc(*_pair(c["tai"])) == _pair(c["utc_from_tai"])
            assert tt2utc(*_pair(c["tt"])) == _pair(c["utc_from_tt"])
            assert gps2utc(*_pair(c["gps"])) == _pair(c["utc_from_gps"])

    @pytest.mark.parametrize(
        "case", _load("time_utc_chain.csv"), ids=_ids("time_utc_chain.csv")
    )
    def test_warns_where_matlab_warns(self, case):
        _, c = case
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            utc2tai(*_pair(c["utc"]))
        warned = any(issubclass(w.category, erfa.ErfaWarning) for w in caught)
        assert warned == bool(c["warned"].item())

    def test_dubious_years_are_captured(self):
        assert sum(c["warned"].item() for _, c in _load("time_utc_chain.csv")) == 2

    def test_leap_second_day(self):
        # 2016-12-31 has 86401 s: 86400.5 s into it is inside the leap
        # second, which still maps to a distinct TAI instant.
        cases = dict(_load("time_utc_chain.csv"))
        inside = cases["utc2"]
        assert _pair(inside["utc"]) == (2457753.5, 86400.5 / 86401)
        assert _seconds(_pair(inside["tai"]), (2457753.5, 0.0)) == pytest.approx(
            86400.5 + 36.0, rel=0, abs=1e-5
        )


class TestTAITTGPS:
    @pytest.mark.parametrize(
        "case", _load("time_tai_tt_gps.csv"), ids=_ids("time_tai_tt_gps.csv")
    )
    def test_bit_identical(self, case):
        _, c = case
        jd = _pair(c["tai"])
        assert tai2tt(*jd) == _pair(c["tt"])
        assert tt2tai(*jd) == _pair(c["tai_from_tt_input"])
        assert tai2gps(*jd) == _pair(c["gps"])
        assert gps2tai(*jd) == _pair(c["tai_from_gps_input"])


_REL = _load("time_relativistic.csv")


class TestRelativistic:
    @pytest.mark.parametrize(
        "case",
        [c for c in _REL if "tcg" in c[1]],
        ids=[n for n, c in _REL if "tcg" in c],
    )
    def test_tcg_tcb_bit_identical(self, case):
        _, c = case
        jd = _pair(c["jul"])
        assert tt2tcg(*jd) == _pair(c["tcg"])
        assert tcg2tt(*jd) == _pair(c["tt_from_tcg_input"])
        assert tdb2tcb(*jd) == _pair(c["tcb"])
        assert tcb2tdb(*jd) == _pair(c["tdb_from_tcb_input"])

    @pytest.mark.parametrize(
        "case",
        [c for c in _REL if "tdb" in c[1] and c[1]["clock"].size == 0],
        ids=[n for n, c in _REL if "tdb" in c and c["clock"].size == 0],
    )
    def test_geocentric_tdb(self, case):
        _, c = case
        jd = _pair(c["jul"])
        dt = c["deltaT"].item()
        got = tt2tdb(*jd, dt)
        assert abs(_seconds(got, _pair(c["tdb"]))) <= GEOCENTRIC_TDB_TOL_S
        got = tdb2tt(*jd, dt)
        assert abs(_seconds(got, _pair(c["tt_from_tdb_input"]))) <= (
            GEOCENTRIC_TDB_TOL_S
        )

    @pytest.mark.independent_oracle
    @pytest.mark.parametrize(
        "case",
        [c for c in _REL if "tdb" in c[1] and c[1]["clock"].size],
        ids=[n for n, c in _REL if "tdb" in c and c["clock"].size],
    )
    def test_topocentric_tdb_differs_only_by_noon_based_ut1(self, case):
        # #321: MATLAB's UT1 fraction is frac(JD), counted from noon; SOFA's
        # is from midnight. MATLAB - pytcl must be exactly that effect.
        """Reference: pyerfa dtdb; inputs: a clock location, noon- versus midnight-based UT1."""
        _, c = case
        jd = _pair(c["jul"])
        dt = c["deltaT"].item()
        loc = _clock(c["clock"])
        ut1 = ((jd[0] - 0.5) + jd[1] - dt / 86400.0) % 1.0
        ut1_noon = (ut1 + 0.5) % 1.0
        effect = erfa.dtdb(*jd, ut1_noon, *loc) - erfa.dtdb(*jd, ut1, *loc)
        assert abs(effect) > 1e-8
        diff = _seconds(_pair(c["tdb"]), tt2tdb(*jd, dt, loc))
        assert diff == pytest.approx(effect, rel=0, abs=NOON_EFFECT_TOL_S)
        diff = _seconds(_pair(c["tt_from_tdb_input"]), tdb2tt(*jd, dt, loc))
        assert diff == pytest.approx(-effect, rel=0, abs=NOON_EFFECT_TOL_S)

    def test_topocentric_tdb_does_not_depend_on_the_split(self):
        loc = (math.atan2(-4.7255e6, -1.2662e6), 4892.2e-3 * 1000, 4.0805e3)
        reference = tt2tdb(2451545.0, 0.0, 69.184, loc)
        for split in [(2451544.5, 0.5), (0.0, 2451545.0), (2400000.5, 51544.5)]:
            got = tt2tdb(*split, 69.184, loc)
            assert abs(_seconds(got, reference)) < 1e-9


_EPOCHS = _load("time_epochs.csv")


class TestEpochs:
    @pytest.mark.parametrize(
        "case",
        [c for c in _EPOCHS if c[0].startswith("bes")],
        ids=[n for n, _ in _EPOCHS if n.startswith("bes")],
    )
    def test_besselian_epoch2tdb(self, case):
        # Bit-identical on macOS; on Linux (CI) pyerfa's epb2jd, the one
        # multiply-add 15019.81352 + (epb - 1900) * DTY, came out one ulp
        # off in 3 of 6 cases, as a compiler fuses it or not.
        _, c = case
        got = besselian_epoch2tdb(c["epoch"].item())
        want = _pair(c["tdb"])
        assert got[0] == want[0]
        assert abs(got[1] - want[1]) <= 2 * math.ulp(want[1])

    @pytest.mark.parametrize(
        "case",
        [c for c in _EPOCHS if c[0].startswith("jep")],
        ids=[n for n, _ in _EPOCHS if n.startswith("jep")],
    )
    def test_jul_epoch2jul_date(self, case):
        _, c = case
        assert jul_epoch2jul_date(c["epoch"].item()) == _pair(c["jul"])

    @pytest.mark.parametrize(
        "case",
        [c for c in _EPOCHS if c[0].startswith("dat")],
        ids=[n for n, _ in _EPOCHS if n.startswith("dat")],
    )
    def test_date_to_epochs(self, case):
        _, c = case
        jd = _pair(c["jul"])
        assert tdb2besselian_epoch(*jd) == c["bessel"].item()
        assert jul_date2jul_epoch(*jd) == c["julian"].item()


@pytest.mark.parametrize(
    "case", _load("time_cal2utc.csv"), ids=_ids("time_cal2utc.csv")
)
def test_cal2utc_bit_identical(case):
    _, c = case
    year, month, day, hour, minute, second = c["cal"].ravel()
    assert cal2utc(year, month, day, hour, minute, second) == _pair(c["utc"])
