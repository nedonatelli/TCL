"""MATLAB TCL comparison for the JPL DE440 ephemeris.

Fixtures from ``scripts/matlab_capture/capture_jpl_ephem.m`` (R2026a,
matlab-tcl a9acd8f): MATLAB's ``readJPLEphem`` on JPL's raw binary DE440t
file, pytcl's ``DEEphemeris`` on NAIF's ``de440.bsp``, the same ephemeris.
Positions agree to 4.5e-16 relative and velocities to 1.6e-15. Both take a two-part TDB date: before v2.14
``DEEphemeris`` took a single float, which near the present resolves about
40 microseconds, and the fractional epoch here was 0.56 m off for Mercury.

The kernel is a prerequisite, as in ``tests/unit/test_ephemerides.py``;
without it in ``~/.jplephem`` these tests skip rather than download it.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.astronomical.ephemerides import DEEphemeris

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"
_DE440_PATH = Path.home() / ".jplephem" / "de440.bsp"

AU_M = 149597870700.0
# Measured at most 4.5e-16 relative on positions (1.2e-5 m inside Jupiter,
# 8e-4 m, a rounding step, at Neptune).
POSITION_RTOL = 2e-15
# Measured at most 1.6e-15 relative.
VELOCITY_RTOL = 8e-15

PLANETS = {1: "mercury", 2: "venus", 3: "earth", 4: "mars", 5: "jupiter", 8: "neptune"}


@lru_cache(maxsize=None)
def _load():
    cases = {}
    for line in (FIXTURE_DIR / "jpl_ephem.csv").read_text().splitlines():
        parts = line.split(",")
        rows, cols = int(parts[2]), int(parts[3])
        cases[parts[0]] = np.array([float(v) for v in parts[4:]]).reshape(rows, cols)
    return cases


@lru_cache(maxsize=None)
def _ephemeris():
    pytest.importorskip("jplephem")
    if not _DE440_PATH.exists():
        pytest.skip("de440.bsp not cached in ~/.jplephem; not downloading it")
    return DEEphemeris("DE440")


PAIRS = sorted(k for k in _load() if k.startswith("obj"))
assert len(PAIRS) == 10


def _pytcl(eph, obj, ctr, jd, jd2):
    if ctr == 12 and obj in PLANETS:
        return eph.planet_position(PLANETS[obj], jd, jd2=jd2)
    if (obj, ctr) == (11, 12):
        return eph.sun_position(jd, jd2=jd2)
    if (obj, ctr) == (10, 12):
        return eph.moon_position(jd, jd2=jd2)
    if (obj, ctr) == (10, 3):
        return eph.moon_position(jd, frame="earth_centered", jd2=jd2)
    if (obj, ctr) == (13, 12):
        return eph.barycenter_position("earth_moon_barycenter", jd, jd2)
    raise KeyError((obj, ctr))


@pytest.mark.parametrize("pair", PAIRS)
def test_position_and_velocity(pair):
    eph = _ephemeris()
    obj, ctr = (int(v) for v in pair[3:].split("_ctr"))
    pv = _load()[pair]
    for j, (jd, jd2) in enumerate(_load()["epochs"]):
        position, velocity = _pytcl(eph, obj, ctr, jd, jd2)
        err = np.linalg.norm(position - pv[:3, j])
        assert err <= POSITION_RTOL * np.linalg.norm(pv[:3, j])
        np.testing.assert_allclose(velocity, pv[3:, j], rtol=VELOCITY_RTOL, atol=0)


def test_single_float_date_loses_resolution():
    """Summing the fractional epoch into one float moves Mercury by about
    half a meter; the two-part call does not."""
    eph = _ephemeris()
    jd, jd2 = _load()["epochs"][4]
    assert jd2 != 0
    want = _load()["obj1_ctr12"][:3, 4]
    one_part, _ = eph.planet_position("mercury", jd + jd2)
    two_part, _ = eph.planet_position("mercury", jd, jd2=jd2)
    assert np.linalg.norm(one_part - want) * AU_M > 0.1
    assert np.linalg.norm(two_part - want) <= POSITION_RTOL * np.linalg.norm(want)
