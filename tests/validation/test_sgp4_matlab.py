"""MATLAB TCL comparison for SGP4/SDP4 propagation.

Fixtures from ``scripts/matlab_capture/capture_sgp4.m`` (R2026a, matlab-tcl
a9acd8f; ``propagateOrbitSGP4`` MEX built from the in-tree Vallado SGP4.cpp
with ``opsMode=1``, ``gravityModel=0``, pytcl's improved mode on WGS-72).

Two MATLAB defects are not copied (#331):

- ``propagateOrbitSGP4.cpp`` passes ``0`` as ``xbstar`` and the BSTAR drag
  term as ``xnddot`` (an unused argument) to ``sgp4init``, so MATLAB never
  applies drag. pytcl does, and matches the reference ``sgp4`` package; with
  BSTAR set to zero it matches MATLAB to 1.3e-14 relative on every orbit.
- ``TLE2SGP4OrbEls`` returns the element epoch in TT, which the deep-space
  terms then use, while TLE epochs are UTC. With the UTC epoch MATLAB and
  pytcl agree to rounding; with its TT epoch MATLAB moves deep-space orbits
  by up to 300 m after three days.
"""

from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.astronomical.sgp4 import sgp4_propagate
from pytcl.astronomical.tle import is_deep_space, parse_tle

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

TLES = {
    "iss": (
        "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9997",
        "2 25544  51.6400 247.4627 0006703 130.5360 325.0288 15.49815350479003",
    ),
    "lowPerigee": (
        "1 99001U 24001A   24001.50000000  .00050000  00000-0  50000-3 0  9991",
        "2 99001  65.0000 100.0000 0120000  90.0000 270.0000 15.90000000    10",
    ),
    "geo": (
        "1 25872U 99046A   24001.50000000 -.00000098  00000-0  00000-0 0  9992",
        "2 25872   0.0182 254.6431 0002269 195.0731 178.1197  1.00270298 88927",
    ),
    "molniya": (
        "1 25485U 98054A   24001.50000000  .00000200  00000-0  00000-0 0  9994",
        "2 25485  63.1706 156.0074 7148063 264.9797  15.4390  2.00612394185378",
    ),
    "gps": (
        "1 24876U 97035A   24001.50000000 -.00000029  00000-0  00000-0 0  9995",
        "2 24876  55.5460 106.1477 0102184  54.6647 306.4059  2.00565165194155",
    ),
    "lowInclination": (
        "1 25485U 98054A   24001.50000000  .00000200  00000-0  00000-0 0  9994",
        "2 25485   3.5000 156.0074 0050000 264.9797  15.4390  2.50000000185379",
    ),
    "retrograde": (
        "1 25485U 98054A   24001.50000000  .00000200  00000-0  00000-0 0  9994",
        "2 25485 145.0000 156.0074 0500000 264.9797  15.4390  3.50000000185372",
    ),
    "vallado11801": (
        "1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
        "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
    ),
}

# Measured at most 1.3e-14 relative (vallado11801, iss) on position and
# velocity.
STATE_RTOL = 6e-14


@cache
def _load():
    cases = defaultdict(dict)
    for line in (FIXTURE_DIR / "sgp4.csv").read_text().splitlines():
        parts = line.split(",")
        rows, cols = int(parts[2]), int(parts[3])
        values = np.array([float(v) for v in parts[4:]]).reshape(rows, cols)
        cases[parts[0]][parts[1]] = values
    return dict(cases)


assert sorted(_load()) == sorted(TLES)


def _states(tle, dt_seconds):
    """6xN TEME states in m and m/s, as MATLAB returns them."""
    out = []
    for dt in dt_seconds:
        s = sgp4_propagate(tle, dt / 60.0)
        out.append(np.concatenate([np.asarray(s.r), np.asarray(s.v)]) * 1e3)
    return np.array(out).T


def _assert_states(got, want):
    for j in range(want.shape[1]):
        for part in (slice(0, 3), slice(3, 6)):
            err = np.linalg.norm(got[part, j] - want[part, j])
            assert err <= STATE_RTOL * np.linalg.norm(want[part, j])


@pytest.mark.parametrize("name", sorted(TLES))
def test_matches_matlab_without_drag(name):
    """MATLAB's MEX drops BSTAR, so compare with pytcl's at BSTAR = 0, on
    the UTC epoch the TLE states."""
    c = _load()[name]
    assert not c["errUTC"].any()
    tle = parse_tle(*TLES[name])._replace(bstar=0.0)
    _assert_states(_states(tle, c["dt"].ravel()), c["xUTC"])


@pytest.mark.parametrize("name", sorted(TLES))
def test_elements_match_tle2sgp4orbels(name):
    tle = parse_tle(*TLES[name])
    el = _load()[name]["el"].ravel()
    got = [
        tle.eccentricity,
        tle.inclination,
        tle.arg_perigee,
        tle.raan,
        tle.mean_anomaly,
        tle.mean_motion / 60.0,
        tle.bstar,
    ]
    np.testing.assert_allclose(got, el, rtol=2e-16, atol=0)


@pytest.mark.independent_oracle
@pytest.mark.parametrize(
    "name", [n for n in sorted(TLES) if _load()[n]["el"].ravel()[6] != 0]
)
def test_drag_diverges_and_pytcl_matches_reference_sgp4(name):
    """With its BSTAR, pytcl moves away from MATLAB (which ignores drag) and
    onto the reference implementation.

    Reference: the sgp4 package (Vallado's code, UTC epoch); inputs: every captured TLE with nonzero BSTAR, near-Earth and deep-space.
    """
    api = pytest.importorskip("sgp4.api")
    c = _load()[name]
    tle = parse_tle(*TLES[name])
    got = _states(tle, c["dt"].ravel())
    sat = api.Satrec.twoline2rv(*TLES[name], api.WGS72)
    for j, dt in enumerate(c["dt"].ravel()):
        err, r, v = sat.sgp4_tsince(dt / 60.0)
        assert err == 0
        ref = np.concatenate([r, v]) * 1e3
        np.testing.assert_allclose(got[:, j], ref, rtol=0, atol=1e-6)
    far = np.linalg.norm(got[:3, -1] - c["xUTC"][:3, -1])
    assert far > 1e3


def test_tt_epoch_moves_deep_space_orbits():
    """TLE2SGP4OrbEls gives the epoch in TT; the deep-space terms read it.
    pytcl uses the TLE's UTC epoch, as Vallado's code does."""
    worst = 0.0
    for name, lines in TLES.items():
        tle = parse_tle(*lines)
        if not is_deep_space(tle):
            continue
        c = _load()[name]
        worst = max(worst, float(np.max(np.abs(c["xTT"][:3] - c["xUTC"][:3]))))
    assert worst > 100.0
