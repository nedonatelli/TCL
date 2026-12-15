"""simple_iri against PyIRI 0.1.7: the disagreement its docstring states.

simple_iri is an invented closed-form fit, not an IRI evaluation, and
MATLAB TCL has no IRI to port. These tests pin the ratios the docstring
quotes (simple_iri / PyIRI over the 60 fixture points), so the
documentation cannot drift from the code. They record a known error;
they do not accept it as correct.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from pytcl.atmosphere.ionosphere import simple_iri

FIXTURE = Path(__file__).parent.parent / "fixtures" / "iri" / "pyiri_0.1.7_ccir.csv"


@pytest.fixture(scope="module")
def ratios():
    rows = np.loadtxt(FIXTURE, delimiter=",", skiprows=1)
    out = []
    for lat, lon, hour, month, f107, fof2, hmf2, vtec in rows:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = simple_iri(
                np.radians(lat),
                np.radians(lon),
                300e3,
                hour,
                month=int(month),
                solar_flux=f107,
            )
        out.append([state.f_peak / fof2, state.h_peak / hmf2, state.tec / vtec])
    return np.array(out)


@pytest.mark.parametrize(
    ("column", "documented"),
    [
        (0, (0.58, 1.08, 2.78)),
        (1, (0.60, 1.02, 1.33)),
        (2, (0.51, 1.71, 12.4)),
    ],
    ids=["foF2", "hmF2", "TEC"],
)
def test_documented_ratio_to_pyiri(ratios, column, documented):
    r = ratios[:, column]
    measured = (r.min(), np.median(r), r.max())
    assert measured == pytest.approx(documented, abs=0.01)


def test_worst_tec_point_is_the_documented_one(ratios):
    rows = np.loadtxt(FIXTURE, delimiter=",", skiprows=1)
    lat, _, hour, month, f107, _, _, vtec = rows[np.argmax(ratios[:, 2])]
    assert (lat, hour, month, f107) == (-60.0, 20.0, 6.0, 70.0)
    assert vtec == pytest.approx(0.95, abs=0.005)
