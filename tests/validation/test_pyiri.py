"""pytcl.atmosphere.pyiri against PyIRI 0.1.7 and IRI-2020.

``pyiri_0.1.7_parameters.csv`` is PyIRI run with the port's two corrections
applied to it (scripts/capture_pyiri_parameters.py), so the port must
reproduce every value to rounding. ``iri2020_iricore_1.9.0.csv`` is the
independent cross-check whose ratios the docstring tabulates.
"""

from pathlib import Path

import numpy as np
import pytest

from pytcl.atmosphere.pyiri import pyiri_parameters

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "iri"

# Error relative to each field's largest magnitude in a case. Measured
# 2.5e-14 at most (F1 B_bot, Es fo), on macOS arm64 numpy 2.x.
SCALED_RTOL = 1e-13

LAYERS = {
    "F2": ("f2", {"Nm": "nm", "fo": "fo", "M3000": "m3000", "hm": "hm"}),
    "F1": ("f1", {"Nm": "nm", "fo": "fo", "P": "p", "hm": "hm", "B_bot": "b_bot"}),
    "E": ("e", {"Nm": "nm", "fo": "fo", "hm": "hm", "B_bot": "b_bot"}),
    "Es": ("es", {"Nm": "nm", "fo": "fo", "hm": "hm", "B_top": "b_top"}),
}
LAYERS["F2"][1].update({"B_top": "b_top", "B_bot": "b_bot"})
LAYERS["E"][1].update(
    {
        "B_top": "b_top",
        "solzen": "solar_zenith",
        "solzen_eff": "solar_zenith_effective",
    }
)
LAYERS["Es"][1]["B_bot"] = "b_bot"
ANGLES = {"solzen", "solzen_eff"}


def _cases():
    data = np.genfromtxt(
        FIXTURES / "pyiri_0.1.7_parameters.csv", delimiter=",", names=True
    )
    for case in np.unique(data["case"]):
        rows = data[data["case"] == case]
        uts = np.unique(rows["ut"])
        first = rows["ut"] == uts[0]
        yield int(case), rows, uts, rows["lat"][first], rows["lon"][first]


CASES = list(_cases())


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"case{c[0]}")
def case(request):
    _, rows, uts, lats, lons = request.param
    params = pyiri_parameters(
        int(rows["year"][0]),
        int(rows["month"][0]),
        int(rows["day"][0]),
        uts,
        np.radians(lats),
        np.radians(lons),
        float(rows["f107"][0]),
        "ursi" if rows["ursi"][0] else "ccir",
    )
    return rows, uts.size, lats.size, params


@pytest.mark.parametrize(
    "column",
    [f"{layer}_{key}" for layer, (_, keys) in LAYERS.items() for key in keys],
)
def test_layer_values_match_pyiri(case, column):
    rows, n_t, n_g, params = case
    layer, key = column.split("_", 1)
    attr, keys = LAYERS[layer]
    got = getattr(getattr(params, attr), keys[key])
    if key in ANGLES:
        got = np.degrees(got)
    expected = rows[column].reshape(n_t, n_g)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    finite = ~np.isnan(expected)
    scale = np.max(np.abs(expected[finite]))
    assert np.max(np.abs(got[finite] - expected[finite])) <= SCALED_RTOL * scale


def test_subsolar_point_and_magnetic_terms_match_pyiri(case):
    rows, n_t, n_g, params = case
    np.testing.assert_allclose(
        np.degrees(params.subsolar_longitude), rows["sun_lon"][::n_g], rtol=1e-14
    )
    np.testing.assert_allclose(
        np.degrees(params.subsolar_latitude), rows["sun_lat"][::n_g], rtol=1e-14
    )
    for attr, column in [
        ("inclination", "inc"),
        ("modip", "modip"),
        ("magnetic_dip_latitude", "mag_dip_lat"),
    ]:
        np.testing.assert_allclose(
            np.degrees(getattr(params, attr)), rows[column][:n_g], rtol=1e-14
        )


def _iri2020_ratios():
    data = np.genfromtxt(
        FIXTURES / "iri2020_iricore_1.9.0.csv", delimiter=",", names=True
    )
    ratios = {"fof2_mhz": [], "hmf2_km": [], "foe_mhz": []}
    for month, f107 in [(6, 150.0), (12, 150.0), (6, 70.0)]:
        rows = data[(data["month"] == month) & (data["f107"] == f107)]
        uts = np.unique(rows["ut_hours"])
        lats = np.unique(rows["lat_deg"])
        p = pyiri_parameters(
            2020, month, 15, uts, np.radians(lats), np.zeros(lats.size), f107
        )
        model = {"fof2_mhz": p.f2.fo, "hmf2_km": p.f2.hm, "foe_mhz": p.e.fo}
        for row in rows:
            it = np.searchsorted(uts, row["ut_hours"])
            ig = np.searchsorted(lats, row["lat_deg"])
            for key in ratios:
                ratios[key].append(model[key][it, ig] / row[key])
    return {key: np.array(v) for key, v in ratios.items()}


def test_iri2020_ratios_match_the_docstring_table():
    ratios = _iri2020_ratios()
    documented = {
        "fof2_mhz": ((0.9997, 1.0000, 1.0008), 5e-5),
        "hmf2_km": ((0.960, 0.994, 1.020), 5e-4),
        "foe_mhz": ((0.958, 1.137, 1.99), 5e-3),
    }
    for key, (table, half_unit) in documented.items():
        r = ratios[key]
        assert r.size == 60
        measured = (r.min(), np.median(r), r.max())
        assert measured == pytest.approx(table, abs=half_unit), key


def test_fof1_does_not_depend_on_other_requested_points():
    """PyIRI scaled foF1 by the grid's maximum F1 weight: at this point it
    gives 4.73 MHz alone and 4.41 MHz beside a sunlit neighbor."""
    alone = pyiri_parameters(
        2020, 6, 15, [16.0], np.radians([55.0]), np.radians([0.0]), 150.0
    )
    shared = pyiri_parameters(
        2020,
        6,
        15,
        [16.0],
        np.radians([55.0, 20.0]),
        np.radians([0.0, -60.0]),
        150.0,
    )
    assert alone.f1.fo[0, 0] == shared.f1.fo[0, 0]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"ut": [25.0]}, "ut must be"),
        ({"ut": [-0.5]}, "ut must be"),
        ({"longitude": [0.0, 1.0]}, "same size"),
        ({"fof2_coefficients": "iri"}, "fof2_coefficients"),
        ({"day": 31, "month": 6}, "day is out of range"),
    ],
)
def test_invalid_inputs_raise(kwargs, message):
    args = dict(
        year=2020,
        month=6,
        day=15,
        ut=[12.0],
        latitude=[0.5],
        longitude=[0.0],
        f107=150.0,
    )
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        pyiri_parameters(**args)
