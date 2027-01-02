"""pytcl.atmosphere.pyiri against PyIRI 0.1.7 and IRI-2020.

``pyiri_0.1.7_parameters.csv`` and ``pyiri_0.1.7_profiles.csv`` are PyIRI
run with the port's two corrections applied to it
(scripts/capture_pyiri_parameters.py), so the port must reproduce every
value to rounding. ``iri2020_iricore_1.9.0.csv`` is the
independent cross-check whose ratios the docstring tabulates.
"""

from pathlib import Path

import numpy as np
import pytest

from pytcl.atmosphere.pyiri import (
    ELayer,
    F1Layer,
    F2Layer,
    PyIRIParameters,
    pyiri_density,
    pyiri_parameters,
    pyiri_vtec,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "iri"

# Error relative to each field's largest magnitude in a case. Measured
# 2.5e-14 at most (F1 B_bot, Es fo), on macOS arm64 numpy 2.x.
SCALED_RTOL = 1e-13
# Density error relative to each profile's peak, through the whole chain
# from the date: measured 8.8e-14 (the parameter error grown through exp).
PROFILE_RTOL = 3e-13
# vTEC error relative to each case's largest vTEC: measured 9.9e-15.
VTEC_RTOL = 5e-14
VTEC_ALTS = np.arange(60.0, 2001.0, 2.0)
VTEC_LIMITS = (100.0, 1000.0)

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
PROFILES = np.genfromtxt(
    FIXTURES / "pyiri_0.1.7_profiles.csv", delimiter=",", names=True
)
PROFILE_ALTS = np.array(
    [float(name[3:]) for name in PROFILES.dtype.names if name.startswith("ne_")]
)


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


@pytest.mark.independent_oracle
def test_iri2020_ratios_match_the_docstring_table():
    """Reference: IRI-2020 (iricore 1.9.0 fixture); inputs: 60 points at latitudes -60 to 60 deg, two months and two solar levels."""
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


@pytest.mark.independent_oracle
def test_fof1_does_not_depend_on_other_requested_points():
    """PyIRI scaled foF1 by the grid's maximum F1 weight: at this point it
    gives 4.73 MHz alone and 4.41 MHz beside a sunlit neighbor.

    Reference: invariance: a point's foF1 cannot depend on other requested points; inputs: 55 N alone and beside a sunlit point.
    """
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
        ({"day": 31, "month": 6}, "^day "),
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


def _profile_rows(rows, n_t, n_g):
    profile = PROFILES[PROFILES["case"] == rows["case"][0]]
    np.testing.assert_array_equal(profile["lat"], rows["lat"])
    density = np.stack([profile[f"ne_{a:g}"] for a in PROFILE_ALTS], axis=1)
    return profile, density.reshape(n_t, n_g, -1).transpose(0, 2, 1)


def test_density_matches_pyiri(case):
    rows, n_t, n_g, params = case
    _, expected = _profile_rows(rows, n_t, n_g)
    got = pyiri_density(params, PROFILE_ALTS)
    assert got.shape == (n_t, PROFILE_ALTS.size, n_g)
    peak = expected.max(axis=1, keepdims=True)
    assert np.max(np.abs(got - expected) / peak) <= PROFILE_RTOL


def test_density_from_pyiri_parameters_matches_pyiri(case):
    """The profile builder alone, fed PyIRI's own layer values: measured
    bit-identical on macOS arm64; the tolerance allows libm differences."""
    rows, n_t, n_g, params = case
    _, expected = _profile_rows(rows, n_t, n_g)

    def col(name):
        return rows[name].reshape(n_t, n_g)

    pyiri = PyIRIParameters(
        f2=F2Layer(*(col(f"F2_{k}") for k in LAYERS["F2"][1])),
        f1=F1Layer(*(col(f"F1_{k}") for k in LAYERS["F1"][1])),
        e=ELayer(*(col(f"E_{k}") for k in LAYERS["E"][1])),
        es=params.es,
        subsolar_latitude=params.subsolar_latitude,
        subsolar_longitude=params.subsolar_longitude,
        inclination=params.inclination,
        modip=params.modip,
        magnetic_dip_latitude=params.magnetic_dip_latitude,
    )
    got = pyiri_density(pyiri, PROFILE_ALTS)
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("limits", [(None, None), VTEC_LIMITS], ids=["all", "100-1000"])
def test_vtec_matches_pyiri(case, limits):
    rows, n_t, n_g, params = case
    profile, _ = _profile_rows(rows, n_t, n_g)
    column = "vtec" if limits[0] is None else "vtec_limited"
    expected = profile[column].reshape(n_t, n_g)
    got = pyiri_vtec(pyiri_density(params, VTEC_ALTS), VTEC_ALTS, *limits)
    assert np.max(np.abs(got - expected)) <= VTEC_RTOL * expected.max()


def test_iri2020_vtec_ratio_matches_the_docstring_table():
    data = np.genfromtxt(
        FIXTURES / "iri2020_iricore_1.9.0.csv", delimiter=",", names=True
    )
    ratios = []
    for month, f107 in [(6, 150.0), (12, 150.0), (6, 70.0)]:
        rows = data[(data["month"] == month) & (data["f107"] == f107)]
        uts = np.unique(rows["ut_hours"])
        lats = np.unique(rows["lat_deg"])
        p = pyiri_parameters(
            2020, month, 15, uts, np.radians(lats), np.zeros(lats.size), f107
        )
        vtec = pyiri_vtec(pyiri_density(p, VTEC_ALTS), VTEC_ALTS)
        for row in rows:
            it = np.searchsorted(uts, row["ut_hours"])
            ig = np.searchsorted(lats, row["lat_deg"])
            ratios.append(vtec[it, ig] / row["vtec_tecu"])
    r = np.array(ratios)
    assert r.size == 60
    measured = (r.min(), np.median(r), r.max())
    assert measured == pytest.approx((0.614, 0.694, 0.796), abs=5e-4)


def test_density_rejects_non_1d_altitude():
    p = pyiri_parameters(2020, 6, 15, [12.0], [0.5], [0.0], 150.0)
    with pytest.raises(ValueError, match="altitude must be 1-D"):
        pyiri_density(p, [[100.0, 200.0]])


@pytest.mark.parametrize(
    "altitude, limits, message",
    [
        ([300.0], (None, None), "strictly increasing"),
        ([300.0, 200.0, 400.0], (None, None), "strictly increasing"),
        ([100.0, 200.0], (None, None), "density must have shape"),
        ([100.0, 200.0, 300.0], (400.0, 500.0), "no altitude"),
    ],
)
def test_vtec_invalid_inputs_raise(altitude, limits, message):
    density = np.ones((1, 3, 1))
    with pytest.raises(ValueError, match=message):
        pyiri_vtec(density, altitude, *limits)
