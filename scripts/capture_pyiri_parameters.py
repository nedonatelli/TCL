"""Capture the PyIRI 0.1.7 parameter and profile fixtures.

PyIRI 0.1.7 is the reference for ``pytcl.atmosphere.pyiri``, with two
corrections applied to it here exactly as the port applies them:

- ``igrf_library.inclination`` is replaced by pytcl's IGRF inclination at
  300 km (PyIRI's Legendre derivatives are wrong for m >= 2, n >= 3);
- every grid below contains a point with cos(solar zenith) >= 2/3 in each
  monthly mean, so PyIRI's grid-maximum F1 normalization equals the cap
  the port divides by. The script asserts it.

Run from the repository root::

    uv run --no-project --with PyIRI==0.1.7 --with-editable . \
        python scripts/capture_pyiri_parameters.py \
        tests/fixtures/iri/pyiri_0.1.7_parameters.csv \
        tests/fixtures/iri/pyiri_0.1.7_profiles.csv

The profile file holds ``EDP_builder`` densities at PROFILE_ALTS and
``edp_to_vtec`` over 60-2000 km in 2 km steps, whole and limited to
VTEC_LIMITS.
"""

import sys

import numpy as np
import PyIRI
import PyIRI.igrf_library as pyiri_igrf
import PyIRI.main_library as ml

from pytcl.magnetism import igrf

assert PyIRI.__version__ == "0.1.7", PyIRI.__version__


def pytcl_inclination(coeff_dir, date_decimal, alon, alat, alt=300.0, only_inc=True):
    assert only_inc and alt == 300.0
    return np.array(
        [
            np.degrees(igrf(np.radians(la), np.radians(lo), 300.0, date_decimal).I)
            for la, lo in zip(alat, alon, strict=True)
        ]
    )


pyiri_igrf.inclination = pytcl_inclination

_probability_f1 = ml.Probability_F1


def checked_probability_f1(year, mth, utime, alon, alat, mag_dip_lat, aIG, foE):
    solzen, _, _ = ml.solzen_timearray_grid(year, mth, 15, utime, alon, alat)
    assert np.max(np.cos(np.deg2rad(solzen))) >= 2.0 / 3.0
    return _probability_f1(year, mth, utime, alon, alat, mag_dip_lat, aIG, foE)


ml.Probability_F1 = checked_probability_f1

LATS = np.repeat(np.arange(-75.0, 76.0, 15.0), 2)
LONS = np.tile([-150.0, 30.0], 11)
UTS = np.array([0.0, 7.25, 14.0, 21.5])
CASES = [
    (2020, 6, 15, 150.0, 0),
    (2020, 12, 3, 70.0, 0),
    (2021, 1, 20, 220.0, 0),
    (2019, 3, 31, 100.0, 1),
]
LAYERS = {
    "F2": ["Nm", "fo", "M3000", "hm", "B_top", "B_bot"],
    "F1": ["Nm", "fo", "P", "hm", "B_bot"],
    "E": ["Nm", "fo", "hm", "B_bot", "B_top", "solzen", "solzen_eff"],
    "Es": ["Nm", "fo", "hm", "B_bot", "B_top"],
}

PROFILE_ALTS = np.array(
    [60, 80, 90, 95, 100, 105, 110, 115, 120, 130, 140, 150, 160, 170, 180]
    + [190, 200, 220, 240, 260, 280, 300, 320, 350, 400, 500, 700, 1000, 2000],
    dtype=float,
)
VTEC_ALTS = np.arange(60.0, 2001.0, 2.0)
VTEC_LIMITS = (100.0, 1000.0)

header = ["case", "year", "month", "day", "f107", "ursi", "ut", "lat", "lon"]
header += [f"{layer}_{key}" for layer, keys in LAYERS.items() for key in keys]
header += ["sun_lon", "sun_lat", "inc", "modip", "mag_dip_lat"]
rows = [",".join(header)]
profile_header = ["case", "ut", "lat", "lon"]
profile_header += [f"ne_{alt:g}" for alt in PROFILE_ALTS]
profile_header += ["vtec", "vtec_limited"]
profile_rows = [",".join(profile_header)]
for case, (year, month, day, f107, ursi) in enumerate(CASES):
    F2, F1, E, Es, sun, mag, edp = ml.IRI_density_1day(
        year,
        month,
        day,
        UTS,
        LONS,
        LATS,
        VTEC_ALTS,
        f107,
        PyIRI.coeff_dir,
        ccir_or_ursi=ursi,
    )
    dicts = {"F2": F2, "F1": F1, "E": E, "Es": Es}
    profile = ml.reconstruct_density_from_parameters_1level(F2, F1, E, PROFILE_ALTS)
    vtec = ml.edp_to_vtec(edp, VTEC_ALTS)
    vtec_limited = ml.edp_to_vtec(edp, VTEC_ALTS, *VTEC_LIMITS)
    for it, ut in enumerate(UTS):
        for ig in range(LATS.size):
            values = [case, year, month, day, f107, ursi, ut, LATS[ig], LONS[ig]]
            values += [
                dicts[layer][key][it, ig]
                for layer, keys in LAYERS.items()
                for key in keys
            ]
            values += [sun["lon"][it], sun["lat"][it]]
            values += [mag["inc"][ig], mag["modip"][ig], mag["mag_dip_lat"][ig]]
            rows.append(",".join(f"{float(v):.17g}" for v in values))
            values = [case, ut, LATS[ig], LONS[ig], *profile[it, :, ig]]
            values += [vtec[it, ig], vtec_limited[it, ig]]
            profile_rows.append(",".join(f"{float(v):.17g}" for v in values))
for path, lines in zip(sys.argv[1:3], (rows, profile_rows), strict=True):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
