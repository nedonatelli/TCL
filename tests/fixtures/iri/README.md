# IRI fixtures

## pyiri_0.1.7_ccir.csv

Produced by `scripts/capture_pyiri.py` with PyIRI 0.1.7
(<https://github.com/victoriyaforsythe/PyIRI>, MIT license), a Python
implementation of the International Reference Ionosphere. Each row is
`PyIRI.main_library.IRI_density_1day` for year 2020, day 15 of the month,
CCIR foF2 coefficients (`ccir_or_ursi=0`), at longitude 0 so universal
time equals local time. Vertical TEC integrates PyIRI's electron density
profile from 60 to 2000 km in 2 km steps (`edp_to_vtec`).

Grid: latitudes -60, -30, 0, 30, 60 deg; hours 2, 8, 14, 20; (month,
F10.7) of (6, 150), (12, 150) and (6, 70) -- 60 rows.

Columns: `lat_deg, lon_deg, ut_hours, month, f107, fof2_mhz, hmf2_km,
vtec_tecu`, at 17 significant digits.

PyIRI is an independent reimplementation of IRI, not the IRI-2020
Fortran. Consumed by `tests/validation/test_simple_iri_vs_pyiri.py`,
which records how far `simple_iri` is from it.
