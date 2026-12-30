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

## pyiri_0.1.7_parameters.csv

Produced by `scripts/capture_pyiri_parameters.py`: PyIRI 0.1.7
`IRI_density_1day` layer parameters, the reference for
`pytcl.atmosphere.pyiri`. PyIRI runs with the port's two corrections
applied to it:

- `igrf_library.inclination` is replaced by pytcl's IGRF inclination at
  300 km. PyIRI's own differentiates the Legendre functions wrongly for
  every term of order m >= 2 and degree n >= 3, which puts its
  inclination up to 1.4 deg off.
- every case's grid contains a point with cos(solar zenith) >= 2/3 in each
  monthly mean, so PyIRI's grid-maximum F1 normalization equals the cap
  the port divides by. The script asserts it.

Grid: latitudes -75 to 75 deg in 15 deg steps at longitudes -150 and 30;
UT 0, 7.25, 14 and 21.5 h. Cases (year, month, day, F10.7, coefficients):
(2020, 6, 15, 150, CCIR), (2020, 12, 3, 70, CCIR), (2021, 1, 20, 220,
CCIR), (2019, 3, 31, 100, URSI) -- 352 rows, every F2, F1, E and Es
parameter plus the subsolar point and magnetic terms, at 17 significant
digits. F1 values are NaN where PyIRI has no F1 layer.

## iri2020_iricore_1.9.0.csv

Produced by `scripts/capture_iri2020.py`: IRI-2020 (Fortran, single
precision) through iricore 1.9.0 at the 60 points of
`pyiri_0.1.7_ccir.csv`, with CCIR foF2, M(3000)F2-based hmF2, no storm
model, and Rz12, IG12 and F10.7 given explicitly from the F10.7 by PyIRI's
conversions. Columns: `lat_deg, lon_deg, ut_hours, month, f107, fof2_mhz,
hmf2_km, foe_mhz` (foF2 and foE from the peak densities). The independent
cross-check whose ratios `pyiri_parameters`'s docstring tabulates;
consumed by `tests/validation/test_pyiri.py`.
