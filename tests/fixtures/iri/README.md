# IRI fixtures

## pyiri_0.1.7_parameters.csv

Produced by `scripts/capture_pyiri_parameters.py` with PyIRI 0.1.7
(<https://github.com/victoriyaforsythe/PyIRI>, MIT license):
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

## pyiri_0.1.7_profiles.csv

Produced by the same script and run, at the same 352 grid points
(`case, ut, lat, lon`): `reconstruct_density_from_parameters_1level`
electron density in m^-3 at 29 altitudes from 60 to 2000 km (columns
`ne_<km>`), and `edp_to_vtec` of the 60-2000 km, 2 km profile in TECU,
over the whole profile (`vtec`) and limited to 100-1000 km
(`vtec_limited`). The reference for `pyiri_density` and `pyiri_vtec`.

## iri2020_iricore_1.9.0.csv

Produced by `scripts/capture_iri2020.py`: IRI-2020 (Fortran, single
precision) through iricore 1.9.0 for year 2020, day 15 of the month, at
longitude 0, latitudes -60, -30, 0, 30, 60 deg and hours 2, 8, 14, 20 UT,
for (month, F10.7) of (6, 150), (12, 150) and (6, 70) -- 60 rows. CCIR
foF2, M(3000)F2-based hmF2, no storm model, and Rz12, IG12 and F10.7 given
explicitly from the F10.7 by PyIRI's conversions. Columns: `lat_deg,
lon_deg, ut_hours, month, f107, fof2_mhz, hmf2_km, foe_mhz, vtec_tecu`
(foF2 and foE from the peak densities; vTEC sums IRI's 60-2000 km, 2 km
density by `pyiri_vtec`'s rectangle rule). The independent cross-check
whose ratios the `pyiri_parameters` and `pyiri_vtec` docstrings tabulate;
consumed by `tests/validation/test_pyiri.py`.
