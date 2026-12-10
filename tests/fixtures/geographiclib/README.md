# GeographicLib fixtures

## egm2008_gravity.csv

Produced with GeographicLib's `Gravity` tool (version noted below) and its
`egm2008` gravity model (NGA's EGM2008 coefficients, downloaded from the
GeographicLib project), for the 10 points of
`tests/fixtures/matlab/egm_gravity.csv`:

```
Gravity -n egm2008 -D -p 10 < points    # disturbance g - gamma, east north up, mGal
Gravity -n egm2008 -A -p 10 < points    # Dg01 (mGal), xi, eta (arcsec)
```

Columns: latitude (deg), longitude (deg), height (m), then the `-D` output
(east, north, up, mGal) and the `-A` output (`Dg01` mGal, `xi`, `eta`
arcsec). `Dg01` is the free-air anomaly in spherical approximation and
`xi`, `eta` are spherical-approximation deflections that compare `g` at P
with the normal gravity direction at Q (see `man Gravity`); pytcl's
deflections are exact angles to the ellipsoid normal at P, so the test
compares them only after removing the normal plumb line's tilt.
Consumed by `tests/validation/test_egm_gravity.py`.

GeographicLib version: 2.7
