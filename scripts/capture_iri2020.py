"""Capture tests/fixtures/iri/iri2020_iricore_1.9.0.csv from IRI-2020.

The independent cross-check for ``pytcl.atmosphere.pyiri``: IRI-2020 run
through iricore 1.9.0 (Fortran, single precision) at the 60 points of
``pyiri_0.1.7_ccir.csv``, with IRI set to the options closest to PyIRI's
legacy path -- CCIR foF2, M(3000)F2-based hmF2, no storm model -- and the
solar indices given explicitly from F10.7 by PyIRI's own conversions, so
both models see the same solar input.

Run in an environment with iricore 1.9.0 (Linux, or macOS with a
libgfortran on the dyld path)::

    python scripts/capture_iri2020.py tests/fixtures/iri/iri2020_iricore_1.9.0.csv
"""

import datetime as dt
import sys

import iricore
import numpy as np


def f107_to_r12(f107):
    a, b, c = 8.9e-4, 0.728, 63.75 - f107
    return (-b + np.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)


def r12_to_ig12(r12):
    return -11.5634 + 1.5332 * r12 - 0.0031 * r12**2


lats = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
lons = np.zeros_like(lats)
uts = np.array([2.0, 8.0, 14.0, 20.0])

jf = iricore.get_jf()
jf[4] = True  # foF2 from CCIR
jf[25] = False  # no foF2 storm model
jf[38] = True  # hmF2 from M(3000)F2
jf[16] = False  # Rz12 user input
jf[24] = False  # daily F10.7 user input
jf[26] = False  # IG12 user input
jf[31] = False  # 81-day F10.7 user input

rows = ["lat_deg,lon_deg,ut_hours,month,f107,fof2_mhz,hmf2_km,foe_mhz"]
for month, f107 in [(6, 150.0), (12, 150.0), (6, 70.0)]:
    r12 = f107_to_r12(f107)
    for ut in uts:
        out = iricore.iri(
            dt.datetime(2020, month, 15, int(ut)),
            [300.0, 301.0, 1.0],
            lats,
            lons,
            version=20,
            jf=jf.copy(),
            oarr32=r12,
            oarr38=r12_to_ig12(r12),
            oarr40=f107,
            oarr45=f107,
        )
        oarr = np.asarray(out.oarr, dtype=np.float64)
        for ig, lat in enumerate(lats):
            fof2 = np.sqrt(oarr[ig, 0] / 1.24e10)
            foe = np.sqrt(oarr[ig, 4] / 1.24e10)
            rows.append(
                f"{lat:g},{lons[ig]:g},{ut:g},{month},{f107:g},"
                f"{fof2:.9g},{oarr[ig, 1]:.9g},{foe:.9g}"
            )
with open(sys.argv[1], "w") as f:
    f.write("\n".join(rows) + "\n")
