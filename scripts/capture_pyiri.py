"""Capture tests/fixtures/iri/pyiri_0.1.7_ccir.csv from PyIRI.

Run in an environment with PyIRI installed (not a pytcl dependency):

    python scripts/capture_pyiri.py tests/fixtures/iri/pyiri_0.1.7_ccir.csv
"""

import sys

import numpy as np
import PyIRI
import PyIRI.main_library as ml

lats = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
lons = np.zeros_like(lats)
uts = np.array([2.0, 8.0, 14.0, 20.0])
aalt = np.arange(60.0, 2000.0, 2.0)
rows = ["lat_deg,lon_deg,ut_hours,month,f107,fof2_mhz,hmf2_km,vtec_tecu"]
for month, f107 in [(6, 150.0), (12, 150.0), (6, 70.0)]:
    F2, _, _, _, _, _, edp = ml.IRI_density_1day(
        2020,
        month,
        15,
        uts,
        lons,
        lats,
        aalt,
        f107,
        PyIRI.coeff_dir,
        ccir_or_ursi=0,
    )
    vtec = ml.edp_to_vtec(edp, aalt, min_alt=60.0, max_alt=2000.0)
    for it, ut in enumerate(uts):
        for ig, lat in enumerate(lats):
            rows.append(
                f"{lat:g},{lons[ig]:g},{ut:g},{month},{f107:g},"
                f"{F2['fo'][it, ig]:.17g},{F2['hm'][it, ig]:.17g},"
                f"{vtec[it, ig]:.17g}"
            )
with open(sys.argv[1], "w") as f:
    f.write("\n".join(rows) + "\n")
