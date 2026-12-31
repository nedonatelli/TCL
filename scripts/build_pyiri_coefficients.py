"""Build pytcl/atmosphere/pyiri_data/pyiri_coefficients.npz from PyIRI's files.

Run in an environment with PyIRI 0.1.7 installed (not a pytcl
dependency). The arrays come from PyIRI's own reader, so they are exactly
the CCIR, URSI and sporadic-E coefficients PyIRI evaluates::

    python scripts/build_pyiri_coefficients.py pytcl/atmosphere/pyiri_data/pyiri_coefficients.npz
"""

import sys

import numpy as np
import PyIRI
import PyIRI.main_library as ml

assert PyIRI.__version__ == "0.1.7", PyIRI.__version__

fields = {"fof2_ccir": [], "fof2_ursi": [], "m3000": [], "es_median": []}
for month in range(1, 13):
    ccir, ursi, m3000, es = ml.read_ccir_ursi_coeff(month, PyIRI.coeff_dir)
    for key, value in zip(fields, (ccir, ursi, m3000, es), strict=True):
        # fortranformat fills CCIR and M3000 with Python floats (object
        # dtype); the values convert to float64 exactly.
        fields[key].append(np.asarray(value).astype(np.float64))
np.savez_compressed(sys.argv[1], **{k: np.stack(v) for k, v in fields.items()})
