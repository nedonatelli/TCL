"""Library code must not read or reset numpy's global random state.

``create_test_coefficients`` used to call ``np.random.seed(42)`` on every
call, and the terrain generators reseeded the global stream whenever given a
seed, so a caller's Monte Carlo stream silently restarted mid-run.
"""

import numpy as np
import pytest

from pytcl.magnetism.emm import create_test_coefficients
from pytcl.terrain.dem import create_synthetic_terrain
from pytcl.terrain.loaders import create_test_earth2014_dem, create_test_gebco_dem

SMALL = dict(
    lat_min=np.radians(35.0),
    lat_max=np.radians(35.2),
    lon_min=np.radians(-120.0),
    lon_max=np.radians(-119.8),
)

GENERATORS = {
    "emm": lambda seed: create_test_coefficients(n_max=16).g,
    "terrain": lambda seed: create_synthetic_terrain(**SMALL, seed=seed).data,
    "gebco": lambda seed: create_test_gebco_dem(**SMALL, seed=seed).data,
    "earth2014_ice": lambda seed: (
        create_test_earth2014_dem(**SMALL, layer="ICE", seed=seed).data
    ),
}


@pytest.mark.parametrize("name", list(GENERATORS))
@pytest.mark.parametrize("seed", [None, 7])
def test_global_stream_is_untouched(name, seed):
    np.random.seed(1234)
    expected = np.random.random(3)
    np.random.seed(1234)
    GENERATORS[name](seed)
    assert np.array_equal(np.random.random(3), expected)


@pytest.mark.parametrize("name", ["terrain", "gebco", "earth2014_ice"])
def test_seed_reproduces_and_distinguishes(name):
    gen = GENERATORS[name]
    assert np.array_equal(gen(7), gen(7))
    assert not np.array_equal(gen(7), gen(8))
