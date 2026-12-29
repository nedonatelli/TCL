"""MATLAB TCL comparison for the k-d tree, the metric (vantage-point) tree
and k-means.

Fixtures from ``scripts/matlab_capture/capture_containers_kmeans.m`` (R2026a,
matlab-tcl a9acd8f; the MATLAB, not C++, tree implementations). Box queries
and radius queries agree exactly, k-nearest distances to 4.4e-16 relative.
Where several points are exactly equally distant, either library may list
or keep a different one of them, so tied neighbors are checked by distance. k-means starts
from random points; on the captured well-separated clusters every start
reaches MATLAB's partition.
"""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.clustering.kmeans import kmeans
from pytcl.containers.kd_tree import KDTree
from pytcl.containers.vptree import VPTree

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Measured at most 4.4e-16 relative on squared distances.
DIST_RTOL = 2e-15


@lru_cache(maxsize=None)
def _load(name):
    cases = defaultdict(dict)
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        parts = line.split(",")
        rows, cols = int(parts[2]), int(parts[3])
        values = np.array([float(v) for v in parts[4:]])
        cases[parts[0]][parts[1]] = (
            values.reshape(rows, cols) if values.size else values
        )
    return dict(cases)


KD_CASES = sorted(_load("kdtree.csv"))
assert KD_CASES == ["gauss3", "grid2"]


@pytest.mark.parametrize("name", KD_CASES)
def test_kd_tree_nearest_neighbors(name):
    c = _load("kdtree.csv")[name]
    result = KDTree(c["data"]).query(c["queries"], k=int(c["m"][0, 0]))
    np.testing.assert_allclose(
        result.distances**2, c["knnDistSq"], rtol=DIST_RTOL, atol=0
    )
    # A tie at the k-th distance can be cut at different points, so require
    # each returned point to lie at its reported distance, and the untied
    # neighbors to be the same.
    want_idx = c["knnIdx"].astype(int)
    for query, got_row, want_row, dist_row in zip(
        c["queries"], result.indices, want_idx, c["knnDistSq"], strict=True
    ):
        all_d2 = np.sum((c["data"] - query) ** 2, axis=1)
        np.testing.assert_allclose(all_d2[got_row], dist_row, rtol=DIST_RTOL, atol=0)
        for d in np.unique(dist_row):
            tied = dist_row == d
            if np.count_nonzero(np.isclose(all_d2, d, rtol=DIST_RTOL, atol=0)) == 1:
                assert got_row[tied].tolist() == want_row[tied].tolist()


@pytest.mark.parametrize("name", KD_CASES)
def test_kd_tree_box_queries(name):
    c = _load("kdtree.csv")[name]
    tree = KDTree(c["data"])
    found = tree.query_box(c["boxMin"], c["boxMax"])
    for b, got in enumerate(found):
        assert got == c[f"box{b + 1}"].ravel().astype(int).tolist()
    np.testing.assert_array_equal(
        tree.count_box(c["boxMin"], c["boxMax"]), c["counts"].ravel().astype(int)
    )


def test_kd_tree_boxes_include_points_on_faces():
    """grid2 is integer-valued; its third box has integer corners."""
    c = _load("kdtree.csv")["grid2"]
    lo, hi = c["boxMin"][2], c["boxMax"][2]
    found = c["box3"].ravel().astype(int)
    on_face = np.any((c["data"][found] == lo) | (c["data"][found] == hi), axis=1)
    assert on_face.any()


def test_vp_tree_radius_queries():
    c = _load("metrictree.csv")["vp"]
    tree = VPTree(c["data"])
    found = tree.query_radius(c["queries"], float(c["radius"][0, 0]))
    assert len(found) == 5
    for q, got in enumerate(found):
        assert sorted(got) == c[f"found{q + 1}"].ravel().astype(int).tolist()


@pytest.mark.parametrize("seed", range(5))
def test_kmeans_partition(seed):
    c = _load("kmeans.csv")["km"]
    result = kmeans(c["data"], int(c["K"][0, 0]), rng=np.random.default_rng(seed))
    order = np.argsort(result.centers[:, 0] + 1e-6 * result.centers[:, 1])
    relabel = np.empty_like(order)
    relabel[order] = np.arange(len(order))
    np.testing.assert_array_equal(relabel[result.labels], c["labels"].ravel())
    np.testing.assert_allclose(result.centers[order], c["mu"], rtol=1e-14, atol=0)
    assert result.inertia == pytest.approx(c["cost"][0, 0], rel=1e-13, abs=0)
