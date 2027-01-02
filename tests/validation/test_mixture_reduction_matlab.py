"""Gaussian mixture reduction vs MATLAB ``RunnalsGaussMixRed`` / ``WestGaussReduction``.

Fixtures from ``scripts/matlab_capture/capture_mixture_reduction.m`` (TCL
commit a9acd8f): the two functions' own docstring examples plus
independent 2-D, 3-D and 4-D mixtures (the 3-D and 4-D cases exercise
MATLAB's explicit-determinant and general branches). Fixture tests skip
when a CSV is absent unless ``PYTCL_REQUIRE_MATLAB_FIXTURES=1``.
"""

import os
from pathlib import Path

import mpmath
import numpy as np
import pytest

from pytcl.clustering.gaussian_mixture import (
    GaussianComponent,
    reduce_mixture_runnalls,
    reduce_mixture_west,
    runnalls_merge_cost,
)

FIXTURES = Path(__file__).parent.parent / "fixtures" / "matlab"
REQUIRE = os.environ.get("PYTCL_REQUIRE_MATLAB_FIXTURES") == "1"


def _load(name):
    path = FIXTURES / name
    if not path.exists():
        if REQUIRE:
            pytest.fail(f"required MATLAB fixture missing: {name}")
        pytest.skip(f"MATLAB fixture not captured: {name}")
    return np.loadtxt(path, delimiter=",", ndmin=2)


def _mixture(stem):
    w = _load(f"mixred_{stem}_w.csv").ravel()
    mu = _load(f"mixred_{stem}_mu.csv")
    d = mu.shape[1]
    P = _load(f"mixred_{stem}_P.csv").reshape(-1, d, d)
    return w, mu, P


def _components(stem):
    w, mu, P = _mixture(f"{stem}_in")
    return [GaussianComponent(float(w[i]), mu[i], P[i]) for i in range(len(w))]


def _arrays(result):
    w = np.array([c.weight for c in result.components])
    mu = np.array([c.mean for c in result.components])
    P = np.array([c.covariance for c in result.components])
    return w, mu, P


def _assert_same_mixture(result, stem, ordered):
    w_ref, mu_ref, P_ref = _mixture(stem)
    w, mu, P = _arrays(result)
    assert len(w) == len(w_ref)
    if not ordered:
        order = np.lexsort(mu.T[::-1])
        order_ref = np.lexsort(mu_ref.T[::-1])
        w, mu, P = w[order], mu[order], P[order]
        w_ref, mu_ref, P_ref = w_ref[order_ref], mu_ref[order_ref], P_ref[order_ref]
    np.testing.assert_allclose(w, w_ref, rtol=0, atol=1e-14)
    np.testing.assert_allclose(mu, mu_ref, rtol=0, atol=1e-13)
    np.testing.assert_allclose(P, P_ref, rtol=0, atol=1e-13)


RUNNALLS_CASES = [("r1", 6), ("w1", 6), ("mv2", 4), ("mv3", 3), ("mv4", 3)]
WEST_CASES = [("w1", 6), ("mv2", 4), ("mv3", 3), ("mv4", 3)]


@pytest.mark.matlab_validated
class TestRunnallsMatlab:
    @pytest.mark.parametrize("stem,k", RUNNALLS_CASES)
    def test_matches_matlab(self, stem, k):
        result = reduce_mixture_runnalls(_components(stem), k, weight_threshold=0.0)
        # The port mirrors RunnalsGaussMixRed's slot bookkeeping, so the
        # surviving components come out in MATLAB's order.
        _assert_same_mixture(result, f"{stem}_runnalls", ordered=True)


# (input, fixture suffix, K, MATLAB gammaBound, KMax). pytcl's gamma is
# gammaBound / 2: MATLAB's BDist omits the 1/2 of Runnalls' bound.
RUNNALLS_BOUND_CASES = [
    ("r1", "g50", 1, 0.05, None),  # RunnalsGaussMixRed example 2: 10 -> 7
    ("r1", "g50_k4", 1, 0.05, 4),  # KMax below the gamma stop: 4
    ("r1", "g50_k8", 1, 0.05, 8),  # KMax above it: no effect, 7
    ("mv2", "g200", 1, 0.2, None),  # 8 -> 4
    ("mv2", "g2000", 1, 2.0, None),  # 8 -> 1
    ("mv3", "g300_k2", 1, 0.3, 2),  # 7 -> 2
]


@pytest.mark.matlab_validated
class TestRunnallsBoundsMatlab:
    @pytest.mark.parametrize("stem,suffix,k,gamma_bound,k_max", RUNNALLS_BOUND_CASES)
    def test_matches_matlab(self, stem, suffix, k, gamma_bound, k_max):
        result = reduce_mixture_runnalls(
            _components(stem), k, 0.0, gamma=gamma_bound / 2, k_max=k_max
        )
        _assert_same_mixture(result, f"{stem}_runnalls_{suffix}", ordered=True)

    @pytest.mark.parametrize("stem,suffix,k,gamma_bound,k_max", RUNNALLS_BOUND_CASES)
    def test_every_surviving_pair_costs_more_than_gamma(
        self, stem, suffix, k, gamma_bound, k_max
    ):
        """Independent of MATLAB: when gamma stopped the reduction, no
        remaining pair is cheaper than gamma under the public
        ``runnalls_merge_cost``."""
        gamma = gamma_bound / 2
        result = reduce_mixture_runnalls(
            _components(stem), k, 0.0, gamma=gamma, k_max=k_max
        )
        comps = result.components
        if len(comps) == k:
            return
        costs = [
            runnalls_merge_cost(comps[i], comps[j])
            for i in range(len(comps))
            for j in range(i + 1, len(comps))
        ]
        # Renormalized weights scale every cost by the same factor.
        scale = 1.0 / sum(c.weight for c in _components(stem))
        assert min(costs) > gamma * scale * (1 - 1e-12)


@pytest.mark.matlab_validated
class TestRunnallsTiesMatlab:
    """Equal weights and variances, equally spaced means: every adjacent
    pair costs the same, so the result depends on the tie-break."""

    @pytest.mark.parametrize("k,suffix", [(3, ""), (2, "_k2")])
    def test_matches_matlab(self, k, suffix):
        result = reduce_mixture_runnalls(_components("tie"), k, weight_threshold=0.0)
        _assert_same_mixture(result, f"tie_runnalls{suffix}", ordered=True)


@pytest.mark.matlab_validated
class TestWestMatlab:
    @pytest.mark.parametrize("stem,k", WEST_CASES)
    def test_kl_matches_matlab(self, stem, k):
        result = reduce_mixture_west(_components(stem), k, weight_threshold=0.0)
        # The port mirrors WestGaussReduction's slot bookkeeping, so the
        # surviving components come out in MATLAB's order.
        _assert_same_mixture(result, f"{stem}_west_kl", ordered=True)

    def test_enhanced_west_matches_matlab(self):
        result = reduce_mixture_west(
            _components("w1"), 6, enhanced=True, weight_threshold=0.0
        )
        _assert_same_mixture(result, "w1_west_kl_enh", ordered=True)

    def test_ise_matches_matlab(self):
        result = reduce_mixture_west(
            _components("w1"), 6, distance="ise", weight_threshold=0.0
        )
        _assert_same_mixture(result, "w1_west_ise", ordered=True)

    @pytest.mark.parametrize("stem", ["mv3", "mv4"])
    def test_ise_refreshes_merged_self_term(self, stem):
        # Deliberate deviation: unmodified WestGaussReduction.m assigns a
        # merged component's refreshed ISE self-term to a local scalar and
        # keeps using the stale one. These fixtures come from MATLAB with
        # that assignment corrected (see tests/fixtures/matlab/README.md);
        # dropping the refresh in the port makes them fail.
        result = reduce_mixture_west(
            _components(stem), 2, distance="ise", weight_threshold=0.0
        )
        _assert_same_mixture(result, f"{stem}_west_ise_patched", ordered=True)


class TestWestSemantics:
    """Behavior that needs no fixture: the lightest-first rule and the
    ``gamma``/``k_max`` early stop of WestGaussReduction."""

    def _three(self):
        # The two heavy components are the closest pair; West must NOT merge
        # them -- it merges the lightest component with its nearest neighbour.
        return [
            GaussianComponent(0.45, np.array([0.0]), np.array([[1.0]])),
            GaussianComponent(0.45, np.array([0.5]), np.array([[1.0]])),
            GaussianComponent(0.10, np.array([4.0]), np.array([[1.0]])),
        ]

    def test_merges_lightest_component_first(self):
        result = reduce_mixture_west(self._three(), 2, weight_threshold=0.0)
        weights = sorted(c.weight for c in result.components)
        assert weights == pytest.approx([0.45, 0.55])

    def test_gamma_stops_early_when_nearest_is_too_far(self):
        result = reduce_mixture_west(self._three(), 1, gamma=1e-3, weight_threshold=0.0)
        assert len(result.components) == 3

    def test_k_max_overrides_gamma(self):
        result = reduce_mixture_west(
            self._three(), 1, gamma=1e-3, k_max=2, weight_threshold=0.0
        )
        assert len(result.components) == 2

    def test_rejects_unknown_distance(self):
        with pytest.raises(
            ValueError, match=r"distance must be 'kl' or 'ise', got 'mahalanobis'"
        ):
            reduce_mixture_west(self._three(), 2, distance="mahalanobis")


def _west_ise_reference(weights, means, variances, keep, stale_self_terms):
    """West's reduction of a 1-D mixture with the full ISE, at 40 digits.

    With ``stale_self_terms`` a merged component keeps its pre-merge ISE
    self-term, as WestGaussReduction.m does.
    """
    with mpmath.workdps(40):
        w = [mpmath.mpf(x) for x in weights]
        m = [mpmath.mpf(x) for x in means]
        v = [mpmath.mpf(x) for x in variances]
        original_self = [1 / mpmath.sqrt(4 * mpmath.pi * x) for x in v]
        cost = list(w)
        live = list(range(len(w)))

        def self_term(i):
            if stale_self_terms:
                return original_self[i]
            return 1 / mpmath.sqrt(4 * mpmath.pi * v[i])

        def ise(i, j):
            s = v[i] + v[j]
            cross = mpmath.exp(-((m[i] - m[j]) ** 2) / (2 * s)) / mpmath.sqrt(
                2 * mpmath.pi * s
            )
            return self_term(i) + self_term(j) - 2 * cross

        while len(live) > keep:
            a = min(live, key=lambda i: cost[i])
            b = min((j for j in live if j != a), key=lambda j: ise(a, j))
            total = w[a] + w[b]
            la, lb = w[a] / total, w[b] / total
            v[a] = la * v[a] + lb * v[b] + la * lb * (m[a] - m[b]) ** 2
            m[a] = la * m[a] + lb * m[b]
            w[a] = total
            cost[a] = cost[a] + cost[b]
            live.remove(b)
        return np.array(sorted((float(w[i]), float(m[i]), float(v[i])) for i in live))


class TestWestISEAgainstFullISE:
    @pytest.mark.independent_oracle
    def test_merged_component_uses_its_own_ise_self_term(self):
        """After a merge, the merged component's ISE self-term is refreshed.

        WestGaussReduction.m assigns the refreshed self-term to a local
        variable, not its cache, so a merged component keeps its pre-merge
        term; on this mixture that picks a different second merge and moves
        a weight by 0.11.

        Reference: West's lightest-first reduction with the full ISE
        J_ii + J_jj - 2 J_ij between Gaussians, at 40 digits in mpmath;
        inputs: a five-component 1-D mixture reduced to two, where the
        merged component is a candidate in the second merge.
        """
        weights = [0.444, 0.05, 0.379, 0.017, 0.11]
        means = [-0.01, -1.25, 0.3, -3.22, 0.48]
        variances = [1.81, 1.01, 0.92, 1.6, 1.97]
        exact = _west_ise_reference(weights, means, variances, 2, False)
        comps = [
            GaussianComponent(w, np.array([mu]), np.array([[var]]))
            for w, mu, var in zip(weights, means, variances, strict=True)
        ]
        res = reduce_mixture_west(comps, 2, distance="ise")
        got = np.array(
            sorted(
                (c.weight, float(c.mean[0]), float(c.covariance[0, 0]))
                for c in res.components
            )
        )
        # Measured 2.8e-17 absolute on values up to 2.2.
        np.testing.assert_allclose(got, exact, rtol=1e-15, atol=0)
        stale = _west_ise_reference(weights, means, variances, 2, True)
        assert np.max(np.abs(stale - exact)) > 0.1
