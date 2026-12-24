"""Assignment algorithms against MATLAB fixtures.

Reference values captured from the Tracker Component Library (commit
a9acd8f) by scripts/matlab_capture/capture_assignment.m, which also writes
the input matrices next to the outputs. MATLAB's assign2D, assign2DHungarian,
assign3D and kBest2DAssign all ran their .m implementations (no MEX).

Fixture format: one line per quantity,
``case,key,nRow,nCol,v1,v2,...`` with values row-major.
"""

import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from pytcl.assignment_algorithms import assign2d, assign3d, hungarian, murty

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Measured max disagreement 1.1e-13 (assign2d gains), 5.7e-14 (hungarian gains,
# k-best costs): gains are sums of up to 25 values near 100, so the residue is
# summation order.
COST_ATOL = 1e-12
# Measured max disagreement 5.7e-14 between MATLAB's fStar and the sum of its
# own tuples. pytcl minus MATLAB, signed toward worse: measured max 0.0 (pytcl
# equal on 6 cases, better by 2.6 and 17.8 on the other two).
COST3D_ATOL = 1e-12


@lru_cache(maxsize=None)
def _load(name):
    out = {}
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        case, key, nrow, ncol, *vals = line.split(",")
        arr = np.array([float(v) for v in vals], dtype=np.float64)
        out.setdefault(case, {})[key] = arr.reshape(int(nrow), int(ncol))
    return out


# A dropped capture case must fail here, not shrink the parametrization.
_EXPECTED_CASES = {
    "assignment_2d.csv": 25,
    "assignment_hungarian.csv": 25,
    "assignment_kbest.csv": 19,
    "assignment_3d.csv": 8,
}


def _cases(name):
    cases = sorted(_load(name))
    assert len(cases) == _EXPECTED_CASES[name], (
        f"{name}: {len(cases)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return cases


def _pairs_matlab(col4row):
    """0-based (row, col) pairs from MATLAB's 1-based col4row; 0 = unassigned."""
    return {(i, int(c) - 1) for i, c in enumerate(col4row.ravel()) if c > 0}


def _pairs_pytcl(row_ind, col_ind):
    return {(int(r), int(c)) for r, c in zip(row_ind, col_ind, strict=True)}


def _gain_of(C, pairs):
    return sum(C[r, c] for r, c in pairs)


# Cases whose optimum is not unique (tie3_max is unique: 6 vs 4), so the index sets may legitimately
# differ between implementations; only the cost is compared.
_TIES = {"tie3_min"}


def _check_2d(case, data, solve):
    C = data["C"]
    maximize = bool(data["maximize"][0, 0])
    gain = data["gain"][0, 0]
    if data["col4row"].shape[0] == 0:
        assert gain == -1
        with pytest.raises(ValueError, match="infeasible"):
            solve(C, maximize)
        return
    row_ind, col_ind, cost = solve(C, maximize)
    m_pairs = _pairs_matlab(data["col4row"])
    assert abs(cost - gain) <= COST_ATOL
    assert abs(_gain_of(C, m_pairs) - gain) <= COST_ATOL
    p_pairs = _pairs_pytcl(row_ind, col_ind)
    assert abs(_gain_of(C, p_pairs) - gain) <= COST_ATOL
    if case not in _TIES:
        assert p_pairs == m_pairs
    # row4col must be the inverse view of the same assignment
    r4c = {(int(r) - 1, c) for c, r in enumerate(data["row4col"].ravel()) if r > 0}
    assert r4c == m_pairs


def _solve_assign2d(C, maximize):
    res = assign2d(C, maximize=maximize)
    return res.row_indices, res.col_indices, res.cost


def _solve_hungarian(C, maximize):
    return hungarian(C, maximize=maximize)


class TestAssign2DAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("assignment_2d.csv"))
    def test_matches_matlab(self, case):
        _check_2d(case, _load("assignment_2d.csv")[case], _solve_assign2d)

    @pytest.mark.matlab_validated
    def test_tie_compares_cost(self):
        data = _load("assignment_2d.csv")["tie3_min"]
        res = assign2d(data["C"])
        assert abs(res.cost - data["gain"][0, 0]) <= COST_ATOL

    @pytest.mark.matlab_validated
    def test_unassigned_markers(self):
        # MATLAB marks the unassigned side with 0; pytcl lists the indices.
        data = _load("assignment_2d.csv")["rect6x4_min"]
        res = assign2d(data["C"])
        m_unassigned_rows = {i for i, c in enumerate(data["col4row"].ravel()) if c == 0}
        assert set(res.unassigned_rows.tolist()) == m_unassigned_rows
        assert len(res.unassigned_cols) == 0


class TestHungarianAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("assignment_hungarian.csv"))
    def test_matches_matlab(self, case):
        _check_2d(case, _load("assignment_hungarian.csv")[case], _solve_hungarian)


def _kbest_pairs_matlab(data):
    col4row = data["col4row"]
    return [_pairs_matlab(col4row[:, s]) for s in range(col4row.shape[1])]


def _distinct_ranks(costs):
    """Ranks whose cost differs from both neighbors, so the order is forced."""
    out = []
    for i, c in enumerate(costs):
        lo = i == 0 or abs(costs[i - 1] - c) > COST_ATOL
        hi = i == len(costs) - 1 or abs(costs[i + 1] - c) > COST_ATOL
        if lo and hi:
            out.append(i)
    return out


class TestMurtyAgainstMatlab:
    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("assignment_kbest.csv"))
    def test_matches_matlab(self, case):
        data = _load("assignment_kbest.csv")[case]
        C = data["C"]
        k = int(data["k"][0, 0])
        maximize = bool(data["maximize"][0, 0])
        res = murty(C, k, maximize=maximize)
        if data["col4row"].size == 0:
            assert data["gain"][0, 0] == -1
            assert res.n_found == 0
            return
        m_costs = data["gain"].ravel()
        assert res.n_found == len(m_costs) == min(k, res.n_found)
        np.testing.assert_allclose(res.costs, m_costs, rtol=0, atol=COST_ATOL)
        m_sets = _kbest_pairs_matlab(data)
        for r, _pairs in zip(res.assignments, m_sets, strict=True):
            p_pairs = _pairs_pytcl(r.row_indices, r.col_indices)
            assert abs(_gain_of(C, p_pairs) - r.cost) <= COST_ATOL
        # the solution sets themselves are only forced where the cost is distinct
        for i in _distinct_ranks(list(m_costs)):
            r = res.assignments[i]
            assert _pairs_pytcl(r.row_indices, r.col_indices) == m_sets[i]
        # every returned hypothesis is a distinct assignment
        all_sets = [
            frozenset(_pairs_pytcl(r.row_indices, r.col_indices))
            for r in res.assignments
        ]
        assert len(set(all_sets)) == len(all_sets)

    @pytest.mark.matlab_validated
    def test_k_beyond_solution_count(self):
        # MATLAB truncates to the solutions that exist (docInf has 6, a 2x3
        # problem has 6); murty must agree on the count.
        for case, count in (("docInf_min_k100", 6), ("small2x3_min_k10", 6)):
            data = _load("assignment_kbest.csv")[case]
            res = murty(data["C"], int(data["k"][0, 0]))
            assert data["gain"].shape[0] == count
            assert res.n_found == count

    @pytest.mark.matlab_validated
    def test_tie_compares_cost(self):
        data = _load("assignment_kbest.csv")["tie3_min_k6"]
        res = murty(data["C"], 6)
        np.testing.assert_allclose(
            np.sort(res.costs), np.sort(data["gain"].ravel()), rtol=0, atol=COST_ATOL
        )
        np.testing.assert_allclose(data["gain"].ravel(), [3, 3, 4, 4, 4, 6])


def _tensor(data):
    n1, n2, n3 = (int(v) for v in data["dims"].ravel())
    return data["C"].reshape(n1, n2, n3)


def _exact_3d(C, maximize):
    """Exact optimum: enumerate injective j-maps, solve the (i, k) problem."""
    n1, n2, _ = C.shape
    best = None
    for js in itertools.permutations(range(n2), n1):
        sub = C[np.arange(n1), list(js), :]
        r, c = linear_sum_assignment(sub, maximize=maximize)
        v = sub[r, c].sum()
        if best is None or (v > best if maximize else v < best):
            best = v
    return best


def _tuple_cost(C, tuples):
    return sum(C[i, j, k] for i, j, k in tuples)


def _is_feasible(tuples, shape):
    t = np.asarray(tuples)
    return (
        len(t) == shape[0]
        and len(set(t[:, 0])) == len(t)
        and len(set(t[:, 1])) == len(t)
        and len(set(t[:, 2])) == len(t)
    )


def _certified_3d():
    """Cases where MATLAB converged with a zero duality gap (fStar == qStar)."""
    data = _load("assignment_3d.csv")
    return [
        c
        for c in sorted(data)
        if data[c]["exitCode"][0, 0] >= 0
        # measured fStar - qStar: exactly 0.0 on the certified cases, at least
        # 0.7 on every other case, so the threshold is far from either
        and abs(data[c]["fStar"][0, 0] - data[c]["qStar"][0, 0]) <= 1e-10
    ]


_CERTIFIED_3D = _certified_3d()
assert _CERTIFIED_3D == ["planted567_min", "rand345_min"]


class TestAssign3DAgainstMatlab:
    """assign3D and assign3d are both approximate (NP-hard), so identical
    results are not expected. Each must return a feasible
    assignment no better than the exact optimum, and MATLAB's dual bound
    qStar must not exceed it. Where MATLAB converged to a zero gap (it
    certifies the optimum), pytcl must reach the same cost."""

    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _cases("assignment_3d.csv"))
    def test_feasible_and_bounded_by_exact_optimum(self, case):
        data = _load("assignment_3d.csv")[case]
        C = _tensor(data)
        maximize = bool(data["maximize"][0, 0])
        exact = _exact_3d(C, maximize)
        sign = -1.0 if maximize else 1.0

        m_tuples = data["tuples"].T.astype(int) - 1
        f_star = data["fStar"][0, 0]
        q_star = data["qStar"][0, 0]
        assert _is_feasible(m_tuples, C.shape)
        assert abs(_tuple_cost(C, m_tuples) - f_star) <= COST3D_ATOL
        # MATLAB's bounds bracket the exact optimum
        assert sign * (f_star - exact) >= -COST3D_ATOL
        assert sign * (exact - q_star) >= -COST3D_ATOL

        res = assign3d(C, maximize=maximize)
        assert _is_feasible(res.tuples, C.shape)
        assert abs(_tuple_cost(C, res.tuples) - res.cost) <= COST3D_ATOL
        assert sign * (res.cost - exact) >= -COST3D_ATOL
        # pytcl is never worse than MATLAB (the migration-map claim)
        assert sign * (res.cost - f_star) <= COST3D_ATOL
        # pytcl's own certificate is a genuine bound on the same optimum
        assert abs(res.cost - exact) <= res.gap + COST3D_ATOL

    @pytest.mark.matlab_validated
    @pytest.mark.parametrize("case", _CERTIFIED_3D)
    def test_matches_matlab_when_matlab_is_certified_optimal(self, case):
        data = _load("assignment_3d.csv")[case]
        C = _tensor(data)
        res = assign3d(C, maximize=bool(data["maximize"][0, 0]))
        assert abs(res.cost - data["fStar"][0, 0]) <= COST3D_ATOL
        assert _pairs_pytcl_3d(res.tuples) == _pairs_pytcl_3d(
            data["tuples"].T.astype(int) - 1
        )


def _pairs_pytcl_3d(tuples):
    return {tuple(int(v) for v in t) for t in tuples}
