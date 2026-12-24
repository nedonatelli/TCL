"""Unit tests for N-dimensional assignment algorithms.

Tests cover:
- 4D and higher dimensional assignment problems
- Greedy algorithm heuristics
- Lagrangian relaxation solver
- Auction algorithm
- Cost tensor validation
- Conflict detection
"""

import itertools

import numpy as np
import pytest

from pytcl.assignment_algorithms.nd_assignment import (
    AssignmentNDResult,
    SparseCostTensor,
    assignment_nd,
    auction_assignment_nd,
    detect_dimension_conflicts,
    greedy_assignment_nd,
    greedy_assignment_nd_sparse,
    relaxation_assignment_nd,
    validate_cost_tensor,
)


def brute_force_optimum(cost: np.ndarray) -> float:
    """Exact optimum over ``min(shape)`` tuples with no index reused in any
    dimension, by enumeration (small tensors only)."""
    r = min(cost.shape)
    best = np.inf
    for first in itertools.combinations(range(cost.shape[0]), r):
        for rest in itertools.product(
            *[itertools.permutations(range(n), r) for n in cost.shape[1:]]
        ):
            best = min(best, float(cost[(first, *rest)].sum()))
    return best


def assert_full_and_feasible(assignments: np.ndarray, shape: tuple) -> None:
    assert assignments.shape == (min(shape), len(shape))
    assert not detect_dimension_conflicts(assignments, shape)


class TestCostTensorValidation:
    """Test cost tensor validation."""

    def test_validate_2d_tensor(self):
        """Test validation of 2D cost tensor."""
        cost = np.random.randn(5, 5)
        dims = validate_cost_tensor(cost)

        assert dims == (5, 5)

    def test_validate_3d_tensor(self):
        """Test validation of 3D cost tensor."""
        cost = np.random.randn(3, 4, 5)
        dims = validate_cost_tensor(cost)

        assert dims == (3, 4, 5)

    def test_validate_4d_tensor(self):
        """Test validation of 4D cost tensor."""
        cost = np.random.randn(2, 3, 4, 5)
        dims = validate_cost_tensor(cost)

        assert dims == (2, 3, 4, 5)

    def test_validate_empty_tensor(self):
        """Test validation rejects empty tensor."""
        cost = np.array([])

        with pytest.raises(
            ValueError, match=r"Cost tensor must have at least 2 dimensions, got 1"
        ):
            validate_cost_tensor(cost)

    def test_validate_nan_tensor(self):
        """Test validation accepts NaN values (caller responsibility)."""
        cost = np.array([[1.0, np.nan], [3.0, 4.0]])

        # Validation function doesn't check for NaN - it's caller's responsibility
        dims = validate_cost_tensor(cost)
        assert dims == (2, 2)

    def test_validate_inf_tensor(self):
        """Test validation accepts infinite values (caller responsibility)."""
        cost = np.array([[1.0, np.inf], [3.0, 4.0]])

        # Validation function doesn't check for Inf - it's caller's responsibility
        dims = validate_cost_tensor(cost)
        assert dims == (2, 2)


class TestDimensionConflictDetection:
    """Test dimension conflict detection."""

    def test_no_conflicts_2d(self):
        """Test 2D assignment with no conflicts."""
        assignments = np.array([[0, 0], [1, 1]])
        dims = (2, 2)

        has_conflict = detect_dimension_conflicts(assignments, dims)
        assert not has_conflict

    def test_conflict_repeated_row(self):
        """Test 4D assignment with repeated first dimension."""
        assignments = np.array([[0, 0, 0, 0], [0, 1, 1, 1]])
        dims = (2, 2, 2, 2)

        has_conflict = detect_dimension_conflicts(assignments, dims)
        assert has_conflict

    def test_conflict_repeated_column(self):
        """Test 4D assignment with repeated column dimension."""
        assignments = np.array([[0, 0, 0, 0], [1, 0, 1, 1]])
        dims = (2, 2, 2, 2)

        has_conflict = detect_dimension_conflicts(assignments, dims)
        assert has_conflict

    def test_valid_3d_assignment(self):
        """Test valid 3D assignment."""
        assignments = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        dims = (3, 3, 3)

        has_conflict = detect_dimension_conflicts(assignments, dims)
        assert not has_conflict


class TestGreedyAssignment:
    """Greedy is a heuristic: feasible, full-size, and honest about its gap."""

    def test_greedy_picks_cheapest_tuples_in_order(self):
        # Hand-worked: sorted entries 1 (0,0), 2 (1,1) are compatible; then
        # 3 (1,2) and 4 (2,1) conflict with row/col 1; 9 (2,2) completes it.
        cost = np.array([[1.0, 50.0, 60.0], [70.0, 2.0, 3.0], [80.0, 4.0, 9.0]])
        result = greedy_assignment_nd(cost)
        assert result.assignments.tolist() == [[0, 0], [1, 1], [2, 2]]
        assert result.cost == 12.0

    def test_greedy_respects_max_assignments(self):
        result = greedy_assignment_nd(np.arange(100.0).reshape(10, 10), 3)
        assert result.assignments.tolist() == [[0, 0], [1, 1], [2, 2]]

    @pytest.mark.parametrize("shape", [(3, 3, 1), (2, 3, 2, 3), (3, 2, 2, 2, 2)])
    def test_greedy_feasible_and_bounded_below_by_optimum(self, shape):
        rng = np.random.default_rng(len(shape))
        for _ in range(10):
            cost = rng.uniform(-5, 10, shape)
            result = greedy_assignment_nd(cost)
            assert_full_and_feasible(result.assignments, shape)
            assert result.cost >= brute_force_optimum(cost) - 1e-9

    def test_greedy_claims_no_bound(self):
        """The audit's (3, 2, 3) case: greedy cost 6.00 vs optimum 0.88,
        reported as converged with gap 0. A heuristic has no lower bound."""
        rng = np.random.default_rng(0)
        result = greedy_assignment_nd(rng.random((3, 2, 3)))
        assert result.gap == np.inf


class TestRelaxationAssignment:
    """Lagrangian relaxation against brute-force enumeration."""

    def test_two_dimensional_matches_scipy(self):
        from scipy.optimize import linear_sum_assignment

        rng = np.random.default_rng(1)
        for shape in [(4, 4), (3, 5), (5, 2)]:
            cost = rng.normal(size=shape)
            rows, cols = linear_sum_assignment(cost)
            result = relaxation_assignment_nd(cost)
            assert result.converged
            assert result.cost == pytest.approx(float(cost[rows, cols].sum()))

    def test_audit_case_does_not_reuse_an_index(self):
        """Shape (3, 3, 1) returned [[0,0,0],[1,2,0],[2,1,0]]: index 0 of
        the last axis used three times."""
        cost = np.random.default_rng(2).uniform(0, 10, (3, 3, 1))
        result = relaxation_assignment_nd(cost)
        assert_full_and_feasible(result.assignments, cost.shape)
        assert result.cost == pytest.approx(brute_force_optimum(cost))

    @pytest.mark.parametrize(
        "shape",
        [(3, 3, 1), (3, 2, 3), (2, 3, 3), (3, 2, 3, 2), (2, 2, 3, 3), (3, 3, 3, 2)],
    )
    def test_feasible_valid_bound_and_honest_certificate(self, shape):
        rng = np.random.default_rng(sum(shape))
        for _ in range(15):
            cost = np.round(rng.uniform(-5, 10, shape))
            result = relaxation_assignment_nd(cost, max_iterations=100)
            optimum = brute_force_optimum(cost)
            assert_full_and_feasible(result.assignments, shape)
            assert result.cost == pytest.approx(
                float(cost[tuple(result.assignments.T)].sum())
            )
            assert result.gap >= -1e-9
            assert result.cost - result.gap <= optimum + 1e-9
            if result.converged:
                assert result.cost == pytest.approx(optimum, abs=1e-6)

    def test_obvious_diagonal_is_certified(self):
        cost = np.full((3, 3, 3, 3), 50.0)
        for i in range(3):
            cost[i, i, i, i] = -1.0
        result = relaxation_assignment_nd(cost)
        assert result.converged
        assert result.cost == pytest.approx(-3.0)
        assert result.assignments.tolist() == [[i] * 4 for i in range(3)]


class TestAuctionAssignment:
    """Auction is a heuristic: feasible, full-size, and honest about its gap."""

    def test_auction_2d_simple(self):
        cost = np.array([[1.0, 100.0], [100.0, 1.0]])
        result = auction_assignment_nd(cost, max_iterations=100, epsilon=0.01)
        assert result.assignments.tolist() == [[0, 0], [1, 1]]
        assert result.cost == 2.0

    @pytest.mark.parametrize("shape", [(3, 3), (3, 3, 1), (2, 3, 3, 2)])
    def test_auction_feasible_and_claims_no_bound(self, shape):
        rng = np.random.default_rng(len(shape) + 7)
        for _ in range(10):
            cost = rng.uniform(-5, 10, shape)
            result = auction_assignment_nd(cost, max_iterations=50, epsilon=0.1)
            assert_full_and_feasible(result.assignments, shape)
            assert result.cost >= brute_force_optimum(cost) - 1e-9
            assert result.gap == np.inf
            assert result.n_iterations == 50


class TestResultDataStructure:
    """Test AssignmentNDResult NamedTuple."""

    def test_result_fields(self):
        result = greedy_assignment_nd(np.array([[0.0, 1.0], [1.0, 0.0]]))
        assert AssignmentNDResult._fields == (
            "assignments",
            "cost",
            "converged",
            "n_iterations",
            "gap",
        )
        assert result.assignments.tolist() == [[0, 0], [1, 1]]
        assert result.cost == 0.0
        assert result.n_iterations == 1

    def test_result_immutability(self):
        """Test that result is immutable (NamedTuple)."""
        cost = np.ones((2, 2))
        result = greedy_assignment_nd(cost, max_assignments=2)

        with pytest.raises(AttributeError):
            result.cost = 0.0


class TestSparseCostTensor:
    """Test SparseCostTensor class for sparse n-D assignment."""

    def test_sparse_tensor_creation(self):
        """Test creating a sparse cost tensor."""
        dims = (3, 3, 3)
        indices = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        costs = np.array([1.0, 2.0, 3.0])

        sparse = SparseCostTensor(dims, indices, costs)

        assert sparse.dims == dims
        assert sparse.n_valid == 3
        assert sparse.default_cost == np.inf

    def test_sparse_tensor_get_cost(self):
        """Test getting cost from sparse tensor."""
        dims = (3, 3)
        indices = np.array([[0, 0], [1, 1]])
        costs = np.array([1.0, 2.0])

        sparse = SparseCostTensor(dims, indices, costs, default_cost=100.0)

        assert sparse.get_cost((0, 0)) == 1.0
        assert sparse.get_cost((1, 1)) == 2.0
        assert sparse.get_cost((0, 1)) == 100.0  # Default cost

    def test_sparse_tensor_sparsity(self):
        """Test sparsity calculation."""
        dims = (10, 10)
        indices = np.array([[0, 0], [1, 1], [2, 2]])
        costs = np.array([1.0, 2.0, 3.0])

        sparse = SparseCostTensor(dims, indices, costs)

        assert sparse.sparsity == 3 / 100

    def test_sparse_tensor_memory_savings(self):
        """Test memory savings calculation."""
        dims = (10, 10, 10)  # 1000 elements
        indices = np.array([[0, 0, 0], [1, 1, 1]])  # 2 elements
        costs = np.array([1.0, 2.0])

        sparse = SparseCostTensor(dims, indices, costs)

        # Should have significant memory savings
        assert sparse.memory_savings > 0.9  # >90% savings

    def test_sparse_tensor_to_dense(self):
        """Test converting sparse tensor to dense."""
        dims = (3, 3)
        indices = np.array([[0, 0], [1, 1], [2, 2]])
        costs = np.array([1.0, 2.0, 3.0])

        sparse = SparseCostTensor(dims, indices, costs, default_cost=np.inf)
        dense = sparse.to_dense()

        assert dense.shape == dims
        assert dense[0, 0] == 1.0
        assert dense[1, 1] == 2.0
        assert dense[2, 2] == 3.0
        assert np.isinf(dense[0, 1])

    def test_sparse_tensor_from_dense(self):
        """Test creating sparse tensor from dense array."""
        dense = np.array([[1.0, np.inf], [np.inf, 2.0]])

        sparse = SparseCostTensor.from_dense(dense, threshold=1e10)

        assert sparse.dims == (2, 2)
        assert sparse.n_valid == 2
        assert sparse.get_cost((0, 0)) == 1.0
        assert sparse.get_cost((1, 1)) == 2.0

    def test_sparse_tensor_roundtrip(self):
        """Test dense -> sparse -> dense roundtrip."""
        original = np.random.randn(4, 4)
        original[original > 0.5] = np.inf  # Make some entries sparse

        sparse = SparseCostTensor.from_dense(original, threshold=1e10)
        recovered = sparse.to_dense()

        # Finite values should match
        finite_mask = np.isfinite(original)
        np.testing.assert_array_almost_equal(
            original[finite_mask], recovered[finite_mask]
        )


class TestGreedyAssignmentNDSparse:
    """Test sparse greedy assignment algorithm."""

    def test_sparse_greedy_simple(self):
        """Test sparse greedy on simple problem."""
        dims = (3, 3)
        indices = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [1, 0]])
        costs = np.array([1.0, 1.0, 1.0, 10.0, 10.0])

        sparse = SparseCostTensor(dims, indices, costs)
        result = greedy_assignment_nd_sparse(sparse, max_assignments=3)

        assert isinstance(result, AssignmentNDResult)
        assert result.cost <= 3.0  # Optimal is diagonal

    def test_sparse_greedy_respects_max_assignments(self):
        """Test sparse greedy respects max_assignments."""
        dims = (10, 10)
        indices = np.array([[i, i] for i in range(10)])
        costs = np.ones(10)

        sparse = SparseCostTensor(dims, indices, costs)
        result = greedy_assignment_nd_sparse(sparse, max_assignments=3)

        assert result.assignments.shape[0] <= 3

    def test_sparse_greedy_4d(self):
        """Test sparse greedy on 4D problem."""
        dims = (3, 3, 3, 3)
        # Create diagonal entries
        indices = np.array([[i, i, i, i] for i in range(3)])
        costs = np.array([1.0, 2.0, 3.0])

        sparse = SparseCostTensor(dims, indices, costs)
        result = greedy_assignment_nd_sparse(sparse, max_assignments=3)

        assert result.assignments.shape[1] == 4
        assert result.cost <= 6.0

    def test_sparse_greedy_no_valid_entries(self):
        """Test sparse greedy with no valid entries."""
        dims = (3, 3)
        indices = np.empty((0, 2), dtype=np.intp)
        costs = np.empty(0)

        sparse = SparseCostTensor(dims, indices, costs)
        result = greedy_assignment_nd_sparse(sparse, max_assignments=3)

        assert result.assignments.shape[0] == 0
        assert result.cost == 0.0


class TestAssignmentNDUnified:
    """Test unified assignment_nd interface."""

    def test_assignment_nd_auto_dense(self):
        """Test assignment_nd with auto method on dense array."""
        cost = np.random.randn(3, 3)

        result = assignment_nd(cost, method="auto", max_assignments=3)

        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
        assert result.converged
        assert result.cost == pytest.approx(float(cost[rows, cols].sum()))

    def test_assignment_nd_auto_sparse(self):
        """Test assignment_nd with auto method on sparse tensor."""
        dims = (3, 3)
        indices = np.array([[0, 0], [1, 1], [2, 2]])
        costs = np.array([1.0, 2.0, 3.0])
        sparse = SparseCostTensor(dims, indices, costs)

        result = assignment_nd(sparse, method="auto", max_assignments=3)

        assert isinstance(result, AssignmentNDResult)

    def test_assignment_nd_greedy_dense(self):
        """Test assignment_nd with greedy method on dense array."""
        cost = np.random.randn(3, 3)

        result = assignment_nd(cost, method="greedy", max_assignments=3)

        assert isinstance(result, AssignmentNDResult)

    def test_assignment_nd_greedy_sparse(self):
        """Test assignment_nd with greedy method on sparse tensor."""
        dims = (3, 3)
        indices = np.array([[0, 0], [1, 1], [2, 2]])
        costs = np.array([1.0, 2.0, 3.0])
        sparse = SparseCostTensor(dims, indices, costs)

        result = assignment_nd(sparse, method="greedy", max_assignments=3)

        assert isinstance(result, AssignmentNDResult)

    def test_assignment_nd_relaxation(self):
        """Test assignment_nd with relaxation method."""
        cost = np.random.randn(3, 3)

        result = assignment_nd(
            cost, method="relaxation", max_iterations=100, tolerance=1e-6
        )

        assert isinstance(result, AssignmentNDResult)

    def test_assignment_nd_auction(self):
        """Test assignment_nd with auction method."""
        cost = np.random.randn(3, 3)

        result = assignment_nd(cost, method="auction", max_iterations=100, epsilon=0.01)

        assert isinstance(result, AssignmentNDResult)

    def test_assignment_nd_invalid_method(self):
        """Test assignment_nd with invalid method raises error."""
        cost = np.random.randn(3, 3)

        with pytest.raises(ValueError, match="Unknown method"):
            assignment_nd(cost, method="invalid_method")

    def test_assignment_nd_sparse_equivalent_to_dense(self):
        """Test sparse and dense give similar results on same problem."""
        # Create a small dense cost matrix
        dense_cost = np.array([[1.0, 10.0, 10.0], [10.0, 2.0, 10.0], [10.0, 10.0, 3.0]])

        # Convert to sparse
        sparse_cost = SparseCostTensor.from_dense(dense_cost, threshold=5.0)

        result_dense = assignment_nd(dense_cost, method="greedy", max_assignments=3)
        result_sparse = assignment_nd(sparse_cost, method="greedy", max_assignments=3)

        # Both should find the diagonal solution (optimal)
        assert result_dense.cost <= 6.0
        assert result_sparse.cost <= 6.0


@pytest.mark.parametrize("solver", [relaxation_assignment_nd, auction_assignment_nd])
def test_zero_iteration_budget_returns_the_greedy_solution(solver):
    """``max_iterations=0`` made the relaxation report one iteration with an
    empty assignment and the auction raise UnboundLocalError."""
    cost = np.arange(27, dtype=float).reshape(3, 3, 3)
    result = solver(cost, max_iterations=0)
    assert result.n_iterations == 0
    assert not result.converged
    assert result.gap == np.inf
    np.testing.assert_array_equal(result.assignments, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    assert result.cost == 39.0


@pytest.mark.parametrize("solver", [relaxation_assignment_nd, auction_assignment_nd])
def test_negative_iteration_budget_raises(solver):
    with pytest.raises(ValueError, match="max_iterations must be non-negative"):
        solver(np.zeros((2, 2, 2)), max_iterations=-1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
