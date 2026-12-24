"""Tests for assignment algorithms and data association."""

import itertools
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pytcl.assignment_algorithms import (  # 2D Assignment
    Assignment3DResult,
    AssignmentResult,
    AssociationResult,
    KBestResult,
    assign2d,
    assign3d,
    assign3d_auction,
    assign3d_lagrangian,
    auction,
    chi2_gate_threshold,
    compute_association_cost,
    compute_gate_volume,
    decompose_to_2d,
    ellipsoidal_gate,
    gate_measurements,
    gated_gnn_association,
    gnn_association,
    greedy_3d,
    hungarian,
    kbest_assign2d,
    linear_sum_assignment,
    mahalanobis_distance,
    murty,
    nearest_neighbor,
    ranked_assignments,
    rectangular_gate,
)


class TestLinearSumAssignment:
    """Tests for linear_sum_assignment wrapper."""

    def test_basic_assignment(self):
        """Test basic 3x3 assignment."""
        cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
        row_ind, col_ind = linear_sum_assignment(cost)

        # Check shapes
        assert len(row_ind) == 3
        assert len(col_ind) == 3

        # Check that assignment is valid (one-to-one)
        assert len(set(row_ind)) == 3
        assert len(set(col_ind)) == 3

        # Check optimal cost
        total_cost = cost[row_ind, col_ind].sum()
        assert total_cost == 5  # Optimal: (0,1)=1, (1,0)=2, (2,2)=2

    def test_rectangular_matrix(self):
        """Test with more columns than rows."""
        cost = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
        row_ind, col_ind = linear_sum_assignment(cost)

        assert len(row_ind) == 2
        assert len(col_ind) == 2

    def test_maximize(self):
        """Test maximization mode."""
        cost = np.array([[1, 2], [2, 1]])
        row_ind, col_ind = linear_sum_assignment(cost, maximize=True)
        total_cost = cost[row_ind, col_ind].sum()
        assert total_cost == 4  # Maximize: (0,1)=2, (1,0)=2


class TestHungarian:
    """Tests for Hungarian algorithm."""

    def test_basic_assignment(self):
        """Test basic assignment with cost."""
        cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
        row_ind, col_ind, total_cost = hungarian(cost)

        assert total_cost == 5.0
        assert len(row_ind) == 3

    def test_maximize(self):
        """Test maximization."""
        cost = np.array([[1, 2], [2, 1]])
        row_ind, col_ind, total_cost = hungarian(cost, maximize=True)
        assert total_cost == 4.0


class TestAuction:
    """Tests for Auction algorithm."""

    def test_basic_assignment(self):
        """Test basic auction assignment."""
        cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
        row_ind, col_ind, total_cost = auction(cost)

        # Integer costs with the default epsilon < 1/n are solved exactly;
        # optimum 1 + 2 + 2 = 5 (scipy agrees).
        assert total_cost == 5
        assert sorted(zip(row_ind.tolist(), col_ind.tolist(), strict=True)) == [
            (0, 1),
            (1, 0),
            (2, 2),
        ]

    def test_maximize(self):
        """Test maximization mode."""
        cost = np.array([[1, 2], [2, 1]])
        row_ind, col_ind, total_cost = auction(cost, maximize=True)
        assert total_cost == 4

    @pytest.mark.parametrize("n", [5, 10])
    def test_price_war_completes_with_default_max_iter(self, n):
        """With the former fixed max_iter=1000 this returned n-1 rows at
        cost 0 against an optimum of 1000 (every assignment must use the
        last column)."""
        cost = np.zeros((n, n))
        cost[:, -1] = 1000.0
        row_ind, col_ind, total_cost = auction(cost)
        assert len(row_ind) == n
        assert sorted(col_ind.tolist()) == list(range(n))
        assert total_cost == 1000.0

    def test_exhausted_max_iter_raises(self):
        from pytcl.core.exceptions import ConvergenceError

        cost = np.zeros((5, 5))
        cost[:, -1] = 1000.0
        with pytest.raises(ConvergenceError, match="1 of 5 rows unassigned"):
            auction(cost, max_iter=1000)


class TestAssign2D:
    """Tests for assign2d with non-assignment cost."""

    def test_standard_assignment(self):
        """Test standard assignment (infinite non-assignment cost)."""
        cost = np.array([[1, 2], [2, 1]])
        result = assign2d(cost)

        assert isinstance(result, AssignmentResult)
        assert len(result.row_indices) == 2
        assert len(result.unassigned_rows) == 0
        assert len(result.unassigned_cols) == 0

    def test_with_non_assignment(self):
        """Test with finite non-assignment cost."""
        cost = np.array([[1, 10], [10, 1], [5, 5]])
        result = assign2d(cost, cost_of_non_assignment=3)

        # With non-assignment cost of 3, track 2 should be unassigned
        # since its minimum cost is 5 > 3
        assert 2 in result.unassigned_rows or len(result.row_indices) == 2

    def test_all_unassigned(self):
        """Test when all costs exceed non-assignment cost."""
        cost = np.array([[10, 10], [10, 10]])
        result = assign2d(cost, cost_of_non_assignment=1)

        # All should be unassigned since costs exceed threshold
        assert len(result.row_indices) == 0

    def test_maximize_reports_penalized_total(self):
        """Hand-worked: (0,0) = 10 with row 1 and column 1 left unassigned
        scores 10 - 3 - 3 = 4, beating the full assignment 10 - 50. The
        reported cost used to add +3 per non-assignment (16)."""
        cost = np.array([[10.0, 1.0], [1.0, -50.0]])
        result = assign2d(cost, cost_of_non_assignment=3.0, maximize=True)
        assert result.row_indices.tolist() == [0]
        assert result.col_indices.tolist() == [0]
        assert result.cost == 4.0

    @pytest.mark.parametrize("maximize", [False, True])
    def test_non_assignment_against_brute_force(self, maximize):
        import itertools

        def best_value(cost, c):
            n, m = cost.shape
            sign = 1.0 if maximize else -1.0
            best = -np.inf
            for k in range(min(n, m) + 1):
                for rows in itertools.combinations(range(n), k):
                    for cols in itertools.permutations(range(m), k):
                        value = sign * cost[list(rows), list(cols)].sum()
                        value -= c * (n + m - 2 * k)
                        best = max(best, value)
            return sign * best

        rng = np.random.default_rng(11 + maximize)
        for _ in range(40):
            shape = tuple(int(x) for x in rng.integers(1, 4, 2))
            cost = np.round(rng.uniform(-10, 10, shape))
            c = float(rng.integers(0, 6))
            result = assign2d(cost, cost_of_non_assignment=c, maximize=maximize)
            assert result.cost == pytest.approx(best_value(cost, c))


class TestMahalanobisDistance:
    """Tests for Mahalanobis distance computation."""

    def test_identity_covariance(self):
        """With identity covariance, should equal squared Euclidean distance."""
        innovation = np.array([3.0, 4.0])
        S = np.eye(2)
        d2 = mahalanobis_distance(innovation, S)
        assert_allclose(d2, 25.0)  # 3^2 + 4^2

    def test_scaled_covariance(self):
        """Test with scaled covariance."""
        innovation = np.array([2.0, 0.0])
        S = np.array([[4.0, 0.0], [0.0, 1.0]])
        d2 = mahalanobis_distance(innovation, S)
        assert_allclose(d2, 1.0)  # 2^2 / 4 = 1


class TestEllipsoidalGate:
    """Tests for ellipsoidal gating."""

    def test_inside_gate(self):
        """Measurement inside gate should pass."""
        innovation = np.array([1.0, 1.0])
        S = np.eye(2) * 4  # std dev = 2
        # d2 = 0.5, threshold = 9.21 for 99% confidence, 2D
        assert ellipsoidal_gate(innovation, S, gate_threshold=9.21)

    def test_outside_gate(self):
        """Measurement outside gate should fail."""
        innovation = np.array([10.0, 10.0])
        S = np.eye(2)
        # d2 = 200, way above threshold
        assert not ellipsoidal_gate(innovation, S, gate_threshold=9.21)


class TestRectangularGate:
    """Tests for rectangular gating."""

    def test_inside_gate(self):
        """Measurement inside rectangular gate should pass."""
        innovation = np.array([2.0, 1.0])
        S = np.array([[4.0, 0.0], [0.0, 1.0]])  # std devs: 2, 1
        # |2| <= 3*2 and |1| <= 3*1
        assert rectangular_gate(innovation, S, num_sigmas=3.0)

    def test_outside_gate(self):
        """Measurement outside gate should fail."""
        innovation = np.array([10.0, 0.0])
        S = np.eye(2)
        # |10| > 3*1
        assert not rectangular_gate(innovation, S, num_sigmas=3.0)


class TestGateMeasurements:
    """Tests for gating multiple measurements."""

    def test_gate_multiple(self):
        """Test gating multiple measurements."""
        z_pred = np.array([0.0, 0.0])
        S = np.eye(2)
        measurements = np.array([[0.5, 0.5], [5.0, 5.0], [1.0, -1.0]])

        valid_idx, dists = gate_measurements(z_pred, S, measurements, 9.21)

        # Measurements 0 and 2 should pass (d2 = 0.5 and 2.0)
        # Measurement 1 should fail (d2 = 50)
        assert 0 in valid_idx
        assert 2 in valid_idx
        assert 1 not in valid_idx

    def test_rectangular_gate_type(self):
        """Test rectangular gating mode."""
        z_pred = np.array([0.0, 0.0])
        S = np.eye(2)
        measurements = np.array([[2.0, 2.0], [5.0, 0.0]])

        valid_idx, _ = gate_measurements(
            z_pred, S, measurements, gate_threshold=3.0, gate_type="rectangular"
        )

        assert 0 in valid_idx  # |2| <= 3
        assert 1 not in valid_idx  # |5| > 3


class TestChi2GateThreshold:
    """Tests for chi-squared threshold computation."""

    def test_2d_99_percent(self):
        """Test 2D, 99% threshold."""
        threshold = chi2_gate_threshold(0.99, 2)
        assert_allclose(threshold, 9.21, rtol=0.01)

    def test_3d_99_percent(self):
        """Test 3D, 99% threshold."""
        threshold = chi2_gate_threshold(0.99, 3)
        assert_allclose(threshold, 11.34, rtol=0.01)


class TestComputeGateVolume:
    """Tests for gate volume computation."""

    def test_unit_covariance(self):
        """Test with unit covariance."""
        S = np.eye(2)
        threshold = chi2_gate_threshold(0.99, 2)
        volume = compute_gate_volume(S, threshold)

        # Volume should be positive and reasonable
        assert volume > 0
        # For 2D: V = pi * sqrt(det(S)) * gamma = pi * 1 * 9.21 ~ 29
        assert_allclose(volume, np.pi * threshold, rtol=0.01)


class TestNearestNeighbor:
    """Tests for nearest neighbor association."""

    def test_basic_association(self):
        """Test basic nearest neighbor."""
        cost = np.array([[1.0, 5.0], [4.0, 2.0]])
        result = nearest_neighbor(cost, gate_threshold=10.0)

        assert isinstance(result, AssociationResult)
        assert result.track_to_measurement[0] == 0  # Track 0 -> Meas 0
        assert result.track_to_measurement[1] == 1  # Track 1 -> Meas 1

    def test_with_gating(self):
        """Test with gate threshold."""
        cost = np.array([[1.0, 10.0], [10.0, 2.0]])
        result = nearest_neighbor(cost, gate_threshold=5.0)

        # Both assignments should be valid (costs 1 and 2 < 5)
        assert result.track_to_measurement[0] == 0
        assert result.track_to_measurement[1] == 1


class TestGNNAssociation:
    """Tests for GNN data association."""

    def test_basic_gnn(self):
        """Test basic GNN association."""
        cost = np.array([[1.0, 5.0, 2.0], [4.0, 2.0, 3.0]])
        result = gnn_association(cost, gate_threshold=10.0)

        # Should find globally optimal assignment
        assert result.total_cost == 3.0  # (0,0)=1 + (1,1)=2

    def test_with_non_assignment(self):
        """Test with non-assignment cost."""
        cost = np.array([[1.0, 10.0], [10.0, 1.0], [5.0, 5.0]])
        result = gnn_association(cost, cost_of_non_assignment=3.0)

        # Hand-worked: (0,0) + (1,1) + track 2 unassigned = 1 + 1 + 3 = 5;
        # giving track 2 a measurement costs 5 plus 3 for the track it
        # displaces, at least 9.
        assert result.track_to_measurement.tolist() == [0, 1, -1]
        assert result.total_cost == 2.0

    def test_gating_excludes(self):
        """Test that gating excludes high-cost assignments."""
        cost = np.array([[1.0, 100.0], [100.0, 2.0]])
        result = gnn_association(cost, gate_threshold=10.0)

        # Should assign (0,0) and (1,1)
        assert result.track_to_measurement[0] == 0
        assert result.track_to_measurement[1] == 1

    def test_track_with_no_gated_measurement_is_unassigned(self):
        """Used to raise 'cost matrix is infeasible' with the default
        cost_of_non_assignment=None."""
        cost = np.array([[1.0, 2.0], [100.0, 200.0]])
        result = gnn_association(cost, gate_threshold=10.0)
        assert result.track_to_measurement.tolist() == [0, -1]
        assert result.measurement_to_track.tolist() == [0, -1]
        assert result.total_cost == 1.0

    def test_gated_default_against_brute_force(self):
        """Oracle: enumerate every matching on gated pairs; keep the ones
        with the most pairs, then the cheapest."""
        import itertools

        def brute(cost, gate):
            n, m = cost.shape
            best = (0, 0.0)
            for k in range(1, min(n, m) + 1):
                for rows in itertools.combinations(range(n), k):
                    for cols in itertools.permutations(range(m), k):
                        vals = cost[list(rows), list(cols)]
                        if np.all(vals <= gate):
                            cand = (k, float(vals.sum()))
                            if cand[0] > best[0] or (
                                cand[0] == best[0] and cand[1] < best[1]
                            ):
                                best = cand
            return best

        rng = np.random.default_rng(12)
        for _ in range(60):
            shape = tuple(int(x) for x in rng.integers(1, 5, 2))
            cost = rng.uniform(0, 20, shape)
            result = gnn_association(cost, gate_threshold=8.0)
            n_pairs, total = brute(cost, 8.0)
            assert int(np.sum(result.track_to_measurement >= 0)) == n_pairs
            assert result.total_cost == pytest.approx(total)

    def test_gated_gnn_far_track_is_unassigned(self):
        predictions = np.array([[0.0, 0.0], [1000.0, 1000.0]])
        covariances = np.array([np.eye(2)] * 2)
        measurements = np.array([[0.1, 0.0], [0.0, 0.2]])
        result = gated_gnn_association(predictions, covariances, measurements)
        # Track 0 takes the nearer measurement (squared distance 0.01 vs
        # 0.04); track 1 is outside every gate.
        assert result.track_to_measurement.tolist() == [0, -1]
        assert result.total_cost == pytest.approx(0.01)


class TestComputeAssociationCost:
    """Tests for association cost computation."""

    def test_basic_cost(self):
        """Test basic cost computation."""
        predictions = np.array([[0.0, 1.0], [5.0, -1.0]])
        covariances = np.array([np.eye(2), np.eye(2)])
        measurements = np.array([[0.1], [4.9]])
        H = np.array([[1.0, 0.0]])

        costs = compute_association_cost(predictions, covariances, measurements, H)

        assert costs.shape == (2, 2)
        # Track 0 should be close to measurement 0
        assert costs[0, 0] < costs[0, 1]
        # Track 1 should be close to measurement 1
        assert costs[1, 1] < costs[1, 0]

    def test_default_measurement_model(self):
        """Test with default measurement model."""
        predictions = np.array([[1.0, 2.0], [3.0, 4.0]])
        covariances = np.array([np.eye(2), np.eye(2)])
        measurements = np.array([[1.1, 2.1], [3.1, 4.1]])

        costs = compute_association_cost(predictions, covariances, measurements)

        assert costs.shape == (2, 2)
        # Diagonal should have lower costs
        assert costs[0, 0] < costs[0, 1]
        assert costs[1, 1] < costs[1, 0]


class TestGatedGNNAssociation:
    """Tests for combined gated GNN association."""

    def test_basic_gated_gnn(self):
        """Test basic gated GNN."""
        predictions = np.array([[0.0, 1.0], [5.0, -1.0]])
        covariances = np.array([0.1 * np.eye(2), 0.1 * np.eye(2)])
        measurements = np.array([[0.1], [4.9]])
        H = np.array([[1.0, 0.0]])

        result = gated_gnn_association(
            predictions, covariances, measurements, H, gate_probability=0.99
        )

        assert isinstance(result, AssociationResult)
        # Should associate track 0 -> meas 0, track 1 -> meas 1
        assert result.track_to_measurement[0] == 0
        assert result.track_to_measurement[1] == 1


class TestIntegration:
    """Integration tests for full association pipeline."""

    def test_tracking_scenario(self):
        """Test a realistic tracking scenario."""
        # 3 tracks with predictions
        predictions = np.array([[10.0, 1.0], [20.0, -1.0], [30.0, 0.5]])
        covariances = np.array([np.eye(2) * 0.5 for _ in range(3)])

        # 4 measurements (one false alarm)
        measurements = np.array([[10.2], [19.8], [30.1], [50.0]])
        H = np.array([[1.0, 0.0]])

        # Compute costs
        costs = compute_association_cost(predictions, covariances, measurements, H)

        # Run GNN
        result = gnn_association(
            costs,
            gate_threshold=chi2_gate_threshold(0.99, 1),
            cost_of_non_assignment=5.0,
        )

        # Check associations
        assert result.track_to_measurement[0] == 0  # Track 0 -> Meas 0
        assert result.track_to_measurement[1] == 1  # Track 1 -> Meas 1
        assert result.track_to_measurement[2] == 2  # Track 2 -> Meas 2
        # Measurement 3 should be unassigned (false alarm)
        assert result.measurement_to_track[3] == -1


# =============================================================================
# K-Best 2D Assignment Tests
# =============================================================================


class TestMurty:
    """Tests for Murty's k-best algorithm."""

    def test_basic_kbest(self):
        """Test finding k best assignments."""
        cost = np.array([[10, 5, 13], [3, 15, 8], [12, 7, 9]])
        result = murty(cost, k=3)

        assert isinstance(result, KBestResult)
        assert result.n_found == 3
        assert len(result.assignments) == 3
        assert len(result.costs) == 3

        # Costs should be in ascending order
        assert np.all(np.diff(result.costs) >= 0)

        # First solution should be optimal
        row_ind, col_ind, opt_cost = hungarian(cost)
        assert_allclose(result.costs[0], opt_cost)

    def test_k_equals_one(self):
        """Test k=1 returns optimal solution."""
        cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
        result = murty(cost, k=1)

        assert result.n_found == 1
        assert_allclose(result.costs[0], 5.0)

    def test_k_larger_than_solutions(self):
        """Test when k exceeds number of possible solutions."""
        # 2x2 matrix has 2! = 2 possible assignments
        cost = np.array([[1, 2], [3, 4]])
        result = murty(cost, k=10)

        assert result.n_found == 2
        assert result.costs[0] == 5  # (0,0) + (1,1) = 1 + 4
        assert result.costs[1] == 5  # (0,1) + (1,0) = 2 + 3

    def test_maximize(self):
        """Test maximization mode."""
        cost = np.array([[1, 2], [2, 1]])
        result = murty(cost, k=2, maximize=True)

        # In max mode, should get 4 first (2+2), then 2 (1+1)
        # Both solutions have cost 3 due to matrix symmetry: (0,1)+(1,0)=4, (0,0)+(1,1)=2
        assert result.n_found == 2
        # First should be best for maximization
        assert result.costs[0] >= result.costs[1]

    def test_empty_matrix(self):
        """Test with k=0."""
        cost = np.array([[1, 2], [2, 1]])
        result = murty(cost, k=0)

        assert result.n_found == 0
        assert len(result.assignments) == 0


class TestKBestAssign2D:
    """Tests for kbest_assign2d with threshold."""

    def test_with_threshold(self):
        """Test early termination with cost threshold."""
        cost = np.array([[1, 5, 9], [4, 2, 8], [7, 6, 3]])
        result = kbest_assign2d(cost, k=10, cost_threshold=10)

        # Should stop when cost exceeds 10
        assert result.n_found >= 1
        assert all(c <= 10 for c in result.costs)

    def test_with_non_assignment(self):
        """Test with non-assignment cost."""
        cost = np.array([[1, 10], [10, 2], [5, 5]])
        result = kbest_assign2d(cost, k=5, cost_of_non_assignment=3)

        # Should find solutions allowing unassigned tracks
        assert result.n_found >= 1

    def test_no_threshold(self):
        """Test without threshold returns all k."""
        cost = np.array([[1, 2], [3, 4]])
        result = kbest_assign2d(cost, k=2)

        assert result.n_found == 2


class TestRankedAssignments:
    """Tests for ranked_assignments convenience function."""

    def test_basic_ranking(self):
        """Test basic ranked enumeration."""
        cost = np.array([[10, 5], [3, 15]])
        result = ranked_assignments(cost, max_assignments=5)

        assert result.n_found >= 1
        # Costs should be sorted
        assert np.all(np.diff(result.costs) >= 0)

    def test_with_threshold(self):
        """Test with cost threshold."""
        cost = np.array([[1, 10], [10, 2]])
        result = ranked_assignments(cost, max_assignments=10, cost_threshold=5)

        assert result.n_found >= 1
        assert all(c <= 5 for c in result.costs)


# =============================================================================
# 3D Assignment Tests
# =============================================================================


class TestGreedy3D:
    """Tests for greedy 3D assignment."""

    def test_basic_greedy(self):
        """Test basic greedy assignment."""
        np.random.seed(42)
        cost = np.random.rand(4, 4, 4)
        result = greedy_3d(cost)

        assert isinstance(result, Assignment3DResult)
        # Dense finite costs always admit a full greedy match -- unlike
        # `shape[0] <= 4`, this fails on an empty result.
        assert result.tuples.shape == (4, 3)
        assert result.converged

    def test_maximize(self):
        """Test maximization mode."""
        cost = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        result = greedy_3d(cost, maximize=True)

        # Should pick high-cost entries
        assert result.cost >= 8  # At least one high entry

    def test_rectangular_tensor(self):
        """Test with non-cubic tensor."""
        cost = np.random.rand(3, 4, 5)
        result = greedy_3d(cost)

        # Max assignments is min dimension, and dense finite costs always
        # reach it -- unlike `shape[0] <= 3`, this fails on an empty result.
        assert result.tuples.shape == (3, 3)

    def test_all_infeasible_reports_not_converged(self):
        result = greedy_3d(np.full((3, 3, 3), np.inf))
        assert len(result.tuples) == 0
        assert not result.converged

    def test_nan_cost_raises(self):
        cost = np.ones((3, 3, 3))
        cost[0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            greedy_3d(cost)

    def test_picks_the_correct_tuples_and_cost_by_hand(self):
        """cost[i, j, k] = 4i + 2j + k over (2, 2, 2): (0,0,0)=0 is the
        unique global minimum, taking it leaves only (1,1,1)=7 as a valid
        second pick (i=1, j=1, k=1 are the only indices left) -- so the
        greedy and optimal answers coincide here: [(0,0,0), (1,1,1)],
        cost 0 + 7 = 7.
        """
        cost = np.arange(8, dtype=float).reshape(2, 2, 2)
        result = greedy_3d(cost)
        assert result.tuples.tolist() == [[0, 0, 0], [1, 1, 1]]
        assert result.cost == pytest.approx(7.0)

    @pytest.mark.parametrize("shape", [(0, 3, 3), (3, 0, 3), (3, 3, 0)])
    def test_zero_size_is_vacuously_converged(self, shape):
        """A zero-size tensor has no possible assignment to begin with --
        that is trivially solved, not a failure."""
        result = greedy_3d(np.zeros(shape))
        assert result.tuples.shape == (0, 3)
        assert result.converged


class TestDecomposeTo2D:
    """Tests for 2D decomposition method."""

    def test_basic_decomposition(self):
        """Test basic decomposition."""
        np.random.seed(42)
        cost = np.random.rand(5, 5, 5)
        result = decompose_to_2d(cost)

        assert isinstance(result, Assignment3DResult)
        # Dense finite costs are never infeasible, so every slice should be
        # assigned -- unlike `shape[0] <= 5`, this fails on an empty result.
        assert result.tuples.shape[0] == 5
        assert result.converged

    @staticmethod
    def _brute_force_decomposition(cost, fixed_dimension):
        """Enumerate every matching of each slice's free (j, k) block.

        Per slice: take the minimum-total-cost matching of the still-free
        rows and columns, keep its single cheapest pair, retire that row and
        column, and move to the next slice (the documented heuristic).
        """
        moved = np.moveaxis(cost, fixed_dimension, 0)
        n_fixed, n_j, n_k = moved.shape
        free_j, free_k = list(range(n_j)), list(range(n_k))
        picks = []
        for i in range(n_fixed):
            if not free_j or not free_k:
                break
            size = min(len(free_j), len(free_k))
            best = None
            for js in itertools.combinations(free_j, size):
                for ks in itertools.permutations(free_k, size):
                    total = sum(moved[i, j, k] for j, k in zip(js, ks, strict=True))
                    if best is None or total < best[0]:
                        best = (total, list(zip(js, ks, strict=True)))
            j, k = min(best[1], key=lambda jk: moved[i, jk[0], jk[1]])
            picks.append((i, j, k))
            free_j.remove(j)
            free_k.remove(k)
        order = {
            0: (0, 1, 2),
            1: (1, 0, 2),
            2: (1, 2, 0),
        }[fixed_dimension]
        tuples = np.array([[p[o] for o in order] for p in picks], dtype=np.intp)
        total = sum(moved[p] for p in picks)
        return tuples, total

    @pytest.mark.parametrize("fixed_dimension", [0, 1, 2])
    def test_different_fixed_dimensions(self, fixed_dimension):
        """Slices equal a brute-force enumeration on a seeded 4x3x2 tensor."""
        cost = np.random.default_rng(20261028).random((4, 3, 2))

        result = decompose_to_2d(cost, fixed_dimension=fixed_dimension)
        tuples, total = self._brute_force_decomposition(cost, fixed_dimension)

        np.testing.assert_array_equal(result.tuples, tuples)
        np.testing.assert_allclose(result.cost, total, rtol=1e-14, atol=0)

    def test_infeasible_slice_is_skipped_not_fatal(self):
        cost = np.ones((3, 3, 3))
        cost[0] = np.inf
        result = decompose_to_2d(cost)
        assert len(result.tuples) == 2
        assert all(t[0] != 0 for t in result.tuples)
        assert result.cost == pytest.approx(2.0)

    def test_middle_infeasible_slice_does_not_drop_later_slices(self):
        cost = np.ones((3, 3, 3))
        cost[1] = np.inf
        result = decompose_to_2d(cost)
        assert {t[0] for t in result.tuples} == {0, 2}

    def test_all_slices_infeasible_reports_not_converged(self):
        result = decompose_to_2d(np.full((3, 3, 3), np.inf))
        assert not result.converged

    def test_nan_cost_raises_rather_than_being_treated_as_infeasible(self):
        """scipy raises ValueError for both a NaN entry and a genuinely
        infeasible (all-inf) row/column; treating every ValueError as
        infeasibility would silently skip a NaN-poisoned slice too and
        return a confident partial answer over it. NaN must raise."""
        cost = np.ones((3, 3, 3))
        cost[0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            decompose_to_2d(cost)

    @pytest.mark.parametrize("maximize, sentinel", [(False, -np.inf), (True, np.inf)])
    def test_favorable_direction_inf_is_included_not_swallowed(
        self, maximize, sentinel
    ):
        """scipy raises the identical "invalid numeric entries" ValueError
        for a NaN entry and for an infinity in the favorable direction for
        this mode (-inf minimizing, +inf maximizing). Only NaN is invalid
        input -- a favorable-direction inf marks the single best possible
        pairing in that slice and must be kept, not dropped by the
        ValueError swallow meant for genuine infeasibility.

        cost[0, 0, 0] is the sole favorable-direction entry; the other 8
        entries in slice 0 and all of slices 1-2 are 1.0, so the only
        possible complete answer is the diagonal, with slice 0 costing the
        sentinel itself.
        """
        cost = np.ones((3, 3, 3))
        cost[0, 0, 0] = sentinel
        result = decompose_to_2d(cost, maximize=maximize)
        assert result.tuples.tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
        assert result.cost == sentinel
        assert result.converged

    @pytest.mark.parametrize("finite", [1.0, 1e300, 1e308, np.finfo(np.float64).max])
    def test_favorable_inf_survives_alongside_enormous_finite_costs(self, finite):
        """The sentinel substituted for a favorable inf must not overflow.

        An earlier form scaled it from the observed magnitude
        (max|finite| * 1e6 + 1e6), which overflows back to inf once the
        finite costs pass about 1e302 -- restoring the exact slice-drop the
        substitution exists to prevent, with only numpy's generic overflow
        warning as a signal. Measured at finite=1e308 under that form: 2
        tuples instead of 3, with (0, 0, 0) dropped.

        The finfo.max row is weaker than the others: the sentinel then
        equals every finite entry rather than exceeding it, so (0, 0, 0)
        is chosen by scipy's tie-breaking, not because the favorable inf
        stayed strictly favorable. It still proves no overflow occurs.
        """
        cost = np.full((3, 3, 3), finite)
        cost[0, 0, 0] = np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = decompose_to_2d(cost, maximize=True)
        assert result.tuples.tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
        assert result.converged

    def test_picks_the_correct_tuples_and_cost_by_hand(self):
        """A (3, 3, 3) tensor of 9s with the diagonal set to 1, 2, 3: each
        slice's unique minimum is its own diagonal entry, and taking it
        never conflicts with a later slice (each uses a fresh j and k), so
        the decomposition's greedy per-slice pick is also optimal here:
        [(0,0,0), (1,1,1), (2,2,2)], cost 1 + 2 + 3 = 6.
        """
        cost = np.full((3, 3, 3), 9.0)
        cost[0, 0, 0] = 1.0
        cost[1, 1, 1] = 2.0
        cost[2, 2, 2] = 3.0
        result = decompose_to_2d(cost)
        assert result.tuples.tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
        assert result.cost == pytest.approx(6.0)

    @pytest.mark.parametrize("shape", [(0, 3, 3), (3, 0, 3), (3, 3, 0)])
    def test_zero_size_is_vacuously_converged(self, shape):
        """A zero-size tensor has no possible assignment to begin with --
        that is trivially solved, not a failure."""
        result = decompose_to_2d(np.zeros(shape))
        assert result.tuples.shape == (0, 3)
        assert result.converged


class TestAssign3DLagrangian:
    """Tests for Lagrangian relaxation 3D assignment."""

    def test_zero_iteration_budget_returns_the_greedy_solution(self):
        """``max_iter=0`` reported one iteration and an empty assignment."""
        cost = np.arange(27, dtype=float).reshape(3, 3, 3)
        result = assign3d_lagrangian(cost, max_iter=0)
        assert result.n_iterations == 0
        assert not result.converged
        assert result.gap == np.inf
        np.testing.assert_array_equal(result.tuples, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        assert result.cost == 39.0

    def test_negative_iteration_budget_raises(self):
        with pytest.raises(ValueError, match="max_iter must be non-negative"):
            assign3d_lagrangian(np.zeros((2, 2, 2)), max_iter=-1)

    def test_basic_lagrangian(self):
        """Test basic Lagrangian relaxation."""
        np.random.seed(42)
        cost = np.random.rand(4, 4, 4)
        result = assign3d_lagrangian(cost, max_iter=50)

        assert isinstance(result, Assignment3DResult)
        assert result.tuples.shape == (4, 3)
        for d in range(3):
            assert sorted(result.tuples[:, d].tolist()) == [0, 1, 2, 3]
        assert result.cost == pytest.approx(float(cost[tuple(result.tuples.T)].sum()))
        assert result.n_iterations <= 50

    def test_rectangular_uses_every_index_of_smallest_axis(self):
        """Shape (2, 4, 3): two tuples, no index reused; the optimum
        (brute-forced: tuples (0, 1, 2) and (1, 3, 0), cost 1 + 1 = 2) is
        certified."""
        cost = np.full((2, 4, 3), 9.0)
        cost[0, 1, 2] = 1.0
        cost[1, 3, 0] = 1.0
        cost[0, 3, 0] = 0.5  # tempting, but blocks tuple (1, 3, 0)
        result = assign3d_lagrangian(cost, max_iter=100)
        assert result.tuples.tolist() == [[0, 1, 2], [1, 3, 0]]
        assert result.cost == 2.0
        assert result.converged

    def test_convergence(self):
        """Test that algorithm can converge."""
        # Simple problem with clear optimal solution
        cost = np.full((3, 3, 3), 100.0)
        for i in range(3):
            cost[i, i, i] = 1.0

        result = assign3d_lagrangian(cost, max_iter=100, tol=0.1)

        assert result.cost == 3.0
        assert result.converged

    def test_maximize(self):
        """Test maximization mode."""
        cost = np.random.rand(3, 3, 3)
        result_min = assign3d_lagrangian(cost, maximize=False)
        result_max = assign3d_lagrangian(cost, maximize=True)

        # Maximization should find higher cost
        assert result_max.cost >= result_min.cost


class TestAssign3DAuction:
    """Tests for auction-based 3D assignment."""

    def test_basic_auction(self):
        """Test basic auction assignment."""
        np.random.seed(42)
        cost = np.random.rand(4, 4, 4)
        result = assign3d_auction(cost, max_iter=500)

        assert isinstance(result, Assignment3DResult)
        assert result.tuples.shape[0] <= 4

    def test_convergence(self):
        """Test that auction can converge."""
        cost = np.random.rand(3, 3, 3)
        result = assign3d_auction(cost, max_iter=1000)

        # Should have made some assignments
        assert result.tuples.shape[0] >= 1

    def test_zero_iteration_budget(self):
        """``max_iter=0`` raised UnboundLocalError; it now skips bidding and
        falls through to the greedy completion."""
        cost = np.arange(27, dtype=float).reshape(3, 3, 3)
        result = assign3d_auction(cost, max_iter=0)
        assert result.n_iterations == 0
        assert not result.converged
        np.testing.assert_array_equal(result.tuples, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        assert result.cost == 0.0 + 13.0 + 26.0

    def test_negative_iteration_budget_raises(self):
        with pytest.raises(ValueError, match="max_iter must be non-negative"):
            assign3d_auction(np.zeros((2, 2, 2)), max_iter=-1)


class TestAssign3D:
    """Tests for unified assign3d interface."""

    @pytest.mark.parametrize("method", ["greedy", "decompose", "lagrangian", "auction"])
    def test_every_method_rejects_nan(self, method):
        """All four methods must agree that NaN is invalid input.

        `_reject_nan_cost` is shared precisely so the four cannot drift
        apart. Before it was wired into all four, `method="auction"`
        returned two tuples at cost 2.0 on this tensor -- a cost computed
        over a row it could not read -- while greedy and decompose raised.
        """
        cost = np.ones((3, 3, 3))
        cost[0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            assign3d(cost, method=method)

    @pytest.mark.parametrize("method", ["greedy", "decompose", "lagrangian", "auction"])
    @pytest.mark.parametrize("maximize", [False, True])
    def test_inf_is_still_accepted_as_a_forbidden_pairing(self, maximize, method):
        """inf means "this pairing is not allowed" and must keep working,
        using the sentinel that is unfavorable for the mode: +inf when
        minimizing, -inf when maximizing (the favorable direction means
        the opposite -- an infinitely good pairing -- and is covered
        separately in TestDecomposeTo2D).

        The NaN guard must not catch it. lagrangian is the one method that
        raises here, and it did so before the guard existed -- scipy calls
        a slice with a fully-infinite row infeasible, in both directions.
        """
        forbidden = -np.inf if maximize else np.inf
        cost = np.ones((3, 3, 3))
        cost[0] = forbidden
        if method == "lagrangian":
            with pytest.raises(ValueError, match="infeasible"):
                assign3d(cost, method=method, maximize=maximize)
        else:
            result = assign3d(cost, method=method, maximize=maximize)
            assert result.cost == pytest.approx(2.0)
            assert all(t[0] != 0 for t in result.tuples)

    @pytest.mark.parametrize("method", ["greedy", "decompose", "lagrangian", "auction"])
    @pytest.mark.parametrize("shape", [(0, 3, 3), (3, 0, 3), (3, 3, 0)])
    def test_zero_size_problem_is_vacuously_converged_for_every_method(
        self, shape, method
    ):
        """A cost tensor with any dimension 0 has no possible assignment to
        begin with -- that is trivially solved, not a failure, and all
        four methods must agree. `assign3d_auction` and `assign3d_lagrangian`
        used to crash outright on such input (an empty-array reduction in
        each one's setup, independent of the `converged` predicate fix
        applied to `greedy_3d` and `decompose_to_2d`).
        """
        result = assign3d(np.zeros(shape), method=method)
        assert result.tuples.shape == (0, 3)
        assert result.converged

    @pytest.mark.parametrize("method", ["greedy", "decompose", "lagrangian", "auction"])
    def test_all_infeasible_tensor_is_reported_by_every_method(self, method):
        """Defect test: auction crashed with "zero-size array to reduction
        operation maximum" on an all-inf tensor, where greedy and decompose
        return converged=False and lagrangian raises "infeasible"."""
        cost = np.full((3, 3, 3), np.inf)
        if method == "lagrangian":
            with pytest.raises(ValueError, match="infeasible"):
                assign3d(cost, method=method)
        else:
            result = assign3d(cost, method=method)
            assert result.tuples.shape == (0, 3)
            assert not result.converged

    def test_lagrangian_method(self):
        """Test Lagrangian method selection."""
        cost = np.random.rand(4, 4, 4)
        result = assign3d(cost, method="lagrangian")

        assert isinstance(result, Assignment3DResult)

    def test_auction_method(self):
        """Test auction method selection."""
        cost = np.random.rand(4, 4, 4)
        result = assign3d(cost, method="auction")

        assert isinstance(result, Assignment3DResult)

    def test_greedy_method(self):
        """Test greedy method selection."""
        cost = np.random.rand(4, 4, 4)
        result = assign3d(cost, method="greedy")

        assert isinstance(result, Assignment3DResult)

    def test_decompose_method(self):
        """Test decompose method selection."""
        cost = np.random.rand(4, 4, 4)
        result = assign3d(cost, method="decompose")

        assert isinstance(result, Assignment3DResult)

    def test_invalid_method(self):
        """Test invalid method raises error."""
        cost = np.random.rand(3, 3, 3)
        with pytest.raises(ValueError, match=r"Unknown method"):
            assign3d(cost, method="invalid")

    def test_comparison_of_methods(self):
        """Compare different methods on same problem."""
        np.random.seed(42)
        cost = np.random.rand(4, 4, 4) * 10

        result_greedy = assign3d(cost, method="greedy")
        result_decompose = assign3d(cost, method="decompose")
        result_lagrangian = assign3d(cost, method="lagrangian", max_iter=100)
        result_auction = assign3d(cost, method="auction", max_iter=1000)

        # All should produce valid assignments with correct shape
        for name, result in [
            ("greedy", result_greedy),
            ("decompose", result_decompose),
            ("lagrangian", result_lagrangian),
            ("auction", result_auction),
        ]:
            assert result.tuples.shape[1] == 3, f"{name} has wrong tuple shape"
            # Check that assignments are within bounds
            if result.tuples.shape[0] > 0:
                assert np.all(result.tuples[:, 0] < 4), f"{name} has out-of-bounds i"
                assert np.all(result.tuples[:, 1] < 4), f"{name} has out-of-bounds j"
                assert np.all(result.tuples[:, 2] < 4), f"{name} has out-of-bounds k"

        # Greedy and decompose should always produce valid (no duplicate) assignments
        for name, result in [
            ("greedy", result_greedy),
            ("decompose", result_decompose),
        ]:
            if result.tuples.shape[0] > 0:
                assert len(set(result.tuples[:, 0])) == result.tuples.shape[0], (
                    f"{name} has duplicate i"
                )
                assert len(set(result.tuples[:, 1])) == result.tuples.shape[0], (
                    f"{name} has duplicate j"
                )
                assert len(set(result.tuples[:, 2])) == result.tuples.shape[0], (
                    f"{name} has duplicate k"
                )


class TestAssignment3DResult:
    """Tests for Assignment3DResult structure."""

    def test_result_attributes(self):
        """Test that all result attributes are present."""
        cost = np.random.rand(3, 3, 3)
        result = assign3d(cost)

        assert hasattr(result, "tuples")
        assert hasattr(result, "cost")
        assert hasattr(result, "converged")
        assert hasattr(result, "n_iterations")
        assert hasattr(result, "gap")

    def test_empty_result(self):
        """Test handling of problem with no valid assignments."""
        # All infinite costs
        cost = np.full((3, 3, 3), np.inf)
        result = greedy_3d(cost)

        # Should handle gracefully
        assert result.tuples.shape[0] == 0 or result.cost == 0.0


class TestGatingUncoveredPaths:
    """The three paths in gating.py no test executed (JIT-disabled measure).

    The dimension dispatch in ``mahalanobis_distance`` sends n <= 10 through
    inverse-based kernels and larger problems through ``np.linalg.solve``;
    only the kernel side was tested. ``gate_measurements`` had never seen a
    single 1-D measurement, nor run with diagnostics enabled while rejecting
    something -- the logging branch.
    """

    def test_mahalanobis_solve_path_for_large_dimension(self):
        """n = 11 crosses the n <= 10 boundary into the solve branch."""
        from pytcl.assignment_algorithms.gating import mahalanobis_distance

        nu = np.ones(11)
        S = np.eye(11) * 2.0
        assert mahalanobis_distance(nu, S) == pytest.approx(11 / 2.0)

        # agreement with the kernel side at the boundary, same quadratic form
        nu10 = np.arange(1.0, 11.0)
        S10 = np.diag(np.arange(1.0, 11.0))
        expected = float(nu10 @ np.linalg.solve(S10, nu10))
        assert mahalanobis_distance(nu10, S10) == pytest.approx(expected)

    def test_gate_measurements_accepts_a_single_1d_measurement(self):
        from pytcl.assignment_algorithms.gating import gate_measurements

        result = gate_measurements(
            np.array([1.0, 2.0]),  # predicted measurement
            np.eye(2) * 0.1,  # innovation covariance
            np.array([1.05, 2.1]),  # ONE measurement, passed 1-D
            gate_threshold=9.21,
        )
        assert list(result[0]) == [0]

    def test_rejection_logging_branch_runs_under_diagnostics(self):
        """Lines 381-383: the debug emission when measurements are rejected."""
        from pytcl.assignment_algorithms.gating import gate_measurements
        from pytcl.diagnostics import disable_debug_logging, enable_debug_logging

        enable_debug_logging()
        try:
            result = gate_measurements(
                np.array([1.0, 2.0]),
                np.eye(2) * 0.1,
                np.array([[100.0, 100.0], [1.0, 2.0]]),
                gate_threshold=9.21,
            )
            assert list(result[0]) == [1]  # far measurement rejected
        finally:
            disable_debug_logging()
