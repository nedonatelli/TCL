"""Tests for network flow assignment module.

Optimality is checked against ``scipy.optimize.linear_sum_assignment``;
network structure against the layout documented in
``assignment_to_flow_network`` (source 0, workers 1..m, tasks m+1..m+n,
sink m+n+1).
"""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from pytcl.assignment_algorithms.network_flow import (
    FlowEdge,
    FlowStatus,
    MinCostFlowResult,
    assignment_from_flow_solution,
    assignment_to_flow_network,
    min_cost_assignment_via_flow,
    min_cost_flow_simplex,
    min_cost_flow_successive_shortest_paths,
)

SOLVERS = [min_cost_flow_successive_shortest_paths, min_cost_flow_simplex]


def scipy_optimum(cost: np.ndarray) -> float:
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].sum())


def assert_optimal_assignment(cost: np.ndarray, assignment, total) -> None:
    """Full-size, one-to-one, cost consistent, and equal to scipy's optimum."""
    assert assignment.shape == (min(cost.shape), 2)
    assert len(set(assignment[:, 0].tolist())) == len(assignment)
    assert len(set(assignment[:, 1].tolist())) == len(assignment)
    assert total == pytest.approx(float(cost[assignment[:, 0], assignment[:, 1]].sum()))
    assert total == pytest.approx(scipy_optimum(cost), abs=1e-9)


class TestFlowNetworkFormulation:
    """Tests for converting assignments to flow networks."""

    def test_network_layout(self):
        cost_matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        edges, supplies, node_names = assignment_to_flow_network(cost_matrix)

        # m source arcs + m*n worker-task arcs + n sink arcs
        assert len(edges) == 2 + 6 + 3
        assert all(isinstance(e, FlowEdge) for e in edges)
        assert supplies.tolist() == [2.0, 0, 0, 0, 0, 0, -2.0]
        assert node_names.tolist() == [
            "source",
            "worker_0",
            "worker_1",
            "task_0",
            "task_1",
            "task_2",
            "sink",
        ]
        worker_task = {
            (e.from_node, e.to_node): e.cost
            for e in edges
            if 1 <= e.from_node <= 2 and 3 <= e.to_node <= 5
        }
        for i in range(2):
            for j in range(3):
                assert worker_task[(i + 1, 3 + j)] == cost_matrix[i, j]
        assert all(e.capacity == 1.0 for e in edges)
        assert all(e.cost == 0.0 for e in edges if e.from_node == 0 or e.to_node == 6)

    def test_assignment_to_flow_balanced_supplies(self):
        cost_matrix = np.arange(9.0).reshape(3, 3)
        _, supplies, _ = assignment_to_flow_network(cost_matrix)
        assert np.sum(supplies) == 0.0


class TestMinCostFlowSolvers:
    """Both solvers against scipy, including negative and mixed-sign costs."""

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_status_flow_and_cost(self, solver):
        cost_matrix = np.array([[1.0, 5.0], [4.0, 2.0]])
        edges, supplies, _ = assignment_to_flow_network(cost_matrix)
        result = solver(edges, supplies)

        assert isinstance(result, MinCostFlowResult)
        assert result.status == FlowStatus.OPTIMAL
        assert result.cost == 3.0
        # Unit flow on source arcs, the diagonal, and sink arcs only.
        used = {
            (e.from_node, e.to_node)
            for e, f in zip(edges, result.flow, strict=True)
            if f > 0
        }
        assert used == {(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)}

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_flow_conservation(self, solver):
        cost_matrix = np.random.default_rng(3).uniform(-5, 10, (4, 4))
        edges, supplies, _ = assignment_to_flow_network(cost_matrix)
        result = solver(edges, supplies)

        net = supplies.copy()
        for e, f in zip(edges, result.flow, strict=True):
            net[e.from_node] -= f
            net[e.to_node] += f
        np.testing.assert_allclose(net, 0.0, atol=1e-12)
        assert np.all(result.flow >= -1e-12)
        assert np.all(result.flow <= 1.0 + 1e-12)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_audit_mixed_sign_case(self, solver):
        """SSP returned one pair, cost -3, status OPTIMAL; optimum is -4."""
        cost_matrix = np.array([[-1.0, -1.0], [7.0, -3.0]])
        edges, supplies, _ = assignment_to_flow_network(cost_matrix)
        result = solver(edges, supplies)
        assert result.status == FlowStatus.OPTIMAL
        assert result.cost == pytest.approx(-4.0)

    @pytest.mark.parametrize("solver", SOLVERS)
    def test_flows_nonnegative_and_cost_optimal(self, solver):
        """Reverse arcs must only cancel existing flow (regression).

        The relaxation previously treated zero-flow reverse arcs as
        traversable at negative cost, producing negative flows and
        cost -7.0 on this matrix instead of the optimal 3.0.
        """
        cost_matrix = np.array([[1.0, 5.0], [4.0, 2.0]])
        edges, supplies, _ = assignment_to_flow_network(cost_matrix)
        result = solver(edges, supplies)

        assert result.status == FlowStatus.OPTIMAL
        assert np.all(np.asarray(result.flow) >= -1e-9)
        assert result.cost == pytest.approx(scipy_optimum(cost_matrix))

    def test_negative_cycle_is_rejected(self):
        edges = [
            FlowEdge(0, 1, 1.0, 1.0),
            FlowEdge(1, 2, 1.0, -3.0),
            FlowEdge(2, 1, 1.0, 1.0),
        ]
        supplies = np.array([1.0, 0.0, -1.0])
        with pytest.raises(ValueError, match="negative-cost cycle"):
            min_cost_flow_successive_shortest_paths(edges, supplies)

    def test_zero_capacity_edge_closing_a_negative_cycle_is_ignored(self):
        """The 1 -> 2 -> 1 cycle costs -2 but its return arc has no capacity,
        so no flow can circulate; scipy's LP optimum is -4."""
        from scipy.optimize import linprog

        edges = [
            FlowEdge(0, 1, 2.0, 1.0),
            FlowEdge(1, 2, 2.0, -3.0),
            FlowEdge(2, 1, 0.0, 1.0),
            FlowEdge(0, 2, 1.0, 5.0),
        ]
        supplies = np.array([2.0, 0.0, -2.0])
        incidence = np.zeros((3, len(edges)))
        for i, e in enumerate(edges):
            incidence[e.from_node, i] += 1.0
            incidence[e.to_node, i] -= 1.0
        lp = linprog(
            [e.cost for e in edges],
            A_eq=incidence,
            b_eq=supplies,
            bounds=[(0.0, e.capacity) for e in edges],
        )
        result = min_cost_flow_successive_shortest_paths(edges, supplies)
        assert result.status == FlowStatus.OPTIMAL
        assert result.cost == pytest.approx(lp.fun)

    def test_empty_network(self):
        result = min_cost_flow_successive_shortest_paths([], np.array([]))
        assert result.status == FlowStatus.OPTIMAL
        assert result.cost == 0.0
        assert result.flow.shape == (0,)


class TestFlowStatusEnum:
    def test_flow_status_values(self):
        assert [(s.name, s.value) for s in FlowStatus] == [
            ("OPTIMAL", 0),
            ("UNBOUNDED", 1),
            ("INFEASIBLE", 2),
            ("TIMEOUT", 3),
        ]


class TestAssignmentFromFlow:
    def test_extracts_used_worker_task_edges(self):
        cost_matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        edges, _, _ = assignment_to_flow_network(cost_matrix)
        flow = np.zeros(len(edges))
        for k, e in enumerate(edges):
            if (e.from_node, e.to_node) in {(1, 5), (2, 3)}:
                flow[k] = 1.0
        assignment, cost = assignment_from_flow_solution(flow, edges, cost_matrix.shape)
        assert sorted(assignment.tolist()) == [[0, 2], [1, 0]]
        assert cost == 3.0 + 4.0

    def test_empty_flow_gives_empty_assignment(self):
        cost_matrix = np.ones((2, 2))
        edges, _, _ = assignment_to_flow_network(cost_matrix)
        assignment, cost = assignment_from_flow_solution(
            np.zeros(len(edges)), edges, cost_matrix.shape
        )
        assert assignment.shape == (0, 2)
        assert cost == 0.0


class TestMinCostAssignmentViaFlow:
    """The high-level function against scipy's linear_sum_assignment."""

    @pytest.mark.parametrize("use_simplex", [True, False])
    @pytest.mark.parametrize(
        "cost",
        [
            np.array([[1.0, 100.0], [100.0, 1.0]]),
            np.array([[-1.0, -2.0], [-3.0, -4.0]]),
            np.array([[-1.0, 2.0], [3.0, -4.0]]),
            np.array([[5.0]]),
            np.array([[1e6, 1e7], [1e7, 1e6]]),
            np.array([[1e-6, 1e-5], [1e-5, 1e-6]]),
            np.zeros((3, 3)),
            np.ones((3, 3)),
            np.array([[100.0, 100.0, 1.0], [1.0, 100.0, 100.0], [100.0, 1.0, 100.0]]),
            np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        ],
        ids=lambda c: "x".join(map(str, c.shape)) + f"_{c.flat[0]:g}",
    )
    def test_fixed_cases(self, cost, use_simplex):
        assignment, total = min_cost_assignment_via_flow(cost, use_simplex=use_simplex)
        assert_optimal_assignment(cost, assignment, total)

    @pytest.mark.parametrize("use_simplex", [True, False])
    def test_random_mixed_sign_rectangular(self, use_simplex):
        """21 of 200 such matrices were wrong before Bellman-Ford potentials
        (use_simplex=False)."""
        rng = np.random.default_rng(7)
        for _ in range(200):
            shape = tuple(int(x) for x in rng.integers(1, 7, 2))
            cost = rng.uniform(-5, 10, shape)
            assignment, total = min_cost_assignment_via_flow(
                cost, use_simplex=use_simplex
            )
            assert_optimal_assignment(cost, assignment, total)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
