"""
Two-dimensional assignment algorithms.

This module provides algorithms for solving the 2D assignment (bipartite matching)
problem, which is fundamental to data association in target tracking.
"""

from typing import NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment as scipy_lsa

from pytcl.core.exceptions import ConvergenceError


class AssignmentResult(NamedTuple):
    """Result of a 2D assignment problem.

    Attributes
    ----------
    row_indices : ndarray
        Indices of assigned rows.
    col_indices : ndarray
        Indices of assigned columns (col_indices[i] is assigned to row_indices[i]).
    cost : float
        Total assignment cost.
    unassigned_rows : ndarray
        Indices of unassigned rows.
    unassigned_cols : ndarray
        Indices of unassigned columns.
    """

    row_indices: NDArray[np.intp]
    col_indices: NDArray[np.intp]
    cost: float
    unassigned_rows: NDArray[np.intp]
    unassigned_cols: NDArray[np.intp]


def linear_sum_assignment(
    cost_matrix: ArrayLike,
    maximize: bool = False,
) -> Tuple[NDArray[np.intp], NDArray[np.intp]]:
    """
    Solve the linear sum assignment problem (wrapper around scipy).

    Parameters
    ----------
    cost_matrix : array_like
        Cost matrix of shape (n, m).
    maximize : bool, optional
        If True, solve maximization problem instead of minimization.

    Returns
    -------
    row_ind : ndarray
        Row indices of optimal assignment.
    col_ind : ndarray
        Column indices of optimal assignment.

    Examples
    --------
    >>> cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    >>> row_ind, col_ind = linear_sum_assignment(cost)
    >>> row_ind
    array([0, 1, 2])
    >>> col_ind
    array([1, 0, 2])
    >>> cost[row_ind, col_ind].sum()
    5

    Notes
    -----
    This is a thin wrapper around scipy.optimize.linear_sum_assignment
    for API consistency.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    return scipy_lsa(cost, maximize=maximize)


def hungarian(
    cost_matrix: ArrayLike,
    maximize: bool = False,
) -> Tuple[NDArray[np.intp], NDArray[np.intp], float]:
    """
    Solve 2D assignment for the minimum (or maximum) total cost.

    This calls ``scipy.optimize.linear_sum_assignment``, a shortest
    augmenting path (modified Jonker-Volgenant) method after Crouse (2016),
    the same family as MATLAB's ``assign2D``. It returns the same optimum as
    MATLAB's ``assign2DHungarian`` (an O(n^4) Hungarian implementation) but
    is not a transcription of it.

    Parameters
    ----------
    cost_matrix : array_like
        Cost matrix of shape (n, m). Can be rectangular.
    maximize : bool, optional
        If True, solve maximization problem (default: False).

    Returns
    -------
    row_ind : ndarray
        Row indices of optimal assignment.
    col_ind : ndarray
        Column indices of optimal assignment.
    total_cost : float
        Total cost of the assignment.

    Examples
    --------
    >>> cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    >>> row_ind, col_ind, total_cost = hungarian(cost)
    >>> total_cost
    5.0

    Notes
    -----
    Time complexity is O(n^3) for an n x n matrix.

    References
    ----------
    - Crouse, D.F., "On Implementing 2D Rectangular Assignment Algorithms",
      IEEE Trans. Aerospace and Electronic Systems, 2016.
    - Kuhn, H.W., "The Hungarian Method for the assignment problem",
      Naval Research Logistics Quarterly, 1955.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    row_ind, col_ind = scipy_lsa(cost, maximize=maximize)
    total_cost = cost[row_ind, col_ind].sum()
    return row_ind, col_ind, total_cost


def auction(
    cost_matrix: ArrayLike,
    epsilon: Optional[float] = None,
    max_iter: Optional[int] = None,
    maximize: bool = False,
) -> Tuple[NDArray[np.intp], NDArray[np.intp], float]:
    """
    Solve 2D assignment using the Auction algorithm.

    The auction algorithm is an iterative method that can be faster than
    Hungarian for sparse problems and is naturally parallelizable.

    Parameters
    ----------
    cost_matrix : array_like
        Cost matrix of shape (n, m).
    epsilon : float, optional
        Price increment. If None, uses 1/(n+1) where n is matrix size.
    max_iter : int, optional
        Maximum bidding rounds. Each round lets every unassigned row bid
        once. The rounds needed grow with the cost range divided by
        ``epsilon``, so the default is ``n * (ceil(R / epsilon) + 1)``,
        where ``n = min(cost_matrix.shape)`` and ``R`` is the range of the
        finite costs. On the price-war matrix ``C = zeros((n, n))``,
        ``C[:, -1] = 1000`` with the default ``epsilon``, the rounds needed
        were 18001, 87993 and 378001 for n = 5, 10, 20, against defaults of
        30005, 110010 and 420020; the former fixed default of 1000 returned
        a partial assignment for all three.
    maximize : bool, optional
        If True, solve maximization problem (default: False).

    Returns
    -------
    row_ind : ndarray
        Row indices of the assignment.
    col_ind : ndarray
        Column indices of the assignment.
    total_cost : float
        Total cost of the assignment.

    Raises
    ------
    ConvergenceError
        If some row is still unassigned after ``max_iter`` rounds. A partial
        assignment is never returned.

    Examples
    --------
    >>> cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    >>> row_ind, col_ind, total_cost = auction(cost)
    >>> float(total_cost)
    5.0

    Notes
    -----
    The auction algorithm treats rows as "bidders" and columns as "objects".
    Each iteration, unassigned bidders bid for their most desirable objects,
    and objects are assigned to the highest bidder.

    **The result is epsilon-optimal, not optimal.** This docstring used to call
    it an optimal assignment (gh-20). The auction algorithm terminates when no
    bidder can improve by more than ``epsilon``, so the returned cost may
    exceed the true minimum by up to ``n * epsilon`` for an ``n``-row problem.

    The bound is achieved exactly: for integer costs with
    ``epsilon < 1/n`` the gap is smaller than one unit, so the assignment is
    genuinely optimal. Both the bound and that integer-cost guarantee were
    verified during the v2 audit. For real-valued costs, scale epsilon down or
    use ``hungarian`` when exactness matters more than speed.

    See Also
    --------
    hungarian : Exact O(n^3) assignment.

    References
    ----------
    - Bertsekas, D.P., "The auction algorithm: A distributed relaxation
      method for the assignment problem", Annals of Operations Research, 1988.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)

    if maximize:
        cost = -cost

    n, m = cost.shape

    if n > m:
        # Transpose to ensure n <= m
        cost = cost.T
        n, m = m, n
        transposed = True
    else:
        transposed = False

    if epsilon is None:
        epsilon = 1.0 / (n + 1)

    if max_iter is None:
        finite = cost[np.isfinite(cost)]
        cost_range = float(finite.max() - finite.min()) if finite.size else 0.0
        max_iter = n * (int(np.ceil(cost_range / epsilon)) + 1)

    # Prices for each column (object)
    prices = np.zeros(m, dtype=np.float64)

    # Assignment: assignment[i] = j means row i is assigned to column j
    # -1 means unassigned
    assignment = np.full(n, -1, dtype=np.intp)

    # Reverse assignment: which row is assigned to each column
    reverse_assignment = np.full(m, -1, dtype=np.intp)

    for _ in range(max_iter):
        # Find unassigned rows
        unassigned = np.where(assignment == -1)[0]
        if len(unassigned) == 0:
            break

        for i in unassigned:
            # Compute values: value[j] = -cost[i,j] - prices[j]
            values = -cost[i, :] - prices

            # Find best and second best using argpartition (O(n) vs O(n log n))
            if len(values) >= 2:
                # Get indices of top 2 values
                top2_idx = np.argpartition(values, -2)[-2:]
                # Determine which is best and second best
                if values[top2_idx[0]] > values[top2_idx[1]]:
                    best_j = top2_idx[0]
                    second_value = values[top2_idx[1]]
                else:
                    best_j = top2_idx[1]
                    second_value = values[top2_idx[0]]
                best_value = values[best_j]
            else:
                best_j = np.argmax(values)
                best_value = values[best_j]
                second_value = -np.inf

            # Bid increment
            bid = best_value - second_value + epsilon

            # Update price
            prices[best_j] += bid

            # If column was assigned, unassign it
            old_owner = reverse_assignment[best_j]
            if old_owner >= 0:
                assignment[old_owner] = -1

            # Assign row i to column best_j
            assignment[i] = best_j
            reverse_assignment[best_j] = i

    n_unassigned = int(np.sum(assignment == -1))
    if n_unassigned:
        raise ConvergenceError(
            f"auction left {n_unassigned} of {n} rows unassigned after "
            f"max_iter={max_iter} bidding rounds; raise max_iter (the rounds "
            "needed grow with the cost range divided by epsilon)",
            algorithm="auction",
            iterations=max_iter,
            max_iterations=max_iter,
        )

    # Build result
    row_ind = np.arange(n)
    col_ind = assignment

    if transposed:
        row_ind, col_ind = col_ind, row_ind
        cost = cost.T

    total_cost = cost[row_ind, col_ind].sum()

    if maximize:
        total_cost = -total_cost

    return row_ind, col_ind, total_cost


def assign2d(
    cost_matrix: ArrayLike,
    cost_of_non_assignment: float = np.inf,
    maximize: bool = False,
) -> AssignmentResult:
    """
    Solve 2D assignment with cost of non-assignment.

    This extends the basic assignment problem to allow tracks and
    measurements to remain unassigned at a specified cost.

    Parameters
    ----------
    cost_matrix : array_like
        Cost matrix of shape (n_tracks, n_measurements).
    cost_of_non_assignment : float, optional
        Cost for leaving a track or measurement unassigned.
        If inf, all must be assigned (default: inf). When ``maximize`` is
        True it is a penalty: each unassigned row or column contributes
        ``-cost_of_non_assignment`` to the maximized total and to ``cost``.
    maximize : bool, optional
        If True, solve maximization problem (default: False).

    Returns
    -------
    result : AssignmentResult
        Named tuple containing:
        - row_indices: Indices of assigned rows (tracks)
        - col_indices: Indices of assigned columns (measurements)
        - cost: Total assignment cost
        - unassigned_rows: Indices of unassigned rows
        - unassigned_cols: Indices of unassigned columns

    Examples
    --------
    >>> cost = np.array([[1, 10], [10, 1], [5, 5]])
    >>> result = assign2d(cost, cost_of_non_assignment=3)
    >>> result.row_indices
    array([0, 1])
    >>> result.col_indices
    array([0, 1])
    >>> result.unassigned_rows
    array([2])

    Notes
    -----
    The algorithm augments the cost matrix with dummy rows and columns
    representing non-assignment options, then solves the augmented problem.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n, m = cost.shape

    if np.isinf(cost_of_non_assignment):
        # Standard assignment - must assign everything possible
        row_ind, col_ind = scipy_lsa(cost, maximize=maximize)
        total_cost = cost[row_ind, col_ind].sum()

        all_rows = set(range(n))
        all_cols = set(range(m))
        assigned_rows = set(row_ind)
        assigned_cols = set(col_ind)

        return AssignmentResult(
            row_indices=row_ind,
            col_indices=col_ind,
            cost=total_cost,
            unassigned_rows=np.array(sorted(all_rows - assigned_rows), dtype=np.intp),
            unassigned_cols=np.array(sorted(all_cols - assigned_cols), dtype=np.intp),
        )

    # Augment cost matrix with non-assignment options
    # New matrix is (n+m) x (n+m)
    # Top-left: original cost matrix
    # Top-right: diagonal with cost_of_non_assignment (row i not assigned)
    # Bottom-left: diagonal with cost_of_non_assignment (col j not assigned)
    # Bottom-right: zeros

    aug_size = n + m
    if maximize:
        # For maximization, non-assignment has negative cost
        non_assign_cost = -cost_of_non_assignment
        fill_value = -np.inf
    else:
        non_assign_cost = cost_of_non_assignment
        fill_value = np.inf

    aug_cost = np.full((aug_size, aug_size), fill_value, dtype=np.float64)

    # Original costs
    aug_cost[:n, :m] = cost

    # Row non-assignment (top-right diagonal)
    for i in range(n):
        aug_cost[i, m + i] = non_assign_cost

    # Column non-assignment (bottom-left diagonal)
    for j in range(m):
        aug_cost[n + j, j] = non_assign_cost

    # Bottom-right: zeros (dummy-to-dummy)
    aug_cost[n:, m:] = 0

    # Solve augmented problem
    row_ind, col_ind = scipy_lsa(aug_cost, maximize=maximize)

    # Extract real assignments
    real_assignments_mask = (row_ind < n) & (col_ind < m)
    assigned_row_ind = row_ind[real_assignments_mask]
    assigned_col_ind = col_ind[real_assignments_mask]

    # Compute cost
    total_cost = cost[assigned_row_ind, assigned_col_ind].sum()

    # Add non-assignment costs with the sign the optimization used: when
    # maximizing, each non-assignment contributes -cost_of_non_assignment.
    n_unassigned_rows = n - len(assigned_row_ind)
    n_unassigned_cols = m - len(assigned_col_ind)
    total_cost += (n_unassigned_rows + n_unassigned_cols) * non_assign_cost

    # Find unassigned
    all_rows = set(range(n))
    all_cols = set(range(m))
    unassigned_rows = np.array(sorted(all_rows - set(assigned_row_ind)), dtype=np.intp)
    unassigned_cols = np.array(sorted(all_cols - set(assigned_col_ind)), dtype=np.intp)

    return AssignmentResult(
        row_indices=assigned_row_ind,
        col_indices=assigned_col_ind,
        cost=total_cost,
        unassigned_rows=unassigned_rows,
        unassigned_cols=unassigned_cols,
    )


__all__ = [
    "AssignmentResult",
    "linear_sum_assignment",
    "hungarian",
    "auction",
    "assign2d",
]
