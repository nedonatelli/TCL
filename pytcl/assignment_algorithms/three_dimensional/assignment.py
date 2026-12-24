"""
Three-dimensional assignment algorithms.

This module provides algorithms for solving the 3D assignment (axial 3-index
assignment) problem, which arises in multi-sensor data fusion and multi-scan
target tracking.

The 3D assignment problem extends the 2D problem to three dimensions:
given a cost tensor C[i,j,k], find an assignment that minimizes the total
cost subject to the constraint that each index appears in at most one
selected tuple.
"""

from typing import Any, List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment as scipy_lsa


class Assignment3DResult(NamedTuple):
    """Result of a 3D assignment problem.

    Attributes
    ----------
    tuples : ndarray
        Array of shape (n_assignments, 3) containing assigned index tuples.
        Each row is (i, j, k) representing an assignment.
    cost : float
        Total assignment cost.
    converged : bool
        Meaning depends on the method. For the iterative relaxation
        (:func:`assign3d_lagrangian`), whether the optimality gap fell
        below ``tol``. For :func:`assign3d_auction`, whether every row
        found a bid-assigned pair within ``max_iter`` (the completion
        pass below it can still fill in unmatched rows regardless). For
        the non-iterative heuristics (:func:`greedy_3d`,
        :func:`decompose_to_2d`), whether at least one tuple was
        assigned at all; ``False`` means the cost tensor yielded no
        feasible assignment whatsoever, not that the returned assignment
        (if any) is suboptimal.
    n_iterations : int
        Number of iterations used (for iterative methods).
    gap : float
        Optimality gap (upper_bound - lower_bound) for relaxation methods.
    """

    tuples: NDArray[np.intp]
    cost: float
    converged: bool
    n_iterations: int
    gap: float


def _validate_cost_tensor(
    cost_tensor: NDArray[np.float64],
) -> Tuple[int, int, int]:
    """Validate cost tensor and return dimensions."""
    if cost_tensor.ndim != 3:
        raise ValueError(f"Cost tensor must be 3-dimensional, got {cost_tensor.ndim}")
    return cost_tensor.shape


def _reject_nan_cost(cost_tensor: NDArray[np.float64], fn_name: str) -> None:
    """NaN comparisons are always False, so a NaN entry is silently treated
    as never the best choice (like inf) but, unlike inf, does not mark a
    genuinely infeasible slice/tuple -- it just gets skipped with no
    signal, which would return a confident partial answer over a
    NaN-poisoned tensor. Reject it explicitly instead."""
    if np.any(np.isnan(cost_tensor)):
        raise ValueError(
            f"{fn_name}: cost_tensor contains NaN, which is not a valid "
            "cost (use inf to mark a forbidden assignment)"
        )


def greedy_3d(
    cost_tensor: ArrayLike,
    maximize: bool = False,
) -> Assignment3DResult:
    """
    Solve 3D assignment using a greedy algorithm.

    This algorithm iteratively selects the lowest-cost unassigned tuple
    until no more valid assignments can be made. It provides a fast but
    suboptimal solution.

    Parameters
    ----------
    cost_tensor : array_like
        Cost tensor of shape (n1, n2, n3).
    maximize : bool, optional
        If True, solve maximization problem (default: False).

    Returns
    -------
    result : Assignment3DResult
        Assignment result with tuples, cost, and metadata.

    Examples
    --------
    >>> import numpy as np
    >>> cost = np.random.rand(3, 3, 3)
    >>> result = greedy_3d(cost)
    >>> result.tuples.shape
    (3, 3)

    Notes
    -----
    Time complexity is O(n1 * n2 * n3 * min(n1, n2, n3)) in the worst case.
    The greedy solution provides a starting point for more sophisticated
    algorithms but is generally not optimal.
    """
    cost = np.asarray(cost_tensor, dtype=np.float64)
    n1, n2, n3 = _validate_cost_tensor(cost)
    _reject_nan_cost(cost, "greedy_3d")

    if maximize:
        cost = -cost

    # Track which indices are used
    used_i = np.zeros(n1, dtype=bool)
    used_j = np.zeros(n2, dtype=bool)
    used_k = np.zeros(n3, dtype=bool)

    assignments: List[Tuple[int, int, int]] = []
    total_cost = 0.0

    # Maximum possible assignments
    max_assign = min(n1, n2, n3)

    for _ in range(max_assign):
        best_cost = np.inf
        best_tuple = None

        # Find best unassigned tuple
        for i in range(n1):
            if used_i[i]:
                continue
            for j in range(n2):
                if used_j[j]:
                    continue
                for k in range(n3):
                    if used_k[k]:
                        continue
                    if cost[i, j, k] < best_cost:
                        best_cost = cost[i, j, k]
                        best_tuple = (i, j, k)

        if best_tuple is None or np.isinf(best_cost):
            break

        i, j, k = best_tuple
        assignments.append(best_tuple)
        total_cost += best_cost
        used_i[i] = True
        used_j[j] = True
        used_k[k] = True

    if maximize:
        total_cost = -total_cost

    tuples = np.array(assignments, dtype=np.intp).reshape(-1, 3)

    return Assignment3DResult(
        tuples=tuples,
        cost=total_cost,
        converged=len(assignments) > 0 or min(n1, n2, n3) == 0,
        n_iterations=1,
        gap=np.inf,  # Unknown optimality gap
    )


def decompose_to_2d(
    cost_tensor: ArrayLike,
    fixed_dimension: int = 0,
    maximize: bool = False,
) -> Assignment3DResult:
    """
    Solve 3D assignment by decomposing into sequential 2D problems.

    This heuristic fixes one dimension and solves a sequence of 2D
    assignment problems. While not optimal, it provides a polynomial-time
    approximation.

    Parameters
    ----------
    cost_tensor : array_like
        Cost tensor of shape (n1, n2, n3).
    fixed_dimension : int, optional
        Which dimension to iterate over (0, 1, or 2). Default: 0.
    maximize : bool, optional
        If True, solve maximization problem (default: False).

    Returns
    -------
    result : Assignment3DResult
        Assignment result. ``converged`` is ``True`` when at least one
        slice produced an assignment, or when no assignment was ever
        possible to begin with (``n1``, ``n2`` or ``n3`` is 0, a
        vacuously solved problem); it is ``False`` only when an
        assignment was possible but every slice was infeasible (e.g. an
        all-``inf`` cost tensor).

    Examples
    --------
    >>> import numpy as np
    >>> cost = np.random.rand(4, 4, 4)
    >>> result = decompose_to_2d(cost, fixed_dimension=0)
    >>> result.tuples.shape
    (4, 3)

    Notes
    -----
    The algorithm iterates over the fixed dimension and solves a 2D
    assignment for each slice. Indices that have been assigned in
    previous slices are excluded from subsequent problems.

    Time complexity is O(n * m^3) where n is the size of the fixed
    dimension and m is the maximum of the other two dimensions.
    """
    cost = np.asarray(cost_tensor, dtype=np.float64)
    n1, n2, n3 = _validate_cost_tensor(cost)
    _reject_nan_cost(cost, "decompose_to_2d")

    if fixed_dimension not in (0, 1, 2):
        raise ValueError("fixed_dimension must be 0, 1, or 2")

    # Transpose so fixed dimension is first
    if fixed_dimension == 1:
        cost = np.transpose(cost, (1, 0, 2))
        n1, n2, n3 = n2, n1, n3
    elif fixed_dimension == 2:
        cost = np.transpose(cost, (2, 0, 1))
        n1, n2, n3 = n3, n1, n2

    # Track used indices
    used_j = np.zeros(n2, dtype=bool)
    used_k = np.zeros(n3, dtype=bool)

    assignments: List[Tuple[int, int, int]] = []
    total_cost = 0.0

    for i in range(n1):
        # Get slice
        slice_cost = cost[i].copy()

        # Mask out used indices
        if maximize:
            slice_cost[used_j, :] = -np.inf
            slice_cost[:, used_k] = -np.inf
        else:
            slice_cost[used_j, :] = np.inf
            slice_cost[:, used_k] = np.inf

        # Check if any valid assignments remain
        free_j = np.where(~used_j)[0]
        free_k = np.where(~used_k)[0]

        if len(free_j) == 0 or len(free_k) == 0:
            break

        # Extract submatrix of free indices
        sub_cost = slice_cost[np.ix_(free_j, free_k)]

        # scipy raises the identical "invalid numeric entries" ValueError
        # for a NaN entry and for an infinity in the favorable direction
        # for this mode (-inf when minimizing, +inf when maximizing) --
        # the latter marks the single best possible pairing, not an
        # infeasible one. NaN is already rejected upfront, so substitute
        # a large finite sentinel for the favorable infinity: it still
        # dominates every real entry, so scipy solves normally instead of
        # raising on input it can otherwise handle.
        # The sentinel is the largest finite double rather than a multiple
        # of the observed magnitude: scaling overflowed back to infinity
        # for finite costs above ~1e302, which silently restored the very
        # skip this substitution exists to prevent (measured at 1e308: the
        # slice was dropped again, with only numpy's generic overflow
        # warning to show for it).
        good_inf = np.inf if maximize else -np.inf
        good_mask = sub_cost == good_inf
        if np.any(good_mask):
            sentinel = np.finfo(np.float64).max
            sub_cost[good_mask] = sentinel if maximize else -sentinel

        # Solve 2D assignment
        try:
            row_ind, col_ind = scipy_lsa(sub_cost, maximize=maximize)
        except ValueError:
            # This slice's submatrix has no feasible assignment (e.g. an
            # all-inf row/column); later slices may still be solvable, so
            # skip this slice rather than abandoning the whole sweep.
            continue

        # We only take one assignment per slice
        if len(row_ind) > 0:
            # Take the best assignment from this slice
            if maximize:
                best_idx = np.argmax(sub_cost[row_ind, col_ind])
            else:
                best_idx = np.argmin(sub_cost[row_ind, col_ind])

            j = free_j[row_ind[best_idx]]
            k = free_k[col_ind[best_idx]]
            # scipy never assigns an unfavorable-direction infinity (it
            # raises "infeasible" instead, handled above), and favorable
            # infinities were swapped for the sentinel, so this pick is
            # always usable.
            assignments.append((i, j, k))
            total_cost += cost[i, j, k]
            used_j[j] = True
            used_k[k] = True

    # Transform back to original indexing
    if fixed_dimension == 1:
        # Was (j, i, k), transform to (i, j, k)
        assignments = [(j, i, k) for i, j, k in assignments]
    elif fixed_dimension == 2:
        # Was (k, i, j), transform to (i, j, k)
        assignments = [(j, k, i) for i, j, k in assignments]

    tuples = np.array(assignments, dtype=np.intp).reshape(-1, 3)

    return Assignment3DResult(
        tuples=tuples,
        cost=total_cost,
        converged=len(assignments) > 0 or min(n1, n2, n3) == 0,
        n_iterations=n1,
        gap=np.inf,
    )


def assign3d_lagrangian(
    cost_tensor: ArrayLike,
    max_iter: int = 100,
    tol: float = 1e-6,
    step_size: float = 1.0,
    maximize: bool = False,
) -> Assignment3DResult:
    """
    Solve 3D assignment using Lagrangian relaxation.

    Relaxes the constraint on the third dimension and solves the resulting
    two-dimensional problem exactly, yielding a valid lower bound on the
    optimal cost. Subgradient ascent tightens the bound while feasible
    solutions supply the upper bound.

    Parameters
    ----------
    cost_tensor : array_like
        Cost tensor of shape (n1, n2, n3).
    max_iter : int, optional
        Maximum number of iterations (default: 100). Zero runs no
        iterations and returns the :func:`greedy_3d` solution with
        ``converged=False`` and ``gap=inf``; a negative value raises
        ``ValueError``.
    tol : float, optional
        Convergence tolerance for gap (default: 1e-6).
    step_size : float, optional
        Initial step size for the subgradient update (default: 1.0). Used as a
        fallback when the Polyak step is not usable.
    maximize : bool, optional
        If True, solve maximization problem (default: False).

    Returns
    -------
    result : Assignment3DResult
        Assignment result with optimality gap information. ``gap`` is
        ``best_upper_bound - best_lower_bound``; when ``converged`` is True the
        returned assignment is provably within ``tol`` of optimal.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> cost = rng.random((5, 5, 5))
    >>> result = assign3d_lagrangian(cost, max_iter=50)
    >>> result.tuples.shape
    (5, 3)
    >>> bool(result.gap >= -1e-9)  # gap is a genuine bound
    True

    Notes
    -----
    Exactly ``min(n1, n2, n3)`` tuples are assigned. As in MATLAB's
    ``assign3D``, the axes are internally ordered so that
    ``n1 <= n2 <= n3``; the returned tuples are in the caller's axis order,
    sorted by the first index.

    The Lagrangian dualizes the (sorted) third-dimension constraint. Unless
    the tensor is a cube that constraint is an inequality (each ``k`` used at
    most once), so its multipliers are sign-constrained and projected after
    every subgradient step, as MATLAB clips its dual variables; without the
    projection ``L(mu)`` is not a lower bound. For multipliers
    ``mu``, the inner problem separates: minimizing ``cost[i, j, k] - mu[k]``
    over ``k`` for each ``(i, j)`` leaves a 2-D assignment problem, which is
    solved **exactly**. Solving that inner problem exactly is what makes
    ``L(mu)`` a valid lower bound -- an approximate inner solve does not bound
    the optimum and can certify optimality for suboptimal answers.

    The reported ``gap`` uses the best bounds seen across all iterations, so it
    is a genuine optimality certificate: ``gap == 0`` means the returned
    assignment is optimal.

    References
    ----------
    - Poore, A.B., "Multidimensional assignment formulation of data
      association problems arising from multitarget and multisensor
      tracking", Computational Optimization and Applications, 1994.
    """
    if max_iter < 0:
        raise ValueError(f"max_iter must be non-negative, got {max_iter}")
    cost = np.asarray(cost_tensor, dtype=np.float64)
    n1, n2, n3 = _validate_cost_tensor(cost)
    _reject_nan_cost(cost, "assign3d_lagrangian")

    if cost.size == 0:
        # No possible assignment to begin with (some dimension is 0):
        # vacuously solved, matching the other three methods. n3 == 0
        # would otherwise crash the reduction below.
        return Assignment3DResult(
            tuples=np.array([], dtype=np.intp).reshape(0, 3),
            cost=0.0,
            converged=True,
            n_iterations=1,
            gap=0.0,
        )

    if max_iter == 0:
        return greedy_3d(cost, maximize=maximize)._replace(
            converged=False, n_iterations=0
        )

    # Sort the axes so n1 <= n2 <= n3, as MATLAB's assign3D requires. Then
    # every index of the first (smallest) axis is assigned, the second-axis
    # constraint is handled by the rectangular 2-D inner solve, and only the
    # third-axis constraint is dualized.
    order = np.argsort(cost.shape, kind="stable")
    work = np.transpose(-cost if maximize else cost, order)
    n1, n2, n3 = work.shape
    # The third-axis constraint is an equality only for a cube; otherwise it
    # is "<= 1" and its multipliers must keep the sign that makes L(mu) a
    # lower bound (mu <= 0 in the ``work - mu`` convention used here).
    equality = n1 == n3

    mu = np.zeros(n3, dtype=np.float64)

    best_upper = np.inf
    best_lower = -np.inf
    best_tuples: Optional[NDArray[np.intp]] = None

    n_iter = 0
    for iteration in range(max_iter):
        n_iter = iteration + 1
        # Inner problem: for each (i, j) take the best k under the relaxed cost.
        relaxed = work - mu[np.newaxis, np.newaxis, :]
        reduced = relaxed.min(axis=2)
        best_k = relaxed.argmin(axis=2)

        # Exact 2-D solve => valid lower bound.
        row_ind, col_ind = scipy_lsa(reduced, maximize=False)
        lower = float(reduced[row_ind, col_ind].sum()) + float(mu.sum())
        best_lower = max(best_lower, lower)

        # Feasible recovery: assign k's to the chosen (i, j) pairs exactly.
        pair_cost = work[row_ind, col_ind, :]
        r_idx, k_idx = scipy_lsa(pair_cost, maximize=False)
        tuples = np.array(
            [(row_ind[r], col_ind[r], k) for r, k in zip(r_idx, k_idx, strict=True)],
            dtype=np.intp,
        ).reshape(-1, 3)
        upper = float(np.sum(work[tuples[:, 0], tuples[:, 1], tuples[:, 2]]))
        if upper < best_upper:
            best_upper = upper
            best_tuples = tuples

        gap = best_upper - best_lower
        if gap < tol:
            break

        # Projected subgradient on the relaxed (third) dimension: a component
        # that would push a multiplier already at its bound out of the
        # feasible region does not move it.
        counts = np.bincount(best_k[row_ind, col_ind], minlength=n3).astype(float)
        subgradient = 1.0 - counts
        if not equality:
            subgradient[(mu >= 0.0) & (subgradient > 0.0)] = 0.0
        norm_sq = float(np.sum(subgradient**2))
        if norm_sq <= 0.0:
            # The multipliers are dual optimal; no step can raise the bound.
            break

        step = (best_upper - lower) / norm_sq
        if step <= 0.0:
            step = step_size / (1 + iteration)
        mu = mu + step * subgradient
        if not equality:
            mu = np.minimum(mu, 0.0)

    if best_tuples is None:
        best_tuples = np.array([], dtype=np.intp).reshape(0, 3)
        best_upper = 0.0

    best_tuples = best_tuples[:, np.argsort(order)]
    best_tuples = best_tuples[np.argsort(best_tuples[:, 0], kind="stable")]
    gap = best_upper - best_lower
    reported_cost = -best_upper if maximize else best_upper

    return Assignment3DResult(
        tuples=best_tuples,
        cost=reported_cost,
        converged=bool(gap < tol),
        n_iterations=n_iter,
        gap=gap,
    )


def assign3d_auction(
    cost_tensor: ArrayLike,
    epsilon: Optional[float] = None,
    max_iter: int = 1000,
    maximize: bool = False,
) -> Assignment3DResult:
    """
    Solve 3D assignment using an auction-based algorithm.

    This extends the 2D auction algorithm to 3D by treating the problem
    as a tripartite matching with iterative bidding.

    Parameters
    ----------
    cost_tensor : array_like
        Cost tensor of shape (n1, n2, n3).
    epsilon : float, optional
        Price increment. If None, uses adaptive epsilon.
    max_iter : int, optional
        Maximum iterations (default: 1000). Zero runs no bidding and
        returns the greedy completion with ``converged=False``; a negative
        value raises ``ValueError``.
    maximize : bool, optional
        If True, solve maximization problem (default: False).

    Returns
    -------
    result : Assignment3DResult
        Assignment result.

    Examples
    --------
    >>> import numpy as np
    >>> cost = np.random.rand(4, 4, 4)
    >>> result = assign3d_auction(cost)
    >>> result.tuples.shape
    (4, 3)

    Notes
    -----
    The auction algorithm for 3D assignment alternates between phases:
    1. Bidding phase: unassigned elements bid for their preferred matches
    2. Assignment phase: matches are updated based on bids

    This is a heuristic extension of the 2D auction algorithm and may
    not find the global optimum.

    References
    ----------
    - Bertsekas, D.P., "The auction algorithm for assignment and other
      network flow problems", Interfaces, 1990.
    """
    if max_iter < 0:
        raise ValueError(f"max_iter must be non-negative, got {max_iter}")
    cost = np.asarray(cost_tensor, dtype=np.float64)
    n1, n2, n3 = _validate_cost_tensor(cost)
    _reject_nan_cost(cost, "assign3d_auction")

    if maximize:
        cost = -cost

    if cost.size == 0:
        # No possible assignment to begin with (some dimension is 0):
        # vacuously solved, matching the other three methods.
        return Assignment3DResult(
            tuples=np.array([], dtype=np.intp).reshape(0, 3),
            cost=0.0,
            converged=True,
            n_iterations=0,
            gap=np.inf,
        )

    finite_cost = cost[np.isfinite(cost)]
    if finite_cost.size == 0:
        return Assignment3DResult(
            tuples=np.array([], dtype=np.intp).reshape(0, 3),
            cost=0.0,
            converged=False,
            n_iterations=0,
            gap=np.inf,
        )

    if epsilon is None:
        # Adaptive epsilon
        cost_range = np.max(finite_cost) - np.min(finite_cost)
        epsilon = max(cost_range / (n1 + n2 + n3 + 1), 1e-10)

    # Prices for (j, k) pairs
    prices = np.zeros((n2, n3), dtype=np.float64)

    # Assignment: assign_i[i] = (j, k) or None
    assign_i: List[Optional[Tuple[int, int]]] = [None] * n1

    # Reverse: which i is assigned to (j, k)
    reverse: dict[tuple[int, int], int] = {}

    converged = False

    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        # Find unassigned i
        unassigned = [i for i in range(n1) if assign_i[i] is None]

        if len(unassigned) == 0:
            converged = True
            break

        for i in unassigned:
            # Find best (j, k) pair for i
            best_value = -np.inf
            best_jk = None
            second_value = -np.inf

            for j in range(n2):
                for k in range(n3):
                    value = -cost[i, j, k] - prices[j, k]
                    if value > best_value:
                        second_value = best_value
                        best_value = value
                        best_jk = (j, k)
                    elif value > second_value:
                        second_value = value

            if best_jk is None:
                continue

            j, k = best_jk

            # Bid increment
            bid = best_value - second_value + epsilon

            # Update price
            prices[j, k] += bid

            # Unassign previous owner
            if (j, k) in reverse:
                old_i = reverse[(j, k)]
                assign_i[old_i] = None

            # Assign i to (j, k)
            assign_i[i] = (j, k)
            reverse[(j, k)] = i

    # Build result. Prices are indexed by (j, k) pairs, so the bidding only
    # enforces uniqueness of pairs; two rows may hold pairs sharing a j or k.
    # Resolve such conflicts greedily by cost, then complete with the
    # cheapest feasible tuples for any rows left unassigned.
    raw_assignments = []
    for i in range(n1):
        pair = assign_i[i]
        if pair is not None:
            j, k = pair
            raw_assignments.append((i, j, k))
    raw_assignments.sort(key=lambda t: cost[t[0], t[1], t[2]])

    assignments = []
    used_i_set: set[int] = set()
    used_j_set: set[int] = set()
    used_k_set: set[int] = set()
    for i, j, k in raw_assignments:
        if i not in used_i_set and j not in used_j_set and k not in used_k_set:
            assignments.append((i, j, k))
            used_i_set.add(i)
            used_j_set.add(j)
            used_k_set.add(k)

    for i in range(n1):
        if i in used_i_set:
            continue
        best_cost = np.inf
        best_jk = None
        for j in range(n2):
            if j in used_j_set:
                continue
            for k in range(n3):
                if k in used_k_set:
                    continue
                if cost[i, j, k] < best_cost:
                    best_cost = cost[i, j, k]
                    best_jk = (j, k)
        if best_jk is not None and np.isfinite(best_cost):
            j, k = best_jk
            assignments.append((i, j, k))
            used_i_set.add(i)
            used_j_set.add(j)
            used_k_set.add(k)

    assignments.sort()
    tuples = np.array(assignments, dtype=np.intp).reshape(-1, 3)
    total_cost = sum(cost[i, j, k] for i, j, k in assignments) if assignments else 0.0

    if maximize:
        total_cost = -total_cost

    return Assignment3DResult(
        tuples=tuples,
        cost=total_cost,
        converged=converged,
        n_iterations=n_iter,
        gap=np.inf,  # Auction doesn't provide gap
    )


def assign3d(
    cost_tensor: ArrayLike,
    method: str = "lagrangian",
    maximize: bool = False,
    **kwargs: Any,
) -> Assignment3DResult:
    """
    Solve 3D assignment problem.

    This is the main entry point for 3D assignment, providing access to
    multiple algorithms through a unified interface.

    Parameters
    ----------
    cost_tensor : array_like
        Cost tensor of shape (n1, n2, n3).
    method : str, optional
        Algorithm to use:
        - "lagrangian": Lagrangian relaxation (default)
        - "auction": Auction-based algorithm
        - "greedy": Fast greedy heuristic
        - "decompose": Sequential 2D decomposition
    maximize : bool, optional
        If True, solve maximization problem (default: False).
    **kwargs
        Additional arguments passed to the specific method.

    Returns
    -------
    result : Assignment3DResult
        Assignment result.

    Examples
    --------
    >>> import numpy as np
    >>> np.random.seed(42)
    >>> cost = np.random.rand(5, 5, 5)
    >>> result = assign3d(cost, method="lagrangian")
    >>> result.tuples.shape
    (5, 3)

    See Also
    --------
    assign3d_lagrangian : Lagrangian relaxation method
    assign3d_auction : Auction-based method
    greedy_3d : Greedy heuristic
    decompose_to_2d : Sequential decomposition

    Notes
    -----
    The 3D assignment problem is NP-hard, so all methods provide
    approximate solutions. The Lagrangian relaxation method generally
    provides the best quality with reasonable computation time.
    """
    methods = {
        "lagrangian": assign3d_lagrangian,
        "auction": assign3d_auction,
        "greedy": greedy_3d,
        "decompose": decompose_to_2d,
    }

    if method not in methods:
        valid = ", ".join(methods.keys())
        raise ValueError(f"Unknown method '{method}'. Valid methods: {valid}")

    return methods[method](cost_tensor, maximize=maximize, **kwargs)


__all__ = [
    "Assignment3DResult",
    "greedy_3d",
    "decompose_to_2d",
    "assign3d_lagrangian",
    "assign3d_auction",
    "assign3d",
]
