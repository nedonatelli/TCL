"""
Gaussian Mixture operations for tracking applications.

This module provides Gaussian mixture representation, moment matching,
and mixture reduction algorithms (Runnalls', West's) commonly used in
multi-target tracking for hypothesis pruning.

References
----------
- A. R. Runnalls, "Kullback-Leibler Approach to Gaussian Mixture Reduction,"
  IEEE Trans. Aerospace and Electronic Systems, vol. 43, no. 3, 2007.
- M. West, "Approximating posterior distributions by mixture,"
  Journal of the Royal Statistical Society, Series B, vol. 55, no. 2, 1993.
"""

from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.dynamic_estimation.kalman.matrix_utils import _mahalanobis_squared


class GaussianComponent(NamedTuple):
    """A single Gaussian component in a mixture.

    Attributes
    ----------
    weight : float
        Component weight (0, 1], must sum to 1 across mixture.
    mean : ndarray
        Mean vector, shape (n,).
    covariance : ndarray
        Covariance matrix, shape (n, n).
    """

    weight: float
    mean: NDArray[np.floating]
    covariance: NDArray[np.floating]


class MergeResult(NamedTuple):
    """Result of merging two Gaussian components.

    Attributes
    ----------
    component : GaussianComponent
        The merged Gaussian component.
    cost : float
        KL-divergence-based merge cost.
    """

    component: GaussianComponent
    cost: float


class ReductionResult(NamedTuple):
    """Result of mixture reduction.

    Attributes
    ----------
    components : list of GaussianComponent
        Reduced set of components.
    n_original : int
        Original number of components.
    n_reduced : int
        Reduced number of components.
    total_cost : float
        Total cost incurred by merging.
    """

    components: List[GaussianComponent]
    n_original: int
    n_reduced: int
    total_cost: float


def moment_match(
    weights: ArrayLike,
    means: List[ArrayLike],
    covariances: List[ArrayLike],
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Compute moment-matched mean and covariance from mixture components.

    Given a Gaussian mixture, computes a single Gaussian that matches
    the first two moments (mean and covariance) of the mixture.

    Parameters
    ----------
    weights : array_like
        Component weights, shape (k,). Must sum to 1.
    means : list of array_like
        Component means, each shape (n,).
    covariances : list of array_like
        Component covariances, each shape (n, n).

    Returns
    -------
    mean : ndarray
        Moment-matched mean, shape (n,).
    covariance : ndarray
        Moment-matched covariance, shape (n, n).

    Examples
    --------
    >>> import numpy as np
    >>> weights = [0.5, 0.5]
    >>> means = [np.array([0., 0.]), np.array([2., 0.])]
    >>> covs = [np.eye(2) * 0.1, np.eye(2) * 0.1]
    >>> m, P = moment_match(weights, means, covs)
    >>> m  # Should be [1., 0.]
    array([1., 0.])
    """
    weights = np.asarray(weights, dtype=np.float64)
    means = [np.asarray(m, dtype=np.float64).flatten() for m in means]
    covariances = [np.asarray(P, dtype=np.float64) for P in covariances]

    k = len(weights)
    n = len(means[0])

    # Normalize weights
    w_sum = np.sum(weights)
    if w_sum > 0:
        weights = weights / w_sum

    # Combined mean: x = sum_i w_i * x_i
    mean = np.zeros(n)
    for i in range(k):
        mean += weights[i] * means[i]

    # Combined covariance: P = sum_i w_i * (P_i + (x_i - x)(x_i - x)^T)
    covariance = np.zeros((n, n))
    for i in range(k):
        diff = means[i] - mean
        covariance += weights[i] * (covariances[i] + np.outer(diff, diff))

    # Ensure symmetry
    covariance = (covariance + covariance.T) / 2

    return mean, covariance


def runnalls_merge_cost(
    c1: GaussianComponent,
    c2: GaussianComponent,
) -> float:
    """
    Compute Runnalls' KL-divergence-based merge cost for two components.

    The cost approximates the increase in KL-divergence when merging
    components c1 and c2 into a single moment-matched Gaussian.

    Parameters
    ----------
    c1 : GaussianComponent
        First component.
    c2 : GaussianComponent
        Second component.

    Returns
    -------
    cost : float
        Merge cost (non-negative). Lower cost means components are
        more similar and merging causes less information loss.

    Notes
    -----
    The cost function is:
        cost = 0.5 * [w_m * log|P_m| - w_1 * log|P_1| - w_2 * log|P_2|]

    where w_m = w_1 + w_2, P_m is the moment-matched covariance.

    Examples
    --------
    >>> c1 = GaussianComponent(0.3, np.array([0., 0.]), np.eye(2) * 0.1)
    >>> c2 = GaussianComponent(0.2, np.array([0.1, 0.]), np.eye(2) * 0.1)  # Close
    >>> c3 = GaussianComponent(0.2, np.array([5., 5.]), np.eye(2) * 0.1)  # Far
    >>> cost_close = runnalls_merge_cost(c1, c2)
    >>> cost_far = runnalls_merge_cost(c1, c3)
    >>> cost_close < cost_far  # Closer components have lower merge cost
    True
    """
    w1, w2 = c1.weight, c2.weight
    w_merged = w1 + w2

    if w_merged < 1e-15:
        return 0.0

    # Merged mean
    mean_merged = (w1 * c1.mean + w2 * c2.mean) / w_merged

    # Merged covariance
    diff1 = c1.mean - mean_merged
    diff2 = c2.mean - mean_merged
    P_merged = (
        w1 * (c1.covariance + np.outer(diff1, diff1))
        + w2 * (c2.covariance + np.outer(diff2, diff2))
    ) / w_merged

    # Ensure numerical stability
    P_merged = (P_merged + P_merged.T) / 2

    # Compute log determinants with numerical safeguards
    try:
        log_det_merged = np.linalg.slogdet(P_merged)[1]
        log_det_1 = np.linalg.slogdet(c1.covariance)[1]
        log_det_2 = np.linalg.slogdet(c2.covariance)[1]
    except np.linalg.LinAlgError:
        return np.inf

    # Cost: 0.5 * (w_m * log|P_m| - w_1 * log|P_1| - w_2 * log|P_2|)
    cost = 0.5 * (w_merged * log_det_merged - w1 * log_det_1 - w2 * log_det_2)

    return max(0.0, cost)  # Ensure non-negative


def merge_gaussians(
    c1: GaussianComponent,
    c2: GaussianComponent,
) -> MergeResult:
    """
    Merge two Gaussian components via moment matching.

    Parameters
    ----------
    c1 : GaussianComponent
        First component.
    c2 : GaussianComponent
        Second component.

    Returns
    -------
    result : MergeResult
        Merged component and merge cost.

    Examples
    --------
    >>> c1 = GaussianComponent(0.3, np.array([0., 0.]), np.eye(2) * 0.1)
    >>> c2 = GaussianComponent(0.2, np.array([1., 0.]), np.eye(2) * 0.1)
    >>> result = merge_gaussians(c1, c2)
    >>> result.component.weight
    0.5
    """
    w_merged = c1.weight + c2.weight
    cost = runnalls_merge_cost(c1, c2)

    if w_merged < 1e-15:
        # Return first component if both have zero weight
        return MergeResult(c1, 0.0)

    # Merged mean
    mean_merged = (c1.weight * c1.mean + c2.weight * c2.mean) / w_merged

    # Merged covariance
    diff1 = c1.mean - mean_merged
    diff2 = c2.mean - mean_merged
    P_merged = (
        c1.weight * (c1.covariance + np.outer(diff1, diff1))
        + c2.weight * (c2.covariance + np.outer(diff2, diff2))
    ) / w_merged

    # Ensure symmetry
    P_merged = (P_merged + P_merged.T) / 2

    merged = GaussianComponent(w_merged, mean_merged, P_merged)
    return MergeResult(merged, cost)


def prune_mixture(
    components: List[GaussianComponent],
    weight_threshold: float = 1e-5,
) -> List[GaussianComponent]:
    """
    Remove components with weights below threshold and renormalize.

    Parameters
    ----------
    components : list of GaussianComponent
        Input components.
    weight_threshold : float
        Components with weight below this are removed.

    Returns
    -------
    pruned : list of GaussianComponent
        Pruned and renormalized components.

    Examples
    --------
    >>> comps = [
    ...     GaussianComponent(0.9, np.array([0.]), np.array([[1.]])),
    ...     GaussianComponent(1e-6, np.array([10.]), np.array([[1.]])),
    ... ]
    >>> pruned = prune_mixture(comps, weight_threshold=1e-5)
    >>> len(pruned)
    1
    >>> pruned[0].weight  # Renormalized
    1.0
    """
    # Filter by threshold
    surviving = [c for c in components if c.weight >= weight_threshold]

    if not surviving:
        # Keep highest weight component if all would be pruned
        surviving = [max(components, key=lambda c: c.weight)]

    # Renormalize weights
    total_weight = sum(c.weight for c in surviving)
    if total_weight > 0:
        surviving = [
            GaussianComponent(c.weight / total_weight, c.mean, c.covariance)
            for c in surviving
        ]

    return surviving


def _runnalls_bdist(w1, w2, mu1, mu2, P1, P2, w_logdet1, w_logdet2):
    # MATLAB RunnalsGaussMixRed's BDist, including its closed-form 2-D and
    # 3-D determinants and its non-finite -> 0 rule. BDist omits Runnalls'
    # factor 1/2; the caller halves it.
    w_sum = w1 + w2
    w1m = w1 / w_sum
    w2m = w2 / w_sum
    d = mu1.shape[0]
    if d == 1:
        diff = mu1[0] - mu2[0]
        Pm = w1m * P1[0, 0] + w2m * P2[0, 0] + w1m * w2m * (diff * diff)
        val = w_sum * np.log(Pm) - w_logdet1 - w_logdet2
    elif d == 2:
        d1 = mu1[0] - mu2[0]
        d2 = mu1[1] - mu2[1]
        wp = w1m * w2m
        det = (w1m * P1[0, 0] + w2m * P2[0, 0] + wp * (d1 * d1)) * (
            w1m * P1[1, 1] + w2m * P2[1, 1] + wp * (d2 * d2)
        ) - (w1m * P1[0, 1] + w2m * P2[0, 1] + wp * (d1 * d2)) ** 2
        val = w_sum * np.log(det) - w_logdet1 - w_logdet2
    elif d == 3:
        diff = mu1 - mu2
        Pm = w1m * P1 + w2m * P2 + w1m * w2m * np.outer(diff, diff)
        det = (
            -Pm[0, 2] * Pm[1, 1] * Pm[2, 0]
            + Pm[0, 1] * Pm[1, 2] * Pm[2, 0]
            + Pm[0, 2] * Pm[1, 0] * Pm[2, 1]
            - Pm[0, 0] * Pm[1, 2] * Pm[2, 1]
            - Pm[0, 1] * Pm[1, 0] * Pm[2, 2]
            + Pm[0, 0] * Pm[1, 1] * Pm[2, 2]
        )
        val = w_sum * np.log(det) - w_logdet1 - w_logdet2
    else:
        diff = mu1 - mu2
        Pm = w1m * P1 + w2m * P2 + w1m * w2m * np.outer(diff, diff)
        val = w_sum * np.log(np.linalg.det(Pm)) - w_logdet1 - w_logdet2
    return float(val) if np.isfinite(val) else 0.0


def reduce_mixture_runnalls(
    components: List[GaussianComponent],
    max_components: int,
    weight_threshold: float = 1e-5,
    *,
    gamma: Optional[float] = None,
    k_max: Optional[int] = None,
) -> ReductionResult:
    """
    Reduce mixture using Runnalls' greedy algorithm.

    Port of ``RunnalsGaussMixRed``: repeatedly merge the pair of components
    with the smallest upper bound on the Kullback-Leibler discrimination
    (Runnalls' Equation 21) until ``max_components`` remain, or until the
    cheapest merge costs more than ``gamma``.

    Parameters
    ----------
    components : list of GaussianComponent
        Input mixture components.
    max_components : int
        Number of components to reduce to (``K`` in MATLAB). Reduction can
        stop earlier when ``gamma`` is set.
    weight_threshold : float
        Components below this weight are pruned first (a pytcl addition;
        pass 0 for MATLAB's behavior).
    gamma : float, optional
        Largest merge cost allowed. Once the cheapest pair costs more than
        this and no more than ``k_max`` components remain, reduction stops
        with possibly more than ``max_components``. In the units of
        :func:`runnalls_merge_cost`, which is half of MATLAB's: MATLAB's
        ``BDist`` omits the 1/2 of Runnalls' bound, so MATLAB
        ``gammaBound = G`` is ``gamma = G / 2`` here. Default: no limit.
    k_max : int, optional
        The ``gamma`` stop is only honored once this many or fewer
        components remain (MATLAB ``KMax``). Default: no limit.

    Returns
    -------
    result : ReductionResult
        Reduced mixture, components in MATLAB's surviving-slot order (a
        merged component takes the lower-indexed slot of its pair);
        weights renormalized to sum to 1. ``total_cost`` is the sum of the
        costs of the merges performed, in :func:`runnalls_merge_cost`'s
        units.

    Notes
    -----
    Exact ties are broken as MATLAB's ``min(M(:))`` breaks them: the pair
    whose higher slot is lowest, then whose lower slot is lowest. Costs are
    updated only for the merged slot after each merge, so a reduction from
    ``N`` components costs ``O(N^2)`` cost evaluations.

    References
    ----------
    - A. R. Runnalls, "Kullback-Leibler Approach to Gaussian Mixture
      Reduction," IEEE Trans. Aerospace and Electronic Systems, 2007.

    Examples
    --------
    >>> import numpy as np
    >>> # 4 components, reduce to 2
    >>> comps = [
    ...     GaussianComponent(0.25, np.array([0., 0.]), np.eye(2) * 0.1),
    ...     GaussianComponent(0.25, np.array([0.1, 0.]), np.eye(2) * 0.1),
    ...     GaussianComponent(0.25, np.array([5., 5.]), np.eye(2) * 0.1),
    ...     GaussianComponent(0.25, np.array([5.1, 5.]), np.eye(2) * 0.1),
    ... ]
    >>> result = reduce_mixture_runnalls(comps, max_components=2)
    >>> len(result.components)
    2

    With ``max_components=1``, ``gamma`` stops at the two clusters, because
    merging them would cost far more than merging within either:

    >>> result = reduce_mixture_runnalls(comps, max_components=1, gamma=1.0)
    >>> result.n_reduced
    2
    """
    n_original = len(components)
    if n_original == 0:
        return ReductionResult([], 0, 0, 0.0)

    working = prune_mixture(components, weight_threshold)
    n = len(working)
    if n <= max_components:
        return ReductionResult(working, n_original, n, 0.0)

    w = np.array([c.weight for c in working], dtype=np.float64)
    mu = np.array([np.atleast_1d(c.mean) for c in working], dtype=np.float64)
    P = np.array([np.atleast_2d(c.covariance) for c in working], dtype=np.float64)
    gamma_bound = np.inf if gamma is None else 2.0 * gamma
    k_lim = np.inf if k_max is None else k_max

    w_logdet = np.array([w[k] * np.log(np.linalg.det(P[k])) for k in range(n)])
    # M[i, j] for i < j only; MATLAB's min(M(:)) scans column-major, which
    # is a row-major scan of M.T.
    M = np.full((n, n), np.inf)
    for i in range(n - 1):
        for j in range(i + 1, n):
            M[i, j] = _runnalls_bdist(
                w[i], w[j], mu[i], mu[j], P[i], P[j], w_logdet[i], w_logdet[j]
            )
    present = np.ones(n, dtype=bool)
    k_cur = n
    total_cost = 0.0

    for _ in range(n - max_components):
        flat = int(np.argmin(M.T))
        col, row = divmod(flat, n)
        min_val = M[row, col]
        if min_val > gamma_bound and k_cur <= k_lim:
            break
        w_sum = w[row] + w[col]
        w1 = w[row] / w_sum
        w2 = w[col] / w_sum
        mu_m = w1 * mu[row] + w2 * mu[col]
        diff1 = mu[row] - mu_m
        diff2 = mu[col] - mu_m
        P[row] = w1 * (P[row] + np.outer(diff1, diff1)) + w2 * (
            P[col] + np.outer(diff2, diff2)
        )
        w[row] = w_sum
        mu[row] = mu_m
        w_logdet[row] = w_sum * np.log(np.linalg.det(P[row]))
        total_cost += 0.5 * min_val

        present[col] = False
        M[col, :] = np.inf
        M[:, col] = np.inf
        for i in range(row):
            if present[i]:
                M[i, row] = _runnalls_bdist(
                    w[i],
                    w[row],
                    mu[i],
                    mu[row],
                    P[i],
                    P[row],
                    w_logdet[i],
                    w_logdet[row],
                )
        for j in range(row + 1, n):
            if present[j]:
                M[row, j] = _runnalls_bdist(
                    w[row],
                    w[j],
                    mu[row],
                    mu[j],
                    P[row],
                    P[j],
                    w_logdet[row],
                    w_logdet[j],
                )
        k_cur -= 1

    keep = np.flatnonzero(present)
    w_keep = w[keep] / np.sum(w[keep])
    reduced = [
        GaussianComponent(float(w_keep[k]), mu[i].copy(), P[i].copy())
        for k, i in enumerate(keep)
    ]
    return ReductionResult(reduced, n_original, len(reduced), total_cost)


def _west_kl_distance(mu1, P1, mu2, P2, det1, det2):
    # KLDistSimp in WestGaussReduction.m: KL(N1 || N2) up to the constant -d/2.
    diff = mu1 - mu2
    return 0.5 * (
        np.trace(np.linalg.solve(P2, P1 - P2 + np.outer(diff, diff)))
        + np.log(det2)
        - np.log(det1)
    )


def _west_ise_distance(mu1, P1, mu2, P2, jrr2):
    # ISESimp in WestGaussReduction.m: the ISE between the two components up
    # to the self term of component 1, which is common to every candidate.
    d = len(mu1)
    S = P1 + P2
    diff = mu1 - mu2
    jhr = np.exp(-0.5 * _mahalanobis_squared(diff[np.newaxis, :], S)[0]) / np.sqrt(
        (2 * np.pi) ** d * np.linalg.det(S)
    )
    return jrr2 - 2 * jhr


def reduce_mixture_west(
    components: List[GaussianComponent],
    max_components: int,
    weight_threshold: float = 1e-5,
    *,
    distance: str = "kl",
    enhanced: bool = False,
    gamma: Optional[float] = None,
    k_max: Optional[int] = None,
) -> ReductionResult:
    """
    Reduce mixture using West's algorithm.

    Port of ``WestGaussReduction``: repeatedly merge the component with
    the smallest weight (West, Section 2.3 of [1]) -- or the smallest
    weight-to-determinant ratio for the enhanced variant (Section 3.2 of
    [2]) -- into its nearest remaining component under the chosen
    distance, until ``max_components`` remain. Unlike
    :func:`reduce_mixture_runnalls` this never searches all pairs: the
    component to merge is chosen by weight alone and only its partner is
    chosen by distance.

    Parameters
    ----------
    components : list of GaussianComponent
        Input mixture components.
    max_components : int
        Number of components to reduce to (``K`` in MATLAB). Reduction can
        stop earlier when ``gamma`` is set.
    weight_threshold : float
        Components below this weight are pruned first.
    distance : {"kl", "ise"}
        Distance used to pick the merge partner: the Kullback-Leibler
        divergence (default, MATLAB ``distMeas=0``) or the integrated
        squared error (``distMeas=1``).
    enhanced : bool
        Use the enhanced West selection of [2] (MATLAB ``algorithm=1``):
        the merge candidate minimizes weight / det(P) instead of weight.
    gamma : float, optional
        Maximum partner distance allowed for a merge (MATLAB
        ``gammaVal``). Once the nearest partner is at least this far and
        no more than ``k_max`` components remain, reduction stops with
        possibly more than ``max_components``. Default: no limit.
    k_max : int, optional
        The ``gamma`` stop is only honored once this many or fewer
        components remain (MATLAB ``KMax``). Default: no limit.

    Returns
    -------
    result : ReductionResult
        Reduced mixture. Components are returned in MATLAB's surviving-slot
        order; ``total_cost`` is the sum of the partner distances of the
        merges performed.

    Notes
    -----
    **Deliberate deviation from MATLAB (ISE path).** ``WestGaussReduction``
    caches each component's ISE self-term ``(4 pi)^-d/2 |P|^-1/2`` and, after
    a merge, assigns the refreshed value to a local scalar instead of the
    cache, so a merged component keeps its pre-merge self-term for every
    later distance evaluation. This port refreshes the cache, which changes
    which partner is chosen whenever a merged component is later a candidate
    (three of four multivariate test cases). The fixture tests pin this port
    against a MATLAB run with that one assignment corrected. The KL path is
    unaffected and matches MATLAB unmodified.

    References
    ----------
    - [1] M. West, "Approximating posterior distributions by mixture,"
      Journal of the Royal Statistical Society, Series B, 1993.
    - [2] H. D. Chen, K. C. Chang, and C. Smith, "Constrained optimized
      weight adaptation for Gaussian mixture reduction," Proc. SPIE 7697,
      2010.

    Examples
    --------
    >>> import numpy as np
    >>> comps = [
    ...     GaussianComponent(0.25, np.array([0., 0.]), np.eye(2) * 0.1),
    ...     GaussianComponent(0.25, np.array([0.1, 0.]), np.eye(2) * 0.1),
    ...     GaussianComponent(0.25, np.array([5., 5.]), np.eye(2) * 0.1),
    ...     GaussianComponent(0.25, np.array([5.1, 5.]), np.eye(2) * 0.1),
    ... ]
    >>> result = reduce_mixture_west(comps, max_components=2)
    >>> len(result.components)
    2
    """
    if distance not in ("kl", "ise"):
        raise ValueError(f"distance must be 'kl' or 'ise', got {distance!r}")

    n_original = len(components)
    if n_original == 0:
        return ReductionResult([], 0, 0, 0.0)

    working = prune_mixture(components, weight_threshold)
    n = len(working)
    if n <= max_components:
        return ReductionResult(working, n_original, n, 0.0)

    w = np.array([c.weight for c in working], dtype=np.float64)
    mu = np.array([c.mean for c in working], dtype=np.float64)
    P = np.array([c.covariance for c in working], dtype=np.float64)
    d = mu.shape[1]
    det = np.array([np.linalg.det(P[i]) for i in range(n)])
    if distance == "ise":
        jrr = ((4 * np.pi) ** d * det) ** -0.5
    cost = w / det if enhanced else w.copy()
    gamma_val = np.inf if gamma is None else gamma
    k_lim = np.inf if k_max is None else k_max

    idx = list(range(n))
    k_final = max_components
    total_cost = 0.0
    for r in range(n, max_components, -1):
        live = idx[:r]
        i1 = int(np.argmin(cost[live]))
        f1 = live[i1]
        best = np.inf
        i2 = -1
        for i in range(r):
            if i == i1:
                continue
            f = live[i]
            if distance == "ise":
                dist = _west_ise_distance(mu[f1], P[f1], mu[f], P[f], jrr[f])
            else:
                dist = _west_kl_distance(mu[f1], P[f1], mu[f], P[f], det[f1], det[f])
            if dist < best:
                best = dist
                i2 = i
        if best >= gamma_val and r <= k_lim:
            k_final = r
            break
        f2 = live[i2]
        w_merged = w[f1] + w[f2]
        lam1 = w[f1] / w_merged
        lam2 = w[f2] / w_merged
        diff = mu[f1] - mu[f2]
        P[f1] = lam1 * P[f1] + lam2 * P[f2] + lam1 * lam2 * np.outer(diff, diff)
        mu[f1] = lam1 * mu[f1] + lam2 * mu[f2]
        w[f1] = w_merged
        det[f1] = np.linalg.det(P[f1])
        if distance == "ise":
            jrr[f1] = ((4 * np.pi) ** d * det[f1]) ** -0.5
        cost[f1] = w_merged / det[f1] if enhanced else cost[f1] + cost[f2]
        total_cost += best
        idx[i2] = idx[r - 1]

    keep = idx[:k_final]
    reduced = [GaussianComponent(float(w[i]), mu[i].copy(), P[i].copy()) for i in keep]
    return ReductionResult(reduced, n_original, len(reduced), total_cost)


class GaussianMixture:
    """
    Gaussian Mixture representation with reduction operations.

    Provides an object-oriented interface for Gaussian mixture operations
    including density evaluation, sampling, and reduction.

    Parameters
    ----------
    components : list of GaussianComponent, optional
        Initial components. If None, creates empty mixture.

    Attributes
    ----------
    components : list of GaussianComponent
        Current mixture components.

    Examples
    --------
    >>> import numpy as np
    >>> gm = GaussianMixture()
    >>> gm.add_component(0.5, np.array([0., 0.]), np.eye(2) * 0.1)
    >>> gm.add_component(0.5, np.array([2., 2.]), np.eye(2) * 0.1)
    >>> len(gm)
    2
    >>> gm.mean  # Mixture mean
    array([1., 1.])
    """

    def __init__(self, components: Optional[List[GaussianComponent]] = None):
        if components is None:
            self.components: List[GaussianComponent] = []
        else:
            self.components = list(components)

    def __len__(self) -> int:
        return len(self.components)

    def add_component(
        self,
        weight: float,
        mean: ArrayLike,
        covariance: ArrayLike,
    ) -> None:
        """
        Add a component to the mixture.

        Parameters
        ----------
        weight : float
            Component weight.
        mean : array_like
            Mean vector.
        covariance : array_like
            Covariance matrix.
        """
        mean = np.asarray(mean, dtype=np.float64).flatten()
        covariance = np.asarray(covariance, dtype=np.float64)
        self.components.append(GaussianComponent(weight, mean, covariance))

    def normalize_weights(self) -> None:
        """Normalize component weights to sum to 1."""
        total = sum(c.weight for c in self.components)
        if total > 0:
            self.components = [
                GaussianComponent(c.weight / total, c.mean, c.covariance)
                for c in self.components
            ]

    @property
    def weights(self) -> NDArray[np.floating]:
        """Component weights as array."""
        return np.array([c.weight for c in self.components])

    @property
    def means(self) -> List[NDArray[np.floating]]:
        """List of component means."""
        return [c.mean for c in self.components]

    @property
    def covariances(self) -> List[NDArray[np.floating]]:
        """List of component covariances."""
        return [c.covariance for c in self.components]

    @property
    def mean(self) -> NDArray[np.floating]:
        """Mixture mean (moment-matched)."""
        if not self.components:
            raise ValueError("Mixture is empty")
        m, _ = moment_match(self.weights, self.means, self.covariances)
        return m

    @property
    def covariance(self) -> NDArray[np.floating]:
        """Mixture covariance (moment-matched)."""
        if not self.components:
            raise ValueError("Mixture is empty")
        _, P = moment_match(self.weights, self.means, self.covariances)
        return P

    @property
    def dim(self) -> int:
        """Dimension of the state space."""
        if not self.components:
            return 0
        return len(self.components[0].mean)

    def pdf(self, x: ArrayLike) -> float:
        """
        Evaluate mixture probability density at x.

        Parameters
        ----------
        x : array_like
            Point at which to evaluate density.

        Returns
        -------
        density : float
            Mixture probability density.
        """
        x = np.asarray(x, dtype=np.float64).flatten()

        if not self.components:
            return 0.0

        density = 0.0
        for c in self.components:
            density += c.weight * self._gaussian_pdf(x, c.mean, c.covariance)

        return density

    def _gaussian_pdf(
        self,
        x: NDArray[np.floating],
        mean: NDArray[np.floating],
        cov: NDArray[np.floating],
    ) -> float:
        """Evaluate single Gaussian PDF."""
        n = len(x)
        diff = x - mean

        try:
            cov_inv = np.linalg.inv(cov)
            sign, log_det = np.linalg.slogdet(cov)
            if sign <= 0:
                return 0.0

            mahal_sq = diff @ cov_inv @ diff
            log_pdf = -0.5 * (n * np.log(2 * np.pi) + log_det + mahal_sq)
            return np.exp(log_pdf)
        except np.linalg.LinAlgError:
            return 0.0

    def sample(
        self,
        n_samples: int = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> NDArray[np.floating]:
        """
        Draw samples from the mixture.

        Parameters
        ----------
        n_samples : int
            Number of samples to draw.
        rng : numpy.random.Generator, optional
            Random number generator.

        Returns
        -------
        samples : ndarray
            Samples, shape (n_samples, n) or (n,) if n_samples=1.
        """
        if not self.components:
            raise ValueError("Mixture is empty")

        if rng is None:
            rng = np.random.default_rng()

        # Choose components based on weights
        weights = self.weights
        weights = weights / weights.sum()  # Normalize
        component_indices = rng.choice(len(self.components), size=n_samples, p=weights)

        # Sample from chosen components
        samples = []
        for idx in component_indices:
            c = self.components[idx]
            sample = rng.multivariate_normal(c.mean, c.covariance)
            samples.append(sample)

        samples = np.array(samples)
        if n_samples == 1:
            return samples[0]
        return samples

    def prune(self, weight_threshold: float = 1e-5) -> "GaussianMixture":
        """
        Remove low-weight components and renormalize.

        Surviving weights are rescaled to sum to 1, and if every component
        falls below the threshold the single highest-weight one is kept
        rather than returning an empty mixture. Neither was stated here,
        though the module-level `prune_mixture` documents both.

        Parameters
        ----------
        weight_threshold : float
            Minimum weight to retain.

        Returns
        -------
        pruned : GaussianMixture
            New mixture with low-weight components removed.
        """
        pruned = prune_mixture(self.components, weight_threshold)
        return GaussianMixture(pruned)

    def reduce_runnalls(self, max_components: int) -> "GaussianMixture":
        """
        Reduce mixture using Runnalls' algorithm.

        Parameters
        ----------
        max_components : int
            Maximum number of components.

        Returns
        -------
        reduced : GaussianMixture
            Reduced mixture.
        """
        result = reduce_mixture_runnalls(self.components, max_components)
        return GaussianMixture(result.components)

    def reduce_west(self, max_components: int) -> "GaussianMixture":
        """
        Reduce mixture using West's algorithm.

        Parameters
        ----------
        max_components : int
            Maximum number of components.

        Returns
        -------
        reduced : GaussianMixture
            Reduced mixture.
        """
        result = reduce_mixture_west(self.components, max_components)
        return GaussianMixture(result.components)

    def copy(self) -> "GaussianMixture":
        """Create a deep copy of the mixture."""
        return GaussianMixture(
            [
                GaussianComponent(c.weight, c.mean.copy(), c.covariance.copy())
                for c in self.components
            ]
        )


__all__ = [
    "GaussianComponent",
    "MergeResult",
    "ReductionResult",
    "moment_match",
    "runnalls_merge_cost",
    "merge_gaussians",
    "prune_mixture",
    "reduce_mixture_runnalls",
    "reduce_mixture_west",
    "GaussianMixture",
]
