"""
Constrained Extended Kalman Filter (CEKF).

Extends the Extended Kalman Filter to enforce constraints on the state
estimate. After each update the estimate is projected onto the feasible set
by minimizing the covariance-weighted distance to it, subject to all
equality and inequality constraints at once (an active-set quadratic
program, iterated on the linearized constraints), and the covariance is
projected onto the constraints active at that solution.

References
----------
- Simon, D. (2006). Optimal State Estimation: Kalman, H∞, and Nonlinear
  Approaches. Wiley-Interscience.
- Simon, D. & Simon, D. L. (2010). Constrained Kalman filtering via
  density function truncation. Journal of Guidance, Control, and Dynamics.
"""

import warnings
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import nnls

from pytcl.dynamic_estimation.kalman.extended import ekf_predict, ekf_update
from pytcl.dynamic_estimation.kalman.linear import KalmanPrediction, KalmanUpdate

# Relative singular-value cutoff for the unit-diagonal Gram matrix of the
# active constraint rows in ConstrainedEKF._project_onto_constraints.
_GRAM_RTOL = 1e-10

# Relative floor for the projected covariance's eigenvalues, in the same
# method. An absolute 1e-10 either overstates a genuinely near-zero
# constrained-direction eigenvalue (harmless but misleading below
# P-scale 1e-6) or, once P's own eigenvalues drop below 1e-10, clamps
# the *unconstrained* direction up to 1e-10 too -- a 100x inflation at
# P-scale 1e-12. Scaled to the incoming covariance's largest eigenvalue
# instead: measured worst-case negative-eigenvalue roundoff of the
# projected covariance, across 20000 randomized projections (n=2..7,
# 1..n active rows, P-scale 1e-15..1e3), was 1.48e-10 relative to that
# eigenvalue; sqrt(machine epsilon) sits two orders of magnitude above.
_EIG_FLOOR_REL = np.sqrt(np.finfo(np.float64).eps)


class ConstraintFunction:
    """Base class for state constraints."""

    def __init__(
        self,
        g: Callable[[NDArray[Any]], NDArray[Any]],
        G: Optional[Callable[[NDArray[Any]], NDArray[Any]]] = None,
        constraint_type: str = "inequality",
    ):
        """
        Define a constraint: g(x) ≤ 0 (inequality) or g(x) = 0 (equality).

        Parameters
        ----------
        g : callable
            Constraint function: g(x) -> scalar or array
            Inequality: g(x) ≤ 0
            Equality: g(x) = 0
        G : callable, optional
            Jacobian of g with respect to x: ∂g/∂x
            If None, computed numerically.
        constraint_type : {'inequality', 'equality'}
            Constraint type.
        """
        self.g = g
        self.G = G
        self.constraint_type = constraint_type

    def evaluate(self, x: NDArray[Any]) -> NDArray[Any]:
        """Evaluate constraint at state x."""
        return np.atleast_1d(np.asarray(self.g(x), dtype=np.float64))

    def jacobian(self, x: NDArray[Any]) -> NDArray[Any]:
        """Compute constraint Jacobian at x."""
        if self.G is not None:
            return np.atleast_2d(np.asarray(self.G(x), dtype=np.float64))
        else:
            # Numerical differentiation
            eps = 1e-6
            n = len(x)
            g_x = self.evaluate(x)
            m = len(g_x)
            J = np.zeros((m, n))
            for i in range(n):
                x_plus = x.copy()
                x_plus[i] += eps
                g_plus = self.evaluate(x_plus)
                J[:, i] = (g_plus - g_x) / eps
            return J

    def is_satisfied(self, x: NDArray[Any], tol: float = 1e-6) -> bool:
        """Check if constraint is satisfied."""
        g_val = self.evaluate(x)
        if self.constraint_type == "inequality":
            return bool(np.all(g_val <= tol))
        else:  # equality
            return np.allclose(g_val, 0, atol=tol)


def _violation(g_val: NDArray[Any], constraint_type: str) -> NDArray[Any]:
    """Per-row violation, on the same scale `is_satisfied` thresholds."""
    if constraint_type == "inequality":
        return np.maximum(g_val, 0.0)
    return np.abs(g_val)


class ConstrainedEKF:
    """
    Extended Kalman Filter with state constraints.

    Enforces linear and/or nonlinear constraints on the state estimate by
    covariance-weighted projection onto the feasible set (see
    ``_project_onto_constraints``).

    Attributes
    ----------
    constraints : list of ConstraintFunction
        List of active constraints.
    """

    def __init__(self) -> None:
        """Initialize Constrained EKF."""
        self.constraints: list[ConstraintFunction] = []

    def add_constraint(self, constraint: ConstraintFunction) -> None:
        """
        Add a constraint to the filter.

        Parameters
        ----------
        constraint : ConstraintFunction
            Constraint to enforce.
        """
        self.constraints.append(constraint)

    def predict(
        self,
        x: ArrayLike,
        P: ArrayLike,
        f: Callable[[NDArray[Any]], NDArray[Any]],
        F: ArrayLike,
        Q: ArrayLike,
    ) -> KalmanPrediction:
        """
        Constrained EKF prediction step.

        Performs standard EKF prediction. Constraints are neither enforced
        nor checked here -- the body is a plain ``ekf_predict`` call and
        ``self.constraints`` is not consulted, so a predicted state may
        violate them silently. Enforcement happens in the update step.

        Parameters
        ----------
        x : array_like
            Current state estimate, shape (n,).
        P : array_like
            Current state covariance, shape (n, n).
        f : callable
            Nonlinear state transition function.
        F : array_like
            Jacobian of f at current state.
        Q : array_like
            Process noise covariance, shape (n, n).

        Returns
        -------
        result : KalmanPrediction
            Predicted state and covariance.
        """
        return ekf_predict(x, P, f, F, Q)

    def update(
        self,
        x: ArrayLike,
        P: ArrayLike,
        z: ArrayLike,
        h: Callable[[NDArray[Any]], NDArray[Any]],
        H: ArrayLike,
        R: ArrayLike,
    ) -> KalmanUpdate:
        """
        Constrained EKF update step.

        Performs standard EKF update, then projects the result onto the
        feasible set: the state that minimizes (x_c - x)ᵀ P⁻¹ (x_c - x)
        subject to every constraint, with the covariance projected onto the
        constraints active at that state.

        Parameters
        ----------
        x : array_like
            Predicted state estimate, shape (n,).
        P : array_like
            Predicted state covariance, shape (n, n).
        z : array_like
            Measurement, shape (m,).
        h : callable
            Nonlinear measurement function.
        H : array_like
            Jacobian of h at current state.
        R : array_like
            Measurement noise covariance, shape (m, m).

        Returns
        -------
        result : KalmanUpdate
            Updated state and covariance (constrained).
        """
        # Standard EKF update
        result = ekf_update(x, P, z, h, H, R)
        x_upd = result.x
        P_upd = result.P

        # Apply constraint projection
        if self.constraints:
            x_upd, P_upd = self._project_onto_constraints(x_upd, P_upd)

        return KalmanUpdate(
            x=x_upd,
            P=P_upd,
            y=result.y,
            S=result.S,
            K=result.K,
            likelihood=result.likelihood,
        )

    def _project_onto_constraints(
        self,
        x: NDArray[Any],
        P: NDArray[Any],
        max_iter: int = 10,
        tol: float = 1e-6,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """
        Project state and covariance onto the feasible set.

        The projected state solves

            minimize   (x_c - x)ᵀ P⁻¹ (x_c - x)
            subject to g_i(x_c) <= 0 (inequality rows), g_i(x_c) = 0 (equality rows)

        over every row of every constraint at once. Each iteration
        linearizes all rows about the current iterate and solves the
        resulting quadratic program exactly with an active-set method
        (`_covariance_weighted_qp`), so a row that is violated at ``x``
        but slack at the optimum does not move the state, and the result
        does not depend on constraint order. For linear constraints one
        iteration is exact. The iteration stops once every row holds to
        ``tol`` and the iterate has stopped moving, where the KKT
        conditions of the nonlinear problem hold at the linearization.

        The covariance is then projected onto the active set only -- the
        equality rows and the inequality rows with a positive Lagrange
        multiplier at the solution:

            P <- P - P Aᵀ (A P Aᵀ)⁺ A P,

        with ``A`` the active rows' Jacobian at the solution.

        Parameters
        ----------
        x : ndarray
            State estimate, shape (n,).
        P : ndarray
            Covariance matrix, shape (n, n).
        max_iter : int
            Maximum linearize-and-solve iterations.
        tol : float
            Constraint tolerance on g.

        Returns
        -------
        x_proj : ndarray
            Constrained state estimate.
        P_proj : ndarray
            Projected covariance.

        Raises
        ------
        ValueError
            If the linearized constraints admit no feasible point.
        np.linalg.LinAlgError
            If the projected covariance is not positive semi-definite
            beyond eigh roundoff.
        """
        x0 = np.asarray(x, dtype=np.float64).copy()
        P_proj = np.asarray(P, dtype=np.float64).copy()

        if all(c.is_satisfied(x0, tol) for c in self.constraints):
            return x0, P_proj

        # P = L Lᵀ turns the covariance-weighted problem into a Euclidean
        # least-distance one; the eigh factor also covers a rank-deficient
        # P, which a Cholesky factor would not.
        evals, evecs = np.linalg.eigh((P_proj + P_proj.T) / 2)
        L = evecs * np.sqrt(np.clip(evals, 0.0, None))

        x_proj = x0.copy()
        for _ in range(max_iter):
            g_val, G, is_eq = self._stack_rows(x_proj)
            # g(x_proj) + G (x_c - x_proj) <= 0, as a constraint on x_c - x0.
            b = G @ (x_proj - x0) - g_val
            d, active = _covariance_weighted_qp(G, b, is_eq, L)
            x_new = x0 + d
            step = np.linalg.norm(x_new - x_proj)
            x_proj = x_new
            if step <= tol * max(1.0, float(np.linalg.norm(x_proj))) and all(
                c.is_satisfied(x_proj, tol) for c in self.constraints
            ):
                break
        else:
            unsatisfied = [
                c for c in self.constraints if not c.is_satisfied(x_proj, tol)
            ]
            if unsatisfied:
                worst = max(
                    float(np.max(_violation(c.evaluate(x_proj), c.constraint_type)))
                    for c in unsatisfied
                )
                warnings.warn(
                    f"constrained EKF state projection did not converge "
                    f"after {max_iter} iterations; largest constraint "
                    f"violation {worst:.3e} exceeds tol {tol:.3e}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        _, G, _ = self._stack_rows(x_proj)
        A = G[active]
        AP = A @ P_proj
        APAt = AP @ A.T
        scale = np.sqrt(np.clip(np.diag(APAt), 0.0, None))
        keep = scale > 0
        if not np.any(keep):
            return x_proj, P_proj
        AP = AP[keep] / scale[keep, None]
        APAt = APAt[np.ix_(keep, keep)] / np.outer(scale[keep], scale[keep])
        # With a unit-diagonal Gram matrix, a singular value below
        # _GRAM_RTOL means the active rows are linearly dependent (a
        # degenerate vertex); pinv then projects out their common span once.
        P_proj = (
            P_proj - AP.T @ np.linalg.pinv(APAt, rtol=_GRAM_RTOL, hermitian=True) @ AP
        )
        P_proj = (P_proj + P_proj.T) / 2

        # Floor eigenvalues relative to the incoming covariance's scale --
        # see _EIG_FLOOR_REL. Not the projected matrix's own: n independent
        # active rows legitimately leave it at roundoff level. An
        # eigenvalue more negative than -eig_floor is too large to be
        # roundoff, so the projection is genuinely non-PSD.
        eigvals, eigvecs = np.linalg.eigh(P_proj)
        eig_floor = _EIG_FLOOR_REL * np.max(np.abs(evals))
        most_neg_eig = eigvals.min()
        if most_neg_eig < -eig_floor:
            raise np.linalg.LinAlgError(
                f"constrained EKF covariance projection is not "
                f"positive semi-definite: eigenvalue {most_neg_eig:.6e} "
                f"is too negative to be eigh roundoff"
            )
        if np.any(eigvals < eig_floor):
            eigvals[eigvals < eig_floor] = eig_floor
            P_proj = eigvecs @ np.diag(eigvals) @ eigvecs.T

        return x_proj, P_proj

    def _stack_rows(
        self, x: NDArray[Any]
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[np.bool_]]:
        """Values, Jacobian rows and equality flags of every constraint row."""
        g_parts, G_parts, eq_parts = [], [], []
        for c in self.constraints:
            g = c.evaluate(x)
            g_parts.append(g)
            G_parts.append(c.jacobian(x).reshape(len(g), len(x)))
            eq_parts.append(np.full(len(g), c.constraint_type == "equality"))
        return (
            np.concatenate(g_parts),
            np.vstack(G_parts),
            np.concatenate(eq_parts),
        )


def _covariance_weighted_qp(
    A: NDArray[Any],
    b: NDArray[Any],
    is_eq: NDArray[np.bool_],
    L: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[np.bool_]]:
    """
    Solve min dᵀ (L Lᵀ)⁻¹ d subject to A d <= b (rows with ``is_eq``: A d = b).

    With d = L u this is the least-distance problem min ||u|| subject to
    E u >= f, E = -A L, f = -b, solved through the Lawson-Hanson
    non-negative least-squares active-set algorithm (Lawson & Hanson,
    *Solving Least Squares Problems*, 1974, ch. 23): NNLS on
    [Eᵀ; fᵀ] w ~ e_{n+1} terminates when its KKT conditions hold, and its
    solution w gives u = Eᵀ λ with Lagrange multipliers λ = w / (1 - fᵀw)
    >= 0. Equality rows enter as a pair of opposed inequalities.

    Returns
    -------
    d : ndarray
        The minimizing step, shape (n,).
    active : ndarray of bool
        Per row of ``A``: equality rows with a nonzero gradient, and
        inequality rows whose multiplier is positive.
    """
    m = A.shape[0]
    E = np.vstack([-(A @ L), (A @ L)[is_eq]])
    f = np.concatenate([-b, b[is_eq]])
    row = np.concatenate([np.arange(m), np.flatnonzero(is_eq)])

    norms = np.linalg.norm(E, axis=1)
    # A row with no gradient constrains nothing unless it is unsatisfiable.
    flat = norms == 0
    if np.any(f[flat] > 0):
        raise ValueError(
            "constrained EKF projection: a constraint row with zero "
            "sensitivity to the state is violated, so no feasible point exists"
        )
    E = E[~flat] / norms[~flat, None]
    f = f[~flat] / norms[~flat]
    row = row[~flat]

    active = np.zeros(m, dtype=bool)
    active[np.flatnonzero(is_eq)] = np.linalg.norm(A[is_eq] @ L, axis=1) > 0
    s = float(np.max(np.abs(f), initial=0.0))
    if s == 0.0:
        return np.zeros(L.shape[0]), active

    n = L.shape[1]
    M = np.vstack([E.T, f / s])
    target = np.zeros(n + 1)
    target[n] = 1.0
    w, _ = nnls(M, target)
    r = M @ w - target
    if abs(r[n]) <= np.finfo(np.float64).eps * (1.0 + np.abs(M).sum() * w.max()):
        raise ValueError(
            "constrained EKF projection: the linearized constraints admit no "
            "feasible point"
        )
    u = -r[:n] / r[n] * s
    active[row[w > 0]] = True
    return L @ u, active


def constrained_ekf_predict(
    x: ArrayLike,
    P: ArrayLike,
    f: Callable[[NDArray[Any]], NDArray[Any]],
    F: ArrayLike,
    Q: ArrayLike,
) -> KalmanPrediction:
    """
    Convenience function for constrained EKF prediction.

    Parameters
    ----------
    x : array_like
        Current state estimate.
    P : array_like
        Current covariance.
    f : callable
        Nonlinear dynamics function.
    F : array_like
        Jacobian of f.
    Q : array_like
        Process noise covariance.

    Returns
    -------
    result : KalmanPrediction
        Predicted state and covariance.
    """
    cekf = ConstrainedEKF()
    return cekf.predict(x, P, f, F, Q)


def constrained_ekf_update(
    x: ArrayLike,
    P: ArrayLike,
    z: ArrayLike,
    h: Callable[[NDArray[Any]], NDArray[Any]],
    H: ArrayLike,
    R: ArrayLike,
    constraints: Optional[list[ConstraintFunction]] = None,
) -> KalmanUpdate:
    """
    Convenience function for constrained EKF update.

    Parameters
    ----------
    x : array_like
        Predicted state.
    P : array_like
        Predicted covariance.
    z : array_like
        Measurement.
    h : callable
        Nonlinear measurement function.
    H : array_like
        Jacobian of h.
    R : array_like
        Measurement noise covariance.
    constraints : list, optional
        List of ConstraintFunction objects.

    Returns
    -------
    result : KalmanUpdate
        Updated state and covariance.
    """
    cekf = ConstrainedEKF()
    if constraints:
        for c in constraints:
            cekf.add_constraint(c)
    return cekf.update(x, P, z, h, H, R)


__all__ = [
    "ConstraintFunction",
    "ConstrainedEKF",
    "constrained_ekf_predict",
    "constrained_ekf_update",
]
