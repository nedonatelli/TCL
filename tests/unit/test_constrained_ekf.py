"""Unit tests for Constrained Extended Kalman Filter (CEKF).

Tests cover:
- Basic constraint satisfaction verification
- Linear constraints (bounds on states)
- Nonlinear constraint enforcement
- Covariance positive definiteness after projection
- Comparison with standard EKF
- Multiple simultaneous constraints
- Edge cases and numerical stability
"""

import numpy as np
import pytest

from pytcl.dynamic_estimation.kalman import (
    ConstrainedEKF,
    ConstraintFunction,
    constrained_ekf_predict,
    constrained_ekf_update,
)
from pytcl.dynamic_estimation.kalman.linear import KalmanPrediction, KalmanUpdate


def _qp_oracle(x0, P, g, eq=None):
    """Nearest feasible point in the P-weighted metric, by scipy SLSQP.

    Independent of the active-set code under test: a general-purpose
    nonlinear solver on (x - x0)ᵀ P⁻¹ (x - x0) with g(x) <= 0 (and
    eq(x) = 0 if given).
    """
    from scipy.optimize import minimize

    Pinv = np.linalg.inv(P)
    cons = [{"type": "ineq", "fun": lambda x: -np.atleast_1d(g(x))}]
    if eq is not None:
        cons.append({"type": "eq", "fun": lambda x: np.atleast_1d(eq(x))})
    res = minimize(
        lambda x: (x - x0) @ Pinv @ (x - x0),
        x0,
        jac=lambda x: 2 * Pinv @ (x - x0),
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    assert res.success, res.message
    return res.x


class TestConstraintFunction:
    """Test ConstraintFunction base class."""

    def test_constraint_evaluation_inequality(self):
        """Test evaluation of inequality constraint g(x) <= 0."""

        # Constraint: x[0] <= 10 (i.e., x[0] - 10 <= 0)
        def constraint_fn(x):
            return np.array([x[0] - 10])

        constraint = ConstraintFunction(constraint_fn)

        # x = [5, 0] satisfies constraint
        assert constraint.evaluate(np.array([5.0, 0.0])).shape == (1,)
        assert constraint.evaluate(np.array([5.0, 0.0]))[0] < 0

        # x = [15, 0] violates constraint
        assert constraint.evaluate(np.array([15.0, 0.0]))[0] > 0

    def test_constraint_multiple(self):
        """Test multiple constraints simultaneously."""

        # Constraints: -10 <= x[0] <= 10
        def constraint_fn(x):
            return np.array([x[0] - 10, -x[0] - 10])  # x[0] <= 10  # x[0] >= -10

        constraint = ConstraintFunction(constraint_fn)

        # x = [5, 0] satisfies both
        c_vals = constraint.evaluate(np.array([5.0, 0.0]))
        assert np.all(c_vals <= 0)

        # x = [15, 0] violates first
        c_vals = constraint.evaluate(np.array([15.0, 0.0]))
        assert c_vals[0] > 0

    def test_constraint_satisfaction_check(self):
        """Test constraint satisfaction verification."""

        def constraint_fn(x):
            return np.array([x[0] - 10])

        constraint = ConstraintFunction(constraint_fn)

        # Satisfied
        assert constraint.is_satisfied(np.array([5.0, 0.0]))

        # Not satisfied
        assert not constraint.is_satisfied(np.array([15.0, 0.0]))

        # On boundary (small tolerance)
        assert constraint.is_satisfied(np.array([10.0 - 1e-7, 0.0]))

    def test_numerical_jacobian(self):
        """Test numerical Jacobian computation."""

        def constraint_fn(x):
            return np.array([x[0] ** 2 - 25])  # g(x) = x[0]^2 - 25

        constraint = ConstraintFunction(constraint_fn)

        x = np.array([4.0, 0.0])
        G = constraint.jacobian(x)

        # Expected Jacobian: dg/dx = [2*x[0], 0] = [8, 0]
        assert G.shape == (1, 2)
        assert np.isclose(G[0, 0], 8.0, atol=1e-5)
        assert np.isclose(G[0, 1], 0.0, atol=1e-5)

    def test_analytical_jacobian(self):
        """Test constraint with analytical Jacobian."""

        def constraint_fn(x):
            return np.array([x[0] - 10])

        def jacobian_fn(x):
            return np.array([[1.0, 0.0]])

        # Use 'G' parameter name, not 'jacobian_fn'
        constraint = ConstraintFunction(constraint_fn, G=jacobian_fn)

        x = np.array([5.0, 3.0])
        G = constraint.jacobian(x)

        assert G.shape == (1, 2)
        assert np.allclose(G, [[1.0, 0.0]])


class TestConstrainedEKFBasic:
    """Test basic Constrained EKF functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        # Simple linear system: x[k+1] = x[k] + 0.1*v[k]
        self.F = np.array([[1.0, 0.1], [0.0, 1.0]])
        self.Q = np.eye(2) * 0.01

        # Measurement: z = x[0] + noise
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[0.1]])

        # Initial state
        self.x0 = np.array([0.0, 0.0])
        self.P0 = np.eye(2)

    def test_cekf_initialization(self):
        """Test CEKF initialization."""
        cekf = ConstrainedEKF()

        assert len(cekf.constraints) == 0

    def test_add_constraint(self):
        """Test adding constraints to CEKF."""

        def constraint_fn(x):
            return np.array([x[0] - 10])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()

        cekf.add_constraint(constraint)
        assert len(cekf.constraints) == 1

    def test_predict_without_constraints(self):
        """Test prediction step without constraints."""
        cekf = ConstrainedEKF()

        # Linear prediction function: x[k+1] = F @ x[k]
        def f(x):
            return self.F @ x

        # Predict from x0
        prediction = cekf.predict(self.x0, self.P0, f, self.F, self.Q)

        assert prediction.x.shape == self.x0.shape
        assert prediction.P.shape == self.P0.shape

        # Check that covariance increased due to process noise
        assert np.trace(prediction.P) > np.trace(self.P0)

    def test_update_without_constraints(self):
        """Test update step without constraints."""
        cekf = ConstrainedEKF()

        # Linear measurement function: z = H @ x
        def h(x):
            return self.H @ x

        # First predict
        x_pred, P_pred = np.array([0.0, 0.0]), np.eye(2)

        # Then update with measurement
        z = np.array([0.5])
        update = cekf.update(x_pred, P_pred, z, h, self.H, self.R)

        assert update.x.shape == x_pred.shape
        assert update.P.shape == P_pred.shape


class TestConstrainedEKFLinearConstraints:
    """Test CEKF with linear constraints."""

    def setup_method(self):
        """Set up test with constrained system."""
        self.F = np.array([[1.0, 0.1], [0.0, 1.0]])
        self.Q = np.eye(2) * 0.01
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[0.1]])

        self.x0 = np.array([0.0, 0.0])
        self.P0 = np.eye(2)

    def test_position_bound_constraint(self):
        """Test constraint on position: |x[0]| <= 10."""

        def constraint_fn(x):
            return np.array([x[0] - 10, -x[0] - 10])  # x[0] <= 10  # x[0] >= -10

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        # Create a violating state (x[0] = 15 violates x[0] <= 10)
        x_violating = np.array([15.0, 0.0])
        P = np.eye(2)

        # Project onto constraints
        x_proj, P_proj = cekf._project_onto_constraints(x_violating, P)

        # Check that constraint is now satisfied
        assert constraint.is_satisfied(x_proj)

        # Check that covariance is still positive definite
        eigvals = np.linalg.eigvalsh(P_proj)
        assert np.all(eigvals > -1e-10)  # All non-negative (numerical tolerance)

    def test_velocity_bound_constraint(self):
        """Test constraint on velocity: |x[1]| <= 5."""

        def constraint_fn(x):
            return np.array([x[1] - 5, -x[1] - 5])  # v <= 5  # v >= -5

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        # Create violating state
        x_violating = np.array([5.0, 10.0])
        P = np.eye(2)

        # Project
        x_proj, P_proj = cekf._project_onto_constraints(x_violating, P)

        # Constraint satisfied
        assert constraint.is_satisfied(x_proj)

        # Covariance positive definite
        eigvals = np.linalg.eigvalsh(P_proj)
        assert np.all(eigvals > -1e-10)

    def test_multiple_constraints(self):
        """Test multiple simultaneous linear constraints."""

        def constraint_fn(x):
            return np.array(
                [
                    x[0] - 10,  # pos <= 10
                    -x[0] - 10,  # pos >= -10
                    x[1] - 5,  # vel <= 5
                    -x[1] - 5,  # vel >= -5
                ]
            )

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        # Violate both upper bounds, with correlated covariance so the
        # nearest feasible point is not the axis-aligned clip.
        x_violating = np.array([20.0, 15.0])
        P = np.array([[2.0, 0.8], [0.8, 1.0]])

        x_proj, P_proj = cekf._project_onto_constraints(x_violating, P)

        expected = _qp_oracle(x_violating, P, constraint_fn)
        np.testing.assert_allclose(x_proj, expected, atol=1e-6)
        np.testing.assert_allclose(x_proj, [10.0, 5.0], atol=1e-6)
        # Both upper bounds bind, so the projected covariance is ~0.
        assert np.max(np.abs(P_proj)) < 1e-7

    def test_box_constraint_masks_only_violated_row(self):
        """Two-sided box |x[0]| <= 1 from x = (3, 0) must project to the
        violated boundary, not to the midpoint of the feasible region.

        Regression test for `_project_onto_constraints` computing `mask`
        (which rows of a multi-row constraint are violated) and never
        applying it to `G`/`g_val`: with both box rows left in, G P G^T
        over all rows is [[1, -1], [-1, 1]] (rank 1 of 2, exactly
        singular), and the unmasked solve returned x = (0, 0) -- the
        midpoint, not the boundary. Row 0 (x[0] - 1 = 2) is violated;
        row 1 (-x[0] - 1 = -4) is not, and must be excluded.
        """

        def constraint_fn(x):
            return np.array([x[0] - 1, -x[0] - 1])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.add_constraint(constraint)

        x = np.array([3.0, 0.0])
        P = np.eye(2)

        x_proj, P_proj = cekf._project_onto_constraints(x, P)

        assert np.allclose(x_proj, [1.0, 0.0])
        eigvals = np.linalg.eigvalsh(P_proj)
        assert np.all(eigvals > -1e-10)


class TestConstrainedEKFNonlinear:
    """Test CEKF with nonlinear constraints."""

    def setup_method(self):
        """Set up system with nonlinear dynamics."""
        self.F = np.array([[1.0, 0.1], [0.0, 0.95]])
        self.Q = np.eye(2) * 0.01
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[0.1]])

    def test_circular_bound_constraint(self):
        """Test nonlinear constraint: x[0]^2 + x[1]^2 <= 25."""

        def constraint_fn(x):
            # Circle with radius 5
            return np.array([x[0] ** 2 + x[1] ** 2 - 25])

        def jacobian_fn(x):
            return np.array([[2 * x[0], 2 * x[1]]])

        constraint = ConstraintFunction(constraint_fn, G=jacobian_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        # State outside circle
        x_violating = np.array([6.0, 6.0])
        P = np.eye(2)

        # Project
        x_proj, P_proj = cekf._project_onto_constraints(x_violating, P)

        # Check constraint (with tolerance)
        c_val = constraint.evaluate(x_proj)[0]
        assert c_val <= 1e-6

        # Covariance positive definite
        eigvals = np.linalg.eigvalsh(P_proj)
        assert np.all(eigvals > -1e-10)

    def test_energy_constraint(self):
        """Test energy-like constraint: 0.5*x[0]^2 + 0.5*x[1]^2 <= E_max."""
        E_max = 10.0

        def constraint_fn(x):
            # Energy constraint
            return np.array([0.5 * x[0] ** 2 + 0.5 * x[1] ** 2 - E_max])

        def jacobian_fn(x):
            return np.array([[x[0], x[1]]])

        constraint = ConstraintFunction(constraint_fn, G=jacobian_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        # High energy state
        x_high = np.array([5.0, 5.0])
        P = np.eye(2)

        # Project
        x_proj, P_proj = cekf._project_onto_constraints(x_high, P)

        # Energy constraint satisfied
        energy = 0.5 * x_proj[0] ** 2 + 0.5 * x_proj[1] ** 2
        assert energy <= E_max + 1e-6


class TestConstrainedEKFCovarianceProperties:
    """Test covariance matrix properties after constraint projection."""

    def setup_method(self):
        """Set up test system."""
        self.F = np.array([[1.0, 0.1], [0.0, 1.0]])
        self.Q = np.eye(2) * 0.01
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[0.1]])

    def test_covariance_positive_definite(self):
        """Test that projected covariance is positive definite."""

        def constraint_fn(x):
            return np.array([x[0] - 5])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        x = np.array([10.0, 0.0])
        P = np.array([[2.0, 0.1], [0.1, 1.0]])

        # Project
        _, P_proj = cekf._project_onto_constraints(x, P)

        # Check positive definiteness
        eigvals = np.linalg.eigvalsh(P_proj)
        assert np.all(eigvals > -1e-10)

        # All eigenvalues should be positive (strict)
        assert np.all(eigvals > 1e-12)

    def test_covariance_symmetry(self):
        """Test that projected covariance remains symmetric."""

        def constraint_fn(x):
            return np.array([x[0] - 10, -x[0] - 10, x[1] - 5, -x[1] - 5])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        x = np.array([20.0, 15.0])
        P = np.array([[2.0, 0.5], [0.5, 1.5]])

        # Project
        _, P_proj = cekf._project_onto_constraints(x, P)

        # Check symmetry
        assert np.allclose(P_proj, P_proj.T)

    def test_covariance_trace_reduction(self):
        """Test that constraint projection reduces covariance trace."""

        def constraint_fn(x):
            return np.array([x[0] - 5])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        x = np.array([10.0, 0.0])
        P = np.eye(2) * 2.0

        # Project
        _, P_proj = cekf._project_onto_constraints(x, P)

        # Trace should decrease (constraint reduces uncertainty)
        assert np.trace(P_proj) < np.trace(P)


class TestConstrainedEKFComparison:
    """Test CEKF against standard EKF."""

    def setup_method(self):
        """Set up comparison."""
        self.F = np.array([[1.0, 0.1], [0.0, 1.0]])
        self.Q = np.eye(2) * 0.01
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[0.1]])

    def test_cekf_reduces_to_ekf_no_constraints(self):
        """Test CEKF equals EKF when no constraints are active."""
        cekf = ConstrainedEKF()

        def f(x):
            return self.F @ x

        def h(x):
            return self.H @ x

        # No constraints added
        x = np.array([1.0, 0.1])
        P = np.eye(2)
        z = np.array([1.2])

        # Predict
        pred_cekf = cekf.predict(x, P, f, self.F, self.Q)

        # Update
        upd_cekf = cekf.update(pred_cekf.x, pred_cekf.P, z, h, self.H, self.R)

        # Oracle: the closed-form linear Kalman filter on the same model.
        xp = self.F @ x
        Pp = self.F @ P @ self.F.T + self.Q
        S = self.H @ Pp @ self.H.T + self.R
        K = Pp @ self.H.T @ np.linalg.inv(S)
        np.testing.assert_allclose(pred_cekf.x, xp, rtol=1e-14)
        np.testing.assert_allclose(pred_cekf.P, Pp, rtol=1e-14)
        np.testing.assert_allclose(upd_cekf.x, xp + K @ (z - self.H @ xp), rtol=1e-12)
        np.testing.assert_allclose(
            upd_cekf.P, (np.eye(2) - K @ self.H) @ Pp, rtol=1e-12, atol=1e-15
        )

    def test_cekf_with_inactive_constraints(self):
        """Test CEKF with constraints that are not violated."""

        def constraint_fn(x):
            return np.array([x[0] - 100])  # Very loose constraint

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.add_constraint(constraint)

        def f(x):
            return self.F @ x

        def h(x):
            return self.H @ x

        # Small state that easily satisfies constraint
        x = np.array([1.0, 0.1])
        P = np.eye(2)
        z = np.array([1.2])

        # Predict and update
        pred = cekf.predict(x, P, f, self.F, self.Q)
        upd = cekf.update(pred.x, pred.P, z, h, self.H, self.R)

        # State should be similar to without constraint
        assert upd.x[0] < 100  # Within constraint


class TestConstrainedEKFEdgeCases:
    """Test edge cases and special scenarios."""

    def setup_method(self):
        """Set up test system."""
        self.F = np.array([[1.0, 0.1], [0.0, 1.0]])
        self.Q = np.eye(2) * 0.01
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[0.1]])

    def test_constraint_on_boundary(self):
        """Test state exactly on constraint boundary."""

        def constraint_fn(x):
            return np.array([x[0] - 5])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        # State on boundary
        x_boundary = np.array([5.0, 0.0])
        P = np.eye(2)

        # Should handle gracefully
        x_proj, P_proj = cekf._project_onto_constraints(x_boundary, P)

        # Should remain on boundary (within tolerance)
        assert constraint.is_satisfied(x_proj)

    def test_constraint_no_violation(self):
        """Test projection when constraint is not violated."""

        def constraint_fn(x):
            return np.array([x[0] - 20])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = self.F
        cekf.Q = self.Q
        cekf.H = self.H
        cekf.R = self.R
        cekf.add_constraint(constraint)

        # Safe state
        x_safe = np.array([0.0, 0.0])
        P = np.eye(2)

        # Project
        x_proj, P_proj = cekf._project_onto_constraints(x_safe, P)

        # Should remain close to original
        assert np.linalg.norm(x_proj - x_safe) < 1e-6

    def test_high_dimensional_state(self):
        """Test CEKF with higher dimensional state (n=5)."""
        n = 5
        F = np.eye(n)
        Q = np.eye(n) * 0.01

        # Simple scalar measurement on first state
        H = np.zeros((1, n))
        H[0, 0] = 1.0
        R = np.array([[0.1]])

        def constraint_fn(x):
            return np.array([x[0] - 10])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.F = F
        cekf.Q = Q
        cekf.H = H
        cekf.R = R
        cekf.add_constraint(constraint)

        # Initial state
        x = np.array([15.0, 0.0, 0.0, 0.0, 0.0])
        P = np.eye(n)

        # Project
        x_proj, P_proj = cekf._project_onto_constraints(x, P)

        # Check constraint
        assert constraint.is_satisfied(x_proj)
        assert P_proj.shape == (n, n)

    def test_zero_gradient_row_at_solution_is_ignored(self):
        """A row whose value and gradient vanish at the solution is inert.

        Each hinge max(x_i - 5, 0) <= 0 is violated at the start and has
        gradient e_i there, but the plane constraint pushes the state past
        the kink, where the hinge's value and Jacobian are exactly zero. The
        hinge row must then drop out of the active set (it carries no
        information) while the plane's projection still applies.
        """

        def hinge(i):
            def G(x):
                row = np.zeros((1, 2))
                row[0, i] = float(x[i] > 5.0)
                return row

            return ConstraintFunction(lambda x: np.array([max(x[i] - 5.0, 0.0)]), G=G)

        plane = ConstraintFunction(
            lambda x: np.array([x[0] + x[1] - 8.0]),
            G=lambda x: np.array([[1.0, 1.0]]),
        )
        cekf = ConstrainedEKF()
        for c in (hinge(0), hinge(1), plane):
            cekf.add_constraint(c)

        x_proj, P_proj = cekf._project_onto_constraints(
            np.array([10.0, 10.0]), np.eye(2)
        )

        np.testing.assert_allclose(x_proj, [4.0, 4.0], atol=1e-6)
        # Only the plane removes covariance: none along [1, 1], all of it
        # along [1, -1].
        ones = np.array([1.0, 1.0])
        diff = np.array([1.0, -1.0])
        assert ones @ P_proj @ ones == pytest.approx(0.0, abs=1e-6)
        assert diff @ P_proj @ diff == pytest.approx(2.0, rel=1e-12)

    def test_indefinite_covariance_raises(self):
        """P = diag(1, -1) is not a covariance. Projecting x0 <= 1 from
        (3, 0) leaves diag(0, -1) in closed form, an eigenvalue of -1 that
        no roundoff explains, so the projection must refuse it."""
        cekf = ConstrainedEKF()
        cekf.add_constraint(ConstraintFunction(lambda x: np.array([x[0] - 1.0])))
        with pytest.raises(np.linalg.LinAlgError, match="not positive semi"):
            cekf._project_onto_constraints(np.array([3.0, 0.0]), np.diag([1.0, -1.0]))

    def test_infeasible_constraints_raise(self):
        """x[0] <= 1 and x[0] >= 2 have no feasible point."""
        cekf = ConstrainedEKF()
        cekf.add_constraint(ConstraintFunction(lambda x: np.array([x[0] - 1.0])))
        cekf.add_constraint(ConstraintFunction(lambda x: np.array([2.0 - x[0]])))
        with pytest.raises(ValueError, match="no feasible point"):
            cekf._project_onto_constraints(np.array([5.0, 0.0]), np.eye(2))


class TestConvenientFunctions:
    """Test convenience functions for CEKF."""

    def test_constrained_ekf_predict_function(self):
        """Test constrained_ekf_predict function."""
        F = np.array([[1.0, 0.1], [0.0, 1.0]])
        Q = np.eye(2) * 0.01

        def f(x):
            return F @ x

        x = np.array([0.0, 0.0])
        P = np.eye(2)

        result = constrained_ekf_predict(x, P, f, F, Q)

        assert isinstance(result, KalmanPrediction)
        assert result.x.shape == x.shape
        assert result.P.shape == P.shape

    def test_constrained_ekf_update_function(self):
        """Test constrained_ekf_update function."""
        H = np.array([[1.0, 0.0]])
        R = np.array([[0.1]])

        def h(x):
            return H @ x

        x = np.array([0.0, 0.0])
        P = np.eye(2)
        z = np.array([0.5])

        # Add constraint
        def constraint_fn(x):
            return np.array([x[0] - 10])

        constraint = ConstraintFunction(constraint_fn)
        constraints = [constraint]

        result = constrained_ekf_update(x, P, z, h, H, R, constraints)

        assert isinstance(result, KalmanUpdate)
        assert result.x.shape == x.shape
        assert result.P.shape == P.shape


class TestConstrainedEKFIntegration:
    """Integration tests with full filtering sequence."""

    def test_full_filter_sequence(self):
        """Test full predict-update sequence with constraints."""
        # System setup
        F = np.array([[1.0, 0.1], [0.0, 1.0]])
        Q = np.eye(2) * 0.01
        H = np.array([[1.0, 0.0]])
        R = np.array([[0.1]])

        def f(x):
            return F @ x

        def h(x):
            return H @ x

        # Constraints: -5 <= x[0] <= 5, -3 <= x[1] <= 3
        def constraint_fn(x):
            return np.array([x[0] - 5, -x[0] - 5, x[1] - 3, -x[1] - 3])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.add_constraint(constraint)

        # Initial state
        x = np.array([0.0, 0.0])
        P = np.eye(2)

        # Run 5 filter steps
        for _k in range(5):
            # Predict
            pred = cekf.predict(x, P, f, F, Q)
            x, P = pred.x, pred.P

            # Generate measurement (with noise)
            z = np.array([x[0] + np.random.randn() * 0.1])

            # Update with constraint projection
            upd = cekf.update(x, P, z, h, H, R)
            x, P = upd.x, upd.P

            # Verify constraints
            assert constraint.is_satisfied(x)
            assert np.all(np.linalg.eigvalsh(P) > -1e-10)

        # Final state should satisfy constraints
        assert constraint.is_satisfied(x)

    def test_long_horizon_filtering(self):
        """Test CEKF over longer filtering horizon (20 steps)."""
        F = np.array([[1.0, 0.1], [0.0, 0.99]])
        Q = np.eye(2) * 0.005
        H = np.array([[1.0, 0.0]])
        R = np.array([[0.05]])

        def f(x):
            return F @ x

        def h(x):
            return H @ x

        def constraint_fn(x):
            return np.array([x[0] - 10, -x[0] - 10])

        constraint = ConstraintFunction(constraint_fn)
        cekf = ConstrainedEKF()
        cekf.add_constraint(constraint)

        x = np.array([0.0, 1.0])
        P = np.eye(2)

        trajectory = [x.copy()]

        for _k in range(20):
            # Predict
            pred = cekf.predict(x, P, f, F, Q)
            x, P = pred.x, pred.P

            # Measurement
            z = np.array([x[0] + np.random.randn() * 0.05])

            # Update
            upd = cekf.update(x, P, z, h, H, R)
            x, P = upd.x, upd.P

            trajectory.append(x.copy())

            # Verify properties
            assert constraint.is_satisfied(x)
            assert np.all(np.linalg.eigvalsh(P) > -1e-10)

        # Check that trajectory respects constraints
        trajectory = np.array(trajectory)
        assert np.all(np.abs(trajectory[:, 0]) <= 10 + 1e-6)


class TestProjectionIsMinimal:
    """The projection must return the *nearest* feasible state, not just any.

    Regression tests for a defect that survived because every existing test
    asserted only feasibility. The Lagrange multiplier was computed as
    ``-(G P Gᵀ)⁻¹ (G x + g(x))``; the ``G x`` term does not belong there and
    dominates once the state is far from the origin, so the projection threw
    the estimate clean across the feasible set. Landing deep in the interior
    still satisfies an inequality constraint, so the feasibility assertions
    passed while the filter was diverging.
    """

    @staticmethod
    def _circle(radius, center=(0.0, 0.0)):
        cx, cy = center
        return ConstraintFunction(
            lambda x: np.array([(x[0] - cx) ** 2 + (x[1] - cy) ** 2 - radius**2]),
            G=lambda x: np.array([[2 * (x[0] - cx), 2 * (x[1] - cy)]]),
        )

    @pytest.mark.parametrize(
        "start", [(6.0, 6.0), (12.0, 0.0), (-9.0, 3.0), (0.0, -20.0)]
    )
    def test_projects_to_nearest_point_on_circle(self, start):
        """For a circle at the origin the answer is known in closed form."""
        radius = 5.0
        cekf = ConstrainedEKF()
        cekf.add_constraint(self._circle(radius))

        x = np.array(start)
        x_proj, _ = cekf._project_onto_constraints(x, np.eye(2))

        # With P = I the metric is Euclidean, so the nearest feasible point is
        # simply the radial projection onto the circle.
        expected = x / np.linalg.norm(x) * radius
        np.testing.assert_allclose(x_proj, expected, atol=1e-6)

    def test_does_not_cross_to_the_far_side(self):
        """The direct signature of the old defect."""
        cekf = ConstrainedEKF()
        cekf.add_constraint(self._circle(7.5, center=(5.0, 5.0)))

        x = np.array([12.0, 12.0])
        x_proj, _ = cekf._project_onto_constraints(x, np.eye(2))

        # Correcting toward the circle must not flip the sign of the offset
        # from the center; the buggy version landed at about (-1.5, -1.5).
        offset_before = x - np.array([5.0, 5.0])
        offset_after = x_proj - np.array([5.0, 5.0])
        assert np.all(np.sign(offset_after) == np.sign(offset_before))
        assert np.linalg.norm(offset_after) == pytest.approx(7.5, abs=1e-6)

    def test_feasible_state_is_untouched(self):
        cekf = ConstrainedEKF()
        cekf.add_constraint(self._circle(5.0))

        x = np.array([1.0, 2.0])
        x_proj, P_proj = cekf._project_onto_constraints(x, np.eye(2))

        np.testing.assert_allclose(x_proj, x)
        np.testing.assert_allclose(P_proj, np.eye(2))

    def test_converges_rather_than_stalling(self):
        """The state iteration must not be throttled by its own covariance.

        The covariance projection collapses P along the constraint normal.
        Applying it inside the iteration made every step after the first
        almost zero, leaving the state short of the surface.
        """
        cekf = ConstrainedEKF()
        cekf.add_constraint(self._circle(5.0))

        x_proj, _ = cekf._project_onto_constraints(np.array([40.0, 40.0]), np.eye(2))
        residual = np.linalg.norm(x_proj) - 5.0
        assert abs(residual) < 1e-6, f"stalled {residual:.3e} from the surface"


def _enumeration_oracle(x0, P, G, lim):
    """Exact nearest point of {x : G x <= lim} in the P-weighted metric.

    Brute force over every subset S of rows: the minimizer with S held as
    equalities is x0 + P G_Sᵀ (G_S P G_Sᵀ)⁻¹ (lim_S - G_S x0); the QP
    optimum is the feasible candidate of least cost.
    """
    from itertools import combinations

    Pinv = np.linalg.inv(P)
    best, best_cost = None, np.inf
    m = G.shape[0]
    for k in range(m + 1):
        for S in combinations(range(m), k):
            S = list(S)
            if S:
                GS = G[S]
                M = GS @ P @ GS.T
                if np.linalg.matrix_rank(M) < len(S):
                    continue
                x = x0 + P @ GS.T @ np.linalg.solve(M, lim[S] - GS @ x0)
            else:
                x = x0.copy()
            if np.all(G @ x <= lim + 1e-9):
                cost = (x - x0) @ Pinv @ (x - x0)
                if cost < best_cost:
                    best, best_cost = x, cost
    return best


class TestActiveSetProjection:
    """Several inequality rows must be solved together, not in sequence.

    Regression tests for a projection that treated every violated
    inequality row as an equality, one after the other: a row violated at
    the EKF estimate but slack at the optimum still moved the state, the
    answer depended on constraint order, and P collapsed along rows that
    do not bind. Oracles: scipy SLSQP and brute-force active-set enumeration
    on the covariance-weighted QP.
    """

    @staticmethod
    def _rows():
        return [
            # 0.5 x0 - x1 <= 0 and x0 <= 1
            ConstraintFunction(
                lambda x: np.array([0.5 * x[0] - x[1]]),
                lambda x: np.array([[0.5, -1.0]]),
            ),
            ConstraintFunction(
                lambda x: np.array([x[0] - 1.0]), lambda x: np.array([[1.0, 0.0]])
            ),
        ]

    @pytest.mark.parametrize("order", [(0, 1), (1, 0)])
    def test_slack_row_does_not_move_state(self, order):
        x0 = np.array([3.0, 1.0])
        P = np.eye(2)
        rows = self._rows()
        cekf = ConstrainedEKF()
        for k in order:
            cekf.add_constraint(rows[k])

        x_proj, P_proj = cekf._project_onto_constraints(x0, P)

        oracle = _qp_oracle(x0, P, lambda x: np.array([0.5 * x[0] - x[1], x[0] - 1.0]))
        np.testing.assert_allclose(oracle, [1.0, 1.0], atol=1e-6)
        # The sequential projection returned (1, 1.4).
        np.testing.assert_allclose(x_proj, oracle, atol=1e-6)
        # Only x0 <= 1 binds: x1 keeps its full variance.
        np.testing.assert_allclose(P_proj[1, 1], 1.0, rtol=1e-12)
        assert P_proj[0, 0] < 1e-7

    def test_rows_in_one_constraint_function(self):
        """The same two rows inside one ConstraintFunction, via the public API."""
        c = ConstraintFunction(
            lambda x: np.array([0.5 * x[0] - x[1], x[0] - 1.0]),
            lambda x: np.array([[0.5, -1.0], [1.0, 0.0]]),
        )
        upd = constrained_ekf_update(
            np.array([3.0, 1.0]),
            np.eye(2),
            np.array([0.0]),
            lambda x: np.array([0.0 * x[0]]),
            np.array([[0.0, 0.0]]),
            np.array([[1.0]]),
            constraints=[c],
        )
        # The sequential projection returned (1, 0.5) with P ~ 3e-16 I.
        np.testing.assert_allclose(upd.x, [1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(upd.P[1, 1], 1.0, rtol=1e-12)

    def test_random_linear_inequalities_match_qp_oracle(self):
        rng = np.random.default_rng(7)
        for _ in range(200):
            n = int(rng.integers(2, 6))
            m = int(rng.integers(2, 7))
            A = rng.standard_normal((n, n))
            P = A @ A.T + 0.1 * np.eye(n)
            G = rng.standard_normal((m, n))
            # Feasible set contains the origin; the start is pushed outside.
            lim = np.abs(rng.standard_normal(m)) + 0.1
            x0 = rng.standard_normal(n) * 5.0

            def g(x, G=G, lim=lim):
                return G @ x - lim

            cekf = ConstrainedEKF()
            cekf.add_constraint(ConstraintFunction(g, lambda x, G=G: G))
            x_proj, P_proj = cekf._project_onto_constraints(x0, P)

            np.testing.assert_allclose(
                x_proj, _enumeration_oracle(x0, P, G, lim), atol=1e-8
            )
            # Covariance: projection onto the rows that bind at the oracle's
            # solution with a positive multiplier (KKT: P⁻¹(x - x0) = -Gᵀλ).
            if np.all(g(x0) <= 1e-6):
                continue
            tight = np.abs(g(x_proj)) < 1e-6
            lam = np.linalg.lstsq(
                G[tight].T, -np.linalg.solve(P, x_proj - x0), rcond=None
            )[0]
            act = G[tight][lam > 1e-8]
            expected_P = P - P @ act.T @ np.linalg.pinv(act @ P @ act.T) @ act @ P
            np.testing.assert_allclose(P_proj, expected_P, atol=1e-7 * np.abs(P).max())

    def test_equality_and_inequality_together(self):
        """x0 + x1 = 1 with x0 <= 0.2, correlated P."""
        x0 = np.array([2.0, 3.0])
        P = np.array([[3.0, 1.0], [1.0, 2.0]])
        cekf = ConstrainedEKF()
        cekf.add_constraint(
            ConstraintFunction(
                lambda x: np.array([x[0] + x[1] - 1.0]),
                lambda x: np.array([[1.0, 1.0]]),
                constraint_type="equality",
            )
        )
        cekf.add_constraint(ConstraintFunction(lambda x: np.array([x[0] - 0.2])))
        x_proj, _ = cekf._project_onto_constraints(x0, P)
        oracle = _qp_oracle(
            x0,
            P,
            lambda x: np.array([x[0] - 0.2]),
            eq=lambda x: np.array([x[0] + x[1] - 1.0]),
        )
        np.testing.assert_allclose(x_proj, oracle, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
