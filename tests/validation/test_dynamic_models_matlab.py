"""State transition matrices against MATLAB fixtures.

Reference values captured from the Tracker Component Library (commit
a9acd8f) by scripts/matlab_capture/capture_dynamic_models.m. Every function
ran its .m implementation (no MEX).

MATLAB stacks derivative-major (``kron(F1, eye(numDim))``) and pytcl
interleaves per spatial dimension, so every comparison maps pytcl onto
MATLAB's state order first. ``FCoordTurn2D``'s state is ``[x;y;xdot;ydot;omega]``
and pytcl's is ``[x, vx, y, vy, omega]``.

Fixture format: one line per quantity, ``case,key,nRow,nCol,v1,v2,...`` with
values row-major.
"""

from functools import cache
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from pytcl.dynamic_models.discrete_time.coordinated_turn import f_coord_turn_2d
from pytcl.dynamic_models.discrete_time.polynomial import f_poly_kal
from pytcl.dynamic_models.discrete_time.singer import f_singer

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Measured max disagreement 7.3e-16 (T=1, omega=0.05). It is MATLAB's:
# (1-cos(wT))/w loses about eps/(omega*T) relative digits, and pytcl's stable
# form is within 1.1e-16 of mpmath on the same cases.
COORD_TURN_TOL = 8e-16
# MATLAB's (1-cos(wT))/w cancels for small wT: it returns 0 at omega <= 1e-9
# and 4e-12..4.5e-11 too small at omega = 1e-6. Its absolute error is at most
# T^2*omega/2 against mpmath, measured max 6.85e-9 (T=3.7, omega=1e-9), so
# pytcl differs from MATLAB by that much there and is correct (see
# test_small_omega_matlab_error_is_cancellation).
COORD_TURN_SMALL_OMEGA_TOL = 1e-8
SMALL_OMEGA = 1e-6
POLY_KAL_TOL = 4e-16  # measured max disagreement 0.0 (same Taylor terms)
# MATLAB evaluates F(1,3) as tau^2*(exp(-b)-1+b), which cancels for small
# b = T/tau; pytcl uses a series there. The disagreement is MATLAB's rounding,
# about eps*tau^2 in absolute terms. Measured max disagreement 2.0e-14, at
# F(1,3) for T=1, tau=20 (b=0.05); T=0.01, tau=20 gives 1.4e-14.
GAUSS_MARKOV_TOL = 5e-14


@cache
def _load(name):
    out = {}
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        case, key, nrow, ncol, *vals = line.split(",")
        arr = np.array([float(v) for v in vals], dtype=np.float64)
        out.setdefault(case, {})[key] = arr.reshape(int(nrow), int(ncol))
    return out


# A dropped capture case must fail here, not shrink the parametrization.
_EXPECTED_CASES = {
    "dynamic_models_coord_turn.csv": 30,
    "dynamic_models_poly_kal.csv": 36,
    "dynamic_models_gauss_markov.csv": 36,
}


def _cases(name):
    cases = sorted(_load(name), key=lambda c: int(c[2:]))
    assert len(cases) == _EXPECTED_CASES[name], (
        f"{name}: {len(cases)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return cases


def _derivative_major(num_dim, order):
    """Index p with ``F_matlab = F_pytcl[p][:, p]``."""
    n = order + 1
    return np.array([d * n + k for k in range(n) for d in range(num_dim)])


_SMALL_OMEGA_CASES = [
    c
    for c in _cases("dynamic_models_coord_turn.csv")
    if 0 < abs(_load("dynamic_models_coord_turn.csv")[c]["omega"][0, 0]) <= SMALL_OMEGA
]


class TestFCoordTurn2DAgainstMatlab:
    """FCoordTurn2D on its defaults (TurnRate, discPoint 0, tauTurn=Inf).

    The turn-rate time constant, linear acceleration, ``TransAccel`` and the
    other ``discPoint`` linearizations have no pytcl counterpart.
    """

    PERM: ClassVar[list] = [0, 2, 1, 3, 4]

    @staticmethod
    def _atol(omega):
        small = 0 < abs(omega) <= SMALL_OMEGA
        return COORD_TURN_SMALL_OMEGA_TOL if small else COORD_TURN_TOL

    @pytest.mark.parametrize("case", _cases("dynamic_models_coord_turn.csv"))
    def test_position_velocity_omega(self, case):
        ref = _load("dynamic_models_coord_turn.csv")[case]
        omega = ref["omega"][0, 0]
        F = f_coord_turn_2d(ref["T"][0, 0], omega, state_type="position_velocity_omega")
        expected = ref["F"][np.ix_(self.PERM, self.PERM)]
        np.testing.assert_allclose(F, expected, atol=self._atol(omega), rtol=0)

    @pytest.mark.parametrize("case", _cases("dynamic_models_coord_turn.csv"))
    def test_position_velocity(self, case):
        ref = _load("dynamic_models_coord_turn.csv")[case]
        omega = ref["omega"][0, 0]
        F = f_coord_turn_2d(ref["T"][0, 0], omega)
        expected = ref["F"][np.ix_(self.PERM, self.PERM)][:4, :4]
        np.testing.assert_allclose(F, expected, atol=self._atol(omega), rtol=0)

    @pytest.mark.independent_oracle
    @pytest.mark.parametrize("case", _SMALL_OMEGA_CASES)
    def test_small_omega_matlab_error_is_cancellation(self, case):
        """Reference: 60-digit mpmath (1 - cos(omega T)) / omega; inputs: omega*T down to 1e-12."""
        ref = _load("dynamic_models_coord_turn.csv")[case]
        omega, T = ref["omega"][0, 0], ref["T"][0, 0]
        import mpmath as mp

        mp.mp.dps = 60  # omega >= 1e-12 here
        exact = float((1 - mp.cos(mp.mpf(omega) * mp.mpf(T))) / mp.mpf(omega))
        F = f_coord_turn_2d(T, omega)
        # pytcl's value is the correctly rounded one (measured max 1.2e-16);
        # MATLAB's F(1,4) = -(1-cos(wT))/w is off by up to 6.85e-9.
        assert F[2, 1] == pytest.approx(exact, rel=4e-16, abs=0)
        assert abs(-ref["F"][0, 3] - exact) <= COORD_TURN_SMALL_OMEGA_TOL

    def test_fixture_contains_tiny_omega_cases(self):
        omegas = {
            float(ref["omega"][0, 0])
            for ref in _load("dynamic_models_coord_turn.csv").values()
        }
        assert {0.0, 1e-12, 5e-11} <= omegas


class TestFPolyKalAgainstMatlab:
    """Orders 0-3 in one to three spatial dimensions, in MATLAB's state order."""

    @pytest.mark.parametrize("case", _cases("dynamic_models_poly_kal.csv"))
    def test_matches_after_reordering(self, case):
        ref = _load("dynamic_models_poly_kal.csv")[case]
        order = int(ref["order"][0, 0])
        num_dim = int(ref["numDim"][0, 0])
        F = f_poly_kal(order, ref["T"][0, 0], num_dim)
        p = _derivative_major(num_dim, order)
        np.testing.assert_allclose(F[np.ix_(p, p)], ref["F"], atol=POLY_KAL_TOL, rtol=0)

    def test_layouts_differ_without_reordering(self):
        ref = _load("dynamic_models_poly_kal.csv")
        case = next(
            c
            for c, r in ref.items()
            if r["order"][0, 0] == 1 and r["numDim"][0, 0] == 2 and r["T"][0, 0] == 1
        )
        F = f_poly_kal(1, 1.0, 2)
        assert np.abs(F - ref[case]["F"]).max() == 1.0


class TestFGaussMarkovAgainstMatlab:
    """Order 2 (Singer); orders 0 and 1 have no pytcl counterpart."""

    @pytest.mark.parametrize("case", _cases("dynamic_models_gauss_markov.csv"))
    def test_matches_after_reordering(self, case):
        ref = _load("dynamic_models_gauss_markov.csv")[case]
        num_dim = int(ref["numDim"][0, 0])
        F = f_singer(ref["T"][0, 0], ref["tau"][0, 0], num_dim)
        p = _derivative_major(num_dim, 2)
        np.testing.assert_allclose(
            F[np.ix_(p, p)], ref["F"], atol=GAUSS_MARKOV_TOL, rtol=0
        )

    def test_zero_interval_is_identity_in_both(self):
        for ref in _load("dynamic_models_gauss_markov.csv").values():
            if ref["T"][0, 0] == 0:
                np.testing.assert_array_equal(ref["F"], np.eye(ref["F"].shape[0]))
                np.testing.assert_array_equal(
                    f_singer(0.0, ref["tau"][0, 0], int(ref["numDim"][0, 0])),
                    np.eye(ref["F"].shape[0]),
                )
