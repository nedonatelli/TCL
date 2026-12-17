"""EGM geoid heights and their building blocks against MATLAB TCL.

REFERENCE: ``scripts/matlab_capture/capture_egm_geoid.m``.

- Without coefficient files (run on CI): ``ellipsParam2Grav``,
  ``Cart2EllipsHarmon`` / ``getEllipsHarmAxes``, and ``getEGMWGS84TCoeffs``
  at degree 10, whose input coefficients are in the fixture.
- With ``EGM2008.cof``, ``EGM96.cof``, ``Zeta-to-N_to2160_egm2008`` and
  ``corrcoef`` in the data directory: ``getEGMGeoidHeight`` at 15 points,
  both models, all three tide systems, with and without NGA's
  approximation. Skipped when the files are absent.

The mean-tide rows are pinned against a MATLAB copy with ``26.9`` corrected
to ``29.6`` (see the ``geoid_height`` Notes); the unmodified rows are checked
to differ by exactly that correction.
"""

from pathlib import Path

import numpy as np
import pytest

from pytcl.coordinate_systems import cart2ellips_harmon, get_ellips_harm_axes
from pytcl.core.exceptions import DependencyError
from pytcl.gravity.egm import (
    EGM_PARAMETERS,
    EGMCoefficients,
    egm_wgs84_t_coeffs,
    geoid_heights,
    load_egm_coefficients,
)
from pytcl.gravity.models import ellips_param_to_grav

FIXTURES = Path(__file__).parent.parent / "fixtures" / "matlab"
_data_skip = (FileNotFoundError, DependencyError)


def _load(name):
    return np.loadtxt(FIXTURES / name, delimiter=",", ndmin=2)


class TestEllipsParamToGrav:
    _rows = _load("egm_ellips_param_to_grav.csv")

    @pytest.mark.matlab_validated
    def test_potential_and_gravity_at_points(self):
        pts = self._rows[:-1, :3].T
        U, g = ellips_param_to_grav(pts)
        np.testing.assert_allclose(U, self._rows[:-1, 3], rtol=1e-15, atol=0)
        np.testing.assert_allclose(g, self._rows[:-1, 4:7].T, rtol=0, atol=2e-15)

    @pytest.mark.matlab_validated
    def test_surface_potentials(self):
        """U0 of WGS84 and W0 of the EGM2008 geoid ellipsoid."""
        U0, g = ellips_param_to_grav()
        assert g is None
        assert U0 == pytest.approx(self._rows[-1, 3], rel=1e-15)
        W0, _ = ellips_param_to_grav(None, a=6378136.58, f=1 / 298.257686)
        assert W0 == pytest.approx(self._rows[-1, 4], rel=1e-15)

    @pytest.mark.matlab_validated
    def test_single_point_shapes(self):
        U, g = ellips_param_to_grav(self._rows[0, :3])
        assert isinstance(U, float) and g.shape == (3,)

    def test_wgs84_published_normal_gravity(self):
        """Independent of MATLAB: TR8350.2 gives gamma_e = 9.7803253359 and
        gamma_p = 9.8321849378 m/s^2."""
        _, g_e = ellips_param_to_grav(np.array([6378137.0, 0.0, 0.0]))
        _, g_p = ellips_param_to_grav(np.array([0.0, 0.0, 6356752.314245]))
        assert np.linalg.norm(g_e) == pytest.approx(9.7803253359, abs=1e-10)
        assert np.linalg.norm(g_p) == pytest.approx(9.8321849378, abs=1e-10)


@pytest.mark.matlab_validated
class TestEllipsoidalHarmonicCoordinates:
    _rows = _load("egm_ellips_harmon.csv")

    def test_coordinates(self):
        got = cart2ellips_harmon(self._rows[:, :3].T)
        np.testing.assert_allclose(got[:2], self._rows[:, 3:5].T, rtol=0, atol=1e-15)
        np.testing.assert_allclose(got[2], self._rows[:, 5], rtol=1e-15, atol=0)

    def test_axes(self):
        for row in self._rows:
            axes, c = get_ellips_harm_axes(row[3:6])
            np.testing.assert_allclose(
                axes, row[6:15].reshape(3, 3, order="F"), rtol=0, atol=1e-15
            )
            np.testing.assert_allclose(c, row[15:18], rtol=1e-15, atol=0)

    def test_round_trip(self):
        """Independent of MATLAB: x = sqrt(u^2 + E^2) cos(beta) cos(lambda),
        y likewise, z = u sin(beta)."""
        b = 6378137.0 * (1 - 1 / 298.257223563)
        E = np.sqrt(6378137.0**2 - b**2)
        beta, lam, u = cart2ellips_harmon(self._rows[:, :3].T)
        back = np.vstack(
            [
                np.sqrt(u**2 + E**2) * np.cos(beta) * np.cos(lam),
                np.sqrt(u**2 + E**2) * np.cos(beta) * np.sin(lam),
                u * np.sin(beta),
            ]
        )
        # Measured 2.1e-15 of the radius (1.3e-8 m near the pole).
        radius = np.linalg.norm(self._rows[:, :3], axis=1)
        assert np.all(np.abs(back - self._rows[:, :3].T) <= 1e-14 * radius)


@pytest.mark.matlab_validated
class TestWgs84TCoeffs:
    _rows = _load("egm_wgs84_t_coeffs.csv")

    @pytest.mark.parametrize("model", [0, 1], ids=["EGM2008", "EGM96"])
    @pytest.mark.parametrize("nga", [0, 1])
    def test_matches_matlab(self, model, nga):
        rows = self._rows[(self._rows[:, 0] == model) & (self._rows[:, 1] == nga)]
        C = np.zeros((11, 11))
        S = np.zeros((11, 11))
        C_ref = np.zeros((11, 11))
        S_ref = np.zeros((11, 11))
        for _, _, n, m, c_in, s_in, c_out, s_out in rows:
            n, m = int(n), int(m)
            C[n, m], S[n, m] = c_in, s_in
            C_ref[n, m], S_ref[n, m] = c_out, s_out
        name = "EGM96" if model else "EGM2008"
        params = EGM_PARAMETERS[name]
        coef = EGMCoefficients(C, S, params["GM"], params["R"], 10, name)
        C_got, S_got = egm_wgs84_t_coeffs(coef, bool(nga))
        np.testing.assert_allclose(C_got, C_ref, rtol=0, atol=1e-18)
        np.testing.assert_array_equal(S_got, S_ref)


_GEOID = _load("egm_geoid.csv")


@pytest.fixture(scope="module")
def models():
    try:
        return {0: load_egm_coefficients("EGM2008"), 1: load_egm_coefficients("EGM96")}
    except _data_skip as exc:
        pytest.skip(f"EGM coefficient files unavailable: {exc}")


def _rows(model, tide, nga, patched):
    key = np.array([model, tide, nga, patched])
    return _GEOID[np.all(_GEOID[:, :4] == key, axis=1)]


def _heights(models, rows, model, tide, nga):
    try:
        return geoid_heights(
            np.radians(rows[:, 4]),
            np.radians(rows[:, 5]),
            coefficients=models[model],
            tide_system=tide,
            use_nga_approx=bool(nga),
        )
    except _data_skip as exc:
        pytest.skip(f"Zeta-to-N coefficient files unavailable: {exc}")


# Measured: NGA mode 1.4e-13 m, otherwise 6.6e-7 m (W0 - U0 is a difference
# of two 6.3e7 m^2/s^2 potentials).
_TOL = {0: 2e-6, 1: 1e-9}

_CASES = [(0, t, nga, 0) for t in (0, 2) for nga in (0, 1)]
_CASES += [(0, 1, nga, 1) for nga in (0, 1)]
_CASES += [(1, 0, nga, 0) for nga in (0, 1)]


@pytest.mark.matlab_validated
class TestGeoidHeightMatchesMatlab:
    @pytest.mark.parametrize(("model", "tide", "nga", "patched"), _CASES)
    def test_matches_matlab(self, models, model, tide, nga, patched):
        rows = _rows(model, tide, nga, patched)
        N = _heights(models, rows, model, tide, nga)
        np.testing.assert_allclose(N, rows[:, 6], rtol=0, atol=_TOL[nga])

    @pytest.mark.parametrize("nga", [0, 1])
    def test_mean_tide_differs_from_unmodified_matlab_by_the_typo(self, models, nga):
        rows = _rows(0, 1, nga, 0)
        N = _heights(models, rows, 0, 1, nga)
        sin2 = np.sin(np.radians(rows[:, 4])) ** 2
        expected = -(1 + 0.3) * (29.6 - 26.9) * sin2 * 1e-2
        np.testing.assert_allclose(N - rows[:, 6], expected, rtol=0, atol=_TOL[nga])
        assert np.max(np.abs(N - rows[:, 6])) > 0.035


class TestCiReachableBranches:
    """Branches the MATLAB fixtures do not reach without coefficient files."""

    E = 521854.00842338527  # WGS84 linear eccentricity.

    def test_ellipsoidal_harmonic_inside_focal_sphere(self):
        """|x| < E: u from z / cos(phi); the inverse map still recovers x."""
        x = np.array([1.0e5, 2.0e4, 1.5e5])
        beta, lam, u = cart2ellips_harmon(x)
        back = [
            np.sqrt(u**2 + self.E**2) * np.cos(beta) * np.cos(lam),
            np.sqrt(u**2 + self.E**2) * np.cos(beta) * np.sin(lam),
            u * np.sin(beta),
        ]
        np.testing.assert_allclose(back, x, rtol=0, atol=1e-9)

    def test_ellipsoidal_harmonic_on_focal_circle(self):
        """x^2 + y^2 = E^2, z = 0: t = 0 and u = 0 (as in MATLAB)."""
        beta, lam, u = cart2ellips_harmon(np.array([self.E, 0.0, 0.0]))
        assert (beta, lam, u) == (0.0, 0.0, 0.0)

    def test_ellipsoidal_harmonic_on_z_axis_clamps_rounding(self):
        """z / u rounds above 1 at z = 6300040 m; beta must be exactly pi/2."""
        beta, _, u = cart2ellips_harmon(np.array([0.0, 0.0, 6300040.0]))
        assert beta == np.pi / 2
        assert u == pytest.approx(6300040.0, rel=1e-15)

    def test_normal_gravity_overflowing_point(self):
        """A point whose coordinates' squares overflow returns NaN, as in
        MATLAB, without raising."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            U, g = ellips_param_to_grav(np.array([0.0, 1.0e160, 0.0]))
        assert np.isnan(U) and np.all(np.isnan(g))
