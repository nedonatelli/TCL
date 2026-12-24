"""Atmosphere, gravity and time-scale functions against MATLAB fixtures.

Reference values captured from the Tracker Component Library (commit
a9acd8f) by scripts/matlab_capture/capture_geo_tier2.m. The MATLAB tree
ships ``TT2GMST``, ``TT2GAST``, ``ITRS2TIRS``, ``GCRS2ITRS`` and the other
SOFA wrappers as stubs, so the capture compiled them from the in-tree C
sources; ``NRLMSISE00GasTemp`` ran the MEX already in ``0_Compiled_Code``.
``jacchiaAtmosParam`` ran from a patched copy (its EOP variables are never
assigned as shipped); see the capture script header.

The second half compares quaternion/rotation-matrix conversion, spherical,
polar, geodetic and local-frame conversions, Kepler's equation, Gooding
universal-element conversion and Kepler propagation (``geo_quaternion.csv``,
``geo_coordinates.csv``, ``geo_kepler_equation.csv``, ``geo_orbits.csv``,
``geo_orbits_degenerate.csv``). None of those MATLAB functions needed a MEX
file. Orbit inputs are classical elements in km (pytcl's units); the capture
turns them into MATLAB's universal elements in meters with the same GM.

Fixture format: one line per quantity, ``case,key,nRow,nCol,v1,v2,...`` with
values row-major. ``gasNames`` lines carry strings instead of numbers.
"""

import importlib.util
import warnings
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from pytcl.astronomical.orbital_mechanics import (
    OrbitalElements,
    StateVector,
    kepler_propagate,
    kepler_propagate_state,
    mean_to_eccentric_anomaly,
    mean_to_hyperbolic_anomaly,
    orbital_elements_to_state,
    state_to_orbital_elements,
)
from pytcl.astronomical.time_scales import tt2gast, tt2gmst, tt2last, tt2lmst
from pytcl.atmosphere.jacchia import (
    _jacchia_from_sun_geometry,
    _solar_geometry,
    jacchia_atmos_param,
)
from pytcl.atmosphere.nrlmsise00 import nrlmsise00_gas_temp
from pytcl.coordinate_systems.conversions import (
    ecef2enu,
    ecef2ned,
    enu2ecef,
    geodetic2ecef,
    ned2ecef,
)
from pytcl.coordinate_systems.conversions.spherical import (
    cart2pol,
    cart2sphere,
    pol2cart,
)
from pytcl.coordinate_systems.rotations.rotations import quat2rotmat, rotmat2quat
from pytcl.gravity.egm import load_egm_zeta_to_n_coefficients

pytestmark = pytest.mark.matlab_validated

FIXTURE_DIR = Path(__file__).parent.parent / "fixtures" / "matlab"

# Measured max disagreement 0.0 rad: the same SOFA routines, bit-identical.
# The slack is for a platform whose libm rounds sin/cos differently.
SIDEREAL_TOL = 1e-12
# MATLAB's ITRS2TIRS applies the TIO locator s' even with zero polar motion;
# pytcl's longitude-only form does not. Measured max disagreement 8.66e-11 rad
# (LMST) and 8.66e-11 rad (LAST), at the 2050 epoch where |s'| is largest.
SIDEREAL_LOCAL_TOL = 1e-10
# With nonzero xp, yp the shift is of order (|xp| + |yp|) * tan(lat) for
# these inputs; measured max 3.02e-6 rad (0.62 arcsec) for xp, yp up to
# 2.2e-6 rad at |lat| = 0.9.
POLAR_MOTION_MAX = 3.1e-6
# NRLMSISE-00 is the same C code on both sides. Measured max relative
# disagreement 2.2e-15 on d and the gas table, 5.5e-16 on t.
MSIS_RTOL = 1e-13
# Measured max disagreement: 5.9e-5 relative in density (450 km, where the
# exospheric temperature enters through exp), 0.0095 K in T (1200 km), 0.0168 K
# in Te (150 km) and 1.4e-6 relative in pressure (110 km). Density and
# temperatures are the Sun position alone (test_physics_given_matlabs_sun
# shows 1.8e-11 without it). Pressure also carries a constant 3.4e-7 from the
# gas constant (pytcl 8.314462618, MATLAB 8.3144598); see _SUN_* below.
# Given MATLAB's own dec and lha the physics agrees: measured max 1.79e-11
# relative in density, 2.8e-14 K in T, 2.3e-13 K in Te, 3.39e-7 relative in
# pressure (the gas constant). The bounds sit well above platform rounding
# and still far below the 5.9e-5 / 0.017 K end-to-end gap, so the attribution
# of that gap to the Sun holds.
PHYSICS_RHO_RTOL = 1e-9
PHYSICS_TEMP_ATOL = 1e-9
PHYSICS_PRESSURE_RTOL = 5e-7
JACCHIA_RHO_RTOL = 6.5e-5
JACCHIA_T_ATOL = 0.010
JACCHIA_TE_ATOL = 0.018
JACCHIA_PRESSURE_RTOL = 1.4e-6
# Measured max disagreement of pytcl's almanac Sun against MATLAB's JPL DE440
# ephemeris and EOP-corrected GCRS2ITRS chain, over 6 UTC epochs in
# 2005-2023: 0.00274 deg in declination, 0.00668 deg in local hour angle.
_SUN_DEC_TOL = 5e-5
_SUN_LHA_TOL = 1.2e-4


@lru_cache(maxsize=None)
def _load(name):
    out = {}
    for line in (FIXTURE_DIR / name).read_text().splitlines():
        case, key, nrow, ncol, *vals = line.split(",")
        if key == "gasNames":
            out.setdefault(case, {})[key] = vals
            continue
        arr = np.array([float(v) for v in vals], dtype=np.float64)
        out.setdefault(case, {})[key] = arr.reshape(int(nrow), int(ncol))
    return out


# A dropped capture case must fail here, not shrink the parametrization.
_EXPECTED_CASES = {
    "geo_sidereal_gmst_gast.csv": 36,
    "geo_sidereal_local.csv": 144,
    "geo_sidereal_polar.csv": 36,
    "geo_msis_gas_temp.csv": 28,
    "geo_zeta_to_n.csv": 2,
    "geo_jacchia_e2e.csv": 35,
    "geo_quaternion.csv": 115,
    "geo_coordinates.csv": 12,
    "geo_kepler_equation.csv": 15,
    "geo_orbits.csv": 18,
    "geo_orbits_degenerate.csv": 8,
}


def _cases(name):
    data = _load(name)
    assert len(data) == _EXPECTED_CASES[name], (
        f"{name}: {len(data)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return data


def _angle_diff(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


# time_scales needs pyerfa (the astronomy extra). The CI test jobs install
# only the core; the floors jobs install the `all` extra and run these.
requires_erfa = pytest.mark.skipif(
    importlib.util.find_spec("erfa") is None,
    reason='pyerfa not installed (pip install "nrl-tracker[astronomy]")',
)


@requires_erfa
class TestTT2GMSTAndGASTAgainstMatlab:
    """Version 2006 only: pytcl has no ``version`` argument.

    MATLAB also accepts 1982 and 2000; those are unported. deltaT is always
    passed, so MATLAB never consults getEOP. Values span 1962 to 2050 with
    split dates, a negative second part, and deltaT of 0, 69.184 and -3.2 s.
    """

    def test_gmst(self):
        worst = 0.0
        for case in _cases("geo_sidereal_gmst_gast.csv").values():
            jul1, jul2 = case["Jul"][0]
            got = tt2gmst(jul1, jul2, case["deltaT"][0, 0])
            worst = max(worst, _angle_diff(got, case["GMST"][0, 0]))
        assert worst < SIDEREAL_TOL

    def test_gast(self):
        worst = 0.0
        for case in _cases("geo_sidereal_gmst_gast.csv").values():
            jul1, jul2 = case["Jul"][0]
            got = tt2gast(jul1, jul2, case["deltaT"][0, 0])
            worst = max(worst, _angle_diff(got, case["GAST"][0, 0]))
        assert worst < SIDEREAL_TOL


@requires_erfa
class TestTT2LMSTAndLASTAgainstMatlab:
    """MATLAB takes an ITRS position and applies polar motion; pytcl takes an
    east longitude. The overlap is zero polar motion, compared modulo 2*pi
    because MATLAB wraps to [-pi, pi) and pytcl to [0, 2*pi).
    """

    def test_lmst_with_zero_polar_motion(self):
        worst = 0.0
        for case in _cases("geo_sidereal_local.csv").values():
            jul1, jul2 = case["Jul"][0]
            lon = case["latLonAlt"][0, 1]
            got = tt2lmst(jul1, jul2, lon, case["deltaT"][0, 0])
            worst = max(worst, _angle_diff(got, case["LMST"][0, 0]))
        assert worst < SIDEREAL_LOCAL_TOL

    def test_last_with_zero_polar_motion(self):
        worst = 0.0
        for case in _cases("geo_sidereal_local.csv").values():
            jul1, jul2 = case["Jul"][0]
            lon = case["latLonAlt"][0, 1]
            got = tt2last(jul1, jul2, lon, case["deltaT"][0, 0])
            worst = max(worst, _angle_diff(got, case["LAST"][0, 0]))
        assert worst < SIDEREAL_LOCAL_TOL

    def test_polar_motion_shift_is_bounded_and_nonzero(self):
        errs = []
        for case in _cases("geo_sidereal_polar.csv").values():
            jul1, jul2 = case["Jul"][0]
            lon = case["latLonAlt"][0, 1]
            dt = case["deltaT"][0, 0]
            errs.append(_angle_diff(tt2lmst(jul1, jul2, lon, dt), case["LMST"][0, 0]))
            errs.append(_angle_diff(tt2last(jul1, jul2, lon, dt), case["LAST"][0, 0]))
        assert max(errs) < POLAR_MOTION_MAX
        assert max(errs) > 1e-7


def _msis_cases():
    return {k: v for k, v in _cases("geo_msis_gas_temp.csv").items() if "ign" not in k}


class TestNRLMSISE00GasTempAgainstMatlab:
    """The compiled MEX hardcodes lst = 16 and ignores Ap/F107/F107A (its
    optional-argument guards test nlhs, not nrhs), so the overlap with pytcl
    is the default Ap=4, F107=F107A=150 and ``lst=16``.
    """

    @staticmethod
    def _run(case, **kw):
        return nrlmsise00_gas_temp(
            int(case["day"][0, 0]), case["sec"][0, 0], case["lla"][0], **kw
        )

    def test_matches_with_mex_lst(self):
        cases = _msis_cases()
        assert len(cases) == 25
        for case in cases.values():
            table, t, d = self._run(case, lst=16.0)
            assert [name for name, _ in table] == case["gasNames"]
            gas = np.array([value for _, value in table])
            for got, ref in (
                (t, case["t"][0]),
                (d, case["d"][0]),
                (gas, case["gas"][0]),
            ):
                np.testing.assert_allclose(got, ref, rtol=MSIS_RTOL, atol=0.0)

    def test_mex_ignores_ap_and_flux_arguments(self):
        ignored = {
            k: v for k, v in _cases("geo_msis_gas_temp.csv").items() if "ign" in k
        }
        assert len(ignored) == 3
        for case in ignored.values():
            ap, f107, f107a = case["apF107F107A"][0]
            assert (ap, f107, f107a) != (4.0, 150.0, 150.0)
            _, t, d = self._run(case, lst=16.0)
            np.testing.assert_allclose(t, case["t"][0], rtol=MSIS_RTOL)
            np.testing.assert_allclose(d, case["d"][0], rtol=MSIS_RTOL)
            # pytcl honors them, so the MEX result is not the requested one.
            _, t_req, _ = self._run(case, lst=16.0, ap=ap, f107=f107, f107a=f107a)
            assert np.max(np.abs(t_req - case["t"][0])) > 1.0

    def test_default_lst_differs_from_the_mex_hardcode(self):
        case = _msis_cases()["msis0"]
        assert case["sec"][0, 0] == 0.0
        _, t, d = self._run(case)
        _, t16, d16 = self._run(case, lst=16.0)
        assert abs(d[0] - d16[0]) > 1e-3 * d16[0]


class TestGetEGMZeta2NCoeffsAgainstMatlab:
    """MATLAB returns packed vectors ordered by degree then order; the
    fixture stores each sampled ``(n, m)`` pair with its coefficients.
    """

    MODELS = (("EGM2008", "egm2008"), ("EGM96", "egm96"))
    EXCERPT: ClassVar[dict] = {
        "EGM2008": ("Zeta-to-N_to2160_egm2008", "geo_zeta_egm2008_to20.txt"),
        "EGM96": ("corrcoef", "geo_zeta_egm96_to20.txt"),
    }

    @pytest.fixture
    def excerpt_dir(self, tmp_path, monkeypatch):
        for name, fixture in self.EXCERPT.values():
            (tmp_path / name).write_text((FIXTURE_DIR / fixture).read_text())
        monkeypatch.setenv("PYTCL_DATA_DIR", str(tmp_path))
        from pytcl.gravity import egm

        egm._load_zeta_cached.cache_clear()
        yield tmp_path
        egm._load_zeta_cached.cache_clear()

    @pytest.mark.parametrize("model,label", MODELS)
    def test_degrees_0_to_20_from_a_verbatim_file_excerpt(
        self, excerpt_dir, model, label
    ):
        case = _cases("geo_zeta_to_n.csv")[label]
        nm = case["nm"].astype(int)
        low = nm[:, nm[0] <= 20]
        assert low.shape[1] == 231
        C, S = load_egm_zeta_to_n_coefficients(model, 20)
        # Same decimal text parsed by Python and MATLAB: bit-identical.
        np.testing.assert_array_equal(C[low[0], low[1]], case["C"][0][: low.shape[1]])
        np.testing.assert_array_equal(S[low[0], low[1]], case["S"][0][: low.shape[1]])

    @pytest.mark.parametrize("model,label", MODELS)
    def test_high_degree_samples_from_the_full_file(self, model, label):
        case = _cases("geo_zeta_to_n.csv")[label]
        nm = case["nm"].astype(int)
        try:
            C, S = load_egm_zeta_to_n_coefficients(model)
        except FileNotFoundError:
            pytest.skip(f"{model} zeta-to-N file not in the data directory")
        np.testing.assert_array_equal(C[nm[0], nm[1]], case["C"][0])
        np.testing.assert_array_equal(S[nm[0], nm[1]], case["S"][0])
        assert nm[0].max() == C.shape[0] - 1


class TestJacchiaAtmosParamEndToEndAgainstMatlab:
    """The whole chain, including MATLAB's Sun position (JPL DE440, TT2TDB,
    GCRS2ITRS with EOP) against pytcl's almanac Sun and UTC-as-UT1 hour angle.
    The disagreement is the Sun position and nothing else: the physics core is
    bit-tight in test_jacchia.py.
    """

    def test_sun_geometry(self):
        worst_dec = worst_lha = 0.0
        for case in _cases("geo_jacchia_e2e.csv").values():
            jul1, jul2 = case["Jul"][0]
            lon = case["point"][0, 1]
            _, _, _, _, dec_ref, lha_ref = case["out"][0]
            dec, lha = _solar_geometry(jul1, jul2, lon)
            worst_dec = max(worst_dec, abs(dec - dec_ref))
            worst_lha = max(worst_lha, _angle_diff(lha, lha_ref))
        assert worst_dec < _SUN_DEC_TOL
        assert worst_lha < _SUN_LHA_TOL

    def test_density_temperature_and_pressure(self):
        worst_rho = worst_p = worst_t = worst_te = 0.0
        n_pressure = n_nan = 0
        for case in _cases("geo_jacchia_e2e.csv").values():
            jul1, jul2 = case["Jul"][0]
            point = case["point"][0]
            f10, f10b, kp = case["flux"][0]
            rho_ref, p_ref, t_ref, te_ref = case["out"][0][:4]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                state = jacchia_atmos_param(jul1, jul2, point, f10, f10b, kp)
            worst_rho = max(worst_rho, abs(state.density / rho_ref - 1))
            worst_t = max(worst_t, abs(state.temperature - t_ref))
            worst_te = max(worst_te, abs(state.exospheric_temperature - te_ref))
            if p_ref > 0:
                # MATLAB's pressure is numerically kPa; pytcl returns Pa.
                worst_p = max(worst_p, abs(state.pressure / (p_ref * 1000.0) - 1))
                n_pressure += 1
            else:
                # Upstream's molar-mass polynomial is unphysical from about
                # 115 km (M = 14.6 at 110 km, -226 at 120 km): MATLAB returns
                # a negative pressure there.
                assert np.isnan(state.pressure)
                n_nan += 1
        assert n_pressure == 10 and n_nan == 25
        assert worst_rho < JACCHIA_RHO_RTOL
        assert worst_t < JACCHIA_T_ATOL
        assert worst_te < JACCHIA_TE_ATOL
        assert worst_p < JACCHIA_PRESSURE_RTOL

    def test_physics_given_matlabs_sun(self):
        worst_rho = worst_t = worst_te = worst_p = 0.0
        for case in _cases("geo_jacchia_e2e.csv").values():
            jul1, jul2 = case["Jul"][0]
            point = case["point"][0]
            f10, f10b, kp = case["flux"][0]
            rho_ref, p_ref, t_ref, te_ref, dec, lha = case["out"][0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rho, p, t, te = _jacchia_from_sun_geometry(
                    jul1, jul2, point[0], point[2] / 1000.0, f10, f10b, kp, dec, lha
                )
            worst_rho = max(worst_rho, abs(rho / rho_ref - 1))
            worst_t = max(worst_t, abs(t - t_ref))
            worst_te = max(worst_te, abs(te - te_ref))
            if p_ref > 0:
                worst_p = max(worst_p, abs(p / (p_ref * 1000.0) - 1))
        assert worst_rho < PHYSICS_RHO_RTOL
        assert worst_t < PHYSICS_TEMP_ATOL
        assert worst_te < PHYSICS_TEMP_ATOL
        assert worst_p < PHYSICS_PRESSURE_RTOL

    def test_fixture_covers_the_altitude_range(self):
        alts = {c["point"][0, 2] for c in _cases("geo_jacchia_e2e.csv").values()}
        assert min(alts) <= 150e3 and max(alts) >= 1200e3


# ---------------------------------------------------------------------------
# Quaternions, coordinate conversions and Kepler orbits.
# ---------------------------------------------------------------------------

# Measured max disagreement 1.1e-16 in the matrix from a quaternion and
# 4.4e-16 in the quaternion from a matrix (up to sign), over 16 quaternions
# and 99 axis-angle matrices including angles to 1e-9 from pi. Plain
# arithmetic, so the slack is only for fused multiply-add differences.
QUAT_MATRIX_TOL = 1e-14
QUAT_TOL = 5e-15
# Cart2Sphere, Cart2Pol, pol2Cart: measured max disagreement 0.0 (identical
# sqrt/atan2/hypot/sin/cos); the slack is one-ulp libm differences.
SPHERICAL_TOL = 1e-14
# The polar angle of ``systemType`` 2 is ``pi/2 - atan2(z, rho)`` in MATLAB,
# which cancels near +z: its absolute error is up to 1 ulp of pi/2 (2.2e-16),
# its relative error 3.4e-9 at a polar angle of 1.4e-8 and total below 1e-16.
# pytcl's ``atan2(rho, z)`` is accurate to a few ulp relative, so the two are
# compared absolutely. Measured max disagreement 2.2e-16 over 18 points.
POLAR_VS_MATLAB_ABS_TOL = 1e-15
# ellips2Cart WGS-84: measured max disagreement 0.0 m; Hayford ellipsoid 7.5e-9
# m (8 ulp of 6.4e6 m). ECEF/ENU/NED: measured max 4.7e-10 m (cancellation in
# the offset from a reference 6e6 m from the origin), 0.0 m for NED, ENU->ECEF
# and NED->ECEF.
GEODETIC_TOL_M = 1e-8
HAYFORD_TOL_M = 1e-7
LOCAL_FRAME_TOL_M = 1e-8
# Kepler's equation. Elliptic: measured max disagreement (wrapped E) 1.1e-14
# for e <= 0.99, 4.6e-13 at e = 0.999, 2.6e-12 at e = 1 - 1e-6 and 1 - 1e-9;
# both solvers sit at the problem's conditioning there
# (dE/dM = 1/(1 - e cos E) reaches 1e9), against 50-digit roots they are off
# by 1.1e-12 (pytcl) and 1.5e-12 (MATLAB).
KEPLER_ELLIPTIC_TOL = ((0.99, 1e-13), (0.999, 5e-12), (1.0, 3e-11))
# Hyperbolic, relative: measured 3.5e-16 for e >= 1.01. For e = 1 + 1e-6 and
# 1 + 1e-9 the disagreement is MATLAB's, 2.1e-11 and 6.4e-11 against 50-digit
# roots (its 1 - 1/e carries the rounding of 1/e); pytcl is 3.3e-16 and
# 7.3e-17 off the root there.
KEPLER_HYPERBOLIC_TOL = ((1.0 + 2e-9, 3e-10), (1.0 + 2e-6, 1e-10), (np.inf, 1e-14))
# Orbit states, relative to |r| and |v|. Measured max disagreement from
# universal elements: 8.8e-13 (hyperbola with e = 1.0001), 1.2e-13 (e = 0.95),
# 2e-14 or below elsewhere.
ORBIT_STATE_TOL = 1e-11
# state2OrbEls: measured max relative a 6.2e-12 (e = 1.0001, where a = GM /
# alpha is ill conditioned), eccentricity 1.3e-15, inclination and node
# 4.4e-16, omega and true anomaly 1.8e-14 (e >= 0.01) and 5.3e-13 (e = 3e-4);
# argument of latitude omega + nu 3.6e-15.
ORBIT_A_RTOL = 1e-10
ORBIT_E_ATOL = 1e-12
ORBIT_ANGLE_TOL = 1e-12
ORBIT_SUM_TOL = 1e-12
# Below these the node (error about 1.1e-16 / sin i, which reaches
# ORBIT_ANGLE_TOL near i = 1e-4) and omega, nu separately (error about
# 1.1e-16 / e) are too ill-conditioned to compare one by one, so an invariant
# is compared instead. 1e-3 leaves a factor of 10 on both.
EQUATORIAL_I = 1e-3
CIRCULAR_E = 1e-3
# Exactly equatorial states: measured relative a 9.6e-16, propagation 1.5e-13.
DEGENERATE_A_RTOL = 1e-14
DEGENERATE_PROP_TOL = 2e-12
# Propagation: measured max disagreement 5.3e-14 for e = 0.01 and below 1e-13
# for e >= 0.1 except 3.9e-11 at e = 0.999 and 3.6e-12 at e = 1.0001 over up
# to 51 periods, where both sides lose digits to conditioning (against the
# universal-element state, pytcl is 9.7e-12 off and MATLAB 1.7e-11). For
# near-circular orbits the disagreement is MATLAB's: its closed form divides by
# e and is off by about 1.2e-16 / e from the exact Kepler state (8.5e-8 at
# e = 1e-9, 1.2e-10 at 1e-6, 2.4e-13 at 3e-4), while pytcl is within 5.6e-14.
PROP_BASE_TOL = 1e-12
PROP_CIRCULAR_COEFF = 5e-16
PROP_NEAR_PARABOLIC_TOL = 5e-10
PROP_VS_TRUTH_TOL = 1e-12
GM_KM = 3.986004418e5


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _wrapped_err(a, b):
    return float(np.max(np.abs(_wrap(np.asarray(a) - np.asarray(b)))))


def _scaled_err(got, ref):
    got = np.asarray(got, dtype=float)
    ref = np.asarray(ref, dtype=float)
    return float(np.max(np.abs(got - ref)) / max(1.0, float(np.max(np.abs(ref)))))


def _up_to_sign(q, ref):
    return min(float(np.max(np.abs(q - ref))), float(np.max(np.abs(q + ref))))


class TestQuaternionAgainstMatlab:
    """``quat2RotMat`` and ``rotMat2Quat`` (``test_quaternion_invariant``).

    Convention mapping: MATLAB's default ``handed='right'`` quaternion is
    ``[cos(theta/2); sin(theta/2) u]``, scalar first, Hamilton multiplication
    (``ij = k``), and the matrix is the active rotation by ``theta`` about
    ``u``. pytcl's is the same, scalar first, so no mapping is needed: the
    matrices agree directly and the quaternions agree up to sign (``q`` and
    ``-q`` are one rotation). MATLAB's ``handed='left'`` (the transposed
    rotation matrix, as in Shuster's survey) has no pytcl counterpart and is
    unported. pytcl returns the representative with ``qw >= 0``; MATLAB's
    sign depends on its largest-element branch, so signs are not compared.
    The 99 axis-angle matrices include angles of ``pi - 1e-6``, ``pi - 1e-9``,
    ``pi`` and ``pi + 0.5`` about axes dominated by each component, which
    exercise all four ``rotMat2Quat`` branches including the near-180-degree
    switches. ``quat2rotmat`` normalizes its input; MATLAB does not, so only
    unit quaternions are compared.
    """

    def test_quat2rotmat_matches_matrix(self):
        worst = 0.0
        n = 0
        for name, case in _cases("geo_quaternion.csv").items():
            if name.startswith("qm"):
                worst = max(
                    worst, float(np.max(np.abs(quat2rotmat(case["q"][0]) - case["R"])))
                )
                n += 1
        assert n == 16
        assert worst < QUAT_MATRIX_TOL

    def test_rotmat2quat_matches_up_to_sign(self):
        worst = 0.0
        n = 0
        for name, case in _cases("geo_quaternion.csv").items():
            if name.startswith("qm"):
                worst = max(
                    worst, _up_to_sign(rotmat2quat(case["R"]), case["qBack"][0])
                )
            else:
                worst = max(
                    worst, _up_to_sign(rotmat2quat(case["Rin"]), case["qOut"][0])
                )
            n += 1
        assert n == 115
        assert worst < QUAT_TOL

    def test_quaternion_invariant(self):
        """The rotation from either side's quaternion is the same matrix."""
        worst = 0.0
        for name, case in _cases("geo_quaternion.csv").items():
            if not name.startswith("rm"):
                continue
            from_pytcl = quat2rotmat(rotmat2quat(case["Rin"]))
            worst = max(worst, float(np.max(np.abs(from_pytcl - case["Rin"]))))
            from_matlab = quat2rotmat(case["qOut"][0])
            worst = max(worst, float(np.max(np.abs(from_matlab - case["Rin"]))))
        assert worst < QUAT_MATRIX_TOL

    def test_fixture_reaches_the_180_degree_branches(self):
        angles = [
            float(c["angle"][0, 0])
            for n, c in _cases("geo_quaternion.csv").items()
            if n.startswith("rm")
        ]
        assert sum(abs(a - np.pi) < 2e-6 for a in angles) == 27


class TestSphericalAndPolarAgainstMatlab:
    """``Cart2Sphere``, ``Cart2Pol`` and ``pol2Cart`` (monostatic, aligned).

    ``systemType`` mapping for ``Cart2Sphere`` (columns ``[r; az; el]``):

    - 0 (azimuth from +x, elevation from the x-y plane) is
      ``cart2sphere(p, "az-el")``.
    - 2 (as 0 with the angle from +z in place of elevation) is
      ``cart2sphere(p, "standard")``, whose azimuth is wrapped to ``[0, 2pi)``
      where MATLAB's is in ``[-pi, pi]``, so azimuths are compared wrapped;
      its third output is the polar angle, accurate to a few ulp relative
      (MATLAB's ``pi/2 - atan2(z, rho)`` cancels near +z, see
      ``POLAR_VS_MATLAB_ABS_TOL``).
    - 1 (azimuth from +z in the z-x plane, elevation toward +y) is
      ``cart2sphere([z, x, y], "az-el")``; 3 (azimuth clockwise from +y) is
      ``cart2sphere([y, x, z], "az-el")``. Neither has an argument.

    ``Cart2Pol``/``pol2Cart`` ``systemType`` 0 is ``cart2pol``/``pol2cart``;
    1 (azimuth clockwise from +y) is ``cart2pol([y, x])`` and the swapped
    outputs of ``pol2cart``. The bistatic arguments (``useHalfRange``,
    ``zTx``, ``zRx``, ``M``) and the azimuth-only unit-vector form of
    ``pol2Cart`` are unported. The points include the poles, the origin,
    ``y = +-1e-20`` at azimuth +-pi, a polar angle of 1.4e-8 and a point 1e-30
    from the origin.
    """

    def _sphere(self):
        c = _cases("geo_coordinates.csv")["sphere"]
        return c["pts"], c

    def test_cart2sphere_system_0(self):
        pts, c = self._sphere()
        r, az, el = cart2sphere(pts, "az-el")
        ref = c["sys0"]
        assert _scaled_err(r, ref[0]) < SPHERICAL_TOL
        assert _wrapped_err(az, ref[1]) < SPHERICAL_TOL
        assert _scaled_err(el, ref[2]) < SPHERICAL_TOL

    def test_cart2sphere_system_2_is_standard(self):
        pts, c = self._sphere()
        r, az, polar = cart2sphere(pts, "standard")
        ref = c["sys2"]
        assert _scaled_err(r, ref[0]) < SPHERICAL_TOL
        assert _wrapped_err(az, ref[1]) < SPHERICAL_TOL
        assert float(np.max(np.abs(polar - ref[2]))) < POLAR_VS_MATLAB_ABS_TOL

    def test_cart2sphere_system_1_is_a_permutation(self):
        pts, c = self._sphere()
        r, az, el = cart2sphere(pts[[2, 0, 1]], "az-el")
        ref = c["sys1"]
        assert _scaled_err(r, ref[0]) < SPHERICAL_TOL
        assert _wrapped_err(az, ref[1]) < SPHERICAL_TOL
        assert _scaled_err(el, ref[2]) < SPHERICAL_TOL

    def test_cart2sphere_system_3_is_a_permutation(self):
        pts, c = self._sphere()
        r, az, el = cart2sphere(pts[[1, 0, 2]], "az-el")
        ref = c["sys3"]
        assert _scaled_err(r, ref[0]) < SPHERICAL_TOL
        assert _wrapped_err(az, ref[1]) < SPHERICAL_TOL
        assert _scaled_err(el, ref[2]) < SPHERICAL_TOL

    def test_cart2pol(self):
        c = _cases("geo_coordinates.csv")["pol"]
        pts = c["pts"]
        r, th = cart2pol(pts)
        assert _scaled_err(r, c["sys0"][0]) < SPHERICAL_TOL
        assert _wrapped_err(th, c["sys0"][1]) < SPHERICAL_TOL
        r, th = cart2pol(pts[[1, 0]])
        assert _scaled_err(r, c["sys1"][0]) < SPHERICAL_TOL
        assert _wrapped_err(th, c["sys1"][1]) < SPHERICAL_TOL

    def test_pol2cart(self):
        c = _cases("geo_coordinates.csv")["polcart"]
        r, az = c["pts"]
        xy = pol2cart(r, az)
        assert _scaled_err(xy, c["sys0"]) < SPHERICAL_TOL
        assert _scaled_err(xy[[1, 0]], c["sys1"]) < SPHERICAL_TOL


class TestGeodeticAndLocalFramesAgainstMatlab:
    """``ellips2Cart``, ``ECEF2ENU``, ``ENU2ECEF``, ``ECEF2NED``, ``NED2ECEF``.

    MATLAB's reference is ``[lat; lon; h]`` with an ellipsoid ``a, f`` that
    defaults to WGS-84. pytcl's ``ecef2enu`` family takes ``lat_ref, lon_ref``
    and the reference's ECEF position ``ecef_ref``, which defaults to height
    0; the tests pass ``ecef_ref = geodetic2ecef(lat, lon, h, a, f)`` so the
    reference height and ellipsoid match (the rotation depends only on
    geodetic latitude and longitude). The second output of ``ECEF2ENU`` (the
    rotation matrix) and MATLAB's two-row ``ellips2Cart`` input (height
    assumed 0) are unported. References include the equator, a pole, points
    1e-9 and 1e-7 rad from the poles, negative and 40000 km heights, and a
    Hayford ellipsoid. At exactly latitude pi/2 the east direction is still
    defined by longitude and both sides agree.
    """

    def test_ellips2cart_wgs84_and_hayford(self):
        c = _cases("geo_coordinates.csv")["ellips"]
        lat, lon, h = c["pts"]
        assert (
            float(np.max(np.abs(geodetic2ecef(lat, lon, h) - c["wgs84"])))
            < GEODETIC_TOL_M
        )
        got = geodetic2ecef(lat, lon, h, c["aHay"][0, 0], c["fHay"][0, 0])
        assert float(np.max(np.abs(got - c["hayford"]))) < HAYFORD_TOL_M

    def _frames(self):
        for name, c in _cases("geo_coordinates.csv").items():
            if name.startswith("frame"):
                ref = c["ref"][0]
                a, f = c["a"][0, 0], c["f"][0, 0]
                yield c, ref, geodetic2ecef(ref[0], ref[1], ref[2], a, f)

    def test_ecef2enu(self):
        worst = 0.0
        for c, ref, origin in self._frames():
            got = ecef2enu(c["ecef"], ref[0], ref[1], origin)
            worst = max(worst, float(np.max(np.abs(got - c["enu"]))))
        assert worst < LOCAL_FRAME_TOL_M

    def test_ecef2ned(self):
        worst = 0.0
        for c, ref, origin in self._frames():
            got = ecef2ned(c["ecef"], ref[0], ref[1], origin)
            worst = max(worst, float(np.max(np.abs(got - c["ned"]))))
        assert worst < LOCAL_FRAME_TOL_M

    def test_enu2ecef(self):
        worst = 0.0
        for c, ref, origin in self._frames():
            got = enu2ecef(c["localIn"], ref[0], ref[1], origin)
            worst = max(worst, float(np.max(np.abs(got - c["ecefFromEnu"]))))
        assert worst < LOCAL_FRAME_TOL_M

    def test_ned2ecef(self):
        worst = 0.0
        for c, ref, origin in self._frames():
            got = ned2ecef(c["localIn"], ref[0], ref[1], origin)
            worst = max(worst, float(np.max(np.abs(got - c["ecefFromNed"]))))
        assert worst < LOCAL_FRAME_TOL_M

    def test_default_reference_is_wgs84_at_height_zero(self):
        # frame4 is the pole, where the flattening moves the origin 21 km from
        # a spherical Earth's, so the default ellipsoid is actually exercised.
        c = _cases("geo_coordinates.csv")["frame4"]
        ref = c["ref"][0]
        assert ref[0] == np.pi / 2 and ref[2] == 0.0
        got = ecef2enu(c["ecef"], ref[0], ref[1])
        assert float(np.max(np.abs(got - c["enu"]))) < LOCAL_FRAME_TOL_M

    def test_fixture_has_pole_references(self):
        lats = [
            c["ref"][0, 0]
            for n, c in _cases("geo_coordinates.csv").items()
            if n.startswith("frame")
        ]
        assert max(abs(lat) for lat in lats) == pytest.approx(
            np.pi / 2, rel=1e-15, abs=0
        )
        assert sum(abs(abs(lat) - np.pi / 2) < 1e-6 for lat in lats) == 3


class TestSolveKeplersEqAgainstMatlab:
    """``solveKeplersEq`` with its default equation selection.

    ``0 <= e <= 1`` solves ``M = E - e sin E`` (``mean_to_eccentric_anomaly``)
    and ``e > 1`` solves ``M = e sinh(H) - H`` (``mean_to_hyperbolic_anomaly``).
    ``eqSel`` 2 and 3 (the ``1 - e`` and ``e - 1`` forms) and ``e = 1`` are
    unported (pytcl raises ``ValueError`` for ``e >= 1`` elliptic). pytcl
    reduces ``M`` to ``[0, 2pi)``, MATLAB keeps the revolutions, so elliptic
    ``E`` is compared wrapped (inputs include ``M = -3, -1, 7, 10, 100``).
    Hyperbolic ``H`` is compared relative.
    """

    @staticmethod
    def _tol(table, e):
        return next(tol for bound, tol in table if e <= bound)

    def test_elliptic(self):
        n = 0
        for name, c in _cases("geo_kepler_equation.csv").items():
            if not name.startswith("ell"):
                continue
            e = c["e"][0, 0]
            worst = max(
                _wrapped_err(mean_to_eccentric_anomaly(m, e), ref)
                for m, ref in zip(c["M"][0], c["E"][0], strict=True)
            )
            assert worst < self._tol(KEPLER_ELLIPTIC_TOL, e), (e, worst)
            n += 1
        assert n == 9

    def test_hyperbolic(self):
        n = 0
        for name, c in _cases("geo_kepler_equation.csv").items():
            if not name.startswith("hyp"):
                continue
            e = c["e"][0, 0]
            worst = 0.0
            for m, ref in zip(c["M"][0], c["E"][0], strict=True):
                got = mean_to_hyperbolic_anomaly(m, e)
                worst = max(worst, abs(got - ref) / max(abs(ref), 1e-300))
            assert worst < self._tol(KEPLER_HYPERBOLIC_TOL, e), (e, worst)
            n += 1
        assert n == 6

    def test_parabolic_and_swapped_domains_are_rejected(self):
        with pytest.raises(
            ValueError,
            match=r"Eccentricity must be in \[0, 1\) for elliptic orbits, got 1\.0",
        ):
            mean_to_eccentric_anomaly(1.0, 1.0)
        with pytest.raises(
            ValueError,
            match=r"Eccentricity must be > 1 for hyperbolic orbits, got 1\.0",
        ):
            mean_to_hyperbolic_anomaly(1.0, 1.0)


def _state(s):
    s = np.asarray(s, dtype=float)
    return StateVector(r=s[:3] / 1e3, v=s[3:] / 1e3)


def _state_err(r_km, v_kms, ref):
    ref = np.asarray(ref, dtype=float)
    return max(
        float(
            np.linalg.norm(np.asarray(r_km) * 1e3 - ref[:3]) / np.linalg.norm(ref[:3])
        ),
        float(
            np.linalg.norm(np.asarray(v_kms) * 1e3 - ref[3:]) / np.linalg.norm(ref[3:])
        ),
    )


def _orbit_cases():
    return _cases("geo_orbits.csv").items()


def _elements(c):
    return OrbitalElements(*[float(x) for x in c["cls"][0]])


class TestOrbitElementsAgainstMatlab:
    """``orbEls2State`` and ``state2OrbEls``.

    MATLAB's element sets are Gooding's universal elements ``[alpha = GM/a;
    q = a(1 - e); i; Omega; omega; tau]`` (``elType`` 0) and equinoctial
    elements (``elType`` 1 and 2; the ``state2OrbEls`` header says 0, 2, 3 but
    the code switch is 0, 1, 2). ``tau`` is the time since periapsis. pytcl's
    are classical ``(a, e, i, raan, omega, nu)`` in km and radians. Equinoctial
    elements are unported. The comparison maps between the sets, with the same
    GM (3.986004418e14 m^3/s^2) on both sides: ``alpha = GM/a``, ``q = a(1-e)``
    (``a < 0`` for hyperbolas on both sides) and ``tau = M/n``,
    ``n = sqrt(GM/|a|^3)``. ``orbEls2State``'s ``deltaT`` is
    ``kepler_propagate`` followed by ``orbital_elements_to_state``. Parabolic
    (``alpha`` near 0) and rectilinear orbits are unported: pytcl raises for
    ``e = 1`` and has no rectilinear branch.

    Where an angle is ill-conditioned or undefined the comparison uses an
    invariant. For ``e <= 1e-3`` (``omega`` and ``nu`` separately are
    ill-conditioned, 1.2e-7 apart at ``e = 1e-9``, and for ``e = 0`` MATLAB
    puts the argument of latitude in ``omega`` while pytcl puts it in ``nu``)
    the sum ``omega + nu`` is compared. For ``i`` within 1e-3 of 0 or pi the
    node is ill-conditioned and ``raan + s * omega`` is compared, with
    ``s = +1`` for ``i`` near 0 and ``-1`` near pi (there
    ``R3(Omega) R1(pi) R3(omega) = R3(Omega - omega) R1(pi)``, so it is
    ``raan - omega`` that is defined; the same convention as pytcl's
    ``sense_sign``). Near-equatorial and near-circular orbits compare the true
    longitude ``raan + s * (omega + nu)``. Exactly equatorial states (z = 0)
    are in the degenerate fixture and compared directly, since both set
    ``Omega = 0``.
    """

    def test_orbel2state_matches_matlab_state(self):
        worst = 0.0
        for _name, c in _orbit_cases():
            els = _elements(c)
            for j, dt in enumerate(c["dT"][0]):
                s = orbital_elements_to_state(kepler_propagate(els, dt, GM_KM), GM_KM)
                worst = max(worst, _state_err(s.r, s.v, c["state"][:, j]))
        assert worst < ORBIT_STATE_TOL

    def test_state2orbels(self):
        n = 0
        for name, c in _orbit_cases():
            cls = c["cls"][0]
            e_nom = cls[1]
            u = c["univOut"][0]
            nu_m = c["nuOut"][0, 0]
            el = state_to_orbital_elements(_state(c["state"][:, 0]), GM_KM)
            a_m = 3.986004418e14 / u[0] / 1e3
            e_m = 1.0 - u[1] / (a_m * 1e3)
            assert abs(el.a - a_m) / abs(a_m) < ORBIT_A_RTOL, name
            assert abs(el.e - e_m) < ORBIT_E_ATOL, name
            assert abs(el.i - u[2]) < ORBIT_ANGLE_TOL, name
            equatorial = min(u[2], np.pi - u[2]) <= EQUATORIAL_I
            circular = e_nom <= CIRCULAR_E
            # With i near pi the in-plane rotation is reversed:
            # R3(Omega) R1(pi) R3(omega) = R3(Omega - omega) R1(pi).
            sense = 1.0 if u[2] < np.pi / 2 else -1.0
            if equatorial and circular:
                got = el.raan + sense * (el.omega + el.nu)
                ref = u[3] + sense * (u[4] + nu_m)
                assert _wrapped_err(got, ref) < ORBIT_SUM_TOL, name
            elif equatorial:
                got = el.raan + sense * el.omega
                assert _wrapped_err(got, u[3] + sense * u[4]) < ORBIT_SUM_TOL, name
                assert _wrapped_err(el.nu, nu_m) < ORBIT_ANGLE_TOL, name
            elif circular:
                assert _wrapped_err(el.raan, u[3]) < ORBIT_ANGLE_TOL, name
                assert _wrapped_err(el.omega + el.nu, u[4] + nu_m) < ORBIT_SUM_TOL, name
            else:
                assert _wrapped_err(el.raan, u[3]) < ORBIT_ANGLE_TOL, name
                assert _wrapped_err(el.omega, u[4]) < ORBIT_ANGLE_TOL, name
                assert _wrapped_err(el.nu, nu_m) < ORBIT_ANGLE_TOL, name
            n += 1
        assert n == 18

    def test_exactly_equatorial_states(self):
        n = 0
        for name, c in _cases("geo_orbits_degenerate.csv").items():
            u = c["univOut"][0]
            nu_m = c["nuOut"][0, 0]
            el = state_to_orbital_elements(_state(c["state"][0]), GM_KM)
            a_m = 3.986004418e14 / u[0] / 1e3
            assert abs(el.a - a_m) / a_m < DEGENERATE_A_RTOL, name
            assert abs(el.i - u[2]) < ORBIT_ANGLE_TOL, name
            assert el.raan == 0.0 and u[3] == 0.0, name
            if el.e > 1e-3:
                assert _wrapped_err(el.omega, u[4]) < ORBIT_ANGLE_TOL, name
                assert _wrapped_err(el.nu, nu_m) < ORBIT_ANGLE_TOL, name
            else:
                assert _wrapped_err(el.omega + el.nu, u[4] + nu_m) < ORBIT_SUM_TOL, name
            n += 1
        assert n == 8

    def test_parabolic_elements_are_rejected(self):
        with pytest.raises(ValueError, match=r"Parabolic orbits \(e=1\) not supported"):
            orbital_elements_to_state(OrbitalElements(7000.0, 1.0, 0.5, 0.0, 0.0, 0.1))

    def test_fixture_spans_the_regimes(self):
        es = [float(c["cls"][0, 1]) for _, c in _orbit_cases()]
        incs = [float(c["cls"][0, 2]) for _, c in _orbit_cases()]
        assert min(es) == 0.0 and max(es) >= 3.0 and any(e < 1e-8 for e in es if e > 0)
        assert any(0 < i < 1e-8 for i in incs) and any(np.pi - i < 1e-6 for i in incs)
        assert sum(float(c["cls"][0, 0]) < 0 for _, c in _orbit_cases()) == 5


class TestPropagateOrbitKeplerAgainstMatlab:
    """``propagateOrbitKepler`` against ``kepler_propagate`` and
    ``kepler_propagate_state``.

    MATLAB propagates a state; ``kepler_propagate_state`` is the state-in,
    state-out analogue and ``kepler_propagate`` is its element-space core, so
    both are compared (the latter through ``state_to_orbital_elements`` and
    ``orbital_elements_to_state``). Times are 0, 60, 1800, 3600, 20000, 50000,
    86400 and 300000 s, so every elliptic orbit is propagated through more
    than one period (a 7000 km orbit completes 51 in 300000 s), the 26560 km
    orbit through 7. Parabolic and rectilinear motion are unported.

    Upstream MATLAB numerical defect, near-circular orbits: its closed form
    divides by the eccentricity, so for ``e = 1e-9`` the state is off the exact
    Kepler state by 8.5e-8 relative (and 1.2e-10 at ``e = 1e-6``). The exact
    state is what MATLAB's own ``orbEls2State`` returns at the same ``deltaT``
    (captured at 1800 and 50000 s), and pytcl agrees with that to 5.6e-14.
    pytcl stays correct; the comparison against ``propagateOrbitKepler``
    allows MATLAB's error there and ``test_near_circular_matches_exact_state``
    checks pytcl against the exact state.
    """

    @staticmethod
    def _tol(c):
        e = float(c["cls"][0, 1])
        if abs(e - 1.0) < 2e-3:
            return PROP_NEAR_PARABOLIC_TOL
        return PROP_BASE_TOL + (PROP_CIRCULAR_COEFF / e if e > 0 else 0.0)

    def test_kepler_propagate_state(self):
        for name, c in _orbit_cases():
            s0 = _state(c["state"][:, 0])
            worst = 0.0
            for j, dt in enumerate(c["dTprop"][0]):
                s = kepler_propagate_state(s0, dt, GM_KM)
                worst = max(worst, _state_err(s.r, s.v, c["prop"][:, j]))
            assert worst < self._tol(c), (name, worst)

    def test_kepler_propagate_elements(self):
        for name, c in _orbit_cases():
            els = state_to_orbital_elements(_state(c["state"][:, 0]), GM_KM)
            worst = 0.0
            for j, dt in enumerate(c["dTprop"][0]):
                s = orbital_elements_to_state(kepler_propagate(els, dt, GM_KM), GM_KM)
                worst = max(worst, _state_err(s.r, s.v, c["prop"][:, j]))
            assert worst < self._tol(c), (name, worst)

    def test_near_circular_matches_exact_state(self):
        n = 0
        for name, c in _orbit_cases():
            if not 0 < c["cls"][0, 1] <= 1e-3:
                continue
            s0 = _state(c["state"][:, 0])
            for dt in (1800, 50000):
                j = list(c["dT"][0]).index(dt)
                s = kepler_propagate_state(s0, dt, GM_KM)
                assert _state_err(s.r, s.v, c["state"][:, j]) < PROP_VS_TRUTH_TOL, name
            n += 1
        assert n == 3

    def test_exactly_equatorial_states(self):
        n = 0
        for name, c in _cases("geo_orbits_degenerate.csv").items():
            s0 = _state(c["state"][0])
            worst = 0.0
            for j, dt in enumerate(c["dTprop"][0]):
                s = kepler_propagate_state(s0, dt, GM_KM)
                worst = max(worst, _state_err(s.r, s.v, c["prop"][:, j]))
            assert worst < DEGENERATE_PROP_TOL, (name, worst)
            n += 1
        assert n == 8

    def test_parabolic_propagation_is_rejected(self):
        with pytest.raises(
            ValueError,
            match=r"Eccentricity must be > 1 for hyperbolic orbits, got 1\.0",
        ):
            kepler_propagate(OrbitalElements(7000.0, 1.0, 0.5, 0.0, 0.0, 0.1), 60.0)
