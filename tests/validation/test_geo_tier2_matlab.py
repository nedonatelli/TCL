"""Atmosphere, gravity and time-scale functions against MATLAB fixtures.

Reference values captured from the Tracker Component Library (commit
a9acd8f) by scripts/matlab_capture/capture_geo_tier2.m. The MATLAB tree
ships ``TT2GMST``, ``TT2GAST``, ``ITRS2TIRS``, ``GCRS2ITRS`` and the other
SOFA wrappers as stubs, so the capture compiled them from the in-tree C
sources; ``NRLMSISE00GasTemp`` ran the MEX already in ``0_Compiled_Code``.
``jacchiaAtmosParam`` ran from a patched copy (its EOP variables are never
assigned as shipped); see the capture script header.

Fixture format: one line per quantity, ``case,key,nRow,nCol,v1,v2,...`` with
values row-major. ``gasNames`` lines carry strings instead of numbers.
"""

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from pytcl.astronomical.time_scales import tt2gast, tt2gmst, tt2last, tt2lmst
from pytcl.atmosphere.jacchia import (
    _jacchia_from_sun_geometry,
    _solar_geometry,
    jacchia_atmos_param,
)
from pytcl.atmosphere.nrlmsise00 import nrlmsise00_gas_temp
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
}


def _cases(name):
    data = _load(name)
    assert len(data) == _EXPECTED_CASES[name], (
        f"{name}: {len(data)} cases, expected {_EXPECTED_CASES[name]}"
    )
    return data


def _angle_diff(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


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
    EXCERPT = {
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
