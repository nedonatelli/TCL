"""Validity windows carried by the magnetic coefficient sets.

Every built-in set declares ``valid_start``/``valid_end``; each public entry
point that takes a year warns with `OutsideValidityWarning` outside them and
still returns the unchanged extrapolated field. The pinned values were
recorded from the code before the windows existed.
"""

import warnings

import numpy as np
import pytest

from pytcl.core.exceptions import (
    DependencyError,
    OutsideValidityWarning,
    PytclWarning,
)
from pytcl.magnetism import (
    IGRF13,
    IGRF14,
    WMM2020,
    WMM2025,
    MagneticCoefficients,
    igrf,
    igrf_declination,
    igrf_inclination,
    magnetic_declination,
    magnetic_field_intensity,
    magnetic_field_spherical,
    magnetic_inclination,
    magnetic_north_pole,
    wmm,
)
from pytcl.magnetism.coordinates import (
    cart_cd2itrs,
    cd_rotation_matrix,
    geog_heading2mag,
    itrs2cart_cd,
    itrs2magnetic_apex,
    itrs2qd,
    mag_heading2geog,
    spher_cd2spher_itrs,
    spher_itrs2spher_cd,
    trace2earth_mag_apex,
)
from pytcl.magnetism.emm import (
    EMM_PARAMETERS,
    HighResCoefficients,
    create_test_coefficients,
    emm,
    emm_declination,
    emm_inclination,
    emm_intensity,
    load_emm_coefficients,
    wmmhr,
)
from pytcl.magnetism.igrf import create_igrf14_coefficients
from pytcl.magnetism.wmm import _wmm_core

_data_skip = (FileNotFoundError, DependencyError)

LAT = np.radians(40.0)
LON = np.radians(-105.0)

_PINS = {
    ("WMM2020", 2021.0): ("0x1.94ca8816afb1cp+15", "0x1.1d68f51b5436dp-3"),
    ("WMM2020", 2000.0): ("0x1.a68d20b3b6eb6p+15", "0x1.65a57fa40d59dp-3"),
    ("WMM2025", 2026.0): ("0x1.9041536e59a08p+15", "0x1.0f2f5e9c39981p-3"),
    ("WMM2025", 2045.0): ("0x1.7e3487d39ae8cp+15", "0x1.b07c146b5aab5p-4"),
    ("IGRF14", 2023.0): ("0x1.92e44d6d4f60bp+15", "0x1.181ffa7b8c13dp-3"),
    ("IGRF14", 1850.0): ("0x1.df43bb104caeap+15", "0x1.bcfc98024b644p-3"),
    ("IGRF14", 2040.0): ("0x1.82c852ec2a3dbp+15", "0x1.c85676eeecc81p-4"),
    ("IGRF13", 2022.0): ("0x1.93e9743acaa81p+15", "0x1.19bdb9f2599fep-3"),
    ("IGRF13", 2010.0): ("0x1.9dd50d6b0b43ep+15", "0x1.467656e3f1e21p-3"),
    ("IGRF13", 2040.0): ("0x1.852529c804881p+15", "0x1.ab82b41c2a6e3p-4"),
}


def _matches_pin(value, pin: str) -> bool:
    # Pinned on macOS before the windows existed (re-pinned when
    # create_test_coefficients moved off the global random stream); libm
    # differs by an ulp or two across platforms (Linux CI showed 1 ulp), so
    # compare to 1e-14 relative.
    return float(value) == pytest.approx(float.fromhex(pin), rel=1e-14, abs=0)


def _field(model: str, year: float):
    if model == "WMM2020":
        return wmm(LAT, LON, 0.0, year, WMM2020)
    if model == "WMM2025":
        return wmm(LAT, LON, 0.0, year, WMM2025)
    if model == "IGRF14":
        return igrf(LAT, LON, 0.0, year)
    return igrf(LAT, LON, 0.0, year, IGRF13)


def _stamped_emm(model: str) -> HighResCoefficients:
    params = EMM_PARAMETERS[model]
    return create_test_coefficients(n_max=36)._replace(
        model_name=model,
        valid_start=params["valid_start"],
        valid_end=params["valid_end"],
    )


class TestWindowsAreDeclared:
    @pytest.mark.parametrize(
        "coeffs, start, end",
        [
            (WMM2020, 2020.0, 2025.0),
            (WMM2025, 2025.0, 2030.0),
            (IGRF13, 2020.0, 2025.0),
            (IGRF14, 2025.0, 2030.0),
        ],
    )
    def test_builtin_windows(self, coeffs, start, end):
        assert (coeffs.valid_start, coeffs.valid_end) == (start, end)

    @pytest.mark.parametrize(
        "year, start",
        [
            (1900.0, 1900.0),
            (1904.99, 1900.0),
            (1905.0, 1905.0),
            (1957.3, 1955.0),
            (2012.5, 2010.0),
            (2020.0, 2020.0),
            (2025.0, 2025.0),
            (2030.0, 2025.0),
        ],
    )
    def test_igrf14_window_is_the_selected_interval(self, year, start):
        c = create_igrf14_coefficients(year)
        assert (c.valid_start, c.valid_end) == (start, start + 5.0)
        assert c.valid_start <= year <= c.valid_end

    @pytest.mark.parametrize(
        "year", [1900.0, 1905.0, 1957.3, 2010.0, 2024.99, 2025.0, 2030.0]
    )
    def test_default_igrf_path_is_silent_across_the_whole_model_range(self, year):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            create_igrf14_coefficients(year)
            igrf(LAT, LON, 0.0, year)
            igrf_declination(LAT, LON, 0.0, year)

    @pytest.mark.parametrize("year", [1899.99, 2030.01])
    def test_default_igrf_path_warns_just_outside_the_model_range(self, year):
        with pytest.warns(OutsideValidityWarning):
            create_igrf14_coefficients(year)
        with pytest.warns(OutsideValidityWarning):
            igrf(LAT, LON, 0.0, year)

    @pytest.mark.parametrize("year", [1905.0, 1950.0, 2010.0, 2020.0, 2025.0])
    def test_boundary_year_agrees_from_either_interval(self, year):
        """A boundary year selects the later interval; the earlier interval,
        evaluated at the same year, interpolates to the same field. Measured
        identical at Denver for these years; asserted to 1e-12 relative."""
        later = create_igrf14_coefficients(year)
        earlier = create_igrf14_coefficients(year - 0.01)
        assert later.epoch == year
        assert earlier.epoch < year
        a = _wmm_core(LAT, LON, 0.0, year, later)
        b = _wmm_core(LAT, LON, 0.0, year, earlier)
        for got, want in ((a.F, b.F), (a.H, b.H), (a.D, b.D), (a.I, b.I)):
            assert float(got) == pytest.approx(float(want), rel=1e-12, abs=0)

    def test_single_epoch_igrf14_constant_warns_before_its_window(self):
        with pytest.warns(OutsideValidityWarning, match=r"2025\.0 to 2030\.0"):
            igrf(LAT, LON, 0.0, 1990.0, IGRF14)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            igrf(LAT, LON, 0.0, 2027.0, IGRF14)

    def test_default_construction_has_no_window(self):
        c = MagneticCoefficients(
            g=WMM2025.g,
            h=WMM2025.h,
            g_dot=WMM2025.g_dot,
            h_dot=WMM2025.h_dot,
            epoch=2025.0,
            n_max=WMM2025.n_max,
        )
        assert c.valid_start is None and c.valid_end is None

    def test_positional_construction_still_works(self):
        c = MagneticCoefficients(
            WMM2025.g, WMM2025.h, WMM2025.g_dot, WMM2025.h_dot, 2025.0, 12
        )
        assert c.n_max == 12

    def test_window_free_set_never_warns_at_any_year(self):
        c = MagneticCoefficients(
            WMM2025.g, WMM2025.h, WMM2025.g_dot, WMM2025.h_dot, 2025.0, 12
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wmm(LAT, LON, 0.0, 1800.0, c)
            wmm(LAT, LON, 0.0, 2500.0, c)
            magnetic_field_spherical(LAT, 0.0, 6371.2, 1800.0, c)
            geog_heading2mag([LAT, LON, 0.0], 0.5, c, year=1800.0)
            cd_rotation_matrix(coeffs=c, year=2500.0)

    def test_loaded_emm_windows_come_from_the_parameter_table(self):
        try:
            coef = load_emm_coefficients("WMMHR2025", n_max=20)
        except _data_skip:
            pytest.skip("WMMHR2025.COF not installed")
        params = EMM_PARAMETERS["WMMHR2025"]
        assert (coef.valid_start, coef.valid_end) == (
            params["valid_start"],
            params["valid_end"],
        )
        assert coef.epoch == coef.valid_start


class TestScalarModels:
    @pytest.mark.parametrize(
        "model, inside, outside",
        [
            ("WMM2020", 2021.0, 2000.0),
            ("WMM2025", 2026.0, 2045.0),
            ("IGRF14", 2023.0, 1850.0),
            ("IGRF14", 2023.0, 2040.0),
            ("IGRF13", 2022.0, 2010.0),
            ("IGRF13", 2022.0, 2040.0),
        ],
    )
    def test_inside_is_silent_outside_warns_and_values_are_unchanged(
        self, model, inside, outside
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r_in = _field(model, inside)
        with pytest.warns(OutsideValidityWarning) as caught:
            r_out = _field(model, outside)
        assert len(caught) == 1
        assert caught[0].filename == __file__
        for r, year in ((r_in, inside), (r_out, outside)):
            pin_f, pin_d = _PINS[(model, year)]
            assert _matches_pin(r.F, pin_f)
            assert _matches_pin(r.D, pin_d)

    @pytest.mark.parametrize(
        "model, start, end",
        [("WMM2020", 2020.0, 2025.0), ("WMM2025", 2025.0, 2030.0)],
    )
    def test_boundaries_are_inside(self, model, start, end):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _field(model, start)
            _field(model, end)

    def test_just_outside_the_boundary_warns(self):
        with pytest.warns(OutsideValidityWarning):
            wmm(LAT, LON, 0.0, 2030.0001)
        with pytest.warns(OutsideValidityWarning):
            wmm(LAT, LON, 0.0, 2024.9999)

    def test_wmm_message_names_the_window(self):
        with pytest.warns(OutsideValidityWarning, match=r"WMM2025.*2025\.0 to 2030\.0"):
            wmm(LAT, LON, 0.0, 2000.0)


class TestEveryYearTakingEntryPointWarnsOnce:
    @pytest.mark.parametrize(
        "call",
        [
            lambda: magnetic_declination(LAT, LON, 0.0, 2000.0),
            lambda: magnetic_inclination(LAT, LON, 0.0, 2000.0),
            lambda: magnetic_field_intensity(LAT, LON, 0.0, 2000.0),
            lambda: magnetic_field_spherical(LAT, LON, 6371.2, 2000.0),
            lambda: magnetic_field_spherical(LAT, LON, 6371.2, 2000.0, use_cache=False),
            lambda: igrf_declination(LAT, LON, 0.0, 1850.0),
            lambda: igrf_inclination(LAT, LON, 0.0, 1850.0),
            lambda: create_igrf14_coefficients(1850.0),
            lambda: geog_heading2mag([LAT, LON, 0.0], 0.5, WMM2025, year=2000.0),
            lambda: mag_heading2geog([LAT, LON, 0.0], 0.5, WMM2025, year=2000.0),
            lambda: cd_rotation_matrix(coeffs=WMM2025, year=2000.0),
            lambda: itrs2cart_cd([6.4e6, 0.0, 0.0], coeffs=WMM2025, year=2000.0),
            lambda: cart_cd2itrs([6.4e6, 0.0, 0.0], coeffs=WMM2025, year=2000.0),
            lambda: spher_itrs2spher_cd([6.4e6, 0.5, 0.2], coeffs=WMM2025, year=2000.0),
            lambda: spher_cd2spher_itrs([6.4e6, 0.5, 0.2], coeffs=WMM2025, year=2000.0),
            lambda: trace2earth_mag_apex(
                [6.4e6, 1e5, 2e6], coeffs=WMM2025, year=2000.0
            ),
            lambda: itrs2magnetic_apex([6.4e6, 1e5, 2e6], coeffs=WMM2025, year=2000.0),
            lambda: itrs2qd([6.4e6, 1e5, 2e6], coeffs=WMM2025, year=2000.0),
            lambda: wmmhr(
                LAT, LON, 0.0, 2000.0, coefficients=_stamped_emm("WMMHR2025")
            ),
            lambda: emm(LAT, LON, 0.0, 2200.0, coefficients=_stamped_emm("EMM2017")),
            lambda: emm_declination(
                LAT, LON, 0.0, 2200.0, coefficients=_stamped_emm("EMM2017")
            ),
            lambda: emm_inclination(
                LAT, LON, 0.0, 2200.0, coefficients=_stamped_emm("EMM2017")
            ),
            lambda: emm_intensity(
                LAT, LON, 0.0, 2200.0, coefficients=_stamped_emm("EMM2017")
            ),
        ],
    )
    def test_warns_exactly_once_attributed_to_the_caller(self, call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        ours = [w for w in caught if issubclass(w.category, OutsideValidityWarning)]
        assert len(ours) == 1
        assert ours[0].filename == __file__

    def test_unknown_window_warning_is_attributed_to_the_caller(self):
        coef = create_test_coefficients(n_max=36)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wmmhr(LAT, LON, 0.0, 2000.0, coefficients=coef)
            emm_intensity(LAT, LON, 0.0, 2000.0, coefficients=coef)
        assert [w.filename for w in caught] == [__file__, __file__]

    def test_magnetic_north_pole_warns_once_not_once_per_evaluation(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            magnetic_north_pole(1850.0)
        ours = [w for w in caught if issubclass(w.category, OutsideValidityWarning)]
        assert len(ours) == 1

    @pytest.mark.parametrize(
        "call",
        [
            lambda: cd_rotation_matrix(),
            lambda: geog_heading2mag([LAT, LON, 0.0], 0.5),
            lambda: itrs2qd([6.4e6, 1e5, 2e6]),
        ],
    )
    def test_default_epoch_is_inside_the_default_window(self, call):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            call()

    def test_coordinate_functions_warn_for_igrf14_outside_its_window(self):
        with pytest.warns(OutsideValidityWarning):
            geog_heading2mag([LAT, LON, 0.0], 0.5, IGRF14, year=1990.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            geog_heading2mag([LAT, LON, 0.0], 0.5, IGRF14, year=2027.0)

    def test_explicit_dipole_terms_skip_the_check(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cd_rotation_matrix(-29000.0, -1500.0, 4800.0, WMM2025, 1800.0)


class TestArrayYears:
    def test_warns_once_if_any_year_is_outside(self):
        years = np.array([2026.0, 2027.0, 2000.0, 2100.0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from pytcl.magnetism.wmm import _warn_if_outside_validity

            _warn_if_outside_validity(2025.0, 2030.0, years, 2025.0)
        assert len(caught) == 1
        assert issubclass(caught[0].category, OutsideValidityWarning)

    def test_all_inside_is_silent(self):
        from pytcl.magnetism.wmm import _warn_if_outside_validity

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _warn_if_outside_validity(
                2025.0, 2030.0, np.array([2025.0, 2027.5, 2030.0]), 2025.0
            )
            _warn_if_outside_validity(2025.0, 2030.0, np.array([np.nan]), 2025.0)


class TestEMMWindows:
    def test_windowless_emm_values_are_unchanged_and_warn_unknown(self):
        coef = create_test_coefficients(n_max=36)
        with pytest.warns(PytclWarning, match="validity window.*unknown"):
            inside = emm(LAT, LON, 0.0, 2021.0, coefficients=coef)
        with pytest.warns(PytclWarning, match="validity window.*unknown"):
            outside = emm(LAT, LON, 0.0, 2100.0, coefficients=coef)
        assert _matches_pin(inside.F, "0x1.8c9c140269452p+15")
        assert _matches_pin(outside.F, "0x1.54a8fb4cab33dp+15")
        assert _matches_pin(outside.D, "-0x1.f14c5c04df7c9p-8")

    def test_stamped_emm2017_inside_silent_outside_warns(self):
        coef = _stamped_emm("EMM2017")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            emm(LAT, LON, 0.0, 2020.0, coefficients=coef)
        with pytest.warns(OutsideValidityWarning, match=r"2000\.0 to 2022\.0"):
            emm(LAT, LON, 0.0, 2030.0, coefficients=coef)

    def test_wmmhr_uses_its_window(self):
        coef = _stamped_emm("WMMHR2025")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wmmhr(LAT, LON, 0.0, 2026.0, coefficients=coef)
        with pytest.warns(OutsideValidityWarning, match=r"2025\.0 to 2030\.0"):
            wmmhr(LAT, LON, 0.0, 2035.0, coefficients=coef)

    def test_real_wmmhr_file_window_end_to_end(self):
        try:
            coef = load_emm_coefficients("WMMHR2025", n_max=20)
        except _data_skip:
            pytest.skip("WMMHR2025.COF not installed")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wmmhr(LAT, LON, 0.0, 2026.0, n_max=20, coefficients=coef)
        with pytest.warns(OutsideValidityWarning):
            wmmhr(LAT, LON, 0.0, 2040.0, n_max=20, coefficients=coef)
