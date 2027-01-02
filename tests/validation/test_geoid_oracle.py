"""Geoid/gravity-disturbance oracle tests for pytcl.gravity.egm and
pytcl.gravity.clenshaw.

Task 2.1 (v2.11.1 correctness patch): ``egm.geoid_height`` fed geodetic
latitude into a spherical-harmonic synthesis that requires geocentric
latitude, and evaluated it at the mean reference radius ``R`` instead of
the true ellipsoid radius under the point. Task 2.2: ``clenshaw_geoid``
never removed the reference field -- it zeroed the ``n=0,1`` terms and
called that "the reference field", leaving ``C20`` (the dominant even
zonal harmonic) in -- and had the same latitude/radius bug. Also fixed,
as a controller-owned scope addition found by code review:
``egm.gravity_disturbance`` carried the identical ``r = R + h`` /
geodetic-as-geocentric defect. See
``.superpowers/sdd/2026-09-14-v2.11.1-tier1-patch/task-2.{1,2}-brief.md``
and ``task-2.1-2.3-report.md`` (the "fix report" appendix covers the
review round).
"""

from math import factorial

import mpmath as mp
import numpy as np
import pytest
from scipy.special import lpmv

from pytcl.coordinate_systems import geodetic2ecef
from pytcl.core.exceptions import DependencyError
from pytcl.gravity.clenshaw import clenshaw_geoid
from pytcl.gravity.egm import (
    EGMCoefficients,
    create_test_coefficients,
    geoid_height,
    gravity_disturbance,
    load_egm_coefficients,
)
from pytcl.gravity.models import (
    WGS84,
    _subtract_reference_field,
    ellips_grav_coeffs,
    normal_gravity_somigliana,
)
from tests.validation._normal_field import geoid_from_disturbing_potential

_data_skip = (FileNotFoundError, DependencyError)

# EGM96 constants, matched to pytcl.gravity.egm.EGM_PARAMETERS["EGM96"].
_GM = 3.986004415e14
_R = 6378136.3


def full_norm_legendre(n: int, m: int, x: float) -> float:
    """Geodesy fully normalized Pbar_nm via scipy (no Condon-Shortley phase).

    Independent of pytcl's own Legendre/Clenshaw code -- the same
    from-scratch pattern as ``tests/validation/test_gravity_audit.py``.
    """
    p = lpmv(m, n, x) * (-1.0) ** m
    norm = np.sqrt((2 - (m == 0)) * (2 * n + 1) * factorial(n - m) / factorial(n + m))
    return norm * p


def _geocentric(lat, lon, h=0.0):
    """Geocentric latitude and radius at height h above (lat, lon).

    Derived from :func:`geodetic2ecef` rather than the closed-form
    ``arctan((1-f)**2 * tan(lat))``, per CLAUDE.md's "use the existing
    conversion" convention.
    """
    ecef = geodetic2ecef(lat, lon, h)
    r = float(np.linalg.norm(ecef))
    lat_gc = float(np.arctan2(ecef[2], np.hypot(ecef[0], ecef[1])))
    return lat_gc, r


def _hand_coded_reference_zonals(n_max, GM, R):
    """Fully normalized C_2k,0 of the WGS84 level ellipsoid's normal
    field (k=1..5, degrees 2/4/6/8/10) in the ``(GM, R)`` frame, typed
    directly from Heiskanen & Moritz, "Physical Geodesy": eq. 2-92 for
    J2k, with J2 itself from the closed form eq. 2-165 (not the rounded
    GRS80 ``WGS84.J2``) evaluated in 40-digit mpmath, so the float
    cancellation in ``q0`` that ``ellipsGravCoeffs`` has is not shared,
    rescaled by ``(GM_e / GM) * (a / R)**n`` as
    MATLAB's ``getEGMWGS84TCoeffs`` does. No pytcl gravity code is
    called.
    """
    if n_max > 10:
        raise ValueError(
            f"_hand_coded_reference_zonals only types out k=1..5 (degrees "
            f"up to 10); n_max={n_max} would silently under-subtract the "
            "untyped higher-degree zonals instead of raising here."
        )
    a, f, gm_e, omega = WGS84.a, WGS84.f, WGS84.GM, WGS84.omega
    e2 = f * (2.0 - f)
    with mp.workdps(40):
        mf = mp.mpf(f)
        me2 = mf * (2 - mf)
        ep = mp.sqrt(me2 / (1 - me2))
        m = mp.mpf(omega) ** 2 * mp.mpf(a) ** 3 * (1 - mf) / mp.mpf(gm_e)
        q0 = ((1 + 3 / ep**2) * mp.atan(ep) - 3 / ep) / 2
        J2 = float(me2 / 3 * (1 - mp.mpf(2) / 15 * m * ep / q0))
    C = np.zeros(n_max + 1)
    for k in range(1, 6):
        n = 2 * k
        if n > n_max:
            break
        J2k = (
            (-1) ** (k + 1)
            * (3.0 * e2**k)
            / ((2 * k + 1) * (2 * k + 3))
            * (1.0 - k + 5.0 * k * J2 / e2)
        )
        C[n] = -J2k / np.sqrt(2 * n + 1) * (gm_e / GM) * (a / R) ** n
    return C


def _independent_geoid_via_legendre_sum(lat, lon, coef):
    """From-scratch spherical-harmonic sum (scipy ``lpmv``), independent
    of every piece of pytcl gravity code -- not ``clenshaw_potential``/
    ``clenshaw_sum_order`` (a different, scipy-only summation), and not
    ``_subtract_reference_field`` either (a hand-coded reference field,
    see :func:`_hand_coded_reference_zonals`). The disturbing potential is
    turned into geoid_height's definition (zero-degree term, exact normal
    gravity, ``W0 - U0``; zero zeta-to-N) by the closed forms of
    ``tests/validation/_normal_field.py``. This is a REFERENCE-class
    oracle: an independent implementation of the actual synthesis, not a
    second call into any production code.
    """
    C_dist = coef.C.copy()
    S_dist = coef.S.copy()
    C_dist[0, 0] = 0.0
    if coef.n_max >= 1:
        C_dist[1, :] = 0.0
        S_dist[1, :] = 0.0
    C_dist[:, 0] -= _hand_coded_reference_zonals(coef.n_max, coef.GM, coef.R)

    lat_gc, r = _geocentric(lat, lon)
    x = np.sin(lat_gc)
    T = 0.0
    for n in range(2, coef.n_max + 1):
        for m in range(n + 1):
            T += (
                (coef.R / r) ** n
                * full_norm_legendre(n, m, x)
                * (C_dist[n, m] * np.cos(m * lon) + S_dist[n, m] * np.sin(m * lon))
            )
    T *= coef.GM / r
    return geoid_from_disturbing_potential(T, lat, r, coef.GM)


def _c20_plus_delta_for_egm(delta, n_max=2, model_name="TEST"):
    """Coefficients whose disturbing field, after ``egm.geoid_height`` /
    ``egm.gravity_disturbance``'s internal ``_subtract_reference_field``
    step, is *exactly* a single C20 term of magnitude ``delta`` --
    everything else (including the reference ellipsoid's own C20, which
    would otherwise dominate) cancels.

    Same construction as ``test_gravity_audit.py::test_c20_only_analytic``.
    Matched to the *egm.py* subtraction routine specifically: it
    rescales ``models.ellips_grav_coeffs`` (used unscaled by
    ``clenshaw_geoid``, see ``_c20_plus_delta_for_clenshaw`` below) from
    the WGS84 ``(GM, a)`` to the model's ``(GM, R)``, a ~2.2e-7 relative
    change in C20 that is negligible against a physical C20 but not
    against a ``delta`` chosen this small.
    """
    ref = np.zeros((n_max + 1, n_max + 1))
    _subtract_reference_field(ref, n_max, _GM, _R)
    c20_ref = -ref[2, 0]
    C = np.zeros((n_max + 1, n_max + 1))
    S = np.zeros((n_max + 1, n_max + 1))
    C[0, 0] = 1.0
    C[2, 0] = c20_ref + delta
    return EGMCoefficients(C=C, S=S, GM=_GM, R=_R, n_max=n_max, model_name=model_name)


def _c20_plus_delta_for_clenshaw(delta, n_max=2):
    """Like :func:`_c20_plus_delta_for_egm`, but matched to
    ``clenshaw_geoid``'s internal subtraction routine,
    ``models.ellips_grav_coeffs`` (task 2.2), not ``egm.py``'s."""
    C_ref, S_ref, R, GM = ellips_grav_coeffs(max_order=n_max, is_normalized=True)
    C = C_ref.copy()
    C[2, 0] += delta
    return EGMCoefficients(
        C=C, S=S_ref.copy(), GM=GM, R=R, n_max=n_max, model_name="TEST"
    )


POINTS_DEG = [
    (45.0, 10.0),
    (60.0, -150.0),
    (-70.0, 45.0),
    (-23.6174, 133.8747),
]


@pytest.mark.independent_oracle
@pytest.mark.parametrize("lat_deg,lon_deg", POINTS_DEG)
def test_geoid_height_uses_geocentric_latitude_at_the_ellipsoid_radius(
    lat_deg, lon_deg
):
    """geoid_height matches a from-scratch Legendre-sum oracle (task 2.1).

    0.5 um, not 1e-9 relative: ``ellips_grav_coeffs`` (the MATLAB
    ``ellipsGravCoeffs`` port) loses 5.1e-11 of C20 to cancellation in
    ``q0``, about 3e-7 m of geoid (measured 0.9e-7 to 2.9e-7 m here); the
    oracle computes J2 in mpmath and does not share that cancellation.
    The geocentric-latitude defect is meters.
    Reference: from-scratch mpmath Legendre sums, Bruns' formula and numerical gradients; inputs: a few points from -70 to 45 deg latitude.
    """
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    coef = create_test_coefficients(n_max=10)
    zeros = (np.zeros_like(coef.C), np.zeros_like(coef.S))
    got = geoid_height(lat, lon, coefficients=coef, zeta_to_n=zeros)
    expected = _independent_geoid_via_legendre_sum(lat, lon, coef)
    assert got == pytest.approx(expected, rel=0, abs=5e-7)


@pytest.mark.parametrize(
    "lat_deg,lon_deg",
    [(0.0, 0.0), (45.0, 10.0), (-70.0, 45.0), (89.9, 0.0), (-89.9, 90.0)],
)
def test_clenshaw_geoid_of_pure_reference_field_is_zero(lat_deg, lon_deg):
    """The disturbing potential of the reference field against itself is 0.

    A basic identity check, but on its own it is *not* the discriminating
    oracle for this task: ``clenshaw_geoid``'s synthesis is linear in
    ``C, S``, so once the reference field is fully subtracted the input
    to the summation is the zero matrix and the result is 0.0 at *any*
    latitude or radius -- correct or reverted. See
    ``test_clenshaw_geoid_matches_bruns_formula_at_the_true_point`` below
    for the test that actually exercises the geocentric latitude / true
    radius fix (only that one was reverted against, per the fix report).
    """
    n_max = 10
    C, S, R, GM = ellips_grav_coeffs(max_order=n_max, is_normalized=True)
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    gamma = normal_gravity_somigliana(lat, WGS84)
    N = clenshaw_geoid(lat, lon, C, S, R, GM, gamma, n_max=n_max)
    assert N == pytest.approx(0.0, abs=1e-6)


@pytest.mark.independent_oracle
@pytest.mark.parametrize("lat_deg,lon_deg", [(0.0, 0.0), (45.0, 10.0), (-70.0, 45.0)])
def test_clenshaw_geoid_matches_bruns_formula_at_the_true_point(lat_deg, lon_deg):
    """A C20 delta over the reference field follows Bruns' formula at the
    true geocentric latitude and radius -- not at (R, geodetic lat).

    Unlike the zero-field test above, the disturbing field here is
    genuinely non-trivial (a single non-zero C20 delta), so this test
    actually depends on both halves of the task 2.2 fix; see the fix
    report's revert-check for confirmation that it fails if either half
    (geocentric latitude, or true radius) is reverted alone.
    Reference: from-scratch mpmath Legendre sums, Bruns' formula and numerical gradients; inputs: a few points from -70 to 45 deg latitude.
    """
    n_max = 2
    delta = 1.0e-8
    coef = _c20_plus_delta_for_clenshaw(delta, n_max=n_max)
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    gamma = normal_gravity_somigliana(lat, WGS84)
    N = clenshaw_geoid(lat, lon, coef.C, coef.S, coef.R, coef.GM, gamma, n_max=n_max)

    lat_gc, r = _geocentric(lat, lon)
    expected = (
        coef.GM
        / (r * gamma)
        * (coef.R / r) ** 2
        * delta
        * full_norm_legendre(2, 0, np.sin(lat_gc))
    )
    assert N == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("lat_deg,lon_deg", [(0.0, 0.0), (45.0, 10.0), (-70.0, 45.0)])
def test_clenshaw_geoid_of_real_model_is_in_physical_range(lat_deg, lon_deg):
    """Real EGM96 (degree 360) put the pre-v2.11.1 ``clenshaw_geoid`` at
    +3482.31 m, -1689.60 m and -5643.72 m at these three points -- 30x
    outside the true geoid's +-110 m range. (It is Bruns' T / gamma, not
    geoid_height's geoid, so the two are not compared.)
    """
    try:
        coef = load_egm_coefficients("EGM96")
    except _data_skip as exc:
        pytest.skip(f"EGM96 coefficients unavailable: {exc}")
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    gamma = normal_gravity_somigliana(lat, WGS84)
    got = clenshaw_geoid(lat, lon, coef.C, coef.S, coef.R, coef.GM, gamma)
    assert abs(got) < 110.0, "geoid undulation exceeds its physical range"


def _independent_zonal_disturbing_potential(r, lat_gc, R, GM, delta, n=2):
    """From-scratch (scipy ``lpmv``) potential of a single C_n0 = delta
    disturbing term, independent of any pytcl spherical-harmonic code."""
    x = np.sin(lat_gc)
    return GM / r * (R / r) ** n * full_norm_legendre(n, 0, x) * delta


@pytest.mark.independent_oracle
@pytest.mark.parametrize(
    "lat_deg,lon_deg,h",
    [(45.0, 10.0, 1000.0), (-70.0, 45.0, 500.0), (89.9, 0.0, 2000.0)],
)
def test_gravity_disturbance_uses_geocentric_latitude_at_true_radius(
    lat_deg, lon_deg, h
):
    """gravity_disturbance matches a from-scratch numerical-gradient
    oracle at the true geocentric latitude and radius -- not at
    (R + h, geodetic lat) -- rotated into the geodetic east/north/up frame
    the components are given in since v2.13.

    ``h != 0`` and a non-equatorial, non-polar latitude are both needed
    to discriminate the defect: at h=0 the radius half is invisible
    (R + 0 == R), and at the pole/equator geodetic and geocentric
    latitude coincide.
    Reference: from-scratch mpmath Legendre sums, Bruns' formula and numerical gradients; inputs: a few points from -70 to 45 deg latitude.
    """
    n_max = 2
    delta = 1.0e-8
    coef = _c20_plus_delta_for_egm(delta, n_max=n_max)
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)

    dist = gravity_disturbance(lat, lon, h=h, coefficients=coef)

    lat_gc, r = _geocentric(lat, lon, h)
    eps_r, eps_lat = 1.0, 1e-6

    def T(rr, ll):
        # The C20 delta plus T's degree-0 term, the GM difference from
        # WGS84 that geoid_height and gravity_disturbance keep.
        monopole = (coef.GM - WGS84.GM) / rr
        return (
            _independent_zonal_disturbing_potential(rr, ll, coef.R, coef.GM, delta)
            + monopole
        )

    g_r = (T(r + eps_r, lat_gc) - T(r - eps_r, lat_gc)) / (2 * eps_r)
    g_lat = (T(r, lat_gc + eps_lat) - T(r, lat_gc - eps_lat)) / (2 * eps_lat) / r
    # Geodetic up is radial tilted north by lat - lat_gc.
    d = lat - lat_gc
    up_expected = g_r * np.cos(d) + g_lat * np.sin(d)
    north_expected = -g_r * np.sin(d) + g_lat * np.cos(d)

    assert dist.delta_g_up == pytest.approx(up_expected, rel=1e-6, abs=0)
    assert dist.delta_g_north == pytest.approx(north_expected, rel=1e-6, abs=0)
    assert dist.delta_g_east == pytest.approx(0.0, abs=1e-15)


@pytest.mark.independent_oracle
@pytest.mark.parametrize("lat_deg", [0.0, 30.0, -55.0, 89.0])
def test_tide_system_offsets_follow_the_permanent_tide_formula(lat_deg):
    """Mean- and zero-tide heights differ from tide-free ones by NGA's
    permanent-tide conversion, (1 + k)(9.9 - 29.6 sin^2 lat) cm and
    k (9.9 - 29.6 sin^2 lat) cm with k = 0.3. MATLAB's mean-tide line has
    26.9 (#263), up to 3.5 cm off at the poles.

    Reference: NGA's EGM2008 permanent-tide conversion (closed form);
    inputs: latitudes from the equator to 89 deg, both hemispheres.
    """
    lat = np.radians(lat_deg)
    coef = create_test_coefficients(n_max=10)
    zeros = (np.zeros_like(coef.C), np.zeros_like(coef.S))
    free, mean, zero = (
        geoid_height(lat, 0.3, coefficients=coef, zeta_to_n=zeros, tide_system=t)
        for t in (0, 1, 2)
    )
    s2 = np.sin(lat) ** 2
    # measured 3.2e-15 m at most (rounding of the differenced heights)
    tol = 1.5e-14
    assert mean - free == pytest.approx(1.3 * (9.9 - 29.6 * s2) * 1e-2, rel=0, abs=tol)
    assert zero - free == pytest.approx(0.3 * (9.9 - 29.6 * s2) * 1e-2, rel=0, abs=tol)
    matlab_mean = 1.3 * (9.9 - 26.9 * s2) * 1e-2
    if lat_deg != 0.0:
        assert abs((mean - free) - matlab_mean) > 1e-3
