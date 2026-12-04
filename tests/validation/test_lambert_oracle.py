"""Reference/property tests for `pytcl.astronomical.lambert`.

Covers the `minimum_energy_transfer` beta-branch defect found in the
v2.11.1 audit: for a transfer angle above pi, beta was not sign-flipped,
so both the minimum-energy time of flight and the semi-major axis of the
orbit `lambert_universal` converges to at that time of flight were wrong.
"""

import numpy as np
import pytest

from pytcl.astronomical.lambert import lambert_universal, minimum_energy_transfer
from pytcl.astronomical.orbital_mechanics import GM_EARTH


class TestMinimumEnergySemiMajorAxis:
    """PROPERTY: a_min = s/2 identically, by definition of the
    minimum-energy ellipse -- independent of which side of the transfer
    angle's pi boundary the geometry falls on."""

    @pytest.mark.parametrize("angle_deg", [60.0, 120.0, 200.0, 300.0])
    @pytest.mark.parametrize("prograde", [True, False])
    def test_semi_major_axis_is_half_the_semiperimeter(self, angle_deg, prograde):
        r1 = np.array([7000.0, 0.0, 0.0])
        th = np.radians(angle_deg)
        r2 = 8000.0 * np.array([np.cos(th), np.sin(th), 0.0])

        c = np.linalg.norm(r2 - r1)
        s = 0.5 * (np.linalg.norm(r1) + np.linalg.norm(r2) + c)

        _, solution = minimum_energy_transfer(r1, r2, GM_EARTH, prograde=prograde)

        assert solution.a == pytest.approx(s / 2.0, rel=1e-9)


class TestMinimumEnergyTimeOfFlightRegression:
    """REGRESSION (not REFERENCE -- no independent oracle backs these
    numbers, they are the implementation's own output): pins the audit's
    measured geometry so a future change cannot silently reproduce the
    bug this fixed. The sibling `TestMinimumEnergySemiMajorAxis` class
    carries the independent-reference weight (`a = s/2` by definition).

    r1 = [7000, 0, 0] km, r2 = [0, 8000, 0] km, prograde=False puts the
    transfer angle at 270 deg (long way, dnu > pi). Before the fix this
    returned tof=2471.66 s and a=6425.35 km; the correct minimum-energy
    values are tof=2632.78 s and a = s/2 = 6407.54 km.
    """

    def test_long_way_transfer_matches_audit_values(self):
        r1 = np.array([7000.0, 0.0, 0.0])
        r2 = np.array([0.0, 8000.0, 0.0])

        tof_min, solution = minimum_energy_transfer(r1, r2, GM_EARTH, prograde=False)

        assert tof_min == pytest.approx(2632.7758244120946, rel=1e-9)
        assert solution.a == pytest.approx(6407.536453183662, rel=1e-9)

    def test_short_way_transfer_is_unaffected(self):
        r1 = np.array([7000.0, 0.0, 0.0])
        r2 = np.array([0.0, 8000.0, 0.0])

        tof_min, solution = minimum_energy_transfer(r1, r2, GM_EARTH, prograde=True)

        assert tof_min == pytest.approx(2471.6583651129085, rel=1e-9)
        assert solution.a == pytest.approx(6407.536453183662, rel=1e-9)


def _kepler_miss(r1, v1, r2, tof, mu=GM_EARTH):
    """Relative miss of ``r2`` after propagating ``(r1, v1)`` for ``tof``.

    An oracle independent of the universal-variable solver: Kepler's
    equation in the change of eccentric (or hyperbolic) anomaly, solved by
    bisection (it is monotonic) in 60-digit arithmetic. Unlike numerical
    integration it stays exact for the nearly rectilinear orbits of
    transfers near 0 and 2 pi, which pass millimeters from the center: DOP853
    misses those by order 1, which is how v2.12.0 came to reject correct
    long-way solutions.
    """
    import mpmath as mp

    with mp.workdps(60):
        R = [mp.mpf(float(x)) for x in r1]
        V = [mp.mpf(float(x)) for x in v1]
        P = [mp.mpf(float(x)) for x in r2]
        mu, t = mp.mpf(mu), mp.mpf(tof)

        def dot(a, b):
            return sum(x * y for x, y in zip(a, b, strict=True))

        r0 = mp.sqrt(dot(R, R))
        alpha = 2 / r0 - dot(V, V) / mu
        a = 1 / alpha
        n = mp.sqrt(mu / abs(a) ** 3)
        ec = 1 - r0 / a
        es = dot(R, V) / mp.sqrt(mu * abs(a))
        if alpha > 0:
            cos, sin = mp.cos, mp.sin

            def kepler(d):
                return d + es * (1 - cos(d)) - ec * sin(d) - n * t
        else:
            cos, sin = mp.cosh, mp.sinh

            def kepler(d):
                return -d + es * (cos(d) - 1) + ec * sin(d) - n * t

        lo, hi = mp.mpf(0), mp.mpf(1)
        while kepler(hi) < 0:
            hi *= 2
        for _ in range(260):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if kepler(mid) < 0 else (lo, mid)
        d = (lo + hi) / 2
        f = 1 - a / r0 * (1 - cos(d))
        g = t - (d - sin(d)) / n if alpha > 0 else t - (sin(d) - d) / n
        diff = [f * x + g * y - p for x, y, p in zip(R, V, P, strict=True)]
        return float(mp.sqrt(dot(diff, diff) / dot(P, P)))


def _at_angle(sin_dnu, ratio, near_pi):
    th = np.pi - np.arcsin(sin_dnu) if near_pi else np.arcsin(sin_dnu)
    return ratio * 7000.0 * np.array([np.cos(th), np.sin(th), 0.0])


R1 = np.array([7000.0, 0.0, 0.0])


class TestLambertUniversalAgainstKeplerEquation:
    """REFERENCE: every returned v1 reaches r2 under 60-digit Kepler
    propagation. Bounds sit a factor of 2 to 3 above the worst miss measured
    over |r2| / |r1| of 0.8 to 2 and tof of 1500 to 8000 s."""

    @pytest.mark.parametrize(
        ("sin_dnu", "bound"),
        [(1.0001e-7, 2e-7), (1e-6, 2e-8), (1e-5, 3e-9), (1e-4, 2e-10)],
    )
    @pytest.mark.parametrize("ratio", [0.8, 1.3, 2.0])
    @pytest.mark.parametrize("tof", [1500.0, 8000.0])
    @pytest.mark.parametrize("low_path", [True, False])
    def test_near_antipodal(self, sin_dnu, bound, ratio, tof, low_path):
        """v2.12.0 computed the transfer angle with arccos and missed by up
        to 2.3e-2 at sin(dnu) = 1e-7 and 3.1e-3 at 1e-6; the error is now
        about 1e-14 / sin(dnu)."""
        r2 = _at_angle(sin_dnu, ratio, near_pi=True)
        sol = lambert_universal(R1, r2, tof, low_path=low_path)
        assert _kepler_miss(R1, sol.v1, r2, tof) < bound

    @pytest.mark.parametrize("sin_dnu", [1e-12, 1e-9, 9e-8, 1e-5])
    @pytest.mark.parametrize("ratio", [0.8, 1.3, 2.0])
    @pytest.mark.parametrize("tof", [1500.0, 8000.0])
    @pytest.mark.parametrize("low_path", [True, False])
    def test_nearly_parallel_both_ways(self, sin_dnu, ratio, tof, low_path):
        """The short way near 0 and the long way near 2 pi. v2.12.0 rejected
        the long way below sin(dnu) = 1e-7 as missing by order 1, a DOP853
        artifact, and both ways below about 2e-8 as a zero transfer angle."""
        r2 = _at_angle(sin_dnu, ratio, near_pi=False)
        sol = lambert_universal(R1, r2, tof, low_path=low_path)
        assert _kepler_miss(R1, sol.v1, r2, tof) < 1e-10


class TestLongWayNearTwoPiEqualRadii:
    """REFERENCE: long-way transfers near 2 pi between nearly equal radii,
    where v2.12's psi iteration lost every digit of y and raised "did not
    converge" (166 of 484 such cases with |r2| / |r1| from 0.9 to 1.1).
    The worst miss measured over |r2| / |r1| of 0.8 to 2, sin(dnu) of 1e-12
    to 0.3 and tof of 1500 to 8000 s is 1.2e-11."""

    @pytest.mark.parametrize("sin_dnu", [1e-12, 1e-6, 1e-3, 0.05, 0.13])
    @pytest.mark.parametrize("ratio", [0.95, 0.999, 1.0, 1.001, 1.05])
    @pytest.mark.parametrize("tof", [3000.0, 8000.0])
    def test_reaches_r2(self, sin_dnu, ratio, tof):
        r2 = _at_angle(sin_dnu, ratio, near_pi=False)
        sol = lambert_universal(R1, r2, tof, low_path=False)
        assert _kepler_miss(R1, sol.v1, r2, tof) < 4e-11


def _fast_hyperbolic_cases():
    cases = []
    for angle_deg in (30.0, 60.0, 120.0):
        th = np.radians(angle_deg)
        for radius in (8000.0, 15000.0, 40000.0):
            r2 = radius * np.array([np.cos(th), np.sin(th), 0.0])
            for tof in (60.0, 300.0, 600.0):
                # Within the documented 200 km/s chord speed.
                if np.linalg.norm(r2 - R1) / tof <= 200.0:
                    cases.append((r2, tof))
    return cases


_FAST_HYPERBOLIC_CASES = _fast_hyperbolic_cases()


class TestFastHyperbolicTransfers:
    """REFERENCE: transfers whose root lies below psi = -4 pi^2, which
    v2.12 never searched (15 of 1500 random LEO transfers with tof of 300 to
    20000 s). Over 600 random transfers with tof of 10 to 1000 s, all with
    chord / tof below 200 km/s converge, the worst missing by 6.0e-11."""

    @pytest.mark.parametrize(("r2", "tof"), _FAST_HYPERBOLIC_CASES)
    @pytest.mark.parametrize("low_path", [True, False])
    def test_reaches_r2(self, r2, tof, low_path):
        sol = lambert_universal(R1, r2, tof, low_path=low_path)
        assert _kepler_miss(R1, sol.v1, r2, tof) < 2e-10
