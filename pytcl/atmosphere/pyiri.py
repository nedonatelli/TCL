"""
PyIRI legacy ionosphere model: layer parameters, electron density, vTEC.

A port of the legacy CCIR/URSI path of PyIRI 0.1.7
(https://github.com/victoriyaforsythe/PyIRI; Forsythe et al. 2023,
"PyIRI: Whole-Globe Approach to the International Reference Ionosphere
Modeling Implemented in Python", Space Weather). PyIRI is MIT-licensed;
this module is a derivative work and is distributed under that license
(``pyiri_data/LICENSE-PyIRI.txt``), not pytcl's public-domain dedication.

This is **PyIRI's** model, not the International Reference Ionosphere: it
evaluates IRI's CCIR (or URSI) foF2 and M(3000)F2 maps and the BSE-1979
hmF2 formula, but takes foE, the F1 layer and the layer thicknesses from
NeQuick-style formulas. Measured against IRI-2020 (see
:func:`pyiri_parameters`), foF2 agrees and foE does not at night.

Two departures from PyIRI 0.1.7, both corrections:

- The magnetic inclination (and so modip) comes from pytcl's IGRF.
  PyIRI's own IGRF synthesis differentiates the Legendre functions wrongly
  for every term of order m >= 2 and degree n >= 3, which puts its
  inclination up to 1.4 deg off.
- The F1-layer weight is normalized by its cap, not by its maximum over
  the requested grid, so a point's foF1 no longer depends on which other
  points share the call.

Units follow pytcl at the boundary (angles in radians) and the ionospheric
convention for layer values: critical frequencies in MHz, heights and
thicknesses in km, peak densities in m^-3.
"""

import datetime as dt
import math
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.magnetism import igrf

__all__ = [
    "F1Layer",
    "F2Layer",
    "ELayer",
    "EsLayer",
    "PyIRIParameters",
    "pyiri_density",
    "pyiri_parameters",
    "pyiri_vtec",
]

_COEFFICIENT_FILE = Path(__file__).parent / "pyiri_data" / "pyiri_coefficients.npz"

# Jones & Gallet (1965) expansion sizes: highest power of sin(modip) per
# longitude harmonic (QM), number of geographic functions (NK) and of
# diurnal harmonics (NJ).
_QM = {
    "fof2": [12, 12, 9, 5, 2, 1, 1, 1, 1],
    "m3000": [7, 8, 6, 3, 2, 1, 1],
    "es": [11, 13, 7, 3, 1, 1],
}
_NK = {"fof2": 76, "m3000": 49, "es": 61}
_NJ = {"fof2": 13, "m3000": 9, "es": 7}

# Solar-activity anchors of the coefficient maps: IG12 = 0 and 100.
_IG12_LEVELS = (0.0, 100.0)


class F2Layer(NamedTuple):
    """F2-layer parameters, each of shape (n_times, n_points).

    Attributes
    ----------
    nm : ndarray
        Peak electron density in m^-3.
    fo : ndarray
        Critical frequency foF2 in MHz.
    m3000 : ndarray
        Propagation factor M(3000)F2, dimensionless.
    hm : ndarray
        Peak height hmF2 in km.
    b_top : ndarray
        Topside thickness in km.
    b_bot : ndarray
        Bottomside thickness in km.
    """

    nm: NDArray[np.float64]
    fo: NDArray[np.float64]
    m3000: NDArray[np.float64]
    hm: NDArray[np.float64]
    b_top: NDArray[np.float64]
    b_bot: NDArray[np.float64]


class F1Layer(NamedTuple):
    """F1-layer parameters, each of shape (n_times, n_points).

    ``fo``, ``hm`` and ``b_bot`` are NaN where the F1 layer is absent
    (solar zenith angle above about 70.5 deg) or where its height would
    fall at or below 110 km.

    Attributes
    ----------
    nm : ndarray
        Peak electron density in m^-3.
    fo : ndarray
        Critical frequency foF1 in MHz.
    p : ndarray
        Probability of occurrence, dimensionless.
    hm : ndarray
        Peak height hmF1 in km.
    b_bot : ndarray
        Bottomside thickness in km.
    """

    nm: NDArray[np.float64]
    fo: NDArray[np.float64]
    p: NDArray[np.float64]
    hm: NDArray[np.float64]
    b_bot: NDArray[np.float64]


class ELayer(NamedTuple):
    """E-layer parameters, each of shape (n_times, n_points).

    Attributes
    ----------
    nm : ndarray
        Peak electron density in m^-3.
    fo : ndarray
        Critical frequency foE in MHz.
    hm : ndarray
        Peak height hmE in km (110 km).
    b_bot : ndarray
        Bottomside thickness in km.
    b_top : ndarray
        Topside thickness in km.
    solar_zenith : ndarray
        Solar zenith angle in radians, on the 15th of the month.
    solar_zenith_effective : ndarray
        Effective solar zenith angle in radians.
    """

    nm: NDArray[np.float64]
    fo: NDArray[np.float64]
    hm: NDArray[np.float64]
    b_bot: NDArray[np.float64]
    b_top: NDArray[np.float64]
    solar_zenith: NDArray[np.float64]
    solar_zenith_effective: NDArray[np.float64]


class EsLayer(NamedTuple):
    """Sporadic-E (median) parameters, each of shape (n_times, n_points).

    Attributes
    ----------
    nm : ndarray
        Peak electron density in m^-3.
    fo : ndarray
        Critical frequency foEs in MHz.
    hm : ndarray
        Peak height in km (100 km).
    b_bot : ndarray
        Bottomside thickness in km.
    b_top : ndarray
        Topside thickness in km.
    """

    nm: NDArray[np.float64]
    fo: NDArray[np.float64]
    hm: NDArray[np.float64]
    b_bot: NDArray[np.float64]
    b_top: NDArray[np.float64]


class PyIRIParameters(NamedTuple):
    """Daily layer parameters from :func:`pyiri_parameters`.

    Attributes
    ----------
    f2 : F2Layer
        F2-layer parameters, shape (n_times, n_points).
    f1 : F1Layer
        F1-layer parameters, shape (n_times, n_points).
    e : ELayer
        E-layer parameters, shape (n_times, n_points).
    es : EsLayer
        Sporadic-E parameters, shape (n_times, n_points).
    subsolar_latitude : ndarray
        Subsolar latitude in radians, shape (n_times,), on the 15th of the
        month.
    subsolar_longitude : ndarray
        Subsolar longitude in radians, shape (n_times,), on the 15th of the
        month.
    inclination : ndarray
        Magnetic inclination at 300 km in radians, shape (n_points,).
    modip : ndarray
        Modified dip latitude in radians, shape (n_points,).
    magnetic_dip_latitude : ndarray
        Magnetic dip latitude in radians, shape (n_points,).
    """

    f2: F2Layer
    f1: F1Layer
    e: ELayer
    es: EsLayer
    subsolar_latitude: NDArray[np.float64]
    subsolar_longitude: NDArray[np.float64]
    inclination: NDArray[np.float64]
    modip: NDArray[np.float64]
    magnetic_dip_latitude: NDArray[np.float64]


@cache
def _coefficients() -> dict[str, NDArray[np.float64]]:
    with np.load(_COEFFICIENT_FILE) as data:
        return {key: data[key] for key in data.files}


def _fexp(x: NDArray[np.float64]) -> NDArray[np.float64]:
    y = np.zeros(x.shape)
    y[x > 80.0] = 5.5406e34
    y[x < -80.0] = 1.8049e-35
    mid = (x >= -80.0) & (x <= 80.0)
    y[mid] = np.exp(x[mid])
    return y


def _freq2den(freq):
    return 1.24e10 * freq**2


def _quadratic_root(a: float, b: float, c: float) -> float:
    return (-b + math.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)


def _r12_to_f107(r12):
    return 63.75 + 0.728 * r12 + 8.9e-4 * r12**2


def _f107_to_r12(f107: float) -> float:
    return _quadratic_root(8.9e-4, 0.728, 63.75 - f107)


def _r12_to_ig12(r12):
    return -11.5634 + 1.5332 * r12 - 0.0031 * r12**2


def _ig12_to_r12(ig12: float) -> float:
    return _quadratic_root(-0.0031, 1.5332, -11.5634 - ig12)


def _decimal_year(date: dt.datetime) -> float:
    doy = date.timetuple().tm_yday
    days_of_year = int(dt.datetime(date.year, 12, 31).strftime("%j"))
    return date.year + (doy - 1) / days_of_year


def _magnetic(
    date_decimal: float, lon_deg: NDArray[np.float64], lat_deg: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    inc = np.array(
        [
            np.degrees(igrf(np.radians(la), np.radians(lo), 300.0, date_decimal).I)
            for la, lo in zip(lat_deg, lon_deg, strict=True)
        ]
    )
    modip = np.rad2deg(
        np.arctan(np.deg2rad(inc / np.sqrt(np.cos(np.deg2rad(lat_deg)))))
    )
    mag_dip_lat = np.rad2deg(np.arctan(0.5 * np.tan(np.deg2rad(inc))))
    return inc, modip, mag_dip_lat


def _diurnal_functions(nj: int, ut: NDArray[np.float64]) -> NDArray[np.float64]:
    D = np.zeros((nj, ut.size))
    hou = np.deg2rad(15.0 * ut - 180.0)
    ii = 0
    for j in range(nj):
        for i in range(2):
            if ii >= nj:
                break
            D[ii] = np.cos(hou * (i + j)) if i == 0 else np.sin(hou * (i + j))
            ii += 1
    return D.T


def _global_functions(
    qm: list[int],
    nk: int,
    lon_deg: NDArray[np.float64],
    lat_deg: NDArray[np.float64],
    modip_deg: NDArray[np.float64],
) -> NDArray[np.float64]:
    G = np.zeros((nk, lon_deg.size))
    k = 0
    for j, q in enumerate(qm):
        for i in range(q):
            for m in range(2):
                if j == 0 and m == 1:
                    continue
                trig = np.cos if m == 0 else np.sin
                G[k] = (
                    np.sin(np.deg2rad(modip_deg)) ** i
                    * np.cos(np.deg2rad(lat_deg)) ** j
                    * trig(np.deg2rad(lon_deg * j))
                )
                k += 1
    return G


def _julian_date(date: dt.datetime) -> float:
    Y, M, D = date.year, date.month, date.day
    return (
        367.0 * Y
        - int((7.0 * (Y + int((M + 9.0) / 12.0))) / 4.0)
        + int((275.0 * M) / 9.0)
        + D
        + 1721013.5
        + (date.hour + date.minute / 60.0 + date.second / 3600.0) / 24.0
        - 0.5 * math.copysign(1, 100.0 * Y + M - 190002.5)
        + 0.5
    )


def _to180(lon: float) -> float:
    lon = lon - np.floor_divide(abs(lon), 360) * 360 * np.sign(lon)
    if lon > 180.0:
        lon -= 360.0
    if lon < -180.0:
        lon += 360.0
    return lon


def _subsolar_point(jd: float) -> tuple[float, float]:
    t = (jd - 2451545.0) / 36525.0
    lms = np.mod(280.460 + 36000.771 * t, 360.0)
    solanom = np.mod(357.527723 + 35999.05034 * t, 360.0)
    ecplon = (
        lms
        + 1.914666471 * np.sin(np.deg2rad(solanom))
        + 0.01999464 * np.sin(np.deg2rad(2.0 * solanom))
    )
    epsilon = 23.439291 - 0.0130042 * t
    decsun = np.rad2deg(
        np.arcsin(np.sin(np.deg2rad(epsilon)) * np.sin(np.deg2rad(ecplon)))
    )
    tgmst = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t
        + 0.93104 * t**2
        - 6.2e-6 * t**3
    )
    tgmst = np.mod(tgmst, 86400.0) / 240.0
    num = (
        np.cos(np.deg2rad(epsilon))
        * np.sin(np.deg2rad(ecplon))
        / np.cos(np.deg2rad(decsun))
    )
    den = np.cos(np.deg2rad(ecplon)) / np.cos(np.deg2rad(decsun))
    sunra = np.rad2deg(np.arctan2(num, den))
    return _to180(-(tgmst - sunra)), decsun


def _solar_zenith(
    year: int,
    month: int,
    ut: NDArray[np.float64],
    lon_deg: NDArray[np.float64],
    lat_deg: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    slon = np.zeros(ut.size)
    slat = np.zeros(ut.size)
    for i, hour_frac in enumerate(ut):
        hour = np.trunc(hour_frac)
        minute = np.trunc((hour_frac - hour) * 60.0)
        when = dt.datetime(year, month, 15, int(hour), int(minute))
        slon[i], slat[i] = _subsolar_point(_julian_date(when))
    cos_zenith = np.sin(np.deg2rad(slat[:, None])) * np.sin(
        np.deg2rad(lat_deg)
    ) + np.cos(np.deg2rad(slat[:, None])) * np.cos(np.deg2rad(lat_deg)) * np.cos(
        np.deg2rad(slon[:, None] - lon_deg)
    )
    return np.rad2deg(np.arccos(cos_zenith)), slon, slat


def _solzen_effective(chi: NDArray[np.float64]) -> NDArray[np.float64]:
    chi0 = 86.23292796211615
    ee = _fexp(12.0 * (chi - chi0))
    f1 = 90.0 - 0.24 * _fexp(20.0 - 0.2 * chi)
    return np.nan_to_num((f1 * ee + chi) / (ee + 1.0))


def _foe(
    month: int,
    solzen_eff: NDArray[np.float64],
    lat_deg: NDArray[np.float64],
    f107: float,
) -> NDArray[np.float64]:
    seas = {1: -1, 2: -1, 11: -1, 12: -1, 5: 1, 6: 1, 7: 1, 8: 1}.get(month, 0)
    ee = _fexp(np.deg2rad(0.3 * lat_deg))
    seasp = seas * (ee - 1.0) / (ee + 1.0)
    return np.nan_to_num(
        np.sqrt(
            0.49
            + (1.112 - 0.019 * seasp) ** 2
            * np.sqrt(f107)
            * np.cos(np.deg2rad(solzen_eff)) ** 0.6
        )
    )


def _monthly_mean(
    year: int,
    month: int,
    ut: NDArray[np.float64],
    lon_deg: NDArray[np.float64],
    lat_deg: NDArray[np.float64],
    fof2_key: str,
) -> dict[str, dict[str, NDArray[np.float64]]]:
    """Monthly-mean parameters at IG12 = 0 and 100 (last axis)."""
    n_t, n_g = ut.size, lon_deg.size
    inc, modip, mag_dip_lat = _magnetic(
        _decimal_year(dt.datetime(year, month, 15)), lon_deg, lat_deg
    )

    coeff = _coefficients()
    D = {key: _diurnal_functions(_NJ[key], ut) for key in _NJ}
    G = {
        key: _global_functions(_QM[key], _NK[key], lon_deg, lat_deg, modip)
        for key in _QM
    }
    U = {
        "fof2": coeff[fof2_key][month - 1],
        "m3000": coeff["m3000"][month - 1],
        "es": coeff["es_median"][month - 1],
    }
    maps = {}
    for key in ("fof2", "m3000", "es"):
        maps[key] = np.stack(
            [D[key] @ U[key][:, :, isol] @ G[key] for isol in range(2)], axis=-1
        )
    foF2, M3000, foEs = maps["fof2"], maps["m3000"], maps["es"]

    solzen, slon, slat = _solar_zenith(year, month, ut, lon_deg, lat_deg)
    solzen_eff = _solzen_effective(solzen)
    r12_levels = np.array([_ig12_to_r12(ig) for ig in _IG12_LEVELS])
    f107_levels = _r12_to_f107(r12_levels)
    foE = np.stack([_foe(month, solzen_eff, lat_deg, f) for f in f107_levels], -1)
    solzen2 = np.repeat(solzen[:, :, None], 2, axis=-1)
    solzen_eff2 = np.repeat(solzen_eff[:, :, None], 2, axis=-1)

    # F1 layer (Bilitza et al. 2022, with a NeQuick-style transition to E).
    dip = np.broadcast_to(np.abs(mag_dip_lat)[None, :, None], (n_t, n_g, 2))
    R12 = np.broadcast_to(r12_levels, (n_t, n_g, 2))
    P_F1 = (0.5 + 0.5 * np.cos(np.deg2rad(solzen2))) ** 2.36
    n_exp = 0.093 + 0.0046 * dip - 0.000054 * dip**2 + 0.0003 * R12
    f_100 = 5.348 + 0.011 * dip - 0.00023 * dip**2
    f_0 = 4.35 + 0.0058 * dip - 0.00012 * dip**2
    f_s = f_0 + (f_100 - f_0) * R12 / 100.0
    cos_chi = np.cos(np.deg2rad(solzen2))
    foF1 = np.zeros((n_t, n_g, 2))
    lit = cos_chi > 0
    foF1[lit] = f_s[lit] * cos_chi[lit] ** n_exp[lit]
    # PyIRI divides by the maximum over the requested grid, which makes a
    # point's foF1 depend on its neighbors; the cap is that maximum whenever
    # any requested point has cos(chi) >= 2/3.
    weight_f1 = np.minimum(-10.0 + 30.0 * cos_chi, 10.0) / 10.0
    weight_f1[weight_f1 < 0.0] = np.nan
    weight_e = np.abs(weight_f1 - 1.0)
    foF1 = weight_f1 * foF1 + weight_e * foE

    NmF2, NmF1, NmE, NmEs = (_freq2den(f) for f in (foF2, foF1, foE, foEs))
    for nm in (NmF2, NmF1, NmE, NmEs):
        nm[nm <= 0] = 1.0

    # Layer heights: BSE-1979 hmF2 (Bilitza et al. 1979).
    modip2 = np.broadcast_to(modip[None, :, None], (n_t, n_g, 2))
    ratio = np.maximum(foF2 / foE, 1.7)
    DM = (0.00232 * R12 + 0.222) * (
        1.0 - R12 / 150.0 * np.exp(-((modip2 / 40.0) ** 2))
    ) / (ratio - (1.2 - 0.0116 * np.exp(R12 / 41.84))) + 0.096 * (R12 - 25.0) / 150.0
    hmF2 = 1490.0 / (M3000 + DM) - 176.0
    hmE = np.full((n_t, n_g, 2), 110.0)
    hmEs = np.full((n_t, n_g, 2), 100.0)

    # Thicknesses (NeQuick 2, with the printed guide's 0.01 factor).
    dNdHmx = 0.01 * _fexp(-3.467 + 1.714 * np.log(foF2) + 2.02 * np.log(M3000))
    B_F2_bot = 3.85e-12 * _freq2den(foF2) / dNdHmx
    k = 3.22 - 0.0538 * foF2 - 0.00664 * hmF2 + 0.113 * hmF2 / B_F2_bot + 0.00257 * R12
    x = (k * B_F2_bot - 150.0) / 100.0
    B_F2_top = (100.0 * x + 150.0) / (0.041163 * x**2 - 0.183981 * x + 1.424472)

    # hmF1: where the F2 bottomside Epstein layer falls to NmF1.
    b = 2.0 - 4.0 * NmF2 / NmF1
    disc = b**2 - 4.0
    root = np.zeros((n_t, n_g, 2))
    real = disc >= 0
    root[real] = (-b[real] - np.sqrt(disc[real])) / 2.0
    hmF1 = np.zeros((n_t, n_g, 2))
    pos = root > 0
    hmF1[pos] = B_F2_bot[pos] * np.log(root[pos]) + hmF2[pos]
    hmF1[hmF1 <= 110.0] = np.nan

    def _full(value):
        return np.full((n_t, n_g, 2), value)

    return {
        "F2": {
            "nm": NmF2,
            "fo": foF2,
            "m3000": M3000,
            "hm": hmF2,
            "b_top": B_F2_top,
            "b_bot": B_F2_bot,
        },
        "F1": {
            "nm": NmF1,
            "fo": foF1,
            "p": P_F1,
            "hm": hmF1,
            "b_bot": 0.5 * (hmF1 - hmE),
        },
        "E": {
            "nm": NmE,
            "fo": foE,
            "hm": hmE,
            "b_bot": _full(5.0),
            "b_top": _full(7.0),
            "solar_zenith": solzen2,
            "solar_zenith_effective": solzen_eff2,
        },
        "Es": {
            "nm": NmEs,
            "fo": foEs,
            "hm": hmEs,
            "b_bot": _full(1.0),
            "b_top": _full(1.0),
        },
        "sun": {"lon": slon, "lat": slat},
        "mag": {"inc": inc, "modip": modip, "mag_dip_lat": mag_dip_lat},
    }


def _bracketing_months(
    year: int, month: int, day: int
) -> tuple[dt.datetime, dt.datetime, float, float]:
    mid = dt.datetime(year, month, 15)
    if day >= 15:
        after = mid + dt.timedelta(days=30)
        before, after = mid, dt.datetime(after.year, after.month, 15)
    else:
        prior = mid - dt.timedelta(days=30)
        before, after = dt.datetime(prior.year, prior.month, 15), mid
    event = dt.datetime(year, month, day)
    span = (after - before).days
    return before, after, (after - event).days / span, (event - before).days / span


def _solar_interpolate(
    values: NDArray[np.float64], level: float, low: float, high: float
) -> NDArray[np.float64]:
    return values[..., 0] * (high - level) / (high - low) + values[..., 1] * (
        level - low
    ) / (high - low)


def pyiri_parameters(
    year: int,
    month: int,
    day: int,
    ut: ArrayLike,
    latitude: ArrayLike,
    longitude: ArrayLike,
    f107: float,
    fof2_coefficients: str = "ccir",
) -> PyIRIParameters:
    """
    Daily F2, F1, E and sporadic-E parameters from the PyIRI legacy model.

    Port of PyIRI 0.1.7's ``IRI_density_1day`` parameter path: monthly
    means for the two months bracketing the day, weighted by distance in
    days, then interpolated in solar activity (IG12 for F2, F1 and E; R12
    for Es) from the F10.7 given.

    Parameters
    ----------
    year, month, day : int
        Calendar date.
    ut : array_like
        Universal times in hours, in [0, 24], shape (n_times,).
    latitude, longitude : array_like
        Geodetic latitude and longitude in radians, shape (n_points,).
    f107 : float
        F10.7 solar flux in SFU. It sets the solar-activity level; the
        coefficient maps span IG12 0 to 100 and are extrapolated beyond.
    fof2_coefficients : {"ccir", "ursi"}, optional
        foF2 coefficient set: ``"ccir"`` (default) or ``"ursi"``.

    Returns
    -------
    PyIRIParameters
        Layer parameters with shape (n_times, n_points).

    Raises
    ------
    ValueError
        If the date is invalid, a UT lies outside [0, 24], latitude and
        longitude differ in size, or ``fof2_coefficients`` is unknown.

    Notes
    -----
    Every value except the magnetic terms reproduces PyIRI 0.1.7 to
    rounding once PyIRI is given pytcl's inclination (module docstring).

    Measured against IRI-2020 (iricore 1.9.0, single precision) at 60
    points -- latitudes -60 to 60 deg at longitude 0, 2, 8, 14 and 20 UT,
    15 June and 15 December 2020 at F10.7 150 and 15 June at F10.7 70,
    with IRI set to CCIR foF2, M(3000)F2-based hmF2, no storm model and
    the same solar indices -- the ratio of this model to IRI-2020 spans:

    ========  ======  ======  ======
    Value     Min     Median  Max
    ========  ======  ======  ======
    foF2      0.9997  1.0000  1.0008
    hmF2      0.960   0.994   1.020
    foE       0.958   1.137   1.99
    ========  ======  ======  ======

    The foF2 residual is IGRF-14 (used here) against IRI's IGRF-13, plus
    IRI's single precision; given IGRF-13 inclinations, PyIRI 0.1.7 and
    IRI-2020 agree on foF2 to four decimals at every point.

    foE differs at night by design: NeQuick's foE never drops below
    0.7 MHz, while IRI's night value follows solar activity (0.37 to
    0.51 MHz on that grid), and hmF2 inherits the difference through
    foF2/foE. Points outside that grid were not measured.

    The magnetic inclination is evaluated once per monthly mean, on the
    15th, with :func:`pytcl.magnetism.igrf` (about 0.15 ms per point).

    Examples
    --------
    >>> import numpy as np
    >>> p = pyiri_parameters(2020, 6, 15, [14.0], np.radians([30.0]),
    ...                      np.radians([0.0]), 150.0)
    >>> p.f2.fo.shape
    (1, 1)
    >>> bool(5.0 < p.f2.fo[0, 0] < 15.0)
    True
    """
    dt.datetime(year, month, day)  # ValueError on an invalid date
    ut = np.atleast_1d(np.asarray(ut, dtype=np.float64))
    lat_deg = np.degrees(np.atleast_1d(np.asarray(latitude, dtype=np.float64)))
    lon_deg = np.degrees(np.atleast_1d(np.asarray(longitude, dtype=np.float64)))
    if ut.ndim != 1 or np.any(ut < 0.0) or np.any(ut > 24.0):
        raise ValueError("ut must be a 1-D array of hours in [0, 24]")
    if lat_deg.ndim != 1 or lat_deg.shape != lon_deg.shape:
        raise ValueError("latitude and longitude must be 1-D and the same size")
    fof2_key = {"ccir": "fof2_ccir", "ursi": "fof2_ursi"}.get(fof2_coefficients)
    if fof2_key is None:
        raise ValueError(
            f"fof2_coefficients must be 'ccir' or 'ursi', not {fof2_coefficients!r}"
        )

    before, after, w1, w2 = _bracketing_months(year, month, day)
    m1 = _monthly_mean(before.year, before.month, ut, lon_deg, lat_deg, fof2_key)
    m2 = _monthly_mean(after.year, after.month, ut, lon_deg, lat_deg, fof2_key)
    daily = {
        group: {key: m1[group][key] * w1 + m2[group][key] * w2 for key in m1[group]}
        for group in m1
    }

    ig12 = _r12_to_ig12(_f107_to_r12(f107))
    r12 = _f107_to_r12(f107)
    layers = {}
    for group in ("F2", "F1", "E", "Es"):
        level, low, high = (r12, 10.0, 180.0) if group == "Es" else (ig12, 0.0, 100.0)
        layers[group] = {
            key: _solar_interpolate(value, level, low, high)
            for key, value in daily[group].items()
        }
        layers[group]["nm"] = _freq2den(layers[group]["fo"])
    for group in ("F2", "E", "Es"):
        nm = np.nan_to_num(layers[group]["nm"])
        nm[nm < 1e6] = 1e6
        layers[group]["nm"] = nm

    e = layers["E"]
    e["solar_zenith"] = np.radians(e["solar_zenith"])
    e["solar_zenith_effective"] = np.radians(e["solar_zenith_effective"])
    mag = daily["mag"]
    return PyIRIParameters(
        f2=F2Layer(**layers["F2"]),
        f1=F1Layer(**layers["F1"]),
        e=ELayer(**e),
        es=EsLayer(**layers["Es"]),
        subsolar_latitude=np.radians(daily["sun"]["lat"]),
        subsolar_longitude=np.radians(daily["sun"]["lon"]),
        inclination=np.radians(mag["inc"]),
        modip=np.radians(mag["modip"]),
        magnetic_dip_latitude=np.radians(mag["mag_dip_lat"]),
    )


def _epstein(amplitude, hm, thickness, alt):
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(thickness != 0, (alt - hm) / thickness, 30.0)
        e = _fexp(alpha)
        return np.where(alpha <= 25.0, amplitude * e / (1.0 + e) ** 2, 0.0)


def _epstein_topside(amplitude, hm, thickness, alt):
    r, g = 100.0, 0.125
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dh = alt - hm
        z = dh / (thickness * (1 + (r * g * dh / (r * thickness + g * dh))))
        e = _fexp(z)
        return np.where(
            e > 1e11,
            amplitude / e,
            np.where(e <= 1e11, amplitude * e / (e + 1) ** 2, 0.0),
        )


def _drops(alt, lower, upper):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            1.0 - ((alt - lower) / (upper - lower)) ** 4.0,
            1.0 - ((upper - alt) / (upper - lower)) ** 4.0,
        )


def pyiri_density(parameters: PyIRIParameters, altitude: ArrayLike) -> NDArray:
    """
    Electron density profile from PyIRI legacy layer parameters.

    Port of PyIRI 0.1.7's ``EDP_builder``: Epstein layers for the F2
    topside and bottomside, F1 and E, joined across the E-F1 (or E-F2)
    valley by quartic drop weights. Sporadic E is not part of the profile.

    Parameters
    ----------
    parameters : PyIRIParameters
        Output of :func:`pyiri_parameters`, shape (n_times, n_points).
    altitude : array_like
        Altitudes in km, shape (n_altitudes,).

    Returns
    -------
    density : ndarray
        Electron density in m^-3, shape (n_times, n_altitudes, n_points),
        floored at 1 m^-3.

    Raises
    ------
    ValueError
        If ``altitude`` is not 1-D.

    Examples
    --------
    >>> import numpy as np
    >>> p = pyiri_parameters(2020, 6, 15, [14.0], np.radians([30.0]),
    ...                      np.radians([0.0]), 150.0)
    >>> ne = pyiri_density(p, [100.0, 300.0, 1000.0])
    >>> ne.shape
    (1, 3, 1)
    >>> bool(ne[0, 1, 0] > max(ne[0, 0, 0], ne[0, 2, 0]))
    True
    """
    alt = np.atleast_1d(np.asarray(altitude, dtype=np.float64))
    if alt.ndim != 1:
        raise ValueError("altitude must be 1-D")
    alt = alt[:, None, None]
    f2, f1, e = parameters.f2, parameters.f1, parameters.e
    b_f1_bot = np.where(f1.b_bot <= 0, 10.0, f1.b_bot)
    b_f2_top = np.where(f2.b_top <= 0, 30.0, f2.b_top)
    a_f2, a_f1, a_e = 4.0 * f2.nm, 4.0 * f1.nm, 4.0 * e.nm

    dens_f2 = np.where(alt >= f2.hm, _epstein_topside(a_f2, f2.hm, b_f2_top, alt), 0)
    dens_e = np.where(alt <= e.hm, _epstein(a_e, e.hm, e.b_bot, alt), 0.0)

    f1_present = np.isfinite(f1.nm) & np.isfinite(b_f1_bot) & np.isfinite(f1.hm)
    f2_bottom = _epstein(a_f2, f2.hm, f2.b_bot, alt)
    dens_f2 = np.where(f1_present & (alt < f2.hm) & (alt >= f1.hm), f2_bottom, dens_f2)

    e_top = _epstein(a_e, e.hm, e.b_top, alt)
    valley = (alt > e.hm) & (alt < f1.hm)
    drop_e, drop_f1 = _drops(alt, e.hm, f1.hm)
    dens_e = np.where(valley, e_top * drop_e, dens_e)
    dens_f1 = np.where(valley, _epstein(a_f1, f1.hm, b_f1_bot, alt) * drop_f1, 0.0)

    f1_absent = np.isnan(f1.nm) | np.isnan(f1.hm) | np.isnan(b_f1_bot)
    valley = f1_absent & (alt < f2.hm) & (alt > e.hm)
    drop_e, drop_f2 = _drops(alt, e.hm, f2.hm)
    dens_e = np.where(valley, e_top * drop_e, dens_e)
    dens_f2 = np.where(valley, f2_bottom * drop_f2, dens_f2)

    density = dens_f2 + dens_f1 + dens_e
    density = np.where(density <= 1, 1.0, density)
    return np.moveaxis(density, 0, 1)


def pyiri_vtec(
    density: ArrayLike,
    altitude: ArrayLike,
    min_altitude: float | None = None,
    max_altitude: float | None = None,
) -> NDArray:
    """
    Vertical total electron content of a PyIRI density profile.

    Port of PyIRI 0.1.7's ``edp_to_vtec``: a rectangle-rule sum in which
    each density sample covers the distance up to the next altitude (the
    last sample reuses the final spacing).

    Parameters
    ----------
    density : array_like
        Electron density in m^-3, shape (n_times, n_altitudes, n_points),
        as returned by :func:`pyiri_density`.
    altitude : array_like
        Strictly increasing altitudes in km, shape (n_altitudes,), at
        least two.
    min_altitude, max_altitude : float, optional
        Inclusive altitude limits in km of the samples summed. They only
        narrow the grid; the default is the whole grid.

    Returns
    -------
    vtec : ndarray
        Vertical TEC in TECU (1e16 m^-2), shape (n_times, n_points).

    Raises
    ------
    ValueError
        If ``altitude`` is not strictly increasing with at least two
        values, does not match ``density``, or no altitude lies within
        the limits.

    Notes
    -----
    Over 60-2000 km at the 60 points of :func:`pyiri_parameters`'s
    IRI-2020 comparison, with IRI's density summed by the same rule, the
    ratio of this model's vTEC to IRI-2020's spans 0.614 (min), 0.694
    (median) and 0.796 (max). foF2 agrees to 0.1% there, so the
    difference is the profile shape: PyIRI's Epstein layers are its own,
    not IRI's profile functions. Points outside that grid were not
    measured.

    Examples
    --------
    >>> import numpy as np
    >>> p = pyiri_parameters(2020, 6, 15, [14.0], np.radians([30.0]),
    ...                      np.radians([0.0]), 150.0)
    >>> alt = np.arange(60.0, 2001.0, 2.0)
    >>> tec = pyiri_vtec(pyiri_density(p, alt), alt)
    >>> tec.shape
    (1, 1)
    >>> bool(10.0 < tec[0, 0] < 100.0)
    True
    """
    density = np.asarray(density, dtype=np.float64)
    alt = np.asarray(altitude, dtype=np.float64)
    if alt.ndim != 1 or alt.size < 2 or np.any(np.diff(alt) <= 0):
        raise ValueError("altitude must be 1-D, strictly increasing, at least 2 long")
    if density.ndim != 3 or density.shape[1] != alt.size:
        raise ValueError("density must have shape (n_times, altitude.size, n_points)")
    low = -np.inf if min_altitude is None else min_altitude
    high = np.inf if max_altitude is None else max_altitude
    mask = (alt >= low) & (alt <= high)
    if not mask.any():
        raise ValueError("no altitude lies within [min_altitude, max_altitude]")
    width = np.diff(alt) * 1000.0
    width = np.append(width, width[-1])
    return (density[:, mask, :] * width[mask][None, :, None]).sum(axis=1) * 1.0e-16
