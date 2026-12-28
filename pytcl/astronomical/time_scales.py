"""
Relativistic and sidereal time scales.

The astronomical time-scale chains as two-part Julian dates: UTC, TAI,
TT and GPS time, barycentric and geocentric dynamical/coordinate time
(TDB, TCB, TCG), Besselian and Julian epochs, and Greenwich/local
sidereal time. :mod:`pytcl.astronomical.time_systems` keeps a
single-float, calendar-input API of its own for UTC, TAI, TT and GPS.

The MATLAB TCL implements these as MEX stubs over the IAU SOFA
library; this module uses **pyerfa** (ERFA is the liberated SOFA with
identical algorithms, shipped with astropy in the ``astronomy``
extra), so the numerical core is the same code the MATLAB functions
call [1]_. Times follow the SOFA two-part Julian date convention
``(jd1, jd2)`` for full double precision, exactly as the MATLAB
signatures do.

References
----------
.. [1] IAU SOFA Board, "SOFA Time Scale and Calendar Tools,"
   Software version 18, Document revision 1.63, 2021.
"""

from typing import Optional, Tuple

from pytcl.core.exceptions import DependencyError


def _erfa():
    try:
        import erfa

        return erfa
    except ImportError as e:  # pragma: no cover - exercised without the extra
        raise DependencyError(
            "pytcl.astronomical.time_scales requires pyerfa (installed with "
            'the astropy dependency: pip install "nrl-tracker[astronomy]")'
        ) from e


def _ut1_day_fraction(jd1: float, jd2: float, delta_t_ut1: float) -> float:
    """UT1 as a fraction of the day from midnight, from a TT date in any split.

    A Julian date counts from noon, hence the 0.5. Each part is reduced on
    its own, so no digits of the fraction are lost to the large part.
    """
    return ((jd1 - 0.5) % 1.0 + jd2 % 1.0 - delta_t_ut1 / 86400.0) % 1.0


def tt2tdb(
    jd1: float,
    jd2: float,
    delta_t_ut1: float = 0.0,
    clock_loc: Optional[Tuple[float, float, float]] = None,
) -> Tuple[float, float]:
    """
    Convert terrestrial time (TT) to barycentric dynamical time (TDB).

    Uses the Fairhead & Bretagnon 1990 series (SOFA ``iauDtdb``) for
    the periodic difference, including the topocentric terms when a
    clock location is supplied -- the same computation the MATLAB
    ``TT2TDB`` MEX performs.

    Parameters
    ----------
    jd1, jd2 : float
        TT as a two-part Julian date.
    delta_t_ut1 : float, optional
        TT-UT1 in seconds, used for the topocentric terms' Earth
        rotation angle. Irrelevant (default 0) for a geocentric clock.
    clock_loc : tuple of (east_longitude_rad, u_km, v_km), optional
        Clock site: east longitude in radians, distance from the
        Earth's rotation axis in kilometers, and distance north of the
        equatorial plane in kilometers. None (default) evaluates the
        geocentric series only, as the MATLAB default does. MATLAB takes
        a TIRS position in meters instead:
        ``(atan2(y, x), hypot(x, y) / 1000, z / 1000)`` converts it.

    Returns
    -------
    jd1, jd2 : float
        TDB as a two-part Julian date.

    Examples
    --------
    >>> tdb1, tdb2 = tt2tdb(2453750.5, 0.892482639)
    >>> round((tdb1 - 2453750.5) + (tdb2 - 0.892482639), 12)  # within +/-1.7 ms
    4.311e-09

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2TDB``. The topocentric terms take
    UT1 as a fraction of the day from midnight, as SOFA's ``iauDtdb``
    defines it, for any split of the date. MATLAB takes the fraction of
    the Julian date, which counts from noon, so with a clock location its
    value differs by up to about 4 microseconds (#321); without one the
    two agree to 4e-14 s.
    """
    erfa = _erfa()
    if clock_loc is None:
        elong, u, v = 0.0, 0.0, 0.0
    else:
        elong, u, v = clock_loc
    ut = _ut1_day_fraction(jd1, jd2, delta_t_ut1)
    dtr = erfa.dtdb(jd1, jd2, ut, elong, u, v)
    j1, j2 = erfa.tttdb(jd1, jd2, dtr)
    return float(j1), float(j2)


def tdb2tt(
    jd1: float,
    jd2: float,
    delta_t_ut1: float = 0.0,
    clock_loc: Optional[Tuple[float, float, float]] = None,
) -> Tuple[float, float]:
    """
    Convert barycentric dynamical time (TDB) to terrestrial time (TT).

    Parameters
    ----------
    jd1, jd2 : float
        TDB as a two-part Julian date.
    delta_t_ut1, clock_loc
        As in :func:`tt2tdb`.

    Returns
    -------
    jd1, jd2 : float
        TT as a two-part Julian date.

    Examples
    --------
    >>> tt = tdb2tt(*tt2tdb(2453750.5, 0.892482639))
    >>> round(tt[0] - 2453750.5 + tt[1] - 0.892482639, 14)
    0.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``TDB2TT``. The TDB-TT difference is
    evaluated at the given epoch (the sub-2-millisecond difference in
    the evaluation epoch is far below the series' own accuracy), as in
    SOFA's own usage. UT1 for the topocentric terms counts from midnight,
    where MATLAB's counts from noon, as described in :func:`tt2tdb`.
    """
    erfa = _erfa()
    if clock_loc is None:
        elong, u, v = 0.0, 0.0, 0.0
    else:
        elong, u, v = clock_loc
    ut = _ut1_day_fraction(jd1, jd2, delta_t_ut1)
    dtr = erfa.dtdb(jd1, jd2, ut, elong, u, v)
    j1, j2 = erfa.tdbtt(jd1, jd2, dtr)
    return float(j1), float(j2)


def tt2tcg(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert terrestrial time (TT) to geocentric coordinate time (TCG).

    Parameters
    ----------
    jd1, jd2 : float
        TT as a two-part Julian date.

    Returns
    -------
    jd1, jd2 : float
        TCG as a two-part Julian date.

    Examples
    --------
    >>> tcg = tt2tcg(2453750.5, 0.892482639)
    >>> bool(tcg[1] > 0.892482639)  # TCG runs ahead of TT
    True

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2TCG`` (SOFA ``iauTttcg``).
    """
    j1, j2 = _erfa().tttcg(jd1, jd2)
    return float(j1), float(j2)


def tcg2tt(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert geocentric coordinate time (TCG) to terrestrial time (TT).

    Parameters
    ----------
    jd1, jd2 : float
        TCG as a two-part Julian date.

    Returns
    -------
    jd1, jd2 : float
        TT as a two-part Julian date.

    Examples
    --------
    >>> tt = tcg2tt(*tt2tcg(2453750.5, 0.892482639))
    >>> round(tt[0] - 2453750.5 + tt[1] - 0.892482639, 14)
    0.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``TCG2TT`` (SOFA ``iauTcgtt``).
    """
    j1, j2 = _erfa().tcgtt(jd1, jd2)
    return float(j1), float(j2)


def tdb2tcb(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert barycentric dynamical time (TDB) to barycentric coordinate
    time (TCB).

    Parameters
    ----------
    jd1, jd2 : float
        TDB as a two-part Julian date.

    Returns
    -------
    jd1, jd2 : float
        TCB as a two-part Julian date.

    Examples
    --------
    >>> tcb = tdb2tcb(2453750.5, 0.892482639)
    >>> bool(tcb[1] > 0.892482639)  # TCB runs ahead of TDB
    True

    Notes
    -----
    Counterpart of the MATLAB TCL ``TDB2TCB`` (SOFA ``iauTdbtcb``).
    """
    j1, j2 = _erfa().tdbtcb(jd1, jd2)
    return float(j1), float(j2)


def tcb2tdb(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert barycentric coordinate time (TCB) to barycentric dynamical
    time (TDB).

    Parameters
    ----------
    jd1, jd2 : float
        TCB as a two-part Julian date.

    Returns
    -------
    jd1, jd2 : float
        TDB as a two-part Julian date.

    Examples
    --------
    >>> tdb = tcb2tdb(*tdb2tcb(2453750.5, 0.892482639))
    >>> round(tdb[0] - 2453750.5 + tdb[1] - 0.892482639, 14)
    0.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``TCB2TDB`` (SOFA ``iauTcbtdb``).
    """
    j1, j2 = _erfa().tcbtdb(jd1, jd2)
    return float(j1), float(j2)


def tdb2besselian_epoch(jd1: float, jd2: float) -> float:
    """
    Convert a TDB Julian date to a Besselian epoch.

    Parameters
    ----------
    jd1, jd2 : float
        TDB as a two-part Julian date.

    Returns
    -------
    epoch : float
        Besselian epoch (e.g. 1950.0).

    Examples
    --------
    >>> round(tdb2besselian_epoch(2433282.42345905, 0.0), 6)  # B1950.0
    1950.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``TDB2BesselEpoch`` (SOFA
    ``iauEpb``).
    """
    return float(_erfa().epb(jd1, jd2))


def besselian_epoch2tdb(epoch: float) -> Tuple[float, float]:
    """
    Convert a Besselian epoch to a TDB Julian date.

    Parameters
    ----------
    epoch : float
        Besselian epoch (e.g. 1950.0).

    Returns
    -------
    jd1, jd2 : float
        TDB as a two-part Julian date.

    Examples
    --------
    >>> round(tdb2besselian_epoch(*besselian_epoch2tdb(1975.25)), 9)
    1975.25

    Notes
    -----
    Counterpart of the MATLAB TCL ``BesselEpoch2TDB`` (SOFA
    ``iauEpb2jd``).
    """
    j1, j2 = _erfa().epb2jd(epoch)
    return float(j1), float(j2)


def jul_date2jul_epoch(jd1: float, jd2: float) -> float:
    """
    Convert a Julian date to a Julian epoch.

    Parameters
    ----------
    jd1, jd2 : float
        Two-part Julian date (any uniform time scale).

    Returns
    -------
    epoch : float
        Julian epoch (e.g. 2000.0).

    Examples
    --------
    >>> jul_date2jul_epoch(2451545.0, 0.0)  # J2000.0 by definition
    2000.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``JulDate2JulEpoch`` (SOFA
    ``iauEpj``).
    """
    return float(_erfa().epj(jd1, jd2))


def jul_epoch2jul_date(epoch: float) -> Tuple[float, float]:
    """
    Convert a Julian epoch to a Julian date.

    Parameters
    ----------
    epoch : float
        Julian epoch (e.g. 2000.0).

    Returns
    -------
    jd1, jd2 : float
        Two-part Julian date.

    Examples
    --------
    >>> sum(jul_epoch2jul_date(2000.0))
    2451545.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``JulEpoch2JulDate`` (SOFA
    ``iauEpj2jd``).
    """
    j1, j2 = _erfa().epj2jd(epoch)
    return float(j1), float(j2)


def tt2gmst(jd1: float, jd2: float, delta_t_ut1: float = 0.0) -> float:
    """
    Greenwich mean sidereal time (IAU 2006) from TT.

    Parameters
    ----------
    jd1, jd2 : float
        TT as a two-part Julian date.
    delta_t_ut1 : float, optional
        TT-UT1 in seconds (default 0), used to form the UT1 argument.

    Returns
    -------
    gmst : float
        Greenwich mean sidereal time in radians, [0, 2*pi).

    Examples
    --------
    >>> g = tt2gmst(2453750.5, 0.892482639)
    >>> bool(0.0 <= g < 6.2831854)
    True

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2GMST`` (SOFA ``iauGmst06``),
    bit-identical to it over 1962-2050 when ``delta_t_ut1`` is given.
    MATLAB fills an omitted ``deltaT`` from ``getEOP``; this defaults
    ``delta_t_ut1`` to 0 (UT1 = TT), which for current dates is about 69 s
    of UT1, roughly 0.3 degree of sidereal angle, off a bare MATLAB call.
    MATLAB's ``version`` argument (1982, 2000) is not ported; this is its
    default, 2006. The
    module-level :func:`pytcl.astronomical.reference_frames.gmst_iau82`
    remains the older IAU 1982 model.
    """
    erfa = _erfa()
    ut1_1, ut1_2 = erfa.ttut1(jd1, jd2, delta_t_ut1)
    return float(erfa.gmst06(ut1_1, ut1_2, jd1, jd2))


def tt2gast(jd1: float, jd2: float, delta_t_ut1: float = 0.0) -> float:
    """
    Greenwich apparent sidereal time (IAU 2006/2000A) from TT.

    Parameters
    ----------
    jd1, jd2 : float
        TT as a two-part Julian date.
    delta_t_ut1 : float, optional
        TT-UT1 in seconds (default 0).

    Returns
    -------
    gast : float
        Greenwich apparent sidereal time in radians, [0, 2*pi).

    Examples
    --------
    >>> import math
    >>> g = tt2gast(2453750.5, 0.892482639)
    >>> m = tt2gmst(2453750.5, 0.892482639)
    >>> bool(abs(g - m) < 2e-4)  # the equation of the origins is small
    True

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2GAST`` (SOFA ``iauGst06a``),
    bit-identical to it over 1962-2050 when ``delta_t_ut1`` is given.
    MATLAB fills an omitted ``deltaT`` from ``getEOP``; this defaults
    ``delta_t_ut1`` to 0 (UT1 = TT), which for current dates is about 69 s
    of UT1, roughly 0.3 degree of sidereal angle, off a bare MATLAB call.
    MATLAB's ``version`` argument (1982, 2000) is not ported; this is its
    default, 2006.
    """
    erfa = _erfa()
    ut1_1, ut1_2 = erfa.ttut1(jd1, jd2, delta_t_ut1)
    return float(erfa.gst06a(ut1_1, ut1_2, jd1, jd2))


def tt2lmst(
    jd1: float, jd2: float, east_longitude: float, delta_t_ut1: float = 0.0
) -> float:
    """
    Local mean sidereal time from TT.

    Parameters
    ----------
    jd1, jd2 : float
        TT as a two-part Julian date.
    east_longitude : float
        Observer's east longitude in radians.
    delta_t_ut1 : float, optional
        TT-UT1 in seconds (default 0).

    Returns
    -------
    lmst : float
        Local mean sidereal time in radians, [0, 2*pi).

    Examples
    --------
    >>> import math
    >>> g = tt2gmst(2453750.5, 0.892482639)
    >>> loc = tt2lmst(2453750.5, 0.892482639, math.pi / 4)
    >>> round((loc - g) % (2 * math.pi), 10) == round(math.pi / 4, 10)
    True

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2LMST``: GMST plus the east
    longitude, wrapped to [0, 2*pi) (MATLAB wraps to [-pi, pi)). MATLAB
    takes ``rObsITRS`` and rotates it by polar motion; this takes the
    longitude directly, so polar motion is ignored. That shifts the result
    by up to 3e-6 rad for xp, yp of 2e-6 rad, and by under 1e-10 rad when
    they are zero (MATLAB's TIO locator term). That holds when
    ``delta_t_ut1`` is given; MATLAB fills an omitted ``deltaT`` and
    ``xpyp`` from ``getEOP``, while this defaults ``delta_t_ut1`` to 0
    (about 69 s of UT1, roughly 0.3 degree, for current dates).
    """
    erfa = _erfa()
    return float(erfa.anp(tt2gmst(jd1, jd2, delta_t_ut1) + east_longitude))


def tt2last(
    jd1: float, jd2: float, east_longitude: float, delta_t_ut1: float = 0.0
) -> float:
    """
    Local apparent sidereal time from TT.

    Parameters
    ----------
    jd1, jd2 : float
        TT as a two-part Julian date.
    east_longitude : float
        Observer's east longitude in radians.
    delta_t_ut1 : float, optional
        TT-UT1 in seconds (default 0).

    Returns
    -------
    last : float
        Local apparent sidereal time in radians, [0, 2*pi).

    Examples
    --------
    >>> import math
    >>> g = tt2gast(2453750.5, 0.892482639)
    >>> loc = tt2last(2453750.5, 0.892482639, -math.pi / 3)
    >>> round((loc - g) % (2 * math.pi), 10) == round(2 * math.pi - math.pi / 3, 10)
    True

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2LAST``: GAST plus the east
    longitude, wrapped to [0, 2*pi) (MATLAB wraps to [-pi, pi)). MATLAB
    takes ``rObsITRS`` and rotates it by polar motion; this takes the
    longitude directly, so polar motion is ignored. That shifts the result
    by up to 3e-6 rad for xp, yp of 2e-6 rad, and by under 1e-10 rad when
    they are zero (MATLAB's TIO locator term). That holds when
    ``delta_t_ut1`` is given; MATLAB fills an omitted ``deltaT`` and
    ``xpyp`` from ``getEOP``, while this defaults ``delta_t_ut1`` to 0
    (about 69 s of UT1, roughly 0.3 degree, for current dates).
    """
    erfa = _erfa()
    return float(erfa.anp(tt2gast(jd1, jd2, delta_t_ut1) + east_longitude))


# GPS time runs a constant 19 s behind TAI.
_GPS_TAI_DAYS = 19.0 / 86400.0


def _two_part(j1, j2) -> Tuple[float, float]:
    return float(j1), float(j2)


def utc2tai(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert UTC, as a two-part quasi-Julian date, to TAI.

    UTC is SOFA's quasi-Julian date: a day containing a leap second is
    86401 (or 86399) SI seconds long, so ``jd2`` runs from 0 to 1 over
    that day. Before 1972 the offset includes the drift ("rubber
    seconds") of SOFA's table.

    Parameters
    ----------
    jd1, jd2 : float
        UTC as a two-part quasi-Julian date.

    Returns
    -------
    jd1, jd2 : float
        TAI as a two-part Julian date.

    Warns
    -----
    erfa.ErfaWarning
        For a dubious year (before 1960 or past the leap-second table's
        horizon), as the MATLAB function warns.

    Examples
    --------
    >>> tai = utc2tai(2457754.5, 0.0)  # 2017-01-01T00:00:00 UTC
    >>> round((tai[0] - 2457754.5 + tai[1]) * 86400.0, 6)
    37.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``UTC2TAI`` (SOFA ``iauUtctai``).
    """
    return _two_part(*_erfa().utctai(jd1, jd2))


def tai2utc(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert TAI, as a two-part Julian date, to UTC.

    Parameters
    ----------
    jd1, jd2 : float
        TAI as a two-part Julian date.

    Returns
    -------
    jd1, jd2 : float
        UTC as a two-part quasi-Julian date (see :func:`utc2tai`).

    Warns
    -----
    erfa.ErfaWarning
        For a dubious year, as the MATLAB function warns.

    Examples
    --------
    >>> utc = tai2utc(*utc2tai(2457754.5, 0.25))
    >>> round(utc[0] - 2457754.5 + utc[1], 12)
    0.25

    Notes
    -----
    Counterpart of the MATLAB TCL ``TAI2UTC`` (SOFA ``iauTaiutc``).
    """
    return _two_part(*_erfa().taiutc(jd1, jd2))


def tai2tt(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert TAI to TT (TT = TAI + 32.184 s), as two-part Julian dates.

    Examples
    --------
    >>> tt = tai2tt(2451545.0, 0.0)
    >>> round(tt[1] * 86400.0, 9)
    32.184

    Notes
    -----
    Counterpart of the MATLAB TCL ``TAI2TT`` (SOFA ``iauTaitt``).
    """
    return _two_part(*_erfa().taitt(jd1, jd2))


def tt2tai(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert TT to TAI (TAI = TT - 32.184 s), as two-part Julian dates.

    Examples
    --------
    >>> tai = tt2tai(2451545.0, 0.0)
    >>> round(tai[1] * 86400.0, 9)
    -32.184

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2TAI`` (SOFA ``iauTttai``).
    """
    return _two_part(*_erfa().tttai(jd1, jd2))


def utc2tt(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert UTC (two-part quasi-Julian date) to TT, through TAI.

    Examples
    --------
    >>> tt = utc2tt(2457754.5, 0.0)
    >>> round((tt[0] - 2457754.5 + tt[1]) * 86400.0, 6)
    69.184

    Notes
    -----
    Counterpart of the MATLAB TCL ``UTC2TT``.
    """
    return tai2tt(*utc2tai(jd1, jd2))


def tt2utc(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert TT to UTC (two-part quasi-Julian date), through TAI.

    Examples
    --------
    >>> utc = tt2utc(*utc2tt(2457754.5, 0.25))
    >>> round(utc[0] - 2457754.5 + utc[1], 12)
    0.25

    Notes
    -----
    Counterpart of the MATLAB TCL ``TT2UTC``.
    """
    return tai2utc(*tt2tai(jd1, jd2))


def gps2tai(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert GPS time to TAI (TAI = GPS + 19 s), as two-part Julian dates.

    The offset is added to the smaller of the two parts, as in MATLAB.

    Examples
    --------
    >>> tai = gps2tai(2451545.0, 0.0)
    >>> round(tai[1] * 86400.0, 9)
    19.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``GPS2TAI``.
    """
    if jd1 < jd2:
        return float(jd1 + _GPS_TAI_DAYS), float(jd2)
    return float(jd1), float(jd2 + _GPS_TAI_DAYS)


def tai2gps(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert TAI to GPS time (GPS = TAI - 19 s), as two-part Julian dates.

    The offset is subtracted from the smaller of the two parts, as in
    MATLAB.

    Examples
    --------
    >>> gps = tai2gps(2451545.0, 0.0)
    >>> round(gps[1] * 86400.0, 9)
    -19.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``TAI2GPS``.
    """
    if jd1 < jd2:
        return float(jd1 - _GPS_TAI_DAYS), float(jd2)
    return float(jd1), float(jd2 - _GPS_TAI_DAYS)


def gps2utc(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert GPS time to UTC (two-part quasi-Julian date), through TAI.

    Examples
    --------
    >>> utc = gps2utc(*utc2gps(2457754.5, 0.25))
    >>> round(utc[0] - 2457754.5 + utc[1], 12)
    0.25

    Notes
    -----
    Counterpart of the MATLAB TCL ``GPS2UTC``.
    """
    return tai2utc(*gps2tai(jd1, jd2))


def utc2gps(jd1: float, jd2: float) -> Tuple[float, float]:
    """
    Convert UTC (two-part quasi-Julian date) to GPS time, through TAI.

    Examples
    --------
    >>> gps = utc2gps(2457754.5, 0.0)  # GPS - UTC = 18 s in 2017
    >>> round((gps[0] - 2457754.5 + gps[1]) * 86400.0, 6)
    18.0

    Notes
    -----
    Counterpart of the MATLAB TCL ``UTC2GPS``.
    """
    return tai2gps(*utc2tai(jd1, jd2))


def cal2utc(
    year: int, month: int, day: int, hour: int, minute: int, second: float
) -> Tuple[float, float]:
    """
    Convert a Gregorian calendar date and time in UTC to a two-part UTC
    quasi-Julian date.

    ``second`` may reach 60.x on a day with a leap second.

    Parameters
    ----------
    year, month, day, hour, minute : int
        Calendar date and time; non-integers are truncated, as MATLAB
        casts them.
    second : float

    Returns
    -------
    jd1, jd2 : float
        UTC as a two-part quasi-Julian date.

    Warns
    -----
    erfa.ErfaWarning
        For a dubious year or a time past the end of the day, as the
        MATLAB function warns.

    Raises
    ------
    erfa.ErfaError
        For a bad year, month, day, hour, minute or second, where MATLAB
        raises.

    Examples
    --------
    >>> jd1, jd2 = cal2utc(2016, 12, 31, 23, 59, 60.5)  # inside the leap second
    >>> round(jd1 + jd2 - 2457753.5, 9)
    0.999994213

    Notes
    -----
    Counterpart of the MATLAB TCL ``Cal2UTC`` (SOFA ``iauDtf2d`` with
    scale ``"UTC"``).
    """
    return _two_part(
        *_erfa().dtf2d(
            "UTC", int(year), int(month), int(day), int(hour), int(minute), second
        )
    )


__all__ = [
    "besselian_epoch2tdb",
    "cal2utc",
    "gps2tai",
    "gps2utc",
    "jul_date2jul_epoch",
    "jul_epoch2jul_date",
    "tai2gps",
    "tai2tt",
    "tai2utc",
    "tcb2tdb",
    "tcg2tt",
    "tdb2besselian_epoch",
    "tdb2tcb",
    "tdb2tt",
    "tt2gast",
    "tt2gmst",
    "tt2last",
    "tt2lmst",
    "tt2tai",
    "tt2tcg",
    "tt2tdb",
    "tt2utc",
    "utc2gps",
    "utc2tai",
    "utc2tt",
]
