"""
Earth Gravitational Models (EGM96 and EGM2008).

This module provides support for high-degree Earth gravitational models
including EGM96 (degree 360) and EGM2008 (degree 2190). These models
represent the Earth's gravitational field using spherical harmonic
coefficients.

The models support:
- Geoid height computation
- Gravity disturbance/anomaly calculation
- Deflection of the vertical

References
----------
- Lemoine, F.G., et al. "The Development of the Joint NASA GSFC and
  NIMA Geopotential Model EGM96." NASA Technical Paper, 1998.
- Pavlis, N.K., et al. "The development and evaluation of the Earth
  Gravitational Model 2008 (EGM2008)." JGR 117.B4 (2012).
- National Geospatial-Intelligence Agency. "EGM2008 Model Coefficients."
  https://earth-info.nga.mil/
"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pytcl.coordinate_systems import geodetic2ecef
from pytcl.core.array_utils import make_readonly
from pytcl.core.paths import get_data_dir
from pytcl.diagnostics import logger as _diag_logger

from .models import (
    WGS84,
)

# Module logger
_logger = logging.getLogger("pytcl.gravity.egm")


class EGMCoefficients(NamedTuple):
    """Earth Gravitational Model coefficients.

    Parameters
    ----------
    C : ndarray
        Cosine coefficients (fully normalized), shape (n_max+1, n_max+1).
    S : ndarray
        Sine coefficients (fully normalized), shape (n_max+1, n_max+1).
    GM : float
        Gravitational parameter in m^3/s^2.
    R : float
        Reference radius in meters.
    n_max : int
        Maximum degree of the model.
    model_name : str
        Model name ("EGM96" or "EGM2008").
    """

    C: NDArray[np.floating]
    S: NDArray[np.floating]
    GM: float
    R: float
    n_max: int
    model_name: str


class GeoidResult(NamedTuple):
    """Geoid height computation result.

    Parameters
    ----------
    height : float
        Geoid height above reference ellipsoid in meters.
    lat : float
        Latitude in radians.
    lon : float
        Longitude in radians.
    model : str
        Model name used.
    """

    height: float
    lat: float
    lon: float
    model: str


class GravityDisturbance(NamedTuple):
    """Gravity disturbance at a point.

    Attributes
    ----------
    delta_g_east : float
        East component of the disturbance vector ``g - gamma`` (the gradient
        of the disturbing potential T) in the local geodetic frame, m/s^2.
    delta_g_north : float
        North component of ``g - gamma``, m/s^2.
    delta_g_up : float
        Up component of ``g - gamma`` (along the ellipsoid normal), m/s^2.
    delta_g : float
        The scalar gravity disturbance ``|g| - |gamma|`` at the point, m/s^2.
    """

    delta_g_east: float
    delta_g_north: float
    delta_g_up: float
    delta_g: float


# Model parameters
EGM_PARAMETERS: Dict[str, Dict[str, float]] = {
    "EGM96": {
        "GM": 3.986004415e14,  # m^3/s^2
        "R": 6378136.3,  # m (reference radius)
        "n_max_full": 360,
    },
    "EGM2008": {
        "GM": 3.986004415e14,  # m^3/s^2
        "R": 6378136.3,  # m (reference radius)
        "n_max_full": 2190,
    },
}


def _parse_coefficient(token: str) -> float:
    """Parse a coefficient value, accepting Fortran D-exponent notation.

    NGA EGM coefficient files use Fortran double-precision notation
    (e.g., ``-0.484165143790815D-03``), which ``float()`` rejects.
    """
    return float(token.replace("D", "E").replace("d", "e"))


def parse_egm_file(
    filepath: Path,
    n_max: Optional[int] = None,
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Parse an EGM coefficient file in NGA format.

    The file format is:
        n m C_nm S_nm [sigma_C sigma_S]

    where n is degree, m is order, C_nm and S_nm are the normalized
    coefficients, and sigma values are optional uncertainties.
    Coefficient values may use Fortran D exponents (e.g. ``1.0D-06``).

    Parameters
    ----------
    filepath : Path
        Path to the coefficient file.
    n_max : int, optional
        Maximum degree to load. If None, loads all coefficients.

    Returns
    -------
    C : ndarray
        Cosine coefficients, shape (n_max+1, n_max+1).
    S : ndarray
        Sine coefficients, shape (n_max+1, n_max+1).
    """
    # First pass: determine maximum degree in file
    max_n_in_file = 0
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                try:
                    n = int(parts[0])
                except ValueError:
                    continue  # Header or comment line
                max_n_in_file = max(max_n_in_file, n)

    # Determine actual n_max to use
    if n_max is None:
        actual_n_max = max_n_in_file
    else:
        actual_n_max = min(n_max, max_n_in_file)

    # Initialize coefficient arrays
    C = np.zeros((actual_n_max + 1, actual_n_max + 1))
    S = np.zeros((actual_n_max + 1, actual_n_max + 1))

    # C[0,0] = 1 by convention (central term)
    C[0, 0] = 1.0

    # Second pass: read coefficients
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 4:
                continue

            try:
                n = int(parts[0])
                m = int(parts[1])
            except ValueError:
                continue  # Header or comment line

            if n > actual_n_max:
                continue
            if m > n:
                continue

            try:
                C[n, m] = _parse_coefficient(parts[2])
                S[n, m] = _parse_coefficient(parts[3])
            except (ValueError, IndexError):
                continue

    return C, S


def create_test_coefficients(n_max: int = 36) -> EGMCoefficients:
    """Create test coefficients for low-degree testing.

    Creates a simplified set of coefficients based on published
    low-degree values from EGM2008 for testing purposes.

    Parameters
    ----------
    n_max : int
        Maximum degree (default 36).

    Returns
    -------
    EGMCoefficients
        Test coefficient set.

    Examples
    --------
    >>> coef = create_test_coefficients(n_max=10)
    >>> coef.n_max
    10
    >>> coef.C[0, 0]  # Central term
    1.0
    >>> abs(coef.C[2, 0]) > 0  # J2 term present
    True
    """
    C = np.zeros((n_max + 1, n_max + 1))
    S = np.zeros((n_max + 1, n_max + 1))

    # Central term
    C[0, 0] = 1.0

    # Low-degree coefficients from EGM2008 (normalized)
    # These are the dominant terms that determine the overall geoid shape

    # n=2 (oblateness and ellipticity)
    C[2, 0] = -0.484165371736e-03
    C[2, 1] = -0.186987635955e-09
    S[2, 1] = 0.119528012031e-08
    C[2, 2] = 0.243914352398e-05
    S[2, 2] = -0.140016683654e-05

    # n=3
    C[3, 0] = 0.957254173792e-06
    C[3, 1] = 0.202998882184e-05
    S[3, 1] = 0.248513158716e-06
    C[3, 2] = 0.904627768605e-06
    S[3, 2] = -0.619025944205e-06
    C[3, 3] = 0.721072657057e-06
    S[3, 3] = 0.141435626958e-05

    # n=4
    C[4, 0] = 0.539873863789e-06
    C[4, 1] = -0.536321616971e-06
    S[4, 1] = -0.473440265853e-06
    C[4, 2] = 0.350694105785e-06
    S[4, 2] = 0.662671572540e-06
    C[4, 3] = 0.990771803829e-06
    S[4, 3] = -0.200928369177e-06
    C[4, 4] = -0.188560802735e-06
    S[4, 4] = 0.308853169333e-06

    # n=5-6 (a few more terms for better accuracy)
    if n_max >= 5:
        C[5, 0] = 0.686702913736e-07
        C[6, 0] = -0.149953927978e-06

    return EGMCoefficients(
        C=C,
        S=S,
        GM=EGM_PARAMETERS["EGM2008"]["GM"],
        R=EGM_PARAMETERS["EGM2008"]["R"],
        n_max=n_max,
        model_name="EGM2008_TEST",
    )


@lru_cache(maxsize=4)
def _load_coefficients_cached(
    model: str,
    n_max: Optional[int],
) -> EGMCoefficients:
    """Cached coefficient loading (internal function).

    Parameters
    ----------
    model : str
        Model name.
    n_max : int or None
        Maximum degree.

    Returns
    -------
    EGMCoefficients
    """
    if model not in EGM_PARAMETERS:
        raise ValueError(f"Unknown model: {model}. Use 'EGM96' or 'EGM2008'.")

    params = EGM_PARAMETERS[model]

    # Determine coefficient file path
    data_dir = get_data_dir()
    filepath = data_dir / f"{model}.cof"

    _logger.debug("Loading %s coefficients from %s", model, filepath)
    _diag_logger.bind(site="data_files").debug(
        "{} candidate {} in {}", model, filepath, data_dir
    )

    if not filepath.exists():
        _diag_logger.bind(site="data_files").debug(
            "{} coefficient file missing: {}", model, filepath
        )
        raise FileNotFoundError(
            f"Coefficient file not found: {filepath}\n"
            f"Please download the {model} coefficients from:\n"
            f"  https://earth-info.nga.mil/\n"
            f"and save to: {filepath}\n"
            f"Or use create_test_coefficients() for testing."
        )
    _diag_logger.bind(site="data_files").debug(
        "{} coefficient file found: {}", model, filepath
    )

    # Parse the file
    actual_n_max = n_max if n_max is not None else int(params["n_max_full"])
    C, S = parse_egm_file(filepath, actual_n_max)

    _logger.info(
        "Loaded %s coefficients: n_max=%d, array_size=%.1f MB",
        model,
        C.shape[0] - 1,
        C.nbytes / 1024 / 1024 * 2,  # Both C and S arrays
    )

    # shared from behind an lru_cache; see gh-51
    make_readonly(C, S)
    return EGMCoefficients(
        C=C,
        S=S,
        GM=params["GM"],
        R=params["R"],
        n_max=C.shape[0] - 1,
        model_name=model,
    )


def load_egm_coefficients(
    model: str = "EGM2008",
    n_max: Optional[int] = None,
) -> EGMCoefficients:
    """Load EGM coefficients from file.

    Parameters
    ----------
    model : str
        Model name, either "EGM96" or "EGM2008".
    n_max : int, optional
        Maximum degree to load. If None, loads the full model.

    Returns
    -------
    EGMCoefficients
        Loaded coefficient structure.

    Raises
    ------
    FileNotFoundError
        If the coefficient file is not found.
    ValueError
        If an unknown model is specified.

    Examples
    --------
    >>> coef = load_egm_coefficients("EGM2008", n_max=360)  # doctest: +SKIP
    >>> coef.n_max  # doctest: +SKIP
    360
    """
    return _load_coefficients_cached(model, n_max)


# The EGM2008 geoid's defining ellipsoid (NGA, egm08_wgs84): the geoid is
# the level surface with this ellipsoid's normal potential W0.
_EGM2008_GEOID_A = 6378136.58
_EGM2008_GEOID_F = 1 / 298.257686

# Zeta-to-N coefficient files, as named by NGA and MATLAB TCL.
_ZETA_FILES = {
    "EGM2008": ("Zeta-to-N_to2160_egm2008", 2160),
    "EGM96": ("corrcoef", 360),
}

# NGA's constant zero-degree term (m) used with use_nga_approx.
_NGA_ZERO_DEGREE = {"EGM2008": -0.41, "EGM96": -0.53}


def _pad_to_degree_3(
    C: NDArray[Any], S: NDArray[Any]
) -> Tuple[NDArray[Any], NDArray[Any]]:
    # spher_harmonic_eval needs degree >= 3, as MATLAB's does; zero
    # coefficients change nothing (MATLAB's own advice).
    if C.shape[0] >= 4:
        return C, S
    Cp = np.zeros((4, 4))
    Sp = np.zeros((4, 4))
    n = C.shape[0]
    Cp[:n, :n] = C
    Sp[:n, :n] = S
    return Cp, Sp


def _base_model(coefficients: EGMCoefficients) -> str:
    return "EGM96" if coefficients.model_name.startswith("EGM96") else "EGM2008"


def egm_wgs84_t_coeffs(
    coefficients: EGMCoefficients, use_nga_approx: bool = True
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Disturbing-potential coefficients of an EGM model relative to WGS84.

    Port of MATLAB TCL ``getEGMWGS84TCoeffs``: the model's coefficients
    minus the WGS84 normal field (:func:`~pytcl.gravity.models.ellips_grav_coeffs`),
    rescaled to the model's ``GM`` and ``R``, so that a synthesis with the
    model's ``GM`` and ``R`` gives the disturbing potential ``T``.

    Parameters
    ----------
    coefficients : EGMCoefficients
        Model coefficients (fully normalized, ``C[0, 0] = 1``).
    use_nga_approx : bool, optional
        For EGM96, ignore the GM and semi-major-axis differences and remove
        the normal field only through degree 10, as NGA's code does. Has no
        effect for EGM2008, as in MATLAB. Default True (MATLAB's default).

    Returns
    -------
    C, S : ndarray
        Disturbing-potential coefficients, the shape of ``coefficients.C``.

    Examples
    --------
    >>> coef = create_test_coefficients(n_max=6)
    >>> C, S = egm_wgs84_t_coeffs(coef)
    >>> abs(C[2, 0]) < 1e-8  # the normal field's C20 is removed
    True
    """
    from .models import ellips_grav_coeffs

    M = coefficients.n_max
    if use_nga_approx and _base_model(coefficients) == "EGM96":
        gm_rat, a_rat, m_ell = 1.0, 1.0, min(10, M)
    else:
        gm_rat = WGS84.GM / coefficients.GM
        a_rat = WGS84.a / coefficients.R
        m_ell = M
    C_ell = ellips_grav_coeffs(m_ell, True, WGS84.omega, WGS84.a, WGS84.f, WGS84.GM)[0]
    C = np.array(coefficients.C, dtype=np.float64)
    a_recur = 1.0
    for n in range(m_ell + 1):
        C[n, : n + 1] = C[n, : n + 1] - gm_rat * a_recur * C_ell[n, : n + 1]
        a_recur *= a_rat
    return C, np.array(coefficients.S, dtype=np.float64)


def _parse_zeta_file(filepath: Path, n_max: int) -> Tuple[NDArray[Any], NDArray[Any]]:
    C = np.zeros((n_max + 1, n_max + 1))
    S = np.zeros((n_max + 1, n_max + 1))
    with open(filepath, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            n, m = int(parts[0]), int(parts[1])
            if n > n_max:
                break
            C[n, m] = _parse_coefficient(parts[2])
            S[n, m] = _parse_coefficient(parts[3])
    return C, S


@lru_cache(maxsize=2)
def _load_zeta_cached(
    model: str, n_max: Optional[int]
) -> Tuple[NDArray[Any], NDArray[Any]]:
    if model not in _ZETA_FILES:
        raise ValueError(f"Unknown model: {model}. Use 'EGM96' or 'EGM2008'.")
    name, full = _ZETA_FILES[model]
    filepath = get_data_dir() / name
    if not filepath.exists():
        raise FileNotFoundError(
            f"Zeta-to-N coefficient file not found: {filepath}\n"
            f"Download {name} with the {model} distribution from "
            "https://earth-info.nga.mil/ and save it there."
        )
    C, S = _parse_zeta_file(filepath, full if n_max is None else min(n_max, full))
    make_readonly(C, S)
    return C, S


def load_egm_zeta_to_n_coefficients(
    model: str = "EGM2008", n_max: Optional[int] = None
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Load the coefficients converting height anomaly to geoid height.

    Port of MATLAB TCL ``getEGMZeta2NCoeffs``: NGA's spherical-harmonic
    expansion of ``N - zeta`` (Rapp 1997, Equation 4), synthesized in the
    2-D (terrain) form of :func:`~pytcl.gravity.spherical_harmonics.spher_harmonic_eval`.
    Read from ``Zeta-to-N_to2160_egm2008`` (EGM2008, meters) or
    ``corrcoef`` (EGM96, centimeters) in the data directory, NGA's text
    format ``n m C S``.

    Parameters
    ----------
    model : {"EGM2008", "EGM96"}
        Model.
    n_max : int, optional
        Maximum degree to load. Default: the whole file (2160 or 360).

    Returns
    -------
    C, S : ndarray
        ``(n_max + 1, n_max + 1)`` coefficients.

    Raises
    ------
    FileNotFoundError
        If the file is not in the data directory.

    Examples
    --------
    >>> C, S = load_egm_zeta_to_n_coefficients("EGM2008")  # doctest: +SKIP
    >>> C.shape  # doctest: +SKIP
    (2161, 2161)
    """
    return _load_zeta_cached(model, n_max)


def _truncate(coefficients: EGMCoefficients, n_max: Optional[int]) -> EGMCoefficients:
    if n_max is None or n_max >= coefficients.n_max:
        return coefficients
    return EGMCoefficients(
        C=coefficients.C[: n_max + 1, : n_max + 1].copy(),
        S=coefficients.S[: n_max + 1, : n_max + 1].copy(),
        GM=coefficients.GM,
        R=coefficients.R,
        n_max=n_max,
        model_name=coefficients.model_name,
    )


def _geoid_heights(
    lats: NDArray[np.floating],
    lons: NDArray[np.floating],
    model: str,
    n_max: Optional[int],
    coefficients: Optional[EGMCoefficients],
    zeta_to_n: Optional[Tuple[ArrayLike, ArrayLike]],
    tide_system: int,
    use_nga_approx: bool,
) -> NDArray[np.floating]:
    from pytcl.coordinate_systems.conversions.geodetic import geodetic2ecef
    from pytcl.gravity.spherical_harmonics import spher_harmonic_eval

    from .models import ellips_param_to_grav

    if tide_system not in (0, 1, 2):
        raise ValueError("tide_system must be 0 (tide free), 1 (mean) or 2 (zero).")
    if coefficients is None:
        coefficients = load_egm_coefficients(model, n_max)
    coefficients = _truncate(coefficients, n_max)
    base = _base_model(coefficients)
    if zeta_to_n is None:
        if coefficients.model_name not in _ZETA_FILES:
            raise ValueError(
                f"Coefficients {coefficients.model_name!r} are not a model loaded "
                "from file; pass zeta_to_n (zeros give the height anomaly)."
            )
        zeta_to_n = load_egm_zeta_to_n_coefficients(base, n_max)
    Cz, Sz = (np.asarray(c, dtype=np.float64) for c in zeta_to_n)

    lats = np.asarray(lats, dtype=np.float64).ravel()
    lons = np.asarray(lons, dtype=np.float64).ravel()
    cart = np.atleast_2d(geodetic2ecef(lats, lons, np.zeros_like(lats)))
    cart = cart.reshape(3, -1)
    r = np.sqrt(np.sum(cart * cart, axis=0))
    # MATLAB ellipsLat2SpherLat: geocentric latitude of the surface point.
    e2 = 2 * WGS84.f - WGS84.f**2
    lat_gc = np.arctan((1 - e2) * np.tan(lats))

    Ct, St = _pad_to_degree_3(*egm_wgs84_t_coeffs(coefficients, use_nga_approx))
    Cz, Sz = _pad_to_degree_3(Cz, Sz)
    # Legendre's method throughout, as MATLAB uses when only V is requested.
    T = spher_harmonic_eval(
        Ct,
        St,
        np.vstack([r, lons, lat_gc]),
        coefficients.R,
        coefficients.GM,
        algorithm=1,
    )[0]
    U0, g = ellips_param_to_grav(cart, WGS84.omega, WGS84.a, WGS84.f, WGS84.GM)
    gamma = np.sqrt(np.sum(g * g, axis=0))
    if use_nga_approx:
        zeta = (
            T / gamma
            - Ct[0, 0] * coefficients.GM / (gamma * r)
            + _NGA_ZERO_DEGREE[base]
        )
    else:
        W0, _ = ellips_param_to_grav(
            None, WGS84.omega, _EGM2008_GEOID_A, _EGM2008_GEOID_F, WGS84.GM
        )
        zeta = T / gamma - (W0 - U0) / gamma
    zeta_to_n_val = spher_harmonic_eval(Cz, Sz, np.vstack([lons, lat_gc]), algorithm=1)[
        0
    ]
    N = zeta + (zeta_to_n_val if base == "EGM2008" else zeta_to_n_val / 100)

    k = 0.3  # Love number.
    if tide_system == 1:
        # Deliberate deviation: MATLAB has 26.9 here. See geoid_height Notes.
        N = N + (1 + k) * (9.9 - 29.6 * np.sin(lats) ** 2) * 1e-2
    elif tide_system == 2:
        N = N + k * (9.9 - 29.6 * np.sin(lats) ** 2) * 1e-2
    return N


def geoid_height(
    lat: float,
    lon: float,
    model: str = "EGM2008",
    n_max: Optional[int] = None,
    coefficients: Optional[EGMCoefficients] = None,
    *,
    zeta_to_n: Optional[Tuple[ArrayLike, ArrayLike]] = None,
    tide_system: int = 0,
    use_nga_approx: bool = False,
) -> float:
    """Geoid height above the WGS84 ellipsoid from EGM2008 or EGM96.

    Port of MATLAB TCL ``getEGMGeoidHeight``. The height anomaly ``zeta``
    on the ellipsoid comes from the disturbing potential ``T`` of the
    model relative to WGS84 (:func:`egm_wgs84_t_coeffs`), Bruns' formula
    with the exact normal gravity (:func:`~pytcl.gravity.models.ellips_param_to_grav`)
    and the zero-degree term; NGA's ``zeta``-to-``N`` expansion
    (:func:`load_egm_zeta_to_n_coefficients`) then converts it to the
    geoid height ``N`` (Rapp 1997).

    Parameters
    ----------
    lat : float
        Geodetic (WGS84) latitude in radians.
    lon : float
        Longitude in radians.
    model : {"EGM2008", "EGM96"}
        Model to load when ``coefficients`` is not given.
    n_max : int, optional
        Maximum degree of both expansions. Default: the full models.
    coefficients : EGMCoefficients, optional
        Pre-loaded model coefficients. If None, loads from file.
    zeta_to_n : tuple of array_like, optional
        ``(C, S)`` zeta-to-N coefficients. If None, loaded from the data
        directory for ``"EGM2008"`` or ``"EGM96"`` coefficients; any other
        coefficient set (``create_test_coefficients``, a custom model) must
        pass them. Zeros give the height anomaly.
    tide_system : {0, 1, 2}, optional
        0 tide free (default; the system of the EGM2008 coefficients),
        1 mean tide, 2 zero tide.
    use_nga_approx : bool, optional
        Use NGA's constant zero-degree term (-0.41 m for EGM2008, -0.53 m
        for EGM96) instead of computing it from the geoid potential ``W0``;
        this reproduces NGA's Fortran to the millimeters it prints. Default
        False, as in MATLAB.

    Returns
    -------
    float
        Geoid height in meters.

    Raises
    ------
    FileNotFoundError
        If coefficients or zeta-to-N coefficients are needed from the data
        directory and are absent.
    ValueError
        If ``tide_system`` is not 0, 1 or 2, or custom ``coefficients`` are
        given without ``zeta_to_n``.

    Notes
    -----
    The geoid is the level surface whose potential equals the normal
    potential ``W0`` of the ellipsoid with ``a = 6378136.58`` m and
    ``f = 1/298.257686`` (NGA, EGM2008 for WGS84), with WGS84's ``GM`` and
    rotation rate; the zero-degree term is ``-(W0 - U0) / gamma``.

    **Deliberate deviation from MATLAB (mean tide).** MATLAB converts to the
    mean-tide system with ``(1 + k)(9.9 - 26.9 sin^2(lat))`` cm. Its own
    zero-tide conversion, and the form of the term,
    ``29.6 (1/3 - sin^2(lat))`` (``29.6 / 3 = 9.87``), use 29.6; this port
    uses 29.6 for both. The mean-tide results differ from MATLAB's by
    ``1.3 * 2.7 sin^2(lat)`` cm, up to 3.5 cm at the poles.

    Examples
    --------
    >>> N = geoid_height(0.0, 0.0)  # doctest: +SKIP
    """
    return float(
        _geoid_heights(
            np.array([lat]),
            np.array([lon]),
            model,
            n_max,
            coefficients,
            zeta_to_n,
            tide_system,
            use_nga_approx,
        )[0]
    )


def geoid_heights(
    lats: NDArray[np.floating],
    lons: NDArray[np.floating],
    model: str = "EGM2008",
    n_max: Optional[int] = None,
    coefficients: Optional[EGMCoefficients] = None,
    *,
    zeta_to_n: Optional[Tuple[ArrayLike, ArrayLike]] = None,
    tide_system: int = 0,
    use_nga_approx: bool = False,
) -> NDArray[np.floating]:
    """Geoid heights at many points; see :func:`geoid_height`.

    The points go to the synthesis in one batch, so points sharing a
    latitude (a grid row) reuse the per-order sums.

    Parameters
    ----------
    lats, lons : ndarray
        Geodetic latitudes and longitudes in radians.
    model, n_max, coefficients, zeta_to_n, tide_system, use_nga_approx
        As in :func:`geoid_height`.

    Returns
    -------
    ndarray
        Geoid heights in meters.

    Examples
    --------
    >>> import numpy as np
    >>> coef = create_test_coefficients(n_max=10)
    >>> zeros = (np.zeros((11, 11)), np.zeros((11, 11)))
    >>> heights = geoid_heights(np.array([0.0, np.pi / 4]),
    ...                         np.array([0.0, np.pi / 2]),
    ...                         coefficients=coef, zeta_to_n=zeros)
    >>> len(heights)
    2
    """
    return _geoid_heights(
        lats, lons, model, n_max, coefficients, zeta_to_n, tide_system, use_nga_approx
    )


def _resolve_coefficients(
    model: str, n_max: Optional[int], coefficients: Optional[EGMCoefficients]
) -> EGMCoefficients:
    if coefficients is None:
        coefficients = load_egm_coefficients(model, n_max)
    return _truncate(coefficients, n_max)


def _disturbing_field(
    lat: float, lon: float, h: float, coefficients: EGMCoefficients, monopole: bool
) -> Tuple[NDArray[Any], float, float, NDArray[Any], NDArray[Any]]:
    """Point (ECEF), radius, T, grad T (ECEF) and normal gravity (ECEF).

    T is relative to WGS84 (:func:`egm_wgs84_t_coeffs`); ``monopole=False``
    drops its degree-0 term, the GM difference between model and WGS84.
    """
    from pytcl.gravity.spherical_harmonics import spher_harmonic_eval

    from .models import ellips_param_to_grav

    cart = np.asarray(geodetic2ecef(lat, lon, h), dtype=np.float64).reshape(3)
    r = float(np.linalg.norm(cart))
    Ct, St = egm_wgs84_t_coeffs(coefficients, use_nga_approx=False)
    if not monopole:
        Ct[0, 0] = 0.0
    Ct, St = _pad_to_degree_3(Ct, St)
    sph = [r, np.arctan2(cart[1], cart[0]), np.arctan2(cart[2], np.hypot(*cart[:2]))]
    T, grad, _ = spher_harmonic_eval(Ct, St, sph, coefficients.R, coefficients.GM)
    _, gamma = ellips_param_to_grav(cart)
    return cart, r, float(T[0]), grad[:, 0], np.asarray(gamma)


def _enu_axes(lat: float, lon: float) -> NDArray[Any]:
    sp, cp, sl, cl = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array([[-sl, cl, 0.0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])


def gravity_disturbance(
    lat: float,
    lon: float,
    h: float = 0.0,
    model: str = "EGM2008",
    n_max: Optional[int] = None,
    coefficients: Optional[EGMCoefficients] = None,
) -> GravityDisturbance:
    """Gravity disturbance from an EGM model.

    The disturbance compares actual gravity ``g`` with normal gravity
    ``gamma`` (WGS84, :func:`~pytcl.gravity.models.ellips_param_to_grav`) at
    the same point: the vector ``g - gamma``, which is the gradient of the
    disturbing potential ``T``, and the scalar ``|g| - |gamma|``.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians.
    h : float
        Height above the WGS84 ellipsoid in meters.
    model : str
        Model name ("EGM2008" or "EGM96") when ``coefficients`` is None.
    n_max : int, optional
        Maximum degree.
    coefficients : EGMCoefficients, optional
        Pre-loaded coefficients.

    Returns
    -------
    GravityDisturbance
        East, north and up components of ``g - gamma`` and the scalar
        disturbance, all in m/s^2.

    Notes
    -----
    ``T`` is synthesized by :func:`~pytcl.gravity.spherical_harmonics.spher_harmonic_eval`
    from :func:`egm_wgs84_t_coeffs`, so Pines' method takes over within
    2 degrees of the poles. The vector matches GeographicLib's
    ``Gravity -D`` for EGM2008 to 2e-12 m/s^2. Before v2.13 the components
    were spherical (radial, geocentric north, east) and the fourth field
    was ``|grad T|``.

    Examples
    --------
    >>> coef = create_test_coefficients(n_max=10)
    >>> dist = gravity_disturbance(0.5, 0.2, h=0.0, coefficients=coef)
    >>> abs(dist.delta_g) < 1e-3
    True
    """
    coefficients = _resolve_coefficients(model, n_max, coefficients)
    _, _, _, grad, gamma = _disturbing_field(lat, lon, h, coefficients, True)
    east, north, up = _enu_axes(lat, lon) @ grad
    scalar = np.linalg.norm(gamma + grad) - np.linalg.norm(gamma)
    return GravityDisturbance(float(east), float(north), float(up), float(scalar))


def gravity_anomaly(
    lat: float,
    lon: float,
    h: float = 0.0,
    model: str = "EGM2008",
    n_max: Optional[int] = None,
    coefficients: Optional[EGMCoefficients] = None,
) -> float:
    """Free-air gravity anomaly from an EGM model, spherical approximation.

    ``Delta g = -dT/dr - 2 T / r`` (Heiskanen and Moritz, Equation 2-151) at
    the point, with ``T`` the disturbing potential relative to WGS84 less
    its degree-0 term: the convention of NGA's EGM2008 synthesis and of
    GeographicLib's ``Gravity -A``, which this matches to 1e-12 m/s^2.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians.
    h : float
        Height above the WGS84 ellipsoid in meters.
    model : str
        Model name ("EGM2008" or "EGM96") when ``coefficients`` is None.
    n_max : int, optional
        Maximum degree.
    coefficients : EGMCoefficients, optional
        Pre-loaded coefficients.

    Returns
    -------
    float
        Gravity anomaly in m/s^2 (1 mGal = 1e-5 m/s^2).

    Notes
    -----
    Before v2.13 this returned the radial component of the gravity
    disturbance, which differs from the anomaly by ``2 T / r`` (about
    0.3 mGal per meter of geoid height).

    Examples
    --------
    >>> coef = create_test_coefficients(n_max=10)
    >>> anomaly = gravity_anomaly(0.5, 0.2, h=0.0, coefficients=coef)
    >>> isinstance(anomaly, float)
    True
    """
    coefficients = _resolve_coefficients(model, n_max, coefficients)
    cart, r, T, grad, _ = _disturbing_field(lat, lon, h, coefficients, False)
    return float(-(grad @ cart) / r - 2.0 * T / r)


def deflection_of_vertical(
    lat: float,
    lon: float,
    model: str = "EGM2008",
    n_max: Optional[int] = None,
    coefficients: Optional[EGMCoefficients] = None,
    *,
    h: float = 0.0,
) -> Tuple[float, float]:
    """Deflection of the vertical from an EGM model.

    The angles between the actual plumb line (the direction of ``-g``,
    ``g`` the gravity vector including the centrifugal acceleration) and
    the normal to the WGS84 ellipsoid at the point: ``xi`` is astronomic
    minus geodetic latitude, ``eta`` the longitude difference times
    ``cos(lat)``.

    Parameters
    ----------
    lat : float
        Geodetic latitude in radians.
    lon : float
        Longitude in radians.
    model : str
        Model name ("EGM2008" or "EGM96") when ``coefficients`` is None.
    n_max : int, optional
        Maximum degree.
    coefficients : EGMCoefficients, optional
        Pre-loaded coefficients.
    h : float, optional
        Height above the ellipsoid in meters. Default 0.

    Returns
    -------
    xi : float
        North-south component in arcseconds (positive: the zenith tilts
        north).
    eta : float
        East-west component in arcseconds (positive: the zenith tilts east).

    Notes
    -----
    These are exact angles, not the spherical approximation
    ``-(1 / (gamma r)) dT/dphi``. Above the ellipsoid they include the
    curvature of the normal plumb line (about ``0.17 sin(2 lat)`` arcsec
    per km of height in ``xi``), so they differ from deflections taken
    against the normal gravity direction, such as GeographicLib's
    ``Gravity -A``. Before v2.13 this was a forward difference of the
    height anomaly divided by the mean radius.

    Examples
    --------
    >>> coef = create_test_coefficients(n_max=10)
    >>> xi, eta = deflection_of_vertical(0.5, 0.2, coefficients=coef)
    >>> abs(xi) < 60 and abs(eta) < 60
    True
    """
    coefficients = _resolve_coefficients(model, n_max, coefficients)
    _, _, _, grad, gamma = _disturbing_field(lat, lon, h, coefficients, True)
    zenith = -(gamma + grad)
    zenith = zenith / np.linalg.norm(zenith)
    lat_a = np.arctan2(zenith[2], np.hypot(zenith[0], zenith[1]))
    lon_a = np.arctan2(zenith[1], zenith[0])
    d_lon = (lon_a - lon + np.pi) % (2 * np.pi) - np.pi
    rad_to_arcsec = 3600.0 * 180.0 / np.pi
    return float((lat_a - lat) * rad_to_arcsec), float(
        d_lon * np.cos(lat) * rad_to_arcsec
    )


__all__ = [
    "EGMCoefficients",
    "GeoidResult",
    "GravityDisturbance",
    "EGM_PARAMETERS",
    "get_data_dir",
    "parse_egm_file",
    "create_test_coefficients",
    "load_egm_coefficients",
    "load_egm_zeta_to_n_coefficients",
    "egm_wgs84_t_coeffs",
    "geoid_height",
    "geoid_heights",
    "gravity_disturbance",
    "gravity_anomaly",
    "deflection_of_vertical",
]
