"""
GEBCO and Earth2014 terrain data loaders.

This module provides functions for loading elevation data from:
- GEBCO (General Bathymetric Chart of the Oceans): Global bathymetry and topography
- Earth2014: High-resolution global terrain model with multiple representations

Both datasets require external files that are too large to bundle with the package.
Users should download files from the official sources and place them in ~/.pytcl/data/.

References
----------
- GEBCO Compilation Group (2025) GEBCO 2025 Grid.
  https://www.gebco.net/data-products/gridded-bathymetry-data/
- Hirt, C. and Rexer, M. (2015) Earth2014: 1 arc-min shape, topography,
  bedrock and ice-sheet models - available as gridded data and degree-10,800
  spherical harmonics. Int. J. Appl. Earth Observ. Geoinform. 39, 103-112.
  https://ddfe.curtin.edu.au/models/Earth2014/
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np
from numpy.typing import NDArray

from pytcl.core.array_utils import make_readonly
from pytcl.core.exceptions import DependencyError
from pytcl.core.optional_deps import DISTRIBUTION_NAME
from pytcl.core.paths import get_data_dir
from pytcl.diagnostics import logger, progress_bar

from .dem import DEMGrid

# Model parameters
_GEBCO_BASE_URL = "https://www.gebco.net/data-products/gridded-bathymetry-data"
# Matches DEMGrid's default nodata_value, so a masked cell reads as
# invalid once _build_gebco_grid wraps this array without overriding it.
# This sentinel sits inside GEBCO's real bathymetric range (trenches
# reach about -11000 m), so a genuine seafloor cell of exactly -9999 m
# is indistinguishable from nodata. The real remedy is a separate
# boolean mask channel; this patch's frozen return shape cannot carry
# one, so the collision is latent rather than fixed here.
_GEBCO_NODATA_VALUE = -9999.0

GEBCO_PARAMETERS: dict[str, dict[str, Any]] = {
    "GEBCO2025": {
        "resolution_arcsec": 15.0,
        "n_lat": 43200,
        "n_lon": 86400,
        "format": "NetCDF",
        "file_size_mb": 7500,
        "url": f"{_GEBCO_BASE_URL}/gebco2025-grid",
    },
    "GEBCO2024": {
        "resolution_arcsec": 15.0,
        "n_lat": 43200,
        "n_lon": 86400,
        "format": "NetCDF",
        "file_size_mb": 7500,
        "url": f"{_GEBCO_BASE_URL}/gebco2024-grid",
    },
    "GEBCO2023": {
        "resolution_arcsec": 15.0,
        "n_lat": 43200,
        "n_lon": 86400,
        "format": "NetCDF",
        "file_size_mb": 7500,
        "url": f"{_GEBCO_BASE_URL}/gebco2023-grid",
    },
    "GEBCO2022": {
        "resolution_arcsec": 15.0,
        "n_lat": 43200,
        "n_lon": 86400,
        "format": "NetCDF",
        "file_size_mb": 7500,
        "url": f"{_GEBCO_BASE_URL}/",
    },
}

EARTH2014_PARAMETERS: dict[str, dict[str, Any]] = {
    "SUR": {
        "description": "Physical surface (topography, ice surface, 0 over oceans)",
        "file_pattern": "Earth2014.SUR2014.1min.geod.bin",
    },
    "BED": {
        "description": "Bedrock (topography minus ice/water)",
        "file_pattern": "Earth2014.BED2014.1min.geod.bin",
    },
    "TBI": {
        "description": "Topography, bedrock, ice (land/ocean/ice surface)",
        "file_pattern": "Earth2014.TBI2014.1min.geod.bin",
    },
    "RET": {
        "description": "Rock-equivalent topography (2670 kg/m3 density)",
        "file_pattern": "Earth2014.RET2014.1min.geod.bin",
    },
    "ICE": {
        "description": "Ice sheet thickness",
        "file_pattern": "Earth2014.ICE2014.1min.geod.bin",
    },
}

# Earth2014 grid parameters (1 arc-minute resolution)
EARTH2014_N_LAT = 10800
EARTH2014_N_LON = 21600
EARTH2014_RESOLUTION_ARCSEC = 60.0  # 1 arc-minute
EARTH2014_FILE_SIZE_MB = 455


class GEBCOMetadata(NamedTuple):
    """GEBCO dataset metadata.

    Attributes
    ----------
    version : str
        GEBCO version (e.g., "GEBCO2025").
    resolution_arcsec : float
        Grid resolution in arc-seconds.
    lat_min : float
        Minimum latitude in radians.
    lat_max : float
        Maximum latitude in radians.
    lon_min : float
        Minimum longitude in radians.
    lon_max : float
        Maximum longitude in radians.
    source : str
        Data source identifier.
    """

    version: str
    resolution_arcsec: float
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    source: str


class Earth2014Metadata(NamedTuple):
    """Earth2014 dataset metadata.

    Attributes
    ----------
    layer : str
        Layer type (SUR, BED, TBI, RET, ICE).
    description : str
        Layer description.
    resolution_arcsec : float
        Grid resolution in arc-seconds.
    lat_min : float
        Minimum latitude in radians.
    lat_max : float
        Maximum latitude in radians.
    lon_min : float
        Minimum longitude in radians.
    lon_max : float
        Maximum longitude in radians.
    """

    layer: str
    description: str
    resolution_arcsec: float
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


def _find_gebco_file(version: str = "GEBCO2025") -> Path:
    """Find GEBCO NetCDF file in data directory.

    Parameters
    ----------
    version : str
        GEBCO version (e.g., "GEBCO2025", "GEBCO2024").

    Returns
    -------
    Path
        Path to the GEBCO file.

    Raises
    ------
    FileNotFoundError
        If the file is not found.
    """
    data_dir = get_data_dir()

    # Try common file patterns
    patterns = [
        f"{version}.nc",
        f"{version}_*.nc",
        f"{version.lower()}.nc",
        f"GEBCO_{version[-4:]}_Grid.nc",
        f"GEBCO_{version[-4:]}.nc",
        f"gebco_{version[-4:]}.nc",
    ]

    for pattern in patterns:
        logger.bind(site="data_files").debug(
            "GEBCO candidate pattern {} in {}", pattern, data_dir
        )
        matches = list(data_dir.glob(pattern))
        if matches:
            logger.bind(site="data_files").debug("GEBCO file found: {}", matches[0])
            return matches[0]

    logger.bind(site="data_files").debug(
        "GEBCO file missing for {} in {} (tried {})", version, data_dir, patterns
    )
    url = GEBCO_PARAMETERS.get(version, {}).get("url", "https://www.gebco.net/")
    raise FileNotFoundError(
        f"GEBCO file not found for {version}\n"
        f"Please download from: {url}\n"
        f"Save as: {data_dir}/{version}.nc\n"
        f"Or use create_test_gebco_dem() for testing."
    )


def _find_earth2014_file(layer: str = "SUR") -> Path:
    """Find Earth2014 binary file in data directory.

    Parameters
    ----------
    layer : str
        Earth2014 layer (SUR, BED, TBI, RET, ICE).

    Returns
    -------
    Path
        Path to the Earth2014 file.

    Raises
    ------
    FileNotFoundError
        If the file is not found.
    """
    if layer not in EARTH2014_PARAMETERS:
        raise ValueError(
            f"Unknown Earth2014 layer: {layer}. "
            f"Valid layers: {list(EARTH2014_PARAMETERS.keys())}"
        )

    data_dir = get_data_dir()
    file_pattern = EARTH2014_PARAMETERS[layer]["file_pattern"]
    filepath = data_dir / file_pattern

    logger.bind(site="data_files").debug(
        "Earth2014 candidate {} in {}", filepath, data_dir
    )
    if filepath.exists():
        logger.bind(site="data_files").debug("Earth2014 file found: {}", filepath)
        return filepath

    # Try alternative patterns
    alt_patterns = [
        f"earth2014.{layer.lower()}2014.1min.geod.bin",
        f"{layer}2014.1min.geod.bin",
        f"Earth2014_{layer}.bin",
    ]

    for pattern in alt_patterns:
        alt_path = data_dir / pattern
        logger.bind(site="data_files").debug(
            "Earth2014 candidate {} in {}", alt_path, data_dir
        )
        if alt_path.exists():
            logger.bind(site="data_files").debug("Earth2014 file found: {}", alt_path)
            return alt_path

    logger.bind(site="data_files").debug(
        "Earth2014 file missing for layer {} in {} (tried {}, {})",
        layer,
        data_dir,
        filepath,
        alt_patterns,
    )
    raise FileNotFoundError(
        f"Earth2014 {layer} file not found.\n"
        f"Please download from: https://ddfe.curtin.edu.au/models/Earth2014/\n"
        f"Save as: {data_dir}/{file_pattern}\n"
        f"Or use create_test_earth2014_dem() for testing."
    )


_TWO_PI = 2.0 * np.pi
# Index rounding slack: a bound that lands on a grid node within float noise
# selects that node, not an extra one beyond it.
_INDEX_SLACK = 1e-9


def _axis_window(
    lo: float,
    hi: float,
    first: float,
    step: float,
    n: int,
    periodic: bool,
    pad_low: bool,
    pad_high: bool,
) -> tuple[NDArray[np.intp], float]:
    """Indices of one grid axis covering ``[lo, hi]``, and the first node.

    A periodic (global longitude) axis wraps: ``hi < lo`` is a box across
    the antimeridian, bounds may lie outside [-pi, pi], and the window
    holds at most ``n + 1`` nodes (one full turn, the first node repeated
    one step past the last). Otherwise the window is clipped to the grid;
    ``pad_low`` / ``pad_high`` allow one node beyond the end that repeats
    the outermost row -- used at a pole, where the outermost cell extends
    to the pole itself.
    """
    if periodic:
        width = hi - lo
        if width < 0:
            width += _TWO_PI
        width = min(width, _TWO_PI)
        j_lo = int(np.floor((lo - first) / step + _INDEX_SLACK))
        j_hi = int(np.ceil((lo + width - first) / step - _INDEX_SLACK))
        count = min(j_hi - j_lo + 1, n + 1)
        return (j_lo + np.arange(count)) % n, first + j_lo * step

    j_lo = int(np.floor((lo - first) / step + _INDEX_SLACK))
    j_hi = int(np.ceil((hi - first) / step - _INDEX_SLACK))
    lowest = -1 if pad_low else 0
    highest = n if pad_high else n - 1
    j_lo = max(j_lo, lowest)
    j_hi = min(j_hi, highest)
    if j_lo > j_hi:
        raise ValueError("Requested region is outside the grid's coverage")
    return np.clip(np.arange(j_lo, j_hi + 1), 0, n - 1), first + j_lo * step


def _runs(indices: NDArray[np.intp]) -> list[tuple[int, int, int]]:
    """Split indices into contiguous ascending runs ``(start, stop, offset)``."""
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    runs = []
    for chunk_start, chunk in zip(
        np.concatenate(([0], breaks)), np.split(indices, breaks), strict=True
    ):
        runs.append((int(chunk[0]), int(chunk[-1]) + 1, int(chunk_start)))
    return runs


def _windows(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    lat_first: float,
    lon_first: float,
    d_lat: float,
    d_lon: float,
    n_lat: int,
    n_lon: int,
) -> tuple[NDArray[np.intp], float, NDArray[np.intp], float]:
    """Row and column windows of a cell-centered grid for a request box."""
    half_pi = np.pi / 2
    # Pad only a cell-centered grid whose outermost row stops short of a
    # pole; a row on the pole itself needs none.
    lat_last = lat_first + (n_lat - 1) * d_lat
    rows, lat_start = _axis_window(
        lat_min,
        lat_max,
        lat_first,
        d_lat,
        n_lat,
        periodic=False,
        pad_low=-half_pi < lat_first < d_lat - half_pi,
        pad_high=half_pi - d_lat < lat_last < half_pi,
    )
    global_lon = abs(n_lon * d_lon - _TWO_PI) < 0.5 * d_lon
    cols, lon_start = _axis_window(
        lon_min,
        lon_max,
        lon_first,
        d_lon,
        n_lon,
        periodic=global_lon,
        pad_low=False,
        pad_high=False,
    )
    return rows, lat_start, cols, lon_start


def parse_gebco_netcdf(
    filepath: Path,
    lat_min: Optional[float] = None,
    lat_max: Optional[float] = None,
    lon_min: Optional[float] = None,
    lon_max: Optional[float] = None,
    progress: bool = False,
) -> tuple[NDArray[np.floating], float, float, float, float]:
    """Parse GEBCO NetCDF file and extract region.

    Parameters
    ----------
    filepath : Path
        Path to GEBCO NetCDF file.
    lat_min : float, optional
        Minimum latitude in radians (default: -90°).
    lat_max : float, optional
        Maximum latitude in radians (default: +90°).
    lon_min : float, optional
        Minimum longitude in radians (default: -180°).
    lon_max : float, optional
        Maximum longitude in radians (default: +180°). Wraps as in
        :func:`load_gebco`; the region covers the request (enclosing nodes).
    progress : bool, optional
        Log start/finish DEBUG markers around the read. The NetCDF
        elevation slice is read in a single shot (no natural chunk
        loop to attach a bar to), so this is a log pair rather than a
        progress bar; requires ``enable_debug_logging()`` to be visible.

    Returns
    -------
    data : ndarray
        Elevation data array. Cells the file's ``_FillValue`` or
        ``missing_value`` marks as masked are filled with -9999.0
        (matching ``DEMGrid``'s default ``nodata_value``) rather than
        left as whatever value they held on disk, so a caller wrapping
        this array in a ``DEMGrid`` sees them as invalid.
    lat_min_actual : float
        Actual minimum latitude of extracted region.
    lat_max_actual : float
        Actual maximum latitude of extracted region.
    lon_min_actual : float
        Actual minimum longitude of extracted region.
    lon_max_actual : float
        Actual maximum longitude of extracted region.
    """
    try:
        import netCDF4 as nc
    except ImportError as e:
        raise DependencyError(
            "netCDF4 is required for loading GEBCO files.",
            package="netCDF4",
            feature="NetCDF file reading",
            install_command=f"pip install {DISTRIBUTION_NAME}[terrain]",
        ) from e

    # Set defaults for global extent
    if lat_min is None:
        lat_min = np.radians(-90.0)
    if lat_max is None:
        lat_max = np.radians(90.0)
    if lon_min is None:
        lon_min = np.radians(-180.0)
    if lon_max is None:
        lon_max = np.radians(180.0)

    with nc.Dataset(filepath, "r") as dataset:
        lats = np.radians(np.asarray(dataset.variables["lat"][:], dtype=np.float64))
        lons = np.radians(np.asarray(dataset.variables["lon"][:], dtype=np.float64))
        n_lat, n_lon = len(lats), len(lons)
        d_lat = (lats[-1] - lats[0]) / (n_lat - 1)
        d_lon = (lons[-1] - lons[0]) / (n_lon - 1)
        rows, lat_start, cols, lon_start = _windows(
            lat_min,
            lat_max,
            lon_min,
            lon_max,
            float(lats[0]),
            float(lons[0]),
            d_lat,
            d_lon,
            n_lat,
            n_lon,
        )
        r0, r1 = int(rows.min()), int(rows.max()) + 1

        # Single-shot read per contiguous column run (two across the
        # antimeridian): log start/finish instead of a bar.
        if progress:
            logger.bind(site="data_files").debug(
                "GEBCO read starting: {} x {} region", len(rows), len(cols)
            )
        variable = dataset.variables["elevation"]
        block = np.empty((r1 - r0, len(cols)), dtype=np.float64)
        for c0, c1, offset in _runs(cols):
            block[:, offset : offset + c1 - c0] = np.ma.filled(
                variable[r0:r1, c0:c1], _GEBCO_NODATA_VALUE
            )
        if progress:
            logger.bind(site="data_files").debug("GEBCO read finished")

    return (
        block[rows - r0],
        lat_start,
        lat_start + (len(rows) - 1) * d_lat,
        lon_start,
        lon_start + (len(cols) - 1) * d_lon,
    )


def parse_earth2014_binary(
    filepath: Path,
    lat_min: Optional[float] = None,
    lat_max: Optional[float] = None,
    lon_min: Optional[float] = None,
    lon_max: Optional[float] = None,
    progress: bool = False,
) -> tuple[NDArray[np.floating], float, float, float, float]:
    """Parse Earth2014 binary file and extract region.

    Earth2014 files are stored as int16 big-endian binary data,
    organized as rows from south to north, columns from west to east.

    Parameters
    ----------
    filepath : Path
        Path to Earth2014 binary file.
    lat_min : float, optional
        Minimum latitude in radians (default: -90°).
    lat_max : float, optional
        Maximum latitude in radians (default: +90°).
    lon_min : float, optional
        Minimum longitude in radians (default: -180°).
    lon_max : float, optional
        Maximum longitude in radians (default: +180°). Wraps as in
        :func:`load_gebco`; the region covers the request (enclosing nodes).
    progress : bool, optional
        Show an ASCII progress bar on stderr while reading rows.

    Returns
    -------
    data : ndarray
        Elevation data array in meters.
    lat_min_actual : float
        Actual minimum latitude of extracted region.
    lat_max_actual : float
        Actual maximum latitude of extracted region.
    lon_min_actual : float
        Actual minimum longitude of extracted region.
    lon_max_actual : float
        Actual maximum longitude of extracted region.
    """
    # Set defaults for global extent
    if lat_min is None:
        lat_min = np.radians(-90.0)
    if lat_max is None:
        lat_max = np.radians(90.0)
    if lon_min is None:
        lon_min = np.radians(-180.0)
    if lon_max is None:
        lon_max = np.radians(180.0)

    # Earth2014 grid: cell-centered, excluding poles and integer meridians.
    # First point: (-89.9917 deg, -179.9917 deg); last: (89.9917, 179.9917).
    d_lat = np.radians(1.0 / 60.0)  # 1 arc-minute
    d_lon = np.radians(1.0 / 60.0)
    lat_first = np.radians(-90.0 + 1.0 / 120.0)
    lon_first = np.radians(-180.0 + 1.0 / 120.0)
    rows, lat_start, cols, lon_start = _windows(
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        lat_first,
        lon_first,
        d_lat,
        d_lon,
        EARTH2014_N_LAT,
        EARTH2014_N_LON,
    )
    col_runs = _runs(cols)

    # File is stored as int16 big-endian, rows from south to north
    data = np.empty((len(rows), len(cols)), dtype=np.float64)
    row_numbers = range(len(rows))
    if progress:
        row_numbers = progress_bar(
            row_numbers, description="Earth2014 rows", total=len(rows)
        )

    with open(filepath, "rb") as f:
        for i in row_numbers:
            row_offset = int(rows[i]) * EARTH2014_N_LON * 2  # 2 bytes per int16
            for c0, c1, offset in col_runs:
                f.seek(row_offset + c0 * 2)
                data[i, offset : offset + c1 - c0] = np.frombuffer(
                    f.read((c1 - c0) * 2), dtype=">i2"
                )

    return (
        data,
        lat_start,
        lat_start + (len(rows) - 1) * d_lat,
        lon_start,
        lon_start + (len(cols) - 1) * d_lon,
    )


def _build_gebco_grid(
    version: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    progress: bool = False,
) -> DEMGrid:
    """Parse and assemble a GEBCO DEMGrid. Shared by the cached and
    progress-reporting (uncached) load paths."""
    filepath = _find_gebco_file(version)
    data, lat_min_a, lat_max_a, lon_min_a, lon_max_a = parse_gebco_netcdf(
        filepath, lat_min, lat_max, lon_min, lon_max, progress=progress
    )

    grid = DEMGrid(
        data,
        lat_min_a,
        lat_max_a,
        lon_min_a,
        lon_max_a,
        nodata_value=_GEBCO_NODATA_VALUE,
        name=version,
    )
    make_readonly(grid.data)
    return grid


@lru_cache(maxsize=8)
def _load_gebco_cached(
    version: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> DEMGrid:
    """Cached GEBCO loading (internal function).

    Every caller of this cache receives this same grid (gh-51). Only the
    default, non-progress path goes through this cache -- see
    ``load_gebco``'s ``progress`` parameter.
    """
    return _build_gebco_grid(version, lat_min, lat_max, lon_min, lon_max)


def _build_earth2014_grid(
    layer: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    progress: bool = False,
) -> DEMGrid:
    """Parse and assemble an Earth2014 DEMGrid. Shared by the cached and
    progress-reporting (uncached) load paths."""
    filepath = _find_earth2014_file(layer)
    data, lat_min_a, lat_max_a, lon_min_a, lon_max_a = parse_earth2014_binary(
        filepath, lat_min, lat_max, lon_min, lon_max, progress=progress
    )

    grid = DEMGrid(
        data,
        lat_min_a,
        lat_max_a,
        lon_min_a,
        lon_max_a,
        nodata_value=-9999.0,
        name=f"Earth2014-{layer}",
    )
    make_readonly(grid.data)
    return grid


@lru_cache(maxsize=8)
def _load_earth2014_cached(
    layer: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> DEMGrid:
    """Cached Earth2014 loading (internal function).

    Every caller of this cache receives this same grid (gh-51). Only the
    default, non-progress path goes through this cache -- see
    ``load_earth2014``'s ``progress`` parameter.
    """
    return _build_earth2014_grid(layer, lat_min, lat_max, lon_min, lon_max)


def load_gebco(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    version: str = "GEBCO2025",
    progress: bool = False,
) -> DEMGrid:
    """Load GEBCO bathymetry/topography data for a region.

    GEBCO (General Bathymetric Chart of the Oceans) provides global
    bathymetry and land topography at 15 arc-second resolution.

    Parameters
    ----------
    lat_min : float
        Minimum latitude in radians.
    lat_max : float
        Maximum latitude in radians.
    lon_min : float
        Minimum longitude in radians.
    lon_max : float
        Maximum longitude in radians. Longitudes wrap: ``lon_max <
        lon_min`` is a box across the antimeridian (178 to -178 degrees),
        and bounds outside [-pi, pi] are taken modulo 2 pi. The returned
        grid covers the box (it holds the grid nodes enclosing the bounds),
        its longitudes run continuously past +-pi where needed, and its
        ``get_elevation`` accepts longitudes in [-pi, pi]. Near a pole the
        outermost row is repeated one spacing beyond, so the half cell
        between the last row and the pole holds that row's value.
    version : str, optional
        GEBCO version ("GEBCO2025", "GEBCO2024", "GEBCO2023", "GEBCO2022").
        Default is "GEBCO2025".
    progress : bool, optional
        Log DEBUG start/finish markers around the NetCDF read (visible
        with ``enable_debug_logging()``). The read is a single-shot
        slice with no natural chunk loop, so there is no progress bar
        to show -- only start/finish markers. Default is False.
        Progress-reporting calls bypass the load cache: they neither
        read from it nor populate it, so toggling ``progress`` never
        forces a redundant re-parse of the (up to ~7.5 GB) file for the
        default, non-progress path.

    Returns
    -------
    DEMGrid
        DEM grid containing bathymetry/topography data.

    Raises
    ------
    FileNotFoundError
        If the GEBCO file is not found.
    DependencyError
        If netCDF4 is not installed.

    Examples
    --------
    >>> import numpy as np
    >>> dem = load_gebco(
    ...     lat_min=np.radians(35.0),
    ...     lat_max=np.radians(40.0),
    ...     lon_min=np.radians(-125.0),
    ...     lon_max=np.radians(-120.0),
    ...     version="GEBCO2025"
    ... )  # doctest: +SKIP
    >>> point = dem.get_elevation(
    ...     np.radians(37.5), np.radians(-122.5))  # doctest: +SKIP
    >>> print(f"Elevation: {point.elevation:.1f} m")  # doctest: +SKIP
    Elevation: 12.2 m

    Notes
    -----
    GEBCO data files are not included in the package due to their size (~7.5 GB).
    Download from: https://www.gebco.net/data-products/gridded-bathymetry-data/
    Save to: ~/.pytcl/data/GEBCO2025.nc
    """
    if version not in GEBCO_PARAMETERS:
        raise ValueError(
            f"Unknown GEBCO version: {version}. "
            f"Valid versions: {list(GEBCO_PARAMETERS.keys())}"
        )

    if progress:
        # Progress-reporting calls bypass the load cache.
        return _build_gebco_grid(
            version, lat_min, lat_max, lon_min, lon_max, progress=True
        )
    return _load_gebco_cached(version, lat_min, lat_max, lon_min, lon_max)


def load_earth2014(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    layer: str = "SUR",
    progress: bool = False,
) -> DEMGrid:
    """Load Earth2014 terrain data for a region.

    Earth2014 provides global topography at 1 arc-minute resolution with
    multiple layer representations.

    Parameters
    ----------
    lat_min : float
        Minimum latitude in radians.
    lat_max : float
        Maximum latitude in radians.
    lon_min : float
        Minimum longitude in radians.
    lon_max : float
        Maximum longitude in radians. Longitudes wrap: ``lon_max <
        lon_min`` is a box across the antimeridian (178 to -178 degrees),
        and bounds outside [-pi, pi] are taken modulo 2 pi. The returned
        grid covers the box (it holds the grid nodes enclosing the bounds),
        its longitudes run continuously past +-pi where needed, and its
        ``get_elevation`` accepts longitudes in [-pi, pi]. Near a pole the
        outermost row is repeated one spacing beyond, so the half cell
        between the last row and the pole holds that row's value.
    layer : str, optional
        Layer type. Options:
        - "SUR": Physical surface (topography, ice surface, 0 over oceans)
        - "BED": Bedrock (topography minus ice/water)
        - "TBI": Topography, bedrock, ice sheet surfaces
        - "RET": Rock-equivalent topography
        - "ICE": Ice sheet thickness
        Default is "SUR".
    progress : bool, optional
        Show an ASCII progress bar on stderr while reading rows from
        the binary file. Default is False. Progress-reporting calls
        bypass the load cache: they neither read from it nor populate
        it, so toggling ``progress`` never forces a redundant re-parse
        of the (up to ~455 MB) file for the default, non-progress path.

    Returns
    -------
    DEMGrid
        DEM grid containing terrain data.

    Raises
    ------
    FileNotFoundError
        If the Earth2014 file is not found.
    ValueError
        If an invalid layer is specified.

    Examples
    --------
    >>> import numpy as np
    >>> dem = load_earth2014(
    ...     lat_min=np.radians(35.0),
    ...     lat_max=np.radians(40.0),
    ...     lon_min=np.radians(-125.0),
    ...     lon_max=np.radians(-120.0),
    ...     layer="SUR"
    ... )  # doctest: +SKIP
    >>> point = dem.get_elevation(
    ...     np.radians(37.5), np.radians(-122.5))  # doctest: +SKIP
    >>> print(f"Elevation: {point.elevation:.1f} m")  # doctest: +SKIP
    Elevation: 5.2 m

    Notes
    -----
    Earth2014 data files are not included in the package (~455 MB per layer).
    Download from: https://ddfe.curtin.edu.au/models/Earth2014/
    Save to: ~/.pytcl/data/Earth2014.SUR2014.1min.geod.bin (for SUR layer)

    References
    ----------
    Hirt, C. and Rexer, M. (2015) Earth2014: 1 arc-min shape, topography,
    bedrock and ice-sheet models. Int. J. Appl. Earth Observ. Geoinform. 39.
    """
    if layer not in EARTH2014_PARAMETERS:
        raise ValueError(
            f"Unknown Earth2014 layer: {layer}. "
            f"Valid layers: {list(EARTH2014_PARAMETERS.keys())}"
        )

    if progress:
        # Progress-reporting calls bypass the load cache.
        return _build_earth2014_grid(
            layer, lat_min, lat_max, lon_min, lon_max, progress=True
        )
    return _load_earth2014_cached(layer, lat_min, lat_max, lon_min, lon_max)


def create_test_gebco_dem(
    lat_min: float = np.radians(35.0),
    lat_max: float = np.radians(40.0),
    lon_min: float = np.radians(-125.0),
    lon_max: float = np.radians(-120.0),
    resolution_arcsec: float = 60.0,
    include_bathymetry: bool = True,
    seed: Optional[int] = 42,
) -> DEMGrid:
    """Create synthetic GEBCO-like DEM for testing.

    Generates a synthetic terrain with both land and ocean areas,
    useful for testing without requiring actual GEBCO data files.

    Parameters
    ----------
    lat_min : float, optional
        Minimum latitude in radians. Default is 35°N.
    lat_max : float, optional
        Maximum latitude in radians. Default is 40°N.
    lon_min : float, optional
        Minimum longitude in radians. Default is 125°W.
    lon_max : float, optional
        Maximum longitude in radians. Default is 120°W.
    resolution_arcsec : float, optional
        Grid resolution in arc-seconds. Default is 60.0 (1 arc-min).
    include_bathymetry : bool, optional
        If True, includes ocean bathymetry. Default is True.
    seed : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    DEMGrid
        Synthetic DEM mimicking GEBCO characteristics.
    """
    if seed is not None:
        np.random.seed(seed)

    # Compute grid dimensions
    d_lat = np.radians(resolution_arcsec / 3600)
    d_lon = np.radians(resolution_arcsec / 3600)

    n_lat = max(2, int(np.ceil((lat_max - lat_min) / d_lat)) + 1)
    n_lon = max(2, int(np.ceil((lon_max - lon_min) / d_lon)) + 1)

    # Create coordinate arrays
    lats = np.linspace(lat_min, lat_max, n_lat)
    lons = np.linspace(lon_min, lon_max, n_lon)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Generate terrain
    # Land areas: positive elevation up to 4000m
    # Ocean areas: negative depth down to -6000m

    # Create a coastline pattern
    coastline = 0.5 + 0.3 * np.sin(3 * lat_grid) + 0.2 * np.cos(5 * lon_grid)
    is_ocean = (lon_grid - lon_min) / (lon_max - lon_min) > coastline

    # Land topography
    land_elev = 500 + 1500 * np.sin(10 * lat_grid) * np.cos(8 * lon_grid)
    land_elev += 500 * np.sin(20 * lon_grid)
    land_elev = np.maximum(land_elev, 0)

    # Ocean bathymetry
    if include_bathymetry:
        ocean_depth = -2000 - 2000 * np.sin(5 * lon_grid) * np.cos(7 * lat_grid)
        ocean_depth -= 1000 * np.sin(15 * lat_grid)
        ocean_depth = np.minimum(ocean_depth, -100)
    else:
        ocean_depth = np.zeros_like(land_elev)

    # Combine
    elevation = np.where(is_ocean, ocean_depth, land_elev)

    # Add random noise
    noise = np.random.randn(n_lat, n_lon) * 50
    elevation += noise

    return DEMGrid(
        elevation,
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        nodata_value=-9999.0,
        name="GEBCO_TEST",
    )


def create_test_earth2014_dem(
    lat_min: float = np.radians(35.0),
    lat_max: float = np.radians(40.0),
    lon_min: float = np.radians(-125.0),
    lon_max: float = np.radians(-120.0),
    layer: str = "SUR",
    resolution_arcsec: float = 60.0,
    seed: Optional[int] = 42,
) -> DEMGrid:
    """Create synthetic Earth2014-like DEM for testing.

    Generates a synthetic terrain mimicking Earth2014 characteristics,
    useful for testing without requiring actual data files.

    Parameters
    ----------
    lat_min : float, optional
        Minimum latitude in radians. Default is 35°N.
    lat_max : float, optional
        Maximum latitude in radians. Default is 40°N.
    lon_min : float, optional
        Minimum longitude in radians. Default is 125°W.
    lon_max : float, optional
        Maximum longitude in radians. Default is 120°W.
    layer : str, optional
        Layer type to simulate. Default is "SUR".
    resolution_arcsec : float, optional
        Grid resolution in arc-seconds. Default is 60.0 (1 arc-min).
    seed : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    DEMGrid
        Synthetic DEM mimicking Earth2014 characteristics.
    """
    if seed is not None:
        np.random.seed(seed)

    # Compute grid dimensions
    d_lat = np.radians(resolution_arcsec / 3600)
    d_lon = np.radians(resolution_arcsec / 3600)

    n_lat = max(2, int(np.ceil((lat_max - lat_min) / d_lat)) + 1)
    n_lon = max(2, int(np.ceil((lon_max - lon_min) / d_lon)) + 1)

    # Create coordinate arrays
    lats = np.linspace(lat_min, lat_max, n_lat)
    lons = np.linspace(lon_min, lon_max, n_lon)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # Generate base topography
    base_elev = 500 + 1500 * np.sin(10 * lat_grid) * np.cos(8 * lon_grid)
    base_elev += 500 * np.sin(20 * lon_grid) + 300 * np.cos(15 * lat_grid)

    if layer == "SUR":
        # Physical surface: positive values only (0 over oceans)
        elevation = np.maximum(base_elev, 0)
    elif layer == "BED":
        # Bedrock: can be negative (below sea level)
        elevation = base_elev - 200  # Bedrock slightly below surface
    elif layer == "TBI":
        # Topography, bedrock, ice: mixed representation
        elevation = base_elev
    elif layer == "RET":
        # Rock-equivalent: adjusted for density
        elevation = base_elev * 0.9  # Simplified approximation
    elif layer == "ICE":
        # Ice thickness: only in certain regions
        # Simulate some ice coverage at high latitudes
        ice_coverage = lat_grid > np.radians(38.0)
        elevation = np.where(ice_coverage, 500 + 200 * np.random.rand(n_lat, n_lon), 0)
    else:
        elevation = base_elev

    # Add random noise
    noise = np.random.randn(n_lat, n_lon) * 30
    elevation += noise

    return DEMGrid(
        elevation,
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        nodata_value=-9999.0,
        name=f"Earth2014_TEST_{layer}",
    )


def get_gebco_metadata(version: str = "GEBCO2025") -> GEBCOMetadata:
    """Get metadata for a GEBCO version.

    Parameters
    ----------
    version : str
        GEBCO version.

    Returns
    -------
    GEBCOMetadata
        Metadata about the dataset.
    """
    if version not in GEBCO_PARAMETERS:
        raise ValueError(f"Unknown GEBCO version: {version}")

    params = GEBCO_PARAMETERS[version]
    return GEBCOMetadata(
        version=version,
        resolution_arcsec=params["resolution_arcsec"],
        lat_min=np.radians(-90.0),
        lat_max=np.radians(90.0),
        lon_min=np.radians(-180.0),
        lon_max=np.radians(180.0),
        source=params["url"],
    )


def get_earth2014_metadata(layer: str = "SUR") -> Earth2014Metadata:
    """Get metadata for an Earth2014 layer.

    Parameters
    ----------
    layer : str
        Layer type.

    Returns
    -------
    Earth2014Metadata
        Metadata about the dataset.
    """
    if layer not in EARTH2014_PARAMETERS:
        raise ValueError(f"Unknown Earth2014 layer: {layer}")

    params = EARTH2014_PARAMETERS[layer]
    return Earth2014Metadata(
        layer=layer,
        description=params["description"],
        resolution_arcsec=EARTH2014_RESOLUTION_ARCSEC,
        lat_min=np.radians(-90.0),
        lat_max=np.radians(90.0),
        lon_min=np.radians(-180.0),
        lon_max=np.radians(180.0),
    )


__all__ = [
    # Parameters
    "GEBCO_PARAMETERS",
    "EARTH2014_PARAMETERS",
    # Metadata types
    "GEBCOMetadata",
    "Earth2014Metadata",
    # Data directory
    "get_data_dir",
    # Loading functions
    "load_gebco",
    "load_earth2014",
    # Test data generation
    "create_test_gebco_dem",
    "create_test_earth2014_dem",
    # Metadata functions
    "get_gebco_metadata",
    "get_earth2014_metadata",
    # Parsing functions (for advanced use)
    "parse_gebco_netcdf",
    "parse_earth2014_binary",
]
