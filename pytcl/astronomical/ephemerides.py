"""
JPL Ephemerides for High-Precision Celestial Mechanics

This module provides access to JPL Development Ephemeris (DE) files for computing
high-precision positions and velocities of celestial bodies (Sun, Moon, planets).

The module leverages the jplephem library, which provides optimized Fortran-based
interpolation of ephemeris kernels. Multiple DE versions are supported (DE405,
DE430, DE432s, DE440).

Constants
---------
AU_PER_KM : float
    Astronomical Unit in kilometers (1 AU = 149597870.7 km)
KM_PER_DAY_TO_AU_PER_DAY : float
    Conversion factor for velocity from km/day to AU/day

Examples
--------
>>> from pytcl.astronomical.ephemerides import DEEphemeris
>>>
>>> # Load ephemeris (auto-downloads if needed)
>>> eph = DEEphemeris(version='DE440')  # doctest: +SKIP
>>>
>>> # Query Sun position relative to the Solar System Barycenter (AU).
>>> # The Sun orbits the SSB within ~1-2 solar radii, so this is small.
>>> jd = 2451545.0  # J2000.0
>>> r_sun, v_sun = eph.sun_position(jd)  # doctest: +SKIP
>>> print(f"Sun distance from SSB: {np.linalg.norm(r_sun):.6f} AU")  # doctest: +SKIP
Sun distance from SSB: 0.007668 AU
>>>
>>> # Query Moon position
>>> r_moon, v_moon = eph.moon_position(jd)  # doctest: +SKIP

Notes
-----
- Ephemeris files are auto-downloaded to ~/.jplephem/ on first use
- Time input is Julian Day (JD) in Terrestrial Time (TT) scale
- Positions returned in AU, velocities in AU/day in ICRF frame,
  relative to the Solar System Barycenter (SSB) unless stated otherwise
- For highest precision, use DE440 (latest release) or DE430 (2013);
  DE432s trades span for size (1950-2050 only, not higher precision)

References
----------
- Standish, E. M. (1995). "Report of the IAU WGAS Sub-group on
  Numerical Standards". In Highlights of Astronomy (Vol. 10).
- Folkner, W. M., Williams, J. G., Boggs, D. H., Park, R. S., &
  Kuchynka, P. (2014). "The Planetary and Lunar Ephemeris DE430 and DE431".
  Interplanetary Network Progress Report, 42(196), 1-81.

"""

from typing import Any, ClassVar, Literal, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from pytcl.core.exceptions import DependencyError
from pytcl.core.optional_deps import DISTRIBUTION_NAME

# Constants for unit conversion
AU_PER_KM = 1.0 / 149597870.7  # 1 AU in km
KM_PER_DAY_TO_AU_PER_DAY = AU_PER_KM  # velocity conversion factor
# IAU 1976 mean obliquity at J2000.0 (84381.448"), JPL's "ecliptic of J2000".
EPSILON_J2000 = float(np.deg2rad(84381.448 / 3600.0))


def _combine_segments(
    segment_a: Any, segment_b: Any, jd: float, jd2: float, sign: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Compose two SPK segments: ``segment_a + sign * segment_b``.

    Used to chain segments for a body/frame pair the kernel has no direct
    entry for, e.g. SSB->EMB + EMB->Earth, or EMB->Moon - EMB->Earth.
    """
    pos_a, vel_a = segment_a.compute_and_differentiate(jd, jd2)
    pos_b, vel_b = segment_b.compute_and_differentiate(jd, jd2)
    position = np.array(pos_a) + sign * np.array(pos_b)
    velocity = np.array(vel_a) + sign * np.array(vel_b)
    return position, velocity


__all__ = [
    "DEEphemeris",
    "sun_position",
    "moon_position",
    "planet_position",
    "barycenter_position",
]


class DEEphemeris:
    """High-precision JPL Development Ephemeris kernel wrapper.

    This class manages access to JPL ephemeris files and provides methods
    for querying positions and velocities of celestial bodies.

    Parameters
    ----------
    version : {'DE405', 'DE430', 'DE432s', 'DE440'}, optional
        Ephemeris version to load. Default is 'DE440' (latest).

        - DE440: Latest JPL release (2020), covers 1550-2650
        - DE432s: Short-span version (2013) -- the "s" denotes the reduced
          time range, not extra precision; covers 1950-2050 per NAIF's
          generic_kernels/spk/planets/aareadme.txt (full-span DE432 covers
          1550-2650)
        - DE430: Earlier release (2013), covers 1550-2650
        - DE405: Older version (1998), compact, covers 1600-2200

    Attributes
    ----------
    version : str
        Ephemeris version identifier
    kernel : jplephem.SpiceKernel
        Loaded ephemeris kernel object
    _cache : dict
        Cache for frequently accessed positions

    Raises
    ------
    DependencyError
        If jplephem is not installed
    ValueError
        If version is not recognized

    Examples
    --------
    >>> eph = DEEphemeris(version='DE440')  # doctest: +SKIP
    >>> r_sun, v_sun = eph.sun_position(2451545.0)  # doctest: +SKIP

    """

    # Valid ephemeris versions
    _VALID_VERSIONS: ClassVar[set[str]] = {"DE405", "DE430", "DE432s", "DE440"}

    # Supported bodies and their DE IDs
    # See: https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/naif_ids.html
    _BODY_IDS: ClassVar[dict[str, int]] = {
        "mercury": 1,
        "venus": 2,
        # 399 is the correct NAIF id but, unlike every other entry here,
        # has no direct kernel[0, id] segment; planet_position() special-
        # cases "earth" to chain through the EMB instead of indexing it.
        "earth": 399,
        "moon": 301,
        "mars": 4,
        "jupiter": 5,
        "saturn": 6,
        "uranus": 7,
        "neptune": 8,
        "pluto": 9,
        "sun": 10,
        "earth_moon_barycenter": 3,
        "solar_system_barycenter": 0,
    }

    def close(self) -> None:
        """Release the ephemeris kernel file handle.

        Examples
        --------
        The example is skipped in CI: constructing the ephemeris
        downloads the DE440 kernel on first use.

        >>> eph = DEEphemeris()  # doctest: +SKIP
        >>> eph.close()  # doctest: +SKIP
        """
        kernel_file = getattr(self, "_kernel_file", None)
        if kernel_file is not None and not kernel_file.closed:
            kernel_file.close()
        self._kernel_file = None
        self._kernel = None

    def __del__(self) -> None:
        self.close()

    def __init__(self, version: str = "DE440") -> None:
        """Initialize ephemeris kernel.

        Parameters
        ----------
        version : str, optional
            Ephemeris version (default: 'DE440')

        """
        if version not in self._VALID_VERSIONS:
            raise ValueError(
                f"Ephemeris version must be one of {self._VALID_VERSIONS}, "
                f"got '{version}'"
            )

        try:
            import jplephem
        except ImportError as e:
            raise DependencyError(
                "jplephem is required for ephemeris access.",
                package="jplephem",
                feature="JPL ephemeris access",
                install_command=f"pip install {DISTRIBUTION_NAME}[astronomy]",
            ) from e

        self.version = version
        self._jplephem = jplephem
        self._kernel: Optional[object] = None
        self._kernel_file: Optional[Any] = None
        self._cache: dict[str, Any] = {}

    @property
    def kernel(self) -> Optional[object]:
        """Lazy-load ephemeris kernel on first access.

        Note: This requires jplephem to be installed and the kernel file
        to be available locally or downloadable from the JPL servers.
        """
        if self._kernel is None:
            try:
                # Try to load using jplephem SPK module
                import os
                import urllib.request

                from jplephem.daf import DAF
                from jplephem.spk import SPK

                # Try to construct kernel filename
                kernel_name = f"de{self.version[2:]}.bsp"
                kernel_url = f"https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/{kernel_name}"

                # Try to download if not exists
                kernel_path = os.path.expanduser(f"~/.jplephem/{kernel_name}")
                os_dir = os.path.dirname(kernel_path)
                if not os.path.exists(os_dir):
                    os.makedirs(os_dir, exist_ok=True)

                if not os.path.exists(kernel_path):
                    try:
                        urllib.request.urlretrieve(kernel_url, kernel_path)
                    except Exception as e:
                        raise RuntimeError(
                            f"Could not download ephemeris kernel from {kernel_url}. "
                            f"Please download manually and place at {kernel_path}"
                        ) from e

                # Load the kernel using DAF and SPK; keep the file
                # handle so close() can release it.
                self._kernel_file = open(kernel_path, "rb")
                daf = DAF(self._kernel_file)
                self._kernel = SPK(daf)

            except Exception as e:
                raise RuntimeError(
                    f"Failed to load ephemeris kernel for version {self.version}. "
                    f"Ensure jplephem is installed and kernel files are accessible. "
                    f"Error: {str(e)}"
                ) from e

        return self._kernel

    def sun_position(
        self,
        jd: float,
        frame: Literal["icrf", "ecliptic"] = "icrf",
        jd2: float = 0.0,
    ) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Compute Sun position and velocity.

        Parameters
        ----------
        jd : float
            Julian date in TDB (barycentric dynamical time), the ephemeris'
            time argument; TT differs from it by under 2 ms.
        frame : {'icrf', 'ecliptic'}, optional
            Coordinate frame (default: 'icrf').
            - 'icrf': International Celestial Reference Frame
            - 'ecliptic': Ecliptic coordinate system (J2000.0)
        jd2 : float, optional
            Second part of a two-part Julian date (default 0.0); the date is
            ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
            near the present resolves about 40 microseconds, up to 2 m of
            Mercury's motion; splitting keeps the full resolution.

        Returns
        -------
        position : ndarray, shape (3,)
            Sun position in AU
        velocity : ndarray, shape (3,)
            Sun velocity in AU/day

        Notes
        -----
        The Sun's position is computed relative to the Solar System Barycenter
        (SSB) in the ICRF frame.

        Examples
        --------
        >>> eph = DEEphemeris()  # doctest: +SKIP
        >>> r, v = eph.sun_position(2451545.0)  # doctest: +SKIP
        >>> print(f"Distance from SSB: {np.linalg.norm(r):.6f} AU")  # doctest: +SKIP
        Distance from SSB: 0.007668 AU

        """
        # Sun position relative to SSB (in km)
        segment = self.kernel[0, 10]
        position, velocity = segment.compute_and_differentiate(jd, jd2)

        # Convert from km to AU
        position = np.array(position) * AU_PER_KM
        velocity = np.array(velocity) * KM_PER_DAY_TO_AU_PER_DAY

        if frame == "ecliptic":
            from . import reference_frames

            position = reference_frames.equatorial_to_ecliptic(position, EPSILON_J2000)
            velocity = reference_frames.equatorial_to_ecliptic(velocity, EPSILON_J2000)

        return position, velocity

    def moon_position(
        self,
        jd: float,
        frame: Literal["icrf", "ecliptic", "earth_centered"] = "icrf",
        jd2: float = 0.0,
    ) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Compute Moon position and velocity.

        Parameters
        ----------
        jd : float
            Julian date in TDB (barycentric dynamical time), the ephemeris'
            time argument; TT differs from it by under 2 ms.
        frame : {'icrf', 'ecliptic', 'earth_centered'}, optional
            Coordinate frame (default: 'icrf').
            - 'icrf': Moon position relative to Solar System Barycenter
            - 'ecliptic': Ecliptic coordinates
            - 'earth_centered': Position relative to Earth
        jd2 : float, optional
            Second part of a two-part Julian date (default 0.0); the date is
            ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
            near the present resolves about 40 microseconds, up to 2 m of
            Mercury's motion; splitting keeps the full resolution.

        Returns
        -------
        position : ndarray, shape (3,)
            Moon position in AU (or relative to Earth for 'earth_centered')
        velocity : ndarray, shape (3,)
            Moon velocity in AU/day

        Notes
        -----
        By default, returns Moon position relative to the Solar System Barycenter.
        Use frame='earth_centered' for geocentric coordinates.

        Examples
        --------
        >>> eph = DEEphemeris()  # doctest: +SKIP
        >>> r, v = eph.moon_position(2451545.0, frame='earth_centered')  # doctest: +SKIP

        """
        if frame == "earth_centered":
            # Moon relative to Earth: 3->301 alone is EMB->Moon, which
            # overshoots Earth by the EMB->Earth offset (~4900 km), so
            # subtract 3->399 to land on the Earth-Moon vector.
            position, velocity = _combine_segments(
                self.kernel[3, 301], self.kernel[3, 399], jd, jd2, sign=-1.0
            )
        else:
            # Moon relative to SSB: SSB->EMB + EMB->Moon.
            position, velocity = _combine_segments(
                self.kernel[0, 3], self.kernel[3, 301], jd, jd2, sign=1.0
            )

        # Convert from km to AU
        position = np.array(position) * AU_PER_KM
        velocity = np.array(velocity) * KM_PER_DAY_TO_AU_PER_DAY

        if frame == "ecliptic":
            from . import reference_frames

            position = reference_frames.equatorial_to_ecliptic(position, EPSILON_J2000)
            velocity = reference_frames.equatorial_to_ecliptic(velocity, EPSILON_J2000)

        return position, velocity

    def planet_position(
        self,
        planet: Literal[
            "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune"
        ],
        jd: float,
        frame: Literal["icrf", "ecliptic"] = "icrf",
        jd2: float = 0.0,
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Compute planet position and velocity.

        Parameters
        ----------
        planet : str
            Planet name: 'mercury', 'venus', 'mars', 'jupiter', 'saturn',
            'uranus', 'neptune'
        jd : float
            Julian date in TDB (barycentric dynamical time), the ephemeris'
            time argument; TT differs from it by under 2 ms.
        frame : {'icrf', 'ecliptic'}, optional
            Coordinate frame (default: 'icrf')
        jd2 : float, optional
            Second part of a two-part Julian date (default 0.0); the date is
            ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
            near the present resolves about 40 microseconds, up to 2 m of
            Mercury's motion; splitting keeps the full resolution.

        Returns
        -------
        position : ndarray, shape (3,)
            Planet position in AU
        velocity : ndarray, shape (3,)
            Planet velocity in AU/day

        Raises
        ------
        ValueError
            If planet name is not recognized, or if planet is 'moon' --
            DE kernels have no direct SSB->Moon segment; use moon_position().

        Examples
        --------
        >>> eph = DEEphemeris()  # doctest: +SKIP
        >>> r, v = eph.planet_position('mars', 2451545.0)  # doctest: +SKIP

        """
        planet_lower = planet.lower()
        if planet_lower not in self._BODY_IDS or planet_lower == "sun":
            raise ValueError(
                f"Planet must be one of {set(self._BODY_IDS.keys()) - {'sun', 'moon'}}, "
                f"got '{planet}'"
            )
        if planet_lower == "moon":
            raise ValueError(
                "planet_position() has no direct SSB->Moon segment for "
                "'moon'; use moon_position() instead."
            )

        if planet_lower == "earth":
            # DE440 has no direct 0->399 segment; chain through the EMB
            # the same way moon_position()'s icrf branch does.
            position, velocity = _combine_segments(
                self.kernel[0, 3], self.kernel[3, 399], jd, jd2, sign=1.0
            )
        else:
            planet_id = self._BODY_IDS[planet_lower]
            segment = self.kernel[0, planet_id]
            position, velocity = segment.compute_and_differentiate(jd, jd2)

        # Convert from km to AU
        position = np.array(position) * AU_PER_KM
        velocity = np.array(velocity) * KM_PER_DAY_TO_AU_PER_DAY

        if frame == "ecliptic":
            from . import reference_frames

            position = reference_frames.equatorial_to_ecliptic(position, EPSILON_J2000)
            velocity = reference_frames.equatorial_to_ecliptic(velocity, EPSILON_J2000)

        return position, velocity

    def barycenter_position(
        self, body: str, jd: float, jd2: float = 0.0
    ) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Compute position of any body relative to Solar System Barycenter.

        Parameters
        ----------
        body : str
            Body name ('sun', 'moon', 'mercury', ..., 'neptune')
        jd : float
            Julian date in TDB (barycentric dynamical time), the ephemeris'
            time argument; TT differs from it by under 2 ms.
        jd2 : float, optional
            Second part of a two-part Julian date (default 0.0); the date is
            ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
            near the present resolves about 40 microseconds, up to 2 m of
            Mercury's motion; splitting keeps the full resolution.

        Returns
        -------
        position : ndarray, shape (3,)
            Position in AU
        velocity : ndarray, shape (3,)
            Velocity in AU/day

        """
        if body.lower() == "sun":
            return self.sun_position(jd, jd2=jd2)
        elif body.lower() == "moon":
            return self.moon_position(jd, frame="icrf", jd2=jd2)
        else:
            return self.planet_position(body, jd, jd2=jd2)

    def clear_cache(self) -> None:
        """Clear internal position cache."""
        self._cache.clear()


# Module-level convenience functions

_default_eph: Optional[DEEphemeris] = None


def _get_default_ephemeris() -> DEEphemeris:
    """Get or create default ephemeris instance."""
    global _default_eph
    if _default_eph is None:
        _default_eph = DEEphemeris(version="DE440")
    return _default_eph


def sun_position(
    jd: float, frame: Literal["icrf", "ecliptic"] = "icrf", jd2: float = 0.0
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Convenience function: Compute Sun position and velocity.

    Parameters
    ----------
    jd : float
        Julian date in TDB (barycentric dynamical time), the ephemeris'
        time argument; TT differs from it by under 2 ms.
    frame : {'icrf', 'ecliptic'}, optional
        Coordinate frame (default: 'icrf')
    jd2 : float, optional
        Second part of a two-part Julian date (default 0.0); the date is
        ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
        near the present resolves about 40 microseconds, up to 2 m of
        Mercury's motion; splitting keeps the full resolution.

    Returns
    -------
    position : ndarray, shape (3,)
        Sun position in AU
    velocity : ndarray, shape (3,)
        Sun velocity in AU/day

    Examples
    --------
    >>> r, v = sun_position(2451545.0)  # J2000.0  # doctest: +SKIP
    >>> np.linalg.norm(r)  # Distance from SSB  # doctest: +SKIP
    0.00...

    See Also
    --------
    DEEphemeris.sun_position : Full ephemeris class with caching

    """
    return _get_default_ephemeris().sun_position(jd, frame=frame, jd2=jd2)


def moon_position(
    jd: float,
    frame: Literal["icrf", "ecliptic", "earth_centered"] = "icrf",
    jd2: float = 0.0,
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Convenience function: Compute Moon position and velocity.

    Parameters
    ----------
    jd : float
        Julian date in TDB (barycentric dynamical time), the ephemeris'
        time argument; TT differs from it by under 2 ms.
    frame : {'icrf', 'ecliptic', 'earth_centered'}, optional
        Coordinate frame (default: 'icrf')
    jd2 : float, optional
        Second part of a two-part Julian date (default 0.0); the date is
        ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
        near the present resolves about 40 microseconds, up to 2 m of
        Mercury's motion; splitting keeps the full resolution.

    Returns
    -------
    position : ndarray, shape (3,)
        Moon position in AU
    velocity : ndarray, shape (3,)
        Moon velocity in AU/day

    Examples
    --------
    >>> r, v = moon_position(2451545.0, 'earth_centered')  # doctest: +SKIP
    >>> np.linalg.norm(r) * 149597870.7  # Distance in km  # doctest: +SKIP
    402...

    See Also
    --------
    DEEphemeris.moon_position : Full ephemeris class with caching

    """
    return _get_default_ephemeris().moon_position(jd, frame=frame, jd2=jd2)


def planet_position(
    planet: Literal[
        "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune"
    ],
    jd: float,
    frame: Literal["icrf", "ecliptic"] = "icrf",
    jd2: float = 0.0,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Convenience function: Compute planet position and velocity.

    Parameters
    ----------
    planet : str
        Planet name
    jd : float
        Julian date in TDB (barycentric dynamical time), the ephemeris'
        time argument; TT differs from it by under 2 ms.
    frame : {'icrf', 'ecliptic'}, optional
        Coordinate frame (default: 'icrf')
    jd2 : float, optional
        Second part of a two-part Julian date (default 0.0); the date is
        ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
        near the present resolves about 40 microseconds, up to 2 m of
        Mercury's motion; splitting keeps the full resolution.

    Returns
    -------
    position : ndarray, shape (3,)
        Planet position in AU
    velocity : ndarray, shape (3,)
        Planet velocity in AU/day

    See Also
    --------
    DEEphemeris.planet_position : Full ephemeris class with caching

    """
    return _get_default_ephemeris().planet_position(planet, jd, frame=frame, jd2=jd2)


def barycenter_position(
    body: str, jd: float, jd2: float = 0.0
) -> Tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Convenience function: Position relative to Solar System Barycenter.

    Parameters
    ----------
    body : str
        Body name ('sun', 'moon', 'mercury', ..., 'neptune')
    jd : float
        Julian date in TDB (barycentric dynamical time), the ephemeris'
        time argument; TT differs from it by under 2 ms.
    jd2 : float, optional
        Second part of a two-part Julian date (default 0.0); the date is
        ``jd + jd2``, as MATLAB's ``readJPLEphem`` takes it. A single float
        near the present resolves about 40 microseconds, up to 2 m of
        Mercury's motion; splitting keeps the full resolution.

    Returns
    -------
    position : ndarray, shape (3,)
        Position in AU
    velocity : ndarray, shape (3,)
        Velocity in AU/day

    Examples
    --------
    >>> r, v = barycenter_position('mars', 2451545.0)  # doctest: +SKIP
    >>> np.linalg.norm(r)  # Mars distance from SSB  # doctest: +SKIP
    1.4...

    """
    return _get_default_ephemeris().barycenter_position(body, jd, jd2)
