"""
Advanced Reference Frame Transformations

This example demonstrates advanced reference frame transformations including:
- PEF (Pseudo-Earth Fixed) frame for intermediate processing
- SEZ (South-East-Zenith) horizon-relative frame for observations
- Earth observation and antenna pointing applications

The reference frame transformation chain:
  GCRF (inertial) -> MOD (precession) -> TOD (nutation) -> PEF (rotation)
                                                              |
                                                              v
                                                           ITRF (Earth-fixed)
                                                              ^
                                                              |
                                                        (+ polar motion)

SEZ is useful for:
- Radar and antenna azimuth/elevation calculations
- Line-of-sight observations
- Sensor target tracking from ground stations
"""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.subplots as sp

from pytcl.astronomical import (
    OrbitalElements,
    kepler_propagate_state,
    orbital_elements_to_state,
)
from pytcl.astronomical.reference_frames import (
    gcrf_to_itrf,
    gcrf_to_pef,
    pef_to_gcrf,
)
from pytcl.astronomical.time_systems import cal_to_jd, jd_to_cal, utc_to_tt
from pytcl.coordinate_systems.conversions.geodetic import (
    WGS84,
    ecef2sez,
    geodetic2ecef,
    geodetic2sez,
)

SHOW_PLOTS = os.environ.get("PYTCL_SHOW_PLOTS", "1") != "0"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def azimuth_elevation(sez: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth (from north, clockwise) and elevation, in degrees, from SEZ vectors.

    Parameters
    ----------
    sez : ndarray
        SEZ vector(s) [south, east, zenith], shape (3,) or (3, N).

    Returns
    -------
    azimuth : ndarray
        Azimuth in [0, 360) degrees.
    elevation : ndarray
        Elevation above the local horizontal plane in degrees.
    """
    south, east, zenith = sez
    azimuth = np.degrees(np.arctan2(east, -south)) % 360.0
    elevation = np.degrees(np.arctan2(zenith, np.hypot(south, east)))
    return azimuth, elevation


def example_pef_intermediate_frame():
    """
    Demonstrate PEF as an intermediate frame between GCRF and ITRF.

    PEF excludes polar motion compared to ITRF, making it useful for:
    - Intermediate calculations
    - Separating Earth rotation from polar motion effects
    - Legacy systems and comparisons
    """
    print("=" * 80)
    print("Example 1: PEF Intermediate Frame")
    print("=" * 80)

    # Sample position in GCRF (e.g., geostationary satellite)
    r_gcrf = np.array([42164.0, 0.0, 0.0])  # GEO orbit at Earth equator, km

    # Date: 2024-01-01 12:00:00 UTC
    year, month, day, hour, minute, second = 2024, 1, 1, 12, 0, 0
    jd_utc = cal_to_jd(year, month, day, hour, minute, second)
    jd_ut1 = jd_utc  # UT1 taken equal to UTC; |UT1 - UTC| < 0.9 s
    jd_tt = utc_to_tt(year, month, day, hour, minute, second)

    # Polar motion of 1e-6 rad (~0.2 arcsec), the typical size of the pole offset
    xp = 1.0e-6
    yp = -1.0e-6

    # Transform GCRF -> PEF (no polar motion)
    r_pef = gcrf_to_pef(r_gcrf, jd_ut1, jd_tt)

    # Transform GCRF -> ITRF (includes polar motion)
    r_itrf = gcrf_to_itrf(r_gcrf, jd_ut1, jd_tt, xp, yp)

    print(f"Position in GCRF:  {r_gcrf}")
    print(f"Position in PEF:   {r_pef}")
    print(f"Position in ITRF:  {r_itrf}")

    # Polar motion effect
    polar_motion_effect = np.linalg.norm(r_itrf - r_pef)
    print(
        f"\nPolar motion effect (PEF vs ITRF difference): {polar_motion_effect:.4f} km"
    )
    print(f"Relative effect: {100 * polar_motion_effect / np.linalg.norm(r_gcrf):.6f}%")

    # Verify roundtrip
    r_gcrf_back = pef_to_gcrf(r_pef, jd_ut1, jd_tt)
    roundtrip_error = np.linalg.norm(r_gcrf_back - r_gcrf)
    print(f"\nRoundtrip error (GCRF -> PEF -> GCRF): {roundtrip_error:.2e} km")


def example_sez_radar_observations():
    """
    Demonstrate SEZ frame for radar observations and antenna targeting.

    Application: Ground-based radar observing a satellite
    """
    print("\n" + "=" * 80)
    print("Example 2: SEZ Frame for Radar Observations")
    print("=" * 80)

    # Ground station (Longitude, Latitude, Altitude)
    station_name = "Tracking Station"
    lat_station = np.radians(40.0)  # 40° N
    lon_station = np.radians(-105.0)  # 105° W (Colorado)
    alt_station = 1655.0  # meters (Denver area)

    print(f"\n{station_name}:")
    print(f"  Latitude:  {np.degrees(lat_station):.2f}°")
    print(f"  Longitude: {np.degrees(lon_station):.2f}°")
    print(f"  Altitude:  {alt_station:.0f} m")

    # Satellite position (example: LEO satellite)
    # Position in geodetic coordinates
    lat_satellite = np.radians(42.5)
    lon_satellite = np.radians(-103.5)
    alt_satellite = 400_000  # 400 km altitude

    # Convert satellite position to SEZ relative to station
    sez_position = geodetic2sez(
        lat_satellite,
        lon_satellite,
        alt_satellite,
        lat_station,
        lon_station,
        alt_station,
    )

    print(f"\nSatellite position in SEZ:")
    print(f"  South component:  {sez_position[0] / 1000:8.2f} km")
    print(f"  East component:   {sez_position[1] / 1000:8.2f} km")
    print(f"  Zenith component: {sez_position[2] / 1000:8.2f} km")

    # Compute range, azimuth, elevation
    range_km = np.linalg.norm(sez_position) / 1000

    azimuth, elevation = azimuth_elevation(sez_position)

    print(f"\nRadar observation parameters:")
    print(f"  Range:     {range_km:8.2f} km")
    print(f"  Azimuth:   {azimuth:8.2f}° (from north, clockwise)")
    print(f"  Elevation: {elevation:8.2f}°")

    # Check if satellite is above horizon (elevation > 0)
    is_visible = elevation > 0
    print(
        f"  Visible:   {'Yes' if is_visible else 'No'} (elevation {'above' if is_visible else 'below'} horizon)"
    )


def example_leo_satellite_tracking():
    """
    Track a propagated LEO satellite through its best pass over a station.

    A circular 408 km, 51.6 deg orbit is propagated for one day with
    two-body Kepler propagation, rotated from GCRF to ITRF, and converted to
    SEZ relative to the station. The pass with the highest peak elevation is
    then resampled from rise to set.
    """
    print("\n" + "=" * 80)
    print("Example 3: LEO Satellite Pass Over Tracking Station")
    print("=" * 80)

    lat_station = np.radians(39.74)
    lon_station = np.radians(-104.99)
    alt_station = 1609.0  # meters
    station_ecef = geodetic2ecef(lat_station, lon_station, alt_station)

    epoch = (2024, 1, 1, 12, 0, 0)
    jd_utc0 = cal_to_jd(*epoch)
    jd_tt0 = utc_to_tt(*epoch)

    elements = OrbitalElements(
        a=WGS84.a / 1e3 + 408.0,
        e=0.0,
        i=np.radians(51.6),
        raan=0.0,
        omega=0.0,
        nu=0.0,
    )
    state0 = orbital_elements_to_state(elements)

    def look_angles(t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Azimuth (deg), elevation (deg) and range (km) at seconds past epoch."""
        sez = np.empty((3, len(t_s)))
        for k, t in enumerate(t_s):
            r_gcrf = kepler_propagate_state(state0, t).r
            # UT1 is taken equal to UTC; |UT1 - UTC| < 0.9 s.
            r_itrf = gcrf_to_itrf(r_gcrf, jd_utc0 + t / 86400, jd_tt0 + t / 86400)
            sez[:, k] = ecef2sez(r_itrf * 1e3, lat_station, lon_station, station_ecef)
        azimuth, elevation = azimuth_elevation(sez)
        return azimuth, elevation, np.linalg.norm(sez, axis=0) / 1e3

    t_coarse = np.arange(0.0, 86400.0, 10.0)
    _, el_coarse, _ = look_angles(t_coarse)
    visible = el_coarse > 0.0
    rises = np.flatnonzero(~visible[:-1] & visible[1:])
    sets = np.flatnonzero(visible[:-1] & ~visible[1:])
    passes = [(r, s) for r in rises for s in sets[sets > r][:1]]
    rise, set_ = max(passes, key=lambda p: el_coarse[p[0] : p[1] + 1].max())
    print(f"\nVisible passes in 24 h after epoch: {len(passes)}")

    t_fine = np.arange(t_coarse[rise], t_coarse[set_ + 1] + 1.0, 2.0)
    azimuth_pass, elevation_pass, range_pass = look_angles(t_fine)
    above = elevation_pass >= 0.0
    t_fine = t_fine[above]
    azimuth_pass = azimuth_pass[above]
    elevation_pass = elevation_pass[above]
    range_pass = range_pass[above]
    t_pass = (t_fine - t_fine[0]) / 60.0

    max_el_idx = int(np.argmax(elevation_pass))
    aos = jd_to_cal(jd_utc0 + t_fine[0] / 86400)
    los = jd_to_cal(jd_utc0 + t_fine[-1] / 86400)

    print(
        f"Best pass over {np.degrees(lat_station):.2f} deg, "
        f"{np.degrees(lon_station):.2f} deg:"
    )
    for label, (y, mo, d, h, mi, sec) in (("Rise", aos), ("Set", los)):
        print(
            f"  {label + ' (UTC):':<19}{y}-{mo:02d}-{d:02d} {h:02d}:{mi:02d}:{sec:04.1f}"
        )
    print(f"  Duration:          {t_pass[-1]:.1f} min")
    print(f"  Maximum elevation: {elevation_pass[max_el_idx]:.2f} deg")
    print(f"  Azimuth at max el: {azimuth_pass[max_el_idx]:.2f} deg (from north)")
    print(f"  Minimum range:     {range_pass.min():.1f} km")

    fig = sp.make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Elevation Angle",
            "Azimuth Angle (from north)",
            "Slant Range",
            "Sky Plot (radius = 90 deg - elevation)",
        ),
        specs=[
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "scatterpolar"}],
        ],
    )

    for row, col, y, name, color in (
        (1, 1, elevation_pass, "Elevation", "blue"),
        (1, 2, azimuth_pass, "Azimuth", "red"),
        (2, 1, range_pass, "Range", "green"),
    ):
        fig.add_trace(
            go.Scatter(
                x=t_pass, y=y, mode="lines", name=name, line=dict(color=color, width=2)
            ),
            row=row,
            col=col,
        )

    fig.add_trace(
        go.Scatterpolar(
            r=90.0 - elevation_pass,
            theta=azimuth_pass,
            mode="lines",
            name="Satellite Pass",
            line=dict(color="blue", width=2),
        ),
        row=2,
        col=2,
    )
    for idx, name, marker in (
        (0, "Rise", dict(size=10, color="green")),
        (max_el_idx, "Max Elevation", dict(size=15, color="red", symbol="star")),
        (-1, "Set", dict(size=10, color="red", symbol="x")),
    ):
        fig.add_trace(
            go.Scatterpolar(
                r=[90.0 - elevation_pass[idx]],
                theta=[azimuth_pass[idx]],
                mode="markers",
                name=name,
                marker=marker,
                showlegend=False,
            ),
            row=2,
            col=2,
        )

    for row, col, title in (
        (1, 1, "Elevation (deg)"),
        (1, 2, "Azimuth (deg)"),
        (2, 1, "Range (km)"),
    ):
        fig.update_xaxes(title_text="Time since rise (min)", row=row, col=col)
        fig.update_yaxes(title_text=title, row=row, col=col)

    fig.update_polars(
        radialaxis=dict(range=[0, 90], ticksuffix="°"),
        angularaxis=dict(rotation=90, direction="clockwise", ticksuffix="°"),
        row=2,
        col=2,
    )
    fig.update_layout(
        title_text=(
            "LEO Satellite Pass (408 km, 51.6 deg, two-body propagation) over Denver"
        ),
        height=800,
        hovermode="closest",
    )

    if SHOW_PLOTS:
        fig.show()
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_DIR / "leo_satellite_pass.html"
        fig.write_html(
            str(output_path), include_plotlyjs="cdn", div_id="leo_satellite_pass"
        )
        print(f"\nPlot saved to '{output_path}'")

    return fig


def example_earth_observation():
    """
    Demonstrate Earth observation planning using SEZ frame.

    Application: Planning satellite imagery collection from different ground stations
    """
    print("\n" + "=" * 80)
    print("Example 4: Earth Observation Geometry")
    print("=" * 80)

    # Ground stations (different locations)
    stations = [
        ("Hawaii", np.radians(20.8), np.radians(-156.5), 3000),
        ("Colorado", np.radians(40.0), np.radians(-105.0), 1500),
        ("Florida", np.radians(28.5), np.radians(-80.5), 0),
    ]

    # Target on Earth surface (e.g., geographic point of interest)
    target_lat = np.radians(35.0)  # 35° N
    target_lon = np.radians(-95.0)  # 95° W
    target_alt = 300.0  # meters (ground elevation)

    # Observer in space (satellite)
    observer_lat = np.radians(35.5)
    observer_lon = np.radians(-94.5)
    observer_alt = 800_000  # 800 km altitude

    print(f"\nObserver satellite:")
    print(
        f"  Position: lat {np.degrees(observer_lat):.2f}°, "
        f"lon {np.degrees(observer_lon):.2f}°"
    )
    print(f"  Altitude: {observer_alt / 1000:.0f} km")

    print(
        f"\nTarget location: lat {np.degrees(target_lat):.2f}°, "
        f"lon {np.degrees(target_lon):.2f}°, altitude {target_alt:.0f} m"
    )

    sez_target_to_sat = geodetic2sez(
        observer_lat,
        observer_lon,
        observer_alt,
        target_lat,
        target_lon,
        target_alt,
    )
    az_from_target, el_from_target = azimuth_elevation(sez_target_to_sat)
    print("Satellite as seen from the target:")
    print(f"  Azimuth:   {az_from_target:.2f}° (from north, clockwise)")
    print(f"  Elevation: {el_from_target:.2f}°")
    print(f"  Range:     {np.linalg.norm(sez_target_to_sat) / 1000:.2f} km")

    print(f"\nObservation feasibility from different ground stations:")
    print(f"{'Station':<12} {'Lat':<8} {'Lon':<8} {'El to Sat':<12} {'Visible?':<10}")
    print("-" * 52)

    for station_name, station_lat, station_lon, station_alt in stations:
        # Find elevation angle from station to satellite
        sez_to_sat = geodetic2sez(
            observer_lat,
            observer_lon,
            observer_alt,
            station_lat,
            station_lon,
            station_alt,
        )

        _, elevation_to_sat = azimuth_elevation(sez_to_sat)

        is_visible = elevation_to_sat > 0

        print(
            f"{station_name:<12} {np.degrees(station_lat):>7.2f}° {np.degrees(station_lon):>7.2f}° "
            + f"{elevation_to_sat:>11.2f}° {('Yes' if is_visible else 'No'):<10}"
        )

    print("\nConclusion: Ground stations can track satellite if elevation > 0°")


def main():
    """Run all examples."""
    print("\n")
    print("#" * 80)
    print("# Advanced Reference Frame Transformations - pytcl Examples")
    print("#" * 80)

    example_pef_intermediate_frame()
    example_sez_radar_observations()
    example_leo_satellite_tracking()
    example_earth_observation()

    print("\n" + "=" * 80)
    print("All examples completed.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
