"""
Geophysical Models Example
==========================

This example demonstrates the geophysical models in PyTCL:

Gravity Models:
- Normal gravity (Somigliana formula and second-order height correction)
- WGS84 normal gravity and the J2 gravity model
- The J2 level surface, and EGM96 geoid heights when the coefficient file
  is installed
- Free-air gravity anomaly (usage)
- Solid Earth tides (displacement and gravity correction)

Magnetic Field Models:
- World Magnetic Model (WMM2025, and WMM2020 for earlier years)
- International Geomagnetic Reference Field (IGRF-14)
- Magnetic declination, inclination, and intensity

These models are used in navigation, geodesy, and aerospace applications.
"""

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq

from pytcl.gravity import (
    deflection_of_vertical,
    free_air_anomaly,
    geoid_height,
    geoid_height_j2,
    gravity_j2,
    gravity_wgs84,
    normal_gravity,
    normal_gravity_somigliana,
    solid_earth_tide_displacement,
    tidal_gravity_correction,
)
from pytcl.magnetism import (
    WMM2020,
    WMM2025,
    dipole_moment,
    igrf,
    magnetic_declination,
    magnetic_north_pole,
    wmm,
)

# Output directory for generated plots
OUTPUT_DIR = Path(__file__).parent.parent / "docs" / "_static" / "images" / "examples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Global flag to control plotting
SHOW_PLOTS = True

MGAL_PER_MPS2 = 1e5
UGAL_PER_MPS2 = 1e8
MJD_OFFSET = 2400000.5


def demo_normal_gravity():
    """Demonstrate normal gravity computation."""
    print("=" * 70)
    print("Normal Gravity Demo")
    print("=" * 70)

    locations = [
        ("Equator", 0.0, 0.0, 0.0),
        ("Washington DC", 38.9, -77.0, 0.0),
        ("North Pole", 90.0, 0.0, 0.0),
        ("Mount Everest", 27.99, 86.93, 8848.0),
        ("Dead Sea", 31.5, 35.5, -430.0),
    ]

    print("\nNormal gravity at various locations (WGS84):")
    print("-" * 60)
    print(f"{'Location':<20} {'Lat':>8} {'Alt (m)':>10} {'g (m/s^2)':>12}")
    print("-" * 60)

    for name, lat, lon, alt in locations:
        g_at_alt = normal_gravity(np.radians(lat), alt)
        print(f"{name:<20} {lat:>8.2f} {alt:>10.1f} {g_at_alt:>12.6f}")

    print("\n--- Latitude Variation (on the ellipsoid) ---")
    lats = np.array([0, 15, 30, 45, 60, 75, 90])
    for lat in lats:
        g = normal_gravity_somigliana(np.radians(lat))
        print(f"  {lat:>2} deg: {g:.6f} m/s^2")

    lats_fine = np.linspace(0, 90, 181)
    g_values = np.array(
        [normal_gravity_somigliana(np.radians(lat)) for lat in lats_fine]
    )
    g_diff = (g_values - g_values[0]) * MGAL_PER_MPS2
    print(f"\n  Equator-to-pole difference: {g_diff[-1]:.1f} mGal")

    if SHOW_PLOTS:
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Normal Gravity vs Latitude (Somigliana)",
                "Gravity Increase from Equator",
            ),
        )

        fig.add_trace(
            go.Scatter(
                x=lats_fine,
                y=g_values,
                mode="lines",
                name="Gravity",
                line=dict(color="blue", width=2),
            ),
            row=1,
            col=1,
        )
        fig.add_hline(
            y=g_values[0],
            line_dash="dash",
            line_color="red",
            annotation_text=f"Equator: {g_values[0]:.4f}",
            row=1,
            col=1,
        )
        fig.add_hline(
            y=g_values[-1],
            line_dash="dash",
            line_color="green",
            annotation_text=f"Pole: {g_values[-1]:.4f}",
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=lats_fine,
                y=g_diff,
                mode="lines",
                name="Δg",
                line=dict(color="blue", width=2),
            ),
            row=1,
            col=2,
        )

        fig.update_xaxes(title_text="Latitude (°)", range=[0, 90], row=1, col=1)
        fig.update_yaxes(title_text="Normal Gravity (m/s²)", row=1, col=1)
        fig.update_xaxes(title_text="Latitude (°)", range=[0, 90], row=1, col=2)
        fig.update_yaxes(title_text="Δg from Equator (mGal)", row=1, col=2)

        fig.update_layout(height=500, width=1200, showlegend=False)
        fig.write_html(
            str(OUTPUT_DIR / "geophysical_gravity_latitude.html"),
            include_plotlyjs="cdn",
            div_id="geophysical_gravity_latitude",
        )
        print("\n  [Plot saved to geophysical_gravity_latitude.html]")


def demo_gravity_models():
    """Demonstrate different gravity models."""
    print("\n" + "=" * 70)
    print("Gravity Models Comparison Demo")
    print("=" * 70)

    lat = np.radians(38.9)
    lon = np.radians(-77.0)
    alt = 0.0

    print("\nLocation: Washington DC (38.9 deg N, 77.0 deg W)")
    print("-" * 50)

    g_wgs84 = gravity_wgs84(lat, lon, alt)
    print("\nWGS84 normal gravity:")
    print(f"  Total gravity: {g_wgs84.magnitude:.6f} m/s^2")

    g_j2 = gravity_j2(lat, lon, alt)
    print("\nJ2 gravity model:")
    print(f"  Total gravity: {g_j2.magnitude:.6f} m/s^2")
    print(
        "  Difference from WGS84: "
        f"{(g_j2.magnitude - g_wgs84.magnitude) * MGAL_PER_MPS2:.2f} mGal"
    )

    print("\n--- Gravity vs Altitude (WGS84 normal gravity) ---")
    altitudes = [0, 1000, 10000, 100000, 400000]
    for h in altitudes:
        g = gravity_wgs84(lat, lon, h)
        print(f"  {h:>7} m: {g.magnitude:.6f} m/s^2")

    gradient = (normal_gravity(lat, 0.0) - normal_gravity(lat, 1.0)) * MGAL_PER_MPS2
    print(f"\nFree-air gradient at the surface: {gradient:.4f} mGal per meter")

    if SHOW_PLOTS:
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Gravity vs Altitude",
                "Gravity Reduction with Altitude (WGS84)",
            ),
        )

        alts = np.linspace(0, 500000, 501)
        g_values = np.array([gravity_wgs84(lat, lon, a).magnitude for a in alts])
        g_j2_values = np.array([gravity_j2(lat, lon, a).magnitude for a in alts])

        fig.add_trace(
            go.Scatter(
                x=alts / 1000,
                y=g_values,
                mode="lines",
                name="WGS84 normal gravity (2nd-order height series)",
                line=dict(color="blue", width=2),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=alts / 1000,
                y=g_j2_values,
                mode="lines",
                name="J2 model",
                line=dict(color="orange", width=2, dash="dash"),
            ),
            row=1,
            col=1,
        )

        g_reduction = (g_values[0] - g_values) / g_values[0] * 100
        fig.add_trace(
            go.Scatter(
                x=alts / 1000,
                y=g_reduction,
                mode="lines",
                name="Reduction",
                line=dict(color="red", width=2),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

        i_400 = int(np.searchsorted(alts, 400000.0))
        fig.add_hline(
            y=g_reduction[i_400],
            line_dash="dash",
            line_color="green",
            annotation_text=f"400 km: {g_reduction[i_400]:.1f}% reduction",
            row=1,
            col=2,
        )

        fig.update_xaxes(title_text="Altitude (km)", row=1, col=1)
        fig.update_yaxes(title_text="Gravity (m/s²)", row=1, col=1)
        fig.update_xaxes(title_text="Altitude (km)", row=1, col=2)
        fig.update_yaxes(title_text="Gravity Reduction (%)", row=1, col=2)

        fig.update_layout(height=500, width=1200)
        fig.write_html(
            str(OUTPUT_DIR / "geophysical_gravity_altitude.html"),
            include_plotlyjs="cdn",
            div_id="geophysical_gravity_altitude",
        )
        print("\n  [Plot saved to geophysical_gravity_altitude.html]")


def demo_geoid():
    """Demonstrate the J2 level surface and, when available, EGM96 geoid."""
    print("\n" + "=" * 70)
    print("Geoid Height Demo")
    print("=" * 70)

    locations = [
        ("Equator", 0.0),
        ("Mid-latitude (30N)", 30.0),
        ("Mid-latitude (45N)", 45.0),
        ("High latitude (60N)", 60.0),
        ("Pole", 90.0),
    ]

    # geoid_height_j2 is -a * J2 * P2(sin(lat)): the J2 level surface
    # relative to a sphere of radius a, not a height above the ellipsoid.
    print("\nJ2 level surface relative to a sphere of radius a:")
    print("-" * 40)
    print(f"{'Location':<25} {'Lat':>7} {'dr (m)':>10}")
    print("-" * 40)
    for name, lat in locations:
        dr = geoid_height_j2(np.radians(lat))
        print(f"{name:<25} {lat:>7.1f} {dr:>10.2f}")

    print("\nEGM96 geoid height above the WGS84 ellipsoid (lon = 0):")
    try:
        for name, lat in locations:
            N = geoid_height(np.radians(lat), 0.0, model="EGM96")
            print(f"  {name:<25} {lat:>7.1f} {N:>10.2f} m")
    except FileNotFoundError:
        print("  EGM96 coefficient file not installed; skipped.")


def demo_gravity_anomalies():
    """Show what ``free_air_anomaly`` computes."""
    print("\n" + "=" * 70)
    print("Free-Air Anomaly Usage")
    print("=" * 70)

    # free_air_anomaly(g_obs, lat, h) returns g_obs - normal_gravity(lat, h):
    # the reading minus WGS84 normal gravity at the station height.
    lat = np.radians(38.9)
    g_obs = 9.8000  # example gravimeter reading, m/s^2 (an input, not data)

    print(f"\nExample reading g_obs = {g_obs:.4f} m/s^2 at 38.9 deg N")
    print("-" * 60)
    print(f"{'h (m)':>8} {'normal g (m/s^2)':>18} {'FAA (mGal)':>12}")
    print("-" * 60)
    for h in (0.0, 100.0, 500.0, 1000.0):
        faa = free_air_anomaly(g_obs, lat, h)
        print(f"{h:>8.0f} {normal_gravity(lat, h):>18.6f} {faa * MGAL_PER_MPS2:>12.2f}")


def demo_tidal_effects():
    """Demonstrate tidal effects on gravity and position."""
    print("\n" + "=" * 70)
    print("Tidal Effects Demo")
    print("=" * 70)

    lat = np.radians(38.9)  # Washington DC
    lon = np.radians(-77.0)

    jd_start = 2460676.5  # 2025-01-01 00:00 UTC
    mjd_start = jd_start - MJD_OFFSET

    print("\nLocation: Washington DC (38.9 deg N, 77.0 deg W)")
    print("\nSolid Earth tide displacement and gravity correction:")
    print("-" * 60)

    for hour in (0, 6, 12, 18):
        mjd = mjd_start + hour / 24
        disp = solid_earth_tide_displacement(lat, lon, mjd)
        dg = tidal_gravity_correction(lat, lon, mjd)
        print(f"\n2025-01-01 {hour:02d}:00 UTC (MJD {mjd:.2f}):")
        print(
            f"  Displacement: radial {disp.radial * 1000:+.1f} mm, "
            f"north {disp.north * 1000:+.1f} mm, east {disp.east * 1000:+.1f} mm"
        )
        print(f"  Gravity correction: {dg * UGAL_PER_MPS2:+.2f} µGal")

    hours = np.linspace(0, 24, 97)
    mjds = mjd_start + hours / 24
    disp_r = np.zeros_like(hours)
    disp_n = np.zeros_like(hours)
    disp_e = np.zeros_like(hours)
    dg = np.zeros_like(hours)
    for i, mjd in enumerate(mjds):
        disp = solid_earth_tide_displacement(lat, lon, mjd)
        disp_r[i] = disp.radial * 1000
        disp_n[i] = disp.north * 1000
        disp_e[i] = disp.east * 1000
        dg[i] = tidal_gravity_correction(lat, lon, mjd) * UGAL_PER_MPS2

    print("\nPeak-to-peak over this 24-hour window (15-minute samples):")
    print(f"  Radial: {np.ptp(disp_r):.1f} mm")
    print(f"  North:  {np.ptp(disp_n):.1f} mm")
    print(f"  East:   {np.ptp(disp_e):.1f} mm")
    print(f"  Gravity correction: {np.ptp(dg):.1f} µGal")

    if SHOW_PLOTS:
        fig = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=(
                "Solid Earth Tide - Washington DC (2025-01-01)",
                "Tidal Gravity Correction",
            ),
            shared_xaxes=True,
        )

        for y, name, color, width in (
            (disp_r, "Radial", "red", 2),
            (disp_n, "North", "blue", 1.5),
            (disp_e, "East", "green", 1.5),
        ):
            fig.add_trace(
                go.Scatter(
                    x=hours,
                    y=y,
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=width),
                ),
                row=1,
                col=1,
            )
        fig.add_hline(y=0, line_color="black", line_width=0.5, row=1, col=1)

        fig.add_trace(
            go.Scatter(
                x=hours,
                y=dg,
                mode="lines",
                name="Gravity correction",
                line=dict(color="purple", width=2),
                fill="tozeroy",
                fillcolor="rgba(128,0,128,0.3)",
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=0, line_color="black", line_width=0.5, row=2, col=1)

        fig.update_xaxes(title_text="Hour (UTC)", range=[0, 24], row=2, col=1)
        fig.update_yaxes(title_text="Displacement (mm)", row=1, col=1)
        fig.update_yaxes(title_text="Correction (µGal)", row=2, col=1)

        fig.update_layout(height=600, width=1000)
        fig.write_html(
            str(OUTPUT_DIR / "geophysical_tides.html"),
            include_plotlyjs="cdn",
            div_id="geophysical_tides",
        )
        print("\n  [Plot saved to geophysical_tides.html]")


def magnetic_equator_latitude(lon: float, year: float) -> float:
    """Return the latitude (radians) where the WMM2025 inclination is zero.

    Parameters
    ----------
    lon : float
        Longitude in radians.
    year : float
        Decimal year.

    Returns
    -------
    float
        Geodetic latitude of the magnetic (dip) equator at ``lon``.
    """
    return brentq(
        lambda lat: wmm(lat, lon, 0.0, year).I, np.radians(-30), np.radians(30)
    )


def demo_magnetic_field():
    """Demonstrate magnetic field computation."""
    print("\n" + "=" * 70)
    print("Magnetic Field Models Demo")
    print("=" * 70)

    decimal_year = 2025.0

    lat_grid = np.linspace(-80, 80, 33)
    lon_grid = np.linspace(-180, 180, 73)
    LAT, LON = np.meshgrid(lat_grid, lon_grid)
    DEC = np.zeros_like(LAT)
    F = np.zeros_like(LAT)
    for i in range(LAT.shape[0]):
        for j in range(LAT.shape[1]):
            result = wmm(
                np.radians(LAT[i, j]), np.radians(LON[i, j]), 0.0, decimal_year
            )
            DEC[i, j] = np.degrees(result.D)
            F[i, j] = result.F
    i_min, j_min = np.unravel_index(np.argmin(F), F.shape)
    f_min_lat, f_min_lon = LAT[i_min, j_min], LON[i_min, j_min]

    pole_lat, pole_lon = magnetic_north_pole(decimal_year, WMM2025)
    dip_eq_lat = np.degrees(magnetic_equator_latitude(0.0, decimal_year))

    locations = [
        ("Washington DC", 38.9, -77.0),
        ("London", 51.5, -0.1),
        ("Sydney", -33.9, 151.2),
        ("Magnetic north pole", np.degrees(pole_lat), np.degrees(pole_lon)),
        ("Dip equator at 0 deg E", dip_eq_lat, 0.0),
        ("Weakest field (5 deg grid)", f_min_lat, f_min_lon),
    ]

    print(f"\nMagnetic field at sea level (WMM2025, {decimal_year}):")
    print("-" * 75)
    print(f"{'Location':<28} {'Lat':>7} {'Lon':>8} {'Dec':>8} {'Inc':>8} {'F (nT)':>9}")
    print("-" * 75)
    for name, lat, lon in locations:
        result = wmm(np.radians(lat), np.radians(lon), 0.0, decimal_year)
        print(
            f"{name:<28} {lat:>7.2f} {lon:>8.2f} {np.degrees(result.D):>8.2f} "
            f"{np.degrees(result.I):>8.2f} {result.F:>9.0f}"
        )

    print("\n--- Magnetic Declination Grid (deg, WMM2025) ---")
    lats_grid = np.array([-60, -30, 0, 30, 60])
    lons_grid = np.array([-120, -60, 0, 60, 120])

    header = "Lat\\Lon"
    print(f"{header:<8}", end="")
    for lon in lons_grid:
        print(f"{lon:>8}", end="")
    print()

    for lat in lats_grid:
        print(f"{lat:>6}  ", end="")
        for lon in lons_grid:
            dec = magnetic_declination(
                np.radians(lat), np.radians(lon), 0.0, decimal_year
            )
            print(f"{np.degrees(dec):>8.1f}", end="")
        print()

    if SHOW_PLOTS:
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                f"Magnetic Declination (WMM2025, {decimal_year:.1f})",
                f"Magnetic Field Intensity (WMM2025, {decimal_year:.1f})",
            ),
        )

        fig.add_trace(
            go.Contour(
                x=lon_grid,
                y=lat_grid,
                z=DEC.T,
                colorscale="RdBu_r",
                contours=dict(showlines=True),
                colorbar=dict(title="Declination (°)", x=0.45),
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Contour(
                x=lon_grid,
                y=lat_grid,
                z=F.T,
                colorscale="Viridis",
                colorbar=dict(title="Intensity (nT)", x=1.0),
            ),
            row=1,
            col=2,
        )

        fig.add_trace(
            go.Scatter(
                x=[f_min_lon],
                y=[f_min_lat],
                mode="markers",
                marker=dict(symbol="star", size=15, color="red"),
                name=f"Grid minimum: {F[i_min, j_min]:.0f} nT",
                showlegend=True,
            ),
            row=1,
            col=2,
        )

        fig.update_xaxes(title_text="Longitude (°)", range=[-180, 180], row=1, col=1)
        fig.update_yaxes(title_text="Latitude (°)", range=[-80, 80], row=1, col=1)
        fig.update_xaxes(title_text="Longitude (°)", range=[-180, 180], row=1, col=2)
        fig.update_yaxes(title_text="Latitude (°)", range=[-80, 80], row=1, col=2)

        fig.update_layout(height=500, width=1400)
        fig.write_html(
            str(OUTPUT_DIR / "geophysical_magnetic_field.html"),
            include_plotlyjs="cdn",
            div_id="geophysical_magnetic_field",
        )
        print("\n  [Plot saved to geophysical_magnetic_field.html]")


def demo_magnetic_properties():
    """Demonstrate magnetic field properties and variations."""
    print("\n" + "=" * 70)
    print("Magnetic Field Properties Demo")
    print("=" * 70)

    decimal_year = 2025.0

    pole_lat, pole_lon = magnetic_north_pole(decimal_year)
    print(f"\nMagnetic north pole location (IGRF-14, {decimal_year}):")
    print(f"  Latitude:  {np.degrees(pole_lat):.2f} deg N")
    print(f"  Longitude: {np.degrees(pole_lon):.2f} deg E")

    moment = dipole_moment()  # nT km^3, IGRF-14 by default
    # m = 4*pi*B*r^3/mu0, and 1 nT km^3 = 1 T m^3, so A m^2 = 1e7 * nT km^3.
    print(
        f"\nCentered dipole moment (IGRF-14): {moment:.4e} nT km^3 "
        f"= {moment * 1e7:.4e} A m^2"
    )

    lat, lon, alt_km = np.radians(40.0), np.radians(-100.0), 0.0

    wmm_result = wmm(lat, lon, alt_km, decimal_year)
    igrf_result = igrf(lat, lon, alt_km, decimal_year)

    print("\nModel comparison at (40 deg N, 100 deg W), 2025.0:")
    print("-" * 40)
    print(f"{'Component':<12} {'WMM2025':>12} {'IGRF-14':>12}")
    print("-" * 40)
    print(f"{'X (nT)':<12} {wmm_result.X:>12.1f} {igrf_result.X:>12.1f}")
    print(f"{'Y (nT)':<12} {wmm_result.Y:>12.1f} {igrf_result.Y:>12.1f}")
    print(f"{'Z (nT)':<12} {wmm_result.Z:>12.1f} {igrf_result.Z:>12.1f}")
    print(f"{'F (nT)':<12} {wmm_result.F:>12.1f} {igrf_result.F:>12.1f}")

    print("\n--- Secular Variation ---")
    years = [2020, 2022, 2024, 2025]
    for year in years:
        # WMM2025's window is 2025.0-2030.0; use WMM2020 (2020.0-2025.0)
        # for the years before that so this demo stays warning-free.
        coeffs = WMM2020 if year < 2025 else WMM2025
        label = "WMM2020" if year < 2025 else "WMM2025"
        dec = magnetic_declination(lat, lon, alt_km, float(year), coeffs)
        print(f"  {year} ({label}): declination = {np.degrees(dec):.2f} deg")


def demo_navigation_application():
    """Demonstrate application to navigation."""
    print("\n" + "=" * 70)
    print("Navigation Application Demo")
    print("=" * 70)

    lat = np.radians(40.0)
    lon = np.radians(-74.0)
    alt_m = 10000.0
    decimal_year = 2025.0

    print("\nAircraft navigation correction scenario:")
    print("  Position: 40 deg N, 74 deg W")
    print(f"  Altitude: {alt_m:.0f} m")

    # The magnetic models take height in km; the gravity models take meters.
    dec = magnetic_declination(lat, lon, alt_m / 1000.0, decimal_year)
    print(f"\n  Magnetic declination (WMM2025): {np.degrees(dec):.2f} deg")
    print(f"  -> Add {np.degrees(dec):.2f} deg to magnetic heading for true heading")

    g_result = gravity_wgs84(lat, lon, alt_m)
    print(f"\n  WGS84 normal gravity: {g_result.magnitude:.6f} m/s^2")

    try:
        N = geoid_height(lat, lon, model="EGM96")
        xi, eta = deflection_of_vertical(lat, lon, model="EGM96")
    except FileNotFoundError:
        print("\n  EGM96 coefficient file not installed; geoid height and")
        print("  deflection of the vertical skipped.")
    else:
        print(f"\n  Deflection of the vertical (EGM96): xi {xi:+.2f} arcsec,")
        print(f"  eta {eta:+.2f} arcsec")
        print(f"  Geoid height (EGM96): {N:.2f} m")
        print(f"  -> Orthometric height = ellipsoidal height - {N:.2f} m")


def main():
    """Run all demonstrations."""
    print("\n" + "#" * 70)
    print("# PyTCL Geophysical Models Example")
    print("#" * 70)

    demo_normal_gravity()
    demo_gravity_models()
    demo_geoid()
    demo_gravity_anomalies()
    demo_tidal_effects()

    demo_magnetic_field()
    demo_magnetic_properties()

    demo_navigation_application()

    print("\n" + "=" * 70)
    print("Example complete!")
    if SHOW_PLOTS:
        print("Plots saved: geophysical_gravity_latitude.html,")
        print("             geophysical_gravity_altitude.html,")
        print("             geophysical_tides.html,")
        print("             geophysical_magnetic_field.html")
    print("=" * 70)


if __name__ == "__main__":
    main()
