"""High-precision ephemeris queries for celestial bodies.

This example demonstrates using the JPL Development Ephemeris (DE) to compute
positions of the Sun, Moon, and planets. ``sun_position``, ``moon_position``
and ``planet_position`` return positions in AU and velocities in AU/day in the
ICRF, relative to the solar system barycenter (SSB). Geocentric quantities
are formed here as differences of barycentric vectors, or with the Moon's
``'earth_centered'`` frame.

The example covers:
1. Sun position relative to the barycenter, and the Earth-Sun distance
2. Moon position relative to the Earth, and the Earth-Moon distance
3. Heliocentric planet positions in ecliptic coordinates
4. The Sun's offset from the solar system barycenter
5. ICRF and ecliptic frame options
6. Time series of geocentric Sun and Moon positions
7. Coverage of the loaded DE440 kernel
8. Relativistic time scales
"""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pytcl.astronomical import (
    DEEphemeris,
    barycenter_position,
    jd_to_cal,
    moon_position,
    planet_position,
    sun_position,
)
from pytcl.astronomical.relativity import AU

SHOW_PLOTS = os.environ.get("PYTCL_SHOW_PLOTS", "1") != "0"
OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent / "docs" / "_static" / "images" / "examples"
)

KM_PER_AU = AU / 1e3
MPS_PER_AU_PER_DAY = AU / 86400.0


def earth_sun_distance_au(jd: float) -> float:
    """Return the Earth-Sun distance in AU at Julian Date ``jd`` (TT)."""
    r_sun, _ = sun_position(jd)
    r_earth, _ = planet_position("earth", jd)
    return float(np.linalg.norm(r_sun - r_earth))


def earth_moon_distance_km(jd: float) -> float:
    """Return the Earth-Moon distance in km at Julian Date ``jd`` (TT)."""
    r_moon, _ = moon_position(jd, "earth_centered")
    return float(np.linalg.norm(r_moon) * KM_PER_AU)


def plot_sun_earth_moon_positions(
    jd: float, title: str = "Sun-Earth-Moon System Configuration"
) -> None:
    """Plot the Sun-Earth-Moon geometry at a given epoch.

    The two distances involved differ by a factor of about 390, so a single
    3D scene cannot show both: at a scale where the Earth-Sun line is
    visible, the Moon sits on top of the Earth. Hence two panels, one per
    scale.
    """
    # sun_position and moon_position return barycentric (SSB) ICRF positions
    # in AU. Asking moon_position for the 'earth_centered' frame gives the
    # Moon relative to the Earth, so the Earth's own barycentric position is
    # exactly the difference of the two.
    r_sun, _ = sun_position(jd)
    r_moon_bary, _ = moon_position(jd)
    r_moon_geo, _ = moon_position(jd, "earth_centered")
    r_earth = r_moon_bary - r_moon_geo

    earth_sun_au = float(np.linalg.norm(r_earth - r_sun))
    earth_moon_km = float(np.linalg.norm(r_moon_geo) * KM_PER_AU)

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scatter3d"}, {"type": "scatter3d"}]],
        subplot_titles=(
            f"Barycentric view — Earth-Sun {earth_sun_au:.4f} AU",
            f"Geocentric view — Earth-Moon {earth_moon_km:,.0f} km",
        ),
    )

    # Panel 1: solar-system scale, positions relative to the barycenter.
    fig.add_trace(
        go.Scatter3d(
            x=[r_sun[0]],
            y=[r_sun[1]],
            z=[r_sun[2]],
            mode="markers+text",
            marker=dict(size=12, color="gold"),
            text=["Sun"],
            textposition="top center",
            name="Sun",
            hovertemplate=f"<b>Sun</b><br>{np.linalg.norm(r_sun):.5f} AU "
            "from barycenter<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[r_earth[0]],
            y=[r_earth[1]],
            z=[r_earth[2]],
            mode="markers+text",
            marker=dict(size=8, color="royalblue"),
            text=["Earth"],
            textposition="top center",
            name="Earth",
            hovertemplate=f"<b>Earth</b><br>{earth_sun_au:.5f} AU "
            "from the Sun<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[r_sun[0], r_earth[0]],
            y=[r_sun[1], r_earth[1]],
            z=[r_sun[2], r_earth[2]],
            mode="lines",
            line=dict(color="orange", width=3),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Panel 2: Earth-Moon scale, Earth at the origin, axes in thousands of km.
    moon_kkm = r_moon_geo * KM_PER_AU / 1e3
    fig.add_trace(
        go.Scatter3d(
            x=[0.0],
            y=[0.0],
            z=[0.0],
            mode="markers+text",
            marker=dict(size=10, color="royalblue"),
            text=["Earth"],
            textposition="top center",
            name="Earth (origin)",
            hovertemplate="<b>Earth</b><extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[moon_kkm[0]],
            y=[moon_kkm[1]],
            z=[moon_kkm[2]],
            mode="markers+text",
            marker=dict(size=6, color="lightgray"),
            text=["Moon"],
            textposition="top center",
            name="Moon",
            hovertemplate=f"<b>Moon</b><br>{earth_moon_km:,.0f} km "
            "from the Earth<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[0.0, moon_kkm[0]],
            y=[0.0, moon_kkm[1]],
            z=[0.0, moon_kkm[2]],
            mode="lines",
            line=dict(color="lightblue", width=2, dash="dash"),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X (AU)",
            yaxis_title="Y (AU)",
            zaxis_title="Z (AU)",
            aspectmode="data",
        ),
        scene2=dict(
            xaxis_title="X (1000 km)",
            yaxis_title="Y (1000 km)",
            zaxis_title="Z (1000 km)",
            aspectmode="data",
        ),
        hovermode="closest",
        height=600,
        showlegend=True,
    )

    if SHOW_PLOTS:
        fig.show()
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(OUTPUT_DIR / "ephemeris_demo.html"),
            include_plotlyjs="cdn",
            div_id="ephemeris_demo",
        )


def plot_geocentric_distance(body: str, jd_start: float, num_days: float) -> None:
    """Plot the geocentric distance of the Sun or the Moon over time.

    Parameters
    ----------
    body : {'sun', 'moon'}
        Body whose distance from the Earth is plotted.
    jd_start : float
        Start epoch, Julian Date (TT).
    num_days : float
        Length of the plotted span in days, sampled once per day.
    """
    jd_array = jd_start + np.arange(0.0, num_days + 1.0)
    if body == "sun":
        distances = np.array([earth_sun_distance_au(jd) for jd in jd_array])
        unit = "AU"
        title = "Earth-Sun Distance (DE440)"
        hover_fmt = "%{y:.6f}"
    else:
        distances = np.array([earth_moon_distance_km(jd) for jd in jd_array])
        unit = "km"
        title = "Earth-Moon Distance (DE440)"
        hover_fmt = "%{y:,.0f}"

    dates = []
    for jd in jd_array:
        year, month, day, _, _, _ = jd_to_cal(jd)
        dates.append(f"{year:04d}-{month:02d}-{day:02d}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=distances,
            mode="lines",
            name=f"Earth-{body.capitalize()} distance",
            line=dict(color="steelblue", width=2),
            hovertemplate=f"<b>Date:</b> %{{x}}<br><b>Distance:</b> {hover_fmt} "
            f"{unit}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Date (TT)",
        yaxis_title=f"Distance ({unit})",
        hovermode="x unified",
        height=500,
        plot_bgcolor="rgba(240,240,240,0.5)",
        xaxis_tickangle=-45,
    )

    if SHOW_PLOTS:
        fig.show()
    else:
        name = f"ephemeris_demo_{body}_distance"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(OUTPUT_DIR / f"{name}.html"),
            include_plotlyjs="cdn",
            div_id=name,
        )


def example_sun_position():
    """Query the Sun's position at specific times."""
    print("=" * 70)
    print("EXAMPLE 1: Sun Position Queries")
    print("=" * 70)

    jd_j2000 = 2451545.0

    r_sun, v_sun = sun_position(jd_j2000)

    print(f"\nJ2000.0 epoch: JD {jd_j2000} (TT)")
    print("Sun position relative to the solar system barycenter (ICRF):")
    print(f"  X: {r_sun[0]:12.8f} AU")
    print(f"  Y: {r_sun[1]:12.8f} AU")
    print(f"  Z: {r_sun[2]:12.8f} AU")
    print(
        f"  Distance from barycenter: {np.linalg.norm(r_sun):.6f} AU "
        f"= {np.linalg.norm(r_sun) * KM_PER_AU:,.0f} km"
    )

    print("\nSun velocity relative to the solar system barycenter (ICRF):")
    print(f"  VX: {v_sun[0]:13.6e} AU/day")
    print(f"  VY: {v_sun[1]:13.6e} AU/day")
    print(f"  VZ: {v_sun[2]:13.6e} AU/day")
    print(f"  Speed: {np.linalg.norm(v_sun) * MPS_PER_AU_PER_DAY:.3f} m/s")

    print("\n" + "-" * 70)
    print("Earth-Sun distance through 2000 (geocentric):")
    print("-" * 70)

    jd_days = jd_j2000 + np.arange(0.0, 366.0)
    distances = np.array([earth_sun_distance_au(jd) for jd in jd_days])
    for jd, dist_au in zip(jd_days[::30], distances[::30], strict=True):
        year, month, day, _, _, _ = jd_to_cal(jd)
        print(f"  {year:4d}-{month:02d}-{day:02d}  Distance: {dist_au:.6f} AU")

    i_min = int(np.argmin(distances))
    i_max = int(np.argmax(distances))
    y0, m0, d0, _, _, _ = jd_to_cal(jd_days[i_min])
    y1, m1, d1, _, _, _ = jd_to_cal(jd_days[i_max])
    print(
        f"\nMinimum (daily samples): {distances[i_min]:.6f} AU "
        f"on {y0:4d}-{m0:02d}-{d0:02d}"
    )
    print(
        f"Maximum (daily samples): {distances[i_max]:.6f} AU "
        f"on {y1:4d}-{m1:02d}-{d1:02d}"
    )
    print(
        f"Variation:               {distances[i_max] - distances[i_min]:.6f} AU "
        f"({100 * (distances[i_max] - distances[i_min]) / np.mean(distances):.2f}%)"
    )

    plot_geocentric_distance("sun", jd_j2000, 365.0)


def example_moon_position():
    """Query the Moon's position and properties."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Moon Position Queries")
    print("=" * 70)

    jd_j2000 = 2451545.0

    r_moon, v_moon = moon_position(jd_j2000, "earth_centered")
    r_km = r_moon * KM_PER_AU

    print(f"\nJ2000.0 epoch: JD {jd_j2000} (TT)")
    print("Moon position relative to the Earth (ICRF axes):")
    print(f"  X: {r_km[0]:12,.1f} km")
    print(f"  Y: {r_km[1]:12,.1f} km")
    print(f"  Z: {r_km[2]:12,.1f} km")
    print(f"  Distance: {np.linalg.norm(r_km):,.1f} km")

    speed_kms = np.linalg.norm(v_moon) * MPS_PER_AU_PER_DAY / 1e3
    print("\nMoon velocity relative to the Earth:")
    print(f"  Speed: {speed_kms:.4f} km/s = {speed_kms * 86400:,.0f} km/day")

    print("\n" + "-" * 70)
    print("Earth-Moon distance over one sidereal month (6-hour samples):")
    print("-" * 70)

    julian_dates = jd_j2000 + np.arange(0.0, 27.32, 0.25)
    distances = np.array([earth_moon_distance_km(jd) for jd in julian_dates])

    print(f"Minimum:  {distances.min():,.0f} km")
    print(f"Maximum:  {distances.max():,.0f} km")
    print(f"Mean:     {distances.mean():,.0f} km")
    print(
        f"Variation: {distances.max() - distances.min():,.0f} km "
        f"({100 * (distances.max() - distances.min()) / distances.mean():.1f}%)"
    )

    plot_sun_earth_moon_positions(jd_j2000)
    plot_geocentric_distance("moon", jd_j2000, 365.0)


def example_planet_positions():
    """Query positions of all major planets."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Planetary Positions")
    print("=" * 70)

    jd_j2000 = 2451545.0

    planets = [
        "mercury",
        "venus",
        "mars",
        "jupiter",
        "saturn",
        "uranus",
        "neptune",
    ]

    print("\nPlanetary Heliocentric Positions at J2000.0:")
    print("-" * 70)
    print(f"{'Planet':<10} {'Distance (AU)':<16} {'Longitude':<12} {'Latitude':<12}")
    print("-" * 70)

    # Ecliptic longitude and latitude must be read off ecliptic-frame
    # vectors; the default ICRF frame is equatorial.
    r_sun_ecl, _ = sun_position(jd_j2000, "ecliptic")

    for planet_name in planets:
        r_bary, _ = planet_position(planet_name, jd_j2000, "ecliptic")

        # Positions are barycentric and in AU; subtract the Sun for
        # heliocentric.
        r = r_bary - r_sun_ecl
        dist_au = np.linalg.norm(r)

        lon = np.arctan2(r[1], r[0])
        lat = np.arcsin(r[2] / dist_au)

        print(
            f"{planet_name:<10} {dist_au:<16.6f} "
            f"{np.degrees(lon):>10.2f}° {np.degrees(lat):>10.2f}°"
        )


def example_barycenter():
    """Show the Sun's offset from the solar system barycenter."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Sun Relative to the Solar System Barycenter")
    print("=" * 70)

    jd_j2000 = 2451545.0

    r_sun, v_sun = barycenter_position("sun", jd_j2000)

    print("\nSun position relative to the barycenter at J2000.0 (ICRF):")
    print(f"  X: {r_sun[0]:12.8f} AU")
    print(f"  Y: {r_sun[1]:12.8f} AU")
    print(f"  Z: {r_sun[2]:12.8f} AU")
    print(
        f"  Offset: {np.linalg.norm(r_sun):.6f} AU "
        f"= {np.linalg.norm(r_sun) * KM_PER_AU:,.0f} km"
    )
    print(f"  Speed:  {np.linalg.norm(v_sun) * MPS_PER_AU_PER_DAY:.3f} m/s")

    r_jupiter, _ = planet_position("jupiter", jd_j2000)
    print("\nJupiter at J2000.0:")
    print(f"  Distance from barycenter: {np.linalg.norm(r_jupiter):.6f} AU")
    print(f"  Distance from the Sun:    {np.linalg.norm(r_jupiter - r_sun):.6f} AU")


def example_frame_transformations():
    """Demonstrate the ICRF and ecliptic frame options."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Reference Frame Options")
    print("=" * 70)

    jd_j2000 = 2451545.0
    eph = DEEphemeris()

    print("\nGeocentric Sun vector (Sun minus Earth) at J2000.0:")
    print("-" * 70)

    for frame, label in (("icrf", "ICRF (equatorial)"), ("ecliptic", "Ecliptic")):
        r_sun, _ = eph.sun_position(jd_j2000, frame=frame)
        r_earth, _ = eph.planet_position("earth", jd_j2000, frame=frame)
        r = r_sun - r_earth
        lat = np.arcsin(r[2] / np.linalg.norm(r))
        print(f"{label}:")
        print(f"  X: {r[0]:12.8f} AU")
        print(f"  Y: {r[1]:12.8f} AU")
        print(f"  Z: {r[2]:12.8f} AU")
        print(f"  Latitude in this frame: {np.degrees(lat):+.6f} deg")


def example_time_series():
    """Generate time series of geocentric positions (useful for animation)."""
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Time Series for Visualization")
    print("=" * 70)

    jd_start = 2451545.0
    dates = jd_start + np.linspace(0, 365, 13)

    sun_geo = []
    moon_geo = []

    print("\nComputing 12-month ephemeris...")
    for jd in dates:
        r_sun, _ = sun_position(jd, "ecliptic")
        r_earth, _ = planet_position("earth", jd, "ecliptic")
        r_moon, _ = moon_position(jd, "earth_centered")
        sun_geo.append(r_sun - r_earth)
        moon_geo.append(r_moon * KM_PER_AU)

    sun_geo = np.array(sun_geo)
    moon_geo = np.array(moon_geo)
    sun_dist = np.linalg.norm(sun_geo, axis=1)
    moon_dist = np.linalg.norm(moon_geo, axis=1)

    print(f"Computed {len(dates)} geocentric positions for Sun and Moon")
    print("\nEarth-Sun distance (monthly samples):")
    print(f"  Min: {sun_dist.min():.6f} AU")
    print(f"  Max: {sun_dist.max():.6f} AU")
    print("  Ecliptic Z of the geocentric Sun:")
    print(f"    Min: {sun_geo[:, 2].min():+.3e} AU")
    print(f"    Max: {sun_geo[:, 2].max():+.3e} AU")

    print("\nEarth-Moon distance (monthly samples):")
    print(f"  Min: {moon_dist.min():,.0f} km")
    print(f"  Max: {moon_dist.max():,.0f} km")


def example_time_scales():
    """Relativistic time scales on two-part Julian dates (v2.10.0)."""
    from pytcl.astronomical import tt2gmst, tt2tcg, tt2tdb

    print("\n" + "=" * 70)
    print("EXAMPLE 8: Time scales: TT -> TDB / TCG, and sidereal time")
    print("=" * 70)

    def offset_ms(convert, jd1: float, jd2: float) -> float:
        out1, out2 = convert(jd1, jd2)
        return ((out1 - jd1) + (out2 - jd2)) * 86400.0 * 1e3

    jd1 = 2451545.0  # J2000.0 (TT)
    tdb_minus_tt_ms = offset_ms(tt2tdb, jd1, 0.0)
    tcg_minus_tt_ms = offset_ms(tt2tcg, jd1, 0.0)
    print(f"\n  At J2000.0: TDB - TT = {tdb_minus_tt_ms:+.4f} ms")
    print(f"              TCG - TT = {tcg_minus_tt_ms:+.4f} ms")

    days = np.arange(0.0, 365.25, 1.0)
    tdb_series = np.array([offset_ms(tt2tdb, jd1, d) for d in days])
    tcg_drift = offset_ms(tt2tcg, jd1, 365.25) - tcg_minus_tt_ms
    print(
        f"  Over 2000 (daily samples): TDB - TT spans "
        f"{tdb_series.min():+.4f} to {tdb_series.max():+.4f} ms"
    )
    print(f"  TCG - TT change over 365.25 days: {tcg_drift:+.4f} ms")

    gmst = tt2gmst(jd1, 0.0)
    print(f"  Greenwich mean sidereal time at J2000.0: {np.degrees(gmst):.4f} deg")


def example_ephemeris_versions():
    """Report the time span covered by the loaded DE440 kernel."""
    print("\n" + "=" * 70)
    print("EXAMPLE 7: Ephemeris Kernel Coverage")
    print("=" * 70)

    eph = DEEphemeris(version="DE440")
    segment = eph.kernel[0, 10]
    y0, m0, d0, _, _, _ = jd_to_cal(segment.start_jd)
    y1, m1, d1, _, _, _ = jd_to_cal(segment.end_jd)
    print(
        f"\nDE440 Sun segment covers JD {segment.start_jd} to {segment.end_jd} "
        f"({y0}-{m0:02d}-{d0:02d} to {y1}-{m1:02d}-{d1:02d})"
    )

    r_sun, _ = eph.sun_position(2451545.0)
    print(
        "Sun distance from the barycenter (DE440, J2000.0): "
        f"{np.linalg.norm(r_sun):.6f} AU"
    )


if __name__ == "__main__":
    """Run all examples."""
    print("\n")
    print("+" + "=" * 68 + "+")
    print("|" + " " * 68 + "|")
    print("|" + "  High-Precision Ephemeris Demonstrations".center(68) + "|")
    print("|" + " " * 68 + "|")
    print("+" + "=" * 68 + "+")

    # Run examples
    example_sun_position()
    example_moon_position()
    example_planet_positions()
    example_barycenter()
    example_frame_transformations()
    example_time_series()
    example_ephemeris_versions()
    example_time_scales()

    print("\n" + "=" * 70)
    print("All ephemeris examples completed successfully!")
    print("=" * 70 + "\n")
