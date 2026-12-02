"""Relativistic effects in orbital mechanics and space systems.

This example demonstrates practical applications of general relativity
and special relativity in modern space systems, including:

1. Gravitational time dilation (GPS, atomic clocks)
2. Perihelion precession (Mercury)
3. Shapiro delay (interplanetary communication)
4. Post-Newtonian orbital corrections
5. Geodetic (de Sitter) precession of gyroscopes
6. Lense-Thirring frame-dragging effects
7. Relativistic range corrections

These effects are essential for high-precision positioning, timing,
and fundamental physics tests.
"""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from pytcl.astronomical.relativity import (
    AU,
    C_LIGHT,
    GM_EARTH,
    GM_SUN,
    geodetic_precession,
    gravitational_time_dilation,
    lense_thirring_precession,
    post_newtonian_acceleration,
    proper_time_rate,
    relativistic_range_correction,
    schwarzschild_precession_per_orbit,
    shapiro_delay,
)
from pytcl.core.constants import EARTH_ROTATION_RATE, EARTH_SEMI_MAJOR_AXIS

SHOW_PLOTS = os.environ.get("PYTCL_SHOW_PLOTS", "1") != "0"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

ARCSEC_PER_RAD = np.degrees(1.0) * 3600.0
SECONDS_PER_DAY = 86400.0
DAYS_PER_JULIAN_CENTURY = 36525.0

# Nominal solar radius (IAU 2015 Resolution B3), used as the impact
# parameter of a ray grazing the solar limb.
R_SUN = 6.957e8

# Reference clock: on the equator of a spherical Earth, co-rotating with it.
R_GROUND = EARTH_SEMI_MAJOR_AXIS
V_GROUND = EARTH_ROTATION_RATE * R_GROUND


def write_or_show(fig: go.Figure, name: str) -> None:
    """Show the figure interactively or write it to ``OUTPUT_DIR``."""
    if SHOW_PLOTS:
        fig.show()
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(OUTPUT_DIR / f"{name}.html"), include_plotlyjs="cdn", div_id=name
        )


def precession_arcsec_per_century(a: float, e: float) -> float:
    """GR perihelion advance of a heliocentric orbit in arcsec per Julian century.

    The per-orbit advance is scaled by the number of orbits per century,
    using the Keplerian period of an orbit with semi-major axis ``a``.
    """
    per_orbit_rad = schwarzschild_precession_per_orbit(a, e, GM_SUN)
    period_days = 2.0 * np.pi * np.sqrt(a**3 / GM_SUN) / SECONDS_PER_DAY
    return per_orbit_rad * ARCSEC_PER_RAD * DAYS_PER_JULIAN_CENTURY / period_days


def clock_rate_vs_ground(r: float) -> tuple[float, float, float]:
    """Fractional rate of a circular-orbit clock relative to the ground clock.

    Parameters
    ----------
    r : float
        Geocentric orbit radius (m).

    Returns
    -------
    gravitational : float
        Contribution of the gravitational potential difference.
    velocity : float
        Contribution of the speed difference (orbit minus ground rotation).
    net : float
        Total fractional rate difference; positive means the orbiting clock
        runs fast relative to the ground clock.
    """
    v = np.sqrt(GM_EARTH / r)
    gravitational = proper_time_rate(0.0, r, GM_EARTH) - proper_time_rate(
        0.0, R_GROUND, GM_EARTH
    )
    net = proper_time_rate(v, r, GM_EARTH) - proper_time_rate(
        V_GROUND, R_GROUND, GM_EARTH
    )
    return gravitational, net - gravitational, net


def plot_precession_effects() -> None:
    """Plot the GR perihelion advance against heliocentric semi-major axis."""
    mercury_a_au = 0.38709927
    mercury_e = 0.20563593
    a_au = np.linspace(0.3, 0.8, 51)
    precessions = np.array(
        [precession_arcsec_per_century(a * AU, mercury_e) for a in a_au]
    )
    mercury_precession = precession_arcsec_per_century(mercury_a_au * AU, mercury_e)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=a_au,
            y=precessions,
            mode="lines",
            name=f"GR precession (e = {mercury_e:.4f})",
            line=dict(color="steelblue", width=2),
            hovertemplate="<b>Semi-major axis</b><br>%{x:.3f} AU<br>"
            "<b>Precession</b><br>%{y:.2f} arcsec/century<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[mercury_a_au],
            y=[mercury_precession],
            mode="markers+text",
            name="Mercury (computed)",
            marker=dict(size=12, color="red", symbol="star"),
            text=[f'Mercury: {mercury_precession:.2f}"/century'],
            textposition="top right",
            hovertemplate="<b>Mercury (computed)</b><br>a: %{x:.3f} AU<br>"
            "Precession: %{y:.2f} arcsec/century<extra></extra>",
        )
    )
    fig.update_layout(
        title="General-Relativistic Perihelion Precession Around the Sun",
        xaxis_title="Semi-major Axis (AU)",
        yaxis_title="Precession (arcsec/century)",
        height=500,
        plot_bgcolor="rgba(240,240,240,0.5)",
        showlegend=True,
    )
    write_or_show(fig, "relativity_demo")


def plot_time_dilation_with_altitude() -> None:
    """Plot circular-orbit clock rates relative to an equatorial ground clock."""
    altitudes_km = np.linspace(200, 36000, 200)
    radii = R_GROUND + altitudes_km * 1e3
    rates = np.array([clock_rate_vs_ground(r) for r in radii])
    to_us_per_day = SECONDS_PER_DAY * 1e6

    fig = go.Figure()
    for column, name, style in (
        (0, "Gravitational (potential difference)", dict(color="blue", width=2)),
        (1, "Velocity (special relativity)", dict(color="red", width=2)),
        (2, "Net", dict(color="green", width=2.5, dash="dash")),
    ):
        fig.add_trace(
            go.Scatter(
                x=altitudes_km,
                y=rates[:, column] * to_us_per_day,
                mode="lines",
                name=name,
                line=style,
                hovertemplate="<b>Altitude:</b> %{x:.0f} km<br>"
                "<b>Rate vs ground:</b> %{y:.2f} us/day<extra></extra>",
            )
        )

    gps_alt_km = (gps_orbit_radius() - R_GROUND) / 1e3
    fig.add_vline(
        x=gps_alt_km,
        line_dash="dash",
        line_color="gray",
        annotation_text="GPS orbit",
        annotation_position="top right",
    )
    fig.add_hline(y=0.0, line_color="black", line_width=1)
    fig.update_layout(
        title="Circular-Orbit Clock Rate Relative to an Equatorial Ground Clock",
        xaxis_title="Altitude above the equator (km)",
        yaxis_title="Rate difference (microseconds/day)",
        hovermode="x unified",
        height=550,
        plot_bgcolor="rgba(240,240,240,0.5)",
        legend=dict(x=0.6, y=0.05),
    )
    write_or_show(fig, "relativity_time_dilation")


def gps_orbit_radius() -> float:
    """Radius of a circular orbit completing two revolutions per sidereal day."""
    period = np.pi / EARTH_ROTATION_RATE
    return (GM_EARTH * (period / (2.0 * np.pi)) ** 2) ** (1.0 / 3.0)


def example_gps_time_dilation():
    """Demonstrate time dilation effects in GPS satellites."""
    print("=" * 70)
    print("EXAMPLE 1: GPS Time Dilation Effects")
    print("=" * 70)

    plot_time_dilation_with_altitude()

    r_gps = gps_orbit_radius()
    v_gps = np.sqrt(GM_EARTH / r_gps)
    period_h = 2.0 * np.pi * r_gps / v_gps / 3600.0

    print("\nGPS Satellite Orbit (circular, two revolutions per sidereal day):")
    print(f"  Radius: {r_gps / 1e3:,.1f} km")
    print(f"  Altitude above the equator: {(r_gps - R_GROUND) / 1e3:,.1f} km")
    print(f"  Orbital velocity: {v_gps:.1f} m/s")
    print(f"  Orbital period: {period_h:.3f} hours")

    dilation = gravitational_time_dilation(r_gps, GM_EARTH)
    print("\nGravitational dilation factor sqrt(1 - 2GM/(r c^2)) at GPS radius:")
    print(f"  {dilation:.15f}  (relative to a clock at infinity)")

    gravitational, velocity, net = clock_rate_vs_ground(r_gps)
    us_per_day = SECONDS_PER_DAY * 1e6
    print("\nSatellite clock rate relative to an equatorial ground clock:")
    print(
        f"  Gravitational (weaker potential): {gravitational * us_per_day:+.2f} us/day"
    )
    print(f"  Velocity (faster motion):         {velocity * us_per_day:+.2f} us/day")
    print(f"  Net:                              {net * us_per_day:+.2f} us/day")

    print("\nPractical Impact:")
    print(f"  Fractional frequency offset to remove: {-net:.4e}")
    print(
        "  Uncorrected, the clock error grows the pseudorange by "
        f"{net * SECONDS_PER_DAY * C_LIGHT / 1e3:.1f} km/day"
    )

    print("\n" + "-" * 70)
    print("Circular-orbit clock rate relative to the ground clock:")
    print("-" * 70)
    orbits = [
        ("LEO", 300.0),
        ("LEO", 1000.0),
        ("MEO", 5000.0),
        ("GPS", (r_gps - R_GROUND) / 1e3),
        ("Geostationary", None),
    ]
    for name, alt_km in orbits:
        if alt_km is None:
            r = (GM_EARTH / EARTH_ROTATION_RATE**2) ** (1.0 / 3.0)
            alt_km = (r - R_GROUND) / 1e3
        else:
            r = R_GROUND + alt_km * 1e3
        _, _, net_rate = clock_rate_vs_ground(r)
        print(f"  {alt_km:>9,.0f} km {name:<15} {net_rate * us_per_day:>+9.2f} us/day")


def example_mercury_precession():
    """Mercury's perihelion precession: a test of General Relativity."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Mercury's Perihelion Precession")
    print("=" * 70)

    plot_precession_effects()

    a_mercury = 0.38709927 * AU
    e_mercury = 0.20563593
    period_days = 2.0 * np.pi * np.sqrt(a_mercury**3 / GM_SUN) / SECONDS_PER_DAY

    precession_rad = schwarzschild_precession_per_orbit(a_mercury, e_mercury, GM_SUN)
    precession_per_century = precession_arcsec_per_century(a_mercury, e_mercury)

    print("\nMercury Orbital Parameters:")
    print(f"  Semi-major axis: {a_mercury / AU:.8f} AU = {a_mercury / 1e9:.3f} Gm")
    print(f"  Eccentricity: {e_mercury:.8f}")
    print(f"  Keplerian orbital period: {period_days:.3f} days")
    print(f"  Central body: Sun (GM = {GM_SUN:.3e} m^3/s^2)")

    print("\nGeneral Relativistic Perihelion Precession (computed):")
    print(f"  Per orbit: {precession_rad * ARCSEC_PER_RAD:.4f} arcseconds")
    print(f"  Per Julian century: {precession_per_century:.2f} arcseconds")
    print("\nThis is only the GR part; the observed advance also includes")
    print("Newtonian perturbations from the other planets.")


def example_shapiro_delay():
    """Shapiro delay in interplanetary communication."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Shapiro Delay in Interplanetary Communication")
    print("=" * 70)

    r_earth = AU
    r_craft = 1.8 * AU
    sun_pos = np.zeros(3)

    def grazing_geometry(b: float) -> tuple[np.ndarray, np.ndarray]:
        """Earth and spacecraft on opposite sides of the Sun, ray at distance b."""
        earth = np.array([np.sqrt(r_earth**2 - b**2), b, 0.0])
        craft = np.array([-np.sqrt(r_craft**2 - b**2), b, 0.0])
        return earth, craft

    print("\nScenario: superior conjunction, the signal grazing the solar limb")
    print(f"(impact parameter = one solar radius, {R_SUN / 1e3:,.0f} km)")

    earth_pos, craft_pos = grazing_geometry(R_SUN)
    delay = shapiro_delay(earth_pos, craft_pos, sun_pos, GM_SUN)
    distance = np.linalg.norm(earth_pos - craft_pos)
    light_travel = distance / C_LIGHT

    print("\nParameters:")
    print(f"  Earth distance from Sun: {r_earth / AU:.3f} AU")
    print(f"  Spacecraft distance from Sun: {r_craft / AU:.3f} AU")
    print(f"  Earth-spacecraft distance: {distance / AU:.3f} AU")

    print("\nOne-way signal:")
    print(f"  Geometric light time: {light_travel:.3f} s")
    print(f"  Shapiro delay: {delay * 1e6:.1f} microseconds")
    print(f"  Round-trip Shapiro delay: {2.0 * delay * 1e6:.1f} microseconds")
    print(f"  Equivalent one-way range excess: {delay * C_LIGHT / 1e3:.1f} km")

    print("\n" + "-" * 70)
    print("One-way Shapiro delay versus the ray's closest approach to the Sun:")
    print("-" * 70)
    for b_solar_radii in [1.0, 2.0, 5.0, 10.0, 50.0]:
        earth_pos, craft_pos = grazing_geometry(b_solar_radii * R_SUN)
        delay_b = shapiro_delay(earth_pos, craft_pos, sun_pos, GM_SUN)
        print(f"  {b_solar_radii:>5.0f} solar radii: {delay_b * 1e6:7.1f} microseconds")


def example_post_newtonian_acceleration():
    """Post-Newtonian orbital corrections."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Post-Newtonian Orbital Corrections")
    print("=" * 70)

    r = R_GROUND + 300e3
    v = np.sqrt(GM_EARTH / r)
    r_vec = np.array([r, 0.0, 0.0])
    v_vec = np.array([0.0, v, 0.0])

    a_newt = -GM_EARTH / r**2 * np.array([1.0, 0.0, 0.0])
    a_total = post_newtonian_acceleration(r_vec, v_vec, GM_EARTH)
    a_pn = a_total - a_newt
    correction_magnitude = np.linalg.norm(a_pn)
    relative_correction = correction_magnitude / np.linalg.norm(a_newt)
    orbital_period = 2 * np.pi * r / v

    print("\nLEO Satellite Parameters:")
    print(f"  Altitude: {(r - R_GROUND) / 1e3:.0f} km")
    print(f"  Orbital velocity: {v:.1f} m/s")
    print(f"  Orbital period: {orbital_period / 60:.1f} minutes")

    print("\nAcceleration Comparison:")
    print(f"  Newtonian acceleration: {np.linalg.norm(a_newt):.6f} m/s^2")
    print(f"  Post-Newtonian correction: {correction_magnitude:.3e} m/s^2")
    print(f"  Relative correction: {relative_correction * 1e9:.2f} parts per billion")

    t = SECONDS_PER_DAY
    print("\nScale over one day (constant unmodeled acceleration, a t^2 / 2):")
    print(f"  Orbits per day: {t / orbital_period:.1f}")
    print(f"  Velocity accumulation: {correction_magnitude * t:.3e} m/s")
    print(f"  Position displacement: {correction_magnitude * t**2 / 2:.1f} m")
    print("  (An upper-bound scale only: for a circular orbit the correction is")
    print("  radial and mostly acts like a slightly different GM.)")


def example_geodetic_precession():
    """Geodetic (de Sitter) precession of a gyroscope's spin axis."""
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Geodetic Precession")
    print("=" * 70)

    orbits = [
        ("LEO 300 km", R_GROUND + 300e3, 0.0, np.radians(51.6)),
        ("LAGEOS", 12.27e6, 0.0045, np.radians(109.9)),
        ("Polar 300 km", R_GROUND + 300e3, 0.0, np.radians(90.0)),
    ]

    print("\nGeodetic precession of the spin axis of a gyroscope in each orbit:")
    print("  Formula: delta_omega = 3 pi GM / (c^2 a (1 - e^2)) per orbit")
    print("  (Positive = prograde; magnitude independent of inclination)")
    print("-" * 70)
    print(f"{'Orbit':<14} {'Altitude':<12} {'Inclination':<14} {'Precession':<20}")
    print("-" * 70)

    for name, a, e, inc in orbits:
        prec = geodetic_precession(a, e, inc, GM_EARTH)
        orbital_period = 2 * np.pi * np.sqrt(a**3 / GM_EARTH)
        orbits_per_year = 365.25 * SECONDS_PER_DAY / orbital_period
        prec_per_year = prec * orbits_per_year * ARCSEC_PER_RAD
        print(
            f"{name:<14} {(a - R_GROUND) / 1e3:>7.0f} km   {np.degrees(inc):>6.1f} deg"
            f"     {prec_per_year:>8.2f} arcsec/year"
        )

    a_earth = AU
    prec_sun = geodetic_precession(a_earth, 0.0167, 0.0, GM_SUN)
    earth_period_days = 2.0 * np.pi * np.sqrt(a_earth**3 / GM_SUN) / SECONDS_PER_DAY
    per_century = (
        prec_sun * ARCSEC_PER_RAD * DAYS_PER_JULIAN_CENTURY / earth_period_days
    )
    print("\nDe Sitter precession of the Earth-Moon system around the Sun:")
    print(f"  {per_century:.2f} arcsec/century")

    print("\nPhysical Interpretation:")
    print("  - Geodetic precession arises from parallel transport in curved spacetime")
    print("  - Also called de Sitter precession")
    print("  - It turns a gyroscope's spin, or the orbit of a pair (Earth-Moon)")
    print("    around a third body (Sun); a satellite's own orbit in Earth's")
    print("    field does not precess this way")
    print("  - Magnitude depends only on orbit size and eccentricity, not inclination")


def example_lense_thirring_precession():
    """Lense-Thirring (frame-dragging) effect on orbital node."""
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Lense-Thirring Effect (Frame-Dragging)")
    print("=" * 70)

    a = 12.27e6
    e = 0.0045
    i = np.radians(109.9)
    J_earth = 5.86e33  # Earth's spin angular momentum (kg m^2/s)

    rate = lense_thirring_precession(a, e, i, J_earth, GM_EARTH)
    orbital_period = 2 * np.pi * np.sqrt(a**3 / GM_EARTH)
    precession_per_orbit = rate * orbital_period
    mas_per_year = rate * SECONDS_PER_DAY * 365.25 * ARCSEC_PER_RAD * 1e3

    print("\nLAGEOS-like orbit:")
    print(f"  Semi-major axis: {a / 1e6:.2f} Mm")
    print(f"  Eccentricity: {e:.4f}")
    print(f"  Inclination: {np.degrees(i):.2f} deg")
    print(
        f"  Orbital period: {orbital_period / 60:.0f} minutes = "
        f"{orbital_period / 3600:.2f} hours"
    )

    print("\nLense-Thirring Nodal Precession:")
    print(f"  Rate: {rate:.3e} rad/s (prograde)")
    print(f"  Per orbit: {precession_per_orbit * ARCSEC_PER_RAD * 1e6:.1f} microarcsec")
    print(f"  Per year: {mas_per_year:.1f} milliarcseconds")

    print("\nPhysical Interpretation:")
    print("  - Earth's rotation 'drags' spacetime around it")
    print("  - The orbital node advances in the sense of Earth's rotation")
    print("  - Analogous to magnetic induction, but for gravity")


def example_relativistic_range_correction():
    """Relativistic corrections to ranging measurements."""
    print("\n" + "=" * 70)
    print("EXAMPLE 7: Relativistic Range Corrections")
    print("=" * 70)

    print("\nRanging measurement technique:")
    print("  - Send light signal to reflector (satellite or corner cube)")
    print("  - Measure round-trip travel time: t = 2d/c")
    print("  - Compute distance: d = ct/2")
    print("\nSpacetime curvature (Shapiro delay) makes the measured range")
    print("slightly longer than the geometric distance between the endpoints:")
    print("  delta_rho = (2GM/c^2) ln((r1 + r2 + rho) / (r1 + r2 - rho))")

    r_station = 6.371e6  # Ground station geocentric radius (m)
    r_moon = 3.844e8  # Lunar retroreflector geocentric radius (m)
    rho_moon = r_moon - r_station
    r_corr_moon = relativistic_range_correction(r_station, r_moon, rho_moon, GM_EARTH)

    print("\nLunar Laser Ranging (Moon at zenith):")
    print(f"  Range: {rho_moon / 1e3:,.0f} km")
    print(f"  Relativistic correction: {r_corr_moon * 1e3:.1f} mm (one-way)")

    r_gps = gps_orbit_radius()
    rho_gps = r_gps - r_station
    r_corr_gps = relativistic_range_correction(r_station, r_gps, rho_gps, GM_EARTH)

    print("\nGPS Pseudoranging (satellite at zenith):")
    print(f"  Range: {rho_gps / 1e3:,.0f} km")
    print(f"  Relativistic correction: {r_corr_gps * 1e3:.2f} mm")

    print("\n" + "-" * 70)
    print("Shapiro range correction, ground station to overhead target:")
    print("-" * 70)
    print(f"{'Target':<22} {'Range (km)':<14} {'Correction (mm)':<18}")
    print("-" * 70)

    targets = {
        "ISS (400 km)": 6.771e6,
        "GPS (20,200 km)": 26.56e6,
        "GEO (35,800 km)": 42.16e6,
        "Moon (384,000 km)": 3.844e8,
    }

    for name, r_target in targets.items():
        rho = r_target - r_station
        corr = relativistic_range_correction(r_station, r_target, rho, GM_EARTH)
        print(f"{name:<22} {rho / 1e3:>10,.0f}    {corr * 1e3:>14.2f}")

    rho_sun = AU - R_SUN
    corr_sun = relativistic_range_correction(AU, R_SUN, rho_sun, GM_SUN)
    print("-" * 70)
    print("\nRanging from Earth down to the solar surface (through the Sun's")
    print(f"own field) picks up {corr_sun / 1e3:.1f} km of Shapiro correction.")


if __name__ == "__main__":
    print("\n")
    print("+" + "=" * 68 + "+")
    print("|" + " " * 68 + "|")
    print("|" + "  Relativistic Effects in Space Systems".center(68) + "|")
    print("|" + " " * 68 + "|")
    print("+" + "=" * 68 + "+")

    example_gps_time_dilation()
    example_mercury_precession()
    example_shapiro_delay()
    example_post_newtonian_acceleration()
    example_geodetic_precession()
    example_lense_thirring_precession()
    example_relativistic_range_correction()

    print("\n" + "=" * 70)
    print("All relativity examples completed.")
    print("=" * 70 + "\n")
