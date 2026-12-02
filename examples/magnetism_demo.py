"""Magnetism module demonstration with geomagnetic models.

This example demonstrates the pytcl.magnetism module capabilities, including
World Magnetic Model (WMM2020) coefficients, dipole moment calculations, and
geomagnetic field properties.

Functions demonstrated:
- create_wmm2020_coefficients(): Create WMM2020 magnetic coefficients
- dipole_moment(): Calculate Earth's magnetic dipole moment
- dipole_axis(): Calculate the geomagnetic (centered dipole) pole
- wmm(): Evaluate the field, here with the WMM2020 coefficients
"""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pytcl.magnetism import (
    create_wmm2020_coefficients,
    dipole_axis,
    dipole_moment,
    wmm,
)

# Controls for visualization
SHOW_PLOTS = os.environ.get("PYTCL_SHOW_PLOTS", "1") != "0"
OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent / "docs" / "_static" / "images" / "examples"
)


def save_or_show(fig: go.Figure, name: str) -> None:
    """Show ``fig`` interactively, or write it to ``OUTPUT_DIR/<name>.html``."""
    if SHOW_PLOTS:
        fig.show()
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(OUTPUT_DIR / f"{name}.html"),
            include_plotlyjs="cdn",
            div_id=name,
        )


def demo_wmm2020_coefficients() -> None:
    """Demonstrate WMM2020 magnetic coefficients."""
    print("\n" + "=" * 60)
    print("WMM2020 Magnetic Coefficients")
    print("=" * 60)

    coeffs = create_wmm2020_coefficients()

    print(f"\nWMM2020 coefficients for epoch: {coeffs.epoch}")
    print(f"Maximum degree (n_max): {coeffs.n_max}")
    print(f"g array shape: {coeffs.g.shape}")
    print(f"h array shape: {coeffs.h.shape}")
    print(f"g_dot array shape: {coeffs.g_dot.shape}")
    print(f"h_dot array shape: {coeffs.h_dot.shape}")

    print("\nSample Gauss coefficients g [nT]:")
    print(f"  g[1,0] = {coeffs.g[1, 0]:.2f}")
    print(f"  g[1,1] = {coeffs.g[1, 1]:.2f}")
    print(f"  g[2,0] = {coeffs.g[2, 0]:.2f}")

    print("\nSample Gauss coefficients h [nT]:")
    print(f"  h[1,1] = {coeffs.h[1, 1]:.2f}")
    print(f"  h[2,1] = {coeffs.h[2, 1]:.2f}")
    print(f"  h[2,2] = {coeffs.h[2, 2]:.2f}")

    print("\nSample secular variation rates [nT/year]:")
    print(f"  g_dot[1,0] = {coeffs.g_dot[1, 0]:.2f}")
    print(f"  h_dot[1,1] = {coeffs.h_dot[1, 1]:.2f}")

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "WMM2020 g Coefficients by Degree",
            "WMM2020 h Coefficients by Degree",
        ),
        vertical_spacing=0.12,
    )

    # Degree n has g[n, 0..n] and h[n, 1..n]; the rest of each row is padding.
    degrees = np.arange(1, coeffs.n_max + 1)
    g_means = [np.mean(np.abs(coeffs.g[n, : n + 1])) for n in degrees]
    h_means = [np.mean(np.abs(coeffs.h[n, 1 : n + 1])) for n in degrees]

    fig.add_trace(
        go.Bar(x=degrees, y=g_means, name="g coefficients", marker_color="steelblue"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=degrees, y=h_means, name="h coefficients", marker_color="coral"),
        row=2,
        col=1,
    )

    fig.update_xaxes(title_text="Degree (n)", row=1, col=1)
    fig.update_xaxes(title_text="Degree (n)", row=2, col=1)
    fig.update_yaxes(title_text="Mean |g[n,m]| [nT]", type="log", row=1, col=1)
    fig.update_yaxes(title_text="Mean |h[n,m]| [nT]", type="log", row=2, col=1)
    fig.update_layout(height=500, showlegend=True)

    save_or_show(fig, "magnetism_demo_coefficients")


def demo_dipole_moment() -> None:
    """Demonstrate dipole moment calculation."""
    print("\n" + "=" * 60)
    print("Earth's Magnetic Dipole Moment (WMM2020)")
    print("=" * 60)

    coeffs = create_wmm2020_coefficients()

    # dipole_moment returns nT km^3, which equals T m^3. The moment in
    # A m^2 is 4*pi/mu0 times that, i.e. 1e7 times the T m^3 value.
    moment = dipole_moment(coeffs)
    print(f"\nMagnetic dipole moment: {moment:.4e} nT km^3 (= T m^3)")
    print(f"                        {moment * 1e7:.4e} A m^2")

    g10 = coeffs.g[1, 0]
    g11 = coeffs.g[1, 1]
    h11 = coeffs.h[1, 1]

    print("\nDipole components:")
    print(f"  g10 (axial): {g10:.2f} nT")
    print(f"  g11: {g11:.2f} nT")
    print(f"  h11: {h11:.2f} nT")

    dipole_magnitude = np.sqrt(g10**2 + g11**2 + h11**2)
    print(f"\nDipole magnitude from coefficients: {dipole_magnitude:.2f} nT")

    degrees = np.arange(1, coeffs.n_max + 1)
    rss = [
        np.sqrt(np.sum(coeffs.g[n, : n + 1] ** 2) + np.sum(coeffs.h[n, 1 : n + 1] ** 2))
        for n in degrees
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=degrees,
            y=rss,
            mode="lines+markers",
            name="Root-sum-square of g, h",
            line=dict(color="darkblue", width=2),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        title="WMM2020 Coefficient Root-Sum-Square by Degree",
        xaxis_title="Degree (n)",
        yaxis_title="sqrt(sum of g[n,m]^2 + h[n,m]^2) [nT]",
        yaxis_type="log",
        height=400,
        hovermode="x unified",
    )

    save_or_show(fig, "magnetism_demo_spectrum")


def demo_dipole_axis() -> None:
    """Demonstrate dipole axis calculation."""
    print("\n" + "=" * 60)
    print("Magnetic Dipole Axis (WMM2020)")
    print("=" * 60)

    coeffs = create_wmm2020_coefficients()

    pole_lat, pole_lon = dipole_axis(coeffs)
    tilt = np.pi / 2 - pole_lat
    print(
        f"\nGeomagnetic north pole: {np.degrees(pole_lat):.2f} deg N, "
        f"{np.degrees(pole_lon):.2f} deg E"
    )
    print(f"Dipole tilt from the rotation axis: {np.degrees(tilt):.2f} deg")

    # A point on the geomagnetic equator: 90 deg from the pole along its
    # meridian.
    eq_lat, eq_lon = pole_lat - np.pi / 2, pole_lon
    year = coeffs.epoch
    at_pole = wmm(pole_lat, pole_lon, 0.0, year, coeffs)
    at_eq = wmm(eq_lat, eq_lon, 0.0, year, coeffs)
    print(f"\nFull WMM2020 field at epoch {year}, sea level:")
    print(
        f"  Inclination at the geomagnetic north pole: {np.degrees(at_pole.I):.2f} deg"
    )
    print(
        f"  Inclination at lat {np.degrees(eq_lat):+.2f} deg, "
        f"lon {np.degrees(eq_lon):+.2f} deg (geomagnetic equator): "
        f"{np.degrees(at_eq.I):.2f} deg"
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scattergeo(
            lon=[0],
            lat=[90],
            mode="markers",
            marker=dict(size=12, color="blue", symbol="star"),
            name="Geographic North Pole",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=[np.degrees(pole_lon)],
            lat=[np.degrees(pole_lat)],
            mode="markers",
            marker=dict(size=12, color="red", symbol="x"),
            name=(
                f"Geomagnetic North Pole ({np.degrees(pole_lat):.2f} N, "
                f"{np.degrees(pole_lon):.2f} E)"
            ),
        )
    )
    fig.update_layout(
        title=f"Centered Dipole Axis (WMM2020, epoch {year})",
        geo=dict(projection_type="orthographic", projection_rotation=dict(lat=60)),
        height=500,
        showlegend=True,
    )

    save_or_show(fig, "magnetism_demo")


def demo_magnetic_coordinates() -> None:
    """Demonstrate the magnetic coordinate systems (v2.10.0)."""
    import numpy as np

    from pytcl.magnetism import (
        geog_heading2mag,
        itrs2cart_cd,
        itrs2magnetic_apex,
        itrs2qd,
    )

    print("\n" + "=" * 60)
    print("Magnetic Coordinate Systems")
    print("=" * 60)

    print("\nCentered-dipole frame (IGRF14 dipole axis -> +z):")
    x_equator = np.array([6378137.0, 0.0, 0.0])
    cd = itrs2cart_cd(x_equator)
    cd_lat = np.degrees(np.arcsin(cd[2] / np.linalg.norm(cd)))
    print(f"  Geographic equator point (0N, 0E) sits at CD latitude {cd_lat:+.2f} deg")

    print("\nQuasi-dipole and apex coordinates (field-line traced):")
    sites = {
        "Kwajalein  ( 8.7N, 167.7E)": (8.7, 167.7),
        "Boulder    (40.0N, 254.7E)": (40.0, -105.3),
    }
    for name, (lat_d, lon_d) in sites.items():
        lat, lon = np.radians(lat_d), np.radians(lon_d)
        r = 6378137.0 + 350e3  # ~350 km altitude, spherical approx for demo
        x = r * np.array(
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        )
        z_qd, apex_pt = itrs2qd(x)
        z_apex, _ = itrs2magnetic_apex(x)
        apex_h_km = (np.linalg.norm(apex_pt) - 6371.2e3) / 1e3
        print(f"  {name}:")
        print(
            f"    QD latitude   {np.degrees(z_qd[0]):+7.2f} deg, "
            f"QD longitude {np.degrees(z_qd[1]):+8.2f} deg"
        )
        print(
            f"    apex latitude {np.degrees(z_apex[0]):+7.2f} deg, "
            f"apex height ~{apex_h_km:7.0f} km"
        )

    print("\nHeading conversion (WMM2025 declination):")
    p_boulder = [np.radians(40.0), np.radians(-105.3), 1600.0]
    geo_heading = np.radians(90.0)  # due geographic east
    mag = geog_heading2mag(p_boulder, geo_heading)
    print(
        f"  Due geographic east at Boulder = "
        f"{np.degrees(mag):.2f} deg east of magnetic north"
    )


def main() -> None:
    """Run all demonstrations."""
    print("\n" + "=" * 60)
    print("Magnetism Module Demonstration")
    print("=" * 60)

    demo_wmm2020_coefficients()
    demo_dipole_moment()
    demo_dipole_axis()
    demo_magnetic_coordinates()

    print("\n" + "=" * 60)
    print("Demonstration Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
