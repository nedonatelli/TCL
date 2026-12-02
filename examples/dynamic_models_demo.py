"""
Demonstration of dynamic models and state transition matrices.

This example shows:
- Discrete-time state transition matrices (Phi)
- Discrete-time process noise covariance (Q)
- Continuous-time drift and diffusion functions
- The continuous-to-discrete relation Phi = expm(F * dt)
"""

import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy.linalg import expm

from pytcl.dynamic_models import q_constant_velocity
from pytcl.dynamic_models.continuous_time import (
    diffusion_constant_velocity,
    drift_constant_velocity,
)
from pytcl.dynamic_models.discrete_time import f_constant_velocity

SHOW_PLOTS = os.environ.get("PYTCL_SHOW_PLOTS", "1") != "0"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "docs/_static/images/examples"


def demo_state_transition_matrix() -> None:
    """Demonstrate state transition matrix properties."""
    print("\n" + "=" * 60)
    print("State Transition Matrices")
    print("=" * 60)

    dt = 0.1
    phi = f_constant_velocity(dt)

    print(f"\nTime step: {dt}s")
    print("State ordering: [x, vx, y, vy, z, vz]")
    print(f"State transition matrix (Phi) shape: {phi.shape}")
    print("Matrix:")
    print(phi)
    # With interleaved ordering each axis is its own [[1, dt], [0, 1]] block.


def demo_process_noise() -> None:
    """Demonstrate the discrete-time process noise covariance."""
    print("\n" + "=" * 60)
    print("Process Noise Covariance Matrices")
    print("=" * 60)

    dt = 0.1
    sigma_a = 1.0
    q_matrix = q_constant_velocity(dt, sigma_a)

    print(f"\nTime step: {dt}s")
    print(f"Acceleration noise std: {sigma_a} m/s^2")
    print(f"Process noise matrix (Q) shape: {q_matrix.shape}")
    print("Q block for one axis [x, vx]:")
    print(q_matrix[:2, :2])
    print(f"Rank of Q: {np.linalg.matrix_rank(q_matrix)} (one noise input per axis)")


def demo_drift_and_diffusion() -> None:
    """Demonstrate continuous-time drift and diffusion functions."""
    print("\n" + "=" * 60)
    print("Drift and Diffusion Functions")
    print("=" * 60)

    state = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 3.0])  # [x, vx, y, vy, z, vz]
    drift = drift_constant_velocity(state)

    print("\nExample state (3D position + velocity):")
    print(f"  Position: {state[0::2]}")
    print(f"  Velocity: {state[1::2]}")
    print("\nDrift dx/dt:")
    print(f"  {drift}")

    sigma_a = 0.5
    diffusion = diffusion_constant_velocity(state, sigma_a=sigma_a)
    print(f"\nDiffusion matrix D (sigma_a = {sigma_a} m/s^2), shape {diffusion.shape}:")
    print(diffusion)


def demo_continuous_to_discrete_conversion() -> None:
    """Compare the library Phi with the matrix exponential of the continuous F."""
    print("\n" + "=" * 60)
    print("Continuous to Discrete Conversion")
    print("=" * 60)

    F = np.array([[0.0, 1.0], [0.0, 0.0]])  # 1D constant velocity: dx/dt = v
    dts = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])

    print("\nContinuous F matrix (1D constant velocity):")
    print(F)
    print("\nTime step | Phi[0,1] | max |Phi - expm(F dt)|")
    print("-" * 45)

    phi_01 = []
    for dt in dts:
        phi = f_constant_velocity(dt, num_dims=1)
        phi_01.append(phi[0, 1])
        error = np.max(np.abs(phi - expm(F * dt)))
        print(f"{dt:>9} | {phi[0, 1]:>8.4f} | {error:.1e}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dts,
            y=phi_01,
            mode="lines+markers",
            name="Phi[0,1] from f_constant_velocity",
            line=dict(color="purple", width=2),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        title="Constant-Velocity State Transition Element Phi[0,1] vs Time Step",
        xaxis_title="Time Step (s)",
        yaxis_title="Phi[0,1] (s)",
        height=400,
    )

    if SHOW_PLOTS:
        fig.show()
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            str(OUTPUT_DIR / "dynamic_models_demo.html"),
            include_plotlyjs="cdn",
            div_id="dynamic_models_demo",
        )


def main() -> None:
    """Run all demonstrations."""
    print("\n" + "=" * 60)
    print("Dynamic Models Demonstration")
    print("=" * 60)

    demo_state_transition_matrix()
    demo_process_noise()
    demo_drift_and_diffusion()
    demo_continuous_to_discrete_conversion()

    print("\n" + "=" * 60)
    print("Demonstration Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
