"""
Performance Evaluation Example.

This example demonstrates:
1. OSPA (Optimal Sub-Pattern Assignment) metric for multi-target tracking
2. MOSPA/MMOSPA estimation under labeling ambiguity
3. NEES (Normalized Estimation Error Squared) for filter consistency
4. Monte Carlo NEES/NIS consistency tests with chi-squared bounds
5. OSPA over time for a GNN multi-target tracker with births, deaths and clutter

Run with: python examples/performance_evaluation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Output directory for generated plots
OUTPUT_DIR = Path(__file__).parent.parent / "docs" / "_static" / "images" / "examples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

import os
from typing import List, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from pytcl.dynamic_estimation import (  # noqa: E402
    kf_predict,
    kf_update,
)
from pytcl.dynamic_models import (  # noqa: E402
    f_constant_velocity,
    q_constant_velocity,
)
from pytcl.performance_evaluation import (  # noqa: E402
    ospa,
)
from pytcl.trackers import MultiTargetTracker  # noqa: E402

SHOW_PLOTS = os.environ.get("PYTCL_SHOW_PLOTS", "1") != "0"


def ospa_demo() -> None:
    """Demonstrate OSPA metric for multi-target tracking evaluation."""
    print("=" * 60)
    print("1. OSPA METRIC FOR MULTI-TARGET TRACKING")
    print("=" * 60)

    print("\nOSPA (Optimal Sub-Pattern Assignment) measures the distance")
    print("between two sets of targets, accounting for:")
    print("  - Localization errors (how far are matched targets?)")
    print("  - Cardinality errors (how many targets are missed/false?)")

    # Ground truth targets (2D positions)
    truth = np.array(
        [
            [10.0, 20.0],
            [50.0, 30.0],
            [80.0, 60.0],
        ]
    )

    print(f"\nGround truth: {len(truth)} targets")
    for i, pos in enumerate(truth):
        print(f"  Target {i + 1}: ({pos[0]:.1f}, {pos[1]:.1f})")

    # Different estimate scenarios
    scenarios = [
        ("Perfect tracking", np.array([[10.0, 20.0], [50.0, 30.0], [80.0, 60.0]])),
        ("Small errors", np.array([[12.0, 22.0], [48.0, 32.0], [82.0, 58.0]])),
        ("One missed target", np.array([[10.0, 20.0], [50.0, 30.0]])),
        (
            "One false target",
            np.array([[10.0, 20.0], [50.0, 30.0], [80.0, 60.0], [100.0, 100.0]]),
        ),
        ("Wrong positions", np.array([[0.0, 0.0], [100.0, 100.0], [50.0, 50.0]])),
    ]

    # OSPA parameters
    c = 50.0  # Cutoff distance (max penalty per target)
    p = 2  # Order parameter

    print(f"\nOSPA parameters: c={c}, p={p}")
    print("-" * 60)

    for name, estimates in scenarios:
        result = ospa(truth, estimates, c=c, p=p)

        print(f"\n{name}:")
        print(f"  Estimates: {len(estimates)} targets")
        print(f"  OSPA distance: {result.ospa:.2f}")
        print(f"  Localization: {result.localization:.2f}")
        print(f"  Cardinality:  {result.cardinality:.2f}")


def mospa_demo() -> None:
    """Demonstrate MOSPA/MMOSPA estimation over labeling-ambiguous hypotheses."""
    import numpy as np

    from pytcl.performance_evaluation import calc_mospa_error, mmospa_approx

    print("\n" + "=" * 60)
    print("2. MOSPA / MMOSPA: ESTIMATION UNDER LABELING AMBIGUITY")
    print("=" * 60)
    print("\nWhen a tracker's hypotheses disagree about which target is")
    print("which, the naive weighted mean smears the targets together.")
    print("The MMOSPA estimate re-orders each hypothesis first.")

    rng = np.random.default_rng(7)
    n_hyp = 60
    x = np.zeros((2, 2, n_hyp))
    x[:, 0, :] = rng.normal(0, 0.3, (2, n_hyp)) + np.array([[2.0], [0.0]])
    x[:, 1, :] = rng.normal(0, 0.3, (2, n_hyp)) - np.array([[2.0], [0.0]])
    swap = rng.random(n_hyp) < 0.5  # half the hypotheses use swapped labels
    x[:, :, swap] = x[:, ::-1, swap]
    w = np.full(n_hyp, 1.0 / n_hyp)

    naive = (x * w).sum(axis=2)
    mmospa, _ = mmospa_approx(x, w, num_scans=3)

    print(
        f"\n  Naive weighted mean:  target 1 at ({naive[0, 0]:+.2f}, "
        f"{naive[1, 0]:+.2f}), target 2 at ({naive[0, 1]:+.2f}, {naive[1, 1]:+.2f})"
    )
    print(
        f"  MMOSPA estimate:      target 1 at ({mmospa[0, 0]:+.2f}, "
        f"{mmospa[1, 0]:+.2f}), target 2 at ({mmospa[0, 1]:+.2f}, {mmospa[1, 1]:+.2f})"
    )
    print(f"\n  MOSPA error, naive mean: {calc_mospa_error(naive, x, w):.3f}")
    print(f"  MOSPA error, MMOSPA:     {calc_mospa_error(mmospa, x, w):.3f}")
    print("  (the naive mean collapses both targets toward the origin)")


def nees_consistency_demo() -> None:
    """Single-run filter consistency: NIS test, with NEES as an indicator."""
    print("\n" + "=" * 60)
    print("3. SINGLE-RUN FILTER CONSISTENCY (NIS AND NEES)")
    print("=" * 60)

    print("\nNEES (Normalized Estimation Error Squared) compares the actual")
    print("estimation error with the filter's covariance; it should average to")
    print("the state dimension. It needs the true state, so it is a simulation")
    print("indicator. NIS (Normalized Innovation Squared) needs only the")
    print("measurements and should average to the measurement dimension.")

    np.random.seed(42)

    n_steps = 100
    dt = 1.0

    F = f_constant_velocity(dt, 2)  # 4-state CV model
    Q = q_constant_velocity(dt, 0.1, 2)
    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])  # Measure position
    R = np.diag([5.0**2, 5.0**2])

    # The filter's prior; the true initial state is drawn from it, so the
    # correctly tuned filter is consistent from the first step.
    x0_hat = np.array([0.0, 2.0, 0.0, 1.0])
    P0 = np.diag([25.0, 10.0, 25.0, 10.0])
    x0_true = np.random.multivariate_normal(x0_hat, P0)

    print("\n--- Correctly Tuned Filter ---")
    correct = run_filter_get_nees(x0_true, x0_hat, P0, F, Q, H, R, Q, n_steps)

    print("\n--- Underestimated Process Noise (Optimistic) ---")
    Q_low = q_constant_velocity(dt, 0.01, 2)  # Too low
    optimistic = run_filter_get_nees(x0_true, x0_hat, P0, F, Q, H, R, Q_low, n_steps)

    print("\n--- Overestimated Process Noise (Conservative) ---")
    Q_high = q_constant_velocity(dt, 1.0, 2)  # Too high
    conservative = run_filter_get_nees(x0_true, x0_hat, P0, F, Q, H, R, Q_high, n_steps)

    # Bar-Shalom single-run test: for a consistent filter the innovations are
    # white, so n_steps * mean(NIS) ~ chi2(n_steps * meas_dim). Successive NEES
    # values are correlated, so no such bound applies to the time-averaged NEES.
    state_dim = 4
    meas_dim = 2
    lower = chi2.ppf(0.025, n_steps * meas_dim) / n_steps
    upper = chi2.ppf(0.975, n_steps * meas_dim) / n_steps
    print(f"\n95% chi-squared bounds on time-averaged NIS: [{lower:.2f}, {upper:.2f}]")
    print(
        f"\n{'Filter Type':<24} {'Mean NEES':<11} {'(exp.)':<8} "
        f"{'Mean NIS':<10} {'(exp.)':<8} {'NIS consistent?'}"
    )
    print("-" * 78)

    for name, (nees_vals, nis_vals) in [
        ("Correctly tuned", correct),
        ("Optimistic (low Q)", optimistic),
        ("Conservative (high Q)", conservative),
    ]:
        mean_nees = np.mean(nees_vals)
        mean_nis = np.mean(nis_vals)
        status = "Yes" if lower <= mean_nis <= upper else "No"
        print(
            f"{name:<24} {mean_nees:<11.2f} {state_dim:<8} "
            f"{mean_nis:<10.2f} {meas_dim:<8} {status}"
        )


def run_filter_get_nees(
    x_true_init: np.ndarray,
    x0_hat: np.ndarray,
    P0: np.ndarray,
    F: np.ndarray,
    Q_true: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
    Q_filter: np.ndarray,
    n_steps: int,
) -> Tuple[List[float], List[float]]:
    """Run a Kalman filter and return its NEES and NIS at each step."""
    x_true = x_true_init.copy()
    true_states = [x_true.copy()]
    for _ in range(n_steps - 1):
        w = np.random.multivariate_normal(np.zeros(4), Q_true)
        x_true = F @ x_true + w
        true_states.append(x_true.copy())

    measurements = [
        H @ x + np.random.multivariate_normal(np.zeros(2), R) for x in true_states
    ]

    x, P = x0_hat.copy(), P0.copy()
    nees_values = []
    nis_values = []

    for k in range(n_steps):
        if k > 0:
            x, P = kf_predict(x, P, F, Q_filter)
        result = kf_update(x, P, measurements[k], H, R)
        nis_values.append(float(result.y @ np.linalg.solve(result.S, result.y)))
        x, P = result.x, result.P

        err = x - true_states[k]
        nees_values.append(float(err @ np.linalg.solve(P, err)))

    return nees_values, nis_values


def monte_carlo_demo() -> Tuple[List[float], List[float], List[float]]:
    """Demonstrate Monte Carlo evaluation of tracker performance."""
    print("\n" + "=" * 60)
    print("4. MONTE CARLO TRACKER EVALUATION")
    print("=" * 60)

    print("\nMonte Carlo simulation runs multiple trials to get")
    print("statistically meaningful performance metrics.")

    np.random.seed(123)

    n_runs = 50
    n_steps = 100
    dt = 1.0

    # System setup
    F = f_constant_velocity(dt, 2)
    Q = q_constant_velocity(dt, 0.1, 2)
    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
    R = np.diag([5.0**2, 5.0**2])

    print(f"\nRunning {n_runs} Monte Carlo trials...")
    print(f"  {n_steps} time steps per trial")

    # Collect metrics across runs
    all_rmse = []
    all_nees = []
    all_nis = []
    nees_by_step = np.zeros((n_runs, n_steps))
    nis_by_step = np.zeros((n_runs, n_steps))

    # Each run's true initial state is drawn from the filter's own prior
    # N(x0_hat, P0), so the filter is consistent by construction.
    x0_hat = np.array([0.0, 2.0, 0.0, 2.0])
    P0 = np.diag([25.0, 10.0, 25.0, 10.0])

    for run in range(n_runs):
        x_true = np.random.multivariate_normal(x0_hat, P0)

        # Generate trajectory and measurements
        true_states = [x_true.copy()]
        measurements = []

        for _ in range(n_steps):
            # Measurement
            v = np.random.multivariate_normal(np.zeros(2), R)
            z = H @ x_true + v
            measurements.append(z)

            # Propagate
            w = np.random.multivariate_normal(np.zeros(4), Q)
            x_true = F @ x_true + w
            true_states.append(x_true.copy())

        true_states = true_states[:-1]  # Match measurement count

        x, P = x0_hat.copy(), P0.copy()

        run_errors = []
        run_nees = []
        run_nis = []

        for k in range(n_steps):
            if k > 0:
                x, P = kf_predict(x, P, F, Q)
            result = kf_update(x, P, measurements[k], H, R)
            run_nis.append(float(result.y @ np.linalg.solve(result.S, result.y)))
            x, P = result.x, result.P

            # Position error
            err = np.sqrt(
                (x[0] - true_states[k][0]) ** 2 + (x[2] - true_states[k][2]) ** 2
            )
            run_errors.append(err)

            # NEES
            state_err = x - true_states[k]
            nees_val = float(state_err.T @ np.linalg.solve(P, state_err))
            run_nees.append(nees_val)

        nees_by_step[run] = run_nees
        nis_by_step[run] = run_nis
        all_rmse.append(np.sqrt(np.mean(np.array(run_errors) ** 2)))
        all_nees.append(np.mean(run_nees))
        all_nis.append(np.mean(run_nis))

    # Report statistics
    print("\nResults across all Monte Carlo runs:")
    print("-" * 60)

    print("\nPosition RMSE (m):")
    print(f"  Mean:   {np.mean(all_rmse):.2f}")
    print(f"  Std:    {np.std(all_rmse):.2f}")
    print(f"  Min:    {np.min(all_rmse):.2f}")
    print(f"  Max:    {np.max(all_rmse):.2f}")

    print("\nNEES (expected: 4.0 for 4-state filter):")
    print(f"  Mean:   {np.mean(all_nees):.2f}")
    print(f"  Std:    {np.std(all_nees):.2f}")

    print("\nNIS (expected: 2.0 for 2-measurement filter):")
    print(f"  Mean:   {np.mean(all_nis):.2f}")
    print(f"  Std:    {np.std(all_nis):.2f}")

    # Bar-Shalom Monte Carlo test. For a linear-Gaussian filter whose prior,
    # Q and R match the simulation, each step's NEES (NIS) is exactly
    # chi2(dim); the runs are independent, so n_runs * ANEES ~
    # chi2(n_runs * dim) holds exactly at every step.
    anees = nees_by_step.mean(axis=0)
    anis = nis_by_step.mean(axis=0)
    nees_lo, nees_hi = chi2.ppf([0.025, 0.975], n_runs * 4) / n_runs
    nis_lo, nis_hi = chi2.ppf([0.025, 0.975], n_runs * 2) / n_runs
    nees_in = np.sum((anees >= nees_lo) & (anees <= nees_hi))
    nis_in = np.sum((anis >= nis_lo) & (anis <= nis_hi))
    print("\nConsistency check (per-step 95% chi-squared bounds):")
    print(
        f"  ANEES in [{nees_lo:.2f}, {nees_hi:.2f}]: "
        f"{nees_in}/{len(anees)} steps ({100 * nees_in / len(anees):.0f}%)"
    )
    print(
        f"  ANIS in [{nis_lo:.2f}, {nis_hi:.2f}]:  "
        f"{nis_in}/{len(anis)} steps ({100 * nis_in / len(anis):.0f}%)"
    )

    return all_rmse, all_nees, all_nis


def ospa_over_time_demo() -> Tuple[List[float], List[float], List[float]]:
    """Run a GNN multi-target tracker and score its confirmed tracks with OSPA."""
    print("\n" + "=" * 60)
    print("5. OSPA OVER TIME FOR TRACKER EVALUATION")
    print("=" * 60)

    rng = np.random.default_rng(456)

    n_steps = 50
    dt = 1.0
    sigma_meas = 5.0
    p_detect = 0.9
    clutter_rate = 0.5  # mean false alarms per scan
    region = np.array([[0.0, 100.0], [0.0, 80.0]])

    print("\nScenario with target birth/death:")
    print("  - Target 1: present throughout")
    print("  - Target 2: appears at t=10, disappears at t=40")
    print(
        f"  - Detection probability {p_detect}, measurement sigma {sigma_meas} m, "
        f"{clutter_rate} clutter points per scan"
    )

    truth_history = []
    for t in range(n_steps):
        targets = [np.array([10.0 + t * 2, 30.0 + t * 0.5])]
        if 10 <= t < 40:
            targets.append(np.array([80.0 - t * 1.5, 20.0 + t * 1.0]))
        truth_history.append(np.array(targets))

    H = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    R = np.eye(2) * sigma_meas**2
    tracker = MultiTargetTracker(
        state_dim=4,
        meas_dim=2,
        F=lambda T: f_constant_velocity(T, 2),
        H=H,
        Q=lambda T: q_constant_velocity(T, 0.5, 2),
        R=R,
        confirm_hits=3,
        confirm_window=5,
        max_misses=3,
        init_covariance=np.diag([sigma_meas**2, 10.0**2, sigma_meas**2, 10.0**2]),
    )

    c = 50.0
    p = 2
    ospa_history = []
    loc_history = []
    card_history = []
    n_confirmed = []

    for truth in truth_history:
        measurements = [
            target + rng.normal(0.0, sigma_meas, 2)
            for target in truth
            if rng.random() < p_detect
        ]
        for _ in range(rng.poisson(clutter_rate)):
            measurements.append(rng.uniform(region[:, 0], region[:, 1]))

        tracker.process(measurements, dt=dt)
        confirmed = tracker.confirmed_tracks
        n_confirmed.append(len(confirmed))
        estimates = (
            np.array([[trk.state[0], trk.state[2]] for trk in confirmed])
            if confirmed
            else np.empty((0, 2))
        )

        result = ospa(truth, estimates, c=c, p=p)
        ospa_history.append(result.ospa)
        loc_history.append(result.localization)
        card_history.append(result.cardinality)

    true_counts = [len(t) for t in truth_history]
    print(f"\nConfirmed tracks vs truth over {n_steps} scans:")
    print(
        f"  Scans with correct track count: "
        f"{sum(a == b for a, b in zip(n_confirmed, true_counts, strict=True))}"
        f"/{n_steps}"
    )
    print(f"\nOSPA statistics (c={c}, p={p}):")
    print(f"  Mean OSPA:         {np.mean(ospa_history):.2f}")
    print(f"  Mean Localization: {np.mean(loc_history):.2f}")
    print(f"  Mean Cardinality:  {np.mean(card_history):.2f}")

    return ospa_history, loc_history, card_history


def plot_results(
    mc_rmse: List[float],
    mc_nees: List[float],
    mc_nis: List[float],
    ospa_hist: List[float],
    loc_hist: List[float],
    card_hist: List[float],
) -> None:
    """Create performance evaluation plots."""
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Monte Carlo RMSE Distribution",
            "NEES/NIS Distribution",
            "GNN Tracker OSPA Over Time",
            "GNN Tracker OSPA Components",
        ),
    )

    # RMSE histogram
    fig.add_trace(
        go.Histogram(x=mc_rmse, nbinsx=20, name="Position RMSE", marker_color="blue"),
        row=1,
        col=1,
    )

    # NEES/NIS histograms
    fig.add_trace(
        go.Histogram(
            x=mc_nees,
            nbinsx=20,
            name="NEES",
            marker_color="green",
            opacity=0.7,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Histogram(
            x=mc_nis,
            nbinsx=20,
            name="NIS",
            marker_color="orange",
            opacity=0.7,
        ),
        row=1,
        col=2,
    )

    # OSPA over time
    time = list(range(len(ospa_hist)))
    fig.add_trace(
        go.Scatter(x=time, y=ospa_hist, name="OSPA", line=dict(color="red", width=2)),
        row=2,
        col=1,
    )

    # OSPA components
    fig.add_trace(
        go.Scatter(
            x=time,
            y=loc_hist,
            name="Localization",
            line=dict(color="blue", width=1.5),
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=time,
            y=card_hist,
            name="Cardinality",
            line=dict(color="green", width=1.5),
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        title="Performance Evaluation Metrics",
        height=800,
        width=1200,
        showlegend=True,
        barmode="overlay",
    )

    fig.update_xaxes(title_text="RMSE (m)", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Value", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=2)
    fig.update_xaxes(title_text="Time Step", row=2, col=1)
    fig.update_yaxes(title_text="OSPA", row=2, col=1)
    fig.update_xaxes(title_text="Time Step", row=2, col=2)
    fig.update_yaxes(title_text="Component Value", row=2, col=2)

    if SHOW_PLOTS:
        fig.show()
    else:
        fig.write_html(
            str(OUTPUT_DIR / "performance_evaluation.html"),
            include_plotlyjs="cdn",
            div_id="performance_evaluation",
        )
        print("\nInteractive plot saved to performance_evaluation.html")


def main() -> None:
    """Run performance evaluation demonstrations."""
    print("\nPerformance Evaluation Examples")
    print("=" * 60)
    print("Demonstrating pytcl tracker and filter evaluation metrics")

    ospa_demo()
    mospa_demo()
    nees_consistency_demo()
    mc_rmse, mc_nees, mc_nis = monte_carlo_demo()
    ospa_hist, loc_hist, card_hist = ospa_over_time_demo()

    plot_results(mc_rmse, mc_nees, mc_nis, ospa_hist, loc_hist, card_hist)

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
