"""Generate the interactive plots embedded in the four docs tutorials.

Each plot is drawn from the variables a tutorial's own code computes: the
script executes the page's python blocks under one section heading and plots
their results, so a plot cannot show anything the page's code does not
produce. The previous generator (deleted in v2.11.0 as an orphan while its
output stayed embedded) drew two of the four from invented data: "EKF" and
"UKF" estimates that were truth plus noise of different sizes, and "tracks"
that were truth plus noise, with no filter or tracker run.

Usage::

    python scripts/generate_tutorial_plots.py

``tests/contract/test_tutorial_plots.py`` regenerates every plot and fails
when the committed HTML no longer matches what the pages compute.
"""

import base64
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rst_code_blocks import extract_blocks  # noqa: E402

TUTORIALS = ROOT / "docs" / "tutorials"
OUTPUT_DIR = ROOT / "docs" / "_static" / "images" / "tutorials"

IFRAME_RESIZE_SCRIPT = """
<script>
function sendHeight() {
    var height = document.body.scrollHeight;
    window.parent.postMessage({type: 'iframe-resize', height: height}, '*');
}
window.addEventListener('load', function() {
    sendHeight();
    setTimeout(sendHeight, 100);
    setTimeout(sendHeight, 500);
});
window.addEventListener('resize', sendHeight);
var observer = new MutationObserver(sendHeight);
observer.observe(document.body, {childList: true, subtree: true});
</script>
"""

_UNDERLINE = re.compile(r"^([=\-^~\"'`#*+])\1+\s*$")


def _headings(lines):
    """[(line_index, title, underline_char)] for every section heading."""
    out = []
    for i in range(len(lines) - 1):
        m = _UNDERLINE.match(lines[i + 1])
        title = lines[i].strip()
        if m and title and len(lines[i + 1].rstrip()) >= len(title):
            out.append((i, title, m.group(1)))
    return out


def run_section(page, heading):
    """Execute the python blocks under ``heading`` on ``page``, in order, in
    one namespace, and return that namespace."""
    path = TUTORIALS / f"{page}.rst"
    lines = path.read_text(encoding="utf-8").splitlines()
    heads = _headings(lines)
    levels = list(dict.fromkeys(char for _, _, char in heads))
    matches = [(i, char) for i, title, char in heads if title == heading]
    if len(matches) != 1:
        raise ValueError(f"{path.name}: expected one {heading!r} heading")
    start, char = matches[0]
    end = next(
        (i for i, _, c in heads if i > start and levels.index(c) <= levels.index(char)),
        len(lines),
    )
    blocks = [(n, code) for n, code in extract_blocks(path) if start < n - 1 < end]
    if not blocks:
        raise ValueError(f"{path.name}: no python blocks under {heading!r}")
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for n, code in blocks:
            exec(compile(code, f"{path.name}:{n}", "exec"), ns)  # noqa: S102
    return ns


def kalman_filtering():
    ns = run_section("kalman_filtering", "Complete Example")
    truth, est = ns["true_states"], ns["estimates"]
    meas = np.array(ns["measurements"])
    t = ns["dt"] * np.arange(len(truth))
    err = np.hypot(truth[:, 0] - est[:, 0], truth[:, 2] - est[:, 2])

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Trajectory", f"Position error (RMSE {ns['rmse']:.3f})"),
    )
    fig.add_trace(go.Scatter(x=truth[:, 0], y=truth[:, 2], name="Truth"), 1, 1)
    fig.add_trace(
        go.Scatter(
            x=meas[:, 0],
            y=meas[:, 1],
            mode="markers",
            name="Measurements",
            marker=dict(size=5, opacity=0.6),
        ),
        1,
        1,
    )
    fig.add_trace(go.Scatter(x=est[:, 0], y=est[:, 2], name="KF estimate"), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=err, name="Position error"), 1, 2)
    fig.update_xaxes(title_text="x", row=1, col=1)
    fig.update_yaxes(title_text="y", row=1, col=1)
    fig.update_xaxes(title_text="time (s)", row=1, col=2)
    fig.update_yaxes(title_text="error", row=1, col=2)
    return fig


def nonlinear_filtering():
    ns = run_section("nonlinear_filtering", "Complete Tracking Example")
    truth, ekf, ukf = ns["truth"], ns["ekf_est"], ns["ukf_est"]
    z = np.array(ns["measurements"])
    t = ns["dt"] * np.arange(len(truth))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Range-bearing tracking from a sensor at the origin",
            f"Position error (RMSE: EKF {ns['ekf_rmse']:.3f}, "
            f"UKF {ns['ukf_rmse']:.3f})",
        ),
    )
    fig.add_trace(go.Scatter(x=truth[:, 0], y=truth[:, 2], name="Truth"), 1, 1)
    fig.add_trace(
        go.Scatter(
            x=z[:, 0] * np.cos(z[:, 1]),
            y=z[:, 0] * np.sin(z[:, 1]),
            mode="markers",
            name="Measurements",
            marker=dict(size=5, opacity=0.6),
        ),
        1,
        1,
    )
    fig.add_trace(go.Scatter(x=ekf[:, 0], y=ekf[:, 2], name="EKF"), 1, 1)
    fig.add_trace(go.Scatter(x=ukf[:, 0], y=ukf[:, 2], name="UKF"), 1, 1)
    for name, est in (("EKF", ekf), ("UKF", ukf)):
        err = np.hypot(truth[:, 0] - est[:, 0], truth[:, 2] - est[:, 2])
        fig.add_trace(go.Scatter(x=t, y=err, name=f"{name} error"), 1, 2)
    fig.update_xaxes(title_text="x", row=1, col=1)
    fig.update_yaxes(title_text="y", row=1, col=1)
    fig.update_xaxes(title_text="time (s)", row=1, col=2)
    fig.update_yaxes(title_text="error", row=1, col=2)
    return fig


def multi_target_tracking():
    ns = run_section("multi_target_tracking", "Complete Example")
    history = ns["history"]
    t = ns["dt"] * np.arange(len(history))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Truth, measurements and confirmed GNN tracks",
            f"OSPA (mean {np.mean(ns['ospa_values']):.2f})",
        ),
    )
    truth = np.array([scan["truth"] for scan in history])
    for i in range(truth.shape[1]):
        fig.add_trace(
            go.Scatter(x=truth[:, i, 0], y=truth[:, i, 1], name=f"Target {i} truth"),
            1,
            1,
        )
    meas = np.array([z for scan in history for z in scan["measurements"]])
    fig.add_trace(
        go.Scatter(
            x=meas[:, 0],
            y=meas[:, 1],
            mode="markers",
            name="Measurements and clutter",
            marker=dict(size=4, opacity=0.5, color="gray"),
        ),
        1,
        1,
    )
    track_ids = sorted({tid for scan in history for tid in scan["tracks"]})
    for tid in track_ids:
        pts = np.array(
            [scan["tracks"].get(tid, (np.nan, np.nan)) for scan in history],
            dtype=float,
        )
        fig.add_trace(
            go.Scatter(
                x=pts[:, 0],
                y=pts[:, 1],
                mode="lines+markers",
                name=f"Track {tid}",
                marker=dict(size=4),
            ),
            1,
            1,
        )
    fig.add_trace(go.Scatter(x=t, y=ns["ospa_values"], name="OSPA"), 1, 2)
    fig.update_xaxes(title_text="x", row=1, col=1)
    fig.update_yaxes(title_text="y", row=1, col=1)
    fig.update_xaxes(title_text="time (s)", row=1, col=2)
    fig.update_yaxes(title_text="OSPA (c = 50, p = 2)", row=1, col=2)
    return fig


def signal_processing():
    ns = run_section("signal_processing", "Digital Filter Design")
    t, resp = ns["t"], ns["resp"]
    shown = t <= 0.2

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "20 Hz + 100 Hz signal, first 0.2 s",
            f"4th-order Butterworth lowpass, {ns['cutoff']} Hz cutoff",
        ),
    )
    for name, y in (
        ("Input", ns["signal"]),
        ("apply_filter (causal)", ns["filtered"]),
        ("filtfilt (zero phase)", ns["filtered_zp"]),
    ):
        fig.add_trace(go.Scatter(x=t[shown], y=y[shown], name=name), 1, 1)
    fig.add_trace(
        go.Scatter(
            x=resp.frequencies,
            y=20 * np.log10(np.maximum(resp.magnitude, 1e-12)),
            name="Magnitude response",
        ),
        1,
        2,
    )
    fig.add_vline(x=ns["cutoff"], line_dash="dash", row=1, col=2)
    fig.update_xaxes(title_text="time (s)", row=1, col=1)
    fig.update_yaxes(title_text="amplitude", row=1, col=1)
    fig.update_xaxes(title_text="frequency (Hz)", row=1, col=2)
    fig.update_yaxes(title_text="magnitude (dB)", range=[-80, 5], row=1, col=2)
    return fig


PLOTS = {
    "kalman_filtering": kalman_filtering,
    "nonlinear_filtering": nonlinear_filtering,
    "multi_target_tracking": multi_target_tracking,
    "signal_processing": signal_processing,
}


def figure_html(name, fig):
    """Responsive, CDN-backed HTML with a fixed div id so regeneration is
    byte-stable, plus the script that sizes the docs page's iframe."""
    fig.update_layout(autosize=True, height=500, margin=dict(t=60))
    html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=True,
        div_id=name,
        config={"responsive": True},
    )
    return html.replace("</body>", IFRAME_RESIZE_SCRIPT + "</body>")


def _decode(value):
    if isinstance(value, dict) and "bdata" in value:
        a = np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
        shape = value.get("shape")
        if isinstance(shape, str):
            shape = [int(n) for n in shape.split(",")]
        return a.reshape(shape) if shape else a
    if isinstance(value, list) and value and not isinstance(value[0], str):
        return np.asarray(value, dtype=float)
    return value


def plotted(html):
    """(traces, layout) from a plot's HTML, with arrays decoded."""
    m = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*', html)
    if m is None:
        raise ValueError("no Plotly.newPlot call")
    decoder = json.JSONDecoder()
    traces, i = decoder.raw_decode(html, m.end())
    i = html.index(",", i) + 1
    while html[i].isspace():
        i += 1
    layout, _ = decoder.raw_decode(html, i)
    layout.pop("template", None)
    decoded = [{k: _decode(v) for k, v in trace.items()} for trace in traces]
    return decoded, layout


def differences(committed_html, fresh_html, rtol=1e-6):
    """Human-readable differences between two plots' data and layout.

    Each array is compared against its own scale: ``rtol`` of its largest
    magnitude. Platforms' BLAS and libm differ by more than an ulp after a
    hundred filter steps (Linux and macOS disagreed beyond 1e-9 of scale on
    the UKF error trace), while a fabricated or stale trace differs at order
    one.
    """
    old, old_layout = plotted(committed_html)
    new, new_layout = plotted(fresh_html)
    out = []
    if len(old) != len(new):
        out.append(f"trace count {len(old)} -> {len(new)}")
    for i, (a, b) in enumerate(zip(old, new, strict=False)):
        for key in sorted(set(a) | set(b)):
            x, y = a.get(key), b.get(key)
            if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
                if x.shape != y.shape:
                    out.append(f"trace {i} {key}: shape {x.shape} -> {y.shape}")
                else:
                    xf, yf = x.astype(float), y.astype(float)
                    scale = max(1.0, float(np.nanmax(np.abs(xf), initial=0)))
                    if not np.allclose(
                        xf, yf, rtol=0, atol=rtol * scale, equal_nan=True
                    ):
                        worst = float(np.nanmax(np.abs(xf - yf)))
                        out.append(
                            f"trace {i} ({b.get('name')}) {key}: values differ "
                            f"(max |diff| {worst:.3g} vs scale {scale:.3g})"
                        )
            elif isinstance(x, np.ndarray) != isinstance(y, np.ndarray) or (
                not isinstance(x, np.ndarray) and x != y
            ):
                out.append(f"trace {i} {key}: {x!r} -> {y!r}")
    if old_layout != new_layout:
        out.append("layout differs")
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in PLOTS.items():
        path = OUTPUT_DIR / f"{name}.html"
        path.write_text(figure_html(name, build()), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
