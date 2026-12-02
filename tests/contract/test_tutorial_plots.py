"""The tutorial plots must show what the tutorials' own code computes.

Two of the four plots embedded in docs/tutorials/ were drawn from invented
data for most of 2026: "EKF" and "UKF" estimates that were truth plus noise
of two sizes, and multi-target "tracks" that were truth plus noise, with no
filter or tracker run. Their generator had been deleted as an orphan, so
nothing could have noticed. scripts/generate_tutorial_plots.py now draws
each plot from the page's own code; this gate regenerates every plot and
compares it with the committed HTML.
"""

import json
import re

import numpy as np
import pytest

pytest.importorskip("plotly")

from scripts import generate_tutorial_plots as gen  # noqa: E402
from scripts import plot_compare  # noqa: E402


@pytest.fixture(scope="module")
def fresh():
    return {name: gen.figure_html(name, build()) for name, build in gen.PLOTS.items()}


def _committed(name):
    return (gen.OUTPUT_DIR / f"{name}.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", sorted(gen.PLOTS))
def test_committed_plot_matches_its_page(name, fresh):
    diffs = plot_compare.differences(_committed(name), fresh[name])
    assert not diffs, (
        f"{name}.html no longer matches docs/tutorials/{name}.rst; run "
        f"python scripts/generate_tutorial_plots.py. Differences: {diffs}"
    )


@pytest.mark.parametrize("name", sorted(gen.PLOTS))
def test_every_trace_carries_data(name):
    traces, _ = plot_compare.plotted(_committed(name))
    assert traces
    for trace in traces:
        assert isinstance(trace["x"], np.ndarray) and trace["x"].size > 0
        assert isinstance(trace["y"], np.ndarray) and trace["y"].size > 0


def test_every_embedded_tutorial_plot_has_a_generator():
    embedded = set()
    for page in gen.TUTORIALS.glob("*.rst"):
        embedded |= set(
            re.findall(r"_static/images/tutorials/(\w+)\.html", page.read_text("utf-8"))
        )
    assert embedded == set(gen.PLOTS)


def test_comparison_detects_a_changed_value(fresh):
    html = fresh["kalman_filtering"]
    m = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*', html)
    traces, end = json.JSONDecoder().raw_decode(html, m.end())
    y = plot_compare._decode(traces[2]["y"]).astype(float).copy()
    y[10] += 1e-3
    traces[2]["y"] = y.tolist()
    altered = html[: m.end()] + json.dumps(traces) + html[end:]
    (diff,) = plot_compare.differences(html, altered)
    assert diff.startswith("trace 2 (KF estimate) y: values differ (max |diff| 0.001")


def test_section_lookup_rejects_a_missing_heading():
    with pytest.raises(ValueError, match="No Such Heading"):
        gen.run_section("kalman_filtering", "No Such Heading")
