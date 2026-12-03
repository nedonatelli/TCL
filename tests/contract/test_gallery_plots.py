"""Every examples-gallery plot must be what its example script produces.

Fourteen gallery plots were drawn by a separate generator from invented
data (particle "clouds", smoother and INS "estimates" built as truth plus
noise, an "EGM96" anomaly that was ``30 sin(lat)``), and pages embedded
plots borrowed from unrelated examples. Now each plot comes from one
example, run as-is by ``scripts/generate_gallery_plots.py``; these tests
keep it that way.
"""

import re
import tempfile
from pathlib import Path

import pytest

from scripts import generate_gallery_plots as gallery
from scripts import plot_compare


def _committed():
    return {p.stem for p in gallery.GALLERY.glob("*.html")}


def test_committed_plots_are_exactly_the_embedded_ones():
    wanted = set(gallery.embedded())
    committed = _committed()
    assert committed - wanted == set(), "committed but embedded nowhere"
    assert wanted - committed == set(), "embedded but not committed"


@pytest.fixture(scope="module")
def produced():
    pytest.importorskip("plotly")
    with tempfile.TemporaryDirectory() as scratch:
        mapping = gallery.run_examples(scratch)
        yield {
            name: (script, path.read_text(encoding="utf-8"))
            for name, (script, path) in mapping.items()
        }


@pytest.mark.examples
def test_every_embedded_plot_has_a_producer(produced):
    assert set(gallery.embedded()) - set(produced) == set()


@pytest.mark.examples
def test_pages_embed_only_their_own_examples_plots(produced):
    """docs/examples/<category>/<stem>.rst shows only plots from
    examples/<stem>.py; category index pages may show any example's."""
    wrong = []
    for name, pages in gallery.embedded().items():
        script = produced[name][0].stem if name in produced else None
        for page in pages:
            m = re.fullmatch(r"examples/[^/]+/(\w+)\.rst", page)
            if m and m.group(1) != "index" and m.group(1) != script:
                wrong.append(f"{page} embeds {name}.html from {script}.py")
    assert not wrong, "\n".join(wrong)


@pytest.mark.examples
@pytest.mark.parametrize("name", sorted(_committed()))
def test_committed_plot_matches_a_fresh_run(name, produced):
    script, fresh = produced[name]
    committed = (gallery.GALLERY / f"{name}.html").read_text(encoding="utf-8")
    diffs = plot_compare.differences(committed, fresh)
    assert not diffs, (
        f"{name}.html no longer matches {Path(script).name}; run "
        f"python scripts/generate_gallery_plots.py. Differences: {diffs}"
    )
