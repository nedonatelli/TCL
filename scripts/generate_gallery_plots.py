"""Refresh the examples-gallery plots from fresh runs of the example scripts.

Every plot under ``docs/_static/images/examples/`` is the output of one
script in ``examples/``, run as-is: this script runs each example with
``PYTCL_PLOT_DIR`` pointed at a scratch directory of its own, copies the
plots the docs embed, and deletes committed plots that nothing embeds.

It replaces ``scripts/generate_example_plots.py``, which drew its own
figures for the gallery; most showed invented data (filter "estimates"
built as truth plus noise, an "EGM96" anomaly that was ``30 sin(lat)``).

Usage::

    python scripts/generate_gallery_plots.py

``tests/contract/test_gallery_plots.py`` reruns the examples and fails when a
committed plot no longer matches its producer.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DOCS = ROOT / "docs"
GALLERY = DOCS / "_static" / "images" / "examples"
TIMEOUT_S = 600

_EMBED = re.compile(r"_static/images/examples/(\w+)\.html")


def example_scripts():
    return sorted(p for p in EXAMPLES.glob("*.py") if not p.name.startswith("_"))


def embedded():
    """{plot name: set of docs pages (relative to docs/) that embed it}."""
    out = {}
    for page in DOCS.rglob("*.rst"):
        if "_build" in page.parts:
            continue
        for name in _EMBED.findall(page.read_text(encoding="utf-8")):
            out.setdefault(name, set()).add(page.relative_to(DOCS).as_posix())
    return out


def _run(script, out_dir):
    env = dict(os.environ)
    env.update(
        PYTCL_SHOW_PLOTS="0",
        PYTCL_PLOT_DIR=str(out_dir),
        MPLBACKEND="Agg",
    )
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} exited {proc.returncode}:\n{proc.stderr}")
    return script


def run_examples(scratch):
    """Run every example into ``scratch/<stem>/``.

    Returns {plot name: (example script, plot path)}. A plot name produced by
    two scripts raises: the gallery needs one producer per plot.
    """
    subprocess.run(
        [sys.executable, str(EXAMPLES / "data" / "generate_datasets.py")],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    scripts = example_scripts()
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        list(pool.map(lambda s: _run(s, Path(scratch) / s.stem), scripts))
    produced = {}
    for script in scripts:
        for plot in sorted((Path(scratch) / script.stem).glob("*.html")):
            if plot.stem in produced:
                raise RuntimeError(
                    f"{plot.stem}.html is written by both "
                    f"{produced[plot.stem][0].name} and {script.name}"
                )
            produced[plot.stem] = (script, plot)
    return produced


def main():
    wanted = embedded()
    with tempfile.TemporaryDirectory() as scratch:
        produced = run_examples(scratch)
        missing = sorted(set(wanted) - set(produced))
        if missing:
            raise SystemExit(
                f"embedded but produced by no example: {', '.join(missing)}"
            )
        GALLERY.mkdir(parents=True, exist_ok=True)
        for name in sorted(wanted):
            shutil.copyfile(produced[name][1], GALLERY / f"{name}.html")
    for stale in sorted(GALLERY.glob("*.html")):
        if stale.stem not in wanted:
            stale.unlink()
            print(f"removed {stale.relative_to(ROOT)} (embedded nowhere)")
    print(f"wrote {len(wanted)} gallery plots")


if __name__ == "__main__":
    main()
