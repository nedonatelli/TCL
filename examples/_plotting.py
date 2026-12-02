"""Where the example scripts put their Plotly figures.

With ``PYTCL_SHOW_PLOTS`` unset or ``1`` each figure opens in a browser.
With ``PYTCL_SHOW_PLOTS=0`` it is written to ``PYTCL_PLOT_DIR`` (default
``examples/output``) as ``<name>.html``. Examples never write into
``docs/``: ``scripts/generate_gallery_plots.py`` runs them and copies the
plots the gallery embeds, so running an example or the test suite cannot
change a committed file.
"""

import os
from pathlib import Path

SHOW_PLOTS = os.environ.get("PYTCL_SHOW_PLOTS", "1") != "0"
PLOT_DIR = Path(
    os.environ.get("PYTCL_PLOT_DIR") or Path(__file__).resolve().parent / "output"
)


def save_figure(fig, name):
    """Show ``fig`` or write it to ``PLOT_DIR/<name>.html`` and print the path.

    The div id is fixed to ``name`` so rerunning an example rewrites an
    identical file.
    """
    if SHOW_PLOTS:
        fig.show()
        return
    path = PLOT_DIR / f"{name}.html"
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        path,
        include_plotlyjs="cdn",
        full_html=True,
        div_id=name,
        config={"responsive": True},
    )
    print(f"  [plot saved to {path}]")
