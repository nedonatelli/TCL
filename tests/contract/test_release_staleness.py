"""Gates for the release-facing prose that keeps going stale.

Each test covers a staleness class that has actually bitten:

1. Version stamps scattered across prose files drifting from the real
   version (ROADMAP still said v2.6.0 during v2.7.0 prep).
2. Hardcoded counts (README hero line and badges, parity-inventory
   closing paragraph) drifting from measured reality.
3. "Unported"/"missing" prose claims outliving the port that falsified
   them (docs/api/atmosphere.rst still called the ray tracers unported
   two merged PRs after they shipped).

Like the dead-parameter gate's ALLOWED dict, the CLAIMED_ABSENT registry
below is self-policing: entries must both (a) name symbols that do not
exist and (b) match text actually present in the claiming file, so stale
registry entries fail from the other direction.
"""

import importlib
import inspect
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_changelog_entry, check_coverage_claim

REPO = Path(__file__).parent.parent.parent


def _read(rel):
    return (REPO / rel).read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# 1. Version stamps
# --------------------------------------------------------------------------


def _pyproject_version():
    m = re.search(r'^version = "(\d+\.\d+\.\d+)"', _read("pyproject.toml"), re.M)
    assert m, "version not found in pyproject.toml"
    return m.group(1)


def test_version_stamps_agree():
    version = _pyproject_version()
    import pytcl

    assert pytcl.__version__ == version

    m = re.search(r"^## \[(\d+\.\d+\.\d+)\]", _read("CHANGELOG.md"), re.M)
    assert m and m.group(1) == version, (
        f"CHANGELOG's newest release entry is {m and m.group(1)}, "
        f"pyproject says {version}"
    )

    m = re.search(r"\*\*Current Version:\*\* v(\d+\.\d+\.\d+)", _read("ROADMAP.md"))
    assert m and m.group(1) == version, (
        f"ROADMAP.md header says v{m and m.group(1)}, pyproject says {version}"
    )

    m = re.search(r"Current State \(v(\d+\.\d+\.\d+)\)", _read("docs/roadmap.rst"))
    assert m and m.group(1) == version, (
        f"docs/roadmap.rst Current State says v{m and m.group(1)}, "
        f"pyproject says {version}"
    )

    contributing = _read("CONTRIBUTING.md")
    for pattern, label in [
        (r"\*\*Version:\*\* v(\d+\.\d+\.\d+)", "CONTRIBUTING version line"),
        (r"Current metrics \(v(\d+\.\d+\.\d+)\)", "CONTRIBUTING metrics header"),
    ]:
        m = re.search(pattern, contributing)
        assert m and m.group(1) == version, (
            f"{label} says v{m and m.group(1)}, pyproject says {version}"
        )


def test_claude_md_version_matches():
    m = re.search(r"\*\*Version:\*\* (\d+\.\d+\.\d+)", _read("CLAUDE.md"))
    assert m and m.group(1) == _pyproject_version()


def test_changelog_has_an_unreleased_section():
    check_changelog_entry.unreleased_lines(_read("CHANGELOG.md"))


# --------------------------------------------------------------------------
# 2. Hardcoded counts
# --------------------------------------------------------------------------


def _count_functions():
    count = 0
    for path in (REPO / "pytcl").rglob("*.py"):
        count += sum(
            1
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("def ")
        )
    return count


def _count_modules():
    return sum(
        1 for p in (REPO / "pytcl").rglob("*.py") if "__pycache__" not in p.parts
    )


def _recorded_test_count():
    """CONTRIBUTING's measured full-suite collection count.

    The single source of truth for test-count claims: collection is
    environment-dependent (CI cells without the optional extras collect
    ~7% fewer tests), so cross-file checks compare against this recorded
    number, and a separate full-environment-only test keeps it fresh.
    """
    m = re.search(
        r"measured ([\d,]+) via\s+`pytest --collect-only`", _read("CONTRIBUTING.md")
    )
    assert m, "CONTRIBUTING measured test count not found"
    return int(m.group(1).replace(",", ""))


def _environment_is_full():
    """The dev environment with every extra; thin CI cells are not."""
    import importlib.util

    return all(
        importlib.util.find_spec(mod) is not None
        for mod in ("mlx", "plotly", "pyais", "polars")
    )


def test_readme_hero_counts_current():
    """The README hero line may round down, but not overstate or lag far."""
    readme = _read("README.md")
    m = re.search(
        r"\*\*([\d,]+)\+ functions\*\* \| \*\*([\d,]+) modules\*\* \| "
        r"\*\*([\d,]+)\+ tests\*\* \| \*\*(\d+)% coverage\*\*",
        readme,
    )
    assert m, "README hero counts line not found or format changed"
    fn_claim, mod_claim, test_claim = (
        int(m.group(1).replace(",", "")),
        int(m.group(2).replace(",", "")),
        int(m.group(3).replace(",", "")),
    )

    fn_actual = _count_functions()
    assert fn_claim <= fn_actual <= fn_claim + 200, (
        f"README claims {fn_claim}+ functions, measured {fn_actual}; "
        "update the hero line (both directions gate: no overstatement, "
        "no lagging more than 200 behind)"
    )
    mod_actual = _count_modules()
    assert mod_claim == mod_actual, (
        f"README claims {mod_claim} modules, measured {mod_actual}"
    )
    recorded = _recorded_test_count()
    assert test_claim <= recorded <= test_claim + 1500, (
        f"README claims {test_claim}+ tests, CONTRIBUTING records {recorded}"
    )

    badge = re.search(r"badge/tests-(\d+)%2B%20passing", readme)
    assert badge and int(badge.group(1)) == test_claim, (
        "README tests badge disagrees with the hero line"
    )


def test_coverage_claims_are_synchronized():
    """Every hardcoded coverage % equals the CONTRIBUTING measurement.

    CONTRIBUTING is the single source: it cites the CI run that measured
    its number. The README badge/hero and docs/index.rst must match it
    (rounded down to a whole percent), so a re-measurement updates
    everything or the gate fails.
    """
    m = re.search(r"\*\*Coverage:\*\* (\d+)\.(\d+)%", _read("CONTRIBUTING.md"))
    assert m, "CONTRIBUTING coverage measurement not found"
    whole = int(m.group(1))

    readme = _read("README.md")
    hero = re.search(r"\*\*(\d+)% coverage\*\*", readme)
    assert hero and int(hero.group(1)) == whole, (
        f"README hero says {hero and hero.group(1)}%, CONTRIBUTING measures "
        f"{m.group(0)}"
    )
    badge = re.search(r"badge/coverage-(\d+)%25", readme)
    assert badge and int(badge.group(1)) == whole, (
        f"README coverage badge says {badge and badge.group(1)}%, "
        f"CONTRIBUTING measures {m.group(0)}"
    )
    idx = re.search(r"(\d+)% coverage", _read("docs/index.rst"))
    assert idx and int(idx.group(1)) == whole, (
        f"docs/index.rst says {idx and idx.group(1)}%, CONTRIBUTING "
        f"measures {m.group(0)}"
    )
    exact = f"{m.group(1)}.{m.group(2)}"
    roadmap = re.search(
        r"coverage measured honestly \((\d+\.\d+)%", _read("docs/roadmap.rst")
    )
    assert roadmap and roadmap.group(1) == exact, (
        f"docs/roadmap.rst says {roadmap and roadmap.group(1)}%, CONTRIBUTING "
        f"measures {exact}%"
    )


def test_landing_page_metrics_come_from_contributing():
    """The site's landing page shows CONTRIBUTING's measured figures.

    It carried its own hardcoded coverage (90% while CI measured 95.25%)
    and a ``def test_`` grep labeled "Test Cases"; both now read the
    metrics block, and every placeholder in the page must have a value.
    """
    sys.path.insert(0, str(REPO / "docs"))
    try:
        import project_metadata
    finally:
        sys.path.pop(0)
    recorded = project_metadata.recorded_metrics()
    assert int(recorded["coverage"]) == math.floor(_contributing_coverage_percent())
    assert int(recorded["tests"].replace(",", "")) == _recorded_test_count()
    landing = _read("docs/_static/landing.html")
    conf = _read("docs/conf.py")
    for placeholder in set(re.findall(r"@[A-Z_]+@", landing)):
        assert f'"{placeholder}":' in conf, (
            f"{placeholder} has no replacement in conf.py"
        )


ROADMAP_START = "<!-- roadmap-next:start -->"
ROADMAP_END = "<!-- roadmap-next:end -->"


def test_docs_roadmap_includes_the_next_release_from_roadmap_md():
    """docs/roadmap.rst renders ROADMAP.md's next-release section, not a copy.

    It was a hand-maintained mirror, and mirrors drift. The markers must
    each appear once, in order, around a non-empty section, and the include
    must name them.
    """
    roadmap = _read("ROADMAP.md")
    assert roadmap.count(ROADMAP_START) == 1 and roadmap.count(ROADMAP_END) == 1
    body = roadmap[
        roadmap.index(ROADMAP_START) + len(ROADMAP_START) : roadmap.index(ROADMAP_END)
    ]
    assert body.strip().startswith(("-", "The")), "the included section is empty"
    rst = _read("docs/roadmap.rst")
    assert ".. include:: ../ROADMAP.md" in rst
    assert f":start-after: {ROADMAP_START}" in rst
    assert f":end-before: {ROADMAP_END}" in rst


def _contributing_coverage_percent():
    m = re.search(r"\*\*Coverage:\*\* (\d+\.\d+)%", _read("CONTRIBUTING.md"))
    assert m, "CONTRIBUTING coverage measurement not found"
    return float(m.group(1))


def _ci_cov_fail_under():
    gates = re.findall(r"--cov-fail-under=(\d+)", _read(".github/workflows/ci.yml"))
    assert len(gates) == 1, f"expected one --cov-fail-under in ci.yml, found {gates}"
    return int(gates[0])


def test_coverage_gate_is_the_measurement_minus_three():
    """CI's floor tracks the measurement with the house 3-point headroom.

    A floor far below the measurement lets coverage fall by the gap with
    the check still green: 85 against a measured 94.60 was 9 points of
    unguarded regression.
    """
    measured = _contributing_coverage_percent()
    gate = _ci_cov_fail_under()
    assert gate == math.floor(measured - 3)


def test_coverage_claim_script_reads_contributing():
    text = check_coverage_claim.CONTRIBUTING.read_text(encoding="utf-8")
    assert 50.0 < check_coverage_claim.recorded_percent(text) <= 100.0


# Validation files grew 63 -> 70 -> 82 across the last two full releases
# (v2.10.0 -> v2.11.0 -> this patch), i.e. roughly 7-12 per release; every
# oracle test PR adds one, so an exact count broke three consecutive PRs
# of v2.11.1. +20 absorbs a release's worth of that growth (and then
# some) while still failing on a claim that has gone genuinely stale.
VALIDATION_FILE_BAND = 20


def test_parity_inventory_closing_counts():
    text = _read("docs/matlab_parity_inventory.rst")
    m = re.search(
        r"test suite of ([\d,]+)\+\s*\ncases that includes (\d+)\+ validation files",
        text,
    )
    assert m, "parity inventory closing counts not found or format changed"
    test_claim = int(m.group(1).replace(",", ""))
    val_claim = int(m.group(2))
    recorded = _recorded_test_count()
    assert test_claim <= recorded <= test_claim + 1500
    val_actual = len(list((REPO / "tests" / "validation").glob("*.py")))
    suggested = (val_actual // 10) * 10
    assert val_claim <= val_actual <= val_claim + VALIDATION_FILE_BAND, (
        f"inventory claims {val_claim}+ validation files, found {val_actual} "
        f"(band is [{val_claim}, {val_claim + VALIDATION_FILE_BAND}]); in "
        "docs/matlab_parity_inventory.rst replace 'cases that includes "
        f"{val_claim}+ validation files' with 'cases that includes "
        f"{suggested}+ validation files'"
    )


def test_recorded_test_count_is_fresh():
    """Collection must match CONTRIBUTING's recorded number.

    Runs only where the full extras are installed: collection counts are
    environment-dependent, and a thin environment would falsify a true
    claim. The recorded number may lag actual growth by up to 300 tests
    before it must be re-measured, and may never overstate.
    """
    if not _environment_is_full():
        pytest.skip(
            "optional extras missing: full-suite collection is not "
            "measurable in this environment"
        )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-p", "no:cacheprovider"],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    m = re.search(r"(\d+) tests collected", result.stdout)
    assert m, f"could not parse collection output:\n{result.stdout[-2000:]}"
    collected = int(m.group(1))
    recorded = _recorded_test_count()
    assert recorded <= collected <= recorded + 300, (
        f"CONTRIBUTING records {recorded} tests, collection finds "
        f"{collected}; re-measure and update the metrics block"
    )


# --------------------------------------------------------------------------
# 3. "Unported" prose claims
# --------------------------------------------------------------------------

# Every prose claim that something is NOT ported, registered as (file,
# text that carries the claim, dotted names that would exist if the claim
# became false). When a port ships under one of these names, this gate
# fails and forces the prose update that docs/api/atmosphere.rst missed
# for two releases.
# The registry holds every absence claim found by a grep for "unported"
# and "not ported" in docs/*.rst on 2026-10-23, each verified against the
# code. Not registered: matlab_migration_map.rst:75 and
# matlab_parity_inventory.rst:358 are pointers and summaries naming no
# function; migration_guide.rst:388 ("refraction is unported") is false and
# PR 0 (Task 0.2) removes it. An empty registry makes both tests below loop
# over nothing and pass unconditionally, which it did from 6370238 until
# v2.12.0 (test_claimed_absent_registry_is_populated now forbids that).
# PR 8 adds the v2.13 entries PR 0 wrote (Task 8.2).
#
# "symbols" are names that would exist if the port shipped; "parameters"
# maps an existing function to arguments it would gain.
CLAIMED_ABSENT: list = [
    {
        "file": "docs/matlab_migration_map.rst",
        "text": "*unported* -- MATLAB's ``perm`` is the matrix **permanent**",
        "symbols": [
            "pytcl.mathematical_functions.combinatorics.permanent",
            "pytcl.mathematical_functions.permanent",
            "pytcl.mathematical_functions.basic_matrix.permanent",
        ],
    },
    {
        "file": "docs/matlab_migration_map.rst",
        "text": "``zTx``/``zRx`` arguments of ``Cart2Sphere`` — are unported",
        "parameters": {
            "pytcl.coordinate_systems.cart2sphere": ["z_tx", "z_rx", "zTx", "zRx"],
        },
    },
    {
        "file": "docs/matlab_parity_inventory.rst",
        "text": "17-file ``Array_Processing`` subtree (tapering, beam patterns,",
        "symbols": [
            "pytcl.array_processing",
            "pytcl.mathematical_functions.array_processing",
            "pytcl.mathematical_functions.signal_processing.array_processing",
        ],
    },
    {
        "file": "docs/matlab_parity_inventory.rst",
        "text": "coefficient-returning functions -- Earth2014 and EGM2008 terrain --",
        "symbols": [
            "pytcl.terrain.get_earth2014_terrain_coeffs",
            "pytcl.terrain.get_egm2008_terrain_coeffs",
            "pytcl.gravity.get_earth2014_terrain_coeffs",
            "pytcl.gravity.get_egm2008_terrain_coeffs",
        ],
    },
    # The v2.13 ports, named as ROADMAP.md names them.
    {
        "file": "ROADMAP.md",
        "text": "(Ryser's formula); pytcl `matrix_permanent`.",
        "symbols": [
            "pytcl.mathematical_functions.combinatorics.matrix_permanent",
            "pytcl.mathematical_functions.matrix_permanent",
            "pytcl.mathematical_functions.basic_matrix.matrix_permanent",
        ],
    },
    {
        "file": "ROADMAP.md",
        "text": "pytcl `state_cart2ruv`, the inverse of the shipped `state_ruv2cart`.",
        "symbols": [
            "pytcl.coordinate_systems.conversions.uv.state_cart2ruv",
            "pytcl.coordinate_systems.state_cart2ruv",
        ],
    },
    {
        "file": "ROADMAP.md",
        "text": "`reduce_mixture_runnalls` gains `gamma` and `k_max`.",
        "parameters": {
            "pytcl.clustering.gaussian_mixture.reduce_mixture_runnalls": [
                "gamma",
                "k_max",
            ],
        },
    },
    {
        "file": "docs/matlab_parity_inventory.rst",
        "text": "``stateCart2Ruv`` (planned\n       for v2.13; pytcl has the inverse ``state_ruv2cart``)",
        "symbols": [
            "pytcl.coordinate_systems.conversions.uv.state_cart2ruv",
            "pytcl.coordinate_systems.state_cart2ruv",
        ],
    },
]


def _lookup(dotted):
    """The object a dotted name refers to, or None if it does not resolve."""
    parts = dotted.split(".")
    for split in range(len(parts), 0, -1):
        try:
            mod = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        obj = mod
        try:
            for attr in parts[split:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return None
        return obj
    return None


def _resolves(dotted):
    return _lookup(dotted) is not None


def test_unported_claims_have_not_shipped():
    for claim in CLAIMED_ABSENT:
        rel = claim["file"]
        text = _read(rel)
        assert claim["text"] in text, (
            f"{rel} no longer contains the registered claim text "
            f"{claim['text']!r} -- update CLAIMED_ABSENT to match the prose"
        )
        for dotted in claim.get("symbols", []):
            assert not _resolves(dotted), (
                f"{rel} claims {dotted} is unported, but it now resolves -- "
                "update the prose (and then this registry)"
            )
        for dotted, names in claim.get("parameters", {}).items():
            func = _lookup(dotted)
            assert func is not None, f"{dotted} no longer resolves; update {rel}"
            present = set(inspect.signature(func).parameters) & set(names)
            assert not present, (
                f"{rel} claims {dotted} lacks {sorted(present)}, but it now "
                "takes them -- update the prose (and then this registry)"
            )


def test_claimed_absent_registry_is_not_stale():
    """Registered files must exist; an entry must name something to check."""
    for claim in CLAIMED_ABSENT:
        rel = claim["file"]
        assert (REPO / rel).exists(), f"{rel} disappeared; update CLAIMED_ABSENT"
        assert claim.get("symbols") or claim.get("parameters"), (
            f"{rel} entry {claim['text']!r} has nothing to check"
        )


def test_claimed_absent_registry_is_populated():
    assert CLAIMED_ABSENT, "the registry is empty, so both absence tests are vacuous"
