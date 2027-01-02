"""Gate: MATLAB-compared ports gain a reference independent of MATLAB.

A comparison against captured MATLAB output protects a MATLAB defect as
faithfully as a correct result. ``scripts/matlab_parity_gaps.py --independent``
lists the migration-map rows that a ``@pytest.mark.matlab_validated`` test
covers but no ``@pytest.mark.independent_oracle`` test does;
``independent_oracle_baseline.txt`` freezes that list so it can only shrink.
"""

import ast
from pathlib import Path

from scripts.matlab_parity_gaps import (
    NO_INDEPENDENT_REFERENCE,
    ORACLE_INDIRECT_ONLY,
    ORACLE_MARKER,
    canonical,
    format_gaps,
    map_rows,
    oracle_gaps,
    reference_roots,
    tagged_references,
)

TESTS = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("independent_oracle_baseline.txt")

# Test files that hold independent_oracle tests without importing a
# REFERENCE_IMPORTS module, each with the closed form or enumeration that
# serves as the reference.
ORACLE_FILE_EXEMPTIONS: dict[str, str] = {
    "tests/unit/test_matrix_decompositions.py": (
        "tria's single-column case is checked against the closed form S = |A|"
    ),
    "tests/validation/test_coeffs_utm_msis_matlab.py": (
        "UTM band X is the standard's closed-form rule (72 <= lat < 84), and "
        "sea-level pressure is checked against the physical bound on altitude"
    ),
    "tests/validation/test_nrlmsise00.py": (
        "the reference is the NRL C reference's published self-test output "
        "in csrc/nrlmsise00/DOCUMENTATION"
    ),
    "tests/validation/test_pyiri.py": (
        "the reference is IRI-2020 itself, captured by iricore into "
        "tests/fixtures/iri/, plus a grid-invariance property"
    ),
}


def _lines():
    return BASELINE.read_text(encoding="utf-8").splitlines()


def _current():
    return format_gaps(
        oracle_gaps(
            map_rows(),
            tagged_references(TESTS),
            tagged_references(TESTS, marker=ORACLE_MARKER),
        )
    )


def _files_with_marker():
    for path in sorted(TESTS.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(
            isinstance(n, ast.Attribute) and n.attr == ORACLE_MARKER
            for n in ast.walk(tree)
        ):
            yield path, tree


def test_oracle_gap_list_matches_baseline():
    current = _current()
    if current == BASELINE.read_text(encoding="utf-8"):
        return
    baseline = set(_lines())
    now = set(current.splitlines())
    raise AssertionError(
        "The list of MATLAB-compared rows with no independent check changed.\n"
        f"Closed (delete these from the baseline): {sorted(baseline - now)}\n"
        f"Added (a row lost its independent check or a new MATLAB-compared "
        f"row has none; add only deliberately and say why in the PR): "
        f"{sorted(now - baseline)}\n"
        "Regenerate with:\n"
        "  uv run python scripts/matlab_parity_gaps.py --independent --write "
        "tests/contract/independent_oracle_baseline.txt"
    )


def test_oracle_baseline_names_are_map_rows():
    names = {row.matlab for row in map_rows()}
    malformed = [line for line in _lines() if line.count(" | ") != 1]
    assert not malformed, f"baseline lines not shaped 'section | name': {malformed}"
    stale = [line for line in _lines() if line.split(" | ")[1] not in names]
    assert not stale, f"baseline lines that are not map rows: {stale}"


def test_registry_names_are_map_rows():
    names = {row.matlab for row in map_rows()}
    for registry in (NO_INDEPENDENT_REFERENCE, ORACLE_INDIRECT_ONLY):
        stale = sorted(set(registry) - names)
        assert not stale, f"registry entries that are not map rows: {stale}"


def test_registry_reasons_are_stated():
    for registry in (NO_INDEPENDENT_REFERENCE, ORACLE_INDIRECT_ONLY):
        thin = sorted(k for k, v in registry.items() if len(v.strip()) < 20)
        assert not thin, f"registry entries without a stated reason: {thin}"


def test_registered_rows_are_not_oracle_covered():
    oracle = tagged_references(TESTS, marker=ORACLE_MARKER)
    stale = sorted(
        row.matlab
        for row in map_rows()
        if row.matlab in NO_INDEPENDENT_REFERENCE
        and any(canonical(t) in oracle for t in row.targets)
    )
    assert not stale, (
        f"registered as having no independent reference, yet an "
        f"independent_oracle test covers them; remove the entries: {stale}"
    )


def test_marker_is_not_module_level():
    """A module-wide mark would count every test in a file as a reference check."""
    offenders = []
    for path, tree in _files_with_marker():
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
            ):
                if ORACLE_MARKER in ast.unparse(node.value):
                    offenders.append(str(path.relative_to(TESTS)))
    assert not offenders, f"module-level independent_oracle marks: {offenders}"


def test_marked_files_import_a_reference():
    missing = []
    for path, tree in _files_with_marker():
        rel = path.relative_to(TESTS.parent).as_posix()
        if rel in ORACLE_FILE_EXEMPTIONS:
            continue
        if not reference_roots(tree):
            missing.append(rel)
    assert not missing, (
        "files with independent_oracle tests that import (or importorskip) no "
        "reference library; "
        f"import one or add an ORACLE_FILE_EXEMPTIONS entry with the reason: "
        f"{missing}"
    )


def test_exemptions_name_real_files():
    root = TESTS.parent
    stale = sorted(p for p in ORACLE_FILE_EXEMPTIONS if not (root / p).is_file())
    assert not stale, f"exemptions for files that do not exist: {stale}"
