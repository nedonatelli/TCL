"""Gate: every MATLAB function in the migration map gets a MATLAB comparison.

``scripts/matlab_parity_gaps.py`` lists the map rows that no
``@pytest.mark.matlab_validated`` test references. ``matlab_parity_baseline.txt``
freezes that list, so it can only shrink: a new port with a map row but no
MATLAB comparison fails here until someone adds the row on purpose.
"""

from pathlib import Path

from scripts.matlab_parity_gaps import (
    INDIRECT_ONLY,
    format_gaps,
    gaps,
    map_rows,
    tagged_references,
)

TESTS = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("matlab_parity_baseline.txt")


def _lines():
    return BASELINE.read_text(encoding="utf-8").splitlines()


def test_gap_list_matches_baseline():
    current = format_gaps(gaps(map_rows(), tagged_references(TESTS)))
    if current == BASELINE.read_text(encoding="utf-8"):
        return
    baseline = set(_lines())
    now = set(current.splitlines())
    added = sorted(now - baseline)
    closed = sorted(baseline - now)
    raise AssertionError(
        "The list of map rows with no MATLAB comparison changed.\n"
        f"Closed (delete these from the baseline): {closed}\n"
        f"Added (a row lost coverage or a new map row has no MATLAB test; add "
        f"only deliberately and say why in the PR): {added}\n"
        "Regenerate with:\n"
        "  uv run python scripts/matlab_parity_gaps.py --write "
        "tests/contract/matlab_parity_baseline.txt"
    )


def test_baseline_names_are_map_rows():
    names = {row.matlab for row in map_rows()}
    malformed = [line for line in _lines() if line.count(" | ") != 1]
    assert not malformed, f"baseline lines not shaped 'section | name': {malformed}"
    stale = [line for line in _lines() if line.split(" | ")[1] not in names]
    assert not stale, f"baseline lines that are not map rows: {stale}"


def test_indirect_only_names_are_map_rows():
    names = {row.matlab for row in map_rows()}
    stale = sorted(set(INDIRECT_ONLY) - names)
    assert not stale, f"INDIRECT_ONLY entries that are not map rows: {stale}"


def test_marker_is_in_use():
    assert len(tagged_references(TESTS)) > 150
