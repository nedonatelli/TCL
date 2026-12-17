"""Gate: every MATLAB function in the migration map gets a MATLAB comparison.

``scripts/matlab_parity_gaps.py`` lists the map rows that no
``@pytest.mark.matlab_validated`` test references. ``matlab_parity_baseline.txt``
freezes that list, so it can only shrink: a new port with a map row but no
MATLAB comparison fails here until someone adds the row on purpose.
"""

from pathlib import Path

from scripts.matlab_parity_gaps import format_gaps, gaps, map_rows, tagged_references

TESTS = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("matlab_parity_baseline.txt")


def test_gap_list_matches_baseline():
    current = format_gaps(gaps(map_rows(), tagged_references(TESTS)))
    assert current == BASELINE.read_text(), (
        "The list of map rows with no MATLAB comparison changed.\n"
        "- Rows in the baseline but no longer a gap: a MATLAB comparison closed "
        "them. Delete those lines.\n"
        "- Rows a gap but not in the baseline: add them only deliberately, for a "
        "new map row that has no MATLAB test yet. Otherwise tag the missing "
        "comparison with @pytest.mark.matlab_validated.\n"
        "Regenerate with:\n"
        "  uv run python scripts/matlab_parity_gaps.py > "
        "tests/contract/matlab_parity_baseline.txt"
    )


def test_baseline_names_are_map_rows():
    names = {row.matlab for row in map_rows()}
    stale = [
        line
        for line in BASELINE.read_text().splitlines()
        if line.split(" | ")[1] not in names
    ]
    assert not stale, f"baseline lines that are not map rows: {stale}"


def test_marker_is_in_use():
    assert len(tagged_references(TESTS)) > 150
