"""Gate: every ledger entry in docs/matlab_divergences.rst is pinned by a test.

The ledger lists the upstream defects pytcl does not copy. Each entry names a
test that checks pytcl's value against a reference independent of MATLAB; if
that test is renamed, deleted or loses its ``independent_oracle`` mark, the
entry silently stops protecting anything, so this gate checks it statically.
"""

import ast
import re
from pathlib import Path

from scripts.matlab_parity_gaps import ORACLE_MARKER, _body_marked, _is_marker, map_rows

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "docs" / "matlab_divergences.rst"

ROW = re.compile(r"^   \* - (.+)$")
CELL = re.compile(r"^     - (.*)$")
NODE = re.compile(r"``(tests/[\w/]+\.py(?:::\w+)+)``")
HEADERS = {"MATLAB function", "PyIRI function"}
ISSUE = re.compile(r"^(:issue:`\d+`(, :issue:`\d+`)*|none: .{10,})$")


def _entries():
    lines = LEDGER.read_text(encoding="utf-8").splitlines()
    entries = []
    i = 0
    while i < len(lines):
        match = ROW.match(lines[i])
        if match and match.group(1) not in HEADERS:
            cells = [match.group(1)]
            i += 1
            while i < len(lines) and not ROW.match(lines[i]):
                cell = CELL.match(lines[i])
                if cell:
                    cells.append(cell.group(1))
                elif lines[i].startswith("       ") and cells:
                    cells[-1] += " " + lines[i].strip()
                elif not lines[i].strip() or not lines[i].startswith("   "):
                    break
                i += 1
            entries.append(cells)
            continue
        i += 1
    return entries


def _marked(node_id):
    path, *names = node_id.split("::")
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    if _body_marked(tree.body, ORACLE_MARKER):
        return True
    scope = tree.body
    marked = False
    for name in names:
        node = next(
            (
                n
                for n in scope
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
            ),
            None,
        )
        if node is None:
            raise AssertionError(f"{node_id}: {name} not found")
        marked = marked or any(
            _is_marker(d, ORACLE_MARKER) for d in node.decorator_list
        )
        if isinstance(node, ast.ClassDef):
            marked = marked or _body_marked(node.body, ORACLE_MARKER)
            scope = node.body
    return marked


def test_ledger_is_not_empty():
    """At writing: the 21 differs-from-matlab issues plus #339 yield 29 rows."""
    assert len(_entries()) >= 22


def test_every_entry_has_six_cells():
    bad = [e[0] for e in _entries() if len(e) != 6]
    assert not bad, f"entries without the six columns: {bad}"


def test_every_entry_test_exists_and_is_marked():
    problems = []
    for entry in _entries():
        nodes = NODE.findall(entry[4])
        if not nodes:
            problems.append(f"{entry[0]}: no test node id")
        for node in nodes:
            if not (ROOT / node.split("::")[0]).is_file():
                problems.append(f"{entry[0]}: {node} file missing")
            elif not _marked(node):
                problems.append(f"{entry[0]}: {node} lacks {ORACLE_MARKER}")
    assert not problems, "\n".join(problems)


def test_every_entry_has_an_issue_or_reason():
    bad = [e[0] for e in _entries() if not ISSUE.match(e[5].strip())]
    assert not bad, (
        f"entries whose issue cell is not ':issue:`N`' or 'none: <reason>': {bad}"
    )


def test_every_entry_names_a_map_row_or_says_unmapped():
    names = {row.matlab for row in map_rows()}
    bad = []
    for entry in _entries():
        cell = entry[0].strip()
        if cell.endswith("(unmapped)"):
            continue
        found = re.findall(r"``(\w+)``", cell)
        if not found or any(name not in names for name in found):
            bad.append(cell)
    assert not bad, f"entries naming no migration-map row: {bad}"
