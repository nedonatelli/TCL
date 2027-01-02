"""List migration-map rows that no MATLAB-fixture test exercises.

A row is covered when some test tagged ``@pytest.mark.matlab_validated``
references (statically, without importing the test module) the object one of
its pytcl targets resolves to. Everything is compared by canonical name, so a
re-export and its defining module count as the same object.

With ``--independent`` it lists instead the rows a MATLAB-fixture test covers
but no ``@pytest.mark.independent_oracle`` test does: ports whose value checks
rest on MATLAB alone, where a copied MATLAB defect would go unnoticed.

Usage::

    uv run python scripts/matlab_parity_gaps.py
    uv run python scripts/matlab_parity_gaps.py --check BASELINE
    uv run python scripts/matlab_parity_gaps.py --write BASELINE
    uv run python scripts/matlab_parity_gaps.py --independent --check BASELINE
"""

from __future__ import annotations

import argparse
import ast
import difflib
import importlib
import inspect
import re
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "matlab_migration_map.rst"
TESTS = ROOT / "tests"

ROW = re.compile(r"^   \* - ``(\w+)``$")
TARGET = re.compile(r"``(pytcl\.[A-Za-z0-9_.]+)``")
MARKER = "matlab_validated"
ORACLE_MARKER = "independent_oracle"

INDIRECT_ONLY: dict[str, str] = {}

# MATLAB name -> why no reference independent of MATLAB and pytcl exists.
NO_INDEPENDENT_REFERENCE: dict[str, str] = {}

# MATLAB name -> why the independent_oracle tests that reference it only use
# it to build inputs, so it stays a gap.
ORACLE_INDIRECT_ONLY: dict[str, str] = {
    "multipleModelPred": (
        "test_imm_missed_detection_propagates_the_model_probabilities calls it "
        "only to build the predicted state set; the check is on the update"
    ),
}

# Top-level modules whose import marks a file as holding a reference.
REFERENCE_IMPORTS = frozenset(
    {
        "mpmath",
        "scipy",
        "geographiclib",
        "astropy",
        "erfa",
        "pyproj",
        "fractions",
        "decimal",
        "sympy",
        "iricore",
        "sgp4",
    }
)


class MapRow(NamedTuple):
    section: str
    matlab: str
    targets: tuple[str, ...]


def map_rows(path: Path = MAP) -> list[MapRow]:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[MapRow] = []
    section = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if i + 1 < len(lines) and re.fullmatch(r"\^{3,}", lines[i + 1]):
            section = line.strip()
        match = ROW.match(line)
        if match:
            cell: list[str] = []
            i += 1
            while i < len(lines) and lines[i].startswith("     "):
                cell.append(lines[i])
                i += 1
            rows.append(
                MapRow(section, match.group(1), tuple(TARGET.findall(" ".join(cell))))
            )
            continue
        i += 1
    return rows


@cache
def canonical(dotted: str) -> str | None:
    parts = dotted.split(".")
    for split in range(len(parts), 0, -1):
        prefix = ".".join(parts[:split])
        try:
            obj = importlib.import_module(prefix)
        except ModuleNotFoundError as err:
            # A missing dependency of an existing module must surface, not
            # turn the row into a gap that differs between machines.
            if err.name is None or not (
                prefix == err.name or prefix.startswith(err.name + ".")
            ):
                raise
            continue
        try:
            for attr in parts[split:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return None
        obj = inspect.unwrap(obj)
        module = getattr(obj, "__module__", None)
        qualname = getattr(obj, "__qualname__", None)
        if module is None or qualname is None:
            return None
        return f"{module}.{qualname}"
    return None


def _is_marker(node: ast.expr, marker: str = MARKER) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    return isinstance(node, ast.Attribute) and node.attr == marker


def _imports(tree: ast.Module) -> dict[str, str]:
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] != "pytcl":
                    continue
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    names["pytcl"] = "pytcl"
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            if node.module.split(".")[0] != "pytcl":
                continue
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _dotted(node: ast.expr) -> list[str] | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return parts[::-1]
    return None


def _body_marked(body: list[ast.stmt], marker: str = MARKER) -> bool:
    for node in body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            return any(_is_marker(n, marker) for n in ast.walk(node.value))
    return False


def _file_references(tree: ast.Module, marker: str = MARKER) -> set[str]:
    imports = _imports(tree)
    module_defs = {
        n.name: n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    module_marked = _body_marked(tree.body, marker)

    entries: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, dict]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test") and (
                module_marked or any(_is_marker(d, marker) for d in node.decorator_list)
            ):
                entries.append((node, module_defs))
        elif isinstance(node, ast.ClassDef):
            methods = {
                n.name: n
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            class_marked = (
                module_marked
                or _body_marked(node.body, marker)
                or any(_is_marker(d, marker) for d in node.decorator_list)
            )
            for method in methods.values():
                if method.name.startswith("test") and (
                    class_marked
                    or any(_is_marker(d, marker) for d in method.decorator_list)
                ):
                    entries.append((method, {**module_defs, **methods}))

    refs: set[str] = set()
    for entry, scope in entries:
        seen: set[str] = set()
        pending = [entry]
        while pending:
            func = pending.pop()
            followed = [a.arg for a in func.args.args + func.args.kwonlyargs]
            for node in ast.walk(func):
                if isinstance(node, ast.Name):
                    followed.append(node.id)
                    if node.id in imports:
                        refs.add(imports[node.id])
                elif isinstance(node, ast.Attribute):
                    chain = _dotted(node)
                    if chain is None:
                        continue
                    if chain[0] == "self":
                        followed.append(chain[1])
                    elif chain[0] in imports:
                        refs.add(".".join([imports[chain[0]], *chain[1:]]))
            for name in followed:
                if name in scope and name not in seen:
                    seen.add(name)
                    pending.append(scope[name])
    return refs


def reference_roots(tree: ast.Module) -> set[str]:
    """``REFERENCE_IMPORTS`` modules a test file imports or ``importorskip``s."""
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            roots.add(node.module.split(".")[0])
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "importorskip"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            roots.add(node.args[0].value.split(".")[0])
    return roots & REFERENCE_IMPORTS


def tagged_references(tests_root: Path, marker: str = MARKER) -> set[str]:
    raw: set[str] = set()
    for path in sorted(tests_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        raw |= _file_references(tree, marker)
    resolved = (canonical(name) for name in raw)
    return {name for name in resolved if name is not None}


def gaps(rows: list[MapRow], covered: set[str]) -> list[MapRow]:
    """Rows whose pytcl targets no tagged test references.

    Referenced is not compared: a tagged test may call a function only to build
    inputs. ``INDIRECT_ONLY`` lists rows known to be referenced that way; they
    are reported as gaps even when covered.
    """
    uncovered = [
        row
        for row in rows
        if row.matlab in INDIRECT_ONLY
        or not any(canonical(t) in covered for t in row.targets)
    ]
    return sorted(uncovered, key=lambda r: (r.section, r.matlab.lower()))


def oracle_gaps(
    rows: list[MapRow], matlab_covered: set[str], oracle_covered: set[str]
) -> list[MapRow]:
    """Rows a MATLAB-fixture test covers but no independent-oracle test does.

    Rows in ``NO_INDEPENDENT_REFERENCE`` are accounted for and left out; rows
    in ``ORACLE_INDIRECT_ONLY`` stay gaps even when an oracle test references
    them.
    """

    def covered(row: MapRow, refs: set[str]) -> bool:
        return any(canonical(t) in refs for t in row.targets)

    listed = [
        row
        for row in rows
        if covered(row, matlab_covered)
        and row.matlab not in NO_INDEPENDENT_REFERENCE
        and (row.matlab in ORACLE_INDIRECT_ONLY or not covered(row, oracle_covered))
    ]
    return sorted(listed, key=lambda r: (r.section, r.matlab.lower()))


def format_gaps(rows: list[MapRow]) -> str:
    return "".join(f"{row.section} | {row.matlab}\n" for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", metavar="BASELINE", type=Path)
    parser.add_argument("--write", metavar="PATH", type=Path)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args(argv)

    matlab_refs = tagged_references(TESTS)
    if args.independent:
        oracle_refs = tagged_references(TESTS, marker=ORACLE_MARKER)
        actual = format_gaps(oracle_gaps(map_rows(), matlab_refs, oracle_refs))
    else:
        actual = format_gaps(gaps(map_rows(), matlab_refs))
    if args.write is not None:
        args.write.write_text(actual, encoding="utf-8", newline="\n")
        return 0
    if args.check is None:
        sys.stdout.write(actual)
        return 0
    expected = args.check.read_text(encoding="utf-8")
    if actual == expected:
        return 0
    sys.stdout.writelines(
        difflib.unified_diff(
            expected.splitlines(keepends=True),
            actual.splitlines(keepends=True),
            fromfile=str(args.check),
            tofile="current",
        )
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
