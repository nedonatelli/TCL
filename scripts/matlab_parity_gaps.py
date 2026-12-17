"""List migration-map rows that no MATLAB-fixture test exercises.

A row is covered when some test tagged ``@pytest.mark.matlab_validated``
references (statically, without importing the test module) the object one of
its pytcl targets resolves to. Everything is compared by canonical name, so a
re-export and its defining module count as the same object.

Usage::

    uv run python scripts/matlab_parity_gaps.py
    uv run python scripts/matlab_parity_gaps.py --check BASELINE
    uv run python scripts/matlab_parity_gaps.py --write BASELINE
"""

from __future__ import annotations

import argparse
import ast
import difflib
import importlib
import inspect
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs" / "matlab_migration_map.rst"
TESTS = ROOT / "tests"

ROW = re.compile(r"^   \* - ``(\w+)``$")
TARGET = re.compile(r"``(pytcl\.[A-Za-z0-9_.]+)``")
MARKER = "matlab_validated"

INDIRECT_ONLY: dict[str, str] = {
    "fifthOrderCubPoints": (
        "tagged tests use it only to build inputs; no test compares its "
        "points/weights to MATLAB"
    ),
}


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


@lru_cache(maxsize=None)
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


def _is_marker(node: ast.expr) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    return isinstance(node, ast.Attribute) and node.attr == MARKER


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


def _body_marked(body: list[ast.stmt]) -> bool:
    for node in body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            return any(_is_marker(n) for n in ast.walk(node.value))
    return False


def _file_references(tree: ast.Module) -> set[str]:
    imports = _imports(tree)
    module_defs = {
        n.name: n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    module_marked = _body_marked(tree.body)

    entries: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, dict]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test") and (
                module_marked or any(_is_marker(d) for d in node.decorator_list)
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
                or _body_marked(node.body)
                or any(_is_marker(d) for d in node.decorator_list)
            )
            for method in methods.values():
                if method.name.startswith("test") and (
                    class_marked or any(_is_marker(d) for d in method.decorator_list)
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


def tagged_references(tests_root: Path) -> set[str]:
    raw: set[str] = set()
    for path in sorted(tests_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        raw |= _file_references(tree)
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


def format_gaps(rows: list[MapRow]) -> str:
    return "".join(f"{row.section} | {row.matlab}\n" for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", metavar="BASELINE", type=Path)
    parser.add_argument("--write", metavar="PATH", type=Path)
    args = parser.parse_args(argv)

    actual = format_gaps(gaps(map_rows(), tagged_references(TESTS)))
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
