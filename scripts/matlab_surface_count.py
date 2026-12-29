"""Count the MATLAB TCL public surface and how much of it the migration map covers.

A regular ``.m`` file exposes its first function only; a ``classdef`` file
exposes the methods declared outside ``Access = private`` method blocks.
Third-party, sample and compiled code is excluded, as are the repository's
root-level build and contents files. A file is *mapped* when the migration
map has a row for it, which every port a pytcl docstring declares must.

Usage::

    uv run python scripts/matlab_surface_count.py PATH_TO_MATLAB_TCL
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

from matlab_parity_gaps import map_rows

EXCLUDED_TOP = {"0_Compiled_Code", "3rd_Party_Libraries", "Sample_Code"}
METHODS = re.compile(r"methods\b(.*)")
PRIVATE = re.compile(r"Access\s*=\s*[{(]?\s*['\"]?private", re.I)
FUNCTION = re.compile(r"function\b(?:[^=(]*=)?\s*([A-Za-z]\w*)")


def _code(text: str) -> list[str]:
    text = re.sub(r"^\s*%\{.*?^\s*%\}", "", text, flags=re.M | re.S)
    return [line.split("%", 1)[0].strip() for line in text.splitlines()]


def public_names(path: Path) -> int:
    lines = _code(path.read_text(errors="replace"))
    if not any(line.startswith("classdef") for line in lines):
        return 1
    names: set[str] = set()
    private = None
    for line in lines:
        block = METHODS.match(line)
        if block:
            private = bool(PRIVATE.search(block.group(1)))
            continue
        func = FUNCTION.match(line)
        if func and private is False:
            names.add(func.group(1))
    return len(names)


def main(root: Path) -> None:
    mapped = {row.matlab for row in map_rows()}
    files: Counter[str] = Counter()
    names: Counter[str] = Counter()
    covered: Counter[str] = Counter()
    for path in sorted(root.rglob("*.m")):
        parts = path.relative_to(root).parts
        if len(parts) < 2 or parts[0] in EXCLUDED_TOP:
            continue
        area = parts[0]
        files[area] += 1
        names[area] += public_names(path)
        covered[area] += path.stem in mapped
    print(f"{'area':34s} {'names':>6s} {'files':>6s} {'mapped':>7s}")
    for area in sorted(files):
        print(f"{area:34s} {names[area]:6d} {files[area]:6d} {covered[area]:7d}")
    total_files = sum(files.values())
    total_mapped = sum(covered.values())
    print(
        f"{'total':34s} {sum(names.values()):6d} {total_files:6d} "
        f"{total_mapped:7d}  ({total_mapped / total_files:.1%} of files mapped)"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
