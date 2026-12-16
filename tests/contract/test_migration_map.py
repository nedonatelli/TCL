"""Gates for docs/matlab_migration_map.rst.

The map drifted twice: v2.7.0's refraction suite and v2.10.0's humidity,
time-scale and cubature ports shipped without rows, and two rows named
MATLAB functions (``UKFUpdate``, ``discUKFPred``) that do not exist. These
tests keep the map's two directions honest without needing the MATLAB
tree, which CI does not have:

1. Every pytcl target the map names imports.
2. Every MATLAB function a public pytcl docstring claims to port has a row.
"""

import ast
import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / "docs" / "matlab_migration_map.rst"

ROW = re.compile(r"^   \* - ``(\w+)``$", re.MULTILINE)
TARGET = re.compile(r"``(pytcl\.[A-Za-z0-9_.]+)``")
# "Port of", "Counterpart of", "Transcribes", optionally "the MATLAB TCL's",
# then the cited name. A name with an underscore, or one followed by
# "top-level", is a MATLAB directory (``Cube_Space``, ``Simplex``).
PORT_CLAIM = re.compile(
    r"(?:[Pp]ort(?:s|ed)? of|[Cc]ounterpart of|[Tt]ranscri(?:bes|ption of|bed from))"
    r"\s+(?:the\s+)?(?:MATLAB(?:\s+TCL)?(?:'s)?\s+)?``([A-Za-z0-9]+?)(?:\.m)?``"
    r"(?!\s+top-level)"
)

# Cited names that are not TCL functions pytcl ports, each with the reason.
NOT_PORTS = {
    "wrapToPi": "MATLAB Mapping Toolbox built-in, not part of the TCL",
    "wrapTo2Pi": "MATLAB Mapping Toolbox built-in, not part of the TCL",
    "quasiNetwonBFGS": "cited as 'instead of a port of'; SciPy's BFGS is used",
}


def _map_text():
    return MAP.read_text(encoding="utf-8")


def _lookup(dotted):
    parts = dotted.split(".")
    for split in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        try:
            for attr in parts[split:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return None
        return obj
    return None


def _claimed_ports():
    """MATLAB name -> public pytcl definitions whose docstring ports it."""
    claims = {}
    for path in sorted((ROOT / "pytcl").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            if node.name.startswith("_"):
                continue
            doc = " ".join((ast.get_docstring(node) or "").split())
            for name in PORT_CLAIM.findall(doc):
                where = f"{path.relative_to(ROOT)}:{node.name}"
                claims.setdefault(name, []).append(where)
    return claims


def test_map_rows_are_unique():
    names = ROW.findall(_map_text())
    duplicates = sorted({n for n in names if names.count(n) > 1})
    assert not duplicates, f"MATLAB names with more than one row: {duplicates}"


def test_map_targets_resolve():
    targets = set(TARGET.findall(_map_text()))
    assert len(targets) > 250, "the target pattern stopped matching the map"
    unresolved = sorted(t for t in targets if _lookup(t) is None)
    assert not unresolved, f"map targets that do not import: {unresolved}"


def test_claimed_ports_have_map_rows():
    mapped = set(ROW.findall(_map_text()))
    claims = _claimed_ports()
    assert len(claims) > 150, "the port-claim pattern stopped matching"
    missing = {
        name: where
        for name, where in claims.items()
        if name not in mapped and name not in NOT_PORTS
    }
    assert not missing, (
        "pytcl docstrings port these MATLAB functions, but "
        f"docs/matlab_migration_map.rst has no row for them: {missing}"
    )


def test_not_ports_registry_is_current():
    claims = _claimed_ports()
    mapped = set(ROW.findall(_map_text()))
    stale = sorted(n for n in NOT_PORTS if n not in claims)
    assert not stale, f"NOT_PORTS entries no docstring cites any more: {stale}"
    contradicted = sorted(n for n in NOT_PORTS if n in mapped)
    assert not contradicted, f"NOT_PORTS entries the map does list: {contradicted}"
