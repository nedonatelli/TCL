"""Tests for scripts/matlab_parity_gaps.py."""

import ast
import textwrap

import pytest

from scripts import matlab_parity_gaps as mpg


def _refs(tmp_path, source):
    (tmp_path / "test_sample.py").write_text(textwrap.dedent(source))
    return mpg.tagged_references(tmp_path)


def test_tagged_function_reference_counts(tmp_path):
    refs = _refs(
        tmp_path,
        """
        import pytest
        from pytcl.core.array_utils import wrap_to_range

        @pytest.mark.matlab_validated
        def test_it():
            wrap_to_range(1.0, 0.0, 1.0)
        """,
    )
    assert "pytcl.core.array_utils.wrap_to_range" in refs


def test_untagged_reference_does_not_count(tmp_path):
    refs = _refs(
        tmp_path,
        """
        from pytcl.core.array_utils import wrap_to_range

        def test_it():
            wrap_to_range(1.0, 0.0, 1.0)
        """,
    )
    assert "pytcl.core.array_utils.wrap_to_range" not in refs


def test_helper_and_fixture_are_followed(tmp_path):
    refs = _refs(
        tmp_path,
        """
        import pytest
        from pytcl.core.array_utils import wrap_to_pi, wrap_to_2pi

        @pytest.fixture
        def ref():
            return wrap_to_pi(1.0)

        def _run():
            return wrap_to_2pi(1.0)

        @pytest.mark.matlab_validated
        def test_it(ref):
            _run()
        """,
    )
    assert "pytcl.core.array_utils.wrap_to_pi" in refs
    assert "pytcl.core.array_utils.wrap_to_2pi" in refs


def test_class_marker_and_pytestmark(tmp_path):
    refs = _refs(
        tmp_path,
        """
        import pytest
        from pytcl.core.array_utils import wrap_to_pi

        @pytest.mark.matlab_validated
        class TestA:
            def test_it(self):
                wrap_to_pi(1.0)
        """,
    )
    assert "pytcl.core.array_utils.wrap_to_pi" in refs

    refs = _refs(
        tmp_path,
        """
        import pytest
        from pytcl.core.array_utils import wrap_to_2pi

        pytestmark = [pytest.mark.matlab_validated]

        def test_it():
            wrap_to_2pi(1.0)
        """,
    )
    assert "pytcl.core.array_utils.wrap_to_2pi" in refs


def test_module_alias_attribute(tmp_path):
    refs = _refs(
        tmp_path,
        """
        import pytest
        import pytcl.core.array_utils as au

        @pytest.mark.matlab_validated
        def test_it():
            au.wrap_to_range(1.0, 0.0, 1.0)
        """,
    )
    assert "pytcl.core.array_utils.wrap_to_range" in refs


def test_reexport_resolves_to_definition(tmp_path):
    target = "pytcl.coordinate_systems.conversions.cart2ruv"
    defined = mpg.canonical(target)
    assert defined is not None
    assert defined != target
    refs = _refs(
        tmp_path,
        f"""
        import pytest
        from {defined.rsplit(".", 1)[0]} import cart2ruv

        @pytest.mark.matlab_validated
        def test_it():
            cart2ruv(None)
        """,
    )
    assert defined in refs


def test_map_rows_parse_real_map():
    rows = mpg.map_rows()
    assert len(rows) >= 300
    assert all(row.section for row in rows)
    (cart2ruv,) = [row for row in rows if row.matlab == "Cart2Ruv"]
    assert len(cart2ruv.targets) == 2


def test_check_mode_reports_diff(tmp_path, capsys):
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("stale\n")
    assert mpg.main(["--check", str(baseline)]) == 1
    assert "stale" in capsys.readouterr().out

    rows = mpg.gaps(mpg.map_rows(), mpg.tagged_references(mpg.TESTS))
    baseline.write_text(mpg.format_gaps(rows))
    assert mpg.main(["--check", str(baseline)]) == 0


def test_class_body_pytestmark(tmp_path):
    refs = _refs(
        tmp_path,
        """
        import pytest
        from pytcl.core.array_utils import wrap_to_pi

        class TestA:
            pytestmark = pytest.mark.matlab_validated

            def test_it(self):
                wrap_to_pi(1.0)
        """,
    )
    assert "pytcl.core.array_utils.wrap_to_pi" in refs


def test_canonical_surfaces_missing_dependency(tmp_path, monkeypatch):
    pkg = tmp_path / "fakepkg_parity"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("import not_a_real_dependency_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="not_a_real_dependency_xyz"):
        mpg.canonical("fakepkg_parity.func")


def test_canonical_unknown_module_is_none():
    assert mpg.canonical("pytcl.no_such_module_xyz.func") is None


def test_indirect_only_row_stays_a_gap_when_covered(monkeypatch):
    row = mpg.MapRow("S", "wrapToPi", ("pytcl.core.array_utils.wrap_to_pi",))
    covered = {mpg.canonical("pytcl.core.array_utils.wrap_to_pi")}
    assert mpg.gaps([row], covered) == []
    monkeypatch.setitem(mpg.INDIRECT_ONLY, "wrapToPi", "inputs only")
    assert mpg.gaps([row], covered) == [row]


def test_write_mode_writes_the_gap_list(tmp_path):
    out = tmp_path / "baseline.txt"
    assert mpg.main(["--write", str(out)]) == 0
    rows = mpg.gaps(mpg.map_rows(), mpg.tagged_references(mpg.TESTS))
    assert out.read_bytes() == mpg.format_gaps(rows).encode("utf-8")


_ORACLE_SOURCE = """
import pytest
from pytcl.core.array_utils import wrap_to_range

@pytest.mark.independent_oracle
def test_it():
    wrap_to_range(1.0, 0.0, 1.0)
"""


def test_marker_parameter_selects_oracle_tests(tmp_path):
    (tmp_path / "test_sample.py").write_text(textwrap.dedent(_ORACLE_SOURCE))
    target = "pytcl.core.array_utils.wrap_to_range"
    oracle = mpg.tagged_references(tmp_path, marker="independent_oracle")
    assert target in oracle
    assert target not in mpg.tagged_references(tmp_path)


_WRAP = "pytcl.core.array_utils.wrap_to_pi"


def test_oracle_gaps_lists_matlab_only_rows(monkeypatch):
    row = mpg.MapRow("S", "wrapToPi", (_WRAP,))
    assert mpg.oracle_gaps([row], {_WRAP}, set()) == [row]
    assert mpg.oracle_gaps([row], {_WRAP}, {_WRAP}) == []
    monkeypatch.setitem(mpg.NO_INDEPENDENT_REFERENCE, "wrapToPi", "reason")
    assert mpg.oracle_gaps([row], {_WRAP}, set()) == []


def test_oracle_indirect_only_row_stays_a_gap_when_covered(monkeypatch):
    row = mpg.MapRow("S", "wrapToPi", (_WRAP,))
    monkeypatch.setitem(mpg.ORACLE_INDIRECT_ONLY, "wrapToPi", "builds inputs")
    assert mpg.oracle_gaps([row], {_WRAP}, {_WRAP}) == [row]


def test_rows_without_matlab_coverage_are_not_oracle_gaps():
    row = mpg.MapRow("S", "wrapToPi", (_WRAP,))
    assert mpg.oracle_gaps([row], set(), set()) == []


def test_independent_write_mode_writes_the_oracle_gap_list(tmp_path):
    out = tmp_path / "oracle.txt"
    assert mpg.main(["--independent", "--write", str(out)]) == 0
    rows = mpg.oracle_gaps(
        mpg.map_rows(),
        mpg.tagged_references(mpg.TESTS),
        mpg.tagged_references(mpg.TESTS, marker="independent_oracle"),
    )
    assert out.read_bytes() == mpg.format_gaps(rows).encode("utf-8")


def test_reference_roots_counts_imports_and_importorskip():
    tree = ast.parse(
        textwrap.dedent(
            """
            import numpy as np
            import mpmath as mp
            from scipy.stats import norm
            import pytest
            Geodesic = pytest.importorskip("geographiclib.geodesic").Geodesic

            def f():
                erfa = pytest.importorskip("erfa")
                api = pytest.importorskip("sgp4.api")
            """
        )
    )
    assert mpg.reference_roots(tree) == {
        "mpmath",
        "scipy",
        "geographiclib",
        "erfa",
        "sgp4",
    }
