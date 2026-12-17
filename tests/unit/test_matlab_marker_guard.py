"""Tests for the matlab_validated fixture-read guard plugin."""

import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "matlab" / "astro_ref_params.csv"
).as_posix()


def _run(tmp_path, source):
    test_file = tmp_path / "test_synthetic.py"
    test_file.write_text(textwrap.dedent(source).replace("FIXTURE", repr(FIXTURE)))
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.matlab_marker_guard",
            "-p",
            "no:cacheprovider",
            "-q",
            str(test_file),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def test_untagged_read_fails(tmp_path):
    result = _run(
        tmp_path,
        """
        def test_reads():
            open(FIXTURE).close()
        """,
    )
    assert result.returncode == 1
    assert "without @pytest.mark.matlab_validated" in result.stdout + result.stderr


def test_tagged_read_passes(tmp_path):
    result = _run(
        tmp_path,
        """
        import pytest

        @pytest.mark.matlab_validated
        def test_reads():
            open(FIXTURE).close()
        """,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_import_time_read_is_allowed(tmp_path):
    result = _run(
        tmp_path,
        """
        with open(FIXTURE) as f:
            DATA = f.read()

        def test_uses_data():
            assert DATA
        """,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_class_fixture_read_is_checked(tmp_path):
    result = _run(
        tmp_path,
        """
        import pytest

        class TestUntagged:
            @pytest.fixture(scope="class")
            def data(self):
                with open(FIXTURE) as f:
                    return f.read()

            def test_uses_data(self, data):
                assert data
        """,
    )
    assert result.returncode == 1
    assert "without @pytest.mark.matlab_validated" in result.stdout + result.stderr


def test_backslash_separators_are_matched(tmp_path):
    from tests.matlab_marker_guard import _is_matlab_fixture

    assert _is_matlab_fixture("C:\\repo\\tests\\fixtures\\matlab\\a.json")
    assert _is_matlab_fixture(b"/repo/tests/fixtures/matlab/a.json")
    assert not _is_matlab_fixture(3)
    assert not _is_matlab_fixture("/repo/tests/fixtures/other/a.json")
    assert not _is_matlab_fixture("/repo/tests/fixtures/matlab/README.md")
