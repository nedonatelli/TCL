"""Tests for the matlab_validated fixture-read guard plugin."""

import os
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
        timeout=120,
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


def test_paths_are_normalized_before_matching():
    from tests.matlab_marker_guard import _is_matlab_fixture

    fixtures = REPO_ROOT / "tests" / "fixtures" / "matlab"
    assert _is_matlab_fixture(str(fixtures / "a.json"))
    assert _is_matlab_fixture(
        str(REPO_ROOT / "tests" / "x" / ".." / "fixtures" / "matlab" / "a.json")
    )
    assert _is_matlab_fixture(os.fsencode(fixtures / "a.json"))
    assert not _is_matlab_fixture(3)
    assert not _is_matlab_fixture(
        str(REPO_ROOT / "tests" / "fixtures" / "other" / "a.json")
    )
    assert not _is_matlab_fixture(str(fixtures / "README.md"))


def test_relative_path_is_matched(monkeypatch):
    from tests.matlab_marker_guard import _is_matlab_fixture

    monkeypatch.chdir(REPO_ROOT)
    assert _is_matlab_fixture("tests/fixtures/matlab/a.json")
    assert _is_matlab_fixture("tests/x/../fixtures/matlab/a.json")
