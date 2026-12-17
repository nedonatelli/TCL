"""Pytest plugin: tests that read MATLAB fixtures must be matlab_validated.

An audit hook watches file opens during each test's setup and call phases.
Opening anything under ``tests/fixtures/matlab/`` from an item without the
``matlab_validated`` marker raises ``RuntimeError``. Reads at import or
collection time are allowed because no item is active then. Markdown files
are documentation, and the docs fence test scans them.
"""

import os
import sys

import pytest

_FIXTURE_DIR = "tests/fixtures/matlab/"

_current_item = None
_hook_installed = False


def _is_matlab_fixture(path):
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, str):
        return False
    path = path.replace("\\", "/")
    return _FIXTURE_DIR in path and not path.endswith(".md")


def _audit(event, args):
    item = _current_item
    if item is None or event != "open":
        return
    path = args[0]
    if _is_matlab_fixture(path) and item.get_closest_marker("matlab_validated") is None:
        raise RuntimeError(
            f"{item.nodeid} reads MATLAB fixture {os.fsdecode(path)} "
            "without @pytest.mark.matlab_validated"
        )


def _install_hook():
    global _hook_installed
    if not _hook_installed:
        sys.addaudithook(_audit)
        _hook_installed = True


def _guarded(item):
    global _current_item
    _install_hook()
    _current_item = item
    try:
        yield
    finally:
        _current_item = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    yield from _guarded(item)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    yield from _guarded(item)
