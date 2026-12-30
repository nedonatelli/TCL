"""Repo-level pytest configuration.

Applies to doctests collected from pytcl/ (via --doctest-modules), which the
tests/conftest.py does not cover.
"""

from collections.abc import Iterator

import numpy as np
import pytest

pytest_plugins = ["tests.matlab_marker_guard"]

_BACKENDS_KEY = pytest.StashKey[list]()


# Everything in pytcl/gpu goes through get_compute_backend(), which raises
# DependencyError unless CuPy or MLX is importable -- there is no NumPy
# fallback. So on a machine with neither, these doctests cannot run at all and
# collecting them would report 35 failures that say nothing about the code.
#
# The gate used to test for CuPy alone. That skipped the whole package on
# Apple Silicon, where MLX is a working backend and the examples do run --
# so the developers most able to exercise this code were the ones getting no
# feedback from it (gh-66). It now tests for any backend.
#
# CI has neither and still skips. That is a real limit rather than an
# oversight: GPU code cannot be doctested on a runner without a GPU. What CI
# does cover is the CPU-side contracts, in tests/validation/test_gpu_audit.py.
def _has_compute_backend() -> bool:
    for module in ("cupy", "mlx.core"):
        try:
            __import__(module)
            return True
        except ImportError:
            continue
    return False


collect_ignore_glob = [] if _has_compute_backend() else ["pytcl/gpu/*"]


# ---------------------------------------------------------------------------
# Backend coverage
# ---------------------------------------------------------------------------
#
# 149 tests do not execute on a machine without MLX, and nothing announces it.
# No CI runner has MLX, so those 149 skip on every runner and the build is
# green regardless of their state. That is how 36 broken tests reached main:
# the callback-contract refactor missed three files under tests/unit/, every
# runner skipped them, and the only machine that runs them is a developer's.
#
# Making the absence of MLX an error unconditionally would break CI, which
# legitimately has no MLX. So the strictness is opt-in: set PYTCL_REQUIRE_MLX=1
# and a run that cannot exercise the MLX layer aborts instead of quietly
# passing. That is the pre-merge command on an Apple Silicon machine:
#
#     PYTCL_REQUIRE_MLX=1 pytest
#
# It cannot be satisfied by accident, which is the property the plain suite
# lacks.


def _backend_names() -> "list[str]":
    present = []
    for label, module in (("mlx", "mlx.core"), ("cupy", "cupy")):
        try:
            __import__(module)
            present.append(label)
        except ImportError:
            continue
    return present


def _ephemeris_kernel_cached() -> bool:
    """True when a JPL DE kernel is on disk in the directory DEEphemeris uses.

    DEEphemeris downloads the kernel on first use, which made the unit suite
    depend on reaching naif.jpl.nasa.gov: a NAIF outage on 2026-09-14 failed
    24 tests and took CI red on the v2.11.0 release commit. The tests now
    skip when the kernel is absent, and this gate exists so that skip can be
    made an error where the kernel is expected.
    """
    from pathlib import Path

    try:
        import jplephem  # noqa: F401
    except ImportError:
        return False
    cache = Path.home() / ".jplephem"
    return any((cache / name).exists() for name in ("de440.bsp", "de430.bsp"))


# Oracles from pyproject's `validation` dependency group, by import name. The
# tests that use them importorskip, so before the CI coverage cell installed
# the group, every runner skipped them and they verified nothing.
_ORACLE_MODULES = ("satkit", "sklearn", "statsmodels")


def _missing_oracles() -> "list[str]":
    missing = []
    for module in _ORACLE_MODULES:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if "satkit" not in missing:
        import satkit

        # test_satkit_oracle.py also skips when satkit's data files are absent.
        if not satkit.utils.datafiles_exist():
            missing.append("satkit data files (satkit.utils.update_datafiles())")
    return missing


def pytest_configure(config: "pytest.Config") -> None:
    import os

    present = _backend_names()
    config.stash[_BACKENDS_KEY] = present

    if os.environ.get("PYTCL_REQUIRE_MLX") == "1" and "mlx" not in present:
        raise pytest.UsageError(
            "PYTCL_REQUIRE_MLX=1 but MLX is not importable, so the MLX layer "
            "would be skipped and this run would pass without exercising it. "
            "Run on Apple Silicon with MLX installed, or unset the variable "
            "and accept that the MLX-gated tests are not covered."
        )
    if os.environ.get("PYTCL_REQUIRE_CUPY") == "1" and "cupy" not in present:
        raise pytest.UsageError(
            "PYTCL_REQUIRE_CUPY=1 but CuPy is not importable, so the CuPy "
            "device layer would be skipped and this run would pass without "
            "exercising it."
        )
    if os.environ.get("PYTCL_REQUIRE_NRLMSISE00_C") == "1":
        try:
            import pytcl.atmosphere._nrlmsise00_c  # noqa: F401
        except ImportError as exc:
            raise pytest.UsageError(
                "PYTCL_REQUIRE_NRLMSISE00_C=1 but the compiled NRLMSISE-00 "
                "extension is not importable; the suite would silently fall "
                "back to the pure-Python transcription. Every CI runner has "
                "a C compiler, so in CI this means the extension build "
                f"broke: {exc}"
            ) from exc
    if (
        os.environ.get("PYTCL_REQUIRE_EPHEMERIS") == "1"
        and not _ephemeris_kernel_cached()
    ):
        raise pytest.UsageError(
            "PYTCL_REQUIRE_EPHEMERIS=1 but no JPL DE kernel is cached in "
            "~/.jplephem, so the ephemeris tests would skip and this run "
            "would pass without exercising them. Restore the cache, or "
            "download de440.bsp from https://naif.jpl.nasa.gov/pub/naif/"
            "generic_kernels/spk/planets/ -- the suite itself will not "
            "fetch it."
        )
    if os.environ.get("PYTCL_REQUIRE_ORACLES") == "1":
        missing = _missing_oracles()
        if missing:
            raise pytest.UsageError(
                "PYTCL_REQUIRE_ORACLES=1 but these validation oracles are "
                f"unavailable: {', '.join(missing)}. The tests that use them "
                "would skip and this run would pass without exercising them. "
                "Run `uv sync --group validation` (and "
                "satkit.utils.update_datafiles() for satkit's data)."
            )


PYTCL_DEPRECATION_GATE = "error::pytcl.core.exceptions.PytclDeprecationWarning"


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session: "pytest.Session") -> None:
    """Make pytcl's own deprecations an error, after coverage has started.

    The rule is appended to the ini ``filterwarnings`` rather than listed in
    pyproject.toml. Resolving it imports pytcl, and pytest resolves ini
    filters in ``pytest_load_initial_conftests``, before pytest-cov starts
    measuring: every module-level line of pytcl then counted as missed, and
    the coverage job read 84.41% against 94.60% for the same tests.
    pytest-cov starts in ``pytest_load_initial_conftests``, or here in
    ``pytest_sessionstart`` on an xdist worker, hence ``trylast``.

    Appended, the rule keeps the ini semantics: it follows
    ``default::DeprecationWarning`` (the last matching rule wins), and
    ``filterwarnings`` marks and ``-W`` still override it.
    """
    session.config.addinivalue_line("filterwarnings", PYTCL_DEPRECATION_GATE)


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Say plainly when a GPU layer did not run.

    Not pytest_report_header: addopts carries -q permanently, which suppresses
    the header entirely. The terminal summary still prints, and it is where
    the skip counts already appear.

    Only reports absence. A run with everything present says nothing, so the
    message means "a layer was not exercised" rather than being noise every
    developer learns to scroll past.
    """
    present = config.stash.get(_BACKENDS_KEY, None)
    if present is None:
        present = _backend_names()
    missing = [b for b in ("mlx", "cupy") if b not in present]
    if not missing:
        return
    terminalreporter.write_sep("=", "gpu backend coverage", yellow=True)
    for backend in missing:
        var = "PYTCL_REQUIRE_MLX" if backend == "mlx" else "PYTCL_REQUIRE_CUPY"
        terminalreporter.write_line(
            f"{backend} is not installed: that layer was SKIPPED, not verified. "
            f"Set {var}=1 to make this an error instead of a silent pass."
        )


@pytest.fixture(autouse=True)
def _restore_astropy_iers_conf() -> Iterator[None]:
    """Keep one test's astropy IERS settings out of every later test.

    ``astropy.utils.iers.conf`` is process-global. Two validation modules
    set ``auto_download = False`` to stay off the network, and before this
    fixture that leaked for the rest of the session -- which turned
    test_time_scales' year-2050 sidereal-time comparison into a gate that
    went red on a calendar rather than on a commit: with downloads
    disabled, astropy refuses to interpolate an Earth-orientation table
    whose predictive values are more than ``auto_max_age`` (30) days old,
    so it raised ValueError once wall-clock time drifted past that
    horizon. Measured: the same selection passed alone and failed when
    test_astro_audit ran first.

    Restoring the configuration does not unload an already-cached IERS
    table, so a module that needs determinism must still pin its own
    settings; this only stops the configuration itself from leaking.
    """
    try:
        from astropy.utils import iers
    except ImportError:
        yield
        return
    saved = (iers.conf.auto_download, iers.conf.auto_max_age)
    yield
    iers.conf.auto_download, iers.conf.auto_max_age = saved


@pytest.fixture(autouse=True)
def _numpy_legacy_scalar_repr() -> Iterator[None]:
    """Print NumPy scalars as plain values (1.0, True) in doctests.

    NumPy 2 changed scalar reprs to np.float64(1.0)/np.True_, which would
    require version-specific expected output in every docstring example.
    """
    old = np.get_printoptions()["legacy"]
    np.set_printoptions(legacy="1.25")
    yield
    np.set_printoptions(legacy=old)
