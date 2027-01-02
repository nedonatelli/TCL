# Contract tests

Assertions about the repository rather than the library: that the things shipped
alongside the code actually work.

- `test_examples.py` runs all 30 example scripts and fails on a non-zero exit or
  a printed traceback
- `test_notebook_hygiene.py` checks notebook structure without executing it
- `test_console_encoding.py` checks that printed output survives the Windows
  console codepage
- `test_docs_*.py` check that documented imports resolve, that the architecture
  page's counts match the package, and that its examples run
- `test_migration_map.py` checks that every pytcl target in the MATLAB migration
  map imports, and that every MATLAB function a docstring claims to port has a
  row
- `test_matlab_parity.py` freezes the migration-map rows with no
  `@pytest.mark.matlab_validated` test in `matlab_parity_baseline.txt`; the list
  may only shrink
- `test_independent_oracle.py` freezes the rows a `matlab_validated` test covers
  but no `@pytest.mark.independent_oracle` test does, in
  `independent_oracle_baseline.txt`: ports whose value checks rest on MATLAB
  alone, where a copied MATLAB defect would pass. The list may only shrink; a
  marked test must import (or `importorskip`) a reference library, be marked per
  test or class rather than per module, and name its reference and inputs in a
  `Reference: ...; inputs: ...` docstring line
- `test_matlab_divergences.py` checks that every test
  `matlab_divergences.rst` (the internal ledger) names exists and is marked
  `independent_oracle`, and that each entry names a migration-map row (or
  says `(unmapped)`) and an issue

Every one of these was added after the thing it guards had already broken. The
notebook CI gate ended in `|| echo`, the docs job only failed on ERROR, and
nothing had ever executed the examples.
