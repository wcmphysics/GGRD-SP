---
name: audit-test-suite
description: Deterministically audit the Python test suite for taxonomy hygiene, pure-compute isolation, suppression comments, missing annotations or docstrings, Matplotlib figure leaks, PyTorch nn.Module None-default traps, retired legacy patterns, duplicated static gates, numerical baseline drift, and optional advisory runtime profiling. Use when reviewing, reorganizing, or trimming tests.
---

# Test Suite Audit

Run the bundled deterministic script [audit_tests.py](./scripts/audit_tests.py) instead of writing ad-hoc audit scripts. Every finding prints as:

```text
ERROR   path/to/file.py:42 [RULE_ID] Actionable message.
WARNING path/to/file.py:10 [RULE_ID] Advisory message.
```

Rules and thresholds live in [audit_rules.json](./assets/audit_rules.json). Performance rules (`P001`–`P003`) are **advisory warnings by default** (exit code `0`) so larger suites are never blocked by a fixed wall-clock cap.

## Commands

Run from the repository root with the project Python environment:

```powershell
# Fast static AST/tokenize/baseline audit (~0.2s)
.\.venv\Scripts\python.exe skills/audit-test-suite/scripts/audit_tests.py

# Include timed per-file / per-test profile table + advisory P001-P003 warnings
.\.venv\Scripts\python.exe skills/audit-test-suite/scripts/audit_tests.py --profile

# Include diff suppression check against a git ref
.\.venv\Scripts\python.exe skills/audit-test-suite/scripts/audit_tests.py --diff-ref origin/main

# Override advisory budgets or write structured JSON output
.\.venv\Scripts\python.exe skills/audit-test-suite/scripts/audit_tests.py --profile --max-total-seconds 30 --json output/test_audit.json --overwrite
```

Useful flags:
- `--baseline-ref REF`: compare pinned numerical baseline dicts against `REF` (default `HEAD`; pass `none` to skip).
- `--strict-profile`: turn `P001`–`P003` warnings into exit-1 errors when enforcing a hard CI budget.
- `--strict-warnings`: exit 1 on any `WARNING`.
- `--root PATH` / `--rules PATH`: audit a different repository or rules JSON file.

## Rule Reference

| ID | Default | What it checks |
|---|---|---|
| `T001` | `ERROR` | Stray `test_*.py` directly under `tests/` instead of `scientific/`, `contracts/`, or `rendering/`. |
| `T002` | `ERROR` | Missing `__init__.py` in `tests/` or any subpackage containing `test_*.py`. |
| `T003` | `ERROR` | `matplotlib` or `seaborn` import inside `tests/scientific/`. |
| `T004` | `WARNING` | Direct call to a heavy multi-figure diagnostic plotter inside `tests/rendering/`. |
| `S001` | `ERROR` | `# noqa` or `# type: ignore` comment in `tests/` (via `tokenize`, ignoring string literals), plus added lines vs `--diff-ref` across the repo. |
| `S002` | `ERROR` | Missing return or parameter annotations on `test_*` methods or public test helpers. |
| `S003` | `ERROR` | Test method calling `plt.figure`/`plt.subplots` without `plt.close` in the method or `tearDown`/`tearDownClass`. |
| `S004` | `ERROR` | Class-body `= None` annotated default on `nn.Module` / `BaseSpectralModel1D` subclasses (shadows `__getattr__`). |
| `S005` | `WARNING` | Missing docstring on a `test_*` method. |
| `L001` | `ERROR` | Retired legacy literals (`code_name_level`, `peak_err%`, etc.), kwargs (`method="code_name"`), or `.attrs`/`die_one_hot` assertions. |
| `L002` | `ERROR` | Checks inside `tests/` (excluding `tests/contracts/test_config_sync.py`) duplicating static config/schema/registry sync gates (`model_json_schema()`, `PlotTogglesConfig.model_fields` vs `PLOT_REGISTRY`). |
| `B001` | `ERROR` | Pinned baseline dict drift (`_SINGLE_STAGE_BASELINE`, `_TWO_STAGE_BASELINE`) vs `--baseline-ref`. |
| `P000` | `ERROR` | Unit test failure or error during `--profile`. |
| `P001` | `WARNING` | Single test exceeds `--max-test-seconds` (skips `exempt_files`). |
| `P002` | `WARNING` | Single test file exceeds `--max-file-seconds` (skips `exempt_files`). |
| `P003` | `WARNING` | Total suite runtime exceeds `--max-total-seconds`. |

## Manual Judgment After Running

After resolving script findings, review only what static analysis cannot decide:
1. Whether new scientific assertions verify the right equations, physical invariants, and tolerances.
2. Whether slow or overlapping tests shown in the `--profile` table should be trimmed, mocked, or kept.

## Running Skill Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s skills/audit-test-suite/tests
```
