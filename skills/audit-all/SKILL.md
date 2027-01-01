---
name: audit-all
description: Run the repository's single deterministic quality gate covering ruff, package dependency checks, config/schema/registry sync tests, static test-suite audit, mypy, all skill self-tests, and targeted fitness or full unit tests. Use before declaring work complete or whenever verifying overall repository health.
---

# Audit All

Run the bundled deterministic orchestrator [audit_all.py](./scripts/audit_all.py) from the repository root with the project Python environment.

## Commands

```powershell
# Default quality gate (fast targeted fitness tests)
.\.venv\Scripts\python.exe skills/audit-all/scripts/audit_all.py

# Full regression gate (runs full unittest discovery across tests/)
.\.venv\Scripts\python.exe skills/audit-all/scripts/audit_all.py --full

# Continue executing remaining steps after a failure
.\.venv\Scripts\python.exe skills/audit-all/scripts/audit_all.py --keep-going
```

## Checks Executed (in order)

| Step | Command | Purpose |
|---|---|---|
| `ruff` | `python -m ruff check .` | Lint, formatting rules, complexity (`C901`), CPU-only import bans |
| `architecture` | `skills/audit-package-dependency/scripts/check_architecture.py` | Package tier rules, cycles, schema isolation, renderer & orchestration purity |
| `config-sync` | `python -m unittest tests/contracts/test_config_sync.py` | JSON schema, base YAML, experiment overlay, template, model YAML, and registry parity |
| `test-audit` | `skills/audit-test-suite/scripts/audit_tests.py` | Static test-suite taxonomy, hygiene, suppression, legacy, and baseline audit (warnings advisory) |
| `mypy` | `python -m mypy` | Static type checking per `pyproject.toml` |
| `skill-tests:audit-package-dependency` | `unittest discover -s skills/audit-package-dependency/tests` | Self-tests for dependency checker and analyzer |
| `skill-tests:audit-test-suite` | `unittest discover -s skills/audit-test-suite/tests` | Self-tests for test-suite audit |
| `skill-tests:audit-all` | `unittest discover -s skills/audit-all/tests` | Self-tests for this gate runner |
| `skill-tests:visualize-model-architecture` | `unittest discover -s skills/visualize-model-architecture/tests` | Self-tests for model schematic generator |
| `fitness-tests` (default) | `unittest tests/contracts/test_pipeline_contracts.py tests/scientific/test_scientific_fitness.py` | Stage immutability, plot independence, and pinned scientific baselines |
| `full-tests` (`--full`) | `unittest discover -s tests -t .` | Full repository unit test suite |

Exit code `0` means every step passed. Exit code `1` prints the list of failed step labels.

## Running Skill Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s skills/audit-all/tests
```
