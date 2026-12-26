# GGRD-SP — Agent Guide

## Project Overview
Sequence-to-sequence ML pipeline for **cross-tool XPS spectrum transfer**: given a spectrum measured on a *source* tool, predict the spectrum the same specimen would produce on a *target* tool.

**Tech Stack:** Python 3.12 · PyTorch (CPU-only) · GPyTorch · Ax/BoTorch · Pydantic v2 · NumPy · Pandas · SciPy · scikit-learn · PyWavelets · Matplotlib/Seaborn

## Mandatory Reference Routing (Read Before Proposing or Editing)
Before proposing a plan or editing code for a task, read every guide below whose scope matches your task:

| Task Scope | Required Guide |
|------------|----------------|
| Spectral arrays, `df_meta` 3-tier Shirley quantification (`net_area`/`area`/`atomic_percentage`), normalization, `models/`, `denoise/`, or QC→EXP transfer | [domain_and_data_model.md](docs/agents/domain_and_data_model.md) |
| Package imports/tiers, splitting/merging modules, `main.py` stage orchestration, `df_meta` column contracts, `diagnostics/`, `visualization/`, or `skills/` | [architecture_and_contracts.md](docs/agents/architecture_and_contracts.md) |
| `config/`, `experiments/*.yaml`, Pydantic config schemas in `schemas/`, per-run `output/`, or refactoring config readers | [configuration_and_schemas.md](docs/agents/configuration_and_schemas.md) |

## Repository Layout & Package Tiers
The repository is transitioning from functionality-based to purpose-based layout; creating new directories is allowed. Inter-package imports must flow strictly downward (`target_package_tier > source_package_tier`, Tier `0` highest → Tier `3` lowest); intra-package imports are allowed if acyclic.

| Path | Tier | Purpose |
|------|------|---------|
| `main.py` | Tier 0 | Flat sequential end-to-end pipeline orchestration |
| `models/` | Tier 1 | Datasets, losses, networks, FiLM, training, BO, GP flux, residual models, inference |
| `denoise/` | Tier 1 | Noise analysis and denoising |
| `diagnostics/` | Tier 1 | Data diagnostic metrics and compute orchestrator |
| `visualization/` | Tier 1 | Pure plotting modules, `PlotSpec` registry, and dispatcher |
| `utility/` | Tier 2 | Config loading/IO, pairing, splitting, preprocessing, normalization, standardization, patching, quantification, evaluation, reporting |
| `schemas/` | Tier 3 | Pydantic v2 schemas, `SpectralDataBundle`, and stage contracts (imports no project packages) |
| `config/`, `experiments/*.yaml` | — | Shared defaults, JSON schemas, and per-experiment overrides (including `experiment_template.yaml`) |
| `tests/` | — | Unit tests (`scientific/`, `contracts/`, `rendering/`) and shared `helpers.py` |
| `skills/`, `.agents/skills.json` | — | Workspace agent skills (`audit-all`, `audit-package-dependency`, `audit-test-suite`) and discovery manifest |
| `docs/`, `docs/agents/` | — | Design documentation and modular agent reference guides |
| `output/` | — | Per-run output artifacts (`output/YYYYMMDD_HHMMSS_<experiment>/`) |

## Universal Agent Rules

### 1. Environment
- Execution is strictly CPU-only (CUDA/GPU is disabled and must not be used).
- Run Python only via `.\.venv\Scripts\python.exe` from the repository root.
- Unit tests: `.\.venv\Scripts\python.exe -m unittest discover -s tests`
- Architecture tier & cycle check: `.\.venv\Scripts\python.exe skills/audit-package-dependency/scripts/check_architecture.py`
- Single deterministic quality gate (`ruff`, `check_architecture.py`, `test_config_sync.py`, `audit_tests.py`, `mypy`, skill tests, scientific fitness tests): `.\.venv\Scripts\python.exe skills/audit-all/scripts/audit_all.py` (`--full` for full `tests/` discovery, `--keep-going` to continue after failures).
- Always pass `--headless` when running `main.py` during testing to suppress interactive plot windows (otherwise execution never terminates).

### 2. Workflow
1. **Clarify:** If anything is ambiguous, ask before acting.
2. **Propose:** Before changing existing code, state what will change and why. Wait for approval.
3. **Implement:** Once approved, implement, test, and commit without further confirmation rounds.
4. **Review loop:** For new or significant code, launch a reviewer subagent to critique code, probe edge cases, check error handling, and run tests. Fix findings; repeat up to 3 iterations.
5. **Quality gate:** Run `.\.venv\Scripts\python.exe skills/audit-all/scripts/audit_all.py` before declaring work complete. Do not add `# noqa`, `# type: ignore`, broadened exclusions, or modify pinned numerical baselines without explicit user approval.
6. **Commit & push:** Use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`), split changes over 50 lines into logically grouped commits, and list every commit hash and message in the final summary.

### 3. Editing, Code Style, Naming & Errors
- **Editing existing code (strict):** Make minimal diffs via targeted search-and-replace (never rewrite whole files or functions without permission); make no unsolicited changes to unrelated names, formatting, comments, docstrings, import order, defensive checks, or error handling; introduce no regressions and run relevant tests.
- **Code style:** PEP 8 with line length ≤ 120; type hints and a concise docstring on every new function; add a 1–2 line purpose comment per block inside logical sections > 30 coding lines; cyclomatic complexity ≤ 10 per function (split above 10 into single-responsibility helpers).
- **Naming:** Full explicit names (`learning_rate` not `lr`, `energy_endpoints` not `points`, `epochs` not `num_epochs`); `source_*` / `target_*` prefixes for paired data (`target_measurement_id`, not `measurement_id_target`); `*_standardized` for Z-scored metadata (`normalize_*` is strictly for scaling spectral intensity); `predicted_*` never `pred_*` (`predicted_flux`, `predicted_atomic_percentage`); `percentage` never `%` or `_pct` (`peak_error_percentage`, `abs_diff_atomic_percentage`).
- **Errors & unexpected cases:** Error messages must state what failed, which value caused it, and what was expected. Fail fast and loud—never silently fail, fall back, work around, or guess at unexpected cases; ask the user first.
