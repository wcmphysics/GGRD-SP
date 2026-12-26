# GGRD-SP — Agent Guide

## Project Overview
This is a sequence-to-sequence machine-learning project for **cross-tool XPS spectrum transfer**: given a spectrum measured on a *source* tool, predict the spectrum the same specimen would have produced on a *target* tool.

## Repository Layout
This project is transitioning from funtionality-based to business(or purpose)-based layout so new derctory creation is allowed.
| Path | Contents |
|------|----------|
| `main.py` | End-to-end pipeline orchestration |
| `experiments/*.yaml` | Top-level experiment settings (including a template listing all configurable variables) |
| `config/` | Shared pipeline defaults and schema for editor autocompletion |
| `schemas/` | Pydantic v2 validation schemas, `SpectralDataBundle`, and stage interface contracts |
| `models/` | Datasets, loss, networks, FiLM, training, Bayesian optimization, GP flux, residual models, inference |
| `denoise/` | Noise analysis and de-noising |
| `utility/` | Config loading/IO, pairing, splitting, preprocessing, normalization, standardization, patching, quantification, evaluation, reporting |
| `diagnostics/` | Data diagnostic metrics and compute orchestrator |
| `visualization/` | Plotting modules, `PlotSpec` registry, and dispatcher |
| `tests/` | Unit tests (`scientific/`, `contracts/`, `rendering/`) and shared `helpers.py` |
| `skills/` | Workspace agent skills (`audit-all`, `audit-package-dependency`, `audit-test-suite`) |
| `.agents/skills.json` | Discovery manifest pointing Antigravity to top-level `skills/` |
| `output/` | For storing output artifact from a run|
| `docs/` | Documentation |

## Tech Stack
Python 3.12 · PyTorch(CPU-only) · GPyTorch · Ax/BoTorch · Pydantic · NumPy · Pandas · SciPy · scikit-learn · PyWavelets · Matplotlib/Seaborn


## Core Data Model
- **Measurement (session)**: one XPS run of one material on one tool at one time. It produces `N_die` full spectra, each from a die (default 9 dies) on a wafer.
- **Full spectrum**: the signal from one die and it contains `N_region` regional spectra (`N_region` depends on the material).
- **Regional spectrum**: the spectrum of a region (certain part in binding energy axis, generally designated by elemental orbital like Ti2p), containing `N_points` sampled intensity over binding energy.
- `ary_intensity`, `ary_energy`: 2D NumPy arrays with shape (`N_rows`, `N_points`). Row *n* of `ary_intensity` is one regional spectrum from a die of a measurement of a material. The corresponding binding energy is located also at row *n* in `ary_energy` (in eV, ascending). `N_rows` = sum over measurements of `N_die × N_region`.
- `df_meta`: a dataframe served as informatio carrier for spectra. One row per regional spectrum. It holds material, tool, measurement time, die, region, `N_points`, and `spectrum_index` (row in the intensity and energy arrays). Later stages add columns to it to enrich more information.
- **Unified Shirley & 3-tier quantification columns in `df_meta`**: all Shirley background subtraction across the pipeline uses `config["quantification"]` (`QuantificationConfig`) as the sole source of truth with scale-invariant relative tolerance (`effective_tol = tol * max(max(|i_sub|), 1e-12)`):
  - `net_area` (`net_area_raw`, `net_area_denoised`, active `net_area`): full unsubtracted integral ∫ I(E) dE.
  - `area` (`area_raw`, `area_denoised`, active `area`): Shirley background-subtracted integral ∫ max(0, I(E) − B(E)) dE.
  - `atomic_percentage` (`atomic_percentage_raw`, `atomic_percentage_denoised`, active `atomic_percentage`): per-die atomic percentage computed from `max(0, area) / RSF`.
  - Stage 3 populates `*_raw` and initializes active columns; Stage 4b computes `*_denoised` only on modified rows (activating if `apply_denoise: true`); Stage 5 normalization/standardization scales active `net_area`/`area` (keeping `*_raw`/`*_denoised` in physical counts and resyncing active `atomic_percentage` for per-region normalization modes); Stages 10/11 populate active columns on predicted bundles (never copying source quantification columns); Stages 12 & 13 read active `area`/`atomic_percentage` directly; Stage 14 handles diagnostics and pure rendering.

## Data Regimes & Generalization (QC vs. EXP)
Production data typically spans two material regimes (e.g., `PMG` vs. `PMG_E`, or `NMG` vs. `NMG_E`):
- **QC (Quality Control) data** (e.g., `PMG`): wafers deposited under one fixed process recipe with nearly constant thickness and chemical composition. Typically used for `train` and `val`.
- **EXP (Experimental) data** (e.g., `PMG_E`): wafers deposited under varied process conditions (thickness, oxidation degree, temperature), producing large shifts in peak ratios and atomic percentages (up to 10–20 at.%). Typically held out as an out-of-distribution `test` set to verify that the model learned the hardware-level tool difference rather than memorizing QC spectra.
- **1-Homogeneity (`f(c·x) = c·f(x)` for `c > 0`):** essential for generalizing from QC-only training to unseen EXP conditions. Models that rely on additive biases, QC-frozen BatchNorm statistics, or stoichiometry-coupled FiLM features (`encode_relative_intensity`, raw `encode_flux`) memorize QC templates and fail on large EXP shifts. Prefer strictly 1-homogeneous operators (e.g., `model_type: 1homo`, bias-free/BatchNorm-free layers, and hardware-only conditioning) when targeting QC-to-EXP transfer.



## Agent Instructions

### 1. Environment
- Execution is strictly CPU-only (CUDA/GPU is disabled and should not be used).
- Run Python only through `.\.venv\Scripts\python.exe`, from the repository root.
- Run tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests`.
- Run architectural tier and cycle checks with `.\.venv\Scripts\python.exe skills/audit-package-dependency/scripts/check_architecture.py`.
- Run the single deterministic local quality gate (`ruff`, `check_architecture.py`, `test_config_sync.py`, `audit_tests.py`, `mypy`, skill tests, and scientific fitness tests) with `.\.venv\Scripts\python.exe skills/audit-all/scripts/audit_all.py` (pass `--full` to run full `tests/` discovery, `--keep-going` to continue after failures).
- Run main.py in headless mode (by passing the argument `--headless`) to suppress plotting window during test, otherwise the program never ends 

### 2. Workflow
1. **Clarify:** if anything is ambiguous, ask before acting.
2. **Propose:** before changing existing code, state what will change and why. Wait for approval.
3. **Implement:** once approved, implement, test, and commit without further confirmation rounds.
4. **Review loop:** for new or significant code, launch a reviewer subagent. It critiques the code, probes edge cases, checks error handling, and runs tests. Fix what it finds. Repeat up to 3 iterations.
5. **Quality gate:** run `.\.venv\Scripts\python.exe skills/audit-all/scripts/audit_all.py` before declaring work complete. Do not add `# noqa`, `# type: ignore`, broadened exclusions, or modify pinned numerical baselines without explicit user approval.
6. **Commit & push:**
   - Use Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`).
   - Split any change over 50 lines into readable, logically grouped commits.
   - List every commit hash and message in the final summary.

### 3. Editing Existing Code (strict)
- **Minimal diff:** change only the lines the request needs. Never rewrite whole files or functions without permission. Use targeted search-and-replace edits, not full-file overwrites.
- **No unsolicited changes:** keep unrelated names, formatting, comments, docstrings, import order, defensive checks, and error handling as they are, even if they could be shorter.
- **No regressions:** make sure existing workflows still work, and run the relevant tests.

### 4. Code Style
- PEP 8, except: code lines ≤ 120 characters.
- Every new function gets type hints and a concise docstring.
- For a logical section with coding line > 30, add 1~2 lines comment for each code block to describe the purpose of the block. 
- Cyclomatic complexity ≤ 10 per function. Above that, split into single-responsibility helpers.

### 5. Modularity
- **Terminology:** A *module* is a single `.py` file; a *package* is a directory containing modules. Standalone top-level `main.py` is treated as its own Tier 0 entry unit.
- **Package-level tier hierarchy:** Tier `0` is the **highest (top)** tier, Tier `1` is one level lower than Tier `0`, Tier `2` is lower than Tier `1`, and Tier `3` is lower than Tier `2` (larger integer = lower tier):
  - **Tier 0 (Highest — Orchestration):** `main.py`
  - **Tier 1 (Domain packages — compute & rendering):** `models/`, `denoise/`, `diagnostics/`, `visualization/` (pure renderers consuming precomputed data/contracts)
  - **Tier 2 (Shared processing & I/O):** `utility/`
  - **Tier 3 (Lowest — Pure schemas & contracts):** `schemas/` (imports nothing from any other project package)
- **Intra-package imports:** Any module inside a package may import any other module of that same package as long as there is **no import cycle**.
- **Inter-package imports:** For two modules from different packages, a source module may import a target module only if the target package's tier is strictly lower than the source package's tier (`target_package_tier > source_package_tier`).
- **Explicit compute → render separation:** Compute orchestrators (e.g., `diagnostics.run_data_diagnostics`) produce typed contracts in `schemas/contracts.py` (e.g., `DiagnosticsResult`), which `main.py` passes explicitly into `visualization.dispatch_visualizations`. Never bury domain computation inside plotting functions.
- **Flat sequential orchestration in `main.py`:** `main()` coordinates the numbered pipeline stages sequentially through typed stage contracts (`schemas/contracts.py`, `schemas/bundle.py`). Do not put inline DataFrame/config mutations, scientific transformations, or per-plot `if` branching inside `main.py`.
- **Strict plot independence:** Core scientific outputs (bundles, `df_meta` columns, trained weights, and saved CSV metric tables) must be identical across all `show_plots` modes and plot toggle settings. When an optional pipeline transformation is disabled (e.g., `apply_denoise: false`) while a plot toggle that requires its outputs is enabled, emit a `UserWarning` and skip rendering that plot rather than running disabled transformations behind the scenes.
- **Stage column contracts:** Update `STAGE_COLUMN_CONTRACTS` (`schemas/stage_contracts.py`) and `EXTRA_PREDICTION_METRIC_COLS` (`models/prediction_metadata.py`, Stage 10) when adding, renaming, or removing `df_meta` columns.
- Keep coupling between modules low.
- When merging or splitting modules, don't leave facade modules or re-exports behind for backward compatibility.
- **Audit skills:** Name repository audit skills with the `audit-*` prefix, and keep `audit-all` as the single top-level multi-gate orchestrator (individual audit skills must not duplicate multi-gate runners).

### 6. Configuration
- **Per-run outputs:** Each `main.py` run writes all outputs (resolved config with git commit label, `terminal_output.log`, metric CSVs, BO files, and enabled plots when `show_plots` is active) into `output/YYYYMMDD_HHMMSS_<experiment>/`.
- **Single source of truth:** these shared settings are defined once under `global:` in `config/config.yaml` (and overridden per experiment in `experiments/<experiment>.yaml`) and passed to the stages via `resolve_pipeline_config`:
  - `material`, `model_type`, `use_sliding_window`, `apply_denoise`, `unified_model`
  - `source_tool`, `target_tool`, `example_region`
- **Validation:**
  - When adding or modifying schema fields, keep `config/*.schema.json` and `experiments/experiment_template.yaml` in sync.
  - Regenerate `config/*.schema.json` via `PipelineConfig.export_json_schema()` and `PipelineConfig.export_experiment_json_schema()`.
  - Missing required keys raise an exception that names the missing keys.
  - Defaults live in the YAML or the schema, not in fallback blocks in the code.
- **No aliases:** never write alias maps or support legacy keys. Unknown keys are tolerated by the schema (`extra="allow"`), and no code may read them as substitutes for canonical keys.
- **No redundant checks:** don't re-cast schema-typed values (`int()`, `float()`, `bool()`, `str()`) or repeat static checks (positive, odd, …) in code. Runtime checks are only for what the schema can't know, e.g. `kernel_size <= n_points_generalized`.
- **Refactors drop legacy fallbacks:** when moving code between modules, strip carried-over hardcoded defaults and redundant casts — fail fast with `KeyError`/`ValueError` naming missing keys.

### 7. Naming
- Use full, explicit names: `learning_rate` (not `lr`), `energy_endpoints` (not `points`), `epochs` (not `num_epochs`).
- Paired context uses prefixes: `source_*` and `target_*` (`target_measurement_id`, not `measurement_id_target`).
- Z-scored metadata uses `*_standardized`. `normalize_*` is only for scaling spectral intensity.
- Predictions use `predicted_*`, never `pred_*` (e.g. `predicted_flux`, `predicted_atomic_percentage`).
- Percentages use `percentage`, never `%` or `_pct` (e.g. `peak_error_percentage`, `abs_diff_atomic_percentage`).

### 8. Errors & Unexpected Cases
- Error messages must say what failed, which value caused it, and what was expected.
- Never fail or fall back in unexpected cases silently. Fail fast and loud.
- Never quietly work around an unexpected case or guess at a fix. Ask the user first.
