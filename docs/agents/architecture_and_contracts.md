# Architecture, Pipeline Contracts & Modularity

Read this guide before adding, splitting, or moving modules, editing `main.py`, modifying `df_meta` stage columns, touching `diagnostics/` or `visualization/`, or creating/updating repository `skills/`.

## Package-Level Tier Hierarchy & Import DAG
- **Terminology:** A *module* is a single `.py` file; a *package* is a directory containing modules. Standalone top-level `main.py` is treated as its own Tier 0 entry unit.
- **Tier ordering:** Tier `0` is the **highest (top)** tier; larger integers denote strictly lower tiers (`0` highest → `3` lowest):
  - **Tier 0 (Highest — Orchestration):** `main.py`
  - **Tier 1 (Domain packages — compute & rendering):** `models/`, `denoise/`, `diagnostics/`, `visualization/` (pure renderers consuming precomputed data/contracts)
  - **Tier 2 (Shared processing & I/O):** `utility/`
  - **Tier 3 (Lowest — Pure schemas & contracts):** `schemas/` (imports nothing from any other project package)
- **Intra-package imports:** Any module inside a package may import any other module of that same package as long as there is **no import cycle**.
- **Inter-package imports:** Across different packages, a source module may import a target module only if `target_package_tier > source_package_tier` (strictly downward in tier hierarchy).

## Pipeline Orchestration & `df_meta` Contracts
- **Flat sequential orchestration in `main.py`:** `main()` coordinates the numbered pipeline stages sequentially through typed stage contracts (`schemas/contracts.py`, `schemas/bundle.py`). Never put inline DataFrame/config mutations, scientific transformations, or per-plot `if` branching inside `main.py`.
- **Stage column contracts:** Update both `STAGE_COLUMN_CONTRACTS` (`schemas/stage_contracts.py`) and `EXTRA_PREDICTION_METRIC_COLS` (`models/prediction_metadata.py`, Stage 10) whenever adding, renaming, or removing `df_meta` columns.

## Compute → Render Separation & Strict Plot Independence
- **Explicit compute → render separation:** Compute orchestrators (e.g., `diagnostics.run_data_diagnostics`) produce typed contracts in `schemas/contracts.py` (e.g., `DiagnosticsResult`), which `main.py` passes explicitly into `visualization.dispatch_visualizations`. Never bury domain computation inside plotting functions.
- **Strict plot independence:** Core scientific outputs (bundles, `df_meta` columns, trained weights, and saved CSV metric tables) must be identical across all `show_plots` modes and plot toggle settings. When an optional pipeline transformation is disabled (e.g., `apply_denoise: false`) while a plot toggle requiring its outputs is enabled, emit a `UserWarning` and skip rendering that plot rather than running disabled transformations behind the scenes.

## Coupling, Module Refactors & Audit Skills
- Keep coupling between modules low.
- **No facade modules:** When merging or splitting modules, do not leave facade modules or backward-compatibility re-exports behind—update callers directly.
- **Audit skills:** Name repository audit skills with the `audit-*` prefix, and keep `audit-all` as the single top-level multi-gate orchestrator (individual audit skills must not duplicate multi-gate runners).
