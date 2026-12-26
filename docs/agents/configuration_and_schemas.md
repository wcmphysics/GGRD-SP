# Configuration & Schema Governance

Read this guide before adding, renaming, or removing configuration keys, modifying `config/`, `experiments/*.yaml`, or Pydantic config schemas in `schemas/`, changing run outputs, or refactoring code that reads `config`.

## Per-Run Output Directory
- Each `main.py` run writes all artifacts—resolved config with git commit label, `terminal_output.log`, metric CSVs, Bayesian optimization files, and enabled plots when `show_plots` is active—into `output/YYYYMMDD_HHMMSS_<experiment>/`.

## Single Source of Truth (`global:`)
These shared settings are defined once under `global:` in `config/config.yaml`, overridden per experiment in `experiments/<experiment>.yaml`, and distributed to stage sections via `resolve_pipeline_config`:
- `material`, `model_type`, `use_sliding_window`, `apply_denoise`, `unified_model`
- `source_tool`, `target_tool`, `example_region`

## Schema Validation & Synchronization
- When adding or modifying schema fields, keep `config/*.schema.json` and `experiments/experiment_template.yaml` in sync.
- Regenerate `config/*.schema.json` via `PipelineConfig.export_json_schema()` and `PipelineConfig.export_experiment_json_schema()`.
- Missing required keys must raise an exception that names the missing keys.
- Defaults live exclusively in YAML or Pydantic schemas—never in fallback blocks inside Python code.

## Strict Config Hygiene
- **No aliases:** Never write alias maps or support legacy keys. Unknown keys are tolerated by the schema (`extra="allow"`), and no code may read them as substitutes for canonical keys.
- **No redundant checks:** Do not re-cast schema-typed values (`int()`, `float()`, `bool()`, `str()`) or repeat static checks (positive, odd, etc.) in stage code. Reserve runtime checks strictly for cross-field/data constraints the schema cannot know statically (e.g., `kernel_size <= n_points_generalized`).
- **Refactors drop legacy fallbacks:** When moving or refactoring code between modules, strip carried-over hardcoded defaults and redundant casts—fail fast with `KeyError`/`ValueError` naming missing keys.
