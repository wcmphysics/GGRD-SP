# GGRD-SP — Architecture Revision & Local Enforcement Plan (Stages 1–14)

## Goal Description

Refactor [`main.py`](../main.py) into a flat, sequential **Stage 1 → Stage 14** scientific coordinator backed by explicit contracts in Tier 3 `schemas/`, strict plot independence, zero-copy input immutability, and a single-command deterministic local quality gate (`ruff` + [`check_architecture.py`](../skills/module-dependency-graph/scripts/check_architecture.py) + `mypy` + architecture & scientific fitness tests).

Already-completed items are omitted from scope:
- 4-tier package hierarchy (`Tier 0 main.py -> Tier 1 {models, denoise, diagnostics, visualization} -> Tier 2 utility -> Tier 3 schemas`) and intra/inter-package cycle + tier enforcement in [`check_architecture.py`](../skills/module-dependency-graph/scripts/check_architecture.py).
- Absorption of [`bundle.py`](../schemas/bundle.py) and [`contracts.py`](../schemas/contracts.py) into Tier 3 `schemas/`.
- Hoisting domain calculations out of `visualization/` renderers into typed contracts.

---

## Target Architecture

### 1. Package Tier Hierarchy (4 Tiers — Unchanged)

```mermaid
flowchart TD
    T0["Tier 0: main.py (Sequential Stages 1-14 Coordinator)"]
    T1M["Tier 1: models/ (Stages 6-11 Compute)"]
    T1D["Tier 1: denoise/ (Stage 4 & Plot Precompute)"]
    T1G["Tier 1: diagnostics/ (Stage 14 Diagnostic Compute)"]
    T1V["Tier 1: visualization/ (Stage 14 Pure Renderers)"]
    T2["Tier 2: utility/ (Bootstrap, Stages 1-3, 5, 12-13 & Plot Helpers)"]
    T3["Tier 3: schemas/ (Pydantic Schemas, SpectralDataBundle, Stage Contracts)"]

    T0 --> T1M
    T0 --> T1D
    T0 --> T1G
    T0 --> T1V
    T0 --> T2
    T0 --> T3
    T1M --> T2
    T1D --> T2
    T1G --> T2
    T1V --> T2
    T1M --> T3
    T1D --> T3
    T1G --> T3
    T1V --> T3
    T2 --> T3
```

### 2. Canonical Stages 1–14 Pipeline & Linear `main()` Flow

Former optional "Stage 9B" is promoted to **Stage 11** (matching its true runtime position right after Stage 10 primary prediction), incrementing downstream stages to **12 (Evaluation)**, **13 (Quantification & CSV Archival)**, and **14 (Diagnostics & Visualization)**:

| Stage | Orchestrator Call in `main()` | Input Contract(s) | Output Contract |
|---|---|---|---|
| **Bootstrap** | `utility.initialize_run(...)` | CLI args, default experiment path | `(frozen_config, RunContext)` |
| **1** | `utility.run_stage1_data_generation(...)` | `config["data_generation"]` | `SpectralDataBundle` |
| **2** | `utility.run_stage2_pairing(...)` | `stage1_bundle`, `config["pairing"]` | `SpectralDataBundle` |
| **3** | `utility.run_stage3_splitting(...)` | `stage2_bundle`, `splitting`, `second_stage`, `quantification` configs | `Stage3SplitSummary` (`bundle`, `split_primary`, `split_second_stage`) |
| **4** | `denoise.run_stage4_noise_and_denoise(...)` | `stage3.bundle`, `noise_analysis`, `denoise`, `quantification` configs | `Stage4NoiseDenoiseSummary` (`bundle_active`, `noise_res`, `denoise_res`, `df_denoise_atomic_samples`, `df_denoise_atomic_summary`) |
| **5** | `utility.run_stage5_preprocessing(...)` | `stage4.bundle_active`, `config` | `Stage5PreprocessSummary` (`bundle_normalized`, `bundle_standardized`, `encoding_spec`, `normalization_mode`, `standardization`) |
| **6** | `models.run_stage6_gp_flux(...)` | `stage5.bundle_normalized`, `gp_flux` & `visualization` configs, `run_ctx.show_plots` | `GPFluxResult` |
| **7** | `models.run_stage7_datasets(...)` | `stage5.bundle_standardized`, `config["dataset"]` | `dict[str, DatasetBundle]` |
| **8** | `models.run_stage8_loss(...)` | `config["cost"]` | `SpectralLoss` |
| **9** | `models.run_stage9_training(...)` | `stage7_datasets`, `stage8_criterion`, `training` & `bayesian_opt` configs, `stage5.encoding_spec`, `run_ctx.run_dir` | `TrainingResult` |
| **10** | `models.run_stage10_prediction(...)` | `stage9_training`, `stage5`, `stage3.split_primary`, `prediction` & `quantification` configs | `SpectralDataBundle` |
| **11** | `models.run_stage11_residual_correction(...)` | `stage5`, `stage10_pred`, `config["second_stage"]` | `Stage11ResidualSummary` (`enabled`, `bundle_predicted_2nd`, `training_results_2nd`) |
| **12** | `utility.run_stage12_evaluation(...)` | `stage5.bundle_normalized`, `stage10_pred`, `stage11_residual`, `metrics_report` & `second_stage` configs | `Stage12EvaluationSummary` (`df_metrics_1st`, `df_summary_1st`, `df_metrics_2nd`, `df_summary_2nd`, `df_spectral_comparison_2nd`, `bundle_target_2nd_eval`, `bundle_pred_2nd_eval`) |
| **13** | `utility.run_stage13_quantification(...)` | `stage5`, `stage4`, `stage6`, `stage10_pred`, `stage11_residual`, `stage12_eval`, `config`, `run_ctx.run_dir` | `Stage13QuantificationSummary` (`df_atomic_samples_1st`, `df_atomic_summary_1st`, `df_atomic_samples_2nd`, `df_atomic_summary_2nd`, `df_atomic_comparison_2nd`, `df_peak_energy_shifts`, `saved_csv_paths`) |
| **14** | `_run_stage14_visualization(...)` | `stage3`..`stage13` contracts, `config`, `run_ctx` | `list[str]` (rendered plot names) |

#### Resulting `main.py` Structure (~95 lines total, down from 871)

```python
def main() -> None:
    """Execute sequential GGRD-SP pipeline stages 1-14."""
    config, run_ctx = utility.initialize_run(
        default_experiment="experiments/pmg_pmg_e.yaml",
        cli_args=sys.argv[1:],
    )
    with utility.TeeTerminalLogger(run_ctx.log_path):
        print(
            f"Run initialized: experiment={run_ctx.experiment_name}, "
            f"version={run_ctx.git_info['version_label']}, "
            f"output_dir={run_ctx.run_dir.as_posix()}"
        )
        s1_raw = utility.run_stage1_data_generation(config["data_generation"])
        s2_paired = utility.run_stage2_pairing(s1_raw, config["pairing"])
        s3_split = utility.run_stage3_splitting(
            s2_paired,
            splitting_config=config["splitting"],
            second_stage_config=config["second_stage"],
            quantification_config=config["quantification"],
        )
        s4_denoise = denoise.run_stage4_noise_and_denoise(
            s3_split.bundle,
            noise_config=config["noise_analysis"],
            denoise_config=config["denoise"],
            quantification_config=config["quantification"],
        )
        s5_prep = utility.run_stage5_preprocessing(s4_denoise.bundle_active, config)
        s6_gp = models.run_stage6_gp_flux(
            s5_prep.bundle_normalized,
            gp_flux_config=config["gp_flux"],
            visualization_config=config["visualization"],
            show_plots=run_ctx.show_plots,
        )
        s7_datasets = models.run_stage7_datasets(
            s5_prep.bundle_standardized, config["dataset"]
        )
        s8_criterion = models.run_stage8_loss(config["cost"])
        s9_training = models.run_stage9_training(
            s7_datasets,
            s8_criterion,
            training_config=config["training"],
            bayesian_opt_config=config["bayesian_opt"],
            encoding_spec=s5_prep.encoding_spec,
            run_dir=run_ctx.run_dir,
        )
        s10_pred = models.run_stage10_prediction(
            s9_training,
            s5_prep,
            s3_split.split_primary,
            prediction_config=config["prediction"],
            quantification_config=config["quantification"],
        )
        s11_residual = models.run_stage11_residual_correction(
            s5_prep, s10_pred, config["second_stage"]
        )
        s12_eval = utility.run_stage12_evaluation(
            s5_prep.bundle_normalized,
            s10_pred,
            s11_residual,
            metrics_config=config["metrics_report"],
            second_stage_config=config["second_stage"],
        )
        s13_quant = utility.run_stage13_quantification(
            s5_prep,
            s4_denoise,
            s6_gp,
            s10_pred,
            s11_residual,
            s12_eval,
            config=config,
            run_dir=run_ctx.run_dir,
        )
        _run_stage14_visualization(
            config, run_ctx, s3_split, s4_denoise, s5_prep,
            s6_gp, s9_training, s10_pred, s11_residual, s12_eval, s13_quant,
        )
```

> [!NOTE]
> **Why terminal logging stays identical:** `utility.TeeTerminalLogger` hooks `sys.stdout` and `sys.stderr` for the entire `with` block, so each stage orchestrator's `print("=== Stage N: ... ===")` streams to both console and `terminal_output.log` without threading a logger parameter through every function.

---

## Proposed Changes (5 Multi-Agent Phases)

### Phase 1: Scientific Baselines & Fitness Test Suite

Guard existing numerical behavior **before** refactoring stage boundaries.

#### [NEW] `tests/test_scientific_fitness.py`
- **Deterministic Numerical Baselines:** Run seeded miniature CPU pipelines (`n_points=32`, `epochs=2`, fixed `torch.manual_seed` + NumPy `seed`) for:
  1. Single-stage `1homo` (`pmg_pmg_e` QC→EXP split).
  2. Two-stage residual correction (`pmg_2nd_stage` with `second_stage.enabled=True`, `standardization.enabled=True`).
  Verify bundle shapes, standardization RMS, GP die-flux metrics, prediction metrics, and atomic-percentage summaries within `rtol=1e-5, atol=1e-6`.
- **No Train → Val/Test Leakage:** Perturb `val` and `test` intensities and metadata (`total_flux_single_die`, `time`); assert fitted Stage 5a `*_standardized` statistics, Stage 5c `fit_intensity_standardization` RMS, and Stage 6 GP `y_mean`/`y_std` in [`models/gp_flux.py`](../models/gp_flux.py#L121-L129) remain bit-identical.
- **Scaling Reversibility:** Assert `inverse_standardize_spectral_intensity(standardize_spectral_intensity(bundle, cfg))` round-trips active split rows within `1e-12` while leaving unpaired (`split == "none"`) rows untouched.
- **Split Integrity:** Assert every paired `(measurement_id, target_measurement_id)` session and all `(die, region)` rows within a session share one `split` assignment.
- **1-Homogeneity End-to-End Inference:** Assert `predict_spectra(c * x) == c * predict_spectra(x)` (`c = 3.7`) across `ONE_HOMO_MODEL_TYPES` under hardware-only FiLM conditioning.

---

### Phase 2: Tier-3 Immutability & Stage Contracts in `schemas/`

#### [MODIFY] [`schemas/bundle.py`](../schemas/bundle.py)
Freeze NumPy arrays inside `SpectralDataBundle.validate()` (`O(1)` zero-copy):
```python
def validate(self) -> Self:
    """Validate array shapes, finiteness, energy order, and metadata, then freeze arrays."""
    self._validate_arrays()
    self._validate_metadata()
    self.ary_intensity.flags.writeable = False
    self.ary_energy.flags.writeable = False
    return self
```

#### [NEW] `schemas/stage_contracts.py`
Pure Tier-3 stdlib module (zero non-`schemas` imports):
- `freeze_config(mapping: Mapping[str, Any]) -> Mapping[str, Any]`: recursively wraps `dict` in `types.MappingProxyType` and `list` in `tuple` (`thaw_config_copy` provided for YAML serialization).
- `StageColumnContract(stage_id, requires, produces, updates=frozenset(), optional_produces=frozenset())` and `STAGE_COLUMN_CONTRACTS` declaring exact `df_meta` column ownership for:
  - `stage_1_generation`
  - `stage_2_pairing`
  - `stage_3_splitting` & `stage_3_raw_quantification`
  - `stage_4a_noise_analysis` & `stage_4b_denoise` *(active iff `apply_denoise=True`)*
  - `stage_5a_preprocess`, `stage_5b_normalization`, `stage_5c_standardization`
  - `stage_10_prediction` & `stage_11_residual_prediction`
- `validate_stage_transition(stage_id: str, cols_before: Iterable[str], cols_after: Iterable[str]) -> None`: `O(1)` set check verifying `requires <= cols_before`, `produces <= cols_after`, and zero undeclared added/dropped columns.

#### [MODIFY] [`schemas/contracts.py`](../schemas/contracts.py)
Add frozen stage summary dataclasses (`RunContext`, `Stage3SplitSummary`, `Stage4NoiseDenoiseSummary`, `Stage5PreprocessSummary`, `Stage11ResidualSummary`, `Stage12EvaluationSummary`, `Stage13QuantificationSummary`) so every Stage 1–14 boundary in `main.py` passes a single typed contract instead of ad-hoc tuples or private `_Stage4Artifacts` / `_SecondStageArtifacts` dataclasses in `main.py`.

---

### Phase 3: Linear Stages 1–14 Extraction & Stage 4b Plot Independence

#### [MODIFY] [`utility/run_output.py`](../utility/run_output.py)
- Add `initialize_run(default_experiment: str, cli_args: Sequence[str]) -> tuple[Mapping[str, Any], RunContext]`: resolves CLI experiment path, loads config, resolves effective `show_plots`, enables `torch.sparse` invariants, creates timestamped `run_dir`, writes `resolved_config.yaml`, and returns `(freeze_config(raw_config), RunContext(...))` **without** mutating `config` via `bind_run_output_directory`.

#### [NEW] `utility/stage_runners.py` (or stage entrypoints in owning `utility/` modules)
- `run_stage1_data_generation`, `run_stage2_pairing`, `run_stage3_splitting`, `run_stage5_preprocessing` (calling `validate_stage_transition` at each step and printing existing `=== Stage N ===` summaries).
- `run_stage12_evaluation`: computes 1st-stage spectral metrics (`calculate_prediction_metrics`), and when `stage11.enabled` is `True`, builds 2nd-stage evaluation bundles (`split_2nd_model`) and computes 2nd-stage spectral metrics + `spectral_comparison_2nd_model` delta table.
- `run_stage13_quantification`: computes 1st-stage (and optional Stage 11) atomic-% split statistics + `atomic_comparison_2nd_model` delta table, `compute_paired_energy_shifts`, console comparison tables, and `save_run_metric_tables(run_dir, ...)`.
- `prepare_stage14_utility_payloads`: encapsulates Shirley background plot curves, sliding-window slice geometry, and matched prediction index tuples previously living in `main.py`.

#### [MODIFY] [`denoise/orchestration.py`](../denoise/orchestration.py)
- Add `run_stage4_noise_and_denoise(bundle_in, *, noise_config, denoise_config, quantification_config) -> Stage4NoiseDenoiseSummary`:
  - Gates Stage 4b **strictly** on `bool(denoise_config["apply_denoise"])` (no `show_plots` parameter).
  - When `False`: skips denoising and returns `denoise_res=None` with empty comparison DataFrames (`bundle_active` keeps raw quantification columns; Stage 13 writes no `denoise_atomic_summary.csv`).
  - When `True`: runs `denoise_regional_spectra`, populates `tier="denoised"` quantification columns on modified rows (`activate=True`), validates `STAGE_COLUMN_CONTRACTS["stage_4b_denoise"]`, and computes `compare_denoised_atomic_percentages`.
- Add `prepare_stage14_denoise_payloads(viz_inputs, *, plots_cfg, noise_analysis_config, denoise_comparison_config, apply_denoise, die, plots_active) -> None`:
  - When `plots_active` and `not apply_denoise` and either `denoise_spectrum_comparison` or `denoise_atomic_percentage_mae` is active (`True` or `"save_only"`), emits `warnings.warn("apply_denoise is False while raw-vs-denoised plot toggle(s) are active; skipping raw-vs-denoised comparison plots.", UserWarning, stacklevel=2)` and skips rendering those two plots.
  - Precomputes `gp_hyperparameter_convergence` and `denoise_comparison` payloads when active.

#### [MODIFY] [`utility/standardize.py`](../utility/standardize.py), [`models/orchestration.py`](../models/orchestration.py) & [`models/residual_stage.py`](../models/residual_stage.py)
- Add `restore_prediction_standardization(bundle_pred_std, std_res)` in [`utility/standardize.py`](../utility/standardize.py) (handling both `std_res.enabled=True` inverse scaling and `enabled=False` `intensity_standardization_rms = 1.0`).
- Expose `run_stage6_gp_flux`, `run_stage7_datasets`, `run_stage8_loss`, `run_stage9_training` (passing explicit `run_dir` to BO recorder), and `run_stage10_prediction` in `models/`.
- Add `run_stage11_residual_correction(stage5, stage10_pred, second_stage_config) -> Stage11ResidualSummary` in [`models/residual_stage.py`](../models/residual_stage.py): returns `Stage11ResidualSummary(enabled=False)` immediately when `second_stage_config["enabled"]` is `False`; otherwise builds residual datasets, trains `SecondStageResult`, predicts `bundle_pred_2nd`, and populates active quantification columns (leaving evaluation/comparison tables cleanly to Stages 12 & 13).

#### [MODIFY] [`visualization/dispatcher.py`](../visualization/dispatcher.py) & [`main.py`](../main.py)
- Move final `plt.get_fignums()` / `plt.show()` handling into `visualization.run_stage14_visualization` / `dispatch_visualizations` (`output_directory=str(run_dir)` passed explicitly).
- Replace the 871-line [`main.py`](../main.py) with the flat ~95-line Stages 1–14 coordinator (zero `numpy`, `pandas`, or `matplotlib` imports; zero `if` branches in `main()`).
- Update stage-number references (`9B` → `11`, `11` → `12`, `12` → `13`, `13` → `14`) in [`AGENTS.md`](../AGENTS.md#L39), [`experiments/experiment_template.yaml`](../experiments/experiment_template.yaml), [`docs/pipeline_stages.md`](pipeline_stages.md), and touched module docstrings.

---

### Phase 4: Local Static Analysis (`pyproject.toml`, Ruff, Mypy) & Custom Architecture Tests

#### [NEW] `requirements-dev.txt`
```text
-r requirements.txt
ruff>=0.9.0,<1.0.0
mypy>=1.14.0,<2.0.0
types-PyYAML>=6.0.12
```

#### [NEW] `pyproject.toml`
- **Ruff:** `target-version = "py312"`, `line-length = 120`, `lint.select = ["E", "F", "W", "I", "B", "UP", "C901", "TID251"]`, `lint.mccabe.max-complexity = 10`, and `TID251` banned APIs (`torch.cuda`, `torch.Tensor.cuda`).
- **Mypy:** `python_version = "3.12"`, `plugins = ["pydantic.mypy"]`, `disallow_untyped_defs = true`, `check_untyped_defs = true`, `ignore_missing_imports = true`, scoped to `main.py`, `schemas/`, `utility/stage_runners.py`, `utility/run_output.py`, `denoise/orchestration.py`, `diagnostics/orchestration.py`, `models/orchestration.py`, `models/residual_stage.py`, and `visualization/{dispatcher,registry}.py`.

#### [NEW] `tests/test_architecture.py`
1. **Tier & Cycle Gate:** Runs [`check_architecture.py`](../skills/module-dependency-graph/scripts/check_architecture.py) programmatically and asserts 0 findings across all categories.
2. **Pure-Renderer `visualization/` Gate:** Asserts `visualization/*` only imports `schemas.*`, `visualization.*`, and `utility.region_resolution` (banning imports of domain compute modules in `utility/` such as `shirley`, `quantification`, `evaluation`, `preprocessing`).
3. **`main.py` Orchestration-Only AST Gate:** Asserts `main.py` has:
   - Zero imports of `numpy`, `scipy`, `sklearn`, `gpytorch`, `pywt`, `pandas`, `matplotlib`, `torch.nn`, `torch.optim`.
   - Zero subscript mutations (`obj[...] = ...`) and zero `if` statements inside `main()` (optional stages are handled inside their stage contracts).
4. **Stage Input Immutability & `STAGE_COLUMN_CONTRACTS` Test:** Snapshots `df_meta.copy(deep=True)` and `config` before/after each stage on a seeded run (`apply_denoise=True`, `second_stage.enabled=True`); verifies input DataFrames and frozen config are untouched, all output bundle arrays have `writeable == False`, and every stage satisfies its `STAGE_COLUMN_CONTRACTS` declaration.
5. **Plot Independence Integration Test:** Executes two seeded runs (`show_plots=False` vs `show_plots="save_only"` with `apply_denoise=False`, `denoise_spectrum_comparison=True`, `gp_die_flux_timeline=True`, `intensity_ratio_diagnostics=True`); asserts `UserWarning` is emitted for the raw-vs-denoised toggle, identical exported CSV file set in `run_dir`, and exact DataFrame/array equality across all Stages 1–13 outputs.
6. **Plot Registry Lockstep Test:** Asserts `set(PlotTogglesConfig.model_fields) == set(PLOT_REGISTRY)`.

---

### Phase 5: Single Local Validation Entrypoint & `AGENTS.md` Guardrails

#### [NEW] `scripts/check_quality.py`
Executes all deterministic local checks via one command (`.\.venv\Scripts\python.exe scripts/check_quality.py`, with `--keep-going` and `--full` flags):
1. `ruff check .`
2. `skills/module-dependency-graph/scripts/check_architecture.py`
3. `mypy` (using `pyproject.toml`)
4. `unittest` on `skills/module-dependency-graph/tests`, `tests/test_architecture.py`, and `tests/test_scientific_fitness.py` (plus full `tests/` discovery under `--full`).

#### [MODIFY] [`AGENTS.md`](../AGENTS.md)
- Update stage numbering (`1–14`) under **Core Data Model**.
- Document `.\.venv\Scripts\python.exe scripts/check_quality.py` under **§1 Environment** and **§2 Workflow**.
- Require agents to run `scripts/check_quality.py` before declaring work complete and forbid adding `# noqa`, `# type: ignore`, broadened exclusions, or modified numerical baselines without explicit user approval.

---

## Verification Commands

```powershell
# Architecture & dependency DAG check
.\.venv\Scripts\python.exe skills/module-dependency-graph/scripts/check_architecture.py
.\.venv\Scripts\python.exe -m unittest discover -s skills/module-dependency-graph/tests

# Single deterministic local quality gate (Phases 4-5)
.\.venv\Scripts\python.exe scripts/check_quality.py

# Full regression suite & headless pipeline smoke tests
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe main.py --experiment pmg_pmg_e --headless
.\.venv\Scripts\python.exe main.py --experiment pmg_2nd_stage --headless
```
