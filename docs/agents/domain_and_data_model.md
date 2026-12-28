# Domain, Core Data Model & Generalization

Read this guide before proposing or editing spectral math, `df_meta` quantification columns, preprocessing/normalization, denoising, or ML models (`models/`, `denoise/`, scientific `utility/` modules).

## Spectral Hierarchy & Core Structures
- **Measurement (session):** One XPS run of one subject on one tool at one timestamp, producing `N_die` full spectra (default 9 dies per wafer).
- **Full spectrum:** Signal from a single die containing `N_region` regional spectra (`N_region` depends on the subject and recipe).
- **Regional spectrum:** Spectrum over one binding-energy window (typically an elemental orbital such as `Ti2p`), containing `N_points` intensity samples.
- **`ary_intensity`, `ary_energy`:** 2D NumPy arrays of shape `(N_rows, N_points)`, where `N_rows` equals the sum of `N_die × N_region` across measurements. Row `n` holds one regional spectrum and its ascending binding-energy grid (in eV).
- **`measurement_id` format:** Uses `-` as the field delimiter, with a generalized `{subject}` prefix (no longer restricted to a chemical material name; `-` is forbidden in subject/recipe/tool tokens, and `_` is forbidden in tool tokens):
  - Measured sessions: `{subject}-{recipe}-M-{tool}-{meas_num:05d}` (e.g., `PMG_QC-TiN_RCP-M-K4-00012`)
  - Predicted sessions: `{subject}-{recipe}-P-{source_tool}_{target_tool}-{meas_num:05d}` (e.g., `PMG_QC-TiN_RCP-P-K4_J5-00012`)
  - Legacy `_M_` / `_P_` fallback parsing is preserved inside `format_predicted_measurement_id` (`models/prediction_metadata.py`).
- **`df_meta`:** DataFrame with one row per regional spectrum carrying `subject`, `tool`, measurement time, `die`, `region`, `N_points`, and `spectrum_index` (row index into `ary_intensity`/`ary_energy`), progressively enriched by downstream pipeline stages.
- **`SubjectComposition` registry (`schemas/subjects.py`) & `config/subjects.yaml`:** Top-level `subjects:` catalog (`config/subjects.yaml`, validated by `SubjectInfoSpec`) holds each subject's `description`, `elements`, sync-verified `estimated_atomic_percentage`, and optional pseudo-data synthesis profiles (`regions`, `relative_strengths`, `region_profiles`, `wafer_properties` including `die_z_range`). Frozen dataclass `SubjectComposition(subject, elements, description)` and registry `SUBJECT_COMPOSITIONS` mirror these entries for fast runtime lookups. Element lookup fails fast (`KeyError`/`ValueError`) when a subject is missing, empty, or unregistered unless explicit elements are provided via `film.subject_elements` or `subjects.<subject>.elements` — it never falls back to parsing element symbols from region names.
- **Production raw ingestion (`run_stage1_raw_ingestion`) & `die_z`:** Confidential production ragged spectra (`ary_intensity`, `ary_energy` tuples of 1D arrays + `df_meta` containing `spectrum_index`, `measurement_id`, `t7_code`, `subject`, `recipe`, `tool`, `time`, `die`, `die_x`, `die_y`, `die_z`, `region`, `thickness`, `temperature`) enter Stage 1 directly via `utility.run_stage1_raw_ingestion(...)` before spline grid interpolation. `die_z` is propagated through Stage 10/11 and encoded alongside `(die_x, die_y)` as a 3D `die_position_scaled` vector when `film.encode_die_position: true` (`die_z_offset_mm: 0.0`, `die_z_scale_mm: 1.0`).
- **Unseen-region prediction (`prediction.unseen_region_prediction_behavior`):** Controls Stage 10/11 behavior for regions with zero training pairs or excluded via `dataset.regions`: `'use_source_for_prediction'` (default), `'use_target_for_prediction'`, or `'just_predict'` (unified length-agnostic models only). Source/target fallbacks emit a `UserWarning`, record `prediction_mode`, and render green dotted (`color="green", ls=":"`) curves in `plot_prediction_comparison` and `plot_regional_spectrum_distribution`.

## Unified Shirley & 3-Tier Quantification Columns in `df_meta`
All Shirley background subtraction across the pipeline uses `config["quantification"]` (`QuantificationConfig`) as the sole source of truth with scale-invariant relative tolerance:
`effective_tol = tol * max(max(|i_sub|), 1e-12)`.

| Quantity | Raw Column | Denoised Column | Active Column | Definition |
|----------|------------|-----------------|---------------|------------|
| Unsubtracted integral | `net_area_raw` | `net_area_denoised` | `net_area` | Full integral ∫ I(E) dE |
| Shirley net peak area | `area_raw` | `area_denoised` | `area` | Background-subtracted integral ∫ max(0, I(E) − B(E)) dE |
| Per-die composition | `atomic_percentage_raw` | `atomic_percentage_denoised` | `atomic_percentage` | Computed per die from `max(0, area) / RSF` |

### Stage Lifecycle for Quantification Columns
- **Stage 3:** Populates `*_raw` and initializes the active columns (`net_area`, `area`, `atomic_percentage`).
- **Stage 4b:** Computes `*_denoised` only on modified rows, copying them into active columns when `apply_denoise: true`.
- **Stage 5:** Normalization/standardization scales active `net_area` and `area` (preserving `*_raw` and `*_denoised` in physical counts) and resyncs active `atomic_percentage` for per-region normalization modes.
- **Stages 10 & 11:** Populate active quantification columns freshly on predicted bundles (never copying source quantification columns).
- **Stages 12 & 13:** Read active `area` and `atomic_percentage` directly for evaluation and reporting.
- **Stage 14:** Performs diagnostics and pure rendering without mutating quantification state.

## Data Regimes & Generalization (QC vs. EXP)
Production datasets typically span two subject regimes (e.g., `PMG_QC` vs. `PMG_E`, or `NMG_QC` vs. `NMG_E`):
- **QC (Quality Control, e.g., `PMG_QC`):** Wafers deposited under one fixed process recipe with nearly constant thickness and chemical composition. Typically used for `train` and `val`.
- **EXP (Experimental, e.g., `PMG_E`):** Wafers deposited under varied process conditions (thickness, oxidation degree, temperature), producing large shifts in peak ratios and atomic percentages (up to 10–20 at.%). Typically held out as an out-of-distribution `test` set to verify hardware-level tool transfer rather than QC template memorization.
- **1-Homogeneity (`f(c·x) = c·f(x)` for `c > 0`):** Essential for generalizing from QC-only training to unseen EXP conditions. Models relying on additive biases, QC-frozen BatchNorm statistics, or stoichiometry-coupled FiLM features (`encode_relative_intensity`, raw `encode_flux`, `encode_chemical_composition`) memorize QC templates and fail on large EXP shifts. Prefer strictly 1-homogeneous operators (e.g., `model_type: 1homo`, bias-free/BatchNorm-free layers, and hardware-only conditioning such as `encode_peak_positions` and `encode_t7_elapsed_time` — `t7_elapsed_hours / t7_elapsed_time_scale_hours` computed per `(t7_code, tool)`) when targeting QC-to-EXP transfer.
