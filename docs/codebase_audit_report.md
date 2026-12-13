# GGRD-SP Core Codebase Audit & Refactor Roadmap

**Audit Scope:** Core pipeline & configuration layer (`main.py`, `models/`, `utility/`, `denoise/`, `config/`)  
**Audit Date:** 2026-12-14  
**Mode:** Read-only code review + zero-dependency Python AST analysis + `unittest` baseline (no production code modified)

---

## 1. Executive Summary & Health Dashboard

### Test & Static Analysis Baseline

| Metric | Value | Notes |
| --- | --- | --- |
| `unittest` baseline (`.\.venv\Scripts\python.exe -m unittest discover -s tests`) | **347 passed, 3 failed, 2 errors** (352 total, 30.4s) | All 5 failures/errors are config/schema test drift (`test_config_schema.py`, `test_config_loader.py`, `test_multi_fov_models.py`) against updated `config/base/config.yaml` defaults (`K4` vs `J4`, `standardization.enabled=True`, `epochs=50` vs `100`, `train_config` missing in test fixture) |
| Core Python files analyzed | **48 files, 577 functions** | `main.py`, `models/*.py`, `utility/*.py`, `denoise/*.py` |
| Functions with Cyclomatic Complexity > 10 | **56** | Max `CC = 34` (`calculate_atomic_percentage_split_statistics`) |
| Public functions with > 6 parameters | **0** | `AGENTS.md` §5 parameter-packaging rule is respected on public APIs |
| Functions > 60 code lines | **43** | Max `167` code lines (`calculate_atomic_percentage_split_statistics`) |
| Cross-layer imports (`utility/` -> `models/`/`denoise/`) | **0** | Layer direction is clean |
| Internal import cycles | **1 real cycle** | `utility.config_schema` <-> `utility.config_loader` (plus `utility` package self-reference) |

### Findings Summary by Severity

| Severity | Count | Focus |
| --- | --- | --- |
| **P0 (Critical)** | **1** | Config layering silently drops `1homo.yaml` `film` overrides (`setdefault` after `base/config.yaml`) |
| **P1 (High)** | **27** | Correctness bugs, numerical edge cases, schema/runtime drift, silent fallbacks, train/inference parity gaps |
| **P2 (Maintainability)** | **18** | Unified contracts/interfaces, `SpectralDataBundle` stage contracts, import cycle, `CC > 10` & god-module decomposition |

### Positive Invariants Verified Intact
- **Data-leakage isolation (Stage 5 & Stage 6):** `time_standardized`, `total_flux_single_die_standardized` (`utility/flux_and_intensity.py`), `standardize.py` RMS (`split == "train"` & `tool == source_tool`), and `models/gp_flux.py` (`split == "train"`) fit strictly on training data.
- **1-Homogeneity (`Homo1D`):** `models/homo1d.py` preserves $f(c \cdot x) = c \cdot f(x)$ for $c > 0$ across all 4 physical/refinement blocks and hardware-only FiLM conditioning.
- **FiLM target isolation:** `models/film.py` has zero target-tool intensity/flux/time leakage, and scaled shortcuts properly bind regional energy bounds.
- **Denoising deep-copy isolation:** `denoise/orchestration.py` deep-copies `ary_intensity` into `ary_intensity_non_denoised` and `ary_intensity_denoised` before filtering.
- **Standardization inverse scaling (Stage 5 vs. Stage 10):** `main.py` applies `standardize_spectral_intensity` in Stage 5 and `inverse_standardize_spectral_intensity` in Stage 10 symmetrically.

---

## 2. P0 & P1 Findings (Correctness, Bugs & Scientific/ML Invariants)

### Subsystem A — Pipeline Orchestration & Config Layer

1. **[P0] Model-specific `film` overrides silently dropped by `setdefault` in config layering**
   - **Location:** [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L92-L104), [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L164-L211), [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L838-L851), [1homo.yaml](file:///d:/git/GGRD-SP/config/base/1homo.yaml#L56-L58)
   - **Root Cause:** `_load_layered_raw_config` loads `config/base/config.yaml` first—pre-populating all 11 `film` keys (`encode_relative_intensity: true`, `encode_flux: true`, etc.)—and then calls `merge_dedicated_model_config`, which uses `_merge_subdict_defaults` (`dest.setdefault(k, v)`). Because keys already exist in `raw_config["film"]`, `1homo.yaml` overrides (`encode_relative_intensity: false`, `encode_flux: false`) are silently ignored.
   - **Trigger:** Loading any `1homo` experiment with `use_film: true` leaks stoichiometry-coupled FiLM features and breaks 1-homogeneity.
   - **Fix:** Replace `setdefault`-based merging in `_load_layered_raw_config` with strict `_deep_merge_override` precedence: `base/config.yaml` -> `base stage YAMLs` -> `base/<model>.yaml` -> `experiment overlay`.

2. **[P1] Schema vs. model-YAML drift masked by `extra="allow"` (`TrainConfig`)**
   - **Location:** [config_schema.py](file:///d:/git/GGRD-SP/utility/config_schema.py#L1095-L1161), [trainer.py](file:///d:/git/GGRD-SP/models/trainer.py#L636-L658), [bo_search_space.py](file:///d:/git/GGRD-SP/models/bo_search_space.py#L299-L310)
   - **Root Cause:** `TrainConfig` sets `extra="allow"` and omits `min_learning_rate`, `multi_grid`, `aspp_rates`, and `activation` even though `trainer.py`, `bo_search_space.py`, and `config/base/*.yaml` actively use them. Typos in `train_config` pass validation silently.
   - **Fix:** Add these fields with explicit types/constraints to `TrainConfig`, regenerate `config/*.schema.json`, and tighten `extra="forbid"` on static YAML schemas.

3. **[P1] `PipelineConfig.to_dict()` strips explicit `null` YAML keys via `exclude_none=True`**
   - **Location:** [config_schema.py](file:///d:/git/GGRD-SP/utility/config_schema.py#L1369-L1375), [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L889-L891)
   - **Root Cause:** `to_dict()` calls `model_dump(by_alias=True, exclude_none=True)`, deleting keys explicitly declared as `null` in `config/base/config.yaml` (e.g., `splitting.seed`, `bayesian_opt.seed`, `noise_analysis.splits`).
   - **Fix:** Drop `exclude_none=True` in `to_dict()` so declared `null` keys remain `None`.

4. **[P1] `SpectralDataBundle.validate()` blind spots**
   - **Location:** [bundle.py](file:///d:/git/GGRD-SP/utility/bundle.py#L26-L46)
   - **Root Cause:** `len(self.df_meta) > self.ary_intensity.shape[0]` permits `len(df_meta) < shape[0]` silently; no checks for required columns, `spectrum_index` bounds/uniqueness, `np.isfinite` on intensity/energy, or ascending energy monotonicity.
   - **Fix:** Enforce `len(df_meta) == ary_intensity.shape[0]`, required columns, `np.isfinite`, `np.diff(ary_energy, axis=1) > 0`, and valid `spectrum_index` bounds.

5. **[P1] `bundle` vs. `bundle_model` metadata aliasing in `main.py` Stage 5**
   - **Location:** [main.py](file:///d:/git/GGRD-SP/main.py#L189-L203), [main.py](file:///d:/git/GGRD-SP/main.py#L271)
   - **Root Cause:** `standardize_spectral_intensity` records `intensity_standardization_rms = rms` on `df_meta`, which is then attached to un-standardized `bundle` (`ary_intensity_norm`) while `bundle_model` gets `df_meta.copy()`. Also `data_original = bundle` (`L271`) is unused.
   - **Fix:** Pass `df_meta.copy()` into `standardize_spectral_intensity` for `bundle_model` so `bundle.df_meta` stays un-standardized.

6. **[P1] Hardcoded fallback defaults in `config_loader.py` and `main.py` (`AGENTS.md` §6 violation)**
   - **Location:** [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L172), [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L463-L471), [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L590-L593), [config_loader.py](file:///d:/git/GGRD-SP/utility/config_loader.py#L626-L668), [main.py](file:///d:/git/GGRD-SP/main.py#L58), [main.py](file:///d:/git/GGRD-SP/main.py#L314)
   - **Root Cause:** Multiple `.get(..., default)` fallbacks (`"resnet"`, hardcoded region list, `GlobalConfig()` fallback) and a sync gap between `training["use_energy_input_channels"]` and `training["train_config"]["use_energy_input_channels"]` in `resolve_pipeline_config`.
   - **Fix:** Validate with `PipelineConfig` before resolution and remove hardcoded fallback literals.

---

### Subsystem B — Data Generation, Pairing, Splitting & Preprocessing

7. **[P1] Hardcoded `1e-4` clamp in `compute_die_total_flux` overrides `normalization.eps`**
   - **Location:** [flux_and_intensity.py](file:///d:/git/GGRD-SP/utility/flux_and_intensity.py#L503-L508), [normalization.py](file:///d:/git/GGRD-SP/utility/normalization.py#L103-L114)
   - **Root Cause:** When `total_flux_single_die` is already in `df_meta`, `compute_die_total_flux` returns `max(float(r.total_flux_single_die), 1e-4)`, silently overriding `eps` (default `1e-6`) and suppressing `_clamp_scales` warnings.
   - **Fix:** Remove the `1e-4` clamp in `compute_die_total_flux` so `_clamp_scales(..., eps, norm_mode)` is the single source of truth.

8. **[P1] Missing `eps > 0` / `isfinite` validation in `normalize_spectral_data`**
   - **Location:** [normalization.py](file:///d:/git/GGRD-SP/utility/normalization.py#L77)
   - **Root Cause:** `eps <= 0` or `NaN` is not rejected, causing division by `0.0` or `NaN` on near-zero spectra.
   - **Fix:** Add `if not np.isfinite(eps) or eps <= 0.0: raise ValueError(...)`.

9. **[P1] `NaN` in `spectrum_index` crashes `normalize_spectral_data` scale recording**
   - **Location:** [normalization.py](file:///d:/git/GGRD-SP/utility/normalization.py#L158-L160)
   - **Root Cause:** `df_meta["spectrum_index"].map(lambda si: ... int(si) ...)` raises `ValueError: cannot convert float NaN to integer` if any row has `NaN`/`pd.NA`.
   - **Fix:** Guard `pd.notna(si)` before `int(si)`.

10. **[P1] `_execute_random_split` forces >= 1 session into splits with `0.0` ratio**
    - **Location:** [splitting.py](file:///d:/git/GGRD-SP/utility/splitting.py#L499-L508)
    - **Root Cause:** `n_tr = max(1, ...)` and `n_eval = max(1, ...)` assign at least 1 session even when a split ratio is `0.0`.
    - **Fix:** Only clamp `max(1, ...)` when the corresponding ratio is `> 0.0`.

11. **[P1] `patching.py` edge cases: non-uniform spacing, even `n_total` shrinkage, and `w_size` mismatch**
    - **Location:** [patching.py](file:///d:/git/GGRD-SP/utility/patching.py#L70), [patching.py](file:///d:/git/GGRD-SP/utility/patching.py#L78-L83), [patching.py](file:///d:/git/GGRD-SP/utility/patching.py#L195-L203)
    - **Root Cause:** (a) `delta_e = mean(|diff(energy)|)` assumes uniform grids; (b) `force_odd_window=True` on even `n_total` when `window_size >= n_total` shrinks `window_size` to `n_total - 1`, emitting 2 windows instead of 1; (c) `reconstruct_from_patches` does not validate `w_size == patches_np.shape[1]`.
    - **Fix:** Validate `w_size == patches_np.shape[1]` in `reconstruct_from_patches` and warn on non-uniform `np.diff(energy)`.

---

### Subsystem C — Denoising & GP Flux Modeling

12. **[P0/P1] `IndexKernel` out-of-bounds crash when `die` is non-0-based or `>= num_dies`**
    - **Location:** [gp_flux.py](file:///d:/git/GGRD-SP/models/gp_flux.py#L134-L139), [gp_flux.py](file:///d:/git/GGRD-SP/models/gp_flux.py#L247)
    - **Root Cause:** `die_df["die_idx"] = die_df["die"].astype(int)` is passed directly to `IndexKernel(num_tasks=int(die_cfg.get("num_dies", 9)), ...)`. 1-based or sparse die IDs (`>= num_dies`) cause `IndexError`.
    - **Fix:** Validate `0 <= die_idx < num_dies` in `build_gp_flux_dataset` (or map unique dies to `0..K-1`).

13. **[P1] `DenoiseFourierConfig.cutoff_ev` is silently ignored**
    - **Location:** [config_schema.py](file:///d:/git/GGRD-SP/utility/config_schema.py#L621), [fourier.py](file:///d:/git/GGRD-SP/denoise/fourier.py#L57-L158)
    - **Root Cause:** `denoise_spectrum_fourier` computes `point_spacing` but never converts `cfg["cutoff_ev"]` into `cutoff_ratio`.
    - **Fix:** Convert `cutoff_ev` when set (`cutoff_ratio = (2.0 * point_spacing) / float(cfg["cutoff_ev"])`) and validate `0 < cutoff_ratio < 1`.

14. **[P1] Butterworth `(b, a)` `filtfilt` numerical instability & missing finiteness check**
    - **Location:** [fourier.py](file:///d:/git/GGRD-SP/denoise/fourier.py#L86-L109), [fourier.py](file:///d:/git/GGRD-SP/denoise/fourier.py#L143-L150)
    - **Root Cause:** High `filter_order` with extreme `cutoff_ratio` in `(b, a)` transfer-function form can produce unstable poles and `NaN`/`Inf` without any `np.isfinite` check.
    - **Fix:** Switch to `butter(..., output="sos")` + `scipy.signal.sosfiltfilt` and assert `np.isfinite(denoised_signal).all()`.

15. **[P1] `poisson_weight_floor` lacks `> 0` validation**
    - **Location:** [gp.py](file:///d:/git/GGRD-SP/denoise/gp.py#L141-L147), [config_schema.py](file:///d:/git/GGRD-SP/utility/config_schema.py#L686)
    - **Root Cause:** `poisson_weight_floor <= 0` produces zero/negative diagonal noise in `_ScaledHomoskedasticNoise`, causing Cholesky failure.
    - **Fix:** Add `gt=0.0` in `DenoiseGPConfig` and validate in `_resolve_gp_config`.

16. **[P1] `models/gp_flux.py` numerical stability, `SigmoidStepKernel` init, and silent `composition` fallback**
    - **Location:** [gp_flux.py](file:///d:/git/GGRD-SP/models/gp_flux.py#L56-L69), [gp_flux.py](file:///d:/git/GGRD-SP/models/gp_flux.py#L146-L150), [gp_flux.py](file:///d:/git/GGRD-SP/models/gp_flux.py#L271-L272), [gp_flux.py](file:///d:/git/GGRD-SP/models/gp_flux.py#L322-L337)
    - **Root Cause:** (a) `float32` ExactGP without `cholesky_jitter` or `torch.isfinite(loss)` guard; (b) `raw_steepness` stores `steepness` directly before `softplus`, so `0.01` initializes to `softplus(0.01) ≈ 0.698`; (c) unrecognized `composition` silently falls through to `k_time * k_die`.
    - **Fix:** Add `cholesky_jitter` + `isfinite` guards, initialize `raw_steepness` via inverse softplus, and raise `ValueError` on unknown `composition`.

17. **[P1] `denoise_batch_gp` runs sequential fallback only to discard its output and raise**
    - **Location:** [gp.py](file:///d:/git/GGRD-SP/denoise/gp.py#L606-L613)
    - **Root Cause:** On batched `RuntimeError`, `_analyse_sequential_gp` runs across all `B` spectra, then its valid return value is discarded and `RuntimeError` is raised.
    - **Fix:** Return the sequential result with `warnings.warn(...)` or remove the wasted fallback run.

18. **[P1] `DenoiseSavgolConfig.window_length_ev` lacks `> 0` guard and `boundary_mode` is unvalidated**
    - **Location:** [savgol.py](file:///d:/git/GGRD-SP/denoise/savgol.py#L17-L23), [savgol.py](file:///d:/git/GGRD-SP/denoise/savgol.py#L37-L60), [config_schema.py](file:///d:/git/GGRD-SP/utility/config_schema.py#L587)
    - **Fix:** Add `gt=0.0` to `window_length_ev` and validate `boundary_mode in _VALID_BOUNDARY_MODES`.

---

### Subsystem D — Neural Architectures, FiLM & Cost

19. **[P1] `FiLMGenerator.prepare_condition_tensor` misclassifies columnar batch `dict`s (`B >= 2`) as single records**
    - **Location:** [film.py](file:///d:/git/GGRD-SP/models/film.py#L224-L241), [film.py](file:///d:/git/GGRD-SP/models/film.py#L505-L530)
    - **Root Cause:** `n_samples` defaults to `1` for `dict` inputs; `_is_single_value_entry([0.1, 0.2])` returns `True` for flat lists, wrapping the batch dict as `[meta]` and crashing with shape `(1, B, ...)`.
    - **Fix:** Infer `n_samples` for `dict` inputs via `_has_matching_vector_batch` before falling back to single-record detection.

20. **[P1] `SpectralLoss.forward` crashes on `seq_len == 1` when `w_gradient > 0`**
    - **Location:** [cost.py](file:///d:/git/GGRD-SP/models/cost.py#L168-L173)
    - **Root Cause:** `torch.gradient(..., dim=-1)` requires `seq_len >= 2`.
    - **Fix:** Guard `if self.w_gradient > 0.0 and norm_pred.shape[-1] >= 2:`.

21. **[P1] `SpectralLoss.forward` skips `y_pred.shape == y_true.shape` check and ignores `self.eps` in `_normalize_pair`**
    - **Location:** [cost.py](file:///d:/git/GGRD-SP/models/cost.py#L65), [cost.py](file:///d:/git/GGRD-SP/models/cost.py#L90-L101), [cost.py](file:///d:/git/GGRD-SP/models/cost.py#L135-L136)
    - **Root Cause:** `(B, 1, 1)` vs `(B, 1, L)` silently broadcasts; `_normalize_pair` hardcodes `1e-12` instead of `self.eps`.
    - **Fix:** Assert `y_pred.shape == y_true.shape` and align `_normalize_pair` floor with `self.eps`.

22. **[P1] `ResNet1D` crashes in `forward()` when `num_layers < 2`**
    - **Location:** [resnet.py](file:///d:/git/GGRD-SP/models/resnet.py#L138), [resnet.py](file:///d:/git/GGRD-SP/models/resnet.py#L150-L160)
    - **Fix:** Validate `min_val=2` for `num_layers` in `ResNet1D.__init__`.

23. **[P1] Inconsistent `forward()` signature (`FPN1D`, `InceptionTime1D`, `TCN1D` reject `energy=`)**
    - **Location:** [fpn.py](file:///d:/git/GGRD-SP/models/fpn.py#L229-L234), [inception.py](file:///d:/git/GGRD-SP/models/inception.py#L221-L226), [tcn.py](file:///d:/git/GGRD-SP/models/tcn.py#L196-L201)
    - **Fix:** Accept `energy: torch.Tensor | None = None` across all 8 architectures.

24. **[P1] Inconsistent `use_film=True` with `cond=None` behavior (`Homo1D` raises, 7 models silently skip FiLM)**
    - **Location:** [homo1d.py](file:///d:/git/GGRD-SP/models/homo1d.py#L609-L615) vs. [layers.py](file:///d:/git/GGRD-SP/models/layers.py#L124-L129)
    - **Fix:** Enforce consistent `cond` validation in `BaseSpectralModel1D` when `use_film=True`.

---

### Subsystem E — Datasets, Training, BO, Inference, Evaluation & Quantification

25. **[P1] `clamp_non_negative` not forwarded to sliding-window validation in `trainer.py`**
    - **Location:** [trainer.py](file:///d:/git/GGRD-SP/models/trainer.py#L869), [trainer.py](file:///d:/git/GGRD-SP/models/trainer.py#L535)
    - **Root Cause:** `eval_cfg = {"device": device, "window_size": w_size, "stride": s_step}` omits `clamp_non_negative`, so `evaluate_sliding_window` always defaults to `True` even when config sets `False`.
    - **Fix:** Forward `"clamp_non_negative"` via `exec_cfg` into `eval_cfg`.

26. **[P1] `predict_sliding_window_spectrum` short-circuits `encode_energy` check on `film_gen`**
    - **Location:** [inference.py](file:///d:/git/GGRD-SP/models/inference.py#L55-L56)
    - **Root Cause:** `film_gen = getattr(model, "film_gen", None) or getattr(model, "shortcut_film_gen", None)` skips `shortcut_film_gen.encode_energy` whenever `model.film_gen` is truthy with `encode_energy=False`.
    - **Fix:** Check `any(bool(getattr(g, "encode_energy", False)) for g in (film_gen, shortcut_film_gen) if g is not None)`.

27. **[P1] Inconsistent fallback `region_index` mapping between dataset builders and inference**
    - **Location:** [dataset.py](file:///d:/git/GGRD-SP/models/dataset.py#L475-L479), [dataset.py](file:///d:/git/GGRD-SP/models/dataset.py#L599-L610), [inference.py](file:///d:/git/GGRD-SP/models/inference.py#L511-L516)
    - **Root Cause:** When `region_index` is absent, `create_regional_datasets`, `create_unified_dataset`, and `_filter_source_metadata` derive region indices from different row subsets.
    - **Fix:** Pass `region_index_mapping` from dataset construction into `prediction` config or require precomputed `region_index`.

28. **[P1] Silent drop of unsupported `search_space` keys & Ax `get_best_parameters()` mismatch**
    - **Location:** [bo_search_space.py](file:///d:/git/GGRD-SP/models/bo_search_space.py#L181-L183), [bayesian_opt.py](file:///d:/git/GGRD-SP/models/bayesian_opt.py#L188-L215), [bayesian_opt.py](file:///d:/git/GGRD-SP/models/bayesian_opt.py#L501-L511)
    - **Root Cause:** Inactive `search_space` keys are silently skipped; `_resolve_best_ax_result` uses Ax surrogate predictions (`use_model_predictions=True`) while `recorder` tracks observed `running_best_loss`; all-trial-failure returns `best_val_loss=inf` silently.
    - **Fix:** Warn on dropped keys, resolve best params from observed `trials_data` (or `use_model_predictions=False`), and raise when 0 trials complete.

29. **[P1] Shirley & Quantification edge cases (`shirley.py`, `quantification.py`)**
    - **Location:** [shirley.py](file:///d:/git/GGRD-SP/utility/shirley.py#L173-L184), [shirley.py](file:///d:/git/GGRD-SP/utility/shirley.py#L360-L377), [quantification.py](file:///d:/git/GGRD-SP/utility/quantification.py#L50-L71), [quantification.py](file:///d:/git/GGRD-SP/utility/quantification.py#L321), [quantification.py](file:///d:/git/GGRD-SP/utility/quantification.py#L339-L342)
    - **Issues:**
      1. `calculate_shirley_background` does not check `np.isfinite` on inputs and returns silently on non-convergence (`max_change >= tol`).
      2. `_resolve_direct_endpoints` silently clamps partially out-of-bounds `energy_endpoints` via `argmin`.
      3. `calculate_atomic_percentages` silently outputs `0.0%` when all net areas on a die are `<= 0` (biasing MAE) and crashes on non-integer `die` IDs (`int(row.die)`).
      4. `load_rsf_table` has an unreachable top-level `rsf_table` branch because `raw.get("quantification", {})` is always a `dict`.

---

## 3. P2 Findings (Architecture, Unified Contracts, Coupling & Complexity)

### 3.1 Import Cycle & Coupling
- **Cycle:** `utility.config_schema` <-> `utility.config_loader` (lazy cross-imports in both directions, plus duplicated `NO_SLIDING_WINDOW_MODEL_TYPES` / `NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES` constants).
  - **Target Architecture:** `utility/config_io.py` (constants + YAML I/O + deep merge) -> `utility/config_schema.py` (pure Pydantic models) -> `utility/config_loader.py` (`load_config` + `resolve_pipeline_config`).
- **Highest Fan-In Modules:** `utility.config_schema` (18), `models.film` (11), `models.layers` (11), `denoise.common` (6), `models.factory` (4), `utility.flux_and_intensity` (4).

### 3.2 Unified Interfaces & Contracts to Establish
1. **Stage-to-Stage Data Contract (`SpectralDataBundle`):**
   - Currently stages return a mix of `(ary_intensity, ary_energy, df_meta)`, `df_meta`, `(df_meta, mapping, splits)`, and `PreprocessOutput`, while `main.py` manually re-wraps `SpectralDataBundle` and `preprocess` mutates `config` in-place.
   - **Contract:** Standardize stage entrypoints on `(bundle: SpectralDataBundle, config: dict) -> SpectralDataBundle` (plus optional typed auxiliary result), and add stage-aware `bundle.validate(stage=...)` column/invariant checks.
2. **Unified Model Protocol (`BaseSpectralModel1D` + `models/factory.py`):**
   - Replace `NO_SLIDING_WINDOW_MODEL_TYPES` and `NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES` sets in `factory.py` with class attributes on `BaseSpectralModel1D`.
   - Unify `forward(self, x, cond=None, energy=None, shortcut_cond=None)` across all 8 models and remove 6 duplicate `get_l2_regularization()` overrides.
3. **Unified Denoiser Registry (`denoise/orchestration.py`):**
   - Replace 5 duplicated `if method == ...` dispatch blocks with a single `_METHOD_REGISTRY: dict[str, DenoiserSpec]` mapping method name to `(config_resolver, batch_runner)`. Also chunk `denoise_regional_spectra` by `gp.batch_size` when `method == "gp"`.
4. **Unified Regional vs. Unified Training/Inference Path:**
   - Merge duplicated bundle assembly in `models/orchestration.py` with `create_unified_dataset` (`models/dataset.py`), and unify `predict_sliding_window_spectrum` / `predict_sliding_window_tensor` in `models/inference.py`.

### 3.3 Top Complexity & God-Module Hotspots (`CC > 10` / > 60 Code Lines)

| File | Function / Method | CC | Code Lines | Decomposition Target |
| --- | --- | --- | --- | --- |
| `utility/quantification.py` | `calculate_atomic_percentage_split_statistics` | **34** | 167 | Split into session pairing, sample comparison, split/recipe aggregation |
| `models/dataset.py` | `SpectrumPatchDataset.concatenate` | **31** | 69 | Extract attribute-stacking and metadata-concatenation helpers |
| `utility/quantification.py` | `calculate_atomic_percentages` | **31** | 142 | Split into row filtering, per-spectrum Shirley/RSF, pivoting/normalization |
| `denoise/orchestration.py` | `compare_denoised_atomic_percentages` | **23** | 127 | Split into tool filtering, sample records, regional summary |
| `models/trainer.py` | `_extract_from_tensor_attrs` | **23** | 38 | Move dataset extraction into `models/training_eval.py` |
| `denoise/orchestration.py` | `_resolve_denoise_config` | **20** | 62 | Replace with `_METHOD_REGISTRY` lookup |
| `models/bayesian_opt.py` | `run_ax_search` | **20** | 126 | Extract trial loop and result finalization helpers |
| `models/trainer.py` | `_execute_training_epochs` | **20** | 87 | Extract epoch evaluation & early-stopping state tracker |
| `models/inference.py` | `predict_sliding_window_spectrum` | **19** | 94 | Unify with `predict_sliding_window_tensor` |
| `utility/pairing.py` | `_validate_pairing_config` | **19** | 60 | Split into per-field validators |
| `denoise/gp.py` | `_fit_and_summarize_batch_gp` | **18** | 109 | Split into input prep, optimization loop, summary extraction |
| `utility/quantification.py` | `load_rsf_table` | **18** | 40 | Simplify YAML/JSON dispatch |

- **Large files (> 600 lines) to split:** `utility/config_schema.py` (1290 lines -> `utility/schemas/`), `models/trainer.py` (1014 lines -> extract `models/training_eval.py`), `models/aspp_transformer.py` (850 lines), `utility/pseudo_measurement.py` (827 lines), `utility/config_loader.py` (774 lines -> extract `config_io.py` & `config_materials.py`), `models/inference.py` (721 lines), `models/bo_search_space.py` (647 lines), `denoise/orchestration.py` (636 lines), `models/bayesian_opt.py` (616 lines), `models/orchestration.py` (612 lines), `utility/quantification.py` (608 lines).
- **Dead code / unused symbols:** `utility/pairing.py:305` (`has_t7` unused parameter), `utility/evaluation.py:464-465` (`format_str`, `preferred_splits`), `main.py:271` (`data_original`), `denoise/orchestration.py:23,29,35,41` (unused single-spectrum imports), `denoise/{savgol,wavelet,fourier,gp}.py` (unused `import copy` / `_SNR_DEFINITIONS`).

---

## 4. Phased Refactor Roadmap

### Wave 1 — P0/P1 Correctness & Invariant Fixes (Backward-Compatible)
1. **Config Layering & Schema Sync:** Fix `merge_dedicated_model_config` precedence in `config_loader.py` (P0), add missing `TrainConfig` fields, remove `exclude_none=True` in `to_dict()`, and update the 5 drifted config unit tests.
2. **Bundle & Preprocessing Guards:** Tighten `SpectralDataBundle.validate()`, fix `bundle` vs. `bundle_model` `df_meta` aliasing in `main.py`, remove `1e-4` clamp in `compute_die_total_flux`, validate `eps` and `NaN` `spectrum_index` in `normalization.py`, and fix zero-ratio handling in `_execute_random_split`.
3. **Denoising & GP Flux Stability:** Convert `cutoff_ev` and switch to `sosfiltfilt` in `fourier.py`, validate `IndexKernel` die indices + `cholesky_jitter` + `raw_steepness` in `gp_flux.py`, fix `denoise_batch_gp` wasted fallback, and add `gt=0` / mode validations in `savgol.py` and `gp.py`.
4. **Models, Training, BO & Quantification Fixes:** Fix `FiLMGenerator.prepare_condition_tensor` columnar dict detection, `SpectralLoss` `seq_len == 1` & shape check, `ResNet1D` `num_layers >= 2`, `clamp_non_negative` forwarding in `trainer.py`, `shortcut_film_gen.encode_energy` check in `inference.py`, `bayesian_opt.py` observed-best resolution, and `shirley.py` / `quantification.py` edge-case guards.

### Wave 2 — Unified Contracts & Breaking the Import Cycle (Backward-Compatible)
1. Break `config_schema <-> config_loader` cycle by extracting `utility/config_io.py` and `utility/config_materials.py`.
2. Unify `BaseSpectralModel1D` capability flags and `forward(..., energy=None)` across all 8 architectures.
3. Introduce `_METHOD_REGISTRY` in `denoise/orchestration.py` and `gp.batch_size` chunking in `denoise_regional_spectra`.
4. Unify `predict_sliding_window_*` in `models/inference.py` and pass `region_index_mapping` consistently.

### Wave 3 — Complexity Reduction & God-Module Decomposition
1. Split `utility/config_schema.py` into `utility/schemas/*`.
2. Extract `models/training_eval.py` from `models/trainer.py`.
3. Decompose `utility/quantification.py` (`CC=34, 31`), `models/dataset.py` (`CC=31`), `models/bayesian_opt.py` (`CC=20`), and `denoise/gp.py` (`CC=18`) so all functions meet `CC <= 10`.
4. Remove dead locals, unused imports, and unused parameters.

### Optional Breaking Cleanups (Require Explicit Approval)
1. **Strict `SpectralDataBundle` Stage Signatures:** Change `pair_source_target_spectra`, `split_measurement_sessions`, `preprocess`, `normalize_spectral_data`, and `standardize_spectral_intensity` to accept and return `SpectralDataBundle` directly (eliminating `PreprocessOutput` and tuple unpacking in `main.py` and tests).
2. **Tighten `extra="forbid"` on Static Config Schemas:** Separate runtime-injected sub-dicts (`film_config`, `quantification_config`) from YAML schemas so unknown/typo keys in experiment YAMLs fail fast at `load_config()`.
3. **Zero-Signal Die Handling in `calculate_atomic_percentages`:** Return `NaN` (instead of `0.0%`) when total scaled area on a die is `<= 0` so failed predictions do not bias atomic-% MAE.
