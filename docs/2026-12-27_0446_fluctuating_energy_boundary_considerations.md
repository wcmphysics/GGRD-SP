# Fluctuating Binding-Energy Boundary Considerations (Fixed `delta_e_ev` Pipeline)

**Date:** 2026-12-27 04:46 (+08:00)  
**Baseline:** Post fixed-`delta_e_ev` implementation (`43f01c0`..`f610f9e`)  
**Scope:** Revising the earlier `< 1 eV` fluctuating-boundary analysis against the current GGRD-SP codebase.

---

## 1. Context & Physical Regimes

The current pipeline uses a fixed binding-energy step (`delta_e_ev`, e.g. `0.10` eV in `config/data_generation.yaml`) while assuming **constant `[e_min, e_max]` boundaries per `(recipe, region)`**.

When individual measurements within the same `(recipe, region)` experience `< 1 eV` boundary fluctuation, there are two distinct sub-cases:

- **Sub-case 1 — Rigid window translation (constant `n_points` and `delta_e_ev`):** The span `e_end - e_start` and point count `n_points` stay identical across measurements, while `[e_start, e_end]` translates rigidly by `< 1 eV` (up to ~10 grid indices at `delta_e_ev = 0.10` eV).
- **Sub-case 2 — Span jitter (slightly varying `n_points`):** Both `[e_start, e_end]` and `e_end - e_start` fluctuate slightly so paired source and target scans (`n_src`, `n_tgt`) can differ by ±1–10 points even within the same `(recipe, region)`.

---

## 2. What Already Works Unchanged in the Current Codebase

No container, batching, or core single-spectrum kernel redesign is required:

1. **2D NaN-Padded Container (`schemas/bundle.py`):**  
   `SpectralDataBundle` already stores a per-row 2D `ary_energy` array of shape `(N_rows, L_max)` right-padded with `NaN` beyond each row's strict integer `df_meta["n_points"]`. `_validate_ragged_arrays` checks per-row finite prefixes, trailing `NaN` suffixes, and strictly ascending energies (`np.diff(e_ord, axis=1) > 0`) without assuming a shared regional `[e_start, e_end]`.

2. **Stage 4 Noise Analysis & Batched GP Denoising (`denoise/orchestration.py`, `denoise/gp.py`):**  
   `_build_length_grouped_chunks` groups rows by per-row `n_points` via `resolve_row_valid_lengths`. Inside `_build_batched_gp_model` (`denoise/gp.py:456-470`), each spectrum is centered independently via `energies_arr - energies_arr.mean(axis=1, keepdims=True)` with per-row `point_spacing` and `energy_range`.

3. **Stages 5–6 Flux, Normalization, Standardization & GP Die-Flux (`utility/flux_and_intensity.py`, `utility/normalization.py`, `utility/standardize.py`, `models/gp_flux.py`):**  
   `trapezoid_integral` integrates against each row's own `ary_energy`; intensity normalization and Z-score standardization are independent of the energy origin.

4. **Stage 6b Diagnostics (`utility/energy_shift.py`, `diagnostics/intensity_ratio.py`, `visualization/diagnostic_helpers.py`):**  
   - Sub-grid SavGol peak estimation uses each row's own `ary_energy`.
   - 2D batched Shirley solves (`calculate_shirley_backgrounds_batch` in `utility/shirley.py:576-625`) operate on each row's own `e_work`.
   - `mean_anchor_normalized_curve` and `draw_spectral_overlay_column` (`visualization/diagnostic_helpers.py:135-182`) already check `e_row.shape != e_grid.shape or not np.allclose(e_row, e_grid)` and align curves onto a common grid via `np.interp`.

5. **Patch Widths, Length-Bucketed Datasets & CPU Tensor Caches (`utility/patching.py`, `models/dataset.py`, `models/epoch_runner.py`, `models/sw_eval.py`):**  
   `calculate_window_points` depends only on `delta_e`, not `e_start`. `MultiLengthSpectrumPairDataset`, `LengthBucketBatchSampler`, and the pre-packed CPU tensor caches (`"multi_pair"` and `"multi_sw_val"`) group strictly by `n_points` (`L_k`). Fixed-length Patch MLPs (`mlp`, `mlp_1homo`) and variable-length models retain 100% dense vectorized execution.

6. **Stage 13 Shirley Quantification (`utility/quantification.py`):**  
   `_compute_batch_areas_by_region` groups by `(region, n_points)` and integrates predicted spectra on `(I_pred, E_source)` and target spectra on `(I_target, E_target)` independently, avoiding extrapolation of raw data.

---

## 3. Five Concrete Code Touchpoints Required

### Touchpoint 1 (Critical) — Paired Target Interpolation & Overlap Masking in Stages 7 & 11
- **Files:** `models/dataset.py`, `models/cost.py`, `models/epoch_runner.py`, `models/sw_eval.py`
- **Current gap:** `_build_bucketed_pair_dataset` (`models/dataset.py`) serves both Stage 7/9 (`_build_split_dataset_bundle`) and Stage 11 residual training (`build_pair_datasets_for_split_column`). It currently slices:
  - `x_intensity[x_rows, :seq_len]`
  - `y_intensity[y_rows, :seq_len]`
  - `energy=x_energy[x_rows, :seq_len]` (discarding `y_energy`)
  
  Because `E_target` is unknown at inference time (`models/inference.py` outputs predictions on `E_source`), index-`j` pairing under `< 1 eV` boundary fluctuation injects up to `1 eV` of unobservable horizontal shift noise (comparable to the physical cross-tool shift of ~0.2–0.9 eV), smearing predicted peaks. Under Sub-case 2 (`n_src != n_tgt`), raw index slicing fails outright or truncates misaligned points.
- **Required change:**
  1. Keep native per-measurement `ary_energy` untouched inside `SpectralDataBundle` (no raw-data extrapolation in Stages 1–6 or Stage 13).
  2. In `_build_bucketed_pair_dataset`, when `e_src` and `e_tgt` differ (shape mismatch or `not np.allclose(e_src, e_tgt)`), interpolate `y_tgt` onto `e_src` and attach a boolean `overlap_mask = (e_src >= e_tgt[0]) & (e_src <= e_tgt[-1])` of shape `(N, 1, L_src)`.
  3. Slice `overlap_mask` alongside `(x, y, energy)` inside `SpectrumPatchDataset` windows and pre-packed tensor caches (`single_pair`, `multi_pair`, `sw_patch`, `single_sw_val`, `multi_sw_val`).
  4. Update `SpectralLoss` (`models/cost.py`) so target-max normalization (`_normalize_pair`), MSE, cosine shape distance, and central-difference gradient loss (using `mask[..., :-1] & mask[..., 1:]` for adjacent differences) evaluate strictly where `overlap_mask == True`.

### Touchpoint 2 (Critical) — Stage 12 Pointwise Evaluation Alignment
- **File:** `utility/evaluation.py`
- **Current gap:** `_compute_region_metrics_batch` (`utility/evaluation.py:310-335`) receives only `ary_intensity_orig` and `ary_intensity_pred`, determines `n_pts_vec` from target finiteness alone, and subtracts `y_pred - y_true` at raw index `j`.
- **Required change:** Pass both `orig_bundle.ary_energy` and `pred_bundle.ary_energy` into `_compute_region_metrics_batch`. Whenever `E_target != E_pred` (`E_pred == E_source`), interpolate `y_true` onto `E_pred` and compute `MSE`, `MSE_normalized_by_target`, `rmse`, `peak_error_percentage`, and `chebyshev_error_peak_normalized_percentage` strictly over the boolean overlap mask `(E_pred >= E_target[0]) & (E_pred <= E_target[-1])`.

### Touchpoint 3 (Important) — Energy-Position Conditioning for `BasisMLP` vs. Other Families
- **Files:** `models/mlp.py`, `models/film.py`, `config/basis_mlp.yaml`, `config/basis_mlp_1homo.yaml`
- **Architecture comparison once `y_target` is aligned onto `E_source`:**
  - **CNNs & Patch MLPs (`resnet*`, `unet*`, `aspp*`, `tcn`, `fpn`, `inception_time`, `mlp*`):** Translation-equivariant or local-patch models see aligned `(x, y)` pairs with zero relative grid offset; optional `encode_energy: true` or `use_energy_input_channels: true` can provide absolute eV context.
  - **`aspp_with_transformer`:** Consumes per-row `energy` directly in RoPE/macro positional encodings.
  - **Full-region `basis_mlp` / `basis_mlp_1homo` (`BasisMLP1D` in `models/mlp.py`):** Orthonormal Type-II DCT basis functions remain numerically exact (condition number `1.0`, no periodic FFT Gibbs ringing), but depend on **grid index** $n \in [0, L-1]$ rather than absolute eV. A `< 1 eV` window translation therefore changes the DCT coefficients representing the same physical peak.
- **Current wiring:** `SpectrumPairDataset.energy_bounds` (`[e_start, e_end]`) is already plumbed into `FiLMGenerator` (`encode_energy: true` in `models/film.py`, `models/dataset.py`, `models/epoch_runner.py`, `models/inference.py`). Importantly, `encode_energy: true` is intensity-independent and **preserves strict 1-homogeneity** (`_validate_mlp_1homo_config` only forbids `encode_flux` and `encode_relative_intensity`).
- **Required change / config guidance:** When boundaries fluctuate, lock `use_film: true` and `encode_energy: true` (removing `use_film: false` from Bayesian optimization search spaces in `config/basis_mlp.yaml` and `config/basis_mlp_1homo.yaml`) so `BasisMLP` always observes the exact `[e_start, e_end]` interval.

### Touchpoint 4 (Important) — Stage 14 Visualization Alignment & Length-Guard Relaxation
- **Files:** `visualization/plot_prediction_comparison.py`, `visualization/plot_regional_distribution.py`, `visualization/plot_split_distribution.py`
- **Current gaps:**
  - `plot_prediction_comparison.py`: `_render_comparison_panel` (right-axis `Abs Error (%)`) and `_render_comparison_residual` subtract `ary_i_orig[i_t, :n_t] - ary_i_pred[i_p, :n_p]` at raw index `j`. Under `E_target != E_pred`, sharp peaks produce large bipolar derivative-like error spikes; under Sub-case 2 (`n_t != n_p`), both functions now raise `ValueError`.
  - `plot_regional_distribution.py`: `_compute_regional_distribution_statistics` stacks raw index-`j` slices onto the first triplet's `ary_e_orig` (smearing ±1σ bands horizontally under Sub-case 1 and raising `ValueError` under Sub-case 2).
  - `plot_split_distribution.py`: `_render_split_region_row` stacks curves by raw index `j` onto the first source/target energy grid (same smearing and `ValueError` under Sub-case 2).
- **Required change:** Align curves via `np.interp` onto the common overlapping energy interval `[max(e_starts), min(e_ends)]` (following the existing pattern in `visualization/diagnostic_helpers.py:135-182`), replacing the strict identical-length guards with overlap-grid validation (failing fast if the overlap interval is empty or degenerate).

### Touchpoint 5 (Minor) — Synthetic Simulation Hook & Direct Shirley Endpoints
- **Files:** `schemas/data.py`, `utility/pseudo_measurement.py`, `utility/shirley.py`
- **Details:**
  - Add an optional `boundary_jitter_ev: float = 0.0` parameter to `DataGenerationConfig` / `generate_pseudo_measurements` to enable deterministic regression tests for both Sub-case 1 and Sub-case 2.
  - Default Shirley `strategy: "minima"` adapts cleanly to translated windows; when `strategy: "direct"` is used, configured `energy_endpoints` must maintain at least a `boundary_jitter_ev` margin inside nominal `[e_min, e_max]` bounds to avoid clamping warnings (`utility/shirley.py:194-201`).

---

## 4. Summary Checklist

| Pipeline Stage | Module(s) | Status Today | Action for Fluctuating `[e_start, e_end]` |
|----------------|-----------|--------------|-------------------------------------------|
| Data container | `schemas/bundle.py` | Ready | None (per-row `ary_energy` + `n_points` already supported). |
| Stage 4 Denoise / GP | `denoise/orchestration.py`, `denoise/gp.py` | Ready | None (length-grouped; per-row centering & spacing). |
| Stages 5–6 Flux / Norm / Std / GP Flux | `utility/flux_and_intensity.py`, `utility/normalization.py`, `utility/standardize.py`, `models/gp_flux.py` | Ready | None. |
| Stage 6b Diagnostics | `utility/energy_shift.py`, `diagnostics/intensity_ratio.py`, `visualization/diagnostic_helpers.py` | Ready | None (`np.interp` alignment already present in overlay helpers). |
| Patching & Tensor Caches | `utility/patching.py`, `models/dataset.py`, `models/epoch_runner.py`, `models/sw_eval.py` | Bucket-ready | Propagate boolean `overlap_mask` alongside `(x, y, energy)`. |
| Stages 7 & 11 Pairing & Loss | `models/dataset.py`, `models/cost.py` | Index-aligned | Interpolate `y_target` onto `E_source`; mask loss strictly to overlap. |
| Stage 9 Model Conditioning | `models/mlp.py`, `models/film.py`, `config/basis_mlp*.yaml` | Wired | Enforce `use_film: true` + `encode_energy: true` for `basis_mlp*`. |
| Stage 12 Metrics | `utility/evaluation.py` | Index-aligned | Pass `ary_energy`; interpolate `y_true` onto `E_pred`; mask metrics. |
| Stage 13 Quantification | `utility/quantification.py`, `utility/shirley.py` | Ready (minima) | Keep `>= boundary_jitter_ev` margin if using `strategy: "direct"`. |
| Stage 14 Plots | `plot_prediction_comparison.py`, `plot_regional_distribution.py`, `plot_split_distribution.py` | Strict length guard / index-aligned | Align via `np.interp` onto common overlap grid `[max(e_starts), min(e_ends)]`. |
| Synthetic Regression Hook | `schemas/data.py`, `utility/pseudo_measurement.py` | Fixed bounds | Optional `boundary_jitter_ev` for testing Sub-cases 1 & 2. |
