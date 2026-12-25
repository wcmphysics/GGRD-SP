This pipeline stage is outdated!!!

## Pipeline Stages
Each stage has its own config section in `config/base/config.yaml` (overridden by `config/<experiment>.yaml`).

### 1. Data reading / generation 
Build `ary_intensity`, `ary_energy`, and `df_meta` as defined above.

### 2. Source–target pairing
- `source_tool`, `target_tool` come from `global`. `pairing.material` is `'all'` (pair within each material separately) or one material name.
- Measurements are matched **1-to-1** with `|Δt| <= time_threshold_hours` (default 12). `method`: `optimal` (Hungarian) or `greedy` (nearest-first). Source measurements without a match stay unpaired.
- Dies and regions inherit the pairing: source (die A, region B) <-> target (die A, region B).
- Adds to `df_meta`: `target_tool`, `target_measurement_id`, `target_spectrum_index`, `target_time`, `time_diff_hours`, `target_t7_code`.

### 3. Train/val/test splitting 
- Splits at the **measurement level**, so all dies and regions of a measurement share a split. This prevents spatial and temporal data leakage.
- Adds a `split` column: `train` | `val` | `test` | `none` (unpaired).
- Modes:
  - `random`: uses `train_ratio`, `val_ratio`, `test_ratio`, and `seed` to do splitting (default `None`).
  - Direct assignment: a dict `{train, val, test}` → lists of measurement IDs. Each ID must appear in exactly one group, and together the groups must cover all paired measurements.
  - `code_name`: a dict `{train, val, test}` → lists of leading `_`-delimited `measurement_id` code names. All paired code names must be covered; codes in 1 split get 100% assignment, while codes in 2+ splits are stratified-split using renormalized ratios.
  - `material`: a dict (`material_splits: {<material>: {train, val, test}}`) where each material specifies its own split ratios summing to `1.0` (omitted keys default to `0.0`). All paired materials must be covered, with at least one material having `train > 0` and at least one having `val > 0` or `test > 0`.
- Returns `session_splits` and `measurement_mapping` (source measurement ID -> target measurement ID).

### 4. Noise analysis & de-noising
- Methods:
  - `savgol`: Savitzky–Golay.
  - `wavelet`: SWT/DWT shrinkage.
  - `fourier`: DCT or zero-phase Butterworth `filtfilt`.
  - `gp`: exact GP with Matérn/RBF kernel and a homoscedastic or Poisson-scaled noise model.
- Adds to `df_meta`: `noise_analysis_index`, `gp_noise_sigma`, `gp_snr`, `gp_lengthscale`.
- Allow for applying de-noise to designated regions (default `Cl2p`, `Ti2p`) by `global.apply_denoise: true`. The de-noise can be limited to measurements in source, target, or both tools by `apply_to` (`both` | `source` | `target`). The un-denoised `ary_intensity` is kept by a deep copy.
- Reports atomic-percentage differences and regional MAE between raw and de-noised spectra.

### 5. Pre-processing
- **Physical metrics**:
  - All integration done by numpy trapezoidal integration over energy.
  - Per region: `total_flux_single_region`, `mean_intensity_single_region`.
  - Per die (added to `df_meta`): `total_flux_single_die` (sum of regional fluxes) and `mean_intensity_single_die` (mean over all regional points).
- **Categorical indices** (zero-based integers): `source_tool_index`, `target_tool_index`, `region_index`.
- **Standardization**: adds `time_standardized` and `total_flux_single_die_standardized`. The z-score mean and standard deviation are fitted **only on `train`** to avoid data leakage.
- **Normalization**: input and output: `ary_intensity`, `ary_energy`, `df_meta`; defensive clamping against near-zero scales using configurable `eps`. Normalization modes available:

  | Option | Each regional spectrum is divided by |
  |--------|--------------------------------------|
  | `by_total_flux_single_die` (default) | `total_flux_single_die` of its die/measurement |
  | `by_regional_max_intensity` | its own regional maximum intensity|
  | `by_regional_max_intensity_of_source` | the maximum intensity of the **paired source** regional spectrum (applied to both source and target; unpaired spectra are left unscaled) |
  | `by_mean_intensity_single_die` | `mean_intensity_single_die` of its die/measurement |
  | `no_normalization` | none (unscaled) |

- **Intensity RMS standardization** (`standardization.enabled`, default `false`, in `utility/standardize.py`): optional scale-only (no shift) standardization applied after normalization (`raw -> preprocess -> normalize -> standardize`). Fits a single scalar RMS strictly on `split == "train"` and `tool == source_tool` (clamped at `eps` with a `UserWarning`), divides both source and target spectra in `train`/`val`/`test` by RMS (leaving `split == "none"` untouched), and records `intensity_standardization_rms` in `df_meta` (`1.0` when disabled or unpaired). Stage 10 inverts the scaling on predictions using the recorded factor so Stages 11–13 run on the un-standardized normalized scale.

### 6. Die-flux GP modeling
- Exact GP (GPyTorch) of die flux over time, capturing drift, aging, and maintenance jumps.
- The kernel combines three parts:
  - **Temporal**: RBF or Matérn.
  - **`SigmoidStepKernel`:** $k(t_1,t_2)=\sigma_{jump}^2\,\sigma(s(t_1-t_0))\,\sigma(s(t_2-t_0))$, with learnable `t0` and `s`.
  - **Die index**: a categorical covariance across dies.
- Reports MAE and `mape_{train,val,test}_percentage` per tool.

### 7. Datasets & sliding window
- Two first-class layouts:
  - **Regional**: one `dataset_train`/`dataset_val`/`dataset_test` bundle per region. Train a model for each region indepedently.
  - **Unified**: all regions in one dataset. Train a model for all regions together.
- **Sliding window** (`global.use_sliding_window`, available to every model):
  - Window and stride can be given in eV (defaults 6.0 / 2.0) or in points.
  - Right-edge anchoring gives 100% coverage with no padding.
  - Each source patch maps to a target patch of the same length W.
  - Full spectra are rebuilt by averaging the overlapping patch predictions.
  - Validation cost and early stopping use the **reconstructed full spectrum**.
  - Window and stride can be tuned by Bayesian optimization.
  - When using the unified layout, sliding window size is fixed across all regions (configured via `dataset.unified_window_size_ev` and `dataset.unified_window_stride_ev`). In regional layout, each region uses its own window configuration. 

### 8. Cost function
- The total cost is a weighted mean over regions (equal weights by default).
- Per-region cost is the weighted sum of:

  | Term | Default weight |
  |------|----------------|
  | MSE of `I_pred/max(I_target)` vs `I_target/max(I_target)` (turn the division off with `normalized_by_target_max`) | — |
  | Cosine distance `1 − cos(I_pred, I_target)` | 0 |
  | MSE of central-difference gradients | 0 |
  | L2 on model parameters (`cost.l2_weight`) | 0 |

- Works on both patch tensors and full regional spectra.
- Possible devision by tiny number when `normalized_by_target_max` is on is guarded and will raise warning of hitting the guard.

### 9. Models, FiLM & training
- Orchestration: build the model → define the Ax/BoTorch search → train with an LR scheduler (`ReduceLROnPlateau` or `CosineAnnealingLR`) and early stopping. Returns the best model.
- Models (`global.model_type`):

  | Key | Architecture |
  |-----|--------------|
  | `resnet` | `num_layers` conv layers (default 3) + shortcut; reflection padding keeps the length; kernel size and stride are tunable; supports `film_shortcut: true` |
  | `resnet_1homo` | Bias-free, BatchNorm-free strictly 1-homogeneous 1-D ResNet with multiplicative-only FiLM |
  | `unet` | `y = x + UNet(x)` when `shortcut: true` (default) or `y = UNet(x)` when `shortcut: false`, depth 3 by default |
  | `unet_1homo` | Bias-free, BatchNorm-free strictly 1-homogeneous 1-D UNet |
  | `aspp` | 1-D ASPP (parallel dilated convolutions) |
  | `aspp_1homo` | Bias-free, BatchNorm-free strictly 1-homogeneous 1-D ASPP |
  | `aspp_with_transformer` | Multi-FOV ASPP backbone with RoPE transformer cross-FOV fusion (requires energy input; no sliding window) |
  | `inception_time` | Multi-scale 1-D InceptionTime residual blocks |
  | `tcn` | Temporal Convolutional Network with dilated causal/padded blocks (no early energy input channels) |
  | `fpn` | 1-D Feature Pyramid Network with multi-scale fusion head |
  | `1homo` | Strictly 1-homogeneous physical operator (energy warp, physical-eV resolution stencil, smooth IERF gain + inelastic tail, optional bias-free micro-CNN/UNet) |

- **Stage 9B (`second_stage`)**: optional residual correction model trained on top of Stage 9 predictions (`models/residual_stage.py`) with isolated nested `film_config` and `quantification` configs.
- **FiLM** (`train_config.use_film`): `h' = γ(c)·h + β(c)`.
  - The condition `c` contains: scalar categorical indices (`die_index`, `source_tool_index`, `target_tool_index`, `region_index`) and `element_bitmask`, `time_standardized`, standardized source die flux, relative intensity, and energy bounds / `energy_scale_ev`. None of these may leak target information.
  - Energy bounds: conv blocks encode the window bounds when sliding window is on and the regional bounds when it's off. The scaled-shortcut FiLM always encodes the regional energy bounds of the fed spectrum, remaining fixed across moving sliding windows.
- **Search space (`bayesian_opt.search_space`):** each `config/base/<model>.yaml` lists all searchable parameters as candidate lists (`[val]` = fixed override, `[v1, v2, ...]` = searched via Ax discrete `ChoiceParameter`, supporting scalars and list-of-lists; omitted parameters use `train_config`). Per-trial results are written after every trial to timestamped JSON/CSV files in `bayesian_opt.output_directory` (`output/`).

### 10. Prediction
- Predicts target spectra for train, val, and test. Sliding-window models predict per patch (conditioned on patch energy bounds) and then reconstruct the full spectrum.
- `clamp_non_negative: true` clamps predictions at 0 to ensure non-negativity of a spectrum.
- Returns `SpectralDataBundle(ary_intensity_pred, ary_energy_pred, df_meta_pred)`, keeping the energy grids and source metadata (unpacks identically as a `NamedTuple`).

### 11. Evaluation
- Computed per sample and aggregated per region:
  - normalized MSE;
  - raw RMSE;
  - `peak_error_percentage`: error in peak intensity of the predicted spectrum relative to the peak intensity of the target spectrum.  
  - `chebyshev_error_peak_normalized_percentage`: largest point-wise relative error (Chebyshev / L-infinity norm normalized by target maximum intensity).
- Prints side-by-side train/test tables.

### 12. Quantification
- Steps for calculate atomic percentage:
  1. Iterative Shirley background removal. Endpoint options are `minima`, `edge`, or `direct`, averaged over an eV window with mirror padding; iteration stops at `max_iter` or `tol`. The option `direct` is a special '2-side directional search' for some XPS tool types.
  2. Trapezoidal net area.
  3. Divide by the RSF, taken **only** from `quantification.rsf_table`.
  4. Normalize to 100% per measurement and die.
- Reports MAE and base MAE across `source_atomic_percentage`, `target_atomic_percentage`, and `predicted_atomic_percentage`, per split and element.

### 13. Visualization
Controlled by the declarative `visualization/registry.py` (`PlotSpec`) and `visualization/dispatcher.py` (`dispatch_visualizations`) with single-source `PlotTogglesConfig` (`extra="forbid"`, 23 toggles in `config/base/config.yaml:visualization.plots`). Both `visualization.show_plots` and every per-plot toggle support 3 states: `True` (save + display), `False` (skip), and `"save_only"` (save + immediately close figure):
- GP flux timeline with maintenance steps
- Pairing timeline
- Flux and mean intensity vs. time
- Shirley overlays
- Noise decomposition and SNR
- GP convergence
- Raw vs. de-noised overlay (solid black vs. dashed dark pink)
- De-noising atomic-% MAE box plots
- Loss histories
- Prediction vs. target overlays
- Intensity distributions
- Atomic-% distributions and MAE plots
- Sliding-window decomposition and reconstruction

---