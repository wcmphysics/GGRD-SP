# Inference Guide: Cross-Tool Spectral Transfer on New Datasets

This guide details how to use a trained model (after pipeline Stage 12) to transfer a newly collected dataset (`df_meta_new`, `ary_intensity_new`, `ary_energy_new`) from a source tool to a target tool.

---

## 1. Prerequisites and Setup

Ensure that:
1. The model training pipeline has completed through Stage 9 (or Stage 12), yielding a `TrainingResult` object with trained models in `training_results.models`.
2. The pipeline configuration dictionary `config` (as loaded by `utility.load_config("config/pmg_pmg_e.yaml")` or `utility.load_config("config/base/config.yaml")`) is available.
3. The new dataset is wrapped in `utility.SpectralDataBundle(ary_intensity_new, ary_energy_new, df_meta_new)`:
   - `ary_intensity_new`: 2D array of shape `(N_rows, N_points)`.
   - `ary_energy_new`: 2D array of shape `(N_rows, N_points)` in eV ascending.
   - `df_meta_new`: DataFrame with one row per regional spectrum, containing `tool`, `measurement_id`, `die`, and `region`.

---

## 2. Preprocessing and Normalization (Stage 5 Consistency)

Inference inputs must undergo preprocessing and normalization consistent with the training stage.

```python
import numpy as np
import utility
import models

# 1. Align spectrum indexing, assign split, and build SpectralDataBundle
df_meta_new = df_meta_new.copy()
df_meta_new["spectrum_index"] = np.arange(len(df_meta_new))
df_meta_new["split"] = "test"
raw_bundle = utility.SpectralDataBundle(
    ary_intensity_new, ary_energy_new, df_meta_new
)
preprocess_cfg = {**config, "fit_split": "test"}

# 2. Compute regional/die physical metrics and encoding_spec
prep_res = utility.preprocess(raw_bundle, config=preprocess_cfg)

# 3. Apply normalization
norm_mode = config.get("normalization", {}).get("normalization_mode")
eps = float(config.get("normalization", {}).get("eps", 1e-6))

if norm_mode == "by_regional_max_intensity_of_source":
    # Standalone source spectra without targets: scale each spectrum by its max
    raw_scales = np.max(np.abs(raw_bundle.ary_intensity), axis=1, keepdims=True)
    scales = np.where(raw_scales < eps, eps, raw_scales)
    df_meta_norm = prep_res.bundle.df_meta.copy()
    df_meta_norm["normalization_scale"] = scales.ravel()
    norm_bundle = utility.SpectralDataBundle(
        raw_bundle.ary_intensity / scales,
        raw_bundle.ary_energy.copy(),
        df_meta_norm,
    )
else:
    norm_res = utility.normalize_spectral_data(
        prep_res.bundle, config["normalization"]
    )
    norm_bundle = norm_res.bundle
```

---

## 3. Running Prediction (`models.predict_spectra`)

Configure and invoke `predict_spectra` from `models.inference`, passing `norm_bundle` (`SpectralDataBundle`) and `prep_res.encoding_spec`:

```python
prediction_config = {
    **config.get("prediction", {}),
    "source_tool": config["global"]["source_tool"],
    "target_tool": config["global"]["target_tool"],
    "use_sliding_window": config["global"].get("use_sliding_window", False),
    "window_size_ev": config["dataset"].get("window_size_ev", 6.0),
    "sliding_stride_ev": config["dataset"].get("sliding_stride_ev", 2.0),
    "clamp_non_negative": True,
}
# Note: trained TrainedModelEntry values carry exact window_size/stride points.

# Returns SpectralDataBundle(ary_intensity_pred, ary_energy_pred, df_meta_pred)
pred_bundle = models.predict_spectra(
    models=training_results.models,
    data=norm_bundle,
    config=prediction_config,
    encoding_spec=prep_res.encoding_spec,
)
```

---

## 4. Recovering Physical Intensities (Inversion)

`pred_bundle.ary_intensity` is produced in the model scale. If `standardization.enabled` is `true`, invert RMS scaling first with `utility.inverse_standardize_spectral_intensity(pred_bundle)`. To restore physical intensity scales:

### Mode: `by_regional_max_intensity_of_source`
```python
source_max = np.max(ary_intensity_new, axis=1, keepdims=True)
ary_intensity_pred_raw = pred_bundle.ary_intensity * source_max
```

### Mode: `by_total_flux_single_die`
```python
die_flux = pred_bundle.df_meta["total_flux_single_die"].to_numpy()[:, None]
ary_intensity_pred_raw = pred_bundle.ary_intensity * die_flux
```

---

## 5. Downstream Quantification (Stage 12)

Quantify the transferred spectra into per-die atomic concentration percentages using Shirley background subtraction and RSF sensitivity factors:

```python
df_per_die_pred, df_summary_pred = utility.calculate_atomic_percentages(
    pred_bundle,
    config=config["quantification"],
)
```
