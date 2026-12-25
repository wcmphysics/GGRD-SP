# Intensity Ratio Diagnostics — FAQ

Answers regarding the implementation of the intensity-ratio diagnostic metrics and plots in `diagnostics/intensity_ratio.py` and `visualization/plot_intensity_ratio.py`.

---

## 1. How is the double ratio defined?

For a paired `(source, target)` spectrum of region $r$ on the same `(measurement_id, die)` and an anchor region $a$ (default `"O1s"`, or the first sorted region if `"O1s"` is absent), we first normalize each tool's signal by its own anchor signal, then divide target by source (`diagnostics/intensity_ratio.py`):

$$R_r = \frac{I_{\text{target}, r} / I_{\text{target}, a}}{I_{\text{source}, r} / I_{\text{source}, a}}$$

- **`R_r = 1.0`**: the target-to-source scaling for region $r$ matches the anchor region $a$.
- **`R_r > 1.0`** (or `< 1.0`): region $r$ is stronger (or weaker) on the target tool relative to the anchor than on the source tool.
- We also compute $\log(R_r)$ (`log_peak_double_ratio` / `log_area_double_ratio`) so that `0.5×` and `2.0×` deviations are symmetric (`-ln 2` vs `+ln 2`) for modeling and excursion detection.
- Any division with a denominator `<= eps` (`1e-12`) returns `NaN`.

---

## 2. What are the two double ratios mentioned?

They are the exact same formula $R_r$, computed with two different definitions of regional intensity $I$:

1. **Peak-height double ratio (`peak_double_ratio`)**: uses `max(intensity)` for each regional spectrum (fast, but sensitive to continuum baseline shifts on weak peaks).
2. **Shirley background-subtracted area double ratio (`area_double_ratio`)**: uses active `df_meta["area"]` when precomputed by the pipeline (or computes 2D vectorized Shirley via `calculate_shirley_backgrounds_batch` using unified `config["quantification"]` when called standalone — no separate `shirley_config`).

Switch between them via `metric: "peak"` (default) or `metric: "area"`.

---

## 3. How is the excursion determined in the current code?

In `_flag_excursion_rows` (`diagnostics/intensity_ratio.py`):

1. **Explicit window (if configured):** if `excursion_window: [start, end]` is provided, every row with `start <= time <= end` is flagged `is_excursion = True`.
2. **Automatic MAD outlier detection (default):** on the `target_region` rows (default `"C1s"` if present, else `example_region`), it computes the median and scaled Median Absolute Deviation (MAD) of $\log(R_r)$:

   $$\sigma_{\text{MAD}} = 1.4826 \cdot \text{median}\!\left(\lvert x - \text{median}(x) \rvert\right)$$

   Any row where $\lvert x - \text{median}(x) \rvert > \text{excursion\_mad\_threshold} \cdot \sigma_{\text{MAD}}$ (default threshold `3.0`) is flagged, and that flag is propagated to all regions sharing the same `measurement_id` (or `time`).
   - If there are `< 4` finite points or $\sigma_{\text{MAD}} \le 10^{-12}$, nothing is flagged (`False`).
   - In `plot_ratio_spectral_overlay`, if there are no excursion rows (or all rows are excursion), it automatically falls back to comparing the **bottom 20%** vs. **top 20%** of $R_r$.

---

## 4. What is the "variance explained" in `plot_ratio_variance_decomposition`, and what do the values mean?

It measures **how much of the variation in $\log(R_r)$** (for `target_region`) can be predicted from the available metadata using K-fold cross-validated `Ridge` regression (default `n_splits = 5`, `alpha = 1.0`):

$$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

What each element in `plot_ratio_variance_decomposition` (`visualization/plot_intensity_ratio.py`) means:

- **6 cumulative x-axis bars** (each bar includes all previous feature groups):
  1. `smooth(time)` — cubic spline of calendar date
  2. `+ t7_code & reuse` — one-hot `t7_code` + chronological `t7_reuse_count`
  3. `+ die` — one-hot die index
  4. `+ signed Δt` — `target_time - source_time` (hours)
  5. `+ (X, Y) & offset` — `source_die_x`, `source_die_y`, `delta_die_x`, `delta_die_y`, `inter_tool_spot_distance`
  6. `+ source ratios` — source anchor-normalized intensities of the other regions
- **Bar color**: blue = feature group was present and had variance; gray = missing or constant (skipped).
- **Top label (`r2`)**: cumulative cross-validated $R^2$ up to that step.
  - `1.0` = perfectly predictable from those features.
  - `0.0` = no better than predicting the constant mean.
  - `< 0.0` = worse than predicting the mean (overfitting noisy/irrelevant features).
- **Bottom label (`Δ`)**: incremental change in $R^2$ when adding that group (`r2_step - r2_prev`). A large positive `Δ` means that group explains real new variance; near `0` or negative means it adds little or only noise.
- **`Unexplained residual ≈ (1 - final_r2)%` box**: the fraction of variance in $\log(R_r)$ not explained by any of the 6 feature groups (with `final_r2` clipped to `[0, 1]`).
