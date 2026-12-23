# Diagnostic Plots Guide: Varying Target/Source Peak Intensity Ratios

Reference guide for investigating region-specific target/source intensity ratio variations in GGRD-SP. Intended for both human engineers and AI agents implementing or interpreting diagnostic scripts.

---

## 1. Background & Observed Phenomenon

In real cross-tool XPS data (e.g., ALD $\text{Al}_2\text{O}_3$ on blanket wafers), the target/source peak intensity ratio deviates from a constant even after die-level normalization and standardization:

- **Wide ratio swing on a volatile surface region:** Target/source peak intensity ratio can span roughly `0.5–2.0` for specific regions (notably `C1s` from precursor ligands and adventitious surface carbon), while bulk/matrix regions (`Al2p`, `O1s`, `Si2p`) behave normally.
- **Smooth ~2-week excursion:** Over most of the calendar timeline, the O1s-normalized C1s ratio stays near `~0.7`. During a specific ~2-week period, it rises smoothly into the `0.7–1.5` range and then returns smoothly to `~0.7`.
- **Smaller wafer-to-wafer variation:** Outside the 2-week excursion, different wafers exhibit slightly different O1s-normalized C1s ratios (`~0.6–0.8`).
- **Weak apparent `(X, Y)` pattern at Die 0:** Actual die coordinates jitter by `±0.75 mm` around nominal positions (e.g., Die 0 at `(0, 0)` in a `0–150 mm` wafer coordinate range, with a `~0.05 mm` X-ray spot size). Despite measuring a blanket wafer, Die 0 exhibits a weak, non-random trend where the ratio increases with `X` (`-0.25` to `+0.75 mm`) when `Y < 0.1 mm` and reverses when `Y > 0.1 mm`.
- **Repeated QC monitor wafer reuse:** Physical QC monitor wafers are reused and measured **~100 times over ~2 months** before retirement.

---

## 2. Data & Schema Conventions (For Agents & Scripts)

1. **Physical wafer identifier — use `t7_code`, NOT `wafer_id`:**
   - `t7_code` uniquely identifies a physical QC wafer across its entire ~2-month / ~100-measurement lifetime.
   - Do **not** group by `wafer_id` or `measurement_id` to track wafer reuse or beam exposure history, because `wafer_id` changes every time a new monitoring process is issued.
2. **Signed pairing time difference:**
   - `utility/pairing.py` currently records unsigned `time_diff_hours = |target_time - source_time|`.
   - Diagnostic scripts must explicitly compute the signed lag:
     ```python
     signed_time_diff_hours = (
         df_paired["target_time"] - df_paired["source_time"]
     ).dt.total_seconds() / 3600.0
     ```
     so measurement order (`Source → Target` vs. `Target → Source`) is preserved.
3. **Double-ratio metric (`R_r`):**
   - For any region `r` and stable bulk anchor `a` (e.g., `O1s`, or summed `Al2p + O1s`), define the anchor-normalized double ratio:
     $$R_r = \frac{I_{\text{target}, r} / I_{\text{target}, a}}{I_{\text{source}, r} / I_{\text{source}, a}}$$
   - Compute `R_r` using **both** peak height and **Shirley-subtracted net area** (weak peaks like `C1s` are sensitive to continuum baseline shifts when measured by raw peak height).
   - For additive/variance modeling, analyze $\log(R_r)$ so `0.5×` and `2.0×` deviations are symmetric (`-log 2` and `+log 2`).
4. **Coordinate deltas:**
   - When real stage coordinates `(X, Y)` are available for both tools, compute:
     - Per-tool offset from nominal die center `(X_src - X_nom, Y_src - Y_nom)` and `(X_tgt - X_nom, Y_tgt - Y_nom)`.
     - Inter-tool spot offset: `ΔX = X_tgt - X_src`, `ΔY = Y_tgt - Y_src`, and distance $d = \sqrt{\Delta X^2 + \Delta Y^2}$.

---

## 3. Recommended Diagnostic Plots

### Plot 1 — Tool-Separated Calendar Timeline (Normal vs. 2-Week Excursion)

- **What to plot:** Three vertically stacked panels against calendar date (`time`):
  1. Target tool alone: `C1s_target / O1s_target` (or net-area ratio).
  2. Source tool alone: `C1s_source / O1s_source`.
  3. Double-ratio `R_r` for `C1s`, overlaid with `Al2p`, `Si2p`, `Hf4f`, and `Cl2p`.
  - Add vertical dashed lines at **`t7_code` transitions** (physical QC wafer swaps) and tool PM/maintenance dates if available.
- **Required columns:** `time`, `target_time`, `t7_code`, `region`, `tool`, `target_tool`, peak height and Shirley-subtracted net area per paired spectrum.
- **Reasoning / hypothesis tested:** A ratio `target / source` can rise either because the target signal rose or because the source signal dropped. Overlaying other regions tests whether the drift is chemically specific to carbon or a broad kinetic-energy transmission shift. Marking `t7_code` swaps checks whether the excursion tracks a specific wafer rather than a tool.
- **How to interpret outcomes:**
  - Only `C1s_target / O1s_target` rises → target-tool surface carbon accumulation or reduced flood-gun cleaning.
  - Only `C1s_source / O1s_source` drops → source-tool cleaning/beam change or calibration drift.
  - Excursion starts/ends sharply on a `t7_code` swap → physical wafer contamination or wafer-history artifact, not a tool excursion.
  - `R_r` drifts in multiple regions at nearby binding/kinetic energies → analyzer transmission or flood-gun energy drift.

### Plot 2 — `(X, Y)` Time-Confounding & Inter-Tool Beam-Overlap Check

- **What to plot:** Three side-by-side spatial panels centered on a single die (primarily Die 0 at `(0, 0)`):
  - **Panel A (Time-confounding check):** `(X, Y)` scatter colored by **calendar date**, using a distinct marker shape for the 2-week excursion window.
  - **Panel B (Static spatial map check):** `(X, Y)` scatter colored by `R_C1s`, **excluding the 2-week excursion** (optionally faceted/stratified by `t7_code`).
  - **Panel C (Beam / flood-gun overlap check):** `R_C1s` vs. inter-tool spot separation distance $d = \sqrt{(X_{\text{tgt}} - X_{\text{src}})^2 + (Y_{\text{tgt}} - Y_{\text{src}})^2}$, paired with a 2D scatter map of `(ΔX, ΔY)` colored by `R_C1s`.
- **Required columns:** `die`, `time`, `t7_code`, `X_source`, `Y_source`, `X_target`, `Y_target`, `R_C1s` (and excursion-window flag).
- **Reasoning / hypothesis tested:** On a blanket wafer, intrinsic film composition should not invert its X-slope across `Y = 0.1 mm` over a `±0.75 mm` span. However, stage/pre-aligner drift coupled with the 2-week excursion creates a classic time-confounding illusion, while ~100 repeated measurements with a `~0.5–1.5 mm` charge-neutralizer flood-gun halo can imprint a real sub-mm surface carbon map or cause inter-tool footprint overlap.
- **How to interpret outcomes:**
  - Excursion points trace a smooth trajectory in Panel A across `Y < 0.1` and `Y > 0.1` → **time-confounding** explains the apparent X/Y slope reversal.
  - Consistent spatial pattern persists in Panel B after removing the 2-week window (especially within a single `t7_code`) → **real sub-mm carbon/sputter burn-in map** on the reused QC wafer.
  - `R_C1s` shifts sharply below $d \approx 0.5\text{–}1.5\text{ mm}$ in Panel C (with flat behavior for larger $d$) → **inter-tool flood-gun/beam footprint overlap** modifies surface carbon between the first and second measurement.

### Plot 3 — C1s Spectral Shape & Difference Overlay (Normal vs. Excursion)

- **What to plot:** For each tool separately, overlay average `C1s` spectra from **normal days (`R_C1s ≈ 0.7`)** versus the **2-week excursion peak (`R_C1s ≈ 1.5`)**:
  - Top panel: O1s-normalized `C1s` spectra (`I_normal`, `I_excursion`) and difference spectrum (`I_excursion - I_normal`).
  - Bottom panel: Peak-normalized-to-`1.0` `C1s` spectra to compare line shapes directly.
- **Required columns:** `ary_intensity`, `ary_energy`, `region` (`C1s`, `O1s`), `tool`, `time`, `R_C1s` (or excursion flag).
- **Reasoning / hypothesis tested:** Distinguishes chemical surface-carbon addition (adventitious `C–C/C–H` around `~284.8 eV`) from a uniform multiplicative gain/transmission change across all carbon oxidation states (including `~286–289 eV` precursor ligands and carbonates).
- **How to interpret outcomes:**
  - Excess intensity concentrated sharply near `~284.8 eV` (changing normalized shape) → adventitious surface carbon (chamber hydrocarbons, queue-time adsorption, or Ar⁺/e⁻ flood-gun imbalance).
  - All `C1s` sub-peaks scale uniformly (identical peak-normalized shape) → instrument transmission/gain shift at `C1s` kinetic energy (or uniform energy-dependent attenuation).

### Plot 4 — Signed Wait-Time & Measurement-Order Plot

- **What to plot:** `R_C1s` on the y-axis vs. **signed** `signed_time_diff_hours = target_time - source_time` on the x-axis (from `-threshold` to `+threshold` hours), colored by Normal period vs. 2-week excursion. Include a vertical line at `Δt = 0` and a smoothed trend line or bin medians.
- **Required columns:** `time` (`source_time`), `target_time`, `signed_time_diff_hours`, `R_C1s`, excursion flag.
- **Reasoning / hypothesis tested:** Because `C1s` is surface-localized, air/FOUP exposure between tools or beam-induced modification on whichever tool runs first produces an asymmetric dependence on measurement order (`Δt > 0` vs. `Δt < 0`). Unsigned `|Δt|` hides this signal.
- **How to interpret outcomes:**
  - Monotonic slope across `Δt = 0` (`R_C1s > 1` when target runs second, `< 1` when source runs second) → queue-time adsorption or first-tool beam modification drives the ratio inversion.
  - Slope changes dramatically only during the 2-week excursion → temporary FOUP/air-exposure or tool-idle bottleneck caused the excursion.
  - Flat cloud across `Δt` → wait time and measurement order are not primary drivers.

### Plot 5 — QC Wafer Reuse (`t7_code` Lifetime) & Normal-Period Residual Drivers

- **What to plot:** Restrict to normal calendar periods (or color-code the 2-week excursion separately) and plot three panels:
  - **Panel A (Wafer reuse lifetime):** `R_C1s`, `C1s_source / O1s_source`, and `C1s_target / O1s_target` vs. **measurement sequence count per `t7_code`** (ordered chronologically from `1` to `~100` within each physical QC wafer's lifetime), using separate colors/series per `t7_code`.
  - **Panel B (Surface/bulk carbon linearity):** `R_C1s` vs. source `C1s / O1s`.
  - **Panel C (Thickness / TOA sensitivity proxy):** `R_C1s` vs. source `Si2p / Al2p` or `Al2p / O1s` (and optionally `t7_code`-grouped boxplots).
- **Required columns:** `t7_code`, `time`, `measurement_id`, `R_C1s`, per-tool `C1s/O1s`, `Si2p/Al2p`, `Al2p/O1s`, excursion flag.
- **Reasoning / hypothesis tested:** Because QC wafers are reused ~100 times over ~2 months (`t7_code` tracks the physical wafer), repeated X-ray/flood-gun cycles and FOUP handling can cause cumulative carbon buildup or depletion while leaving bulk `Al2p`/`O1s`/`Si2p` ratios nearly unchanged (by Beer–Lambert attenuation). Panels B and C test whether the smaller `0.6–0.8` wafer-to-wafer spread comes from differing surface-vs-bulk carbon ratios, baseline bias, or film thickness differences interacting with take-off angle.
- **How to interpret outcomes:**
  - Monotonic drift with `reuse_count` and sawtooth resets at new `t7_code` values → **cumulative reuse damage/contamination** explains both wafer-level differences (`0.6–0.8`) and possibly the `±0.75 mm` pattern.
  - Distinct vertical offsets per `t7_code` with flat slope inside each wafer → static wafer-to-wafer chemistry/thickness differences (`0.6–0.8`).
  - Correlation with source `C1s / O1s` → non-linear background subtraction artifact or differing surface-vs-bulk carbon transfer ratios.

### Plot 6 — Progressive Variance-Explained ($R^2$) Decomposition Bar Chart

- **What to plot:** A bar chart (or step chart) showing cross-validated / out-of-sample $R^2$ predicting `log(R_C1s)` as feature groups are added cumulatively:
  1. `smooth(calendar_time)` (e.g., low-capacity spline or temporal GP)
  2. `+ t7_code & reuse_count`
  3. `+ die`
  4. `+ signed_time_diff_hours`
  5. `+ (X, Y) & (ΔX, ΔY)` (and distance `d`)
  6. `+ source spectral ratios` (e.g., `C1s/O1s`, `Si2p/Al2p`)
- **Required columns:** `log(R_C1s)` and all predictor features from Plots 1–5.
- **Reasoning / hypothesis tested:** Visually separates variance that is genuinely predictable from metadata versus irreducible noise, preventing wasted modeling effort on non-causal features and setting a realistic AT% MAE floor.
- **How to interpret outcomes:**
  - Large jump at step 1 → dominated by smooth tool-state drift (temporal/R2R gain tracking warranted).
  - Large jump at step 2 → dominated by QC wafer reuse (`t7_code`) history (consider deconfounding or excluding heavily aged wafers from training).
  - Large jump at step 4 or 5 → measurement order (`Δt`) or inter-tool beam overlap (`d`) is causal and should be conditioned on or tightened operationally.
  - Residual $1 - R^2$ after step 6 → irreducible measurement variance (no single-spectrum CNN/ML architecture can eliminate it).

---

## 4. Decision Matrix: Diagnostic Finding → Next Action

| Dominant Finding | Root Cause Interpretation | Recommended Action in GGRD-SP |
|------------------|---------------------------|-------------------------------|
| Plot 1 single-tool drift + Plot 3 excess at `284.8 eV` | Tool hydrocarbon / flood-gun excursion | Track only the drifting minor region (`C1s`) via temporal/R2R GP updated with concurrent paired QC wafers; keep stable bulk regions on tight `1homo` gain. |
| Plot 5 monotonic drift vs. `t7_code` reuse count + sawtooth resets | Repeated measurement (~100×) carbon buildup/sputtering on reused QC wafer | Do **not** model as tool gain; deconfound by conditioning on `reuse_count` during training (evaluating at `reuse_count = 0` or low count) or filter heavily aged `t7_code` cycles. |
| Plot 4 strong slope vs. signed `target_time - source_time` | Queue-time adsorption or first-tool beam modification | Retain signed `signed_time_diff_hours` in pairing; tighten pairing window, or condition on signed `Δt` during training and set `Δt = 0` at inference. |
| Plot 2 Panel C step change at small $d$ | Flood-gun / X-ray halo footprint overlap | Condition on inter-tool distance $d$ (or operational stage offset), rather than raw `(X, Y)`. |
| High unexplained residual in Plot 6 | Irreducible noise / unmeasured tool state | Log additional tool-health signals (chamber pressure, flood-gun current); use Huber loss or down-weight volatile minor regions so bulk elements stay accurate. |

---

## 5. Multi-Material & Multi-Region Layout Updates (Existing Plots)

The implemented intensity-ratio suite (`visualization/plot_intensity_ratio.py`) uses multi-material and multi-region views so patterns are not obscured by pooling materials or inspecting only a single region:

- **`intensity_ratio_calendar_timeline.png` (`plot_ratio_calendar_timeline`):** `3 rows × M cols` separating all unique `material` values (e.g., 6 panels for 2 materials), with per-material `t7_code` swap markers.
- **`intensity_ratio_spatial_xy.png` (`plot_ratio_spatial_xy`):** `N_non_anchor rows × 3 cols` (one row per non-anchor spectral region).
- **`intensity_ratio_spectral_overlay_<region>.png` (`plot_all_ratio_spectral_overlays`):** saves one 2×2 overlay figure per non-anchor spectral region (single-region `plot_ratio_spectral_overlay` remains available directly).
- **`intensity_ratio_signed_time_diff.png` (`plot_ratio_vs_signed_time_diff`):** one panel per non-anchor spectral region, colored by measurement order (`Source first (Δt ≥ 0)` in blue vs. `Target first (Δt < 0)` in red, with circle vs. triangle markers for Normal vs. Excursion).
- **`intensity_ratio_t7_reuse_residuals.png` (`plot_ratio_t7_reuse_and_residuals`):** `N_non_anchor rows × 3 cols` (one row per non-anchor region), with **Panel B** and **Panel C** colored by `material`.

---

## 6. Follow-Up Spot-Overlap & Beam-Footprint Diagnostic Plots

When elevated double-ratio fluctuation appears at small inter-tool spot distance ($d < 0.3\text{ mm}$) while marginal `R_r vs. signed Δt` shows little correlation, enable `spot_overlap_diagnostics: true` (`visualization/plot_spot_overlap.py`) to render six follow-up figures. Plots 1–4 and 6 render **one row per non-anchor spectral region**; Plot 5 compares all non-anchor regions side-by-side alongside the target-region shape overlay inside $d < 0.3\text{ mm}$.

1. **`spot_overlap_distance_by_order.png` (`plot_overlap_distance_by_order`):**
   - Panel A: zoomed `R_r` vs. `inter_tool_spot_distance` (`0–0.8 mm`) split into `Source first (Δt ≥ 0)` vs. `Target first (Δt < 0)` with separate binned medians and shaded IQR bands (`d = 0.3 mm` dashed line).
   - Panel B: grouped boxplot + jitter comparing `Source first` vs. `Target first` inside `d < 0.3 mm` vs. `d ≥ 0.3 mm` with sample counts.
   - Answers: whether first-tool beam/flood-gun carbon modification inside `~0.3 mm` splits the two measurement orders into opposite directions.

2. **`spot_overlap_binned_spread.png` (`plot_overlap_binned_spread`):**
   - Panel A: `std(log R_r)` with deterministic bootstrap 95% CI error bars (and `IQR(R_r)` on twin axis) across `d` bins for **All** vs. **Normal** periods.
   - Panel B: sample-count `N` bar chart per `d` bin.
   - Answers: rules out a visual density-funnel artifact and checks whether spread jumps below `0.3 mm` even outside the excursion.

3. **`spot_overlap_distance_vs_time.png` (`plot_overlap_distance_vs_time`):**
   - Panel A: `inter_tool_spot_distance` vs. calendar `time`, colored by `R_r` (with excursion markers and `d = 0.3 mm` line).
   - Panel B: `R_r` vs. `d` **excluding `is_excursion`**, colored by `t7_code` (or `t7_reuse_count` when `color_by: "reuse"`).
   - Answers: checks whether small-$d$ fluctuation is confounded with the 2-week excursion.

4. **`spot_overlap_delta_xy_map.png` (`plot_overlap_delta_xy_map`):**
   - Two equal-aspect panels (`Source first: Δt ≥ 0` and `Target first: Δt < 0`) of `(delta_die_x, delta_die_y)` zoomed to `±0.5 mm`, colored by `log(R_r)` centered at the normal median (`TwoSlopeNorm`), with a dashed `d = 0.3 mm` circle.
   - Answers: checks whether the beam/flood-gun overlap footprint is isotropic or directional/elliptical.

5. **`spot_overlap_multiregion_and_shape.png` (`plot_overlap_multiregion_and_shape`):**
   - Left: grouped bar chart comparing `std(log R_r)` for `d < 0.3 mm` vs. `d ≥ 0.3 mm` across all non-anchor regions.
   - Right: target-region (`C1s`) target-tool spectral overlay & difference spectrum comparing Bottom 25% vs. Top 25% `R_r` strictly inside `d < 0.3 mm`.
   - Answers: separates surface-carbon chemical modification (isolated to `C1s` near `284.8 eV`) from geometric/focus effects (affecting bulk regions too).

6. **`spot_overlap_prior_shot_distance.png` (`plot_overlap_prior_shot_distance`):**
   - Panels A & B: source and target `region / anchor` vs. nearest-prior-shot distance `d_prev_min` across **all earlier measurements** on the same `(t7_code, die)` (both tools, including unpaired shots).
   - Panel C: `R_r` vs. `(r_target - r_source)` from the die median center, colored by `t7_reuse_count`.
   - Answers: separates same-pair overlap from cumulative 100-shot reuse burn-in on physical `t7_code` wafers.
