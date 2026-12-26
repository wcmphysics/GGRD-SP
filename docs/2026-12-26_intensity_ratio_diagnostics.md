# Intensity Ratio Diagnostics

Consolidated reference summarizing key observations, diagnostic metrics, interpretation guidelines, and follow-up actions for region-specific target/source XPS intensity ratio variations in GGRD-SP.

---

## 1. Key Observations

In real cross-tool XPS data (e.g., ALD $\text{Al}_2\text{O}_3$ on blanket wafers), the target/source intensity ratio deviates from a constant even after die-level normalization and standardization:

- **Volatile surface region vs. stable bulk regions:** Target/source intensity ratios can swing roughly `0.5–2.0` on surface-sensitive regions (notably `C1s` from precursor ligands and adventitious carbon), while bulk/matrix regions (`Al2p`, `O1s`, `Si2p`) stay stable.
- **Smooth ~2-week calendar excursion:** Over most of the timeline, the `O1s`-normalized `C1s` ratio sits near `~0.7`. During a specific ~2-week window, it rises smoothly into `0.7–1.5` and then returns smoothly to `~0.7`.
- **Smaller baseline wafer-to-wafer variation:** Outside the 2-week excursion, different wafers show a modest spread in `O1s`-normalized `C1s` ratio (`~0.6–0.8`).
- **Weak apparent `(X, Y)` trend at Die 0:** Actual die coordinates jitter by `±0.75 mm` around nominal positions (`~0.05 mm` X-ray spot size). Even on a blanket wafer, Die 0 exhibits a weak trend where the ratio increases with `X` (`-0.25` to `+0.75 mm`) for `Y < 0.1 mm` and reverses for `Y > 0.1 mm`.
- **Repeated QC monitor wafer reuse:** Physical QC monitor wafers are reused and measured **~100 times over ~2 months** before retirement.
- **Small inter-tool spot separation behavior:** Elevated double-ratio fluctuation can appear at small inter-tool spot distances ($d < 0.3\text{ mm}$) even when marginal correlation with signed $\Delta t$ is weak.

---

## 2. Core Metrics & Data Principles

### Anchor-Normalized Double Ratio ($R_r$)
For a paired `(source, target)` spectrum of region $r$ on the same `(measurement_id, die)` and a stable bulk anchor region $a$ (typically `O1s`), normalize each tool by its own anchor signal before dividing target by source:

$$R_r = \frac{I_{\text{target}, r} / I_{\text{target}, a}}{I_{\text{source}, r} / I_{\text{source}, a}}$$

- **`R_r = 1.0`**: target-to-source scaling for region $r$ matches anchor $a$.
- **`R_r > 1.0` (or `< 1.0`)**: region $r$ is stronger (or weaker) on the target tool relative to the anchor than on the source tool.
- Analyze **$\log(R_r)$** for additive modeling and outlier detection so `0.5×` and `2.0×` deviations are symmetric (`-ln 2` vs. `+ln 2`).

### Two Intensity Definitions
Evaluate $R_r$ under both intensity definitions:
1. **Peak height:** `max(intensity)` — fast, but sensitive to continuum baseline shifts on weak peaks such as `C1s`.
2. **Shirley background-subtracted area:** active integrated area above the Shirley background — robust to baseline shifts.

### Excursion Flagging
An excursion window is identified either by an explicit date window or automatically via scaled Median Absolute Deviation (MAD) on $\log(R_r)$ of the target region:

$$\sigma_{\text{MAD}} = 1.4826 \cdot \text{median}\!\left(\lvert x - \text{median}(x) \rvert\right)$$

Measurements with $\lvert x - \text{median}(x) \rvert > 3.0 \cdot \sigma_{\text{MAD}}$ are flagged as excursions, and the flag is propagated across all regions sharing the same measurement.

### Essential Data Conventions
- **Track physical wafers with `t7_code` (not `wafer_id` or `measurement_id`):** `t7_code` uniquely identifies a physical QC wafer across its entire ~2-month / ~100-measurement lifetime, whereas `wafer_id` changes whenever a new monitoring process is issued.
- **Preserve signed lag $\Delta t$:** compute $\Delta t = t_{\text{target}} - t_{\text{source}}$ (in hours). Unsigned $|\Delta t|$ hides measurement order (`Source → Target` vs. `Target → Source`).
- **Compute coordinate deltas:** when actual stage coordinates `(X, Y)` exist for both tools, compute per-tool offsets from nominal die center and the inter-tool spot offset $(\Delta X, \Delta Y) = (X_{\text{tgt}} - X_{\text{src}}, Y_{\text{tgt}} - Y_{\text{src}})$ with separation distance $d = \sqrt{\Delta X^2 + \Delta Y^2}$.

---

## 3. Primary Diagnostics & Interpretation

Diagnostics separate materials and inspect every non-anchor region so pooling does not obscure material- or region-specific behavior.

| Diagnostic | What It Tests | Key Interpretations |
|------------|---------------|---------------------|
| **Tool-separated calendar timeline** (with `t7_code` swap markers) | Whether a rise in $R_r$ comes from the target tool, source tool, a specific wafer, or a broad energy-dependent shift. | Only target `C1s/O1s` rises → target-tool carbon accumulation or reduced flood-gun cleaning. Only source `C1s/O1s` drops → source cleaning/beam drift. Sharp jump/reset at a `t7_code` swap → physical wafer contamination/history artifact. Multiple regions at nearby energies drift together → analyzer transmission or flood-gun energy drift. |
| **Spatial `(X, Y)` time-confounding & beam-overlap check** | Whether the apparent Die 0 `(X, Y)` slope reversal is stage drift confounded with the excursion, a real sub-mm burn-in map, or inter-tool footprint overlap. | Excursion points tracing a trajectory across `Y < 0.1` and `Y > 0.1` → **time-confounding**. Pattern persisting outside the excursion within a `t7_code` → **real sub-mm carbon/sputter burn-in map**. Sharp shift in $R_{\text{C1s}}$ below $d \approx 0.5\text{–}1.5\text{ mm}$ (flat above) → **inter-tool flood-gun/beam footprint overlap**. |
| **Spectral shape & difference overlay** (Normal vs. Excursion) | Whether the excursion reflects chemical surface-carbon addition or a uniform multiplicative gain/transmission change. | Excess concentrated sharply near `~284.8 eV` (changing peak-normalized shape) → adventitious `C–C/C–H` surface carbon (hydrocarbons, queue-time adsorption, or flood-gun imbalance). Uniform scaling across all `C1s` states (`~284.8` and `~286–289 eV`, unchanged normalized shape) → instrument transmission/gain shift. |
| **Signed wait-time & measurement-order check** | Whether FOUP/air exposure or first-tool beam modification between measurements depends on run order ($\Delta t > 0$ vs. $\Delta t < 0$). | Monotonic slope across $\Delta t = 0$ → queue-time adsorption or first-tool beam modification. Slope steepening only during the excursion → temporary FOUP/queue bottleneck. Flat cloud → wait time and measurement order are not primary drivers. |
| **QC wafer reuse (`t7_code` lifetime) & normal-period residuals** | Whether ~100× reuse drives cumulative carbon buildup/depletion, or whether static wafer differences and film thickness explain the `0.6–0.8` spread. | Monotonic drift with chronological reuse count (`1` to `~100`) and sawtooth resets at new `t7_code` values → **cumulative reuse contamination/sputtering**. Flat distinct vertical offsets per `t7_code` → static wafer-to-wafer chemistry/thickness differences. Correlation with source `C1s/O1s` or thickness proxies (`Si2p/Al2p`, `Al2p/O1s`) → baseline bias, surface-vs-bulk carbon ratio differences, or take-off-angle sensitivity. |
| **Progressive variance-explained ($R^2$) decomposition** | How much variance in $\log(R_r)$ is genuinely predictable from metadata versus irreducible noise. | See ordered feature groups and metric reading guide below. |

### Reading the Variance-Explained ($R^2$) Decomposition
Cross-validated `Ridge` regression predicts $\log(R_r)$ using six cumulative feature groups (each step includes all prior groups):
1. `smooth(time)` — smooth calendar drift (temporal/R2R gain tracking candidate).
2. `+ t7_code & reuse` — physical wafer identity and chronological reuse count (wafer-history deconfounding candidate).
3. `+ die` — die position effects.
4. `+ signed Δt` — signed lag `target_time - source_time` (measurement-order/queue-time effect).
5. `+ (X, Y) & offset` — stage coordinates, inter-tool $(\Delta X, \Delta Y)$ offset, and distance $d$ (spatial/beam-overlap effect).
6. `+ source ratios` — source anchor-normalized intensities of the other regions.

- **Cumulative $R^2$:** `1.0` = perfectly predictable; `0.0` = no better than predicting the constant mean; `< 0.0` = worse than the mean (overfitting noisy/irrelevant features).
- **Incremental $\Delta R^2$:** jump gained when adding a group; large positive values mark real explanatory signal, while near-zero or negative values add little or only noise.
- **Unexplained residual ($1 - R^2$ after step 6):** fraction of variance not captured by any of the 6 groups (irreducible measurement variance floor that single-spectrum ML architectures cannot remove).

---

## 4. Follow-Up Spot-Overlap Diagnostics ($d < 0.3\text{ mm}$)

When elevated double-ratio fluctuation appears at small inter-tool spot distance ($d < 0.3\text{ mm}$) despite weak marginal correlation with signed $\Delta t$, use these six follow-up checks:

1. **Distance split by measurement order (`Source first: Δt ≥ 0` vs. `Target first: Δt < 0`):** checks whether first-tool beam/flood-gun carbon modification inside `~0.3 mm` pushes the two orders in opposite directions.
2. **Binned spread (`std(log R_r)` / IQR) vs. sample count $N$ (All vs. Normal):** rules out visual density-funnel artifacts and verifies whether spread rises below `0.3 mm` even outside the excursion.
3. **Distance vs. calendar time & excursion-excluded `R_r vs. d`:** checks whether small-$d$ fluctuation is confounded with the 2-week excursion.
4. **2D $(\Delta X, \Delta Y)$ map split by order (within `±0.5 mm`):** checks whether the beam/flood-gun overlap footprint is isotropic or directional/elliptical.
5. **Multi-region `std(log R_r)` (`d < 0.3` vs. `≥ 0.3 mm`) + `C1s` shape overlay inside $d < 0.3\text{ mm}$:** separates surface-carbon chemical modification (isolated to `C1s` near `284.8 eV`) from geometric/focus effects (affecting bulk regions too).
6. **Nearest-prior-shot distance (`d_prev_min`) & radial offset `(r_target - r_source)`:** measures distance to all earlier shots on the same `(t7_code, die)` (both tools, including unpaired shots) to separate same-pair overlap from cumulative ~100-shot reuse burn-in.

---

## 5. Decision Matrix: Diagnostic Finding → Next Action

| Dominant Finding | Root Cause Interpretation | Recommended Action in GGRD-SP |
|------------------|---------------------------|-------------------------------|
| Single-tool drift + excess near `284.8 eV` | Tool hydrocarbon / flood-gun excursion | Track only the drifting minor region (`C1s`) via temporal/R2R GP updated with concurrent paired QC wafers; keep stable bulk regions on tight `1homo` gain. |
| Monotonic drift vs. `t7_code` reuse count + sawtooth resets | Repeated measurement (~100×) carbon buildup/sputtering on reused QC wafer | Do **not** model as tool gain; deconfound by conditioning on `reuse_count` during training (evaluating at low/zero count) or filter heavily aged `t7_code` cycles. |
| Strong slope vs. signed `target_time - source_time` | Queue-time adsorption or first-tool beam modification | Retain signed $\Delta t$ in pairing; tighten pairing window, or condition on signed $\Delta t$ during training and set $\Delta t = 0$ at inference. |
| Step change at small $d$ | Flood-gun / X-ray halo footprint overlap | Condition on inter-tool distance $d$ (or operational stage offset), rather than raw `(X, Y)`. |
| High unexplained residual in $R^2$ decomposition | Irreducible noise / unmeasured tool state | Log additional tool-health signals (chamber pressure, flood-gun current); use Huber loss or down-weight volatile minor regions so bulk elements stay accurate. |
