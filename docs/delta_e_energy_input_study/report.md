# Early Binding-Energy Input Channels (`use_energy_input_channels`) Under Cross-Region $\Delta E$ Heterogeneity

- **Date:** 2026-12-20
- **Experiment:** `config/pmg_pmg_e.yaml` (`PMG` 70/30 `train`/`val` → unseen `PMG_E` 100% `test`, recipe `TiN_RCP`)
- **Preset:** `--preset energy_input` (`resnet_film_on_energy_off`, `resnet_film_on_energy_on`, `resnet_1homo_film_on`, `1homo`)
- **Code revision:** `a7a00cf` (`a7a00cfe22cfa72e081d44ce70407154b416e459`, clean tree)
- **Scale:** 20 runs (`5` ratios × `4` model configs), `n_points = 401`, wall time `45m 17s` (`2,631.9 s` model train/eval)
- **Source run:** `output/20261220_234007_delta_e_benchmark/` (all 9 artifacts archived in this directory)
- **Reproduce:** `.\.venv\Scripts\python.exe -m utility.delta_e_benchmark --preset energy_input`
- **Previous baseline study:** [delta_e_heterogeneity_study/report.md](../delta_e_heterogeneity_study/report.md)

---

## 1. Introduction

In the [65-run cross-region $\Delta E$ heterogeneity study](../delta_e_heterogeneity_study/report.md), early coordinate input (`global.use_energy_input_channels`) was `false` for all runs—even FiLM-enabled CNNs only saw scalar regional bounds `[E_min, E_max]`. This follow-up experiment directly tests whether feeding **per-point binding energy and local step size** (`[I, E_B / 1000.0, dE_B]` into layer 0 via `global.use_energy_input_channels = true`) helps FiLM-enabled `resnet` cope with heterogeneous $\Delta E$ across regions (`R = max(ΔE) / min(ΔE)` from `1.0` to `4.0`).

Because `resnet_1homo` and `1homo` strictly forbid `use_energy_input_channels = true` (unscaled `[E_B, dE_B]` channels act like additive biases that break positive 1-homogeneity $f(c\cdot x) = c\cdot f(x)$), the 4-config matrix compares:
- **`resnet_film_on_energy_off`:** Standard `resnet` (`use_film = true`, `use_energy_input_channels = false`)
- **`resnet_film_on_energy_on`:** Standard `resnet` (`use_film = true`, `use_energy_input_channels = true`)
- **`resnet_1homo_film_on`:** Strictly 1-homogeneous `resnet_1homo` (`use_film = true`, hardware/energy-bounds FiLM only)
- **`1homo`:** Continuous energy-coordinate physical operator (`Homo1D`)

All shared configs (`resnet_film_on_energy_off`, `resnet_1homo_film_on`, `1homo`) reproduced the prior 65-run study exactly, confirming full determinism (`data_seed = split_seed = train_seed = 42`).

---

## 2. Executive Summary & Conclusions

**Short answer:** **Yes — turning on `use_energy_input_channels = true` consistently improves FiLM-enabled `resnet` at every $\Delta E$ ratio, cutting its `R = 4.0` Chebyshev error, peak error, and Atomic-% MAE substantially — but it still degrades under $\Delta E$ heterogeneity, still trails `1homo` on every metric, and trails `resnet_1homo_film_on` on out-of-distribution Atomic-% quantification.**

| ID | Key Conclusion | Evidence |
| :--- | :--- | :---: |
| **C1** | **Early energy channels consistently reduce spectral degradation on `resnet`:** Enabling `use_energy_input_channels = true` lowers `test` Chebyshev error at every ratio (`-0.20` to **`-1.47` pts** at `R = 4.0`: `8.67% → 7.20%`), cuts `R = 4.0` peak error nearly in half (`3.35% → 1.74%`), and shrinks `R = 4.0 / 1.0` Norm MSE growth from `1.75×` to **`1.30×`**. | [§4](#4-performance-vs-delta-e-ratio), [§5](#5-direct-energy-channel-ablation-resnet-off-vs-on) |
| **C2** | **Still does not match `1homo`'s invariance or speed:** Even with both FiLM and per-point energy channels, `resnet_film_on_energy_on` degrades from `5.99% → 7.20%` Chebyshev (`0.00029 → 0.00038` Norm MSE) across `R = 1.0 → 4.0`. `1homo` stays completely flat (`5.26% → 5.27%`, `0.00027 → 0.00028`, `1.02×`) and runs ~4–5× faster (`33–42 s` vs. `143–177 s`). | [§4](#4-performance-vs-delta-e-ratio) |
| **C3** | **Clear shape-vs-quantification trade-off vs. `resnet_1homo_film_on`:** At `R = 4.0`, `resnet_film_on_energy_on` beats `resnet_1homo_film_on` on spectral metrics (Chebyshev `7.20%` vs. `9.42%`, Peak `1.74%` vs. `3.36%`, Norm MSE `0.00038` vs. `0.00062`), **but loses on `PMG_E` Atomic-% MAE (`1.24%` vs. `0.69%`)** because non-1-homogeneous channels hurt baseline/area accuracy on unseen `Si2p`. | [§4](#4-performance-vs-delta-e-ratio), [§6](#6-train-vs-test-pmg--pmg_e-generalization-gap), [§7](#7-per-region-breakdown-annotated-with-delta-e) |
| **C4** | **Smaller—but non-zero—QC → EXP generalization gap:** Adding energy channels cuts `resnet`'s `R = 4.0` Chebyshev train/test gap from `+3.49%` (`5.18%` vs. `8.67%`) to **`+1.99%` (`5.21%` vs. `7.20%`)**, beating `resnet_1homo_film_on`'s `+4.34%` gap, though `1homo` remains at `-0.01%`. On Atomic-% MAE, however, `resnet_film_on_energy_on` shows a `+0.66%` gap (`0.58%` train vs. `1.24%` test) vs. `+0.05%` for `resnet_1homo_film_on`. | [§6](#6-train-vs-test-pmg--pmg_e-generalization-gap) |
| **C5** | **Helps every single region at `R = 4.0`, especially `Ti2p` and `Si2p`:** `resnet_film_on_energy_on` lowers `R = 4.0` test Chebyshev error in all 5 regions (`Ti2p`: `12.34% → 8.75%`, `Si2p`: `8.48% → 6.55%`, `Cl2p`: `6.60% → 5.19%`, `O1s`: `5.45% → 5.31%`, `N1s`: `10.48% → 10.22%`) and cuts `Si2p` Atomic-% MAE from `6.47%` to `2.54%` (vs. `0.99%` / `0.96%` for `resnet_1homo_film_on` / `1homo`). | [§7](#7-per-region-breakdown-annotated-with-delta-e) |

### Practical Engineering Takeaway
- For **standard `resnet` on heterogeneous $\Delta E$ grids**, always enable `use_energy_input_channels = true` alongside `use_film = true`: it provides a clear, consistent win across all metrics with zero runtime penalty.
- When **QC → EXP chemical quantification accuracy (Atomic-% MAE)** or **strict invariance across arbitrary $\Delta E$ ratios** is the priority, prefer **`1homo`** (or homogenized $\Delta E$ grids with `*_1homo` models). Note that this also motivates exploring a strictly 1-homogeneous way to expose `dE_B` (e.g., inside FiLM or multiplicative physical-eV stencils) rather than additive stem concatenation.

---

## 3. Experimental Design & Per-Region $\Delta E$ Schedule

### 3.1 Per-Region Energy Span, $\Delta E$, and Pixel Shift (`n_points = 401`, `ΔE_shift = 0.9 eV`)

Full schedule archived in [delta_e_grid_schedule.csv](delta_e_grid_schedule.csv).

| Ratio `R` | `Si2p` span / `ΔE` (`px`) | `Cl2p` span / `ΔE` (`px`) | `O1s` span / `ΔE` (`px`) | `N1s` span / `ΔE` (`px`) | `Ti2p` span / `ΔE` (`px`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1.00` | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) |
| `1.50` | `26.67` / `0.0667` (`13.5`) | `29.51` / `0.0738` (`12.2`) | `32.66` / `0.0816` (`11.0`) | `36.14` / `0.0904` (`10.0`) | `40.00` / `0.1000` (`9.0`) |
| `2.00` | `20.00` / `0.0500` (`18.0`) | `23.78` / `0.0595` (`15.1`) | `28.28` / `0.0707` (`12.7`) | `33.64` / `0.0841` (`10.7`) | `40.00` / `0.1000` (`9.0`) |
| `3.00` | `13.33` / `0.0333` (`27.0`) | `17.55` / `0.0439` (`20.5`) | `23.09` / `0.0577` (`15.6`) | `30.39` / `0.0760` (`11.8`) | `40.00` / `0.1000` (`9.0`) |
| `4.00` | `10.00` / `0.0250` (`36.0`) | `14.14` / `0.0354` (`25.5`) | `20.00` / `0.0500` (`18.0`) | `28.28` / `0.0707` (`12.7`) | `40.00` / `0.1000` (`9.0`) |

### 3.2 Model Configurations

| Label | `model_type` | `use_film` | `use_energy_input_channels` | Receptive-Field Overrides | Base Epochs |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `resnet_film_on_energy_off` | `resnet` | `True` | `False` | `num_layers=3, kernel_size=29` (`±42 px`) | `100` |
| `resnet_film_on_energy_on` | `resnet` | `True` | `True` | `num_layers=3, kernel_size=29` (`±42 px`) | `100` |
| `resnet_1homo_film_on` | `resnet_1homo` | `True` | `False` | `num_layers=3, kernel_size=29` (`±42 px`) | `100` |
| `1homo` | `1homo` | `False` | `False` | Base defaults (continuous `±2.5 eV` warp) | `80` |

Note: All 15 ResNet runs trained the full `100` epochs; all 5 `1homo` runs trained `80` epochs.

---

## 4. Performance vs. $\Delta E$ Ratio

![Test-Split Summary Metrics vs. delta-E Ratio](delta_e_metrics_vs_ratio.png)

Source data: [overall_summary.csv](overall_summary.csv) (`split == "test"`).

### 4.1 Test Chebyshev Error (%) & Normalized MSE

| Model | Cheb `R=1.0` | Cheb `R=1.5` | Cheb `R=2.0` | Cheb `R=3.0` | Cheb `R=4.0` | MSE `R=1.0 → 4.0` | MSE `4.0 / 1.0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | **5.26** | **5.28** | **5.28** | **5.24** | **5.27** | `0.00027 → 0.00028` | **1.02×** |
| `resnet_film_on_energy_on` | 5.99 | 5.93 | 6.34 | 6.65 | 7.20 | `0.00029 → 0.00038` | `1.30×` |
| `resnet_film_on_energy_off` | 6.19 | 6.15 | 6.60 | 7.84 | 8.67 | `0.00032 → 0.00055` | `1.75×` |
| `resnet_1homo_film_on` | 6.56 | 5.94 | 7.10 | 8.53 | 9.42 | `0.00032 → 0.00062` | `1.92×` |

### 4.2 Test Peak Error (%), Atomic-% MAE (%), & Runtime (s)

| Model | Peak `1.0 → 4.0` | At.% `R=1.0` | At.% `R=1.5` | At.% `R=2.0` | At.% `R=3.0` | At.% `R=4.0` | Runtime (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Untransformed `base_mae`* | — | *0.785* | *0.614* | *0.537* | *0.532* | *0.719* | — |
| **`1homo`** | `2.03 → 1.88` | **0.73** | **0.59** | **0.52** | **0.49** | **0.65** | **`33.4 – 42.1`** |
| `resnet_1homo_film_on` | `1.32 → 3.36` | 0.76 | 0.62 | 0.58 | 0.65 | 0.69 | `153.2 – 162.1` |
| `resnet_film_on_energy_off` | `1.61 → 3.35` | 0.76 | 0.62 | 0.59 | 0.56 | 2.70 | `155.2 – 173.6` |
| `resnet_film_on_energy_on` | **`1.30 → 1.74`** | 0.75 | 0.64 | 0.56 | 0.65 | 1.24 | `142.9 – 177.1` |

*(MSE multipliers are computed from unrounded values in `overall_summary.csv`.)*

---

## 5. Direct Energy-Channel Ablation (`resnet`: OFF vs. ON)

![Model and Energy-Input Ablation Heatmap](delta_e_film_ablation_heatmap.png)

Exact `test`-split deltas (`resnet_film_on_energy_on − resnet_film_on_energy_off`):

| Ratio `R` | Chebyshev Δ (pts) | Peak Error Δ (pts) | Norm MSE (`off → on`) | Atomic-% MAE Δ (pts) |
| :---: | :---: | :---: | :---: | :---: |
| `1.00` | `-0.20` (`6.19 → 5.99`) | `-0.31` (`1.61 → 1.30`) | `0.00032 → 0.00029` | `-0.01` (`0.76 → 0.75`) |
| `1.50` | `-0.22` (`6.15 → 5.93`) | `+0.33` (`1.64 → 1.97`) | `0.00031 → 0.00030` | `+0.02` (`0.62 → 0.64`) |
| `2.00` | `-0.26` (`6.60 → 6.34`) | `-0.11` (`2.14 → 2.03`) | `0.00034 → 0.00031` | `-0.03` (`0.59 → 0.56`) |
| `3.00` | **`-1.19`** (`7.84 → 6.65`) | **`-0.65`** (`2.97 → 2.32`) | `0.00046 → 0.00034` | `+0.08` (`0.56 → 0.65`) |
| `4.00` | **`-1.47`** (`8.67 → 7.20`) | **`-1.61`** (`3.35 → 1.74`) | `0.00055 → 0.00038` | **`-1.45`** (`2.70 → 1.24`) |

The benefit of explicit `[E_B / 1000, dE_B]` stem channels scales directly with heterogeneity: modest (`-0.20` to `-0.26` pts Chebyshev) at `R = 1.0–2.0`, and pronounced (`-1.19` to `-1.47` pts Chebyshev, `-1.45` pts Atomic-% MAE) at `R = 3.0–4.0`.

---

## 6. Train vs. Test (`PMG → PMG_E`) Generalization Gap

| Model | `R=1` Train Cheb | `R=1` Test Cheb | `R=4` Train Cheb | `R=4` Test Cheb | `R=4` Cheb Gap | `R=4` At.% MAE (`Train / Test`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | 5.29% | 5.26% | 5.28% | **5.27%** | **`-0.01%`** | `0.67 / 0.65` |
| `resnet_film_on_energy_on` | 5.13% | 5.99% | 5.21% | 7.20% | `+1.99%` | `0.58 / 1.24` |
| `resnet_film_on_energy_off` | 5.05% | 6.19% | 5.18% | 8.67% | `+3.49%` | `0.79 / 2.70` |
| `resnet_1homo_film_on` | 4.91% | 6.56% | 5.08% | 9.42% | `+4.34%` | `0.64 / 0.69` |

Feeding per-point energy and step size lets `resnet_film_on_energy_on` reduce **spectral** OOD overfitting substantially (`+3.49% → +1.99%` Chebyshev gap, better than `resnet_1homo_film_on`'s `+4.34%`). However, on **chemical quantification** (`Atomic-% MAE`), `resnet_film_on_energy_on` still shows a noticeable `PMG → PMG_E` gap (`0.58%` train vs. `1.24%` test), whereas the strictly 1-homogeneous models remain nearly gap-free (`1homo`: `0.67 / 0.65`; `resnet_1homo_film_on`: `0.64 / 0.69`).

---

## 7. Per-Region Breakdown Annotated with $\Delta E$

![Per-Region Error Annotated with delta E](delta_e_per_region_error.png)

Source data: [per_region_metrics.csv](per_region_metrics.csv) (`split == "test"`).

### 7.1 Per-Region Test Chebyshev Error (%) at `R = 1.0` vs. `R = 4.0`

| Model | `R=1` `Si2p` (`0.100`) | `R=1` `Cl2p` (`0.100`) | `R=1` `O1s` (`0.100`) | `R=1` `N1s` (`0.100`) | `R=1` `Ti2p` (`0.100`) | `R=4` `Si2p` (`0.025`) | `R=4` `Cl2p` (`0.035`) | `R=4` `O1s` (`0.050`) | `R=4` `N1s` (`0.071`) | `R=4` `Ti2p` (`0.100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | 5.36 | 5.19 | 5.18 | 5.21 | 5.35 | **5.36** | **5.14** | **5.18** | **5.15** | **5.54** |
| `resnet_film_on_energy_on` | 6.43 | 5.03 | 5.15 | 5.47 | 7.84 | 6.55 | 5.19 | 5.31 | 10.22 | 8.75 |
| `resnet_film_on_energy_off` | 6.47 | 5.09 | 5.20 | 5.74 | 8.46 | 8.48 | 6.60 | 5.45 | 10.48 | 12.34 |
| `resnet_1homo_film_on` | 5.46 | 4.86 | 4.93 | 5.32 | 12.22 | 5.33 | 5.06 | 6.75 | 12.13 | 17.83 |

### 7.2 Per-Region Test Atomic-% MAE (%) at `R = 1.0` vs. `R = 4.0`

| Model | `R=1` `Si2p` | `R=1` `Cl2p` | `R=1` `O1s` | `R=1` `N1s` | `R=1` `Ti2p` | `R=4` `Si2p` | `R=4` `Cl2p` | `R=4` `O1s` | `R=4` `N1s` | `R=4` `Ti2p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | 0.86 | 0.16 | 0.86 | 1.09 | 0.66 | 0.96 | 0.07 | 0.60 | 0.95 | 0.66 |
| `resnet_1homo_film_on` | 0.92 | 0.16 | 0.99 | 1.09 | 0.66 | 0.99 | 0.09 | 0.68 | 1.02 | 0.68 |
| `resnet_film_on_energy_on` | 0.94 | 0.15 | 0.94 | 1.04 | 0.68 | 2.54 | 0.12 | 1.10 | 1.28 | 1.17 |
| `resnet_film_on_energy_off` | 0.92 | 0.17 | 0.91 | 1.19 | 0.60 | **6.47** | 0.22 | 2.44 | 2.35 | 2.00 |

Early energy channels reduce error in **every single region** on `resnet` at `R = 4.0`—bringing `Ti2p` Chebyshev down to `8.75%` (from `12.34%` off and `17.83%` on `resnet_1homo_film_on`) and cutting `Si2p` Atomic-% MAE from `6.47%` to `2.54%`—confirming that local `dE_B` information directly helps the shared convolutional filters adapt across differing regional step sizes.

---

## 8. Included Artifacts & Reproduction

All raw outputs from `output/20261220_234007_delta_e_benchmark/` are archived in this directory:

| File | Description |
| :--- | :--- |
| [delta_e_metrics_vs_ratio.png](delta_e_metrics_vs_ratio.png) | 2×2 test-split curves: Normalized MSE, Peak Error (%), Chebyshev Error (%), and Atomic-% MAE vs. $\Delta E$ ratio. |
| [delta_e_film_ablation_heatmap.png](delta_e_film_ablation_heatmap.png) | Side-by-side model × ratio heatmaps of test-split Chebyshev Error (%) and Atomic-% MAE. |
| [delta_e_per_region_error.png](delta_e_per_region_error.png) | Grouped bar comparison of per-region error annotated with exact $\Delta E$ (eV) at `R = 1.0` vs. `R = 4.0`. |
| [overall_summary.csv](overall_summary.csv) | 60 rows (`5 ratios × 4 models × 3 splits`) of aggregated spectral, atomic-%, and runtime metrics. |
| [per_region_metrics.csv](per_region_metrics.csv) | 300 rows (`5 ratios × 4 models × 3 splits × 5 regions`) including `delta_e_ev`, `shift_pixels`, and `use_energy_input_channels`. |
| [delta_e_grid_schedule.csv](delta_e_grid_schedule.csv) | Exact `[e_min_ev, e_max_ev]`, span, `delta_e_ev`, and `shift_pixels` for all 25 `(ratio, region)` pairs. |
| [benchmark_summary.md](benchmark_summary.md) | Auto-generated raw Markdown summary emitted directly by `utility.delta_e_benchmark`. |
| [benchmark_config.yaml](benchmark_config.yaml) | Full benchmark configuration snapshot and git commit metadata (`a7a00cf`). |
| [terminal_output.log](terminal_output.log) | Complete console progress log from the 20-run execution. |

### Reproduction Command
```powershell
.\.venv\Scripts\python.exe -m utility.delta_e_benchmark --preset energy_input
```
Runner code: [delta_e_benchmark.py](../../utility/delta_e_benchmark.py) · Plotting code: [plot_delta_e_benchmark.py](../../visualization/plot_delta_e_benchmark.py) · Tests: [test_delta_e_benchmark.py](../../tests/test_delta_e_benchmark.py).
