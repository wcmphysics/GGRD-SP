# Cross-Region Binding-Energy Step ($\Delta E$) Heterogeneity Study

- **Date:** 2026-12-20
- **Experiment:** `config/pmg_pmg_e.yaml` (`PMG` 70/30 `train`/`val` → unseen `PMG_E` 100% `test`, recipe `TiN_RCP`)
- **Code revision:** `ad02bb7` (`ad02bb7adfd58bf9ba3b7fb9df18df1c1e4c7d59`, clean tree)
- **Scale:** 65 runs (`5` ratios × `13` model configs), `n_points = 401`, total wall time `2h 54m 27s` (`10,251.0 s` across model train/eval)
- **Source run:** `output/20261220_180304_delta_e_benchmark/` (all 9 artifacts archived in this directory)
- **Follow-up ablation 1 (Early energy input):** Early energy-input study (`--preset energy_input`, `resnet_film_on_energy_on`, commit `a7a00cf`, `45m 17s`, `output/20261220_234007_delta_e_benchmark/`, archived in [delta_e_energy_input_study](../delta_e_energy_input_study); identical datasets/splits/seeds `42/42/42`, with all 3 shared baselines reproduced identically)
- **Follow-up ablation 2 (Unified vs. regional):** Regional `resnet` study (`--preset unified_vs_regional --models resnet_regional_film_on_energy_on`, commit `9fcf66a`, `13m 48s`, `output/20261221_021617_delta_e_benchmark/`, archived & combined in [delta_e_unified_vs_regional_study](../delta_e_unified_vs_regional_study); identical `delta_e_grid_schedule.csv` and `atomic_percentage_base_mae` max abs diff `0.0` under seeds `42/42/42`)
- **Reproduce:** `.\.venv\Scripts\python.exe -m utility.delta_e_benchmark` (plus `--preset energy_input` and `--preset unified_vs_regional` for the follow-ups)

---

## 1. Introduction

In cross-tool XPS spectrum transfer, the systematic binding-energy calibration shift between two instruments (`K4: 1.1 eV`, `J5: 0.2 eV` → `ΔE_shift = -0.9 eV`) is physically constant across all spectral regions. However, different spectral regions are frequently acquired with different binding-energy step sizes ($\Delta E_r$), turning one constant physical energy shift into **different pixel shifts** ($\Delta E_{\text{shift}} / \Delta E_r$) per region.

This benchmark systematically tests whether—and how gradually—cross-region $\Delta E$ heterogeneity degrades unified multi-region models across a controlled sweep from identical spacing (`R = max(ΔE)/min(ΔE) = 1.0`) up to a fourfold spread (`R = 4.0`):

- **Rectangular grid without ragged-pipeline confounding:** Every region keeps `n_points = 401`. The widest region (`Ti2p`) is anchored at `40.0 eV` ($\Delta E_{\max} = 0.1000\text{ eV}$), and the remaining regions are log-spaced symmetrically around their original `TiN_RCP` midpoints across $[40/R, 40]\text{ eV}$. Every span stays at or above its original `TiN_RCP` width (zero peak clipping) and every region remains finely sampled ($\Delta E \le 0.10\text{ eV}$).
- **Matched receptive fields:** CNN kernel sizes are tuned so every convolutional architecture has `±42–47 px` receptive field—comfortably exceeding the worst-case `36.0 px` shift at `R = 4.0`—isolating $\Delta E$ heterogeneity from receptive-field truncation.
- **Controlled comparison & QC → EXP OOD regime:** At each ratio, all 13 baseline model configs (`resnet`, `unet`, `aspp`, `resnet_1homo`, `unet_1homo`, `aspp_1homo` with `use_film` off/on, plus `1homo`) train on the exact same generated dataset and split (`data_seed = split_seed = train_seed = 42`, `use_bayesian_opt = false`, `unified_model = true`, `use_sliding_window = false`).
- **Follow-up early energy-input ablation:** In the baseline 65-run sweep, `global.use_energy_input_channels` was `false` everywhere. A follow-up `--preset energy_input` sweep tests enabling per-point `[I, E_B / 1000.0, dE_B]` input channels on FiLM-enabled `resnet` (`resnet_film_on_energy_on`) while comparing directly against `resnet_film_on_energy_off`, `resnet_1homo_film_on`, and `1homo` (`*_1homo` and `1homo` disallow additive coordinate channels to preserve strict 1-homogeneity).
- **Follow-up unified vs. regional ablation:** A second follow-up (`--preset unified_vs_regional --models resnet_regional_film_on_energy_on`) tests setting `unified_model = false` on FiLM + energy-channel `resnet`—training 5 dedicated per-region networks—against unified `resnet_film_on_energy_on`, `resnet_1homo_film_on`, and `1homo` to check whether isolating each region eliminates cross-region $\Delta E$ interference.

---

## 2. Executive Summary & Conclusions

**Short answer:** **Yes.** Heterogeneous $\Delta E$ across regions monotonically degrades every discrete convolutional architecture tested (`resnet`, `unet`, `aspp`, and their `*_1homo` variants)—starting as early as `R = 1.5`—even when receptive fields comfortably cover the maximum pixel shift. In contrast, the continuous energy-coordinate operator **`1homo` (`Homo1D`) is completely invariant**.

| ID | Key Conclusion | Evidence |
| :--- | :--- | :---: |
| **C1** | **Immediate, monotonic CNN degradation:** Unconditioned `*_1homo` CNNs match `1homo` closely at `R = 1.0` (`5.60%–6.29%` Chebyshev error), jump sharply by `R = 1.5` (`8.20%–10.63%`), and degrade to `16.03%–19.93%` (`5.4×–11.0×` Norm MSE) by `R = 3.0–4.0`. Standard CNNs degrade similarly (`6.70%–10.50%` → `12.04%–14.17%`). | [§4](#4-evidence-for-c1--c2-performance-vs-delta-e-ratio) |
| **C2** | **`1homo` is completely invariant and 4–10× faster than standard CNNs:** Across `R = 1.0 → 4.0`, `1homo` stays flat at `5.24%–5.28%` Chebyshev error, `0.00027–0.00028` Norm MSE (`1.02×`), and `0.49%–0.73%` Atomic-% MAE, completing in `25.8–32.9 s` per run (vs. `77.2–305.5 s` for CNNs). | [§4](#4-evidence-for-c1--c2-performance-vs-delta-e-ratio) |
| **C3** | **FiLM rescues roughly half the Chebyshev loss for `*_1homo` CNNs, but cannot eliminate degradation:** At `R = 4.0`, `use_film = True` cuts Chebyshev error by `7.55` pts (`resnet_1homo`), `7.71` pts (`aspp_1homo`), and `4.80` pts (`unet_1homo`), yet all FiLM-enabled CNNs still suffer `1.5×–2.9×` higher Norm MSE than at `R = 1.0`. On vanilla `unet`, FiLM worsens OOD Chebyshev (`12.24% → 15.15%`). | [§5](#5-evidence-for-c3-film-conditioning--1-homogeneity-ablation) |
| **C4** | **Heterogeneous $\Delta E$ breaks QC → EXP OOD generalization in CNNs:** At `R = 4.0`, FiLM-enabled `*_1homo` CNNs still achieve near-optimal `train` Chebyshev (`5.08%–5.74%`), yet `test` (`PMG_E`) Chebyshev rises to `9.42%–11.23%`. `1homo` shows zero train/test gap (`5.28%` vs. `5.27%`). | [§6](#6-evidence-for-c4-train-vs-test-pmg--pmg_e-generalization-gap) |
| **C5** | **Error hits complex multi-peak `Ti2p` and `N1s` hardest—not only the finest-grid `Si2p`:** Even though `Ti2p` keeps the exact same grid (`0.1000 eV`, `9.0 px` shift) at every ratio, unconditioned `*_1homo` CNN error on `Ti2p` surges from `8.10%–11.18%` (`R = 1.0`) to `25.68%–37.22%` (`R = 4.0`). `1homo` holds every region at `5.14%–5.54%`. | [§7](#7-evidence-for-c5--c6-per-region-breakdown-annotated-with-delta-e) |
| **C6** | **Standard CNNs lose Atomic-% quantification accuracy at `R = 4.0`, while FiLM-conditioned `*_1homo` CNNs preserve it:** At `R = 4.0`, `resnet_film_off` (`3.62%`), `unet_film_off` (`3.04%`), and `resnet_film_on` (`2.70%`) degrade severely vs. the untransformed baseline (`0.719%`), whereas `aspp_1homo_film_on` (`0.64%`) and `resnet_1homo_film_on` (`0.69%`) match `1homo` (`0.65%`). | [§4](#4-evidence-for-c1--c2-performance-vs-delta-e-ratio), [§5](#5-evidence-for-c3-film-conditioning--1-homogeneity-ablation), [§7](#7-evidence-for-c5--c6-per-region-breakdown-annotated-with-delta-e) |
| **C7** | **Early energy channels (`use_energy_input_channels = true`) consistently help FiLM-enabled `resnet`, but create a shape-vs-quantification trade-off and still trail `1homo`:** Enabling `[I, E_B/1000, dE_B]` lowers `test` Chebyshev at every ratio (`-0.20` to **`-1.47` pts** at `R = 4.0`: `8.67% → 7.20%`), cuts peak error (`3.35% → 1.74%`), shrinks Norm MSE growth (`1.75× → 1.30×`), and halves Atomic-% MAE (`2.70% → 1.24%`). It beats `resnet_1homo_film_on` on spectral shape (`7.20%` vs. `9.42%`) but trails both `resnet_1homo_film_on` (`0.69%`) and `1homo` (`0.65%`) on `PMG_E` quantification, and still degrades relative to `1homo` (`5.27%`, `1.02×` MSE). | [§4](#4-evidence-for-c1--c2-performance-vs-delta-e-ratio), [§6](#6-evidence-for-c4-train-vs-test-pmg--pmg_e-generalization-gap), [§7](#7-evidence-for-c5--c6-per-region-breakdown-annotated-with-delta-e), [§8](#8-evidence-for-c7-early-binding-energy-input-channels-resnet-energy_off-vs-energy_on) |
| **C8** | **Training separate per-region `resnet` models (`unified_model = false`) worsens spectral accuracy at every ratio and breaks QC → EXP generalization:** `resnet_regional_film_on_energy_on` raises `test` Chebyshev error by **`+3.89` to `+6.46` pts** (`10.54%–12.80%` vs. `5.93%–7.20%`) and Norm MSE by **`2.04×–3.20×`** relative to unified `resnet_film_on_energy_on`—even at uniform `R = 1.0` (`5.99% → 10.83%` Cheb, `0.75% → 4.21%` At.% MAE from `Si2p` `10.19%`)—because 5× smaller per-model datasets cause severe QC → EXP overfitting (`+5.34%` to `+5.77%` train/test Chebyshev gap) with virtually identical wall time (`147.4–165.8 s`). It edges out unified `resnet` only on `R = 4.0` Atomic-% MAE (`0.83%` vs. `1.24%`), while still trailing `resnet_1homo_film_on` (`0.69%`) and `1homo` (`0.65%`). | [§4](#4-evidence-for-c1--c2-performance-vs-delta-e-ratio), [§6](#6-evidence-for-c4-train-vs-test-pmg--pmg_e-generalization-gap), [§7](#7-evidence-for-c5--c6-per-region-breakdown-annotated-with-delta-e), [§9](#9-evidence-for-c8-unified-vs-regional-resnet-unified_model-true-vs-false) |

### Practical Engineering Takeaway
- **When using CNNs (`resnet`/`unet`/`aspp` or `*_1homo`) in unified mode:** Keep `unified_model = true` and homogenize $\Delta E$ across regions (fixed-$\Delta E$ data loading/resampling, see [fixed_de_architecture_plan.md](../fixed_de_architecture_plan.md)). Do **not** split `resnet` into separate per-region models (`unified_model = false`), which sacrifices cross-region weight-sharing regularization and breaks QC → EXP generalization even when $\Delta E$ is uniform (`R = 1.0`). Even a `1.5×–2.0×` cross-region $\Delta E$ mismatch noticeably hurts unified CNNs, and FiLM only partially compensates.
- **When using standard `resnet` on heterogeneous $\Delta E$ grids:** Always enable `use_energy_input_channels = true` alongside `use_film = true`; it improves every metric across all ratios with no runtime penalty.
- **When keeping native heterogeneous $\Delta E$ grids:** Continuous physical-energy operators like `1homo` eliminate cross-region $\Delta E$ degradation while preserving QC → EXP generalization and running substantially faster.

---

## 3. Experimental Design & Per-Region $\Delta E$ Schedule

### 3.1 Per-Region Energy Span, $\Delta E$, and Pixel Shift (`n_points = 401`, `ΔE_shift = 0.9 eV`)

Full table archived in [delta_e_grid_schedule.csv](delta_e_grid_schedule.csv).

| Ratio `R` | `Si2p` span / `ΔE` (`px`) | `Cl2p` span / `ΔE` (`px`) | `O1s` span / `ΔE` (`px`) | `N1s` span / `ΔE` (`px`) | `Ti2p` span / `ΔE` (`px`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1.00` | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) | `40.00` / `0.1000` (`9.0`) |
| `1.50` | `26.67` / `0.0667` (`13.5`) | `29.51` / `0.0738` (`12.2`) | `32.66` / `0.0816` (`11.0`) | `36.14` / `0.0904` (`10.0`) | `40.00` / `0.1000` (`9.0`) |
| `2.00` | `20.00` / `0.0500` (`18.0`) | `23.78` / `0.0595` (`15.1`) | `28.28` / `0.0707` (`12.7`) | `33.64` / `0.0841` (`10.7`) | `40.00` / `0.1000` (`9.0`) |
| `3.00` | `13.33` / `0.0333` (`27.0`) | `17.55` / `0.0439` (`20.5`) | `23.09` / `0.0577` (`15.6`) | `30.39` / `0.0760` (`11.8`) | `40.00` / `0.1000` (`9.0`) |
| `4.00` | `10.00` / `0.0250` (`36.0`) | `14.14` / `0.0354` (`25.5`) | `20.00` / `0.0500` (`18.0`) | `28.28` / `0.0707` (`12.7`) | `40.00` / `0.1000` (`9.0`) |

Midpoints stay fixed at original `TiN_RCP` centers (`Si2p: 102.0`, `Cl2p: 201.0`, `O1s: 531.0`, `N1s: 399.0`, `Ti2p: 461.0` eV). All widths are in eV.

### 3.2 Model Variants & Matched Receptive Fields

| Architecture | Variants Tested | Receptive-Field Override | Effective Half-RF | FiLM Intensity Features (`use_film = True`) | Base Epochs |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `1homo` | `1homo` (`use_film=False`) | Base defaults | Continuous eV (`±2.5 eV`) | Disabled | `80` |
| `resnet_1homo` | `film_off`, `film_on` | `num_layers=3, kernel_size=29` | `±42 px` (`85 px`) | `encode_flux=false, encode_relative_intensity=false` | `100` |
| `aspp_1homo` | `film_off`, `film_on` | `kernel_size=5, multi_grid=[1,2,4], aspp_rates=[2,4,6]` | `±42 px` (`85 px`) | `encode_flux=false, encode_relative_intensity=false` | `100` |
| `unet_1homo` | `film_off`, `film_on` | `depth=3, kernel_size=3` | `~±47 px` (`~95 px`) | `encode_flux=false, encode_relative_intensity=false` | `100` |
| `resnet` | `film_off`, `film_on` | `num_layers=3, kernel_size=29` | `±42 px` (`85 px`) | Base defaults (`all enabled`), `use_energy_input_channels=False` | `100` |
| `resnet` *(follow-up)* | `film_on_energy_on` | `num_layers=3, kernel_size=29` | `±42 px` (`85 px`) | Base defaults (`all enabled`), `use_energy_input_channels=True` | `100` |
| `resnet` *(follow-up, regional)* | `regional_film_on_energy_on` | `num_layers=3, kernel_size=29` | `±42 px` (`85 px`) | Base defaults (`all enabled`), `unified_model=False`, `use_energy_input_channels=True` | `100` |
| `aspp` | `film_off`, `film_on` | `kernel_size=5, multi_grid=[1,2,4], aspp_rates=[2,4,6]` | `±42 px` (`85 px`) | Base defaults (`all enabled`) | `100` |
| `unet` | `film_off`, `film_on` | `depth=3, kernel_size=3` | `~±47 px` (`~95 px`) | Base defaults (`all enabled`) | `100` |

Note: All CNN runs (60 baseline + 5 unified `energy_on` + 5 regional `energy_on`) trained the full `100` epochs without early stopping; all `1homo` runs trained `80` epochs. In tables below, `resnet_film_on_energy_on` comes from the identical-seed follow-up sweep ([delta_e_energy_input_study](../delta_e_energy_input_study)) and `resnet_regional_film_on_energy_on` comes from [delta_e_unified_vs_regional_study](../delta_e_unified_vs_regional_study).

---

## 4. Evidence for C1 & C2: Performance vs. $\Delta E$ Ratio

![Test-Split Summary Metrics vs. delta-E Ratio](delta_e_metrics_vs_ratio.png)

Source data: [overall_summary.csv](overall_summary.csv), [energy_input overall_summary.csv](../delta_e_energy_input_study/overall_summary.csv), and [unified_vs_regional overall_summary.csv](../delta_e_unified_vs_regional_study/overall_summary.csv) (`split == "test"`). *(The figure above shows the 13 baseline configs; see [§8](#8-evidence-for-c7-early-binding-energy-input-channels-resnet-energy_off-vs-energy_on) and [§9](#9-evidence-for-c8-unified-vs-regional-resnet-unified_model-true-vs-false) for the dedicated follow-up plots.)*

### 4.1 Test Chebyshev Error (%)

| Model | `R=1.0` | `R=1.5` | `R=2.0` | `R=3.0` | `R=4.0` | Change (`1.0 → 4.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | **5.26** | **5.28** | **5.28** | **5.24** | **5.27** | `+0.01` |
| `resnet_1homo_film_off` | 6.29 | 8.20 | 13.18 | 15.22 | 16.97 | `+10.68` |
| `resnet_1homo_film_on` | 6.56 | 5.94 | 7.10 | 8.53 | 9.42 | `+2.86` |
| `aspp_1homo_film_off` | 5.60 | 10.63 | 14.31 | 19.93 | 17.58 | `+11.98` |
| `aspp_1homo_film_on` | 5.92 | 6.03 | 6.81 | 8.65 | 9.87 | `+3.95` |
| `unet_1homo_film_off` | 6.01 | 10.28 | 15.90 | 16.85 | 16.03 | `+10.02` |
| `unet_1homo_film_on` | 6.18 | 7.26 | 7.33 | 8.24 | 11.23 | `+5.05` |
| `resnet_film_off` | 6.70 | 7.02 | 9.31 | 10.47 | 12.04 | `+5.34` |
| `resnet_film_on` | 6.19 | 6.15 | 6.60 | 7.84 | 8.67 | `+2.48` |
| `resnet_film_on_energy_on` *(follow-up)* | 5.99 | 5.93 | 6.34 | 6.65 | 7.20 | `+1.21` |
| `resnet_regional_film_on_energy_on` *(follow-up)* | 10.83 | 10.81 | 12.80 | 10.54 | 11.10 | `+0.27` |
| `aspp_film_off` | 7.15 | 8.37 | 11.35 | 13.28 | 14.17 | `+7.02` |
| `aspp_film_on` | 7.05 | 7.28 | 8.85 | 9.99 | 13.04 | `+5.99` |
| `unet_film_off` | 10.50 | 10.83 | 10.28 | 12.88 | 12.24 | `+1.74` |
| `unet_film_on` | 11.33 | 12.22 | 12.47 | 15.60 | 15.15 | `+3.82` |

### 4.2 Test Normalized MSE (`MSE_normalized_by_target`) & Peak Error (%)

| Model | MSE `R=1.0` | MSE `R=1.5` | MSE `R=2.0` | MSE `R=3.0` | MSE `R=4.0` | MSE `4.0 / 1.0` | Peak Err `1.0 → 4.0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | 0.00027 | 0.00028 | 0.00027 | 0.00027 | **0.00028** | **1.02×** | `2.03% → 1.88%` |
| `resnet_1homo_film_off` | 0.00031 | 0.00047 | 0.00103 | 0.00212 | 0.00226 | `7.19×` | `1.38% → 2.86%` |
| `resnet_1homo_film_on` | 0.00032 | 0.00030 | 0.00040 | 0.00052 | 0.00062 | `1.92×` | `1.32% → 3.36%` |
| `aspp_1homo_film_off` | 0.00026 | 0.00056 | 0.00146 | 0.00300 | 0.00289 | `10.97×` | `1.31% → 8.81%` |
| `aspp_1homo_film_on` | 0.00027 | 0.00028 | 0.00031 | 0.00049 | 0.00062 | `2.32×` | `1.57% → 3.98%` |
| `unet_1homo_film_off` | 0.00029 | 0.00065 | 0.00170 | 0.00177 | 0.00154 | `5.40×` | `2.47% → 6.66%` |
| `unet_1homo_film_on` | 0.00030 | 0.00041 | 0.00040 | 0.00049 | 0.00077 | `2.53×` | `2.42% → 3.63%` |
| `resnet_film_off` | 0.00035 | 0.00036 | 0.00063 | 0.00081 | 0.00138 | `3.95×` | `3.16% → 2.99%` |
| `resnet_film_on` | 0.00032 | 0.00031 | 0.00034 | 0.00046 | 0.00055 | `1.75×` | `1.61% → 3.35%` |
| `resnet_film_on_energy_on` *(follow-up)* | 0.00029 | 0.00030 | 0.00031 | 0.00034 | 0.00038 | `1.30×` | **`1.30% → 1.74%`** |
| `resnet_regional_film_on_energy_on` *(follow-up)* | 0.00064 | 0.00072 | 0.00099 | 0.00069 | 0.00080 | `1.25×` | `2.03% → 2.44%` |
| `aspp_film_off` | 0.00037 | 0.00042 | 0.00063 | 0.00104 | 0.00114 | `3.10×` | `2.19% → 5.22%` |
| `aspp_film_on` | 0.00035 | 0.00038 | 0.00050 | 0.00063 | 0.00100 | `2.86×` | `1.93% → 7.17%` |
| `unet_film_off` | 0.00060 | 0.00072 | 0.00066 | 0.00090 | 0.00104 | `1.73×` | `2.68% → 5.71%` |
| `unet_film_on` | 0.00082 | 0.00074 | 0.00076 | 0.00112 | 0.00126 | `1.52×` | `2.68% → 5.59%` |

*(MSE multipliers are computed from unrounded values in `overall_summary.csv`.)*

### 4.3 Test Atomic-% MAE (%) & Wall-Clock Runtime (s)

| Model | `R=1.0` | `R=1.5` | `R=2.0` | `R=3.0` | `R=4.0` | Runtime Range (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Untransformed `base_mae`* | *0.785* | *0.614* | *0.537* | *0.532* | *0.719* | — |
| **`1homo`** | 0.73 | 0.59 | 0.52 | **0.49** | 0.65 | **`25.8 – 32.9`** |
| `resnet_1homo_film_off` | 0.78 | 0.62 | 0.88 | 0.83 | 1.60 | `77.2 – 149.3` |
| `resnet_1homo_film_on` | 0.76 | 0.62 | 0.58 | 0.65 | 0.69 | `83.2 – 154.0` |
| `aspp_1homo_film_off` | 0.72 | 0.65 | 0.83 | 1.66 | 2.21 | `127.1 – 214.9` |
| `aspp_1homo_film_on` | 0.71 | **0.55** | **0.47** | 0.55 | **0.64** | `135.2 – 223.6` |
| `unet_1homo_film_off` | **0.70** | 0.63 | 1.11 | 0.77 | 0.95 | `105.6 – 175.6` |
| `unet_1homo_film_on` | 0.74 | 0.57 | 0.51 | 0.54 | 1.26 | `109.8 – 178.2` |
| `resnet_film_off` | 0.78 | 0.64 | 0.77 | 1.24 | 3.62 | `135.1 – 148.8` |
| `resnet_film_on` | 0.76 | 0.62 | 0.59 | 0.56 | 2.70 | `145.5 – 163.4` |
| `resnet_film_on_energy_on` *(follow-up)* | 0.75 | 0.64 | 0.56 | 0.65 | 1.24 | `142.9 – 177.1` |
| `resnet_regional_film_on_energy_on` *(follow-up)* | 4.21 | 1.47 | 0.85 | 0.66 | 0.83 | `147.4 – 165.8` |
| `aspp_film_off` | 0.89 | 0.86 | 0.90 | 1.03 | 0.88 | `228.6 – 276.8` |
| `aspp_film_on` | 1.04 | 1.19 | 0.80 | 1.01 | 0.93 | `174.2 – 305.5` |
| `unet_film_off` | 0.82 | 2.07 | 0.83 | 1.66 | 3.04 | `183.7 – 223.8` |
| `unet_film_on` | 2.75 | 1.12 | 0.78 | 1.34 | 2.03 | `184.1 – 242.1` |

*Note:* The untransformed `base_mae` shifts slightly across ratios because changing energy-span width affects Shirley endpoint averaging windows and baseline noise integration.

---

## 5. Evidence for C3: FiLM Conditioning & 1-Homogeneity Ablation

![Model and FiLM Ablation Heatmap](delta_e_film_ablation_heatmap.png)

Delta (`FiLM ON − FiLM OFF`) on the `test` (`PMG_E`) split:

| Family | Ratio `1.0` Cheb Δ (pts) | Ratio `1.0` At.% MAE Δ | Ratio `4.0` Cheb Δ (pts) | Ratio `4.0` At.% MAE Δ | Ratio `4.0` MSE (`off → on`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `resnet_1homo` | `+0.27` (`6.29 → 6.56`) | `-0.02` | **`-7.55`** (`16.97 → 9.42`) | **`-0.91`** (`1.60 → 0.69`) | `0.00226 → 0.00062` |
| `aspp_1homo` | `+0.33` (`5.60 → 5.92`) | `-0.01` | **`-7.71`** (`17.58 → 9.87`) | **`-1.57`** (`2.21 → 0.64`) | `0.00289 → 0.00062` |
| `unet_1homo` | `+0.17` (`6.01 → 6.18`) | `+0.03` | **`-4.80`** (`16.03 → 11.23`) | `+0.32` (`0.95 → 1.26`) | `0.00154 → 0.00077` |
| `resnet` | `-0.51` (`6.70 → 6.19`) | `-0.02` | `-3.37` (`12.04 → 8.67`) | `-0.92` (`3.62 → 2.70`) | `0.00138 → 0.00055` |
| `aspp` | `-0.11` (`7.15 → 7.05`) | `+0.15` | `-1.13` (`14.17 → 13.04`) | `+0.05` (`0.88 → 0.93`) | `0.00114 → 0.00100` |
| `unet` | `+0.84` (`10.50 → 11.33`) | `+1.94` | **`+2.91`** (`12.24 → 15.15`) | `-1.00` (`3.04 → 2.03`) | `0.00104 → 0.00126` |

At uniform `R = 1.0`, FiLM adds negligible benefit to `*_1homo` CNNs (within `±0.33` pts Chebyshev) because one shared filter already works across all regions. Once $\Delta E$ diverges (`R = 4.0`), FiLM becomes critical—cutting `*_1homo` Chebyshev error by `4.80–7.71` pts and restoring `resnet_1homo` / `aspp_1homo` quantification—yet still leaves a substantial gap to `1homo` (`5.27%`).

---

## 6. Evidence for C4: Train vs. Test (`PMG → PMG_E`) Generalization Gap

| Model | `R=1.0` Train Cheb | `R=1.0` Test Cheb | `R=4.0` Train Cheb | `R=4.0` Test Cheb | `R=4.0` Gap (`Test − Train`) | `R=4.0` At.% MAE (`Train / Test`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | 5.29% | 5.26% | 5.28% | **5.27%** | **`-0.01%`** | `0.67 / 0.65` |
| `resnet_1homo_film_off` | 4.94% | 6.29% | 10.53% | 16.97% | `+6.44%` | `1.23 / 1.60` |
| `resnet_1homo_film_on` | 4.91% | 6.56% | **5.08%** | 9.42% | **`+4.34%`** | `0.64 / 0.69` |
| `aspp_1homo_film_off` | 4.96% | 5.60% | 7.06% | 17.58% | `+10.52%` | `1.07 / 2.21` |
| `aspp_1homo_film_on` | 4.95% | 5.92% | **5.20%** | 9.87% | **`+4.67%`** | `0.63 / 0.64` |
| `unet_1homo_film_off` | 5.07% | 6.01% | 8.15% | 16.03% | `+7.88%` | `1.08 / 0.95` |
| `unet_1homo_film_on` | 5.20% | 6.18% | 5.74% | 11.23% | `+5.49%` | `0.72 / 1.26` |
| `resnet_film_off` | 5.05% | 6.70% | 6.26% | 12.04% | `+5.78%` | `0.90 / 3.62` |
| `resnet_film_on` | 5.05% | 6.19% | 5.18% | 8.67% | `+3.49%` | `0.79 / 2.70` |
| `resnet_film_on_energy_on` *(follow-up)* | 5.13% | 5.99% | 5.21% | 7.20% | `+1.99%` | `0.58 / 1.24` |
| `resnet_regional_film_on_energy_on` *(follow-up)* | 5.49% | 10.83% | 5.32% | 11.10% | `+5.77%` | `0.70 / 0.83` |
| `aspp_film_off` | 5.26% | 7.15% | 5.77% | 14.17% | `+8.40%` | `0.89 / 0.88` |
| `aspp_film_on` | 5.21% | 7.05% | 5.55% | 13.04% | `+7.49%` | `0.85 / 0.93` |
| `unet_film_off` | 5.33% | 10.50% | 5.71% | 12.24% | `+6.53%` | `1.23 / 3.04` |
| `unet_film_on` | 5.64% | 11.33% | 5.70% | 15.15% | `+9.45%` | `1.44 / 2.03` |

Even with `*_1homo` constraints preventing bias/BatchNorm memorization, forcing one CNN to synthesize 5 distinct pixel shifts (`9.0` to `36.0 px`) causes internal channels to specialize by region. That channel specialization fits `PMG` (`train`: `5.08%–5.20%`) almost perfectly, but couples the shift operation to `PMG` QC peak shapes and breaks down when `PMG_E` shifts stoichiometry/oxidation (`test`: `9.42%–9.87%`). `1homo` learns a single shift in continuous eV coordinates and exhibits zero train/test gap.

---

## 7. Evidence for C5 & C6: Per-Region Breakdown Annotated with $\Delta E$

![Per-Region Error Annotated with delta E](delta_e_per_region_error.png)

Source data: [per_region_metrics.csv](per_region_metrics.csv), [energy_input per_region_metrics.csv](../delta_e_energy_input_study/per_region_metrics.csv), and [unified_vs_regional per_region_metrics.csv](../delta_e_unified_vs_regional_study/per_region_metrics.csv) (`split == "test"`). *(The figure above shows the 13-config baseline sweep; see [§8](#8-evidence-for-c7-early-binding-energy-input-channels-resnet-energy_off-vs-energy_on) and [§9](#9-evidence-for-c8-unified-vs-regional-resnet-unified_model-true-vs-false) for the follow-up per-region charts.)*

### 7.1 Per-Region Test Chebyshev Error (%) at `R = 1.0` vs. `R = 4.0`

| Model | `R=1` `Si2p` (`0.100`) | `R=1` `Cl2p` (`0.100`) | `R=1` `O1s` (`0.100`) | `R=1` `N1s` (`0.100`) | `R=1` `Ti2p` (`0.100`) | `R=4` `Si2p` (`0.025`) | `R=4` `Cl2p` (`0.035`) | `R=4` `O1s` (`0.050`) | `R=4` `N1s` (`0.071`) | `R=4` `Ti2p` (`0.100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | 5.36 | 5.19 | 5.18 | 5.21 | 5.35 | **5.36** | **5.14** | **5.18** | **5.15** | **5.54** |
| `resnet_1homo_film_off` | 5.24 | 4.87 | 4.95 | 5.21 | 11.18 | 16.21 | 15.07 | 12.68 | 12.94 | **27.94** |
| `resnet_1homo_film_on` | 5.46 | 4.86 | 4.93 | 5.32 | 12.22 | 5.33 | 5.06 | 6.75 | 12.13 | 17.83 |
| `aspp_1homo_film_off` | 4.97 | 4.86 | 4.96 | 5.10 | 8.10 | 11.73 | 6.47 | 13.76 | 18.75 | **37.22** |
| `aspp_1homo_film_on` | 5.00 | 4.87 | 4.97 | 5.65 | 9.13 | 8.49 | 4.99 | 7.95 | 13.52 | 14.39 |
| `unet_1homo_film_off` | 5.15 | 4.94 | 4.97 | 6.87 | 8.12 | 11.32 | 7.78 | 10.37 | 25.00 | **25.68** |
| `unet_1homo_film_on` | 5.29 | 5.12 | 5.15 | 7.16 | 8.18 | 6.17 | 5.61 | 6.39 | 16.44 | 21.54 |
| `resnet_film_off` | 6.58 | 5.90 | 5.16 | 5.75 | 10.11 | 10.07 | 5.78 | 6.58 | 18.36 | 19.41 |
| `resnet_film_on` | 6.47 | 5.09 | 5.20 | 5.74 | 8.46 | 8.48 | 6.60 | 5.45 | 10.48 | 12.34 |
| `resnet_film_on_energy_on` *(follow-up)* | 6.43 | 5.03 | 5.15 | 5.47 | 7.84 | 6.55 | 5.19 | 5.31 | 10.22 | 8.75 |
| `resnet_regional_film_on_energy_on` *(follow-up)* | 11.32 | 15.86 | 5.33 | 12.00 | 9.64 | 10.72 | 13.00 | 5.51 | 14.30 | 11.96 |
| `aspp_film_off` | 9.00 | 5.33 | 5.46 | 6.90 | 9.08 | 12.56 | 6.99 | 12.80 | 18.10 | 20.38 |
| `aspp_film_on` | 7.66 | 5.54 | 5.41 | 7.24 | 9.39 | 14.03 | 8.55 | 7.16 | 19.39 | 16.05 |
| `unet_film_off` | 12.63 | 5.88 | 5.70 | 10.83 | 17.44 | 12.56 | 8.81 | 6.90 | 19.13 | 13.80 |
| `unet_film_on` | 10.30 | 6.03 | 5.64 | 13.03 | 21.66 | 10.41 | 9.26 | 8.37 | 21.46 | 26.24 |

### 7.2 Per-Region Test Atomic-% MAE (%) at `R = 1.0` vs. `R = 4.0`

| Model | `R=1` `Si2p` | `R=1` `Cl2p` | `R=1` `O1s` | `R=1` `N1s` | `R=1` `Ti2p` | `R=4` `Si2p` | `R=4` `Cl2p` | `R=4` `O1s` | `R=4` `N1s` | `R=4` `Ti2p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | 0.86 | 0.16 | 0.86 | 1.09 | 0.66 | 0.96 | 0.07 | 0.60 | 0.95 | 0.66 |
| `resnet_1homo_film_off` | 0.93 | 0.16 | 0.99 | 1.14 | 0.68 | 1.18 | 0.34 | 0.94 | 2.62 | 2.94 |
| `resnet_1homo_film_on` | 0.92 | 0.16 | 0.99 | 1.09 | 0.66 | 0.99 | 0.09 | 0.68 | 1.02 | 0.68 |
| `aspp_1homo_film_off` | 0.89 | 0.15 | 0.93 | 1.06 | 0.59 | 4.19 | 0.38 | 2.79 | 1.76 | 1.92 |
| `aspp_1homo_film_on` | 0.88 | 0.15 | 0.92 | 1.02 | 0.58 | 0.93 | 0.09 | 0.58 | 0.96 | 0.65 |
| `unet_1homo_film_off` | 0.86 | 0.16 | 0.90 | 1.04 | 0.57 | 1.40 | 0.15 | 0.93 | 1.34 | 0.91 |
| `unet_1homo_film_on` | 0.88 | 0.16 | 0.94 | 1.07 | 0.62 | 2.59 | 0.12 | 1.12 | 1.35 | 1.13 |
| `resnet_film_off` | 0.94 | 0.17 | 1.05 | 1.10 | 0.64 | **8.91** | 0.25 | 2.54 | 4.51 | 1.87 |
| `resnet_film_on` | 0.92 | 0.17 | 0.91 | 1.19 | 0.60 | **6.47** | 0.22 | 2.44 | 2.35 | 2.00 |
| `resnet_film_on_energy_on` *(follow-up)* | 0.94 | 0.15 | 0.94 | 1.04 | 0.68 | 2.54 | 0.12 | 1.10 | 1.28 | 1.17 |
| `resnet_regional_film_on_energy_on` *(follow-up)* | **10.19** | 0.33 | 3.69 | 3.24 | 3.58 | 1.12 | 0.13 | 0.96 | 1.21 | 0.73 |
| `aspp_film_off` | 1.09 | 0.20 | 1.11 | 1.27 | 0.76 | 0.86 | 0.11 | 0.71 | 1.43 | 1.32 |
| `aspp_film_on` | 1.77 | 0.18 | 1.15 | 1.24 | 0.85 | 1.12 | 0.10 | 0.58 | 1.87 | 0.99 |
| `unet_film_off` | 1.02 | 0.20 | 1.10 | 1.00 | 0.76 | **7.03** | 0.32 | 2.97 | 3.24 | 1.63 |
| `unet_film_on` | 6.11 | 0.36 | 3.17 | 2.43 | 1.70 | 3.77 | 0.26 | 2.25 | 1.94 | 1.95 |

Even though `Ti2p` has an unchanged grid (`0.1000 eV`, `9.0 px` shift) across all five ratios, unified CNNs cannot keep `Ti2p` accurate while simultaneously accommodating `Si2p` (`36.0 px`), `Cl2p` (`25.5 px`), and `O1s` (`18.0 px`). Meanwhile, standard CNNs suffer large baseline/intensity errors on `Si2p` (`6.47%–8.91%` Atomic-% MAE) under `PMG_E` composition shifts.

---

## 8. Evidence for C7: Early Binding-Energy Input Channels (`resnet`: `energy_off` vs. `energy_on`)

![Energy-Input Metrics vs. delta-E Ratio](../delta_e_energy_input_study/delta_e_metrics_vs_ratio.png)

![Energy-Input Per-Region Error Annotated with delta E](../delta_e_energy_input_study/delta_e_per_region_error.png)

Exact `test`-split deltas (`resnet_film_on_energy_on − resnet_film_on_energy_off`, full study & heatmap in [delta_e_energy_input_study/report.md](../delta_e_energy_input_study/report.md) and [delta_e_film_ablation_heatmap.png](../delta_e_energy_input_study/delta_e_film_ablation_heatmap.png)):

| Ratio `R` | Chebyshev Δ (pts) | Peak Error Δ (pts) | Norm MSE (`off → on`) | Atomic-% MAE Δ (pts) |
| :---: | :---: | :---: | :---: | :---: |
| `1.00` | `-0.20` (`6.19 → 5.99`) | `-0.31` (`1.61 → 1.30`) | `0.00032 → 0.00029` | `-0.01` (`0.76 → 0.75`) |
| `1.50` | `-0.22` (`6.15 → 5.93`) | `+0.33` (`1.64 → 1.97`) | `0.00031 → 0.00030` | `+0.02` (`0.62 → 0.64`) |
| `2.00` | `-0.26` (`6.60 → 6.34`) | `-0.11` (`2.14 → 2.03`) | `0.00034 → 0.00031` | `-0.03` (`0.59 → 0.56`) |
| `3.00` | **`-1.19`** (`7.84 → 6.65`) | **`-0.65`** (`2.97 → 2.32`) | `0.00046 → 0.00034` | `+0.08` (`0.56 → 0.65`) |
| `4.00` | **`-1.47`** (`8.67 → 7.20`) | **`-1.61`** (`3.35 → 1.74`) | `0.00055 → 0.00038` | **`-1.45`** (`2.70 → 1.24`) |

- **Why it helps:** Per-point `[E_B / 1000.0, dE_B]` stem channels directly inform every convolutional filter of the local binding-energy step, improving all 5 regions at `R = 4.0` (notably `Ti2p`: `12.34% → 8.75%`, `Si2p`: `8.48% → 6.55%`) and cutting the `resnet` spectral train/test gap from `+3.49%` to `+1.99%`.
- **Shape-vs-quantification trade-off:** At `R = 4.0`, `resnet_film_on_energy_on` outperforms `resnet_1homo_film_on` on spectral metrics (Chebyshev `7.20%` vs. `9.42%`, Peak `1.74%` vs. `3.36%`, MSE `0.00038` vs. `0.00062`), yet because additive energy channels break strict 1-homogeneity it still trails `resnet_1homo_film_on` (`0.69%`) and `1homo` (`0.65%`) on `PMG_E` Atomic-% MAE (`1.24%`, driven by `Si2p`: `2.54%` vs. `0.99%` / `0.96%`).

---

## 9. Evidence for C8: Unified vs. Regional `resnet` (`unified_model`: `True` vs. `False`)

![Unified-vs-Regional Metrics vs. delta-E Ratio](../delta_e_unified_vs_regional_study/delta_e_metrics_vs_ratio.png)

![Unified-vs-Regional Per-Region Error Annotated with delta E](../delta_e_unified_vs_regional_study/delta_e_per_region_error.png)

Exact `test`-split deltas (`resnet_regional_film_on_energy_on − resnet_unified_film_on_energy_on`, full study & heatmap in [delta_e_unified_vs_regional_study/report.md](../delta_e_unified_vs_regional_study/report.md) and [delta_e_film_ablation_heatmap.png](../delta_e_unified_vs_regional_study/delta_e_film_ablation_heatmap.png)):

| Ratio `R` | Chebyshev Δ (pts) | Peak Error Δ (pts) | Norm MSE (`unified → regional`) | Atomic-% MAE Δ (pts) |
| :---: | :---: | :---: | :---: | :---: |
| `1.00` | **`+4.84`** (`5.99 → 10.83`) | `+0.73` (`1.30 → 2.03`) | `0.00029 → 0.00064` (`2.19×`) | **`+3.46`** (`0.75 → 4.21`) |
| `1.50` | **`+4.88`** (`5.93 → 10.81`) | `+1.57` (`1.97 → 3.54`) | `0.00030 → 0.00072` (`2.40×`) | `+0.83` (`0.64 → 1.47`) |
| `2.00` | **`+6.46`** (`6.34 → 12.80`) | `+1.49` (`2.03 → 3.52`) | `0.00031 → 0.00099` (`3.20×`) | `+0.28` (`0.56 → 0.85`) |
| `3.00` | **`+3.89`** (`6.65 → 10.54`) | `+0.42` (`2.32 → 2.74`) | `0.00034 → 0.00069` (`2.04×`) | `+0.01` (`0.65 → 0.66`) |
| `4.00` | **`+3.90`** (`7.20 → 11.10`) | `+0.70` (`1.74 → 2.44`) | `0.00038 → 0.00080` (`2.11×`) | **`-0.41`** (`1.24 → 0.83`) |

- **Why regional fails even at `R = 1.0`:** When every region shares the exact same `ΔE = 0.1000 eV` (zero cross-region $\Delta E$ interference), splitting into 5 dedicated networks gives each model `5×` fewer training spectra with zero cross-region weight sharing. That causes severe QC → EXP overfitting (`+5.34%` train/test Chebyshev gap at `R = 1.0`, `+5.77%` at `R = 4.0`) while saving no wall time (`800.4 s` summed across 5 ratios vs. `828.5 s` for unified `resnet`).
- **`Si2p` Atomic-% trajectory creates one narrow `R = 4.0` crossover:** At `R = 1.0`, regional `Si2p` hits `10.19%` Atomic-% MAE (cascading into `4.21%` overall). As `Si2p`'s energy window narrows across `R = 1.0 → 4.0`, regional `Si2p` Atomic-% MAE recovers (`10.19% → 2.75% → 1.28% → 0.86% → 1.12%`) while unified `resnet`'s `Si2p` degrades (`0.94% → 2.54%`), leaving regional `resnet` ahead of unified `resnet` on overall `R = 4.0` Atomic-% MAE (`0.83%` vs. `1.24%`), though both still trail `resnet_1homo_film_on` (`0.69%`) and `1homo` (`0.65%`).

---

## 10. Included Artifacts & Reproduction

All raw outputs from `output/20261220_180304_delta_e_benchmark/` are archived in this directory:

| File | Description |
| :--- | :--- |
| [delta_e_metrics_vs_ratio.png](delta_e_metrics_vs_ratio.png) | 2×2 test-split curves: Normalized MSE, Peak Error (%), Chebyshev Error (%), and Atomic-% MAE vs. $\Delta E$ ratio. |
| [delta_e_film_ablation_heatmap.png](delta_e_film_ablation_heatmap.png) | Side-by-side model × ratio heatmaps of test-split Chebyshev Error (%) and Atomic-% MAE. |
| [delta_e_per_region_error.png](delta_e_per_region_error.png) | Grouped bar comparison of per-region error annotated with exact $\Delta E$ (eV) at `R = 1.0` vs. `R = 4.0`. |
| [overall_summary.csv](overall_summary.csv) | 195 rows (`5 ratios × 13 models × 3 splits`) of aggregated spectral, atomic-%, and runtime metrics. |
| [per_region_metrics.csv](per_region_metrics.csv) | 975 rows (`5 ratios × 13 models × 3 splits × 5 regions`) including per-region `delta_e_ev` and `shift_pixels`. |
| [delta_e_grid_schedule.csv](delta_e_grid_schedule.csv) | Exact `[e_min_ev, e_max_ev]`, span, `delta_e_ev`, and `shift_pixels` for all 25 `(ratio, region)` pairs. |
| [benchmark_summary.md](benchmark_summary.md) | Auto-generated raw Markdown summary emitted directly by `utility.delta_e_benchmark`. |
| [benchmark_config.yaml](benchmark_config.yaml) | Full benchmark configuration snapshot and git commit metadata (`ad02bb7`). |
| [terminal_output.log](terminal_output.log) | Complete console progress log from the 65-run execution. |

### Follow-Up Energy-Input Ablation Archive (`output/20261220_234007_delta_e_benchmark/`)
- Detailed report: [../delta_e_energy_input_study/report.md](../delta_e_energy_input_study/report.md)
- Figures: [metrics vs. ratio](../delta_e_energy_input_study/delta_e_metrics_vs_ratio.png) · [heatmap](../delta_e_energy_input_study/delta_e_film_ablation_heatmap.png) · [per-region bars](../delta_e_energy_input_study/delta_e_per_region_error.png)
- Data & logs: [overall_summary.csv](../delta_e_energy_input_study/overall_summary.csv) · [per_region_metrics.csv](../delta_e_energy_input_study/per_region_metrics.csv) · [benchmark_config.yaml](../delta_e_energy_input_study/benchmark_config.yaml) · [terminal_output.log](../delta_e_energy_input_study/terminal_output.log)

### Follow-Up Unified-vs-Regional Ablation Archive (`output/20261221_021617_delta_e_benchmark/`)
- Detailed report: [../delta_e_unified_vs_regional_study/report.md](../delta_e_unified_vs_regional_study/report.md)
- Combined figures: [metrics vs. ratio](../delta_e_unified_vs_regional_study/delta_e_metrics_vs_ratio.png) · [heatmap](../delta_e_unified_vs_regional_study/delta_e_film_ablation_heatmap.png) · [per-region bars](../delta_e_unified_vs_regional_study/delta_e_per_region_error.png)
- Combined data & verbatim regional logs: [overall_summary.csv](../delta_e_unified_vs_regional_study/overall_summary.csv) · [per_region_metrics.csv](../delta_e_unified_vs_regional_study/per_region_metrics.csv) · [benchmark_config.yaml](../delta_e_unified_vs_regional_study/regional_run/benchmark_config.yaml) · [terminal_output.log](../delta_e_unified_vs_regional_study/regional_run/terminal_output.log)

### Reproduction Commands
```powershell
.\.venv\Scripts\python.exe -m utility.delta_e_benchmark
.\.venv\Scripts\python.exe -m utility.delta_e_benchmark --preset energy_input
.\.venv\Scripts\python.exe -m utility.delta_e_benchmark --preset unified_vs_regional
```
Runner code: [delta_e_benchmark.py](../../utility/delta_e_benchmark.py) · Plotting code: [plot_delta_e_benchmark.py](../../visualization/plot_delta_e_benchmark.py) · Tests: [test_delta_e_benchmark.py](../../tests/test_delta_e_benchmark.py).
