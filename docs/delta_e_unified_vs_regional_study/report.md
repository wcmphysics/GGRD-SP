# Unified vs. Regional `resnet` Under Cross-Region $\Delta E$ Heterogeneity

- **Date:** 2026-12-21
- **Experiment:** `config/pmg_pmg_e.yaml` (`PMG` 70/30 `train`/`val` → unseen `PMG_E` 100% `test`, recipe `TiN_RCP`)
- **Preset:** `--preset unified_vs_regional` (`resnet_unified_film_on_energy_on`, `resnet_regional_film_on_energy_on`, `resnet_1homo_unified_film_on`, `1homo`)
- **Regional run revision:** `9fcf66a` (`9fcf66a54cc069c88bc9b56a9e65a0a954e6ce5a`, clean tree)
- **Scale:** 20 model-ratio evaluations (`5` ratios × `4` configs), `n_points = 401`, `max_span_ev = 40.0`
- **New regional run:** `output/20261221_021617_delta_e_benchmark/` (`5` runs, wall time `13m 48s`, `800.4 s` model train/eval; archived verbatim in [regional_run/](regional_run/))
- **Reused identical-seed baselines:** [delta_e_energy_input_study/](../delta_e_energy_input_study/) (`data_seed = split_seed = train_seed = 42`; `delta_e_grid_schedule.csv` identical and `atomic_percentage_base_mae` max abs diff `0.0` across all 5 ratios and splits)
- **Previous studies:** [delta_e_heterogeneity_study/report.md](../delta_e_heterogeneity_study/report.md) · [delta_e_energy_input_study/report.md](../delta_e_energy_input_study/report.md)

---

## 1. Introduction

In the [early binding-energy input study](../delta_e_energy_input_study/report.md), turning on `use_energy_input_channels = true` with `use_film = true` substantially improved unified `resnet` under cross-region $\Delta E$ heterogeneity (`R = max(ΔE) / min(ΔE)` from `1.0` to `4.0`), cutting `R = 4.0` Chebyshev error from `8.67% → 7.20%`. However, unified `resnet` still had to share one set of convolutional weights across 5 regions whose $\Delta E$ steps diverge by up to `4×` (`0.0250` to `0.1000 eV`).

This study tests whether **isolating each region in its own dedicated network (`unified_model = false`)** removes cross-region $\Delta E$ interference and outperforms unified `resnet`, unified `resnet_1homo`, and `1homo`:

| Label | `model_type` | `unified_model` | `use_film` | `use_energy_input_channels` | Receptive-Field Overrides | Data Provenance |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `resnet_unified_film_on_energy_on` | `resnet` | `True` | `True` | `True` | `num_layers=3, kernel_size=29` (`±42 px`) | Reused from `delta_e_energy_input_study` |
| `resnet_regional_film_on_energy_on` | `resnet` | `False` | `True` | `True` | `num_layers=3, kernel_size=29` (`±42 px`) | **New** (`output/20261221_021617_delta_e_benchmark`) |
| `resnet_1homo_unified_film_on` | `resnet_1homo` | `True` | `True` | `False` | `num_layers=3, kernel_size=29` (`±42 px`) | Reused from `delta_e_energy_input_study` |
| `1homo` | `1homo` | `True` | `False` | `False` | Base defaults (continuous `±2.5 eV` warp) | Reused from `delta_e_energy_input_study` |

**Provenance & alignment check:** Because `resnet_unified_film_on_energy_on` (formerly `resnet_film_on_energy_on`), `resnet_1homo_unified_film_on` (formerly `resnet_1homo_film_on`), and `1homo` were already run with identical seeds (`42/42/42`), only the 5 new regional runs were executed. Before merging into [overall_summary.csv](overall_summary.csv) and [per_region_metrics.csv](per_region_metrics.csv), `delta_e_grid_schedule.csv` matched identically (`True`) and `atomic_percentage_base_mae` matched exactly (`max abs diff = 0.0`) across all 15 `(ratio, split)` pairs.

---

## 2. Executive Summary & Key Conclusions

**Short answer:** **No — switching `resnet` from `unified_model = true` to `unified_model = false` (5 separate per-region networks) makes spectral fidelity dramatically worse at every $\Delta E$ ratio (`+3.89` to `+6.46` percentage points Chebyshev error, `2.04×–3.20×` Norm MSE), severely harms out-of-distribution `PMG_E` generalization (`Train 5.32–5.49% → Test 10.54–12.80%`), and fails to beat `1homo` on any metric or speed.**

### Headline Test-Split Summary (`PMG_E`, `R = 1.0 → 4.0`)

| Model | Cheb `1.0 → 4.0` (%) | Peak `1.0 → 4.0` (%) | Norm MSE `1.0 → 4.0` (`4.0/1.0`) | At.% MAE `1.0 → 4.0` | Runtime (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | **`5.26 → 5.27`** | `2.03 → 1.88` | **`0.00027 → 0.00028` (`1.02×`)** | **`0.73 → 0.65`** | **`33.4 – 42.1`** |
| `resnet_unified_film_on_energy_on` | `5.99 → 7.20` | **`1.30 → 1.74`** | `0.00029 → 0.00038` (`1.30×`) | `0.75 → 1.24` | `142.9 – 177.1` |
| `resnet_1homo_unified_film_on` | `6.56 → 9.42` | `1.32 → 3.36` | `0.00032 → 0.00062` (`1.92×`) | `0.76 → 0.69` | `153.2 – 162.1` |
| `resnet_regional_film_on_energy_on` | `10.83 → 11.10` | `2.03 → 2.44` | `0.00064 → 0.00080` (`1.25×`) | `4.21 → 0.83` | `147.4 – 165.8` |

*(Untransformed `base_mae` is `0.7848` at `R = 1.0` and `0.7190` at `R = 4.0`. MSE ratios are computed from unrounded values in [overall_summary.csv](overall_summary.csv).)*

### Key Conclusions

| ID | Key Conclusion | Evidence |
| :--- | :--- | :---: |
| **C1** | **Regional `resnet` is markedly worse than unified `resnet` on spectral accuracy at every ratio:** Training 5 per-region models increases `test` Chebyshev error by **`+3.89` to `+6.46` pp**, increases Peak error by `+0.42` to `+1.57` pp, and multiplies Norm MSE by **`2.04×–3.20×`** across `R = 1.0–4.0`. Even at `R = 1.0` (identical $\Delta E = 0.1000\text{ eV}$ everywhere!), regional `resnet` jumps from `5.99% → 10.83%` Chebyshev and `0.75% → 4.21%` Atomic-% MAE. | [§3.1](#31-overall-degradation-curves--model-ranking), [§3.2](#32-direct-paired-effect-of-regional-vs-unified-resnet-regional--unified) |
| **C2** | **The error is QC → EXP overfitting from 5× smaller per-model training sets, not cross-region $\Delta E$ interference:** Regional `resnet` matches unified `resnet` on `train`/`val` (`5.32–5.49%` Chebyshev, `0.70–0.85%` At.% MAE) and stays nearly flat across `R = 1.0 → 4.0` (`1.25×` MSE growth), **yet collapses on unseen `PMG_E` (`+5.34` to `+5.77` pp Chebyshev gap)**. Cross-region parameter sharing in unified `resnet` acts as a crucial regularizer for OOD tool-transfer learning. | [§3.2](#32-direct-paired-effect-of-regional-vs-unified-resnet-regional--unified), [§3.3](#33-comparison-against-resnet_1homo-and-1homo-heatmap--generalization-gap) |
| **C3** | **Narrowing `Si2p` fixes regional `resnet`'s catastrophic `R = 1.0` Atomic-% spike—creating one narrow exception at `R = 4.0`:** At `R = 1.0` (`0.1000 eV`), regional `Si2p` hits **`10.19%` At.% MAE** (pulling overall At.% MAE to `4.21%`, `5.36×` `base_mae`). As `Si2p`'s step narrows (`0.1000 → 0.0250 eV`), regional `Si2p` At.% MAE drops sharply (`10.19 → 2.75 → 1.28 → 0.86 → 1.12%`), allowing regional `resnet` to beat unified `resnet` on overall At.% MAE at `R = 4.0` (`0.83%` vs. `1.24%`, `-0.41` pp), though still trailing both `resnet_1homo_unified_film_on` (`0.69%`) and `1homo` (`0.65%`). | [§3.4](#34-per-region-breakdown-across-the-delta-e-spectrum) |
| **C4** | **`1homo` remains the clear winner on accuracy, invariance, quantification, and runtime:** Across all 5 ratios, `1homo` delivers `5.24–5.28%` Chebyshev error (`1.02×` MSE growth), beats `base_mae` at every single ratio (`0.49–0.73%`), exhibits near-zero train/test gap (`-0.03` to `-0.01` pp), and finishes in `33.4–42.1 s` (~`4–5×` faster than both unified and regional `resnet`, which cost virtually identical wall time: `142.9–177.1 s` vs. `147.4–165.8 s`). | [§3.1](#31-overall-degradation-curves--model-ranking), [§3.3](#33-comparison-against-resnet_1homo-and-1homo-heatmap--generalization-gap) |

### Practical Engineering Takeaway
- **Do not switch `resnet` to `unified_model = false` to work around heterogeneous $\Delta E$ grids.** Removing cross-region weight sharing cuts the effective dataset per network by `5×` and breaks QC → EXP generalization even when all regions share the exact same $\Delta E$ (`R = 1.0`).
- **Prefer `1homo`** when cross-region $\Delta E$ heterogeneity and QC → EXP quantification accuracy matter; if using a CNN, keep **`unified_model = true`** with `use_film = true` and `use_energy_input_channels = true`.

---

## 3. Detailed Evidence & Analysis

### 3.1 Overall Degradation Curves & Model Ranking

![Test-Split Summary Metrics vs. delta-E Ratio](delta_e_metrics_vs_ratio.png)

Source data: [overall_summary.csv](overall_summary.csv) (`split == "test"`). All ResNet runs trained the full `100` epochs; all `1homo` runs trained `80` epochs.

#### Test Chebyshev Error (%) & Normalized MSE

| Model | Cheb `R=1.0` | Cheb `R=1.5` | Cheb `R=2.0` | Cheb `R=3.0` | Cheb `R=4.0` | MSE `R=1.0 → 4.0` | MSE `4.0/1.0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1homo`** | **5.26** | **5.28** | **5.28** | **5.24** | **5.27** | `0.00027 → 0.00028` | **1.02×** |
| `resnet_unified_film_on_energy_on` | 5.99 | 5.93 | 6.34 | 6.65 | 7.20 | `0.00029 → 0.00038` | `1.30×` |
| `resnet_1homo_unified_film_on` | 6.56 | 5.94 | 7.10 | 8.53 | 9.42 | `0.00032 → 0.00062` | `1.92×` |
| `resnet_regional_film_on_energy_on` | 10.83 | 10.81 | 12.80 | 10.54 | 11.10 | `0.00064 → 0.00080` | `1.25×` |

#### Test Peak Error (%), Atomic-% MAE (%), & Runtime (s)

| Model | Peak `1.0 → 4.0` | At.% `R=1.0` | At.% `R=1.5` | At.% `R=2.0` | At.% `R=3.0` | At.% `R=4.0` | Runtime (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Untransformed `base_mae`* | — | *0.785* | *0.614* | *0.537* | *0.532* | *0.719* | — |
| **`1homo`** | `2.03 → 1.88` | **0.73** | **0.59** | **0.52** | **0.49** | **0.65** | **`33.4 – 42.1`** |
| `resnet_1homo_unified_film_on` | `1.32 → 3.36` | 0.76 | 0.62 | 0.58 | 0.65 | 0.69 | `153.2 – 162.1` |
| `resnet_unified_film_on_energy_on` | **`1.30 → 1.74`** | 0.75 | 0.64 | 0.56 | 0.65 | 1.24 | `142.9 – 177.1` |
| `resnet_regional_film_on_energy_on` | `2.03 → 2.44` | 4.21 | 1.47 | 0.85 | 0.66 | 0.83 | `147.4 – 165.8` |

---

### 3.2 Direct Paired Effect of Regional vs. Unified `resnet` (`regional − unified`)

Exact `test`-split differences computed from [overall_summary.csv](overall_summary.csv):

| Ratio `R` | Chebyshev Δ (pp) | Peak Error Δ (pp) | Norm MSE Δ (`ratio`) | Atomic-% MAE Δ (pp) | Runtime Δ (`s`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1.00` | **`+4.84`** (`5.99 → 10.83`) | `+0.73` (`1.30 → 2.03`) | `+0.00035` (`2.19×`) | **`+3.46`** (`0.75 → 4.21`) | `+4.4` |
| `1.50` | **`+4.88`** (`5.93 → 10.81`) | `+1.57` (`1.97 → 3.54`) | `+0.00042` (`2.40×`) | `+0.83` (`0.64 → 1.47`) | `-8.2` |
| `2.00` | **`+6.46`** (`6.34 → 12.80`) | `+1.49` (`2.03 → 3.52`) | `+0.00068` (`3.20×`) | `+0.28` (`0.56 → 0.85`) | `-10.9` |
| `3.00` | **`+3.89`** (`6.65 → 10.54`) | `+0.42` (`2.32 → 2.74`) | `+0.00035` (`2.04×`) | `+0.01` (`0.65 → 0.66`) | `-15.6` |
| `4.00` | **`+3.90`** (`7.20 → 11.10`) | `+0.70` (`1.74 → 2.44`) | `+0.00042` (`2.11×`) | **`-0.41`** (`1.24 → 0.83`) | `+2.2` |

**Interpretation:**
- **Zero computational win:** Total wall time across all 5 regional models is virtually identical to 1 unified model (`800.4 s` vs. `828.5 s` summed over 5 ratios), because total samples × epochs stays constant.
- **Large spectral penalty even at uniform `ΔE`:** At `R = 1.0`, every region already shares `ΔE = 0.1000 eV`, so cross-region $\Delta E$ interference is literally zero—yet regional `resnet` still performs **`+4.84` pp worse in Chebyshev error** and **`2.19×` worse in MSE**. That isolates the root cause directly to **reduced data diversity per network**: each regional model only sees one fixed QC peak shape (`1/5` of the spectra) and memorizes region-specific QC features rather than learning the shared hardware-level transfer kernel.
- **Peak error & MSE stay consistently worse** across all 5 ratios (`2.04×–3.20×` MSE, peaking at `R = 2.0`).

---

### 3.3 Comparison Against `resnet_1homo` and `1homo` (Heatmap & Generalization Gap)

![Model and Unified-vs-Regional Ablation Heatmap](delta_e_film_ablation_heatmap.png)

#### Train (`PMG`) vs. Test (`PMG_E`) Generalization Gap at `R = 1.0` and `R = 4.0`

| Ratio `R` | Model | Train Cheb (%) | Test Cheb (%) | Cheb Gap (`test − train`) | Train At.% MAE | Test At.% MAE | At.% Gap (`test − train`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.00` | `1homo` | 5.29 | 5.26 | **-0.03** | 0.90 | 0.73 | -0.18 |
| `1.00` | `resnet_unified_film_on_energy_on` | 5.13 | 5.99 | +0.85 | 0.92 | 0.75 | -0.17 |
| `1.00` | `resnet_1homo_unified_film_on` | 4.91 | 6.56 | +1.65 | 0.90 | 0.76 | -0.13 |
| `1.00` | `resnet_regional_film_on_energy_on` | 5.49 | 10.83 | **`+5.34`** | 0.85 | 4.21 | **`+3.36`** |
| `4.00` | `1homo` | 5.28 | 5.27 | **-0.01** | 0.67 | 0.65 | -0.02 |
| `4.00` | `resnet_unified_film_on_energy_on` | 5.21 | 7.20 | +2.00 | 0.58 | 1.24 | +0.66 |
| `4.00` | `resnet_1homo_unified_film_on` | 5.08 | 9.42 | +4.34 | 0.64 | 0.69 | +0.05 |
| `4.00` | `resnet_regional_film_on_energy_on` | 5.32 | 11.10 | **`+5.77`** | 0.70 | 0.83 | +0.12 |

*(Note: `val` split closely tracks `train` for every model—e.g. regional `resnet` `val` Chebyshev is `5.60%` at `R = 1.0` and `5.40%` at `R = 4.0`, confirming the collapse is strictly an in-distribution `PMG` → OOD `PMG_E` generalization failure.)*

---

### 3.4 Per-Region Breakdown Across the $\Delta E$ Spectrum

![Per-Region Error Annotated with Binding-Energy Step](delta_e_per_region_error.png)

Source data: [per_region_metrics.csv](per_region_metrics.csv) (`split == "test"`).

#### Per-Region Test Chebyshev Error (%) at `R = 1.0` and `R = 4.0`

| Ratio `R` | Region (`ΔE` at `R=4.0`) | `resnet_unified_film_on_energy_on` | `resnet_regional_film_on_energy_on` | `resnet_1homo_unified_film_on` | `1homo` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `1.00` | `Si2p` (`0.1000 eV`) | 6.43 | **11.32** | 5.46 | 5.36 |
| `1.00` | `Cl2p` (`0.1000 eV`) | 5.03 | **15.86** | 4.86 | 5.19 |
| `1.00` | `O1s` (`0.1000 eV`) | 5.15 | 5.33 | 4.93 | 5.18 |
| `1.00` | `N1s` (`0.1000 eV`) | 5.47 | **12.00** | 5.32 | 5.21 |
| `1.00` | `Ti2p` (`0.1000 eV`) | 7.84 | 9.64 | 12.22 | 5.35 |
| `4.00` | `Si2p` (`0.0250 eV`) | 6.55 | **10.72** | 5.33 | 5.36 |
| `4.00` | `Cl2p` (`0.0354 eV`) | 5.19 | **13.00** | 5.06 | 5.14 |
| `4.00` | `O1s` (`0.0500 eV`) | 5.31 | 5.51 | 6.75 | 5.18 |
| `4.00` | `N1s` (`0.0707 eV`) | 10.22 | **14.30** | 12.13 | 5.15 |
| `4.00` | `Ti2p` (`0.1000 eV`) | 8.75 | 11.96 | 17.83 | 5.54 |

Notice that regional `resnet` is the **worst** model on `Si2p`, `Cl2p`, and `N1s` at both `R = 1.0` and `R = 4.0`—and even on `O1s` (its cleanest region) it never beats `1homo` or unified `resnet`. On `Ti2p` at `R = 4.0`, regional `resnet` (`11.96%`) avoids the extreme blowup seen in `resnet_1homo_unified_film_on` (`17.83%`), but still trails unified `resnet` (`8.75%`) and `1homo` (`5.54%`).

#### Per-Region Test Atomic-% MAE Across All 5 Ratios (Regional vs. Unified vs. `1homo`)

| Ratio `R` | Region | `base_mae` | `resnet_unified_film_on_energy_on` | `resnet_regional_film_on_energy_on` | `resnet_1homo_unified_film_on` | `1homo` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `1.00` | `Si2p` | 0.97 | 0.94 | **10.19** | 0.92 | 0.86 |
| `1.00` | `Cl2p` | 0.16 | 0.15 | 0.33 | 0.16 | 0.16 |
| `1.00` | `O1s` | 1.00 | 0.94 | 3.69 | 0.99 | 0.86 |
| `1.00` | `N1s` | 1.16 | 1.04 | 3.24 | 1.09 | 1.09 |
| `1.00` | `Ti2p` | 0.64 | 0.68 | 3.58 | 0.66 | 0.66 |
| `1.50` | `Si2p` | 0.59 | 0.74 | **2.75** | 0.61 | 0.59 |
| `2.00` | `Si2p` | 0.47 | 0.55 | **1.28** | 0.50 | 0.48 |
| `3.00` | `Si2p` | 0.52 | 0.94 | 0.86 | 0.55 | 0.44 |
| `4.00` | `Si2p` | 1.09 | **2.54** | 1.12 | 0.99 | 0.96 |
| `4.00` | `Cl2p` | 0.08 | 0.12 | 0.13 | 0.09 | 0.07 |
| `4.00` | `O1s` | 0.69 | 1.10 | 0.96 | 0.68 | 0.60 |
| `4.00` | `N1s` | 1.02 | 1.28 | 1.21 | 1.02 | 0.95 |
| `4.00` | `Ti2p` | 0.72 | 1.17 | 0.73 | 0.68 | 0.66 |

*(Full 5×5 per-region metrics for all 4 models and splits are archived in [per_region_metrics.csv](per_region_metrics.csv).)*

The `R = 1.0` Atomic-% collapse in `resnet_regional_film_on_energy_on` (`4.21%` overall) is dominated by `Si2p` (`10.19%`), which then cascades into `O1s` (`3.69%`), `Ti2p` (`3.58%`), and `N1s` (`3.24%`) via the 100% atomic-percentage renormalization constraint. As `Si2p`'s energy window narrows across `R = 1.0 → 4.0`, the regional `Si2p` network's Atomic-% MAE recovers (`10.19 → 2.75 → 1.28 → 0.86 → 1.12%`) while unified `resnet`'s `Si2p` degrades (`0.94 → 2.54%`)—explaining the crossover in overall Atomic-% MAE at `R = 4.0` (`0.83%` vs. `1.24%`).

---

## 4. Included Artifacts & Reproduction

### 4.1 Combined 4-Model Archive (`docs/delta_e_unified_vs_regional_study/`)

| File | Description |
| :--- | :--- |
| [report.md](report.md) | This analytical report |
| [benchmark_summary.md](benchmark_summary.md) | Auto-generated combined 4-model summary tables |
| [delta_e_grid_schedule.csv](delta_e_grid_schedule.csv) | Exact per-ratio, per-region energy bounds, $\Delta E$, and pixel shifts |
| [overall_summary.csv](overall_summary.csv) | Combined 4-model × 5-ratio × 3-split summary metrics (`60` rows) |
| [per_region_metrics.csv](per_region_metrics.csv) | Combined per-region metrics (`300` rows) |
| [delta_e_metrics_vs_ratio.png](delta_e_metrics_vs_ratio.png) | Combined 4-model test-split summary curves |
| [delta_e_film_ablation_heatmap.png](delta_e_film_ablation_heatmap.png) | Combined 4-model × ratio Chebyshev & Atomic-% MAE heatmaps |
| [delta_e_per_region_error.png](delta_e_per_region_error.png) | Combined per-region grouped bar chart (`R = 1.0` and `R = 4.0`) |

### 4.2 Verbatim Regional Run Output (`regional_run/`)

Preserved directly from `output/20261221_021617_delta_e_benchmark/`:

- [regional_run/benchmark_config.yaml](regional_run/benchmark_config.yaml) (`git_commit: 9fcf66a`, `git_dirty: false`)
- [regional_run/benchmark_summary.md](regional_run/benchmark_summary.md)
- [regional_run/delta_e_grid_schedule.csv](regional_run/delta_e_grid_schedule.csv)
- [regional_run/overall_summary.csv](regional_run/overall_summary.csv) (`15` rows)
- [regional_run/per_region_metrics.csv](regional_run/per_region_metrics.csv) (`75` rows)
- [regional_run/delta_e_metrics_vs_ratio.png](regional_run/delta_e_metrics_vs_ratio.png)
- [regional_run/delta_e_film_ablation_heatmap.png](regional_run/delta_e_film_ablation_heatmap.png)
- [regional_run/delta_e_per_region_error.png](regional_run/delta_e_per_region_error.png)
- [regional_run/terminal_output.log](regional_run/terminal_output.log)

### 4.3 Reproduction Commands

Run only the new regional config (matching this archive, reusing [delta_e_energy_input_study/](../delta_e_energy_input_study/)):

```powershell
.\.venv\Scripts\python.exe -m utility.delta_e_benchmark --preset unified_vs_regional --models resnet_regional_film_on_energy_on
```

Run the full 4-model preset from scratch (`20` runs):

```powershell
.\.venv\Scripts\python.exe -m utility.delta_e_benchmark --preset unified_vs_regional
```
