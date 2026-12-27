# Model Convergence Comparison (`pmg_pmg_e` — 8 Runs)

All eight runs used the exact current codebase (commit `f610f9e`, plus `use_batch_norm: false` now set as the default in [config/basis_mlp.yaml](file:///d:/git/GGRD-SP/config/basis_mlp.yaml)) on [pmg_pmg_e.yaml](file:///d:/git/GGRD-SP/experiments/pmg_pmg_e.yaml) (`PMG` train/val → `PMG_E` OOD test; ragged lengths `[101, 181]`, seed `42`).

Batch / configuration notes:
- **Batch 1** (`1homo`, `resnet`, `aspp`, `mlp`): 42/46 paired sessions (`train=20 / 900 spectra, val=8 / 360, test=14 / 630`, `RMS=1.55663`, `SNR=60.18`).
- **Batch 2** (`resnet_1homo`): 42/46 paired sessions (`train=20 / 900, val=8 / 360, test=14 / 630`, `RMS=1.55666`, `SNR=60.26`).
- **Batch 3** (`basis_mlp (no BN)`, `aspp_1homo`): 40/46 paired sessions (`train=18 / 810, val=8 / 360, test=14 / 630`, `RMS=1.55669`, `SNR=60.36`).
- **Batch 4** (`resnet_1homo (SW)`): 41/46 paired sessions (`train=19 / 3,249 patches, val=8 / 360, test=14 / 630`, `RMS=1.55672`, `SNR=60.87`; `window_size=61`, `stride=20`, `window_weight_mode=uniform`).
- Because Stage 1–2 has no fixed seed, compare train/val/test gaps alongside absolute values across batches.
- `mlp` (Residual MLP) requires `use_sliding_window: true` on multi-length spectra (`FIXED_LENGTH_MODEL_TYPES` with `window_size=61`, `stride=21`, Hann blending).
- BatchNorm-on `basis_mlp` runs were removed from this report as requested, and `config/basis_mlp.yaml` now defaults to `use_batch_norm: false`.
- None of the eight runs triggered early stopping (`early_stopping_patience: 20`).

## Convergence Plots

````carousel
![All 8 runs — full scale](C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/convergence_all.png)
<!-- slide -->
![Zoomed convergence view](C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/convergence_zoomed.png)
````

## Best-Checkpoint Summary

| Model | Batch | SW | Params | LR | BN | Best Ep / Total | Train Loss | Val Loss | Cheb % (Tr / Val / Te) | At% MAE (Tr / Val / Te) | Peak % (Te) | Norm MSE (Te) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`aspp_1homo`** | 3 | No | 53,440 | `1e-4` | No | 99 / 100 | 0.000342 | **0.000256** | **4.48 / 4.48 / 4.59** | **0.442** / 0.641 / **0.498** | **1.45** | **0.000265** | 59.7 |
| **`resnet_1homo`** | 2 | No | 9,792 | `1e-4` | No | 99 / 100 | 0.000295 | 0.000277 | 4.68 / 4.62 / 4.74 | 0.672 / 0.534 / 0.610 | 1.81 | 0.000286 | 22.4 |
| **`1homo`** | 1 | No | **650** | `5e-3` | No | 75 / 80 | **0.000290** | 0.000285 | 4.77 / 4.82 / 4.75 | 0.668 / 0.548 / 0.577 | 1.74 | 0.000290 | 23.6 |
| **`resnet`** | 1 | No | 9,985 | `1e-4` | Yes | 99 / 100 | 0.000418 | 0.000365 | 5.45 / 5.52 / 6.00 | 1.037 / 0.834 / 0.548 | 2.41 | 0.000432 | 25.3 |
| **`resnet_1homo (SW)`** | 4 | Yes | 9,792 | `1e-4` | No | 90 / 100 | 0.000753 | 0.000443 | 6.66 / 6.63 / 7.73 | 0.835 / 0.899 / 0.725 | 1.76 | 0.000550 | 64.5 |
| **`basis_mlp (no BN)`** | 3 | No | 33,088 | `1e-3` | No | 96 / 100 | 0.000503 | 0.000471 | 6.04 / 6.03 / 14.58 | 0.530 / 0.668 / 2.923 | 8.74 | 0.002816 | **13.0** |
| **`mlp`** | 1 | Yes | 32,829 | `1e-3` | Yes | 97 / 100 | 0.001323 | 0.000519 | 6.33 / 6.45 / 12.89 | 0.620 / **0.474** / 3.787 | 5.38 | 0.002160 | 36.7 |
| **`aspp`** | 1 | No | 54,593 | `1e-4` | Yes | 90 / 100 | 0.000486 | 0.000565 | 6.77 / 6.74 / 9.49 | 0.938 / 0.782 / 1.326 | 2.40 | 0.001153 | 83.0 |

> [!NOTE]
> Sliding-window runs (`mlp`, `resnet_1homo (SW)`) compute `train_loss` on `61`-point patches, whereas `val_loss` is evaluated on full reconstructed spectra (`hann` blending for `mlp`, `uniform` for `resnet_1homo (SW)`).

## Key Findings

### 1. Full-spectrum `1homo` models remain the clear top tier
`aspp_1homo`, `resnet_1homo`, and `1homo` all converge smoothly and monotonically with zero oscillations and near-zero OOD generalization gaps:
- **`aspp_1homo`**: best overall metrics (`val_loss=0.000256`, `cheb_err_test=4.59%`, `peak_err_test=1.45%`, `at_mae_test=0.498%`, `norm_mse_test=0.000265`).
- **`resnet_1homo`**: nearly tied (`val_loss=0.000277`, `cheb_err_test=4.74%`, `norm_mse_test=0.000286`) with **2.7× faster** training and **5.5× fewer parameters** than `aspp_1homo`.
- **`1homo`**: reaches `val_loss=0.000285` and `cheb_err_test=4.75%` with **82× fewer parameters** (650 vs 53,440) and fastest initial convergence (`0.000572` at ep 1).

### 2. Sliding window hurts `resnet_1homo` across loss, Chebyshev %, at% MAE, and speed
Comparing `resnet_1homo (SW)` (`w_size=61`, `s_step=20`, `uniform`) vs full-spectrum `resnet_1homo`:
- **Loss:** `val_loss=0.000443` vs `0.000277` (**1.6× worse**), with 3 LR drops triggered (ep 39, 74, 85) vs none for full-spectrum.
- **Chebyshev %:** `6.63%` val / `7.73%` test (`+1.10 pp` OOD gap) vs `4.62%` val / `4.74%` test (`+0.12 pp` gap).
- **Atomic % MAE:** drifts **upward** during training even as loss drops — `0.591%` (ep 1) / `0.491%` (ep 2) → `0.725%` (best ep 90) / `0.736%` (ep 100) on test (`0.610%` → `0.899%` on val). Because `peak_err_test` stays low (`1.76%` vs `1.81%`), the regression concentrates away from the peak (window boundaries / Shirley endpoints under uniform blending).
- **Speed:** `64.5 s` vs `22.4 s` (**2.9× slower** due to 3,249 patches vs 900 full spectra).

### 3. Non-1-homogeneous models either oscillate or overfit QC templates
- **`resnet`** and **`aspp`** (with BatchNorm) oscillate heavily in both `val_loss` and `at% MAE` and carry larger OOD Chebyshev % gaps (`+0.48 pp` and `+2.75 pp`).
- **`basis_mlp (no BN)`** and **`mlp`** converge smoothly in-distribution (`val_loss=0.000471` / `0.000519`, `cheb_err_val=6.03%` / `6.45%`) but **severely overfit QC templates on OOD `PMG_E`**:
  - `basis_mlp (no BN)`: `cheb_err` `6.03%` val → **`14.58%` test** (`+8.55 pp`); `at_mae_test` worsens from `0.572%` (ep 15) → **`2.923%` (ep 96)**.
  - `mlp`: `cheb_err` `6.45%` val → **`12.89%` test** (`+6.44 pp`); `at_mae_test` worsens from `0.887%` (ep 5) → **`3.787%` (ep 97)**.

## Controlled 6-Run Follow-Up: True-Context Halo + Balanced Loss (`resnet_1homo` & `resnet`)

After implementing `use_sliding_window_context_halo: true` (multi-layer halo radius `H = 12` for 3-layer `K = 9` ResNet) and `balance_sliding_window_loss: true` (`w(j) = M_mean / (N_s * c_s(j))`), all six configurations ran on **one shared Stage 1–5 dataset** from [pmg_pmg_e.yaml](file:///d:/git/GGRD-SP/experiments/pmg_pmg_e.yaml) (`41/46` paired sessions, `train=20 / 900 spectra / 3,420 patches`, `val=8 / 360`, `test=13 / 585`, seed `42`).

![Shared-Dataset Benchmark: resnet_1homo & resnet — Full vs. SW (Legacy vs. Halo + Balanced Loss)](C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/resnet_sw_halo_comparison.png)

| Model | SW | Halo (`H`) | Balanced Loss | Best Ep / Total | Train Loss | Val Loss | Cheb % (Tr / Val / Te) | At% MAE (Tr / Val / Te) | Peak % (Te) | Norm MSE (Te) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet_1homo (SW, halo+bal)`** | Yes | `12` | Yes | 95 / 100 | **0.000285** | **0.000271** | **4.60 / 4.60 / 4.69** | 0.532 / 0.626 / **0.529** | 1.75 | **0.000280** | 119.3 |
| **`resnet_1homo (full)`** | No | `0` | No | 100 / 100 | 0.000294 | 0.000278 | 4.66 / 4.68 / 4.70 | **0.499 / 0.592** / 0.570 | 1.70 | 0.000282 | **30.0** |
| **`resnet_1homo (SW, legacy)`** | Yes | `0` | No | 85 / 100 | 0.000734 | 0.000447 | 6.58 / 6.57 / 8.03 | 0.796 / 0.818 / 0.787 | 1.59 | 0.000580 | 74.8 |
| **`resnet (SW, halo+bal)`** | Yes | `12` | Yes | 96 / 100 | 0.000421 | 0.000291 | 4.78 / 4.82 / 5.19 | 0.832 / 0.743 / 0.914 | **1.52** | 0.000329 | 127.0 |
| **`resnet (full)`** | No | `0` | No | 88 / 100 | 0.000460 | 0.000335 | 5.14 / 5.20 / 5.55 | 1.109 / 1.168 / 1.367 | 2.08 | 0.000373 | 35.0 |
| **`resnet (SW, legacy)`** | Yes | `0` | No | 94 / 100 | 0.000696 | 0.000409 | 5.83 / 5.98 / 8.57 | 0.827 / 0.804 / 1.487 | 2.29 | 0.000725 | 85.2 |

### Takeaways
1. **`resnet_1homo (SW, halo+bal)` completely eliminates legacy SW degradation and converges ~3× faster in epochs:**
   - Cuts `val_loss` from `0.000447 → 0.000271`, test Chebyshev % from `8.03% → 4.69%`, and test `at% MAE` from `0.787% → 0.529%` (removing the upward `at% MAE` drift).
   - Matches (and slightly edges out) `resnet_1homo (full)` (`val_loss=0.000278`, `cheb_te=4.70%`, `at_mae_te=0.570%`, `norm_mse_te=0.000282`) and already hits plateau accuracy by epoch ~15–20 (because it takes ~3.8× more optimizer steps per epoch).
2. **`resnet (SW, halo+bal)` clearly outperforms even `resnet (full)` on non-1homo ResNet:**
   - Cuts `val_loss` from `0.000335` (full) / `0.000409` (legacy SW) down to **`0.000291`**, test Chebyshev % from `5.55%` / `8.57%` down to **`5.19%`**, test `peak_err` down to **`1.52%`**, and test `at% MAE` from `1.367%` / `1.487%` down to **`0.914%`** (hitting **`0.51%–0.65%`** across epochs 70–100 while `val` drops smoothly to **`0.431%`**!).
   - Once mid-peak reflection corruption and endpoint/region loss skew are removed, mixing diverse overlapping local patches across batches provides stronger BatchNorm/gradient regularization than full-spectrum batches.

## Controlled 8-Run Follow-Up: `unet`, `unet_1homo`, `aspp`, and `aspp_1homo` (Full vs. Halo + Balanced SW)

All eight configurations ran on **one shared Stage 1–5 dataset** from [pmg_pmg_e.yaml](file:///d:/git/GGRD-SP/experiments/pmg_pmg_e.yaml) (`42/46` paired sessions, `train=20 / 900 spectra / 3,420 patches`, `val=8 / 360`, `test=14 / 630`, seed `42`) using the new defaults (`use_sliding_window_context_halo: true`, `balance_sliding_window_loss: true`).

![Shared-Dataset Benchmark: unet/unet_1homo & aspp/aspp_1homo — Full vs. SW (Halo + Balanced Loss)](C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/unet_aspp_sw_halo_comparison.png)

| Model | SW | Halo (`H`) | Balanced Loss | Best Ep / Total | Train Loss | Val Loss | Cheb % (Tr / Val / Te) | At% MAE (Tr / Val / Te) | Peak % (Te) | Norm MSE (Te) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`aspp_1homo (SW, halo+bal)`** | Yes | `42` | Yes | 94 / 100 | **0.000314** | **0.000252** | 4.42 / **4.46** / 4.68 | **0.458 / 0.492** / 0.465 | **1.41** | 0.000276 | 512.3 |
| **`aspp_1homo (full)`** | No | `0` | No | 97 / 100 | 0.000339 | 0.000257 | 4.46 / 4.51 / **4.60** | 0.459 / 0.500 / **0.456** | 1.52 | **0.000270** | **98.1** |
| **`unet_1homo (SW, halo+bal)`** | Yes | `96` | Yes | 98 / 100 | 0.000343 | 0.000256 | 4.49 / 4.51 / 4.78 | 0.478 / 0.560 / 0.461 | 1.58 | 0.000283 | 1332.9 |
| **`unet_1homo (full)`** | No | `0` | No | 98 / 100 | 0.000443 | 0.000296 | 4.81 / 4.86 / 5.20 | 0.488 / 0.498 / 0.475 | 1.65 | 0.000330 | 123.1 |
| **`aspp (SW, halo+bal)`** | Yes | `42` | Yes | 100 / 100 | 0.000416 | 0.000255 | 4.39 / 4.48 / 8.71 | 0.503 / 0.555 / 3.132 | 3.89 | 0.000897 | 588.5 |
| **`aspp (full)`** | No | `0` | No | 90 / 100 | 0.000489 | 0.000603 | 6.69 / 6.71 / 9.20 | 0.644 / 0.785 / 2.687 | 2.02 | 0.001053 | 116.2 |
| **`unet (SW, halo+bal)`** | Yes | `96` | Yes | 90 / 100 | 0.000419 | **0.000252** | **4.38** / 4.49 / 10.19 | 0.540 / 0.508 / 3.659 | 4.16 | 0.001336 | 1552.2 |
| **`unet (full)`** | No | `0` | No | 83 / 100 | 0.000663 | 0.002191 | 10.79 / 10.88 / 15.24 | 1.076 / 1.244 / 2.243 | 3.83 | 0.005277 | 147.8 |

### Takeaways
1. **Halo + balanced SW improves validation loss and epoch convergence speed on all four architectures:**
   - **`unet_1homo (SW, halo+bal)`** beats `unet_1homo (full)` across **every** test metric: `val_loss` `0.000296 → 0.000256`, test Chebyshev % `5.20% → 4.78%`, test `at% MAE` `0.475% → 0.461%`, and `norm_mse_test` `0.000330 → 0.000283`.
   - **`aspp_1homo (SW, halo+bal)`** hits `val_loss=0.000269`, `cheb_te=4.69%`, and `at_mae_te=0.458%` by **epoch 10** (~3× faster in epochs than full-spectrum), finishing with the best `val_loss` (`0.000252`) and lowest `peak_err_test` (`1.41%`), essentially tied with `aspp_1homo (full)` (`4.60%` cheb, `0.456%` at% MAE) on test.
2. **Uniform-width halo batches cure BatchNorm oscillation on `unet` and `aspp`, exposing pure QC→EXP non-1-homogeneity overfitting:**
   - Standard `unet (full)` and `aspp (full)` suffer severe BatchNorm oscillation across mixed `[101, 181]` length buckets (`val_loss = 0.002191` and `0.000603`).
   - With `SW (halo+bal)`, every mini-batch has uniform width (`253` pts for `unet`, `145` pts for `aspp`) mixing all regions together—cutting `val_loss` **8.7×** on `unet` (`0.002191 → 0.000252`) and **2.4×** on `aspp` (`0.000603 → 0.000255`) and reducing test `norm_mse` (`0.00528 → 0.00134` and `0.00105 → 0.00090`) and test Chebyshev % (`15.24% → 10.19%`, `9.20% → 8.71%`).
   - However, because non-1homo `unet` (256K params) and `aspp` (55K params) still carry biases and QC-frozen BatchNorm stats, fitting QC so tightly (`val_loss ≈ 0.00025`) amplifies OOD `PMG_E` `at% MAE` (`3.66%` and `3.13%`), confirming why `*_1homo` variants are essential for QC→EXP transfer.
3. **Runtime tradeoff:** Because `unet`'s 2**depth-aligned receptive-field halo is wide (`H = 96` → `253`-pt buffers) and `aspp`'s dilated halo is `H = 42` (`145`-pt buffers) across `3,420` patches, SW is `5–11×` slower per 100 epochs than full-spectrum on CPU—so full-spectrum `aspp_1homo` (`98 s`) or `resnet_1homo` (`22–30 s`) remains the best speed/accuracy choice unless SW is specifically needed.

## Raw Data & Reproducibility

- Scripts: [compare_models.py](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/compare_models.py), [run_followup.py](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/run_followup.py), [run_followup2.py](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/run_followup2.py), [run_followup3.py](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/run_followup3.py), [benchmark_sw_halo_resnet.py](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/benchmark_sw_halo_resnet.py), [benchmark_sw_unet_aspp.py](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/benchmark_sw_unet_aspp.py)
- 8-run history/checkpoints/summary: [history_curves.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/history_curves.csv), [checkpoint_metrics.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/checkpoint_metrics.csv), [summary.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/summary.csv)
- 6-run ResNet shared-dataset benchmark: [resnet_sw_halo_history.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/resnet_sw_halo_history.csv), [resnet_sw_halo_checkpoints.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/resnet_sw_halo_checkpoints.csv), [resnet_sw_halo_summary.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/resnet_sw_halo_summary.csv)
- 8-run UNet/ASPP shared-dataset benchmark: [unet_aspp_sw_halo_history.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/unet_aspp_sw_halo_history.csv), [unet_aspp_sw_halo_checkpoints.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/unet_aspp_sw_halo_checkpoints.csv), [unet_aspp_sw_halo_summary.csv](file:///C:/Users/Marsspi/.gemini/antigravity/brain/b6b3b9a3-0169-44ae-bc00-872aafd9ab7b/scratch/unet_aspp_sw_halo_summary.csv)
