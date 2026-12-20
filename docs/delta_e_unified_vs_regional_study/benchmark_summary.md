# Cross-Region delta-E Heterogeneity Benchmark Summary

- Experiment: `config/pmg_pmg_e.yaml`
- Recipe: `TiN_RCP`
- `n_points`: `401`
- `max_span_ev`: `40.0`
- Ratios: `[1.0, 1.5, 2.0, 3.0, 4.0]`
- Seeds (data/split/train): `42/42/42`
- `epochs_override`: `None`

## 1. Per-Region delta-E Schedule

| Ratio | Si2p span / delta E (eV) | Cl2p span / delta E (eV) | O1s span / delta E (eV) | N1s span / delta E (eV) | Ti2p span / delta E (eV) |
|---|---|---|---|---|---|
| 1.00 | 40.00 / 0.1000 | 40.00 / 0.1000 | 40.00 / 0.1000 | 40.00 / 0.1000 | 40.00 / 0.1000 |
| 1.50 | 26.67 / 0.0667 | 29.51 / 0.0738 | 32.66 / 0.0816 | 36.14 / 0.0904 | 40.00 / 0.1000 |
| 2.00 | 20.00 / 0.0500 | 23.78 / 0.0595 | 28.28 / 0.0707 | 33.64 / 0.0841 | 40.00 / 0.1000 |
| 3.00 | 13.33 / 0.0333 | 17.55 / 0.0439 | 23.09 / 0.0577 | 30.39 / 0.0760 | 40.00 / 0.1000 |
| 4.00 | 10.00 / 0.0250 | 14.14 / 0.0354 | 20.00 / 0.0500 | 28.28 / 0.0707 | 40.00 / 0.1000 |

## 2. Model & Receptive-Field Configuration

| Label | model_type | unified_model | use_film | use_energy_input_channels | Receptive-field overrides |
|---|---|---|---|---|---|
| resnet_unified_film_on_energy_on | resnet | True | True | True | num_layers=3, kernel_size=29 |
| resnet_regional_film_on_energy_on | resnet | False | True | True | num_layers=3, kernel_size=29 |
| resnet_1homo_unified_film_on | resnet_1homo | True | True | False | num_layers=3, kernel_size=29 |
| 1homo | 1homo | True | False | False | defaults |

## 3. Overall Test-Split Summary

| Ratio | Per-region delta E (eV) | Model | Norm MSE | Peak Err (%) | Chebyshev Err (%) | Atomic-% MAE | Epochs | Time (s) |
|---|---|---|---|---|---|---|---|---|
| 1.00 | Si2p:0.1000, Cl2p:0.1000, O1s:0.1000, N1s:0.1000, Ti2p:0.1000 | 1homo | 0.00027 | 2.03 | 5.26 | 0.73 | 80 | 35.1 |
| 1.00 | Si2p:0.1000, Cl2p:0.1000, O1s:0.1000, N1s:0.1000, Ti2p:0.1000 | resnet_1homo_unified_film_on | 0.00032 | 1.32 | 6.56 | 0.76 | 100 | 156.1 |
| 1.00 | Si2p:0.1000, Cl2p:0.1000, O1s:0.1000, N1s:0.1000, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00064 | 2.03 | 10.83 | 4.21 | 100 | 147.4 |
| 1.00 | Si2p:0.1000, Cl2p:0.1000, O1s:0.1000, N1s:0.1000, Ti2p:0.1000 | resnet_unified_film_on_energy_on | 0.00029 | 1.30 | 5.99 | 0.75 | 100 | 142.9 |
| 1.50 | Si2p:0.0667, Cl2p:0.0738, O1s:0.0816, N1s:0.0904, Ti2p:0.1000 | 1homo | 0.00028 | 2.05 | 5.28 | 0.59 | 80 | 33.4 |
| 1.50 | Si2p:0.0667, Cl2p:0.0738, O1s:0.0816, N1s:0.0904, Ti2p:0.1000 | resnet_1homo_unified_film_on | 0.00030 | 1.64 | 5.94 | 0.62 | 100 | 153.2 |
| 1.50 | Si2p:0.0667, Cl2p:0.0738, O1s:0.0816, N1s:0.0904, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00072 | 3.54 | 10.81 | 1.47 | 100 | 162.9 |
| 1.50 | Si2p:0.0667, Cl2p:0.0738, O1s:0.0816, N1s:0.0904, Ti2p:0.1000 | resnet_unified_film_on_energy_on | 0.00030 | 1.97 | 5.93 | 0.64 | 100 | 171.1 |
| 2.00 | Si2p:0.0500, Cl2p:0.0595, O1s:0.0707, N1s:0.0841, Ti2p:0.1000 | 1homo | 0.00027 | 1.94 | 5.28 | 0.52 | 80 | 34.3 |
| 2.00 | Si2p:0.0500, Cl2p:0.0595, O1s:0.0707, N1s:0.0841, Ti2p:0.1000 | resnet_1homo_unified_film_on | 0.00040 | 2.09 | 7.10 | 0.58 | 100 | 156.5 |
| 2.00 | Si2p:0.0500, Cl2p:0.0595, O1s:0.0707, N1s:0.0841, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00099 | 3.52 | 12.80 | 0.85 | 100 | 162.8 |
| 2.00 | Si2p:0.0500, Cl2p:0.0595, O1s:0.0707, N1s:0.0841, Ti2p:0.1000 | resnet_unified_film_on_energy_on | 0.00031 | 2.03 | 6.34 | 0.56 | 100 | 173.8 |
| 3.00 | Si2p:0.0333, Cl2p:0.0439, O1s:0.0577, N1s:0.0760, Ti2p:0.1000 | 1homo | 0.00027 | 1.90 | 5.24 | 0.49 | 80 | 35.9 |
| 3.00 | Si2p:0.0333, Cl2p:0.0439, O1s:0.0577, N1s:0.0760, Ti2p:0.1000 | resnet_1homo_unified_film_on | 0.00052 | 3.22 | 8.53 | 0.65 | 100 | 162.1 |
| 3.00 | Si2p:0.0333, Cl2p:0.0439, O1s:0.0577, N1s:0.0760, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00069 | 2.74 | 10.54 | 0.66 | 100 | 161.6 |
| 3.00 | Si2p:0.0333, Cl2p:0.0439, O1s:0.0577, N1s:0.0760, Ti2p:0.1000 | resnet_unified_film_on_energy_on | 0.00034 | 2.32 | 6.65 | 0.65 | 100 | 177.1 |
| 4.00 | Si2p:0.0250, Cl2p:0.0354, O1s:0.0500, N1s:0.0707, Ti2p:0.1000 | 1homo | 0.00028 | 1.88 | 5.27 | 0.65 | 80 | 42.1 |
| 4.00 | Si2p:0.0250, Cl2p:0.0354, O1s:0.0500, N1s:0.0707, Ti2p:0.1000 | resnet_1homo_unified_film_on | 0.00062 | 3.36 | 9.42 | 0.69 | 100 | 161.6 |
| 4.00 | Si2p:0.0250, Cl2p:0.0354, O1s:0.0500, N1s:0.0707, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00080 | 2.44 | 11.10 | 0.83 | 100 | 165.8 |
| 4.00 | Si2p:0.0250, Cl2p:0.0354, O1s:0.0500, N1s:0.0707, Ti2p:0.1000 | resnet_unified_film_on_energy_on | 0.00038 | 1.74 | 7.20 | 1.24 | 100 | 163.6 |

## 4. Per-Region Test-Split Breakdown

| Ratio | Region | delta E (eV) | Shift (px) | Model | Norm MSE | Peak Err (%) | Chebyshev Err (%) | Atomic-% MAE |
|---|---|---|---|---|---|---|---|---|
| 1.00 | Cl2p | 0.1000 | 9.0 | 1homo | 0.00027 | 1.77 | 5.19 | 0.16 |
| 1.00 | Cl2p | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00024 | 1.10 | 4.86 | 0.17 |
| 1.00 | Cl2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00107 | 2.92 | 15.86 | 0.33 |
| 1.00 | Cl2p | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00025 | 1.16 | 5.03 | 0.15 |
| 1.00 | N1s | 0.1000 | 9.0 | 1homo | 0.00027 | 2.53 | 5.21 | 1.09 |
| 1.00 | N1s | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00026 | 1.80 | 5.32 | 1.09 |
| 1.00 | N1s | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00059 | 2.80 | 12.00 | 3.24 |
| 1.00 | N1s | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00027 | 1.43 | 5.47 | 1.04 |
| 1.00 | O1s | 0.1000 | 9.0 | 1homo | 0.00027 | 1.47 | 5.18 | 0.86 |
| 1.00 | O1s | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00024 | 1.29 | 4.93 | 0.99 |
| 1.00 | O1s | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00027 | 1.02 | 5.33 | 3.69 |
| 1.00 | O1s | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00025 | 1.60 | 5.15 | 0.94 |
| 1.00 | Si2p | 0.1000 | 9.0 | 1homo | 0.00027 | 2.25 | 5.36 | 0.86 |
| 1.00 | Si2p | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00026 | 1.45 | 5.46 | 0.92 |
| 1.00 | Si2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00060 | 2.29 | 11.32 | 10.19 |
| 1.00 | Si2p | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00031 | 1.17 | 6.43 | 0.94 |
| 1.00 | Ti2p | 0.1000 | 9.0 | 1homo | 0.00028 | 2.12 | 5.35 | 0.66 |
| 1.00 | Ti2p | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00063 | 0.95 | 12.22 | 0.66 |
| 1.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00066 | 1.11 | 9.64 | 3.58 |
| 1.00 | Ti2p | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00037 | 1.13 | 7.84 | 0.68 |
| 1.50 | Cl2p | 0.0738 | 12.2 | 1homo | 0.00027 | 1.83 | 5.19 | 0.11 |
| 1.50 | Cl2p | 0.0738 | 12.2 | resnet_1homo_unified_film_on | 0.00024 | 1.32 | 4.85 | 0.12 |
| 1.50 | Cl2p | 0.0738 | 12.2 | resnet_regional_film_on_energy_on | 0.00146 | 7.80 | 17.81 | 0.56 |
| 1.50 | Cl2p | 0.0738 | 12.2 | resnet_unified_film_on_energy_on | 0.00028 | 1.35 | 5.38 | 0.12 |
| 1.50 | N1s | 0.0904 | 10.0 | 1homo | 0.00027 | 2.78 | 5.18 | 0.97 |
| 1.50 | N1s | 0.0904 | 10.0 | resnet_1homo_unified_film_on | 0.00028 | 2.98 | 5.74 | 1.01 |
| 1.50 | N1s | 0.0904 | 10.0 | resnet_regional_film_on_energy_on | 0.00062 | 3.67 | 11.09 | 1.40 |
| 1.50 | N1s | 0.0904 | 10.0 | resnet_unified_film_on_energy_on | 0.00033 | 4.28 | 6.83 | 0.98 |
| 1.50 | O1s | 0.0816 | 11.0 | 1homo | 0.00026 | 1.71 | 5.17 | 0.72 |
| 1.50 | O1s | 0.0816 | 11.0 | resnet_1homo_unified_film_on | 0.00024 | 1.36 | 5.08 | 0.78 |
| 1.50 | O1s | 0.0816 | 11.0 | resnet_regional_film_on_energy_on | 0.00025 | 1.02 | 5.13 | 1.55 |
| 1.50 | O1s | 0.0816 | 11.0 | resnet_unified_film_on_energy_on | 0.00025 | 1.66 | 5.24 | 0.80 |
| 1.50 | Si2p | 0.0667 | 13.5 | 1homo | 0.00028 | 2.11 | 5.30 | 0.59 |
| 1.50 | Si2p | 0.0667 | 13.5 | resnet_1homo_unified_film_on | 0.00025 | 1.38 | 5.04 | 0.61 |
| 1.50 | Si2p | 0.0667 | 13.5 | resnet_regional_film_on_energy_on | 0.00058 | 4.17 | 9.89 | 2.75 |
| 1.50 | Si2p | 0.0667 | 13.5 | resnet_unified_film_on_energy_on | 0.00028 | 1.43 | 5.58 | 0.74 |
| 1.50 | Ti2p | 0.1000 | 9.0 | 1homo | 0.00030 | 1.85 | 5.58 | 0.57 |
| 1.50 | Ti2p | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00052 | 1.17 | 9.01 | 0.57 |
| 1.50 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00072 | 1.03 | 10.13 | 1.10 |
| 1.50 | Ti2p | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00037 | 1.15 | 6.62 | 0.57 |
| 2.00 | Cl2p | 0.0595 | 15.1 | 1homo | 0.00027 | 1.86 | 5.18 | 0.09 |
| 2.00 | Cl2p | 0.0595 | 15.1 | resnet_1homo_unified_film_on | 0.00024 | 1.49 | 4.89 | 0.11 |
| 2.00 | Cl2p | 0.0595 | 15.1 | resnet_regional_film_on_energy_on | 0.00269 | 8.11 | 26.46 | 0.30 |
| 2.00 | Cl2p | 0.0595 | 15.1 | resnet_unified_film_on_energy_on | 0.00026 | 1.38 | 5.15 | 0.10 |
| 2.00 | N1s | 0.0841 | 10.7 | 1homo | 0.00028 | 2.28 | 5.25 | 0.90 |
| 2.00 | N1s | 0.0841 | 10.7 | resnet_1homo_unified_film_on | 0.00034 | 4.69 | 7.73 | 1.06 |
| 2.00 | N1s | 0.0841 | 10.7 | resnet_regional_film_on_energy_on | 0.00071 | 4.13 | 12.24 | 0.96 |
| 2.00 | N1s | 0.0841 | 10.7 | resnet_unified_film_on_energy_on | 0.00037 | 3.52 | 8.00 | 0.94 |
| 2.00 | O1s | 0.0707 | 12.7 | 1homo | 0.00026 | 1.60 | 5.21 | 0.58 |
| 2.00 | O1s | 0.0707 | 12.7 | resnet_1homo_unified_film_on | 0.00025 | 1.17 | 5.30 | 0.67 |
| 2.00 | O1s | 0.0707 | 12.7 | resnet_regional_film_on_energy_on | 0.00025 | 1.12 | 5.13 | 1.00 |
| 2.00 | O1s | 0.0707 | 12.7 | resnet_unified_film_on_energy_on | 0.00026 | 2.24 | 5.24 | 0.69 |
| 2.00 | Si2p | 0.0500 | 18.0 | 1homo | 0.00028 | 2.06 | 5.32 | 0.48 |
| 2.00 | Si2p | 0.0500 | 18.0 | resnet_1homo_unified_film_on | 0.00025 | 1.39 | 5.06 | 0.50 |
| 2.00 | Si2p | 0.0500 | 18.0 | resnet_regional_film_on_energy_on | 0.00057 | 3.30 | 9.25 | 1.28 |
| 2.00 | Si2p | 0.0500 | 18.0 | resnet_unified_film_on_energy_on | 0.00029 | 1.46 | 5.67 | 0.55 |
| 2.00 | Ti2p | 0.1000 | 9.0 | 1homo | 0.00028 | 1.90 | 5.44 | 0.53 |
| 2.00 | Ti2p | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00090 | 1.69 | 12.50 | 0.58 |
| 2.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00074 | 0.96 | 10.94 | 0.70 |
| 2.00 | Ti2p | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00037 | 1.55 | 7.63 | 0.54 |
| 3.00 | Cl2p | 0.0439 | 20.5 | 1homo | 0.00026 | 1.83 | 5.12 | 0.06 |
| 3.00 | Cl2p | 0.0439 | 20.5 | resnet_1homo_unified_film_on | 0.00025 | 1.55 | 5.03 | 0.10 |
| 3.00 | Cl2p | 0.0439 | 20.5 | resnet_regional_film_on_energy_on | 0.00114 | 6.73 | 15.36 | 0.10 |
| 3.00 | Cl2p | 0.0439 | 20.5 | resnet_unified_film_on_energy_on | 0.00027 | 1.11 | 5.34 | 0.09 |
| 3.00 | N1s | 0.0760 | 11.8 | 1homo | 0.00026 | 2.32 | 5.14 | 0.85 |
| 3.00 | N1s | 0.0760 | 11.8 | resnet_1homo_unified_film_on | 0.00073 | 8.68 | 13.14 | 1.21 |
| 3.00 | N1s | 0.0760 | 11.8 | resnet_regional_film_on_energy_on | 0.00074 | 2.84 | 12.25 | 0.94 |
| 3.00 | N1s | 0.0760 | 11.8 | resnet_unified_film_on_energy_on | 0.00046 | 5.32 | 10.13 | 0.93 |
| 3.00 | O1s | 0.0577 | 15.6 | 1homo | 0.00026 | 1.66 | 5.17 | 0.53 |
| 3.00 | O1s | 0.0577 | 15.6 | resnet_1homo_unified_film_on | 0.00027 | 1.85 | 5.77 | 0.78 |
| 3.00 | O1s | 0.0577 | 15.6 | resnet_regional_film_on_energy_on | 0.00025 | 1.34 | 5.13 | 0.78 |
| 3.00 | O1s | 0.0577 | 15.6 | resnet_unified_film_on_energy_on | 0.00026 | 2.11 | 5.25 | 0.65 |
| 3.00 | Si2p | 0.0333 | 27.0 | 1homo | 0.00028 | 1.98 | 5.28 | 0.44 |
| 3.00 | Si2p | 0.0333 | 27.0 | resnet_1homo_unified_film_on | 0.00029 | 1.31 | 5.50 | 0.55 |
| 3.00 | Si2p | 0.0333 | 27.0 | resnet_regional_film_on_energy_on | 0.00052 | 1.78 | 8.45 | 0.85 |
| 3.00 | Si2p | 0.0333 | 27.0 | resnet_unified_film_on_energy_on | 0.00032 | 1.06 | 5.78 | 0.94 |
| 3.00 | Ti2p | 0.1000 | 9.0 | 1homo | 0.00029 | 1.70 | 5.50 | 0.58 |
| 3.00 | Ti2p | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00106 | 2.72 | 13.20 | 0.60 |
| 3.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00079 | 1.02 | 11.51 | 0.63 |
| 3.00 | Ti2p | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00038 | 2.00 | 6.73 | 0.62 |
| 4.00 | Cl2p | 0.0354 | 25.5 | 1homo | 0.00027 | 1.93 | 5.14 | 0.07 |
| 4.00 | Cl2p | 0.0354 | 25.5 | resnet_1homo_unified_film_on | 0.00025 | 1.43 | 5.06 | 0.09 |
| 4.00 | Cl2p | 0.0354 | 25.5 | resnet_regional_film_on_energy_on | 0.00103 | 5.26 | 13.00 | 0.13 |
| 4.00 | Cl2p | 0.0354 | 25.5 | resnet_unified_film_on_energy_on | 0.00026 | 1.03 | 5.19 | 0.12 |
| 4.00 | N1s | 0.0707 | 12.7 | 1homo | 0.00027 | 2.23 | 5.15 | 0.95 |
| 4.00 | N1s | 0.0707 | 12.7 | resnet_1homo_unified_film_on | 0.00059 | 7.44 | 12.13 | 1.02 |
| 4.00 | N1s | 0.0707 | 12.7 | resnet_regional_film_on_energy_on | 0.00091 | 1.97 | 14.30 | 1.21 |
| 4.00 | N1s | 0.0707 | 12.7 | resnet_unified_film_on_energy_on | 0.00045 | 3.09 | 10.22 | 1.28 |
| 4.00 | O1s | 0.0500 | 18.0 | 1homo | 0.00027 | 1.66 | 5.18 | 0.60 |
| 4.00 | O1s | 0.0500 | 18.0 | resnet_1homo_unified_film_on | 0.00033 | 2.50 | 6.75 | 0.68 |
| 4.00 | O1s | 0.0500 | 18.0 | resnet_regional_film_on_energy_on | 0.00027 | 1.23 | 5.51 | 0.96 |
| 4.00 | O1s | 0.0500 | 18.0 | resnet_unified_film_on_energy_on | 0.00026 | 1.79 | 5.31 | 1.10 |
| 4.00 | Si2p | 0.0250 | 36.0 | 1homo | 0.00028 | 1.92 | 5.36 | 0.96 |
| 4.00 | Si2p | 0.0250 | 36.0 | resnet_1homo_unified_film_on | 0.00027 | 1.45 | 5.33 | 0.99 |
| 4.00 | Si2p | 0.0250 | 36.0 | resnet_regional_film_on_energy_on | 0.00097 | 2.47 | 10.72 | 1.12 |
| 4.00 | Si2p | 0.0250 | 36.0 | resnet_unified_film_on_energy_on | 0.00039 | 1.23 | 6.55 | 2.54 |
| 4.00 | Ti2p | 0.1000 | 9.0 | 1homo | 0.00029 | 1.69 | 5.54 | 0.66 |
| 4.00 | Ti2p | 0.1000 | 9.0 | resnet_1homo_unified_film_on | 0.00166 | 3.98 | 17.83 | 0.68 |
| 4.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00082 | 1.30 | 11.96 | 0.73 |
| 4.00 | Ti2p | 0.1000 | 9.0 | resnet_unified_film_on_energy_on | 0.00052 | 1.56 | 8.75 | 1.17 |
