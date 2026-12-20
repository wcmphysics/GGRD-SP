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
| resnet_regional_film_on_energy_on | resnet | False | True | True | num_layers=3, kernel_size=29 |

## 3. Overall Test-Split Summary

| Ratio | Per-region delta E (eV) | Model | Norm MSE | Peak Err (%) | Chebyshev Err (%) | Atomic-% MAE | Epochs | Time (s) |
|---|---|---|---|---|---|---|---|---|
| 1.00 | Si2p:0.1000, Cl2p:0.1000, O1s:0.1000, N1s:0.1000, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00064 | 2.03 | 10.83 | 4.21 | 100 | 147.4 |
| 1.50 | Si2p:0.0667, Cl2p:0.0738, O1s:0.0816, N1s:0.0904, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00072 | 3.54 | 10.81 | 1.47 | 100 | 162.9 |
| 2.00 | Si2p:0.0500, Cl2p:0.0595, O1s:0.0707, N1s:0.0841, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00099 | 3.52 | 12.80 | 0.85 | 100 | 162.8 |
| 3.00 | Si2p:0.0333, Cl2p:0.0439, O1s:0.0577, N1s:0.0760, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00069 | 2.74 | 10.54 | 0.66 | 100 | 161.6 |
| 4.00 | Si2p:0.0250, Cl2p:0.0354, O1s:0.0500, N1s:0.0707, Ti2p:0.1000 | resnet_regional_film_on_energy_on | 0.00080 | 2.44 | 11.10 | 0.83 | 100 | 165.8 |

## 4. Per-Region Test-Split Breakdown

| Ratio | Region | delta E (eV) | Shift (px) | Model | Norm MSE | Peak Err (%) | Chebyshev Err (%) | Atomic-% MAE |
|---|---|---|---|---|---|---|---|---|
| 1.00 | Cl2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00107 | 2.92 | 15.86 | 0.33 |
| 1.00 | N1s | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00059 | 2.80 | 12.00 | 3.24 |
| 1.00 | O1s | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00027 | 1.02 | 5.33 | 3.69 |
| 1.00 | Si2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00060 | 2.29 | 11.32 | 10.19 |
| 1.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00066 | 1.11 | 9.64 | 3.58 |
| 1.50 | Cl2p | 0.0738 | 12.2 | resnet_regional_film_on_energy_on | 0.00146 | 7.80 | 17.81 | 0.56 |
| 1.50 | N1s | 0.0904 | 10.0 | resnet_regional_film_on_energy_on | 0.00062 | 3.67 | 11.09 | 1.40 |
| 1.50 | O1s | 0.0816 | 11.0 | resnet_regional_film_on_energy_on | 0.00025 | 1.02 | 5.13 | 1.55 |
| 1.50 | Si2p | 0.0667 | 13.5 | resnet_regional_film_on_energy_on | 0.00058 | 4.17 | 9.89 | 2.75 |
| 1.50 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00072 | 1.03 | 10.13 | 1.10 |
| 2.00 | Cl2p | 0.0595 | 15.1 | resnet_regional_film_on_energy_on | 0.00269 | 8.11 | 26.46 | 0.30 |
| 2.00 | N1s | 0.0841 | 10.7 | resnet_regional_film_on_energy_on | 0.00071 | 4.13 | 12.24 | 0.96 |
| 2.00 | O1s | 0.0707 | 12.7 | resnet_regional_film_on_energy_on | 0.00025 | 1.12 | 5.13 | 1.00 |
| 2.00 | Si2p | 0.0500 | 18.0 | resnet_regional_film_on_energy_on | 0.00057 | 3.30 | 9.25 | 1.28 |
| 2.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00074 | 0.96 | 10.94 | 0.70 |
| 3.00 | Cl2p | 0.0439 | 20.5 | resnet_regional_film_on_energy_on | 0.00114 | 6.73 | 15.36 | 0.10 |
| 3.00 | N1s | 0.0760 | 11.8 | resnet_regional_film_on_energy_on | 0.00074 | 2.84 | 12.25 | 0.94 |
| 3.00 | O1s | 0.0577 | 15.6 | resnet_regional_film_on_energy_on | 0.00025 | 1.34 | 5.13 | 0.78 |
| 3.00 | Si2p | 0.0333 | 27.0 | resnet_regional_film_on_energy_on | 0.00052 | 1.78 | 8.45 | 0.85 |
| 3.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00079 | 1.02 | 11.51 | 0.63 |
| 4.00 | Cl2p | 0.0354 | 25.5 | resnet_regional_film_on_energy_on | 0.00103 | 5.26 | 13.00 | 0.13 |
| 4.00 | N1s | 0.0707 | 12.7 | resnet_regional_film_on_energy_on | 0.00091 | 1.97 | 14.30 | 1.21 |
| 4.00 | O1s | 0.0500 | 18.0 | resnet_regional_film_on_energy_on | 0.00027 | 1.23 | 5.51 | 0.96 |
| 4.00 | Si2p | 0.0250 | 36.0 | resnet_regional_film_on_energy_on | 0.00097 | 2.47 | 10.72 | 1.12 |
| 4.00 | Ti2p | 0.1000 | 9.0 | resnet_regional_film_on_energy_on | 0.00082 | 1.30 | 11.96 | 0.73 |
