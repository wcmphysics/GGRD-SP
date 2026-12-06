# ASPP+Transformer Binding-Energy Encoding Ablation Study

## 1. Experiment Setup

Controlled 4-way ablation of the two physical binding-energy mechanisms added to `ASPPWithTransformer1D` ([aspp_transformer.py](file:///d:/git/GGRD-SP/models/aspp_transformer.py)):

* **Early coordinate input (`use_energy_input_channels`):** `False` (1-channel `[intensity]`) vs. `True` (3-channel `[intensity, E_B / 1000.0, dE_B]` into `ResNet1DBackbone`).
* **Transformer positional encoding (`energy_pos_encoding_mode`):** `"grid"` (`SinusoidalPositionalEncoding1D` on `[0, 100]`) vs. `"rope_and_macro"` (1D physical-eV RoPE with `λ ∈ [0.2, 50.0]` eV + `MacroEnergyPositionalEncoding1D` with `λ ∈ [50.0, 4000.0]` eV).

### Fixed Pipeline Configuration
* **Config:** `config/config.yaml` + `config/aspp_with_transformer.yaml` (`model_type: aspp_with_transformer`, `unified_model: true`, `use_film: false`)
* **Architecture & Training:** `epochs: 50`, `batch_size: 16`, `learning_rate: 0.001`, `deeplabv3_backbone_channel: 32`, `deeplabv3_aspp_channel: 32`, `fov_transformer_layers: 1`, `energy_transformer_layers: 2`, `transformer_heads: 4`, `torch.manual_seed(42)`
* **Dataset & Split (`splitting.method: material`):**
  * `train`: 900 spectra (`PMG`, 70%)
  * `val`: 360 spectra (`PMG`, 30%)
  * `test`: 630 spectra (`PMG_E`, 100% — unseen material generalization)
  * Untransformed source-vs-target baseline `test_base_mae`: **0.7752%** (`Ti2p`: 0.751, `N1s`: 0.794, `O1s`: 0.746, `Cl2p`: 0.102, `Si2p`: 1.483)

---

## 2. Cost Function (`SpectralLoss`) Convergence

| Variant | Early Ch | Transformer PE | Ep 1 Train / Val | Ep 10 Train / Val | Ep 25 Train / Val | Final Train / Best Val (Ep) |
|---|---|---|---|---|---|---|
| `1_both_off` | `False` | `grid` | 0.078896 / 0.008096 | 0.026467 / 0.008972 | 0.002238 / 0.001051 | 0.001470 / 0.000450 (47) |
| `2_early_only` | `True` | `grid` | 0.086328 / 0.015700 | 0.004236 / 0.000837 | 0.002851 / 0.000578 | 0.001429 / 0.000452 (50) |
| `3_transformer_only` | `False` | `rope_and_macro` | 0.065153 / **0.005723** | **0.003346** / **0.000813** | **0.001714** / **0.000514** | **0.001209** / **0.000421** (47) |
| `4_both_on` | `True` | `rope_and_macro` | 0.110439 / 0.020530 | 0.005611 / 0.001286 | 0.002532 / 0.000649 | 0.001512 / 0.000454 (50) |

* Enabling either energy mechanism accelerates early convergence by ~10× at Epoch 10 (`val_loss`: `0.008972` → `0.000813–0.001286`).
* `3_transformer_only` achieves the lowest training (`0.001209`) and best validation (`0.000421`) `SpectralLoss`.

---

## 3. Prediction & Atomic Percentage MAE (`PMG` → unseen `PMG_E`)

| Variant | Train Peak Err | Test Peak Err | Test Cheb | Train At.% MAE | Test At.% MAE | Test `Ti2p` | Test `N1s` | Test `O1s` | Test `Cl2p` | Test `Si2p` |
|---|---|---|---|---|---|---|---|---|---|---|
| `1_both_off` | 1.85% | **6.83%** | 14.36% | 0.9056 | 2.8518 | 1.883 | 2.880 | 2.589 | 0.286 | 6.621 |
| `2_early_only` | 2.07% | 7.32% | **14.22%** | **0.6094** | **1.2192** | **1.212** | **1.916** | **1.077** | **0.110** | **1.781** |
| `3_transformer_only` | 1.86% | 8.51% | 14.66% | 0.7054 | 4.3980 | 5.247 | 2.354 | 5.162 | 0.535 | 8.692 |
| `4_both_on` | **1.76%** | 8.58% | 14.39% | 0.6466 | 2.5062 | 2.134 | 2.516 | 1.794 | 0.154 | 5.933 |

*(Untransformed baseline `test_base_mae` = `0.7752`)*

---

## 4. Feature Importance & Takeaways

1. **`use_energy_input_channels=True` (Early 3-Channel Coordinate Stem) — Most Important Positive Feature:**
   * Consistently improves both in-distribution (`train_at_mae`: `0.9056 → 0.6094`) and cross-material (`test_at_mae`: `2.8518 → 1.2192`, -57.2% with `grid`; `4.3980 → 2.5062`, -43.0% with `rope_and_macro`) atomic-% accuracy.
   * Giving the ResNet backbone and ASPP branches smooth `[intensity, E_B / 1000, dE_B]` features provides region and step-size awareness without high-frequency overfitting.

2. **`energy_pos_encoding_mode="rope_and_macro"` (Transformer RoPE + Macro PE) — Fastest Convergence, Hurts OOD `PMG_E` Atomic-%:**
   * Produces the fastest `SpectralLoss` convergence (`best_val = 0.000421`) and lower `train_at_mae` (`0.9056 → 0.7054` vs. `1_both_off`), **but** worsens `PMG_E` test atomic-% MAE (`1.2192 → 2.5062` with early channels; `2.8518 → 4.3980` without) and raises `test_peak_err%` (`6.83–7.32%` → `8.51–8.58%`).
   * Because `PMG_E` is an unseen material in `test`, the finer-grained `rope_and_macro` attention (`λ_min = 0.2 eV` + `MacroEnergyPositionalEncoding1D`) fits `PMG`'s training/val spectra more tightly, hurting out-of-distribution peak-area/background transfer on `Ti2p`, `O1s`, and `Si2p`.

3. **Practical Recommendation:**
   * For cross-material generalization (`splitting.method: material`), **`2_early_only` (`use_energy_input_channels: true`, `energy_pos_encoding_mode: "grid"`)** is the strongest configuration in this study (`test_at_mae = 1.2192` vs. `2.5062` for `both_on`).
