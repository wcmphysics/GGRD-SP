# Fixed Binding-Energy Grid ($\Delta E$) Architecture & Implementation Plan

## Goal Description

### 1. Problem Diagnosis in the Current Codebase
Currently, [data_generation.yaml](file:///d:/git/GGRD-SP/config/base/data_generation.yaml#L494) fixes `n_points: 100` for every regional scan regardless of its physical binding-energy range:

| Region (Recipe) | Energy Range (eV) | Span (eV) | Current $\Delta E$ (`n_points=100`) | Points at Fixed $\Delta E = 0.10\text{ eV}$ |
| :--- | :--- | :---: | :---: | :---: |
| `N1s`, `O1s`, `Cl2p`, `Si2p`, `Hf4f` | e.g. `[526, 536]` | 10.0 | **0.101 eV** | 101 |
| `C1s`, `Si2s` | e.g. `[279, 291]` | 12.0 | **0.121 eV** | 121 |
| `Si2p` (`LAO_RCP`) | `[96, 112]` | 16.0 | **0.162 eV** | 161 |
| `Ti2p` | `[452, 470]` | 18.0 | **0.182 eV** | 181 |
| `La3d` (`LAO_RCP`) | `[830, 860]` | 30.0 | **0.303 eV** | 301 |

Under `unified_model: true`, a discrete convolutional kernel (`kernel_size = 7`) spans **0.61 eV** in `O1s` but **1.82 eV** in `La3d`—a **3× distortion in physical receptive field**. Even sliding-window unified mode currently triggers a warning in [dataset.py](file:///d:/git/GGRD-SP/models/dataset.py#L640-L658) because a fixed point window `w_pts` spans different eV widths across regions. Furthermore, real XPS instruments acquire regional spectra at a fixed step size (typically $\Delta E = 0.05$ or $0.10\text{ eV}$), making fixed $\Delta E$ both physically realistic and necessary to avoid under-sampling narrow peaks in wide regions like `La3d`.

Adopting a fixed $\Delta E$ introduces two engineering and modeling challenges:
1. **Ragged regional lengths ($L_r$ varies by region):** threatens 2D rectangular NumPy vectorization in `SpectralDataBundle` (`ary_intensity`, `ary_energy`) and batched tensor execution in PyTorch.
2. **Sequence-length dependence:** fixed-dimension layers (such as MLPs or MLP-Mixers) require a constant input vector length $D_{\text{in}}$, unlike length-agnostic 1D CNNs or RoPE Transformers.

---

### 2. How ML & Scientific-ML Practitioners Solve This Problem

Across spectroscopy (Raman, FTIR, NMR, astronomical surveys such as SDSS/DESI and Polymathic AI's *OmniSpectra*), speech/audio (ESPnet, Whisper), time-series foundation models (*PatchTST*, *PatchTSMixer*), and operator learning (*FNO*, *DeepONet*, *CKConv*), data scientists use five established patterns:

```mermaid
flowchart TD
    Problem["Fixed Physical Step (dE) -> Variable Region Lengths L_r"]
    Problem --> Storage["Challenge 1: Storage & PyTorch Batching"]
    Problem --> Arch["Challenge 2: Fixed-Size Models (MLP / Mixer)"]

    Storage --> S1["1A. Right-Padded 2D Array (N, L_max) + NaN Guard & n_points"]
    Storage --> S2["1B. CSR Jagged 1D Buffer (values + offsets) / NestedTensor"]
    Storage --> S3["1C. Length-Bucketed BatchSampler (Zero-Padding Batches)"]

    Arch --> A1["2A. Fixed-eV Sliding Patches (PatchTST / PatchTSMixer style)"]
    Arch --> A2["2B. Basis-Projection Functional MLP (FDA / Chebyshev / DeepONet)"]
    Arch --> A3["2C. Global Max-Span Canvas Padding + Loss Mask"]
    Arch --> A4["2D. Continuous Physical-eV Kernels on Arbitrary Grids (CKConv / Homo1D)"]
```

#### Solving Challenge (1): Storage & PyTorch Performance
* **Exploiting Discrete Length Cardinality via Length-Bucketed Batching (`BucketBatchSampler`):**
  Unlike NLP or speech where every sentence has a unique length, **XPS lengths are discrete per `(recipe, region)`**—an entire dataset has only **3 to 7 distinct lengths** (e.g. $L_r \in \{101, 121, 161, 181, 301\}$). In speech and multi-band astronomy, practitioners use a **length-bucketed `BatchSampler`** that forms shuffled mini-batches *within* each unique sequence length $L_r$ and shuffles the batch order across an epoch. Every batch fed to PyTorch is a **100% dense rectangular tensor `(B, 1, L_r)`** with **zero padding waste, zero masking FLOPs, and zero BatchNorm/ReflectionPad edge corruption**.
* **NumPy Container Pattern — NaN-Padded 2D Matrix `(N_rows, L_max)` + `n_points` vs. CSR 1D Buffer vs. `torch.nested`:**
  * *Why not `torch.nested` (`layout=torch.jagged`)?* PyTorch 2.x NestedTensors target GPU FlashAttention/SDPA in Transformers; on CPU, `Conv1d`, `ReflectionPad1d`, `BatchNorm1d`, and `torch.searchsorted` lack full jagged kernel coverage.
  * *NaN-Right-Padded 2D NumPy Array `(N_rows, L_max)` + `df_meta["n_points"]` (Standard in astronomical & multi-window spectral pipelines):* Because $L_{\max} / L_{\text{mean}} \approx 301 / 140 \approx 2.1\times$, a 5,000-row float32 matrix takes only **~6 MB RAM**. Padding unused trailing columns `[L_i : L_max]` with `np.nan` (rather than `0.0`) provides an automatic safety net: any un-masked `np.mean` or `np.trapz` immediately surfaces `NaN` rather than silently corrupting die flux or mean intensity, while valid masks (`col_idx < n_points[:, None]`) preserve full C-level vectorized NumPy reductions.
  * *CSR Packed 1D Buffer (`values[sum(L_i)]` + `offset`, `n_points`):* Zero padding memory, used in large-scale mass-spectrometry/proteomics (`mzML` / Apache Arrow `ListArray`), at the cost of requiring helper accessors (`bundle.get_row(i)`) instead of `ary_intensity[i]`.

#### Solving Challenge (2): Making MLPs & Fixed-Length Networks Work Under Fixed $\Delta E$

| Strategy | ML Literature Precedent | How It Works Under Fixed $\Delta E$ | Pros | Cons / Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **2A. Fixed-eV Patch MLP / Mixer** *(Recommended)* | *PatchTST* (Nie et al., ICLR 2023), *PatchTSMixer* (IBM), 1D ViTs in Raman/NIR | Because $\Delta E$ is constant, a physical window $W_{\text{eV}}$ (e.g. $6.0\text{ eV}$) maps to the **exact same integer point count $W$** (e.g. $61$ pts) in every region! Longer regions simply yield more $W$-point patches. A `ResidualPatchMLP1D` or `PatchMixer1D` maps $\mathbb{R}^W \to \mathbb{R}^W$, and overlap-averaging (with optional Hann/cosine windowing) reconstructs full spectra of any length $L_r$. | **Zero padding**; dense `(B, 1, W)` PyTorch speed; sliding stride gives translation equivariance (critical for MLPs); supports strict **1-homogeneity** (bias-free MLP) for QC $\to$ EXP. | Receptive field per forward pass is bounded by $W_{\text{eV}}$ (e.g. 6–10 eV), though FiLM `region_energy_bounds` provides global context. |
| **2B. Functional Basis Residual MLP** *(Best for full-region MLP)* | Functional Data Analysis (Ramsay & Silverman), *DeepONet* (Lu et al., 2021), Chebyshev/FNO spectral layers | Project variable-length $I(E)$ onto $M$ fixed orthogonal Chebyshev/cosine basis functions on $u \in [-1, 1]$ via quadrature ($c \in \mathbb{R}^M$), run any fixed-size MLP $\Delta c = \text{MLP}(c, \text{cond})$, and evaluate residual $\Delta I(E) = \Phi(u)\,\Delta c$ back onto the region's $L_r$-point grid: $\hat{I} = I + \Delta I$. | Works on **full regions without sliding windows**; global receptive field across full region; parameter count independent of $L_r$; strictly **1-homogeneous** if MLP is bias-free. | Sharp local glitches narrower than highest basis degree $M$ are smoothed in $\Delta I$ (mitigated by residual formulation $I + \Delta I$ or high $M \approx 32\text{–}64$). |
| **2C. Max-Span Canvas Padding + Mask** | Traditional fixed-grid speech/survey MLPs | Center-embed every scan into `(B, 1, L_max)` (e.g. 301 pts) using reflection/edge-clamping on inputs, apply an $L_{\max} \times L_{\max}$ MLP, and crop/mask the output back to $L_r$ in loss & inference. | Simplest conceptual wrapper around a raw $L_{\max}$-wide MLP. | **Poor statistical efficiency & shift sensitivity**: outer MLP weights ($>10\text{ eV}$) only receive gradients from wide scans (`Ti2p`, `La3d`); padded input values leak into valid outputs through dense matrix multiplication (`W @ x_padded`). |
| **2D. Physical-eV Stencil / Continuous Kernel (`CKConv`)** | *CKConv* (Romero et al., ICLR 2022), Neural Operators, GGRD-SP's own `Homo1D` | Keep arbitrary/native grids, but evaluate kernels at fixed physical eV offsets $E \pm k\,\delta E$ via differentiable 1D interpolation (already in [homo1d.py](file:///d:/git/GGRD-SP/models/homo1d.py#L261-L303)) or an MLP generating kernel weights $K(\Delta E)$. | Works even when different tools or legacy files have *different* native $\Delta E$ without pre-resampling! | Does not by itself create a dense feature-space MLP; wide regions at `n_points=100` remain physically under-sampled ($0.30\text{ eV}$/pt). |

---

## User Review Required

> [!IMPORTANT]
> **Recommended Hybrid Strategy:**
> Combining **(1A + 1C)** for data/batching with **(2A, plus optional 2B)** for models solves both difficulties cleanly while preserving GGRD-SP's existing pipeline structure and QC $\to$ EXP 1-homogeneity:
> 1. **Grid & Bundle:** Support `delta_e_ev` (e.g. `0.1` eV) in data generation (keeping `n_points` optional when `delta_e_ev: null` for 100% backward compatibility). Store `ary_intensity` and `ary_energy` as `(N_rows, N_max_points)` right-padded with `np.nan` beyond each row's `df_meta["n_points"]`.
> 2. **PyTorch Performance:**
>    - When `use_sliding_window: true`, fixed $\Delta E$ makes every `window_size_ev` patch have the **exact same point count $W$ across all regions**—eliminating the current unified sliding-window eV mismatch warning and producing uniform `(B, 1, W)` batches!
>    - When `use_sliding_window: false`, use a **`LengthBucketBatchSampler`** so full-region training/validation always runs on dense unpadded `(B, 1, L_r)` tensors per mini-batch.
> 3. **MLP Support:** Add a sequence-to-sequence **Patch/Fixed-Length Residual MLP (`mlp` / `mlp_1homo`)** (operating directly on fixed-$W$ patches with optional Hann-weighted overlap reconstruction) and/or a **Functional Chebyshev Basis MLP (`basis_mlp`)** if you also want full-region (`use_sliding_window: false`) MLP training.

---

## Open Questions

> [!IMPORTANT]
> Before any code is modified, please let me know your preferences on these four design choices:

1. **Scope — Design Exploration vs. Immediate Implementation:** Would you like to move forward with implementing fixed $\Delta E$ in the codebase right now, or refine the architectural design first?
2. **Container Representation for Variable-Length Spectra (`SpectralDataBundle`):**
   - **Option A (Recommended):** Keep 2D NumPy arrays `(N_rows, L_max)` right-padded with `np.nan` past `df_meta["n_points"]`, updating `SpectralDataBundle.validate()` and Stages 4–5/10–12 to slice or mask by `n_points`. (Minimal diff, loud failure on unmasked bugs, ~6 MB memory).
   - **Option B:** Switch `SpectralDataBundle` to packed 1D CSR arrays (`values` + `offsets`, `n_points`) with helper accessors.
3. **Target MLP Architecture(s) to Support:**
   - **Option 2A (`ResidualPatchMLP` / `PatchMixer1D` via fixed-eV sliding windows):** Best synergy with fixed $\Delta E$, dense `(B, 1, W)` tensors, translation-equivariant via stride overlap, supports 1-homogeneous `mlp_1homo`.
   - **Option 2B (`BasisMLP1D` via orthogonal Chebyshev projection):** Enables full-region (`use_sliding_window: false`) MLPs on arbitrary $L_r$ without padding leakage.
   - **Both 2A and 2B**, or **data/pipeline support first** (deferring new MLP models to a separate PR)?
4. **Backward Compatibility Mode in `data_generation`:** Should `delta_e_ev` (e.g., `0.1` eV) coexist with `n_points` via an explicit mutually-exclusive or mode switch (e.g. `grid_mode: "fixed_de" | "fixed_points"`) so existing unit tests using `n_points: 100` continue passing unchanged?

---

## Proposed Changes (Recommended Architecture)

Below is the concrete implementation blueprint assuming **Option A (NaN-guarded 2D container + `n_points`)**, **Length-Bucketed Batching**, **Fixed-eV Patch Alignment**, and **Patch Residual MLP (`mlp` / `mlp_1homo`)**. We will adjust this plan based on your answers above.

### Component 1: Config Schema & Fixed-$\Delta E$ Data Generation

#### [MODIFY] [config_schema.py](file:///d:/git/GGRD-SP/utility/config_schema.py)
#### [MODIFY] [data_generation.yaml](file:///d:/git/GGRD-SP/config/base/data_generation.yaml)
#### [MODIFY] [pseudo_measurement.py](file:///d:/git/GGRD-SP/utility/pseudo_measurement.py)
* Add `delta_e_ev: float | None = None` to ` data_generation` config schema (when `delta_e_ev` is set, e.g. `0.10`, each recipe region `[e_low, e_high]` generates `n_pts = int(round((e_high - e_low) / delta_e_ev)) + 1` points via `e_low + np.arange(n_pts) * delta_e_ev`; when `None`, falls back to `n_points`).
* Record exact per-row `n_points` in `df_meta["n_points"]` and allocate `(N_rows, max_n_points)` float32 arrays filled with `np.nan` in trailing `[n_pts:]` positions.

---

### Component 2: Ragged-Aware `SpectralDataBundle` & Stages 4–5 / 11–12

#### [MODIFY] [bundle.py](file:///d:/git/GGRD-SP/utility/bundle.py)
* Update `SpectralDataBundle.validate()` to support `df_meta["n_points"]`:
  * When all rows have `n_points == ary_intensity.shape[1]` (or `n_points` absent), run the fast vectorized rectangular check.
  * When `n_points` varies across rows ($3 \le L_i \le L_{\max}$), validate finiteness and strict energy monotonicity on `[:L_i]` and verify trailing `[L_i:]` entries are `np.nan`.
* Add lightweight helper `row_slice(idx) -> tuple[np.ndarray, np.ndarray]` returning valid 1D `(intensity, energy)` views of length `L_i`.

#### [MODIFY] [flux_and_intensity.py](file:///d:/git/GGRD-SP/utility/flux_and_intensity.py)
#### [MODIFY] [normalization.py](file:///d:/git/GGRD-SP/utility/normalization.py)
#### [MODIFY] [standardize.py](file:///d:/git/GGRD-SP/utility/standardize.py)
* Replace unmasked `np.mean(sub_intensity, axis=-1)` and `trapezoid_integral(sub_intensity, sub_energy, axis=-1)` with masked / per-`n_points`-group vectorized reductions so trailing `NaN`s never enter regional mean intensity, trapezoidal regional flux (`np.where` edge-hold on masked energy/intensity gives exact `0.0` tail integral!), regional max intensity, or train-source RMS standardization:
```python
valid_mask = np.arange(sub_intensity.shape[1])[None, :] < n_pts[:, None]
mean_regional = np.sum(np.where(valid_mask, sub_intensity, 0.0), axis=-1) / n_pts
```

#### [MODIFY] [quantification.py](file:///d:/git/GGRD-SP/utility/quantification.py) & [evaluation.py](file:///d:/git/GGRD-SP/utility/evaluation.py) & `denoise/`
* Slice `ary_energy[spec_idx, :n_pts]` and `ary_intensity[spec_idx, :n_pts]` when invoking `calculate_shirley_background`, per-sample evaluation metrics, and regional GP/SavGol/Wavelet/Fourier denoising.

---

### Component 3: Zero-Padding PyTorch Datasets, Length-Bucketed Batching & Fixed-eV Patches

#### [MODIFY] [dataset.py](file:///d:/git/GGRD-SP/models/dataset.py)
* **Per-region `SpectrumPairDataset` grouping inside `create_unified_dataset`:**
  * Instead of stacking unequal-length regions into a single NaN-padded 3D tensor, hold a `MultiLengthSpectrumPairDataset` backed by per-region dense `SpectrumPairDataset` blocks (each of shape `(N_r, 1, L_r)` with zero `NaN`s).
  * **When `use_sliding_window: true`:** Compute `(w_pts, s_pts)` from each region's $\Delta E$. Under fixed $\Delta E$, every region yields the **exact same `w_pts`**! Merge per-region `SpectrumPatchDataset` instances via the existing `SpectrumPatchDataset.concatenate(...)` ([dataset.py](file:///d:/git/GGRD-SP/models/dataset.py#L237-L273)), suppressing the geometry mismatch warning when physical eV spans match within tolerance.
  * **When `use_sliding_window: false` (and for full-spectrum val/test loaders):** Provide `LengthBucketBatchSampler(lengths, batch_size, shuffle=True)` in `create_dataloaders`, yielding pure rectangular `(B, 1, L_r)` batches with zero padding.
* Ensure `instantiate_model` receives `min(lengths)` as its minimum-length guard (`n_points_generalized`) so kernel-size and UNet depth (`2**depth <= min_L`) validations check against the shortest active region.

#### [MODIFY] [trainer.py](file:///d:/git/GGRD-SP/models/trainer.py) & [inference.py](file:///d:/git/GGRD-SP/models/inference.py)
* Update `evaluate_sliding_window` and `predict_spectra` to reconstruct each row to its own `n_pts` and write back into `(N_pred, L_max)` with trailing `np.nan`.
* Add optional `window_weight_mode: "uniform" | "hann"` to `reconstruct_from_patches` in [patching.py](file:///d:/git/GGRD-SP/utility/patching.py) so patch-based MLPs blend overlapping window predictions smoothly without step discontinuities at window edges.

---

### Component 4: Sequence-Length-Sensitive Models (`mlp` / `mlp_1homo` & Optional `basis_mlp`)

#### [NEW] [mlp.py](file:///d:/git/GGRD-SP/models/mlp.py)
#### [MODIFY] [factory.py](file:///d:/git/GGRD-SP/models/factory.py)
* Implement `ResidualMLP1D` (`model_type: "mlp"`) and strictly 1-homogeneous `ResidualMLP1Homo1D` (`model_type: "mlp_1homo"`, bias-free & BatchNorm-free, satisfying $f(c\cdot x) = c\cdot f(x)$ for $c > 0$):
  * Accepts fixed-length `(B, 1, W)` tensors (either fixed-eV sliding patches across variable-length regions, or single-region full spectra in regional mode) with optional FiLM conditioning and global shortcut $y = x + \Delta_{\text{MLP}}(x, \text{cond})$.
  * Raises a clear, actionable `ValueError` if invoked with `unified_model: true` and `use_sliding_window: false` across heterogeneous region lengths (pointing the user to `use_sliding_window: true` or `basis_mlp`).
* *(Optional if selected in Question 3)* Implement `BasisMLP1D` (`model_type: "basis_mlp"`) projecting arbitrary-length `(B, 1, L_r)` onto $M$ Chebyshev polynomials via trapezoidal quadrature on normalized region energy $u \in [-1, 1]$, applying a fixed-dimension residual MLP in $\mathbb{R}^M$, and evaluating back onto `(B, 1, L_r)`.

---

## Verification Plan

### Automated Tests
1. **Unit tests for fixed-$\Delta E$ data generation & NaN-guarded bundle:**
   * Verify `delta_e_ev = 0.1` produces exact region lengths ($101, 181, 301$), finite prefix, `NaN` suffix, and identical flux/Shirley atomic-% integrals compared to unpadded 1D arrays.
2. **Unit tests for `LengthBucketBatchSampler` & fixed-eV `SpectrumPatchDataset`:**
   * Verify every batch emitted by `DataLoader` has uniform 3D shape `(B, 1, L_b)` with zero `NaN`s, visits every sample exactly once per epoch, and produces identical `window_size_points` across all regions under fixed $\Delta E$.
3. **Unit tests for `mlp` / `mlp_1homo` (and `basis_mlp` if chosen):**
   * Verify exact 1-homogeneity $\|f(c\cdot x) - c\cdot f(x)\|_\infty < 10^{-5}$ for $c \in \{0.1, 3.7, 10.0\}$, gradient flow, and smooth Hann-weighted patch reconstruction across variable-length regions.
4. **Full test suite & headless end-to-end execution:**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests
   .\.venv\Scripts\python.exe main.py --headless
   ```

### Manual Verification
* Inspect generated prediction overlay plots (`prediction_comparison` and `sliding_window_slices`) in `output/YYYYMMDD_HHMMSS_<experiment>/` across narrow (`O1s`, 10 eV) and wide (`Ti2p`, 18 eV / `La3d`, 30 eV) regions to confirm consistent physical eV resolution and artifact-free patch reconstruction.
