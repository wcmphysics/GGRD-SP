# Conceptual Plan: Sliding Window Integration for `Homo1D` (`1homo`)

## Goal Description
Assess whether `Homo1D` (`model_type: 1homo`) can be adapted to support sliding-window (`use_sliding_window: true`) processing without degrading spectral transfer or atomic-percentage quantification accuracy, and outline candidate conceptual approaches inspired by XPS background physics and causal IIR signal processing.

> [!NOTE]
> Per request, this document focuses strictly on **general concepts, trade-offs, and accuracy estimates**—no code or implementation details.

---

## Why Naive Sliding Window Ruins `1homo` Accuracy
`Homo1D` chains four operators (`models/homo1d.py`):
1. **Energy Calibration Warp** (`EnergyCalibrationWarp1D`, local within `±max_shift_ev ≈ 2.5 eV`).
2. **Physical Resolution Kernel** (`PhysicalResolutionKernel1D`, local within `±0.5 * resolution_span_ev ≈ 0.6 eV`).
3. **Transmission Gain & Cumulative Inelastic Tail** (`TransmissionAndInelasticBlock1D`):
   - Gain $G(E)$ is pointwise.
   - Inelastic tail $T(E_i) = \frac{1}{E_{\text{scale}}} \int_{E_{\min}}^{E_i} x_{\text{res}}(E)\,dE$ is **non-local (infinite memory)** from the low-BE edge $E_{\min}$.
4. **Optional Micro-Refinement CNN** (`BiasFreeMicroRefinement1D`, purely local).

If `Homo1D` is evaluated naively on isolated patches $[E_a, E_b]$ and averaged:
- **Inelastic tail reset error (dominant failure mode):** Every patch restarts the cumulative integral at $0$ at $E_a$ instead of carrying $T(E_a)$. Because the inelastic tail builds a persistent step across peaks, resetting it per patch destroys the high-BE baseline elevation, creates sawtooth artifacts under overlap-averaging, and **directly corrupts Stage 12 Shirley atomic-% quantification**.
- **Edge reflection distortion (secondary):** `max_shift_ev` (`2.5 eV`) and the resolution stencil (`0.6 eV`) reflect at patch boundaries; on steep peak flanks this creates artificial boundary shoulders unless a halo is cropped.

**Estimated impact of naive sliding window:** **Severe degradation** (high risk of ruining both spectral MSE on high-BE tails and atomic-% MAE).

---

## Candidate Conceptual Approaches & Accuracy Estimates

```mermaid
flowchart LR
    A["Naive Patching\n(Reset tail per patch)"] -->|"Corrupts step baseline"| R1["High Accuracy Loss"]
    B["Approach 1: State-Passing /\nHybrid Block-4 Windowing"] -->|"Exact cumulative tail"| R2["Zero / Negligible Loss"]
    C["Approach 2: Overlap-Save\nwith Left Context + Halo"] -->|"True tail if context >= peak"| R3["Negligible Loss\n(High Compute)"]
    D["Approach 3: Finite-Horizon\nDecaying Tail Kernel"] -->|"Truncates long-range step"| R4["Moderate Loss\n(Window-Dependent)"]
```

### Approach 1: Prefix-State Passing / Hybrid Block-4 Windowing *(Recommended)*
- **Inspiration:** Time-domain **IIR causal filter state-passing** (passing the accumulated integrator state $y_{\text{prev}}$ across blocks so chunked execution equals full-sequence execution).
- **Concept:**
  - *Variant 1A (Exact State-Passing):* Notice that $\int_{E_{\min}}^{E_i} x\,dE = S_a + \int_{E_a}^{E_i} x\,dE$, where $S_a = \int_{E_{\min}}^{E_a} x\,dE$ is a single scalar prefix state per patch. If patches are ordered or pre-integrated (with a small ~3 eV boundary halo for Blocks 1–2), Block 3 adds the exact prefix offset $S_a$ to each patch's local integral.
  - *Variant 1B (Hybrid Block-4 Windowing):* Run the 3 global physical blocks (warp, resolution, gain + inelastic tail) on the full regional spectrum—where they already have very few parameters and run fast—and apply sliding-window patching **only** to Block 4 (`BiasFreeMicroRefinement1D`), which is purely local.
- **Accuracy Estimate:** **Zero to negligible loss** relative to full-spectrum `1homo` (`~0.38%` atomic-% MAE preserved). Variant 1B is mathematically identical to full-spectrum `1homo` for Blocks 1–3 while giving Block 4 local patch-level regularization and data augmentation.

---

### Approach 2: Overlap-Save with Asymmetric Left Context & Edge Halo
- **Inspiration:** **Overlap-Save** block processing and **XPS Tougaard/Shirley window-extension** practices (extending the integration window past the peak base into a flat baseline to avoid truncation error).
- **Concept:** Evaluate `Homo1D` on an expanded input slice $[E_a - L_{\text{left}}, E_b + L_{\text{right}}]$ (where $L_{\text{right}} \ge 3\text{ eV}$ absorbs warp/stencil edge reflection, and $L_{\text{left}}$ extends far enough below the peak—or all the way to $E_{\min}$—to capture the inelastic rise), then **crop and keep only the inner core** $[E_a, E_b]$ for loss and overlap-averaging.
- **Accuracy Estimate:**
  - If $L_{\text{left}}$ reaches $E_{\min}$ (or spans the full peak envelope, ~15–20 eV): **Negligible accuracy loss** (`<0.05%` MAE delta), at the cost of losing fixed small-patch efficiency.
  - If $L_{\text{left}}$ is small (e.g., 3–6 eV): **Moderate-to-high accuracy loss**, because the core still misses the inelastic step from earlier peaks.

---

### Approach 3: Finite-Horizon Exponential / Tougaard-Style Decay Kernel
- **Inspiration:** **Truncated-memory IIR approximation** and **Tougaard universal cross-section** kernels, where scattering probability decays with energy loss $\Delta E = E_i - E'$.
- **Concept:** Replace the infinite-memory cumulative integral with a finite-horizon decaying causal integral over $[E_i - L_{\text{mem}}, E_i]$ (e.g., exponential decay $\exp(-(E_i - E')/\lambda)$) so that any patch with left halo $\ge L_{\text{mem}}$ is self-contained.
- **Accuracy Estimate:** **Moderate accuracy degradation** on XPS quantification. As XPS background literature highlights, real inelastic tails persist over 20–100 eV; truncating memory to fit a short sliding window (e.g., 6–10 eV) underestimates the persistent high-BE step across wide peaks, likely degrading atomic-% MAE compared to full-spectrum `1homo`.

---

## Summary Comparison

| Approach | Tail Fidelity | Edge-Warp / Stencil Fidelity | Estimated Atomic-% MAE Impact |
|---|---|---|---|
| Naive Patching | Broken (reset per patch) | Distorted at patch edges | **Severe** (ruins quantification) |
| **1. State-Passing / Hybrid Block-4** | **Exact** | **Exact** (full-grid or halo) | **None** (`~0.38%` preserved) |
| **2. Asymmetric Overlap-Save** | Exact only if left context $\to E_{\min}$ | Exact in core | **Negligible** if full left context; **Moderate–High** otherwise |
| **3. Finite-Horizon Decay Kernel** | Approximate (short memory) | Exact with halo | **Moderate** (persistent step lost) |
