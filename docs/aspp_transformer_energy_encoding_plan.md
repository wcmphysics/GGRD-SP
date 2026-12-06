# Physical Binding-Energy Encoding for `ASPPWithTransformer1D`

## Goal Description

Currently, `ASPPWithTransformer1D` ([aspp_transformer.py](file:///d:/git/GGRD-SP/models/aspp_transformer.py)) maps every regional spectrum onto an energy-agnostic `[0.0, 100.0]` index grid via `SinusoidalPositionalEncoding1D` right before `energy_layers`. Under `unified_model: true` and `use_film: false` (the defaults in [config.yaml](file:///d:/git/GGRD-SP/config/config.yaml#L36-L38)), the model cannot distinguish core-level regions (`Hf4f` ~18 eV vs. `Ti2p` ~460 eV vs. `O1s` ~532 eV), cannot adapt analyzer transmission scaling across kinetic energies, and distorts physical eV spacing (`ΔE`) when regional scan widths differ.

This plan implements **both** physical binding-energy mechanisms inside `ASPPWithTransformer1D` with independent configuration toggles (enabled by default in [aspp_with_transformer.yaml](file:///d:/git/GGRD-SP/config/aspp_with_transformer.yaml)):

1. **Approach 2 — Early Coordinate Input Channels (`use_energy_input_channels: true`):** Concatenates `[intensity, E_B / energy_scale_ev, dE_B]` into a `(B, 3, L)` input for `ResNet1DBackbone` so the ResNet stem, dilated ASPP branches, and Cross-FOV attention see smooth macro binding energy and local eV-per-pixel step size from layer 1, while keeping the outer residual shortcut `y = x + delta` strictly on the 1-channel intensity `x`.
2. **Approach 1 — Split-Scale Transformer Energy Encoding (`energy_pos_encoding_mode: "rope_and_macro"`):**
   * **Micro-scale (chemical/charging shift invariant):** Applies **1D Rotary Position Embedding (RoPE)** on physical `E_B` (in eV, wavelengths $\lambda \in [0.2, 50.0]\text{ eV}$) to `Q` and `K` inside `energy_layers` self-attention, so attention logits depend strictly on physical energy difference $E_j - E_i$.
   * **Macro-scale (region & transmission curve aware):** Adds `MacroEnergyPositionalEncoding1D` on `E_B` using coarse wavelengths $\lambda \in [50.0, 4000.0]\text{ eV}$ before `energy_layers`, separating core-level regions and smooth kinetic-energy regimes without memorizing exact training peak positions across chemically shifted materials.
   * Retains `"grid"` mode (`SinusoidalPositionalEncoding1D` on `[0, 100]`) as a clean ablation toggle.

```mermaid
flowchart TD
    X["Source Intensity x: (B, 1, L)"] --> SHORT["Outer Residual Shortcut (+)"]
    E["Binding Energy E_B: (B, 1, L) or (B, L)"] --> VAL["Validate & Format E_B: (B, L) in eV"]
    X --> STEM_MUX{"use_energy_input_channels?"}
    VAL --> STEM_MUX
    STEM_MUX -- "true (default)" --> COORD["Concat [x, E_B / scale, dE_B]: (B, 3, L)"]
    STEM_MUX -- "false" --> RAW_X["1-Channel x: (B, 1, L)"]
    COORD --> BB["ResNet1DBackbone -> ASPPBranches1D -> CrossFOVTransformerFusion1D"]
    RAW_X --> BB
    BB --> FILM["Optional Pre-Transformer FiLM"]
    FILM --> PE_MUX{"energy_pos_encoding_mode"}
    VAL --> PE_MUX
    PE_MUX -- "rope_and_macro (default)" --> MACRO["+ MacroEnergyPositionalEncoding1D (λ ∈ [50, 4000] eV)"]
    MACRO --> ROPE["Energy-Axis PreNorm Blocks with 1D eV RoPE on Q, K (λ ∈ [0.2, 50] eV)"]
    PE_MUX -- "grid" --> GRID["+ SinusoidalPositionalEncoding1D ([0, 100] grid)"]
    GRID --> MHA["Energy-Axis PreNorm Blocks (Standard MHA)"]
    ROPE --> HEAD["LayerNorm -> 1x1 Conv1d Head -> delta: (B, 1, L)"]
    MHA --> HEAD
    HEAD --> SHORT
    SHORT --> OUT["Predicted Target Spectrum y: (B, 1, L)"]
```

---

## User Review Required

> [!IMPORTANT]
> **Strict `energy` Tensor Requirement When Energy Features Are Active:**
> Because `use_energy_input_channels: true` and `energy_pos_encoding_mode: "rope_and_macro"` are enabled by default, calling `ASPPWithTransformer1D.forward(x)` with `energy=None` (or training on a synthetic `SpectrumPairDataset` constructed without `energy`) will raise an explicit `ValueError`. Pipeline datasets (`create_regional_datasets`, `create_unified_dataset`) and `predict_spectra` always supply `ary_energy`; standalone synthetic unit tests will be updated to pass `energy` (and separately verify legacy `"grid"` mode with `energy=None`).

> [!NOTE]
> **Even Per-Head Dimension Constraint for 1D RoPE:**
> 1D RoPE pairs adjacent head features `(2m, 2m+1)`, requiring `head_dim = deeplabv3_aspp_channel // transformer_heads` to be **even** (`deeplabv3_aspp_channel % (2 * transformer_heads) == 0`) when `energy_pos_encoding_mode == "rope_and_macro"`. All existing defaults (`32 // 4 = 8`) and BO candidates (`[16, 32, 64] // 4 = [4, 8, 16]`) already satisfy this constraint. Both `_parse_aspp_transformer_config` and `_validate_transformer_head_divisibility` will enforce it upfront.

---

## Proposed Changes

### 1. Configuration & Schema

#### [MODIFY] [config_schema.py](file:///d:/git/GGRD-SP/utility/config_schema.py)
Add the four configuration fields and wavelength-bounds validator to `TrainConfig`:

```python
    use_energy_input_channels: bool = True
    energy_pos_encoding_mode: Literal["rope_and_macro", "grid"] = "rope_and_macro"
    rope_wavelength_bounds_ev: list[float] = Field(
        default_factory=lambda: [0.2, 50.0]
    )
    macro_wavelength_bounds_ev: list[float] = Field(
        default_factory=lambda: [50.0, 4000.0]
    )
```

Add a `@field_validator("rope_wavelength_bounds_ev", "macro_wavelength_bounds_ev")` checking that each bound list has length 2 with finite floats `0.0 < low < high`.

#### [MODIFY] [config.schema.json](file:///d:/git/GGRD-SP/config/config.schema.json)
Regenerate editor JSON schema via `PipelineConfig.export_json_schema()`.

#### [MODIFY] [aspp_with_transformer.yaml](file:///d:/git/GGRD-SP/config/aspp_with_transformer.yaml)
Add explicit defaults under `train_config`:

```yaml
  use_energy_input_channels: true
  energy_pos_encoding_mode: "rope_and_macro"
  rope_wavelength_bounds_ev: [0.2, 50.0]
  macro_wavelength_bounds_ev: [50.0, 4000.0]
```

---

### 2. Energy-Aware ASPP + Transformer Architecture

#### [MODIFY] [aspp_transformer.py](file:///d:/git/GGRD-SP/models/aspp_transformer.py)

1. **Validation & Stem Coordinate Helpers:**
   * `_validate_wavelength_bounds(val: Any, name: str) -> tuple[float, float]`: validates a 2-element sequence of finite positive floats `(min_ev, max_ev)` with `0.0 < min_ev < max_ev`.
   * `_validate_and_format_energy(energy: torch.Tensor | None, x: torch.Tensor, active_desc: str) -> torch.Tensor`:
     * Raises `ValueError` if `energy is None`, if shape is neither `(B, L)` nor `(B, 1, L)` matching `x` `(B, 1, L)`, or if `energy` contains non-finite values.
     * Returns 2D tensor of shape `(B, L)` cast to `(device=x.device, dtype=x.dtype)`.
   * `_build_energy_stem_input(x: torch.Tensor, energy_2d: torch.Tensor, energy_scale_ev: float) -> torch.Tensor`:
     * Computes `scaled_e = (energy_2d / max(energy_scale_ev, 1e-6)).unsqueeze(1)` of shape `(B, 1, L)`.
     * Computes local step `step_e`: `torch.zeros_like(x)` when `L <= 1`, else `torch.gradient(energy_2d, dim=-1)[0].unsqueeze(1)`.
     * Returns `torch.cat([x, scaled_e, step_e], dim=1)` of shape `(B, 3, L)`.

2. **Coarse Macro-Energy Positional Encoding (`MacroEnergyPositionalEncoding1D`):**
   * Log-spaces `num_pairs = (d_model + 1) // 2` wavelengths $\lambda_k \in [\lambda_{\min}, \lambda_{\max}]$ (default `[50.0, 4000.0]` eV) and registers non-persistent angular frequencies $\omega_k = 2\pi / \lambda_k$.
   * Given `energy_2d` `(B, L)`, computes angles $\theta_k(E) = \omega_k E$, interleaves `sin` and `cos` into `(B, L, d_model)`, and scales by learnable `self.pos_scale = nn.Parameter(torch.tensor(float(initial_scale)))` (initialized to `0.1`).

3. **1D Physical-eV Rotary Self-Attention (`RotaryPositionEmbedding1D` & `RotarySelfAttention1D`):**
   * `RotaryPositionEmbedding1D(head_dim, wavelength_bounds_ev)`: validates even `head_dim`, log-spaces `head_dim // 2` wavelengths in `[0.2, 50.0]` eV ($\omega_m = 2\pi / \lambda_m$), and returns `(cos, sin)` of shape `(B, 1, L, head_dim // 2)`.
   * `_apply_rotary_pos_emb(tensor, cos, sin)`: rotates `(2m, 2m+1)` pairs along the last dimension of `(B, H, L, head_dim)`:
     $$x'_{2m} = x_{2m}\cos\theta_m - x_{2m+1}\sin\theta_m, \qquad x'_{2m+1} = x_{2m}\sin\theta_m + x_{2m+1}\cos\theta_m$$
   * `RotarySelfAttention1D(d_model, num_heads, dropout, wavelength_bounds_ev)`: uses `qkv_proj = nn.Linear(d_model, 3 * d_model)` and `out_proj = nn.Linear(d_model, d_model)`, applies RoPE strictly to `Q` and `K`, and executes `F.scaled_dot_product_attention`. Because projections are `nn.Linear`, `_compute_transformer_block_l2` automatically regularizes `qkv_proj.weight` and `out_proj.weight` while excluding biases and RoPE frequency buffers.

4. **Integration into `PreNormTransformerBlock` & `ASPPWithTransformer1D`:**
   * `PreNormTransformerBlock` accepts optional `rope_wavelength_bounds_ev: tuple[float, float] | None = None` (`None` keeps `nn.MultiheadAttention` for `CrossFOVTransformerFusion1D` and `"grid"` mode; non-`None` uses `RotarySelfAttention1D` and accepts `energy_2d` in `forward`).
   * `_parse_aspp_transformer_config` validates `use_energy_input_channels`, `energy_pos_encoding_mode` (`"rope_and_macro"` or `"grid"`), wavelength bounds, and even `head_dim` (`(aspp_ch // heads) % 2 == 0`) when `"rope_and_macro"` is active.
   * `ASPPWithTransformer1D` sets `self.accepts_energy = True` and `self.requires_energy = self.use_energy_input_channels or (self.energy_pos_encoding_mode != "grid")`, builds `backbone` with `in_channels = 3 if self.use_energy_input_channels else 1`, and updates `forward(self, x, cond=None, energy=None)` while preserving `(x + delta) if self.residual else delta` on the 1-channel intensity `x`.

#### [MODIFY] [\_\_init\_\_.py](file:///d:/git/GGRD-SP/models/__init__.py)
Export `MacroEnergyPositionalEncoding1D`, `RotaryPositionEmbedding1D`, and `RotarySelfAttention1D` alongside existing `aspp_transformer` classes.

---

### 3. Training, Inference & Bayesian Optimization Wiring

#### [MODIFY] [trainer.py](file:///d:/git/GGRD-SP/models/trainer.py)
Add a small helper `_forward_model` used by `_run_epoch`:

```python
def _forward_model(
    model: nn.Module,
    x: torch.Tensor,
    cond: dict[str, torch.Tensor] | None,
    energy: torch.Tensor | None,
) -> torch.Tensor:
    """Invoke model forward pass with optional FiLM conditioning and energy."""
    if getattr(model, "accepts_energy", False):
        return model(x, cond=cond, energy=energy)
    return model(x, cond=cond) if cond is not None else model(x)
```

In `_run_epoch`, extract `raw_e = batch.get("energy")`, move to `device` when it is a `torch.Tensor`, and call `_forward_model(model, x, cond, energy_dev)`. All non-energy models continue receiving exact `(x)` or `(x, cond=cond)` calls.

#### [MODIFY] [inference.py](file:///d:/git/GGRD-SP/models/inference.py)
In `_predict_full_spectrum_region` ([inference.py](file:///d:/git/GGRD-SP/models/inference.py#L538-L550)), `batch_e = ary_energy[batch_orig]` is already sliced per batch:

```python
            if getattr(model_entry, "accepts_energy", False):
                be = torch.as_tensor(
                    batch_e, dtype=torch.float32, device=device
                ).unsqueeze(1)
                out = model_entry(bx, cond=cond, energy=be)
            else:
                out = (
                    model_entry(bx, cond=cond)
                    if cond is not None
                    else model_entry(bx)
                )
```

#### [MODIFY] [bayesian_opt.py](file:///d:/git/GGRD-SP/models/bayesian_opt.py)
In `_validate_transformer_head_divisibility` ([bayesian_opt.py](file:///d:/git/GGRD-SP/models/bayesian_opt.py#L448-L469)), after verifying `ch % raw_heads == 0`, check that `(ch // raw_heads) % 2 == 0` whenever `cfg.get("energy_pos_encoding_mode", "rope_and_macro") == "rope_and_macro"`, raising a clear `ValueError` before Ax trials begin if an odd per-head dimension is configured.

---

### 4. Tests

#### [MODIFY] [test_aspp_with_transformer.py](file:///d:/git/GGRD-SP/tests/test_aspp_with_transformer.py)
* Update existing default-mode architecture and pipeline tests to supply binding-energy tensors/arrays (`SpectrumPairDataset(x_synth, y_synth, energy=ary_energy)` and `model(x, energy=e)`).
* Add targeted unit and integration tests for:
  1. **1D RoPE shift-invariance vs. scale sensitivity:** `RotarySelfAttention1D(tokens, E)` matches `RotarySelfAttention1D(tokens, E + 2.5)` to `1e-5` (chemical/charging shift invariance) while differing under `2.0 * E` (step-size sensitivity).
  2. **Region disambiguation without FiLM (`use_film=False`):** identical `x` evaluated at `Hf4f` (`14–22` eV), `Ti2p` (`452–468` eV), and `O1s` (`528–538` eV) yields distinct predictions under Approach 1 alone, Approach 2 alone, and both combined, whereas `"grid"` + `use_energy_input_channels=False` yields identical predictions.
  3. **3-channel coordinate stem & `seq_len=1` handling:** verify `_build_energy_stem_input` values (`intensity`, `E / scale`, `dE`), `seq_len=1` zero-gradient step, and outer shortcut `y = x + delta` preserving 1-channel shape.
  4. **Gradient flow & L2 regularization scope:** verify finite non-`None` gradients on all trainable parameters (`pos_scale`, `qkv_proj`, `out_proj`, 3-channel stem, FiLM) and verify `get_l2_regularization()` includes `RotarySelfAttention1D` linear weights and 3-channel stem `Conv1d` while excluding `pos_scale`, LayerNorms, biases, and FiLM.
  5. **Validation & fail-fast guards:** `energy=None` raises `ValueError` when either energy flag is active (and succeeds when `use_energy_input_channels=False, energy_pos_encoding_mode="grid"`), mismatched `energy` shape or `NaN` raises `ValueError`, odd `head_dim` (`aspp_ch=6, heads=2`) raises `ValueError` in model init and BO, and invalid wavelength bounds raise `ValueError`.
  6. **Unified multi-region pipeline integration:** `train_model_region`, `predict_spectra`, and `optimize_model_hyperparameters` across combined `Hf4f` + `Ti2p` spectra with `use_film=False`.

---

## Verification Plan

### Automated Tests
1. Run the dedicated ASPP+Transformer test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest tests/test_aspp_with_transformer.py -v
   ```
2. Run the full repository test suite to ensure zero regressions across all models, schemas, training, BO, and inference stages:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests
   ```
3. Launch a reviewer subagent per `AGENTS.md` Workflow Step 4 to critique edge cases, cyclomatic complexity, line lengths, and error handling (iterating until clean).

### Manual Verification
* Optionally run the end-to-end pipeline in headless mode with `global.model_type: aspp_with_transformer` (`.\.venv\Scripts\python.exe main.py --headless`) to compare unified multi-region validation/test metrics with and without FiLM.
