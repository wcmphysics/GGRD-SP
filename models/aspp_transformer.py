"""1D ASPP with Factorized Cross-FOV and Energy-Axis Transformer.

Extends 1D ASPP principles for cross-tool XPS spectral transfer by
replacing static 1x1 multi-FOV projection with a factorized Pre-LayerNorm
Transformer and physical binding-energy awareness:
1. Optional 3-channel coordinate stem [intensity, E_B / scale, dE_B] into a
   Multi-Grid 1D ResNet backbone with reflection padding.
2. Uncollapsed 5-branch 1D ASPP feature extractor (1x1, 3 atrous rates,
   and global average pooling).
3. Cross-FOV Transformer with learnable FOV scale embeddings and
   zero-initialized softmax attention pooling per binding-energy point.
4. Optional Dual-Pool Squeeze-and-Excitation channel attention gate
   (ChannelAttentionGate1D) over fused multi-FOV channels.
5. Optional pre-Transformer FiLM metadata conditioning so cross-energy
   self-attention incorporates region, tool, die, flux, and energy bounds.
6. Energy-axis Transformer with 1D physical-eV RoPE + coarse macro-energy
   positional encoding (or legacy [0, 100] sinusoidal grid) and global
   residual shortcut y = x + Delta(x).
"""

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aspp import ResNet1DBackbone
from models.film import FiLMGenerator
from models.layers import (
    BaseSpectralModel1D,
    SafeBatchNorm1d,
    build_conv1d_layer,
    build_energy_stem_input,
    compute_conv1d_l2_reg,
    resolve_optional_bool,
    validate_3d_spectrum_tensor,
    validate_and_format_energy,
    validate_common_model_config,
    validate_odd_kernel_size,
    validate_positive_finite_float,
    validate_positive_int,
)


def _build_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 1,
    dilation: int = 1,
    padding_mode: str = "reflect",
    use_batch_norm: bool = True,
    bias: bool = True,
) -> nn.Sequential:
    """Build a Conv1d-SafeBatchNorm1d-ReLU block with optional dilation."""
    conv = (
        nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)
        if kernel_size == 1
        else build_conv1d_layer(
            (in_channels, out_channels),
            kernel_size=kernel_size,
            dilation=dilation,
            padding_mode=padding_mode,
        )
    )
    bn = SafeBatchNorm1d(out_channels) if use_batch_norm else nn.Identity()
    return nn.Sequential(conv, bn, nn.ReLU(inplace=True))


def _validate_dropout(val: Any, name: str) -> float:
    """Validate that a dropout probability is a finite float in [0.0, 1.0]."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"{name} must be a finite float in [0.0, 1.0], got {val!r}."
        )
    prob = float(val)
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(
            f"{name} must be a finite float in [0.0, 1.0], got {val!r}."
        )
    return prob


def _compute_transformer_block_l2(blocks: nn.ModuleList) -> torch.Tensor:
    """Compute sum of squared 2D projection weights in Transformer blocks."""
    device = next((p.device for p in blocks.parameters()), torch.device("cpu"))
    reg = torch.tensor(0.0, device=device)
    for block in blocks:
        for module in block.modules():
            if isinstance(module, nn.MultiheadAttention):
                for attr in (
                    "in_proj_weight",
                    "q_proj_weight",
                    "k_proj_weight",
                    "v_proj_weight",
                ):
                    param = getattr(module, attr, None)
                    if param is not None and param.requires_grad:
                        reg = reg + torch.sum(param**2)
            elif isinstance(module, nn.Linear) and module.weight.requires_grad:
                reg = reg + torch.sum(module.weight**2)
    return reg


def _validate_wavelength_bounds(val: Any, name: str) -> tuple[float, float]:
    """Validate a 2-element wavelength bound sequence (0 < min_ev < max_ev)."""
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(
            f"{name} must be a 2-element sequence [min_ev, max_ev], got {val!r}."
        )
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in val):
        raise ValueError(
            f"{name} elements must be finite positive floats, got {val!r}."
        )
    low, high = float(val[0]), float(val[1])
    if not (math.isfinite(low) and math.isfinite(high)) or low <= 0.0 or low >= high:
        raise ValueError(
            f"{name} must satisfy 0 < min_ev < max_ev with finite values, "
            f"got {val!r}."
        )
    return (low, high)


def _validate_finite_float(val: Any, name: str) -> float:
    """Validate that a value is a finite float (not bool)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}.")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite float, got {val!r}.")
    return num


def _compute_log_spaced_inv_freq(
    num_pairs: int,
    wavelength_bounds_ev: tuple[float, float],
) -> torch.Tensor:
    """Compute angular frequencies 2*pi / lambda over log-spaced bounds."""
    min_w, max_w = wavelength_bounds_ev
    if num_pairs == 1:
        wavelengths = torch.tensor([min_w], dtype=torch.float32)
    else:
        log_w = torch.linspace(
            math.log(min_w), math.log(max_w), steps=num_pairs, dtype=torch.float32
        )
        wavelengths = torch.exp(log_w)
    return (2.0 * math.pi) / wavelengths


def _apply_rotary_pos_emb(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply 1D pairwise rotary rotation to tensor of shape (B, H, L, D_h)."""
    even = tensor[..., 0::2]
    odd = tensor[..., 1::2]
    rot_even = even * cos - odd * sin
    rot_odd = even * sin + odd * cos
    return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


class RotaryPositionEmbedding1D(nn.Module):
    """1D physical binding-energy Rotary Position Embedding (RoPE).

    Rotates query and key head pairs by angular frequencies spanning
    wavelength_bounds_ev so attention logits depend strictly on physical
    energy differences (E_j - E_i) in eV.
    """

    def __init__(
        self,
        head_dim: int,
        wavelength_bounds_ev: tuple[float, float] = (0.2, 50.0),
    ) -> None:
        super().__init__()
        head_dim = validate_positive_int(head_dim, "head_dim")
        if head_dim % 2 != 0:
            raise ValueError(
                f"RotaryPositionEmbedding1D requires an even head_dim, "
                f"got {head_dim}."
            )
        bounds = _validate_wavelength_bounds(
            wavelength_bounds_ev, "rope_wavelength_bounds_ev"
        )
        self.inv_freq: torch.Tensor
        self.head_dim = head_dim
        self.wavelength_bounds_ev = bounds
        inv_freq = _compute_log_spaced_inv_freq(head_dim // 2, bounds)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, energy_2d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) rotation tensors of shape (B, 1, L, D_h // 2)."""
        inv_freq = self.inv_freq.to(
            device=energy_2d.device, dtype=energy_2d.dtype
        )
        # Center per scan to prevent float32 phase loss at high binding energy.
        rel_energy = energy_2d - energy_2d.mean(dim=-1, keepdim=True)
        angles = rel_energy.unsqueeze(-1) * inv_freq
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        return cos, sin


class RotarySelfAttention1D(nn.Module):
    """Multi-head self-attention with 1D physical binding-energy RoPE on Q/K."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        wavelength_bounds_ev: tuple[float, float] = (0.2, 50.0),
    ) -> None:
        super().__init__()
        d_model = validate_positive_int(d_model, "d_model")
        num_heads = validate_positive_int(num_heads, "num_heads")
        dropout = _validate_dropout(dropout, "dropout")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads "
                f"({num_heads})."
            )
        head_dim = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionEmbedding1D(head_dim, wavelength_bounds_ev)

    def forward(
        self,
        x: torch.Tensor,
        energy_2d: torch.Tensor,
        *,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply RoPE-modulated multi-head self-attention to (B, L, d_model)."""
        b_size, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(
            b_size, seq_len, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = (
            rope_cos_sin
            if rope_cos_sin is not None
            else self.rope(energy_2d)
        )
        q = _apply_rotary_pos_emb(q, cos, sin)
        k = _apply_rotary_pos_emb(k, cos, sin)
        attn_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_p)
        out = out.transpose(1, 2).contiguous().view(b_size, seq_len, self.d_model)
        return self.out_proj(out)


class MacroEnergyPositionalEncoding1D(nn.Module):
    """Coarse sinusoidal positional encoding of absolute binding energy in eV.

    Uses long wavelengths (default 50..4000 eV) to distinguish core-level
    regions and smooth kinetic-energy regimes while staying insensitive to
    small chemical or charging shifts.
    """

    def __init__(
        self,
        d_model: int,
        initial_scale: float = 0.1,
        wavelength_bounds_ev: tuple[float, float] = (50.0, 4000.0),
    ) -> None:
        inv_freq: torch.Tensor
        super().__init__()
        self.inv_freq: torch.Tensor
        self.d_model = validate_positive_int(d_model, "d_model")
        bounds = _validate_wavelength_bounds(
            wavelength_bounds_ev, "macro_wavelength_bounds_ev"
        )
        self.wavelength_bounds_ev = bounds
        scale_val = _validate_finite_float(initial_scale, "initial_scale")
        self.pos_scale = nn.Parameter(torch.tensor(scale_val))
        num_pairs = (self.d_model + 1) // 2
        inv_freq = _compute_log_spaced_inv_freq(num_pairs, bounds)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, energy_2d: torch.Tensor) -> torch.Tensor:
        """Return scaled macro-energy encodings of shape (B, L, d_model)."""
        inv_freq = self.inv_freq.to(
            device=energy_2d.device, dtype=energy_2d.dtype
        )
        angles = energy_2d.unsqueeze(-1) * inv_freq
        pe = torch.zeros(
            (*energy_2d.shape, self.d_model),
            device=energy_2d.device,
            dtype=energy_2d.dtype,
        )
        pe[..., 0::2] = torch.sin(angles)
        cos_cols = self.d_model // 2
        if cos_cols > 0:
            pe[..., 1::2] = torch.cos(angles[..., :cos_cols])
        return self.pos_scale.to(dtype=energy_2d.dtype) * pe


class PreNormTransformerBlock(nn.Module):
    """Pre-LayerNorm multi-head self-attention block with GELU FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        rope_wavelength_bounds_ev: tuple[float, float] | None = None,
    ) -> None:
        super().__init__()
        # Validate Transformer block dimensions and dropout probability.
        d_model = validate_positive_int(d_model, "d_model")
        num_heads = validate_positive_int(num_heads, "num_heads")
        dim_feedforward = validate_positive_int(
            dim_feedforward, "dim_feedforward"
        )
        dropout = _validate_dropout(dropout, "dropout")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads "
                f"({num_heads})."
            )

        # Build Pre-LN attention (1D RoPE or standard MHA) and GELU FFN.
        self.use_rope = rope_wavelength_bounds_ev is not None
        self.norm1 = nn.LayerNorm(d_model)
        if self.use_rope:
            assert rope_wavelength_bounds_ev is not None
            self.attn: nn.Module = RotarySelfAttention1D(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                wavelength_bounds_ev=rope_wavelength_bounds_ev,
            )
        else:
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        energy_2d: torch.Tensor | None = None,
        *,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply Pre-LN self-attention and feedforward residual sublayers."""
        normed = self.norm1(x)
        if self.use_rope:
            if energy_2d is None:
                raise ValueError(
                    "PreNormTransformerBlock with RoPE requires energy_2d, "
                    "got None."
                )
            attn_out = self.attn(
                normed, energy_2d, rope_cos_sin=rope_cos_sin
            )
        else:
            attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + self.attn_dropout(attn_out)
        return x + self.ffn(self.norm2(x))


class SinusoidalPositionalEncoding1D(nn.Module):
    """Continuous 1D sinusoidal positional encoding on normalized [0, 100] grid.

    Supports arbitrary sequence lengths while preserving signed relative
    distances along the binding-energy axis.
    """

    def __init__(
        self,
        d_model: int,
        initial_scale: float = 0.1,
        grid_span: float = 100.0,
    ) -> None:
        super().__init__()
        self.d_model = validate_positive_int(d_model, "d_model")
        self.grid_span = float(grid_span)
        self.pos_scale = nn.Parameter(torch.tensor(float(initial_scale)))

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Return scaled sinusoidal encodings of shape (1, seq_len, d_model)."""
        if seq_len <= 1:
            positions = torch.zeros(1, device=device, dtype=dtype)
        else:
            positions = torch.linspace(
                0.0, self.grid_span, steps=seq_len, device=device, dtype=dtype
            )
        div_indices = torch.arange(
            0, self.d_model, 2, device=device, dtype=dtype
        )
        div_term = torch.exp(div_indices * (-math.log(10000.0) / self.d_model))
        angles = positions.unsqueeze(1) * div_term.unsqueeze(0)

        pe = torch.zeros(seq_len, self.d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(angles)
        cos_cols = self.d_model // 2
        if cos_cols > 0:
            pe[:, 1::2] = torch.cos(angles[:, :cos_cols])
        return (self.pos_scale.to(dtype=dtype) * pe).unsqueeze(0)


class ASPPBranches1D(nn.Module):
    """Uncollapsed 5-branch 1D ASPP multi-FOV feature extractor.

    Produces a stacked tensor of shape (B, num_branches, out_channels, L)
    without applying a static 1x1 fusion bottleneck.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        config: dict[str, Any],
    ) -> None:
        super().__init__()
        # Validate channel dimensions, dilation rates, and conv settings.
        in_channels = validate_positive_int(in_channels, "in_channels")
        out_channels = validate_positive_int(out_channels, "out_channels")
        aspp_rates = tuple(config.get("aspp_rates", (2, 4, 6)))
        if len(aspp_rates) != 3:
            raise ValueError(
                f"aspp_rates must contain exactly 3 dilation rates, "
                f"got {aspp_rates}"
            )
        validated_rates = tuple(
            validate_positive_int(r, "aspp_rate") for r in aspp_rates
        )
        kernel_size = validate_odd_kernel_size(config.get("kernel_size", 3))
        use_batch_norm = bool(config.get("use_batch_norm", True))
        padding_mode = str(config.get("padding_mode", "reflect"))

        # Build parallel 1x1, dilated atrous, and global average pool branches.
        self.branch_1x1 = _build_conv_block(
            in_channels,
            out_channels,
            kernel_size=1,
            use_batch_norm=use_batch_norm,
            bias=False,
        )
        self.atrous_branches = nn.ModuleList(
            [
                _build_conv_block(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    dilation=rate,
                    padding_mode=padding_mode,
                    use_batch_norm=use_batch_norm,
                )
                for rate in validated_rates
            ]
        )
        self.global_pooling = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            *_build_conv_block(
                in_channels,
                out_channels,
                kernel_size=1,
                use_batch_norm=use_batch_norm,
                bias=False,
            ),
        )
        self.num_branches = 2 + len(validated_rates)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract and stack all 5 FOV branches into (B, 5, C_aspp, L)."""
        feat_1x1 = self.branch_1x1(x)
        atrous_feats = [branch(x) for branch in self.atrous_branches]
        glob_feat = self.global_pooling(x).expand(-1, -1, x.shape[-1])
        return torch.stack([feat_1x1, *atrous_feats, glob_feat], dim=1)


class CrossFOVTransformerFusion1D(nn.Module):
    """Per-point Cross-FOV Transformer with softmax attention pooling.

    Attends across the S FOV branch tokens at each binding-energy point
    and aggregates the refined FOV tokens via zero-initialized softmax
    attention pooling.
    """

    def __init__(
        self,
        num_branches: int,
        channels: int,
        config: dict[str, Any],
    ) -> None:
        super().__init__()
        # Validate FOV count, embedding width, and Transformer settings.
        num_branches = validate_positive_int(num_branches, "num_branches")
        channels = validate_positive_int(channels, "channels")
        num_layers = validate_positive_int(
            config.get("fov_transformer_layers", 1), "fov_transformer_layers"
        )
        num_heads = validate_positive_int(
            config.get("transformer_heads", 4), "transformer_heads"
        )
        ffn_mult = validate_positive_int(
            config.get("transformer_feedforward_multiplier", 2),
            "transformer_feedforward_multiplier",
        )
        dropout = _validate_dropout(
            config.get("transformer_dropout", 0.1), "transformer_dropout"
        )

        # Initialize FOV scale embeddings, Transformer stack, and pooling gate.
        self.fov_embedding = nn.Parameter(
            torch.empty(1, num_branches, channels)
        )
        nn.init.normal_(self.fov_embedding, mean=0.0, std=0.02)

        self.layers = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    d_model=channels,
                    num_heads=num_heads,
                    dim_feedforward=channels * ffn_mult,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(channels)
        self.fov_pool_proj = nn.Linear(channels, 1)
        nn.init.zeros_(self.fov_pool_proj.weight)
        nn.init.zeros_(self.fov_pool_proj.bias)

    def _encode_fov_tokens(
        self, branch_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Cross-FOV Transformer layers and compute softmax pool weights."""
        b_size, num_branches, channels, seq_len = branch_feats.shape
        tokens = branch_feats.permute(0, 3, 1, 2).reshape(
            b_size * seq_len, num_branches, channels
        )
        tokens = tokens + self.fov_embedding
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.final_norm(tokens)
        weights = torch.softmax(self.fov_pool_proj(tokens), dim=1)
        return tokens, weights

    def forward(self, branch_feats: torch.Tensor) -> torch.Tensor:
        """Fuse (B, S, C, L) multi-FOV features into (B, C, L)."""
        b_size, _, channels, seq_len = branch_feats.shape
        tokens, weights = self._encode_fov_tokens(branch_feats)
        fused = torch.sum(weights * tokens, dim=1)
        return fused.view(b_size, seq_len, channels).transpose(1, 2).contiguous()


class ChannelAttentionGate1D(nn.Module):
    """Dual-pool Squeeze-and-Excitation channel attention gate for 1D spectra.

    Summarizes each channel via global mean and peak (max) pooling along the
    binding-energy axis, mixes the concatenated 2C channel statistics through
    a bottleneck MLP, and applies an identity-centered 2 * sigmoid gate.
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.channels = validate_positive_int(channels, "channels")
        self.reduction = validate_positive_int(
            reduction, "channel_attention_reduction"
        )
        hidden = max(1, self.channels // self.reduction)
        self.fc1 = nn.Linear(2 * self.channels, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, self.channels)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Recalibrate (B, C, L) multi-FOV features via channel gating."""
        if x.dim() != 3 or x.size(1) != self.channels:
            raise ValueError(
                f"ChannelAttentionGate1D expected 3D tensor of shape "
                f"(batch, {self.channels}, seq_len), got {tuple(x.shape)}."
            )
        if x.size(-1) < 1:
            raise ValueError(
                "ChannelAttentionGate1D requires seq_len >= 1, "
                f"got {tuple(x.shape)}."
            )
        avg_pool = x.mean(dim=-1)
        max_pool = x.amax(dim=-1)
        stats = torch.cat([avg_pool, max_pool], dim=-1)
        gates = 2.0 * torch.sigmoid(self.fc2(self.act(self.fc1(stats))))
        return x * gates.unsqueeze(-1)


def _parse_energy_encoding_config(
    cfg: dict[str, Any],
    aspp_ch: int,
    heads: int,
    defaults: Any,
) -> dict[str, Any]:
    """Validate binding-energy stem and Transformer positional config."""
    # Resolve stem channel toggle and positional encoding mode.
    default_energy_ch = (
        True
        if defaults.use_energy_input_channels is None
        else bool(defaults.use_energy_input_channels)
    )
    use_energy_channels = resolve_optional_bool(
        cfg, "use_energy_input_channels", default_energy_ch
    )
    pos_mode = str(
        cfg.get("energy_pos_encoding_mode", defaults.energy_pos_encoding_mode)
    )
    if pos_mode not in ("rope_and_macro", "grid"):
        raise ValueError(
            "energy_pos_encoding_mode must be 'rope_and_macro' or 'grid', "
            f"got {pos_mode!r}."
        )

    # Validate RoPE/macro wavelength ranges and even RoPE per-head width.
    rope_bounds = _validate_wavelength_bounds(
        cfg.get("rope_wavelength_bounds_ev", defaults.rope_wavelength_bounds_ev),
        "rope_wavelength_bounds_ev",
    )
    macro_bounds = _validate_wavelength_bounds(
        cfg.get(
            "macro_wavelength_bounds_ev", defaults.macro_wavelength_bounds_ev
        ),
        "macro_wavelength_bounds_ev",
    )
    if pos_mode == "rope_and_macro" and (aspp_ch // heads) % 2 != 0:
        raise ValueError(
            "energy_pos_encoding_mode='rope_and_macro' requires an even "
            f"per-head dimension (aspp_channel // transformer_heads), "
            f"got {aspp_ch} // {heads} = {aspp_ch // heads}."
        )
    return {
        "use_energy_input_channels": use_energy_channels,
        "energy_pos_encoding_mode": pos_mode,
        "rope_wavelength_bounds_ev": rope_bounds,
        "macro_wavelength_bounds_ev": macro_bounds,
    }


def _parse_aspp_transformer_config(
    n_points: int, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Validate and resolve hyperparameters for ASPPWithTransformer1D."""
    from schemas.training import TrainConfig

    defaults = TrainConfig()

    # Validate backbone, ASPP, and convolution kernel hyperparameters.
    max_allowed_k = validate_common_model_config(cfg, n_points)
    backbone_ch = validate_positive_int(
        cfg.get("aspp_backbone_channel", defaults.aspp_backbone_channel),
        "aspp_backbone_channel",
    )
    aspp_ch = validate_positive_int(
        cfg.get("aspp_channel", defaults.aspp_channel),
        "aspp_channel",
    )
    kernel_size = validate_odd_kernel_size(
        cfg.get("kernel_size", 3), max_allowed=max_allowed_k
    )
    raw_multi_grid = tuple(cfg.get("multi_grid", (1, 2, 4)))
    if not raw_multi_grid:
        raise ValueError("multi_grid sequence must not be empty.")
    multi_grid = tuple(
        validate_positive_int(r, "multi_grid") for r in raw_multi_grid
    )

    # Validate Cross-FOV and Energy-Axis Transformer hyperparameters.
    fov_layers = validate_positive_int(
        cfg.get("fov_transformer_layers", defaults.fov_transformer_layers),
        "fov_transformer_layers",
    )
    energy_layers = validate_positive_int(
        cfg.get(
            "energy_transformer_layers", defaults.energy_transformer_layers
        ),
        "energy_transformer_layers",
    )
    heads = validate_positive_int(
        cfg.get("transformer_heads", defaults.transformer_heads),
        "transformer_heads",
    )
    ffn_mult = validate_positive_int(
        cfg.get(
            "transformer_feedforward_multiplier",
            defaults.transformer_feedforward_multiplier,
        ),
        "transformer_feedforward_multiplier",
    )
    if aspp_ch % heads != 0:
        raise ValueError(
            f"aspp_channel ({aspp_ch}) must be divisible by "
            f"transformer_heads ({heads})."
        )
    energy_cfg = _parse_energy_encoding_config(cfg, aspp_ch, heads, defaults)
    transformer_dropout = _validate_dropout(
        cfg.get("transformer_dropout", defaults.transformer_dropout),
        "transformer_dropout",
    )
    dropout = _validate_dropout(
        cfg.get("dropout", defaults.dropout), "dropout"
    )
    use_channel_attention = resolve_optional_bool(
        cfg, "use_channel_attention", defaults.use_channel_attention
    )
    channel_attention_reduction = validate_positive_int(
        cfg.get(
            "channel_attention_reduction", defaults.channel_attention_reduction
        ),
        "channel_attention_reduction",
    )

    # Package resolved architecture, regularization, and FiLM settings.
    return {
        "backbone_channels": backbone_ch,
        "aspp_channels": aspp_ch,
        "kernel_size": kernel_size,
        "multi_grid": multi_grid,
        "aspp_rates": tuple(cfg.get("aspp_rates", (2, 4, 6))),
        "fov_transformer_layers": fov_layers,
        "energy_transformer_layers": energy_layers,
        "transformer_heads": heads,
        "transformer_feedforward_multiplier": ffn_mult,
        "transformer_dropout": transformer_dropout,
        "dropout": dropout,
        "use_channel_attention": use_channel_attention,
        "channel_attention_reduction": channel_attention_reduction,
        "use_batch_norm": bool(
            cfg.get("use_batch_norm", defaults.use_batch_norm)
        ),
        "padding_mode": str(cfg.get("padding_mode", defaults.padding_mode)),
        "shortcut": bool(cfg.get("shortcut", True)),
        "use_film": bool(cfg.get("use_film", False)),
        "energy_scale_ev": validate_positive_finite_float(
            cfg.get("energy_scale_ev", defaults.energy_scale_ev),
            "energy_scale_ev",
        ),
        **energy_cfg,
    }


class ASPPWithTransformer1D(BaseSpectralModel1D):
    """1D Multi-FOV ASPP with Factorized Cross-FOV and Energy Transformer.

    Parameters
    ----------
    n_points : int
        Number of spectral data points in the full regional spectrum.
    config : dict[str, Any] | None, optional
        Model configuration dictionary packaging backbone, ASPP, Transformer,
        physical binding-energy encoding, and optional FiLM hyperparameters.
    """

    supports_sliding_window = False

    def __init__(
        self, n_points: int, config: dict[str, Any] | None = None
    ) -> None:
        super().__init__()
        cfg = config or {}
        if bool(cfg.get("use_sliding_window", False)):
            raise ValueError(
                "Sliding window mode (use_sliding_window=True) is not "
                "supported for ASPPWithTransformer1D. Multi-field-of-view "
                "architectures process full regional spectra directly."
            )

        self.n_points = validate_positive_int(n_points, "n_points")
        params = _parse_aspp_transformer_config(self.n_points, cfg)
        self.shortcut = params["shortcut"]
        self.use_channel_attention = params["use_channel_attention"]
        self.use_film = params["use_film"]
        self.energy_scale_ev = params["energy_scale_ev"]
        self.use_energy_input_channels = params["use_energy_input_channels"]
        self.energy_pos_encoding_mode = params["energy_pos_encoding_mode"]
        self.accepts_energy = True
        self.requires_energy = self.use_energy_input_channels or (
            self.energy_pos_encoding_mode != "grid"
        )
        aspp_ch = params["aspp_channels"]
        stem_in_channels = 3 if self.use_energy_input_channels else 1

        # Build Multi-Grid ResNet backbone and uncollapsed ASPP branches.
        self.backbone = ResNet1DBackbone(
            in_channels=stem_in_channels,
            out_channels=params["backbone_channels"],
            multi_grid=params["multi_grid"],
            kernel_size=params["kernel_size"],
            use_batch_norm=params["use_batch_norm"],
            dropout=params["dropout"],
            padding_mode=params["padding_mode"],
        )
        self.aspp_branches = ASPPBranches1D(
            params["backbone_channels"], aspp_ch, params
        )
        self.fov_fusion = CrossFOVTransformerFusion1D(
            self.aspp_branches.num_branches, aspp_ch, params
        )
        self.channel_attn: ChannelAttentionGate1D | None = (
            ChannelAttentionGate1D(
                aspp_ch, params["channel_attention_reduction"]
            )
            if self.use_channel_attention
            else None
        )

        # Optional pre-Transformer FiLM conditioning over fused FOV features.
        self.film_gen = (
            FiLMGenerator(channels_list=[aspp_ch], config=cfg)
            if self.use_film
            else None
        )

        # Build Energy-Axis Transformer with RoPE+macro or legacy grid PE.
        use_rope = self.energy_pos_encoding_mode == "rope_and_macro"
        self.pos_encoding: nn.Module = (
            MacroEnergyPositionalEncoding1D(
                aspp_ch,
                wavelength_bounds_ev=params["macro_wavelength_bounds_ev"],
            )
            if use_rope
            else SinusoidalPositionalEncoding1D(aspp_ch)
        )
        rope_bounds = params["rope_wavelength_bounds_ev"] if use_rope else None
        self.energy_layers = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    d_model=aspp_ch,
                    num_heads=params["transformer_heads"],
                    dim_feedforward=aspp_ch
                    * params["transformer_feedforward_multiplier"],
                    dropout=params["transformer_dropout"],
                    rope_wavelength_bounds_ev=rope_bounds,
                )
                for _ in range(params["energy_transformer_layers"])
            ]
        )
        self.energy_norm = nn.LayerNorm(aspp_ch)
        self.head = nn.Conv1d(aspp_ch, 1, kernel_size=1)
        self._init_film_shortcut(cfg)

    def _active_energy_feature_desc(self) -> str:
        """Describe enabled binding-energy features for error messages."""
        flags: list[str] = []
        if self.use_energy_input_channels:
            flags.append("use_energy_input_channels=True")
        if self.energy_pos_encoding_mode != "grid":
            flags.append(
                f"energy_pos_encoding_mode={self.energy_pos_encoding_mode!r}"
            )
        return " and ".join(flags)

    def _apply_energy_transformer(
        self,
        fused: torch.Tensor,
        energy_2d: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply positional encoding and Energy-Axis Transformer layers."""
        tokens = fused.transpose(1, 2)
        if self.energy_pos_encoding_mode == "rope_and_macro":
            tokens = tokens + self.pos_encoding(energy_2d)
            shared_rope: tuple[torch.Tensor, torch.Tensor] | None = None
            if len(self.energy_layers) > 0:
                first_attn = self.energy_layers[0].attn
                rope_mod = getattr(first_attn, "rope", None)
                if callable(rope_mod):
                    shared_rope = rope_mod(energy_2d)
            for layer in self.energy_layers:
                tokens = layer(
                    tokens, energy_2d=energy_2d, rope_cos_sin=shared_rope
                )
        else:
            pe = self.pos_encoding(tokens.shape[1], tokens.device, tokens.dtype)
            tokens = tokens + pe
            for layer in self.energy_layers:
                tokens = layer(tokens)
        return self.energy_norm(tokens)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Transform source spectrum x into predicted target spectrum."""
        validate_3d_spectrum_tensor(x)
        energy_2d = (
            validate_and_format_energy(
                energy,
                x,
                type(self).__name__,
                self._active_energy_feature_desc(),
            )
            if self.requires_energy
            else None
        )
        stem_in = (
            build_energy_stem_input(x, energy_2d, self.energy_scale_ev)
            if self.use_energy_input_channels and energy_2d is not None
            else x
        )
        fused = self.fov_fusion(self.aspp_branches(self.backbone(stem_in)))
        if self.channel_attn is not None:
            fused = self.channel_attn(fused)

        if self.use_film and cond is not None and self.film_gen is not None:
            gamma, beta = self.film_gen(cond)[0]
            fused = gamma.unsqueeze(-1) * fused + beta.unsqueeze(-1)

        tokens = self._apply_energy_transformer(fused, energy_2d)
        delta = self.head(tokens.transpose(1, 2))
        return self._apply_shortcut(
            x, delta, cond=cond, shortcut_cond=shortcut_cond
        )

    def get_l2_regularization(self) -> torch.Tensor:
        """Compute L2 penalty over Conv1d and Transformer 2D projection weights.

        Excludes biases, normalization layers, embeddings, zero-initialized
        FOV pooling weights, channel-attention gate weights, and
        FiLMGenerator parameters.
        """
        conv_l2 = compute_conv1d_l2_reg(self)
        fov_l2 = _compute_transformer_block_l2(self.fov_fusion.layers)
        energy_l2 = _compute_transformer_block_l2(self.energy_layers)
        return conv_l2 + fov_l2 + energy_l2


__all__ = [
    "ASPPBranches1D",
    "ASPPWithTransformer1D",
    "ChannelAttentionGate1D",
    "CrossFOVTransformerFusion1D",
    "MacroEnergyPositionalEncoding1D",
    "PreNormTransformerBlock",
    "RotaryPositionEmbedding1D",
    "RotarySelfAttention1D",
    "SinusoidalPositionalEncoding1D",
]
