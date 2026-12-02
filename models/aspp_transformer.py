"""1D ASPP with Factorized Cross-FOV and Energy-Axis Transformer.

Extends 1D DeepLabV3 principles for cross-tool XPS spectral transfer by
replacing static 1x1 multi-FOV projection with a factorized Pre-LayerNorm
Transformer:
1. Multi-Grid 1D ResNet backbone with reflection padding.
2. Uncollapsed 5-branch 1D ASPP feature extractor (1x1, 3 atrous rates,
   and global average pooling).
3. Cross-FOV Transformer with learnable FOV scale embeddings and
   zero-initialized softmax attention pooling per binding-energy point.
4. Optional pre-Transformer FiLM metadata conditioning so cross-energy
   self-attention incorporates region, tool, die, flux, and energy bounds.
5. Energy-axis Transformer with continuous 1D sinusoidal positional
   encoding and global residual shortcut y = x + Delta(x).
"""

import math
from typing import Any

import torch
import torch.nn as nn

from models.deeplabv3 import ResNet1DBackbone
from models.film import FiLMGenerator
from models.layers import (
    BaseSpectralModel1D,
    SafeBatchNorm1d,
    build_conv1d_layer,
    compute_conv1d_l2_reg,
    validate_3d_spectrum_tensor,
    validate_common_model_config,
    validate_odd_kernel_size,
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


class PreNormTransformerBlock(nn.Module):
    """Pre-LayerNorm multi-head self-attention block with GELU FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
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
        self.norm1 = nn.LayerNorm(d_model)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Pre-LN self-attention and feedforward residual sublayers."""
        normed = self.norm1(x)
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


def _parse_aspp_transformer_config(
    n_points: int, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Validate and resolve hyperparameters for ASPPWithTransformer1D."""
    from utility.config_schema import TrainConfig

    defaults = TrainConfig()

    # Validate backbone, ASPP, and convolution kernel hyperparameters.
    max_allowed_k = validate_common_model_config(cfg, n_points)
    backbone_ch = validate_positive_int(
        cfg.get("deeplabv3_backbone_channel", defaults.deeplabv3_backbone_channel),
        "deeplabv3_backbone_channel",
    )
    aspp_ch = validate_positive_int(
        cfg.get("deeplabv3_aspp_channel", defaults.deeplabv3_aspp_channel),
        "deeplabv3_aspp_channel",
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
            f"deeplabv3_aspp_channel ({aspp_ch}) must be divisible by "
            f"transformer_heads ({heads})."
        )
    transformer_dropout = _validate_dropout(
        cfg.get("transformer_dropout", defaults.transformer_dropout),
        "transformer_dropout",
    )
    dropout = _validate_dropout(
        cfg.get("dropout", defaults.dropout), "dropout"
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
        "use_batch_norm": bool(
            cfg.get("use_batch_norm", defaults.use_batch_norm)
        ),
        "padding_mode": str(cfg.get("padding_mode", defaults.padding_mode)),
        "residual": bool(cfg.get("residual", True)),
        "use_film": bool(cfg.get("use_film", False)),
        "energy_scale_ev": float(
            cfg.get("energy_scale_ev", defaults.energy_scale_ev)
        ),
    }


class ASPPWithTransformer1D(BaseSpectralModel1D):
    """1D Multi-FOV ASPP with Factorized Cross-FOV and Energy Transformer.

    Parameters
    ----------
    n_points : int
        Number of spectral data points in the full regional spectrum.
    config : dict[str, Any] | None, optional
        Model configuration dictionary packaging backbone, ASPP, Transformer,
        and optional FiLM hyperparameters.
    """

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
        self.residual = params["residual"]
        self.use_film = params["use_film"]
        self.energy_scale_ev = params["energy_scale_ev"]
        aspp_ch = params["aspp_channels"]

        # Build Multi-Grid ResNet backbone and uncollapsed ASPP branches.
        self.backbone = ResNet1DBackbone(
            in_channels=1,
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

        # Optional pre-Transformer FiLM conditioning over fused FOV features.
        self.film_gen = (
            FiLMGenerator(channels_list=[aspp_ch], config=cfg)
            if self.use_film
            else None
        )

        # Build Energy-Axis Transformer with sinusoidal positional encoding.
        self.pos_encoding = SinusoidalPositionalEncoding1D(aspp_ch)
        self.energy_layers = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    d_model=aspp_ch,
                    num_heads=params["transformer_heads"],
                    dim_feedforward=aspp_ch
                    * params["transformer_feedforward_multiplier"],
                    dropout=params["transformer_dropout"],
                )
                for _ in range(params["energy_transformer_layers"])
            ]
        )
        self.energy_norm = nn.LayerNorm(aspp_ch)
        self.head = nn.Conv1d(aspp_ch, 1, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform source spectrum x into predicted target spectrum."""
        validate_3d_spectrum_tensor(x)
        backbone_feat = self.backbone(x)
        branch_feats = self.aspp_branches(backbone_feat)
        fused = self.fov_fusion(branch_feats)

        if self.use_film and cond is not None and self.film_gen is not None:
            gamma, beta = self.film_gen(cond)[0]
            fused = gamma.unsqueeze(-1) * fused + beta.unsqueeze(-1)

        tokens = fused.transpose(1, 2)
        pe = self.pos_encoding(tokens.shape[1], tokens.device, tokens.dtype)
        tokens = tokens + pe
        for layer in self.energy_layers:
            tokens = layer(tokens)
        tokens = self.energy_norm(tokens)

        delta = self.head(tokens.transpose(1, 2))
        return (x + delta) if self.residual else delta

    def get_l2_regularization(self) -> torch.Tensor:
        """Compute L2 penalty over Conv1d and Transformer 2D projection weights.

        Excludes biases, normalization layers, embeddings, zero-initialized
        FOV pooling weights, and FiLMGenerator parameters.
        """
        conv_l2 = compute_conv1d_l2_reg(self)
        fov_l2 = _compute_transformer_block_l2(self.fov_fusion.layers)
        energy_l2 = _compute_transformer_block_l2(self.energy_layers)
        return conv_l2 + fov_l2 + energy_l2


__all__ = [
    "ASPPBranches1D",
    "ASPPWithTransformer1D",
    "CrossFOVTransformerFusion1D",
    "PreNormTransformerBlock",
    "SinusoidalPositionalEncoding1D",
]
