"""Composable per-architecture Pydantic parameter and BO search-space mixins.

Extracted from ``schemas/training.py`` so adding or tuning a model family only
touches this file alongside its model module and ``schemas/model_specs.py``.
"""

from typing import Literal

from pydantic import BaseModel, Field

__all__ = [
    "ASPPArchConfig",
    "ASPPSearchSpaceConfig",
    "ASPPTransformerArchConfig",
    "ASPPTransformerSearchSpaceConfig",
    "BasisMLPArchConfig",
    "BasisMLPSearchSpaceConfig",
    "FPNArchConfig",
    "FPNSearchSpaceConfig",
    "Homo1DArchConfig",
    "Homo1DSearchSpaceConfig",
    "InceptionArchConfig",
    "InceptionSearchSpaceConfig",
    "MLPArchConfig",
    "MLPSearchSpaceConfig",
    "ResNetArchConfig",
    "ResNetSearchSpaceConfig",
    "TCNArchConfig",
    "TCNSearchSpaceConfig",
    "UNetArchConfig",
    "UNetSearchSpaceConfig",
]


class ResNetArchConfig(BaseModel):
    """ResNet1D architecture hyperparameters."""

    resnet_channel: int = Field(32, gt=0)
    num_layers: int = Field(3, ge=2)


class UNetArchConfig(BaseModel):
    """UNet1D architecture hyperparameters."""

    unet_channel: int = Field(16, gt=0)
    depth: int = Field(3, gt=0)


class ASPPArchConfig(BaseModel):
    """ASPP1D architecture hyperparameters."""

    aspp_backbone_channel: int = Field(32, gt=0)
    aspp_channel: int = Field(32, gt=0)
    multi_grid: list[int] = Field(default_factory=lambda: [1, 2, 4])
    aspp_rates: list[int] = Field(default_factory=lambda: [2, 4, 6])


class ASPPTransformerArchConfig(BaseModel):
    """ASPP-with-Transformer architecture hyperparameters."""

    fov_transformer_layers: int = Field(1, gt=0)
    energy_transformer_layers: int = Field(2, gt=0)
    transformer_heads: int = Field(4, gt=0)
    transformer_feedforward_multiplier: int = Field(2, gt=0)
    transformer_dropout: float = Field(0.1, ge=0.0, le=1.0)
    use_channel_attention: bool = False
    channel_attention_reduction: int = Field(4, gt=0)
    energy_pos_encoding_mode: Literal["rope_and_macro", "grid"] = "rope_and_macro"
    rope_wavelength_bounds_ev: list[float] = Field(default_factory=lambda: [0.2, 50.0])
    macro_wavelength_bounds_ev: list[float] = Field(default_factory=lambda: [50.0, 4000.0])


class FPNArchConfig(BaseModel):
    """FPN1D architecture hyperparameters."""

    fpn_base_channel: int = Field(16, gt=0)
    fpn_pyramid_channel: int = Field(32, gt=0)


class InceptionArchConfig(BaseModel):
    """InceptionTime1D architecture hyperparameters."""

    inception_channel: int = Field(16, gt=0)
    bottleneck_channels: int = Field(16, gt=0)
    kernel_sizes: list[int] = Field(default_factory=lambda: [3, 7, 15, 31])
    num_blocks: int = Field(3, gt=0)
    modules_per_block: int = Field(2, gt=0)
    use_bottleneck: bool = True


class TCNArchConfig(BaseModel):
    """TCN1D architecture hyperparameters."""

    tcn_channel: int = Field(32, gt=0)
    dilations: list[int] = Field(default_factory=lambda: [1, 2, 4, 8, 16])


class Homo1DArchConfig(BaseModel):
    """Physics-inspired 1-homogeneous operator hyperparameters."""

    energy_curve_mode: Literal["chebyshev", "mlp"] = "chebyshev"
    shift_polynomial_degree: int = Field(1, ge=0, le=8)
    gain_polynomial_degree: int = Field(3, ge=0, le=12)
    energy_mlp_hidden_dim: int = Field(16, gt=0)
    max_shift_ev: float = Field(2.5, gt=0.0)
    resolution_kernel_points: int = Field(7, ge=3)
    resolution_span_ev: float = Field(1.2, gt=0.0)
    use_inelastic_tail: bool = True
    inelastic_scale_ev: float = Field(10.0, gt=0.0)
    micro_refinement_type: Literal["none", "cnn", "unet"] = "none"
    micro_refinement_channels: int = Field(16, gt=0)
    micro_refinement_layers: int = Field(2, ge=2)
    micro_refinement_depth: int = Field(2, ge=1)
    micro_refinement_kernel_size: int = Field(5, ge=3)


class MLPArchConfig(BaseModel):
    """Global spectral MLP hyperparameters."""

    mlp_hidden_dim: int = Field(128, gt=0)
    mlp_num_layers: int = Field(3, ge=2)


class BasisMLPArchConfig(BaseModel):
    """Basis-expanded MLP hyperparameters."""

    basis_modes: int = Field(64, gt=0)


class ResNetSearchSpaceConfig(BaseModel):
    """ResNet1D BO search-space candidates."""

    num_layers: list[int] | None = None
    resnet_channel: list[int] | None = None


class UNetSearchSpaceConfig(BaseModel):
    """UNet1D BO search-space candidates."""

    depth: list[int] | None = None
    unet_channel: list[int] | None = None


class ASPPSearchSpaceConfig(BaseModel):
    """ASPP1D BO search-space candidates."""

    aspp_backbone_channel: list[int] | None = None
    aspp_channel: list[int] | None = None
    multi_grid: list[list[int]] | None = None
    aspp_rates: list[list[int]] | None = None


class ASPPTransformerSearchSpaceConfig(BaseModel):
    """ASPP-with-Transformer BO search-space candidates."""

    fov_transformer_layers: list[int] | None = None
    energy_transformer_layers: list[int] | None = None
    transformer_heads: list[int] | None = None
    transformer_feedforward_multiplier: list[int] | None = None
    transformer_dropout: list[float] | None = None
    use_channel_attention: list[bool] | None = None
    channel_attention_reduction: list[int] | None = None


class FPNSearchSpaceConfig(BaseModel):
    """FPN1D BO search-space candidates."""

    fpn_base_channel: list[int] | None = None
    fpn_pyramid_channel: list[int] | None = None


class InceptionSearchSpaceConfig(BaseModel):
    """InceptionTime1D BO search-space candidates."""

    kernel_sizes: list[list[int]] | None = None
    inception_channel: list[int] | None = None
    bottleneck_channels: list[int] | None = None
    num_blocks: list[int] | None = None
    modules_per_block: list[int] | None = None
    use_bottleneck: list[bool] | None = None


class TCNSearchSpaceConfig(BaseModel):
    """TCN1D BO search-space candidates."""

    tcn_channel: list[int] | None = None
    dilations: list[list[int]] | None = None


class Homo1DSearchSpaceConfig(BaseModel):
    """1-homogeneous operator BO search-space candidates."""

    energy_curve_mode: list[Literal["chebyshev", "mlp"]] | None = None
    shift_polynomial_degree: list[int] | None = None
    gain_polynomial_degree: list[int] | None = None
    energy_mlp_hidden_dim: list[int] | None = None
    max_shift_ev: list[float] | None = None
    resolution_kernel_points: list[int] | None = None
    resolution_span_ev: list[float] | None = None
    use_inelastic_tail: list[bool] | None = None
    micro_refinement_type: list[Literal["none", "cnn", "unet"]] | None = None
    micro_refinement_channels: list[int] | None = None
    micro_refinement_layers: list[int] | None = None
    micro_refinement_depth: list[int] | None = None
    micro_refinement_kernel_size: list[int] | None = None


class MLPSearchSpaceConfig(BaseModel):
    """Global MLP BO search-space candidates."""

    mlp_hidden_dim: list[int] | None = None
    mlp_num_layers: list[int] | None = None


class BasisMLPSearchSpaceConfig(BaseModel):
    """Basis MLP BO search-space candidates."""

    basis_modes: list[int] | None = None
