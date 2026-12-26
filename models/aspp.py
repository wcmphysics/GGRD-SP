"""1D ASPP neural network architecture for spectral transformation.

Adapts 1D Atrous Spatial Pyramid Pooling (ASPP) principles to seq2seq
spectral modeling:
1. Multi-Grid 1D ResNet backbone with customizable dilation rates.
2. 1D Atrous Spatial Pyramid Pooling (ASPP) with multiple dilations.
3. Global average pooling branch and batch normalization in ASPP
   to prevent filter degeneracy on boundary spectral features.
4. Sequence length preservation with reflection padding and stride 1.
5. Global residual shortcut y = x + Delta(x) for stable inter-tool
   shift learning.
"""

import functools
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from models.film import FiLMGenerator
from models.layers import (
    BaseSpectralModel1D,
    SafeBatchNorm1d,
    build_conv1d_layer,
    compute_conv1d_l2_reg,
    prepare_energy_stem_input,
    resolve_optional_bool,
    validate_3d_spectrum_tensor,
    validate_common_model_config,
    validate_odd_kernel_size,
    validate_positive_finite_float,
    validate_positive_int,
)


def _conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 1,
    dilation: int = 1,
    padding_mode: str = "reflect",
    use_batch_norm: bool = True,
    dropout: float = 0.0,
    bias: bool = True,
) -> nn.Sequential:
    """Build a Conv-BN-ReLU sequential block with optional dropout."""
    conv = (
        nn.Conv1d(in_channels, out_channels, 1, bias=bias)
        if kernel_size == 1
        else build_conv1d_layer(
            (in_channels, out_channels),
            kernel_size,
            dilation,
            padding_mode,
            bias=bias,
        )
    )
    bn = SafeBatchNorm1d(out_channels) if use_batch_norm else nn.Identity()
    drop = [nn.Dropout(dropout)] if dropout > 0.0 else []
    return nn.Sequential(conv, bn, nn.ReLU(inplace=True), *drop)


class ResidualBlock1D(nn.Module):
    """1D Residual block with dilated convolutions and shortcut."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        use_batch_norm: bool = True,
        dropout: float = 0.0,
        padding_mode: str = "reflect",
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = build_conv1d_layer(
            (channels, channels), kernel_size, dilation, padding_mode, bias=bias
        )
        self.bn1 = SafeBatchNorm1d(channels) if use_batch_norm else nn.Identity()
        self.conv2 = build_conv1d_layer(
            (channels, channels), kernel_size, dilation, padding_mode, bias=bias
        )
        self.bn2 = SafeBatchNorm1d(channels) if use_batch_norm else nn.Identity()
        self.relu1 = nn.ReLU(inplace=True)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.relu1(self.bn1(self.conv1(x))))
        return self.relu2(self.bn2(self.conv2(out)) + x)


class ResNet1DBackbone(nn.Module):
    """ResNet 1D backbone supporting Multi-Grid dilation rates.

    Dynamically adapts the number of residual blocks to the length of
    the user-specified `multi_grid` tuple.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 32,
        multi_grid: Sequence[int] = (1, 2, 4),
        kernel_size: int = 3,
        use_batch_norm: bool = True,
        dropout: float = 0.0,
        padding_mode: str = "reflect",
        bias: bool = True,
    ) -> None:
        super().__init__()
        if not multi_grid:
            raise ValueError("multi_grid sequence must not be empty.")
        self.stem = _conv_block(
            in_channels,
            out_channels,
            kernel_size,
            1,
            padding_mode,
            use_batch_norm,
            bias=bias,
        )
        self.blocks = nn.ModuleList(
            [
                ResidualBlock1D(
                    out_channels,
                    kernel_size,
                    int(r),
                    use_batch_norm,
                    dropout,
                    padding_mode,
                    bias=bias,
                )
                for r in multi_grid
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return functools.reduce(
            lambda feat, block: block(feat), self.blocks, self.stem(x)
        )


class ASPPModule1D(nn.Module):
    """1D Atrous Spatial Pyramid Pooling (ASPP) module.

    Branches:
    1. 1x1 Conv1d + BatchNorm1d + ReLU (pointwise feature map)
    2. Atrous Conv1d branch 1 (rate = aspp_rates[0]) + BN + ReLU
    3. Atrous Conv1d branch 2 (rate = aspp_rates[1]) + BN + ReLU
    4. Atrous Conv1d branch 3 (rate = aspp_rates[2]) + BN + ReLU
    5. 1D Global Avg Pooling + 1x1 Conv + BN + ReLU
    All branches are concatenated and projected to `out_channels`.
    """

    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 32,
        aspp_rates: Sequence[int] = (2, 4, 6),
        kernel_size: int = 3,
        use_batch_norm: bool = True,
        dropout: float = 0.1,
        padding_mode: str = "reflect",
        bias: bool = True,
    ) -> None:
        super().__init__()
        if len(aspp_rates) != 3:
            raise ValueError(
                f"aspp_rates must contain exactly 3 dilation rates, got {aspp_rates}"
            )

        self.branch_1x1 = _conv_block(
            in_channels, out_channels, use_batch_norm=use_batch_norm, bias=False
        )
        self.atrous_branches = nn.ModuleList(
            [
                _conv_block(
                    in_channels,
                    out_channels,
                    kernel_size,
                    int(r),
                    padding_mode,
                    use_batch_norm,
                    bias=bias,
                )
                for r in aspp_rates
            ]
        )
        self.global_pooling = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            *_conv_block(
                in_channels, out_channels, use_batch_norm=use_batch_norm, bias=False
            ),
        )
        total_in = out_channels * (2 + len(aspp_rates))
        self.project_conv = nn.Conv1d(total_in, out_channels, 1, bias=False)
        self.project_bn = (
            SafeBatchNorm1d(out_channels) if use_batch_norm else nn.Identity()
        )
        self.project_relu = nn.ReLU(inplace=True)
        self.project_dropout = (
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        project_film: tuple[torch.Tensor, torch.Tensor] | None = None,
        scale_only: bool = False,
    ) -> torch.Tensor:
        feat_1x1 = self.branch_1x1(x)
        atrous_feats = [branch(x) for branch in self.atrous_branches]
        glob_feat = self.global_pooling(x).expand(-1, -1, x.shape[-1])
        projected = self.project_bn(
            self.project_conv(torch.cat([feat_1x1, *atrous_feats, glob_feat], dim=1))
        )
        if project_film is not None:
            gamma, beta = project_film
            if scale_only:
                projected = gamma.unsqueeze(-1) * projected
            else:
                projected = gamma.unsqueeze(-1) * projected + beta.unsqueeze(-1)
        return self.project_dropout(self.project_relu(projected))


class ASPP1D(BaseSpectralModel1D):
    """1D ASPP architecture for spectral transformation.

    Features:
    - Multi-Grid ResNet 1D backbone with configurable dilation rates.
    - 1D ASPP module capturing local, intermediate, and wide contexts.
    - Global avg pooling branch preventing degenerate edge filters.
    - Reflection padding and stride 1 maintaining exact resolution.
    - Global residual shortcut y = x + Delta(x) for stable shift.
    - Pure end-to-end differentiable neural net without DenseCRF.
    - Explicit L2 penalty calculation on convolutional weights.

    Parameters
    ----------
    n_points : int
        Number of spectral data points (sequence or patch length).
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'aspp_backbone_channel' (int): ResNet channels (def 32).
        - 'aspp_channel' (int): Feature channels per ASPP (def 32).
        - 'multi_grid' (tuple[int, ...]): Multi-grid rates
          (default (1, 2, 4)).
        - 'aspp_rates' (tuple[int, int, int]): ASPP rates
          (default (2, 4, 6)).
        - 'kernel_size' (int): Conv kernel size, odd int (default 3).
        - 'dropout' (float): Dropout probability after ASPP (def 0.1).
        - 'use_batch_norm' (bool): Use BatchNorm1d (default True).
        - 'shortcut' (bool): Apply global residual shortcut (def True).
        - 'padding_mode' (str): Padding mode 'reflect' (default).
    """

    _conv_bias: bool = True
    _film_scale_only: bool = False

    def __init__(self, n_points: int, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = config or {}
        self.use_film = bool(cfg.get("use_film", False))
        self.n_points = int(n_points)
        max_allowed_k = validate_common_model_config(cfg, self.n_points)


        from schemas.training import TrainConfig

        defaults = TrainConfig()
        backbone_channels = validate_positive_int(
            cfg.get(
                "aspp_backbone_channel",
                defaults.aspp_backbone_channel,
            ),
            "aspp_backbone_channel",
        )
        aspp_channels = validate_positive_int(
            cfg.get("aspp_channel", defaults.aspp_channel),
            "aspp_channel",
        )
        kernel_size = validate_odd_kernel_size(
            cfg.get("kernel_size", 3), max_allowed=max_allowed_k
        )

        multi_grid = tuple(cfg.get("multi_grid", (1, 2, 4)))
        aspp_rates = tuple(cfg.get("aspp_rates", (2, 4, 6)))
        dropout = float(cfg.get("dropout", defaults.dropout))
        use_batch_norm = bool(
            cfg.get("use_batch_norm", defaults.use_batch_norm)
        )
        padding_mode = str(cfg.get("padding_mode", defaults.padding_mode))
        self.shortcut = bool(cfg.get("shortcut", True))
        self.use_energy_input_channels = resolve_optional_bool(
            cfg, "use_energy_input_channels", False
        )
        self.energy_scale_ev = validate_positive_finite_float(
            cfg.get("energy_scale_ev", defaults.energy_scale_ev),
            "energy_scale_ev",
        )
        self.accepts_energy = True
        self.requires_energy = self.use_energy_input_channels
        stem_in_channels = 3 if self.use_energy_input_channels else 1

        self.backbone = ResNet1DBackbone(
            stem_in_channels,
            backbone_channels,
            multi_grid,
            kernel_size=kernel_size,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
            padding_mode=padding_mode,
            bias=self._conv_bias,
        )
        self.aspp = ASPPModule1D(
            backbone_channels,
            aspp_channels,
            aspp_rates,
            kernel_size=kernel_size,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
            padding_mode=padding_mode,
            bias=self._conv_bias,
        )
        self.film_gen = (
            FiLMGenerator(
                channels_list=[backbone_channels, aspp_channels], config=cfg
            )
            if self.use_film
            else None
        )
        self._init_film_shortcut(cfg)
        self.head = nn.Conv1d(
            aspp_channels, 1, kernel_size=1, bias=self._conv_bias
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Transform input spectrum x to target spectrum y.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, 1, n_points).
        cond : dict[str, torch.Tensor] | torch.Tensor | None, optional
            Optional metadata conditioning for two-stage FiLM modulation.
        energy : torch.Tensor | None, optional
            Optional binding-energy tensor for early coordinate input.

        Returns
        -------
        torch.Tensor
            Transformed spectrum of shape (batch_size, 1, n_points).

        Raises
        ------
        ValueError
            If x is not a 3D tensor of shape (batch_size, 1, n_points).
        """
        validate_3d_spectrum_tensor(x)
        stem_in = prepare_energy_stem_input(
            x,
            energy,
            use_energy_input_channels=self.use_energy_input_channels,
            energy_scale_ev=self.energy_scale_ev,
            model_name=type(self).__name__,
        )
        feat = self.backbone(stem_in)
        project_film: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.use_film and cond is not None and self.film_gen is not None:
            film_params = self.film_gen(cond)
            gamma_pre, beta_pre = film_params[0]
            if self._film_scale_only:
                feat = gamma_pre.unsqueeze(-1) * feat
            else:
                feat = gamma_pre.unsqueeze(-1) * feat + beta_pre.unsqueeze(-1)
            project_film = film_params[1]
        delta = self.head(
            self.aspp(
                feat,
                project_film=project_film,
                scale_only=self._film_scale_only,
            )
        )
        return self._apply_shortcut(
            x, delta, cond=cond, shortcut_cond=shortcut_cond
        )

    def get_l2_regularization(self) -> torch.Tensor:
        """Compute sum of squared conv weights for L2 loss penalty.

        Excludes BatchNorm parameters and biases to preserve offsets.

        Returns
        -------
        torch.Tensor
            Scalar tensor representing sum of squares of conv weights.
        """
        return compute_conv1d_l2_reg(self)
