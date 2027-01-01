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
from typing import Any, Self

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.film import FiLMGenerator
from models.halo import HaloBounds, apply_halo_conv1d, crop_center_halo
from models.layers import (
    BaseSpectralModel1D,
    SafeBatchNorm1d,
    build_conv1d_layer,
    fuse_conv_bn_module,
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


def _space_to_batch_conv1d(
    x: torch.Tensor,
    conv: nn.Conv1d,
) -> torch.Tensor:
    """Exact space-to-batch dilation=1 Conv1d for faster CPU kernels."""
    dilation = int(conv.dilation[0])
    pad_t = int(conv.padding[0])
    if pad_t > 0:
        x = F.pad(x, (pad_t, pad_t))
    batch, ch, length = x.shape
    rem = length % dilation
    pad_tail = (dilation - rem) % dilation
    if pad_tail > 0:
        x = F.pad(x, (0, pad_tail))
    padded_len = length + pad_tail
    groups_len = padded_len // dilation
    # Fold dilation stride into batch dimension so Conv1d runs with dilation=1.
    x_s2b = x.view(batch, ch, groups_len, dilation).permute(0, 3, 1, 2).reshape(batch * dilation, ch, groups_len)
    y_s2b = F.conv1d(x_s2b, conv.weight, conv.bias, stride=1, padding=0, dilation=1)
    out_group_len = y_s2b.shape[-1]
    out_ch = y_s2b.shape[1]
    y = (
        y_s2b.view(batch, dilation, out_ch, out_group_len)
        .permute(0, 2, 3, 1)
        .reshape(batch, out_ch, out_group_len * dilation)
    )
    expected_len = length - (int(conv.kernel_size[0]) - 1) * dilation
    return y[..., :expected_len]


def _apply_conv_fast(conv_module: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Run Conv1d with space-to-batch folding when kernel_size >= 5 & d > 1."""
    if isinstance(conv_module, nn.Sequential) and len(conv_module) == 2:
        pad_layer, inner_conv = conv_module[0], conv_module[1]
        if (
            isinstance(inner_conv, nn.Conv1d)
            and inner_conv.kernel_size[0] >= 5
            and inner_conv.dilation[0] > 1
            and inner_conv.stride[0] == 1
            and inner_conv.groups == 1
        ):
            return _space_to_batch_conv1d(pad_layer(h), inner_conv)
    elif (
        isinstance(conv_module, nn.Conv1d)
        and conv_module.kernel_size[0] >= 5
        and conv_module.dilation[0] > 1
        and conv_module.stride[0] == 1
        and conv_module.groups == 1
    ):
        return _space_to_batch_conv1d(h, conv_module)
    return conv_module(h)


def _apply_conv_block_halo(
    block: nn.Sequential,
    h: torch.Tensor,
    bounds: HaloBounds,
    padding_mode: str,
) -> tuple[torch.Tensor, HaloBounds]:
    """Run Conv-BN-ReLU(-Dropout) block using true-boundary halo conv."""
    layers = list(block.children())
    out, next_bounds = apply_halo_conv1d(h, layers[0], bounds, padding_mode)
    for layer in layers[1:]:
        out = layer(out)
    return out, next_bounds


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
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.padding_mode = str(padding_mode)
        self.conv1 = build_conv1d_layer((channels, channels), kernel_size, dilation, padding_mode, bias=bias)
        self.bn1 = SafeBatchNorm1d(channels) if use_batch_norm else nn.Identity()
        self.conv2 = build_conv1d_layer((channels, channels), kernel_size, dilation, padding_mode, bias=bias)
        self.bn2 = SafeBatchNorm1d(channels) if use_batch_norm else nn.Identity()
        self.relu1 = nn.ReLU(inplace=True)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.relu1(self.bn1(_apply_conv_fast(self.conv1, x))))
        return self.relu2(self.bn2(_apply_conv_fast(self.conv2, out)) + x)

    def forward_halo(self, x: torch.Tensor, bounds: HaloBounds) -> tuple[torch.Tensor, HaloBounds]:
        """Run dilated residual block with true-boundary halo convolutions."""
        pad = (self.kernel_size - 1) * self.dilation // 2
        out, cur_bounds = apply_halo_conv1d(x, self.conv1, bounds, self.padding_mode)
        out = self.dropout(self.relu1(self.bn1(out)))
        out, cur_bounds = apply_halo_conv1d(out, self.conv2, cur_bounds, self.padding_mode)
        skip = crop_center_halo(x, 2 * pad)
        return self.relu2(self.bn2(out) + skip), cur_bounds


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
        self.padding_mode = str(padding_mode)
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
        return functools.reduce(lambda feat, block: block(feat), self.blocks, self.stem(x))

    def forward_halo(self, x: torch.Tensor, bounds: HaloBounds) -> tuple[torch.Tensor, HaloBounds]:
        """Run stem and dilated residual blocks with true-boundary halo."""
        feat, cur_bounds = _apply_conv_block_halo(self.stem, x, bounds, self.padding_mode)
        for block in self.blocks:
            assert isinstance(block, ResidualBlock1D)
            feat, cur_bounds = block.forward_halo(feat, cur_bounds)
        return feat, cur_bounds


def fuse_resnet_backbone_blocks_in_place(backbone: ResNet1DBackbone) -> None:
    """Fuse Conv1d+BatchNorm1d pairs inside each ResidualBlock1D of backbone."""
    for block in backbone.blocks:
        if isinstance(block, ResidualBlock1D):
            c1, b1 = fuse_conv_bn_module(block.conv1, block.bn1)
            if isinstance(b1, (SafeBatchNorm1d, nn.Identity)):
                block.conv1, block.bn1 = c1, b1
            c2, b2 = fuse_conv_bn_module(block.conv2, block.bn2)
            if isinstance(b2, (SafeBatchNorm1d, nn.Identity)):
                block.conv2, block.bn2 = c2, b2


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
            raise ValueError(f"aspp_rates must contain exactly 3 dilation rates, got {aspp_rates}")
        self.aspp_rates = tuple(int(r) for r in aspp_rates)
        self.kernel_size = int(kernel_size)
        self.padding_mode = str(padding_mode)

        self.branch_1x1 = _conv_block(in_channels, out_channels, use_batch_norm=use_batch_norm, bias=False)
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
            *_conv_block(in_channels, out_channels, use_batch_norm=use_batch_norm, bias=False),
        )
        total_in = out_channels * (2 + len(aspp_rates))
        self.project_conv = nn.Conv1d(total_in, out_channels, 1, bias=False)
        self.project_bn = SafeBatchNorm1d(out_channels) if use_batch_norm else nn.Identity()
        self.project_relu = nn.ReLU(inplace=True)
        self.project_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        project_film: tuple[torch.Tensor, torch.Tensor] | None = None,
        scale_only: bool = False,
    ) -> torch.Tensor:
        feat_1x1 = self.branch_1x1(x)
        atrous_feats: list[torch.Tensor] = []
        for branch in self.atrous_branches:
            assert isinstance(branch, nn.Sequential)
            layers = list(branch.children())
            h_b = _apply_conv_fast(layers[0], x)
            for layer in layers[1:]:
                h_b = layer(h_b)
            atrous_feats.append(h_b)
        glob_feat = self.global_pooling(x).expand(-1, -1, x.shape[-1])
        projected = self.project_bn(self.project_conv(torch.cat([feat_1x1, *atrous_feats, glob_feat], dim=1)))
        if project_film is not None:
            gamma, beta = project_film
            if scale_only:
                projected = gamma.unsqueeze(-1) * projected
            else:
                projected = gamma.unsqueeze(-1) * projected + beta.unsqueeze(-1)
        return self.project_dropout(self.project_relu(projected))

    def forward_halo(
        self,
        x: torch.Tensor,
        bounds: HaloBounds,
        h_aspp: int,
        project_film: tuple[torch.Tensor, torch.Tensor] | None = None,
        scale_only: bool = False,
    ) -> torch.Tensor:
        """Run ASPP branches with halo convolutions and patch-local pooling.

        Note: ``global_pooling`` operates strictly over the cropped central
        patch window ``x_center`` (patch-local context), matching sliding-window
        training semantics rather than full-spectrum global average pooling.
        """
        r0 = (self.kernel_size - 1) // 2
        x_center = crop_center_halo(x, h_aspp)
        feat_1x1 = self.branch_1x1(x_center)
        atrous_feats: list[torch.Tensor] = []
        for rate, branch in zip(self.aspp_rates, self.atrous_branches, strict=True):
            pad = rate * r0
            crop = h_aspp - pad
            x_b = crop_center_halo(x, crop)
            bounds_b = (bounds[0] - crop, bounds[1] - crop)
            assert isinstance(branch, nn.Sequential)
            branch_out, _ = _apply_conv_block_halo(branch, x_b, bounds_b, self.padding_mode)
            atrous_feats.append(branch_out)
        glob_feat = self.global_pooling(x_center).expand(-1, -1, x_center.shape[-1])
        projected = self.project_bn(self.project_conv(torch.cat([feat_1x1, *atrous_feats, glob_feat], dim=1)))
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
    accepts_halo_bounds: bool = True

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
        kernel_size = validate_odd_kernel_size(cfg.get("kernel_size", 3), max_allowed=max_allowed_k)

        multi_grid = tuple(cfg.get("multi_grid", (1, 2, 4)))
        aspp_rates = tuple(cfg.get("aspp_rates", (2, 4, 6)))
        self.kernel_size = int(kernel_size)
        self.multi_grid = tuple(int(d) for d in multi_grid)
        self.aspp_rates = tuple(int(r) for r in aspp_rates)
        dropout = float(cfg.get("dropout", defaults.dropout))
        use_batch_norm = bool(cfg.get("use_batch_norm", defaults.use_batch_norm))
        padding_mode = str(cfg.get("padding_mode", defaults.padding_mode))
        self.shortcut = bool(cfg.get("shortcut", True))
        self.use_energy_input_channels = resolve_optional_bool(cfg, "use_energy_input_channels", False)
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
                channels_list=[backbone_channels, aspp_channels],
                config=cfg,
                scale_only=self._film_scale_only,
            )
            if self.use_film
            else None
        )
        self._init_film_shortcut(cfg)
        self.head = nn.Conv1d(aspp_channels, 1, kernel_size=1, bias=self._conv_bias)

    def _aspp_halo_radius(self) -> int:
        """Return halo radius consumed by the ASPP atrous branches."""
        r0 = (self.kernel_size - 1) // 2
        return max(self.aspp_rates, default=0) * r0

    def get_context_halo_radius(self) -> int:
        """Return total backbone + ASPP receptive-field halo per side."""
        r0 = (self.kernel_size - 1) // 2
        h_backbone = r0 + sum(2 * d * r0 for d in self.multi_grid)
        return h_backbone + self._aspp_halo_radius()

    def fuse_for_eval(self) -> Self:
        """Return an eval-mode copy with all ASPP and backbone Conv+BN fused."""
        fused = super().fuse_for_eval()
        fuse_resnet_backbone_blocks_in_place(fused.backbone)
        fused_proj_conv, fused_proj_bn = fuse_conv_bn_module(fused.aspp.project_conv, fused.aspp.project_bn)
        if isinstance(fused_proj_conv, nn.Conv1d) and isinstance(fused_proj_bn, (SafeBatchNorm1d, nn.Identity)):
            fused.aspp.project_conv = fused_proj_conv
            fused.aspp.project_bn = fused_proj_bn
        return fused

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
        halo_bounds: HaloBounds | None = None,
    ) -> torch.Tensor:
        """Transform input spectrum x to target spectrum y."""
        validate_3d_spectrum_tensor(x)
        stem_in = prepare_energy_stem_input(
            x,
            energy,
            use_energy_input_channels=self.use_energy_input_channels,
            energy_scale_ev=self.energy_scale_ev,
            model_name=type(self).__name__,
            halo_bounds=halo_bounds,
        )
        halo = self.get_context_halo_radius()
        use_halo = halo_bounds is not None and halo > 0
        if use_halo:
            assert halo_bounds is not None
            feat, cur_bounds = self.backbone.forward_halo(stem_in, halo_bounds)
        else:
            feat = self.backbone(stem_in)
            cur_bounds = None

        project_film: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.use_film and cond is not None and self.film_gen is not None:
            film_params = self.film_gen(cond)
            gamma_pre, beta_pre = film_params[0]
            if self._film_scale_only:
                feat = gamma_pre.unsqueeze(-1) * feat
            else:
                feat = gamma_pre.unsqueeze(-1) * feat + beta_pre.unsqueeze(-1)
            project_film = film_params[1]

        if use_halo and cur_bounds is not None:
            aspp_out = self.aspp.forward_halo(
                feat,
                cur_bounds,
                self._aspp_halo_radius(),
                project_film=project_film,
                scale_only=self._film_scale_only,
            )
            x_target = crop_center_halo(x, halo)
        else:
            aspp_out = self.aspp(
                feat,
                project_film=project_film,
                scale_only=self._film_scale_only,
            )
            x_target = x
        delta = self.head(aspp_out)
        return self._apply_shortcut(x_target, delta, cond=cond, shortcut_cond=shortcut_cond)
