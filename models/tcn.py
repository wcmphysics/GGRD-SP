"""Dilated Temporal Convolutional Network (TCN) 1D for XPS spectra.

Physical Rationale for Non-Causal Symmetric Reflection Padding:
Standard temporal time-series TCN architectures employ causal (unidirectional
left-sided) padding to prevent lookahead into the future. In XPS (X-ray
Photoelectron Spectroscopy), however, the independent axis is binding energy
(eV)—a static, bidirectional physical property rather than an arrow of time.
Spectral features such as photoelectron core-level peaks, spin-orbit split
doublets, satellite peaks, and inelastic background slopes possess bidirectional
continuity and symmetric physical broadening. Using causal padding would
introduce an artificial directional asymmetry, shifting peak centroids along
the binding energy axis and causing boundary artifacts. Therefore, TCN1D
strictly uses non-causal symmetric reflection padding (via SafeReflectionPad1d),
preserving peak alignment and sequence length without boundary distortion.
"""

from collections.abc import Sequence
from typing import Any, Self

import torch
import torch.nn as nn

from models.film import FiLMGenerator
from models.layers import (
    BaseSpectralModel1D,
    SafeBatchNorm1d,
    build_conv1d_layer,
    fuse_conv_bn_module,
    validate_3d_spectrum_tensor,
    validate_common_model_config,
    validate_odd_kernel_size,
    validate_positive_int,
)


class TCNResidualBlock1D(nn.Module):
    """Dilated residual block with non-causal symmetric reflection padding.

    In XPS spectra, binding energy is bidirectional. Non-causal symmetric
    reflection padding avoids artificial peak shifts and edge distortion.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        config: dict[str, Any],
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = validate_odd_kernel_size(kernel_size)
        self.dilation = validate_positive_int(dilation, "dilation")
        self.use_batch_norm = bool(config.get("use_batch_norm", True))
        self.dropout = float(config.get("dropout", 0.0))
        self.padding_mode = str(config.get("padding_mode", "reflect"))
        act_name = str(config.get("activation", "relu")).lower()

        # First dilated convolution branch with configured padding mode.
        self.conv1 = build_conv1d_layer(
            (self.in_channels, self.out_channels),
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding_mode=self.padding_mode,
        )
        self.norm1: nn.Module | None = SafeBatchNorm1d(self.out_channels) if self.use_batch_norm else None
        self.act1: nn.Module = nn.LeakyReLU(0.2, inplace=True) if act_name == "leaky_relu" else nn.ReLU(inplace=True)
        self.drop1: nn.Module | None = nn.Dropout(self.dropout) if self.dropout > 0.0 else None

        # Second dilated convolution branch with configured padding mode.
        self.conv2 = build_conv1d_layer(
            (self.out_channels, self.out_channels),
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding_mode=self.padding_mode,
        )
        self.norm2: nn.Module | None = SafeBatchNorm1d(self.out_channels) if self.use_batch_norm else None
        self.post_act: nn.Module = (
            nn.LeakyReLU(0.2, inplace=True) if act_name == "leaky_relu" else nn.ReLU(inplace=True)
        )
        self.drop2: nn.Module | None = nn.Dropout(self.dropout) if self.dropout > 0.0 else None

        # Shortcut projection matching channel dimensions.
        if self.in_channels != self.out_channels:
            shortcut_layers: list[nn.Module] = [
                nn.Conv1d(
                    self.in_channels,
                    self.out_channels,
                    kernel_size=1,
                    bias=False,
                )
            ]
            if self.use_batch_norm:
                shortcut_layers.append(SafeBatchNorm1d(self.out_channels))
            self.shortcut: nn.Module = nn.Sequential(*shortcut_layers)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through two dilated convolutions with shortcut."""
        h = self.conv1(x)
        if self.norm1 is not None:
            h = self.norm1(h)
        h = self.act1(h)
        if self.drop1 is not None:
            h = self.drop1(h)

        h = self.conv2(h)
        if self.norm2 is not None:
            h = self.norm2(h)
        if self.drop2 is not None:
            h = self.drop2(h)

        return self.post_act(h + self.shortcut(x))


class TCN1D(BaseSpectralModel1D):
    """Dilated Temporal Convolutional Network 1D with symmetric padding."""

    supports_sliding_window = False
    supports_energy_input_channels = False

    def __init__(
        self,
        n_points: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        cfg = config or {}
        if bool(cfg.get("use_sliding_window", False)):
            raise ValueError(
                "Sliding window mode (use_sliding_window=True) is not supported "
                "for TCN1D. Multi-field-of-view architectures process "
                "full regional spectra directly."
            )

        self.n_points = int(n_points)
        max_allowed_k = validate_common_model_config(cfg, self.n_points)
        self.kernel_size = validate_odd_kernel_size(cfg.get("kernel_size", 5), max_allowed=max_allowed_k)
        self.tcn_channel = validate_positive_int(cfg.get("tcn_channel", 32), "tcn_channel")
        raw_dilations: Sequence[int] = cfg.get("dilations", (1, 2, 4, 8, 16))
        self.dilations = [validate_positive_int(d, "dilation") for d in raw_dilations]
        self.shortcut = bool(cfg.get("shortcut", True))
        self.use_film = bool(cfg.get("use_film", False))
        self.energy_scale_ev = float(cfg.get("energy_scale_ev", 1000.0))

        # Stack dilated residual blocks with exponentially increasing dilation.
        self.blocks = nn.ModuleList()
        current_ch = 1
        for d in self.dilations:
            block = TCNResidualBlock1D(
                in_channels=current_ch,
                out_channels=self.tcn_channel,
                kernel_size=self.kernel_size,
                dilation=d,
                config=cfg,
            )
            self.blocks.append(block)
            current_ch = self.tcn_channel

        self.film_gen = FiLMGenerator(channels_list=[self.tcn_channel], config=cfg) if self.use_film else None
        self.head = nn.Conv1d(self.tcn_channel, 1, kernel_size=1)
        self._init_film_shortcut(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass through stacked dilated blocks and projection head."""
        _ = energy
        validate_3d_spectrum_tensor(x)
        h = x
        for block in self.blocks:
            h = block(h)

        if self.use_film and cond is not None and self.film_gen is not None:
            gamma, beta = self.film_gen(cond)[0]
            h = gamma.unsqueeze(-1) * h + beta.unsqueeze(-1)

        delta = self.head(h)
        return self._apply_shortcut(x, delta, cond=cond, shortcut_cond=shortcut_cond)

    def fuse_for_eval(self) -> Self:
        """Return an eval-mode copy with all TCN Conv1d+BatchNorm1d pairs fused."""
        fused = super().fuse_for_eval()
        for block in fused.blocks:
            if isinstance(block, TCNResidualBlock1D):
                if block.norm1 is not None:
                    block.conv1, block.norm1 = fuse_conv_bn_module(block.conv1, block.norm1)
                if block.norm2 is not None:
                    block.conv2, block.norm2 = fuse_conv_bn_module(block.conv2, block.norm2)
        return fused


__all__ = [
    "TCNResidualBlock1D",
    "TCN1D",
]
