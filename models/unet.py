"""1D U-Net neural network architecture for spectral transformation.

Supports both full regional spectrum mode and sliding window patch mode,
with global residual shortcut for stable inter-tool transfer.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.film import FiLMGenerator
from models.halo import (
    HaloBounds,
    apply_length_preserving_halo_conv1d,
    crop_center_halo,
)
from models.layers import (
    BaseSpectralModel1D,
    SafeBatchNorm1d,
    build_conv1d_layer,
    prepare_energy_stem_input,
    resolve_optional_bool,
    validate_3d_spectrum_tensor,
    validate_common_model_config,
    validate_odd_kernel_size,
    validate_positive_finite_float,
    validate_positive_int,
)


class UNetConvBlock1D(nn.Module):
    """Double 1D convolutional block with normalization and activations."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        cfg = config or {}
        kernel_size = validate_odd_kernel_size(int(cfg.get("kernel_size", 5)))
        dropout = float(cfg.get("dropout", 0.0))
        use_batch_norm = bool(cfg.get("use_batch_norm", True))
        activation = str(cfg.get("activation", "relu"))
        padding_mode = str(cfg.get("padding_mode", "zeros"))
        conv_bias = bool(cfg.get("conv_bias", True))
        padding = kernel_size // 2

        def _make_act() -> nn.Module:
            if activation == "leaky_relu":
                return nn.LeakyReLU(0.1, inplace=True)
            return nn.ReLU(inplace=True)

        layers: list[nn.Module] = []
        for idx, ch_in in enumerate((in_channels, out_channels)):
            conv = (
                build_conv1d_layer(
                    (ch_in, out_channels),
                    kernel_size=kernel_size,
                    padding_mode=padding_mode,
                    bias=conv_bias,
                )
                if padding_mode == "reflect"
                else nn.Conv1d(
                    ch_in,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=conv_bias,
                )
            )
            layers.append(conv)
            if use_batch_norm:
                layers.append(SafeBatchNorm1d(out_channels))
            layers.append(_make_act())
            if idx == 0 and dropout > 0.0:
                layers.append(nn.Dropout(dropout))

        self.padding_mode = padding_mode
        self.block = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        halo_bounds: HaloBounds | None = None,
    ) -> torch.Tensor:
        """Run double conv block, enforcing true-boundary padding if given."""
        if halo_bounds is None:
            return self.block(x)
        out = x
        for layer in self.block:
            if isinstance(layer, (nn.Conv1d, nn.Sequential)):
                out = apply_length_preserving_halo_conv1d(
                    out, layer, halo_bounds, self.padding_mode
                )
            else:
                out = layer(out)
        return out


class UNet1D(BaseSpectralModel1D):
    """1D U-Net architecture with multi-scale contracting and expanding paths
    and optional FiLM.

    Features:
    - Multi-scale hierarchical feature extraction.
    - Long skip connections preserving high-frequency peak boundaries.
    - Robust linear interpolation in the decoder supporting arbitrary/odd
      sequence lengths.
    - Optional global residual connection y = x + UNet(x) for stable inter-tool
      delta learning.
    - Optional FiLM feature-wise linear modulation conditioning at the
      bottleneck.
    - Explicit L2 penalty computation on convolutional weights for
      SpectralLoss compatibility.

    Parameters
    ----------
    n_points : int
        Nominal number of sequence points (spectral length or patch window
        length).
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'unet_channel' (int): Channels at level 0 for U-Net (default 16).
        - 'depth' (int): Number of downsampling stages (default 3).
        - 'kernel_size' (int): Conv kernel size, positive odd int (default 5).
        - 'dropout' (float): Dropout probability (default 0.0).
        - 'use_batch_norm' (bool): Whether to use BatchNorm1d (default True).
        - 'shortcut' (bool): Whether to apply global residual shortcut
          y = x + delta (default True).
        - 'activation' (str): Activation function 'relu' or 'leaky_relu'
          (default 'relu').
        - 'use_film' (bool): Whether to enable FiLM conditioning at the
          bottleneck (default False).
    """

    _conv_bias: bool = True
    _film_scale_only: bool = False
    accepts_halo_bounds: bool = True

    def __init__(self, n_points: int, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = config or {}
        self.n_points = int(n_points)
        max_allowed_k = validate_common_model_config(cfg, self.n_points)


        self.shortcut = bool(cfg.get("shortcut", True))
        self.base_channels = validate_positive_int(
            cfg.get("unet_channel", 16), "unet_channel"
        )
        self.depth = validate_positive_int(cfg.get("depth", 3), "depth")

        min_points = 2**self.depth
        if self.n_points < min_points:
            raise ValueError(
                f"n_points ({self.n_points}) is too small for depth {self.depth}. "
                f"Requires at least {min_points} points (2**depth)."
            )

        self.kernel_size = validate_odd_kernel_size(
            cfg.get("kernel_size", 5), max_allowed=max_allowed_k
        )
        self.dropout = float(cfg.get("dropout", 0.0))
        self.use_batch_norm = bool(cfg.get("use_batch_norm", True))
        self.activation = str(cfg.get("activation", "relu"))
        self.padding_mode = str(cfg.get("padding_mode", "zeros"))
        self.use_film = bool(cfg.get("use_film", False))
        self.use_energy_input_channels = resolve_optional_bool(
            cfg, "use_energy_input_channels", False
        )
        self.energy_scale_ev = validate_positive_finite_float(
            cfg.get("energy_scale_ev", 1000.0), "energy_scale_ev"
        )
        self.accepts_energy = True
        self.requires_energy = self.use_energy_input_channels

        block_cfg = {
            "kernel_size": self.kernel_size,
            "dropout": self.dropout,
            "use_batch_norm": self.use_batch_norm,
            "activation": self.activation,
            "padding_mode": self.padding_mode,
            "conv_bias": self._conv_bias,
        }

        # Encoder stages
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        current_ch = 3 if self.use_energy_input_channels else 1
        ch_list: list[int] = []

        for i in range(self.depth):
            out_ch = self.base_channels * (2**i)
            self.encoders.append(
                UNetConvBlock1D(
                    in_channels=current_ch, out_channels=out_ch, config=block_cfg
                )
            )
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))
            ch_list.append(out_ch)
            current_ch = out_ch

        # Bottleneck stage
        bottleneck_ch = self.base_channels * (2**self.depth)
        self.bottleneck = UNetConvBlock1D(
            in_channels=current_ch, out_channels=bottleneck_ch, config=block_cfg
        )
        self.film_gen = (
            FiLMGenerator(channels_list=[bottleneck_ch], config=cfg)
            if self.use_film
            else None
        )
        self._init_film_shortcut(cfg)

        # Decoder stages
        self.up_convs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_current = bottleneck_ch

        for skip_ch in reversed(ch_list):
            self.up_convs.append(
                nn.Conv1d(dec_current, skip_ch, kernel_size=1, bias=self._conv_bias)
            )
            self.decoders.append(
                UNetConvBlock1D(
                    in_channels=skip_ch * 2, out_channels=skip_ch, config=block_cfg
                )
            )
            dec_current = skip_ch

        self.final_conv = nn.Conv1d(
            dec_current, 1, kernel_size=1, bias=self._conv_bias
        )

    def get_context_halo_radius(self) -> int:
        """Return 2**depth-aligned receptive-field halo radius per side."""
        r0 = (self.kernel_size - 1) // 2
        if r0 == 0:
            return 0
        step_max = 2**self.depth
        raw_rf = 2 * r0 * step_max + sum(
            (4 * r0 + 1) * (2**i) for i in range(self.depth)
        )
        return ((raw_rf + step_max - 1) // step_max) * step_max

    def _forward_halo(
        self,
        x: torch.Tensor,
        stem_in: torch.Tensor,
        halo_bounds: HaloBounds,
        cond: dict[str, torch.Tensor] | torch.Tensor | None,
        shortcut_cond: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Execute U-Net forward pass tracking true bounds at each scale."""
        halo = self.get_context_halo_radius()
        skips: list[tuple[torch.Tensor, HaloBounds]] = []
        feat = stem_in
        cur_bounds = halo_bounds
        for encoder, pool in zip(self.encoders, self.pools, strict=True):
            feat = encoder(feat, halo_bounds=cur_bounds)
            skips.append((feat, cur_bounds))
            feat = pool(feat)
            max_idx = feat.shape[-1] - 1
            cur_bounds = (
                cur_bounds[0] // 2,
                torch.clamp(cur_bounds[1] // 2, max=max_idx),
            )
        feat = self.bottleneck(feat, halo_bounds=cur_bounds)
        if self.use_film and cond is not None and self.film_gen is not None:
            gamma, beta = self.film_gen(cond)[0]
            if self._film_scale_only:
                feat = gamma.unsqueeze(-1) * feat
            else:
                feat = gamma.unsqueeze(-1) * feat + beta.unsqueeze(-1)
        for (skip, skip_bounds), up_conv, decoder in zip(
            reversed(skips), self.up_convs, self.decoders, strict=True
        ):
            feat = F.interpolate(
                feat, size=skip.shape[-1], mode="linear", align_corners=False
            )
            feat = up_conv(feat)
            feat = decoder(
                torch.cat([feat, skip], dim=1), halo_bounds=skip_bounds
            )
        delta = crop_center_halo(self.final_conv(feat), halo)
        return self._apply_shortcut(
            crop_center_halo(x, halo),
            delta,
            cond=cond,
            shortcut_cond=shortcut_cond,
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
        halo_bounds: HaloBounds | None = None,
    ) -> torch.Tensor:
        """Forward pass through 1D U-Net."""
        validate_3d_spectrum_tensor(x)
        feat = prepare_energy_stem_input(
            x,
            energy,
            use_energy_input_channels=self.use_energy_input_channels,
            energy_scale_ev=self.energy_scale_ev,
            model_name=type(self).__name__,
            halo_bounds=halo_bounds,
        )
        if halo_bounds is not None and self.get_context_halo_radius() > 0:
            return self._forward_halo(x, feat, halo_bounds, cond, shortcut_cond)

        skips: list[torch.Tensor] = []
        for encoder, pool in zip(self.encoders, self.pools, strict=True):
            feat = encoder(feat)
            skips.append(feat)
            feat = pool(feat)

        feat = self.bottleneck(feat)
        if self.use_film and cond is not None and self.film_gen is not None:
            gamma, beta = self.film_gen(cond)[0]
            if self._film_scale_only:
                feat = gamma.unsqueeze(-1) * feat
            else:
                feat = gamma.unsqueeze(-1) * feat + beta.unsqueeze(-1)

        for skip, up_conv, decoder in zip(
            reversed(skips), self.up_convs, self.decoders
        , strict=True):
            feat = F.interpolate(
                feat, size=skip.shape[-1], mode="linear", align_corners=False
            )
            feat = up_conv(feat)
            feat = decoder(torch.cat([feat, skip], dim=1))

        delta = self.final_conv(feat)
        return self._apply_shortcut(
            x, delta, cond=cond, shortcut_cond=shortcut_cond
        )
