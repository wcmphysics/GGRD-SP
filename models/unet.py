"""1D U-Net neural network architecture for spectral transformation.

Supports both full regional spectrum mode and sliding window patch mode,
with global residual shortcut for stable inter-tool transfer.
"""

import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.film import FiLMGenerator
from models.halo import (
    HaloBounds,
    apply_halo_conv1d,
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
        padding_mode = str(cfg.get("padding_mode", "reflect"))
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
        out, _ = self.forward_halo_unpadded(x, halo_bounds)
        return out

    def forward_halo_unpadded(
        self,
        x: torch.Tensor,
        halo_bounds: HaloBounds,
    ) -> tuple[torch.Tensor, HaloBounds]:
        """Run double conv block with unpadded F.conv1d, shrinking by 2*r0."""
        out = x
        cur_bounds = halo_bounds
        for layer in self.block:
            if isinstance(layer, (nn.Conv1d, nn.Sequential)):
                out, cur_bounds = apply_halo_conv1d(out, layer, cur_bounds, self.padding_mode)
            else:
                out = layer(out)
        return out, cur_bounds


def _clamp_halo_oob(feat: torch.Tensor, bounds: HaloBounds) -> torch.Tensor:
    """Replicate true-boundary edge values outside bounds before interpolation."""
    seq_len = feat.shape[-1]
    left_active = (bounds[0] > 0) & (bounds[0] < seq_len)
    right_active = (bounds[1] >= 0) & (bounds[1] < seq_len - 1)
    if not bool((left_active | right_active).any()):
        return feat
    idx = torch.arange(seq_len, device=feat.device).unsqueeze(0)
    b_left = bounds[0].clamp(0, seq_len - 1).unsqueeze(1)
    b_right = bounds[1].clamp(0, seq_len - 1).unsqueeze(1)
    gather_idx = torch.clamp(idx, min=b_left, max=b_right).unsqueeze(1).expand_as(feat)
    return torch.gather(feat, 2, gather_idx)


def _align_halo_batch(
    feat: torch.Tensor,
    bounds: HaloBounds,
    step: int,
) -> tuple[torch.Tensor, HaloBounds, torch.Tensor | None]:
    """Shift and pad halo batch so pooling phases align with 2**depth."""
    b_left, b_right = bounds
    batch_size, n_channels, seq_len = feat.shape
    pad_left = (-b_left) % step
    if not bool((pad_left != 0).any()) and seq_len % step == 0:
        return feat, bounds, None
    min_len = seq_len + int(pad_left.max().item())
    out_len = ((min_len + step - 1) // step) * step
    pos = torch.arange(out_len, device=feat.device).unsqueeze(0)
    src_idx = (pos - pad_left.unsqueeze(1)).clamp(0, seq_len - 1)
    aligned_feat = torch.gather(feat, 2, src_idx.unsqueeze(1).expand(batch_size, n_channels, out_len))
    return aligned_feat, (b_left + pad_left, b_right + pad_left), pad_left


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
    - Sliding-window phase note: ``MaxPool1d(2)`` produces a ``2**depth``
      stride phase grid across patches; ``get_context_halo_radius`` aligns
      the progressive halo radius to ``2**depth`` so encoder pooling grids
      match full-spectrum phase modulo the window start offset.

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
        self.base_channels = validate_positive_int(cfg.get("unet_channel", 16), "unet_channel")
        self.depth = validate_positive_int(cfg.get("depth", 3), "depth")

        min_points = 2**self.depth
        if self.n_points < min_points:
            raise ValueError(
                f"n_points ({self.n_points}) is too small for depth {self.depth}. "
                f"Requires at least {min_points} points (2**depth)."
            )

        self.kernel_size = validate_odd_kernel_size(cfg.get("kernel_size", 5), max_allowed=max_allowed_k)
        self.dropout = float(cfg.get("dropout", 0.0))
        self.use_batch_norm = bool(cfg.get("use_batch_norm", True))
        self.activation = str(cfg.get("activation", "relu"))
        self.padding_mode = str(cfg.get("padding_mode", "reflect"))
        self.use_film = bool(cfg.get("use_film", False))
        self.use_energy_input_channels = resolve_optional_bool(cfg, "use_energy_input_channels", False)
        self.energy_scale_ev = validate_positive_finite_float(cfg.get("energy_scale_ev", 1000.0), "energy_scale_ev")
        self.accepts_energy = True
        self.requires_energy = self.use_energy_input_channels
        self._warned_non_divisible_halo_lengths: set[int] = set()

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
            self.encoders.append(UNetConvBlock1D(in_channels=current_ch, out_channels=out_ch, config=block_cfg))
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))
            ch_list.append(out_ch)
            current_ch = out_ch

        # Bottleneck stage
        bottleneck_ch = self.base_channels * (2**self.depth)
        self.bottleneck = UNetConvBlock1D(in_channels=current_ch, out_channels=bottleneck_ch, config=block_cfg)
        self.film_gen = (
            FiLMGenerator(
                channels_list=[bottleneck_ch],
                config=cfg,
                scale_only=self._film_scale_only,
            )
            if self.use_film
            else None
        )
        self._init_film_shortcut(cfg)

        # Decoder stages
        self.up_convs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_current = bottleneck_ch

        for skip_ch in reversed(ch_list):
            self.up_convs.append(nn.Conv1d(dec_current, skip_ch, kernel_size=1, bias=self._conv_bias))
            self.decoders.append(UNetConvBlock1D(in_channels=skip_ch * 2, out_channels=skip_ch, config=block_cfg))
            dec_current = skip_ch

        self.final_conv = nn.Conv1d(dec_current, 1, kernel_size=1, bias=self._conv_bias)

    def get_context_halo_radius(self) -> int:
        """Return 2**depth-aligned receptive-field halo radius per side."""
        r0 = (self.kernel_size - 1) // 2
        if r0 == 0:
            return 0
        step_max = 2**self.depth
        _, enc_pool = self._compute_progressive_halo_plan(r0)
        raw_rf = enc_pool[0] + 2 * r0
        return ((raw_rf + step_max - 1) // step_max) * step_max

    def _compute_progressive_halo_plan(self, r0: int) -> tuple[list[int], list[int]]:
        """Compute minimal per-level (skip_halo, enc_pool_halo) for UNet1D."""
        dec_out = [0] * (self.depth + 1)
        dec_in = [0] * self.depth
        for i in range(self.depth):
            dec_in[i] = dec_out[i] + 2 * r0
            dec_out[i + 1] = (dec_in[i] + 2) // 2
        enc_pool = [0] * self.depth
        bn_in = dec_out[self.depth] + 2 * r0
        for i in range(self.depth - 1, -1, -1):
            needed = 2 * bn_in if i == self.depth - 1 else 2 * (enc_pool[i + 1] + 2 * r0)
            target = max(needed, dec_in[i])
            if target % 2 != 0:
                target += 1
            enc_pool[i] = target
        return dec_in, enc_pool

    def _warn_if_non_divisible_halo_length(self, halo_bounds: HaloBounds) -> None:
        """Warn once per unique spectrum length L when L % (2**depth) != 0 in SW-halo mode."""
        step = 2**self.depth
        seq_lens = (halo_bounds[1] - halo_bounds[0]) + 1
        non_div = seq_lens[(seq_lens % step) != 0]
        if non_div.numel() == 0:
            return
        for raw_len in torch.unique(non_div).tolist():
            length_int = int(raw_len)
            if length_int not in self._warned_non_divisible_halo_lengths:
                self._warned_non_divisible_halo_lengths.add(length_int)
                warnings.warn(
                    f"{type(self).__name__} sliding-window halo received spectrum length L={length_int}, "
                    f"which is not divisible by 2**depth={step} (depth={self.depth}); "
                    "odd-length pooling/upsampling slightly diverges from full-spectrum inference.",
                    UserWarning,
                    stacklevel=3,
                )

    def _forward_halo(
        self,
        x: torch.Tensor,
        stem_in: torch.Tensor,
        halo_bounds: HaloBounds,
        cond: dict[str, torch.Tensor] | torch.Tensor | None,
        shortcut_cond: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Execute progressive-crop unpadded U-Net halo forward pass."""
        self._warn_if_non_divisible_halo_length(halo_bounds)
        r0 = (self.kernel_size - 1) // 2
        halo_init = self.get_context_halo_radius()
        dec_in_halos, enc_pool_halos = self._compute_progressive_halo_plan(r0)
        window_len = x.shape[-1] - 2 * halo_init
        feat, cur_bounds, pad_left = _align_halo_batch(stem_in, halo_bounds, 2**self.depth)

        skips: list[tuple[torch.Tensor, HaloBounds, int]] = []
        cur_halo = halo_init
        for i, (encoder, pool) in enumerate(zip(self.encoders, self.pools, strict=True)):
            assert isinstance(encoder, UNetConvBlock1D)
            # Run double conv unpadded: valid halo shrinks by 2 * r0.
            feat, cur_bounds = encoder.forward_halo_unpadded(feat, cur_bounds)
            cur_halo -= 2 * r0
            # Slice minimal skip halo for the matching decoder stage.
            skip_crop = cur_halo - dec_in_halos[i]
            skip_feat = crop_center_halo(feat, skip_crop)
            skip_bounds = (
                cur_bounds[0] - skip_crop,
                cur_bounds[1] - skip_crop,
            )
            skips.append((skip_feat, skip_bounds, dec_in_halos[i]))
            # Crop encoder output to even pool halo before MaxPool1d(2).
            pool_crop = cur_halo - enc_pool_halos[i]
            feat = crop_center_halo(feat, pool_crop)
            cur_bounds = (
                cur_bounds[0] - pool_crop,
                cur_bounds[1] - pool_crop,
            )
            cur_halo = enc_pool_halos[i]
            feat = pool(feat)
            cur_halo = cur_halo // 2
            max_idx = feat.shape[-1] - 1
            cur_bounds = (
                cur_bounds[0] // 2,
                torch.clamp(cur_bounds[1] // 2, max=max_idx),
            )

        assert isinstance(self.bottleneck, UNetConvBlock1D)
        feat, cur_bounds = self.bottleneck.forward_halo_unpadded(feat, cur_bounds)
        cur_halo -= 2 * r0
        if self.use_film and cond is not None and self.film_gen is not None:
            gamma, beta = self.film_gen(cond)[0]
            if self._film_scale_only:
                feat = gamma.unsqueeze(-1) * feat
            else:
                feat = gamma.unsqueeze(-1) * feat + beta.unsqueeze(-1)

        for (skip, skip_bounds, skip_halo), up_conv, decoder in zip(
            reversed(skips), self.up_convs, self.decoders, strict=True
        ):
            assert isinstance(decoder, UNetConvBlock1D)
            feat = _clamp_halo_oob(feat, cur_bounds)
            up_halo = cur_halo * 2
            feat = F.interpolate(
                feat,
                size=skip.shape[-1] + 2 * (up_halo - skip_halo),
                mode="linear",
                align_corners=False,
            )
            if up_halo > skip_halo:
                feat = crop_center_halo(feat, up_halo - skip_halo)
            feat = up_conv(feat)
            feat, cur_bounds = decoder.forward_halo_unpadded(torch.cat([feat, skip], dim=1), skip_bounds)
            cur_halo = skip_halo - 2 * r0

        delta = crop_center_halo(self.final_conv(feat), cur_halo)
        if pad_left is not None:
            w_idx = pad_left.unsqueeze(1) + torch.arange(window_len, device=delta.device).unsqueeze(0)
            delta = torch.gather(delta, 2, w_idx.unsqueeze(1).expand(delta.shape[0], delta.shape[1], window_len))
        return self._apply_shortcut(
            crop_center_halo(x, halo_init),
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

        for skip, up_conv, decoder in zip(reversed(skips), self.up_convs, self.decoders, strict=True):
            feat = F.interpolate(feat, size=skip.shape[-1], mode="linear", align_corners=False)
            feat = up_conv(feat)
            feat = decoder(torch.cat([feat, skip], dim=1))

        delta = self.final_conv(feat)
        return self._apply_shortcut(x, delta, cond=cond, shortcut_cond=shortcut_cond)
