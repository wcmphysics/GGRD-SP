"""1D ResNet neural network architecture for sequence-to-sequence spectral
transformation.

Transforms a regional spectrum measured on a source tool into the corresponding
spectrum as if measured on a target tool, fulfilling Stage 9 of AGENTS.md.
"""

from typing import Any, Self

import torch
import torch.nn as nn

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
    validate_positive_finite_float,
)

REQUIRED_RESNET_KEYS = (
    "resnet_channel",
    "kernel_size",
    "dropout",
    "use_batch_norm",
    "padding_mode",
    "use_film",
)


def _validate_required_resnet_keys(cfg: dict[str, Any]) -> None:
    """Validate presence of all mandatory ResNet configuration keys.

    Raises KeyError if any required configuration key is missing.
    """
    missing = [key for key in REQUIRED_RESNET_KEYS if key not in cfg]
    if missing:
        raise KeyError(
            f"Missing required ResNet config key(s): {missing}. "
            "Please ensure they are defined in config.yaml under 'training.train_config'."
        )


def _build_hidden_conv_and_norm_layers(
    num_hidden: int,
    resnet_channel: int,
    kernel_size: int,
    padding_mode: str,
    use_batch_norm: bool,
    in_channels: int = 1,
    bias: bool = True,
) -> tuple[nn.ModuleList, nn.ModuleList]:
    """Build paired lists of 1D conv layers and BatchNorm/Identity modules.

    Iterates through hidden layers, mapping in_channels to resnet_channel
    at layer 0 and preserving resnet_channel across all subsequent layers.
    """

    # CNN layers (1st layer input channel matches 1-channel or 3-channel stem)
    conv_list = [
        build_conv1d_layer(
            channels=(in_channels if i == 0 else resnet_channel, resnet_channel),
            kernel_size=kernel_size,
            padding_mode=padding_mode,
            bias=bias,
        )
        for i in range(num_hidden)
    ]
    hidden_convs = nn.ModuleList(conv_list)

    # batch norm layers if needed, otherwise just identidy layers
    bn_list = [SafeBatchNorm1d(resnet_channel) if use_batch_norm else nn.Identity() for _ in range(num_hidden)]
    hidden_bns = nn.ModuleList(bn_list)

    return hidden_convs, hidden_bns


def fuse_resnet_hidden_in_place(resnet: "ResNet1D") -> None:
    """Fuse paired hidden Conv1d and BatchNorm1d layers on a ResNet1D copy."""
    for idx, (conv_layer, bn_layer) in enumerate(zip(resnet.hidden_convs, resnet.hidden_bns, strict=True)):
        fused_conv, fused_bn = fuse_conv_bn_module(conv_layer, bn_layer)
        resnet.hidden_convs[idx] = fused_conv
        resnet.hidden_bns[idx] = fused_bn


class ResNet1D(BaseSpectralModel1D):
    """Residual 1D CNN with 3 convolutional layers, mirror padding, identity
    shortcut, and optional FiLM.

    Transforms a 1D regional spectrum sequence from source tool to target tool
    while preserving sequence length: y = x + Delta(x, cond).

    The identity shortcut preserves the physical spectral baseline, while the
    3 CNN layers learn the tool-to-tool spectral shift and deformation Delta(x).
    Reflection (mirror) padding prevents boundary attenuation artifacts at
    spectral edges.

    Structure Overview:
    1. Validates hyperparameter dictionary and kernel bounds against
       n_points_generalized.
    2. Builds hidden 1D conv layers and normalization modules.
    3. Initializes 1x1 output projection conv, activation, and dropout layers.
    4. Instantiates optional FiLM generator for metadata condition modulation.

    Parameters
    ----------
    n_points_generalized : int
        Number of spectral data points (length of input regional spectrum or
        patch window).
    config : dict[str, Any] | None, optional
        Configuration dictionary packaging architectural hyperparameters:
        - 'resnet_channel' (int): Feature channels in hidden conv layers
          (default 32).
        - 'kernel_size' (int): Convolution kernel size, must be positive odd
          int (default 5).
        - 'dropout' (float): Dropout probability applied between conv layers
          (default 0.0).
        - 'use_batch_norm' (bool): Whether to include BatchNorm1d in hidden
          layers (default True).
        - 'padding_mode' (str): Padding mode 'reflect' (mirror) or 'zeros'
          (default 'reflect').
        - 'use_film' (bool): Whether to enable Feature-wise Linear Modulation
          conditioning (default False).
        - 'num_layers' (int): Total number of convolutional layers
          (default 3, minimum 2).
        - 'shortcut' (bool): Whether to apply global shortcut (default True).
        - 'film_shortcut' (bool): Whether to modulate the shortcut with FiLM
          gain gamma_out (default False; requires shortcut=True and
          use_film=True).
        - 'film_internal_layers' (bool): Whether to apply FiLM conditioning to
          internal conv layers when film_shortcut=True (default True).
    """

    _conv_bias: bool = True
    _film_scale_only: bool = False
    accepts_halo_bounds: bool = True
    is_shift_equivariant_halo: bool = True

    def __init__(self, n_points_generalized: int, config: dict[str, Any] | None = None) -> None:

        super().__init__()

        cfg = config if config is not None else {}
        self.n_points_generalized = n_points_generalized

        # validate config and inputs
        _validate_required_resnet_keys(cfg)
        if cfg["kernel_size"] > self.n_points_generalized:
            raise ValueError(
                f"kernel_size ({cfg['kernel_size']}) cannot be larger than "
                f"n_points_generalized ({self.n_points_generalized})."
            )
        self.energy_scale_ev = validate_positive_finite_float(cfg.get("energy_scale_ev", 1000.0), "energy_scale_ev")
        num_layers = int(cfg.get("num_layers", 3))
        if num_layers < 1:
            raise ValueError(f"ResNet1D requires num_layers >= 1, got {num_layers}.")
        self.num_layers = num_layers
        self.kernel_size = int(cfg["kernel_size"])
        self.padding_mode = str(cfg["padding_mode"])
        self.shortcut = bool(cfg.get("shortcut", True))
        self.use_film = cfg["use_film"]
        if self.use_film and self.num_layers < 2:
            raise ValueError(
                "ResNet1D with use_film=True requires num_layers >= 2 (FiLM modulates hidden conv layers)."
            )
        self.use_energy_input_channels = resolve_optional_bool(cfg, "use_energy_input_channels", False)
        self.accepts_energy = True
        self.requires_energy = self.use_energy_input_channels
        stem_in_channels = 3 if self.use_energy_input_channels else 1

        # setup neural-layer components (hidden and output CNNs, activation,
        # dropout, film)
        self.hidden_convs, self.hidden_bns = _build_hidden_conv_and_norm_layers(
            self.num_layers - 1,
            cfg["resnet_channel"],
            cfg["kernel_size"],
            cfg["padding_mode"],
            cfg["use_batch_norm"],
            in_channels=stem_in_channels,
            bias=self._conv_bias,
        )
        out_in_channels = stem_in_channels if self.num_layers == 1 else cfg["resnet_channel"]
        self.conv_out = build_conv1d_layer(
            (out_in_channels, 1),
            cfg["kernel_size"],
            padding_mode=cfg["padding_mode"],
            bias=self._conv_bias,
        )
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(cfg["dropout"]) if cfg["dropout"] > 0.0 else nn.Identity()
        self.film_gen = (
            FiLMGenerator(
                [cfg["resnet_channel"]] * (self.num_layers - 1),
                config=cfg,
                scale_only=self._film_scale_only,
            )
            if self.use_film
            else None
        )
        self._init_film_shortcut(cfg)

    def _get_film_modulations(
        self, cond: dict[str, torch.Tensor] | torch.Tensor | None
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Compute FiLM modulation parameters from metadata condition vector.

        Returns None early if FiLM is disabled, condition is absent, or the
        generator is uninitialized.
        """
        if not self.use_film or cond is None or self.film_gen is None:
            return None
        return self.film_gen(cond)

    def _forward_delta(
        self,
        x: torch.Tensor,
        film_modulations: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Execute the convolutional residual branch Delta(x)."""
        hidden_features = x
        layer_pairs = zip(self.hidden_convs, self.hidden_bns, strict=True)
        for layer_index, (conv_layer, batch_norm_layer) in enumerate(layer_pairs):
            hidden_features = batch_norm_layer(conv_layer(hidden_features))
            if film_modulations is not None:
                gamma, beta = film_modulations[layer_index]
                if self._film_scale_only:
                    hidden_features = gamma.unsqueeze(-1) * hidden_features
                else:
                    hidden_features = gamma.unsqueeze(-1) * hidden_features + beta.unsqueeze(-1)
            hidden_features = self.dropout(self.activation(hidden_features))

        return self.conv_out(hidden_features)

    def get_context_halo_radius(self) -> int:
        """Return multi-layer receptive-field halo radius per patch side."""
        return self.num_layers * ((self.kernel_size - 1) // 2)

    def fuse_for_eval(self) -> Self:
        """Return an eval-mode copy with all hidden Conv1d+BatchNorm pairs fused."""
        fused = super().fuse_for_eval()
        fuse_resnet_hidden_in_place(fused)
        return fused

    def _forward_delta_halo(
        self,
        x: torch.Tensor,
        halo_bounds: HaloBounds,
        film_modulations: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Execute residual branch with true-boundary halo convolutions."""
        hidden_features = x
        cur_bounds = halo_bounds
        layer_pairs = zip(self.hidden_convs, self.hidden_bns, strict=True)
        for layer_index, (conv_layer, batch_norm_layer) in enumerate(layer_pairs):
            hidden_features, cur_bounds = apply_halo_conv1d(hidden_features, conv_layer, cur_bounds, self.padding_mode)
            hidden_features = batch_norm_layer(hidden_features)
            if film_modulations is not None:
                gamma, beta = film_modulations[layer_index]
                if self._film_scale_only:
                    hidden_features = gamma.unsqueeze(-1) * hidden_features
                else:
                    hidden_features = gamma.unsqueeze(-1) * hidden_features + beta.unsqueeze(-1)
            hidden_features = self.dropout(self.activation(hidden_features))
        out, _ = apply_halo_conv1d(hidden_features, self.conv_out, cur_bounds, self.padding_mode)
        return out

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
        halo_bounds: HaloBounds | None = None,
    ) -> torch.Tensor:
        """Apply residual or FiLM-scaled shortcut transformation."""
        validate_3d_spectrum_tensor(x)
        stem_in = prepare_energy_stem_input(
            x,
            energy,
            use_energy_input_channels=self.use_energy_input_channels,
            energy_scale_ev=self.energy_scale_ev,
            model_name=type(self).__name__,
            halo_bounds=halo_bounds,
        )
        if self.film_shortcut and not isinstance(cond, dict) and not isinstance(shortcut_cond, dict):
            got_type = type(cond).__name__ if cond is not None else "None"
            raise ValueError(
                f"{type(self).__name__} with film_shortcut=True requires a "
                f"metadata conditioning dictionary 'cond' or 'shortcut_cond', got {got_type}."
            )
        film_modulations = self._get_film_modulations(cond)
        halo = self.get_context_halo_radius()
        if halo_bounds is not None and halo > 0:
            delta = self._forward_delta_halo(stem_in, halo_bounds, film_modulations)
            x_target = crop_center_halo(x, halo)
        else:
            delta = self._forward_delta(stem_in, film_modulations)
            x_target = x
        return self._apply_shortcut(x_target, delta, cond=cond, shortcut_cond=shortcut_cond)


__all__ = ["REQUIRED_RESNET_KEYS", "ResNet1D", "fuse_resnet_hidden_in_place"]
