"""1D ResNet neural network architecture for sequence-to-sequence spectral
transformation.

Transforms a regional spectrum measured on a source tool into the corresponding
spectrum as if measured on a target tool, fulfilling Stage 9 of AGENTS.md.
"""

from typing import Any
import warnings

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
    if missing: raise KeyError(f"Missing required ResNet config key(s): {missing}. "
                                "Please ensure they are defined in config.yaml under 'training.train_config'.")


def _build_hidden_conv_and_norm_layers(
    num_hidden: int,
    resnet_channel: int,
    kernel_size: int,
    padding_mode: str,
    use_batch_norm: bool,
    in_channels: int = 1,
) -> tuple[nn.ModuleList, nn.ModuleList]:
    """Build paired lists of 1D conv layers and BatchNorm/Identity modules.

    Iterates through hidden layers, mapping in_channels to resnet_channel
    at layer 0 and preserving resnet_channel across all subsequent layers.
    """
    
    # CNN layers (1st layer input channel matches 1-channel or 3-channel stem)
    hidden_convs = [build_conv1d_layer(channels = (in_channels if i == 0 else resnet_channel, resnet_channel),
                                       kernel_size = kernel_size,
                                       padding_mode = padding_mode,) 
                    for i in range(num_hidden)]
    hidden_convs = nn.ModuleList(hidden_convs)
    
    # batch norm layers if needed, otherwise just identidy layers
    hidden_bns = [SafeBatchNorm1d(resnet_channel) if use_batch_norm else nn.Identity() for _ in range(num_hidden)]
    hidden_bns = nn.ModuleList(hidden_bns)
    
    return hidden_convs, hidden_bns


def _extract_and_clamp_shortcut_gain(
    shortcut_mods: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Extract scalar shortcut scale gamma_out with smooth non-negative softplus.

    Applies softplus to negative gains to prevent dead-gradient freeze and
    unphysical spectrum inversion if FiLM outputs a negative scale factor.
    """
    gamma_out, _ = shortcut_mods[0]
    if (gamma_out >= 0.0).all():
        return gamma_out

    warnings.warn(
        "Negative shortcut or NaN scaling detected in ResNetScaledShort1D; "
        "applying softplus to gamma_out to prevent dead-gradient freeze.",
        UserWarning,
        stacklevel=3,
    )
    return torch.where(
        gamma_out >= 0.0, gamma_out, torch.nn.functional.softplus(gamma_out)
    )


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
    """

    def __init__(self, n_points_generalized: int, config: dict[str, Any] | None = None) -> None:
        
        super().__init__()
        
        cfg = config if config is not None else {}
        self.n_points_generalized = n_points_generalized

        # validate config and inputs
        _validate_required_resnet_keys(cfg)
        if cfg["kernel_size"] > self.n_points_generalized:
            raise ValueError(
                f"kernel_size ({cfg["kernel_size"]}) cannot be larger than "
                f"n_points_generalized ({self.n_points_generalized})."
            )
        self.energy_scale_ev = validate_positive_finite_float(
            cfg.get("energy_scale_ev", 1000.0), "energy_scale_ev"
        )
        self.num_layers = cfg.get("num_layers", 3)
        self.use_film = cfg["use_film"]
        self.use_energy_input_channels = resolve_optional_bool(
            cfg, "use_energy_input_channels", False
        )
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
        )
        self.conv_out = build_conv1d_layer(
            (cfg["resnet_channel"], 1), cfg["kernel_size"], padding_mode=cfg["padding_mode"]
        )
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(cfg["dropout"]) if cfg["dropout"] > 0.0 else nn.Identity()
        self.film_gen = (FiLMGenerator([cfg["resnet_channel"]] * (self.num_layers - 1), config=cfg)
                         if self.use_film else None)

    def _get_film_modulations(self, cond: dict[str, torch.Tensor] | torch.Tensor | None
                             ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Compute FiLM modulation parameters from metadata condition vector.

        Returns None early if FiLM is disabled, condition is absent, or the
        generator is uninitialized.
        """
        if not self.use_film or cond is None or self.film_gen is None:
            return None
        return self.film_gen(cond)

    def _forward_delta(self, x: torch.Tensor, 
                       film_modulations: list[tuple[torch.Tensor, torch.Tensor]] | None = None,) -> torch.Tensor:
        """Execute the convolutional residual branch Delta(x)."""
        hidden_features = x
        for layer_index, (conv_layer, batch_norm_layer) in enumerate(zip(self.hidden_convs, self.hidden_bns)):
            hidden_features = batch_norm_layer(conv_layer(hidden_features))
            if film_modulations is not None:
                gamma, beta = film_modulations[layer_index]
                hidden_features = (gamma.unsqueeze(-1) * hidden_features + beta.unsqueeze(-1))
            hidden_features = self.dropout(self.activation(hidden_features))

        return self.conv_out(hidden_features)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        energy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply residual transformation: y = x + Delta(x, cond).

        Parameters
        ----------
        x : torch.Tensor
            Input spectral tensor of shape
            (batch_size, 1, n_points_generalized).
        cond : dict[str, torch.Tensor] | torch.Tensor | None, optional
            Optional metadata conditioning features for FiLM modulation.
        energy : torch.Tensor | None, optional
            Optional binding-energy tensor for early coordinate input.

        Returns
        -------
        torch.Tensor
            Transformed spectrum of shape
            (batch_size, 1, n_points_generalized).

        Raises
        ------
        ValueError
            If x is not a 3D tensor of shape
            (batch_size, 1, n_points_generalized).
        """
        validate_3d_spectrum_tensor(x)
        stem_in = prepare_energy_stem_input(
            x,
            energy,
            use_energy_input_channels=self.use_energy_input_channels,
            energy_scale_ev=self.energy_scale_ev,
            model_name=type(self).__name__,
        )
        film_modulations = self._get_film_modulations(cond)
        return x + self._forward_delta(stem_in, film_modulations)

    def get_l2_regularization(self) -> torch.Tensor:
        """Compute the sum of squared weights for conv layers.

        Biases and BatchNorm parameters are intentionally excluded to avoid
        penalizing baseline intensity shifts and scaling factors.

        Returns
        -------
        torch.Tensor
            Scalar tensor representing sum of squared convolutional weights.
        """
        return compute_conv1d_l2_reg(self)


class ResNetScaledShort1D(ResNet1D):
    """Residual 1D CNN with FiLM-scaled shortcut:
    y = gamma_out * x + Delta(x, cond).

    Extends ResNet1D by modulating the shortcut connection with a
    multiplicative gain gamma_out derived via Feature-wise Linear Modulation
    (FiLM). The shortcut gain scales the baseline spectrum x by a
    condition-dependent factor (e.g., tool or flux ratio) while the residual
    branch Delta learns localized spectral shape differences.

    Parameters
    ----------
    n_points_generalized : int
        Number of spectral data points (length of input regional spectrum or
        patch window).
    config : dict[str, Any] | None, optional
        Configuration dictionary. Must have 'use_film': True. Supports all
        standard ResNet1D parameters plus:
        - 'film_internal_layers' (bool): Whether to apply FiLM conditioning to
          internal convolutional layers (default True). When False, internal
          layers learn unconditioned Delta(x), and FiLM is only applied to the
          shortcut.
    """

    def __init__(
        self, n_points_generalized: int, config: dict[str, Any] | None = None
    ) -> None:
        super().__init__(n_points_generalized, config)
        cfg = config or {}
        if not self.use_film:
            raise ValueError(
                "ResNetScaledShort1D requires FiLM conditioning. "
                "Please set 'use_film': True in model config."
            )

        self.film_internal_layers = cfg.get("film_internal_layers", True)
        if not self.film_internal_layers:
            self.film_gen = None

        self.shortcut_film_gen = FiLMGenerator([1], config=cfg)

    def forward(
        self,
        x: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | None = None,
        energy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply scaled-shortcut residual transformation:
        y = gamma_out * x + Delta(x, cond).

        Parameters
        ----------
        x : torch.Tensor
            Input spectral tensor of shape
            (batch_size, 1, n_points_generalized).
        cond : dict[str, torch.Tensor] | torch.Tensor | None, optional
            Metadata conditioning features dictionary.
        shortcut_cond : dict[str, torch.Tensor] | None, optional
            Optional explicit conditioning dictionary for shortcut FiLM.
            If None, defaults to cond with regional energy bounds applied.
        energy : torch.Tensor | None, optional
            Optional binding-energy tensor for early coordinate input.

        Returns
        -------
        torch.Tensor
            Transformed spectrum of shape
            (batch_size, 1, n_points_generalized).

        Raises
        ------
        ValueError
            If x is not a 3D tensor or conditioning is missing.
        """
        validate_3d_spectrum_tensor(x)
        if cond is None or not isinstance(cond, dict):
            got_type = type(cond).__name__ if cond is not None else "None"
            raise ValueError(
                "ResNetScaledShort1D requires a metadata conditioning dictionary "
                f"'cond', got {got_type}."
            )

        if shortcut_cond is not None:
            effective_shortcut_cond = shortcut_cond
        elif "region_energy_bounds" in cond and self.shortcut_film_gen.encode_energy:
            # Regional energy bound is fixed for shortcut FiLM across windows
            effective_shortcut_cond = dict(cond)
            effective_shortcut_cond["energy_bounds"] = cond["region_energy_bounds"]
        else:
            effective_shortcut_cond = cond

        stem_in = prepare_energy_stem_input(
            x,
            energy,
            use_energy_input_channels=self.use_energy_input_channels,
            energy_scale_ev=self.energy_scale_ev,
            model_name=type(self).__name__,
        )
        shortcut_mods = self.shortcut_film_gen(effective_shortcut_cond)
        gamma_out = _extract_and_clamp_shortcut_gain(shortcut_mods)
        film_modulations = self._get_film_modulations(cond)
        delta = self._forward_delta(stem_in, film_modulations)
        return (gamma_out.unsqueeze(-1) * x) + delta


__all__ = ["REQUIRED_RESNET_KEYS", "ResNet1D", "ResNetScaledShort1D"]
