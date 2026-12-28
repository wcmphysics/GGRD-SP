"""Strictly 1-homogeneous CNN architectures for cross-tool XPS transfer.

Provides ``ResNet1Homo1D``, ``UNet1Homo1D``, and ``ASPP1Homo1D``, which enforce
positive 1-homogeneity ``f(c * x) == c * f(x)`` for all ``c > 0`` by:
1. Disabling all ``Conv1d`` biases (``bias=False``).
2. Strictly rejecting ``use_batch_norm=True``.
3. Using multiplicative (scale-only) inter-layer FiLM (ignoring beta).
4. Strictly rejecting ``use_energy_input_channels=True``.
5. Strictly rejecting intensity-coupled FiLM encodings (``encode_flux``,
   ``encode_relative_intensity``, and ``encode_chemical_composition``) when
   ``use_film=True``.
"""

from typing import Any

from models.aspp import ASPP1D
from models.layers import resolve_optional_bool
from models.resnet import ResNet1D
from models.unet import UNet1D
from schemas.model_specs import CNN_1HOMO_MODEL_TYPES


def _validate_cnn_1homo_config(
    cfg: dict[str, Any],
    model_label: str,
) -> None:
    """Validate strict 1-homogeneity constraints on CNN configuration."""
    if resolve_optional_bool(cfg, "use_energy_input_channels", False):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for {model_label}; expected use_energy_input_channels=False."
        )
    if bool(cfg.get("use_batch_norm", False)):
        raise ValueError(
            f"Batch normalization (use_batch_norm=True) is forbidden for "
            f"{model_label} because it breaks strict 1-homogeneity; expected "
            "use_batch_norm=False."
        )
    if bool(cfg.get("use_film", False)):
        forbidden = [
            key
            for key in (
                "encode_relative_intensity",
                "encode_flux",
                "encode_chemical_composition",
            )
            if bool(cfg.get(key, False))
        ]
        if forbidden:
            raise ValueError(
                f"{model_label} forbids intensity-coupled FiLM features "
                f"{forbidden} when use_film=True because they break "
                "1-homogeneity. Set encode_relative_intensity=False, "
                "encode_flux=False, and encode_chemical_composition=False."
            )


class ResNet1Homo1D(ResNet1D):
    """Strictly 1-homogeneous 1D ResNet without biases, BatchNorm, or shift."""

    supports_energy_input_channels = False
    _conv_bias = False
    _film_scale_only = True

    def __init__(
        self,
        n_points_generalized: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = dict(config) if config is not None else {}
        _validate_cnn_1homo_config(cfg, "ResNet1Homo1D ('resnet_1homo')")
        super().__init__(n_points_generalized, config=cfg)


class UNet1Homo1D(UNet1D):
    """Strictly 1-homogeneous 1D U-Net without biases, BatchNorm, or shift."""

    supports_energy_input_channels = False
    _conv_bias = False
    _film_scale_only = True

    def __init__(
        self,
        n_points: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = dict(config) if config is not None else {}
        _validate_cnn_1homo_config(cfg, "UNet1Homo1D ('unet_1homo')")
        cfg["use_batch_norm"] = False
        super().__init__(n_points, config=cfg)


class ASPP1Homo1D(ASPP1D):
    """Strictly 1-homogeneous 1D ASPP without biases, BatchNorm, or shift."""

    supports_energy_input_channels = False
    _conv_bias = False
    _film_scale_only = True

    def __init__(
        self,
        n_points: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = dict(config) if config is not None else {}
        _validate_cnn_1homo_config(cfg, "ASPP1Homo1D ('aspp_1homo')")
        cfg["use_batch_norm"] = False
        super().__init__(n_points, config=cfg)


__all__ = [
    "ASPP1Homo1D",
    "CNN_1HOMO_MODEL_TYPES",
    "ResNet1Homo1D",
    "UNet1Homo1D",
]
