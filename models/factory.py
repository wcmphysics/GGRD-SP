"""Neural network model factory for 1D spectral transformation architectures."""

from typing import Any
import torch.nn as nn

from models.aspp import ASPP1D
from models.aspp_transformer import ASPPWithTransformer1D
from models.fpn import FPN1D
from models.inception import InceptionTime1D
from models.resnet import ResNet1D, ResNetScaledShort1D
from models.tcn import TCN1D
from models.unet import ConventionalUNet1D, ResidualUNet1D

NO_SLIDING_WINDOW_MODEL_TYPES: frozenset[str] = frozenset(
    {"inception_time", "tcn", "fpn", "aspp_with_transformer"}
)
NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES: frozenset[str] = frozenset(
    {"inception_time", "tcn", "fpn"}
)

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "resnet": ResNet1D,
    "resnet_scaled_short": ResNetScaledShort1D,
    "residual_unet": ResidualUNet1D,
    "unet": ConventionalUNet1D,
    "aspp": ASPP1D,
    "inception_time": InceptionTime1D,
    "tcn": TCN1D,
    "fpn": FPN1D,
    "aspp_with_transformer": ASPPWithTransformer1D,
}
MODEL_CLASS_MAP = MODEL_REGISTRY

__all__ = [
    "MODEL_CLASS_MAP",
    "MODEL_REGISTRY",
    "NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES",
    "NO_SLIDING_WINDOW_MODEL_TYPES",
    "instantiate_model",
    "register_model",
]


def register_model(name: str, model_class: type[nn.Module]) -> None:
    """Register a new spectral model architecture."""
    MODEL_REGISTRY[name.lower()] = model_class


def instantiate_model(
    model_type: str,
    seq_len: int,
    config: dict[str, Any] | None = None,
) -> nn.Module:
    """Instantiate a 1D spectral neural network by architecture name and
    sequence length.

    Parameters
    ----------
    model_type : str
        Architecture name: 'resnet', 'resnet_scaled_short', 'residual_unet',
        'unet', 'aspp', 'inception_time', 'tcn', 'fpn', or
        'aspp_with_transformer'.
    seq_len : int
        Input sequence length in data points (full regional spectrum or
        patch length).
    config : dict[str, Any] | None, optional
        Dictionary of model architecture hyperparameters (e.g., kernel_size,
        resnet_channel, residual_unet_channel, unet_channel, depth, use_film).

    Returns
    -------
    nn.Module
        Instantiated PyTorch neural network module ready for training.
    """
    normalized_type = model_type.lower()
    if normalized_type in NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES and bool(
        (config or {}).get("use_energy_input_channels", False)
    ):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for model_type={model_type!r}. "
            "Expected use_energy_input_channels=False."
        )
    model_class = MODEL_REGISTRY.get(normalized_type)
    if model_class is None:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Choose 'resnet', "
            "'resnet_scaled_short', 'residual_unet', 'unet', 'aspp', "
            "'inception_time', 'tcn', 'fpn', or 'aspp_with_transformer'."
        )
    return model_class(seq_len, config=config or {})
