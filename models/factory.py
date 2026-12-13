"""Neural network model factory for 1D spectral transformation architectures."""

from typing import Any
import torch.nn as nn

from models.aspp import ASPP1D
from models.aspp_transformer import ASPPWithTransformer1D
from models.cnn_1homo import ASPP1Homo1D, ResNet1Homo1D, UNet1Homo1D
from models.fpn import FPN1D
from models.homo1d import Homo1D
from models.inception import InceptionTime1D
from models.resnet import ResNet1D
from models.tcn import TCN1D
from models.unet import UNet1D

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "resnet": ResNet1D,
    "resnet_1homo": ResNet1Homo1D,
    "unet": UNet1D,
    "unet_1homo": UNet1Homo1D,
    "aspp": ASPP1D,
    "aspp_1homo": ASPP1Homo1D,
    "inception_time": InceptionTime1D,
    "tcn": TCN1D,
    "fpn": FPN1D,
    "aspp_with_transformer": ASPPWithTransformer1D,
    "1homo": Homo1D,
}
MODEL_CLASS_MAP = MODEL_REGISTRY

NO_SLIDING_WINDOW_MODEL_TYPES: frozenset[str] = frozenset(
    name
    for name, cls in MODEL_REGISTRY.items()
    if not getattr(cls, "supports_sliding_window", True)
)
NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES: frozenset[str] = frozenset(
    name
    for name, cls in MODEL_REGISTRY.items()
    if not getattr(cls, "supports_energy_input_channels", True)
)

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
        Architecture name: 'resnet', 'resnet_1homo', 'unet', 'unet_1homo',
        'aspp', 'aspp_1homo', 'inception_time', 'tcn', 'fpn',
        'aspp_with_transformer', or '1homo'.
    seq_len : int
        Input sequence length in data points (full regional spectrum or
        patch length).
    config : dict[str, Any] | None, optional
        Dictionary of model architecture hyperparameters (e.g., kernel_size,
        resnet_channel, unet_channel, depth, shortcut, use_film).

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
            "'resnet_1homo', 'unet', 'unet_1homo', 'aspp', 'aspp_1homo', "
            "'inception_time', 'tcn', 'fpn', 'aspp_with_transformer', or '1homo'."
        )
    return model_class(seq_len, config=config or {})
