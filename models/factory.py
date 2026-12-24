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
from schemas.model_specs import MODEL_SPECS, validate_model_capabilities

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
    "validate_registered_model_capabilities",
]


def register_model(name: str, model_class: type[nn.Module]) -> None:
    """Register a new spectral model architecture."""
    MODEL_REGISTRY[name.lower()] = model_class


def validate_registered_model_capabilities(
    model_type: str,
    *,
    use_sliding_window: bool = False,
    use_energy_input_channels: bool = False,
) -> type[nn.Module]:
    """Validate architecture lookup and capabilities for registered models."""
    # Delegate built-in architectures to canonical config_io specs.
    norm_type = model_type.lower()
    if norm_type in MODEL_SPECS:
        validate_model_capabilities(
            model_type,
            use_sliding_window=use_sliding_window,
            use_energy_input_channels=use_energy_input_channels,
        )
        return MODEL_REGISTRY[norm_type]

    # Validate dynamically registered architectures against class attributes.
    model_class = MODEL_REGISTRY.get(norm_type)
    if model_class is None:
        valid = ", ".join(repr(k) for k in MODEL_REGISTRY)
        raise ValueError(
            f"Unknown model_type '{model_type}'. Expected one of: {valid}."
        )
    if use_sliding_window and not getattr(
        model_class, "supports_sliding_window", True
    ):
        raise ValueError(
            f"Sliding window mode (use_sliding_window=True) is not supported "
            f"for model_type={model_type!r}. Please set "
            "'use_sliding_window: false'."
        )
    if use_energy_input_channels and not getattr(
        model_class, "supports_energy_input_channels", True
    ):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for model_type={model_type!r}. "
            "Expected use_energy_input_channels=False."
        )
    return model_class


def instantiate_model(
    model_type: str,
    seq_len: int,
    config: dict[str, Any] | None = None,
) -> nn.Module:
    """Instantiate a 1D spectral neural network by architecture name."""
    cfg = config or {}
    model_class = validate_registered_model_capabilities(
        model_type,
        use_energy_input_channels=bool(
            cfg.get("use_energy_input_channels", False)
        ),
    )
    return model_class(seq_len, config=cfg)
