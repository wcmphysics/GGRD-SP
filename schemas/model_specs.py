"""Static model registry metadata and architecture capability checks.

Kept free of internal package imports so `schemas/` sits strictly below
`utility/`, `models/`, `denoise/`, and `visualization/` in the import DAG.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata and capability flags for a registered architecture."""

    config_file: str
    supports_sliding_window: bool = True
    supports_energy_input_channels: bool = True
    is_1homo: bool = False
    uses_conv_batch_norm_flag: bool = True


MODEL_SPECS: dict[str, ModelSpec] = {
    "resnet": ModelSpec("resnet.yaml"),
    "resnet_1homo": ModelSpec(
        "resnet_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
    ),
    "unet": ModelSpec("unet.yaml"),
    "unet_1homo": ModelSpec(
        "unet_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
    ),
    "aspp": ModelSpec("aspp.yaml"),
    "aspp_1homo": ModelSpec(
        "aspp_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
    ),
    "inception_time": ModelSpec(
        "inception_time.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
    ),
    "tcn": ModelSpec(
        "tcn.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
    ),
    "fpn": ModelSpec(
        "fpn.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
    ),
    "aspp_with_transformer": ModelSpec(
        "aspp_with_transformer.yaml",
        supports_sliding_window=False,
    ),
    "1homo": ModelSpec(
        "1homo.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
        is_1homo=True,
        uses_conv_batch_norm_flag=False,
    ),
}

MODEL_CONFIG_MAP: dict[str, str] = {
    name: spec.config_file for name, spec in MODEL_SPECS.items()
}
NO_SLIDING_WINDOW_MODEL_TYPES: frozenset[str] = frozenset(
    name for name, spec in MODEL_SPECS.items() if not spec.supports_sliding_window
)
NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES: frozenset[str] = frozenset(
    name
    for name, spec in MODEL_SPECS.items()
    if not spec.supports_energy_input_channels
)
ONE_HOMO_MODEL_TYPES: frozenset[str] = frozenset(
    name for name, spec in MODEL_SPECS.items() if spec.is_1homo
)
CNN_1HOMO_MODEL_TYPES: frozenset[str] = frozenset(
    name
    for name, spec in MODEL_SPECS.items()
    if spec.is_1homo and spec.uses_conv_batch_norm_flag
)


def any_region_flag_enabled(region_configs: Any, key: str) -> bool:
    """Return True if any per-region override dict sets key to True."""
    if not isinstance(region_configs, dict):
        return False
    return any(
        isinstance(rc, dict) and rc.get(key) is True
        for rc in region_configs.values()
    )


def validate_model_capabilities(
    model_type: str,
    *,
    use_sliding_window: bool = False,
    use_energy_input_channels: bool = False,
) -> None:
    """Validate model_type membership and architecture capability flags."""
    norm_type = model_type.lower()
    if norm_type not in MODEL_SPECS:
        valid = ", ".join(repr(k) for k in MODEL_SPECS)
        raise ValueError(
            f"Unknown global.model_type {model_type!r}. "
            f"Expected one of: {valid}."
        )
    if use_sliding_window and norm_type in NO_SLIDING_WINDOW_MODEL_TYPES:
        raise ValueError(
            f"Sliding window mode (use_sliding_window=True) is not supported "
            f"for model_type={model_type!r}. Multi-field-of-view "
            "architectures process full regional spectra directly. "
            "Please set 'global.use_sliding_window: false'."
        )
    if (
        use_energy_input_channels
        and norm_type in NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES
    ):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for model_type={model_type!r}. "
            "Expected use_energy_input_channels=False."
        )


def validate_effective_pipeline_capabilities(
    model_type: str,
    *,
    global_use_sliding_window: bool,
    global_use_energy_input_channels: bool,
    dataset_sec: dict[str, Any] | None = None,
    training_sec: dict[str, Any] | None = None,
) -> None:
    """Validate effective capability flags across global and stage configs."""
    dataset = dataset_sec if isinstance(dataset_sec, dict) else {}
    training = training_sec if isinstance(training_sec, dict) else {}
    train_sub = training.get("train_config")
    train_subcfg = train_sub if isinstance(train_sub, dict) else {}
    train_reg_cfgs = training.get("region_configs")
    dataset_reg_cfgs = dataset.get("region_configs")

    effective_sw = bool(
        global_use_sliding_window
        or dataset.get("use_sliding_window")
        or any_region_flag_enabled(dataset_reg_cfgs, "use_sliding_window")
        or any_region_flag_enabled(train_reg_cfgs, "use_sliding_window")
    )
    effective_energy_ch = bool(
        global_use_energy_input_channels
        or training.get("use_energy_input_channels")
        or train_subcfg.get("use_energy_input_channels")
        or any_region_flag_enabled(train_reg_cfgs, "use_energy_input_channels")
    )
    validate_model_capabilities(
        model_type,
        use_sliding_window=effective_sw,
        use_energy_input_channels=effective_energy_ch,
    )
