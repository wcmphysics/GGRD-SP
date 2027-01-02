"""Static model registry metadata and architecture capability checks.

Kept free of internal package imports so `schemas/` sits strictly below
`utility/`, `models/`, `denoise/`, and `visualization/` in the import DAG.
"""

from dataclasses import dataclass
from typing import Any

SHARED_BO_SEARCH_KEYS: frozenset[str] = frozenset(
    {
        "learning_rate",
        "l2_weight",
        "batch_size",
        "dropout",
        "use_film",
        "film_shortcut",
        "film_internal_layers",
    }
)
SLIDING_WINDOW_BO_SEARCH_KEYS: frozenset[str] = frozenset({"window_size", "stride"})
INTENSITY_COUPLED_FILM_KEYS: frozenset[str] = frozenset(
    {
        "encode_flux",
        "encode_relative_intensity",
        "encode_chemical_composition",
    }
)

_RESNET_BO_KEYS = frozenset(
    {
        *SHARED_BO_SEARCH_KEYS,
        "kernel_size",
        "resnet_channel",
        "num_layers",
        "shortcut",
    }
)
_UNET_BO_KEYS = frozenset({*SHARED_BO_SEARCH_KEYS, "kernel_size", "unet_channel", "depth", "shortcut"})
_ASPP_BO_KEYS = frozenset(
    {
        *SHARED_BO_SEARCH_KEYS,
        "kernel_size",
        "aspp_backbone_channel",
        "aspp_channel",
        "multi_grid",
        "aspp_rates",
        "shortcut",
    }
)
_ASPP_TRANSFORMER_BO_KEYS = frozenset(
    {
        *_ASPP_BO_KEYS,
        "fov_transformer_layers",
        "energy_transformer_layers",
        "transformer_heads",
        "transformer_feedforward_multiplier",
        "transformer_dropout",
        "use_channel_attention",
        "channel_attention_reduction",
    }
)
_FPN_BO_KEYS = frozenset(
    {
        *SHARED_BO_SEARCH_KEYS,
        "kernel_size",
        "fpn_base_channel",
        "fpn_pyramid_channel",
        "depth",
        "shortcut",
    }
)
_INCEPTION_BO_KEYS = frozenset(
    {
        *SHARED_BO_SEARCH_KEYS,
        "inception_channel",
        "bottleneck_channels",
        "kernel_sizes",
        "num_blocks",
        "modules_per_block",
        "use_bottleneck",
        "shortcut",
    }
)
_TCN_BO_KEYS = frozenset(
    {
        *SHARED_BO_SEARCH_KEYS,
        "kernel_size",
        "tcn_channel",
        "dilations",
        "shortcut",
    }
)
_HOMO1D_BO_KEYS = frozenset(
    {
        "learning_rate",
        "l2_weight",
        "batch_size",
        "use_film",
        "energy_curve_mode",
        "shift_polynomial_degree",
        "gain_polynomial_degree",
        "energy_mlp_hidden_dim",
        "max_shift_ev",
        "resolution_kernel_points",
        "resolution_span_ev",
        "use_inelastic_tail",
        "micro_refinement_type",
        "micro_refinement_channels",
        "micro_refinement_layers",
        "micro_refinement_depth",
        "micro_refinement_kernel_size",
    }
)
_MLP_BO_KEYS = frozenset(
    {
        *SHARED_BO_SEARCH_KEYS,
        "mlp_hidden_dim",
        "mlp_num_layers",
        "shortcut",
    }
)
_BASIS_MLP_BO_KEYS = frozenset({*_MLP_BO_KEYS, "basis_modes"})


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata, capabilities, and BO keys for a model architecture."""

    config_file: str
    supports_sliding_window: bool = True
    supports_energy_input_channels: bool = True
    is_1homo: bool = False
    uses_conv_batch_norm_flag: bool = True
    requires_fixed_input_length: bool = False
    bo_search_keys: frozenset[str] = frozenset()


MODEL_SPECS: dict[str, ModelSpec] = {
    "resnet": ModelSpec("resnet.yaml", bo_search_keys=_RESNET_BO_KEYS),
    "resnet_1homo": ModelSpec(
        "resnet_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
        bo_search_keys=_RESNET_BO_KEYS,
    ),
    "unet": ModelSpec("unet.yaml", bo_search_keys=_UNET_BO_KEYS),
    "unet_1homo": ModelSpec(
        "unet_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
        bo_search_keys=_UNET_BO_KEYS,
    ),
    "aspp": ModelSpec("aspp.yaml", bo_search_keys=_ASPP_BO_KEYS),
    "aspp_1homo": ModelSpec(
        "aspp_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
        bo_search_keys=_ASPP_BO_KEYS,
    ),
    "inception_time": ModelSpec(
        "inception_time.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
        bo_search_keys=_INCEPTION_BO_KEYS,
    ),
    "tcn": ModelSpec(
        "tcn.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
        bo_search_keys=_TCN_BO_KEYS,
    ),
    "fpn": ModelSpec(
        "fpn.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
        bo_search_keys=_FPN_BO_KEYS,
    ),
    "aspp_with_transformer": ModelSpec(
        "aspp_with_transformer.yaml",
        supports_sliding_window=False,
        bo_search_keys=_ASPP_TRANSFORMER_BO_KEYS,
    ),
    "1homo": ModelSpec(
        "1homo.yaml",
        supports_sliding_window=False,
        supports_energy_input_channels=False,
        is_1homo=True,
        uses_conv_batch_norm_flag=False,
        bo_search_keys=_HOMO1D_BO_KEYS,
    ),
    "mlp": ModelSpec(
        "mlp.yaml",
        requires_fixed_input_length=True,
        bo_search_keys=_MLP_BO_KEYS,
    ),
    "mlp_1homo": ModelSpec(
        "mlp_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
        requires_fixed_input_length=True,
        bo_search_keys=_MLP_BO_KEYS,
    ),
    "basis_mlp": ModelSpec(
        "basis_mlp.yaml",
        supports_energy_input_channels=False,
        bo_search_keys=_BASIS_MLP_BO_KEYS,
    ),
    "basis_mlp_1homo": ModelSpec(
        "basis_mlp_1homo.yaml",
        supports_energy_input_channels=False,
        is_1homo=True,
        bo_search_keys=_BASIS_MLP_BO_KEYS,
    ),
}

MODEL_CONFIG_MAP: dict[str, str] = {name: spec.config_file for name, spec in MODEL_SPECS.items()}
NO_SLIDING_WINDOW_MODEL_TYPES: frozenset[str] = frozenset(
    name for name, spec in MODEL_SPECS.items() if not spec.supports_sliding_window
)
NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES: frozenset[str] = frozenset(
    name for name, spec in MODEL_SPECS.items() if not spec.supports_energy_input_channels
)
ONE_HOMO_MODEL_TYPES: frozenset[str] = frozenset(name for name, spec in MODEL_SPECS.items() if spec.is_1homo)
CNN_1HOMO_MODEL_TYPES: frozenset[str] = frozenset(
    name for name, spec in MODEL_SPECS.items() if spec.is_1homo and spec.uses_conv_batch_norm_flag
)
FIXED_LENGTH_MODEL_TYPES: frozenset[str] = frozenset(
    name for name, spec in MODEL_SPECS.items() if spec.requires_fixed_input_length
)


def any_region_flag_enabled(region_configs: Any, key: str) -> bool:
    """Return True if any per-region override dict sets key to True."""
    if not isinstance(region_configs, dict):
        return False
    return any(isinstance(rc, dict) and rc.get(key) is True for rc in region_configs.values())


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
        raise ValueError(f"Unknown global.model_type {model_type!r}. Expected one of: {valid}.")
    if use_sliding_window and norm_type in NO_SLIDING_WINDOW_MODEL_TYPES:
        raise ValueError(
            f"Sliding window mode (use_sliding_window=True) is not supported "
            f"for model_type={model_type!r}. Multi-field-of-view "
            "architectures process full regional spectra directly. "
            "Please set 'global.use_sliding_window: false'."
        )
    if use_energy_input_channels and norm_type in NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES:
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for model_type={model_type!r}. "
            "Expected use_energy_input_channels=False."
        )


def compute_effective_sliding_window(
    global_use_sliding_window: bool,
    dataset_sec: dict[str, Any] | None = None,
    training_sec: dict[str, Any] | None = None,
) -> bool:
    """Return True when global, stage, or per-region config enables sliding window."""
    dataset = dataset_sec if isinstance(dataset_sec, dict) else {}
    training = training_sec if isinstance(training_sec, dict) else {}
    return bool(
        global_use_sliding_window
        or dataset.get("use_sliding_window")
        or any_region_flag_enabled(dataset.get("region_configs"), "use_sliding_window")
        or any_region_flag_enabled(training.get("region_configs"), "use_sliding_window")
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

    effective_sw = compute_effective_sliding_window(global_use_sliding_window, dataset, training)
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
