"""Dataset, loss, FiLM, BO, training, and Stage 9B schemas (Stages 7-10)."""

import math
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.common import validate_strict_optional_seed
from schemas.data import SplittingConfig
from schemas.reporting import MetricsReportConfig


class DatasetConfig(BaseModel):
    """Dataset assembly and sliding window patch slicing options."""

    window_size_ev: float = Field(6.0, gt=0.0)
    sliding_stride_ev: float = Field(2.0, gt=0.0)
    unified_window_size_ev: float = Field(6.0, gt=0.0)
    unified_window_stride_ev: float = Field(2.0, gt=0.0)
    region_configs: dict[str, Any] = Field(default_factory=dict)
    source_tool: str | None = None
    target_tool: str | None = None
    use_sliding_window: bool | None = None
    regions: list[str] | None = None
    unified_model: bool | None = None
    model_config = ConfigDict(extra="allow")


class CostConfig(BaseModel):
    """Multi-component spectral transfer loss function weights."""

    w_mse: float = Field(1.0, ge=0.0)
    w_shape: float = Field(0.0, ge=0.0)
    w_gradient: float = Field(0.0, ge=0.0)
    l2_weight: float = Field(1e-6, ge=0.0)
    film_l2_weight: float = Field(1e-5, ge=0.0)
    normalized_by_target_max: bool = True
    balance_sliding_window_loss: bool = True
    model_config = ConfigDict(extra="allow")

    @field_validator("film_l2_weight", mode="before")
    @classmethod
    def validate_film_l2_weight(cls, val: Any) -> float:
        """Reject booleans, non-numeric, non-finite, and negative weights."""
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"cost.film_l2_weight must be a finite float >= 0, got {val!r}."
            )
        weight = float(val)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"cost.film_l2_weight must be a finite float >= 0, got {val!r}."
            )
        return weight


class FiLMConfig(BaseModel):
    """Feature-wise Linear Modulation conditioning parameters."""

    encode_die: bool = True
    encode_die_position: bool = True
    encode_tool: bool = True
    encode_flux: bool = True
    encode_time: bool = True
    encode_t7_elapsed_time: bool = False
    encode_energy: bool = True
    encode_region: bool = True
    encode_relative_intensity: bool = True
    encode_elements: bool = True
    encode_peak_positions: bool = False
    encode_chemical_composition: bool = False
    encode_thickness: bool = False
    encode_temperature: bool = False
    die_position_scale_mm: float = Field(150.0, gt=0.0)
    die_z_offset_mm: float = 0.0
    die_z_scale_mm: float = Field(1.0, gt=0.0)
    thickness_scale_nm: float = Field(10.0, gt=0.0)
    temperature_offset_c: float = 400.0
    temperature_scale_c: float = Field(1000.0, gt=0.0)
    t7_elapsed_time_scale_hours: float = Field(24.0, gt=0.0)
    energy_scale_ev: float = Field(1000.0, gt=0.0)
    energy_span_scale_ev: float = Field(10.0, gt=0.0)
    peak_shift_scale_ev: float = Field(1.0, gt=0.0)
    hidden_dim: int = Field(32, gt=0)
    num_hidden_layers: int = Field(2, ge=1)
    relative_learning_rate: float = Field(0.1, gt=0.0)
    model_config = ConfigDict(extra="allow")

    @field_validator("num_hidden_layers", mode="before")
    @classmethod
    def validate_num_hidden_layers(cls, val: Any) -> int:
        """Reject booleans and non-integers for FiLM MLP depth."""
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(
                f"film.num_hidden_layers must be an integer >= 1, got {val!r}."
            )
        return val

    @field_validator(
        "die_position_scale_mm",
        "die_z_scale_mm",
        "t7_elapsed_time_scale_hours",
        "energy_span_scale_ev",
        "peak_shift_scale_ev",
        mode="before",
    )
    @classmethod
    def validate_die_position_scales(cls, val: Any, info: Any) -> float:
        """Reject booleans, non-numeric, and non-finite wafer scale values."""
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"film.{info.field_name} must be a finite float > 0, "
                f"got {val!r}."
            )
        scale = float(val)
        if not math.isfinite(scale):
            raise ValueError(
                f"film.{info.field_name} must be a finite float > 0, "
                f"got {val!r}."
            )
        return scale

    @field_validator("die_z_offset_mm", mode="before")
    @classmethod
    def validate_die_z_offset_mm(cls, val: Any) -> float:
        """Reject booleans, non-numeric, and non-finite die_z offset values."""
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"film.die_z_offset_mm must be a finite float, got {val!r}."
            )
        offset = float(val)
        if not math.isfinite(offset):
            raise ValueError(
                f"film.die_z_offset_mm must be a finite float, got {val!r}."
            )
        return offset


def _ensure_non_empty_unique(name: str, values: Any) -> list[Any]:
    """Require a non-empty list without duplicate entries."""
    if not isinstance(values, list):
        raise ValueError(
            f"search_space['{name}'] must be a list, got {values!r}."
        )
    if not values:
        raise ValueError(f"search_space['{name}'] must not be empty.")
    seen: list[Any] = []
    for item in values:
        if item in seen:
            raise ValueError(
                f"search_space['{name}'] contains duplicate value {item!r}."
            )
        seen.append(item)
    return values


def _is_strict_int(val: Any) -> bool:
    """Return True if val is an int and not a bool."""
    return isinstance(val, int) and not isinstance(val, bool)


def _format_int_bounds_desc(
    min_value: int, max_value: int | None, odd_only: bool
) -> str:
    """Format expected integer range description for validation errors."""
    if odd_only:
        return f"odd integers >= {min_value}"
    if max_value is not None:
        return f"integers in [{min_value}, {max_value}]"
    return f"integers >= {min_value}"


def _is_valid_int_item(
    item: Any, min_value: int, max_value: int | None, odd_only: bool
) -> bool:
    """Return True if candidate satisfies strict integer bounds and parity."""
    if not _is_strict_int(item) or item < min_value:
        return False
    if max_value is not None and item > max_value:
        return False
    return not (odd_only and item % 2 == 0)


def _validate_int_candidates(
    name: str,
    val: Any,
    *,
    min_value: int = 1,
    max_value: int | None = None,
    odd_only: bool = False,
) -> list[int] | None:
    """Validate strict integer search-space candidate lists."""
    if val is None:
        return None
    items = _ensure_non_empty_unique(name, val)
    for item in items:
        if not _is_valid_int_item(item, min_value, max_value, odd_only):
            desc = _format_int_bounds_desc(min_value, max_value, odd_only)
            raise ValueError(
                f"search_space['{name}'] requires {desc}, got {val!r}."
            )
    return items


def _is_valid_float_item(
    item: Any, min_value: float, max_value: float | None, strict_min: bool
) -> bool:
    """Return True if candidate is a finite non-bool float within bounds."""
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        return False
    fv = float(item)
    above_min = fv > min_value if strict_min else fv >= min_value
    return (
        math.isfinite(fv)
        and above_min
        and (max_value is None or fv <= max_value)
    )


def _validate_float_candidates(
    name: str,
    val: Any,
    *,
    min_value: float = 0.0,
    max_value: float | None = None,
    strict_min: bool = False,
) -> list[float] | None:
    """Validate finite float search-space candidate lists."""
    if val is None:
        return None
    items = _ensure_non_empty_unique(name, val)
    for item in items:
        if not _is_valid_float_item(item, min_value, max_value, strict_min):
            raise ValueError(
                f"search_space['{name}'] contains invalid float: {val!r}."
            )
    return [float(item) for item in items]


def _is_valid_int_sequence(
    seq: Any, *, odd_only: bool, exact_len: int | None
) -> bool:
    """Return True if seq is a non-empty list of valid strict positive ints."""
    if not isinstance(seq, list) or not seq:
        return False
    if exact_len is not None and len(seq) != exact_len:
        return False
    return all(_is_valid_int_item(n, 1, None, odd_only) for n in seq)


def _validate_nested_int_candidates(
    name: str,
    val: Any,
    *,
    odd_only: bool = False,
    exact_len: int | None = None,
) -> list[list[int]] | None:
    """Validate list-of-lists integer search-space candidates."""
    if val is None:
        return None
    seqs = _ensure_non_empty_unique(name, val)
    for seq in seqs:
        if not _is_valid_int_sequence(
            seq, odd_only=odd_only, exact_len=exact_len
        ):
            raise ValueError(
                f"search_space['{name}'] has invalid sequence entry: {val!r}."
            )
    return seqs


_POS_INT_SEARCH_FIELDS = (
    "batch_size",
    "stride",
    "depth",
    "resnet_channel",
    "unet_channel",
    "aspp_backbone_channel",
    "aspp_channel",
    "fpn_base_channel",
    "fpn_pyramid_channel",
    "inception_channel",
    "bottleneck_channels",
    "num_blocks",
    "modules_per_block",
    "tcn_channel",
    "fov_transformer_layers",
    "energy_transformer_layers",
    "transformer_heads",
    "transformer_feedforward_multiplier",
    "channel_attention_reduction",
    "energy_mlp_hidden_dim",
    "micro_refinement_channels",
    "micro_refinement_depth",
    "mlp_hidden_dim",
    "basis_modes",
)

_BOOL_SEARCH_FIELDS = (
    "shortcut",
    "film_shortcut",
    "use_film",
    "film_internal_layers",
    "use_bottleneck",
    "use_channel_attention",
    "use_inelastic_tail",
)


class BayesianSearchSpaceConfig(BaseModel):
    """Per-parameter candidate lists for Bayesian optimization."""

    learning_rate: list[float] | None = None
    l2_weight: list[float] | None = None
    batch_size: list[int] | None = None
    dropout: list[float] | None = None
    use_film: list[bool] | None = None
    window_size: list[int] | None = None
    stride: list[int] | None = None
    shortcut: list[bool] | None = None
    film_shortcut: list[bool] | None = None
    kernel_size: list[int] | None = None
    kernel_sizes: list[list[int]] | None = None
    depth: list[int] | None = None
    num_layers: list[int] | None = None
    resnet_channel: list[int] | None = None
    film_internal_layers: list[bool] | None = None
    unet_channel: list[int] | None = None
    aspp_backbone_channel: list[int] | None = None
    aspp_channel: list[int] | None = None
    multi_grid: list[list[int]] | None = None
    aspp_rates: list[list[int]] | None = None
    fpn_base_channel: list[int] | None = None
    fpn_pyramid_channel: list[int] | None = None
    inception_channel: list[int] | None = None
    bottleneck_channels: list[int] | None = None
    num_blocks: list[int] | None = None
    modules_per_block: list[int] | None = None
    use_bottleneck: list[bool] | None = None
    tcn_channel: list[int] | None = None
    dilations: list[list[int]] | None = None
    fov_transformer_layers: list[int] | None = None
    energy_transformer_layers: list[int] | None = None
    transformer_heads: list[int] | None = None
    transformer_feedforward_multiplier: list[int] | None = None
    transformer_dropout: list[float] | None = None
    use_channel_attention: list[bool] | None = None
    channel_attention_reduction: list[int] | None = None
    energy_curve_mode: list[Literal["chebyshev", "mlp"]] | None = None
    shift_polynomial_degree: list[int] | None = None
    gain_polynomial_degree: list[int] | None = None
    energy_mlp_hidden_dim: list[int] | None = None
    max_shift_ev: list[float] | None = None
    resolution_kernel_points: list[int] | None = None
    resolution_span_ev: list[float] | None = None
    use_inelastic_tail: list[bool] | None = None
    micro_refinement_type: list[Literal["none", "cnn", "unet"]] | None = None
    micro_refinement_channels: list[int] | None = None
    micro_refinement_layers: list[int] | None = None
    micro_refinement_depth: list[int] | None = None
    micro_refinement_kernel_size: list[int] | None = None
    mlp_hidden_dim: list[int] | None = None
    mlp_num_layers: list[int] | None = None
    basis_modes: list[int] | None = None
    model_config = ConfigDict(extra="forbid")

    @field_validator(*_POS_INT_SEARCH_FIELDS, mode="before")
    @classmethod
    def validate_positive_int_lists(
        cls, val: Any, info: Any
    ) -> list[int] | None:
        """Ensure positive integer candidate lists (>= 1)."""
        return _validate_int_candidates(info.field_name, val, min_value=1)

    @field_validator(
        "window_size",
        "num_layers",
        "micro_refinement_layers",
        "mlp_num_layers",
        mode="before",
    )
    @classmethod
    def validate_bounded_min_int_lists(
        cls, val: Any, info: Any
    ) -> list[int] | None:
        """Ensure window_size (>= 3) and layer counts (>= 2)."""
        min_v = 3 if info.field_name == "window_size" else 2
        return _validate_int_candidates(info.field_name, val, min_value=min_v)

    @field_validator(
        "shift_polynomial_degree", "gain_polynomial_degree", mode="before"
    )
    @classmethod
    def validate_polynomial_degree_lists(
        cls, val: Any, info: Any
    ) -> list[int] | None:
        """Ensure polynomial degree candidates fall within [0, max_deg]."""
        max_deg = 8 if info.field_name == "shift_polynomial_degree" else 12
        return _validate_int_candidates(
            info.field_name, val, min_value=0, max_value=max_deg
        )

    @field_validator(
        "kernel_size",
        "resolution_kernel_points",
        "micro_refinement_kernel_size",
        mode="before",
    )
    @classmethod
    def validate_odd_kernel_lists(
        cls, val: Any, info: Any
    ) -> list[int] | None:
        """Ensure kernel/stencil point candidates are positive odd integers."""
        min_odd = 1 if info.field_name == "kernel_size" else 3
        return _validate_int_candidates(
            info.field_name, val, min_value=min_odd, odd_only=True
        )

    @field_validator(
        "learning_rate", "max_shift_ev", "resolution_span_ev", mode="before"
    )
    @classmethod
    def validate_positive_float_lists(
        cls, val: Any, info: Any
    ) -> list[float] | None:
        """Ensure strictly positive finite float candidates."""
        return _validate_float_candidates(
            info.field_name, val, min_value=0.0, strict_min=True
        )

    @field_validator(
        "l2_weight", "dropout", "transformer_dropout", mode="before"
    )
    @classmethod
    def validate_nonneg_float_lists(
        cls, val: Any, info: Any
    ) -> list[float] | None:
        """Ensure non-negative float candidates (bounded <= 1.0 for dropout)."""
        max_v = None if info.field_name == "l2_weight" else 1.0
        return _validate_float_candidates(
            info.field_name, val, min_value=0.0, max_value=max_v
        )

    @field_validator(*_BOOL_SEARCH_FIELDS, mode="before")
    @classmethod
    def validate_bool_choice_lists(
        cls, val: Any, info: Any
    ) -> list[bool] | None:
        """Ensure boolean candidate lists contain strict non-duplicate bools."""
        if val is None:
            return None
        items = _ensure_non_empty_unique(info.field_name, val)
        if not all(isinstance(x, bool) for x in items):
            raise ValueError(
                f"search_space['{info.field_name}'] requires booleans, "
                f"got {val!r}."
            )
        return items

    @field_validator("energy_curve_mode", "micro_refinement_type")
    @classmethod
    def validate_enum_choice_lists(
        cls, val: list[Any] | None, info: Any
    ) -> list[Any] | None:
        """Ensure enum candidate lists are non-empty and unique."""
        return (
            None
            if val is None
            else _ensure_non_empty_unique(info.field_name, val)
        )

    @field_validator(
        "kernel_sizes", "multi_grid", "dilations", "aspp_rates", mode="before"
    )
    @classmethod
    def validate_nested_int_lists(
        cls, val: Any, info: Any
    ) -> list[list[int]] | None:
        """Ensure nested sequence candidates have valid lengths and parity."""
        return _validate_nested_int_candidates(
            info.field_name,
            val,
            odd_only=(info.field_name == "kernel_sizes"),
            exact_len=(3 if info.field_name == "aspp_rates" else None),
        )


class BayesianOptConfig(BaseModel):
    """Ax Bayesian optimization trial budget, logging, and search space."""

    use_bayesian_opt: bool = False
    num_trials: int = Field(5, gt=0)
    max_attempts: int | None = Field(None, gt=0)
    epochs_per_trial: int = Field(15, gt=0)
    early_stopping_patience: int | None = Field(None, ge=1)
    seed: int | None = Field(None, ge=0)
    verbose: bool = True
    output_directory: str = "output"
    search_space: BayesianSearchSpaceConfig = Field(
        default_factory=BayesianSearchSpaceConfig
    )
    model_config = ConfigDict(extra="allow")

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any) -> int | None:
        """Reject booleans and non-integers when seed is set."""
        return validate_strict_optional_seed(val, "bayesian_opt.seed")


class TrainConfig(BaseModel):
    """Deep neural network training hyperparameters."""

    epochs: int = Field(100, gt=0)
    batch_size: int = Field(16, gt=0)
    sw_patch_cache_max_mb: float = Field(512.0, gt=0.0)
    learning_rate: float = Field(0.0001, gt=0.0)
    min_learning_rate: float = Field(1e-6, gt=0.0)
    depth: int = Field(3, gt=0)
    kernel_size: int = Field(9, gt=0)
    use_learning_rate_scheduler: bool = True
    learning_rate_reduce_factor: float = Field(0.9, gt=0.0, lt=1.0)
    learning_rate_scheduler_patience: int = Field(10, ge=1)
    early_stopping_patience: int = Field(20, ge=1)
    verbose: bool = True
    resnet_channel: int = Field(32, gt=0)
    unet_channel: int = Field(16, gt=0)
    shortcut: bool = True
    film_shortcut: bool = False
    use_film: bool = False
    aspp_backbone_channel: int = Field(32, gt=0)
    aspp_channel: int = Field(32, gt=0)
    multi_grid: list[int] = Field(default_factory=lambda: [1, 2, 4])
    aspp_rates: list[int] = Field(default_factory=lambda: [2, 4, 6])
    activation: str = "relu"
    dropout: float = Field(0.0, ge=0.0, le=1.0)
    use_batch_norm: bool = True
    padding_mode: str = "reflect"
    energy_scale_ev: float = Field(1000.0, gt=0.0)
    num_layers: int = Field(3, ge=2)
    film_internal_layers: bool = True
    inception_channel: int = Field(16, gt=0)
    bottleneck_channels: int = Field(16, gt=0)
    kernel_sizes: list[int] = Field(default_factory=lambda: [3, 7, 15, 31])
    num_blocks: int = Field(3, gt=0)
    modules_per_block: int = Field(2, gt=0)
    use_bottleneck: bool = True
    tcn_channel: int = Field(32, gt=0)
    dilations: list[int] = Field(default_factory=lambda: [1, 2, 4, 8, 16])
    fpn_base_channel: int = Field(16, gt=0)
    fpn_pyramid_channel: int = Field(32, gt=0)
    fov_transformer_layers: int = Field(1, gt=0)
    energy_transformer_layers: int = Field(2, gt=0)
    transformer_heads: int = Field(4, gt=0)
    transformer_feedforward_multiplier: int = Field(2, gt=0)
    transformer_dropout: float = Field(0.1, ge=0.0, le=1.0)
    use_channel_attention: bool = False
    channel_attention_reduction: int = Field(4, gt=0)
    use_energy_input_channels: bool | None = None
    energy_pos_encoding_mode: Literal["rope_and_macro", "grid"] = (
        "rope_and_macro"
    )
    rope_wavelength_bounds_ev: list[float] = Field(
        default_factory=lambda: [0.2, 50.0]
    )
    macro_wavelength_bounds_ev: list[float] = Field(
        default_factory=lambda: [50.0, 4000.0]
    )
    energy_curve_mode: Literal["chebyshev", "mlp"] = "chebyshev"
    shift_polynomial_degree: int = Field(1, ge=0, le=8)
    gain_polynomial_degree: int = Field(3, ge=0, le=12)
    energy_mlp_hidden_dim: int = Field(16, gt=0)
    max_shift_ev: float = Field(2.5, gt=0.0)
    resolution_kernel_points: int = Field(7, ge=3)
    resolution_span_ev: float = Field(1.2, gt=0.0)
    use_inelastic_tail: bool = True
    inelastic_scale_ev: float = Field(10.0, gt=0.0)
    micro_refinement_type: Literal["none", "cnn", "unet"] = "none"
    micro_refinement_channels: int = Field(16, gt=0)
    micro_refinement_layers: int = Field(2, ge=2)
    micro_refinement_depth: int = Field(2, ge=1)
    micro_refinement_kernel_size: int = Field(5, ge=3)
    mlp_hidden_dim: int = Field(128, gt=0)
    mlp_num_layers: int = Field(3, ge=2)
    basis_modes: int = Field(64, gt=0)
    window_weight_mode: Literal["uniform", "hann"] = "uniform"
    use_sliding_window_context_halo: bool = True
    seed: int | None = Field(None, ge=0)
    model_config = ConfigDict(extra="allow")

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any) -> int | None:
        """Reject booleans and non-integers when seed is set."""
        return validate_strict_optional_seed(val, "training.train_config.seed")

    @field_validator(
        "rope_wavelength_bounds_ev",
        "macro_wavelength_bounds_ev",
        mode="before",
    )
    @classmethod
    def validate_wavelength_bounds(cls, val: Any) -> list[float]:
        """Ensure wavelength bounds are two finite floats (0 < low < high)."""
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ValueError(
                f"Wavelength bounds must contain exactly 2 floats, got {val!r}"
            )
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in val
        ):
            raise ValueError(
                f"Wavelength bounds must be numeric floats, got {val!r}"
            )
        low, high = float(val[0]), float(val[1])
        if (
            not (math.isfinite(low) and math.isfinite(high))
            or low <= 0.0
            or low >= high
        ):
            raise ValueError(
                "Wavelength bounds must satisfy 0 < min_ev < max_ev with "
                f"finite values, got {val!r}"
            )
        return [low, high]

    @field_validator(
        "kernel_size", "resolution_kernel_points", "micro_refinement_kernel_size"
    )
    @classmethod
    def validate_kernel_size_odd(cls, val: int, info: Any) -> int:
        """Ensure conv/stencil kernel size is a positive odd integer."""
        if val % 2 == 0:
            raise ValueError(
                f"{info.field_name} must be an odd integer, got {val}"
            )
        return val

    @field_validator("kernel_sizes")
    @classmethod
    def validate_kernel_sizes_odd(cls, val: list[int]) -> list[int]:
        """Ensure all convolutional kernel sizes are positive odd integers."""
        if not val:
            raise ValueError("kernel_sizes must not be empty.")
        for k in val:
            if not isinstance(k, int) or k <= 0 or k % 2 == 0:
                raise ValueError(
                    f"All kernel_sizes must be positive odd integers, got {val}"
                )
        return val


class TrainingSectionConfig(BaseModel):
    """Training stage configuration section."""

    train_config: TrainConfig = Field(default_factory=TrainConfig)
    region_configs: dict[str, Any] = Field(default_factory=dict)
    model_config = ConfigDict(extra="allow")


UnseenRegionPredictionBehavior = Literal[
    "use_source_for_prediction",
    "use_target_for_prediction",
    "just_predict",
]


class PredictionConfig(BaseModel):
    """Post-training spectral inference configuration."""

    clamp_non_negative: bool = True
    unseen_region_prediction_behavior: UnseenRegionPredictionBehavior = (
        "use_source_for_prediction"
    )
    window_weight_mode: Literal["uniform", "hann"] | None = None
    use_sliding_window_context_halo: bool | None = None
    model_config = ConfigDict(extra="allow")


class SecondStageTrainConfig(BaseModel):
    """Training hyperparameters for the 2nd-stage residual CNN."""

    resnet_channel: int = Field(16, gt=0)
    num_layers: int = Field(2, ge=1)
    kernel_size: int = Field(5, gt=0)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    use_batch_norm: bool = False
    padding_mode: Literal["reflect", "zeros"] = "reflect"
    use_film: bool = True
    use_energy_input_channels: bool = False
    learning_rate: float = Field(0.001, gt=0.0)
    epochs: int = Field(100, gt=0)
    batch_size: int = Field(32, gt=0)
    patience: int = Field(20, ge=0)
    scheduler_type: Literal["plateau", "cosine"] = "plateau"
    verbose: bool = True
    seed: int | None = Field(None, ge=0)
    model_config = ConfigDict(extra="allow")

    @field_validator("seed", mode="before")
    @classmethod
    def validate_strict_seed(cls, val: Any) -> int | None:
        """Reject booleans and non-integers when seed is set."""
        return validate_strict_optional_seed(
            val, "second_stage.train_config.seed"
        )

    @field_validator("kernel_size")
    @classmethod
    def validate_odd_kernel_size(cls, val: int) -> int:
        """Ensure convolution kernel size is an odd integer."""
        if val % 2 == 0:
            raise ValueError(
                f"second_stage.train_config.kernel_size must be odd, got {val}."
            )
        return val

    @model_validator(mode="after")
    def validate_film_layer_count(self) -> Self:
        """Require num_layers >= 2 when FiLM conditioning is enabled."""
        if self.use_film and self.num_layers < 2:
            raise ValueError(
                "second_stage.train_config.num_layers must be >= 2 when "
                "use_film=True (FiLM modulates hidden conv layers)."
            )
        return self


def _default_second_stage_film() -> FiLMConfig:
    """Build default Stage 11 FiLMConfig (all 14 encodings supported; thickness/temp active)."""
    return FiLMConfig(
        encode_die=False,
        encode_die_position=False,
        encode_tool=False,
        encode_flux=False,
        encode_time=False,
        encode_t7_elapsed_time=False,
        encode_energy=False,
        encode_region=False,
        encode_relative_intensity=False,
        encode_elements=False,
        encode_peak_positions=False,
        encode_chemical_composition=False,
        encode_thickness=True,
        encode_temperature=True,
        hidden_dim=16,
    )


def _default_second_stage_metrics_report() -> MetricsReportConfig:
    """Build default metrics report config for Stage 9B."""
    return MetricsReportConfig(splits=["train", "val", "test"])


class SecondStageConfig(BaseModel):
    """Configuration for optional Stage 9B residual correction modeling."""

    enabled: bool = False
    unified_model: bool | None = None
    splitting: dict[str, Any] = Field(
        default_factory=lambda: {
            "method": "subject",
            "subject_splits": {},
            "seed": None,
        }
    )
    train_config: SecondStageTrainConfig = Field(
        default_factory=SecondStageTrainConfig
    )
    film: FiLMConfig = Field(default_factory=_default_second_stage_film)
    cost: CostConfig = Field(
        default_factory=lambda: CostConfig(l2_weight=1e-5)
    )
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    metrics_report: MetricsReportConfig = Field(
        default_factory=_default_second_stage_metrics_report
    )
    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def validate_enabled_splitting(self) -> Self:
        """Validate splitting config using SplittingConfig when enabled."""
        if self.enabled:
            SplittingConfig.model_validate(self.splitting)
        return self
