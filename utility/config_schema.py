"""Pydantic configuration schema and validation for GGRD-SP.

Provides strict static and runtime validation of pipeline configurations,
ensuring physical consistency, type safety, and domain constraints.
"""

import copy
import json
import math
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from utility.config_io import (
    CNN_1HOMO_MODEL_TYPES,
    NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
    NO_SLIDING_WINDOW_MODEL_TYPES,
    ONE_HOMO_MODEL_TYPES,
    any_region_flag_enabled,
    validate_model_capabilities,
)


class GlobalConfig(BaseModel):
    """Global experiment and pipeline execution parameters."""

    material: str = "all"
    model_type: str = "resnet"
    use_sliding_window: bool = False
    use_energy_input_channels: bool = False
    apply_denoise: bool = False
    unified_model: bool = True
    source_tool: str = "J4"
    target_tool: str = "J5"
    example_region: str = "Ti2p"
    output_directory: str = "output"
    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def validate_model_and_capabilities(self) -> Self:
        """Validate model_type membership and global capability flags."""
        validate_model_capabilities(
            self.model_type,
            use_sliding_window=self.use_sliding_window,
            use_energy_input_channels=self.use_energy_input_channels,
        )
        return self


class ToolOffsetConfig(BaseModel):
    """Synthetic spectral drift and scale offsets per measurement tool."""

    shift_ev: float = 0.0
    scale: float = Field(10000.0, gt=0.0)
    model_config = ConfigDict(extra="allow")


class ShirleyGenerationConfig(BaseModel):
    """Configuration for synthetic Shirley background generation."""

    enabled: bool = True
    step_ratio: float = Field(0.10, ge=0.0, le=1.0)
    model_config = ConfigDict(extra="allow")


def _validate_wafer_range(
    bounds: tuple[float, float] | list[float],
    name: str,
    *,
    strictly_positive: bool = False,
) -> None:
    """Validate a [min, max] wafer property range (allowing min == max)."""
    if len(bounds) != 2:
        raise ValueError(f"{name} must have 2 bounds [min, max], got {bounds!r}.")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        raise ValueError(
            f"{name} must satisfy finite min <= max, got ({lo}, {hi})."
        )
    if strictly_positive and lo <= 0.0:
        raise ValueError(f"{name} must satisfy min > 0, got ({lo}, {hi}).")


def _reject_bool_wafer_bounds(val: Any) -> Any:
    """Reject boolean elements before Pydantic float coercion."""
    if isinstance(val, (tuple, list)) and any(isinstance(x, bool) for x in val):
        raise ValueError(f"Wafer property bounds must be numeric, got {val!r}.")
    return val


class WaferPropertiesConfig(BaseModel):
    """Wafer-level thickness (nm) and deposition temperature (C) ranges."""

    thickness_range: tuple[float, float] | list[float] = (3.0, 3.0)
    temperature_range: tuple[float, float] | list[float] = (350.0, 350.0)
    model_config = ConfigDict(extra="allow")

    reject_bool_bounds = field_validator(
        "thickness_range", "temperature_range", mode="before"
    )(_reject_bool_wafer_bounds)

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        """Validate thickness_range > 0 and temperature_range min <= max."""
        _validate_wafer_range(
            self.thickness_range, "thickness_range", strictly_positive=True
        )
        _validate_wafer_range(self.temperature_range, "temperature_range")
        return self


class WaferPropertiesOverrideConfig(BaseModel):
    """Optional per-material override for wafer property ranges."""

    thickness_range: tuple[float, float] | list[float] | None = None
    temperature_range: tuple[float, float] | list[float] | None = None
    model_config = ConfigDict(extra="allow")

    reject_bool_bounds = field_validator(
        "thickness_range", "temperature_range", mode="before"
    )(_reject_bool_wafer_bounds)

    @model_validator(mode="after")
    def validate_ranges(self) -> Self:
        """Validate any provided wafer property range overrides."""
        if self.thickness_range is not None:
            _validate_wafer_range(
                self.thickness_range, "thickness_range", strictly_positive=True
            )
        if self.temperature_range is not None:
            _validate_wafer_range(self.temperature_range, "temperature_range")
        return self


class MaterialGenerationSpec(BaseModel):
    """Active spectral regions and optional physics overrides for a material."""

    regions: list[str] = Field(..., min_length=1)
    relative_strengths: dict[str, float] = Field(default_factory=dict)
    region_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    wafer_properties: WaferPropertiesOverrideConfig | None = None
    model_config = ConfigDict(extra="allow")


def _validate_identifier_token(
    name: str, kind: str, *, forbid_underscore: bool = False
) -> None:
    """Ensure identifier tokens do not collide with ID delimiters."""
    if not name or not name.strip():
        raise ValueError(f"{kind} identifier must be a non-empty string, got {name!r}.")
    if "-" in name:
        raise ValueError(
            f"{kind} identifier {name!r} must not contain '-'; "
            "'-' is reserved as the measurement_id field delimiter."
        )
    if forbid_underscore and "_" in name:
        raise ValueError(
            f"{kind} identifier {name!r} must not contain '_'; "
            "'_' is reserved for predicted tool pairs '{source}_{target}'."
        )


def _validate_recipe_bounds(
    recipes: dict[str, dict[str, tuple[float, float] | list[float]]]
) -> None:
    """Validate recipe names, region lists, and [e_min, e_max] bounds."""
    for recipe_name, region_map in recipes.items():
        _validate_identifier_token(recipe_name, "Recipe")
        if not region_map:
            raise ValueError(
                f"Recipe '{recipe_name}' must probe at least one spectral region."
            )
        for region_name, bounds in region_map.items():
            if len(bounds) != 2:
                raise ValueError(
                    f"Recipe '{recipe_name}' region '{region_name}' energy range "
                    f"must have 2 values [e_min, e_max], got {bounds!r}."
                )
            e_min, e_max = float(bounds[0]), float(bounds[1])
            if not (math.isfinite(e_min) and math.isfinite(e_max)) or e_min >= e_max:
                raise ValueError(
                    f"Recipe '{recipe_name}' region '{region_name}' energy range "
                    f"must satisfy finite e_min < e_max, got ({e_min}, {e_max})."
                )


def _validate_tool_counts(
    mat_name: str, recipe_name: str, tool_counts: dict[str, int]
) -> int:
    """Validate tool names and non-negative integer counts for one group."""
    if not tool_counts:
        raise ValueError(
            f"material_recipes['{mat_name}']['{recipe_name}'] must specify "
            "at least one tool count."
        )
    subtotal = 0
    for tool_name, count in tool_counts.items():
        _validate_identifier_token(tool_name, "Tool", forbid_underscore=True)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                f"Measurement count for ({mat_name!r}, {recipe_name!r}, "
                f"{tool_name!r}) must be a non-negative integer, got {count!r}."
            )
        subtotal += count
    return subtotal


def _validate_material_recipe_schedule(
    materials: dict[str, MaterialGenerationSpec],
    recipes: dict[str, dict[str, tuple[float, float] | list[float]]],
    material_recipes: dict[str, dict[str, dict[str, int]]],
) -> None:
    """Validate material -> recipe -> {tool: count} schedule and tools."""
    total_measurements = 0
    for mat_name, recipe_map in material_recipes.items():
        if mat_name not in materials:
            raise ValueError(
                f"material_recipes references unknown material '{mat_name}'. "
                f"Defined materials: {sorted(materials.keys())}."
            )
        if not recipe_map:
            raise ValueError(
                f"material_recipes['{mat_name}'] must assign at least one recipe."
            )
        for recipe_name, tool_counts in recipe_map.items():
            if recipe_name not in recipes:
                raise ValueError(
                    f"material_recipes['{mat_name}'] references unknown recipe "
                    f"'{recipe_name}'. Defined recipes: {sorted(recipes.keys())}."
                )
            total_measurements += _validate_tool_counts(
                mat_name, recipe_name, tool_counts
            )
    if total_measurements <= 0:
        raise ValueError(
            "material_recipes must specify at least one (material, recipe, tool) "
            "group with measurement count > 0."
        )


def _validate_interval_hours_range(interval_range: tuple[float, float] | list[float]) -> None:
    """Validate interval_hours_range has 2 finite bounds with 0 <= min < max."""
    if len(interval_range) != 2:
        raise ValueError(
            f"interval_hours_range must have 2 bounds, got {interval_range!r}."
        )
    lo, hi = float(interval_range[0]), float(interval_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi <= lo:
        raise ValueError(
            "interval_hours_range must satisfy finite 0 <= min < max, "
            f"got ({lo}, {hi})."
        )


class DataGenerationConfig(BaseModel):
    """Synthetic multi-material and recipe-driven generation parameters."""

    materials: dict[str, MaterialGenerationSpec] = Field(..., min_length=1)
    recipes: dict[str, dict[str, tuple[float, float] | list[float]]] = Field(
        ..., min_length=1
    )
    material_recipes: dict[str, dict[str, dict[str, int]]] = Field(
        ..., min_length=1
    )
    n_points: int = Field(100, gt=1)
    measurements_per_t7_code: int = Field(10, gt=0)
    interval_hours_range: tuple[float, float] | list[float] = (4.0, 24.0)
    die_variation_std: float = Field(0.03, ge=0.0)
    noise_relative_std: float = Field(0.015, ge=0.0)
    background_relative_strength: float = Field(0.5, gt=0.0)
    seed: int | None = None
    tool_offsets: dict[str, ToolOffsetConfig] = Field(default_factory=dict)
    shirley_background: ShirleyGenerationConfig = Field(
        default_factory=ShirleyGenerationConfig
    )
    wafer_properties: WaferPropertiesConfig = Field(
        default_factory=WaferPropertiesConfig
    )
    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def validate_generation_structure(self) -> Self:
        """Validate identifiers, bounds, intervals, and schedule."""
        for mat_name in self.materials:
            _validate_identifier_token(mat_name, "Material")
        for tool_name in self.tool_offsets:
            _validate_identifier_token(tool_name, "Tool", forbid_underscore=True)
        _validate_recipe_bounds(self.recipes)
        _validate_interval_hours_range(self.interval_hours_range)
        _validate_material_recipe_schedule(
            self.materials, self.recipes, self.material_recipes
        )
        return self


class PairingConfig(BaseModel):
    """Source-to-target temporal bipartite matching parameters."""

    time_threshold_hours: float = Field(12.0, gt=0.0)
    material_time_threshold_hours: dict[str, float] = Field(default_factory=dict)
    method: Literal["optimal", "greedy"] = "optimal"
    source_tool: str | None = None
    target_tool: str | None = None
    material: str | None = None
    match_t7_code: bool = True
    match_recipe: bool = True
    model_config = ConfigDict(extra="allow")

    @field_validator("match_t7_code", "match_recipe", mode="before")
    @classmethod
    def validate_strict_pairing_bool(cls, val: Any, info: Any) -> bool:
        """Require explicit booleans for pairing flag fields."""
        if not isinstance(val, bool):
            raise ValueError(
                f"{info.field_name} must be a boolean, got {val!r}."
            )
        return val

    @model_validator(mode="after")
    def validate_distinct_tools(self) -> Self:
        """Reject identical source_tool and target_tool values."""
        if (
            self.source_tool
            and self.target_tool
            and self.source_tool == self.target_tool
        ):
            raise ValueError(
                "source_tool and target_tool cannot be identical "
                f"('{self.source_tool}')."
            )
        return self

    @field_validator("material_time_threshold_hours")
    @classmethod
    def validate_material_time_thresholds(
        cls, val: dict[str, float]
    ) -> dict[str, float]:
        """Ensure per-material pairing thresholds are positive floats."""
        for mat, thresh in val.items():
            if not str(mat).strip():
                raise ValueError(
                    "material_time_threshold_hours keys must be non-empty strings."
                )
            if thresh <= 0.0:
                raise ValueError(
                    f"material_time_threshold_hours[{mat!r}] must be > 0.0, "
                    f"got {thresh}."
                )
        return val


class NormalizationConfig(BaseModel):
    """Physical spectral flux and intensity normalization options."""

    normalization_mode: Literal[
        "by_total_flux_single_die",
        "by_regional_max_intensity",
        "by_regional_max_intensity_of_source",
        "by_mean_intensity_single_die",
        "no_normalization",
    ] = "by_total_flux_single_die"
    eps: float = Field(1e-6, gt=0.0)
    model_config = ConfigDict(extra="allow")


class StandardizationConfig(BaseModel):
    """Source-tool train-only spectral intensity RMS standardization options."""

    enabled: bool = False
    eps: float = Field(1e-6, gt=0.0)
    source_tool: str | None = None
    model_config = ConfigDict(extra="allow")


class MaterialSplitRatios(BaseModel):
    """Per-material train/val/test split ratios summing to 1.0."""

    train: float = Field(0.0, ge=0.0, le=1.0)
    val: float = Field(0.0, ge=0.0, le=1.0)
    test: float = Field(0.0, ge=0.0, le=1.0)
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_sum_to_one(self) -> Self:
        """Ensure per-material split ratios are finite and sum to 1.0."""
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"Material split ratios must sum to 1.0, got {total:.4f} "
                f"(train={self.train}, val={self.val}, test={self.test})."
            )
        return self


class SplittingConfig(BaseModel):
    """Session-level train-val-test partitioning parameters."""

    method: Literal["random", "direct", "code_name", "material"] = "random"
    train_ratio: float = Field(0.5, ge=0.0, le=1.0)
    val_ratio: float = Field(0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(0.3, ge=0.0, le=1.0)
    seed: int | None = None
    source_tool: str | None = None
    target_tool: str | None = None
    direct_assignment: dict[str, list[str]] | None = None
    code_name_level: Literal["material_recipe", "material", "recipe"] = "material_recipe"
    code_name_assignment: dict[Literal["train", "val", "test"], list[str]] | None = None
    material_splits: dict[str, MaterialSplitRatios] | None = None
    model_config = ConfigDict(extra="allow")

    def _collect_group_splits(
        self,
        assignment: dict[Literal["train", "val", "test"], list[str]],
        field_name: str,
        item_label: str,
    ) -> dict[str, list[str]]:
        """Map each configured group name to its assigned splits."""
        group_to_splits: dict[str, list[str]] = {}
        for split_name in ("train", "val", "test"):
            seen: set[str] = set()
            for raw_item in assignment.get(split_name, []):
                item = raw_item.strip()
                if not item:
                    raise ValueError(
                        f"{field_name}['{split_name}'] contains an empty {item_label}."
                    )
                if item in seen:
                    raise ValueError(
                        f"Duplicate {item_label} '{item}' in {field_name}['{split_name}']."
                    )
                seen.add(item)
                group_to_splits.setdefault(item, []).append(split_name)
        return group_to_splits

    def _validate_multi_split_ratios(
        self,
        group_to_splits: dict[str, list[str]],
        item_label: str,
    ) -> None:
        """Ensure splits shared by a multi-split group have positive ratios."""
        ratio_map = {
            "train": self.train_ratio,
            "val": self.val_ratio,
            "test": self.test_ratio,
        }
        for group_name, splits in group_to_splits.items():
            if len(splits) > 1 and any(ratio_map[s] <= 0.0 for s in splits):
                raise ValueError(
                    f"{item_label.capitalize()} '{group_name}' is assigned to "
                    f"multiple splits {splits}, so each must have a positive "
                    f"ratio; got {ratio_map}."
                )

    def _validate_group_assignment_config(
        self,
        assignment: dict[Literal["train", "val", "test"], list[str]] | None,
        method_name: str,
        field_name: str,
        item_label: str,
    ) -> None:
        """Validate group assignment mapping and multi-split ratios."""
        if not assignment:
            raise ValueError(
                f"method='{method_name}' requires '{field_name}' mapping."
            )
        group_to_splits = self._collect_group_splits(
            assignment, field_name, item_label
        )
        if not group_to_splits:
            raise ValueError(
                f"method='{method_name}' requires at least one {item_label} "
                f"in '{field_name}'."
            )
        if not assignment.get("train"):
            raise ValueError(
                f"method='{method_name}' requires at least one {item_label} in 'train'."
            )
        if not (assignment.get("val") or assignment.get("test")):
            raise ValueError(
                f"method='{method_name}' requires at least one {item_label} "
                "in 'val' or 'test'."
            )
        self._validate_multi_split_ratios(group_to_splits, item_label)

    def _validate_material_splits(self) -> None:
        """Validate per-material split ratios and aggregate train/eval coverage."""
        if not self.material_splits:
            raise ValueError(
                "method='material' requires non-empty 'material_splits' mapping."
            )
        seen: set[str] = set()
        has_train = False
        has_eval = False
        for raw_mat, ratios in self.material_splits.items():
            mat = raw_mat.strip()
            if not mat:
                raise ValueError(
                    "material_splits contains an empty material name."
                )
            if mat in seen:
                raise ValueError(
                    f"Duplicate material name '{mat}' in material_splits."
                )
            seen.add(mat)
            if ratios.train > 0.0:
                has_train = True
            if ratios.val > 0.0 or ratios.test > 0.0:
                has_eval = True

        if not has_train:
            raise ValueError(
                "method='material' requires at least one material with train > 0.0 "
                "in 'material_splits'."
            )
        if not has_eval:
            raise ValueError(
                "method='material' requires at least one material with "
                "val > 0.0 or test > 0.0 in 'material_splits'."
            )

    @model_validator(mode="after")
    def validate_ratios_sum_to_one(self) -> Self:
        """Verify partition ratios sum to 1.0 or assignment mapping is set."""
        # Validate ratio sum and non-degenerate splits for random mode.
        if self.method == "random":
            total = self.train_ratio + self.val_ratio + self.test_ratio
            if abs(total - 1.0) > 1e-4:
                raise ValueError(
                    f"Partition ratios must sum to 1.0, got {total:.4f} "
                    f"(train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio})."
                )
            if self.train_ratio == 0.0 or self.val_ratio + self.test_ratio == 0.0:
                raise ValueError(
                    f"Unsupported random split ratios: train={self.train_ratio}, "
                    f"val={self.val_ratio}, test={self.test_ratio}. Expected a "
                    "positive train_ratio and at least one positive evaluation ratio."
                )
        # Validate explicit assignment mappings for deterministic/grouped modes.
        elif self.method == "direct" and not self.direct_assignment:
            raise ValueError(
                "method='direct' requires 'direct_assignment' mapping."
            )
        elif self.method == "code_name":
            self._validate_group_assignment_config(
                self.code_name_assignment,
                "code_name",
                "code_name_assignment",
                "code name",
            )
        elif self.method == "material":
            self._validate_material_splits()
        return self


class GPFluxTimeContinuous(BaseModel):
    """Continuous temporal covariance component."""

    type: str = "rbf"
    initial_lengthscale: float = Field(5.0, gt=0.0)
    model_config = ConfigDict(extra="allow")


class GPFluxTimeJump(BaseModel):
    """Learnable sigmoid maintenance baseline shift kernel."""

    initial_step_time_days: float = 10.0
    initial_steepness: float = Field(2.0, gt=0.0)
    learn_step_time: bool = True
    model_config = ConfigDict(extra="allow")


class GPFluxDie(BaseModel):
    """Die spatial index covariance component."""

    type: str = "index"
    num_dies: int = Field(9, gt=0)
    rank: int = Field(2, gt=0)
    model_config = ConfigDict(extra="allow")


class GPFluxKernel(BaseModel):
    """Composite covariance kernel specification for die flux."""

    time_continuous: list[GPFluxTimeContinuous] = Field(
        default_factory=lambda: [GPFluxTimeContinuous()], min_length=1
    )
    time_jump: list[GPFluxTimeJump] = Field(default_factory=lambda: [GPFluxTimeJump()])
    die: GPFluxDie = Field(default_factory=GPFluxDie)
    composition: str = "product_with_jump"
    model_config = ConfigDict(extra="allow")


class GPFluxTraining(BaseModel):
    """Optimization hyperparameters for exact GP flux regression."""

    num_iterations: int = Field(150, gt=0)
    learning_rate: float = Field(0.05, gt=0.0)
    convergence_tolerance: float = Field(1e-4, ge=0.0)
    convergence_patience: int = Field(10, ge=1)
    model_config = ConfigDict(extra="allow")


class GPFluxPlot(BaseModel):
    """Diagnostic visualization options for die flux drift."""

    plot_die: int = Field(0, ge=0)
    model_config = ConfigDict(extra="allow")


class GPFluxConfig(BaseModel):
    """Gaussian Process die flux drift and aging modeling parameters."""

    reference_date: str = "2026-01-01"
    unpaired_split: str = "train"
    target_column: str = "total_flux_single_die"
    kernel: GPFluxKernel = Field(default_factory=GPFluxKernel)
    training: GPFluxTraining = Field(default_factory=GPFluxTraining)
    plot: GPFluxPlot = Field(default_factory=GPFluxPlot)
    model_config = ConfigDict(extra="allow")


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
    normalized_by_target_max: bool = True
    model_config = ConfigDict(extra="allow")


class NoiseKernelConfig(BaseModel):
    """Kernel covariance options for spectral noise decomposition."""

    type: str = "matern52"
    initial_lengthscale_ev: float = Field(1.0, gt=0.0)
    min_lengthscale_ev: float | None = None
    min_lengthscale_points: float | None = 3.0
    max_lengthscale_ev: float | None = None
    model_config = ConfigDict(extra="allow")


class NoiseTrainingConfig(BaseModel):
    """Training iterations for Gaussian Process noise estimation."""

    num_iterations: int = Field(100, gt=0)
    learning_rate: float = Field(0.1, gt=0.0)
    model_config = ConfigDict(extra="allow")


class NoiseAnalysisConfig(BaseModel):
    """Spectral noise estimation and SNR quantification configuration."""

    method: Literal["gp", "savgol", "wavelet", "fourier"] = "gp"
    splits: list[str] | None = None
    dies: list[int] | None = None
    batch_size: int = Field(64, gt=0)
    unpaired_split: str = "train"
    kernel: NoiseKernelConfig = Field(default_factory=NoiseKernelConfig)
    noise_model: str = "homoscedastic"
    confidence_type: str = "observation"
    training: NoiseTrainingConfig = Field(default_factory=NoiseTrainingConfig)
    model_config = ConfigDict(extra="allow")


class DenoiseSavgolConfig(BaseModel):
    """Savitzky-Golay polynomial filtering hyperparameters."""

    window_length: int = Field(11, gt=2)
    polynomial_order: int = Field(3, ge=1)
    boundary_mode: str = "interp"
    window_length_ev: float | None = Field(None, gt=0.0)
    snr_definition: Literal["range", "std"] = "range"
    confidence_z: float = Field(1.96, gt=0.0)
    model_config = ConfigDict(extra="allow")

    @field_validator("window_length")
    @classmethod
    def validate_window_length_odd(cls, val: int) -> int:
        """Ensure window_length is a positive odd integer."""
        if val % 2 == 0:
            raise ValueError(f"window_length must be an odd integer, got {val}")
        return val


class DenoiseWaveletConfig(BaseModel):
    """Wavelet shrinkage decomposition hyperparameters."""

    transform_type: Literal["stationary", "discrete"] = "stationary"
    wavelet_name: str = "sym4"
    decomposition_level: int = Field(2, ge=1)
    threshold_mode: Literal["soft", "hard"] = "soft"
    threshold_rule: Literal["universal", "bayes"] = "universal"
    threshold_scale: float = Field(1.0, gt=0.0)
    boundary_mode: str = "symmetric"
    snr_definition: Literal["range", "std"] = "range"
    confidence_z: float = Field(1.96, gt=0.0)
    model_config = ConfigDict(extra="allow")


class DenoiseFourierConfig(BaseModel):
    """Frequency-domain filtering hyperparameters."""

    filter_type: Literal["dct", "butterworth"] = "dct"
    cutoff_ratio: float = Field(0.25, gt=0.0, lt=1.0)
    cutoff_ev: float | None = Field(None, gt=0.0)
    filter_order: int = Field(4, ge=1)
    rolloff_type: str = "butterworth"
    padding_mode: str = "even"
    snr_definition: Literal["range", "std"] = "range"
    confidence_z: float = Field(1.96, gt=0.0)
    model_config = ConfigDict(extra="allow")


class FourierComparisonFilterConfig(BaseModel):
    """One filter shown in the Fourier comparison."""

    filter_type: Literal["dct", "butterworth"]
    cutoff_ratio: float = Field(gt=0.0, lt=1.0)
    filter_order: int = Field(ge=1)


class ComparisonSpectrumConfig(BaseModel):
    """Identify a spectrum for the denoising comparison."""

    measurement_id: str | None = None
    die: int
    region: str


class ComparisonSavgolConfig(BaseModel):
    """Savgol settings for one comparison curve."""

    window_length: int = Field(ge=3)
    polynomial_order: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        """Require an odd window longer than the polynomial order."""
        if self.window_length % 2 != 1 or self.window_length <= self.polynomial_order:
            raise ValueError("window_length must be odd and greater than polynomial_order")
        return self


class ComparisonWaveletConfig(BaseModel):
    """Stationary wavelet settings for one comparison curve."""

    wavelet_name: str
    decomposition_level: int = Field(ge=1)
    threshold_mode: Literal["soft", "hard"]
    threshold_rule: Literal["universal", "bayes"]
    threshold_scale: float = Field(gt=0)


class DenoiseComparisonConfig(BaseModel):
    """Settings for the standalone denoising comparison."""

    enabled: bool
    spectrum: ComparisonSpectrumConfig
    output_directory: str
    fourier: list[FourierComparisonFilterConfig] = Field(min_length=1)
    savgol: list[ComparisonSavgolConfig] = Field(min_length=1)
    wavelet: list[ComparisonWaveletConfig] = Field(min_length=1)


class DenoiseGPConfig(BaseModel):
    """Gaussian process filtering hyperparameters."""

    kernel: NoiseKernelConfig = Field(default_factory=NoiseKernelConfig)
    noise_model: str = "homoscedastic"
    poisson_weight_floor: float = Field(1e-2, gt=0.0)
    training: NoiseTrainingConfig = Field(default_factory=NoiseTrainingConfig)
    confidence_type: str = "observation"
    confidence_z: float = 1.96
    snr_definition: str = "range"
    device: str = "cpu"
    show_progress: bool = True
    batch_size: int = Field(64, gt=0)
    num_workers: int = Field(0, ge=0)
    batch_verify_rtol: float | None = None
    model_config = ConfigDict(extra="allow")


class DenoiseConfig(BaseModel):
    """Regional de-noising execution configuration."""

    method: Literal["savgol", "wavelet", "fourier", "gp"] = "savgol"
    regions: list[str] = Field(default_factory=lambda: ["Cl2p", "Ti2p"])
    apply_to: Literal["both", "source", "target"] = "both"
    savgol: DenoiseSavgolConfig = Field(default_factory=DenoiseSavgolConfig)
    wavelet: DenoiseWaveletConfig = Field(default_factory=DenoiseWaveletConfig)
    fourier: DenoiseFourierConfig = Field(default_factory=DenoiseFourierConfig)
    denoise_comparison: DenoiseComparisonConfig | None = None
    gp: DenoiseGPConfig = Field(default_factory=DenoiseGPConfig)
    region_configs: dict[str, Any] = Field(default_factory=dict)
    quantification: dict[str, Any] | None = None
    rsf_table: dict[str, float] | None = None
    model_config = ConfigDict(extra="allow")


class NoisePlotConfig(BaseModel):
    """Diagnostic noise visualization configuration."""

    plots: list[str] = Field(default_factory=list)
    model_config = ConfigDict(extra="allow")


class FiLMConfig(BaseModel):
    """Feature-wise Linear Modulation conditioning parameters."""

    encode_die: bool = True
    encode_die_position: bool = True
    encode_tool: bool = True
    encode_flux: bool = True
    encode_time: bool = True
    encode_energy: bool = True
    encode_region: bool = True
    encode_relative_intensity: bool = True
    encode_elements: bool = True
    encode_thickness: bool = False
    encode_temperature: bool = False
    die_position_scale_mm: float = Field(150.0, gt=0.0)
    thickness_scale_nm: float = Field(10.0, gt=0.0)
    temperature_offset_c: float = 400.0
    temperature_scale_c: float = Field(1000.0, gt=0.0)
    energy_scale_ev: float = Field(1000.0, gt=0.0)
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

    @field_validator("die_position_scale_mm", mode="before")
    @classmethod
    def validate_die_position_scale_mm(cls, val: Any) -> float:
        """Reject booleans, non-numeric, and non-finite wafer scale values."""
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                "film.die_position_scale_mm must be a finite float > 0, "
                f"got {val!r}."
            )
        scale = float(val)
        if not math.isfinite(scale):
            raise ValueError(
                "film.die_position_scale_mm must be a finite float > 0, "
                f"got {val!r}."
            )
        return scale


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
    return math.isfinite(fv) and above_min and (max_value is None or fv <= max_value)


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
    return all(
        _is_valid_int_item(n, 1, None, odd_only) for n in seq
    )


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
    model_config = ConfigDict(extra="forbid")

    @field_validator(*_POS_INT_SEARCH_FIELDS, mode="before")
    @classmethod
    def validate_positive_int_lists(
        cls, val: Any, info: Any
    ) -> list[int] | None:
        """Ensure positive integer candidate lists (>= 1)."""
        return _validate_int_candidates(info.field_name, val, min_value=1)

    @field_validator(
        "window_size", "num_layers", "micro_refinement_layers", mode="before"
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
    seed: int | None = None
    verbose: bool = True
    output_directory: str = "output"
    search_space: BayesianSearchSpaceConfig = Field(
        default_factory=BayesianSearchSpaceConfig
    )
    model_config = ConfigDict(extra="allow")


class TrainConfig(BaseModel):
    """Deep neural network training hyperparameters."""

    epochs: int = Field(100, gt=0)
    batch_size: int = Field(16, gt=0)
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
    model_config = ConfigDict(extra="allow")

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
        """Ensure convolutional/stencil kernel size is a positive odd integer."""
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


class PredictionConfig(BaseModel):
    """Post-training spectral inference configuration."""

    clamp_non_negative: bool = True
    model_config = ConfigDict(extra="allow")


class MetricsReportConfig(BaseModel):
    """Quantitative performance reporting configuration."""

    splits: list[str] = Field(default_factory=lambda: ["train", "test"])
    metrics: list[str] = Field(
        default_factory=lambda: [
            "peak_error_percentage",
            "chebyshev_error_peak_normalized_percentage",
        ]
    )
    model_config = ConfigDict(extra="allow")


class QuantificationConfig(BaseModel):
    """Shirley background subtraction and atomic percentage calculation."""

    material: str | None = None
    measurement_id: str | None = None
    rsf_table: dict[str, float] | None = None
    default_endpoint_strategy: str = "minima"
    default_endpoint_average_ev: float = Field(1.0, gt=0.0)
    region_endpoint_config: dict[str, Any] | None = None
    smooth_search: bool = False
    max_iter: int = Field(50, gt=0)
    tol: float = Field(1e-5, gt=0.0)
    model_config = ConfigDict(extra="allow")


class SecondStageTrainConfig(BaseModel):
    """Training hyperparameters for the 2nd-stage residual CNN."""

    resnet_channel: int = Field(16, gt=0)
    num_layers: int = Field(2, ge=1, le=3)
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
    model_config = ConfigDict(extra="allow")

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
    """Build default FiLM config for Stage 9B (thickness & temperature only)."""
    return FiLMConfig(
        encode_die=False,
        encode_die_position=False,
        encode_tool=False,
        encode_flux=False,
        encode_time=False,
        encode_energy=False,
        encode_region=False,
        encode_relative_intensity=False,
        encode_elements=False,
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
            "method": "material",
            "material_splits": {},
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


class PredictionComparisonPlotConfig(BaseModel):
    """Session and die selection for prediction_comparison plots."""

    die: int = Field(0, ge=0)
    error_ylim_min: float = Field(10.0, gt=0.0)
    measurement_id: str | None = None
    measurement_ids: dict[str, str | None] = Field(
        default_factory=lambda: {"train": None, "val": None, "test": None}
    )
    use_original_intensity: bool = False
    model_config = ConfigDict(extra="allow")


class AtomicPercentagePlotConfig(BaseModel):
    """Split selection for atomic percentage diagnostic plots."""

    splits: list[str] | None = Field(default_factory=lambda: ["train", "test"])
    model_config = ConfigDict(extra="allow")


class VisualizationConfig(BaseModel):
    """Diagnostic plotting switches and global display options."""

    show_plots: bool = True
    plots: dict[str, bool] = Field(default_factory=dict)
    atomic_percentage: AtomicPercentagePlotConfig = Field(
        default_factory=AtomicPercentagePlotConfig
    )
    prediction_comparison: PredictionComparisonPlotConfig = Field(
        default_factory=PredictionComparisonPlotConfig
    )
    model_config = ConfigDict(extra="allow")


def _validate_cnn_1homo_batch_norm(
    model_type: str, training: TrainingSectionConfig
) -> None:
    """Reject BatchNorm in train_config or region_configs on *_1homo CNNs."""
    if training.train_config.use_batch_norm:
        raise ValueError(
            f"use_batch_norm=True is forbidden for model_type={model_type!r}; "
            "expected use_batch_norm=False."
        )
    for reg_name, reg_cfg in training.region_configs.items():
        if isinstance(reg_cfg, dict) and reg_cfg.get("use_batch_norm") is True:
            raise ValueError(
                f"region_configs[{reg_name!r}].use_batch_norm=True is "
                f"forbidden for model_type={model_type!r}; expected False."
            )


def _validate_one_homo_film(
    model_type: str,
    training: TrainingSectionConfig,
    film: FiLMConfig,
    bayesian_opt: BayesianOptConfig,
) -> None:
    """Reject stoichiometry-coupled FiLM features on 1-homogeneous models."""
    bo_uses_film = bayesian_opt.use_bayesian_opt and (
        True in (bayesian_opt.search_space.use_film or [])
    )
    any_film = (
        training.train_config.use_film
        or any_region_flag_enabled(training.region_configs, "use_film")
        or bo_uses_film
    )
    if not any_film:
        return
    forbidden = [
        k
        for k in ("encode_flux", "encode_relative_intensity")
        if getattr(film, k)
    ]
    if forbidden:
        raise ValueError(
            f"model_type={model_type!r} with use_film=True forbids "
            f"intensity-coupled FiLM features {forbidden}; expected False."
        )


def _effective_pipeline_capabilities(
    cfg: "PipelineConfig",
) -> tuple[bool, bool]:
    """Compute effective sliding-window and energy-channel flags."""
    training_extra = cfg.training.model_extra or {}
    dataset_extra = cfg.dataset.model_extra or {}
    eff_sw = bool(
        cfg.global_.use_sliding_window
        or dataset_extra.get("use_sliding_window")
        or any_region_flag_enabled(cfg.dataset.region_configs, "use_sliding_window")
        or any_region_flag_enabled(
            cfg.training.region_configs, "use_sliding_window"
        )
    )
    eff_energy = bool(
        cfg.global_.use_energy_input_channels
        or training_extra.get("use_energy_input_channels")
        or cfg.training.train_config.use_energy_input_channels
        or any_region_flag_enabled(
            cfg.training.region_configs, "use_energy_input_channels"
        )
    )
    return eff_sw, eff_energy


class PipelineConfig(BaseModel):
    """Root configuration schema for the GGRD-SP spectral transfer pipeline."""

    global_: GlobalConfig = Field(default_factory=GlobalConfig, alias="global")
    data_generation: DataGenerationConfig = Field(default_factory=DataGenerationConfig)
    pairing: PairingConfig = Field(default_factory=PairingConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    standardization: StandardizationConfig = Field(default_factory=StandardizationConfig)
    splitting: SplittingConfig = Field(default_factory=SplittingConfig)
    gp_flux: GPFluxConfig = Field(default_factory=GPFluxConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
    noise_analysis: NoiseAnalysisConfig = Field(default_factory=NoiseAnalysisConfig)
    denoise: DenoiseConfig = Field(default_factory=DenoiseConfig)
    noise_plot: NoisePlotConfig = Field(default_factory=NoisePlotConfig)
    film: FiLMConfig = Field(default_factory=FiLMConfig)
    bayesian_opt: BayesianOptConfig = Field(default_factory=BayesianOptConfig)
    training: TrainingSectionConfig = Field(default_factory=TrainingSectionConfig)
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    metrics_report: MetricsReportConfig = Field(default_factory=MetricsReportConfig)
    quantification: QuantificationConfig
    second_stage: SecondStageConfig = Field(default_factory=SecondStageConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def merge_model_dedicated_defaults(
        cls, data: Any, info: ValidationInfo
    ) -> Any:
        """Merge dedicated per-model and stage defaults when not pre-merged."""
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        already_merged = bool(
            (info.context or {}).get("stage_configs_merged")
            or cleaned.pop("_stage_configs_merged", False)
        )
        if not already_merged:
            from utility.config_io import (
                merge_dedicated_model_config,
                merge_stage_configs,
            )

            merge_stage_configs(cleaned)
            merge_dedicated_model_config(cleaned)
        return cleaned

    @model_validator(mode="after")
    def validate_model_capabilities_and_1homo(self) -> Self:
        """Enforce architecture capability flags and 1-homogeneity rules."""
        model_type = self.global_.model_type.lower()
        effective_sw, effective_energy = _effective_pipeline_capabilities(self)
        validate_model_capabilities(
            self.global_.model_type,
            use_sliding_window=effective_sw,
            use_energy_input_channels=effective_energy,
        )
        if model_type in CNN_1HOMO_MODEL_TYPES:
            _validate_cnn_1homo_batch_norm(model_type, self.training)
        if model_type in ONE_HOMO_MODEL_TYPES:
            _validate_one_homo_film(
                model_type, self.training, self.film, self.bayesian_opt
            )
        return self

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> Self:
        """Load and validate pipeline configuration directly from YAML."""
        from utility.config_io import _load_layered_raw_config

        raw, _ = _load_layered_raw_config(file_path)
        return cls.model_validate(raw, context={"stage_configs_merged": True})

    def to_dict(self) -> dict[str, Any]:
        """Convert validated schema back into a native Python dictionary.

        Uses by_alias=True to restore 'global' as the dictionary key while
        preserving explicit None values declared in configuration.
        """
        return self.model_dump(by_alias=True)

    @classmethod
    def export_json_schema(
        cls, output_path: str | Path = "config/config.schema.json"
    ) -> Path:
        """Export the Pydantic model JSON Schema for editor autocomplete."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema_dict = cls.model_json_schema()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema_dict, f, indent=2)
        return path

    @classmethod
    def export_experiment_json_schema(
        cls, output_path: str | Path = "config/experiment.schema.json"
    ) -> Path:
        """Export partial-overlay JSON Schema (no required keys) for editor."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema_dict = _strip_required_recursive(cls.model_json_schema())
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema_dict, f, indent=2)
        return path


def _strip_required_recursive(node: Any) -> Any:
    """Recursively remove 'required' keys from a JSON Schema dict."""
    if isinstance(node, dict):
        return {
            k: _strip_required_recursive(v)
            for k, v in node.items()
            if k != "required"
        }
    if isinstance(node, list):
        return [_strip_required_recursive(item) for item in node]
    return node


def resolve_subconfig(
    model_class: type[BaseModel],
    config: dict[str, Any] | BaseModel | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Validate and resolve subconfiguration dictionary against a Pydantic model class.

    Parameters
    ----------
    model_class : type[BaseModel]
        The Pydantic BaseModel class defining the schema and canonical defaults.
    config : dict[str, Any] | BaseModel | None, optional
        Optional input configuration dictionary or model instance.
    **overrides : Any
        Keyword arguments overriding configuration entries.

    Returns
    -------
    dict[str, Any]
        Fully resolved and validated configuration dictionary.
    """
    if isinstance(config, model_class):
        data = config.model_dump()
    elif isinstance(config, BaseModel):
        data = config.model_dump()
    elif isinstance(config, dict):
        data = copy.deepcopy(config)
    else:
        data = {}

    for k, v in overrides.items():
        if v is not None:
            data[k] = v

    instance = model_class.model_validate(data)
    if hasattr(instance, "to_dict"):
        return instance.to_dict()
    return instance.model_dump()


__all__ = [
    "resolve_subconfig",
    "BayesianOptConfig",
    "BayesianSearchSpaceConfig",
    "CostConfig",
    "DataGenerationConfig",
    "DenoiseConfig",
    "DenoiseFourierConfig",
    "DenoiseGPConfig",
    "DenoiseSavgolConfig",
    "DenoiseWaveletConfig",
    "DatasetConfig",
    "FiLMConfig",
    "GlobalConfig",
    "GPFluxConfig",
    "MaterialGenerationSpec",
    "MaterialSplitRatios",
    "MetricsReportConfig",
    "NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES",
    "NO_SLIDING_WINDOW_MODEL_TYPES",
    "NoiseAnalysisConfig",
    "NormalizationConfig",
    "PairingConfig",
    "PipelineConfig",
    "PredictionConfig",
    "QuantificationConfig",
    "SecondStageConfig",
    "SecondStageTrainConfig",
    "ShirleyGenerationConfig",
    "SplittingConfig",
    "StandardizationConfig",
    "TrainingSectionConfig",
    "VisualizationConfig",
]
