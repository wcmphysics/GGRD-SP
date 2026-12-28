"""Pure Tier-3 config immutability helpers and stage df_meta contracts."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "STAGE_COLUMN_CONTRACTS",
    "StageColumnContract",
    "freeze_config",
    "thaw_config_copy",
    "validate_stage_transition",
]


def _freeze_value(value: Any) -> Any:
    """Recursively convert mutable mappings and lists into immutable forms."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_value(item) for item in value)
    return value


def freeze_config(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    """Recursively wrap mappings in MappingProxyType and lists in tuples."""
    if not isinstance(mapping, Mapping):
        raise TypeError(
            f"freeze_config expects a Mapping, got {type(mapping).__name__}."
        )
    return _freeze_value(mapping)


def thaw_config_copy(value: Any) -> Any:
    """Recursively convert MappingProxyType/tuple trees to fresh dict/list."""
    if isinstance(value, Mapping):
        return {k: thaw_config_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_config_copy(item) for item in value]
    return value


@dataclass(frozen=True)
class StageColumnContract:
    """Declared df_meta column contract for a single pipeline transition."""

    stage_id: str
    requires: frozenset[str]
    produces: frozenset[str]
    updates: frozenset[str] = frozenset()
    optional_produces: frozenset[str] = frozenset()
    replaces_metadata: bool = False


_STAGE_10_REQUIRED_PRODUCES: frozenset[str] = frozenset(
    {
        "spectrum_index",
        "subject",
        "tool",
        "target_tool",
        "measurement_id",
        "die",
        "region",
        "n_points",
        "time",
        "source_tool",
        "source_measurement_id",
        "source_spectrum_index",
        "split",
        "is_predicted",
        "prediction_mode",
        "intensity_standardization_rms",
        "net_area",
        "area",
        "atomic_percentage",
    }
)

_STAGE_10_OPTIONAL_PRODUCES: frozenset[str] = frozenset(
    {
        "target_measurement_id",
        "target_spectrum_index",
        "recipe",
        "t7_code",
        "die_index",
        "source_tool_index",
        "target_tool_index",
        "region_index",
        "element_bitmask",
        "die_peak_positions",
        "die_chemical_composition",
        "die_x",
        "die_y",
        "die_z",
        "thickness",
        "temperature",
        "split_2nd_model",
        "relative_strength",
        "mean_intensity_single_region",
        "mean_intensity_single_die",
        "relative_intensity_single_region",
        "total_flux_single_region",
        "mean_flux_across_regions_single_die",
        "total_flux_single_die",
        "mean_flux_across_dies_single_measurement",
        "total_flux_single_measurement",
        "total_flux_single_die_standardized",
        "time_standardized",
        "t7_elapsed_hours",
    }
)

_STAGE_1_CORE_RAW_COLS: frozenset[str] = frozenset(
    {
        "spectrum_index",
        "subject",
        "recipe",
        "tool",
        "measurement_id",
        "t7_code",
        "time",
        "die",
        "die_x",
        "die_y",
        "die_z",
        "region",
        "n_points",
        "thickness",
        "temperature",
    }
)

_STAGE_1_SYNTHETIC_EXTRA_COLS: frozenset[str] = frozenset(
    {
        "relative_strength",
        "scale_tool",
        "scale_time",
        "scale_die",
        "scale_total",
    }
)

STAGE_COLUMN_CONTRACTS: Mapping[str, StageColumnContract] = MappingProxyType(
    {
        "stage_1_generation": StageColumnContract(
            stage_id="stage_1_generation",
            requires=frozenset(),
            produces=_STAGE_1_CORE_RAW_COLS,
            optional_produces=_STAGE_1_SYNTHETIC_EXTRA_COLS,
        ),
        "stage_1_raw_ingestion": StageColumnContract(
            stage_id="stage_1_raw_ingestion",
            requires=frozenset(),
            produces=_STAGE_1_CORE_RAW_COLS,
            optional_produces=_STAGE_1_SYNTHETIC_EXTRA_COLS,
        ),
        "stage_1_fluctuated_spectra": StageColumnContract(
            stage_id="stage_1_fluctuated_spectra",
            requires=_STAGE_1_CORE_RAW_COLS,
            produces=frozenset(),
        ),
        "stage_1_spline_interpolation": StageColumnContract(
            stage_id="stage_1_spline_interpolation",
            requires=_STAGE_1_CORE_RAW_COLS,
            produces=frozenset(),
            updates=frozenset({"n_points"}),
        ),
        "stage_1_nan_padding": StageColumnContract(
            stage_id="stage_1_nan_padding",
            requires=_STAGE_1_CORE_RAW_COLS,
            produces=frozenset(),
        ),
        "stage_2_pairing": StageColumnContract(
            stage_id="stage_2_pairing",
            requires=frozenset(
                {
                    "tool",
                    "measurement_id",
                    "time",
                    "die",
                    "region",
                    "spectrum_index",
                }
            ),
            produces=frozenset(
                {
                    "target_tool",
                    "target_measurement_id",
                    "target_spectrum_index",
                    "target_time",
                    "time_diff_hours",
                }
            ),
            optional_produces=frozenset({"target_t7_code", "target_recipe"}),
        ),
        "stage_3_splitting": StageColumnContract(
            stage_id="stage_3_splitting",
            requires=frozenset(
                {
                    "measurement_id",
                    "target_measurement_id",
                    "tool",
                    "target_tool",
                }
            ),
            produces=frozenset({"split"}),
            optional_produces=frozenset({"split_2nd_model"}),
        ),
        "stage_3_raw_quantification": StageColumnContract(
            stage_id="stage_3_raw_quantification",
            requires=frozenset(
                {"spectrum_index", "measurement_id", "die", "region"}
            ),
            produces=frozenset(
                {
                    "net_area_raw",
                    "area_raw",
                    "atomic_percentage_raw",
                    "net_area",
                    "area",
                    "atomic_percentage",
                }
            ),
        ),
        "stage_4a_noise_analysis": StageColumnContract(
            stage_id="stage_4a_noise_analysis",
            requires=frozenset(
                {"spectrum_index", "measurement_id", "die", "region"}
            ),
            produces=frozenset(
                {
                    "noise_analysis_index",
                    "gp_noise_sigma",
                    "gp_snr",
                    "gp_lengthscale",
                }
            ),
        ),
        "stage_4b_denoise": StageColumnContract(
            stage_id="stage_4b_denoise",
            requires=frozenset(
                {
                    "spectrum_index",
                    "measurement_id",
                    "die",
                    "region",
                    "net_area_raw",
                    "area_raw",
                    "net_area",
                    "area",
                    "atomic_percentage",
                }
            ),
            produces=frozenset(
                {
                    "net_area_denoised",
                    "area_denoised",
                    "atomic_percentage_denoised",
                }
            ),
            updates=frozenset({"net_area", "area", "atomic_percentage"}),
        ),
        "stage_5a_preprocess": StageColumnContract(
            stage_id="stage_5a_preprocess",
            requires=frozenset(
                {"spectrum_index", "measurement_id", "die", "region", "tool", "split"}
            ),
            produces=frozenset(
                {
                    "mean_intensity_single_region",
                    "mean_intensity_single_die",
                    "relative_intensity_single_region",
                    "total_flux_single_region",
                    "mean_flux_across_regions_single_die",
                    "total_flux_single_die",
                    "mean_flux_across_dies_single_measurement",
                    "total_flux_single_measurement",
                    "die_index",
                    "source_tool_index",
                    "target_tool_index",
                    "region_index",
                    "element_bitmask",
                    "die_peak_positions",
                    "time_standardized",
                    "total_flux_single_die_standardized",
                }
            ),
            optional_produces=frozenset(
                {"die_chemical_composition", "t7_elapsed_hours"}
            ),
        ),
        "stage_5b_normalization": StageColumnContract(
            stage_id="stage_5b_normalization",
            requires=frozenset(
                {
                    "spectrum_index",
                    "measurement_id",
                    "die",
                    "region",
                    "net_area",
                    "area",
                    "atomic_percentage",
                }
            ),
            produces=frozenset({"normalization_scale"}),
            updates=frozenset({"net_area", "area", "atomic_percentage"}),
        ),
        "stage_5c_standardization": StageColumnContract(
            stage_id="stage_5c_standardization",
            requires=frozenset({"spectrum_index", "split", "tool"}),
            produces=frozenset({"intensity_standardization_rms"}),
            updates=frozenset({"net_area", "area"}),
        ),
        "stage_10_prediction": StageColumnContract(
            stage_id="stage_10_prediction",
            requires=frozenset(
                {
                    "spectrum_index",
                    "measurement_id",
                    "tool",
                    "target_tool",
                    "die",
                    "region",
                    "split",
                }
            ),
            produces=_STAGE_10_REQUIRED_PRODUCES,
            optional_produces=_STAGE_10_OPTIONAL_PRODUCES,
            replaces_metadata=True,
        ),
        "stage_11_residual_prediction": StageColumnContract(
            stage_id="stage_11_residual_prediction",
            requires=frozenset(
                {
                    "spectrum_index",
                    "measurement_id",
                    "die",
                    "region",
                    "split_2nd_model",
                    "net_area",
                    "area",
                    "atomic_percentage",
                }
            ),
            produces=frozenset(),
            updates=frozenset({"net_area", "area", "atomic_percentage"}),
        ),
    }
)


def validate_stage_transition(
    stage_id: str,
    cols_before: Iterable[str],
    cols_after: Iterable[str],
) -> None:
    """Validate df_meta columns against the declared StageColumnContract."""
    if stage_id not in STAGE_COLUMN_CONTRACTS:
        raise KeyError(
            f"Unknown stage_id {stage_id!r}; expected one of "
            f"{sorted(STAGE_COLUMN_CONTRACTS)}."
        )
    contract = STAGE_COLUMN_CONTRACTS[stage_id]
    before = frozenset(cols_before)
    after = frozenset(cols_after)

    missing_required = sorted(contract.requires - before)
    if missing_required:
        raise ValueError(
            f"Stage '{stage_id}' missing required input df_meta column(s): "
            f"{missing_required}."
        )
    missing_produced = sorted(contract.produces - after)
    if missing_produced:
        raise ValueError(
            f"Stage '{stage_id}' did not produce declared df_meta column(s): "
            f"{missing_produced}."
        )

    allowed = contract.produces | contract.optional_produces
    if contract.replaces_metadata:
        undeclared = sorted(after - allowed)
        if undeclared:
            raise ValueError(
                f"Stage '{stage_id}' emitted undeclared replacement df_meta "
                f"column(s): {undeclared}."
            )
        return

    dropped = sorted(before - after)
    if dropped:
        raise ValueError(
            f"Stage '{stage_id}' unexpectedly dropped df_meta column(s): "
            f"{dropped}."
        )
    undeclared_added = sorted((after - before) - allowed)
    if undeclared_added:
        raise ValueError(
            f"Stage '{stage_id}' added undeclared df_meta column(s): "
            f"{undeclared_added}."
        )
