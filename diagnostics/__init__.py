"""Data diagnostic computations, orchestration, and standalone benchmarks."""

from diagnostics.delta_e_benchmark import (
    DEFAULT_MODEL_SPECS,
    DEFAULT_RATIOS,
    DEFAULT_RECEPTIVE_FIELD_OVERRIDES,
    DEFAULT_REGION_ORDER,
    ENERGY_INPUT_MODEL_SPECS,
    UNIFIED_VS_REGIONAL_MODEL_SPECS,
    get_default_delta_e_benchmark_config,
    run_delta_e_benchmark,
)
from diagnostics.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_ratio_variance_decomposition,
    compute_spot_distance_spread_summary,
)
from diagnostics.orchestration import run_data_diagnostics

__all__ = [
    "DEFAULT_MODEL_SPECS",
    "DEFAULT_RATIOS",
    "DEFAULT_RECEPTIVE_FIELD_OVERRIDES",
    "DEFAULT_REGION_ORDER",
    "ENERGY_INPUT_MODEL_SPECS",
    "UNIFIED_VS_REGIONAL_MODEL_SPECS",
    "compute_paired_intensity_ratios",
    "compute_ratio_variance_decomposition",
    "compute_spot_distance_spread_summary",
    "get_default_delta_e_benchmark_config",
    "run_data_diagnostics",
    "run_delta_e_benchmark",
]
