"""Cross-region delta-E model-metric benchmark package."""

from benchmarks.delta_e_benchmark import (
    DEFAULT_MODEL_SPECS,
    DEFAULT_RATIOS,
    DEFAULT_RECEPTIVE_FIELD_OVERRIDES,
    DEFAULT_REGION_ORDER,
    ENERGY_INPUT_MODEL_SPECS,
    UNIFIED_VS_REGIONAL_MODEL_SPECS,
    get_default_delta_e_benchmark_config,
    run_delta_e_benchmark,
)
from benchmarks.plot_delta_e_benchmark import (
    generate_delta_e_benchmark_plots,
    plot_film_ablation_heatmap,
    plot_metric_vs_delta_e_ratio,
    plot_per_region_error_vs_delta_e,
)

__all__ = [
    "DEFAULT_MODEL_SPECS",
    "DEFAULT_RATIOS",
    "DEFAULT_RECEPTIVE_FIELD_OVERRIDES",
    "DEFAULT_REGION_ORDER",
    "ENERGY_INPUT_MODEL_SPECS",
    "UNIFIED_VS_REGIONAL_MODEL_SPECS",
    "generate_delta_e_benchmark_plots",
    "get_default_delta_e_benchmark_config",
    "plot_film_ablation_heatmap",
    "plot_metric_vs_delta_e_ratio",
    "plot_per_region_error_vs_delta_e",
    "run_delta_e_benchmark",
]
