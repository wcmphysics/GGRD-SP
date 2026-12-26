"""Utility module for GGRD-SP spectral processing and synthetic data.
"""

from utility.bundle import SpectralDataBundle
from utility.contracts import (
    DatasetBundle,
    DatasetEncodingSpec,
    DenoiseComparisonResult,
    DenoiseResult,
    DiagnosticsResult,
    FourierComparisonData,
    FourierFilterComparisonEntry,
    GPFluxResult,
    GPHyperparameterConvergenceResult,
    NoiseAnalysisResult,
    NormalizationResult,
    PreprocessResult,
    RegionTrainResult,
    SavgolComparisonData,
    SavgolFilterComparisonEntry,
    SecondStageResult,
    ShirleyBackgroundPlotData,
    ShirleyPanelData,
    SlidingWindowPlotData,
    SplitResult,
    StandardizationResult,
    TrainedModelEntry,
    TrainingResult,
    VisualizationInputs,
    WaveletComparisonData,
    WaveletFilterComparisonEntry,
)
from utility.region_resolution import (
    resolve_non_anchor_regions,
    resolve_regions,
)
from utility.config_loader import (
    NO_SLIDING_WINDOW_MODEL_TYPES,
    list_available_experiments,
    load_config,
    load_yaml,
    resolve_experiment_path,
    resolve_pipeline_config,
)
from utility.run_output import (
    TeeTerminalLogger,
    bind_run_output_directory,
    create_run_output_directory,
    get_git_revision_info,
    save_resolved_config_snapshot,
    save_run_metric_tables,
)
from utility.energy_shift import (
    compute_paired_energy_shifts,
    estimate_peak_energy,
)
from utility.evaluation import (
    calculate_prediction_metrics,
    format_side_by_side_metrics,
    match_prediction_source_target_indices,
)
from utility.flux_and_intensity import (
    calculate_flux_and_intensity,
    calculate_standardized_time,
    compute_die_total_flux,
    integrate_spectral_flux,
    standardize_metadata_features,
    trapezoid_integral,
)
from utility.normalization import normalize_spectral_data
from utility.standardize import (
    fit_intensity_standardization,
    inverse_standardize_spectral_intensity,
    standardize_spectral_intensity,
)
from utility.pairing import (
    get_default_pairing_config,
    pair_source_target_spectra,
)
from utility.preprocessing import preprocess
from utility.reporting import format_split_comparison_table
from utility.shirley import (
    calculate_shirley_background,
    calculate_shirley_backgrounds_batch,
    determine_shirley_endpoints,
)
from utility.splitting import split_measurement_sessions
from utility.patching import (
    calculate_window_points,
    compute_sliding_window_plot_data,
    compute_sliding_window_plot_data_for_bundle,
    extract_sliding_windows,
    reconstruct_from_patches,
)
from utility.material_profiles import (
    BUILTIN_MATERIAL_PROFILES,
    BUILTIN_MATERIAL_STRENGTHS,
    compute_intrinsic_profile_max,
    resolve_material_region_profile,
    resolve_material_region_strength,
)
from utility.pseudo_measurement import (
    generate_pseudo_measurements,
    generate_tool_timeline,
    get_default_measurement_config,
)
from utility.quantification import (
    calculate_atomic_percentage_split_statistics,
    calculate_atomic_percentages,
    compare_denoised_atomic_percentages,
    compute_shirley_background_plot_data,
    format_side_by_side_atomic_percentages,
    get_default_quantification_config,
    load_rsf_table,
    populate_bundle_quantification_columns,
    recompute_active_atomic_percentage_from_area,
)

__all__ = [
    # Config loading
    "SpectralDataBundle",
    "DatasetBundle",
    "DatasetEncodingSpec",
    "DenoiseComparisonResult",
    "DenoiseResult",
    "DiagnosticsResult",
    "FourierComparisonData",
    "FourierFilterComparisonEntry",
    "GPFluxResult",
    "GPHyperparameterConvergenceResult",
    "NoiseAnalysisResult",
    "NormalizationResult",
    "PreprocessResult",
    "RegionTrainResult",
    "SavgolComparisonData",
    "SavgolFilterComparisonEntry",
    "SecondStageResult",
    "ShirleyBackgroundPlotData",
    "ShirleyPanelData",
    "SlidingWindowPlotData",
    "SplitResult",
    "StandardizationResult",
    "TrainedModelEntry",
    "TrainingResult",
    "VisualizationInputs",
    "WaveletComparisonData",
    "WaveletFilterComparisonEntry",
    "resolve_non_anchor_regions",
    "resolve_regions",
    "load_yaml",
    "load_config",
    "resolve_pipeline_config",
    "resolve_experiment_path",
    "list_available_experiments",
    "NO_SLIDING_WINDOW_MODEL_TYPES",
    # Config inspection / notebook helpers
    "list_experiments",
    "show_config",
    "diff_configs",
    "validate_experiments",
    # Per-run output management
    "TeeTerminalLogger",
    "bind_run_output_directory",
    "create_run_output_directory",
    "get_git_revision_info",
    "save_resolved_config_snapshot",
    "save_run_metric_tables",
    # Data generation
    "BUILTIN_MATERIAL_PROFILES",
    "BUILTIN_MATERIAL_STRENGTHS",
    "compute_intrinsic_profile_max",
    "resolve_material_region_profile",
    "resolve_material_region_strength",
    "generate_pseudo_measurements",
    "generate_tool_timeline",
    "get_default_measurement_config",
    # Flux & Intensity
    "calculate_flux_and_intensity",
    "calculate_standardized_time",
    "standardize_metadata_features",
    "integrate_spectral_flux",
    "trapezoid_integral",
    "compute_die_total_flux",
    # Normalization & Pairing
    "normalize_spectral_data",
    "fit_intensity_standardization",
    "standardize_spectral_intensity",
    "inverse_standardize_spectral_intensity",
    "pair_source_target_spectra",
    "get_default_pairing_config",
    "split_measurement_sessions",
    "preprocess",
    "format_split_comparison_table",
    # Quantification
    "calculate_shirley_background",
    "calculate_shirley_backgrounds_batch",
    "determine_shirley_endpoints",
    "calculate_atomic_percentages",
    "calculate_atomic_percentage_split_statistics",
    "compare_denoised_atomic_percentages",
    "compute_shirley_background_plot_data",
    "format_side_by_side_atomic_percentages",
    "get_default_quantification_config",
    "load_rsf_table",
    "populate_bundle_quantification_columns",
    "recompute_active_atomic_percentage_from_area",
    # Patching
    "calculate_window_points",
    "compute_sliding_window_plot_data",
    "compute_sliding_window_plot_data_for_bundle",
    "extract_sliding_windows",
    "reconstruct_from_patches",
    # Metrics
    "compute_paired_energy_shifts",
    "estimate_peak_energy",
    "calculate_prediction_metrics",
    "format_side_by_side_metrics",
]

_CONFIG_CLI_EXPORTS = frozenset(
    {"list_experiments", "show_config", "diff_configs", "validate_experiments"}
)


def __getattr__(name: str):
    """Lazily expose config_cli helpers to avoid RuntimeWarning on -m."""
    if name in _CONFIG_CLI_EXPORTS:
        from utility import config_cli

        return getattr(config_cli, name)
    raise AttributeError(f"module 'utility' has no attribute {name!r}")
