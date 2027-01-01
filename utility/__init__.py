"""Utility module for GGRD-SP spectral processing and synthetic data."""

from typing import Any

from schemas.model_specs import NO_SLIDING_WINDOW_MODEL_TYPES
from utility.config_loader import (
    list_available_experiments,
    load_config,
    load_yaml,
    resolve_experiment_path,
    resolve_pipeline_config,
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
from utility.material_profiles import (
    BUILTIN_MATERIAL_PROFILES,
    BUILTIN_MATERIAL_STRENGTHS,
    compute_intrinsic_profile_max,
    resolve_material_region_profile,
    resolve_material_region_strength,
)
from utility.normalization import normalize_spectral_data
from utility.pairing import (
    get_default_pairing_config,
    pair_source_target_spectra,
)
from utility.patching import (
    calculate_window_points,
    compute_sliding_window_plot_data,
    compute_sliding_window_plot_data_for_bundle,
    extract_sliding_windows,
    reconstruct_from_patches,
)
from utility.preprocessing import preprocess
from utility.pseudo_measurement import (
    build_pseudo_measurement_metadata,
    generate_pseudo_measurements,
    generate_tool_timeline,
    get_default_measurement_config,
    ingest_raw_ragged_spectra,
    interpolate_ragged_spectra_to_common_grids,
    pad_ragged_spectra_to_bundle,
    synthesize_fluctuated_raw_spectra,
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
from utility.region_resolution import (
    resolve_non_anchor_regions,
    resolve_regions,
)
from utility.reporting import format_split_comparison_table
from utility.run_output import (
    TeeTerminalLogger,
    bind_run_output_directory,
    create_run_output_directory,
    get_git_revision_info,
    initialize_run,
    save_resolved_config_snapshot,
    save_run_metric_tables,
)
from utility.seeding import make_torch_generator, seed_random_generators
from utility.shirley import (
    calculate_shirley_background,
    calculate_shirley_backgrounds_batch,
    determine_shirley_endpoints,
)
from utility.splitting import split_measurement_sessions
from utility.stage_runners import (
    build_stage14_plan,
    compute_stage13_quantification,
    prepare_stage14_utility_payloads,
    run_stage1_fluctuated_raw_spectra,
    run_stage1_nan_padding,
    run_stage1_raw_ingestion,
    run_stage1_recipe_region_metadata,
    run_stage1_spline_grid_interpolation,
    run_stage2_pairing,
    run_stage3_splitting,
    run_stage5_preprocessing,
    run_stage12_evaluation,
    run_stage13_quantification,
    save_stage13_metric_tables,
)
from utility.standardize import (
    fit_intensity_standardization,
    inverse_standardize_spectral_intensity,
    restore_prediction_standardization,
    standardize_spectral_intensity,
)

__all__ = [
    # Config loading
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
    "initialize_run",
    "save_resolved_config_snapshot",
    "save_run_metric_tables",
    # Pipeline stage runners
    "build_stage14_plan",
    "compute_stage13_quantification",
    "prepare_stage14_utility_payloads",
    "run_stage1_fluctuated_raw_spectra",
    "run_stage1_nan_padding",
    "run_stage1_raw_ingestion",
    "run_stage1_recipe_region_metadata",
    "run_stage1_spline_grid_interpolation",
    "run_stage2_pairing",
    "run_stage3_splitting",
    "run_stage5_preprocessing",
    "run_stage12_evaluation",
    "run_stage13_quantification",
    "save_stage13_metric_tables",
    # Data generation
    "BUILTIN_MATERIAL_PROFILES",
    "BUILTIN_MATERIAL_STRENGTHS",
    "build_pseudo_measurement_metadata",
    "compute_intrinsic_profile_max",
    "interpolate_ragged_spectra_to_common_grids",
    "pad_ragged_spectra_to_bundle",
    "resolve_material_region_profile",
    "resolve_material_region_strength",
    "generate_pseudo_measurements",
    "generate_tool_timeline",
    "get_default_measurement_config",
    "ingest_raw_ragged_spectra",
    "synthesize_fluctuated_raw_spectra",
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
    "restore_prediction_standardization",
    "pair_source_target_spectra",
    "get_default_pairing_config",
    "split_measurement_sessions",
    "make_torch_generator",
    "seed_random_generators",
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
    "match_prediction_source_target_indices",
]

_CONFIG_CLI_EXPORTS = frozenset({"list_experiments", "show_config", "diff_configs", "validate_experiments"})


def __getattr__(name: str) -> Any:
    """Lazily expose config_cli helpers to avoid RuntimeWarning on -m."""
    if name in _CONFIG_CLI_EXPORTS:
        from utility import config_cli

        return getattr(config_cli, name)
    raise AttributeError(f"module 'utility' has no attribute {name!r}")
