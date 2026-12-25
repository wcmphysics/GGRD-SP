"""Data diagnostic analyses and plots for hidden cross-tool dependencies."""

from diagnostics.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_ratio_variance_decomposition,
    compute_spot_distance_spread_summary,
)
from diagnostics.plot_intensity_ratio import (
    plot_all_ratio_spectral_overlays,
    plot_intensity_ratio_diagnostics,
    plot_ratio_calendar_timeline,
    plot_ratio_spatial_xy,
    plot_ratio_spectral_overlay,
    plot_ratio_t7_reuse_and_residuals,
    plot_ratio_variance_decomposition,
    plot_ratio_vs_signed_time_diff,
)
from diagnostics.plot_specs import (
    get_diagnostic_plot_specs,
    prepare_shared_diagnostic_ratios,
)
from diagnostics.plot_spot_overlap import (
    plot_overlap_binned_spread,
    plot_overlap_delta_xy_map,
    plot_overlap_distance_by_order,
    plot_overlap_distance_vs_time,
    plot_overlap_multiregion_and_shape,
    plot_overlap_prior_shot_distance,
    plot_spot_overlap_diagnostics,
)

__all__ = [
    "compute_paired_intensity_ratios",
    "compute_ratio_variance_decomposition",
    "compute_spot_distance_spread_summary",
    "get_diagnostic_plot_specs",
    "plot_all_ratio_spectral_overlays",
    "plot_intensity_ratio_diagnostics",
    "plot_overlap_binned_spread",
    "plot_overlap_delta_xy_map",
    "plot_overlap_distance_by_order",
    "plot_overlap_distance_vs_time",
    "plot_overlap_multiregion_and_shape",
    "plot_overlap_prior_shot_distance",
    "plot_ratio_calendar_timeline",
    "plot_ratio_spatial_xy",
    "plot_ratio_spectral_overlay",
    "plot_ratio_t7_reuse_and_residuals",
    "plot_ratio_variance_decomposition",
    "plot_ratio_vs_signed_time_diff",
    "plot_spot_overlap_diagnostics",
    "prepare_shared_diagnostic_ratios",
]
