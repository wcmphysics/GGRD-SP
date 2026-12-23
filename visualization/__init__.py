"""Visualization module for GGRD-SP spectral analysis and model diagnostics."""

from visualization.dispatcher import (
    DEFAULT_PLOT_TOGGLES,
    dispatch_visualizations,
)
from visualization.plot_evaluation import (
    plot_prediction_comparison,
    plot_regional_spectrum_distribution,
)
from visualization.plot_split_distribution import (
    plot_split_spectrum_distribution,
)
from visualization.plot_denoise_comparison import plot_denoise_comparison
from visualization.plot_energy_shift import (
    plot_energy_shift_diagnostics,
    plot_energy_shift_vs_die,
    plot_energy_shift_vs_time,
    plot_target_vs_source_peak_energy,
)
from visualization.plot_intensity_ratio import (
    plot_all_ratio_spectral_overlays,
    plot_intensity_ratio_diagnostics,
    plot_ratio_calendar_timeline,
    plot_ratio_spatial_xy,
    plot_ratio_spectral_overlay,
    plot_ratio_t7_reuse_and_residuals,
    plot_ratio_variance_decomposition,
    plot_ratio_vs_signed_time_diff,
)
from visualization.plot_spot_overlap import (
    plot_overlap_binned_spread,
    plot_overlap_delta_xy_map,
    plot_overlap_distance_by_order,
    plot_overlap_distance_vs_time,
    plot_overlap_multiregion_and_shape,
    plot_overlap_prior_shot_distance,
    plot_spot_overlap_diagnostics,
)
from visualization.plot_fourier_comparison import plot_fourier_comparison
from visualization.plot_gp_flux_components import plot_gp_flux_kernel_contributions
from visualization.plot_noise_analysis import (
    plot_denoise_atomic_percentage_mae,
    plot_denoise_spectrum_comparison,
    plot_gp_hyperparameter_convergence,
    plot_spectral_noise_analysis,
)
from visualization.plot_quantification import (
    plot_atomic_percentage_distributions,
    plot_atomic_percentage_mae,
    plot_shirley_background,
)
from visualization.plot_spectral import (
    plot_regional_spectra,
    plot_sliding_window_slices,
    plot_tool_comparison,
)
from visualization.plot_timeline import (
    plot_flux_and_averaged_intensity_vs_time,
    plot_gp_die_flux_timeline,
    plot_max_intensity_vs_time,
    plot_normalized_max_intensity_vs_time,
    plot_pairing_timeline,
)
from visualization.plot_training import plot_training_history

__all__ = [
    "DEFAULT_PLOT_TOGGLES",
    "dispatch_visualizations",
    "plot_denoise_atomic_percentage_mae",
    "plot_denoise_comparison",
    "plot_energy_shift_diagnostics",
    "plot_energy_shift_vs_die",
    "plot_energy_shift_vs_time",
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
    "plot_fourier_comparison",
    "plot_gp_flux_kernel_contributions",
    "plot_denoise_spectrum_comparison",
    "plot_gp_hyperparameter_convergence",
    "plot_spectral_noise_analysis",
    "plot_atomic_percentage_distributions",
    "plot_atomic_percentage_mae",
    "plot_flux_and_averaged_intensity_vs_time",
    "plot_gp_die_flux_timeline",
    "plot_max_intensity_vs_time",
    "plot_normalized_max_intensity_vs_time",
    "plot_pairing_timeline",
    "plot_prediction_comparison",
    "plot_regional_spectra",
    "plot_regional_spectrum_distribution",
    "plot_shirley_background",
    "plot_sliding_window_slices",
    "plot_split_spectrum_distribution",
    "plot_target_vs_source_peak_energy",
    "plot_tool_comparison",
    "plot_training_history",
]
