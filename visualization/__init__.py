"""Visualization module for GGRD-SP spectral analysis and model diagnostics."""

from visualization.diagnostic_specs import get_diagnostic_plot_specs
from visualization.dispatcher import (
    DEFAULT_PLOT_TOGGLES,
    dispatch_visualizations,
    run_stage14_visualization,
)
from visualization.plot_denoise_comparison import plot_denoise_comparison
from visualization.plot_energy_shift import (
    plot_energy_shift_diagnostics,
    plot_energy_shift_vs_binding_energy,
    plot_energy_shift_vs_die,
    plot_energy_shift_vs_time,
    plot_target_vs_source_peak_energy,
)
from visualization.plot_exploded_spectra import plot_exploded_spectra
from visualization.plot_fourier_comparison import plot_fourier_comparison
from visualization.plot_gp_flux import (
    plot_gp_die_flux_timeline,
    plot_gp_flux_kernel_contributions,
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
from visualization.plot_intensity_timeline import (
    plot_flux_and_averaged_intensity_vs_time,
    plot_max_intensity_vs_time,
    plot_normalized_max_intensity_vs_time,
)
from visualization.plot_noise_analysis import (
    plot_denoise_atomic_percentage_mae,
    plot_denoise_spectrum_comparison,
    plot_gp_hyperparameter_convergence,
    plot_spectral_noise_analysis,
)
from visualization.plot_pairing import plot_pairing_timeline
from visualization.plot_prediction_comparison import (
    has_paired_split_session,
    plot_prediction_comparison,
)
from visualization.plot_quantification import (
    plot_atomic_percentage_distributions,
    plot_atomic_percentage_mae,
    plot_shirley_background,
)
from visualization.plot_ranked_spectrum_comparison import (
    plot_ranked_spectrum_comparison,
)
from visualization.plot_regional_distribution import (
    plot_regional_spectrum_distribution,
)
from visualization.plot_second_stage_comparison import (
    plot_second_stage_atomic_comparison,
    plot_second_stage_chebyshev_comparison,
    plot_second_stage_spectrum_comparison,
)
from visualization.plot_spectral import (
    plot_regional_spectra,
    plot_sliding_window_slices,
    plot_tool_comparison,
)
from visualization.plot_split_distribution import (
    plot_split_spectrum_distribution,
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
from visualization.plot_training import plot_training_history
from visualization.registry import (
    PLOT_REGISTRY,
    DispatchContext,
    PlotSpec,
    get_registered_plots,
    register_plot,
)

__all__ = [
    "DEFAULT_PLOT_TOGGLES",
    "DispatchContext",
    "PLOT_REGISTRY",
    "PlotSpec",
    "dispatch_visualizations",
    "run_stage14_visualization",
    "get_diagnostic_plot_specs",
    "get_registered_plots",
    "has_paired_split_session",
    "plot_all_ratio_spectral_overlays",
    "plot_atomic_percentage_distributions",
    "plot_atomic_percentage_mae",
    "plot_denoise_atomic_percentage_mae",
    "plot_denoise_comparison",
    "plot_denoise_spectrum_comparison",
    "plot_energy_shift_diagnostics",
    "plot_energy_shift_vs_binding_energy",
    "plot_energy_shift_vs_die",
    "plot_energy_shift_vs_time",
    "plot_exploded_spectra",
    "plot_flux_and_averaged_intensity_vs_time",
    "plot_fourier_comparison",
    "plot_gp_die_flux_timeline",
    "plot_gp_flux_kernel_contributions",
    "plot_gp_hyperparameter_convergence",
    "plot_intensity_ratio_diagnostics",
    "plot_max_intensity_vs_time",
    "plot_normalized_max_intensity_vs_time",
    "plot_overlap_binned_spread",
    "plot_overlap_delta_xy_map",
    "plot_overlap_distance_by_order",
    "plot_overlap_distance_vs_time",
    "plot_overlap_multiregion_and_shape",
    "plot_overlap_prior_shot_distance",
    "plot_pairing_timeline",
    "plot_prediction_comparison",
    "plot_ratio_calendar_timeline",
    "plot_ratio_spatial_xy",
    "plot_ratio_spectral_overlay",
    "plot_ratio_t7_reuse_and_residuals",
    "plot_ratio_variance_decomposition",
    "plot_ratio_vs_signed_time_diff",
    "plot_ranked_spectrum_comparison",
    "plot_regional_spectra",
    "plot_regional_spectrum_distribution",
    "plot_second_stage_atomic_comparison",
    "plot_second_stage_chebyshev_comparison",
    "plot_second_stage_spectrum_comparison",
    "plot_shirley_background",
    "plot_sliding_window_slices",
    "plot_spectral_noise_analysis",
    "plot_split_spectrum_distribution",
    "plot_spot_overlap_diagnostics",
    "plot_target_vs_source_peak_energy",
    "plot_tool_comparison",
    "plot_training_history",
    "register_plot",
]
