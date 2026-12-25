"""Visualization module for GGRD-SP spectral analysis and model diagnostics."""

from visualization.dispatcher import (
    DEFAULT_PLOT_TOGGLES,
    dispatch_visualizations,
)
from visualization.plot_denoise_comparison import plot_denoise_comparison
from visualization.plot_energy_shift import (
    plot_energy_shift_diagnostics,
    plot_energy_shift_vs_die,
    plot_energy_shift_vs_time,
    plot_target_vs_source_peak_energy,
)
from visualization.plot_fourier_comparison import (
    plot_fourier_comparison,
    select_comparison_spectrum,
)
from visualization.plot_gp_flux import (
    plot_gp_die_flux_timeline,
    plot_gp_flux_kernel_contributions,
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
from visualization.plot_regional_distribution import (
    plot_regional_spectrum_distribution,
)
from visualization.plot_spectral import (
    plot_regional_spectra,
    plot_sliding_window_slices,
    plot_tool_comparison,
)
from visualization.plot_split_distribution import (
    plot_split_spectrum_distribution,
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
    "get_registered_plots",
    "has_paired_split_session",
    "plot_atomic_percentage_distributions",
    "plot_atomic_percentage_mae",
    "plot_denoise_atomic_percentage_mae",
    "plot_denoise_comparison",
    "plot_denoise_spectrum_comparison",
    "plot_energy_shift_diagnostics",
    "plot_energy_shift_vs_die",
    "plot_energy_shift_vs_time",
    "plot_flux_and_averaged_intensity_vs_time",
    "plot_fourier_comparison",
    "plot_gp_die_flux_timeline",
    "plot_gp_flux_kernel_contributions",
    "plot_gp_hyperparameter_convergence",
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
    "register_plot",
    "select_comparison_spectrum",
]
