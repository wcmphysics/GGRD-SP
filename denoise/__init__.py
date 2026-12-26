"""Spectral noise analysis and denoising package for GGRD-SP."""

from denoise.common import (
    run_batch_denoise,
    select_denoise_rows,
    summarize_denoised_spectrum,
)
from denoise.comparison import (
    compute_denoise_comparison_data,
    compute_fourier_comparison_data,
    compute_gp_hyperparameter_convergence_data,
    select_comparison_spectrum,
)
from denoise.fourier import (
    denoise_batch_fourier,
    denoise_spectrum_fourier,
    get_default_fourier_config,
)
from denoise.gp import (
    SpectrumExactGPModel,
    create_mean_and_confidence_curves,
    denoise_batch_gp,
    denoise_spectrum_gp,
    fit_regional_spectrum_by_gp,
    get_default_gp_denoise_config,
    trace_gp_hyperparameter_convergence,
)
from denoise.orchestration import (
    denoise_regional_spectra,
    get_default_denoise_config,
    get_default_noise_analysis_config,
    perform_spectral_noise_analysis,
    prepare_stage14_denoise_payloads,
    run_stage4_noise_and_denoise,
)
from denoise.savgol import (
    denoise_batch_savgol,
    denoise_spectrum_savgol,
    get_default_savgol_config,
)
from denoise.wavelet import (
    denoise_batch_wavelet,
    denoise_spectrum_wavelet,
    get_default_wavelet_config,
)

__all__ = [
    # Common
    "run_batch_denoise",
    "select_denoise_rows",
    "summarize_denoised_spectrum",
    # Savitzky-Golay
    "get_default_savgol_config",
    "denoise_spectrum_savgol",
    "denoise_batch_savgol",
    # Wavelet
    "get_default_wavelet_config",
    "denoise_spectrum_wavelet",
    "denoise_batch_wavelet",
    # Fourier / Butterworth
    "get_default_fourier_config",
    "denoise_spectrum_fourier",
    "denoise_batch_fourier",
    # Gaussian Process
    "SpectrumExactGPModel",
    "get_default_gp_denoise_config",
    "fit_regional_spectrum_by_gp",
    "create_mean_and_confidence_curves",
    "trace_gp_hyperparameter_convergence",
    "denoise_spectrum_gp",
    "denoise_batch_gp",
    # Orchestration
    "get_default_noise_analysis_config",
    "perform_spectral_noise_analysis",
    "get_default_denoise_config",
    "denoise_regional_spectra",
    "run_stage4_noise_and_denoise",
    "prepare_stage14_denoise_payloads",
    # Comparison & convergence precomputation
    "select_comparison_spectrum",
    "compute_fourier_comparison_data",
    "compute_denoise_comparison_data",
    "compute_gp_hyperparameter_convergence_data",
]
