"""Pure renderers explaining Fourier, Savgol, and wavelet filtering."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from utility.contracts import (
    DenoiseComparisonResult,
    SavgolComparisonData,
    WaveletComparisonData,
)
from visualization.common import save_figure
from visualization.plot_fourier_comparison import plot_fourier_comparison

__all__ = [
    "plot_denoise_comparison",
]


def _plot_savgol(data: SavgolComparisonData, path: Path) -> None:
    """Render local polynomial fits and their full-spectrum results."""
    # Draw raw spectrum overview and local window points around center.
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    axes[1].plot(data.energy, data.raw, color="black", alpha=0.5, label="Raw")
    axes[0].plot(
        data.window_energy,
        data.window_raw,
        "o-",
        color="black",
        alpha=0.5,
        label="Raw",
    )
    # Overlay each window's local fit and full smoothed spectrum.
    center_energy = data.energy[data.center_index]
    for entry in data.entries:
        (line,) = axes[0].plot(
            entry.section_energy, entry.local_fit, label=entry.label
        )
        axes[0].scatter(
            center_energy,
            entry.center_filtered,
            color=line.get_color(),
            zorder=4,
        )
        axes[1].plot(
            data.energy,
            entry.filtered,
            color=line.get_color(),
            label=entry.label,
        )
    axes[0].axvline(center_energy, color="0.5", linestyle=":")
    axes[0].set(
        title="Local polynomial fit (center marked)",
        xlabel="Binding energy (eV)",
        ylabel="Intensity",
    )
    axes[1].set(
        title="Smoothed spectrum",
        xlabel="Binding energy (eV)",
        ylabel="Intensity",
    )
    for axis in axes:
        axis.legend()
    save_figure(figure, {"save_path": str(path)}, default_dpi=150)
    plt.close(figure)


def _plot_wavelet(data: WaveletComparisonData, path: Path) -> None:
    """Render finest detail thresholding for each stationary wavelet entry."""
    count = len(data.entries)
    if count < 1:
        raise ValueError(
            "WaveletComparisonData requires at least one entry to plot."
        )
    # Allocate one detail subplot per setting beside the full spectrum panel.
    figure = plt.figure(
        figsize=(14, max(5, 2.7 * count)), constrained_layout=True
    )
    grid = figure.add_gridspec(count, 2)
    spectrum_axis = figure.add_subplot(grid[:, 1])
    spectrum_axis.plot(
        data.energy, data.raw, color="black", alpha=0.5, label="Raw"
    )
    # Plot each filtered spectrum alongside its pre/post detail coefficients.
    for index, entry in enumerate(data.entries):
        (line,) = spectrum_axis.plot(
            data.energy, entry.filtered, label=entry.label
        )
        axis = figure.add_subplot(grid[index, 0])
        axis.plot(data.energy, entry.detail, color="0.65", label="Before")
        axis.plot(
            data.energy,
            entry.reduced,
            color=line.get_color(),
            label="After",
        )
        axis.axhline(
            entry.threshold, color="black", linestyle=":", label="Threshold"
        )
        axis.axhline(-entry.threshold, color="black", linestyle=":")
        axis.set(
            title=entry.label + " — finest detail", ylabel="Coefficient"
        )
        if index == count - 1:
            axis.set_xlabel("Binding energy (eV)")
        axis.legend(loc="upper right")
    spectrum_axis.set(
        title="Smoothed spectrum",
        xlabel="Binding energy (eV)",
        ylabel="Intensity",
    )
    spectrum_axis.legend()
    save_figure(figure, {"save_path": str(path)}, default_dpi=150)
    plt.close(figure)


def plot_denoise_comparison(
    data: DenoiseComparisonResult, config: dict[str, Any]
) -> None:
    """Save separate figures comparing three denoising methods."""
    if not isinstance(data, DenoiseComparisonResult):
        raise TypeError(
            "plot_denoise_comparison requires a DenoiseComparisonResult, "
            f"got {type(data).__name__}."
        )
    output = Path(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    plot_fourier_comparison(
        data.fourier,
        {"output_path": str(output / "fourier_comparison.png")},
    )
    _plot_savgol(data.savgol, output / "savgol_comparison.png")
    _plot_wavelet(data.wavelet, output / "wavelet_comparison.png")
