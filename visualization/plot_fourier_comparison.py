"""Standalone comparison of Fourier denoising settings."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.signal import butter, freqz

from denoise.fourier import denoise_spectrum_fourier
from utility.bundle import SpectralDataBundle
from visualization.common import save_figure


def select_comparison_spectrum(
    data: SpectralDataBundle,
    selector: dict[str, Any],
    label: str = "Comparison",
) -> tuple[np.ndarray, np.ndarray]:
    """Select exactly one spectrum (raw, energies) and strip padding."""
    if not isinstance(data, SpectralDataBundle):
        raise TypeError(
            "select_comparison_spectrum requires a SpectralDataBundle, "
            f"got {type(data).__name__}."
        )
    intensity, energy, metadata = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    matches = metadata
    for key in ("measurement_id", "die", "region"):
        matches = matches[matches[key] == selector[key]]
    if len(matches) != 1:
        raise ValueError(
            f"{label} plot spectrum {selector} matched {len(matches)} rows; "
            "expected exactly one."
        )
    row = matches.iloc[0]
    index, num_points = int(row["spectrum_index"]), int(row["n_points"])
    return intensity[index, :num_points], energy[index, :num_points]


def plot_fourier_comparison(data: SpectralDataBundle, config: dict) -> None:
    """Save a comparison of filter responses and smoothed spectra."""
    if not isinstance(data, SpectralDataBundle):
        raise TypeError(
            "plot_fourier_comparison requires a SpectralDataBundle, "
            f"got {type(data).__name__}."
        )
    raw, energies = select_comparison_spectrum(
        data, config["spectrum"], label="Fourier"
    )
    frequencies = np.arange(len(raw)) / max(len(raw) - 1, 1)
    physical_frequencies = np.arange(len(raw)) / len(raw)
    coefficients = np.abs(dct(raw, type=2, norm="ortho"))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    coefficient_axis = axes[0].twinx()
    coefficient_axis.plot(physical_frequencies, coefficients, color="0.7", alpha=0.7,
                          label="DCT magnitude")
    axes[1].plot(energies, raw, color="black", alpha=0.6, label="Raw")

    # Match each response with its independently filtered spectrum.
    for settings in config["filters"]:
        cutoff = settings["cutoff_ratio"]
        order = settings["filter_order"]
        kind = settings["filter_type"]
        if kind == "dct":
            response = 1 / (1 + (frequencies / cutoff) ** (2 * order))
            marker = cutoff * (len(raw) - 1) / len(raw)
        else:
            numerator, denominator = butter(order, cutoff)
            _, transfer = freqz(numerator, denominator, worN=physical_frequencies * np.pi)
            response = np.abs(transfer) ** 2
            marker = cutoff
        label = f"{kind}: cutoff={cutoff:g}, order={order}"
        line, = axes[0].plot(physical_frequencies, response, label=label)
        axes[0].axvline(marker, color=line.get_color(), linestyle=":", alpha=0.6)
        filtered, _, _ = denoise_spectrum_fourier(raw, energies, settings)
        axes[1].plot(energies, filtered, color=line.get_color(), label=label)
    axes[0].set(title="Gain (Butterworth ignores edge effects)",
                xlabel="Frequency / Nyquist", ylabel="Filter gain", ylim=(0, 1.05))
    coefficient_axis.set_ylabel("DCT coefficient magnitude")
    axes[1].set(xlabel="Binding energy (eV)", ylabel="Intensity")
    axes[0].legend()
    coefficient_axis.legend(loc="lower right")
    axes[1].legend()
    save_figure(
        figure, {"save_path": config["output_path"]}, default_dpi=150
    )
    plt.close(figure)
