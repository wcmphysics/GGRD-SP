"""Pure renderer for Fourier and Butterworth denoising comparison figures."""

from typing import Any

import matplotlib.pyplot as plt

from schemas.contracts import FourierComparisonData
from visualization.common import save_figure

__all__ = [
    "plot_fourier_comparison",
]


def plot_fourier_comparison(data: FourierComparisonData, config: dict[str, Any] | None = None) -> plt.Figure:
    """Build (and optionally save) filter responses and smoothed spectra."""
    if not isinstance(data, FourierComparisonData):
        raise TypeError(f"plot_fourier_comparison requires a FourierComparisonData, got {type(data).__name__}.")
    # Set up gain/DCT dual axis on the left and raw spectrum on the right.
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    coefficient_axis = axes[0].twinx()
    coefficient_axis.plot(
        data.physical_frequencies,
        data.dct_magnitude,
        color="0.7",
        alpha=0.7,
        label="DCT magnitude",
    )
    axes[1].plot(data.energy, data.raw, color="black", alpha=0.6, label="Raw")

    # Overlay theoretical filter gain curves and filtered spectra.
    for entry in data.entries:
        (line,) = axes[0].plot(data.physical_frequencies, entry.response, label=entry.label)
        axes[0].axvline(entry.marker, color=line.get_color(), linestyle=":", alpha=0.6)
        axes[1].plot(
            data.energy,
            entry.filtered,
            color=line.get_color(),
            label=entry.label,
        )

    axes[0].set(
        title="Gain (Butterworth ignores edge effects)",
        xlabel="Frequency / Nyquist",
        ylabel="Filter gain",
        ylim=(0, 1.05),
    )
    coefficient_axis.set_ylabel("DCT coefficient magnitude")
    axes[1].set(xlabel="Binding energy (eV)", ylabel="Intensity")
    axes[0].legend()
    coefficient_axis.legend(loc="lower right")
    axes[1].legend()
    cfg = config or {}
    out_path = cfg.get("output_path")
    if out_path:
        save_figure(figure, {"save_path": out_path}, default_dpi=150)
        plt.close(figure)
    return figure
