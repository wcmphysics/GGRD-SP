"""Posterior mean contributions of the die-flux GP covariance kernels."""

from typing import Any

import matplotlib.pyplot as plt

from utility.contracts import GPFluxResult
from visualization.common import (
    _format_gp_group_label,
    _resolve_gp_plot_die,
    save_figure,
    setup_subplot_grid,
)


def _resolve_gp_kernel_contributions(
    gp_result: GPFluxResult, die: int
) -> dict[Any, dict[str, Any] | None]:
    """Return cached kernel contributions or compute via gp_flux_analysis."""
    die_cache = gp_result.plot_data.get(int(die)) or {}
    cached = die_cache.get("kernel_contributions")
    if isinstance(cached, dict) and all(
        key in cached for key in gp_result.datasets
    ):
        return cached
    from models.gp_flux_analysis import compute_gp_kernel_contributions

    return compute_gp_kernel_contributions(gp_result, plot_die=int(die))


def _render_gp_kernel_panel(
    axis: plt.Axes,
    key: Any,
    contrib: dict[str, Any] | None,
    die: int,
    reference_date: str,
) -> None:
    """Render additive kernel contribution curves for a single GP group."""
    title_label = _format_gp_group_label(key)
    if contrib is None:
        axis.set_title(f"{title_label} (Die {die} - No Data)")
        return
    times = contrib["times"]
    axis.plot(times, contrib["baseline"], label="Baseline", linestyle="--")
    for label, values in contrib["terms"]:
        axis.plot(times, values, label=label)
    axis.plot(
        times,
        contrib["total"],
        color="black",
        linewidth=2,
        label="Total prediction",
    )
    axis.axhline(0, color="gray", linewidth=0.7)
    axis.set_title(f"{title_label} (Die {die})")
    axis.set_xlabel(f"Elapsed time from {reference_date} (days)")
    axis.set_ylabel("Flux / contribution (counts · eV)")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)


def plot_gp_flux_kernel_contributions(
    gp_result: GPFluxResult, plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, ...]]:
    """Plot additive posterior mean terms in physical flux units per tool."""
    if not isinstance(gp_result, GPFluxResult):
        raise TypeError(
            "plot_gp_flux_kernel_contributions requires a GPFluxResult "
            f"instance, got {type(gp_result).__name__}."
        )
    base_cfg = gp_result.config or {}
    override_cfg = plot_config or {}
    config = {**base_cfg, **override_cfg}
    die = _resolve_gp_plot_die(base_cfg, override_cfg)
    datasets = gp_result.datasets
    contributions = _resolve_gp_kernel_contributions(gp_result, die)
    fig, _, axes_flat = setup_subplot_grid(
        len(datasets), max_cols=2, col_w=7.0, row_h=5.0
    )
    axes = tuple(axes_flat[: len(datasets)])
    reference_date = str(config["reference_date"])
    for axis, key in zip(axes, datasets):
        _render_gp_kernel_panel(
            axis, key, contributions.get(key), die, reference_date
        )
    fig.suptitle("GP posterior mean kernel contributions")
    fig.tight_layout()
    save_figure(fig, config, default_dpi=150)
    return fig, axes
