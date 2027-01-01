"""Diagnostic plots for cross-tool XPS binding-energy shifts.

Provides four diagnostic figures grouped by measurement code (``subject``):
1. ``delta_e`` vs. measurement ``time``
2. ``delta_e`` vs. ``die``
3. ``target_peak_energy`` vs. ``source_peak_energy``
4. ``delta_e`` vs. ``source_peak_energy`` across all regions
"""

from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.protocols import NamedFigure
from visualization.common import (
    build_category_color_map,
    check_meta,
    finish_fig,
    setup_subplot_grid,
)

__all__ = [
    "build_energy_shift_diagnostic_figures",
    "plot_energy_shift_vs_time",
    "plot_energy_shift_vs_die",
    "plot_target_vs_source_peak_energy",
    "plot_energy_shift_vs_binding_energy",
    "plot_energy_shift_diagnostics",
]


def _code_color_map(codes: list[str]) -> dict[str, Any]:
    """Assign distinct tab10/tab20 colors to sorted measurement codes."""
    return build_category_color_map(codes, cmap_name="tab10" if len(codes) <= 10 else "tab20")


def _add_shared_code_legend(
    fig: plt.Figure,
    codes: list[str],
    color_map: dict[str, Any],
) -> None:
    """Attach a single shared figure legend for measurement codes."""
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color_map[c],
            markersize=7,
            label=c,
        )
        for c in codes
    ]
    fig.legend(
        handles=handles,
        title="Measurement Code",
        loc="upper right",
        framealpha=0.9,
        fontsize=9,
    )


def _apply_delta_e_ylim_and_zero_line(ax: plt.Axes, delta_e: pd.Series) -> None:
    """Scale y-axis to data range and draw y=0 only if within limits."""
    vals = delta_e.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return
    y_min, y_max = float(np.min(finite)), float(np.max(finite))
    pad = max(0.02, 0.1 * (y_max - y_min))
    y_lo, y_hi = y_min - pad, y_max + pad
    ax.set_ylim(y_lo, y_hi)
    if y_lo <= 0.0 <= y_hi:
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)


def plot_energy_shift_vs_time(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot peak energy shift (target - source) vs. time per region."""
    check_meta(df_shifts, {"region", "time", "delta_e", "subject"}, name="df_shifts")
    cfg = plot_config or {}
    regions = sorted(df_shifts["region"].astype(str).unique())
    codes = sorted(df_shifts["subject"].astype(str).unique())
    colors = _code_color_map(codes)

    fig, _, flat_axes = setup_subplot_grid(len(regions), col_w=5.4, row_h=3.8)
    for ax, region in zip(flat_axes, regions, strict=False):
        sub = df_shifts[df_shifts["region"].astype(str) == region]
        for code in codes:
            c_sub = sub[sub["subject"].astype(str) == code].sort_values("time")
            if c_sub.empty:
                continue
            ax.scatter(
                c_sub["time"],
                c_sub["delta_e"],
                color=colors[code],
                s=28,
                alpha=0.8,
                edgecolors="none",
            )
        _apply_delta_e_ylim_and_zero_line(ax, sub["delta_e"])
        ax.set_title(region, fontsize=11, fontweight="bold")
        ax.set_ylabel("Delta E (eV) [target - source]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, linestyle="--", alpha=0.4)

    _add_shared_code_legend(fig, codes, colors)
    finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Energy Shift vs. Measurement Time"),
        tight_layout_rect=(0.0, 0.0, 0.88, 0.94),
    )
    return fig


def plot_energy_shift_vs_die(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot peak energy shift (target - source) vs. die index per region."""
    check_meta(df_shifts, {"region", "die", "delta_e", "subject"}, name="df_shifts")
    cfg = plot_config or {}
    regions = sorted(df_shifts["region"].astype(str).unique())
    codes = sorted(df_shifts["subject"].astype(str).unique())
    colors = _code_color_map(codes)

    # Offset codes slightly on x-axis so overlapping dies remain legible.
    n_codes = max(1, len(codes))
    offsets = np.linspace(-0.18, 0.18, n_codes) if n_codes > 1 else [0.0]

    fig, _, flat_axes = setup_subplot_grid(len(regions), col_w=5.2, row_h=3.8)
    for ax, region in zip(flat_axes, regions, strict=False):
        sub = df_shifts[df_shifts["region"].astype(str) == region]
        for code, dx in zip(codes, offsets, strict=True):
            c_sub = sub[sub["subject"].astype(str) == code]
            if c_sub.empty:
                continue
            ax.scatter(
                c_sub["die"].to_numpy(dtype=float) + dx,
                c_sub["delta_e"],
                color=colors[code],
                s=24,
                alpha=0.55,
                edgecolors="none",
            )
            means = c_sub.groupby("die")["delta_e"].mean()
            ax.plot(
                means.index.to_numpy(dtype=float) + dx,
                means.to_numpy(),
                color=colors[code],
                marker="D",
                markersize=5,
                linewidth=1.3,
                alpha=0.95,
            )
        _apply_delta_e_ylim_and_zero_line(ax, sub["delta_e"])
        ax.set_title(region, fontsize=11, fontweight="bold")
        ax.set_xlabel("Die Index")
        ax.set_ylabel("Delta E (eV) [target - source]")
        ax.set_xticks(sorted(sub["die"].unique()))
        ax.grid(True, linestyle="--", alpha=0.4)

    _add_shared_code_legend(fig, codes, colors)
    finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Energy Shift vs. Die Index"),
        tight_layout_rect=(0.0, 0.0, 0.88, 0.94),
    )
    return fig


def plot_target_vs_source_peak_energy(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot target peak energy vs. source peak energy per region."""
    check_meta(
        df_shifts,
        {"region", "source_peak_energy", "target_peak_energy", "subject"},
        name="df_shifts",
    )
    cfg = plot_config or {}
    regions = sorted(df_shifts["region"].astype(str).unique())
    codes = sorted(df_shifts["subject"].astype(str).unique())
    colors = _code_color_map(codes)

    fig, _, flat_axes = setup_subplot_grid(len(regions), col_w=5.0, row_h=4.0)
    for ax, region in zip(flat_axes, regions, strict=False):
        sub = df_shifts[df_shifts["region"].astype(str) == region]
        for code in codes:
            c_sub = sub[sub["subject"].astype(str) == code]
            if c_sub.empty:
                continue
            ax.scatter(
                c_sub["source_peak_energy"],
                c_sub["target_peak_energy"],
                color=colors[code],
                s=28,
                alpha=0.8,
                edgecolors="none",
            )
        all_e = np.concatenate(
            [
                sub["source_peak_energy"].to_numpy(dtype=float),
                sub["target_peak_energy"].to_numpy(dtype=float),
            ]
        )
        finite_e = all_e[np.isfinite(all_e)]
        if finite_e.size > 0:
            lo, hi = float(np.min(finite_e)), float(np.max(finite_e))
            pad = max(0.05, 0.05 * (hi - lo))
            lims = [lo - pad, hi + pad]
            ax.plot(lims, lims, color="black", linestyle="--", linewidth=1.0)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
        ax.set_title(region, fontsize=11, fontweight="bold")
        ax.set_xlabel("Source Peak Energy (eV)")
        ax.set_ylabel("Target Peak Energy (eV)")
        ax.grid(True, linestyle="--", alpha=0.4)

    _add_shared_code_legend(fig, codes, colors)
    finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Target vs. Source Peak Energy (y = x is Delta E = 0)"),
        tight_layout_rect=(0.0, 0.0, 0.88, 0.94),
    )
    return fig


def _annotate_region_shift_clusters(
    ax: plt.Axes,
    df_shifts: pd.DataFrame,
) -> None:
    """Place each region label near its mean (source_peak_energy, delta_e)."""
    grouped = df_shifts.groupby("region", observed=True)[["source_peak_energy", "delta_e"]].mean()
    for region_name, row in grouped.iterrows():
        x_val = float(row["source_peak_energy"])
        y_val = float(row["delta_e"])
        if np.isfinite(x_val) and np.isfinite(y_val):
            ax.annotate(
                str(region_name),
                xy=(x_val, y_val),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#333333",
            )


def plot_energy_shift_vs_binding_energy(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot peak energy shift (target - source) vs. binding energy across regions."""
    check_meta(
        df_shifts,
        {"region", "source_peak_energy", "delta_e", "subject"},
        name="df_shifts",
    )
    cfg = plot_config or {}
    codes = sorted(df_shifts["subject"].astype(str).unique())
    colors = _code_color_map(codes)

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for code in codes:
        c_sub = df_shifts[df_shifts["subject"].astype(str) == code]
        if c_sub.empty:
            continue
        ax.scatter(
            c_sub["source_peak_energy"],
            c_sub["delta_e"],
            color=colors[code],
            s=24,
            alpha=0.55,
            edgecolors="none",
        )
        means = (
            c_sub.groupby("region", observed=True)[["source_peak_energy", "delta_e"]]
            .mean()
            .sort_values("source_peak_energy")
        )
        ax.plot(
            means["source_peak_energy"].to_numpy(dtype=float),
            means["delta_e"].to_numpy(dtype=float),
            color=colors[code],
            marker="D",
            markersize=6,
            linewidth=1.5,
            alpha=0.95,
        )

    _annotate_region_shift_clusters(ax, df_shifts)
    _apply_delta_e_ylim_and_zero_line(ax, df_shifts["delta_e"])
    ax.set_xlabel("Source Peak Binding Energy (eV)")
    ax.set_ylabel("Delta E (eV) [target - source]")
    ax.grid(True, linestyle="--", alpha=0.4)

    _add_shared_code_legend(fig, codes, colors)
    finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Energy Shift vs. Binding Energy Across Regions"),
        tight_layout_rect=(0.0, 0.0, 0.86, 0.94),
    )
    return fig


def build_energy_shift_diagnostic_figures(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[NamedFigure]:
    """Build four pure in-memory binding-energy shift NamedFigure items."""
    if not isinstance(df_shifts, pd.DataFrame):
        raise TypeError(
            "build_energy_shift_diagnostic_figures requires df_shifts to be a "
            f"DataFrame, got {type(df_shifts).__name__}."
        )
    if df_shifts.empty:
        return []
    cfg = plot_config or {}
    return [
        NamedFigure(
            stem="energy_shift_vs_time",
            figure=plot_energy_shift_vs_time(df_shifts, {**cfg}),
            save_dpi=150,
            rendered_name="energy_shift_diagnostics",
        ),
        NamedFigure(
            stem="energy_shift_vs_die",
            figure=plot_energy_shift_vs_die(df_shifts, {**cfg}),
            save_dpi=150,
            rendered_name="energy_shift_diagnostics",
        ),
        NamedFigure(
            stem="energy_shift_target_vs_source",
            figure=plot_target_vs_source_peak_energy(df_shifts, {**cfg}),
            save_dpi=150,
            rendered_name="energy_shift_diagnostics",
        ),
        NamedFigure(
            stem="energy_shift_vs_binding_energy",
            figure=plot_energy_shift_vs_binding_energy(df_shifts, {**cfg}),
            save_dpi=150,
            rendered_name="energy_shift_diagnostics",
        ),
    ]


def plot_energy_shift_diagnostics(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Render all four binding-energy shift diagnostic figures."""
    if not isinstance(df_shifts, pd.DataFrame):
        raise TypeError(
            f"plot_energy_shift_diagnostics requires df_shifts to be a DataFrame, got {type(df_shifts).__name__}."
        )
    return [item.figure for item in build_energy_shift_diagnostic_figures(df_shifts, plot_config)]
