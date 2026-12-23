"""Diagnostic plots for varying cross-tool XPS intensity ratios.

Implements the six diagnostic figures specified in
``docs/intensity_ratio_diagnostic_plots.md``:
1. Tool-separated calendar timeline with ``t7_code`` wafer-swap markers.
2. Spatial ``(die_x, die_y)`` time-confounding and beam-overlap check.
3. Normal vs. excursion spectral shape and difference overlays.
4. Double ratio vs. signed ``target_time - source_time`` lag.
5. Physical wafer reuse (``t7_code``) lifetime and residual drivers.
6. Progressive cross-validated R^2 variance decomposition bar chart.
"""

from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utility.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_ratio_variance_decomposition,
)
from visualization.common import _check_meta, _finish_fig

__all__ = [
    "plot_ratio_calendar_timeline",
    "plot_ratio_spatial_xy",
    "plot_ratio_spectral_overlay",
    "plot_ratio_vs_signed_time_diff",
    "plot_ratio_t7_reuse_and_residuals",
    "plot_ratio_variance_decomposition",
    "plot_intensity_ratio_diagnostics",
]


def _resolve_metric_cols(metric: str) -> dict[str, str]:
    """Return ratio DataFrame column names for 'peak' or 'net_area'."""
    norm = str(metric).lower()
    if norm not in ("peak", "net_area"):
        raise ValueError(
            f"metric must be 'peak' or 'net_area', got {metric!r}."
        )
    label = "Peak" if norm == "peak" else "Net Area"
    prefix = "peak" if norm == "peak" else "area"
    return {
        "metric": norm,
        "label": label,
        "src_norm": f"source_anchor_normalized_{prefix}",
        "tgt_norm": f"target_anchor_normalized_{prefix}",
        "double_ratio": f"{prefix}_double_ratio",
        "log_ratio": f"log_{prefix}_double_ratio",
    }


def _resolve_regions(
    df_ratios: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[str, str]:
    """Resolve target and anchor region names from df_ratios and config."""
    default_tgt = (
        str(df_ratios["target_region"].iloc[0])
        if "target_region" in df_ratios.columns
        else str(df_ratios["region"].iloc[0])
    )
    anchor_reg = (
        str(df_ratios["anchor_region"].iloc[0])
        if "anchor_region" in df_ratios.columns
        else ""
    )
    return str(cfg.get("target_region") or default_tgt), anchor_reg


def _draw_t7_swap_lines(ax: plt.Axes, df_sub: pd.DataFrame) -> None:
    """Draw vertical dashed lines where physical t7_code wafer changes."""
    if "t7_code" not in df_sub.columns or df_sub["t7_code"].isna().all():
        return
    ordered = (
        df_sub.dropna(subset=["t7_code"])
        .sort_values("time")
        .drop_duplicates(subset=["time", "t7_code"])
    )
    prev_t7: str | None = None
    first_swap = True
    for row in ordered.itertuples(index=False):
        cur_t7 = str(row.t7_code)
        if prev_t7 is not None and cur_t7 != prev_t7:
            ax.axvline(
                row.time,
                color="gray",
                linestyle=":",
                linewidth=1.1,
                alpha=0.8,
                label="t7_code swap" if first_swap else None,
            )
            first_swap = False
        prev_t7 = cur_t7


def _draw_binned_median(
    ax: plt.Axes,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    n_bins: int = 8,
    color: str = "black",
    label: str = "Binned median",
) -> None:
    """Overlay binned median trend line when enough finite samples exist."""
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)
    xv, yv = x_vals[valid], y_vals[valid]
    if xv.size < 6 or np.unique(xv).size < 3:
        return
    edges = np.linspace(float(np.min(xv)), float(np.max(xv)), n_bins + 1)
    bx: list[float] = []
    by: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (xv >= lo) & (xv <= hi if hi == edges[-1] else xv < hi)
        if np.any(mask):
            bx.append(float(np.median(xv[mask])))
            by.append(float(np.median(yv[mask])))
    if len(bx) >= 2:
        ax.plot(bx, by, color=color, linewidth=1.8, marker="o", label=label)


def plot_ratio_calendar_timeline(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot 3-panel tool-separated ratio timeline with t7_code swap markers."""
    cfg = plot_config or {}
    cols = _resolve_metric_cols(str(cfg.get("metric", "peak")))
    _check_meta(
        df_ratios,
        {"time", "region", cols["src_norm"], cols["tgt_norm"], cols["double_ratio"]},
        name="df_ratios",
    )
    target_reg, anchor_reg = _resolve_regions(df_ratios, cfg)
    sub_tgt = df_ratios[df_ratios["region"] == target_reg].sort_values("time")

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.6), sharex=True)
    # Panel 1-2: Target and source tool anchor-normalized target_region ratios.
    ratio_lbl = f"{target_reg} / {anchor_reg}" if anchor_reg else target_reg
    for ax, col_key, title, color in (
        (axes[0], cols["tgt_norm"], f"Target Tool: {ratio_lbl}", "#d62728"),
        (axes[1], cols["src_norm"], f"Source Tool: {ratio_lbl}", "#1f77b4"),
    ):
        ax.scatter(
            sub_tgt["time"],
            sub_tgt[col_key],
            color=color,
            s=22,
            alpha=0.75,
            edgecolors="none",
        )
        _draw_t7_swap_lines(ax, sub_tgt)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(f"{cols['label']} Ratio")
        ax.grid(True, linestyle="--", alpha=0.4)

    # Panel 3: Double ratio R_r across all non-anchor regions.
    regions = sorted(
        r for r in df_ratios["region"].astype(str).unique() if r != anchor_reg
    )
    cmap = plt.get_cmap("tab10")
    for idx, reg in enumerate(regions):
        r_sub = df_ratios[df_ratios["region"] == reg].sort_values("time")
        is_main = reg == target_reg
        axes[2].scatter(
            r_sub["time"],
            r_sub[cols["double_ratio"]],
            color=cmap(idx % cmap.N),
            s=28 if is_main else 16,
            alpha=0.88 if is_main else 0.45,
            label=reg,
            edgecolors="none",
        )
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    _draw_t7_swap_lines(axes[2], sub_tgt)
    axes[2].set_title(
        f"Double Ratio R_r (anchor = {anchor_reg or 'none'})",
        fontsize=10,
        fontweight="bold",
    )
    axes[2].set_ylabel("Double Ratio R_r")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].legend(loc="best", fontsize=8, ncol=min(4, max(1, len(regions))))
    axes[2].grid(True, linestyle="--", alpha=0.4)

    _finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Intensity Ratio Calendar Timeline ({target_reg}, {cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def _render_spatial_placeholder(ax: plt.Axes, title: str, message: str) -> None:
    """Render clean placeholder message inside a spatial subplot."""
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=9,
        color="dimgray",
    )
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])


def _resolve_excursion_mask(df_sub: pd.DataFrame) -> np.ndarray:
    """Return boolean mask for excursion rows (all False if column absent)."""
    if "is_excursion" not in df_sub.columns:
        return np.zeros(len(df_sub), dtype=bool)
    return df_sub["is_excursion"].fillna(False).to_numpy(dtype=bool)


def _draw_spatial_date_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    sub: pd.DataFrame,
    exc_mask: np.ndarray,
    t_days: np.ndarray,
) -> None:
    """Render Panel A: (X, Y) scatter colored by calendar date."""
    # Plot normal points with circles and excursion points with triangles.
    sc_a = ax.scatter(
        sub.loc[~exc_mask, "source_die_x"],
        sub.loc[~exc_mask, "source_die_y"],
        c=t_days[~exc_mask],
        cmap="viridis",
        marker="o",
        s=32,
        alpha=0.85,
        label="Normal",
    )
    if np.any(exc_mask):
        finite_t = t_days[np.isfinite(t_days)]
        vmin = float(np.min(finite_t)) if finite_t.size else None
        vmax = float(np.max(finite_t)) if finite_t.size else None
        ax.scatter(
            sub.loc[exc_mask, "source_die_x"],
            sub.loc[exc_mask, "source_die_y"],
            c=t_days[exc_mask],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            marker="^",
            edgecolors="red",
            linewidths=0.9,
            s=48,
            label="Excursion",
        )
        ax.legend(loc="best", fontsize=8)
    fig.colorbar(sc_a, ax=ax, label="Days since start")
    ax.set_title("A: (X, Y) by Calendar Date", fontsize=10, fontweight="bold")
    ax.set_xlabel("source_die_x (mm)")
    ax.set_ylabel("source_die_y (mm)")
    ax.grid(True, linestyle="--", alpha=0.4)


def _draw_spatial_normal_ratio_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    sub: pd.DataFrame,
    exc_mask: np.ndarray,
    ratio_vals: np.ndarray,
) -> None:
    """Render Panel B: normal-period (X, Y) scatter colored by double ratio."""
    norm_sub = sub.loc[~exc_mask]
    if norm_sub.empty:
        _render_spatial_placeholder(
            ax, "B: (X, Y) Normal Period", "No normal-period samples"
        )
        return
    sc_b = ax.scatter(
        norm_sub["source_die_x"],
        norm_sub["source_die_y"],
        c=ratio_vals[~exc_mask],
        cmap="coolwarm",
        s=36,
        alpha=0.9,
    )
    fig.colorbar(sc_b, ax=ax, label="Double Ratio R_r")
    ax.set_title("B: (X, Y) Normal Period", fontsize=10, fontweight="bold")
    ax.set_xlabel("source_die_x (mm)")
    ax.set_ylabel("source_die_y (mm)")
    ax.grid(True, linestyle="--", alpha=0.4)


def _draw_spatial_distance_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    exc_mask: np.ndarray,
    ratio_vals: np.ndarray,
) -> None:
    """Render Panel C: double ratio R_r vs. inter-tool spot separation d."""
    # Guard against missing or all-null inter-tool distance values.
    has_dist = (
        "inter_tool_spot_distance" in sub.columns
        and sub["inter_tool_spot_distance"].notna().any()
    )
    if not has_dist:
        _render_spatial_placeholder(
            ax, "C: Ratio vs. Spot Distance d", "Spot distances unavailable"
        )
        return
    dist = sub["inter_tool_spot_distance"].to_numpy(dtype=np.float64)
    ax.scatter(
        dist[~exc_mask],
        ratio_vals[~exc_mask],
        color="#1f77b4",
        s=28,
        alpha=0.8,
        label="Normal",
    )
    if np.any(exc_mask):
        ax.scatter(
            dist[exc_mask],
            ratio_vals[exc_mask],
            color="#d62728",
            marker="^",
            s=36,
            alpha=0.85,
            label="Excursion",
        )
    _draw_binned_median(ax, dist, ratio_vals, n_bins=6)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("C: Ratio vs. Spot Distance d", fontsize=10, fontweight="bold")
    ax.set_xlabel("Inter-tool distance d (mm)")
    ax.set_ylabel("Double Ratio R_r")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)


def plot_ratio_spatial_xy(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot 3-panel spatial (die_x, die_y) confounding and overlap check."""
    cfg = plot_config or {}
    cols = _resolve_metric_cols(str(cfg.get("metric", "peak")))
    _check_meta(
        df_ratios, {"region", "die", "time", cols["double_ratio"]}, "df_ratios"
    )
    target_reg, _ = _resolve_regions(df_ratios, cfg)
    sub_reg = df_ratios[
        (df_ratios["region"] == target_reg) & df_ratios["die"].notna()
    ].copy()
    avail_dies = sorted(sub_reg["die"].astype(int).unique())

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    if not avail_dies:
        for ax, ttl in (
            (axes[0], "A: (X, Y) by Calendar Date"),
            (axes[1], "B: (X, Y) Normal Period"),
            (axes[2], "C: Ratio vs. Spot Distance d"),
        ):
            _render_spatial_placeholder(
                ax, ttl, f"No valid die rows for '{target_reg}'"
            )
        _finish_fig(
            fig,
            cfg,
            title=cfg.get("title", f"Spatial (X, Y) Check ({target_reg})"),
            tight_layout_rect=(0.0, 0.0, 1.0, 0.92),
        )
        return fig

    # Select requested die (falling back to first available) and verify coords.
    req_die = int(cfg.get("die", 0))
    chosen_die = req_die if req_die in avail_dies else avail_dies[0]
    sub = sub_reg[sub_reg["die"].astype(int) == chosen_die].copy()
    has_xy = (
        {"source_die_x", "source_die_y"}.issubset(sub.columns)
        and sub["source_die_x"].notna().any()
        and sub["source_die_y"].notna().any()
    )
    if not has_xy:
        for ax, ttl in (
            (axes[0], "A: (X, Y) by Calendar Date"),
            (axes[1], "B: (X, Y) Normal Period"),
            (axes[2], "C: Ratio vs. Spot Distance d"),
        ):
            _render_spatial_placeholder(
                ax, ttl, "die_x / die_y coordinates\nnot available"
            )
        _finish_fig(
            fig,
            cfg,
            title=cfg.get(
                "title", f"Spatial (X, Y) Check ({target_reg}, Die {chosen_die})"
            ),
            tight_layout_rect=(0.0, 0.0, 1.0, 0.92),
        )
        return fig

    # Render the three spatial diagnostic panels side-by-side.
    exc_mask = _resolve_excursion_mask(sub)
    t_dt = pd.to_datetime(sub["time"], errors="coerce")
    t_days = (t_dt - t_dt.min()).dt.total_seconds().to_numpy(
        dtype=np.float64
    ) / 86400.0
    ratio_vals = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)
    _draw_spatial_date_panel(fig, axes[0], sub, exc_mask, t_days)
    _draw_spatial_normal_ratio_panel(fig, axes[1], sub, exc_mask, ratio_vals)
    _draw_spatial_distance_panel(axes[2], sub, exc_mask, ratio_vals)

    _finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Spatial (X, Y) Time-Confounding & Overlap "
            f"({target_reg}, Die {chosen_die})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.92),
    )
    return fig


def _select_overlay_groups(
    sub: pd.DataFrame, ratio_col: str
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Select Normal/Excursion groups or bottom/top 20% quantiles."""
    exc_mask = _resolve_excursion_mask(sub)
    if np.any(exc_mask) and np.any(~exc_mask):
        return (
            sub.loc[~exc_mask],
            sub.loc[exc_mask],
            "Normal",
            "Excursion",
        )
    vals = sub[ratio_col].to_numpy(dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return sub.iloc[:0], sub.iloc[:0], "Low-Ratio", "High-Ratio"
    q_lo = float(np.quantile(finite, 0.2))
    q_hi = float(np.quantile(finite, 0.8))
    return (
        sub[sub[ratio_col] <= q_lo],
        sub[sub[ratio_col] >= q_hi],
        "Low-Ratio (Bottom 20%)",
        "High-Ratio (Top 20%)",
    )


def _mean_anchor_normalized_curve(
    group: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    idx_col: str,
    anchor_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean energy grid and mean anchor-normalized curve for group."""
    if group.empty:
        return np.array([]), np.array([])
    ref_idx = int(group[idx_col].iloc[0])
    e_grid = np.asarray(ary_energy[ref_idx], dtype=np.float64)
    curves: list[np.ndarray] = []
    for row in group.itertuples(index=False):
        s_idx = int(getattr(row, idx_col))
        denom = float(getattr(row, anchor_col))
        if not np.isfinite(denom) or denom <= 1e-12:
            continue
        spec = np.asarray(ary_intensity[s_idx], dtype=np.float64) / denom
        e_row = np.asarray(ary_energy[s_idx], dtype=np.float64)
        if not np.allclose(e_row, e_grid):
            spec = np.interp(e_grid, e_row, spec)
        curves.append(spec)
    if not curves:
        return e_grid, np.array([])
    return e_grid, np.mean(np.vstack(curves), axis=0)


def _draw_spectral_overlay_column(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    curves: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    labels: tuple[str, str, str, str],
) -> None:
    """Plot anchor-normalized curves, aligned diff, and normalized shapes."""
    e_lo, y_lo, e_hi, y_hi = curves
    lbl_lo, lbl_hi, tool_title, ratio_label = labels

    # Overlay anchor-normalized means, aligned diff, and peak-scaled shape.
    if y_lo.size > 0 and y_hi.size > 0:
        y_hi_aligned = (
            y_hi
            if e_hi.shape == e_lo.shape and np.allclose(e_hi, e_lo)
            else np.interp(e_lo, e_hi, y_hi)
        )
        ax_top.plot(e_lo, y_lo, color="#1f77b4", linewidth=1.6, label=lbl_lo)
        ax_top.plot(e_hi, y_hi, color="#d62728", linewidth=1.6, label=lbl_hi)
        ax_top.plot(
            e_lo,
            y_hi_aligned - y_lo,
            color="black",
            linestyle="--",
            linewidth=1.3,
            label="Diff (High - Low)",
        )
        ax_bot.plot(
            e_lo,
            y_lo / max(float(np.max(y_lo)), 1e-12),
            color="#1f77b4",
            linewidth=1.6,
            label=lbl_lo,
        )
        ax_bot.plot(
            e_hi,
            y_hi / max(float(np.max(y_hi)), 1e-12),
            color="#d62728",
            linewidth=1.6,
            label=lbl_hi,
        )

    # Format axis labels, inverted BE axis, and legends.
    ax_top.set_title(
        f"{tool_title}: {ratio_label}", fontsize=10, fontweight="bold"
    )
    ax_top.set_ylabel("Anchor-Normalized Intensity")
    ax_bot.set_ylabel("Peak-Normalized Shape")
    ax_bot.set_xlabel("Binding Energy (eV)")
    for ax in (ax_top, ax_bot):
        if not ax.xaxis_inverted():
            ax.invert_xaxis()
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)


def plot_ratio_spectral_overlay(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot Normal vs. Excursion anchor- and peak-normalized overlays."""
    cfg = plot_config or {}
    cols = _resolve_metric_cols(str(cfg.get("metric", "peak")))
    anchor_suffix = "peak_intensity" if cols["metric"] == "peak" else "net_area"
    src_anchor_col = f"anchor_source_{anchor_suffix}"
    tgt_anchor_col = f"anchor_target_{anchor_suffix}"
    _check_meta(
        df_ratios,
        {
            "region",
            "source_spectrum_index",
            "target_spectrum_index",
            cols["double_ratio"],
            src_anchor_col,
            tgt_anchor_col,
        },
        name="df_ratios",
    )

    # Select low/high groups (Normal/Excursion or 20% quantiles fallback).
    target_reg, anchor_reg = _resolve_regions(df_ratios, cfg)
    sub = df_ratios[df_ratios["region"] == target_reg].copy()
    grp_lo, grp_hi, lbl_lo, lbl_hi = _select_overlay_groups(
        sub, cols["double_ratio"]
    )
    ratio_label = f"{target_reg} / {anchor_reg or 'anchor'}"
    tool_specs = (
        ("Source Tool", "source_spectrum_index", src_anchor_col),
        ("Target Tool", "target_spectrum_index", tgt_anchor_col),
    )

    # Render source and target overlay columns on shared binding-energy axes.
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex="col")
    for col_idx, (tool_title, idx_col, anchor_col) in enumerate(tool_specs):
        e_lo, y_lo = _mean_anchor_normalized_curve(
            grp_lo, ary_intensity, ary_energy, idx_col, anchor_col
        )
        e_hi, y_hi = _mean_anchor_normalized_curve(
            grp_hi, ary_intensity, ary_energy, idx_col, anchor_col
        )
        _draw_spectral_overlay_column(
            axes[0, col_idx],
            axes[1, col_idx],
            (e_lo, y_lo, e_hi, y_hi),
            (lbl_lo, lbl_hi, tool_title, ratio_label),
        )

    _finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Spectral Shape & Difference Overlay ({target_reg}: {lbl_lo} vs. {lbl_hi})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.95),
    )
    return fig


def plot_ratio_vs_signed_time_diff(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot double ratio R_r against signed (target_time - source_time)."""
    cfg = plot_config or {}
    cols = _resolve_metric_cols(str(cfg.get("metric", "peak")))
    _check_meta(
        df_ratios,
        {"region", "signed_time_diff_hours", cols["double_ratio"]},
        name="df_ratios",
    )

    # Extract target-region signed wait times and excursion flags.
    target_reg, _ = _resolve_regions(df_ratios, cfg)
    sub = df_ratios[df_ratios["region"] == target_reg].copy()
    exc_mask = _resolve_excursion_mask(sub)
    dt_h = sub["signed_time_diff_hours"].to_numpy(dtype=np.float64)
    ratio_vals = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)

    # Scatter Normal vs. Excursion with zero-lag line and binned median.
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.scatter(
        dt_h[~exc_mask],
        ratio_vals[~exc_mask],
        color="#1f77b4",
        s=28,
        alpha=0.75,
        label="Normal",
    )
    if np.any(exc_mask):
        ax.scatter(
            dt_h[exc_mask],
            ratio_vals[exc_mask],
            color="#d62728",
            marker="^",
            s=36,
            alpha=0.85,
            label="Excursion",
        )
    _draw_binned_median(ax, dt_h, ratio_vals, n_bins=8)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.1, label="Δt = 0")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Signed Pairing Lag: target_time - source_time (hours)")
    ax.set_ylabel(f"Double Ratio R_r ({cols['label']})")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)

    _finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Double Ratio vs. Signed Wait Time ({target_reg}, {cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.94),
    )
    return fig


def _select_secondary_ratio_series(
    df_ratios: pd.DataFrame,
    sub_target: pd.DataFrame,
    target_reg: str,
    anchor_reg: str,
    norm_col: str,
) -> tuple[np.ndarray, str]:
    """Select secondary bulk/substrate source ratio series for check."""
    key_cols = (
        ["measurement_id", "die"]
        if "measurement_id" in df_ratios.columns
        and df_ratios["measurement_id"].notna().all()
        else ["time", "die"]
    )
    raw_col = (
        "source_peak_intensity"
        if "peak" in norm_col
        else "source_net_area"
    )
    avail = set(df_ratios["region"].astype(str).unique())

    # Prefer Si2p/Al2p or Al2p/O1s when raw source intensities are present.
    if raw_col in df_ratios.columns:
        piv = (
            df_ratios.pivot_table(
                index=key_cols, columns="region", values=raw_col, aggfunc="mean"
            )
            .reset_index()
        )
        merged = sub_target[key_cols].merge(piv, on=key_cols, how="left")
        for num_reg, den_reg in (("Si2p", "Al2p"), ("Al2p", "O1s")):
            if {num_reg, den_reg}.issubset(avail):
                num = merged[num_reg].to_numpy(dtype=np.float64)
                den = merged[den_reg].to_numpy(dtype=np.float64)
                out = np.where(
                    (den > 1e-12) & np.isfinite(num), num / den, np.nan
                )
                return out, f"Source {num_reg} / {den_reg}"

    # Fall back to another non-target, non-anchor region normalized by anchor.
    others = sorted(r for r in avail if r not in {target_reg, anchor_reg})
    if others:
        reg_alt = others[0]
        alt_piv = (
            df_ratios[df_ratios["region"] == reg_alt]
            .groupby(key_cols, as_index=False)[norm_col]
            .mean()
        )
        alt_vals = (
            sub_target[key_cols]
            .merge(alt_piv, on=key_cols, how="left")[norm_col]
            .to_numpy(dtype=np.float64)
        )
        return alt_vals, f"Source {reg_alt} / {anchor_reg or 'anchor'}"
    return np.array([]), "N/A"


def _draw_t7_reuse_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    double_ratio_col: str,
    ratio_vals: np.ndarray,
) -> None:
    """Render Panel A: double ratio vs. chronological count per t7_code."""
    # Group points by physical t7_code wafer or fall back to sequence index.
    has_t7 = (
        {"t7_code", "t7_reuse_count"}.issubset(sub.columns)
        and sub["t7_code"].notna().any()
        and sub["t7_reuse_count"].notna().any()
    )
    if has_t7:
        t7_list = sorted(sub["t7_code"].dropna().astype(str).unique())
        cmap = plt.get_cmap("tab10" if len(t7_list) <= 10 else "tab20")
        for idx, code in enumerate(t7_list):
            c_sub = sub[sub["t7_code"].astype(str) == code]
            c_exc = _resolve_excursion_mask(c_sub)
            c_norm = c_sub.loc[~c_exc]
            if not c_norm.empty:
                ax.scatter(
                    c_norm["t7_reuse_count"],
                    c_norm[double_ratio_col],
                    color=cmap(idx % cmap.N),
                    s=24,
                    alpha=0.8,
                    label=code,
                )
            if np.any(c_exc):
                ax.scatter(
                    c_sub.loc[c_exc, "t7_reuse_count"],
                    c_sub.loc[c_exc, double_ratio_col],
                    color=cmap(idx % cmap.N),
                    marker="^",
                    edgecolors="black",
                    s=36,
                    alpha=0.85,
                )
        ax.set_xlabel("Measurement Count per t7_code")
        ax.legend(loc="best", fontsize=7, ncol=2)
    else:
        ax.scatter(
            np.arange(1, len(sub) + 1),
            ratio_vals,
            color="#1f77b4",
            s=24,
            alpha=0.8,
        )
        ax.set_xlabel("Chronological Measurement Index")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("A: Wafer Reuse Lifetime (t7_code)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Double Ratio R_r")
    ax.grid(True, linestyle="--", alpha=0.4)


def _draw_residual_scatter_panel(
    ax: plt.Axes,
    x_vals: np.ndarray,
    ratio_vals: np.ndarray,
    exc_mask: np.ndarray,
    *,
    color: str,
    title: str,
    xlabel: str,
) -> None:
    """Render scatter panel of double ratio vs. a continuous residual driver."""
    ax.scatter(
        x_vals[~exc_mask],
        ratio_vals[~exc_mask],
        color=color,
        s=26,
        alpha=0.75,
        label="Normal",
    )
    if np.any(exc_mask):
        ax.scatter(
            x_vals[exc_mask],
            ratio_vals[exc_mask],
            color="#d62728",
            marker="^",
            s=36,
            alpha=0.85,
            label="Excursion",
        )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Double Ratio R_r")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)


def plot_ratio_t7_reuse_and_residuals(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot 3-panel QC wafer reuse (t7_code) and residual diagnostics."""
    cfg = plot_config or {}
    cols = _resolve_metric_cols(str(cfg.get("metric", "peak")))
    _check_meta(
        df_ratios,
        {"region", "time", cols["double_ratio"], cols["src_norm"]},
        name="df_ratios",
    )
    # Prepare target-region subset sorted chronologically for Panels A-C.
    target_reg, anchor_reg = _resolve_regions(df_ratios, cfg)
    sub = df_ratios[df_ratios["region"] == target_reg].sort_values("time").copy()
    exc_mask = _resolve_excursion_mask(sub)
    ratio_vals = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)

    # Render Panel A (reuse count), Panel B (source ratio), and Panel C (proxy).
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    _draw_t7_reuse_panel(axes[0], sub, cols["double_ratio"], ratio_vals)
    _draw_residual_scatter_panel(
        axes[1],
        sub[cols["src_norm"]].to_numpy(dtype=np.float64),
        ratio_vals,
        exc_mask,
        color="#1f77b4",
        title="B: Linearity vs. Source Ratio",
        xlabel=f"Source {target_reg} / {anchor_reg or 'anchor'}",
    )
    sec_vals, sec_label = _select_secondary_ratio_series(
        df_ratios, sub, target_reg, anchor_reg, cols["src_norm"]
    )
    if sec_vals.size > 0 and np.any(np.isfinite(sec_vals)):
        _draw_residual_scatter_panel(
            axes[2],
            sec_vals,
            ratio_vals,
            exc_mask,
            color="#2ca02c",
            title="C: Bulk / Thickness Proxy",
            xlabel=sec_label,
        )
    else:
        _render_spatial_placeholder(
            axes[2], "C: Bulk / Thickness Proxy", "No secondary region available"
        )

    _finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"QC Wafer Reuse & Residual Drivers ({target_reg}, {cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.92),
    )
    return fig


def plot_ratio_variance_decomposition(
    df_r2: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot progressive cross-validated R^2 bar chart for log double ratio."""
    cfg = plot_config or {}
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    if df_r2.empty:
        _render_spatial_placeholder(
            ax,
            "Progressive Variance Explained (R^2)",
            "Insufficient data for R^2 decomposition",
        )
        _finish_fig(fig, cfg, title=cfg.get("title"))
        return fig

    # Extract ordered R^2 values, increments, and active flags.
    _check_meta(df_r2, {"step_label", "r2_score", "delta_r2"}, name="df_r2")
    labels = list(df_r2["step_label"].astype(str))
    r2_vals = df_r2["r2_score"].to_numpy(dtype=np.float64)
    delta_vals = df_r2["delta_r2"].to_numpy(dtype=np.float64)
    active = (
        df_r2["active"].to_numpy(dtype=bool)
        if "active" in df_r2.columns
        else np.ones(len(df_r2), dtype=bool)
    )

    # Render bars with cumulative R^2 and incremental delta labels.
    colors = ["#1f77b4" if flag else "#b0b0b0" for flag in active]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, r2_vals, color=colors, edgecolor="black", linewidth=0.6)
    for bar, r2_v, d_v in zip(bars, r2_vals, delta_vals):
        y_text = max(r2_v, 0.0) + 0.02
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_text,
            f"{r2_v:.2f}\n(Δ{d_v:+.2f})",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Add reference lines, unexplained residual callout, and finalize figure.
    final_r2 = float(np.clip(r2_vals[-1], 0.0, 1.0))
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_ylim(min(-0.1, float(np.min(r2_vals)) - 0.1), 1.18)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Cross-Validated R^2")
    ax.text(
        0.99,
        0.95,
        f"Unexplained residual ≈ {1.0 - final_r2:.1%}",
        ha="right",
        va="top",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f5f5f5", "edgecolor": "gray"},
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    _finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Progressive Variance Explained (log Double Ratio)"),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.94),
    )
    return fig


def plot_intensity_ratio_diagnostics(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Compute paired intensity ratios and render all 6 diagnostic figures."""
    cfg = plot_config or {}
    metric = str(cfg.get("metric", "peak"))

    # Compute paired double ratios with excursion_metric aligned to metric.
    ratio_cfg = {
        **cfg,
        "excursion_metric": str(cfg.get("excursion_metric", metric)),
    }
    precomputed = cfg.get("df_ratios")
    df_ratios = (
        precomputed
        if isinstance(precomputed, pd.DataFrame)
        else compute_paired_intensity_ratios(
            ary_intensity, ary_energy, df_meta, config=ratio_cfg
        )
    )
    if df_ratios.empty:
        return []

    # Compute progressive cross-validated R^2 variance decomposition.
    target_reg, _ = _resolve_regions(df_ratios, cfg)
    df_r2 = compute_ratio_variance_decomposition(
        df_ratios,
        config={
            "target_region": target_reg,
            "metric": metric,
            "ridge_alpha": float(cfg.get("ridge_alpha", 1.0)),
            "n_splits": int(cfg.get("n_splits", 5)),
        },
    )

    # Render and optionally save all six diagnostic figures.
    out_dir = cfg.get("output_dir")
    fig_specs = (
        (
            "intensity_ratio_calendar_timeline.png",
            lambda c: plot_ratio_calendar_timeline(df_ratios, c),
        ),
        (
            "intensity_ratio_spatial_xy.png",
            lambda c: plot_ratio_spatial_xy(df_ratios, c),
        ),
        (
            "intensity_ratio_spectral_overlay.png",
            lambda c: plot_ratio_spectral_overlay(
                ary_intensity, ary_energy, df_ratios, c
            ),
        ),
        (
            "intensity_ratio_signed_time_diff.png",
            lambda c: plot_ratio_vs_signed_time_diff(df_ratios, c),
        ),
        (
            "intensity_ratio_t7_reuse_residuals.png",
            lambda c: plot_ratio_t7_reuse_and_residuals(df_ratios, c),
        ),
        (
            "intensity_ratio_variance_decomposition.png",
            lambda c: plot_ratio_variance_decomposition(df_r2, c),
        ),
    )
    figs: list[plt.Figure] = []
    for filename, builder in fig_specs:
        sub_cfg = {**cfg, "target_region": target_reg, "metric": metric}
        if out_dir:
            sub_cfg["save_path"] = f"{out_dir}/{filename}"
        figs.append(builder(sub_cfg))
    return figs
