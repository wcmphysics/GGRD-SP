"""Diagnostic plots for varying cross-tool XPS intensity ratios.

Implements the six diagnostic figures specified in
``docs/2026-12-26_intensity_ratio_diagnostics.md``:
1. Tool-separated calendar timeline with ``t7_code`` wafer-swap markers.
2. Spatial ``(die_x, die_y)`` time-confounding and beam-overlap check.
3. Normal vs. excursion spectral shape and difference overlays.
4. Double ratio vs. signed ``target_time - source_time`` lag.
5. Physical wafer reuse (``t7_code``) lifetime and residual drivers.
6. Progressive cross-validated R^2 variance decomposition bar chart.
"""

import warnings
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.protocols import NamedFigure
from utility.region_resolution import (
    resolve_non_anchor_regions,
    resolve_regions,
)
from visualization.common import (
    build_category_color_map,
    check_meta,
    finish_fig,
    setup_subplot_grid,
)
from visualization.diagnostic_helpers import (
    draw_binned_median,
    draw_spectral_overlay_column,
    mean_anchor_normalized_curve,
    render_spatial_placeholder,
    resolve_excursion_mask,
    resolve_metric_cols,
)

__all__ = [
    "plot_ratio_calendar_timeline",
    "plot_ratio_spatial_xy",
    "plot_ratio_spectral_overlay",
    "plot_all_ratio_spectral_overlays",
    "plot_ratio_vs_signed_time_diff",
    "plot_ratio_t7_reuse_and_residuals",
    "plot_ratio_variance_decomposition",
    "plot_intensity_ratio_diagnostics",
]


def _subject_color_map(subjects: list[str]) -> dict[str, Any]:
    """Assign distinct tab10/tab20 colors to sorted subject names."""
    return build_category_color_map(subjects, cmap_name="tab10" if len(subjects) <= 10 else "tab20")


def _extract_subject_series(df_sub: pd.DataFrame) -> pd.Series:
    """Return non-null string subject series, defaulting to 'Unknown'."""
    if "subject" not in df_sub.columns:
        return pd.Series("Unknown", index=df_sub.index, dtype="object")
    return df_sub["subject"].fillna("Unknown").astype(str)


def _draw_t7_swap_lines(ax: plt.Axes, df_sub: pd.DataFrame) -> None:
    """Draw vertical dashed lines where physical t7_code wafer changes."""
    if "t7_code" not in df_sub.columns or df_sub["t7_code"].isna().all():
        return
    ordered = df_sub.dropna(subset=["t7_code"]).sort_values("time").drop_duplicates(subset=["time", "t7_code"])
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


def _draw_subject_timeline_column(
    col_axes: np.ndarray,
    df_subj: pd.DataFrame,
    subj_name: str,
    target_reg: str,
    anchor_reg: str,
    cols: dict[str, str],
) -> None:
    """Render 3 stacked timeline panels for a single subject column."""
    sub_tgt = df_subj[df_subj["region"] == target_reg].sort_values("time")
    ratio_lbl = f"{target_reg} / {anchor_reg}" if anchor_reg else target_reg

    # Rows 0-1: Target and source tool anchor-normalized target_region ratios.
    panel_specs = (
        (col_axes[0], cols["tgt_norm"], f"{subj_name} | Target: {ratio_lbl}", "#d62728"),
        (col_axes[1], cols["src_norm"], f"{subj_name} | Source: {ratio_lbl}", "#1f77b4"),
    )
    for ax, col_key, title, color in panel_specs:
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

    # Row 2: Double ratio R_r across all non-anchor regions of this subject.
    regions = sorted(r for r in df_subj["region"].astype(str).unique() if r != anchor_reg)
    cmap = plt.get_cmap("tab10")
    for idx, reg in enumerate(regions):
        r_sub = df_subj[df_subj["region"] == reg].sort_values("time")
        is_main = reg == target_reg
        col_axes[2].scatter(
            r_sub["time"],
            r_sub[cols["double_ratio"]],
            color=cmap(idx % cmap.N),
            s=28 if is_main else 16,
            alpha=0.88 if is_main else 0.45,
            label=reg,
            edgecolors="none",
        )
    col_axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    _draw_t7_swap_lines(col_axes[2], sub_tgt)
    col_axes[2].set_title(
        f"{subj_name} | Double Ratio R_r (anchor = {anchor_reg or 'none'})",
        fontsize=10,
        fontweight="bold",
    )
    col_axes[2].set_ylabel("Double Ratio R_r")
    col_axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    col_axes[2].tick_params(axis="x", rotation=25)
    col_axes[2].legend(loc="best", fontsize=8, ncol=min(4, max(1, len(regions))))
    col_axes[2].grid(True, linestyle="--", alpha=0.4)


def plot_ratio_calendar_timeline(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot 3xM tool-separated ratio timeline separated by subject."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(
        df_ratios,
        {"time", "region", cols["src_norm"], cols["tgt_norm"], cols["double_ratio"]},
        name="df_ratios",
    )
    target_reg, anchor_reg = resolve_regions(df_ratios, cfg)
    subj_series = _extract_subject_series(df_ratios)
    subjects = sorted(subj_series.unique())
    n_subjs = len(subjects)

    # Create 3 rows x M subject columns (6 panels for 2 subjects).
    fig, axes = plt.subplots(3, n_subjs, figsize=(8.2 * n_subjs, 8.6), sharex="col", squeeze=False)
    for col_idx, subj_name in enumerate(subjects):
        df_subj = df_ratios[subj_series == subj_name]
        _draw_subject_timeline_column(axes[:, col_idx], df_subj, subj_name, target_reg, anchor_reg, cols)

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Intensity Ratio Calendar Timeline ({target_reg}, {cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def _draw_spatial_date_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    sub: pd.DataFrame,
    exc_mask: np.ndarray,
    t_days: np.ndarray,
) -> None:
    """Render Panel A: (X, Y) scatter colored by calendar date."""
    # Plot normal points with circles and excursion points with triangles.
    finite_t = t_days[np.isfinite(t_days)]
    vmin = float(np.min(finite_t)) if finite_t.size else None
    vmax = float(np.max(finite_t)) if finite_t.size else None
    cbar_sc = None
    if np.any(~exc_mask):
        cbar_sc = ax.scatter(
            sub.loc[~exc_mask, "source_die_x"],
            sub.loc[~exc_mask, "source_die_y"],
            c=t_days[~exc_mask],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            marker="o",
            s=32,
            alpha=0.85,
            label="Normal",
        )
    if np.any(exc_mask):
        exc_sc = ax.scatter(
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
        if cbar_sc is None:
            cbar_sc = exc_sc
        ax.legend(loc="best", fontsize=8)
    if cbar_sc is not None:
        fig.colorbar(cbar_sc, ax=ax, label="Days since start")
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
        render_spatial_placeholder(ax, "B: (X, Y) Normal Period", "No normal-period samples")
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
    has_dist = "inter_tool_spot_distance" in sub.columns and sub["inter_tool_spot_distance"].notna().any()
    if not has_dist:
        render_spatial_placeholder(ax, "C: Ratio vs. Spot Distance d", "Spot distances unavailable")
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
    draw_binned_median(ax, dist, ratio_vals, n_bins=6)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("C: Ratio vs. Spot Distance d", fontsize=10, fontweight="bold")
    ax.set_xlabel("Inter-tool distance d (mm)")
    ax.set_ylabel("Double Ratio R_r")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)


def _draw_spatial_region_row(
    fig: plt.Figure,
    row_axes: np.ndarray,
    df_ratios: pd.DataFrame,
    region: str,
    cols: dict[str, str],
    req_die: int,
) -> int | None:
    """Render one 3-panel spatial diagnostic row for a single region."""
    sub_reg = df_ratios[(df_ratios["region"] == region) & df_ratios["die"].notna()].copy()
    avail_dies = sorted(sub_reg["die"].astype(int).unique())
    if not avail_dies:
        for ax, ttl in (
            (row_axes[0], f"{region} — A: (X, Y) by Date"),
            (row_axes[1], f"{region} — B: (X, Y) Normal"),
            (row_axes[2], f"{region} — C: Ratio vs. d"),
        ):
            render_spatial_placeholder(ax, ttl, f"No die rows for '{region}'")
        return None

    # Select requested die (or first available) and verify coordinates exist.
    if req_die in avail_dies:
        chosen_die = req_die
    else:
        chosen_die = avail_dies[0]
        warnings.warn(
            f"Requested die {req_die} not available for region '{region}'; "
            f"falling back to die {chosen_die} (available: {avail_dies}).",
            UserWarning,
            stacklevel=2,
        )
    sub = sub_reg[sub_reg["die"].astype(int) == chosen_die].copy()
    has_xy = (
        {"source_die_x", "source_die_y"}.issubset(sub.columns)
        and sub["source_die_x"].notna().any()
        and sub["source_die_y"].notna().any()
    )
    if not has_xy:
        for ax, ttl in (
            (row_axes[0], f"{region} — A: (X, Y) by Date"),
            (row_axes[1], f"{region} — B: (X, Y) Normal"),
            (row_axes[2], f"{region} — C: Ratio vs. d"),
        ):
            render_spatial_placeholder(ax, ttl, "die_x / die_y coordinates\nnot available")
        return chosen_die

    # Render Panels A, B, C and prepend the region label to each title.
    exc_mask = resolve_excursion_mask(sub)
    t_dt = pd.to_datetime(sub["time"], errors="coerce")
    t_days = (t_dt - t_dt.min()).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    ratio_vals = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)
    _draw_spatial_date_panel(fig, row_axes[0], sub, exc_mask, t_days)
    _draw_spatial_normal_ratio_panel(fig, row_axes[1], sub, exc_mask, ratio_vals)
    _draw_spatial_distance_panel(row_axes[2], sub, exc_mask, ratio_vals)
    row_axes[0].set_title(
        f"{region} — A: (X, Y) by Date (Die {chosen_die})",
        fontsize=10,
        fontweight="bold",
    )
    row_axes[1].set_title(f"{region} — B: (X, Y) Normal", fontsize=10, fontweight="bold")
    row_axes[2].set_title(f"{region} — C: Ratio vs. d", fontsize=10, fontweight="bold")
    return chosen_die


def plot_ratio_spatial_xy(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot multi-region 3-panel spatial (die_x, die_y) confounding check."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(df_ratios, {"region", "die", "time", cols["double_ratio"]}, "df_ratios")
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    req_die = int(cfg.get("die", 0))
    n_rows = len(plot_regions)

    fig, axes = plt.subplots(n_rows, 3, figsize=(15.0, 4.2 * n_rows), squeeze=False)
    chosen_dies: list[int] = []
    for row_idx, region in enumerate(plot_regions):
        chosen = _draw_spatial_region_row(fig, axes[row_idx], df_ratios, region, cols, req_die)
        if chosen is not None and chosen not in chosen_dies:
            chosen_dies.append(chosen)

    if len(chosen_dies) == 1:
        die_label = f"Die {chosen_dies[0]}"
    elif len(chosen_dies) > 1:
        die_label = f"Dies {chosen_dies}"
    else:
        die_label = f"Die {req_die}"
    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Spatial (X, Y) Time-Confounding & Overlap (All Non-Anchor Regions, {die_label})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def _select_overlay_groups(sub: pd.DataFrame, ratio_col: str) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Select Normal/Excursion groups or bottom/top 20% quantiles."""
    exc_mask = resolve_excursion_mask(sub)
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


def plot_ratio_spectral_overlay(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot Normal vs. Excursion anchor- and peak-normalized overlays."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    anchor_suffix = "peak_intensity" if cols["metric"] == "peak" else "area"
    src_anchor_col = f"anchor_source_{anchor_suffix}"
    tgt_anchor_col = f"anchor_target_{anchor_suffix}"
    check_meta(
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
    target_reg, anchor_reg = resolve_regions(df_ratios, cfg)
    sub = df_ratios[df_ratios["region"] == target_reg].copy()
    grp_lo, grp_hi, lbl_lo, lbl_hi = _select_overlay_groups(sub, cols["double_ratio"])
    ratio_label = f"{target_reg} / {anchor_reg or 'anchor'}"
    tool_specs = (
        ("Source Tool", "source_spectrum_index", src_anchor_col),
        ("Target Tool", "target_spectrum_index", tgt_anchor_col),
    )

    # Render source and target overlay columns on shared binding-energy axes.
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex="col")
    for col_idx, (tool_title, idx_col, anchor_col) in enumerate(tool_specs):
        e_lo, y_lo = mean_anchor_normalized_curve(grp_lo, ary_intensity, ary_energy, idx_col, anchor_col)
        e_hi, y_hi = mean_anchor_normalized_curve(grp_hi, ary_intensity, ary_energy, idx_col, anchor_col)
        draw_spectral_overlay_column(
            axes[0, col_idx],
            axes[1, col_idx],
            (e_lo, y_lo, e_hi, y_hi),
            (lbl_lo, lbl_hi, tool_title, ratio_label),
        )

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Spectral Shape & Difference Overlay ({target_reg}: {lbl_lo} vs. {lbl_hi})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.95),
    )
    return fig


def _build_all_ratio_overlay_named_figures(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[NamedFigure]:
    """Build pure NamedFigure overlays for each non-anchor spectral region."""
    cfg = plot_config or {}
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    return [
        NamedFigure(
            stem=f"intensity_ratio_spectral_overlay_{region}",
            figure=plot_ratio_spectral_overlay(
                ary_intensity,
                ary_energy,
                df_ratios,
                {**cfg, "target_region": region},
            ),
            save_dpi=150,
            rendered_name="intensity_ratio_diagnostics",
        )
        for region in plot_regions
    ]


def plot_all_ratio_spectral_overlays(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Render one spectral overlay figure per non-anchor spectral region."""
    return [
        item.figure
        for item in _build_all_ratio_overlay_named_figures(ary_intensity, ary_energy, df_ratios, plot_config)
    ]


def _scatter_order_group(
    ax: plt.Axes,
    dt_h: np.ndarray,
    ratio_vals: np.ndarray,
    mask: np.ndarray,
    exc_mask: np.ndarray,
    *,
    color: str,
    label: str,
) -> None:
    """Scatter Normal circles and Excursion triangles for one order group."""
    norm_sel = mask & ~exc_mask
    exc_sel = mask & exc_mask
    if np.any(norm_sel):
        ax.scatter(
            dt_h[norm_sel],
            ratio_vals[norm_sel],
            color=color,
            marker="o",
            s=28,
            alpha=0.75,
            label=label,
        )
    if np.any(exc_sel):
        ax.scatter(
            dt_h[exc_sel],
            ratio_vals[exc_sel],
            color=color,
            marker="^",
            edgecolors="black",
            linewidths=0.6,
            s=38,
            alpha=0.88,
            label=f"{label} (exc)",
        )


def _draw_signed_lag_region_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    region: str,
    cols: dict[str, str],
) -> None:
    """Render signed wait-time scatter for one non-anchor region panel."""
    # Split paired rows by measurement order (source-first vs target-first).
    exc_mask = resolve_excursion_mask(sub)
    dt_h = sub["signed_time_diff_hours"].to_numpy(dtype=np.float64)
    ratio_vals = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)
    src_first = np.isfinite(dt_h) & (dt_h >= 0.0)
    tgt_first = np.isfinite(dt_h) & (dt_h < 0.0)

    _scatter_order_group(
        ax,
        dt_h,
        ratio_vals,
        src_first,
        exc_mask,
        color="#1f77b4",
        label="Source first (Δt ≥ 0)",
    )
    _scatter_order_group(
        ax,
        dt_h,
        ratio_vals,
        tgt_first,
        exc_mask,
        color="#d62728",
        label="Target first (Δt < 0)",
    )
    draw_binned_median(ax, dt_h, ratio_vals, n_bins=8)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.1)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title(region, fontsize=10, fontweight="bold")
    ax.set_xlabel("target_time - source_time (hours)")
    ax.set_ylabel(f"Double Ratio R_r ({cols['label']})")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.4)


def plot_ratio_vs_signed_time_diff(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot double ratio vs. signed lag across all non-anchor regions."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(
        df_ratios,
        {"region", "signed_time_diff_hours", cols["double_ratio"]},
        name="df_ratios",
    )
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    fig, _, flat_axes = setup_subplot_grid(len(plot_regions), max_cols=3, col_w=5.4, row_h=4.0)
    for ax, region in zip(flat_axes, plot_regions, strict=False):
        sub = df_ratios[df_ratios["region"] == region].copy()
        _draw_signed_lag_region_panel(ax, sub, region, cols)

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Double Ratio vs. Signed Wait Time ({cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.94),
    )
    return fig


def _lookup_preferred_bulk_ratio(
    df_ratios: pd.DataFrame,
    sub_target: pd.DataFrame,
    key_cols: list[str],
    raw_col: str,
    target_reg: str,
    anchor_reg: str,
) -> tuple[np.ndarray, str] | None:
    """Return Si2p/Al2p or Al2p/O1s ratio when distinct from Panel B."""
    avail = set(df_ratios["region"].astype(str).unique())
    piv = df_ratios.pivot_table(index=key_cols, columns="region", values=raw_col, aggfunc="mean").reset_index()
    merged = sub_target[key_cols].merge(piv, on=key_cols, how="left")
    for num_reg, den_reg in (("Si2p", "Al2p"), ("Al2p", "O1s")):
        if (num_reg, den_reg) == (target_reg, anchor_reg):
            continue
        if {num_reg, den_reg}.issubset(avail):
            num = merged[num_reg].to_numpy(dtype=np.float64)
            den = merged[den_reg].to_numpy(dtype=np.float64)
            out = np.where((den > 1e-12) & np.isfinite(num), num / den, np.nan)
            return out, f"Source {num_reg} / {den_reg}"
    return None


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
        if "measurement_id" in df_ratios.columns and df_ratios["measurement_id"].notna().all()
        else ["time", "die"]
    )
    raw_col = "source_peak_intensity" if "peak" in norm_col else "source_area"
    avail = set(df_ratios["region"].astype(str).unique())

    # Prefer Si2p/Al2p or Al2p/O1s when raw source intensities are present.
    if raw_col in df_ratios.columns:
        preferred = _lookup_preferred_bulk_ratio(df_ratios, sub_target, key_cols, raw_col, target_reg, anchor_reg)
        if preferred is not None:
            return preferred

    # Fall back to another non-target, non-anchor region normalized by anchor.
    others = sorted(r for r in avail if r not in {target_reg, anchor_reg})
    if others:
        reg_alt = others[0]
        alt_piv = df_ratios[df_ratios["region"] == reg_alt].groupby(key_cols, as_index=False)[norm_col].mean()
        alt_vals = sub_target[key_cols].merge(alt_piv, on=key_cols, how="left")[norm_col].to_numpy(dtype=np.float64)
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
            c_exc = resolve_excursion_mask(c_sub)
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


def _draw_subject_colored_residual_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    x_vals: np.ndarray,
    ratio_vals: np.ndarray,
    subj_colors: dict[str, Any],
    *,
    title: str,
    xlabel: str,
) -> None:
    """Render residual scatter panel colored by subject with exc markers."""
    # Scatter normal circles and excursion triangles per subject group.
    exc_mask = resolve_excursion_mask(sub)
    subj_series = _extract_subject_series(sub).to_numpy()
    for subj_name, color in subj_colors.items():
        m_mask = subj_series == subj_name
        if not np.any(m_mask):
            continue
        norm_sel = m_mask & ~exc_mask
        exc_sel = m_mask & exc_mask
        if np.any(norm_sel):
            ax.scatter(
                x_vals[norm_sel],
                ratio_vals[norm_sel],
                color=color,
                marker="o",
                s=26,
                alpha=0.78,
                label=subj_name,
            )
        if np.any(exc_sel):
            ax.scatter(
                x_vals[exc_sel],
                ratio_vals[exc_sel],
                color=color,
                marker="^",
                edgecolors="black",
                linewidths=0.6,
                s=36,
                alpha=0.88,
                label=f"{subj_name} (exc)" if not np.any(norm_sel) else None,
            )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Double Ratio R_r")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.4)


def _draw_t7_reuse_region_row(
    row_axes: np.ndarray,
    df_ratios: pd.DataFrame,
    region: str,
    anchor_reg: str,
    cols: dict[str, str],
    subj_colors: dict[str, Any],
) -> None:
    """Render Panels A, B, C for one non-anchor region row."""
    # Panel A: wafer reuse count; Panels B-C: subject-colored residuals.
    sub = df_ratios[df_ratios["region"] == region].sort_values("time").copy()
    ratio_vals = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)
    _draw_t7_reuse_panel(row_axes[0], sub, cols["double_ratio"], ratio_vals)
    row_axes[0].set_title(f"{region} — A: Wafer Reuse (t7_code)", fontsize=10, fontweight="bold")
    _draw_subject_colored_residual_panel(
        row_axes[1],
        sub,
        sub[cols["src_norm"]].to_numpy(dtype=np.float64),
        ratio_vals,
        subj_colors,
        title=f"{region} — B: Linearity vs. Source Ratio",
        xlabel=f"Source {region} / {anchor_reg or 'anchor'}",
    )
    sec_vals, sec_label = _select_secondary_ratio_series(df_ratios, sub, region, anchor_reg, cols["src_norm"])
    if sec_vals.size > 0 and np.any(np.isfinite(sec_vals)):
        _draw_subject_colored_residual_panel(
            row_axes[2],
            sub,
            sec_vals,
            ratio_vals,
            subj_colors,
            title=f"{region} — C: Bulk / Thickness Proxy",
            xlabel=sec_label,
        )
    else:
        render_spatial_placeholder(
            row_axes[2],
            f"{region} — C: Bulk / Thickness Proxy",
            "No secondary region available",
        )


def plot_ratio_t7_reuse_and_residuals(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot multi-region QC wafer reuse and subject-colored residuals."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(
        df_ratios,
        {"region", "time", cols["double_ratio"], cols["src_norm"]},
        name="df_ratios",
    )
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    subjects = sorted(_extract_subject_series(df_ratios).unique())
    subj_colors = _subject_color_map(subjects)
    n_rows = len(plot_regions)

    fig, axes = plt.subplots(n_rows, 3, figsize=(15.0, 4.2 * n_rows), squeeze=False)
    for row_idx, region in enumerate(plot_regions):
        _draw_t7_reuse_region_row(axes[row_idx], df_ratios, region, anchor_reg, cols, subj_colors)

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"QC Wafer Reuse & Residual Drivers ({cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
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
        render_spatial_placeholder(
            ax,
            "Progressive Variance Explained (R^2)",
            "Insufficient data for R^2 decomposition",
        )
        finish_fig(fig, cfg, title=cfg.get("title"))
        return fig

    # Extract ordered R^2 values, increments, and active flags.
    check_meta(df_r2, {"step_label", "r2_score", "delta_r2"}, name="df_r2")
    labels = list(df_r2["step_label"].astype(str))
    r2_vals = df_r2["r2_score"].to_numpy(dtype=np.float64)
    delta_vals = df_r2["delta_r2"].to_numpy(dtype=np.float64)
    active = df_r2["active"].to_numpy(dtype=bool) if "active" in df_r2.columns else np.ones(len(df_r2), dtype=bool)

    # Render bars with cumulative R^2 and incremental delta labels.
    colors = ["#1f77b4" if flag else "#b0b0b0" for flag in active]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, r2_vals, color=colors, edgecolor="black", linewidth=0.6)
    for bar, r2_v, d_v in zip(bars, r2_vals, delta_vals, strict=True):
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

    finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Progressive Variance Explained (log Double Ratio)"),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.94),
    )
    return fig


def build_intensity_ratio_diagnostic_figures(
    bundle: SpectralDataBundle,
    df_ratios: pd.DataFrame,
    df_r2: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[NamedFigure]:
    """Build pure NamedFigure items for intensity-ratio diagnostics."""
    if df_ratios.empty:
        return []
    cfg = plot_config or {}
    metric = str(cfg.get("metric", "peak"))
    target_reg, _ = resolve_regions(df_ratios, cfg)
    fig_specs = (
        (
            "intensity_ratio_calendar_timeline",
            lambda c: plot_ratio_calendar_timeline(df_ratios, c),
        ),
        (
            "intensity_ratio_spatial_xy",
            lambda c: plot_ratio_spatial_xy(df_ratios, c),
        ),
        (
            "intensity_ratio_signed_time_diff",
            lambda c: plot_ratio_vs_signed_time_diff(df_ratios, c),
        ),
        (
            "intensity_ratio_t7_reuse_residuals",
            lambda c: plot_ratio_t7_reuse_and_residuals(df_ratios, c),
        ),
        (
            "intensity_ratio_variance_decomposition",
            lambda c: plot_ratio_variance_decomposition(df_r2, c),
        ),
    )
    items = [
        NamedFigure(
            stem=stem,
            figure=builder({**cfg, "target_region": target_reg, "metric": metric}),
            save_dpi=150,
            rendered_name="intensity_ratio_diagnostics",
        )
        for stem, builder in fig_specs
    ]
    overlay_cfg = {**cfg, "metric": metric}
    items.extend(
        _build_all_ratio_overlay_named_figures(bundle.ary_intensity, bundle.ary_energy, df_ratios, overlay_cfg)
    )
    return items


def plot_intensity_ratio_diagnostics(
    bundle: SpectralDataBundle,
    df_ratios: pd.DataFrame,
    df_r2: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Render all 6 intensity-ratio diagnostic figures from precomputed data."""
    return [item.figure for item in build_intensity_ratio_diagnostic_figures(bundle, df_ratios, df_r2, plot_config)]
