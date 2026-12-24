"""Diagnostic plots for inter-tool spot overlap and beam-footprint effects.

Implements six follow-up figures investigating elevated double-ratio spread at
small inter-tool spot distances (``d < 0.3 mm``):
1. ``plot_overlap_distance_by_order`` — R_r vs. d split by measurement order.
2. ``plot_overlap_binned_spread`` — binned std/IQR with CIs & sample counts.
3. ``plot_overlap_distance_vs_time`` — time-confounding & excursion exclusion.
4. ``plot_overlap_delta_xy_map`` — zoomed (delta_x, delta_y) offset maps.
5. ``plot_overlap_multiregion_and_shape`` — spread bars & C1s shape overlay.
6. ``plot_overlap_prior_shot_distance`` — prior-shot d_prev_min on t7 wafers.
"""

from typing import Any

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostics.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_spot_distance_spread_summary,
)
from utility.bundle import SpectralDataBundle
from diagnostics.plot_helpers import (
    draw_binned_median,
    draw_spectral_overlay_column,
    mean_anchor_normalized_curve,
    render_spatial_placeholder,
    resolve_excursion_mask,
    resolve_metric_cols,
    resolve_non_anchor_regions,
    resolve_regions,
)
from visualization.common import check_meta, finish_fig

__all__ = [
    "plot_overlap_distance_by_order",
    "plot_overlap_binned_spread",
    "plot_overlap_distance_vs_time",
    "plot_overlap_delta_xy_map",
    "plot_overlap_multiregion_and_shape",
    "plot_overlap_prior_shot_distance",
    "plot_spot_overlap_diagnostics",
]


def _draw_median_iqr_band(
    ax: plt.Axes,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    color: str,
    label: str,
    n_bins: int = 6,
) -> None:
    """Overlay binned median line and shaded 25%-75% IQR band."""
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)
    xv, yv = x_vals[valid], y_vals[valid]
    if xv.size < 4 or np.unique(xv).size < 2:
        return
    edges = np.linspace(float(np.min(xv)), float(np.max(xv)), n_bins + 1)
    bx: list[float] = []
    q25_l: list[float] = []
    q50_l: list[float] = []
    q75_l: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (xv >= lo) & (xv <= hi if hi == edges[-1] else xv < hi)
        if np.any(mask):
            q25, q50, q75 = np.quantile(yv[mask], [0.25, 0.5, 0.75])
            bx.append(float(np.median(xv[mask])))
            q25_l.append(float(q25))
            q50_l.append(float(q50))
            q75_l.append(float(q75))
    if len(bx) >= 2:
        ax.plot(bx, q50_l, color=color, linewidth=1.7, marker="o", label=label)
        ax.fill_between(bx, q25_l, q75_l, color=color, alpha=0.16)


def _draw_order_zoom_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    region: str,
    cols: dict[str, str],
    threshold: float,
    zoom_max: float,
) -> None:
    """Render Panel A: zoomed R_r vs. d split by measurement order."""
    dist = sub["inter_tool_spot_distance"].to_numpy(dtype=np.float64)
    ratio = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)
    dt_h = sub["signed_time_diff_hours"].to_numpy(dtype=np.float64)
    in_zoom = np.isfinite(dist) & np.isfinite(ratio) & (dist <= zoom_max)
    if not np.any(in_zoom):
        render_spatial_placeholder(
            ax, f"{region} — A: R_r vs. d (Zoomed)", "No samples in zoom range"
        )
        return

    # Split points by measurement order sign (source-first vs target-first).
    src_mask = in_zoom & np.isfinite(dt_h) & (dt_h >= 0.0)
    tgt_mask = in_zoom & np.isfinite(dt_h) & (dt_h < 0.0)
    for mask, color, label in (
        (src_mask, "#1f77b4", "Source first (Δt ≥ 0)"),
        (tgt_mask, "#d62728", "Target first (Δt < 0)"),
    ):
        if np.any(mask):
            ax.scatter(
                dist[mask], ratio[mask], color=color, s=22, alpha=0.45
            )
            _draw_median_iqr_band(
                ax, dist[mask], ratio[mask], color=color, label=label
            )

    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.1)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xlim(0.0, zoom_max)
    ax.set_title(
        f"{region} — A: R_r vs. d by Order", fontsize=10, fontweight="bold"
    )
    ax.set_xlabel("Inter-tool distance d (mm)")
    ax.set_ylabel("Double Ratio R_r")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, linestyle="--", alpha=0.4)


def _scatter_bucket_jitter(
    ax: plt.Axes,
    ratio: np.ndarray,
    buckets: list[tuple[str, str, np.ndarray]],
) -> None:
    """Overlay jittered points for each boxplot bucket."""
    rng = np.random.default_rng(0)
    for idx, (_, color, mask) in enumerate(buckets, start=1):
        vals = ratio[mask]
        if vals.size > 0:
            jitter = rng.uniform(-0.14, 0.14, size=vals.size)
            ax.scatter(
                np.full(vals.size, idx) + jitter,
                vals,
                color=color,
                s=16,
                alpha=0.55,
            )


def _draw_order_boxplot_panel(
    ax: plt.Axes,
    sub: pd.DataFrame,
    region: str,
    cols: dict[str, str],
    threshold: float,
) -> None:
    """Render Panel B: grouped boxplot for (d < thr vs >= thr) x order."""
    # Partition finite rows into 4 (distance x measurement-order) buckets.
    dist = sub["inter_tool_spot_distance"].to_numpy(dtype=np.float64)
    ratio = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)
    dt_h = sub["signed_time_diff_hours"].to_numpy(dtype=np.float64)
    valid = np.isfinite(dist) & np.isfinite(ratio) & np.isfinite(dt_h)
    buckets = [
        (f"d<{threshold:g}\nSrc first", "#1f77b4", valid & (dist < threshold) & (dt_h >= 0)),
        (f"d<{threshold:g}\nTgt first", "#d62728", valid & (dist < threshold) & (dt_h < 0)),
        (f"d≥{threshold:g}\nSrc first", "#1f77b4", valid & (dist >= threshold) & (dt_h >= 0)),
        (f"d≥{threshold:g}\nTgt first", "#d62728", valid & (dist >= threshold) & (dt_h < 0)),
    ]

    # Render filled boxplots for non-empty buckets and overlay raw jitter.
    non_empty = [
        (i + 1, ratio[m]) for i, (_, _, m) in enumerate(buckets) if np.any(m)
    ]
    if non_empty:
        bp = ax.boxplot(
            [arr for _, arr in non_empty],
            positions=[pos for pos, _ in non_empty],
            widths=0.55,
            patch_artist=True,
            showfliers=False,
        )
        for patch, (pos, _) in zip(bp["boxes"], non_empty):
            patch.set_facecolor(buckets[pos - 1][1])
            patch.set_alpha(0.35)
    _scatter_bucket_jitter(ax, ratio, buckets)

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(
        [f"{lbl}\n(n={int(np.sum(m))})" for lbl, _, m in buckets], fontsize=8
    )
    ax.set_title(
        f"{region} — B: Order Split Inside vs. Outside {threshold:g} mm",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_ylabel("Double Ratio R_r")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)


def plot_overlap_distance_by_order(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot R_r vs. spot distance split by measurement order per region."""
    # Resolve non-anchor regions, threshold settings, and column availability.
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(df_ratios, {"region", cols["double_ratio"]}, name="df_ratios")
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    threshold = float(cfg.get("distance_threshold_mm", 0.3))
    zoom_max = float(cfg.get("distance_zoom_max_mm", 0.8))
    has_cols = (
        {"inter_tool_spot_distance", "signed_time_diff_hours"}.issubset(
            df_ratios.columns
        )
        and df_ratios["inter_tool_spot_distance"].notna().any()
    )

    n_rows = len(plot_regions)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(12.8, 4.0 * n_rows), squeeze=False
    )
    for row_idx, region in enumerate(plot_regions):
        if not has_cols:
            render_spatial_placeholder(
                axes[row_idx, 0],
                f"{region} — A: R_r vs. d by Order",
                "Spot distance / lag unavailable",
            )
            render_spatial_placeholder(
                axes[row_idx, 1],
                f"{region} — B: Order Boxplot",
                "Spot distance / lag unavailable",
            )
            continue
        sub = df_ratios[df_ratios["region"] == region].copy()
        _draw_order_zoom_panel(
            axes[row_idx, 0], sub, region, cols, threshold, zoom_max
        )
        _draw_order_boxplot_panel(
            axes[row_idx, 1], sub, region, cols, threshold
        )

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Spot-Overlap Interaction: R_r vs. Distance by Order ({cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def _draw_binned_spread_row(
    row_axes: np.ndarray,
    df_sum: pd.DataFrame,
    region: str,
    threshold: float,
) -> None:
    """Render std(log R_r) + IQR panel and sample-count histogram for region."""
    ax_spread, ax_cnt = row_axes[0], row_axes[1]
    if df_sum.empty:
        render_spatial_placeholder(
            ax_spread, f"{region} — A: Binned Spread", "No finite distances"
        )
        render_spatial_placeholder(
            ax_cnt, f"{region} — B: Sample Counts", "No finite distances"
        )
        return

    # Plot std(log R_r) with bootstrap 95% CIs for All vs Normal subsets.
    all_df = df_sum[df_sum["subset"] == "all"].sort_values("bin_index")
    norm_df = df_sum[df_sum["subset"] == "normal"].sort_values("bin_index")
    labels = list(all_df["bin_label"].astype(str))
    x_pos = np.arange(len(labels))
    ax_iqr = ax_spread.twinx()

    for sub_df, color, ls, label, dx in (
        (all_df, "#1f77b4", "-", "All", -0.1),
        (norm_df, "#2ca02c", "--", "Normal", 0.1),
    ):
        std_v = sub_df["std_log_ratio"].to_numpy(dtype=np.float64)
        ci_lo = sub_df["std_ci_low"].to_numpy(dtype=np.float64)
        ci_hi = sub_df["std_ci_high"].to_numpy(dtype=np.float64)
        yerr_lo = np.where(np.isfinite(ci_lo), np.maximum(0.0, std_v - ci_lo), 0.0)
        yerr_hi = np.where(np.isfinite(ci_hi), np.maximum(0.0, ci_hi - std_v), 0.0)
        ax_spread.errorbar(
            x_pos + dx,
            std_v,
            yerr=[yerr_lo, yerr_hi],
            color=color,
            linestyle=ls,
            marker="o",
            capsize=3,
            label=f"std(log R_r) — {label}",
        )
        ax_iqr.plot(
            x_pos + dx,
            sub_df["iqr_ratio"].to_numpy(dtype=np.float64),
            color=color,
            linestyle=":",
            marker="s",
            markersize=4,
            alpha=0.7,
            label=f"IQR(R_r) — {label}",
        )

    # Mark threshold bin boundary and format dual y-axes.
    highs = all_df["bin_high"].to_numpy(dtype=np.float64)
    thr_idx = int(np.searchsorted(highs, threshold, side="left"))
    ax_spread.axvline(thr_idx + 0.5, color="red", linestyle="--", linewidth=1.0)
    ax_cnt.axvline(thr_idx + 0.5, color="red", linestyle="--", linewidth=1.0)
    ax_spread.set_xticks(x_pos)
    ax_spread.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax_spread.set_ylabel("std(log R_r)")
    ax_iqr.set_ylabel("IQR(R_r)")
    ax_spread.set_title(
        f"{region} — A: Binned Spread (95% CI)", fontsize=10, fontweight="bold"
    )
    # Merge handles from both primary std and twin IQR axes into one legend.
    h_std, l_std = ax_spread.get_legend_handles_labels()
    h_iqr, l_iqr = ax_iqr.get_legend_handles_labels()
    ax_spread.legend(h_std + h_iqr, l_std + l_iqr, loc="upper left", fontsize=7)
    ax_spread.grid(True, linestyle="--", alpha=0.4)

    # Panel B: Sample count bars to rule out density-funnel artifacts.
    width = 0.36
    bars_all = ax_cnt.bar(
        x_pos - width / 2,
        all_df["n_samples"],
        width=width,
        color="#1f77b4",
        label="All",
    )
    ax_cnt.bar(
        x_pos + width / 2,
        norm_df["n_samples"],
        width=width,
        color="#2ca02c",
        label="Normal",
    )
    for bar in bars_all:
        h = bar.get_height()
        if h > 0:
            ax_cnt.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax_cnt.set_xticks(x_pos)
    ax_cnt.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax_cnt.set_ylabel("Sample Count N")
    ax_cnt.set_title(
        f"{region} — B: Sample Counts per Bin", fontsize=10, fontweight="bold"
    )
    ax_cnt.legend(loc="best", fontsize=8)
    ax_cnt.grid(True, axis="y", linestyle="--", alpha=0.4)


def plot_overlap_binned_spread(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot binned std(log R_r), IQR, and sample counts vs. spot distance."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(df_ratios, {"region", cols["double_ratio"]}, name="df_ratios")
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    threshold = float(cfg.get("distance_threshold_mm", 0.3))
    n_rows = len(plot_regions)

    fig, axes = plt.subplots(
        n_rows, 2, figsize=(12.8, 3.8 * n_rows), squeeze=False
    )
    for row_idx, region in enumerate(plot_regions):
        sum_cfg = {**cfg, "target_region": region, "metric": cols["metric"]}
        df_sum = compute_spot_distance_spread_summary(df_ratios, config=sum_cfg)
        _draw_binned_spread_row(axes[row_idx], df_sum, region, threshold)

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Binned Spread & Density Check vs. Spot Distance ({cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def _draw_normal_distance_scatter(
    fig: plt.Figure,
    ax: plt.Axes,
    norm_sub: pd.DataFrame,
    ratio_col: str,
    region: str,
    threshold: float,
    color_by: str,
) -> None:
    """Render Panel B: normal-period R_r vs. d colored by t7_code or reuse."""
    # Choose coloring mode: reuse count colorbar, t7_code groups, or plain.
    if norm_sub.empty:
        render_spatial_placeholder(
            ax, f"{region} — B: Normal R_r vs. d", "No normal-period samples"
        )
        return
    use_reuse = (
        color_by == "reuse"
        and "t7_reuse_count" in norm_sub.columns
        and norm_sub["t7_reuse_count"].notna().any()
    )
    if use_reuse:
        sc = ax.scatter(
            norm_sub["inter_tool_spot_distance"],
            norm_sub[ratio_col],
            c=norm_sub["t7_reuse_count"],
            cmap="viridis",
            s=26,
            alpha=0.85,
        )
        fig.colorbar(sc, ax=ax, label="t7_reuse_count")
    elif "t7_code" in norm_sub.columns and norm_sub["t7_code"].notna().any():
        codes = sorted(norm_sub["t7_code"].dropna().astype(str).unique())
        cmap = plt.get_cmap("tab10" if len(codes) <= 10 else "tab20")
        for idx, code in enumerate(codes):
            c_sub = norm_sub[norm_sub["t7_code"].astype(str) == code]
            ax.scatter(
                c_sub["inter_tool_spot_distance"],
                c_sub[ratio_col],
                color=cmap(idx % cmap.N),
                s=24,
                alpha=0.8,
                label=code,
            )
        ax.legend(loc="best", fontsize=7, ncol=2)
    else:
        ax.scatter(
            norm_sub["inter_tool_spot_distance"],
            norm_sub[ratio_col],
            color="#1f77b4",
            s=24,
            alpha=0.8,
        )

    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.0)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title(
        f"{region} — B: Normal Period R_r vs. d", fontsize=10, fontweight="bold"
    )
    ax.set_xlabel("Inter-tool distance d (mm)")
    ax.set_ylabel("Double Ratio R_r")
    ax.grid(True, linestyle="--", alpha=0.4)


def plot_overlap_distance_vs_time(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot spot distance vs. time and excursion-excluded R_r vs. distance."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(df_ratios, {"region", "time", cols["double_ratio"]}, "df_ratios")
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    threshold = float(cfg.get("distance_threshold_mm", 0.3))
    color_by = str(cfg.get("color_by", "t7_code")).lower()
    has_dist = (
        "inter_tool_spot_distance" in df_ratios.columns
        and df_ratios["inter_tool_spot_distance"].notna().any()
    )

    n_rows = len(plot_regions)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(12.8, 3.9 * n_rows), squeeze=False
    )
    for row_idx, region in enumerate(plot_regions):
        ax_t, ax_n = axes[row_idx, 0], axes[row_idx, 1]
        if not has_dist:
            render_spatial_placeholder(
                ax_t, f"{region} — A: d vs. Time", "Spot distances unavailable"
            )
            render_spatial_placeholder(
                ax_n, f"{region} — B: Normal R_r vs. d", "Spot distances unavailable"
            )
            continue

        # Panel A: Inter-tool distance vs calendar time colored by double ratio.
        sub = df_ratios[df_ratios["region"] == region].sort_values("time").copy()
        exc_mask = resolve_excursion_mask(sub)
        r_vals = sub[cols["double_ratio"]].to_numpy(dtype=np.float64)
        sc = ax_t.scatter(
            sub.loc[~exc_mask, "time"],
            sub.loc[~exc_mask, "inter_tool_spot_distance"],
            c=r_vals[~exc_mask],
            cmap="coolwarm",
            s=26,
            alpha=0.85,
            label="Normal",
        )
        if np.any(exc_mask):
            ax_t.scatter(
                sub.loc[exc_mask, "time"],
                sub.loc[exc_mask, "inter_tool_spot_distance"],
                c=r_vals[exc_mask],
                cmap="coolwarm",
                marker="^",
                edgecolors="red",
                linewidths=0.8,
                s=40,
                label="Excursion",
            )
            ax_t.legend(loc="best", fontsize=7)
        fig.colorbar(sc, ax=ax_t, label="Double Ratio R_r")
        ax_t.axhline(threshold, color="red", linestyle="--", linewidth=1.0)
        ax_t.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax_t.tick_params(axis="x", rotation=25)
        ax_t.set_title(
            f"{region} — A: Spot Distance vs. Time",
            fontsize=10,
            fontweight="bold",
        )
        ax_t.set_ylabel("Inter-tool distance d (mm)")
        ax_t.grid(True, linestyle="--", alpha=0.4)

        _draw_normal_distance_scatter(
            fig, ax_n, sub.loc[~exc_mask], cols["double_ratio"], region, threshold, color_by
        )

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Spot-Distance Time-Confounding Check ({cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def _build_diverging_norm(vals: np.ndarray, vcenter: float) -> Any:
    """Build TwoSlopeNorm centered at vcenter when values straddle center."""
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return None
    vmin, vmax = float(np.min(finite)), float(np.max(finite))
    if vmin < vcenter < vmax:
        return mcolors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    return None


def _draw_delta_xy_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    dx: np.ndarray,
    dy: np.ndarray,
    log_r: np.ndarray,
    *,
    norm: Any,
    zoom_mm: float,
    threshold: float,
    title: str,
) -> None:
    """Render one zoomed (delta_x, delta_y) offset map with radius circle."""
    if dx.size == 0:
        render_spatial_placeholder(ax, title, "No samples in zoom box")
        return
    sc = ax.scatter(
        dx, dy, c=log_r, cmap="coolwarm", norm=norm, s=30, alpha=0.88
    )
    fig.colorbar(sc, ax=ax, label="log(R_r)")
    circ = patches.Circle(
        (0.0, 0.0), threshold, fill=False, linestyle="--", color="black", lw=1.1
    )
    ax.add_patch(circ)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlim(-zoom_mm, zoom_mm)
    ax.set_ylim(-zoom_mm, zoom_mm)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("delta_die_x = X_tgt - X_src (mm)")
    ax.set_ylabel("delta_die_y = Y_tgt - Y_src (mm)")
    ax.grid(True, linestyle="--", alpha=0.35)


def plot_overlap_delta_xy_map(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot zoomed (delta_x, delta_y) offset maps split by measurement order."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(df_ratios, {"region", cols["log_ratio"]}, name="df_ratios")
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    zoom_mm = float(cfg.get("delta_xy_zoom_mm", 0.5))
    threshold = float(cfg.get("distance_threshold_mm", 0.3))
    has_dxy = (
        {"delta_die_x", "delta_die_y", "signed_time_diff_hours"}.issubset(
            df_ratios.columns
        )
        and df_ratios["delta_die_x"].notna().any()
    )

    n_rows = len(plot_regions)
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(11.4, 4.4 * n_rows), squeeze=False
    )
    for row_idx, region in enumerate(plot_regions):
        if not has_dxy:
            render_spatial_placeholder(
                axes[row_idx, 0],
                f"{region} — Source first",
                "delta_die_x/y unavailable",
            )
            render_spatial_placeholder(
                axes[row_idx, 1],
                f"{region} — Target first",
                "delta_die_x/y unavailable",
            )
            continue

        # Filter to zoom box and center diverging colormap on normal median.
        sub = df_ratios[df_ratios["region"] == region].copy()
        dx = sub["delta_die_x"].to_numpy(dtype=np.float64)
        dy = sub["delta_die_y"].to_numpy(dtype=np.float64)
        log_r = sub[cols["log_ratio"]].to_numpy(dtype=np.float64)
        dt_h = sub["signed_time_diff_hours"].to_numpy(dtype=np.float64)
        exc_mask = resolve_excursion_mask(sub)
        norm_med_vals = log_r[~exc_mask & np.isfinite(log_r)]
        vcenter = (
            float(np.median(norm_med_vals)) if norm_med_vals.size > 0 else 0.0
        )
        in_box = (
            np.isfinite(dx)
            & np.isfinite(dy)
            & np.isfinite(log_r)
            & (np.abs(dx) <= zoom_mm)
            & (np.abs(dy) <= zoom_mm)
        )
        norm = _build_diverging_norm(log_r[in_box], vcenter)
        src_m = in_box & np.isfinite(dt_h) & (dt_h >= 0.0)
        tgt_m = in_box & np.isfinite(dt_h) & (dt_h < 0.0)
        _draw_delta_xy_panel(
            fig,
            axes[row_idx, 0],
            dx[src_m],
            dy[src_m],
            log_r[src_m],
            norm=norm,
            zoom_mm=zoom_mm,
            threshold=threshold,
            title=f"{region} — Source first (Δt ≥ 0)",
        )
        _draw_delta_xy_panel(
            fig,
            axes[row_idx, 1],
            dx[tgt_m],
            dy[tgt_m],
            log_r[tgt_m],
            norm=norm,
            zoom_mm=zoom_mm,
            threshold=threshold,
            title=f"{region} — Target first (Δt < 0)",
        )

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Zoomed (ΔX, ΔY) Offset Maps by Order (±{zoom_mm:g} mm, {cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def _draw_multiregion_spread_bars(
    ax: plt.Axes,
    df_ratios: pd.DataFrame,
    regions: list[str],
    log_col: str,
    threshold: float,
) -> None:
    """Render grouped std(log R_r) bars for d < thr vs d >= thr by region."""
    if "inter_tool_spot_distance" not in df_ratios.columns:
        render_spatial_placeholder(
            ax, "A: Multi-Region Spread", "Spot distances unavailable"
        )
        return
    in_stds: list[float] = []
    out_stds: list[float] = []
    in_ns: list[int] = []
    out_ns: list[int] = []
    for reg in regions:
        sub = df_ratios[df_ratios["region"] == reg]
        dist = sub["inter_tool_spot_distance"].to_numpy(dtype=np.float64)
        vals = sub[log_col].to_numpy(dtype=np.float64)
        valid = np.isfinite(dist) & np.isfinite(vals)
        v_in = vals[valid & (dist < threshold)]
        v_out = vals[valid & (dist >= threshold)]
        in_stds.append(float(np.std(v_in, ddof=1)) if v_in.size >= 2 else 0.0)
        out_stds.append(float(np.std(v_out, ddof=1)) if v_out.size >= 2 else 0.0)
        in_ns.append(int(v_in.size))
        out_ns.append(int(v_out.size))

    # Plot side-by-side spread bars with sample-count annotations.
    x_pos = np.arange(len(regions))
    width = 0.36
    b_in = ax.bar(
        x_pos - width / 2,
        in_stds,
        width=width,
        color="#d62728",
        label=f"d < {threshold:g} mm",
    )
    b_out = ax.bar(
        x_pos + width / 2,
        out_stds,
        width=width,
        color="#1f77b4",
        label=f"d ≥ {threshold:g} mm",
    )
    for bars, counts in ((b_in, in_ns), (b_out, out_ns)):
        for bar, cnt in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.004,
                f"n={cnt}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(regions, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("std(log R_r)")
    ax.set_title(
        f"A: Multi-Region Spread (d < {threshold:g} vs. ≥ {threshold:g} mm)",
        fontsize=10,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)


def plot_overlap_multiregion_and_shape(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot multi-region spread bars and target-region shape inside d < thr."""
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(df_ratios, {"region", cols["double_ratio"], cols["log_ratio"]}, "df_ratios")
    target_reg, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    threshold = float(cfg.get("distance_threshold_mm", 0.3))

    # Build 2x2 GridSpec: left spans both rows; right stacks shape overlays.
    fig = plt.figure(figsize=(12.6, 7.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0])
    ax_bars = fig.add_subplot(gs[:, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1], sharex=ax_top)
    _draw_multiregion_spread_bars(
        ax_bars, df_ratios, plot_regions, cols["log_ratio"], threshold
    )

    # Compare bottom 25% vs top 25% R_r target spectra inside d < threshold.
    anchor_suffix = "peak_intensity" if cols["metric"] == "peak" else "net_area"
    anchor_col = f"anchor_target_{anchor_suffix}"
    can_overlay = (
        {"inter_tool_spot_distance", "target_spectrum_index", anchor_col}.issubset(
            df_ratios.columns
        )
    )
    if can_overlay:
        sub_in = df_ratios[
            (df_ratios["region"] == target_reg)
            & (df_ratios["inter_tool_spot_distance"] < threshold)
        ].copy()
        r_vals = sub_in[cols["double_ratio"]].to_numpy(dtype=np.float64)
        finite = r_vals[np.isfinite(r_vals)]
    else:
        sub_in = df_ratios.iloc[:0]
        finite = np.array([])

    if finite.size >= 2:
        q_lo = float(np.quantile(finite, 0.25))
        q_hi = float(np.quantile(finite, 0.75))
        grp_lo = sub_in[sub_in[cols["double_ratio"]] <= q_lo]
        grp_hi = sub_in[sub_in[cols["double_ratio"]] >= q_hi]
        e_lo, y_lo = mean_anchor_normalized_curve(
            grp_lo, ary_intensity, ary_energy, "target_spectrum_index", anchor_col
        )
        e_hi, y_hi = mean_anchor_normalized_curve(
            grp_hi, ary_intensity, ary_energy, "target_spectrum_index", anchor_col
        )
        draw_spectral_overlay_column(
            ax_top,
            ax_bot,
            (e_lo, y_lo, e_hi, y_hi),
            (
                "Low-R_r (Bottom 25%)",
                "High-R_r (Top 25%)",
                f"Target ({target_reg}, d<{threshold:g} mm)",
                f"{target_reg} / {anchor_reg or 'anchor'}",
            ),
        )
    else:
        render_spatial_placeholder(
            ax_top,
            f"B: {target_reg} Inside d < {threshold:g} mm",
            f"Need ≥2 samples with d < {threshold:g} mm",
        )
        render_spatial_placeholder(
            ax_bot,
            f"B: {target_reg} Peak-Normalized Shape",
            f"Need ≥2 samples with d < {threshold:g} mm",
        )

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Multi-Region Overlap Spread & {target_reg} Shape ({cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.94),
    )
    return fig


def _draw_prior_shot_panel(
    ax: plt.Axes,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    color: str,
    title: str,
    xlabel: str,
    ylabel: str,
    threshold: float,
) -> None:
    """Render anchor-normalized intensity vs. prior-shot min distance."""
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)
    if not np.any(valid):
        render_spatial_placeholder(ax, title, "d_prev_min unavailable")
        return
    ax.scatter(x_vals[valid], y_vals[valid], color=color, s=24, alpha=0.7)
    draw_binned_median(ax, x_vals[valid], y_vals[valid], n_bins=6)
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.0)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)


def _draw_center_delta_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    sub: pd.DataFrame,
    ratio_col: str,
    region: str,
) -> None:
    """Render Panel C: R_r vs. (target - source) die-center distance."""
    # Validate die-center radial distance columns and finite values.
    req = {"source_die_center_distance", "target_die_center_distance"}
    if not req.issubset(sub.columns):
        render_spatial_placeholder(
            ax, f"{region} — C: R_r vs. Center Δr", "Center distances unavailable"
        )
        return
    dr = (
        sub["target_die_center_distance"].to_numpy(dtype=np.float64)
        - sub["source_die_center_distance"].to_numpy(dtype=np.float64)
    )
    r_vals = sub[ratio_col].to_numpy(dtype=np.float64)
    valid = np.isfinite(dr) & np.isfinite(r_vals)
    if not np.any(valid):
        render_spatial_placeholder(
            ax, f"{region} — C: R_r vs. Center Δr", "No finite center offsets"
        )
        return

    # Color finite t7_reuse_count points via colormap; plot missing in gray.
    if "t7_reuse_count" in sub.columns:
        reuse = pd.to_numeric(sub["t7_reuse_count"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        has_reuse = valid & np.isfinite(reuse)
        no_reuse = valid & ~np.isfinite(reuse)
        if np.any(has_reuse):
            sc = ax.scatter(
                dr[has_reuse],
                r_vals[has_reuse],
                c=reuse[has_reuse],
                cmap="viridis",
                s=26,
                alpha=0.85,
            )
            fig.colorbar(sc, ax=ax, label="t7_reuse_count")
        if np.any(no_reuse):
            ax.scatter(
                dr[no_reuse],
                r_vals[no_reuse],
                color="gray",
                marker="x",
                s=24,
                alpha=0.65,
                label="Unknown reuse",
            )
            ax.legend(loc="best", fontsize=7)
    else:
        ax.scatter(dr[valid], r_vals[valid], color="#2ca02c", s=26, alpha=0.8)

    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_title(
        f"{region} — C: R_r vs. Radial Δr", fontsize=10, fontweight="bold"
    )
    ax.set_xlabel("r_target - r_source from die center (mm)")
    ax.set_ylabel("Double Ratio R_r")
    ax.grid(True, linestyle="--", alpha=0.4)


def plot_overlap_prior_shot_distance(
    df_ratios: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot anchor-normalized ratios vs. nearest-prior-shot distance."""
    # Resolve non-anchor regions and build one 3-panel row per region.
    cfg = plot_config or {}
    cols = resolve_metric_cols(str(cfg.get("metric", "peak")))
    check_meta(
        df_ratios,
        {"region", cols["src_norm"], cols["tgt_norm"], cols["double_ratio"]},
        name="df_ratios",
    )
    _, anchor_reg = resolve_regions(df_ratios, cfg)
    plot_regions = resolve_non_anchor_regions(df_ratios, anchor_reg, cfg)
    threshold = float(cfg.get("distance_threshold_mm", 0.3))
    n_rows = len(plot_regions)

    fig, axes = plt.subplots(
        n_rows, 3, figsize=(15.0, 4.0 * n_rows), squeeze=False
    )
    for row_idx, region in enumerate(plot_regions):
        sub = df_ratios[df_ratios["region"] == region].copy()
        src_d = (
            sub["source_prior_shot_min_distance"].to_numpy(dtype=np.float64)
            if "source_prior_shot_min_distance" in sub.columns
            else np.array([])
        )
        tgt_d = (
            sub["target_prior_shot_min_distance"].to_numpy(dtype=np.float64)
            if "target_prior_shot_min_distance" in sub.columns
            else np.array([])
        )
        _draw_prior_shot_panel(
            axes[row_idx, 0],
            src_d,
            sub[cols["src_norm"]].to_numpy(dtype=np.float64) if src_d.size else np.array([]),
            color="#1f77b4",
            title=f"{region} — A: Source vs. d_prev_min",
            xlabel="Source d_prev_min (mm)",
            ylabel=f"{region} / {anchor_reg or 'anchor'}",
            threshold=threshold,
        )
        _draw_prior_shot_panel(
            axes[row_idx, 1],
            tgt_d,
            sub[cols["tgt_norm"]].to_numpy(dtype=np.float64) if tgt_d.size else np.array([]),
            color="#d62728",
            title=f"{region} — B: Target vs. d_prev_min",
            xlabel="Target d_prev_min (mm)",
            ylabel=f"{region} / {anchor_reg or 'anchor'}",
            threshold=threshold,
        )
        _draw_center_delta_panel(
            fig, axes[row_idx, 2], sub, cols["double_ratio"], region
        )

    finish_fig(
        fig,
        cfg,
        title=cfg.get(
            "title",
            f"Prior-Shot Overlap (d_prev_min) on Reused Wafers ({cols['label']})",
        ),
        tight_layout_rect=(0.0, 0.0, 1.0, 0.96),
    )
    return fig


def plot_spot_overlap_diagnostics(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Compute paired ratios (or reuse precomputed) and render 6 plots."""
    cfg = plot_config or {}
    metric = str(cfg.get("metric", "peak"))
    ratio_cfg = {
        **cfg,
        "excursion_metric": str(cfg.get("excursion_metric", metric)),
    }
    precomputed = cfg.get("df_ratios")
    df_ratios = (
        precomputed
        if isinstance(precomputed, pd.DataFrame)
        else compute_paired_intensity_ratios(
            SpectralDataBundle(ary_intensity, ary_energy, df_meta),
            config=ratio_cfg,
        )
    )
    if df_ratios.empty:
        return []

    # Render and optionally save all six spot-overlap diagnostic figures.
    out_dir = cfg.get("output_dir")
    fig_specs = (
        (
            "spot_overlap_distance_by_order.png",
            lambda c: plot_overlap_distance_by_order(df_ratios, c),
        ),
        (
            "spot_overlap_binned_spread.png",
            lambda c: plot_overlap_binned_spread(df_ratios, c),
        ),
        (
            "spot_overlap_distance_vs_time.png",
            lambda c: plot_overlap_distance_vs_time(df_ratios, c),
        ),
        (
            "spot_overlap_delta_xy_map.png",
            lambda c: plot_overlap_delta_xy_map(df_ratios, c),
        ),
        (
            "spot_overlap_multiregion_and_shape.png",
            lambda c: plot_overlap_multiregion_and_shape(
                ary_intensity, ary_energy, df_ratios, c
            ),
        ),
        (
            "spot_overlap_prior_shot_distance.png",
            lambda c: plot_overlap_prior_shot_distance(df_ratios, c),
        ),
    )
    figs: list[plt.Figure] = []
    for filename, builder in fig_specs:
        sub_cfg = {**cfg, "metric": metric}
        if out_dir:
            sub_cfg["save_path"] = f"{out_dir}/{filename}"
        figs.append(builder(sub_cfg))
    return figs
