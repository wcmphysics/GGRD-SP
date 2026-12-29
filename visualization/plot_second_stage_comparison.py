"""Stage 14 comparison plots for 1st-stage vs 2nd-stage residual models."""

import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from schemas.bundle import SpectralDataBundle
from visualization.common import (
    check_meta,
    finalize_plot,
    finish_fig,
    prepare_canvas,
)
from visualization.plot_prediction_comparison import (
    _match_comparison_indices,
    _resolve_comparison_regions,
    _resolve_comparison_session_data,
    _row_norm_scale,
)

__all__ = [
    "plot_second_stage_atomic_comparison",
    "plot_second_stage_chebyshev_comparison",
    "plot_second_stage_spectrum_comparison",
]

_SPLIT_ORDER: tuple[str, ...] = ("train", "val", "test")
_SPLIT_SHORT_LABELS: dict[str, str] = {"train": "Tr", "val": "Val", "test": "Te"}
_SPLIT_SHADE_LABELS: dict[str, str] = {
    "train": "Train (Light)",
    "val": "Val (Medium)",
    "test": "Test (Dark)",
}
_CATEGORY_PALETTE: tuple[str, ...] = (
    "#1F77B4",
    "#E67E22",
    "#8E44AD",
    "#16A085",
    "#D62728",
    "#8C564B",
    "#E377C2",
    "#17BECF",
)
_OVERALL_BASE_COLOR = "#5A6577"
_COLOR_FIRST = "#2B6CB0"
_COLOR_SECOND_SPECTRUM = "#00D936"
_COLOR_SECOND_ERROR = "#00C832"
_COLOR_DELTA_IMPROVE = "#0E9F3E"
_COLOR_SOURCE = "#1A202C"
_COLOR_TARGET = "#C53030"
_SPLIT_COLORS: dict[str, str] = {
    "train": "#1f77b4",
    "val": "#ff7f0e",
    "test": "#2ca02c",
}


def _filter_valid_splits(
    df: pd.DataFrame, requested_splits: list[str] | None
) -> tuple[pd.DataFrame, list[str]]:
    """Filter out unassigned splits and return ordered active split names."""
    work = df.copy()
    work["split_lower"] = work["split"].astype(str).str.lower()
    allowed = (
        {str(s).lower() for s in requested_splits}
        if requested_splits is not None
        else set(_SPLIT_ORDER)
    )
    work = work[work["split_lower"].isin(allowed)]
    present = [s for s in _SPLIT_ORDER if s in set(work["split_lower"])]
    return work, present


def _compute_category_pair_stats(
    sub_first: pd.DataFrame,
    sub_second: pd.DataFrame,
    *,
    split_name: str,
    cat: str,
    category_col: str,
    value_col: str,
    base_value_col: str | None,
) -> dict[str, Any] | None:
    """Compute finite mean/std stats for one (split, category) pair."""
    if cat == "Overall":
        vals_first = sub_first[value_col].to_numpy(dtype=np.float64)
        vals_second = sub_second[value_col].to_numpy(dtype=np.float64)
        base_src = sub_second
    else:
        vals_first = sub_first[sub_first[category_col].astype(str) == cat][
            value_col
        ].to_numpy(dtype=np.float64)
        vals_second = sub_second[sub_second[category_col].astype(str) == cat][
            value_col
        ].to_numpy(dtype=np.float64)
        base_src = sub_second[sub_second[category_col].astype(str) == cat]
    vals_first = vals_first[np.isfinite(vals_first)]
    vals_second = vals_second[np.isfinite(vals_second)]
    if vals_first.size == 0 or vals_second.size == 0:
        return None
    base_vals = (
        base_src[base_value_col].to_numpy(dtype=np.float64)
        if base_value_col and base_value_col in base_src.columns
        else np.array([], dtype=np.float64)
    )
    base_vals = base_vals[np.isfinite(base_vals)]
    mean_first = float(np.mean(vals_first))
    mean_second = float(np.mean(vals_second))
    return {
        "split": split_name,
        "category": cat,
        "label": f"{cat}\n({split_name})",
        "mean_first": mean_first,
        "std_first": float(np.std(vals_first)),
        "mean_second": mean_second,
        "std_second": float(np.std(vals_second)),
        "delta": mean_second - mean_first,
        "base_mean": float(np.mean(base_vals)) if base_vals.size else np.nan,
    }


def _shade_rgb_for_split(
    base_hex: str, split_name: str
) -> tuple[float, float, float]:
    """Return light (train), medium (val), or dark (test) RGB shade."""
    rgb = np.asarray(to_rgb(base_hex), dtype=np.float64)
    key = split_name.lower()
    if key == "train":
        shaded = rgb * 0.52 + 0.48
    elif key == "test":
        shaded = rgb * 0.62
    else:
        shaded = rgb
    return (float(shaded[0]), float(shaded[1]), float(shaded[2]))


def _build_category_color_map(categories: list[str]) -> dict[str, str]:
    """Assign distinct base hues to elements/regions and slate to Overall."""
    color_map: dict[str, str] = {}
    palette_idx = 0
    for cat in categories:
        if cat == "Overall":
            color_map[cat] = _OVERALL_BASE_COLOR
        elif cat not in color_map:
            color_map[cat] = _CATEGORY_PALETTE[
                palette_idx % len(_CATEGORY_PALETTE)
            ]
            palette_idx += 1
    return color_map


def _compute_cluster_positions(
    summary_df: pd.DataFrame,
) -> tuple[np.ndarray, list[float], list[tuple[str, float]]]:
    """Compute bar x-positions grouped by category with inter-cluster gaps."""
    cats = summary_df["category"].tolist()
    positions: list[float] = []
    dividers: list[float] = []
    cursor = 0.0
    for idx, cat in enumerate(cats):
        if idx > 0 and cat != cats[idx - 1]:
            dividers.append(cursor - 0.5 + 0.275)
            cursor += 0.55
        positions.append(cursor)
        cursor += 1.0
    pos_arr = np.asarray(positions, dtype=np.float64)
    centers: list[tuple[str, float]] = []
    for cat in dict.fromkeys(cats):
        mask = np.asarray([c == cat for c in cats], dtype=bool)
        centers.append((cat, float(np.mean(pos_arr[mask]))))
    return pos_arr, dividers, centers


def _build_grouped_bar_legend_handles(
    present_splits: list[str], show_base: bool
) -> list[Any]:
    """Create legend handles for 1st/2nd fill style and split shading."""
    handles: list[Any] = [
        Patch(
            facecolor=(0.70, 0.70, 0.70, 0.30),
            edgecolor="#333333",
            linewidth=1.2,
            hatch="///",
            label="1st Model (Hatched)",
        ),
        Patch(
            facecolor="#666666",
            edgecolor="#1A202C",
            linewidth=0.8,
            label="2nd Model (Solid)",
        ),
    ]
    for split_name in _SPLIT_ORDER:
        if split_name in present_splits:
            handles.append(
                Patch(
                    facecolor=_shade_rgb_for_split("#718096", split_name),
                    edgecolor="#2D3748",
                    linewidth=0.6,
                    label=_SPLIT_SHADE_LABELS[split_name],
                )
            )
    if show_base:
        handles.append(
            Line2D(
                [0],
                [0],
                color="#4A5568",
                marker="_",
                linestyle="None",
                markersize=10,
                markeredgewidth=2.0,
                label="Source Baseline",
            )
        )
    return handles


def _build_grouped_metric_summary(
    df_first: pd.DataFrame,
    df_second: pd.DataFrame,
    *,
    category_col: str,
    value_col: str,
    splits: list[str],
    base_value_col: str | None = None,
) -> pd.DataFrame:
    """Compute per-(category, split) and Overall stats grouped by category."""
    categories = sorted(
        set(df_first[category_col].astype(str))
        & set(df_second[category_col].astype(str))
    )
    rows: list[dict[str, Any]] = []
    for cat in [*categories, "Overall"]:
        for split_name in splits:
            sub_first = df_first[df_first["split_lower"] == split_name]
            sub_second = df_second[df_second["split_lower"] == split_name]
            stat = _compute_category_pair_stats(
                sub_first,
                sub_second,
                split_name=split_name,
                cat=cat,
                category_col=category_col,
                value_col=value_col,
                base_value_col=base_value_col,
            )
            if stat is not None:
                rows.append(stat)
    return pd.DataFrame(rows)


def _draw_delta_annotation(
    ax: plt.Axes,
    x_center: float,
    y_top: float,
    delta: float,
    offset: float,
    delta_unit: str,
) -> None:
    """Annotate 2nd-minus-1st delta with green improvement or red regression."""
    color = _COLOR_DELTA_IMPROVE if delta <= 0.0 else "#C53030"
    ax.text(
        x_center,
        y_top + offset,
        f"{delta:+.2f}{delta_unit}",
        ha="center",
        va="bottom",
        fontsize=6.4,
        fontweight="bold",
        color=color,
        rotation=90 if abs(delta) >= 0.01 else 0,
    )


def _render_grouped_bar_panel(
    ax: plt.Axes,
    summary_df: pd.DataFrame,
    *,
    title: str,
    ylabel: str,
    delta_unit: str = "%",
    show_base_ticks: bool = False,
) -> None:
    """Render element-grouped 1st vs 2nd bars shaded by train/val/test split."""
    positions, dividers, cluster_centers = _compute_cluster_positions(summary_df)
    color_map = _build_category_color_map(summary_df["category"].tolist())
    width = 0.36
    vals_first = summary_df["mean_first"].to_numpy(dtype=np.float64)
    vals_second = summary_df["mean_second"].to_numpy(dtype=np.float64)
    has_base = show_base_ticks and bool(summary_df["base_mean"].notna().any())
    max_height = float(max(np.max(vals_first), np.max(vals_second), 0.1))
    if has_base:
        max_height = max(max_height, float(np.nanmax(summary_df["base_mean"])))
    offset = max_height * 0.025

    for idx, row in enumerate(summary_df.itertuples()):
        shade = _shade_rgb_for_split(color_map[row.category], row.split)
        pos = float(positions[idx])
        ax.bar(
            pos - width / 2,
            float(row.mean_first),
            width=width,
            color=(*shade, 0.28),
            edgecolor=shade,
            linewidth=1.3,
            hatch="///",
        )
        ax.bar(
            pos + width / 2,
            float(row.mean_second),
            width=width,
            color=(*shade, 0.96),
            edgecolor="#1A202C",
            linewidth=0.8,
        )
        y_top = max(float(row.mean_first), float(row.mean_second))
        if has_base and np.isfinite(row.base_mean):
            y_top = max(y_top, float(row.base_mean))
        _draw_delta_annotation(ax, pos, y_top, float(row.delta), offset, delta_unit)

    if has_base:
        ax.scatter(
            positions,
            summary_df["base_mean"].to_numpy(dtype=np.float64),
            marker="_",
            s=140,
            color="#4A5568",
            linewidths=2.0,
            zorder=4,
        )
    for div_x in dividers:
        ax.axvline(div_x, color="#718096", ls="--", lw=0.9, alpha=0.55)
    split_labels = [
        _SPLIT_SHORT_LABELS.get(str(s).lower(), str(s))
        for s in summary_df["split"]
    ]
    ax.set_xticks(positions)
    ax.set_xticklabels(split_labels, fontsize=7.5)
    for cat, center_x in cluster_centers:
        ax.text(
            center_x,
            -0.095,
            cat,
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color=color_map[cat],
            transform=ax.get_xaxis_transform(),
        )
    ax.set_ylim(0.0, max_height * 1.34)
    present_splits = list(dict.fromkeys(summary_df["split"].tolist()))
    ax.legend(
        handles=_build_grouped_bar_legend_handles(present_splits, has_base),
        loc="upper left",
        fontsize=7.2,
        ncol=2,
    )
    finalize_plot(
        ax,
        title=title,
        xlabel="",
        ylabel=ylabel,
        invert_x=False,
        grid_alpha=0.4,
    )


def _render_stage_ecdf_panel(
    ax: plt.Axes,
    df_first: pd.DataFrame,
    df_second: pd.DataFrame,
    *,
    value_col: str,
    splits: list[str],
    title: str,
    xlabel: str,
    reference_percentile: float = 90.0,
) -> None:
    """Overlay ECDF curves comparing 1st (dashed) vs 2nd (solid) per split."""
    max_x = 0.0
    for split_name in splits:
        color = _SPLIT_COLORS.get(split_name, "#4A5568")
        for label_suffix, frame, line_style in (
            ("1st", df_first, "--"),
            ("2nd", df_second, "-"),
        ):
            vals = np.sort(
                frame[frame["split_lower"] == split_name][value_col].to_numpy(
                    dtype=np.float64
                )
            )
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            max_x = max(max_x, float(vals[-1]))
            ax.step(
                np.r_[0.0, vals],
                np.arange(len(vals) + 1) / len(vals) * 100.0,
                where="post",
                color=color,
                ls=line_style,
                lw=1.8,
                label=f"{split_name.capitalize()} ({label_suffix})",
            )
    ax.axhline(reference_percentile, color="black", ls=":", lw=1.2, alpha=0.7)
    ax.set_xlim(0.0, max_x * 1.04 + 0.05)
    ax.set_ylim(0.0, 103.0)
    ax.legend(loc="lower right", fontsize=8.0, ncol=max(1, len(splits)))
    finalize_plot(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel="Cumulative Percentage of Samples (%)",
        invert_x=False,
        grid_alpha=0.45,
    )


def _prepare_comparison_frames(
    df_first: pd.DataFrame,
    df_second: pd.DataFrame,
    *,
    required_cols: set[str],
    requested_splits: list[str] | None,
    label_first: str,
    label_second: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Validate and split-filter paired 1st and 2nd evaluation DataFrames."""
    check_meta(df_first, required_cols, label_first)
    check_meta(df_second, required_cols, label_second)
    first_filtered, splits_first = _filter_valid_splits(
        df_first, requested_splits
    )
    second_filtered, splits_second = _filter_valid_splits(
        df_second, requested_splits
    )
    splits = [s for s in splits_second if s in splits_first]
    if not splits:
        raise ValueError(
            f"No overlapping valid train/val/test splits found between "
            f"{label_first} and {label_second}."
        )
    return first_filtered, second_filtered, splits


def plot_second_stage_atomic_comparison(
    df_samples_1st: pd.DataFrame,
    df_samples_2nd: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Compare 1st-stage vs 2nd-stage atomic percentage MAE and error ECDF."""
    cfg = plot_config or {}
    first_df, second_df, splits = _prepare_comparison_frames(
        df_samples_1st,
        df_samples_2nd,
        required_cols={"split", "element", "abs_diff_atomic_percentage"},
        requested_splits=cfg.get("splits"),
        label_first="df_samples_1st",
        label_second="df_samples_2nd",
    )
    summary_df = _build_grouped_metric_summary(
        first_df,
        second_df,
        category_col="element",
        value_col="abs_diff_atomic_percentage",
        splits=splits,
        base_value_col="base_abs_diff_atomic_percentage",
    )
    if summary_df.empty:
        raise ValueError(
            "No finite matching element/split records available for 1st vs "
            "2nd atomic percentage comparison."
        )
    fig, (ax_bar, ax_ecdf) = prepare_canvas(
        cfg.get("ax"), cfg.get("figsize", (15.0, 5.8)), 1, 2
    )
    _render_grouped_bar_panel(
        ax_bar,
        summary_df,
        title="Atomic % MAE: 1st vs 2nd Model (Δ = 2nd − 1st)",
        ylabel="Mean Absolute Error (at. %)",
        delta_unit=" pp",
        show_base_ticks=True,
    )
    _render_stage_ecdf_panel(
        ax_ecdf,
        first_df,
        second_df,
        value_col="abs_diff_atomic_percentage",
        splits=splits,
        title="Atomic % Absolute Error ECDF (1st Dashed vs 2nd Solid)",
        xlabel="Absolute Error |Predicted − Target| (at. %)",
        reference_percentile=float(cfg.get("reference_percentile", 90.0)),
    )
    fig.suptitle(
        cfg.get("title", "1st vs 2nd Model — Atomic Percentage Error Change"),
        fontsize=12,
    )
    finish_fig(fig, cfg, tight_layout_rect=(0.0, 0.0, 1.0, 0.94))
    return fig, (ax_bar, ax_ecdf)


def plot_second_stage_chebyshev_comparison(
    df_metrics_1st: pd.DataFrame,
    df_metrics_2nd: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Compare 1st-stage vs 2nd-stage peak-normalized Chebyshev error."""
    cfg = plot_config or {}
    col = "chebyshev_error_peak_normalized_percentage"
    first_df, second_df, splits = _prepare_comparison_frames(
        df_metrics_1st,
        df_metrics_2nd,
        required_cols={"split", "region", col},
        requested_splits=cfg.get("splits"),
        label_first="df_metrics_1st",
        label_second="df_metrics_2nd",
    )
    summary_df = _build_grouped_metric_summary(
        first_df,
        second_df,
        category_col="region",
        value_col=col,
        splits=splits,
    )
    if summary_df.empty:
        raise ValueError(
            "No finite matching region/split records available for 1st vs "
            "2nd Chebyshev error comparison."
        )
    fig, (ax_bar, ax_ecdf) = prepare_canvas(
        cfg.get("ax"), cfg.get("figsize", (15.0, 5.8)), 1, 2
    )
    _render_grouped_bar_panel(
        ax_bar,
        summary_df,
        title="Peak-Normalized Chebyshev Error: 1st vs 2nd (Δ = 2nd − 1st)",
        ylabel="Mean Chebyshev Error (%)",
        delta_unit="%",
    )
    _render_stage_ecdf_panel(
        ax_ecdf,
        first_df,
        second_df,
        value_col=col,
        splits=splits,
        title="Chebyshev Error ECDF (1st Dashed vs 2nd Solid)",
        xlabel="Chebyshev Error (% of Target Max)",
        reference_percentile=float(cfg.get("reference_percentile", 90.0)),
    )
    fig.suptitle(
        cfg.get("title", "1st vs 2nd Model — Chebyshev Error Change"),
        fontsize=12,
    )
    finish_fig(fig, cfg, tight_layout_rect=(0.0, 0.0, 1.0, 0.94))
    return fig, (ax_bar, ax_ecdf)


def _compute_relative_error_percentage(
    target_arr: np.ndarray, predicted_arr: np.ndarray
) -> tuple[np.ndarray, float]:
    """Return pointwise |predicted - target| / max(target) (%) and Chebyshev %."""
    if target_arr.size == 0 or not np.all(np.isfinite(target_arr)):
        raise ValueError(
            "Target spectrum must be non-empty and finite to compute "
            "peak-normalized error percentages."
        )
    target_max = float(np.max(target_arr))
    if target_max <= 0.0:
        raise ValueError(
            f"Target spectrum peak intensity must be > 0, got {target_max}."
        )
    abs_err_percentage = (np.abs(predicted_arr - target_arr) / target_max) * 100.0
    return abs_err_percentage, float(np.max(abs_err_percentage))


def _extract_rescaled_pair(
    data_original: SpectralDataBundle,
    data_predicted: SpectralDataBundle,
    triplet: tuple[int, int, int],
    orig_by_idx: dict[int, Any],
    use_raw_counts: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (source_energy, source, target_energy, target, predicted) arrays."""
    idx_s, idx_t, idx_p = triplet
    n_s = int(np.sum(np.isfinite(data_original.ary_energy[idx_s])))
    n_t = int(np.sum(np.isfinite(data_original.ary_energy[idx_t])))
    n_p = int(np.sum(np.isfinite(data_predicted.ary_energy[idx_p])))
    if n_t != n_p:
        raise ValueError(
            f"Target and prediction length mismatch (target_idx={idx_t}, "
            f"predicted_idx={idx_p}): {n_t} vs {n_p}."
        )
    src_scale = (
        _row_norm_scale(orig_by_idx.get(idx_s)) if use_raw_counts else 1.0
    )
    tgt_scale = (
        _row_norm_scale(orig_by_idx.get(idx_t)) if use_raw_counts else 1.0
    )
    source_energy = np.asarray(
        data_original.ary_energy[idx_s, :n_s], dtype=np.float64
    )
    source = (
        np.asarray(data_original.ary_intensity[idx_s, :n_s], dtype=np.float64)
        * src_scale
    )
    target_energy = np.asarray(
        data_original.ary_energy[idx_t, :n_t], dtype=np.float64
    )
    target = (
        np.asarray(data_original.ary_intensity[idx_t, :n_t], dtype=np.float64)
        * tgt_scale
    )
    predicted = (
        np.asarray(data_predicted.ary_intensity[idx_p, :n_p], dtype=np.float64)
        * tgt_scale
    )
    return source_energy, source, target_energy, target, predicted


def _render_region_spectrum_and_error(
    ax_spec: plt.Axes,
    ax_err: plt.Axes,
    region: str,
    arrays: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ],
    *,
    ylabel: str,
    invert_x: bool,
) -> None:
    """Render raw spectrum overlay (left) and 1st vs 2nd error curves (right)."""
    src_e, src_i, tgt_e, tgt_i, first_i, second_i = arrays
    ax_spec.plot(src_e, src_i, color=_COLOR_SOURCE, lw=1.3, label="Source")
    ax_spec.plot(tgt_e, tgt_i, color=_COLOR_TARGET, lw=1.7, label="Target")
    ax_spec.plot(
        tgt_e, first_i, color=_COLOR_FIRST, ls="--", lw=1.6, label="1st Model"
    )
    ax_spec.plot(
        tgt_e,
        second_i,
        color=_COLOR_SECOND_SPECTRUM,
        ls=":",
        lw=2.2,
        zorder=4,
        label="2nd Model",
    )
    ax_spec.legend(loc="best", fontsize=7.5, ncol=2)
    finalize_plot(
        ax_spec,
        title=f"{region} — Spectrum Overlay",
        xlabel="Binding Energy (eV)",
        ylabel=ylabel,
        invert_x=invert_x,
        grid_alpha=0.45,
    )

    err_first, cheb_first = _compute_relative_error_percentage(tgt_i, first_i)
    err_second, cheb_second = _compute_relative_error_percentage(tgt_i, second_i)
    ax_err.plot(
        tgt_e,
        err_first,
        color=_COLOR_FIRST,
        ls="--",
        lw=1.5,
        label=f"1st Error (Cheb {cheb_first:.2f}%)",
    )
    ax_err.plot(
        tgt_e,
        err_second,
        color=_COLOR_SECOND_ERROR,
        ls="-",
        lw=1.6,
        label=f"2nd Error (Cheb {cheb_second:.2f}%)",
    )
    ax_err.fill_between(
        tgt_e, 0.0, err_second, color=_COLOR_SECOND_SPECTRUM, alpha=0.18
    )
    ax_err.set_ylim(bottom=0.0)
    ax_err.legend(loc="upper right", fontsize=7.5)
    finalize_plot(
        ax_err,
        title=(
            f"{region} — Error |Predicted − Target| "
            f"(ΔCheb: {cheb_second - cheb_first:+.2f}%)"
        ),
        xlabel="Binding Energy (eV)",
        ylabel="Abs Error (% of Target Max)",
        invert_x=invert_x,
        grid_alpha=0.45,
    )


def _find_aligned_region_pairs(
    matched_first: dict[str, list[tuple[int, int, int]]],
    matched_second: dict[str, list[tuple[int, int, int]]],
    regions: list[str],
    meas_id: str,
    die: int,
) -> list[tuple[str, tuple[int, int, int], tuple[int, int, int]]]:
    """Align 1st and 2nd matched triplets strictly on (source_idx, target_idx)."""
    aligned: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = []
    for region in regions:
        first_by_pair = {
            (t[0], t[1]): t for t in matched_first.get(region, [])
        }
        second_by_pair = {
            (t[0], t[1]): t for t in matched_second.get(region, [])
        }
        common = sorted(set(first_by_pair) & set(second_by_pair))
        if common:
            key = common[0]
            aligned.append((region, first_by_pair[key], second_by_pair[key]))
    if not aligned:
        raise ValueError(
            f"No overlapping (source_idx, target_idx) 1st/2nd pairs for "
            f"source session '{meas_id}', die={die}."
        )
    return aligned


def _resolve_raw_intensity_mode(
    data_original: SpectralDataBundle, cfg: dict[str, Any]
) -> tuple[bool, str]:
    """Resolve raw-count rescaling flag and y-axis label with warning check."""
    use_raw = bool(cfg.get("use_original_intensity", True))
    if use_raw and "normalization_scale" not in data_original.df_meta.columns:
        warnings.warn(
            "use_original_intensity=True requested, but 'normalization_scale' "
            "is missing from data_original metadata; plotting unscaled values.",
            UserWarning,
            stacklevel=3,
        )
        use_raw = False
    ylabel = "Intensity (counts)" if use_raw else "Normalized Intensity"
    return use_raw, ylabel


def _resolve_dual_matched_indices(
    cfg: dict[str, Any],
    data_predicted_first: SpectralDataBundle,
    data_predicted_second: SpectralDataBundle,
    meas_id: str,
    die: int,
    regions: list[str],
) -> tuple[
    dict[str, list[tuple[int, int, int]]],
    dict[str, list[tuple[int, int, int]]],
]:
    """Validate and filter matched triplets for both 1st and 2nd predictions."""
    matched_first_all = cfg.get("matched_indices_1st")
    matched_second_all = cfg.get("matched_indices_2nd")
    if not isinstance(matched_first_all, dict) or not isinstance(
        matched_second_all, dict
    ):
        raise ValueError(
            "plot_second_stage_spectrum_comparison requires "
            "config['matched_indices_1st'] and config['matched_indices_2nd']."
        )
    return (
        _match_comparison_indices(
            matched_first_all,
            data_predicted_first.df_meta,
            meas_id,
            die,
            regions,
        ),
        _match_comparison_indices(
            matched_second_all,
            data_predicted_second.df_meta,
            meas_id,
            die,
            regions,
        ),
    )


def plot_second_stage_spectrum_comparison(
    data_original: SpectralDataBundle,
    data_predicted_1st: SpectralDataBundle,
    data_predicted_2nd: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot raw source/target/1st/2nd spectra alongside 1st vs 2nd errors."""
    cfg = config or {}
    check_meta(data_original.df_meta, {"spectrum_index"}, "data_original.df_meta")
    meas_id, die, src_rows, tgt_m = _resolve_comparison_session_data(
        data_original.df_meta, data_predicted_2nd.df_meta, cfg
    )
    regions, _ = _resolve_comparison_regions(
        src_rows, cfg.get("region"), meas_id, die
    )
    matched_first, matched_second = _resolve_dual_matched_indices(
        cfg, data_predicted_1st, data_predicted_2nd, meas_id, die, regions
    )
    aligned = _find_aligned_region_pairs(
        matched_first, matched_second, regions, meas_id, die
    )
    use_raw, ylabel = _resolve_raw_intensity_mode(data_original, cfg)
    orig_by_idx = {
        int(row.spectrum_index): row
        for row in data_original.df_meta.itertuples()
    }
    n_rows = len(aligned)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=cfg.get("figsize", (14.5, 2.9 * n_rows + 1.2)),
        squeeze=False,
    )
    try:
        for row_idx, (region, trip_first, trip_second) in enumerate(aligned):
            src_e, src_i, tgt_e, tgt_i, first_i = _extract_rescaled_pair(
                data_original, data_predicted_1st, trip_first, orig_by_idx, use_raw
            )
            _, _, _, _, second_i = _extract_rescaled_pair(
                data_original, data_predicted_2nd, trip_second, orig_by_idx, use_raw
            )
            _render_region_spectrum_and_error(
                axes[row_idx, 0],
                axes[row_idx, 1],
                region,
                (src_e, src_i, tgt_e, tgt_i, first_i, second_i),
                ylabel=ylabel,
                invert_x=bool(cfg.get("invert_x", True)),
            )
        split_tag = f"[{cfg['split']}] " if cfg.get("split") else ""
        fig.suptitle(
            cfg.get(
                "title",
                f"1st vs 2nd Model — Raw Spectrum & Error | {split_tag}Die {die}\n"
                f"Source: {meas_id} -> Target: {tgt_m}",
            ),
            fontsize=11.5,
        )
        top = max(0.5, 1.0 - 0.78 / max(float(fig.get_size_inches()[1]), 1.0))
        finish_fig(fig, cfg, tight_layout_rect=(0.0, 0.0, 1.0, top))
    except Exception:
        plt.close(fig)
        raise
    return fig, axes
