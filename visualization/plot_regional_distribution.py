"""Regional mean/std spectral distribution and error plotting module."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from visualization.common import save_figure

__all__ = ["plot_regional_spectrum_distribution"]


def _filter_distribution_metadata(
    meta_pred: pd.DataFrame,
    split: str,
    die_filter: int | None,
) -> pd.DataFrame:
    """Filter prediction metadata by dataset split and die index."""
    p_df = meta_pred.copy()
    if split and str(split).lower() != "all" and "split" in p_df.columns:
        p_df = p_df[
            p_df["split"].astype(str).str.lower() == str(split).lower()
        ]
    if die_filter is not None:
        p_df = p_df[p_df["die"].astype(str) == str(die_filter)]
    if p_df.empty:
        raise ValueError(
            f"No predicted spectra found for split='{split}'"
            + (f", die={die_filter}" if die_filter is not None else "")
            + "."
        )
    return p_df


def _resolve_distribution_regions(
    matched_by_region: dict[str, list[tuple[int, int, int]]],
    specified_regions: list[str] | None,
    split: str,
    die_filter: int | None,
) -> list[str]:
    """Determine ordered list of regions to plot in distribution rows."""
    regions_to_plot = (
        [r for r in specified_regions if r in matched_by_region]
        if specified_regions is not None
        else sorted(matched_by_region.keys())
    )
    if not regions_to_plot:
        raise ValueError(
            f"No paired source, target, and predicted spectra found for "
            f"split='{split}'"
            + (f", die={die_filter}" if die_filter is not None else "")
            + "."
        )
    return regions_to_plot


def _compute_regional_distribution_statistics(
    triplets: list[tuple[int, int, int]],
    ary_i_orig: np.ndarray,
    ary_e_orig: np.ndarray,
    ary_i_pred: np.ndarray,
    region: str = "",
) -> dict[str, Any]:
    """Compute target-max-normalized intensity stats and absolute errors."""
    lengths = {
        int(np.sum(np.isfinite(ary_e_orig[idx])))
        for s, t, _ in triplets
        for idx in (s, t)
    } | {int(np.sum(np.isfinite(ary_i_pred[p]))) for _, _, p in triplets}
    if len(lengths) != 1:
        reg_label = f" for region '{region}'" if region else ""
        raise ValueError(
            f"Regional distribution plot requires identical spectrum lengths"
            f"{reg_label}, got conflicting lengths {sorted(lengths)}."
        )
    n_pts = next(iter(lengths))
    src_raw = np.array(
        [ary_i_orig[s, :n_pts] for s, _, _ in triplets], dtype=np.float64
    )
    tgt_raw = np.array(
        [ary_i_orig[t, :n_pts] for _, t, _ in triplets], dtype=np.float64
    )
    pred_raw = np.array(
        [ary_i_pred[p, :n_pts] for _, _, p in triplets], dtype=np.float64
    )

    # Normalize by target maximum intensity expressed as percentage.
    tgt_max = np.max(tgt_raw, axis=1, keepdims=True)
    tgt_max = np.where(
        (tgt_max <= 0.0) | (~np.isfinite(tgt_max)), 1e-12, tgt_max
    )
    src_stack = (src_raw / tgt_max) * 100.0
    tgt_stack = (tgt_raw / tgt_max) * 100.0
    pred_stack = (pred_raw / tgt_max) * 100.0
    err_stack = np.abs(pred_stack - tgt_stack)

    # Compute mean, std, and non-negative lower bounds per curve.
    src_mean, tgt_mean = np.mean(src_stack, axis=0), np.mean(tgt_stack, axis=0)
    pred_mean, err_mean = (
        np.mean(pred_stack, axis=0),
        np.mean(err_stack, axis=0),
    )
    src_std, tgt_std = np.std(src_stack, axis=0), np.std(tgt_stack, axis=0)
    pred_std, err_std = np.std(pred_stack, axis=0), np.std(err_stack, axis=0)
    src_low = np.maximum(src_mean - src_std, 0.0)
    tgt_low = np.maximum(tgt_mean - tgt_std, 0.0)
    pred_low = np.maximum(pred_mean - pred_std, 0.0)
    err_low = np.maximum(err_mean - err_std, 0.0)
    return {
        "energy_arr": ary_e_orig[triplets[0][1], :n_pts],
        "n_samples": len(src_stack),
        "src_mean": src_mean,
        "src_low": src_low,
        "src_high": np.maximum(src_mean + src_std, src_low),
        "tgt_mean": tgt_mean,
        "tgt_low": tgt_low,
        "tgt_high": np.maximum(tgt_mean + tgt_std, tgt_low),
        "pred_mean": pred_mean,
        "pred_low": pred_low,
        "pred_high": np.maximum(pred_mean + pred_std, pred_low),
        "err_mean": err_mean,
        "err_low": err_low,
        "err_high": np.maximum(err_mean + err_std, err_low),
    }


def _resolve_dist_pred_style(pred_mode: str) -> tuple[str, str]:
    """Return (color, title_tag) for a regional distribution prediction mode."""
    if pred_mode == "use_source_for_prediction":
        return "green", " [unseen: source]"
    if pred_mode == "use_target_for_prediction":
        return "green", " [unseen: target]"
    if pred_mode == "just_predict":
        return "blue", " [unseen: model]"
    return "blue", ""


def _resolve_group_pred_mode(
    triplets: list[tuple[int, int, int]],
    pred_modes_by_idx: dict[int, str],
) -> str:
    """Resolve dominant unseen fallback mode for a group of triplets."""
    if not pred_modes_by_idx:
        return "trained_model"
    modes = [pred_modes_by_idx.get(p, "trained_model") for _, _, p in triplets]
    for fallback in (
        "use_source_for_prediction",
        "use_target_for_prediction",
        "just_predict",
    ):
        if fallback in modes:
            return fallback
    return "trained_model"


def _render_regional_distribution_row(
    ax: plt.Axes,
    reg: str,
    stats: dict[str, Any],
    die_filter: int | None,
    error_color: str,
    invert_x: bool,
    pred_mode: str = "trained_model",
) -> None:
    """Render a single region's distribution curves and error profile."""
    energy_arr = stats["energy_arr"]
    pred_color, mode_tag = _resolve_dist_pred_style(pred_mode)

    # Plot mean and uncertainty ribbons for source, target, and predicted.
    ax.plot(
        energy_arr,
        stats["src_mean"],
        color="black",
        ls="-",
        lw=1.6,
        label="Source",
    )
    ax.fill_between(
        energy_arr,
        stats["src_low"],
        stats["src_high"],
        color="black",
        alpha=0.15,
    )
    ax.plot(
        energy_arr,
        stats["tgt_mean"],
        color="red",
        ls="-",
        lw=1.6,
        label="Target",
    )
    ax.fill_between(
        energy_arr,
        stats["tgt_low"],
        stats["tgt_high"],
        color="red",
        alpha=0.15,
    )
    ax.plot(
        energy_arr,
        stats["pred_mean"],
        color=pred_color,
        ls=":",
        lw=1.8,
        label=f"Predicted{mode_tag}",
    )
    ax.fill_between(
        energy_arr,
        stats["pred_low"],
        stats["pred_high"],
        color=pred_color,
        alpha=0.15,
    )

    ax.set_xlabel("Binding Energy (eV)", fontsize=8)
    ax.set_ylabel("Intensity (% of Target Max)", color="black", fontsize=8)
    if invert_x and not ax.xaxis_inverted():
        ax.invert_xaxis()
    ax.grid(True, linestyle="--", alpha=0.5)

    # Plot secondary y-axis for absolute error profile.
    ax_err = ax.twinx()
    ax_err.plot(
        energy_arr,
        stats["err_mean"],
        color=error_color,
        ls="-",
        lw=1.6,
        label="Abs Error",
    )
    ax_err.fill_between(
        energy_arr,
        stats["err_low"],
        stats["err_high"],
        color=error_color,
        alpha=0.20,
    )
    ax_err.set_ylabel("Absolute Error (%)", color="black", fontsize=8)
    ax_err.tick_params(axis="y", labelcolor="black", labelsize=7.5)
    ax_err.set_ylim(bottom=0.0)
    ax.tick_params(axis="both", labelsize=7.5)
    die_desc = f"Die {die_filter}" if die_filter is not None else "All Dies"
    ax.set_title(
        f"Region: {reg}{mode_tag} (N={stats['n_samples']}) | {die_desc}",
        fontsize=9,
    )


def _finish_distribution_figure(
    fig: plt.Figure,
    n_rows: int,
    split: str,
    error_color: str,
    cfg: dict[str, Any],
    *,
    has_unseen_fallback: bool = False,
) -> None:
    """Configure legend, supertitle, spacing, and save distribution figure."""
    legend_handles = [
        plt.Line2D(
            [], [], color="black", ls="-", lw=1.6, label="Source (Mean ± 1σ)"
        ),
        plt.Line2D(
            [], [], color="red", ls="-", lw=1.6, label="Target (Mean ± 1σ)"
        ),
        plt.Line2D(
            [],
            [],
            color="blue",
            ls=":",
            lw=1.8,
            label="Predicted (Mean ± 1σ)",
        ),
        plt.Line2D(
            [],
            [],
            color=error_color,
            ls="-",
            lw=1.6,
            label="Abs Error (Mean ± 1σ)",
        ),
    ]
    if has_unseen_fallback:
        legend_handles.append(
            plt.Line2D(
                [],
                [],
                color="green",
                ls=":",
                lw=1.8,
                label="Predicted — Unseen Fallback (Mean ± 1σ)",
            )
        )

    # Position supertitle and shared legend above subplot rows.
    fig_h = float(fig.get_size_inches()[1])
    title_in, legend_in, gap_in = 0.30, 0.38, 0.25
    header_in = title_in + legend_in + gap_in
    split_title = f"Split: {split}" if split else "All Splits"
    fig_title = cfg.get(
        "title",
        f"Regional Spectrum & Absolute Error Distributions ({split_title})",
    )
    if not fig_title:
        header_in -= title_in
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - (header_in - gap_in - legend_in) / fig_h),
        ncol=len(legend_handles),
        fontsize=7.5,
        frameon=True,
    )
    if fig_title:
        fig.suptitle(
            fig_title, fontsize=10, fontweight="bold", y=1.0 - 0.05 / fig_h
        )

    # Adjust subplot spacing and delegate saving via common.save_figure.
    fig_w = float(fig.get_size_inches()[0])
    bottom_in, side_in, row_gap_in = 0.55, 0.85, 0.80
    axes_h_in = (
        fig_h - header_in - bottom_in - row_gap_in * (n_rows - 1)
    ) / n_rows
    fig.subplots_adjust(
        left=side_in / fig_w,
        right=1.0 - side_in / fig_w,
        top=1.0 - header_in / fig_h,
        bottom=bottom_in / fig_h,
        hspace=row_gap_in / max(axes_h_in, 1e-6),
    )
    dpi = int(cfg.get("dpi", 300))
    if dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi}")
    save_figure(fig, {**cfg, "dpi": dpi}, default_dpi=300)
    if cfg.get("show"):
        plt.show()


def _create_distribution_canvas(
    regions: list[str], cfg: dict[str, Any]
) -> tuple[plt.Figure, np.ndarray, int]:
    """Create figure canvas and axes array for distribution rows."""
    n_rows = len(regions)
    figsize = cfg.get(
        "figsize", (10.0, 1.5 + 2.4 * n_rows + 0.8 * (n_rows - 1))
    )
    dpi = int(cfg.get("dpi", 300))
    if dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi}")
    fig, axes = plt.subplots(
        n_rows, 1, figsize=figsize, dpi=dpi, squeeze=False
    )
    return fig, axes[:, 0], n_rows


def _has_multiple_subject_recipe_groups(meta_orig: pd.DataFrame) -> bool:
    """Return True when meta_orig contains multiple subjects or recipes."""
    for col in ("recipe", "subject"):
        if col in meta_orig.columns and meta_orig[col].dropna().nunique() > 1:
            return True
    return False


def _format_distribution_row_label(src_row: Any, reg: str) -> str:
    """Format subject-recipe prefix for a regional distribution row label."""
    if src_row is None:
        return reg
    raw_m = getattr(src_row, "subject", None)
    raw_r = getattr(src_row, "recipe", None)
    parts = [str(v) for v in (raw_m, raw_r) if pd.notna(v) and str(v)]
    return f"{'-'.join(parts)} | {reg}" if parts else reg


def _build_distribution_row_entries(
    meta_orig: pd.DataFrame,
    regions: list[str],
    matched_by_region: dict[str, list[tuple[int, int, int]]],
) -> list[tuple[str, list[tuple[int, int, int]]]]:
    """Build ordered (row_label, triplets) entries partitioned by group."""
    if not _has_multiple_subject_recipe_groups(meta_orig):
        return [(reg, matched_by_region[reg]) for reg in regions]

    orig_lookup = {int(r.spectrum_index): r for r in meta_orig.itertuples()}
    row_entries: list[tuple[str, list[tuple[int, int, int]]]] = []
    for reg in regions:
        sub_groups: dict[str, list[tuple[int, int, int]]] = {}
        for triplet in matched_by_region[reg]:
            lbl = _format_distribution_row_label(
                orig_lookup.get(triplet[0]), reg
            )
            sub_groups.setdefault(lbl, []).append(triplet)
        for lbl in sorted(sub_groups):
            row_entries.append((lbl, sub_groups[lbl]))
    return row_entries


def _filter_matched_indices(
    matched_indices: Any,
    p_df: pd.DataFrame,
    regions_cfg: Any,
) -> dict[str, list[tuple[int, int, int]]]:
    """Filter precomputed triplets to valid prediction rows and regions."""
    if not isinstance(matched_indices, dict):
        raise ValueError(
            "plot_regional_spectrum_distribution requires precomputed "
            "config['matched_indices'] dict from "
            "utility.match_prediction_source_target_indices."
        )
    valid_pred_indices = set(p_df["spectrum_index"].astype(int))
    allowed_regions = set(regions_cfg) if regions_cfg is not None else None
    result: dict[str, list[tuple[int, int, int]]] = {}
    for reg, triplets in matched_indices.items():
        if allowed_regions is not None and reg not in allowed_regions:
            continue
        filtered = [t for t in triplets if t[2] in valid_pred_indices]
        if filtered:
            result[reg] = filtered
    return result


def plot_regional_spectrum_distribution(
    data_original: SpectralDataBundle,
    data_predicted: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot regional mean/std spectra and absolute error distributions."""
    if not isinstance(data_original, SpectralDataBundle):
        raise TypeError(
            "plot_regional_spectrum_distribution requires data_original to be "
            f"a SpectralDataBundle, got {type(data_original).__name__}."
        )
    if not isinstance(data_predicted, SpectralDataBundle):
        raise TypeError(
            "plot_regional_spectrum_distribution requires data_predicted to be "
            f"a SpectralDataBundle, got {type(data_predicted).__name__}."
        )
    ary_i_orig = data_original.ary_intensity
    ary_e_orig = data_original.ary_energy
    meta_orig = data_original.df_meta
    ary_i_pred = data_predicted.ary_intensity
    meta_pred = data_predicted.df_meta
    cfg = config or {}
    split = cfg.get("split", "test")
    die_filter = cfg.get("die")

    # Filter metadata and resolve matched regional triplets.
    p_df = _filter_distribution_metadata(meta_pred, split, die_filter)
    matched_by_region = _filter_matched_indices(
        cfg.get("matched_indices"), p_df, cfg.get("regions")
    )
    regions = _resolve_distribution_regions(
        matched_by_region, cfg.get("regions"), split, die_filter
    )
    row_entries = _build_distribution_row_entries(
        meta_orig, regions, matched_by_region
    )

    # Allocate row axes and render per-region distributions.
    pred_modes_by_idx: dict[int, str] = (
        {
            int(idx): str(mode) if pd.notna(mode) else "trained_model"
            for idx, mode in zip(
                meta_pred["spectrum_index"],
                meta_pred["prediction_mode"],
                strict=True,
            )
        }
        if "prediction_mode" in meta_pred.columns
        else {}
    )
    fig, axes_col, n_rows = _create_distribution_canvas(
        [lbl for lbl, _ in row_entries], cfg
    )
    err_col = str(cfg.get("error_color", "#EFC934"))
    inv_x = bool(cfg.get("invert_x", True))
    has_unseen_fallback = False
    for row_idx, (row_lbl, triplets) in enumerate(row_entries):
        row_mode = _resolve_group_pred_mode(triplets, pred_modes_by_idx)
        if row_mode in (
            "use_source_for_prediction",
            "use_target_for_prediction",
        ):
            has_unseen_fallback = True
        stats = _compute_regional_distribution_statistics(
            triplets, ary_i_orig, ary_e_orig, ary_i_pred, region=row_lbl
        )
        _render_regional_distribution_row(
            axes_col[row_idx],
            row_lbl,
            stats,
            die_filter,
            err_col,
            inv_x,
            pred_mode=row_mode,
        )

    _finish_distribution_figure(
        fig,
        n_rows,
        split,
        err_col,
        cfg,
        has_unseen_fallback=has_unseen_fallback,
    )
    return fig, axes_col
