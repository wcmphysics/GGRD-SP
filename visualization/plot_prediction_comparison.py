"""Single-session spectral transfer prediction comparison plotting module."""

import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from visualization.common import finalize_plot, finish_fig

__all__ = [
    "has_paired_split_session",
    "plot_prediction_comparison",
]


def _collect_split_candidates(
    meta_orig: pd.DataFrame,
    session_splits: dict[str, Any] | None,
    target_split: str,
) -> list[str]:
    """Collect candidate source measurement IDs for a given split."""
    cands = [str(c) for c in (session_splits or {}).get(target_split, [])]
    if not cands and "split" in meta_orig:
        mask = meta_orig["split"].astype(str).str.lower() == target_split
        cands = list(meta_orig[mask]["measurement_id"].astype(str))
    return cands


def has_paired_split_session(
    meta_orig: pd.DataFrame,
    meta_pred: pd.DataFrame,
    session_splits: dict[str, Any] | None,
    split: str,
) -> bool:
    """Return True when at least one paired source session exists in split."""
    p_ids = set(
        meta_pred.get("source_measurement_id", pd.Series(dtype=str))
        .dropna()
        .astype(str)
    )
    cands = _collect_split_candidates(meta_orig, session_splits, split.lower())
    return any(c in p_ids for c in cands)


def _resolve_target_session_id(
    meta_orig: pd.DataFrame,
    meta_pred: pd.DataFrame,
    session_splits: dict[str, Any] | None = None,
    requested_id: str | None = None,
    split: str | None = None,
) -> str:
    """Resolve the source measurement session ID for comparison plot."""
    if requested_id is not None:
        return str(requested_id)
    p_ids = set(
        meta_pred.get("source_measurement_id", pd.Series(dtype=str))
        .dropna()
        .astype(str)
    )
    target_split = str(split).lower() if split is not None else "test"
    cands = _collect_split_candidates(meta_orig, session_splits, target_split)
    if split is None and not cands:
        if "target_measurement_id" in meta_orig:
            cands = list(
                meta_orig.dropna(subset=["target_measurement_id"])[
                    "measurement_id"
                ].astype(str)
            )
        else:
            cands = list(p_ids)
    meas_id = next((c for c in cands if c in p_ids), None)
    if not meas_id:
        if split is not None:
            raise ValueError(
                f"No paired source measurements found for split="
                f"'{target_split}'."
            )
        raise ValueError("No paired source measurements found in df_meta_orig.")
    return str(meas_id)


def _setup_comparison_canvas(
    cfg: dict[str, Any], regions: list[str], is_single: bool
) -> tuple[plt.Figure, Any, list[plt.Axes], plt.Axes | None]:
    """Initialize matplotlib figure and axes for comparison panels."""
    if is_single:
        show_res = bool(cfg.get("show_residual", True))
        fig, axes = plt.subplots(
            2 if show_res else 1,
            1,
            figsize=cfg.get("figsize", (8, 6 if show_res else 4.5)),
            sharex=show_res,
            gridspec_kw={"height_ratios": [3, 1]} if show_res else None,
        )
        axes_to_use = [axes[0] if show_res else axes]
        ax_res = axes[1] if show_res else None
        if not show_res:
            axes = np.array([axes])
        return fig, axes, axes_to_use, ax_res
    n_rows = max(1, len(regions))
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=cfg.get("figsize", (8.0, 2.8 * n_rows + 1.2)),
        squeeze=False,
    )
    axes_col = axes[:, 0]
    return fig, axes_col, list(axes_col), None


def _format_comparison_panel_text(
    reg: str, info: dict[str, Any], tools: tuple[str, str], has_res: bool
) -> tuple[str, str | None]:
    """Return comparison subplot title and optional x-axis label."""
    is_single = bool(info.get("is_single", False))
    if not is_single:
        return f"Region: {reg}", "Binding Energy (eV)"
    src_t, tgt_t = tools
    title = (
        f"Spectral Transfer Comparison | Region: {reg} | "
        f"Die {int(info.get('die', 0))}\n"
        f"Source: {info.get('meas_id', '')} ({src_t}) -> "
        f"Target: {info.get('tgt_m', '')} ({tgt_t})"
    )
    return title, None if has_res else "Binding Energy (eV)"


def _resolve_prediction_curve_style(
    pred_mode: str, src_t: str, tgt_t: str
) -> tuple[str, str, str]:
    """Return (label, color, linestyle) for the predicted comparison curve."""
    base_label = f"Transformed ({src_t}->{tgt_t})"
    if pred_mode == "use_source_for_prediction":
        return f"{base_label} [unseen: source]", "green", ":"
    if pred_mode == "use_target_for_prediction":
        return f"{base_label} [unseen: target]", "green", ":"
    if pred_mode == "just_predict":
        return f"{base_label} [unseen: model]", "blue", ":"
    return base_label, "blue", ":"


def _render_comparison_curves(
    ax: plt.Axes,
    reg: str,
    triplet: tuple[int, int, int],
    data_orig: tuple[np.ndarray, np.ndarray],
    data_pred: tuple[np.ndarray, np.ndarray],
    tools: tuple[str, str],
    info: dict[str, Any],
    has_res: bool,
    conf: dict[str, Any],
    pred_mode: str = "trained_model",
) -> None:
    """Plot source, target, and transformed spectral curves on the main axes."""
    i_s, i_t, i_p = triplet
    ary_i_orig, ary_e_orig = data_orig
    ary_i_pred, ary_e_pred = data_pred
    src_t, tgt_t = tools
    is_single = bool(info.get("is_single", False))

    # Slice valid finite prefixes for source, target, and predicted spectra.
    n_s = int(np.sum(np.isfinite(ary_e_orig[i_s])))
    n_t = int(np.sum(np.isfinite(ary_e_orig[i_t])))
    n_p = int(np.sum(np.isfinite(ary_e_pred[i_p])))
    # Build spectral curves with distinct styles for source, target, and pred.
    src_label = f"Source Measured ({src_t})" if is_single else f"Source ({src_t})"
    tgt_label = f"True Target ({tgt_t})" if is_single else f"Target ({tgt_t})"
    pred_label, pred_color, pred_ls = _resolve_prediction_curve_style(
        pred_mode, src_t, tgt_t
    )
    for e, i, lbl, color, ls, lw in (
        (ary_e_orig[i_s, :n_s], ary_i_orig[i_s, :n_s], src_label, "black", "-", 1.5),
        (ary_e_orig[i_t, :n_t], ary_i_orig[i_t, :n_t], tgt_label, "red", "-", 1.8),
        (
            ary_e_pred[i_p, :n_p],
            ary_i_pred[i_p, :n_p],
            pred_label,
            pred_color,
            pred_ls,
            2.0,
        ),
    ):
        ax.plot(e, i, label=lbl, color=color, ls=ls, lw=lw, zorder=3)

    # Plot absolute error (% of target max) on right y-axis behind curves.
    if n_t != n_p:
        raise ValueError(
            f"Target and prediction length mismatch for spectrum pair "
            f"(target_idx={i_t}, pred_idx={i_p}): {n_t} vs {n_p}."
        )
    tgt_arr = np.asarray(ary_i_orig[i_t, :n_t], dtype=np.float64)
    pred_arr = np.asarray(ary_i_pred[i_p, :n_p], dtype=np.float64)
    tgt_max = float(np.max(tgt_arr)) if tgt_arr.size else 0.0
    denom = tgt_max if (tgt_max > 0.0 and np.isfinite(tgt_max)) else 1e-12
    abs_err_pct = (np.abs(pred_arr - tgt_arr) / denom) * 100.0
    ax_err = ax.twinx()
    ax_err.plot(
        ary_e_orig[i_t, :n_t],
        abs_err_pct,
        color=str(conf.get("error_color", "#EFC934")),
        ls="-",
        lw=1.4,
        label="Abs Error (%)",
        zorder=1,
    )
    ax_err.set_ylabel("Absolute Error (%)", color="black", fontsize=8)
    ax_err.tick_params(axis="y", labelcolor="black", labelsize=7.5)
    _, cur_top = ax_err.get_ylim()
    ax_err.set_ylim(
        bottom=0.0, top=max(cur_top, float(conf.get("error_ylim_min", 10.0)))
    )
    ax.set_zorder(ax_err.get_zorder() + 1)
    ax.patch.set_visible(False)

    # Combine primary and secondary y-axis handles into one legend.
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_err.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="best",
        fontsize="small" if is_single else "x-small",
    )
    title_str, xlabel = _format_comparison_panel_text(reg, info, tools, has_res)
    finalize_plot(
        ax,
        title=title_str,
        xlabel=xlabel,
        ylabel="Intensity (counts)",
        invert_x=conf.get("invert_x", True),
        grid_alpha=0.5,
    )


def _render_comparison_residual(
    ax_res: plt.Axes,
    triplet: tuple[int, int, int],
    data_orig: tuple[np.ndarray, np.ndarray],
    data_pred: tuple[np.ndarray, np.ndarray],
    conf: dict[str, Any],
) -> None:
    """Plot difference residual curve between target and predicted spectrum."""
    _, i_t, i_p = triplet
    ary_i_orig, ary_e_orig = data_orig
    ary_i_pred, _ = data_pred
    n_t = int(np.sum(np.isfinite(ary_e_orig[i_t])))
    n_p = int(np.sum(np.isfinite(ary_i_pred[i_p])))
    if n_t != n_p:
        raise ValueError(
            f"Target and prediction length mismatch for residual pair "
            f"(target_idx={i_t}, pred_idx={i_p}): {n_t} vs {n_p}."
        )
    ax_res.plot(
        ary_e_orig[i_t, :n_t],
        ary_i_orig[i_t, :n_t] - ary_i_pred[i_p, :n_p],
        color="purple",
        lw=1.4,
        label="Target - Transformed",
    )
    ax_res.axhline(0, color="black", ls=":", lw=1.0, alpha=0.7)
    ax_res.legend(loc="best", fontsize="x-small")
    finalize_plot(
        ax_res,
        xlabel="Binding Energy (eV)",
        ylabel="Residual",
        invert_x=conf.get("invert_x", True),
        grid_alpha=0.6,
    )


def _render_prediction_comparison_panel(
    ax: plt.Axes,
    reg: str,
    triplets: list[tuple[int, int, int]],
    data_orig: tuple[np.ndarray, np.ndarray],
    data_pred: tuple[np.ndarray, np.ndarray],
    orig_by_idx: dict[int, Any],
    info: dict[str, Any],
    ax_res: plt.Axes | None = None,
    cfg: dict[str, Any] | None = None,
    pred_modes_by_idx: dict[int, str] | None = None,
) -> bool:
    """Render a single spectral region panel and optional residual."""
    is_single = bool(info.get("is_single", False))
    if not triplets:
        if is_single:
            raise ValueError(
                f"Target or predicted spectrum for {reg} not found."
            )
        ax.set_visible(False)
        return False

    i_s, _, i_p = triplets[0]
    reg_src = orig_by_idx.get(i_s)
    src_t = str(getattr(reg_src, "tool", "Tool")) if reg_src else "Tool"
    tgt_t = (
        str(getattr(reg_src, "target_tool", "TargetTool"))
        if reg_src
        else "TargetTool"
    )
    pred_mode = (
        pred_modes_by_idx.get(i_p, "trained_model")
        if pred_modes_by_idx is not None
        else "trained_model"
    )
    conf = cfg or {}
    has_res = is_single and ax_res is not None
    _render_comparison_curves(
        ax,
        reg,
        triplets[0],
        data_orig,
        data_pred,
        (src_t, tgt_t),
        info,
        has_res,
        conf,
        pred_mode=pred_mode,
    )
    if is_single and ax_res is not None:
        _render_comparison_residual(
            ax_res, triplets[0], data_orig, data_pred, conf
        )
    return True


def _resolve_comparison_regions(
    src_rows: pd.DataFrame, target_region: str | None, meas_id: str, die: int
) -> tuple[list[str], bool]:
    """Resolve region list and single-panel flag for comparison plot."""
    if target_region is not None:
        if target_region not in src_rows["region"].values:
            raise ValueError(
                f"No source spectrum matching meas_id='{meas_id}', "
                f"die={die}, region='{target_region}'."
            )
        return [target_region], True
    regions = list(src_rows["region"].unique())
    if not regions:
        raise ValueError(
            f"No regions found for source measurement '{meas_id}', die={die}."
        )
    return regions, False


def _resolve_comparison_session_data(
    meta_orig: pd.DataFrame,
    meta_pred: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[str, int, pd.DataFrame, str]:
    """Resolve session ID, die index, source rows, and target session ID."""
    die = int(cfg.get("die", 0))
    meas_id = _resolve_target_session_id(
        meta_orig,
        meta_pred,
        cfg.get("session_splits"),
        cfg.get("measurement_id"),
        cfg.get("split"),
    )
    src_rows = meta_orig[
        (meta_orig["measurement_id"] == meas_id) & (meta_orig["die"] == die)
    ]
    if src_rows.empty:
        raise ValueError(
            f"No source spectrum matching meas_id='{meas_id}', die={die}."
        )
    tgt_m = str(src_rows.iloc[0].get("target_measurement_id", ""))
    return meas_id, die, src_rows, tgt_m


def _render_all_comparison_panels(
    axes_to_use: list[plt.Axes],
    regions: list[str],
    matched: dict[str, list[tuple[int, int, int]]],
    data_orig: SpectralDataBundle,
    data_pred: SpectralDataBundle,
    info: dict[str, Any],
    ax_res: plt.Axes | None,
    cfg: dict[str, Any],
) -> None:
    """Render all regional panels and assert at least one spectrum matched."""
    ary_i_orig, ary_e_orig, meta_orig = (
        data_orig.ary_intensity,
        data_orig.ary_energy,
        data_orig.df_meta,
    )
    ary_i_pred, ary_e_pred = data_pred.ary_intensity, data_pred.ary_energy
    orig_by_idx = {int(r.spectrum_index): r for r in meta_orig.itertuples()}
    meta_pred = data_pred.df_meta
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
    plotted = sum(
        1
        for idx, reg in enumerate(regions)
        if _render_prediction_comparison_panel(
            axes_to_use[idx],
            reg,
            matched.get(reg, []),
            (ary_i_orig, ary_e_orig),
            (ary_i_pred, ary_e_pred),
            orig_by_idx,
            info,
            ax_res,
            cfg,
            pred_modes_by_idx=pred_modes_by_idx,
        )
    )
    if plotted == 0:
        meas_id, die = info["meas_id"], info["die"]
        raise ValueError(
            f"No matching target or predicted spectra for source session "
            f"'{meas_id}', die={die}."
        )


def _match_comparison_indices(
    matched_indices: dict[str, list[tuple[int, int, int]]],
    meta_pred: pd.DataFrame,
    meas_id: str,
    die: int | str,
    regions: list[str],
) -> dict[str, list[tuple[int, int, int]]]:
    """Filter precomputed triplets to one source measurement session and die."""
    pred_subset = meta_pred[
        (meta_pred["source_measurement_id"].astype(str) == str(meas_id))
        & (meta_pred["die"].astype(str) == str(die))
    ]
    valid_pred_indices = set(pred_subset["spectrum_index"].astype(int))
    return {
        reg: [
            triplet
            for triplet in matched_indices.get(reg, ())
            if triplet[2] in valid_pred_indices
        ]
        for reg in regions
        if any(t[2] in valid_pred_indices for t in matched_indices.get(reg, ()))
    }


def _finish_comparison_figure(
    fig: plt.Figure,
    is_single: bool,
    info: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    """Apply supertitle and finish figure configuration."""
    tight_rect: tuple[float, float, float, float] | None = None
    if not is_single:
        meas_id, die = info["meas_id"], info["die"]
        tgt_m = str(info.get("tgt_m", ""))
        split_tag = f"[{cfg['split']}] " if cfg.get("split") else ""
        default_title = (
            f"Spectral Transfer Comparison | {split_tag}Die {die}\n"
            f"Source: {meas_id} -> Target: {tgt_m}"
        )
        fig.suptitle(cfg.get("title", default_title), fontsize=11)
        # Reserve constant header height so suptitle never overlaps row 0.
        fig_height = float(fig.get_size_inches()[1])
        top = max(0.5, 1.0 - 0.75 / max(fig_height, 1.0))
        tight_rect = (0.0, 0.0, 1.0, top)
    finish_fig(fig, cfg, tight_layout_rect=tight_rect)


def _row_norm_scale(row: Any) -> float:
    """Return normalization_scale for a metadata row (defaulting to 1.0)."""
    if row is None:
        return 1.0
    norm_s = getattr(row, "normalization_scale", 1.0)
    return 1.0 if norm_s is None or pd.isna(norm_s) else float(norm_s)


def _rescale_comparison_to_original(
    data_orig: SpectralDataBundle,
    data_pred: SpectralDataBundle,
    matched: dict[str, list[tuple[int, int, int]]],
) -> tuple[SpectralDataBundle, SpectralDataBundle]:
    """Rescale matched source, target, and predicted spectra to raw counts."""
    ary_i_orig, ary_e_orig, meta_orig = (
        data_orig.ary_intensity,
        data_orig.ary_energy,
        data_orig.df_meta,
    )
    ary_i_pred, ary_e_pred, meta_pred = (
        data_pred.ary_intensity,
        data_pred.ary_energy,
        data_pred.df_meta,
    )
    if "normalization_scale" not in meta_orig.columns:
        warnings.warn(
            "use_original_intensity=True requested, but 'normalization_scale' "
            "is missing from data_original metadata; plotting unscaled values.",
            UserWarning,
            stacklevel=2,
        )
        return data_orig, data_pred

    orig_scaled = np.array(ary_i_orig, dtype=np.float64, copy=True)
    pred_scaled = np.array(ary_i_pred, dtype=np.float64, copy=True)
    orig_by_idx = {int(r.spectrum_index): r for r in meta_orig.itertuples()}

    # Scale each referenced source, target, and predicted spectrum once.
    scaled_orig_indices: set[int] = set()
    scaled_pred_indices: set[int] = set()
    for triplets in matched.values():
        for i_s, i_t, i_p in triplets:
            if i_s not in scaled_orig_indices:
                orig_scaled[i_s] *= _row_norm_scale(orig_by_idx.get(i_s))
                scaled_orig_indices.add(i_s)
            tgt_norm_val = _row_norm_scale(orig_by_idx.get(i_t))
            if i_t not in scaled_orig_indices:
                orig_scaled[i_t] *= tgt_norm_val
                scaled_orig_indices.add(i_t)
            if i_p not in scaled_pred_indices:
                pred_scaled[i_p] *= tgt_norm_val
                scaled_pred_indices.add(i_p)

    return (
        SpectralDataBundle(orig_scaled, ary_e_orig, meta_orig),
        SpectralDataBundle(pred_scaled, ary_e_pred, meta_pred),
    )


def plot_prediction_comparison(
    data_original: SpectralDataBundle,
    data_predicted: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot overlay of Source, True Target, and Transformed spectra."""
    if not isinstance(data_original, SpectralDataBundle):
        raise TypeError(
            "plot_prediction_comparison requires data_original to be a "
            f"SpectralDataBundle, got {type(data_original).__name__}."
        )
    if not isinstance(data_predicted, SpectralDataBundle):
        raise TypeError(
            "plot_prediction_comparison requires data_predicted to be a "
            f"SpectralDataBundle, got {type(data_predicted).__name__}."
        )
    cfg = config or {}
    meta_orig, meta_pred = data_original.df_meta, data_predicted.df_meta
    meas_id, die, src_rows, tgt_m = _resolve_comparison_session_data(
        meta_orig, meta_pred, cfg
    )
    regions, is_single = _resolve_comparison_regions(
        src_rows, cfg.get("region"), meas_id, die
    )
    fig, axes, axes_to_use, ax_res = _setup_comparison_canvas(
        cfg, regions, is_single
    )
    matched_indices = cfg.get("matched_indices")
    if not isinstance(matched_indices, dict):
        raise ValueError(
            "plot_prediction_comparison requires precomputed "
            "config['matched_indices'] dict from "
            "utility.match_prediction_source_target_indices."
        )
    matched = _match_comparison_indices(
        matched_indices, meta_pred, meas_id, die, regions
    )
    if bool(cfg.get("use_original_intensity", False)):
        data_original, data_predicted = _rescale_comparison_to_original(
            data_original, data_predicted, matched
        )
    info = {
        "meas_id": meas_id,
        "die": die,
        "tgt_m": tgt_m,
        "is_single": is_single,
    }
    _render_all_comparison_panels(
        axes_to_use,
        regions,
        matched,
        data_original,
        data_predicted,
        info,
        ax_res,
        cfg,
    )
    _finish_comparison_figure(fig, is_single, info, cfg)
    return fig, axes
