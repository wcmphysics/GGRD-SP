"""Chronological exploded-view plots of standardized spectra by split and tool."""

import colorsys
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from visualization.common import build_category_color_map, check_meta, save_figure

__all__ = ["plot_exploded_spectra"]

_SPLIT_ORDER: tuple[str, ...] = ("train", "val", "test")
_REQUIRED_META_COLS: set[str] = {
    "spectrum_index",
    "measurement_id",
    "subject",
    "recipe",
    "tool",
    "t7_code",
    "time",
    "die",
    "region",
    "split",
}
_MIN_LABEL_GAP_PT: float = 11.5
_LABEL_FONT_SIZE: float = 7.5
_RIGHT_SPINE_FRAC: float = 0.72
_LEFT_SPINE_FRAC: float = 0.075
_FIG_WIDTH_IN: float = 12.5


@dataclass(frozen=True)
class _ExplodedPlotOptions:
    """Validated runtime options for plot_exploded_spectra."""

    die: int
    offset_ratio: float
    invert_x: bool
    tools: tuple[str, ...] | None
    splits: tuple[str, ...]
    output_dir: str | None
    filename_suffix: str
    dpi: int
    show: bool


@dataclass(frozen=True)
class _RegionCurve:
    """Single chronological regional spectrum entry to render."""

    measurement_id: str
    t7_code: str
    energy: np.ndarray
    intensity: np.ndarray


def _validate_int_option(val: Any, name: str, *, min_value: int) -> int:
    """Validate an integer option is not a boolean and meets min_value."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(
            f"{name} must be an integer >= {min_value}, got {val!r}."
        )
    parsed = int(val)
    if parsed < min_value:
        raise ValueError(
            f"{name} must be an integer >= {min_value}, got {parsed}."
        )
    return parsed


def _validate_positive_float_option(val: Any, name: str) -> float:
    """Validate a finite strictly positive real number option."""
    if isinstance(val, bool) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"{name} must be a finite positive float, got {val!r}."
        )
    parsed = float(val)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(
            f"{name} must be a finite positive float, got {val!r}."
        )
    return parsed


def _validate_bool_option(val: Any, name: str) -> bool:
    """Validate a strict boolean option without string coercion."""
    if not isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {val!r}.")
    return bool(val)


def _validate_str_seq_option(
    val: Any, name: str, *, lowercase: bool = False
) -> tuple[str, ...] | None:
    """Validate an optional sequence of strings, rejecting bare str/bytes."""
    if val is None:
        return None
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise ValueError(
            f"{name} must be a sequence of non-empty strings or None, "
            f"got {val!r}."
        )
    items: list[str] = []
    for entry in val:
        text = str(entry).strip()
        if not text:
            raise ValueError(f"{name} contains a blank entry: {val!r}.")
        items.append(text.lower() if lowercase else text)
    return tuple(dict.fromkeys(items))


def _resolve_options(plot_config: dict[str, Any] | None) -> _ExplodedPlotOptions:
    """Validate and unpack plot configuration with explicit errors."""
    cfg = plot_config or {}
    die_val = _validate_int_option(cfg.get("die", 0), "die", min_value=0)
    offset_ratio = _validate_positive_float_option(
        cfg.get("offset_ratio", 0.45), "offset_ratio"
    )
    dpi_val = _validate_int_option(cfg.get("dpi", 200), "dpi", min_value=1)
    invert_x = _validate_bool_option(cfg.get("invert_x", True), "invert_x")
    show = _validate_bool_option(cfg.get("show", False), "show")
    tools = _validate_str_seq_option(cfg.get("tools"), "tools")
    splits = (
        _validate_str_seq_option(cfg.get("splits"), "splits", lowercase=True)
        or _SPLIT_ORDER
    )
    out_dir_raw = cfg.get("output_dir")
    output_dir = str(out_dir_raw) if out_dir_raw is not None else None
    return _ExplodedPlotOptions(
        die=die_val,
        offset_ratio=offset_ratio,
        invert_x=invert_x,
        tools=tools,
        splits=splits,
        output_dir=output_dir,
        filename_suffix=str(cfg.get("filename_suffix", "")),
        dpi=dpi_val,
        show=show,
    )


def _sanitize_filename_token(token: str) -> str:
    """Sanitize a metadata identifier for safe cross-platform filenames."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", token).strip("_") or "group"


def _build_readable_t7_colors(t7_codes: Sequence[str]) -> dict[str, str]:
    """Assign high-contrast deterministic hex colors per unique t7_code."""
    unique = sorted({str(code) for code in t7_codes})
    if not unique:
        return {}
    if len(unique) <= 10:
        cmap_name = "tab10"
    elif len(unique) <= 20:
        cmap_name = "tab20"
    else:
        cmap_name = "turbo"
    base_map = build_category_color_map(unique, cmap_name=cmap_name)
    colors: dict[str, str] = {}
    for code, rgba in base_map.items():
        hue, light, sat = colorsys.rgb_to_hls(*mcolors.to_rgb(rgba))
        light_adj = min(light, 0.46)
        sat_adj = max(sat, 0.55) if sat > 0.08 else sat
        colors[code] = mcolors.to_hex(
            colorsys.hls_to_rgb(hue, light_adj, sat_adj)
        )
    return colors


def _filter_exploded_df(
    df_meta: pd.DataFrame, opts: _ExplodedPlotOptions
) -> pd.DataFrame:
    """Filter metadata rows to target die, active splits, and allowed tools."""
    check_meta(df_meta, _REQUIRED_META_COLS, name="df_meta")
    df = df_meta.copy()
    df["split_norm"] = df["split"].astype(str).str.lower()
    time_parsed = pd.to_datetime(df["time"])
    if bool(time_parsed.isna().any()):
        bad_row = int(np.flatnonzero(time_parsed.isna().to_numpy())[0])
        raise ValueError(
            f"df_meta['time'] contains missing/NaT value at row {bad_row}; "
            "expected valid timestamps for chronological ordering."
        )
    df["time_parsed"] = time_parsed
    if pd.api.types.is_numeric_dtype(df["die"]):
        df = df[df["die"] == opts.die]
    else:
        df = df[df["die"].astype(str) == str(opts.die)]
    df = df[df["split_norm"].isin(opts.splits)]
    if opts.tools is not None:
        df = df[df["tool"].astype(str).isin(opts.tools)]
    return df


def _order_sessions_chronologically(df_group: pd.DataFrame) -> list[str]:
    """Return unique measurement_ids sorted ascending by (time, measurement_id)."""
    time_by_id = df_group.groupby("measurement_id", sort=False)[
        "time_parsed"
    ].min()
    ordered = sorted(
        ((ts, str(mid)) for mid, ts in time_by_id.items()),
        key=lambda item: (item[0], item[1]),
    )
    return [mid for _, mid in ordered]


def _collect_region_curves(
    data: SpectralDataBundle,
    df_group: pd.DataFrame,
    ordered_sessions: list[str],
    region: str,
) -> list[_RegionCurve]:
    """Collect valid 1D curves for one region in chronological session order."""
    df_reg = df_group[df_group["region"].astype(str) == region]
    if df_reg.empty:
        return []
    dup_ids = sorted(
        df_reg.loc[
            df_reg["measurement_id"].duplicated(keep=False), "measurement_id"
        ]
        .astype(str)
        .unique()
        .tolist()
    )
    if dup_ids:
        raise ValueError(
            f"Duplicate spectra found for region '{region}' at the selected "
            f"die for measurement_id(s): {dup_ids}. Expected at most one "
            "spectrum per (measurement_id, die, region)."
        )
    row_by_id = {
        str(row.measurement_id): row for row in df_reg.itertuples(index=False)
    }
    curves: list[_RegionCurve] = []
    for meas_id in ordered_sessions:
        row = row_by_id.get(meas_id)
        if row is None:
            continue
        inten, energy = data.valid_row(int(row.spectrum_index))
        curves.append(
            _RegionCurve(
                measurement_id=meas_id,
                t7_code=str(row.t7_code),
                energy=energy,
                intensity=inten,
            )
        )
    return curves


def _compute_panel_offset_step(
    curves: list[_RegionCurve], offset_ratio: float
) -> float:
    """Compute vertical waterfall spacing from the panel intensity range."""
    spans = [float(np.ptp(c.intensity)) for c in curves]
    max_span = max(spans, default=0.0)
    fallback = max(
        (float(np.max(np.abs(c.intensity))) for c in curves), default=1.0
    )
    base_span = (
        max_span if max_span > 1e-9 else (fallback if fallback > 1e-9 else 1.0)
    )
    step_y = offset_ratio * base_span
    if not math.isfinite(step_y):
        raise ValueError(
            f"offset_ratio={offset_ratio!r} overflowed vertical offset step "
            f"with base_span={base_span!r}."
        )
    return step_y


def _compute_non_overlapping_label_positions(
    y_anchors: list[float],
    y_min_data: float,
    y_max_data: float,
    panel_height_in: float,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Solve 1D minimum-gap non-crossing label positions sorted by y_anchor."""
    total_span = max(y_max_data - y_min_data, 1e-9)
    y_low = y_min_data - 0.06 * total_span
    y_high = y_max_data + 0.06 * total_span
    anchors = np.asarray(y_anchors, dtype=np.float64)
    n_labels = len(anchors)
    if n_labels <= 1:
        return anchors.copy(), (y_low, y_high)

    # Convert physical minimum text spacing into data units for this panel.
    gap_frac = (_MIN_LABEL_GAP_PT / 72.0) / max(panel_height_in, 1.0)
    if (n_labels - 1) * gap_frac > 0.88:
        extra_span = ((n_labels - 1) * gap_frac / 0.88 - 1.0) * (y_high - y_low)
        y_high += extra_span
    min_gap = gap_frac * (y_high - y_low)

    # Sorting by (y_anchor, chronological_index) prevents leader crossings.
    order = np.argsort(anchors, kind="mergesort")
    sorted_y = anchors[order].copy()
    for idx in range(1, n_labels):
        sorted_y[idx] = max(sorted_y[idx], sorted_y[idx - 1] + min_gap)

    top_lim = y_high - 0.35 * min_gap
    if sorted_y[-1] > top_lim:
        sorted_y[-1] = top_lim
        for idx in range(n_labels - 2, -1, -1):
            sorted_y[idx] = min(sorted_y[idx], sorted_y[idx + 1] - min_gap)

    bot_lim = y_low + 0.35 * min_gap
    if sorted_y[0] < bot_lim:
        sorted_y[0] = bot_lim
        for idx in range(1, n_labels):
            sorted_y[idx] = max(sorted_y[idx], sorted_y[idx - 1] + min_gap)
        y_high = max(y_high, float(sorted_y[-1]) + 0.45 * min_gap)

    y_labels = np.empty_like(sorted_y)
    y_labels[order] = sorted_y
    return y_labels, (y_low, y_high)


def _render_region_panel(
    ax: plt.Axes,
    region: str,
    curves: list[_RegionCurve],
    t7_colors: dict[str, str],
    opts: _ExplodedPlotOptions,
    panel_height_in: float,
) -> None:
    """Draw exploded curves, leader lines, and measurement_id labels on ax."""
    step_y = _compute_panel_offset_step(curves, opts.offset_ratio)
    y_anchors: list[float] = []
    e_anchors: list[float] = []
    y_min_data = float("inf")
    y_max_data = float("-inf")
    e_panel_min = float("inf")
    e_panel_max = float("-inf")
    right_idx = 0 if opts.invert_x else -1

    # Plot oldest curve at bottom (pos_idx=0) through newest at top.
    for pos_idx, curve in enumerate(curves):
        shifted_y = curve.intensity + pos_idx * step_y
        color = t7_colors[curve.t7_code]
        ax.plot(
            curve.energy,
            shifted_y,
            color="white",
            lw=2.5,
            alpha=0.88,
            zorder=2 * pos_idx + 2,
        )
        ax.plot(
            curve.energy,
            shifted_y,
            color=color,
            lw=1.35,
            alpha=0.95,
            zorder=2 * pos_idx + 3,
        )
        y_anchors.append(float(shifted_y[right_idx]))
        e_anchors.append(float(curve.energy[right_idx]))
        y_min_data = min(y_min_data, float(np.min(shifted_y)))
        y_max_data = max(y_max_data, float(np.max(shifted_y)))
        e_panel_min = min(e_panel_min, float(curve.energy[0]))
        e_panel_max = max(e_panel_max, float(curve.energy[-1]))

    e_span = max(e_panel_max - e_panel_min, 1e-12)
    if opts.invert_x:
        ax.set_xlim(e_panel_max, e_panel_min)
    else:
        ax.set_xlim(e_panel_min, e_panel_max)

    y_labels, (y_low, y_high) = _compute_non_overlapping_label_positions(
        y_anchors, y_min_data, y_max_data, panel_height_in
    )
    ax.set_ylim(y_low, y_high)

    # Connect each curve's right-edge tip to its de-collided label in the gutter.
    blended = ax.get_yaxis_transform()
    for curve, e_anc, y_anc, y_lbl in zip(
        curves, e_anchors, y_anchors, y_labels.tolist(), strict=True
    ):
        color = t7_colors[curve.t7_code]
        x_anc_axes = (
            (e_panel_max - e_anc) / e_span
            if opts.invert_x
            else (e_anc - e_panel_min) / e_span
        )
        ax.plot(
            [x_anc_axes],
            [y_anc],
            marker="o",
            markersize=2.4,
            color=color,
            transform=blended,
            clip_on=False,
            zorder=2 * len(curves) + 4,
        )
        ax.plot(
            [x_anc_axes, 1.008, 1.028],
            [y_anc, y_anc, y_lbl],
            color=color,
            lw=0.75,
            ls=":",
            alpha=0.80,
            transform=blended,
            clip_on=False,
            zorder=2 * len(curves) + 3,
        )
        ax.text(
            1.034,
            y_lbl,
            curve.measurement_id,
            color=color,
            fontsize=_LABEL_FONT_SIZE,
            fontweight="normal",
            ha="left",
            va="center",
            transform=blended,
            clip_on=False,
        )

    ax.set_title(
        f"Region: {region} (N={len(curves)} sessions, Δy={step_y:.3g})",
        fontsize=9.5,
        fontweight="bold",
        loc="left",
    )
    ax.set_ylabel("Standardized Intensity + Offset", fontsize=8.5)
    ax.set_xlabel("Binding Energy (eV)", fontsize=8.5)
    ax.tick_params(axis="both", labelsize=8.0)
    ax.grid(True, linestyle="--", alpha=0.40)


def _render_single_group_figure(
    data: SpectralDataBundle,
    df_group: pd.DataFrame,
    group_key: tuple[str, str, str, str],
    t7_colors: dict[str, str],
    opts: _ExplodedPlotOptions,
) -> plt.Figure:
    """Build, style, and optionally save one exploded-view figure."""
    subject, recipe, split_name, tool_name = group_key
    ordered_sessions = _order_sessions_chronologically(df_group)
    regions = sorted(df_group["region"].astype(str).unique())
    n_regions = len(regions)
    n_sessions = len(ordered_sessions)
    fig_t7_codes = sorted(df_group["t7_code"].astype(str).unique())

    # Size figure dynamically from session count, region count, and legend rows.
    legend_cols = max(1, min(6, len(fig_t7_codes)))
    n_legend_rows = max(1, math.ceil(len(fig_t7_codes) / legend_cols))
    panel_height_in = max(2.6, 1.10 + 0.21 * n_sessions)
    row_gap_in = 0.58
    title_in = 0.34
    legend_in = 0.14 + 0.24 * n_legend_rows
    header_gap_in = 0.32
    header_in = title_in + legend_in + header_gap_in
    bottom_in = 0.56
    fig_height_in = (
        header_in
        + bottom_in
        + n_regions * panel_height_in
        + max(0, n_regions - 1) * row_gap_in
    )

    fig, axes = plt.subplots(
        n_regions,
        1,
        figsize=(_FIG_WIDTH_IN, fig_height_in),
        squeeze=False,
    )
    for row_idx, region in enumerate(regions):
        curves = _collect_region_curves(
            data, df_group, ordered_sessions, region
        )
        _render_region_panel(
            axes[row_idx, 0], region, curves, t7_colors, opts, panel_height_in
        )

    handles = [
        plt.Line2D([], [], color=t7_colors[code], lw=2.2, label=code)
        for code in fig_t7_codes
    ]
    fig.suptitle(
        f"Exploded Standardized Spectra — {subject} | {recipe} | "
        f"Split: {split_name.upper()} | Tool: {tool_name} | "
        f"Die {opts.die} (Chronological: bottom → top)",
        fontsize=10.5,
        fontweight="bold",
        y=1.0 - 0.10 / fig_height_in,
    )
    if handles:
        legend_top_y = 1.0 - (title_in + 0.04) / fig_height_in
        fig.legend(
            handles=handles,
            title="t7_code",
            title_fontsize=8.0,
            loc="upper center",
            bbox_to_anchor=(0.5, legend_top_y),
            ncol=legend_cols,
            fontsize=8.0,
            frameon=True,
        )

    fig.subplots_adjust(
        left=_LEFT_SPINE_FRAC,
        right=_RIGHT_SPINE_FRAC,
        top=1.0 - header_in / fig_height_in,
        bottom=bottom_in / fig_height_in,
        hspace=row_gap_in / max(panel_height_in, 1e-6),
    )

    if opts.output_dir is not None:
        safe_subj = _sanitize_filename_token(subject)
        safe_rcp = _sanitize_filename_token(recipe)
        safe_tool = _sanitize_filename_token(tool_name)
        save_path = (
            f"{opts.output_dir}/exploded_spectra_{safe_subj}_{safe_rcp}_"
            f"{split_name}_{safe_tool}{opts.filename_suffix}.png"
        )
        save_figure(
            fig,
            {"save_path": save_path, "dpi": opts.dpi},
            default_dpi=opts.dpi,
            bbox_inches="tight",
        )
    if opts.show:
        plt.show()
    return fig


def plot_exploded_spectra(
    data: SpectralDataBundle,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Render chronological exploded standardized spectra per (subject, recipe, split, tool).

    Each figure displays one column with one panel per spectral region. Curves
    are ordered chronologically from bottom (oldest) to top (newest), colored
    by ``t7_code``, and labeled with non-overlapping ``measurement_id`` text in
    a dedicated right-hand gutter.
    """
    opts = _resolve_options(plot_config)
    df = _filter_exploded_df(data.df_meta, opts)
    if df.empty:
        warnings.warn(
            f"No spectra matched exploded_spectrum_view filters "
            f"(die={opts.die}, splits={list(opts.splits)}, "
            f"tools={list(opts.tools) if opts.tools is not None else 'all'}); "
            "skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []

    pair_keys = sorted(
        {
            (str(row.subject), str(row.recipe))
            for row in df[["subject", "recipe"]]
            .drop_duplicates()
            .itertuples(index=False)
        }
    )
    tool_order: tuple[str, ...] = (
        opts.tools
        if opts.tools is not None
        else tuple(sorted(df["tool"].astype(str).unique()))
    )
    figures: list[plt.Figure] = []
    for subject, recipe in pair_keys:
        df_pair = df[
            (df["subject"].astype(str) == subject)
            & (df["recipe"].astype(str) == recipe)
        ]
        # Share t7_code colors across all splits and tools within the pair.
        t7_colors = _build_readable_t7_colors(
            df_pair["t7_code"].astype(str).tolist()
        )
        for split_name in opts.splits:
            df_split = df_pair[df_pair["split_norm"] == split_name]
            if df_split.empty:
                continue
            for tool_name in tool_order:
                df_group = df_split[df_split["tool"].astype(str) == tool_name]
                if df_group.empty:
                    continue
                fig = _render_single_group_figure(
                    data,
                    df_group,
                    (subject, recipe, split_name, tool_name),
                    t7_colors,
                    opts,
                )
                figures.append(fig)
    return figures
