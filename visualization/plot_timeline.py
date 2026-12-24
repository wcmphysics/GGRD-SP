"""Timeline plotting module for measurement sessions, intensity drift,
and GP flux."""

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utility.contracts import GPFluxResult
from utility.flux_and_intensity import (
    compute_die_total_flux,
    integrate_spectral_flux,
)
from visualization.common import (
    check_meta,
    _derive_tool_die_shades,
    _finalize_plot,
    finish_fig,
    _format_gp_group_label,
    _prepare_canvas,
    _resolve_gp_plot_die,
    save_figure,
)

__all__ = [
    "_calculate_staggered_levels",
    "_render_intensity_time_series",
    "plot_pairing_timeline",
    "plot_max_intensity_vs_time",
    "plot_normalized_max_intensity_vs_time",
    "plot_flux_and_averaged_intensity_vs_time",
    "plot_gp_die_flux_timeline",
]


def _pick_available_level(
    ts: float, last_t: dict[int, float], max_lvl: int, thresh: float
) -> int:
    """Return the lowest level whose previous timestamp clears thresh."""
    for level in range(max_lvl):
        if (ts - last_t[level]) >= thresh:
            return level
    return min(range(max_lvl), key=lambda level: last_t[level])


def _calculate_staggered_levels(
    times: list[pd.Timestamp],
    max_levels: int = 3,
    proximity_ratio: float = 0.08,
) -> list[int]:
    """Calculate staggered vertical offset levels to prevent collision.

    Parameters
    ----------
    times : list[pd.Timestamp]
        Chronologically sorted list of timestamps.
    max_levels : int
        Maximum number of staggered vertical offset levels (default 3).
    proximity_ratio : float
        Fraction of total timeline span considered close (default 0.08).

    Returns
    -------
    list[int]
        Assigned level indices (0 to max_levels - 1) for each timestamp.
    """
    if len(times) <= 1:
        return [0] if times else []
    max_lvl = max(1, int(max_levels))
    t_span = (max(times) - min(times)).total_seconds()
    if max_lvl <= 1 or t_span <= 0:
        return [i % max_lvl for i in range(len(times))]
    thresh = t_span * proximity_ratio
    assigned = []
    last_t = {lvl: -1e18 for lvl in range(max_lvl)}
    for t in times:
        ts = t.timestamp()
        lvl = _pick_available_level(ts, last_t, max_lvl, thresh)
        assigned.append(lvl)
        last_t[lvl] = ts
    return assigned


def _build_pairing_events(
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], int]:
    """Build chronologically sorted paired and unpaired session events."""
    has_tgt_cols = {"target_measurement_id", "target_time"}.issubset(src_df.columns)
    paired_rows = (
        src_df.dropna(subset=["target_measurement_id", "target_time"])
        if has_tgt_cols
        else pd.DataFrame()
    )
    paired_src = set(paired_rows.get("measurement_id", pd.Series(dtype=str)).astype(str))
    paired_tgt = set(
        paired_rows.get("target_measurement_id", pd.Series(dtype=str)).astype(str)
    )

    events: list[dict[str, Any]] = []
    for _, row in paired_rows.iterrows():
        src_id = str(row["measurement_id"])
        tgt_id = str(row["target_measurement_id"])
        diff_h = row.get("time_diff_hours")
        diff_str = f" ({diff_h:.1f}h)" if pd.notna(diff_h) else ""
        events.append(
            {
                "kind": "paired",
                "sort_time": pd.Timestamp(row["time"]),
                "src_time": pd.Timestamp(row["time"]),
                "tgt_time": pd.Timestamp(row["target_time"]),
                "label": f"{src_id} \u2194 {tgt_id}{diff_str}",
            }
        )

    for _, row in src_df[~src_df["measurement_id"].astype(str).isin(paired_src)].iterrows():
        src_id = str(row["measurement_id"])
        events.append(
            {
                "kind": "unpaired_src",
                "sort_time": pd.Timestamp(row["time"]),
                "src_time": pd.Timestamp(row["time"]),
                "label": f"{src_id} \u2194 (unpaired)",
            }
        )

    for _, row in tgt_df[~tgt_df["measurement_id"].astype(str).isin(paired_tgt)].iterrows():
        tgt_id = str(row["measurement_id"])
        events.append(
            {
                "kind": "unpaired_tgt",
                "sort_time": pd.Timestamp(row["time"]),
                "tgt_time": pd.Timestamp(row["time"]),
                "label": f"(unpaired) \u2194 {tgt_id}",
            }
        )

    events.sort(key=lambda ev: ev["sort_time"])
    return events, len(paired_rows)


def _render_pairing_panel(
    ax: plt.Axes,
    material_name: str,
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    src_tool: str,
    tgt_tool: str,
    label_fontsize: int,
) -> None:
    """Render one material's chronological dumbbell pairing panel."""
    events, n_paired = _build_pairing_events(src_df, tgt_df)
    n_events = len(events)
    used_labels: set[str] = set()

    def _lbl(name: str) -> str | None:
        if name in used_labels:
            return None
        used_labels.add(name)
        return name

    # Place earliest session at the top row (n_events - 1) down to 0.
    y_positions: list[int] = []
    y_labels: list[str] = []
    for idx, ev in enumerate(events):
        y = n_events - 1 - idx
        y_positions.append(y)
        y_labels.append(ev["label"])
        kind = ev["kind"]
        if kind == "paired":
            ax.plot(
                [ev["src_time"], ev["tgt_time"]],
                [y, y],
                color="tab:purple",
                alpha=0.75,
                lw=1.8,
                zorder=2,
            )
            ax.scatter(
                ev["src_time"], y, color="tab:blue", marker="o", s=55, zorder=3,
                label=_lbl(f"{src_tool} (Paired)"),
            )
            ax.scatter(
                ev["tgt_time"], y, color="tab:green", marker="D", s=48, zorder=3,
                label=_lbl(f"{tgt_tool} (Paired)"),
            )
        elif kind == "unpaired_src":
            ax.scatter(
                ev["src_time"], y, facecolors="none", edgecolors="tab:blue",
                marker="o", s=55, lw=1.6, zorder=3,
                label=_lbl(f"{src_tool} (Unpaired)"),
            )
        else:
            ax.scatter(
                ev["tgt_time"], y, facecolors="none", edgecolors="tab:green",
                marker="D", s=48, lw=1.6, zorder=3,
                label=_lbl(f"{tgt_tool} (Unpaired)"),
            )

    ax.set_yticks(y_positions, y_labels)
    ax.tick_params(axis="y", labelsize=label_fontsize)
    ax.set_ylim(-0.7, max(n_events - 0.3, 0.3))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize="x-small", framealpha=0.9)
    ax.set_title(
        f"{material_name} | {src_tool} -> {tgt_tool} "
        f"(Paired: {n_paired}/{len(src_df)} src, {n_paired}/{len(tgt_df)} tgt)",
        fontsize=10,
    )


def _group_sessions_by_material(
    df: pd.DataFrame,
    src_tool: str,
    tgt_tool: str,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Group deduplicated source and target sessions by material."""
    if "material" not in df.columns or df["material"].dropna().empty:
        src_df = (
            df[df["tool"] == src_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        tgt_df = (
            df[df["tool"] == tgt_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        return [("All Materials", src_df, tgt_df)] if not (src_df.empty and tgt_df.empty) else []

    groups: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for mat in sorted(df["material"].dropna().astype(str).unique()):
        mat_df = df[df["material"].astype(str) == mat]
        src_df = (
            mat_df[mat_df["tool"] == src_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        tgt_df = (
            mat_df[mat_df["tool"] == tgt_tool]
            .drop_duplicates("measurement_id")
            .sort_values("time")
        )
        if not src_df.empty or not tgt_df.empty:
            groups.append((mat, src_df, tgt_df))
    return groups


def _create_pairing_canvas(
    cfg: dict[str, Any], event_counts: list[int]
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Create or reuse figure and axes list for pairing timeline panels."""
    n_panels = len(event_counts)
    if cfg.get("ax") is not None and n_panels == 1:
        ax_arg = cfg["ax"]
        return ax_arg.figure, [ax_arg]
    fig_h = max(3.5, 0.28 * sum(event_counts) + 1.4 * n_panels)
    fig, axes_arr = plt.subplots(
        n_panels,
        1,
        figsize=(12.0, fig_h),
        sharex=True,
        gridspec_kw={"height_ratios": event_counts},
        squeeze=False,
    )
    return fig, list(axes_arr[:, 0])


def plot_pairing_timeline(
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot per-material chronological dumbbell timeline of 1-to-1 pairings.

    Parameters
    ----------
    df_meta : pd.DataFrame
        Metadata DataFrame with pairing columns ('tool', 'measurement_id',
        'time', and optionally 'material', 'target_measurement_id',
        'target_time', 'time_diff_hours').
    plot_config : dict[str, Any] | None, optional
        Dictionary bundling plotting options:
        - 'source_tool' (str): Name of the source tool.
        - 'target_tool' (str): Name of the target tool.
        - 'label_fontsize' (int): Font size for y-axis ID labels (default 8).
        - 'title' (str | None): Custom super title for the figure.
        - 'save_path' (str | None): Optional path to save the figure.
        - 'dpi' (int): Save resolution in DPI (default 300).
        - 'ax' (plt.Axes | None): Existing matplotlib Axes (single-panel only).
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[plt.Figure, Any]
        The matplotlib Figure and Axes (single Axes or 1-D array of Axes).

    Raises
    ------
    KeyError
        If required columns are missing from df_meta.
    ValueError
        If no measurement sessions exist for source or target tool.
    """
    check_meta(df_meta, {"tool", "measurement_id", "time"})
    from schemas.common import GlobalConfig

    # Resolve tools and parse datetime columns before grouping by material.
    global_defaults = GlobalConfig()
    cfg, df = plot_config or {}, df_meta.copy()
    src_tool = cfg.get("source_tool", global_defaults.source_tool)
    tgt_tool = cfg.get("target_tool", global_defaults.target_tool)
    for col in ("time", "target_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])

    groups = _group_sessions_by_material(df, src_tool, tgt_tool)
    if not groups:
        raise ValueError(
            f"No measurements found for tools '{src_tool}' or '{tgt_tool}'."
        )

    # Render one chronological dumbbell panel per material group.
    label_fontsize = int(cfg.get("label_fontsize", 8))
    event_counts = [max(len(_build_pairing_events(s, t)[0]), 1) for _, s, t in groups]
    fig, axes = _create_pairing_canvas(cfg, event_counts)
    for ax, (mat_name, src_df, tgt_df) in zip(axes, groups):
        _render_pairing_panel(
            ax, mat_name, src_df, tgt_df, src_tool, tgt_tool, label_fontsize
        )

    axes[-1].set_xlabel("Measurement Time", fontsize=9)
    fig_title = cfg.get("title") or (
        f"1-to-1 Measurement Pairing Timeline ({src_tool} -> {tgt_tool})"
    )
    fig.suptitle(fig_title, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    save_figure(fig, cfg, default_dpi=300, bbox_inches="tight")
    if cfg.get("show"):
        plt.show()

    return fig, (axes[0] if len(groups) == 1 else np.asarray(axes))


def _apply_metadata_filters(
    df_meta: pd.DataFrame, comb: dict[str, Any]
) -> pd.DataFrame:
    """Validate and apply metadata equality filters, matching int/str dies."""
    df = df_meta.copy()
    for key, val in comb.items():
        if key not in df.columns:
            raise KeyError(
                f"Filter key '{key}' not found in df_meta columns: {list(df.columns)}"
            )
        mask = (
            (df["die"] == val) | (df["die"] == str(val))
            if key == "die" and str(val).isdigit()
            else (df[key] == val)
        )
        df = df[mask]
    return df


def _resolve_die_filter_value(
    cfg: dict[str, Any], filts: dict[str, Any]
) -> Any:
    """Resolve die filter preserving explicit None in cfg over filts."""
    val = cfg["die"] if "die" in cfg else filts.get("die")
    return int(val) if val is not None and str(val).isdigit() else val


def _filter_intensity_time_df(
    df_meta: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, str | None, Any, dict[str, Any]]:
    """Apply region, die, and extra metadata filters for time-series plots."""
    if df_meta.empty:
        raise ValueError("df_meta cannot be empty")
    filts = dict(cfg.get("filters") or {})
    reg = cfg.get("region") or filts.get("region")
    t_reg = str(reg) if reg is not None else None
    t_die = _resolve_die_filter_value(cfg, filts)
    comb = dict(filts)
    if t_reg is not None:
        comb["region"] = t_reg
    if t_die is not None:
        comb["die"] = t_die
    df = _apply_metadata_filters(df_meta, comb)
    if df.empty:
        raise ValueError(
            f"No spectra match filters (region={t_reg!r}, die={t_die!r}, filters={comb})."
        )
    return df, t_reg, t_die, filts


def _resolve_intensity_hue(
    df: pd.DataFrame, hue: str
) -> tuple[str, list[Any] | None]:
    """Prepare hue column and deterministic category order for scatter plots."""
    if hue == "die":
        fmt = lambda x: f"Die {int(x)}" if str(x).isdigit() else f"Die {x}"
        df["_hue"] = df["die"].apply(fmt)
        order = [fmt(x) for x in sorted(df["die"].dropna().unique())]
        return "_hue", order
    order = (
        sorted(df[hue].dropna().unique()) if hue in ("tool", "region") else None
    )
    return hue, order


def _build_intensity_title(
    cfg: dict[str, Any],
    d_title: str,
    t_reg: str | None,
    t_die: Any,
    filts: dict[str, Any],
) -> str:
    """Format default title incorporating active region, die, and filters."""
    if cfg.get("title"):
        return str(cfg["title"])
    tags = [f"Region: {t_reg}"] if t_reg else []
    if t_die is not None:
        tags.append(f"Die: {t_die}")
    tags.extend(
        f"{str(k).capitalize()}: {v}"
        for k, v in filts.items()
        if k not in ("region", "die")
    )
    return f"{d_title} ({', '.join(tags)})" if tags else d_title


def _render_intensity_time_series(
    df_meta: pd.DataFrame,
    y_calc: Any,
    cfg: dict[str, Any],
    d_title: str,
    d_ylabel: str,
) -> tuple[plt.Figure, plt.Axes]:
    """Resolve criteria, filter df_meta, compute y series, and render plot."""
    # Filter metadata, compute series, and plot styled scatter timeline.
    df, t_reg, t_die, filts = _filter_intensity_time_df(df_meta, cfg)
    df["time"] = pd.to_datetime(df["time"])
    df["_y"] = y_calc(df)
    p_hue, h_order = _resolve_intensity_hue(df, str(cfg.get("hue", "tool")))
    fig, ax = _prepare_canvas(
        cfg.get("ax"), figsize=tuple(cfg.get("figsize", (10, 5.5)))
    )
    sns.scatterplot(
        data=df,
        x="time",
        y="_y",
        hue=p_hue,
        hue_order=h_order,
        style=cfg.get("style"),
        palette=cfg.get("palette"),
        alpha=float(cfg.get("alpha", 0.75)),
        s=float(cfg.get("s", 45.0)),
        ax=ax,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.0)
    _finalize_plot(
        ax,
        cfg,
        fig=fig,
        title=_build_intensity_title(cfg, d_title, t_reg, t_die, filts),
        xlabel="Measurement Time",
        ylabel=cfg.get("ylabel") or d_ylabel,
        invert_x=False,
        grid_alpha=0.5,
    )
    return fig, ax


def plot_max_intensity_vs_time(
    ary_intensity: np.ndarray,
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot maximum intensity over measurement time.

    Parameters
    ----------
    ary_intensity : np.ndarray
        2D array of measured spectral intensities, shape (N_spectra, N_points).
    df_meta : pd.DataFrame
        Metadata DataFrame with 'time', 'spectrum_index', and hue column.
    plot_config : dict[str, Any] | None, optional
        Dictionary bundling plotting options:
        - 'filters' (dict[str, Any] | None): Criteria dictionary.
        - 'region' (str | None): Region filter override.
        - 'die' (int | None): Die filter override.
        - 'hue' (str): Column to group/color by (default 'tool').
        - 'style' (str | None): Categorical column for marker shapes.
        - 'palette' (str | dict | list | None): Seaborn color palette.
        - 'alpha' (float): Marker transparency (default 0.75).
        - 's' (float): Marker size in points**2 (default 45.0).
        - 'title' (str | None): Custom figure title.
        - 'ylabel' (str | None): Custom y-axis label.
        - 'figsize' (tuple[float, float]): Dimensions (default (10, 5.5)).
        - 'ax' (plt.Axes | None): Existing matplotlib Axes.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The matplotlib Figure and Axes objects.

    Raises
    ------
    ValueError
        If df_meta is empty or no spectra match filters.
    KeyError
        If required columns are missing from df_meta.
    """
    cfg = plot_config or {}
    hue = str(cfg.get("hue", "tool"))
    check_meta(df_meta, {"time", "spectrum_index", hue})
    return _render_intensity_time_series(
        df_meta,
        lambda df: np.max(
            ary_intensity[df["spectrum_index"].astype(int).values], axis=1
        ),
        cfg,
        f"Maximum Intensity vs. Time (hue={hue})",
        "Maximum Intensity (counts)",
    )


def plot_normalized_max_intensity_vs_time(
    ary_intensity: np.ndarray,
    df_meta: pd.DataFrame,
    ary_energy: np.ndarray | None = None,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot normalized maximum intensity over measurement time.

    Parameters
    ----------
    ary_intensity : np.ndarray
        2D array of measured spectral intensities, shape (N_spectra, N_points).
    df_meta : pd.DataFrame
        Metadata DataFrame containing spectrum details and 'spectrum_index'.
    ary_energy : np.ndarray | None, optional
        2D array of binding energies, shape (N_spectra, N_points).
    plot_config : dict[str, Any] | None, optional
        Dictionary bundling plotting options:
        - 'normalization_mode' (str): Either 'die_total_flux' (default)
          or 'spectrum_area'.
        - 'filters' (dict[str, Any] | None): Criteria dictionary.
        - 'region' (str | None): Region filter override.
        - 'die' (int | None): Die filter override.
        - 'hue' (str): Column to group/color by (default 'tool').
        - 'style' (str | None): Categorical column for marker shapes.
        - 'palette' (str | dict | list | None): Seaborn color palette.
        - 'alpha' (float): Marker transparency (default 0.75).
        - 's' (float): Marker size in points**2 (default 45.0).
        - 'title' (str | None): Custom figure title.
        - 'ylabel' (str | None): Custom y-axis label.
        - 'figsize' (tuple[float, float]): Dimensions (default (10, 5.5)).
        - 'ax' (plt.Axes | None): Existing matplotlib Axes.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The matplotlib Figure and Axes objects.

    Raises
    ------
    ValueError
        If df_meta is empty, no records match filters, or unsupported mode.
    KeyError
        If required columns are missing from df_meta.
    """
    cfg = plot_config or {}
    hue = str(cfg.get("hue", "tool"))
    norm_mode = str(cfg.get("normalization_mode", "die_total_flux")).lower()
    check_meta(df_meta, {"time", "spectrum_index", hue})
    if norm_mode not in ("die_total_flux", "spectrum_area"):
        raise ValueError(
            f"Unsupported normalization_mode '{norm_mode}'. "
            "Must be 'die_total_flux' or 'spectrum_area'."
        )
    if norm_mode == "die_total_flux":
        check_meta(df_meta, {"measurement_id", "die"})
        f_map = compute_die_total_flux(df_meta, ary_intensity, ary_energy)

        def y_calc(df: pd.DataFrame) -> list[float]:
            maxes = np.max(
                ary_intensity[df["spectrum_index"].astype(int).values], axis=1
            )
            return [
                float(m)
                / max(
                    float(
                        f_map.get(
                            (str(r["measurement_id"]), int(r["die"])), 1.0
                        )
                    ),
                    1e-4,
                )
                for m, (_, r) in zip(maxes, df.iterrows())
            ]

        d_lbl = "Max Intensity / Die Total Integrated Area (1/eV)"
    else:

        def y_calc(df: pd.DataFrame) -> np.ndarray:
            idx = df["spectrum_index"].astype(int).values
            areas = [
                max(
                    float(
                        integrate_spectral_flux(ary_intensity[i], ary_energy[i])
                    ),
                    1e-4,
                )
                if ary_energy is not None
                else max(float(np.sum(ary_intensity[i])), 1e-4)
                for i in idx
            ]
            return np.max(ary_intensity[idx], axis=1) / np.array(areas)

        d_lbl = "Max Intensity / Spectrum Integrated Area (1/eV)"

    return _render_intensity_time_series(
        df_meta,
        y_calc,
        cfg,
        f"Normalized Maximum Intensity vs. Time (hue={hue})",
        d_lbl,
    )


def _aggregate_flux_and_intensity(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, str | None]:
    """Filter region and aggregate die-level flux and mean intensity."""
    t_reg = cfg.get("region")
    work_df = df_meta.copy()
    if t_reg is not None:
        if "region" not in df_meta.columns:
            raise KeyError(
                "df_meta must contain 'region' column when region is specified."
            )
        work_df = work_df[work_df["region"] == t_reg]
        if work_df.empty:
            raise ValueError(f"No spectra match region='{t_reg}' in df_meta.")

    die_groups = cfg.get(
        "die_groups",
        {"center": [0], "donut": [5, 6, 7, 8], "edge": [1, 2, 3, 4]},
    )
    die_to_group = {
        k: group
        for group, d_list in die_groups.items()
        for d in d_list
        for k in (d, int(d) if str(d).isdigit() else d, str(d))
    }
    # Compute integrated flux and mean intensity grouped by die/measurement.
    idx = work_df["spectrum_index"].astype(int).values
    work_df["time"] = pd.to_datetime(work_df["time"])
    work_df["total_flux"] = integrate_spectral_flux(
        ary_intensity[idx], ary_energy[idx], axis=-1
    )
    work_df["_int_sum"] = np.sum(ary_intensity[idx], axis=1)
    agg = work_df.groupby(
        ["measurement_id", "die", "tool", "time"], as_index=False
    ).agg({"total_flux": "sum", "_int_sum": "sum", "spectrum_index": "count"})
    agg["avg_intensity"] = agg["_int_sum"] / (
        agg["spectrum_index"] * ary_intensity.shape[1]
    )
    agg["die_group"] = agg["die"].map(lambda d: die_to_group.get(d, "donut"))
    return agg, t_reg


def _infer_paired_tools(
    df_meta: pd.DataFrame, u_tools: list[Any], cfg: dict[str, Any]
) -> tuple[Any, Any]:
    """Infer source and target tool names from config, metadata, or list."""
    paired = (
        df_meta.dropna(subset=["target_tool"])
        if "target_tool" in df_meta
        else pd.DataFrame()
    )
    fallback_src = (
        paired["tool"].iloc[0]
        if not paired.empty
        else (u_tools[0] if u_tools else None)
    )
    fallback_tgt = (
        paired["target_tool"].iloc[0]
        if not paired.empty
        else (u_tools[1] if len(u_tools) > 1 else None)
    )
    return (
        cfg.get("source_tool") or fallback_src,
        cfg.get("target_tool") or fallback_tgt,
    )


def _resolve_tool_die_shades(
    df_meta: pd.DataFrame, u_tools: list[Any], cfg: dict[str, Any]
) -> dict[Any, dict[str, str]]:
    """Derive 3-tier center/donut/edge color palettes per tool."""
    s_tool, t_tool = _infer_paired_tools(df_meta, u_tools, cfg)
    custom_colors = cfg.get("tool_base_colors") or {}
    palette = {
        **dict(
            zip(u_tools, ["tab:blue", "tab:green", "tab:purple", "tab:orange"])
        ),
        **custom_colors,
    }
    for tool, color in ((s_tool, "black"), (t_tool, "red")):
        if tool and tool not in custom_colors:
            palette[tool] = color
    return {t: _derive_tool_die_shades(palette[t]) for t in u_tools}


def _plot_flux_intensity_traces(
    panels: list[tuple[plt.Axes, str]],
    agg: pd.DataFrame,
    u_tools: list[Any],
    tool_shades: dict[Any, dict[str, str]],
    conn: bool,
) -> None:
    """Plot scatter points and optional connecting lines for each tool group."""
    styles = {
        "center": (50.0, 0.95, 3, "-", 1.4),
        "donut": (38.0, 0.85, 2, "--", 1.0),
        "edge": (32.0, 0.75, 2, ":", 1.0),
    }
    for tool in u_tools:
        t_df = agg[agg["tool"] == tool]
        shades = tool_shades[tool]
        for group in ("edge", "donut", "center"):
            sub = t_df[t_df["die_group"] == group]
            if sub.empty:
                continue
            size, alpha, zorder, _, _ = styles[group]
            for ax, col in panels:
                ax.scatter(
                    sub["time"],
                    sub[col],
                    color=shades[group],
                    s=size,
                    alpha=alpha,
                    zorder=zorder,
                )
        if not conn:
            continue
        _connect_die_group_lines(panels, t_df, shades, styles)


def _connect_die_group_lines(
    panels: list[tuple[plt.Axes, str]],
    t_df: pd.DataFrame,
    shades: dict[str, str],
    styles: dict[str, tuple[float, float, int, str, float]],
) -> None:
    """Connect chronological observations per die within a single tool."""
    for _, d_sub in t_df.groupby("die"):
        d_sub = d_sub.sort_values("time")
        if len(d_sub) < 2:
            continue
        group = d_sub["die_group"].iloc[0]
        _, _, _, ls, lw = styles.get(group, (0, 0, 0, "-", 1.0))
        for ax, col in panels:
            ax.plot(
                d_sub["time"],
                d_sub[col],
                color=shades.get(group, "#777777"),
                ls=ls,
                lw=lw,
                alpha=0.65,
                zorder=1,
            )


def _finalize_flux_intensity_panels(
    fig: plt.Figure,
    ax_flux: plt.Axes,
    ax_int: plt.Axes,
    u_tools: list[Any],
    tool_shades: dict[Any, dict[str, str]],
    t_reg: str | None,
    cfg: dict[str, Any],
) -> None:
    """Attach legend, panel labels, and finish flux/intensity timeline."""
    # Build 3-tier die-group legend handles and format both panels.
    labels = {
        "center": "Center (Die 0)",
        "donut": "Donut (Dies 5-8)",
        "edge": "Edge (Dies 1-4)",
    }
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=tool_shades[t][g],
            markeredgecolor=tool_shades[t][g],
            markersize=7 if g == "center" else 5.5,
            label=f"{t} - {labels[g]}",
        )
        for t in u_tools
        for g in ("center", "donut", "edge")
    ]
    r_tag = f" [{t_reg}]" if t_reg is not None else " [All Regions]"
    for ax, lbl, key in (
        (ax_flux, "Total Flux", "title_flux"),
        (ax_int, "Averaged Intensity", "title_intensity"),
    ):
        unit = "counts · eV" if "Flux" in lbl else "counts"
        _finalize_plot(
            ax,
            title=cfg.get(key, f"{lbl} vs. Time{r_tag}"),
            ylabel=f"{lbl}{r_tag} ({unit})",
            invert_x=False,
            grid_alpha=0.5,
        )
    ax_flux.legend(
        handles=handles,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0.0,
        fontsize=8.5,
        framealpha=0.9,
    )
    ax_int.set_xlabel("Measurement Time")
    plt.setp(ax_int.get_xticklabels(), rotation=25, ha="right")
    finish_fig(
        fig,
        cfg,
        cfg.get(
            "title",
            f"Measurement Total Flux and Averaged Intensity Timeline{r_tag}",
        ),
    )


def plot_flux_and_averaged_intensity_vs_time(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Plot total flux and averaged intensity vs. measurement time.

    Upper panel shows total flux and lower panel shows averaged intensity.
    Displays all wafer dies on the timeline with 3-tier shading (dark for
    center, medium for donut, light for edge) per tool, setting the source
    tool base color to black and target tool to red by default.

    Parameters
    ----------
    ary_intensity : np.ndarray
        2D array of measured spectral intensities, shape (N_spectra, N_points).
    ary_energy : np.ndarray
        2D array of binding energies, shape (N_spectra, N_points). Mandatory
        for trapezoidal numerical integration.
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'spectrum_index', 'measurement_id',
        'die', 'tool', and 'time'.
    plot_config : dict[str, Any] | None, optional
        Dictionary bundling options:
        - 'source_tool' (str | None): Source tool name (base color: black).
        - 'target_tool' (str | None): Target tool name (base color: red).
        - 'region' (str | None): Target spectral region to filter.
        - 'connect_lines' (bool): Connect chronological points
          per tool and die group (default False).
        - 'die_groups' (dict[str, list[int]] | None): Mapping of 'center',
          'donut', 'edge' to die indices (default: center: [0], donut: [5-8],
          edge: [1-4]).
        - 'tool_base_colors' (dict[str, str] | None): Custom base colors.
        - 'title' (str | None): Custom supertitle for the figure.
        - 'title_flux' (str | None): Custom title for upper panel.
        - 'title_intensity' (str | None): Custom title for lower panel.
        - 'figsize' (tuple[float, float]): Figure dimensions (default (10, 7)).
        - 'axes' (tuple[plt.Axes, plt.Axes] | None): Existing pair of Axes.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]
        The matplotlib Figure and tuple of (ax_flux, ax_intensity).

    Raises
    ------
    ValueError
        If ary_energy is None or shapes mismatch, or if df_meta is empty or
        filters match no data.
    KeyError
        If required metadata columns are missing.
    """
    if (
        ary_energy is None
        or ary_intensity.ndim != 2
        or ary_energy.ndim != 2
        or ary_intensity.shape != ary_energy.shape
    ):
        raise ValueError(
            "ary_intensity and ary_energy must both be 2D arrays with identical matching shapes."
        )
    check_meta(
        df_meta, {"spectrum_index", "measurement_id", "die", "tool", "time"}
    )

    # Aggregate die flux and render both shaded timeline panels.
    cfg = plot_config or {}
    agg, t_reg = _aggregate_flux_and_intensity(
        ary_intensity, ary_energy, df_meta, cfg
    )
    u_tools = list(pd.Series(agg["tool"].dropna().unique()))
    tool_shades = _resolve_tool_die_shades(df_meta, u_tools, cfg)
    fig, (ax_flux, ax_int) = _prepare_canvas(
        cfg.get("axes"), cfg.get("figsize", (10, 7)), 2, 1, sharex=True
    )
    _plot_flux_intensity_traces(
        [(ax_flux, "total_flux"), (ax_int, "avg_intensity")],
        agg,
        u_tools,
        tool_shades,
        bool(cfg.get("connect_lines", False)),
    )
    _finalize_flux_intensity_panels(
        fig, ax_flux, ax_int, u_tools, tool_shades, t_reg, cfg
    )
    return fig, (ax_flux, ax_int)


def _matches_gp_filter(value: Any, filter_value: Any) -> bool:
    """Return True when value satisfies an optional GP group filter."""
    if not filter_value or str(filter_value).lower() == "all":
        return True
    return value == filter_value


def _group_gp_result_keys(
    datasets: dict[Any, Any], cfg: dict[str, Any]
) -> dict[tuple[str | None, str | None], list[Any]]:
    """Group GP bundle dataset keys by (material, recipe) applying filters."""
    plot_sec = cfg.get("plot") if isinstance(cfg.get("plot"), dict) else {}
    mat_filter = plot_sec.get("material", cfg.get("material"))
    rcp_filter = plot_sec.get("recipe", cfg.get("recipe"))

    grouped: dict[tuple[str | None, str | None], list[Any]] = {}
    for key in datasets:
        if isinstance(key, tuple) and len(key) == 3:
            _, mat_v, rcp_v = key
            if not (
                _matches_gp_filter(mat_v, mat_filter)
                and _matches_gp_filter(rcp_v, rcp_filter)
            ):
                continue
            grouped.setdefault((mat_v, rcp_v), []).append(key)
        else:
            grouped.setdefault((None, None), []).append(key)
    return grouped


def _resolve_gp_timeline_data(
    gp_result: GPFluxResult, plot_die: int
) -> dict[Any, dict[str, Any] | None]:
    """Return cached GP timeline arrays or compute them via gp_flux_analysis."""
    die_cache = gp_result.plot_data.get(int(plot_die)) or {}
    cached = die_cache.get("timeline")
    if isinstance(cached, dict) and all(
        key in cached for key in gp_result.datasets
    ):
        return cached
    from models.gp_flux_analysis import compute_gp_die_flux_timeline_data

    return compute_gp_die_flux_timeline_data(gp_result, plot_die=int(plot_die))


def _scatter_gp_split_observations(
    ax: plt.Axes,
    d_sub: pd.DataFrame,
    target_col: str,
    pts_pred: np.ndarray,
    split_colors: dict[str, str],
) -> None:
    """Scatter split-colored points and annotate relative error."""
    times = d_sub["time_days"].to_numpy()
    values = d_sub[target_col].to_numpy()
    for split_name, color in split_colors.items():
        mask = (d_sub["split"] == split_name).to_numpy()
        if np.any(mask):
            ax.scatter(
                times[mask],
                values[mask],
                color=color,
                s=55,
                edgecolors="black",
                linewidth=0.8,
                label=f"{split_name.capitalize()} Data",
                zorder=4,
            )
    for t_val, y_val, y_pred in zip(times, values, pts_pred):
        pct_err = ((y_pred - y_val) / max(y_val, 1e-8)) * 100.0
        ax.annotate(
            f"{pct_err:+.1f}%",
            (t_val, y_val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7.5,
            fontweight="bold",
            color="#222222",
            zorder=5,
        )


def _render_gp_timeline_panel(
    ax: plt.Axes,
    key: Any,
    ds: dict[str, Any],
    timeline_entry: dict[str, Any] | None,
    panel_cfg: dict[str, Any],
) -> None:
    """Render one tool panel of the GP die-flux prediction timeline."""
    plot_die = int(panel_cfg["plot_die"])
    label = f"Tool {_format_gp_group_label(key)}"
    d_sub = ds["die_df"][ds["die_df"]["die_idx"] == plot_die].sort_values(
        "time_days"
    )
    if d_sub.empty or timeline_entry is None:
        ax.set_title(f"{label} (Die {plot_die} - No Data)")
        return

    # Plot posterior mean curve, 95% band, and split-colored observations.
    grid_t = timeline_entry["grid_t"]
    ax.plot(
        grid_t,
        timeline_entry["pred_mean"],
        color="black",
        linestyle="-",
        linewidth=1.6,
        label="GP Mean Prediction",
        zorder=2,
    )
    ax.fill_between(
        grid_t,
        timeline_entry["pred_lower"],
        timeline_entry["pred_upper"],
        color="gray",
        alpha=0.25,
        label="95% Confidence (±2σ)",
        zorder=1,
    )
    _scatter_gp_split_observations(
        ax,
        d_sub,
        ds["target_column"],
        timeline_entry["pts_pred"],
        panel_cfg["split_colors"],
    )
    ax.set_title(f"{label} (Die {plot_die})", fontsize=11, fontweight="bold")
    ax.set_xlabel(f"Elapsed Time from {panel_cfg['ref_date']} (days)", fontsize=9.5)
    ax.set_ylabel("Total Die Flux (counts · eV)", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.9)


def _resolve_gp_timeline_layout(
    datasets: dict[Any, Any], grouped_keys: dict[Any, list[Any]]
) -> tuple[int, int]:
    """Validate GP timeline group counts and return (n_rows, n_cols)."""
    if not grouped_keys:
        raise ValueError("No GP die-flux datasets match the requested filter.")
    n_rows = len(grouped_keys)
    max_cols = max(len(v) for v in grouped_keys.values())
    has_tuple_keys = any(isinstance(k, tuple) for k in datasets)
    if n_rows == 1 and max_cols < 2 and not has_tuple_keys:
        raise ValueError(
            f"Expected at least 2 tools in gp_result, got {max_cols}."
        )
    return n_rows, max(2, max_cols)


def _build_gp_timeline_panel_cfg(
    cfg: dict[str, Any], plot_die: int
) -> dict[str, Any]:
    """Build panel display config with default split colors."""
    return {
        "plot_die": plot_die,
        "ref_date": cfg.get("reference_date", "2026-01-01"),
        "split_colors": {
            "train": "tab:blue",
            "val": "tab:orange",
            "test": "limegreen",
            **(cfg.get("split_colors") or {}),
        },
    }


def plot_gp_die_flux_timeline(
    gp_result: GPFluxResult,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot GP die-flux prediction timeline panels per (material, recipe)."""
    if not isinstance(gp_result, GPFluxResult):
        raise TypeError(
            "plot_gp_die_flux_timeline requires a GPFluxResult instance, "
            f"got {type(gp_result).__name__}."
        )

    base_cfg = gp_result.config or {}
    cfg = {**base_cfg, **(plot_config or {})}
    plot_die = _resolve_gp_plot_die(base_cfg, plot_config)
    datasets = gp_result.datasets
    # Group bundle keys, resolve cached timeline data, and render panels.
    grouped_keys = _group_gp_result_keys(datasets, cfg)
    n_rows, n_cols = _resolve_gp_timeline_layout(datasets, grouped_keys)
    timeline_data = _resolve_gp_timeline_data(gp_result, plot_die)

    fig, axes_grid = plt.subplots(
        n_rows,
        n_cols,
        figsize=cfg.get("figsize", (7.0 * n_cols, 5.0 * n_rows)),
        squeeze=False,
    )
    panel_cfg = _build_gp_timeline_panel_cfg(cfg, plot_die)
    for row_idx, keys in enumerate(grouped_keys.values()):
        for col_idx in range(n_cols):
            ax = axes_grid[row_idx, col_idx]
            if col_idx >= len(keys):
                ax.set_visible(False)
                continue
            key = keys[col_idx]
            _render_gp_timeline_panel(
                ax, key, datasets[key], timeline_data.get(key), panel_cfg
            )

    fig_title = cfg.get(
        "title",
        f"Gaussian Process Die {plot_die} Total Flux Prediction Timeline",
    )
    finish_fig(fig, cfg, fig_title)
    if n_rows == 1 and n_cols == 2:
        return fig, (axes_grid[0, 0], axes_grid[0, 1])
    return fig, axes_grid
