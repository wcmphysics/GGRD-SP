"""Intensity and die-flux time-series plotting module for GGRD-SP."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utility.flux_and_intensity import (
    compute_die_total_flux,
    integrate_spectral_flux,
)
from visualization.common import (
    check_meta,
    derive_tool_die_shades,
    finalize_plot,
    finish_fig,
    prepare_canvas,
)

__all__ = [
    "plot_flux_and_averaged_intensity_vs_time",
    "plot_max_intensity_vs_time",
    "plot_normalized_max_intensity_vs_time",
]


def _apply_metadata_filters(
    df_meta: pd.DataFrame, comb: dict[str, Any]
) -> pd.DataFrame:
    """Validate and apply metadata equality filters, matching int/str dies."""
    df = df_meta.copy()
    for key, val in comb.items():
        if key not in df.columns:
            raise KeyError(
                f"Filter key '{key}' not found in df_meta columns: "
                f"{list(df.columns)}"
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
            f"No spectra match filters (region={t_reg!r}, die={t_die!r}, "
            f"filters={comb})."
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
    df, t_reg, t_die, filts = _filter_intensity_time_df(df_meta, cfg)
    df["time"] = pd.to_datetime(df["time"])
    df["_y"] = y_calc(df)
    p_hue, h_order = _resolve_intensity_hue(df, str(cfg.get("hue", "tool")))
    fig, ax = prepare_canvas(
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
    finalize_plot(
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
    """Plot maximum intensity over measurement time."""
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


def _compute_die_flux_series(
    df: pd.DataFrame,
    df_meta: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray | None,
) -> list[float]:
    """Compute max/die_total_flux reusing Stage 5 metadata when present."""
    maxes = np.max(
        ary_intensity[df["spectrum_index"].astype(int).values], axis=1
    )
    if "total_flux_single_die" in df.columns and df["total_flux_single_die"].notna().all():
        fluxes = df["total_flux_single_die"].astype(float).to_numpy()
        return [
            float(m) / max(float(f), 1e-4) for m, f in zip(maxes, fluxes)
        ]
    f_map = compute_die_total_flux(df_meta, ary_intensity, ary_energy)
    return [
        float(m)
        / max(float(f_map.get((str(r["measurement_id"]), int(r["die"])), 1.0)), 1e-4)
        for m, (_, r) in zip(maxes, df.iterrows())
    ]


def _compute_spectrum_area_series(
    df: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray | None,
) -> np.ndarray:
    """Compute max intensity divided by each spectrum's integrated area."""
    idx = df["spectrum_index"].astype(int).values
    areas = [
        max(float(integrate_spectral_flux(ary_intensity[i], ary_energy[i])), 1e-4)
        if ary_energy is not None
        else max(float(np.sum(ary_intensity[i])), 1e-4)
        for i in idx
    ]
    return np.max(ary_intensity[idx], axis=1) / np.array(areas)


def plot_normalized_max_intensity_vs_time(
    ary_intensity: np.ndarray,
    df_meta: pd.DataFrame,
    ary_energy: np.ndarray | None = None,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot normalized maximum intensity over measurement time."""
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
        y_calc = lambda df: _compute_die_flux_series(
            df, df_meta, ary_intensity, ary_energy
        )
        d_lbl = "Max Intensity / Die Total Integrated Area (1/eV)"
    else:
        y_calc = lambda df: _compute_spectrum_area_series(
            df, ary_intensity, ary_energy
        )
        d_lbl = "Max Intensity / Spectrum Integrated Area (1/eV)"
    return _render_intensity_time_series(
        df_meta,
        y_calc,
        cfg,
        f"Normalized Maximum Intensity vs. Time (hue={hue})",
        d_lbl,
    )


def _build_die_group_map(cfg: dict[str, Any]) -> dict[Any, str]:
    """Build die-index to center/donut/edge group lookup mapping."""
    die_groups = cfg.get(
        "die_groups",
        {"center": [0], "donut": [5, 6, 7, 8], "edge": [1, 2, 3, 4]},
    )
    return {
        k: group
        for group, d_list in die_groups.items()
        for d in d_list
        for k in (d, int(d) if str(d).isdigit() else d, str(d))
    }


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

    die_to_group = _build_die_group_map(cfg)
    work_df["time"] = pd.to_datetime(work_df["time"])

    # Reuse Stage 5 die-level metrics when complete and un-filtered by region.
    has_stage5_cols = (
        t_reg is None
        and {"total_flux_single_die", "mean_intensity_single_die"}.issubset(
            work_df.columns
        )
        and work_df["total_flux_single_die"].notna().all()
        and work_df["mean_intensity_single_die"].notna().all()
    )
    if has_stage5_cols:
        agg = (
            work_df.groupby(
                ["measurement_id", "die", "tool", "time"], as_index=False
            )
            .agg(
                total_flux=("total_flux_single_die", "first"),
                avg_intensity=("mean_intensity_single_die", "first"),
            )
        )
    else:
        idx = work_df["spectrum_index"].astype(int).values
        work_df["total_flux"] = integrate_spectral_flux(
            ary_intensity[idx], ary_energy[idx], axis=-1
        )
        work_df["_int_sum"] = np.sum(ary_intensity[idx], axis=1)
        agg = work_df.groupby(
            ["measurement_id", "die", "tool", "time"], as_index=False
        ).agg(
            {"total_flux": "sum", "_int_sum": "sum", "spectrum_index": "count"}
        )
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
    return {t: derive_tool_die_shades(palette[t]) for t in u_tools}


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
        if conn:
            _connect_die_group_lines(panels, t_df, shades, styles)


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
        finalize_plot(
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
    """Plot total flux and averaged intensity vs. measurement time."""
    if (
        ary_energy is None
        or ary_intensity.ndim != 2
        or ary_energy.ndim != 2
        or ary_intensity.shape != ary_energy.shape
    ):
        raise ValueError(
            "ary_intensity and ary_energy must be 2D arrays with matching "
            "shapes."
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
    fig, (ax_flux, ax_int) = prepare_canvas(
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
