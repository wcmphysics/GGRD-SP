"""Spectral plotting module for regional spectra, tool overlays, and patches."""

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utility.patching import calculate_window_points, extract_sliding_windows
from visualization.common import (
    _check_meta,
    _finalize_plot,
    _finish_fig,
    _prepare_canvas,
)

__all__ = [
    "plot_regional_spectra",
    "plot_tool_comparison",
    "plot_sliding_window_slices",
]


def _filter_regional_spectra_df(
    df_meta: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Filter df_meta by plot_config['filters'] or first measurement session."""
    if df_meta.empty:
        raise ValueError("df_meta cannot be empty")
    df = df_meta.copy()
    filters = cfg.get("filters") or {}
    for key, val in filters.items():
        if key not in df.columns:
            raise KeyError(
                f"Filter key '{key}' not found in df_meta columns: {list(df.columns)}"
            )
        df = df[df[key] == val]
    if not filters:
        df = df[df["measurement_id"] == df["measurement_id"].iloc[0]]
    if df.empty:
        raise ValueError(f"No spectra match specified filters: {filters}")
    return df


def plot_regional_spectra(
    ary_energy: np.ndarray,
    ary_intensity: np.ndarray,
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot regional spectra filtered by metadata attributes.

    Parameters
    ----------
    ary_energy : np.ndarray
        2D array of binding energies, shape (N_total, N_points).
    ary_intensity : np.ndarray
        2D array of intensities, shape (N_total, N_points).
    df_meta : pd.DataFrame
        Metadata DataFrame containing spectrum details and 'spectrum_index'.
    plot_config : dict[str, Any] | None, optional
        Dictionary bundling plotting options:
        - 'filters' (dict[str, Any] | None): Key-value pairs to filter metadata
          (e.g., {'tool': 'J4', 'region': 'Al2p'}). If None, filters to the
          first available measurement session.
        - 'max_spectra' (int): Maximum spectra to display simultaneously
          (default 10).
        - 'invert_x' (bool): Invert x-axis per standard XPS convention
          (default True).
        - 'title' (str | None): Custom plot title.
        - 'ax' (plt.Axes | None): Matplotlib Axes to draw on.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The matplotlib Figure and Axes objects.

    Raises
    ------
    KeyError
        If filter key is not found in df_meta columns.
    ValueError
        If df_meta is empty or no spectra match specified filters.
    """
    cfg = plot_config or {}
    df = _filter_regional_spectra_df(df_meta, cfg).iloc[
        : cfg.get("max_spectra", 10)
    ]
    fig, ax = _prepare_canvas(cfg.get("ax"), figsize=(8, 5))
    for _, row in df.iterrows():
        lbl = (
            f"{row.get('tool', 'Tool')} | {row.get('region', 'Region')} | "
            f"Die {row.get('die', '-')} | {row.get('measurement_id', '')}"
        )
        idx = int(row["spectrum_index"])
        ax.plot(ary_energy[idx], ary_intensity[idx], label=lbl)
    if len(df) <= 15:
        ax.legend(loc="best", fontsize="small")
    t_str = (
        f"XPS Spectra - Region: {', '.join(map(str, df['region'].unique()))} | "
        f"Tool: {', '.join(map(str, df['tool'].unique()))}"
    )
    _finalize_plot(
        ax,
        cfg,
        fig=fig,
        title=cfg.get("title") or t_str,
        xlabel="Binding Energy (eV)",
        ylabel="Intensity (counts / a.u.)",
        invert_x=cfg.get("invert_x", True),
    )
    return fig, ax


def plot_tool_comparison(
    ary_energy: np.ndarray,
    ary_intensity: np.ndarray,
    df_meta: pd.DataFrame,
    compare_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot an overlay comparison of spectra between two tools.

    Parameters
    ----------
    ary_energy : np.ndarray
        2D array of binding energies.
    ary_intensity : np.ndarray
        2D array of intensities.
    df_meta : pd.DataFrame
        Metadata DataFrame.
    compare_config : dict[str, Any] | None, optional
        Dictionary bundling comparison options:
        - 'region' (str): Target spectral region (default 'Al2p').
        - 'die' (int): Target die index (default 0).
        - 'tools' (list[str] | tuple[str, ...]): Tools to compare
          (default ('J4', 'J5')).
        - 'invert_x' (bool): Whether to invert x-axis per XPS convention
          (default True).
        - 'ax' (plt.Axes | None): Existing matplotlib Axes.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[plt.Figure, plt.Axes]
        The matplotlib Figure and Axes objects.

    Raises
    ------
    KeyError
        If required metadata columns are missing.
    ValueError
        If df_meta is empty, fewer than 2 tools given, or no spectra match.
    """
    _check_meta(df_meta, {"region", "die", "tool", "spectrum_index"})
    from utility.config_schema import GlobalConfig

    global_defaults = GlobalConfig()
    cfg = compare_config or {}
    region = cfg.get("region", global_defaults.example_region)
    die = int(cfg.get("die", 0))
    tools = list(
        cfg.get(
            "tools",
            (global_defaults.source_tool, global_defaults.target_tool),
        )
    )
    if len(tools) < 2:
        raise ValueError(
            f"At least 2 tools required for comparison, got {len(tools)}: {tools}"
        )
    sub = df_meta[(df_meta["region"] == region) & (df_meta["die"] == die)]
    fig, ax = _prepare_canvas(cfg.get("ax"), figsize=(8, 5))
    plotted = 0
    for t in tools:
        if not (t_sub := sub[sub["tool"] == t]).empty:
            idx = int(t_sub.iloc[0]["spectrum_index"])
            m_id = t_sub.iloc[0].get("measurement_id", "")
            ax.plot(
                ary_energy[idx],
                ary_intensity[idx],
                label=f"Tool: {t} ({m_id})",
            )
            plotted += 1
    if plotted == 0:
        raise ValueError(
            f"No spectra found for tools {tools} at region='{region}', die={die}"
        )
    ax.legend(loc="best", fontsize="small")
    _finalize_plot(
        ax,
        cfg,
        fig=fig,
        title=cfg.get("title") or f"Tool Comparison - Region: {region} | Die: {die}",
        xlabel="Binding Energy (eV)",
        ylabel="Intensity (counts / a.u.)",
        invert_x=cfg.get("invert_x", True),
    )
    return fig, ax


def _prepare_sliding_window_inputs(
    spectrum: np.ndarray,
    energy: np.ndarray | None,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, str, int, int]:
    """Validate 1D spectrum/energy and resolve window size and stride."""
    s1d = np.asarray(spectrum).ravel()
    if len(s1d) == 0:
        raise ValueError("Cannot plot sliding window slices for an empty spectrum.")
    if energy is None:
        w_size = int(cfg.get("window_size", 15))
        s_step = int(cfg.get("stride", max(1, 15 // 2)))
        return s1d, None, np.arange(len(s1d)), "Data Point Index", w_size, s_step
    e1d = np.asarray(energy).ravel()
    if len(e1d) != len(s1d):
        raise ValueError(
            f"Length mismatch: spectrum has {len(s1d)} points "
            f"but energy has {len(e1d)} points."
        )
    w_size, s_step = calculate_window_points(e1d, config=cfg)
    return s1d, e1d, e1d, "Binding Energy (eV)", w_size, s_step


def _draw_single_patch_slice(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    x_w: np.ndarray,
    y_w: np.ndarray,
    style: dict[str, Any],
) -> None:
    """Draw one patch span on ax_top and its waveform on ax_bot."""
    is_anch = bool(style["is_anch"])
    color = style["color"]
    ls = "--" if is_anch else "-"
    ax_top.axvspan(
        min(x_w[0], x_w[-1]),
        max(x_w[0], x_w[-1]),
        facecolor=color,
        alpha=0.25 if is_anch else 0.15,
        ls=ls,
        edgecolor=color if is_anch else "none",
    )
    ax_bot.plot(
        x_w,
        y_w,
        color=color,
        lw=2.0 if is_anch else 1.8,
        ls=ls,
        marker=".",
        markersize=3,
        alpha=0.9 if is_anch else 0.85,
        label=style["label"],
    )


def _draw_sliding_window_patches(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    x_vals: np.ndarray,
    windows: Any,
    starts: list[int],
    w_size: int,
    has_anch: bool,
    offset: float,
) -> None:
    """Overlay patch spans on ax_top and draw individual slices on ax_bot."""
    n_win = len(windows)
    cmap = plt.get_cmap("tab10" if n_win <= 10 else "plasma")
    for idx, (win, s_idx) in enumerate(zip(windows, starts)):
        color = cmap(idx % 10 if n_win <= 10 else (idx / max(1, n_win - 1)))
        is_anch = has_anch and (idx == n_win - 1)
        tag = "anchored" if is_anch else f"pts {s_idx}:{s_idx + w_size}"
        label = f"Patch {idx + 1} ({tag})" if (n_win <= 8 or is_anch) else None
        _draw_single_patch_slice(
            ax_top,
            ax_bot,
            x_vals[s_idx : s_idx + w_size],
            win + (idx * offset),
            {"color": color, "is_anch": is_anch, "label": label},
        )


def _finalize_sliding_window_axes(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    cfg: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Apply titles, legends, labels, and optional x-axis inversion."""
    # Format titles, legends, and optional XPS x-axis inversion.
    reg_tag = f"({summary['region']}) " if summary["region"] else ""
    e1d = summary["e1d"]
    de_str = rf", $\Delta E$={abs(e1d[-1] - e1d[0]):.2f} eV" if e1d is not None else ""
    _finalize_plot(
        ax_top,
        title=f"Original Spectrum {reg_tag}[N={summary['n_pts']} pts{de_str}]",
        ylabel="Intensity (counts / a.u.)",
        invert_x=False,
        grid_alpha=0.5,
    )
    ax_top.legend(loc="upper right", framealpha=0.9)
    anch_tag = " [Right-Edge Anchored]" if summary["has_anch"] else ""
    t_bot = (
        f"Extracted Sliding Windows (W={summary['w_size']} pts, "
        f"S={summary['s_step']} pts, Total Patches={summary['n_win']}{anch_tag})"
    )
    wf_tag = " (Waterfall Offset)" if cfg.get("offset_patches", False) else ""
    _finalize_plot(
        ax_bot,
        title=t_bot,
        xlabel=summary["x_lbl"],
        ylabel=f"Patch Intensity{wf_tag}",
        invert_x=False,
        grid_alpha=0.5,
    )
    if summary["n_win"] <= 8 or summary["has_anch"]:
        ax_bot.legend(loc="upper right", fontsize=8, framealpha=0.9)
    if cfg.get("invert_x", e1d is not None):
        for ax in (ax_top, ax_bot):
            if not ax.xaxis_inverted():
                ax.invert_xaxis()


def plot_sliding_window_slices(
    spectrum: np.ndarray,
    energy: np.ndarray | None = None,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """Visualize 1D spectrum alongside extracted sliding window slices.

    Parameters
    ----------
    spectrum : np.ndarray
        1D array of spectral intensity values, shape (N_points,).
    energy : np.ndarray | None, optional
        1D array of binding energies in eV matching spectrum length.
    plot_config : dict[str, Any] | None, optional
        Dictionary bundling options:
        - 'window_size' (int | float): Window width in pts or eV (default 2.0 eV
          or 15 pts).
        - 'stride' (int | float): Stride step in pts or eV (default 1.0 eV
          or 7 pts).
        - 'region' (str | None): Spectral region name.
        - 'offset_patches' (bool): Stagger slices vertically (default False).
        - 'invert_x' (bool): Invert x-axis per standard XPS convention.
        - 'title' (str | None): Custom figure supertitle.
        - 'axes' (tuple[plt.Axes, plt.Axes] | None): Pair of Axes.
        - 'show' (bool): Whether to invoke plt.show() (default False).

    Returns
    -------
    tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]
        Figure and tuple of (ax_spectrum, ax_patches).

    Raises
    ------
    ValueError
        If spectrum is empty, or if energy length does not match spectrum.
    """
    cfg = plot_config or {}
    s1d, e1d, x_vals, x_lbl, w_size, s_step = _prepare_sliding_window_inputs(
        spectrum, energy, cfg
    )
    # Extract sliding windows and render top span/bottom slice panels.
    windows, starts = extract_sliding_windows(
        s1d, window_size=w_size, stride=s_step
    )
    n_win = len(windows)
    has_anch = (
        ((len(s1d) - w_size) % s_step != 0)
        and n_win > 1
        and starts[-1] == len(s1d) - w_size
    )
    fig, (ax_top, ax_bot) = _prepare_canvas(
        cfg.get("axes"),
        (10, 7),
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.2]},
    )
    ax_top.plot(
        x_vals, s1d, color="#1a252f", lw=2.2, label="Original Spectrum", zorder=3
    )
    offset = (
        (float(np.ptp(s1d) or 1.0) * 0.15)
        if cfg.get("offset_patches", False)
        else 0.0
    )
    _draw_sliding_window_patches(
        ax_top, ax_bot, x_vals, windows, starts, w_size, has_anch, offset
    )
    reg = cfg.get("region")
    _finalize_sliding_window_axes(
        ax_top,
        ax_bot,
        cfg,
        {
            "region": reg,
            "e1d": e1d,
            "x_lbl": x_lbl,
            "n_pts": len(s1d),
            "w_size": w_size,
            "s_step": s_step,
            "n_win": n_win,
            "has_anch": has_anch,
        },
    )
    _finish_fig(
        fig,
        cfg,
        cfg.get(
            "title",
            f"Sliding Window Spectral Decomposition {f'({reg})' if reg else ''}",
        ),
    )
    return fig, (ax_top, ax_bot)
