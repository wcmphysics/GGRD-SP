"""Diagnostic plots for cross-tool XPS binding-energy shifts.

Provides a noise-robust sub-grid peak energy estimator and three
region-faceted diagnostic figures grouped by measurement code (``material``):
1. ``delta_e`` vs. measurement ``time``
2. ``delta_e`` vs. ``die``
3. ``target_peak_energy`` vs. ``source_peak_energy``
"""

from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from visualization.common import _check_meta, _finish_fig, _setup_subplot_grid

__all__ = [
    "estimate_peak_energy",
    "compute_paired_energy_shifts",
    "plot_energy_shift_vs_time",
    "plot_energy_shift_vs_die",
    "plot_target_vs_source_peak_energy",
    "plot_energy_shift_diagnostics",
]


def _smooth_spectrum_for_peak(
    intensity: np.ndarray,
    energy: np.ndarray,
    smooth_window_ev: float,
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing over a physical eV window."""
    n_pts = intensity.size
    if n_pts < 5 or smooth_window_ev <= 0.0:
        return intensity
    de = float(np.median(np.abs(np.diff(energy))))
    if de <= 0.0 or not np.isfinite(de):
        return intensity
    win = int(round(smooth_window_ev / de))
    if win % 2 == 0:
        win += 1
    win = max(5, min(win, n_pts if n_pts % 2 == 1 else n_pts - 1))
    if win < 5:
        return intensity
    return savgol_filter(intensity, window_length=win, polyorder=2, mode="interp")


def _contiguous_peak_slice(mask: np.ndarray, peak_idx: int) -> slice:
    """Return contiguous True slice around peak_idx in a boolean mask."""
    left = peak_idx
    while left > 0 and mask[left - 1]:
        left -= 1
    right = peak_idx + 1
    n_pts = mask.size
    while right < n_pts and mask[right]:
        right += 1
    return slice(left, right)


def estimate_peak_energy(
    intensity: np.ndarray,
    energy: np.ndarray,
    *,
    smooth_window_ev: float = 0.8,
    top_fraction: float = 0.85,
) -> float:
    """Estimate sub-grid peak binding energy stably under shot noise.

    Smooths the spectrum with a quadratic Savitzky-Golay filter over
    ``smooth_window_ev``, locates the maximum, and computes an
    intensity-weighted centroid over the contiguous peak top above
    ``top_fraction`` of the peak prominence.
    """
    y = np.asarray(intensity, dtype=np.float64)
    e = np.asarray(energy, dtype=np.float64)
    if y.ndim != 1 or e.ndim != 1 or y.size != e.size or y.size == 0:
        raise ValueError(
            "intensity and energy must be non-empty 1D arrays of equal length."
        )
    valid = np.isfinite(y) & np.isfinite(e)
    if not np.any(valid):
        return float("nan")
    y, e = y[valid], e[valid]

    # Sort by ascending energy so contiguous slicing and smoothing are consistent.
    if e.size > 1 and e[1] < e[0]:
        order = np.argsort(e)
        e, y = e[order], y[order]

    y_smooth = _smooth_spectrum_for_peak(y, e, smooth_window_ev)
    y_min = float(np.min(y_smooth))
    peak_idx = int(np.argmax(y_smooth))
    prominence = float(y_smooth[peak_idx] - y_min)
    if prominence <= 0.0:
        return float(e[peak_idx])

    # Compute weighted centroid over the contiguous top above top_fraction.
    thresh = y_min + float(top_fraction) * prominence
    peak_slice = _contiguous_peak_slice(y_smooth >= thresh, peak_idx)
    weights = np.maximum(y_smooth[peak_slice] - thresh, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return float(e[peak_idx])
    return float(np.sum(e[peak_slice] * weights) / w_sum)


def _extract_optional_shift_metadata(
    row: Any, columns: set[str]
) -> dict[str, Any]:
    """Extract optional trace metadata columns from a paired row."""
    extra: dict[str, Any] = {"path": getattr(row, "path", None)}
    col_mapping = (
        ("measurement_id", "measurement_id"),
        ("target_measurement_id", "target_measurement_id"),
        ("tool", "source_tool"),
        ("target_tool", "target_tool"),
        ("split", "split"),
    )
    for src_col, out_col in col_mapping:
        if src_col in columns:
            extra[out_col] = getattr(row, src_col, None)
    return extra


def compute_paired_energy_shifts(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute source/target peak energies and delta_e for paired spectra."""
    _check_meta(
        df_meta,
        {"spectrum_index", "target_spectrum_index", "region", "time", "die"},
    )
    cfg = config or {}
    smooth_ev = float(cfg.get("smooth_window_ev", 0.8))
    top_frac = float(cfg.get("top_fraction", 0.85))
    src_tool = cfg.get("source_tool")

    # Restrict to paired source rows (optionally filtered by source_tool).
    paired = df_meta[df_meta["target_spectrum_index"].notna()].copy()
    if src_tool is not None and "tool" in paired.columns:
        paired = paired[paired["tool"].astype(str) == str(src_tool)]
    if paired.empty:
        return pd.DataFrame()

    # Estimate sub-grid peak energies for each paired source/target spectrum.
    cols = set(paired.columns)
    rows: list[dict[str, Any]] = []
    for row in paired.itertuples(index=False):
        src_idx = int(row.spectrum_index)
        tgt_idx = int(row.target_spectrum_index)
        e_src = estimate_peak_energy(
            ary_intensity[src_idx],
            ary_energy[src_idx],
            smooth_window_ev=smooth_ev,
            top_fraction=top_frac,
        )
        e_tgt = estimate_peak_energy(
            ary_intensity[tgt_idx],
            ary_energy[tgt_idx],
            smooth_window_ev=smooth_ev,
            top_fraction=top_frac,
        )
        mat_val = getattr(row, "material", None)
        code = str(mat_val) if pd.notna(mat_val) and str(mat_val) else "Unknown"
        rows.append(
            {
                **_extract_optional_shift_metadata(row, cols),
                "material": code,
                "region": str(row.region),
                "time": pd.to_datetime(row.time),
                "die": int(row.die),
                "source_peak_energy": e_src,
                "target_peak_energy": e_tgt,
                "delta_e": e_tgt - e_src,
            }
        )
    return pd.DataFrame(rows)


def _code_color_map(codes: list[str]) -> dict[str, Any]:
    """Assign distinct tab10/tab20 colors to sorted measurement codes."""
    cmap = plt.get_cmap("tab10" if len(codes) <= 10 else "tab20")
    return {code: cmap(i % cmap.N) for i, code in enumerate(codes)}


def _add_shared_code_legend(
    fig: plt.Figure,
    codes: list[str],
    color_map: dict[str, Any],
) -> None:
    """Attach a single shared figure legend for measurement codes."""
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color_map[c],
            markersize=7,
            label=c,
        )
        for c in codes
    ]
    fig.legend(
        handles=handles,
        title="Measurement Code",
        loc="upper right",
        framealpha=0.9,
        fontsize=9,
    )


def _apply_delta_e_ylim_and_zero_line(
    ax: plt.Axes, delta_e: pd.Series
) -> None:
    """Scale y-axis to data range and draw y=0 only if within limits."""
    vals = delta_e.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return
    y_min, y_max = float(np.min(finite)), float(np.max(finite))
    pad = max(0.02, 0.1 * (y_max - y_min))
    y_lo, y_hi = y_min - pad, y_max + pad
    ax.set_ylim(y_lo, y_hi)
    if y_lo <= 0.0 <= y_hi:
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)


def plot_energy_shift_vs_time(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot peak energy shift (target - source) vs. time per region."""
    _check_meta(
        df_shifts, {"region", "time", "delta_e", "material"}, name="df_shifts"
    )
    cfg = plot_config or {}
    regions = sorted(df_shifts["region"].astype(str).unique())
    codes = sorted(df_shifts["material"].astype(str).unique())
    colors = _code_color_map(codes)

    fig, _, flat_axes = _setup_subplot_grid(len(regions), col_w=5.4, row_h=3.8)
    for ax, region in zip(flat_axes, regions):
        sub = df_shifts[df_shifts["region"].astype(str) == region]
        for code in codes:
            c_sub = sub[sub["material"].astype(str) == code].sort_values("time")
            if c_sub.empty:
                continue
            ax.scatter(
                c_sub["time"],
                c_sub["delta_e"],
                color=colors[code],
                s=28,
                alpha=0.8,
                edgecolors="none",
            )
        _apply_delta_e_ylim_and_zero_line(ax, sub["delta_e"])
        ax.set_title(region, fontsize=11, fontweight="bold")
        ax.set_ylabel("Delta E (eV) [target - source]")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, linestyle="--", alpha=0.4)

    _add_shared_code_legend(fig, codes, colors)
    _finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Energy Shift vs. Measurement Time"),
        tight_layout_rect=(0.0, 0.0, 0.88, 0.94),
    )
    return fig


def plot_energy_shift_vs_die(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot peak energy shift (target - source) vs. die index per region."""
    _check_meta(
        df_shifts, {"region", "die", "delta_e", "material"}, name="df_shifts"
    )
    cfg = plot_config or {}
    regions = sorted(df_shifts["region"].astype(str).unique())
    codes = sorted(df_shifts["material"].astype(str).unique())
    colors = _code_color_map(codes)

    # Offset codes slightly on x-axis so overlapping dies remain legible.
    n_codes = max(1, len(codes))
    offsets = np.linspace(-0.18, 0.18, n_codes) if n_codes > 1 else [0.0]

    fig, _, flat_axes = _setup_subplot_grid(len(regions), col_w=5.2, row_h=3.8)
    for ax, region in zip(flat_axes, regions):
        sub = df_shifts[df_shifts["region"].astype(str) == region]
        for code, dx in zip(codes, offsets):
            c_sub = sub[sub["material"].astype(str) == code]
            if c_sub.empty:
                continue
            ax.scatter(
                c_sub["die"].to_numpy(dtype=float) + dx,
                c_sub["delta_e"],
                color=colors[code],
                s=24,
                alpha=0.55,
                edgecolors="none",
            )
            means = c_sub.groupby("die")["delta_e"].mean()
            ax.plot(
                means.index.to_numpy(dtype=float) + dx,
                means.to_numpy(),
                color=colors[code],
                marker="D",
                markersize=5,
                linewidth=1.3,
                alpha=0.95,
            )
        _apply_delta_e_ylim_and_zero_line(ax, sub["delta_e"])
        ax.set_title(region, fontsize=11, fontweight="bold")
        ax.set_xlabel("Die Index")
        ax.set_ylabel("Delta E (eV) [target - source]")
        ax.set_xticks(sorted(sub["die"].unique()))
        ax.grid(True, linestyle="--", alpha=0.4)

    _add_shared_code_legend(fig, codes, colors)
    _finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Energy Shift vs. Die Index"),
        tight_layout_rect=(0.0, 0.0, 0.88, 0.94),
    )
    return fig


def plot_target_vs_source_peak_energy(
    df_shifts: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot target peak energy vs. source peak energy per region."""
    _check_meta(
        df_shifts,
        {"region", "source_peak_energy", "target_peak_energy", "material"},
        name="df_shifts",
    )
    cfg = plot_config or {}
    regions = sorted(df_shifts["region"].astype(str).unique())
    codes = sorted(df_shifts["material"].astype(str).unique())
    colors = _code_color_map(codes)

    fig, _, flat_axes = _setup_subplot_grid(len(regions), col_w=5.0, row_h=4.0)
    for ax, region in zip(flat_axes, regions):
        sub = df_shifts[df_shifts["region"].astype(str) == region]
        for code in codes:
            c_sub = sub[sub["material"].astype(str) == code]
            if c_sub.empty:
                continue
            ax.scatter(
                c_sub["source_peak_energy"],
                c_sub["target_peak_energy"],
                color=colors[code],
                s=28,
                alpha=0.8,
                edgecolors="none",
            )
        all_e = np.concatenate(
            [
                sub["source_peak_energy"].to_numpy(dtype=float),
                sub["target_peak_energy"].to_numpy(dtype=float),
            ]
        )
        finite_e = all_e[np.isfinite(all_e)]
        if finite_e.size > 0:
            lo, hi = float(np.min(finite_e)), float(np.max(finite_e))
            pad = max(0.05, 0.05 * (hi - lo))
            lims = [lo - pad, hi + pad]
            ax.plot(lims, lims, color="black", linestyle="--", linewidth=1.0)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
        ax.set_title(region, fontsize=11, fontweight="bold")
        ax.set_xlabel("Source Peak Energy (eV)")
        ax.set_ylabel("Target Peak Energy (eV)")
        ax.grid(True, linestyle="--", alpha=0.4)

    _add_shared_code_legend(fig, codes, colors)
    _finish_fig(
        fig,
        cfg,
        title=cfg.get("title", "Target vs. Source Peak Energy (y = x is Delta E = 0)"),
        tight_layout_rect=(0.0, 0.0, 0.88, 0.94),
    )
    return fig


def plot_energy_shift_diagnostics(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    plot_config: dict[str, Any] | None = None,
) -> list[plt.Figure]:
    """Compute paired peak shifts and render all three diagnostic figures."""
    cfg = plot_config or {}
    precomputed = cfg.get("df_shifts")
    df_shifts = (
        precomputed
        if isinstance(precomputed, pd.DataFrame)
        else compute_paired_energy_shifts(
            ary_intensity, ary_energy, df_meta, config=cfg
        )
    )
    if df_shifts.empty:
        return []

    out_dir = cfg.get("output_dir")
    time_cfg = {**cfg}
    die_cfg = {**cfg}
    scatter_cfg = {**cfg}
    if out_dir:
        time_cfg["save_path"] = f"{out_dir}/energy_shift_vs_time.png"
        die_cfg["save_path"] = f"{out_dir}/energy_shift_vs_die.png"
        scatter_cfg["save_path"] = f"{out_dir}/energy_shift_target_vs_source.png"

    return [
        plot_energy_shift_vs_time(df_shifts, time_cfg),
        plot_energy_shift_vs_die(df_shifts, die_cfg),
        plot_target_vs_source_peak_energy(df_shifts, scatter_cfg),
    ]
