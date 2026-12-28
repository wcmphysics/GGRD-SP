"""Split-level regional spectrum distribution comparison plots."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from visualization.common import save_figure

SPLIT_ORDER: tuple[str, ...] = ("train", "val", "test")
SPLIT_COLORS: dict[str, str] = {
    "train": "#1565C0",
    "val": "#B85000",
    "test": "#145A32",
}
SPLIT_LABELS: dict[str, str] = {
    "train": "Train",
    "val": "Val",
    "test": "Test",
}


def _filter_paired_split_rows(
    df_meta: pd.DataFrame, die_filter: int | None
) -> pd.DataFrame:
    """Validate required columns and filter to paired train/val/test rows."""
    for col in ("split", "target_spectrum_index"):
        if col not in df_meta.columns:
            raise ValueError(f"df_meta must contain a '{col}' column.")
    df = df_meta.copy()
    df["split_norm"] = df["split"].astype(str).str.lower()
    df = df[df["split_norm"].isin(SPLIT_ORDER)]
    df = df[df["target_spectrum_index"].notna()]
    if die_filter is not None:
        df = df[df["die"].astype(str) == str(die_filter)]
    if df.empty:
        suffix = f" for die={die_filter}" if die_filter is not None else ""
        raise ValueError(f"No paired train/val/test spectra found{suffix}.")
    return df


def _find_multi_recipe_conflict_regions(df: pd.DataFrame) -> set[str]:
    """Return regions measured under more than one recipe."""
    if "recipe" not in df.columns or df["recipe"].dropna().nunique() <= 1:
        return set()
    return {
        str(reg)
        for reg, grp in df.groupby("region")
        if grp["recipe"].dropna().nunique() > 1
    }


def _collect_paired_indices_by_region_split(
    df_meta: pd.DataFrame,
    die_filter: int | None,
    regions_filter: list[str] | None,
) -> tuple[list[str], dict[str, dict[str, list[tuple[int, int]]]]]:
    """Collect (source_idx, target_idx) pairs grouped by (group, split)."""
    df = _filter_paired_split_rows(df_meta, die_filter)
    conflict_regs = _find_multi_recipe_conflict_regions(df)
    allowed = set(regions_filter) if regions_filter is not None else None
    grouped: dict[str, dict[str, list[tuple[int, int]]]] = {}
    for row in df.itertuples():
        reg = str(row.region)
        if allowed is not None and reg not in allowed:
            continue
        if reg in conflict_regs:
            rcp_val = getattr(row, "recipe", None)
            label = f"{rcp_val} | {reg}" if pd.notna(rcp_val) else reg
        else:
            label = reg
        pair = (int(row.spectrum_index), int(row.target_spectrum_index))
        grouped.setdefault(label, {}).setdefault(
            str(row.split_norm), []
        ).append(pair)
    regions = sorted(grouped.keys())
    if not regions:
        raise ValueError(
            "No paired train/val/test spectra matched the requested regions."
        )
    return regions, grouped


def _compute_split_band(
    ary_intensity: np.ndarray,
    indices: list[int],
    n_pts: int,
) -> dict[str, np.ndarray | int]:
    """Compute mean and non-negative 1-sigma envelope for a spectrum stack."""
    stack = np.asarray(ary_intensity[indices, :n_pts], dtype=np.float64)
    mean = np.mean(stack, axis=0)
    std = np.std(stack, axis=0)
    low = np.maximum(mean - std, 0.0)
    high = np.maximum(mean + std, low)
    return {
        "n_samples": len(stack),
        "mean": mean,
        "low": low,
        "high": high,
    }


def _render_split_panel(
    ax: plt.Axes,
    energy_arr: np.ndarray,
    split_bands: dict[str, dict[str, np.ndarray | int]],
    title: str,
    invert_x: bool,
) -> None:
    """Render mean and +/-1 sigma bands for each split onto a single Axes."""
    for split_name in SPLIT_ORDER:
        band = split_bands.get(split_name)
        if band is None:
            continue
        color = SPLIT_COLORS[split_name]
        label = f"{SPLIT_LABELS[split_name]} (N={band['n_samples']})"
        ax.plot(
            energy_arr,
            band["mean"],
            color=color,
            ls="-",
            lw=1.6,
            label=label,
        )
        ax.fill_between(
            energy_arr,
            band["low"],
            band["high"],
            color=color,
            alpha=0.16,
        )

    ax.set_xlabel("Binding Energy (eV)", fontsize=8)
    ax.set_ylabel("Normalized Intensity", fontsize=8)
    if invert_x and not ax.xaxis_inverted():
        ax.invert_xaxis()
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.tick_params(axis="both", labelsize=7.5)
    ax.set_title(title, fontsize=9)


def _finish_split_figure(
    fig: plt.Figure,
    n_rows: int,
    present_splits: list[str],
    cfg: dict[str, Any],
) -> None:
    """Attach shared legend, super title, layout spacing, and save figure."""
    legend_handles = [
        plt.Line2D(
            [],
            [],
            color=SPLIT_COLORS[sp],
            ls="-",
            lw=1.8,
            label=f"{SPLIT_LABELS[sp]} (Mean ± 1σ)",
        )
        for sp in present_splits
    ]
    fig_h = float(fig.get_size_inches()[1])
    title_in, legend_in, gap_in = 0.30, 0.36, 0.24
    header_in = title_in + legend_in + gap_in
    fig_title = cfg.get(
        "title",
        "Regional Spectrum Distribution Across Splits (Source vs. Target)",
    )
    if not fig_title:
        header_in -= title_in

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0 - (header_in - gap_in - legend_in) / fig_h),
            ncol=len(legend_handles),
            fontsize=8,
            frameon=True,
        )
    if fig_title:
        fig.suptitle(
            fig_title, fontsize=10, fontweight="bold", y=1.0 - 0.05 / fig_h
        )

    fig_w = float(fig.get_size_inches()[0])
    bottom_in, side_in, row_gap_in = 0.55, 0.70, 0.75
    axes_h_in = (
        fig_h - header_in - bottom_in - row_gap_in * (n_rows - 1)
    ) / n_rows
    fig.subplots_adjust(
        left=side_in / fig_w,
        right=1.0 - side_in / fig_w,
        top=1.0 - header_in / fig_h,
        bottom=bottom_in / fig_h,
        hspace=row_gap_in / max(axes_h_in, 1e-6),
        wspace=0.22,
    )

    # Save figure with validated positive DPI and optional display.
    dpi = int(cfg.get("dpi", 300))
    if dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi}")
    save_figure(fig, {**cfg, "dpi": dpi}, default_dpi=300)
    if cfg.get("show"):
        plt.show()


def _render_split_region_row(
    ax_src: plt.Axes,
    ax_tgt: plt.Axes,
    ary_i: np.ndarray,
    ary_e: np.ndarray,
    reg_splits: dict[str, list[tuple[int, int]]],
    reg: str,
    die_desc: str,
    invert_x: bool,
    present_splits: list[str],
) -> None:
    """Compute split bands and render Source/Target panels for one region."""
    src_bands: dict[str, dict[str, np.ndarray | int]] = {}
    tgt_bands: dict[str, dict[str, np.ndarray | int]] = {}
    first_src_idx: int | None = None
    first_tgt_idx: int | None = None
    src_n_pts = 0
    tgt_n_pts = 0
    for sp in SPLIT_ORDER:
        pairs = reg_splits.get(sp)
        if not pairs:
            continue
        if sp not in present_splits:
            present_splits.append(sp)
        src_indices = [s for s, _ in pairs]
        tgt_indices = [t for _, t in pairs]
        src_lengths = {
            int(np.sum(np.isfinite(ary_e[idx]))) for idx in src_indices
        }
        tgt_lengths = {
            int(np.sum(np.isfinite(ary_e[idx]))) for idx in tgt_indices
        }
        if first_src_idx is None:
            first_src_idx, first_tgt_idx = src_indices[0], tgt_indices[0]
            src_n_pts = int(np.sum(np.isfinite(ary_e[first_src_idx])))
            tgt_n_pts = int(np.sum(np.isfinite(ary_e[first_tgt_idx])))
        if src_lengths != {src_n_pts}:
            raise ValueError(
                f"Split distribution plot for region '{reg}' has conflicting "
                f"source lengths {sorted(src_lengths | {src_n_pts})}."
            )
        if tgt_lengths != {tgt_n_pts}:
            raise ValueError(
                f"Split distribution plot for region '{reg}' has conflicting "
                f"target lengths {sorted(tgt_lengths | {tgt_n_pts})}."
            )
        src_bands[sp] = _compute_split_band(ary_i, src_indices, src_n_pts)
        tgt_bands[sp] = _compute_split_band(ary_i, tgt_indices, tgt_n_pts)
    _render_split_panel(
        ax_src,
        ary_e[first_src_idx, :src_n_pts],
        src_bands,
        f"Region: {reg} | Source ({die_desc})",
        invert_x,
    )
    _render_split_panel(
        ax_tgt,
        ary_e[first_tgt_idx, :tgt_n_pts],
        tgt_bands,
        f"Region: {reg} | Target ({die_desc})",
        invert_x,
    )


def plot_split_spectrum_distribution(
    data_original: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot regional spectrum distributions comparing train, val, and test.

    Creates an N-row by 2-column grid (one row per region; left column for
    Source spectra, right column for Target spectra), displaying pipeline-
    normalized Mean and +/-1 sigma bands for each split.

    Parameters
    ----------
    data_original : SpectralDataBundle
        Measured spectral data bundle (ary_intensity, ary_energy, df_meta).
    config : dict[str, Any] | None, optional
        Optional plotting settings: 'die', 'regions', 'invert_x', 'figsize',
        'dpi', 'save_path', 'title', and 'show'.

    Returns
    -------
    tuple[plt.Figure, np.ndarray]
        The Matplotlib Figure and 2D array of Axes with shape (n_rows, 2).
    """
    if not isinstance(data_original, SpectralDataBundle):
        raise TypeError(
            "plot_split_spectrum_distribution requires data_original to be a "
            f"SpectralDataBundle, got {type(data_original).__name__}."
        )
    ary_i = data_original.ary_intensity
    ary_e = data_original.ary_energy
    df_meta = data_original.df_meta
    cfg = config or {}
    die_filter = cfg.get("die")
    invert_x = bool(cfg.get("invert_x", True))

    regions, grouped = _collect_paired_indices_by_region_split(
        df_meta, die_filter, cfg.get("regions")
    )
    n_rows = len(regions)
    dpi = int(cfg.get("dpi", 300))
    if dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi}")
    figsize = cfg.get(
        "figsize", (12.0, 1.5 + 2.4 * n_rows + 0.75 * (n_rows - 1))
    )
    fig, axes = plt.subplots(
        n_rows, 2, figsize=figsize, dpi=dpi, squeeze=False
    )
    die_desc = f"Die {die_filter}" if die_filter is not None else "All Dies"
    present_splits: list[str] = []
    # Render one Source/Target split-distribution row per region.
    for row_idx, reg in enumerate(regions):
        _render_split_region_row(
            axes[row_idx, 0],
            axes[row_idx, 1],
            ary_i,
            ary_e,
            grouped[reg],
            reg,
            die_desc,
            invert_x,
            present_splits,
        )
    _finish_split_figure(fig, n_rows, present_splits, cfg)
    return fig, axes
