"""Shared plotting helpers for intensity-ratio and spot-overlap suites."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "draw_binned_median",
    "draw_median_iqr_band",
    "draw_spectral_overlay_column",
    "mean_anchor_normalized_curve",
    "render_spatial_placeholder",
    "resolve_excursion_mask",
    "resolve_metric_cols",
    "resolve_non_anchor_regions",
    "resolve_regions",
]


def resolve_metric_cols(metric: str) -> dict[str, str]:
    """Return ratio DataFrame column names for 'peak' or 'area'."""
    norm = str(metric).lower()
    if norm not in ("peak", "area"):
        raise ValueError(
            f"metric must be 'peak' or 'area', got {metric!r}."
        )
    label = "Peak" if norm == "peak" else "Area"
    prefix = "peak" if norm == "peak" else "area"
    return {
        "metric": norm,
        "label": label,
        "src_norm": f"source_anchor_normalized_{prefix}",
        "tgt_norm": f"target_anchor_normalized_{prefix}",
        "double_ratio": f"{prefix}_double_ratio",
        "log_ratio": f"log_{prefix}_double_ratio",
    }


def resolve_regions(
    df_ratios: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[str, str]:
    """Resolve target and anchor region names from df_ratios and config."""
    default_tgt = (
        str(df_ratios["target_region"].iloc[0])
        if "target_region" in df_ratios.columns
        else str(df_ratios["region"].iloc[0])
    )
    anchor_reg = (
        str(df_ratios["anchor_region"].iloc[0])
        if "anchor_region" in df_ratios.columns
        else ""
    )
    return str(cfg.get("target_region") or default_tgt), anchor_reg


def resolve_non_anchor_regions(
    df_ratios: pd.DataFrame,
    anchor_reg: str,
    cfg: dict[str, Any],
) -> list[str]:
    """Return configured regions or all sorted non-anchor regions."""
    explicit = cfg.get("regions")
    if explicit is not None:
        return [str(r) for r in explicit]
    unique_regs = sorted(df_ratios["region"].dropna().astype(str).unique())
    non_anchor = [r for r in unique_regs if r != anchor_reg]
    return non_anchor if non_anchor else unique_regs


def draw_binned_median(
    ax: plt.Axes,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    n_bins: int = 8,
    color: str = "black",
    label: str = "Binned median",
) -> None:
    """Overlay binned median trend line when enough finite samples exist."""
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)
    xv, yv = x_vals[valid], y_vals[valid]
    if xv.size < 6 or np.unique(xv).size < 3:
        return
    edges = np.linspace(float(np.min(xv)), float(np.max(xv)), n_bins + 1)
    bx: list[float] = []
    by: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (xv >= lo) & (xv <= hi if hi == edges[-1] else xv < hi)
        if np.any(mask):
            bx.append(float(np.median(xv[mask])))
            by.append(float(np.median(yv[mask])))
    if len(bx) >= 2:
        ax.plot(bx, by, color=color, linewidth=1.8, marker="o", label=label)


def draw_median_iqr_band(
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


def render_spatial_placeholder(
    ax: plt.Axes, title: str, message: str
) -> None:
    """Render clean placeholder message inside a spatial subplot."""
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=9,
        color="dimgray",
    )
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])


def resolve_excursion_mask(df_sub: pd.DataFrame) -> np.ndarray:
    """Return boolean mask for excursion rows (all False if column absent)."""
    if "is_excursion" not in df_sub.columns:
        return np.zeros(len(df_sub), dtype=bool)
    return df_sub["is_excursion"].fillna(False).to_numpy(dtype=bool)


def mean_anchor_normalized_curve(
    group: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    idx_col: str,
    anchor_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean energy grid and mean anchor-normalized curve for group."""
    if group.empty:
        return np.array([]), np.array([])
    ref_idx = int(group[idx_col].iloc[0])
    e_grid = np.asarray(ary_energy[ref_idx], dtype=np.float64)
    curves: list[np.ndarray] = []
    for row in group.itertuples(index=False):
        s_idx = int(getattr(row, idx_col))
        denom = float(getattr(row, anchor_col))
        if not np.isfinite(denom) or denom <= 1e-12:
            continue
        spec = np.asarray(ary_intensity[s_idx], dtype=np.float64) / denom
        e_row = np.asarray(ary_energy[s_idx], dtype=np.float64)
        if not np.allclose(e_row, e_grid):
            spec = np.interp(e_grid, e_row, spec)
        curves.append(spec)
    if not curves:
        return e_grid, np.array([])
    return e_grid, np.mean(np.vstack(curves), axis=0)


def draw_spectral_overlay_column(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    curves: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    labels: tuple[str, str, str, str],
) -> None:
    """Plot anchor-normalized curves, aligned diff, and normalized shapes."""
    e_lo, y_lo, e_hi, y_hi = curves
    lbl_lo, lbl_hi, tool_title, ratio_label = labels

    # Overlay anchor-normalized means, aligned diff, and peak-scaled shape.
    if y_lo.size > 0 and y_hi.size > 0:
        y_hi_aligned = (
            y_hi
            if e_hi.shape == e_lo.shape and np.allclose(e_hi, e_lo)
            else np.interp(e_lo, e_hi, y_hi)
        )
        ax_top.plot(e_lo, y_lo, color="#1f77b4", linewidth=1.6, label=lbl_lo)
        ax_top.plot(e_hi, y_hi, color="#d62728", linewidth=1.6, label=lbl_hi)
        ax_top.plot(
            e_lo,
            y_hi_aligned - y_lo,
            color="black",
            linestyle="--",
            linewidth=1.3,
            label="Diff (High - Low)",
        )
        ax_bot.plot(
            e_lo,
            y_lo / max(float(np.max(y_lo)), 1e-12),
            color="#1f77b4",
            linewidth=1.6,
            label=lbl_lo,
        )
        ax_bot.plot(
            e_hi,
            y_hi / max(float(np.max(y_hi)), 1e-12),
            color="#d62728",
            linewidth=1.6,
            label=lbl_hi,
        )

    # Format axis labels, inverted BE axis, and legends.
    ax_top.set_title(
        f"{tool_title}: {ratio_label}", fontsize=10, fontweight="bold"
    )
    ax_top.set_ylabel("Anchor-Normalized Intensity")
    ax_bot.set_ylabel("Peak-Normalized Shape")
    ax_bot.set_xlabel("Binding Energy (eV)")
    for ax in (ax_top, ax_bot):
        if not ax.xaxis_inverted():
            ax.invert_xaxis()
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
