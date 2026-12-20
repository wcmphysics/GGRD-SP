"""Visualization utilities for the cross-region delta-E benchmark.

Produces headless-safe diagnostic PNG figures comparing standard CNNs,
1-homogeneous CNNs, FiLM conditioning, and the physical 1homo operator
across increasing cross-region delta-E heterogeneity.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.common import _save_figure

_FAMILY_COLORS: dict[str, str] = {
    "resnet": "#1f77b4",
    "unet": "#ff7f0e",
    "aspp": "#2ca02c",
    "resnet_1homo": "#17becf",
    "unet_1homo": "#d62728",
    "aspp_1homo": "#9467bd",
    "1homo": "#111111",
}

_OVERVIEW_METRICS: tuple[tuple[str, str], ...] = (
    ("MSE_normalized_by_target", "Normalized MSE"),
    ("peak_error_percentage", "Peak Error (%)"),
    ("chebyshev_error_peak_normalized_percentage", "Chebyshev Error (%)"),
    ("atomic_percentage_mae", "Atomic-% MAE"),
)

__all__ = [
    "generate_delta_e_benchmark_plots",
    "plot_film_ablation_heatmap",
    "plot_metric_vs_delta_e_ratio",
    "plot_per_region_error_vs_delta_e",
]


def _require_columns(
    df: pd.DataFrame, required: tuple[str, ...], context: str
) -> None:
    """Validate that required columns exist in df or raise KeyError."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(
            f"{context} missing required column(s) {missing}. "
            f"Available columns: {sorted(df.columns)}."
        )


def _filter_split(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Filter benchmark DataFrame to the requested split."""
    if df.empty or "split" not in df.columns:
        return pd.DataFrame()
    return df[df["split"] == split].copy()


def _style_for_model(
    model_type: str,
    use_film: bool,
    use_energy_input_channels: bool = False,
    unified_model: bool = True,
) -> dict[str, Any]:
    """Return consistent matplotlib line/marker style for one model config."""
    color = _FAMILY_COLORS.get(model_type, "#555555")
    if model_type == "1homo":
        return {
            "color": color,
            "linestyle": "-",
            "linewidth": 2.6,
            "marker": "D",
            "markersize": 6.5,
            "zorder": 5,
        }
    if not unified_model:
        return {
            "color": "#2ca02c",
            "linestyle": ":",
            "linewidth": 2.2,
            "marker": "v",
            "markersize": 6.0,
            "zorder": 4,
        }
    if use_energy_input_channels:
        return {
            "color": "#e377c2",
            "linestyle": "-.",
            "linewidth": 2.0,
            "marker": "^",
            "markersize": 5.8,
            "zorder": 4,
        }
    return {
        "color": color,
        "linestyle": "-" if use_film else "--",
        "linewidth": 1.8,
        "marker": "o" if use_film else "s",
        "markersize": 5.0,
        "zorder": 3 if use_film else 2,
    }


def _should_use_log_scale(values: pd.Series) -> bool:
    """Return True if positive values span more than one decade."""
    positive = values[np.isfinite(values) & (values > 0.0)]
    if len(positive) < 2:
        return False
    return float(positive.max() / positive.min()) > 10.0


def _find_legend_handles(axes: np.ndarray) -> tuple[list[Any], list[str]]:
    """Return legend handles and labels from the first populated axis."""
    for ax in axes:
        if ax.get_visible():
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                return handles, labels
    return [], []


def _draw_overview_panel(
    ax: plt.Axes,
    df_plot: pd.DataFrame,
    unique_models: pd.DataFrame,
    col: str,
    ylabel: str,
) -> None:
    """Plot one summary metric across delta-E ratios for all models."""
    if col not in df_plot.columns:
        ax.set_visible(False)
        return
    for spec in unique_models.itertuples(index=False):
        sub = df_plot[df_plot["model_label"] == spec.model_label].sort_values(
            "delta_e_ratio"
        )
        use_e_ch = bool(getattr(spec, "use_energy_input_channels", False))
        is_unified = bool(getattr(spec, "unified_model", True))
        style = _style_for_model(
            str(spec.model_type), bool(spec.use_film), use_e_ch, is_unified
        )
        ax.plot(sub["delta_e_ratio"], sub[col], label=spec.model_label, **style)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if col == "MSE_normalized_by_target" and _should_use_log_scale(df_plot[col]):
        ax.set_yscale("log")


def plot_metric_vs_delta_e_ratio(
    df_overall: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot 2x2 summary metrics versus cross-region delta-E ratio."""
    cfg = dict(config or {})
    split = str(cfg.get("split", "test"))
    df_plot = _filter_split(df_overall, split)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    flat_axes = axes.flatten()

    if df_plot.empty:
        fig.suptitle(f"No '{split}' rows available for delta-E benchmark")
        _save_figure(fig, cfg, default_dpi=150, bbox_inches="tight")
        return fig

    # Draw each model trajectory across ratio values on all four metric panels.
    _require_columns(
        df_plot,
        ("model_label", "model_type", "use_film", "delta_e_ratio"),
        "plot_metric_vs_delta_e_ratio",
    )
    model_cols = ["model_label", "model_type", "use_film"]
    for opt_col in ("use_energy_input_channels", "unified_model"):
        if opt_col in df_plot.columns:
            model_cols.append(opt_col)
    unique_models = df_plot[model_cols].drop_duplicates()
    for ax, (col, ylabel) in zip(flat_axes, _OVERVIEW_METRICS):
        _draw_overview_panel(ax, df_plot, unique_models, col, ylabel)

    for ax in axes[1]:
        ax.set_xlabel("max(delta E) / min(delta E)")

    handles, labels = _find_legend_handles(flat_axes)
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=4,
            fontsize=8.5,
            frameon=True,
        )
    fig.suptitle(
        f"Cross-Region delta-E Heterogeneity ({split.upper()} Split)",
        y=1.08,
        fontsize=13,
    )
    fig.tight_layout()
    _save_figure(fig, cfg, default_dpi=150, bbox_inches="tight")
    return fig


def _select_focus_models(df_plot: pd.DataFrame) -> list[str]:
    """Select key model labels for per-region comparison clarity."""
    preferred = [
        "resnet_film_off",
        "resnet_film_on",
        "resnet_1homo_film_on",
        "unet_1homo_film_on",
        "aspp_1homo_film_on",
        "1homo",
    ]
    present = list(dict.fromkeys(df_plot["model_label"].astype(str).tolist()))
    if len(present) <= 6:
        return present
    chosen = [m for m in preferred if m in present]
    return chosen if chosen else present[:6]


def _plot_region_ratio_panel(
    ax: plt.Axes,
    df_ratio: pd.DataFrame,
    region_order: list[str],
    models_to_show: list[str],
    metric_col: str,
    title: str,
    ylabel: str,
) -> None:
    """Draw grouped regional bars annotated with exact delta E on x-ticks."""
    # Compute bar positions and render grouped regional bars per model.
    _require_columns(
        df_ratio,
        ("model_label", "model_type", "use_film", "region", "delta_e_ev", metric_col),
        "_plot_region_ratio_panel",
    )
    x_pos = np.arange(len(region_order), dtype=float)
    n_models = max(1, len(models_to_show))
    width = 0.8 / float(n_models)

    for idx, label in enumerate(models_to_show):
        sub = df_ratio[df_ratio["model_label"] == label]
        vals = [
            float(sub.loc[sub["region"] == reg, metric_col].mean())
            if (sub["region"] == reg).any()
            else float("nan")
            for reg in region_order
        ]
        m_type = str(sub["model_type"].iloc[0]) if not sub.empty else ""
        use_film = bool(sub["use_film"].iloc[0]) if not sub.empty else False
        use_e_ch = (
            bool(sub["use_energy_input_channels"].iloc[0])
            if (not sub.empty and "use_energy_input_channels" in sub.columns)
            else False
        )
        is_unified = (
            bool(sub["unified_model"].iloc[0])
            if (not sub.empty and "unified_model" in sub.columns)
            else True
        )
        if not is_unified:
            color, hatch = "#2ca02c", "xx"
        elif use_e_ch:
            color, hatch = "#e377c2", ".."
        else:
            color = _FAMILY_COLORS.get(m_type, "#555555")
            hatch = "" if (use_film or m_type == "1homo") else "///"
        offset = (idx - 0.5 * (n_models - 1)) * width
        ax.bar(
            x_pos + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            hatch=hatch,
            alpha=0.9,
        )

    # Annotate x-ticks with each region's actual binding-energy step (delta E).
    tick_labels = []
    for reg in region_order:
        reg_rows = df_ratio[df_ratio["region"] == reg]
        if not reg_rows.empty:
            de_val = float(reg_rows["delta_e_ev"].iloc[0])
            tick_labels.append(f"{reg}\n({de_val:.4f} eV)")
        else:
            tick_labels.append(reg)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels, fontsize=8.5)
    ax.set_title(title, fontsize=10.5)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.3)


def plot_per_region_error_vs_delta_e(
    df_per_region: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Compare per-region error at lowest vs highest delta-E ratio."""
    cfg = dict(config or {})
    split = str(cfg.get("split", "test"))
    df_plot = _filter_split(df_per_region, split)
    if df_plot.empty:
        fig, _ = plt.subplots(1, 1, figsize=(8, 4))
        fig.suptitle(f"No '{split}' rows available for per-region plot")
        _save_figure(fig, cfg, default_dpi=150, bbox_inches="tight")
        return fig

    _require_columns(
        df_plot,
        ("delta_e_ratio", "region", "model_label"),
        "plot_per_region_error_vs_delta_e",
    )
    finite_ratios = pd.to_numeric(
        df_plot["delta_e_ratio"], errors="coerce"
    ).dropna()
    ratios = sorted(finite_ratios.unique().tolist())
    if not ratios:
        fig, _ = plt.subplots(1, 1, figsize=(8, 4))
        fig.suptitle(f"No finite delta_e_ratio values for '{split}' plot")
        _save_figure(fig, cfg, default_dpi=150, bbox_inches="tight")
        return fig
    chosen_ratios = [ratios[0]] if len(ratios) == 1 else [ratios[0], ratios[-1]]
    region_order = [
        str(r)
        for r in (
            cfg.get("region_order")
            or sorted(df_plot["region"].astype(str).unique().tolist())
        )
    ]
    models_to_show = _select_focus_models(df_plot)
    panels = (
        ("chebyshev_error_peak_normalized_percentage", "Chebyshev Error (%)"),
        ("atomic_percentage_mae", "Atomic-% MAE"),
    )

    # Render metric rows x ratio columns with exact delta E on each tick.
    fig, axes = plt.subplots(
        len(panels),
        len(chosen_ratios),
        figsize=(6.5 * len(chosen_ratios), 7.5),
        squeeze=False,
        sharey="row",
    )
    for row_idx, (metric_col, ylabel) in enumerate(panels):
        for col_idx, ratio in enumerate(chosen_ratios):
            df_r = df_plot[df_plot["delta_e_ratio"] == ratio]
            _plot_region_ratio_panel(
                axes[row_idx, col_idx],
                df_r,
                region_order,
                models_to_show,
                metric_col,
                f"Ratio = {float(ratio):.2f} ({split.upper()})",
                ylabel,
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=min(3, len(labels)),
        fontsize=8.5,
        frameon=True,
    )
    fig.suptitle(
        "Per-Region Error Annotated with Binding-Energy Step (delta E)",
        y=1.08,
        fontsize=12.5,
    )
    fig.tight_layout()
    _save_figure(fig, cfg, default_dpi=150, bbox_inches="tight")
    return fig


def _render_single_heatmap(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    title: str,
    fmt: str,
) -> None:
    """Render an annotated model x ratio heatmap on a single axis."""
    if pivot.empty:
        ax.text(0.5, 0.5, "No finite data", ha="center", va="center")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    data = pivot.to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", cmap="viridis_r")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"{float(c):.2f}" for c in pivot.columns], fontsize=9)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([str(idx) for idx in pivot.index], fontsize=9)
    ax.set_xlabel("max(delta E) / min(delta E)")
    ax.set_title(title, fontsize=11)

    finite_vals = data[np.isfinite(data)]
    midpoint = float(np.median(finite_vals)) if finite_vals.size else 0.0
    for r_idx in range(data.shape[0]):
        for c_idx in range(data.shape[1]):
            val = data[r_idx, c_idx]
            text = format(val, fmt) if np.isfinite(val) else "nan"
            color = "white" if val > midpoint else "black"
            ax.text(c_idx, r_idx, text, ha="center", va="center", color=color, fontsize=8)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_film_ablation_heatmap(
    df_overall: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> plt.Figure:
    """Plot model x ratio heatmaps for Chebyshev error and Atomic-% MAE."""
    # Filter to requested split and guard empty DataFrames cleanly.
    cfg = dict(config or {})
    split = str(cfg.get("split", "test"))
    df_plot = _filter_split(df_overall, split)
    if df_plot.empty:
        fig, _ = plt.subplots(1, 1, figsize=(8, 4))
        fig.suptitle(f"No '{split}' rows available for heatmap")
        _save_figure(fig, cfg, default_dpi=150, bbox_inches="tight")
        return fig

    # Build pivot tables and render side-by-side annotated heatmaps.
    specs = (
        ("chebyshev_error_peak_normalized_percentage", "Chebyshev Error (%)", ".1f"),
        ("atomic_percentage_mae", "Atomic-% MAE", ".2f"),
    )
    _require_columns(
        df_plot,
        ("model_label", "delta_e_ratio", *(s[0] for s in specs)),
        "plot_film_ablation_heatmap",
    )
    n_models = df_plot["model_label"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.5, 0.45 * n_models + 2.0)))
    for ax, (col, title, fmt) in zip(axes, specs):
        pivot = df_plot.pivot_table(
            index="model_label",
            columns="delta_e_ratio",
            values=col,
            aggfunc="mean",
        )
        _render_single_heatmap(ax, pivot, f"{title} ({split.upper()})", fmt)

    fig.suptitle(
        f"Model & FiLM Ablation Heatmap ({split.upper()} Split)",
        y=1.02,
        fontsize=12.5,
    )
    fig.tight_layout()
    _save_figure(fig, cfg, default_dpi=150, bbox_inches="tight")
    return fig


def generate_delta_e_benchmark_plots(
    df_overall: pd.DataFrame,
    df_per_region: pd.DataFrame,
    run_dir: str | Path,
    config: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate and save all delta-E benchmark PNG figures into run_dir."""
    # Ensure output directory exists and define the three diagnostic figures.
    cfg = dict(config or {})
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    plot_jobs = (
        (
            "delta_e_metrics_vs_ratio.png",
            plot_metric_vs_delta_e_ratio,
            df_overall,
        ),
        (
            "delta_e_per_region_error.png",
            plot_per_region_error_vs_delta_e,
            df_per_region,
        ),
        (
            "delta_e_film_ablation_heatmap.png",
            plot_film_ablation_heatmap,
            df_overall,
        ),
    )

    # Render, save, and close every figure headlessly with cleanup on error.
    for filename, plot_fn, df_data in plot_jobs:
        out_path = out_dir / filename
        fig = plot_fn(df_data, {**cfg, "save_path": None})
        try:
            _save_figure(
                fig,
                {**cfg, "save_path": out_path},
                default_dpi=150,
                bbox_inches="tight",
            )
            saved_paths.append(out_path)
        finally:
            plt.close(fig)
    return saved_paths
