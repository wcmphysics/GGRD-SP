"""GP die-flux timeline and posterior kernel contribution plotting module."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.contracts import GPFluxResult
from visualization.common import (
    finish_fig,
    format_gp_group_label,
    resolve_gp_plot_die,
    save_figure,
    setup_subplot_grid,
)

__all__ = [
    "plot_gp_die_flux_timeline",
    "plot_gp_flux_kernel_contributions",
]

_DEFAULT_REFERENCE_DATE = "2026-01-01"


def _matches_gp_filter(value: Any, filter_value: Any) -> bool:
    """Return True when value satisfies an optional GP group filter."""
    if not filter_value or str(filter_value).lower() == "all":
        return True
    return value == filter_value


def _group_gp_result_keys(
    datasets: dict[Any, Any], cfg: dict[str, Any]
) -> dict[tuple[str | None, str | None], list[Any]]:
    """Group GP result dataset keys by (material, recipe) applying filters."""
    raw_plot = cfg.get("plot")
    plot_sec = raw_plot if isinstance(raw_plot, dict) else {}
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


def _lookup_gp_plot_cache(
    gp_result: GPFluxResult,
    plot_die: int,
    cache_key: str,
    label: str,
    flag_name: str,
) -> dict[Any, dict[str, Any] | None]:
    """Return complete cached GP plot arrays or raise an explicit error."""
    if not gp_result.datasets:
        return {}
    die_key = int(plot_die)
    cached_dies = sorted(gp_result.plot_data)
    if die_key not in gp_result.plot_data:
        raise ValueError(
            f"Missing precomputed GP {label} plot_data for "
            f"plot_die={die_key} (cached dies: {cached_dies}). Precompute via "
            "models.precompute_gp_plot_data(...) or "
            f"models.run_gp_flux_pipeline(..., {flag_name}=True)."
        )
    die_cache = gp_result.plot_data[die_key] or {}
    cached = die_cache.get(cache_key)
    if isinstance(cached, dict) and all(
        key in cached for key in gp_result.datasets
    ):
        return cached
    missing_keys = [
        key for key in gp_result.datasets
        if not isinstance(cached, dict) or key not in cached
    ]
    raise ValueError(
        f"Incomplete precomputed GP {label} cache for plot_die={die_key} "
        f"(missing keys: {missing_keys}). Precompute via "
        "models.precompute_gp_plot_data(...) or "
        f"models.run_gp_flux_pipeline(..., {flag_name}=True)."
    )


def _resolve_gp_timeline_data(
    gp_result: GPFluxResult, plot_die: int
) -> dict[Any, dict[str, Any] | None]:
    """Return cached GP timeline arrays or fail fast when uncomputed."""
    return _lookup_gp_plot_cache(
        gp_result, plot_die, "timeline", "timeline", "precompute_timeline"
    )


def _resolve_gp_kernel_contributions(
    gp_result: GPFluxResult, die: int
) -> dict[Any, dict[str, Any] | None]:
    """Return cached kernel contributions or fail fast when uncomputed."""
    return _lookup_gp_plot_cache(
        gp_result,
        die,
        "kernel_contributions",
        "kernel contribution",
        "precompute_kernel_contributions",
    )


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
    for t_val, y_val, y_pred in zip(times, values, pts_pred, strict=True):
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
    label = f"Tool {format_gp_group_label(key)}"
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
    ax.set_xlabel(
        f"Elapsed Time from {panel_cfg['ref_date']} (days)", fontsize=9.5
    )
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
        "ref_date": str(cfg.get("reference_date", _DEFAULT_REFERENCE_DATE)),
        "split_colors": {
            "train": "tab:blue",
            "val": "tab:orange",
            "test": "limegreen",
            **(cfg.get("split_colors") or {}),
        },
    }


def _validate_gp_result(gp_result: Any, caller: str) -> GPFluxResult:
    """Require a GPFluxResult instance for GP plotting entrypoints."""
    if not isinstance(gp_result, GPFluxResult):
        raise TypeError(
            f"{caller} requires a GPFluxResult instance, "
            f"got {type(gp_result).__name__}."
        )
    return gp_result


def plot_gp_die_flux_timeline(
    gp_result: GPFluxResult,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, Any]:
    """Plot GP die-flux prediction timeline panels per (material, recipe)."""
    gp_res = _validate_gp_result(gp_result, "plot_gp_die_flux_timeline")
    base_cfg = gp_res.config or {}
    cfg = {**base_cfg, **(plot_config or {})}
    plot_die = resolve_gp_plot_die(base_cfg, plot_config)
    datasets = gp_res.datasets

    # Group result keys, resolve cached timeline data, and render panels.
    grouped_keys = _group_gp_result_keys(datasets, cfg)
    n_rows, n_cols = _resolve_gp_timeline_layout(datasets, grouped_keys)
    timeline_data = _resolve_gp_timeline_data(gp_res, plot_die)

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


def _render_gp_kernel_panel(
    axis: plt.Axes,
    key: Any,
    contrib: dict[str, Any] | None,
    die: int,
    reference_date: str,
) -> None:
    """Render additive kernel contribution curves for a single GP group."""
    title_label = format_gp_group_label(key)
    if contrib is None:
        axis.set_title(f"{title_label} (Die {die} - No Data)")
        return
    times = contrib["times"]
    axis.plot(times, contrib["baseline"], label="Baseline", linestyle="--")
    for label, values in contrib["terms"]:
        axis.plot(times, values, label=label)
    axis.plot(
        times,
        contrib["total"],
        color="black",
        linewidth=2,
        label="Total prediction",
    )
    axis.axhline(0, color="gray", linewidth=0.7)
    axis.set_title(f"{title_label} (Die {die})")
    axis.set_xlabel(f"Elapsed time from {reference_date} (days)")
    axis.set_ylabel("Flux / contribution (counts · eV)")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)


def plot_gp_flux_kernel_contributions(
    gp_result: GPFluxResult,
    plot_config: dict[str, Any] | None = None,
) -> tuple[plt.Figure, tuple[plt.Axes, ...]]:
    """Plot additive posterior mean terms in physical flux units per tool."""
    gp_res = _validate_gp_result(gp_result, "plot_gp_flux_kernel_contributions")
    base_cfg = gp_res.config or {}
    override_cfg = plot_config or {}
    config = {**base_cfg, **override_cfg}
    die = resolve_gp_plot_die(base_cfg, override_cfg)
    datasets = gp_res.datasets
    contributions = _resolve_gp_kernel_contributions(gp_res, die)
    fig, _, axes_flat = setup_subplot_grid(
        len(datasets), max_cols=2, col_w=7.0, row_h=5.0
    )
    axes = tuple(axes_flat[: len(datasets)])
    reference_date = str(config.get("reference_date", _DEFAULT_REFERENCE_DATE))
    for axis, key in zip(axes, datasets, strict=True):
        _render_gp_kernel_panel(
            axis, key, contributions.get(key), die, reference_date
        )
    fig.suptitle("GP posterior mean kernel contributions")
    fig.tight_layout()
    save_figure(fig, config, default_dpi=150)
    return fig, axes
