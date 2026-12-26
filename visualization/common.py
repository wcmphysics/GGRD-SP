"""Common plotting infrastructure, canvas management, and style utilities."""

import colorsys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "build_category_color_map",
    "check_meta",
    "derive_tool_die_shades",
    "finalize_plot",
    "finish_fig",
    "format_gp_group_label",
    "prepare_canvas",
    "resolve_gp_plot_die",
    "save_figure",
    "setup_subplot_grid",
]


def prepare_canvas(
    ax: Any = None,
    figsize: tuple[float, float] = (8, 5),
    nrows: int = 1,
    ncols: int = 1,
    **kwargs: Any,
) -> tuple[plt.Figure, Any]:
    """Return figure and axes, creating new ones if ax is None."""
    if ax is not None:
        return (
            ax.get_figure() if hasattr(ax, "get_figure") else np.asarray(ax).flat[0].figure,
            ax,
        )
    return plt.subplots(nrows, ncols, figsize=figsize, **kwargs)


def setup_subplot_grid(
    n_items: int,
    max_cols: int = 3,
    col_w: float = 5.0,
    row_h: float = 3.8,
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, np.ndarray, np.ndarray]:
    """Create a standard grid of subplots for multi-region visualization."""
    nc = min(max_cols, max(1, n_items))
    nr = max(1, (n_items + nc - 1) // nc)
    fig, axes = plt.subplots(
        nr, nc, figsize=figsize or (col_w * nc, row_h * nr), squeeze=False
    )
    for ax in axes.flatten()[n_items:]:
        ax.set_visible(False)
    return fig, axes, axes.flatten()


def save_figure(
    fig: plt.Figure,
    cfg: dict[str, Any],
    *,
    default_dpi: int = 150,
    bbox_inches: str | None = None,
) -> None:
    """Save figure to cfg['save_path'] if provided, creating parent dirs."""
    save_path = cfg.get("save_path")
    if not save_path:
        return
    out_path = Path(str(save_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dpi_val = cfg.get("dpi")
    save_kwargs: dict[str, Any] = {
        "dpi": default_dpi if dpi_val is None else int(dpi_val)
    }
    if bbox_inches is not None:
        save_kwargs["bbox_inches"] = bbox_inches
    fig.savefig(str(out_path), **save_kwargs)


def _extract_plot_die(cfg: dict[str, Any] | None) -> int | None:
    """Extract nested plot.plot_die or top-level plot_die if non-None."""
    if not isinstance(cfg, dict):
        return None
    plot_sec = cfg.get("plot")
    if isinstance(plot_sec, dict) and plot_sec.get("plot_die") is not None:
        return int(plot_sec["plot_die"])
    if cfg.get("plot_die") is not None:
        return int(cfg["plot_die"])
    return None


def resolve_gp_plot_die(
    base_cfg: dict[str, Any] | None,
    override_cfg: dict[str, Any] | None,
) -> int:
    """Resolve GP plot_die favoring override nested/top-level over base."""
    override_die = _extract_plot_die(override_cfg)
    if override_die is not None:
        return override_die
    base_die = _extract_plot_die(base_cfg)
    return 0 if base_die is None else base_die


def format_gp_group_label(key: Any) -> str:
    """Format a tool string or (tool, material, recipe) key for display."""
    if isinstance(key, tuple) and len(key) == 3:
        parts = [str(p) for p in (key[1], key[2]) if p is not None]
        return f"{key[0]} | {'-'.join(parts)}" if parts else str(key[0])
    return str(key[0]) if isinstance(key, tuple) and key else str(key)


def _apply_axis_formatting(ax: plt.Axes, cfg: dict[str, Any]) -> None:
    """Apply labels, x-axis inversion, and grid styling to an Axes."""
    for val, setter in (
        (cfg.get("title"), ax.set_title),
        (cfg.get("xlabel"), ax.set_xlabel),
        (cfg.get("ylabel"), ax.set_ylabel),
    ):
        if val:
            setter(val)
    if cfg.get("invert_x", True) and not ax.xaxis_inverted():
        ax.invert_xaxis()
    if cfg.get("grid", True):
        ax.grid(
            True, linestyle="--", alpha=float(cfg.get("grid_alpha", 0.6))
        )


def finalize_plot(
    ax: plt.Axes,
    config: dict[str, Any] | None = None,
    *,
    fig: plt.Figure | None = None,
    **kwargs: Any,
) -> None:
    """Apply standard plot styling, labels, inverted x-axis, and display."""
    raw_cfg = config or {}
    cfg = {**kwargs, **raw_cfg}
    for key in ("title", "xlabel", "ylabel"):
        if kwargs.get(key):
            cfg[key] = kwargs[key]
    _apply_axis_formatting(ax, cfg)
    if fig is not None:
        fig.tight_layout()
        save_figure(fig, cfg, default_dpi=150)
    if cfg.get("show", False):
        plt.show()


def finish_fig(
    fig: plt.Figure,
    cfg: dict[str, Any],
    title: str | None = None,
    tight_layout_rect: tuple[float, float, float, float] | None = None,
) -> None:
    """Apply figure suptitle, tight layout, optional save, and optional show."""
    if t := (title if title is not None else cfg.get("title")):
        fig.suptitle(t, fontsize=12, fontweight="bold")
    if tight_layout_rect is not None:
        fig.tight_layout(rect=tight_layout_rect)
    else:
        fig.tight_layout()
    save_figure(fig, cfg, default_dpi=150)
    if cfg.get("show"):
        plt.show()


def check_meta(
    df: pd.DataFrame,
    req_cols: set[str],
    name: str = "df_meta",
) -> None:
    """Validate DataFrame presence and required column existence."""
    if df.empty:
        raise ValueError(f"{name} cannot be empty.")
    if missing := (req_cols - set(df.columns)):
        raise KeyError(f"{name} missing columns: {sorted(missing)}")


def build_category_color_map(
    labels: Sequence[str], cmap_name: str = "tab10"
) -> dict[str, Any]:
    """Assign deterministic matplotlib colors to unique sorted labels."""
    unique = sorted({str(lbl) for lbl in labels})
    if not unique:
        return {}
    cmap = plt.get_cmap(cmap_name)
    if cmap_name in ("tab10", "tab20"):
        return {lbl: cmap(i % cmap.N) for i, lbl in enumerate(unique)}
    positions = np.linspace(0.0, 1.0, max(len(unique), 1))
    return {lbl: cmap(pos) for lbl, pos in zip(unique, positions, strict=True)}


def derive_tool_die_shades(base_color: Any) -> dict[str, str]:
    """Derive 3-tier colors (center, donut, edge) from base color."""
    # Handle black/red presets before falling back to HLS lightness shifts.
    if (norm := str(base_color).lower().strip()) in (
        "black",
        "#000000",
        "#000",
        "k",
    ):
        return {"center": "#000000", "donut": "#555555", "edge": "#999999"}
    if norm in ("red", "#ff0000", "#f00", "tab:red", "#d62728"):
        return {"center": "#8b0000", "donut": "#d62728", "edge": "#f4a582"}
    try:
        hue, light, sat = colorsys.rgb_to_hls(*mcolors.to_rgb(base_color))
        if sat < 0.08:
            return {
                "center": mcolors.to_hex((max(0.0, light * 0.4),) * 3),
                "donut": mcolors.to_hex((light,) * 3),
                "edge": mcolors.to_hex(
                    (min(0.88, light + (1.0 - light) * 0.55),) * 3
                ),
            }
        return {
            "center": mcolors.to_hex(
                colorsys.hls_to_rgb(
                    hue, max(0.12, light * 0.55), min(1.0, sat * 1.15)
                )
            ),
            "donut": mcolors.to_hex(colorsys.hls_to_rgb(hue, light, sat)),
            "edge": mcolors.to_hex(
                colorsys.hls_to_rgb(
                    hue,
                    min(0.85, light + (1.0 - light) * 0.55),
                    max(0.2, sat * 0.75),
                )
            ),
        }
    except ValueError:
        return {"center": "#333333", "donut": "#777777", "edge": "#bbbbbb"}
