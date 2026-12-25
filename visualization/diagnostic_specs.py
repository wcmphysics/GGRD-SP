"""Declarative PlotSpec adapters for precomputed diagnostic results."""

from typing import Any

from utility.contracts import VisualizationInputs
from visualization.plot_intensity_ratio import plot_intensity_ratio_diagnostics
from visualization.plot_spot_overlap import plot_spot_overlap_diagnostics
from visualization.registry import DispatchContext, PlotSpec

__all__ = [
    "get_diagnostic_plot_specs",
]


def _build_diag_cfg(
    ctx: DispatchContext,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Build plot_config dict for ratio or spot-overlap diagnostics."""
    plot_cfg: dict[str, Any] = {
        "source_tool": ctx.source_tool,
        "example_region": ctx.example_region,
        "die": ctx.die,
        "output_dir": ctx.output_dir,
        **overrides,
    }
    if ctx.raw_config.get("quantification_config") is not None:
        plot_cfg.setdefault(
            "quantification_config", ctx.raw_config["quantification_config"]
        )
    return plot_cfg


def _render_intensity_ratio_spec(
    inputs: VisualizationInputs, ctx: DispatchContext
) -> list[str]:
    """Render intensity ratio diagnostics from precomputed DiagnosticsResult."""
    diag = inputs.diagnostics_result
    if (
        diag is None
        or diag.df_intensity_ratios is None
        or diag.df_variance_decomposition is None
    ):
        return []
    plot_cfg = _build_diag_cfg(
        ctx, ctx.raw_config.get("intensity_ratio_diagnostics") or {}
    )
    figs = plot_intensity_ratio_diagnostics(
        inputs.data_original,
        diag.df_intensity_ratios,
        diag.df_variance_decomposition,
        plot_config=plot_cfg,
    )
    return ["intensity_ratio_diagnostics"] if figs else []


def _render_spot_overlap_spec(
    inputs: VisualizationInputs, ctx: DispatchContext
) -> list[str]:
    """Render spot-overlap diagnostics from precomputed DiagnosticsResult."""
    diag = inputs.diagnostics_result
    if (
        diag is None
        or diag.df_overlap_ratios is None
        or diag.spot_spread_summaries is None
    ):
        return []
    plot_cfg = _build_diag_cfg(
        ctx, ctx.raw_config.get("spot_overlap_diagnostics") or {}
    )
    figs = plot_spot_overlap_diagnostics(
        inputs.data_original,
        diag.df_overlap_ratios,
        diag.spot_spread_summaries,
        plot_config=plot_cfg,
    )
    return ["spot_overlap_diagnostics"] if figs else []


def get_diagnostic_plot_specs() -> tuple[PlotSpec, ...]:
    """Return built-in PlotSpec entries for data diagnostic suites."""
    return (
        PlotSpec(
            name="intensity_ratio_diagnostics",
            render_fn=_render_intensity_ratio_spec,
            order=80,
        ),
        PlotSpec(
            name="spot_overlap_diagnostics",
            render_fn=_render_spot_overlap_spec,
            order=90,
        ),
    )
