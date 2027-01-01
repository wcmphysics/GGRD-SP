"""Declarative PlotSpec adapters for precomputed diagnostic results."""

from typing import Any

from schemas.contracts import VisualizationInputs
from schemas.protocols import NamedFigure, RequiredInput
from visualization.plot_intensity_ratio import build_intensity_ratio_diagnostic_figures
from visualization.plot_spot_overlap import build_spot_overlap_diagnostic_figures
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
        **overrides,
    }
    if ctx.raw_config.get("quantification_config") is not None:
        plot_cfg.setdefault("quantification_config", ctx.raw_config["quantification_config"])
    return plot_cfg


def _build_intensity_ratio_spec(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure intensity-ratio diagnostic figures from precomputed DiagnosticsResult."""
    diag = inputs.diagnostics_result
    if diag is None or diag.df_intensity_ratios is None or diag.df_variance_decomposition is None:
        return []
    plot_cfg = _build_diag_cfg(ctx, ctx.raw_config.get("intensity_ratio_diagnostics") or {})
    return build_intensity_ratio_diagnostic_figures(
        inputs.data_original,
        diag.df_intensity_ratios,
        diag.df_variance_decomposition,
        plot_config=plot_cfg,
    )


def _build_spot_overlap_spec(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure spot-overlap diagnostic figures from precomputed DiagnosticsResult."""
    diag = inputs.diagnostics_result
    if diag is None or diag.df_overlap_ratios is None or diag.spot_spread_summaries is None:
        return []
    plot_cfg = _build_diag_cfg(ctx, ctx.raw_config.get("spot_overlap_diagnostics") or {})
    return build_spot_overlap_diagnostic_figures(
        inputs.data_original,
        diag.df_overlap_ratios,
        diag.spot_spread_summaries,
        plot_config=plot_cfg,
    )


def get_diagnostic_plot_specs() -> tuple[PlotSpec, ...]:
    """Return built-in pure PlotSpec entries for data diagnostic suites."""
    diag_req = (
        RequiredInput(
            attr="diagnostics_result",
            feature_label="diagnostics results",
            config_hint="enable diagnostic computation in Stage 14",
        ),
    )
    return (
        PlotSpec(
            name="intensity_ratio_diagnostics",
            build_figures=_build_intensity_ratio_spec,
            required_inputs=diag_req,
            order=80,
        ),
        PlotSpec(
            name="spot_overlap_diagnostics",
            build_figures=_build_spot_overlap_spec,
            required_inputs=diag_req,
            order=90,
        ),
    )
