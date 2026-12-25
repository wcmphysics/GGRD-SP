"""Declarative PlotSpec adapters and shared ratio compute for diagnostics."""

from typing import Any

import pandas as pd

from diagnostics.intensity_ratio import compute_paired_intensity_ratios
from diagnostics.plot_intensity_ratio import plot_intensity_ratio_diagnostics
from diagnostics.plot_spot_overlap import plot_spot_overlap_diagnostics
from schemas.common import GlobalConfig
from utility.contracts import VisualizationInputs
from visualization.registry import DispatchContext, PlotSpec

__all__ = [
    "get_diagnostic_plot_specs",
    "prepare_shared_diagnostic_ratios",
]

_RATIO_SIGNATURE_KEYS: tuple[str, ...] = (
    "source_tool",
    "anchor_region",
    "target_region",
    "example_region",
    "excursion_window",
    "excursion_mad_threshold",
    "excursion_metric",
    "metric",
    "eps",
    "quantification_config",
)


def _ratio_signature(plot_cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract ratio-computation keys to test df_ratios shareability."""
    return {k: plot_cfg.get(k) for k in _RATIO_SIGNATURE_KEYS if k in plot_cfg}


def _build_diag_cfg(
    ctx: DispatchContext,
    overrides: dict[str, Any],
    precomputed: pd.DataFrame | None,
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
    if precomputed is not None:
        plot_cfg["df_ratios"] = precomputed
    return plot_cfg


def prepare_shared_diagnostic_ratios(
    inputs: VisualizationInputs,
    config: dict[str, Any],
    *,
    run_ratio: bool,
    run_overlap: bool,
) -> pd.DataFrame | None:
    """Precompute shared df_ratios once when ratio and overlap match."""
    orig = inputs.data_original
    if "target_spectrum_index" not in orig.df_meta.columns:
        return None
    if inputs.df_intensity_ratios is not None:
        return inputs.df_intensity_ratios
    if not (run_ratio and run_overlap):
        return None
    ratio_ov = config.get("intensity_ratio_diagnostics") or {}
    overlap_ov = config.get("spot_overlap_diagnostics") or {}
    if _ratio_signature(ratio_ov) != _ratio_signature(overlap_ov):
        return None
    metric = str(ratio_ov.get("metric", "peak"))
    global_defaults = GlobalConfig()
    shared_cfg = {
        "source_tool": str(config.get("source_tool", global_defaults.source_tool)),
        "example_region": str(
            config.get("example_region", global_defaults.example_region)
        ),
        "die": int(config.get("die", 0)),
        **ratio_ov,
        "excursion_metric": str(ratio_ov.get("excursion_metric", metric)),
    }
    if config.get("quantification_config") is not None:
        shared_cfg.setdefault(
            "quantification_config", config["quantification_config"]
        )
    return compute_paired_intensity_ratios(orig, config=shared_cfg)


def _render_intensity_ratio_spec(
    inputs: VisualizationInputs, ctx: DispatchContext
) -> list[str]:
    """Render intensity ratio diagnostics when paired metadata is present."""
    orig = inputs.data_original
    if "target_spectrum_index" not in orig.df_meta.columns:
        return []
    plot_cfg = _build_diag_cfg(
        ctx,
        ctx.raw_config.get("intensity_ratio_diagnostics") or {},
        inputs.df_intensity_ratios,
    )
    figs = plot_intensity_ratio_diagnostics(
        orig.ary_intensity, orig.ary_energy, orig.df_meta, plot_config=plot_cfg
    )
    return ["intensity_ratio_diagnostics"] if figs else []


def _render_spot_overlap_spec(
    inputs: VisualizationInputs, ctx: DispatchContext
) -> list[str]:
    """Render spot-overlap diagnostics when paired metadata is present."""
    orig = inputs.data_original
    if "target_spectrum_index" not in orig.df_meta.columns:
        return []
    plot_cfg = _build_diag_cfg(
        ctx,
        ctx.raw_config.get("spot_overlap_diagnostics") or {},
        inputs.df_intensity_ratios,
    )
    figs = plot_spot_overlap_diagnostics(
        orig.ary_intensity, orig.ary_energy, orig.df_meta, plot_config=plot_cfg
    )
    return ["spot_overlap_diagnostics"] if figs else []


def get_diagnostic_plot_specs() -> tuple[PlotSpec, ...]:
    """Return PlotSpec entries for data diagnostics without import cycles."""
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
