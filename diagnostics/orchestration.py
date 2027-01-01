"""Data-diagnostic compute orchestration returning typed Stage 14 payloads."""

from collections.abc import Mapping
from typing import Any

import pandas as pd

from diagnostics.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_ratio_variance_decomposition,
    compute_spot_distance_spread_summary,
)
from schemas.bundle import SpectralDataBundle
from schemas.common import GlobalConfig
from schemas.contracts import DiagnosticsRequest, DiagnosticsResult
from utility.region_resolution import (
    resolve_non_anchor_regions,
    resolve_regions,
)

__all__ = [
    "DIAGNOSTIC_ANALYZER_REGISTRY",
    "run_data_diagnostics",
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


def _build_ratio_cfg(base_cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Build config dict for compute_paired_intensity_ratios."""
    global_defaults = GlobalConfig()
    metric = str(overrides.get("metric", "peak"))
    ratio_cfg: dict[str, Any] = {
        "source_tool": str(base_cfg.get("source_tool", global_defaults.source_tool)),
        "example_region": str(base_cfg.get("example_region", global_defaults.example_region)),
        "die": int(base_cfg.get("die", 0)),
        **overrides,
        "excursion_metric": str(overrides.get("excursion_metric", metric)),
    }
    if base_cfg.get("quantification_config") is not None:
        ratio_cfg.setdefault("quantification_config", base_cfg["quantification_config"])
    return ratio_cfg


def _compute_paired_ratio_tables(
    bundle: SpectralDataBundle,
    cfg: dict[str, Any],
    ratio_ov: dict[str, Any],
    overlap_ov: dict[str, Any],
    *,
    run_ratio: bool,
    run_overlap: bool,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Compute paired ratio tables, sharing one pass when signatures match."""
    if run_ratio and run_overlap and _ratio_signature(ratio_ov) == _ratio_signature(overlap_ov):
        shared = compute_paired_intensity_ratios(bundle, config=_build_ratio_cfg(cfg, ratio_ov))
        return shared, shared

    df_ratio = compute_paired_intensity_ratios(bundle, config=_build_ratio_cfg(cfg, ratio_ov)) if run_ratio else None
    df_overlap = (
        compute_paired_intensity_ratios(bundle, config=_build_ratio_cfg(cfg, overlap_ov)) if run_overlap else None
    )
    return df_ratio, df_overlap


def _compute_variance_table(df_ratios: pd.DataFrame, ratio_ov: dict[str, Any]) -> pd.DataFrame:
    """Compute progressive R^2 variance decomposition for ratio suite."""
    target_reg, _ = resolve_regions(df_ratios, ratio_ov)
    return compute_ratio_variance_decomposition(
        df_ratios,
        config={
            "target_region": target_reg,
            "metric": str(ratio_ov.get("metric", "peak")),
            "ridge_alpha": float(ratio_ov.get("ridge_alpha", 1.0)),
            "n_splits": int(ratio_ov.get("n_splits", 5)),
        },
    )


def _compute_overlap_spread_summaries(
    df_overlap_ratios: pd.DataFrame, overlap_ov: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Compute per-region spot-distance spread tables for overlap plots."""
    metric = str(overlap_ov.get("metric", "peak"))
    _, anchor_reg = resolve_regions(df_overlap_ratios, overlap_ov)
    plot_regions = resolve_non_anchor_regions(df_overlap_ratios, anchor_reg, overlap_ov)
    return {
        region: compute_spot_distance_spread_summary(
            df_overlap_ratios,
            config={**overlap_ov, "target_region": region, "metric": metric},
        )
        for region in plot_regions
    }


def _has_rows(df: pd.DataFrame | None) -> bool:
    """Return True when df is a non-empty DataFrame."""
    return df is not None and not df.empty


def run_data_diagnostics(
    bundle: SpectralDataBundle,
    config: dict[str, Any] | None = None,
    *,
    run_ratio: bool = True,
    run_overlap: bool = True,
) -> DiagnosticsResult:
    """Compute diagnostic tables for intensity-ratio and spot-overlap plots."""
    if not (run_ratio or run_overlap):
        return DiagnosticsResult()
    if "target_spectrum_index" not in bundle.df_meta.columns:
        return DiagnosticsResult()

    cfg = config or {}
    ratio_ov = cfg.get("intensity_ratio_diagnostics") or {}
    overlap_ov = cfg.get("spot_overlap_diagnostics") or {}

    df_ratio, df_overlap = _compute_paired_ratio_tables(
        bundle,
        cfg,
        ratio_ov,
        overlap_ov,
        run_ratio=run_ratio,
        run_overlap=run_overlap,
    )
    df_r2 = _compute_variance_table(df_ratio, ratio_ov) if run_ratio and _has_rows(df_ratio) else None
    spread_summaries = (
        _compute_overlap_spread_summaries(df_overlap, overlap_ov) if run_overlap and _has_rows(df_overlap) else None
    )
    return DiagnosticsResult(
        df_intensity_ratios=df_ratio,
        df_overlap_ratios=df_overlap,
        df_variance_decomposition=df_r2,
        spot_spread_summaries=spread_summaries,
        artifacts={
            "intensity_ratios": df_ratio,
            "overlap_ratios": df_overlap,
            "variance_decomposition": df_r2,
            "spot_spread_summaries": spread_summaries,
        },
    )


class _IntensityRatioAnalyzer:
    """Registered DiagnosticAnalyzer for paired ratios and spot overlap."""

    name: str = "intensity_ratio_and_overlap"
    trigger_plots: frozenset[str] = frozenset({"intensity_ratio_diagnostics", "spot_overlap_diagnostics"})

    def analyze(
        self,
        bundle: SpectralDataBundle,
        request: DiagnosticsRequest,
    ) -> Mapping[str, Any]:
        """Run ratio and spot-overlap diagnostics for requested plots."""
        run_ratio = "intensity_ratio_diagnostics" in request.active_plots
        run_overlap = "spot_overlap_diagnostics" in request.active_plots
        res = run_data_diagnostics(
            bundle,
            dict(request.config),
            run_ratio=run_ratio,
            run_overlap=run_overlap,
        )
        return dict(res.artifacts)


DIAGNOSTIC_ANALYZER_REGISTRY: dict[str, Any] = {
    "intensity_ratio_and_overlap": _IntensityRatioAnalyzer(),
}
