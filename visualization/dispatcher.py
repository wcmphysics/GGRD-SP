"""Registry-driven visualization dispatcher with True/False/'save_only'."""

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.common import GlobalConfig
from schemas.contracts import VisualizationInputs
from schemas.protocols import NamedFigure, RequiredInput
from schemas.reporting import (
    PlotMode,
    PlotTogglesConfig,
    is_plot_active,
    is_save_only_mode,
)
from visualization.common import save_figure
from visualization.diagnostic_specs import get_diagnostic_plot_specs
from visualization.plot_denoise_comparison import build_denoise_comparison_figures
from visualization.plot_energy_shift import build_energy_shift_diagnostic_figures
from visualization.plot_exploded_spectra import build_exploded_spectra_figures
from visualization.plot_gp_flux import (
    plot_gp_die_flux_timeline,
    plot_gp_flux_kernel_contributions,
)
from visualization.plot_intensity_timeline import (
    plot_flux_and_averaged_intensity_vs_time,
    plot_max_intensity_vs_time,
    plot_normalized_max_intensity_vs_time,
)
from visualization.plot_noise_analysis import (
    plot_denoise_atomic_percentage_mae,
    plot_denoise_spectrum_comparison,
    plot_gp_hyperparameter_convergence,
    plot_spectral_noise_analysis,
)
from visualization.plot_pairing import plot_pairing_timeline
from visualization.plot_prediction_comparison import (
    has_paired_split_session,
    plot_prediction_comparison,
)
from visualization.plot_quantification import (
    plot_atomic_percentage_distributions,
    plot_atomic_percentage_mae,
    plot_shirley_background,
)
from visualization.plot_ranked_spectrum_comparison import (
    plot_ranked_spectrum_comparison,
)
from visualization.plot_regional_distribution import (
    plot_regional_spectrum_distribution,
)
from visualization.plot_second_stage_comparison import (
    plot_second_stage_atomic_comparison,
    plot_second_stage_chebyshev_comparison,
    plot_second_stage_spectrum_comparison,
)
from visualization.plot_spectral import (
    plot_sliding_window_slices,
    plot_tool_comparison,
)
from visualization.plot_split_distribution import (
    plot_split_spectrum_distribution,
)
from visualization.plot_training import plot_training_history
from visualization.registry import (
    PLOT_REGISTRY,
    DispatchContext,
    PlotSpec,
    get_registered_plots,
    register_plot,
)

__all__ = [
    "DEFAULT_PLOT_TOGGLES",
    "VALID_SPLITS",
    "dispatch_visualizations",
    "run_stage14_visualization",
]

DEFAULT_PLOT_TOGGLES: dict[str, PlotMode] = PlotTogglesConfig().model_dump()
VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})


@dataclass(frozen=True)
class _StageEvalView:
    """Unified view of 1st- or 2nd-stage evaluation and quantification data."""

    data_original: SpectralDataBundle | None
    data_predicted: SpectralDataBundle | None
    data_standardized: SpectralDataBundle | None
    training_results: Any
    df_atomic: pd.DataFrame | None
    session_splits: dict[str, Any] | None
    matched_indices: dict[str, list[tuple[int, int, int]]] | None
    suffix: str


def _resolve_dispatch_context(cfg: dict[str, Any], *, save_figures: bool = True) -> DispatchContext:
    """Resolve shared defaults and output directory once per dispatch call."""
    global_defaults = GlobalConfig()
    pred_cmp = cfg.get("prediction_comparison")
    nested_die = pred_cmp.get("die") if isinstance(pred_cmp, Mapping) else None
    raw_die = cfg.get("die")
    die_val = raw_die if raw_die is not None else (nested_die if nested_die is not None else 0)
    return DispatchContext(
        source_tool=str(cfg.get("source_tool", global_defaults.source_tool)),
        target_tool=str(cfg.get("target_tool", global_defaults.target_tool)),
        example_region=str(cfg.get("example_region", global_defaults.example_region)),
        die=int(die_val),
        output_dir=str(cfg.get("output_directory", "output")),
        raw_config=cfg,
        save_figures=save_figures,
    )


def _extract_figure(result: Any) -> Any:
    """Extract Matplotlib Figure from a (fig, axes) tuple or direct Figure."""
    return result[0] if isinstance(result, tuple) else result


def _filter_split_candidates(
    df_meta: pd.DataFrame,
    die: int | None,
    region: str | None,
    require_noise_analysis: bool,
) -> pd.DataFrame | None:
    """Filter metadata rows to eligible split measurement candidates."""
    sub = df_meta
    if "split" in sub.columns:
        sub = sub[sub["split"].isin(VALID_SPLITS)]
    if die is not None and "die" in sub.columns:
        sub = sub[sub["die"] == die]
    if region is not None and "region" in sub.columns:
        sub = sub[sub["region"] == region]
    if not require_noise_analysis:
        return sub
    if "noise_analysis_index" not in sub.columns:
        return None
    return sub[sub["noise_analysis_index"].notna()]


def _select_random_split_measurement_id(
    df_meta: pd.DataFrame | None,
    *,
    die: int | None = None,
    region: str | None = None,
    require_noise_analysis: bool = False,
    rng: np.random.Generator | None = None,
) -> str | None:
    """Pick a random valid measurement_id from train/val/test splits."""
    if df_meta is None or df_meta.empty or "measurement_id" not in df_meta:
        return None
    sub = _filter_split_candidates(df_meta, die, region, require_noise_analysis)
    if sub is None:
        return None
    candidates = sub["measurement_id"].dropna().astype(str).unique()
    if len(candidates) == 0:
        return None
    generator = rng if rng is not None else np.random.default_rng()
    return str(generator.choice(candidates))


def _stage_views(inputs: VisualizationInputs, ctx: DispatchContext) -> list[_StageEvalView]:
    """Build evaluation views for 1st model and optional Stage 11 model."""
    views = [
        _StageEvalView(
            data_original=inputs.data_original,
            data_predicted=inputs.data_predicted,
            data_standardized=inputs.data_standardized,
            training_results=inputs.training_results,
            df_atomic=inputs.df_atomic_percentage_samples,
            session_splits=ctx.raw_config.get("session_splits"),
            matched_indices=inputs.matched_prediction_indices,
            suffix="",
        )
    ]
    has_second = (
        inputs.data_predicted_2nd is not None
        or inputs.data_standardized_2nd is not None
        or inputs.training_results_2nd is not None
        or inputs.df_atomic_percentage_samples_2nd is not None
    )
    if has_second:
        views.append(
            _StageEvalView(
                data_original=inputs.data_original_2nd or inputs.data_original,
                data_predicted=inputs.data_predicted_2nd,
                data_standardized=inputs.data_standardized_2nd,
                training_results=inputs.training_results_2nd,
                df_atomic=inputs.df_atomic_percentage_samples_2nd,
                session_splits=ctx.raw_config.get("session_splits_2nd"),
                matched_indices=inputs.matched_prediction_indices_2nd,
                suffix="_2nd_model",
            )
        )
    return views


def _build_pairing_timeline(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure 1-to-1 temporal pairing timeline figure."""
    result = plot_pairing_timeline(
        inputs.data_original.df_meta,
        plot_config={
            "source_tool": ctx.source_tool,
            "target_tool": ctx.target_tool,
        },
    )
    return [NamedFigure(stem="pairing_timeline", figure=_extract_figure(result), save_dpi=300, bbox_inches="tight")]


def _build_flux_and_intensity(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure total flux and averaged intensity timeline figure."""
    result = plot_flux_and_averaged_intensity_vs_time(
        inputs.data_original.df_meta,
        plot_config={
            "source_tool": ctx.source_tool,
            "target_tool": ctx.target_tool,
        },
    )
    return [NamedFigure(stem="flux_and_averaged_intensity", figure=_extract_figure(result), save_dpi=150)]


def _build_max_intensity(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure raw maximum intensity vs time figure."""
    orig = inputs.data_original
    result = plot_max_intensity_vs_time(
        orig.ary_intensity,
        orig.df_meta,
        plot_config={
            "region": ctx.example_region,
            "die": ctx.die,
            "hue": "tool",
        },
    )
    return [NamedFigure(stem="max_intensity", figure=_extract_figure(result), save_dpi=150)]


def _build_normalized_max_intensity(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure die-flux-normalized maximum intensity vs time figure."""
    orig = inputs.data_original
    result = plot_normalized_max_intensity_vs_time(
        orig.ary_intensity,
        orig.df_meta,
        plot_config={
            "region": ctx.example_region,
            "die": ctx.die,
            "hue": "tool",
            "normalization_mode": "die_total_flux",
        },
    )
    return [NamedFigure(stem="normalized_max_intensity", figure=_extract_figure(result), save_dpi=150)]


def _build_gp_timeline(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure GP die-flux prediction timeline figure."""
    assert inputs.gp_result is not None
    gp_flux_cfg = dict(ctx.raw_config.get("gp_flux_config") or {})
    result = plot_gp_die_flux_timeline(inputs.gp_result, gp_flux_cfg)
    return [NamedFigure(stem="gp_die_flux_timeline", figure=_extract_figure(result), save_dpi=150)]


def _build_gp_kernel_contributions(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure GP posterior mean kernel contributions figure."""
    assert inputs.gp_result is not None
    result = plot_gp_flux_kernel_contributions(inputs.gp_result, {})
    return [NamedFigure(stem="gp_die_flux_kernel_contributions", figure=_extract_figure(result), save_dpi=150)]


def _build_energy_shift(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure cross-tool binding-energy shift diagnostic figures."""
    if inputs.df_peak_energy_shifts is None or inputs.df_peak_energy_shifts.empty:
        return []
    return build_energy_shift_diagnostic_figures(inputs.df_peak_energy_shifts, plot_config={})


def _build_tool_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure source-vs-target tool overlay figure."""
    orig = inputs.data_original
    result = plot_tool_comparison(
        orig.ary_intensity,
        orig.ary_energy,
        orig.df_meta,
        plot_config={
            "tools": (ctx.source_tool, ctx.target_tool),
            "region": ctx.example_region,
            "die": ctx.die,
        },
    )
    return [NamedFigure(stem="tool_comparison", figure=_extract_figure(result), save_dpi=150)]


def _build_shirley_background(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure Shirley background overlay figure."""
    if inputs.shirley_background_plot is None:
        return []
    result = plot_shirley_background(inputs.shirley_background_plot, plot_config={})
    return [NamedFigure(stem="shirley_background", figure=_extract_figure(result), save_dpi=150)]


def _resolve_noise_plot_config(cfg: dict[str, Any], df_meta: pd.DataFrame) -> dict[str, Any]:
    """Ensure noise_plot_config example has a valid split measurement_id."""
    noise_plot_cfg = dict(cfg.get("noise_plot_config") or {})
    raw_seed = cfg.get("seed")
    if raw_seed is not None and not isinstance(raw_seed, bool):
        noise_plot_cfg.setdefault("seed", int(raw_seed))
    example = noise_plot_cfg.get("example")
    if isinstance(example, dict) and example.get("measurement_id") is None:
        eff_seed = noise_plot_cfg.get("seed")
        raw_rng = noise_plot_cfg.get("rng")
        rng = (
            raw_rng
            if isinstance(raw_rng, np.random.Generator)
            else (
                np.random.default_rng(int(eff_seed))
                if eff_seed is not None and not isinstance(eff_seed, bool)
                else np.random.default_rng()
            )
        )
        meas_id = _select_random_split_measurement_id(
            df_meta,
            die=example.get("die"),
            region=example.get("region"),
            require_noise_analysis=True,
            rng=rng,
        )
        if meas_id is not None:
            noise_plot_cfg["example"] = {**example, "measurement_id": meas_id}
    return noise_plot_cfg


def _build_spectral_noise_analysis(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure Stage 4a spectral noise analysis figures."""
    assert inputs.noise_analysis is not None
    orig = inputs.data_original
    sig, noise = inputs.noise_analysis
    noise_plot_cfg = _resolve_noise_plot_config(ctx.raw_config, orig.df_meta)
    figs = plot_spectral_noise_analysis(
        (orig.ary_intensity, orig.ary_energy, orig.df_meta, sig, noise),
        noise_plot_cfg,
    )
    return [
        NamedFigure(stem=name, figure=fig, save_dpi=150, rendered_name="spectral_noise_analysis")
        for name, fig in figs.items()
    ]


def _build_gp_hyperparameter_convergence(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure GP noise hyperparameter convergence figure."""
    if inputs.gp_hyperparameter_convergence is None:
        return []
    fig = plot_gp_hyperparameter_convergence(inputs.gp_hyperparameter_convergence, plot_config={})
    return [NamedFigure(stem="gp_hyperparameter_convergence", figure=fig, save_dpi=300)]


def _build_sliding_window_slices(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure sliding-window slice decomposition figure."""
    if inputs.sliding_window_plot is None:
        return []
    result = plot_sliding_window_slices(inputs.sliding_window_plot, plot_config={})
    return [NamedFigure(stem="sliding_window_slices", figure=_extract_figure(result), save_dpi=150)]


def _build_denoise_spectrum_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure raw-vs-denoised spectrum overlay figure."""
    assert inputs.denoise_intensity_pair is not None
    orig = inputs.data_original
    denoise_plot_cfg = ctx.raw_config.get("denoise_plot_config") or {}
    result = plot_denoise_spectrum_comparison(
        inputs.denoise_intensity_pair,
        orig.ary_energy,
        orig.df_meta,
        plot_config={
            "die": ctx.die,
            **denoise_plot_cfg,
        },
    )
    return [NamedFigure(stem="denoise_spectrum_comparison", figure=_extract_figure(result), save_dpi=150)]


def _build_denoise_atomic_mae(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure de-noising atomic-% MAE boxplot figure."""
    assert inputs.df_denoise_atomic_samples is not None
    result = plot_denoise_atomic_percentage_mae(inputs.df_denoise_atomic_samples, plot_config={})
    return [NamedFigure(stem="denoise_atomic_percentage_mae", figure=_extract_figure(result), save_dpi=150)]


def _build_denoise_comparison(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure multi-method Fourier/Savgol/Wavelet comparison figures."""
    if inputs.denoise_comparison is None:
        return []
    return [
        NamedFigure(
            stem=nf.stem,
            figure=nf.figure,
            save_dpi=nf.save_dpi,
            bbox_inches=nf.bbox_inches,
            rendered_name="denoise_comparison",
        )
        for nf in build_denoise_comparison_figures(inputs.denoise_comparison)
    ]


def _build_training_history(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure training loss history figures for Stage 9 and Stage 11."""
    named: list[NamedFigure] = []
    for view in _stage_views(inputs, ctx):
        if view.training_results is None or not view.training_results.histories:
            continue
        result = plot_training_history(view.training_results.histories, plot_config={})
        named.append(NamedFigure(stem=f"training_history{view.suffix}", figure=_extract_figure(result), save_dpi=150))
    return named


def _build_stage_prediction_splits(
    view: _StageEvalView,
    ctx: DispatchContext,
    pred_cmp_cfg: dict[str, Any],
) -> list[NamedFigure]:
    """Build pure train/val/test prediction comparison figures for one stage."""
    if view.data_original is None or view.data_predicted is None:
        return []
    cmp_die = int(pred_cmp_cfg.get("die", ctx.die))
    meas_ids_map = pred_cmp_cfg.get("measurement_ids") or {}
    named: list[NamedFigure] = []
    for split_name in ("train", "val", "test"):
        chosen_meas = meas_ids_map.get(split_name) or pred_cmp_cfg.get("measurement_id")
        if chosen_meas is None and not has_paired_split_session(
            view.data_original.df_meta,
            view.data_predicted.df_meta,
            view.session_splits,
            split_name,
        ):
            continue
        cmp_plot_cfg: dict[str, Any] = {
            "session_splits": view.session_splits,
            "matched_indices": view.matched_indices,
            "die": cmp_die,
            "split": split_name,
            "error_ylim_min": float(pred_cmp_cfg.get("error_ylim_min", 10.0)),
            "use_original_intensity": bool(pred_cmp_cfg.get("use_original_intensity", False)),
        }
        if chosen_meas is not None:
            cmp_plot_cfg["measurement_id"] = str(chosen_meas)
        result = plot_prediction_comparison(view.data_original, view.data_predicted, config=cmp_plot_cfg)
        named.append(
            NamedFigure(
                stem=f"prediction_comparison_{split_name}{view.suffix}",
                figure=_extract_figure(result),
                save_dpi=150,
                rendered_name=f"prediction_comparison{view.suffix}",
            )
        )
    return named


def _build_prediction_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure per-split prediction comparisons for Stage 9 and 11."""
    pred_cmp_cfg = ctx.raw_config.get("prediction_comparison") or {}
    named: list[NamedFigure] = []
    for view in _stage_views(inputs, ctx):
        if view.data_original is None or view.data_predicted is None or view.matched_indices is None:
            continue
        named.extend(_build_stage_prediction_splits(view, ctx, pred_cmp_cfg))
    return named


def _build_regional_spectrum_distribution(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure regional spectrum distribution figures for Stage 9 and 11."""
    named: list[NamedFigure] = []
    for view in _stage_views(inputs, ctx):
        if view.data_original is None or view.data_predicted is None or view.matched_indices is None:
            continue
        result = plot_regional_spectrum_distribution(
            view.data_original,
            view.data_predicted,
            config={
                "split": "test",
                "matched_indices": view.matched_indices,
            },
        )
        named.append(
            NamedFigure(
                stem=f"regional_spectrum_distribution{view.suffix}",
                figure=_extract_figure(result),
                save_dpi=300,
            )
        )
    return named


def _build_split_spectrum_distribution(inputs: VisualizationInputs, _ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure train/val/test spectral distribution comparison figure."""
    result = plot_split_spectrum_distribution(inputs.data_original, config={})
    return [NamedFigure(stem="split_spectrum_distribution", figure=_extract_figure(result), save_dpi=300)]


def _atomic_base_plot_config(ctx: DispatchContext) -> dict[str, Any]:
    """Build shared splits filter option for atomic-% plots."""
    atomic_cfg = ctx.raw_config.get("atomic_percentage") or {}
    splits = atomic_cfg.get("splits")
    return {"splits": list(splits)} if splits is not None else {}


def _build_atomic_percentage_distributions(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure atomic-% distribution boxplots for Stage 9 and 11."""
    base_cfg = _atomic_base_plot_config(ctx)
    named: list[NamedFigure] = []
    for view in _stage_views(inputs, ctx):
        if view.df_atomic is None:
            continue
        result = plot_atomic_percentage_distributions(view.df_atomic, plot_config={**base_cfg})
        named.append(
            NamedFigure(
                stem=f"atomic_percentage_distributions{view.suffix}",
                figure=_extract_figure(result),
                save_dpi=150,
            )
        )
    return named


def _build_atomic_percentage_mae(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure atomic-% MAE charts for Stage 9 and Stage 11."""
    base_cfg = _atomic_base_plot_config(ctx)
    named: list[NamedFigure] = []
    for view in _stage_views(inputs, ctx):
        if view.df_atomic is None:
            continue
        result = plot_atomic_percentage_mae(view.df_atomic, plot_config={**base_cfg})
        named.append(
            NamedFigure(stem=f"atomic_percentage_mae{view.suffix}", figure=_extract_figure(result), save_dpi=150)
        )
    return named


def _build_single_second_stage_spectrum_split(
    inputs: VisualizationInputs,
    ctx: DispatchContext,
    split_name: str,
    cmp_die: int,
    use_raw: bool,
) -> NamedFigure | None:
    """Build pure raw 1st-vs-2nd spectrum and error figure for one split."""
    orig_2nd = inputs.data_original_2nd or inputs.data_original
    splits_2nd = ctx.raw_config.get("session_splits_2nd")
    if (
        inputs.data_predicted is None
        or inputs.data_predicted_2nd is None
        or not has_paired_split_session(
            orig_2nd.df_meta,
            inputs.data_predicted_2nd.df_meta,
            splits_2nd,
            split_name,
        )
    ):
        return None
    plot_cfg: dict[str, Any] = {
        "session_splits": splits_2nd,
        "matched_indices_1st": inputs.matched_prediction_indices,
        "matched_indices_2nd": inputs.matched_prediction_indices_2nd,
        "die": cmp_die,
        "split": split_name,
        "use_original_intensity": use_raw,
    }
    result = plot_second_stage_spectrum_comparison(
        orig_2nd,
        inputs.data_predicted,
        inputs.data_predicted_2nd,
        config=plot_cfg,
    )
    return NamedFigure(
        stem=f"second_stage_spectrum_comparison_{split_name}",
        figure=_extract_figure(result),
        save_dpi=150,
    )


def _build_second_stage_spectrum_splits(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure raw 1st-vs-2nd spectrum and error comparisons across splits."""
    if (
        inputs.data_predicted is None
        or inputs.data_predicted_2nd is None
        or inputs.matched_prediction_indices is None
        or inputs.matched_prediction_indices_2nd is None
    ):
        return []
    pred_cmp_cfg = ctx.raw_config.get("prediction_comparison") or {}
    cmp_die = int(pred_cmp_cfg.get("die", ctx.die))
    use_raw = bool(pred_cmp_cfg.get("use_original_intensity", True))
    named: list[NamedFigure] = []
    for split_name in ("train", "val", "test"):
        nf = _build_single_second_stage_spectrum_split(inputs, ctx, split_name, cmp_die, use_raw)
        if nf is not None:
            named.append(nf)
    return named


def _build_second_stage_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure Stage 14 1st-vs-2nd AT%, Chebyshev, and spectrum figures."""
    if inputs.data_predicted_2nd is None:
        return []
    named: list[NamedFigure] = []
    if (
        inputs.df_atomic_percentage_samples_1st_on_2nd is not None
        and inputs.df_atomic_percentage_samples_2nd is not None
    ):
        res_at = plot_second_stage_atomic_comparison(
            inputs.df_atomic_percentage_samples_1st_on_2nd,
            inputs.df_atomic_percentage_samples_2nd,
            plot_config={},
        )
        named.append(
            NamedFigure(
                stem="second_stage_atomic_percentage_comparison",
                figure=_extract_figure(res_at),
                save_dpi=150,
            )
        )
    else:
        warnings.warn(
            "second_stage_comparison skipped atomic percentage plot because "
            "1st-on-2nd or 2nd atomic sample tables are missing.",
            UserWarning,
            stacklevel=2,
        )
    if inputs.df_metrics_1st_on_2nd is not None and inputs.df_metrics_2nd is not None:
        res_ch = plot_second_stage_chebyshev_comparison(
            inputs.df_metrics_1st_on_2nd,
            inputs.df_metrics_2nd,
            plot_config={},
        )
        named.append(
            NamedFigure(
                stem="second_stage_chebyshev_comparison",
                figure=_extract_figure(res_ch),
                save_dpi=150,
            )
        )
    else:
        warnings.warn(
            "second_stage_comparison skipped Chebyshev plot because 1st-on-2nd or 2nd metric tables are missing.",
            UserWarning,
            stacklevel=2,
        )
    named.extend(_build_second_stage_spectrum_splits(inputs, ctx))
    return named


def _resolve_ranked_dispatch_payload(
    inputs: VisualizationInputs,
) -> (
    tuple[
        SpectralDataBundle,
        pd.DataFrame | None,
        pd.DataFrame | None,
        pd.DataFrame | None,
        pd.DataFrame | None,
        bool,
    ]
    | None
):
    """Resolve 1st-only or 2nd-stage tables for ranked_spectrum_comparison."""
    has_second = inputs.data_predicted_2nd is not None
    orig = (inputs.data_original_2nd or inputs.data_original) if has_second else inputs.data_original
    df_at_1st = inputs.df_atomic_percentage_samples_1st_on_2nd if has_second else inputs.df_atomic_percentage_samples
    df_at_2nd = inputs.df_atomic_percentage_samples_2nd if has_second else None
    missing_second = has_second and (df_at_2nd is None or inputs.matched_prediction_indices_2nd is None)
    if (
        inputs.data_predicted is None
        or inputs.matched_prediction_indices is None
        or df_at_1st is None
        or missing_second
    ):
        return None
    df_m1 = inputs.df_metrics_1st_on_2nd if has_second else inputs.df_metrics_1st
    df_m2 = inputs.df_metrics_2nd if has_second else None
    return orig, df_at_1st, df_at_2nd, df_m1, df_m2, has_second


def _build_ranked_spectrum_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure Bottom/Middle/Top ranked test spectrum triptych."""
    resolved = _resolve_ranked_dispatch_payload(inputs)
    if resolved is None or inputs.data_predicted is None:
        warnings.warn(
            "ranked_spectrum_comparison plot is enabled, but required "
            "prediction or atomic percentage tables are missing; skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []
    orig, df_at_1st, df_at_2nd, df_m1, df_m2, has_second = resolved
    assert df_at_1st is not None
    ranked_cfg = ctx.raw_config.get("ranked_spectrum_comparison") or {}
    plot_cfg: dict[str, Any] = {
        "die": ranked_cfg.get("die", 0),
        "major_element": ranked_cfg.get("major_element"),
        "measurement_ids": dict(ranked_cfg.get("measurement_ids") or {}),
        "use_original_intensity": ranked_cfg.get("use_original_intensity", False),
        "matched_indices_1st": inputs.matched_prediction_indices,
        "matched_indices_2nd": inputs.matched_prediction_indices_2nd,
        "split": "test",
    }
    result = plot_ranked_spectrum_comparison(
        orig,
        inputs.data_predicted,
        df_atomic_1st=df_at_1st,
        data_predicted_2nd=inputs.data_predicted_2nd if has_second else None,
        df_atomic_2nd=df_at_2nd,
        df_metrics_1st=df_m1,
        df_metrics_2nd=df_m2,
        config=plot_cfg,
    )
    return [
        NamedFigure(
            stem="ranked_spectrum_comparison_test",
            figure=_extract_figure(result),
            save_dpi=150,
            rendered_name="ranked_spectrum_comparison",
        )
    ]


def _build_exploded_spectrum_view(inputs: VisualizationInputs, ctx: DispatchContext) -> list[NamedFigure]:
    """Build pure chronological exploded standardized spectra per group."""
    exp_cfg = ctx.raw_config.get("exploded_spectrum_view") or {}
    named: list[NamedFigure] = []
    for view in _stage_views(inputs, ctx):
        if view.data_standardized is None:
            warnings.warn(
                "exploded_spectrum_view plot is enabled, but standardized "
                f"spectra are missing for view '{view.suffix or 'primary'}'; "
                "skipping.",
                UserWarning,
                stacklevel=2,
            )
            continue
        named.extend(
            build_exploded_spectra_figures(
                view.data_standardized,
                plot_config={
                    "die": exp_cfg.get("die", ctx.die),
                    "mode": exp_cfg.get("mode", "difference"),
                    "difference_scale": exp_cfg.get("difference_scale", 1.0),
                    "offset_ratio": exp_cfg.get("offset_ratio", 0.45),
                    "invert_x": exp_cfg.get("invert_x", True),
                    "tools": (ctx.source_tool, ctx.target_tool),
                    "filename_suffix": view.suffix,
                    "peak_energies_ev": exp_cfg.get("peak_energies_ev"),
                },
            )
        )
    return named


def _register_builtin_plots() -> None:
    """Populate PLOT_REGISTRY with all 26 pure build_figures PlotSpecs."""
    gp_req = (
        RequiredInput(
            attr="gp_result",
            feature_label="GPFluxResult is",
            config_hint="set global.apply_gp_flux: true",
        ),
    )
    noise_req = (
        RequiredInput(
            attr="noise_analysis",
            feature_label="noise analysis results are",
            config_hint="set global.apply_noise_analysis: true",
        ),
    )
    denoise_spec_req = (
        RequiredInput(
            attr="denoise_intensity_pair",
            feature_label="denoised spectra are",
            config_hint="set global.apply_denoise: true",
        ),
    )
    denoise_at_req = (
        RequiredInput(
            attr="df_denoise_atomic_samples",
            feature_label="denoised atomic-% samples are",
            config_hint="set global.apply_denoise: true",
        ),
    )
    second_stage_req = (
        RequiredInput(
            attr="data_predicted_2nd",
            feature_label="2nd-stage predictions are",
            config_hint="enable second_stage.enabled: true",
        ),
    )
    builtins: tuple[tuple[str, Any, int, tuple[RequiredInput, ...]], ...] = (
        ("pairing_timeline", _build_pairing_timeline, 10, ()),
        ("flux_and_averaged_intensity", _build_flux_and_intensity, 20, ()),
        ("max_intensity", _build_max_intensity, 30, ()),
        ("normalized_max_intensity", _build_normalized_max_intensity, 40, ()),
        ("gp_die_flux_timeline", _build_gp_timeline, 50, gp_req),
        ("gp_die_flux_kernel_contributions", _build_gp_kernel_contributions, 60, gp_req),
        ("energy_shift_diagnostics", _build_energy_shift, 70, ()),
        ("exploded_spectrum_view", _build_exploded_spectrum_view, 95, ()),
        ("tool_comparison", _build_tool_comparison, 100, ()),
        ("shirley_background", _build_shirley_background, 110, ()),
        ("spectral_noise_analysis", _build_spectral_noise_analysis, 120, noise_req),
        ("gp_hyperparameter_convergence", _build_gp_hyperparameter_convergence, 130, ()),
        ("sliding_window_slices", _build_sliding_window_slices, 140, ()),
        ("denoise_spectrum_comparison", _build_denoise_spectrum_comparison, 150, denoise_spec_req),
        ("denoise_atomic_percentage_mae", _build_denoise_atomic_mae, 160, denoise_at_req),
        ("denoise_comparison", _build_denoise_comparison, 170, ()),
        ("training_history", _build_training_history, 200, ()),
        ("prediction_comparison", _build_prediction_comparison, 210, ()),
        ("regional_spectrum_distribution", _build_regional_spectrum_distribution, 220, ()),
        ("split_spectrum_distribution", _build_split_spectrum_distribution, 230, ()),
        ("atomic_percentage_distributions", _build_atomic_percentage_distributions, 240, ()),
        ("atomic_percentage_mae", _build_atomic_percentage_mae, 250, ()),
        ("second_stage_comparison", _build_second_stage_comparison, 260, second_stage_req),
        ("ranked_spectrum_comparison", _build_ranked_spectrum_comparison, 265, ()),
    )
    for name, fn, order, reqs in builtins:
        register_plot(PlotSpec(name=name, build_figures=fn, required_inputs=reqs, order=order))
    for spec in get_diagnostic_plot_specs():
        register_plot(spec)


_register_builtin_plots()


def _merge_plot_specs(
    extra_specs: Sequence[PlotSpec] | None,
) -> tuple[PlotSpec, ...]:
    """Merge built-in registry specs with optional caller-provided specs."""
    if not extra_specs:
        return get_registered_plots()
    merged = {spec.name: spec for spec in PLOT_REGISTRY.values()}
    for spec in extra_specs:
        if not isinstance(spec, PlotSpec):
            raise TypeError(f"extra_specs entries must be PlotSpec instances, got {type(spec).__name__}.")
        merged[spec.name] = spec
    return tuple(sorted(merged.values(), key=lambda s: (s.order, s.name)))


def _resolve_plot_toggles(
    raw_overrides: dict[str, Any],
    extra_specs: Sequence[PlotSpec] | None,
) -> dict[str, PlotMode]:
    """Validate toggle keys against registry specs and merge defaults."""
    known_keys = set(DEFAULT_PLOT_TOGGLES) | set(PLOT_REGISTRY) | {spec.name for spec in (extra_specs or ())}
    unknown_keys = set(raw_overrides) - known_keys
    if unknown_keys:
        raise ValueError(f"Unknown plot toggle key(s): {sorted(unknown_keys)}. Expected keys in {sorted(known_keys)}.")
    merged = {**DEFAULT_PLOT_TOGGLES, **raw_overrides}
    for mode in merged.values():
        is_plot_active(mode)
    return merged


def _check_required_inputs(spec: PlotSpec, pipeline_data: VisualizationInputs) -> bool:
    """Emit centralized UserWarning and return False when a declared input is missing."""
    for req in spec.required_inputs:
        val = getattr(pipeline_data, req.attr, None)
        missing = val is None or (isinstance(val, pd.DataFrame) and val.empty)
        if missing:
            warnings.warn(
                f"{spec.name} plot is enabled, but {req.feature_label} unavailable ({req.config_hint}); skipping.",
                UserWarning,
                stacklevel=3,
            )
            return False
    return True


def _persist_named_figures(figures: list[NamedFigure], output_dir: str, *, save_figures: bool) -> list[str]:
    """Centralize figure persistence in dispatcher, keeping builders pure."""
    names: list[str] = []
    seen: set[str] = set()
    for item in figures:
        if save_figures:
            save_figure(
                item.figure,
                {"save_path": f"{output_dir}/{item.stem}.png"},
                default_dpi=item.save_dpi or 150,
                bbox_inches=item.bbox_inches,
            )
        logical = item.rendered_name or item.stem
        if logical not in seen:
            seen.add(logical)
            names.append(logical)
    return names


def _execute_plot_spec(
    spec: PlotSpec,
    pipeline_data: VisualizationInputs,
    ctx: DispatchContext,
    *,
    save_figures: bool,
) -> list[str]:
    """Run one PlotSpec via pure build_figures or legacy render_fn."""
    if not _check_required_inputs(spec, pipeline_data):
        return []
    if spec.build_figures is not None:
        return _persist_named_figures(spec.build_figures(pipeline_data, ctx), ctx.output_dir, save_figures=save_figures)
    assert spec.render_fn is not None
    return spec.render_fn(pipeline_data, ctx)


def dispatch_visualizations(
    pipeline_data: VisualizationInputs,
    config: dict[str, Any] | None = None,
    *,
    extra_specs: Sequence[PlotSpec] | None = None,
    save_figures: bool = True,
) -> list[str]:
    """Execute active diagnostic plots honoring True / False / 'save_only'."""
    if not isinstance(pipeline_data, VisualizationInputs):
        raise TypeError(
            f"dispatch_visualizations requires a VisualizationInputs instance, got {type(pipeline_data).__name__}."
        )
    cfg = config or {}
    global_mode = cfg.get("show_plots", True)
    if not is_plot_active(global_mode):
        return []

    plot_toggles = _resolve_plot_toggles(cfg.get("plots") or {}, extra_specs)
    ctx = _resolve_dispatch_context(cfg, save_figures=save_figures)
    rendered: list[str] = []

    # Render active specs in order and close figures immediately on save_only.
    for spec in _merge_plot_specs(extra_specs):
        mode = plot_toggles.get(spec.name, False)
        if not is_plot_active(mode):
            continue
        existing_figs = set(plt.get_fignums())
        save_only = is_save_only_mode(global_mode, mode)
        succeeded = False
        try:
            names = _execute_plot_spec(spec, pipeline_data, ctx, save_figures=save_figures)
            succeeded = True
        finally:
            if save_only or not succeeded:
                for fignum in set(plt.get_fignums()) - existing_figs:
                    plt.close(fignum)
        rendered.extend(names)

    return rendered


def run_stage14_visualization(
    pipeline_data: VisualizationInputs,
    config: Mapping[str, Any] | None = None,
) -> list[str]:
    """Dispatch Stage 14 visualizations and handle final figure display."""
    cfg = dict(config) if config is not None else {}
    global_mode = cfg.get("show_plots", True)
    if not is_plot_active(global_mode):
        return []
    print("\n=== Stage 14: Diagnostic Visualization Dispatching ===")
    print("Generating demonstration plots via dispatcher...")
    rendered = dispatch_visualizations(pipeline_data, config=cfg)
    if plt.get_fignums():
        print("Showing plots (close plot windows to finish execution)...")
        plt.show()
    elif not rendered:
        print("No active plots produced figures.")
    else:
        print("All active plots were saved without display (save_only mode).")
    return rendered
