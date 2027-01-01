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
from schemas.protocols import NamedFigure
from schemas.reporting import (
    PlotMode,
    PlotTogglesConfig,
    is_plot_active,
    is_save_only_mode,
)
from visualization.common import save_figure
from visualization.diagnostic_specs import get_diagnostic_plot_specs
from visualization.plot_denoise_comparison import plot_denoise_comparison
from visualization.plot_energy_shift import plot_energy_shift_diagnostics
from visualization.plot_exploded_spectra import plot_exploded_spectra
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


def _save_path_kwargs(ctx: DispatchContext, filename: str) -> dict[str, str]:
    """Return save_path kwarg only when figure persistence is enabled."""
    return {"save_path": f"{ctx.output_dir}/{filename}"} if ctx.save_figures else {}


def _output_dir_kwargs(ctx: DispatchContext, key: str = "output_dir") -> dict[str, str]:
    """Return output directory kwarg only when figure persistence is enabled."""
    return {key: ctx.output_dir} if ctx.save_figures else {}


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


def _render_pairing_timeline(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render 1-to-1 temporal pairing timeline."""
    plot_pairing_timeline(
        inputs.data_original.df_meta,
        plot_config={
            "source_tool": ctx.source_tool,
            "target_tool": ctx.target_tool,
            **_save_path_kwargs(ctx, "pairing_timeline.png"),
        },
    )
    return ["pairing_timeline"]


def _render_flux_and_intensity(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render total flux and averaged intensity timeline."""
    plot_flux_and_averaged_intensity_vs_time(
        inputs.data_original.df_meta,
        plot_config={
            "source_tool": ctx.source_tool,
            "target_tool": ctx.target_tool,
            **_save_path_kwargs(ctx, "flux_and_averaged_intensity.png"),
        },
    )
    return ["flux_and_averaged_intensity"]


def _render_max_intensity(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render raw maximum intensity vs time."""
    orig = inputs.data_original
    plot_max_intensity_vs_time(
        orig.ary_intensity,
        orig.df_meta,
        plot_config={
            "region": ctx.example_region,
            "die": ctx.die,
            "hue": "tool",
            **_save_path_kwargs(ctx, "max_intensity.png"),
        },
    )
    return ["max_intensity"]


def _render_normalized_max_intensity(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render die-flux-normalized maximum intensity vs time."""
    orig = inputs.data_original
    plot_normalized_max_intensity_vs_time(
        orig.ary_intensity,
        orig.df_meta,
        plot_config={
            "region": ctx.example_region,
            "die": ctx.die,
            "hue": "tool",
            "normalization_mode": "die_total_flux",
            **_save_path_kwargs(ctx, "normalized_max_intensity.png"),
        },
    )
    return ["normalized_max_intensity"]


def _render_gp_timeline(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render GP die-flux prediction timeline when GPFluxResult is present."""
    if inputs.gp_result is None:
        warnings.warn(
            "gp_die_flux_timeline plot is enabled, but GPFluxResult is "
            "unavailable (set global.apply_gp_flux: true); skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []
    gp_flux_cfg = ctx.raw_config.get("gp_flux_config") or {}
    plot_gp_die_flux_timeline(
        inputs.gp_result,
        {**gp_flux_cfg, **_save_path_kwargs(ctx, "gp_die_flux_timeline.png")},
    )
    return ["gp_die_flux_timeline"]


def _render_gp_kernel_contributions(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render GP posterior mean kernel contributions when present."""
    if inputs.gp_result is None:
        warnings.warn(
            "gp_die_flux_kernel_contributions plot is enabled, but "
            "GPFluxResult is unavailable (set global.apply_gp_flux: true); "
            "skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []
    plot_gp_flux_kernel_contributions(
        inputs.gp_result,
        _save_path_kwargs(ctx, "gp_die_flux_kernel_contributions.png"),
    )
    return ["gp_die_flux_kernel_contributions"]


def _render_energy_shift(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render precomputed cross-tool binding-energy shift diagnostics."""
    if inputs.df_peak_energy_shifts is None or inputs.df_peak_energy_shifts.empty:
        return []
    figs = plot_energy_shift_diagnostics(
        inputs.df_peak_energy_shifts,
        plot_config=_output_dir_kwargs(ctx),
    )
    return ["energy_shift_diagnostics"] if figs else []


def _render_tool_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render source-vs-target tool overlay for example region."""
    orig = inputs.data_original
    plot_tool_comparison(
        orig.ary_intensity,
        orig.ary_energy,
        orig.df_meta,
        plot_config={
            "tools": (ctx.source_tool, ctx.target_tool),
            "region": ctx.example_region,
            "die": ctx.die,
            **_save_path_kwargs(ctx, "tool_comparison.png"),
        },
    )
    return ["tool_comparison"]


def _render_shirley_background(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render precomputed Shirley background overlay."""
    if inputs.shirley_background_plot is None:
        return []
    plot_shirley_background(
        inputs.shirley_background_plot,
        plot_config=_save_path_kwargs(ctx, "shirley_background.png"),
    )
    return ["shirley_background"]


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


def _render_spectral_noise_analysis(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render Stage 4a spectral noise analysis figures."""
    if inputs.noise_analysis is None:
        warnings.warn(
            "spectral_noise_analysis plot is enabled, but noise analysis "
            "results are unavailable (set global.apply_noise_analysis: true); "
            "skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []
    orig = inputs.data_original
    sig, noise = inputs.noise_analysis
    noise_plot_cfg = _resolve_noise_plot_config(ctx.raw_config, orig.df_meta)
    if ctx.save_figures:
        noise_plot_cfg.setdefault("save_dir", ctx.output_dir)
    plot_spectral_noise_analysis(
        (orig.ary_intensity, orig.ary_energy, orig.df_meta, sig, noise),
        noise_plot_cfg,
    )
    return ["spectral_noise_analysis"]


def _render_gp_hyperparameter_convergence(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render GP noise hyperparameter convergence figure when precomputed."""
    if inputs.gp_hyperparameter_convergence is None:
        return []
    plot_gp_hyperparameter_convergence(
        inputs.gp_hyperparameter_convergence,
        plot_config=_save_path_kwargs(ctx, "gp_hyperparameter_convergence.png"),
    )
    return ["gp_hyperparameter_convergence"]


def _render_sliding_window_slices(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render precomputed sliding-window slice decomposition."""
    if inputs.sliding_window_plot is None:
        return []
    plot_sliding_window_slices(
        inputs.sliding_window_plot,
        plot_config=_save_path_kwargs(ctx, "sliding_window_slices.png"),
    )
    return ["sliding_window_slices"]


def _render_denoise_spectrum_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render raw-vs-denoised spectrum overlays."""
    if inputs.denoise_intensity_pair is None:
        warnings.warn(
            "denoise_spectrum_comparison plot is enabled, but denoised "
            "spectra are unavailable (set global.apply_denoise: true); "
            "skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []
    orig = inputs.data_original
    denoise_plot_cfg = ctx.raw_config.get("denoise_plot_config") or {}
    plot_denoise_spectrum_comparison(
        inputs.denoise_intensity_pair,
        orig.ary_energy,
        orig.df_meta,
        plot_config={
            "die": ctx.die,
            **_save_path_kwargs(ctx, "denoise_spectrum_comparison.png"),
            **denoise_plot_cfg,
        },
    )
    return ["denoise_spectrum_comparison"]


def _render_denoise_atomic_mae(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render de-noising atomic-% MAE boxplot."""
    df_denoise_at = inputs.df_denoise_atomic_samples
    if df_denoise_at is None or df_denoise_at.empty:
        warnings.warn(
            "denoise_atomic_percentage_mae plot is enabled, but denoised "
            "atomic-% samples are unavailable (set global.apply_denoise: true); "
            "skipping.",
            UserWarning,
            stacklevel=2,
        )
        return []
    plot_denoise_atomic_percentage_mae(
        df_denoise_at,
        plot_config=_save_path_kwargs(ctx, "denoise_atomic_percentage_mae.png"),
    )
    return ["denoise_atomic_percentage_mae"]


def _render_denoise_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render multi-method Fourier/Savgol/Wavelet sweep comparison."""
    if inputs.denoise_comparison is None:
        return []
    plot_denoise_comparison(
        inputs.denoise_comparison,
        _output_dir_kwargs(ctx, "output_directory"),
    )
    return ["denoise_comparison"]


def _render_training_history(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render training loss histories for Stage 9 and optional Stage 11."""
    rendered: list[str] = []
    for view in _stage_views(inputs, ctx):
        if view.training_results is None or not view.training_results.histories:
            continue
        plot_training_history(
            view.training_results.histories,
            plot_config=_save_path_kwargs(ctx, f"training_history{view.suffix}.png"),
        )
        rendered.append(f"training_history{view.suffix}")
    return rendered


def _render_stage_prediction_splits(
    view: _StageEvalView,
    ctx: DispatchContext,
    pred_cmp_cfg: dict[str, Any],
) -> bool:
    """Render available train/val/test prediction comparisons for one stage."""
    if view.data_original is None or view.data_predicted is None:
        return False
    cmp_die = int(pred_cmp_cfg.get("die", ctx.die))
    meas_ids_map = pred_cmp_cfg.get("measurement_ids") or {}
    plotted_any = False
    # Iterate train/val/test and skip splits lacking paired sessions.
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
            **_save_path_kwargs(ctx, f"prediction_comparison_{split_name}{view.suffix}.png"),
        }
        if chosen_meas is not None:
            cmp_plot_cfg["measurement_id"] = str(chosen_meas)
        plot_prediction_comparison(view.data_original, view.data_predicted, config=cmp_plot_cfg)
        plotted_any = True
    return plotted_any


def _render_prediction_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render per-split prediction comparisons for Stage 9 and optional 11."""
    pred_cmp_cfg = ctx.raw_config.get("prediction_comparison") or {}
    rendered: list[str] = []
    for view in _stage_views(inputs, ctx):
        if view.data_original is None or view.data_predicted is None or view.matched_indices is None:
            continue
        if _render_stage_prediction_splits(view, ctx, pred_cmp_cfg):
            rendered.append(f"prediction_comparison{view.suffix}")
    return rendered


def _render_regional_spectrum_distribution(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render regional spectrum distribution plots for Stage 9 and 11."""
    rendered: list[str] = []
    for view in _stage_views(inputs, ctx):
        if view.data_original is None or view.data_predicted is None or view.matched_indices is None:
            continue
        plot_regional_spectrum_distribution(
            view.data_original,
            view.data_predicted,
            config={
                "split": "test",
                "matched_indices": view.matched_indices,
                **_save_path_kwargs(ctx, f"regional_spectrum_distribution{view.suffix}.png"),
            },
        )
        rendered.append(f"regional_spectrum_distribution{view.suffix}")
    return rendered


def _render_split_spectrum_distribution(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render train/val/test spectral distribution comparison."""
    plot_split_spectrum_distribution(
        inputs.data_original,
        config=_save_path_kwargs(ctx, "split_spectrum_distribution.png"),
    )
    return ["split_spectrum_distribution"]


def _atomic_base_plot_config(ctx: DispatchContext) -> dict[str, Any]:
    """Build shared splits filter option for atomic-% plots."""
    atomic_cfg = ctx.raw_config.get("atomic_percentage") or {}
    splits = atomic_cfg.get("splits")
    return {"splits": list(splits)} if splits is not None else {}


def _render_atomic_percentage_distributions(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render atomic-% distribution boxplots for Stage 9 and optional 11."""
    base_cfg = _atomic_base_plot_config(ctx)
    rendered: list[str] = []
    for view in _stage_views(inputs, ctx):
        if view.df_atomic is None:
            continue
        plot_atomic_percentage_distributions(
            view.df_atomic,
            plot_config={
                **base_cfg,
                **_save_path_kwargs(ctx, f"atomic_percentage_distributions{view.suffix}.png"),
            },
        )
        rendered.append(f"atomic_percentage_distributions{view.suffix}")
    return rendered


def _render_atomic_percentage_mae(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render atomic-% MAE charts for Stage 9 and optional Stage 11."""
    base_cfg = _atomic_base_plot_config(ctx)
    rendered: list[str] = []
    for view in _stage_views(inputs, ctx):
        if view.df_atomic is None:
            continue
        plot_atomic_percentage_mae(
            view.df_atomic,
            plot_config={
                **base_cfg,
                **_save_path_kwargs(ctx, f"atomic_percentage_mae{view.suffix}.png"),
            },
        )
        rendered.append(f"atomic_percentage_mae{view.suffix}")
    return rendered


def _render_single_second_stage_spectrum_split(
    inputs: VisualizationInputs,
    ctx: DispatchContext,
    split_name: str,
    cmp_die: int,
    use_raw: bool,
) -> str | None:
    """Render raw 1st-vs-2nd spectrum and error figure for one split."""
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
        **_save_path_kwargs(ctx, f"second_stage_spectrum_comparison_{split_name}.png"),
    }
    plot_second_stage_spectrum_comparison(
        orig_2nd,
        inputs.data_predicted,
        inputs.data_predicted_2nd,
        config=plot_cfg,
    )
    return f"second_stage_spectrum_comparison_{split_name}"


def _render_second_stage_spectrum_splits(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render raw 1st-vs-2nd spectrum and error comparisons across splits."""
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
    rendered: list[str] = []
    for split_name in ("train", "val", "test"):
        name = _render_single_second_stage_spectrum_split(inputs, ctx, split_name, cmp_die, use_raw)
        if name is not None:
            rendered.append(name)
    return rendered


def _render_second_stage_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render Stage 14 1st-vs-2nd AT%, Chebyshev, and spectrum comparisons."""
    if inputs.data_predicted_2nd is None:
        warnings.warn(
            "second_stage_comparison plot is enabled, but no 2nd-stage "
            "predictions are available; skipping 1st-vs-2nd comparison plots.",
            UserWarning,
            stacklevel=2,
        )
        return []
    rendered: list[str] = []
    if (
        inputs.df_atomic_percentage_samples_1st_on_2nd is not None
        and inputs.df_atomic_percentage_samples_2nd is not None
    ):
        plot_second_stage_atomic_comparison(
            inputs.df_atomic_percentage_samples_1st_on_2nd,
            inputs.df_atomic_percentage_samples_2nd,
            plot_config=_save_path_kwargs(ctx, "second_stage_atomic_percentage_comparison.png"),
        )
        rendered.append("second_stage_atomic_percentage_comparison")
    else:
        warnings.warn(
            "second_stage_comparison skipped atomic percentage plot because "
            "1st-on-2nd or 2nd atomic sample tables are missing.",
            UserWarning,
            stacklevel=2,
        )
    if inputs.df_metrics_1st_on_2nd is not None and inputs.df_metrics_2nd is not None:
        plot_second_stage_chebyshev_comparison(
            inputs.df_metrics_1st_on_2nd,
            inputs.df_metrics_2nd,
            plot_config=_save_path_kwargs(ctx, "second_stage_chebyshev_comparison.png"),
        )
        rendered.append("second_stage_chebyshev_comparison")
    else:
        warnings.warn(
            "second_stage_comparison skipped Chebyshev plot because 1st-on-2nd or 2nd metric tables are missing.",
            UserWarning,
            stacklevel=2,
        )
    rendered.extend(_render_second_stage_spectrum_splits(inputs, ctx))
    return rendered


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


def _render_ranked_spectrum_comparison(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render Bottom/Middle/Top ranked test spectrum triptych."""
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
        **_save_path_kwargs(ctx, "ranked_spectrum_comparison_test.png"),
    }
    plot_ranked_spectrum_comparison(
        orig,
        inputs.data_predicted,
        df_atomic_1st=df_at_1st,
        data_predicted_2nd=inputs.data_predicted_2nd if has_second else None,
        df_atomic_2nd=df_at_2nd,
        df_metrics_1st=df_m1,
        df_metrics_2nd=df_m2,
        config=plot_cfg,
    )
    return ["ranked_spectrum_comparison"]


def _render_exploded_spectrum_view(inputs: VisualizationInputs, ctx: DispatchContext) -> list[str]:
    """Render chronological exploded standardized spectra per group."""
    exp_cfg = ctx.raw_config.get("exploded_spectrum_view") or {}
    rendered: list[str] = []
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
        figs = plot_exploded_spectra(
            view.data_standardized,
            plot_config={
                "die": exp_cfg.get("die", ctx.die),
                "mode": exp_cfg.get("mode", "difference"),
                "difference_scale": exp_cfg.get("difference_scale", 1.0),
                "offset_ratio": exp_cfg.get("offset_ratio", 0.45),
                "invert_x": exp_cfg.get("invert_x", True),
                "tools": (ctx.source_tool, ctx.target_tool),
                **_output_dir_kwargs(ctx),
                "filename_suffix": view.suffix,
                "peak_energies_ev": exp_cfg.get("peak_energies_ev"),
            },
        )
        if figs:
            rendered.append(f"exploded_spectrum_view{view.suffix}")
    return rendered


def _register_builtin_plots() -> None:
    """Populate PLOT_REGISTRY with all core visualization PlotSpecs."""
    builtins = (
        ("pairing_timeline", _render_pairing_timeline, 10),
        ("flux_and_averaged_intensity", _render_flux_and_intensity, 20),
        ("max_intensity", _render_max_intensity, 30),
        ("normalized_max_intensity", _render_normalized_max_intensity, 40),
        ("gp_die_flux_timeline", _render_gp_timeline, 50),
        ("gp_die_flux_kernel_contributions", _render_gp_kernel_contributions, 60),
        ("energy_shift_diagnostics", _render_energy_shift, 70),
        ("exploded_spectrum_view", _render_exploded_spectrum_view, 95),
        ("tool_comparison", _render_tool_comparison, 100),
        ("shirley_background", _render_shirley_background, 110),
        ("spectral_noise_analysis", _render_spectral_noise_analysis, 120),
        ("gp_hyperparameter_convergence", _render_gp_hyperparameter_convergence, 130),
        ("sliding_window_slices", _render_sliding_window_slices, 140),
        ("denoise_spectrum_comparison", _render_denoise_spectrum_comparison, 150),
        ("denoise_atomic_percentage_mae", _render_denoise_atomic_mae, 160),
        ("denoise_comparison", _render_denoise_comparison, 170),
        ("training_history", _render_training_history, 200),
        ("prediction_comparison", _render_prediction_comparison, 210),
        ("regional_spectrum_distribution", _render_regional_spectrum_distribution, 220),
        ("split_spectrum_distribution", _render_split_spectrum_distribution, 230),
        ("atomic_percentage_distributions", _render_atomic_percentage_distributions, 240),
        ("atomic_percentage_mae", _render_atomic_percentage_mae, 250),
        ("second_stage_comparison", _render_second_stage_comparison, 260),
        ("ranked_spectrum_comparison", _render_ranked_spectrum_comparison, 265),
    )
    for name, fn, order in builtins:
        register_plot(PlotSpec(name=name, render_fn=fn, order=order))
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
    for item in figures:
        if save_figures:
            save_figure(
                item.figure,
                {"save_path": f"{output_dir}/{item.stem}.png"},
                default_dpi=item.save_dpi or 150,
            )
        names.append(item.stem)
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
        try:
            names = _execute_plot_spec(spec, pipeline_data, ctx, save_figures=save_figures)
        finally:
            if save_only:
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
