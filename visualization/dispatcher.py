"""Visualization dispatcher module for GGRD-SP.

Provides a unified dispatch function to selectively render diagnostic and
performance plots according to boolean configuration toggles.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.plot_evaluation import (
    plot_prediction_comparison,
    plot_regional_spectrum_distribution,
)
from visualization.plot_split_distribution import (
    plot_split_spectrum_distribution,
)
from visualization.plot_denoise_comparison import plot_denoise_comparison
from visualization.plot_energy_shift import plot_energy_shift_diagnostics
from visualization.plot_gp_flux_components import plot_gp_flux_kernel_contributions
from visualization.plot_noise_analysis import (
    plot_denoise_atomic_percentage_mae,
    plot_denoise_spectrum_comparison,
    plot_gp_hyperparameter_convergence,
    plot_spectral_noise_analysis,
)
from visualization.plot_quantification import (
    plot_atomic_percentage_distributions,
    plot_atomic_percentage_mae,
    plot_shirley_background,
)
from visualization.plot_spectral import (
    plot_sliding_window_slices,
    plot_tool_comparison,
)
from visualization.plot_timeline import (
    plot_flux_and_averaged_intensity_vs_time,
    plot_gp_die_flux_timeline,
    plot_max_intensity_vs_time,
    plot_normalized_max_intensity_vs_time,
    plot_pairing_timeline,
)
from utility.config_schema import GlobalConfig
from visualization.plot_training import plot_training_history

DEFAULT_PLOT_TOGGLES: dict[str, bool] = {
    "pairing_timeline": True,
    "flux_and_averaged_intensity": False,
    "max_intensity": False,
    "normalized_max_intensity": False,
    "tool_comparison": False,
    "shirley_background": False,
    "spectral_noise_analysis": True,
    "gp_hyperparameter_convergence": True,
    "training_history": True,
    "prediction_comparison": True,
    "regional_spectrum_distribution": True,
    "split_spectrum_distribution": True,
    "atomic_percentage_distributions": True,
    "atomic_percentage_mae": True,
    "sliding_window_slices": True,
    "denoise_spectrum_comparison": True,
    "denoise_atomic_percentage_mae": True,
    "gp_die_flux_timeline": False,
    "gp_die_flux_kernel_contributions": False,
    "denoise_comparison": False,
    "energy_shift_diagnostics": True,
}


VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})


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
    sub = df_meta
    if "split" in sub.columns:
        sub = sub[sub["split"].isin(VALID_SPLITS)]
    if die is not None and "die" in sub.columns:
        sub = sub[sub["die"] == die]
    if region is not None and "region" in sub.columns:
        sub = sub[sub["region"] == region]
    if require_noise_analysis:
        if "noise_analysis_index" not in sub.columns:
            return None
        sub = sub[sub["noise_analysis_index"].notna()]
    candidates = sub["measurement_id"].dropna().astype(str).unique()
    if len(candidates) == 0:
        return None
    generator = rng if rng is not None else np.random.default_rng()
    return str(generator.choice(candidates))


def _render_pairing_and_flux_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render pairing timeline and flux/intensity over time."""
    global_defaults = GlobalConfig()
    source_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    target_tool = str(cfg.get("target_tool", global_defaults.target_tool))
    df_meta = pipeline_data.get("df_meta")
    ary_intensity = pipeline_data.get("ary_intensity")
    ary_energy = pipeline_data.get("ary_energy")

    if plot_toggles.get("pairing_timeline") and df_meta is not None:
        output_dir = str(cfg.get("output_directory", "output"))
        plot_pairing_timeline(
            df_meta,
            plot_config={
                "source_tool": source_tool,
                "target_tool": target_tool,
                "save_path": f"{output_dir}/pairing_timeline.png",
            },
        )
        rendered.append("pairing_timeline")

    if (
        plot_toggles.get("flux_and_averaged_intensity")
        and ary_intensity is not None
        and ary_energy is not None
        and df_meta is not None
    ):
        output_dir = str(cfg.get("output_directory", "output"))
        plot_flux_and_averaged_intensity_vs_time(
            ary_intensity,
            ary_energy,
            df_meta,
            plot_config={
                "source_tool": source_tool,
                "target_tool": target_tool,
                "save_path": f"{output_dir}/flux_and_averaged_intensity.png",
            },
        )
        rendered.append("flux_and_averaged_intensity")


def _render_intensity_vs_time_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render raw and normalized maximum intensity timelines."""
    example_region = str(
        cfg.get("example_region", GlobalConfig().example_region)
    )
    die = int(cfg.get("die", 0))
    df_meta = pipeline_data.get("df_meta")
    ary_intensity = pipeline_data.get("ary_intensity")
    ary_energy = pipeline_data.get("ary_energy")

    output_dir = str(cfg.get("output_directory", "output"))
    if (
        plot_toggles.get("max_intensity")
        and ary_intensity is not None
        and df_meta is not None
    ):
        plot_max_intensity_vs_time(
            ary_intensity,
            df_meta,
            plot_config={
                "region": example_region,
                "die": die,
                "hue": "tool",
                "save_path": f"{output_dir}/max_intensity.png",
            },
        )
        rendered.append("max_intensity")

    if (
        plot_toggles.get("normalized_max_intensity")
        and ary_intensity is not None
        and df_meta is not None
    ):
        plot_normalized_max_intensity_vs_time(
            ary_intensity,
            df_meta,
            ary_energy=ary_energy,
            plot_config={
                "region": example_region,
                "die": die,
                "hue": "tool",
                "normalization_mode": "die_total_flux",
                "save_path": f"{output_dir}/normalized_max_intensity.png",
            },
        )
        rendered.append("normalized_max_intensity")


def _render_pairing_and_intensity_timelines(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render pairing, total flux, and intensity timelines."""
    _render_pairing_and_flux_plots(plot_toggles, pipeline_data, cfg, rendered)
    _render_intensity_vs_time_plots(plot_toggles, pipeline_data, cfg, rendered)


def _render_gp_flux_timelines(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render GP die flux timeline and kernel contributions."""
    gp_bundle = pipeline_data.get("gp_bundle") or pipeline_data.get(
        "gp_die_flux_bundle"
    )
    gp_flux_cfg = cfg.get("gp_flux_config") or cfg.get("gp_flux") or {}
    gp_plots = gp_flux_cfg.get("plot") or {}
    explicit_plots = cfg.get("plots") or {}

    should_plot_flux_timeline = explicit_plots.get(
        "gp_die_flux_timeline",
        gp_plots.get(
            "gp_die_flux_timeline",
            plot_toggles.get("gp_die_flux_timeline", False),
        ),
    )
    output_dir = str(cfg.get("output_directory", "output"))
    if should_plot_flux_timeline and gp_bundle:
        plot_gp_die_flux_timeline(
            gp_bundle,
            {
                **gp_flux_cfg,
                "save_path": f"{output_dir}/gp_die_flux_timeline.png",
            },
        )
        rendered.append("gp_die_flux_timeline")

    should_plot_kernel = explicit_plots.get(
        "gp_die_flux_kernel_contributions",
        gp_plots.get(
            "gp_die_flux_kernel_contributions",
            plot_toggles.get("gp_die_flux_kernel_contributions", False),
        ),
    )
    if should_plot_kernel and gp_bundle:
        plot_gp_flux_kernel_contributions(
            gp_bundle,
            {
                "save_path": (
                    f"{output_dir}/gp_die_flux_kernel_contributions.png"
                ),
            },
        )
        rendered.append("gp_die_flux_kernel_contributions")


def _render_energy_shift_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render cross-tool peak energy shift diagnostic plots."""
    df_meta = pipeline_data.get("df_meta")
    ary_intensity = pipeline_data.get("ary_intensity")
    ary_energy = pipeline_data.get("ary_energy")
    if (
        not plot_toggles.get("energy_shift_diagnostics")
        or ary_intensity is None
        or ary_energy is None
        or df_meta is None
        or "target_spectrum_index" not in df_meta.columns
    ):
        return

    global_defaults = GlobalConfig()
    source_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    output_dir = str(cfg.get("output_directory", "output"))
    figs = plot_energy_shift_diagnostics(
        ary_intensity,
        ary_energy,
        df_meta,
        plot_config={
            "source_tool": source_tool,
            "output_dir": output_dir,
            "df_shifts": pipeline_data.get("df_peak_energy_shifts"),
        },
    )
    if figs:
        rendered.append("energy_shift_diagnostics")


def _dispatch_timeline_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render GP flux, pairing, and intensity timeline diagnostic plots."""
    _render_pairing_and_intensity_timelines(plot_toggles, pipeline_data, cfg, rendered)
    _render_gp_flux_timelines(plot_toggles, pipeline_data, cfg, rendered)
    _render_energy_shift_plots(plot_toggles, pipeline_data, cfg, rendered)


def _render_tool_and_shirley_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render tool comparison and Shirley background diagnostic plots."""
    global_defaults = GlobalConfig()
    source_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    target_tool = str(cfg.get("target_tool", global_defaults.target_tool))
    example_region = str(
        cfg.get("example_region", global_defaults.example_region)
    )
    die = int(cfg.get("die", 0))

    df_meta = pipeline_data.get("df_meta")
    ary_intensity = pipeline_data.get("ary_intensity")
    ary_energy = pipeline_data.get("ary_energy")
    selected_measurement_id = _select_random_split_measurement_id(
        df_meta, die=die
    )

    output_dir = str(cfg.get("output_directory", "output"))
    if (
        plot_toggles.get("tool_comparison")
        and ary_intensity is not None
        and ary_energy is not None
        and df_meta is not None
    ):
        plot_tool_comparison(
            ary_energy,
            ary_intensity,
            df_meta,
            compare_config={
                "tools": (source_tool, target_tool),
                "region": example_region,
                "die": die,
                "save_path": f"{output_dir}/tool_comparison.png",
            },
        )
        rendered.append("tool_comparison")

    if (
        plot_toggles.get("shirley_background")
        and ary_intensity is not None
        and ary_energy is not None
        and df_meta is not None
        and selected_measurement_id is not None
    ):
        plot_shirley_background(
            ary_energy,
            ary_intensity,
            df_meta,
            plot_config={
                "measurement_id": selected_measurement_id,
                "die": die,
                "save_path": f"{output_dir}/shirley_background.png",
            },
        )
        rendered.append("shirley_background")


def _resolve_noise_plot_config(
    cfg: dict[str, Any], df_meta: pd.DataFrame
) -> dict[str, Any]:
    """Ensure noise_plot_config example has a valid split measurement_id."""
    noise_plot_cfg = dict(cfg.get("noise_plot_config") or {})
    example = noise_plot_cfg.get("example")
    if isinstance(example, dict) and example.get("measurement_id") is None:
        meas_id = _select_random_split_measurement_id(
            df_meta,
            die=example.get("die"),
            region=example.get("region"),
            require_noise_analysis=True,
        )
        if meas_id is not None:
            noise_plot_cfg["example"] = {**example, "measurement_id": meas_id}
    return noise_plot_cfg


def _render_noise_and_convergence_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render noise analysis and GP hyperparameter convergence plots."""
    die = int(cfg.get("die", 0))
    df_meta = pipeline_data.get("df_meta")
    ary_intensity = pipeline_data.get("ary_intensity")
    ary_energy = pipeline_data.get("ary_energy")
    data_orig = pipeline_data.get("data_original")

    output_dir = str(cfg.get("output_directory", "output"))
    if plot_toggles.get("spectral_noise_analysis"):
        noise_tuple = pipeline_data.get("noise_analysis")
        if (
            noise_tuple is not None
            and ary_intensity is not None
            and ary_energy is not None
            and df_meta is not None
        ):
            sig, noise = noise_tuple
            noise_plot_cfg = _resolve_noise_plot_config(cfg, df_meta)
            noise_plot_cfg.setdefault("save_dir", output_dir)
            plot_spectral_noise_analysis(
                (ary_intensity, ary_energy, df_meta, sig, noise),
                noise_plot_cfg,
            )
            rendered.append("spectral_noise_analysis")

    if plot_toggles.get("gp_hyperparameter_convergence") and data_orig:
        if hasattr(data_orig, "df_meta"):
            orig_meta = data_orig.df_meta
        elif isinstance(data_orig, tuple) and len(data_orig) == 3:
            orig_meta = data_orig[2]
        else:
            orig_meta = df_meta
        meas_id = _select_random_split_measurement_id(orig_meta, die=die)
        if meas_id is not None:
            plot_gp_hyperparameter_convergence(
                data_orig,
                plot_config={
                    "measurement_id": meas_id,
                    "die": die,
                    "save_path": (
                        f"{output_dir}/gp_hyperparameter_convergence.png"
                    ),
                },
            )
            rendered.append("gp_hyperparameter_convergence")


def _build_sliding_window_plot_config(
    ds_cfg: dict[str, Any], example_region: str
) -> dict[str, Any]:
    """Build sliding window plot config from dataset configuration."""
    sw_plot_cfg: dict[str, Any] = {"region": example_region}
    if ds_cfg.get("unified_model"):
        if "unified_window_size_ev" in ds_cfg:
            sw_plot_cfg["window_size_ev"] = ds_cfg["unified_window_size_ev"]
        if "unified_window_stride_ev" in ds_cfg:
            sw_plot_cfg["sliding_stride_ev"] = ds_cfg[
                "unified_window_stride_ev"
            ]
        return sw_plot_cfg

    reg_cfg = (ds_cfg.get("region_configs") or {}).get(example_region) or {}
    for key in ("window_size_ev", "sliding_stride_ev"):
        if key in reg_cfg:
            sw_plot_cfg[key] = reg_cfg[key]
        elif key in ds_cfg:
            sw_plot_cfg[key] = ds_cfg[key]
    return sw_plot_cfg


def _render_sliding_window_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render sliding window decomposition slices plot."""
    global_defaults = GlobalConfig()
    source_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    example_region = str(
        cfg.get("example_region", global_defaults.example_region)
    )
    use_sw = bool(cfg.get("use_sliding_window", False))
    df_meta = pipeline_data.get("df_meta")
    ary_intensity = pipeline_data.get("ary_intensity")
    ary_energy = pipeline_data.get("ary_energy")

    if (
        plot_toggles.get("sliding_window_slices")
        and use_sw
        and df_meta is not None
        and ary_intensity is not None
        and ary_energy is not None
    ):
        ex_row = df_meta[
            (df_meta["region"] == example_region)
            & (df_meta["tool"] == source_tool)
        ]
        if not ex_row.empty:
            spec_idx = int(ex_row.iloc[0]["spectrum_index"])
            sw_plot_cfg = _build_sliding_window_plot_config(
                cfg.get("dataset_config") or {}, example_region
            )
            output_dir = str(cfg.get("output_directory", "output"))
            sw_plot_cfg["save_path"] = f"{output_dir}/sliding_window_slices.png"
            plot_sliding_window_slices(
                ary_intensity[spec_idx],
                ary_energy[spec_idx],
                plot_config=sw_plot_cfg,
            )
            rendered.append("sliding_window_slices")


def _render_denoise_spectra_and_mae_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render raw vs denoised spectrum and atomic % MAE boxplot."""
    die = int(cfg.get("die", 0))
    df_meta = pipeline_data.get("df_meta")
    ary_energy = pipeline_data.get("ary_energy")
    denoise_pair = pipeline_data.get("denoise_intensity_pair")

    output_dir = str(cfg.get("output_directory", "output"))
    if (
        plot_toggles.get("denoise_spectrum_comparison")
        and denoise_pair is not None
        and ary_energy is not None
        and df_meta is not None
    ):
        denoise_plot_cfg = cfg.get("denoise_plot_config") or {}
        plot_denoise_spectrum_comparison(
            ary_energy,
            denoise_pair,
            df_meta,
            plot_config={
                "die": die,
                "save_path": f"{output_dir}/denoise_spectrum_comparison.png",
                **denoise_plot_cfg,
            },
        )
        rendered.append("denoise_spectrum_comparison")

    df_denoise_at = pipeline_data.get("df_denoise_atomic_samples")
    if (
        plot_toggles.get("denoise_atomic_percentage_mae")
        and df_denoise_at is not None
        and not df_denoise_at.empty
    ):
        plot_denoise_atomic_percentage_mae(
            df_denoise_at,
            plot_config={
                "save_path": f"{output_dir}/denoise_atomic_percentage_mae.png",
            },
        )
        rendered.append("denoise_atomic_percentage_mae")


def _resolve_denoise_comparison_config(
    denoise_comp_cfg: dict[str, Any], df_meta: pd.DataFrame
) -> dict[str, Any]:
    """Resolve missing spectrum.measurement_id from a valid split session."""
    resolved = dict(denoise_comp_cfg)
    spec = resolved.get("spectrum")
    if isinstance(spec, dict) and spec.get("measurement_id") is None:
        meas_id = _select_random_split_measurement_id(
            df_meta, die=spec.get("die"), region=spec.get("region")
        )
        if meas_id is not None:
            resolved["spectrum"] = {**spec, "measurement_id": meas_id}
    return resolved


def _render_denoise_comparison_sweep_plot(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render multi-method de-noising parameter sweep comparison plot."""
    denoise_comp_cfg = cfg.get("denoise_comparison_config") or cfg.get(
        "denoise_comparison"
    )
    explicit_plots = cfg.get("plots") or {}
    fallback_enabled = (
        denoise_comp_cfg.get("enabled")
        if isinstance(denoise_comp_cfg, dict)
        else None
    )
    should_plot_denoise_comp = bool(
        explicit_plots.get(
            "denoise_comparison",
            fallback_enabled
            if fallback_enabled is not None
            else plot_toggles.get("denoise_comparison", False),
        )
    )
    df_meta = pipeline_data.get("df_meta")
    ary_intensity = pipeline_data.get("ary_intensity")
    ary_energy = pipeline_data.get("ary_energy")

    if (
        should_plot_denoise_comp
        and denoise_comp_cfg
        and ary_intensity is not None
        and ary_energy is not None
        and df_meta is not None
    ):
        resolved_comp_cfg = _resolve_denoise_comparison_config(
            denoise_comp_cfg, df_meta
        )
        resolved_comp_cfg["output_directory"] = str(
            cfg.get("output_directory", resolved_comp_cfg.get("output_directory", "output"))
        )
        plot_denoise_comparison(
            (ary_intensity, ary_energy, df_meta), resolved_comp_cfg
        )
        rendered.append("denoise_comparison")


def _render_denoise_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render raw vs denoised spectrum and MAE boxplots."""
    _render_denoise_spectra_and_mae_plots(plot_toggles, pipeline_data, cfg, rendered)
    _render_denoise_comparison_sweep_plot(plot_toggles, pipeline_data, cfg, rendered)


def _dispatch_noise_and_spectral_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render spectral noise analysis, background, and de-noising plots."""
    _render_tool_and_shirley_plots(plot_toggles, pipeline_data, cfg, rendered)
    _render_noise_and_convergence_plots(plot_toggles, pipeline_data, cfg, rendered)
    _render_sliding_window_plots(plot_toggles, pipeline_data, cfg, rendered)
    _render_denoise_plots(plot_toggles, pipeline_data, cfg, rendered)


def _render_prediction_comparison_splits(
    data_orig: Any,
    data_pred: Any,
    cfg: dict[str, Any],
    suffix: str,
) -> bool:
    """Render prediction comparison figures across available splits."""
    die = int(cfg.get("die", 0))
    session_splits = (
        cfg.get("session_splits_2nd")
        if suffix == "_2nd_model"
        else cfg.get("session_splits")
    )
    output_dir = str(cfg.get("output_directory", "output"))
    pred_cmp_cfg = cfg.get("prediction_comparison") or {}
    cmp_die = int(pred_cmp_cfg.get("die", die))
    meas_ids_map = pred_cmp_cfg.get("measurement_ids") or {}
    plotted_any = False

    for split_name in ("train", "val", "test"):
        cmp_plot_cfg: dict[str, Any] = {
            "session_splits": session_splits,
            "die": cmp_die,
            "split": split_name,
            "error_ylim_min": float(pred_cmp_cfg.get("error_ylim_min", 10.0)),
            "use_original_intensity": bool(
                pred_cmp_cfg.get("use_original_intensity", False)
            ),
            "save_path": (
                f"{output_dir}/prediction_comparison_{split_name}{suffix}.png"
            ),
        }
        chosen_meas = meas_ids_map.get(split_name) or pred_cmp_cfg.get(
            "measurement_id"
        )
        if chosen_meas is not None:
            cmp_plot_cfg["measurement_id"] = str(chosen_meas)
        try:
            plot_prediction_comparison(data_orig, data_pred, config=cmp_plot_cfg)
            plotted_any = True
        except ValueError as exc:
            if "No paired source measurements found for split=" in str(exc):
                continue
            raise
    return plotted_any


def _render_model_evaluation_plots(
    plot_toggles: dict[str, bool],
    eval_artifacts: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
    suffix: str = "",
) -> None:
    """Render training history, prediction comparison, and distribution plots."""
    data_orig = eval_artifacts.get("data_original")
    data_pred = eval_artifacts.get("data_predicted")
    training_results = eval_artifacts.get("training_results") or {}
    output_dir = str(cfg.get("output_directory", "output"))

    if plot_toggles.get("training_history") and "histories" in training_results:
        plot_training_history(
            training_results["histories"],
            plot_config={"save_path": f"{output_dir}/training_history{suffix}.png"},
        )
        rendered.append(f"training_history{suffix}")

    if (
        plot_toggles.get("prediction_comparison")
        and data_orig is not None
        and data_pred is not None
        and _render_prediction_comparison_splits(data_orig, data_pred, cfg, suffix)
    ):
        rendered.append(f"prediction_comparison{suffix}")

    if (
        plot_toggles.get("regional_spectrum_distribution")
        and data_orig is not None
        and data_pred is not None
    ):
        plot_regional_spectrum_distribution(
            data_orig,
            data_pred,
            config={
                "split": "test",
                "save_path": (
                    f"{output_dir}/regional_spectrum_distribution{suffix}.png"
                ),
            },
        )
        rendered.append(f"regional_spectrum_distribution{suffix}")


def _render_evaluation_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render model training history, predictions, and spectrum distributions."""
    data_orig = pipeline_data.get("data_original")
    output_dir = str(cfg.get("output_directory", "output"))

    _render_model_evaluation_plots(
        plot_toggles,
        {
            "data_original": data_orig,
            "data_predicted": pipeline_data.get("data_predicted"),
            "training_results": pipeline_data.get("training_results"),
        },
        cfg,
        rendered,
        suffix="",
    )

    if (
        pipeline_data.get("data_predicted_2nd") is not None
        or pipeline_data.get("training_results_2nd") is not None
    ):
        _render_model_evaluation_plots(
            plot_toggles,
            {
                "data_original": pipeline_data.get("data_original_2nd") or data_orig,
                "data_predicted": pipeline_data.get("data_predicted_2nd"),
                "training_results": pipeline_data.get("training_results_2nd"),
            },
            cfg,
            rendered,
            suffix="_2nd_model",
        )

    # Render train/val/test split comparison of regional spectra.
    if (
        plot_toggles.get("split_spectrum_distribution")
        and data_orig is not None
    ):
        plot_split_spectrum_distribution(
            data_orig,
            config={
                "save_path": f"{output_dir}/split_spectrum_distribution.png",
            },
        )
        rendered.append("split_spectrum_distribution")


def _render_model_quantification_plots(
    plot_toggles: dict[str, bool],
    df_atomic: pd.DataFrame | None,
    cfg: dict[str, Any],
    rendered: list[str],
    suffix: str = "",
) -> None:
    """Render atomic percentage distribution boxplots and MAE bar charts."""
    if df_atomic is None:
        return
    output_dir = str(cfg.get("output_directory", "output"))

    atomic_cfg = cfg.get("atomic_percentage") or {}
    splits = atomic_cfg.get("splits")
    base_cfg: dict[str, Any] = (
        {"splits": list(splits)} if splits is not None else {}
    )

    if plot_toggles.get("atomic_percentage_distributions"):
        plot_atomic_percentage_distributions(
            df_atomic,
            plot_config={
                **base_cfg,
                "save_path": (
                    f"{output_dir}/atomic_percentage_distributions{suffix}.png"
                ),
            },
        )
        rendered.append(f"atomic_percentage_distributions{suffix}")

    if plot_toggles.get("atomic_percentage_mae"):
        plot_atomic_percentage_mae(
            df_atomic,
            plot_config={
                **base_cfg,
                "save_path": f"{output_dir}/atomic_percentage_mae{suffix}.png",
            },
        )
        rendered.append(f"atomic_percentage_mae{suffix}")


def _render_quantification_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render atomic percentage plots for 1st model and optional 2nd model."""
    _render_model_quantification_plots(
        plot_toggles,
        pipeline_data.get("df_atomic_percentage_samples"),
        cfg,
        rendered,
        suffix="",
    )
    _render_model_quantification_plots(
        plot_toggles,
        pipeline_data.get("df_atomic_percentage_samples_2nd"),
        cfg,
        rendered,
        suffix="_2nd_model",
    )


def _dispatch_evaluation_and_quant_plots(
    plot_toggles: dict[str, bool],
    pipeline_data: dict[str, Any],
    cfg: dict[str, Any],
    rendered: list[str],
) -> None:
    """Render model training history, predictions, and quantification plots."""
    _render_evaluation_plots(plot_toggles, pipeline_data, cfg, rendered)
    _render_quantification_plots(plot_toggles, pipeline_data, cfg, rendered)


def dispatch_visualizations(
    pipeline_data: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> list[str]:
    """Execute enabled diagnostic plots based on configuration flags.

    Parameters
    ----------
    pipeline_data : dict[str, Any]
        Packaged pipeline artifacts and data containing:
        - 'df_meta': metadata DataFrame.
        - 'ary_intensity': 2D measured intensity array.
        - 'ary_energy': 2D binding energy array.
        - 'data_original': tuple of (intensity, energy, df_meta).
        - 'data_predicted': tuple of (pred_intensity, energy, pred_meta).
        - 'training_results': model training histories dictionary.
        - 'df_atomic_percentage_samples': atomic percentage DataFrame.
        - 'gp_bundle': GP flux model bundle (optional).
        - 'gp_flux_config': GP flux configuration (optional).
        - 'noise_analysis': tuple of (signal, noise) arrays (optional).
    config : dict[str, Any] | None, optional
        Visualization configuration dictionary containing:
        - 'show_plots' (bool): master switch to display plots (default True).
        - 'plots' (dict[str, bool]): individual plot enablement toggles.
        - 'source_tool' (str): source tool identifier.
        - 'target_tool' (str): target tool identifier.
        - 'example_region' (str): region for diagnostic single-region plots.
        - 'die' (int): die index (default 0).
        - 'session_splits' (dict | list): split session mapping.
        - 'use_sliding_window' (bool): whether sliding window is active.
        - 'noise_plot_config' (dict): config for spectral noise plot.

    Returns
    -------
    list[str]
        List of plot identifier strings that were successfully rendered.
    """
    cfg = config or {}
    show_plots = bool(cfg.get("show_plots", True))
    if not show_plots:
        return []

    plot_toggles = {**DEFAULT_PLOT_TOGGLES, **(cfg.get("plots") or {})}
    rendered: list[str] = []

    _dispatch_timeline_plots(plot_toggles, pipeline_data, cfg, rendered)
    _dispatch_noise_and_spectral_plots(plot_toggles, pipeline_data, cfg, rendered)
    _dispatch_evaluation_and_quant_plots(plot_toggles, pipeline_data, cfg, rendered)

    return rendered
