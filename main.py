"""Main execution pipeline for GGRD-SP.

Orchestrates sequential end-to-end XPS spectral transfer stages using
explicit typed stage contracts (zero hidden state dicts or config mutations):
1. Synthetic spectrum reading/generation.
2. Temporal pairing of source and target measurements.
3. Train, validation, and test session-level splitting.
4. Spectral noise/SNR analysis and gated regional spectrum de-noising.
5. Pre-processing: physical metrics, scalar indices/bitmasks, normalization,
   and optional RMS standardization.
6. Die flux prediction and baseline drift modeling.
7. Regional dataset definition and sliding window patch augmentation.
8. Multi-component spectral loss preparation.
9. Neural network model training and Bayesian hyperparameter optimization
   (plus optional Stage 9B residual correction modeling).
10. Cross-tool transformed spectrum prediction.
11. Quantitative model evaluation across train and test partitions.
12. Shirley background subtraction, atomic-% quantification, and peak shifts.
13. Diagnostic visualization dispatching.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch

import denoise
import diagnostics
import models
from schemas.bundle import SpectralDataBundle
from schemas.contracts import (
    DatasetEncodingSpec,
    DenoiseResult,
    GPFluxResult,
    NoiseAnalysisResult,
    NormalizationResult,
    PreprocessResult,
    SecondStageResult,
    SplitResult,
    StandardizationResult,
    TrainingResult,
    VisualizationInputs,
)
from schemas.reporting import PlotMode, is_plot_active
import utility
import visualization


@dataclass(frozen=True)
class _Stage4Artifacts:
    """Outputs of Stage 4 noise analysis and gated de-noising."""

    noise_res: NoiseAnalysisResult
    denoise_res: DenoiseResult | None
    df_denoise_atomic_samples: pd.DataFrame
    df_denoise_atomic_summary: pd.DataFrame


@dataclass(frozen=True)
class _SecondStageArtifacts:
    """Outputs of optional Stage 9B residual modeling."""

    bundle_pred_2nd: SpectralDataBundle | None
    results_2nd: SecondStageResult | None
    tables_2nd: dict[str, pd.DataFrame]


def main() -> None:
    """Execute sequential pipeline stages 1-13 and archive run outputs."""
    # Resolve experiment YAML, plot display switch, and CPU sparse invariants.
    experiment_config = "experiments/pmg_pmg_e.yaml"
    experiment_path = utility.resolve_experiment_path(
        experiment_config, cli_args=sys.argv[1:]
    )
    config = utility.load_config(experiment_path, base_dir="config")
    cli_allows_plots = "--no-plots" not in sys.argv and "--headless" not in sys.argv
    raw_show_plots = config["visualization"]["show_plots"]
    is_plot_active(raw_show_plots)
    show_plots: PlotMode = raw_show_plots if cli_allows_plots else False

    if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
        torch.sparse.check_sparse_tensor_invariants.enable()

    # Initialize timestamped output directory and archive resolved config.
    base_output_dir = str(config["global"].get("output_directory", "output"))
    run_dir, run_timestamp = utility.create_run_output_directory(
        base_output_dir, experiment_path
    )
    utility.bind_run_output_directory(config, run_dir)
    git_info = utility.get_git_revision_info()
    run_metadata = {
        "experiment": experiment_path.stem,
        "experiment_file": experiment_path.as_posix(),
        "timestamp": run_timestamp,
        "cli_args": sys.argv[1:],
        **git_info,
    }
    utility.save_resolved_config_snapshot(config, run_dir, run_metadata)

    with utility.TeeTerminalLogger(run_dir / "terminal_output.log"):
        print(
            f"Run initialized: experiment={experiment_path.stem}, "
            f"version={git_info['version_label']}, "
            f"output_dir={run_dir.as_posix()}"
        )
        _run_pipeline_stages(config, run_dir, show_plots)


def _is_denoise_comparison_plot_active(
    config: dict[str, Any], show_plots: PlotMode
) -> bool:
    """Return True when plotting needs raw-vs-denoised Stage 4b artifacts."""
    if not is_plot_active(show_plots):
        return False
    plots_cfg = config.get("visualization", {}).get("plots", {}) or {}
    defaults = visualization.DEFAULT_PLOT_TOGGLES
    return is_plot_active(
        plots_cfg.get(
            "denoise_spectrum_comparison",
            defaults["denoise_spectrum_comparison"],
        )
    ) or is_plot_active(
        plots_cfg.get(
            "denoise_atomic_percentage_mae",
            defaults["denoise_atomic_percentage_mae"],
        )
    )


def _active_gp_flux_plot_flags(
    config: dict[str, Any], show_plots: PlotMode
) -> tuple[bool, bool]:
    """Return (precompute_timeline, precompute_kernel_contributions) flags."""
    if not is_plot_active(show_plots):
        return False, False
    plots_cfg = config.get("visualization", {}).get("plots", {}) or {}
    defaults = visualization.DEFAULT_PLOT_TOGGLES
    want_tl = is_plot_active(
        plots_cfg.get("gp_die_flux_timeline", defaults["gp_die_flux_timeline"])
    )
    want_kc = is_plot_active(
        plots_cfg.get(
            "gp_die_flux_kernel_contributions",
            defaults["gp_die_flux_kernel_contributions"],
        )
    )
    return want_tl, want_kc


def _run_stages_1_to_3(
    config: dict[str, Any],
) -> tuple[SplitResult, SplitResult | None, str]:
    """Execute Stages 1-3: generation, 1-to-1 pairing, and session splitting."""
    # Stage 1: generate raw synthetic spectral bundle.
    print("=== Stage 1: Data Generation ===")
    bundle_raw = utility.generate_pseudo_measurements(config["data_generation"])
    print(
        f"Generated raw spectra: {bundle_raw.ary_intensity.shape[0]} rows, "
        f"{bundle_raw.ary_intensity.shape[1]} points"
    )

    # Stage 2: 1-to-1 temporal pairing of source and target sessions.
    print("\n=== Stage 2: 1-to-1 Tool Pairing ===")
    bundle_paired = utility.pair_source_target_spectra(
        bundle_raw, config["pairing"]
    )
    source_tool = str(config["pairing"]["source_tool"])
    df_src = bundle_paired.df_meta[bundle_paired.df_meta["tool"] == source_tool]
    print(
        f"Paired sessions: "
        f"{df_src['target_measurement_id'].dropna().nunique()}"
        f"/{df_src['measurement_id'].nunique()}"
    )

    # Stage 3: primary and optional 2nd-stage session splitting.
    print("\n=== Stage 3: Train-Val-Test Session Splitting ===")
    split_res = utility.split_measurement_sessions(
        bundle_paired, config["splitting"]
    )
    print(
        f"Session splits: train={len(split_res.session_splits['train'])}, "
        f"val={len(split_res.session_splits['val'])}, "
        f"test={len(split_res.session_splits['test'])}"
    )

    second_stage_cfg = config.get("second_stage", {})
    split_res_2nd: SplitResult | None = None
    if bool(second_stage_cfg.get("enabled", False)):
        split_2nd_cfg = {
            **second_stage_cfg["splitting"],
            "split_column": "split_2nd_model",
            "allow_unassigned": True,
        }
        split_res_2nd = utility.split_measurement_sessions(
            split_res.bundle, split_2nd_cfg
        )
        print(
            f"2nd-stage session splits: "
            f"train={len(split_res_2nd.session_splits['train'])}, "
            f"val={len(split_res_2nd.session_splits['val'])}, "
            f"test={len(split_res_2nd.session_splits['test'])}"
        )

    return split_res, split_res_2nd, source_tool


def _run_stage_4(
    bundle_in: SpectralDataBundle,
    config: dict[str, Any],
    show_plots: bool,
) -> _Stage4Artifacts:
    """Execute Stage 4 noise analysis and gated regional de-noising."""
    # Stage 4a: spectral noise and SNR estimation.
    print("\n=== Stage 4: Noise Analysis & Regional De-noising ===")
    noise_res = denoise.perform_spectral_noise_analysis(
        bundle_in, config["noise_analysis"]
    )
    print(
        f"Analysed {noise_res.ary_signal.shape[0]} regional spectra; "
        f"mean noise sigma={noise_res.bundle.df_meta['gp_noise_sigma'].mean():.4g}, "
        f"mean SNR={noise_res.bundle.df_meta['gp_snr'].mean():.4g}"
    )

    # Gate Stage 4b denoising and 2x Shirley comparison on active usage.
    apply_denoise = bool(config["denoise"]["apply_denoise"])
    denoise_plot_active = _is_denoise_comparison_plot_active(config, show_plots)
    if not apply_denoise and not denoise_plot_active:
        print(
            "Skipping regional de-noising and atomic-% comparison "
            "(apply_denoise=False and denoise comparison plots disabled)."
        )
        return _Stage4Artifacts(
            noise_res=noise_res,
            denoise_res=None,
            df_denoise_atomic_samples=pd.DataFrame(),
            df_denoise_atomic_summary=pd.DataFrame(),
        )

    denoise_res = denoise.denoise_regional_spectra(
        noise_res.bundle, config["denoise"]
    )
    selected_den = denoise.select_denoise_rows(
        denoise_res.bundle_denoised.df_meta, config["denoise"]
    )
    modified_mask = denoise_res.bundle_denoised.df_meta.index.isin(
        selected_den.index
    ).to_numpy(dtype=bool)
    bundle_denoised_q = utility.populate_bundle_quantification_columns(
        denoise_res.bundle_denoised,
        config["quantification"],
        tier="denoised",
        activate=apply_denoise,
        base_bundle=denoise_res.bundle_non_denoised,
        modified_mask=modified_mask,
    )
    active_ary = denoise_res.bundle_active.ary_intensity
    denoise_res = DenoiseResult(
        bundle_active=SpectralDataBundle(
            active_ary,
            bundle_denoised_q.ary_energy,
            bundle_denoised_q.df_meta,
        ).validate(),
        bundle_non_denoised=denoise_res.bundle_non_denoised,
        bundle_denoised=bundle_denoised_q,
    )
    df_den_samples, df_den_summary = (
        utility.compare_denoised_atomic_percentages(
            denoise_res.bundle_non_denoised,
            denoise_res.bundle_denoised,
            config["denoise"],
        )
    )
    print(
        f"Denoised regions={config['denoise']['regions']} "
        f"(method={config['denoise']['method']}, "
        f"apply_denoise={apply_denoise})"
    )
    if not df_den_summary.empty:
        print(
            "\nDenoised vs. Non-Denoised Atomic % Comparison:\n",
            df_den_summary.to_string(index=False),
        )
    return _Stage4Artifacts(
        noise_res=noise_res,
        denoise_res=denoise_res,
        df_denoise_atomic_samples=df_den_samples,
        df_denoise_atomic_summary=df_den_summary,
    )


def _run_stage_5(
    bundle_in: SpectralDataBundle,
    config: dict[str, Any],
) -> tuple[PreprocessResult, NormalizationResult, StandardizationResult]:
    """Execute Stage 5 preprocessing, normalization, and RMS standardization."""
    print("\n=== Stage 5: Pre-processing ===")
    prep_res = utility.preprocess(bundle_in, config=config)
    df_meta = prep_res.bundle.df_meta
    print(
        f"Calculated spectral metrics: "
        f"mean regional intensity={df_meta['mean_intensity_single_region'].mean():.2f}, "
        f"mean die intensity={df_meta['mean_intensity_single_die'].mean():.2f}, "
        f"mean regional flux={df_meta['total_flux_single_region'].mean():.2f}, "
        f"mean die flux={df_meta['total_flux_single_die'].mean():.2f}"
    )

    norm_res = utility.normalize_spectral_data(
        prep_res.bundle, config["normalization"]
    )
    std_res = utility.standardize_spectral_intensity(
        norm_res.bundle, config["standardization"]
    )
    print(
        f"Normalized intensity by {norm_res.normalization_mode}; "
        f"max={norm_res.bundle.ary_intensity.max():.4f}"
    )
    if std_res.enabled:
        print(
            f"Standardized model intensity by source-train RMS={std_res.rms:.6g}; "
            f"max={std_res.bundle.ary_intensity.max():.4f}"
        )
    return prep_res, norm_res, std_res


def _run_stage_9b_second_stage_residual(
    second_stage_cfg: dict[str, Any],
    bundle_norm: SpectralDataBundle,
    bundle_pred: SpectralDataBundle,
    encoding_spec: DatasetEncodingSpec,
    norm_mode: str,
) -> _SecondStageArtifacts:
    """Execute optional Stage 9B second-stage residual correction modeling."""
    # Build residual datasets and train Stage 9B correction models.
    print("\n=== Stage 9B: 2nd-Stage Residual Correction Modeling ===")
    datasets_2nd = models.build_second_stage_datasets(
        bundle_norm, bundle_pred, config=second_stage_cfg
    )
    for grp_name, ds_b in datasets_2nd.items():
        n_val = len(ds_b.dataset_val) if ds_b.dataset_val is not None else 0
        n_test = len(ds_b.dataset_test) if ds_b.dataset_test is not None else 0
        print(
            f"  [2nd:{grp_name}] train={len(ds_b.dataset_train)}, "
            f"val={n_val}, test={n_test}"
        )
    criterion_2nd = models.SpectralLoss(config=second_stage_cfg["cost"])
    results_2nd = models.train_second_stage_models(
        datasets_2nd,
        criterion_2nd,
        config=second_stage_cfg,
        encoding_spec=encoding_spec,
    )
    # Predict residual-corrected spectra and compare against Stage 9 once.
    bundle_pred_2nd, _ = models.predict_second_stage_spectra(
        results_2nd.models,
        bundle_pred,
        config=second_stage_cfg["prediction"],
        encoding_spec=encoding_spec,
    )
    bundle_pred_2nd = utility.populate_bundle_quantification_columns(
        bundle_pred_2nd, second_stage_cfg["quantification"], tier="active"
    )
    eval_cfg_2nd = {
        **second_stage_cfg,
        "normalization_mode": norm_mode,
    }
    tables_2nd = models.evaluate_second_stage_comparison(
        bundle_norm, bundle_pred, bundle_pred_2nd, config=eval_cfg_2nd
    )
    if not tables_2nd["spectral_comparison_2nd_model"].empty:
        print(
            "\nStage 9B Spectral Metrics (1st Model vs. 2-Layer Model):\n",
            tables_2nd["spectral_comparison_2nd_model"].to_string(index=False),
        )
    if not tables_2nd["atomic_comparison_2nd_model"].empty:
        print(
            "\nStage 9B Atomic % MAE (1st Model vs. 2-Layer Model):\n",
            tables_2nd["atomic_comparison_2nd_model"].to_string(index=False),
        )
    return _SecondStageArtifacts(
        bundle_pred_2nd=bundle_pred_2nd,
        results_2nd=results_2nd,
        tables_2nd=tables_2nd,
    )


def _build_second_stage_eval_bundles(
    bundle_norm: SpectralDataBundle, bundle_pred_2nd: SpectralDataBundle
) -> tuple[SpectralDataBundle, SpectralDataBundle]:
    """Copy target and 2nd-stage prediction bundles with split_2nd_model."""
    df_tgt_2nd = bundle_norm.df_meta.copy()
    df_tgt_2nd["split"] = df_tgt_2nd["split_2nd_model"]
    bundle_2nd_eval = SpectralDataBundle(
        bundle_norm.ary_intensity, bundle_norm.ary_energy, df_tgt_2nd
    )
    df_pred_2nd = bundle_pred_2nd.df_meta.copy()
    df_pred_2nd["split"] = df_pred_2nd["split_2nd_model"]
    bundle_pred_2nd_eval = SpectralDataBundle(
        bundle_pred_2nd.ary_intensity, bundle_pred_2nd.ary_energy, df_pred_2nd
    )
    return bundle_2nd_eval, bundle_pred_2nd_eval


def _run_stages_6_to_10(
    config: dict[str, Any],
    bundle_norm: SpectralDataBundle,
    norm_mode: str,
    std_res: StandardizationResult,
    encoding_spec: DatasetEncodingSpec,
    session_splits: dict[str, set[str]],
    *,
    show_plots: PlotMode = True,
) -> tuple[
    GPFluxResult,
    TrainingResult,
    SpectralDataBundle,
    _SecondStageArtifacts,
]:
    """Execute Stages 6-10 (GP flux, dataset, loss, train, predict, 9B)."""
    # Stage 6: GP die-flux drift modeling (gate plot precompute on toggles).
    print("\n=== Stage 6: Die Flux Prediction ===")
    want_tl, want_kc = _active_gp_flux_plot_flags(config, show_plots)
    gp_result = models.run_gp_flux_pipeline(
        bundle_norm.df_meta,
        config["gp_flux"],
        precompute_timeline=want_tl,
        precompute_kernel_contributions=want_kc,
    )
    if not want_tl and not want_kc:
        print(
            "Skipped GP die-flux plot precomputation "
            "(show_plots=False or GP plots disabled)."
        )
    print("\nDie Flux Error Performance Summary:")
    print(gp_result.df_metrics.to_string(index=False))

    # Stages 7-9: dataset construction, loss setup, and model training.
    print("\n=== Stage 7: Regional Dataset Definition & Patch Augmentation ===")
    bundle_model = std_res.bundle
    regional_datasets = models.create_regional_datasets(
        bundle_model.df_meta,
        bundle_model.ary_intensity,
        bundle_model.ary_energy,
        config=config["dataset"],
    )
    for region_name, ds_b in regional_datasets.items():
        n_val = len(ds_b.dataset_val) if ds_b.dataset_val is not None else 0
        n_test = len(ds_b.dataset_test) if ds_b.dataset_test is not None else 0
        print(
            f"  [{region_name}] train samples={len(ds_b.dataset_train)}, "
            f"val={n_val}, test={n_test}"
        )

    print("\n=== Stage 8: Cost Function Preparation ===")
    criterion = models.SpectralLoss(config=config["cost"])
    print(f"Initialized criterion: {criterion.__class__.__name__}")

    model_type = config["training"]["model_type"]
    print(f"\n=== Stage 9: Neural Model Training ({model_type}) ===")
    training_results = models.perform_model_training_and_bayesian_optimization(
        regional_datasets,
        criterion,
        config=config["training"],
        bayesian_opt_config=config["bayesian_opt"],
        encoding_spec=encoding_spec,
    )
    print("Model training completed across all regions.")

    # Stage 10: predict spectra and invert optional RMS standardization.
    print("\n=== Stage 10: Transformed Spectrum Prediction ===")
    prediction_cfg = {
        **config["prediction"],
        "session_splits": session_splits,
    }
    bundle_pred_std = models.predict_spectra(
        models=training_results.models,
        data=bundle_model,
        config=prediction_cfg,
        encoding_spec=encoding_spec,
    )
    if std_res.enabled:
        bundle_pred = utility.inverse_standardize_spectral_intensity(
            bundle_pred_std, rms=std_res.rms
        )
    else:
        df_meta_pred = bundle_pred_std.df_meta.copy()
        df_meta_pred["intensity_standardization_rms"] = 1.0
        bundle_pred = SpectralDataBundle(
            bundle_pred_std.ary_intensity,
            bundle_pred_std.ary_energy,
            df_meta_pred,
        ).validate()
    bundle_pred = utility.populate_bundle_quantification_columns(
        bundle_pred, config["quantification"], tier="active"
    )
    print(
        f"Predicted spectra shape: {bundle_pred.ary_intensity.shape} "
        f"(total: {len(bundle_pred.df_meta)})"
    )

    second_stage_cfg = config.get("second_stage", {})
    if bool(second_stage_cfg.get("enabled", False)):
        second_stage_res = _run_stage_9b_second_stage_residual(
            second_stage_cfg,
            bundle_norm,
            bundle_pred,
            encoding_spec,
            norm_mode,
        )
    else:
        second_stage_res = _SecondStageArtifacts(None, None, {})

    return (
        gp_result,
        training_results,
        bundle_pred,
        second_stage_res,
    )


def _run_stages_11_to_12(
    config: dict[str, Any],
    run_dir: Path,
    bundle_norm: SpectralDataBundle,
    bundle_pred: SpectralDataBundle,
    norm_mode: str,
    source_tool: str,
    df_denoise_atomic_summary: pd.DataFrame,
    df_gp_metrics: pd.DataFrame,
    second_stage_res: _SecondStageArtifacts,
) -> tuple[
    SpectralDataBundle | None,
    SpectralDataBundle | None,
    pd.DataFrame,
    pd.DataFrame | None,
    pd.DataFrame,
]:
    """Execute Stages 11-12: metrics, atomic %, energy shifts, CSV export."""
    second_stage_cfg = config.get("second_stage", {})
    second_stage_tables = dict(second_stage_res.tables_2nd)

    # Stage 11: spectral error metrics for 1st- and optional 2nd-stage models.
    print("\n=== Stage 11: Quantitative Model Evaluation ===")
    df_pred_metrics, _ = utility.calculate_prediction_metrics(
        bundle_norm, bundle_pred, config=config["metrics_report"]
    )
    print(
        "\nMetrics (Train vs. Test):\n",
        utility.format_side_by_side_metrics(
            df_pred_metrics, config=config["metrics_report"]
        ).to_string(index=False),
    )

    bundle_2nd_eval: SpectralDataBundle | None = None
    bundle_pred_2nd_eval: SpectralDataBundle | None = None
    if second_stage_res.bundle_pred_2nd is not None:
        bundle_2nd_eval, bundle_pred_2nd_eval = _build_second_stage_eval_bundles(
            bundle_norm, second_stage_res.bundle_pred_2nd
        )
        df_metrics_2nd = second_stage_tables["prediction_metrics_2nd_model"]
        print(
            "\nMetrics - 2nd Model:\n",
            utility.format_side_by_side_metrics(
                df_metrics_2nd, config=second_stage_cfg["metrics_report"]
            ).to_string(index=False),
        )

    # Stage 12: atomic-% quantification, peak shifts, and CSV archival.
    print("\n=== Stage 12: Atomic % Quantification ===")
    quant_report_cfg = {
        **config["metrics_report"],
        "normalization_mode": norm_mode,
    }
    df_ap_samples, df_ap_summary = (
        utility.calculate_atomic_percentage_split_statistics(
            bundle_norm, bundle_pred, config=quant_report_cfg
        )
    )
    print(
        "\nAtomic % (Train vs. Test):\n",
        utility.format_side_by_side_atomic_percentages(
            df_ap_summary, config=config["metrics_report"]
        ).to_string(index=False),
    )

    df_ap_samples_2nd: pd.DataFrame | None = None
    if bundle_2nd_eval is not None and bundle_pred_2nd_eval is not None:
        df_ap_samples_2nd = second_stage_tables[
            "atomic_percentage_samples_2nd_model"
        ]
        df_ap_summary_2nd = second_stage_tables[
            "atomic_percentage_summary_2nd_model"
        ]
        print(
            "\nAtomic % - 2nd Model:\n",
            utility.format_side_by_side_atomic_percentages(
                df_ap_summary_2nd, config=second_stage_cfg["metrics_report"]
            ).to_string(index=False),
        )

    df_peak_energy_shifts = utility.compute_paired_energy_shifts(
        bundle_norm, config={"source_tool": source_tool}
    )
    utility.save_run_metric_tables(
        run_dir,
        {
            "denoise_atomic_summary": df_denoise_atomic_summary,
            "gp_flux_metrics": df_gp_metrics,
            "prediction_metrics": df_pred_metrics,
            "atomic_percentage_samples": df_ap_samples,
            "atomic_percentage_summary": df_ap_summary,
            "peak_energy_shifts": df_peak_energy_shifts,
            **second_stage_tables,
        },
    )
    return (
        bundle_2nd_eval,
        bundle_pred_2nd_eval,
        df_ap_samples,
        df_ap_samples_2nd,
        df_peak_energy_shifts,
    )


def _precompute_denoise_plot_payloads(
    viz_inputs: VisualizationInputs,
    dispatch_cfg: dict[str, Any],
    plots_cfg: dict[str, Any],
    plots_active: bool,
) -> None:
    """Compute optional denoise plot contracts before Stage 13 rendering."""
    if not plots_active:
        return
    if is_plot_active(plots_cfg["gp_hyperparameter_convergence"]):
        # Preserve all-region tracing; resolve_pipeline_config defaults
        # noise_analysis.regions to [example_region].
        gp_conv_cfg = {
            **(dispatch_cfg.get("noise_analysis_config") or {}),
            "die": dispatch_cfg["die"],
            "regions": None,
        }
        viz_inputs.gp_hyperparameter_convergence = (
            denoise.compute_gp_hyperparameter_convergence_data(
                viz_inputs.data_original,
                config=gp_conv_cfg,
            )
        )
    denoise_comp_cfg = dispatch_cfg.get("denoise_comparison_config")
    if (
        is_plot_active(plots_cfg["denoise_comparison"])
        and isinstance(denoise_comp_cfg, dict)
        and denoise_comp_cfg
    ):
        viz_inputs.denoise_comparison = (
            denoise.compute_denoise_comparison_data(
                viz_inputs.data_original, denoise_comp_cfg
            )
        )


def _precompute_matched_prediction_indices(
    viz_inputs: VisualizationInputs,
) -> None:
    """Match source/target/prediction indices for Stage 9 and optional 9B."""
    if viz_inputs.data_predicted is not None:
        viz_inputs.matched_prediction_indices = (
            utility.match_prediction_source_target_indices(
                viz_inputs.data_original.df_meta,
                viz_inputs.data_predicted.df_meta,
            )
        )
    if viz_inputs.data_predicted_2nd is not None:
        orig_2nd = viz_inputs.data_original_2nd or viz_inputs.data_original
        viz_inputs.matched_prediction_indices_2nd = (
            utility.match_prediction_source_target_indices(
                orig_2nd.df_meta,
                viz_inputs.data_predicted_2nd.df_meta,
            )
        )


def _precompute_utility_plot_payloads(
    viz_inputs: VisualizationInputs,
    config: dict[str, Any],
    dispatch_cfg: dict[str, Any],
    plots_cfg: dict[str, Any],
    plots_active: bool,
) -> None:
    """Compute optional utility plot contracts before Stage 13 rendering."""
    if not plots_active:
        return
    # Precompute Shirley background curves for the configured die.
    if is_plot_active(plots_cfg["shirley_background"]):
        shirley_cfg = {
            **(dispatch_cfg.get("quantification_config") or {}),
            "die": dispatch_cfg["die"],
        }
        viz_inputs.shirley_background_plot = (
            utility.compute_shirley_background_plot_data(
                viz_inputs.data_original, shirley_cfg
            )
        )
    # Precompute sliding-window slice geometry and matched prediction indices.
    if bool(config["global"]["use_sliding_window"]) and is_plot_active(
        plots_cfg["sliding_window_slices"]
    ):
        viz_inputs.sliding_window_plot = (
            utility.compute_sliding_window_plot_data_for_bundle(
                viz_inputs.data_original,
                dispatch_cfg.get("dataset_config") or {},
                source_tool=config["global"]["source_tool"],
                region=config["global"]["example_region"],
            )
        )
    if is_plot_active(plots_cfg["prediction_comparison"]) or is_plot_active(
        plots_cfg["regional_spectrum_distribution"]
    ):
        _precompute_matched_prediction_indices(viz_inputs)


def _dispatch_stage_13_plots(
    config: dict[str, Any],
    show_plots: PlotMode,
    viz_inputs: VisualizationInputs,
    split_res: SplitResult,
    split_res_2nd: SplitResult | None,
) -> None:
    """Run diagnostics explicitly, dispatch built-in plots, and show if open."""
    print("\n=== Stage 13: Diagnostic Visualization Dispatching ===")
    print("Generating demonstration plots via dispatcher...")
    dispatch_cfg = {
        **config["visualization"],
        "show_plots": show_plots,
        "session_splits": split_res.session_splits,
        "session_splits_2nd": (
            split_res_2nd.session_splits if split_res_2nd is not None else None
        ),
        "dataset_config": config.get("dataset"),
        "gp_flux_config": config.get("gp_flux"),
        "noise_analysis_config": config.get("noise_analysis"),
        "quantification_config": config.get("quantification"),
        "denoise_comparison_config": config.get("denoise", {}).get(
            "denoise_comparison"
        ),
    }
    plots_cfg = {
        **visualization.DEFAULT_PLOT_TOGGLES,
        **(config["visualization"].get("plots") or {}),
    }
    plots_active = is_plot_active(show_plots)
    run_ratio = plots_active and is_plot_active(
        plots_cfg["intensity_ratio_diagnostics"]
    )
    run_overlap = plots_active and is_plot_active(
        plots_cfg["spot_overlap_diagnostics"]
    )
    # Compute diagnostic, denoise, and utility plot payloads before rendering.
    viz_inputs.diagnostics_result = diagnostics.run_data_diagnostics(
        viz_inputs.data_original,
        dispatch_cfg,
        run_ratio=run_ratio,
        run_overlap=run_overlap,
    )
    _precompute_denoise_plot_payloads(
        viz_inputs, dispatch_cfg, plots_cfg, plots_active
    )
    _precompute_utility_plot_payloads(
        viz_inputs, config, dispatch_cfg, plots_cfg, plots_active
    )
    rendered = visualization.dispatch_visualizations(
        viz_inputs,
        config=dispatch_cfg,
    )
    if plt.get_fignums():
        print("Showing plots (close plot windows to finish execution)...")
        plt.show()
    elif not rendered:
        print("No active plots produced figures.")
    else:
        print("All active plots were saved without display (save_only mode).")


def _run_pipeline_stages(
    config: dict[str, Any],
    run_dir: Path,
    show_plots: PlotMode,
) -> None:
    """Execute pipeline stages 1-13 with explicit typed data flow."""
    # Stages 1-12: execute modeling, evaluation, and quantification pipeline.
    split_res, split_res_2nd, source_tool = _run_stages_1_to_3(config)
    stage3_bundle = (
        split_res_2nd.bundle
        if split_res_2nd is not None
        else split_res.bundle
    )
    stage3_bundle = utility.populate_bundle_quantification_columns(
        stage3_bundle, config["quantification"], tier="raw"
    )
    stage4 = _run_stage_4(stage3_bundle, config, show_plots)
    active_bundle = (
        stage4.denoise_res.bundle_active
        if stage4.denoise_res is not None
        else stage4.noise_res.bundle
    )
    prep_res, norm_res, std_res = _run_stage_5(active_bundle, config)
    gp_result, training_results, bundle_pred, stage9b = _run_stages_6_to_10(
        config,
        norm_res.bundle,
        norm_res.normalization_mode,
        std_res,
        prep_res.encoding_spec,
        split_res.session_splits,
        show_plots=show_plots,
    )
    (
        bundle_2nd_eval,
        bundle_pred_2nd_eval,
        df_ap_samples,
        df_ap_samples_2nd,
        df_peak_energy_shifts,
    ) = _run_stages_11_to_12(
        config,
        run_dir,
        norm_res.bundle,
        bundle_pred,
        norm_res.normalization_mode,
        source_tool,
        stage4.df_denoise_atomic_summary,
        gp_result.df_metrics,
        stage9b,
    )
    if not is_plot_active(show_plots):
        return

    # Stage 13: pack typed VisualizationInputs and dispatch active plots.
    denoise_pair = (
        (
            stage4.denoise_res.bundle_non_denoised.ary_intensity,
            stage4.denoise_res.bundle_denoised.ary_intensity,
        )
        if stage4.denoise_res is not None
        else None
    )
    viz_inputs = VisualizationInputs(
        data_original=norm_res.bundle,
        data_predicted=bundle_pred,
        data_original_2nd=bundle_2nd_eval,
        data_predicted_2nd=bundle_pred_2nd_eval,
        training_results=training_results,
        training_results_2nd=stage9b.results_2nd,
        df_atomic_percentage_samples=df_ap_samples,
        df_atomic_percentage_samples_2nd=df_ap_samples_2nd,
        gp_result=gp_result,
        noise_analysis=(
            stage4.noise_res.ary_signal,
            stage4.noise_res.ary_noise,
        ),
        denoise_intensity_pair=denoise_pair,
        df_denoise_atomic_samples=stage4.df_denoise_atomic_samples,
        df_peak_energy_shifts=df_peak_energy_shifts,
    )
    _dispatch_stage_13_plots(
        config, show_plots, viz_inputs, split_res, split_res_2nd
    )


if __name__ == "__main__":
    main()
