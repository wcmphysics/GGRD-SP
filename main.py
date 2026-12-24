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
import models
import utility
from utility import (
    DatasetEncodingSpec,
    DenoiseResult,
    NoiseAnalysisResult,
    NormalizationResult,
    PreprocessResult,
    SpectralDataBundle,
    SplitResult,
    StandardizationResult,
    VisualizationInputs,
)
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
    results_2nd: dict[str, Any] | None
    tables_2nd: dict[str, Any]


def main() -> None:
    """Execute sequential pipeline stages 1-13 and archive run outputs."""
    # Resolve experiment YAML, plot display switch, and CPU sparse invariants.
    experiment_config = "config/pmg_pmg_e.yaml"
    experiment_path = utility.resolve_experiment_path(
        experiment_config, cli_args=sys.argv[1:]
    )
    config = utility.load_config(experiment_path)
    cli_allows_plots = "--no-plots" not in sys.argv and "--headless" not in sys.argv
    show_plots = cli_allows_plots and bool(
        config["visualization"]["show_plots"]
    )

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
    config: dict[str, Any], show_plots: bool
) -> bool:
    """Return True when plotting needs raw-vs-denoised Stage 4b artifacts."""
    if not show_plots:
        return False
    plots_cfg = config.get("visualization", {}).get("plots", {}) or {}
    defaults = visualization.DEFAULT_PLOT_TOGGLES
    return bool(
        plots_cfg.get(
            "denoise_spectrum_comparison",
            defaults["denoise_spectrum_comparison"],
        )
    ) or bool(
        plots_cfg.get(
            "denoise_atomic_percentage_mae",
            defaults["denoise_atomic_percentage_mae"],
        )
    )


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
) -> _SecondStageArtifacts:
    """Execute optional Stage 9B second-stage residual correction modeling."""
    # Build residual datasets and train Stage 9B correction models.
    print("\n=== Stage 9B: 2nd-Stage Residual Correction Modeling ===")
    datasets_2nd = models.build_second_stage_datasets(
        bundle_norm, bundle_pred, config=second_stage_cfg
    )
    for grp_name, ds_b in datasets_2nd.items():
        n_val = len(ds_b["dataset_val"]) if ds_b["dataset_val"] is not None else 0
        n_test = (
            len(ds_b["dataset_test"]) if ds_b["dataset_test"] is not None else 0
        )
        print(
            f"  [2nd:{grp_name}] train={len(ds_b['dataset_train'])}, "
            f"val={n_val}, test={n_test}"
        )
    criterion_2nd = models.SpectralLoss(config=second_stage_cfg["cost"])
    results_2nd = models.train_second_stage_models(
        datasets_2nd,
        criterion_2nd,
        config=second_stage_cfg,
        encoding_spec=encoding_spec,
    )
    # Predict residual-corrected spectra and compare against Stage 9.
    bundle_pred_2nd, _ = models.predict_second_stage_spectra(
        results_2nd["models"],
        bundle_pred,
        config=second_stage_cfg["prediction"],
        encoding_spec=encoding_spec,
    )
    tables_2nd = models.evaluate_second_stage_comparison(
        bundle_norm, bundle_pred, bundle_pred_2nd, config=second_stage_cfg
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
    std_res: StandardizationResult,
    encoding_spec: DatasetEncodingSpec,
    session_splits: dict[str, set[str]],
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    dict[str, Any],
    SpectralDataBundle,
    _SecondStageArtifacts,
]:
    """Execute Stages 6-10 (GP flux, dataset, loss, train, predict, 9B)."""
    # Stage 6: GP die-flux drift modeling.
    print("\n=== Stage 6: Die Flux Prediction ===")
    gp_bundle, df_gp_metrics = models.run_gp_flux_pipeline(
        bundle_norm.df_meta, config["gp_flux"]
    )
    print("\nDie Flux Error Performance Summary:")
    print(df_gp_metrics.to_string(index=False))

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
        print(
            f"  [{region_name}] train samples={len(ds_b['dataset_train'])}, "
            f"val={len(ds_b['dataset_val'])}, test={len(ds_b['dataset_test'])}"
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
        models=training_results["models"],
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
    print(
        f"Predicted spectra shape: {bundle_pred.ary_intensity.shape} "
        f"(total: {len(bundle_pred.df_meta)})"
    )

    second_stage_cfg = config.get("second_stage", {})
    if bool(second_stage_cfg.get("enabled", False)):
        second_stage_res = _run_stage_9b_second_stage_residual(
            second_stage_cfg, bundle_norm, bundle_pred, encoding_spec
        )
    else:
        second_stage_res = _SecondStageArtifacts(None, None, {})

    return (
        gp_bundle,
        df_gp_metrics,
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
        df_metrics_2nd, _ = utility.calculate_prediction_metrics(
            bundle_2nd_eval,
            bundle_pred_2nd_eval,
            config=second_stage_cfg["metrics_report"],
        )
        print(
            "\nMetrics - 2nd Model:\n",
            utility.format_side_by_side_metrics(
                df_metrics_2nd, config=second_stage_cfg["metrics_report"]
            ).to_string(index=False),
        )
        second_stage_tables["prediction_metrics_2nd_model"] = df_metrics_2nd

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
        quant_2nd_cfg = {
            **second_stage_cfg["metrics_report"],
            "normalization_mode": norm_mode,
        }
        df_ap_samples_2nd, df_ap_summary_2nd = (
            utility.calculate_atomic_percentage_split_statistics(
                bundle_2nd_eval, bundle_pred_2nd_eval, config=quant_2nd_cfg
            )
        )
        print(
            "\nAtomic % - 2nd Model:\n",
            utility.format_side_by_side_atomic_percentages(
                df_ap_summary_2nd, config=second_stage_cfg["metrics_report"]
            ).to_string(index=False),
        )
        second_stage_tables["atomic_percentage_samples_2nd_model"] = (
            df_ap_samples_2nd
        )
        second_stage_tables["atomic_percentage_summary_2nd_model"] = (
            df_ap_summary_2nd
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


def _run_pipeline_stages(
    config: dict[str, Any],
    run_dir: Path,
    show_plots: bool,
) -> None:
    """Execute pipeline stages 1-13 with explicit typed data flow."""
    # Stages 1-12: execute modeling, evaluation, and quantification pipeline.
    split_res, split_res_2nd, source_tool = _run_stages_1_to_3(config)
    stage4 = _run_stage_4(split_res.bundle, config, show_plots)
    active_bundle = (
        stage4.denoise_res.bundle_active
        if stage4.denoise_res is not None
        else stage4.noise_res.bundle
    )
    prep_res, norm_res, std_res = _run_stage_5(active_bundle, config)
    gp_bundle, df_gp_metrics, training_results, bundle_pred, stage9b = (
        _run_stages_6_to_10(
            config,
            norm_res.bundle,
            std_res,
            prep_res.encoding_spec,
            split_res.session_splits,
        )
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
        df_gp_metrics,
        stage9b,
    )
    if not show_plots:
        return

    # Stage 13: pack typed VisualizationInputs and dispatch enabled plots.
    print("\n=== Stage 13: Diagnostic Visualization Dispatching ===")
    print("Generating demonstration plots via dispatcher...")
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
        gp_bundle=gp_bundle,
        noise_analysis=(
            stage4.noise_res.ary_signal,
            stage4.noise_res.ary_noise,
        ),
        denoise_intensity_pair=denoise_pair,
        df_denoise_atomic_samples=stage4.df_denoise_atomic_samples,
        df_peak_energy_shifts=df_peak_energy_shifts,
    )
    dispatch_cfg = {
        **config["visualization"],
        "show_plots": show_plots,
        "session_splits": split_res.session_splits,
        "session_splits_2nd": (
            split_res_2nd.session_splits if split_res_2nd is not None else None
        ),
        "dataset_config": config.get("dataset"),
        "gp_flux_config": config.get("gp_flux"),
        "denoise_comparison_config": config.get("denoise", {}).get(
            "denoise_comparison"
        ),
    }
    visualization.dispatch_visualizations(viz_inputs, config=dispatch_cfg)
    print("Showing plots (close plot windows to finish execution)...")
    plt.show()


if __name__ == "__main__":
    main()
