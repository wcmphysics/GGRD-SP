"""Main execution pipeline for GGRD-SP.

Orchestrates sequential end-to-end XPS spectral transfer stages:
1. Synthetic spectrum reading/generation.
2. Temporal pairing of source and target measurements.
3. Train, validation, and test session-level splitting.
4. Spectral noise and SNR analysis and regional spectrum de-noising.
5. Pre-processing: physical metric calculation, tool and region mapping,
   feature standardization, and spectral normalization.
6. Die flux prediction and baseline drift modeling.
7. Regional dataset definition and sliding window patch augmentation.
8. Multi-component spectral loss preparation.
9. Neural network model training and Bayesian hyperparameter optimization.
10. Cross-tool transformed spectrum prediction.
11. Quantitative model evaluation across train and test partitions.
12. Shirley background subtraction and atomic percentage quantification.
13. Diagnostic visualization dispatching.
"""

import sys
from typing import Any
import warnings
import matplotlib.pyplot as plt
import torch

import denoise
import models
import utility
from utility import SpectralDataBundle
import visualization


def main() -> None:
    """Execute sequential key stages: generation, pairing, splitting,
    noise analysis and denoising, preprocessing, die flux prediction, dataset
    construction, cost preparation, training, prediction, evaluation,
    quantification, and visualization.

    Available model_type: resnet, unet, aspp, inception_time, tcn, fpn,
    aspp_with_transformer.
    """
    # =========================================================================
    # GLOBAL SETUP & CONFIGURATIONS (Loaded and resolved from YAML)
    # =========================================================================
    # Explicit active experiment (overridden when --experiment is passed)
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


def _run_stages_1_to_3_generation_pairing_splitting(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Execute Stages 1-3: generation, tool pairing, and session splitting."""
    # Stage 1: synthetic spectrum generation.
    print("=== Stage 1: Data Generation ===")
    bundle = SpectralDataBundle(
        *utility.generate_pseudo_measurements(config["data_generation"])
    ).validate()
    print(
        f"Generated raw spectra: {bundle.ary_intensity.shape[0]} rows, "
        f"{bundle.ary_intensity.shape[1]} points"
    )

    # Stage 2: 1-to-1 temporal pairing of source and target sessions.
    print("\n=== Stage 2: 1-to-1 Tool Pairing ===")
    df_meta = utility.pair_source_target_spectra(bundle.df_meta, config["pairing"])
    bundle = SpectralDataBundle(
        bundle.ary_intensity, bundle.ary_energy, df_meta
    ).validate()
    source_tool = str(config["pairing"]["source_tool"])
    df_source_tool = bundle.df_meta[bundle.df_meta["tool"] == source_tool]
    print(
        f"Paired sessions: "
        f"{df_source_tool['target_measurement_id'].dropna().nunique()}"
        f"/{df_source_tool['measurement_id'].nunique()}"
    )

    # Stage 3: primary and optional 2nd-stage session-level splitting.
    print("\n=== Stage 3: Train-Val-Test Session Splitting ===")
    df_meta, _, session_splits = utility.split_measurement_sessions(
        bundle.df_meta, config["splitting"]
    )
    bundle = SpectralDataBundle(
        bundle.ary_intensity, bundle.ary_energy, df_meta
    ).validate()
    print(
        f"Session splits: train={len(session_splits['train'])}, "
        f"val={len(session_splits['val'])}, test={len(session_splits['test'])}"
    )

    second_stage_cfg = config.get("second_stage", {})
    second_stage_enabled = bool(second_stage_cfg.get("enabled", False))
    session_splits_2nd = None
    if second_stage_enabled:
        split_2nd_cfg = {
            **second_stage_cfg["splitting"],
            "split_column": "split_2nd_model",
            "allow_unassigned": True,
        }
        df_meta, _, session_splits_2nd = utility.split_measurement_sessions(
            bundle.df_meta, split_2nd_cfg
        )
        bundle = SpectralDataBundle(
            bundle.ary_intensity, bundle.ary_energy, df_meta
        ).validate()
        print(
            f"2nd-stage session splits: train={len(session_splits_2nd['train'])}, "
            f"val={len(session_splits_2nd['val'])}, "
            f"test={len(session_splits_2nd['test'])}"
        )

    return {
        "bundle": bundle,
        "source_tool": source_tool,
        "session_splits": session_splits,
        "session_splits_2nd": session_splits_2nd,
        "second_stage_cfg": second_stage_cfg,
        "second_stage_enabled": second_stage_enabled,
    }


def _run_stages_4_to_5_denoise_and_preprocess(
    config: dict[str, Any], state: dict[str, Any]
) -> dict[str, Any]:
    """Execute Stages 4-5: noise analysis, denoising, preprocess, normalize."""
    bundle: SpectralDataBundle = state["bundle"]

    # Stage 4: spectral noise analysis and optional regional de-noising.
    print("\n=== Stage 4: Noise Analysis & Regional De-noising ===")
    ary_sig, ary_noise, df_meta = denoise.perform_spectral_noise_analysis(
        bundle.ary_intensity,
        bundle.ary_energy,
        bundle.df_meta,
        config["noise_analysis"],
    )
    bundle = SpectralDataBundle(
        bundle.ary_intensity, bundle.ary_energy, df_meta
    ).validate()
    print(
        f"Analysed {ary_sig.shape[0]} regional spectra; "
        f"mean noise sigma={bundle.df_meta['gp_noise_sigma'].mean():.4g}, "
        f"mean SNR={bundle.df_meta['gp_snr'].mean():.4g}"
    )

    ary_active, ary_non_den, ary_den = denoise.denoise_regional_spectra(
        bundle.ary_intensity, bundle.ary_energy, bundle.df_meta, config["denoise"]
    )
    bundle = SpectralDataBundle(
        ary_active, bundle.ary_energy, bundle.df_meta
    ).validate()
    df_den_samples, df_den_summary = denoise.compare_denoised_atomic_percentages(
        bundle.ary_energy,
        (ary_non_den, ary_den),
        bundle.df_meta,
        config["denoise"],
    )
    print(
        f"Denoised regions={config['denoise']['regions']} "
        f"(method={config['denoise']['method']}, "
        f"apply_denoise={config['denoise']['apply_denoise']})"
    )
    if not df_den_summary.empty:
        print(
            "\nDenoised vs. Non-Denoised Atomic % Comparison:\n",
            df_den_summary.to_string(index=False),
        )

    # Stage 5: physical metrics, mappings, normalization, and standardization.
    print("\n=== Stage 5: Pre-processing ===")
    prep_res = utility.preprocess(
        bundle.ary_intensity, bundle.ary_energy, bundle.df_meta, config=config
    )
    df_meta = prep_res[0]
    print(
        f"Calculated spectral metrics: "
        f"mean regional intensity={df_meta['mean_intensity_single_region'].mean():.2f}, "
        f"mean die intensity={df_meta['mean_intensity_single_die'].mean():.2f}, "
        f"mean regional flux={df_meta['total_flux_single_region'].mean():.2f}, "
        f"mean die flux={df_meta['total_flux_single_die'].mean():.2f}"
    )

    ary_norm, ary_energy, df_meta = utility.normalize_spectral_data(
        bundle.ary_intensity, bundle.ary_energy, df_meta, config["normalization"]
    )
    ary_model, ary_energy, df_meta_model = utility.standardize_spectral_intensity(
        ary_norm, ary_energy, df_meta.copy(), config["standardization"]
    )
    bundle = SpectralDataBundle(ary_norm, ary_energy, df_meta).validate()
    bundle_model = SpectralDataBundle(
        ary_model, ary_energy, df_meta_model
    ).validate()
    print(
        f"Normalized intensity by {config['normalization']['normalization_mode']}; "
        f"max={bundle.ary_intensity.max():.4f}"
    )
    if config["standardization"]["enabled"]:
        std_rms = float(
            df_meta_model.loc[
                df_meta_model["split"] == "train", "intensity_standardization_rms"
            ].iloc[0]
        )
        print(
            f"Standardized model intensity by source-train RMS={std_rms:.6g}; "
            f"max={bundle_model.ary_intensity.max():.4f}"
        )

    return {
        **state,
        "bundle": bundle,
        "bundle_model": bundle_model,
        "noise_analysis": (ary_sig, ary_noise),
        "denoise_intensity_pair": (ary_non_den, ary_den),
        "df_denoise_atomic_samples": df_den_samples,
        "df_denoise_atomic_summary": df_den_summary,
    }


def _run_stage_9b_second_stage_residual(
    second_stage_cfg: dict[str, Any],
    bundle: SpectralDataBundle,
    bundle_pred: SpectralDataBundle,
) -> tuple[SpectralDataBundle, dict[str, Any], dict[str, Any]]:
    """Execute optional Stage 9B second-stage residual correction modeling."""
    print("\n=== Stage 9B: 2nd-Stage Residual Correction Modeling ===")
    # Build 2nd-stage residual datasets and train correction models.
    datasets_2nd = models.build_second_stage_datasets(
        bundle, bundle_pred, config=second_stage_cfg
    )
    for grp_name, ds_b in datasets_2nd.items():
        n_val = len(ds_b["dataset_val"]) if ds_b["dataset_val"] is not None else 0
        n_test = len(ds_b["dataset_test"]) if ds_b["dataset_test"] is not None else 0
        print(
            f"  [2nd:{grp_name}] train={len(ds_b['dataset_train'])}, "
            f"val={n_val}, test={n_test}"
        )
    criterion_2nd = models.SpectralLoss(config=second_stage_cfg["cost"])
    results_2nd = models.train_second_stage_models(
        datasets_2nd, criterion_2nd, config=second_stage_cfg
    )
    # Predict 2nd-stage spectra and print comparison tables against 1st stage.
    bundle_pred_2nd, _ = models.predict_second_stage_spectra(
        results_2nd["models"], bundle_pred, config=second_stage_cfg["prediction"]
    )
    tables_2nd = models.evaluate_second_stage_comparison(
        bundle, bundle_pred, bundle_pred_2nd, config=second_stage_cfg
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
    return bundle_pred_2nd, results_2nd, tables_2nd


def _run_stages_6_to_10_modeling_and_prediction(
    config: dict[str, Any], state: dict[str, Any]
) -> dict[str, Any]:
    """Execute Stages 6-10 (plus optional Stage 9B residual modeling)."""
    bundle: SpectralDataBundle = state["bundle"]
    bundle_model: SpectralDataBundle = state["bundle_model"]

    # Stage 6: GP die-flux baseline drift modeling.
    print("\n=== Stage 6: Die Flux Prediction ===")
    gp_bundle, df_gp_metrics = models.run_gp_flux_pipeline(
        bundle.df_meta, config["gp_flux"]
    )
    print("\nDie Flux Error Performance Summary:")
    print(df_gp_metrics.to_string(index=False))

    # Stages 7-8: dataset construction and loss initialization.
    print("\n=== Stage 7: Regional Dataset Definition & Patch Augmentation ===")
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

    # Stage 9: model training and Bayesian hyperparameter optimization.
    model_type = config["training"]["model_type"]
    print(f"\n=== Stage 9: Neural Model Training ({model_type}) ===")
    training_results = models.perform_model_training_and_bayesian_optimization(
        regional_datasets,
        criterion,
        config=config["training"],
        bayesian_opt_config=config["bayesian_opt"],
    )
    print("Model training completed across all regions.")

    # Stage 10: prediction and optional inverse RMS standardization.
    print("\n=== Stage 10: Transformed Spectrum Prediction ===")
    prediction_cfg = {
        **config["prediction"],
        "session_splits": state["session_splits"],
    }
    pred_intensities, pred_energies, df_meta_pred = models.predict_spectra(
        models=training_results["models"],
        data=bundle_model,
        config=prediction_cfg,
    )
    if config["standardization"]["enabled"]:
        pred_intensities, df_meta_pred = (
            utility.inverse_standardize_spectral_intensity(
                pred_intensities,
                df_meta_pred,
                reference_df_meta=bundle_model.df_meta,
            )
        )
    else:
        df_meta_pred = df_meta_pred.copy()
        df_meta_pred["intensity_standardization_rms"] = 1.0
    bundle_pred = SpectralDataBundle(
        pred_intensities, pred_energies, df_meta_pred
    ).validate()
    print(
        f"Predicted spectra shape: {bundle_pred.ary_intensity.shape} "
        f"(total: {len(bundle_pred.df_meta)})"
    )

    bundle_pred_2nd = None
    results_2nd = None
    second_stage_tables: dict[str, Any] = {}
    if state["second_stage_enabled"]:
        bundle_pred_2nd, results_2nd, second_stage_tables = (
            _run_stage_9b_second_stage_residual(
                state["second_stage_cfg"], bundle, bundle_pred
            )
        )

    return {
        **state,
        "gp_bundle": gp_bundle,
        "df_gp_metrics": df_gp_metrics,
        "training_results": training_results,
        "bundle_pred": bundle_pred,
        "bundle_pred_2nd": bundle_pred_2nd,
        "results_2nd": results_2nd,
        "second_stage_tables": second_stage_tables,
    }


def _build_second_stage_eval_bundles(
    bundle: SpectralDataBundle, bundle_pred_2nd: SpectralDataBundle
) -> tuple[SpectralDataBundle, SpectralDataBundle]:
    """Copy target and 2nd-stage prediction bundles with split_2nd_model."""
    df_tgt_2nd = bundle.df_meta.copy()
    df_tgt_2nd["split"] = df_tgt_2nd["split_2nd_model"]
    bundle_2nd_eval = SpectralDataBundle(
        bundle.ary_intensity, bundle.ary_energy, df_tgt_2nd
    )
    df_pred_2nd = bundle_pred_2nd.df_meta.copy()
    df_pred_2nd["split"] = df_pred_2nd["split_2nd_model"]
    bundle_pred_2nd_eval = SpectralDataBundle(
        bundle_pred_2nd.ary_intensity, bundle_pred_2nd.ary_energy, df_pred_2nd
    )
    return bundle_2nd_eval, bundle_pred_2nd_eval


def _run_stages_11_to_12_evaluation_and_quantification(
    config: dict[str, Any], run_dir: Any, state: dict[str, Any]
) -> dict[str, Any]:
    """Execute Stages 11-12: metrics, atomic %, energy shifts, CSV export."""
    bundle: SpectralDataBundle = state["bundle"]
    bundle_pred: SpectralDataBundle = state["bundle_pred"]
    bundle_pred_2nd = state["bundle_pred_2nd"]
    second_stage_cfg = state["second_stage_cfg"]
    second_stage_tables: dict[str, Any] = dict(state["second_stage_tables"])

    # Stage 11: quantitative spectral error metrics.
    print("\n=== Stage 11: Quantitative Model Evaluation ===")
    df_pred_metrics, _ = utility.calculate_prediction_metrics(
        bundle, bundle_pred, config=config["metrics_report"]
    )
    print(
        "\nMetrics (Train vs. Test):\n",
        utility.format_side_by_side_metrics(
            df_pred_metrics, config=config["metrics_report"]
        ).to_string(index=False),
    )
    bundle_2nd_eval = None
    bundle_pred_2nd_eval = None
    if bundle_pred_2nd is not None:
        bundle_2nd_eval, bundle_pred_2nd_eval = _build_second_stage_eval_bundles(
            bundle, bundle_pred_2nd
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

    # Stage 12: atomic-% quantification and paired peak energy shifts.
    print("\n=== Stage 12: Atomic % Quantification ===")
    norm_mode = config.get("normalization", {}).get("normalization_mode", "")
    if norm_mode in (
        "by_regional_max_intensity_of_source",
        "by_regional_max_intensity",
    ):
        warnings.warn(
            "Atomic percentage quantification in Stage 12 is executed on "
            f"spectra normalized with regional mode '{norm_mode}'. Regional "
            "normalization alters relative peak ratios between elements and "
            "produces distorted atomic concentrations.",
            UserWarning,
            stacklevel=2,
        )
    df_ap_samples, df_ap_summary = (
        utility.calculate_atomic_percentage_split_statistics(
            bundle, bundle_pred, config=config["metrics_report"]
        )
    )
    print(
        "\nAtomic % (Train vs. Test):\n",
        utility.format_side_by_side_atomic_percentages(
            df_ap_summary, config=config["metrics_report"]
        ).to_string(index=False),
    )
    df_ap_samples_2nd = None
    if bundle_2nd_eval is not None and bundle_pred_2nd_eval is not None:
        df_ap_samples_2nd, df_ap_summary_2nd = (
            utility.calculate_atomic_percentage_split_statistics(
                bundle_2nd_eval,
                bundle_pred_2nd_eval,
                config=second_stage_cfg["metrics_report"],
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
        bundle.ary_intensity,
        bundle.ary_energy,
        bundle.df_meta,
        config={"source_tool": state["source_tool"]},
    )
    utility.save_run_metric_tables(
        run_dir,
        {
            "denoise_atomic_summary": state["df_denoise_atomic_summary"],
            "gp_flux_metrics": state["df_gp_metrics"],
            "prediction_metrics": df_pred_metrics,
            "atomic_percentage_samples": df_ap_samples,
            "atomic_percentage_summary": df_ap_summary,
            "peak_energy_shifts": df_peak_energy_shifts,
            **second_stage_tables,
        },
    )
    return {
        **state,
        "bundle_2nd_eval": bundle_2nd_eval,
        "bundle_pred_2nd_eval": bundle_pred_2nd_eval,
        "df_atomic_percentage_samples": df_ap_samples,
        "df_atomic_percentage_samples_2nd": df_ap_samples_2nd,
        "df_peak_energy_shifts": df_peak_energy_shifts,
    }


def _dispatch_stage_13_visualizations(
    config: dict[str, Any], show_plots: bool, state: dict[str, Any]
) -> None:
    """Execute Stage 13: dispatch diagnostic figures when plotting is active."""
    if not show_plots:
        return
    print("\n=== Stage 13: Diagnostic Visualization Dispatching ===")
    print("Generating demonstration plots via dispatcher...")
    # Assemble pipeline data and config payloads for the plot dispatcher.
    bundle: SpectralDataBundle = state["bundle"]
    pipeline_plot_data = {
        "df_meta": bundle.df_meta,
        "ary_intensity": bundle.ary_intensity,
        "ary_energy": bundle.ary_energy,
        "data_original": bundle,
        "data_original_2nd": state["bundle_2nd_eval"],
        "data_predicted": state["bundle_pred"],
        "data_predicted_2nd": state["bundle_pred_2nd_eval"],
        "training_results": state["training_results"],
        "training_results_2nd": state["results_2nd"],
        "df_atomic_percentage_samples": state["df_atomic_percentage_samples"],
        "df_atomic_percentage_samples_2nd": state[
            "df_atomic_percentage_samples_2nd"
        ],
        "gp_bundle": state["gp_bundle"],
        "gp_die_flux_bundle": state["gp_bundle"],
        "gp_flux_config": config.get("gp_flux"),
        "noise_analysis": state["noise_analysis"],
        "denoise_intensity_pair": state["denoise_intensity_pair"],
        "df_denoise_atomic_samples": state["df_denoise_atomic_samples"],
        "df_peak_energy_shifts": state["df_peak_energy_shifts"],
    }
    dispatch_cfg = {
        **config["visualization"],
        "show_plots": show_plots,
        "session_splits": state["session_splits"],
        "session_splits_2nd": state["session_splits_2nd"],
        "dataset_config": config.get("dataset"),
        "gp_flux_config": config.get("gp_flux"),
        "denoise_comparison_config": config.get("denoise", {}).get(
            "denoise_comparison"
        ),
    }
    # Render enabled diagnostic plots and block until windows are closed.
    visualization.dispatch_visualizations(
        pipeline_plot_data, config=dispatch_cfg
    )
    print("Showing plots (close plot windows to finish execution)...")
    plt.show()


def _run_pipeline_stages(
    config: dict,
    run_dir,
    show_plots: bool,
) -> None:
    """Execute pipeline stages 1-13 and archive summary tables."""
    state = _run_stages_1_to_3_generation_pairing_splitting(config)
    state = _run_stages_4_to_5_denoise_and_preprocess(config, state)
    state = _run_stages_6_to_10_modeling_and_prediction(config, state)
    state = _run_stages_11_to_12_evaluation_and_quantification(
        config, run_dir, state
    )
    _dispatch_stage_13_visualizations(config, show_plots, state)


if __name__ == "__main__":
    main()
