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


def _run_pipeline_stages(
    config: dict,
    run_dir,
    show_plots: bool,
) -> None:
    """Execute pipeline stages 1-13 and archive summary tables."""

    # =========================================================================
    # STAGE 1: SPECTRUM DATA READING OR GENERATION
    # =========================================================================
    print("=== Stage 1: Data Generation ===")
    bundle = SpectralDataBundle(
        *utility.generate_pseudo_measurements(config["data_generation"])
    ).validate()
    print(
        f"Generated raw spectra: {bundle.ary_intensity.shape[0]} rows, "
        f"{bundle.ary_intensity.shape[1]} points"
    )

    # =========================================================================
    # STAGE 2: PAIRING SOURCE AND TARGET SPECTRA
    # =========================================================================
    print("\n=== Stage 2: 1-to-1 Tool Pairing ===")
    df_meta = utility.pair_source_target_spectra(bundle.df_meta, config["pairing"])
    bundle = SpectralDataBundle(bundle.ary_intensity, bundle.ary_energy, df_meta).validate()
    source_tool = str(config["pairing"]["source_tool"])
    df_source_tool = bundle.df_meta[bundle.df_meta["tool"] == source_tool]
    print(
        f"Paired sessions: {df_source_tool['target_measurement_id'].dropna().nunique()}"
        f"/{df_source_tool['measurement_id'].nunique()}"
    )

    # =========================================================================
    # STAGE 3: TRAIN-VAL-TEST DATA SPLITTING
    # =========================================================================
    print("\n=== Stage 3: Train-Val-Test Session Splitting ===")
    df_meta, _, session_splits = utility.split_measurement_sessions(
        bundle.df_meta, config["splitting"]
    )
    bundle = SpectralDataBundle(bundle.ary_intensity, bundle.ary_energy, df_meta).validate()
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
            f"val={len(session_splits_2nd['val'])}, test={len(session_splits_2nd['test'])}"
        )

    # =========================================================================
    # STAGE 4: NOISE ANALYSIS AND DE-NOISING
    # =========================================================================
    print("\n=== Stage 4: Noise Analysis & Regional De-noising ===")
    ary_spec_analysis_signal, ary_spec_analysis_noise, df_meta = (
        denoise.perform_spectral_noise_analysis(
            bundle.ary_intensity, bundle.ary_energy, bundle.df_meta, config["noise_analysis"]
        )
    )
    bundle = SpectralDataBundle(bundle.ary_intensity, bundle.ary_energy, df_meta).validate()
    print(
        f"Analysed {ary_spec_analysis_signal.shape[0]} regional spectra; "
        f"mean noise sigma={bundle.df_meta['gp_noise_sigma'].mean():.4g}, "
        f"mean SNR={bundle.df_meta['gp_snr'].mean():.4g}"
    )

    ary_intensity, ary_intensity_non_denoised, ary_intensity_denoised = (
        denoise.denoise_regional_spectra(
            bundle.ary_intensity, bundle.ary_energy, bundle.df_meta, config["denoise"]
        )
    )
    bundle = SpectralDataBundle(ary_intensity, bundle.ary_energy, bundle.df_meta).validate()
    df_denoise_atomic_samples, df_denoise_atomic_summary = (
        denoise.compare_denoised_atomic_percentages(
            bundle.ary_energy,
            (ary_intensity_non_denoised, ary_intensity_denoised),
            bundle.df_meta,
            config["denoise"],
        )
    )
    print(
        f"Denoised regions={config['denoise']['regions']} "
        f"(method={config['denoise']['method']}, "
        f"apply_denoise={config['denoise']['apply_denoise']})"
    )
    if not df_denoise_atomic_summary.empty:
        print(
            "\nDenoised vs. Non-Denoised Atomic % Comparison:\n",
            df_denoise_atomic_summary.to_string(index=False),
        )

    # =========================================================================
    # STAGE 5: PRE-PROCESSING
    # =========================================================================
    print("\n=== Stage 5: Pre-processing ===")
    prep_res = utility.preprocess(
        bundle.ary_intensity, bundle.ary_energy, bundle.df_meta, config=config
    )
    df_meta = prep_res[0]
    dataset_metadata = prep_res.dataset_metadata
    for sec_key in ("training", "prediction", "film"):
        if sec_key in config and isinstance(config[sec_key], dict):
            config[sec_key].update(dataset_metadata.to_dict())
    if second_stage_enabled:
        for sec_key in ("train_config", "film"):
            if sec_key in second_stage_cfg and isinstance(
                second_stage_cfg[sec_key], dict
            ):
                second_stage_cfg[sec_key].update(dataset_metadata.to_dict())

    print(
        f"Calculated spectral metrics: "
        f"mean regional intensity={df_meta['mean_intensity_single_region'].mean():.2f}, "
        f"mean die intensity={df_meta['mean_intensity_single_die'].mean():.2f}, "
        f"mean regional flux={df_meta['total_flux_single_region'].mean():.2f}, "
        f"mean die flux={df_meta['total_flux_single_die'].mean():.2f}"
    )

    ary_intensity, ary_energy, df_meta = utility.normalize_spectral_data(
        bundle.ary_intensity, bundle.ary_energy, df_meta, config["normalization"]
    )
    ary_intensity_norm = ary_intensity
    ary_intensity_model, ary_energy, df_meta_model = (
        utility.standardize_spectral_intensity(
            ary_intensity_norm, ary_energy, df_meta.copy(), config["standardization"]
        )
    )
    bundle = SpectralDataBundle(
        ary_intensity_norm, ary_energy, df_meta
    ).validate()
    bundle_model = SpectralDataBundle(
        ary_intensity_model, ary_energy, df_meta_model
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

    # =========================================================================
    # STAGE 6: DIE FLUX PREDICTION
    # =========================================================================
    print("\n=== Stage 6: Die Flux Prediction ===")
    gp_bundle, df_gp_metrics = models.run_gp_flux_pipeline(
        bundle.df_meta, config["gp_flux"]
    )
    print("\nDie Flux Error Performance Summary:")
    print(df_gp_metrics.to_string(index=False))

    # =========================================================================
    # STAGE 7: DATASET AND DATALOADER DEFINITION (With Augmentation)
    # =========================================================================
    print("\n=== Stage 7: Regional Dataset Definition & Patch Augmentation ===")
    regional_datasets = models.create_regional_datasets(
        bundle_model.df_meta,
        bundle_model.ary_intensity,
        bundle_model.ary_energy,
        config=config["dataset"],
    )
    for region_name, dataset_bundle in regional_datasets.items():
        print(
            f"  [{region_name}] train samples={len(dataset_bundle['dataset_train'])}, "
            f"val={len(dataset_bundle['dataset_val'])}, "
            f"test={len(dataset_bundle['dataset_test'])}"
        )

    # =========================================================================
    # STAGE 8: COST FUNCTION DEFINITION AND PREPARATION
    # =========================================================================
    print("\n=== Stage 8: Cost Function Preparation ===")
    criterion = models.SpectralLoss(config=config["cost"])
    print(f"Initialized criterion: {criterion.__class__.__name__}")

    # =========================================================================
    # STAGE 9: NEURAL NETWORK TRAINING AND BAYESIAN OPTIMIZATION
    # =========================================================================
    model_type = config["training"]["model_type"]
    print(f"\n=== Stage 9: Neural Model Training ({model_type}) ===")
    training_results = models.perform_model_training_and_bayesian_optimization(
        regional_datasets,
        criterion,
        config=config["training"],
        bayesian_opt_config=config["bayesian_opt"],
    )
    print("Model training completed across all regions.")

    # =========================================================================
    # STAGE 10: PREDICTION FROM MODEL
    # =========================================================================
    print("\n=== Stage 10: Transformed Spectrum Prediction ===")
    prediction_cfg = {**config["prediction"], "session_splits": session_splits}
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

    # =========================================================================
    # STAGE 9B: OPTIONAL 2ND-STAGE RESIDUAL CORRECTION MODELING
    # =========================================================================
    second_stage_tables: dict = {}
    bundle_pred_2nd = None
    results_2nd = None
    if second_stage_enabled:
        print("\n=== Stage 9B: 2nd-Stage Residual Correction Modeling ===")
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
        bundle_pred_2nd, _ = models.predict_second_stage_spectra(
            results_2nd["models"], bundle_pred, config=second_stage_cfg["prediction"]
        )
        second_stage_tables = models.evaluate_second_stage_comparison(
            bundle, bundle_pred, bundle_pred_2nd, config=second_stage_cfg
        )
        if not second_stage_tables["spectral_comparison_2nd_model"].empty:
            print(
                "\nStage 9B Spectral Metrics (1st Model vs. 2-Layer Model):\n",
                second_stage_tables["spectral_comparison_2nd_model"].to_string(
                    index=False
                ),
            )
        if not second_stage_tables["atomic_comparison_2nd_model"].empty:
            print(
                "\nStage 9B Atomic % MAE (1st Model vs. 2-Layer Model):\n",
                second_stage_tables["atomic_comparison_2nd_model"].to_string(
                    index=False
                ),
            )

    # =========================================================================
    # STAGE 11: QUANTITATIVE MODEL EVALUATION
    # =========================================================================
    print("\n=== Stage 11: Quantitative Model Evaluation ===")
    df_prediction_metrics, _ = utility.calculate_prediction_metrics(
        bundle, bundle_pred, config=config["metrics_report"]
    )
    print(
        "\nMetrics (Train vs. Test):\n",
        utility.format_side_by_side_metrics(
            df_prediction_metrics, config=config["metrics_report"]
        ).to_string(index=False),
    )
    bundle_2nd_eval = None
    bundle_pred_2nd_eval = None
    if bundle_pred_2nd is not None:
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
        df_prediction_metrics_2nd, _ = utility.calculate_prediction_metrics(
            bundle_2nd_eval,
            bundle_pred_2nd_eval,
            config=second_stage_cfg["metrics_report"],
        )
        print(
            "\nMetrics - 2nd Model:\n",
            utility.format_side_by_side_metrics(
                df_prediction_metrics_2nd, config=second_stage_cfg["metrics_report"]
            ).to_string(index=False),
        )
        second_stage_tables["prediction_metrics_2nd_model"] = (
            df_prediction_metrics_2nd
        )

    # =========================================================================
    # STAGE 12: ATOMIC PERCENTAGE QUANTIFICATION
    # =========================================================================
    print("\n=== Stage 12: Atomic % Quantification ===")
    norm_mode = config.get("normalization", {}).get("normalization_mode", "")
    if norm_mode in (
        "by_regional_max_intensity_of_source",
        "by_regional_max_intensity",
    ):
        warnings.warn(
            f"Atomic percentage quantification in Stage 12 is executed on spectra "
            f"normalized with regional mode '{norm_mode}'. Regional normalization alters "
            "relative peak ratios between elements and produces distorted atomic "
            "concentrations.",
            UserWarning,
            stacklevel=2,
        )
    df_atomic_percentage_samples, df_atomic_percentage_summary = (
        utility.calculate_atomic_percentage_split_statistics(
            bundle, bundle_pred, config=config["metrics_report"]
        )
    )
    print(
        "\nAtomic % (Train vs. Test):\n",
        utility.format_side_by_side_atomic_percentages(
            df_atomic_percentage_summary, config=config["metrics_report"]
        ).to_string(index=False),
    )
    df_atomic_percentage_samples_2nd = None
    if bundle_2nd_eval is not None and bundle_pred_2nd_eval is not None:
        df_atomic_percentage_samples_2nd, df_atomic_percentage_summary_2nd = (
            utility.calculate_atomic_percentage_split_statistics(
                bundle_2nd_eval,
                bundle_pred_2nd_eval,
                config=second_stage_cfg["metrics_report"],
            )
        )
        print(
            "\nAtomic % - 2nd Model:\n",
            utility.format_side_by_side_atomic_percentages(
                df_atomic_percentage_summary_2nd,
                config=second_stage_cfg["metrics_report"],
            ).to_string(index=False),
        )
        second_stage_tables["atomic_percentage_samples_2nd_model"] = (
            df_atomic_percentage_samples_2nd
        )
        second_stage_tables["atomic_percentage_summary_2nd_model"] = (
            df_atomic_percentage_summary_2nd
        )

    df_peak_energy_shifts = visualization.compute_paired_energy_shifts(
        bundle.ary_intensity,
        bundle.ary_energy,
        bundle.df_meta,
        config={"source_tool": source_tool},
    )

    utility.save_run_metric_tables(
        run_dir,
        {
            "denoise_atomic_summary": df_denoise_atomic_summary,
            "gp_flux_metrics": df_gp_metrics,
            "prediction_metrics": df_prediction_metrics,
            "atomic_percentage_samples": df_atomic_percentage_samples,
            "atomic_percentage_summary": df_atomic_percentage_summary,
            "peak_energy_shifts": df_peak_energy_shifts,
            **second_stage_tables,
        },
    )

    # =========================================================================
    # STAGE 13: DIAGNOSTIC PLOTS (Via Visualization Dispatcher)
    # =========================================================================
    if show_plots:
        print("\n=== Stage 13: Diagnostic Visualization Dispatching ===")
        print("Generating demonstration plots via dispatcher...")
        pipeline_plot_data = {
            "df_meta": bundle.df_meta,
            "ary_intensity": bundle.ary_intensity,
            "ary_energy": bundle.ary_energy,
            "data_original": bundle,
            "data_original_2nd": bundle_2nd_eval,
            "data_predicted": bundle_pred,
            "data_predicted_2nd": bundle_pred_2nd_eval,
            "training_results": training_results,
            "training_results_2nd": results_2nd,
            "df_atomic_percentage_samples": df_atomic_percentage_samples,
            "df_atomic_percentage_samples_2nd": df_atomic_percentage_samples_2nd,
            "gp_bundle": gp_bundle,
            "gp_die_flux_bundle": gp_bundle,
            "gp_flux_config": config.get("gp_flux"),
            "noise_analysis": (
                ary_spec_analysis_signal,
                ary_spec_analysis_noise,
            ),
            "denoise_intensity_pair": (
                ary_intensity_non_denoised,
                ary_intensity_denoised,
            ),
            "df_denoise_atomic_samples": df_denoise_atomic_samples,
            "df_peak_energy_shifts": df_peak_energy_shifts,
        }
        dispatch_cfg = {
            **config["visualization"],
            "show_plots": show_plots,
            "session_splits": session_splits,
            "session_splits_2nd": session_splits_2nd,
            "dataset_config": config.get("dataset"),
            "gp_flux_config": config.get("gp_flux"),
            "denoise_comparison_config": config.get("denoise", {}).get(
                "denoise_comparison"
            ),
        }
        visualization.dispatch_visualizations(
            pipeline_plot_data, config=dispatch_cfg
        )
        print("Showing plots (close plot windows to finish execution)...")
        plt.show()


if __name__ == "__main__":
    main()
