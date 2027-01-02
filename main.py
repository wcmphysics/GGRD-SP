"""Main execution pipeline for GGRD-SP (Stages 1-14).

Orchestrates sequential end-to-end XPS spectral transfer stages using
explicit typed stage contracts:
1. Synthetic spectrum reading/generation.
2. Temporal pairing of source and target measurements.
3. Train, validation, and test session-level splitting and raw quantification.
4. Spectral noise/SNR analysis and gated regional spectrum de-noising.
5. Pre-processing, normalization, and optional RMS standardization.
6. Die flux prediction and baseline drift modeling.
7. Regional dataset definition and sliding window patch augmentation.
8. Multi-component spectral loss preparation.
9. Neural network model training and Bayesian hyperparameter optimization.
10. Cross-tool transformed spectrum prediction.
11. Optional 2nd-stage residual correction modeling.
12. Quantitative model evaluation across partitions.
13. Shirley quantification, peak shifts, and CSV archival.
14. Diagnostic computation and visualization dispatching.
"""

import sys
from collections.abc import Mapping
from typing import Any

import denoise
import diagnostics
import models
import utility
import visualization
from schemas.bundle import SpectralDataBundle
from schemas.contracts import (
    GPFluxResult,
    RunContext,
    Stage3SplitSummary,
    Stage4NoiseDenoiseSummary,
    Stage5PreprocessSummary,
    Stage11ResidualSummary,
    Stage12EvaluationSummary,
    Stage13QuantificationSummary,
    TrainingResult,
)
from schemas.reporting import is_plot_active


def _run_stage14_visualization(
    config: Mapping[str, Any],
    run_ctx: RunContext,
    s3_split: Stage3SplitSummary,
    s4_denoise: Stage4NoiseDenoiseSummary,
    s5_prep: Stage5PreprocessSummary,
    s6_gp: GPFluxResult | None,
    s9_training: TrainingResult,
    s10_pred: SpectralDataBundle,
    s11_residual: Stage11ResidualSummary,
    s12_eval: Stage12EvaluationSummary,
    s13_quant: Stage13QuantificationSummary,
) -> list[str]:
    """Coordinate Stage 14 payload prep, diagnostics, and plot rendering."""
    stage14_plan = utility.build_stage14_plan(
        config=config,
        run_ctx=run_ctx,
        stage3=s3_split,
        stage4=s4_denoise,
        stage5=s5_prep,
        stage6=s6_gp,
        stage9=s9_training,
        stage10_pred=s10_pred,
        stage11=s11_residual,
        stage12=s12_eval,
        stage13=s13_quant,
        default_plot_toggles=visualization.DEFAULT_PLOT_TOGGLES,
    )
    viz_inputs = stage14_plan.visualization_inputs
    dispatch_cfg = stage14_plan.dispatch_config
    run_ratio = "intensity_ratio_diagnostics" in stage14_plan.active_plots
    run_overlap = "spot_overlap_diagnostics" in stage14_plan.active_plots
    viz_inputs.diagnostics_result = diagnostics.run_data_diagnostics(
        viz_inputs.data_original,
        dispatch_cfg,
        run_ratio=run_ratio,
        run_overlap=run_overlap,
    )
    denoise.prepare_stage14_denoise_payloads(
        viz_inputs,
        plots_cfg=dispatch_cfg.get("plots") or visualization.DEFAULT_PLOT_TOGGLES,
        noise_analysis_config=dispatch_cfg.get("noise_analysis_config"),
        denoise_comparison_config=dispatch_cfg.get("denoise_comparison_config"),
        apply_denoise=config["denoise"]["apply_denoise"],
        die=dispatch_cfg["die"],
        plots_active=is_plot_active(run_ctx.show_plots),
        seed=dispatch_cfg.get("seed"),
    )
    return visualization.run_stage14_visualization(viz_inputs, config=dispatch_cfg)


def main() -> None:
    """Execute sequential GGRD-SP pipeline stages 1-14."""
    config, run_ctx = utility.initialize_run(
        default_experiment="experiments/pmg_pmg_e.yaml",
        cli_args=sys.argv[1:],
    )
    with utility.TeeTerminalLogger(run_ctx.log_path):
        print(
            f"Run initialized: experiment={run_ctx.experiment_name}, "
            f"version={run_ctx.git_info['version_label']}, "
            f"output_dir={run_ctx.run_dir.as_posix()}"
        )
        # To run on production raw data (tuples of 1D arrays + production df_meta),
        # replace s1_plan and s1_fluctuated below with:
        # s1_fluctuated = utility.run_stage1_raw_ingestion(
        #     ary_intensity, ary_energy, df_meta, subjects=config["subjects"]
        # )
        s1_plan = utility.run_stage1_recipe_region_metadata(config["data_generation"])
        s1_fluctuated = utility.run_stage1_fluctuated_raw_spectra(s1_plan, config["data_generation"])
        s1_interpolated = utility.run_stage1_spline_grid_interpolation(s1_fluctuated, config["data_generation"])
        s1_raw = utility.run_stage1_nan_padding(s1_interpolated)
        s2_paired = utility.run_stage2_pairing(s1_raw, config["pairing"])
        s3_split = utility.run_stage3_splitting(
            s2_paired,
            splitting_config=config["splitting"],
            second_stage_config=config["second_stage"],
            quantification_config=config["quantification"],
        )
        s4_denoise = denoise.run_stage4_noise_and_denoise(
            s3_split.bundle,
            noise_config=config["noise_analysis"],
            denoise_config=config["denoise"],
            quantification_config=config["quantification"],
        )
        s5_prep = utility.run_stage5_preprocessing(s4_denoise.bundle_active, config)
        s6_gp = models.run_stage6_gp_flux(
            s5_prep.bundle_normalized,
            gp_flux_config=config["gp_flux"],
            visualization_config=config["visualization"],
            show_plots=run_ctx.show_plots,
        )
        s7_datasets = models.run_stage7_datasets(s5_prep.bundle_standardized, config["dataset"])
        s8_criterion = models.run_stage8_loss(config["cost"])
        s9_training = models.run_stage9_training(
            s7_datasets,
            s8_criterion,
            training_config=config["training"],
            bayesian_opt_config=config["bayesian_opt"],
            encoding_spec=s5_prep.encoding_spec,
            run_dir=run_ctx.run_dir,
        )
        s10_pred = models.run_stage10_prediction(
            s9_training,
            s5_prep,
            s3_split.split_primary,
            prediction_config=config["prediction"],
            quantification_config=config["quantification"],
        )
        s11_residual = models.run_stage11_residual_correction(s5_prep, s10_pred, config["second_stage"])
        s12_eval = utility.run_stage12_evaluation(
            s5_prep.bundle_normalized,
            s10_pred,
            s11_residual,
            metrics_config=config["metrics_report"],
            second_stage_config=config["second_stage"],
        )
        s13_quant = utility.run_stage13_quantification(
            s5_prep,
            s4_denoise,
            s6_gp,
            s10_pred,
            s11_residual,
            s12_eval,
            config=config,
            run_dir=run_ctx.run_dir,
        )
        _run_stage14_visualization(
            config,
            run_ctx,
            s3_split,
            s4_denoise,
            s5_prep,
            s6_gp,
            s9_training,
            s10_pred,
            s11_residual,
            s12_eval,
            s13_quant,
        )


if __name__ == "__main__":
    main()
