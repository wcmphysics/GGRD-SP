"""Typed sequential stage orchestrators for utility-owned pipeline stages."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import (
    GPFluxResult,
    RaggedSpectralData,
    RunContext,
    SplitResult,
    Stage1RecipeRegionMetadata,
    Stage3SplitSummary,
    Stage4NoiseDenoiseSummary,
    Stage5PreprocessSummary,
    Stage11ResidualSummary,
    Stage12EvaluationSummary,
    Stage13QuantificationSummary,
    Stage14Plan,
    TrainingResult,
    VisualizationInputs,
)
from schemas.data import DataGenerationConfig
from schemas.reporting import PlotMode, is_plot_active
from schemas.stage_contracts import thaw_config_copy, validate_stage_transition
from utility.energy_shift import (
    compute_paired_energy_shifts,
    estimate_peak_energies_batch,
)
from utility.evaluation import (
    calculate_prediction_metrics,
    format_side_by_side_metrics,
    match_prediction_source_target_indices,
)
from utility.normalization import normalize_spectral_data
from utility.pairing import pair_source_target_spectra
from utility.patching import compute_sliding_window_plot_data_for_bundle
from utility.preprocessing import preprocess
from utility.pseudo_measurement import (
    build_pseudo_measurement_metadata,
    ingest_raw_ragged_spectra,
    interpolate_ragged_spectra_to_common_grids,
    pad_ragged_spectra_to_bundle,
    synthesize_fluctuated_raw_spectra,
)
from utility.quantification import (
    calculate_atomic_percentage_split_statistics,
    compute_shirley_background_plot_data,
    format_side_by_side_atomic_percentages,
    populate_bundle_quantification_columns,
)
from utility.run_output import save_run_metric_tables
from utility.splitting import split_measurement_sessions
from utility.standardize import standardize_spectral_intensity

__all__ = [
    "SPECTRAL_COMPARISON_METRIC_COLS",
    "build_stage14_plan",
    "compute_stage13_quantification",
    "merge_stage_comparison_tables",
    "prepare_stage14_utility_payloads",
    "rebind_bundle_split_column",
    "run_stage1_fluctuated_raw_spectra",
    "run_stage1_nan_padding",
    "run_stage1_raw_ingestion",
    "run_stage1_recipe_region_metadata",
    "run_stage1_spline_grid_interpolation",
    "run_stage2_pairing",
    "run_stage3_splitting",
    "run_stage5_preprocessing",
    "run_stage12_evaluation",
    "run_stage13_quantification",
    "save_stage13_metric_tables",
]

SPECTRAL_COMPARISON_METRIC_COLS: tuple[str, ...] = (
    "peak_error_percentage_mean",
    "chebyshev_error_peak_normalized_percentage_mean",
    "MSE_normalized_by_target_mean",
)


def rebind_bundle_split_column(bundle: SpectralDataBundle, split_column: str) -> SpectralDataBundle:
    """Return a validated bundle view with 'split' replaced by split_column."""
    df_copy = bundle.df_meta.copy()
    df_copy["split"] = df_copy[split_column]
    return SpectralDataBundle(bundle.ary_intensity, bundle.ary_energy, df_copy).validate()


def merge_stage_comparison_tables(
    df_first: pd.DataFrame,
    df_second: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> pd.DataFrame:
    """Join 1st-model and 2-layer summary tables with delta columns."""
    if df_first.empty or df_second.empty or not metric_cols:
        return pd.DataFrame()
    left = df_first[group_cols + metric_cols].copy()
    right = df_second[group_cols + metric_cols].copy()
    merged = left.merge(right, on=group_cols, suffixes=("_1st_model", "_2_layer"))
    for col in metric_cols:
        merged[f"{col}_delta"] = merged[f"{col}_2_layer"] - merged[f"{col}_1st_model"]
    return merged


def _resolve_visualization_die(viz_cfg: Mapping[str, Any]) -> int:
    """Resolve diagnostic die index from top-level or nested viz config."""
    if viz_cfg.get("die") is not None:
        return int(viz_cfg["die"])
    pred_cmp = viz_cfg.get("prediction_comparison")
    if isinstance(pred_cmp, Mapping) and pred_cmp.get("die") is not None:
        return int(pred_cmp["die"])
    return 0


def run_stage1_recipe_region_metadata(
    data_gen_config: Mapping[str, Any],
) -> Stage1RecipeRegionMetadata:
    """Execute Stage 1 step 1: session/wafer metadata and recipe point counts."""
    print("=== Stage 1: Data Generation ===")
    plan = build_pseudo_measurement_metadata(thaw_config_copy(data_gen_config))
    validate_stage_transition("stage_1_generation", (), plan.df_meta.columns)
    uniq_raw = sorted(int(v) for v in plan.df_meta["n_points"].unique())
    print(f"Planned {len(plan.df_meta)} regional scans (raw recipe-region n_points={uniq_raw})")
    if plan.tool_shift_coefficients:
        cal_summary = ", ".join(
            f"{tool}=[{', '.join(f'{c:+.4f}' for c in coeffs)}]"
            for tool, coeffs in plan.tool_shift_coefficients.items()
        )
        print(f"Tool energy calibration (E_ref=1000 eV): {cal_summary}")
    return plan


def run_stage1_fluctuated_raw_spectra(
    plan: Stage1RecipeRegionMetadata,
    data_gen_config: Mapping[str, Any],
) -> RaggedSpectralData:
    """Execute Stage 1 step 2: boundary fluctuation and raw 1D synthesis."""
    cfg = thaw_config_copy(data_gen_config)
    fluctuated = synthesize_fluctuated_raw_spectra(plan, cfg)
    validate_stage_transition(
        "stage_1_fluctuated_spectra",
        plan.df_meta.columns,
        fluctuated.df_meta.columns,
    )
    default_fluct = float(DataGenerationConfig.model_fields["boundary_fluctuation_ev"].default)
    fluct_ev = float(cfg.get("boundary_fluctuation_ev", default_fluct))
    print(f"Synthesized raw 1D spectra with boundary_fluctuation_ev={fluct_ev:.2f} eV")
    return fluctuated


def run_stage1_raw_ingestion(
    intensities: Sequence[np.ndarray],
    energies: Sequence[np.ndarray],
    df_meta: pd.DataFrame,
    *,
    subjects: Mapping[str, Any] | None = None,
) -> RaggedSpectralData:
    """Execute Stage 1 production raw ingestion into RaggedSpectralData."""
    print("=== Stage 1: Raw Production Data Ingestion ===")
    ingested = ingest_raw_ragged_spectra(intensities, energies, df_meta, subjects=subjects)
    validate_stage_transition("stage_1_raw_ingestion", (), ingested.df_meta.columns)
    uniq_pts = sorted(int(v) for v in ingested.df_meta["n_points"].unique())
    n_subjects = int(ingested.df_meta["subject"].nunique())
    n_recipes = int(ingested.df_meta["recipe"].nunique())
    print(
        f"Ingested {len(ingested.df_meta)} raw regional scans "
        f"(subjects={n_subjects}, recipes={n_recipes}, raw n_points={uniq_pts})"
    )
    return ingested


def run_stage1_spline_grid_interpolation(
    fluctuated: RaggedSpectralData,
    data_gen_config: Mapping[str, Any],
) -> RaggedSpectralData:
    """Execute Stage 1 step 3: overlap-range canonical grid spline alignment."""
    interpolated = interpolate_ragged_spectra_to_common_grids(fluctuated, thaw_config_copy(data_gen_config))
    validate_stage_transition(
        "stage_1_spline_interpolation",
        fluctuated.df_meta.columns,
        interpolated.df_meta.columns,
    )
    uniq_aligned = sorted(int(v) for v in interpolated.df_meta["n_points"].unique())
    print(f"Spline-interpolated spectra onto common recipe-region grids (n_points={uniq_aligned})")
    return interpolated


def run_stage1_nan_padding(
    interpolated: RaggedSpectralData,
) -> SpectralDataBundle:
    """Execute Stage 1 step 4: right-pad ragged 1D arrays with NaN to bundle."""
    bundle_raw = pad_ragged_spectra_to_bundle(interpolated)
    validate_stage_transition(
        "stage_1_nan_padding",
        interpolated.df_meta.columns,
        bundle_raw.df_meta.columns,
    )
    if bundle_raw.df_meta["n_points"].nunique() > 1:
        uniq_pts = sorted(int(v) for v in bundle_raw.df_meta["n_points"].dropna().unique())
        print(
            f"Padded raw spectra bundle: {bundle_raw.ary_intensity.shape[0]} rows, "
            f"max {bundle_raw.ary_intensity.shape[1]} points "
            f"(unique n_points={uniq_pts})"
        )
    else:
        print(
            f"Padded raw spectra bundle: {bundle_raw.ary_intensity.shape[0]} rows, "
            f"{bundle_raw.ary_intensity.shape[1]} points"
        )
    return bundle_raw


def run_stage2_pairing(
    bundle_raw: SpectralDataBundle,
    pairing_config: Mapping[str, Any],
) -> SpectralDataBundle:
    """Execute Stage 2 1-to-1 temporal pairing of source and target runs."""
    print("\n=== Stage 2: 1-to-1 Tool Pairing ===")
    cfg = thaw_config_copy(pairing_config)
    bundle_paired = pair_source_target_spectra(bundle_raw, cfg)
    validate_stage_transition(
        "stage_2_pairing",
        bundle_raw.df_meta.columns,
        bundle_paired.df_meta.columns,
    )
    source_tool = str(cfg["source_tool"])
    df_src = bundle_paired.df_meta[bundle_paired.df_meta["tool"] == source_tool]
    print(f"Paired sessions: {df_src['target_measurement_id'].dropna().nunique()}/{df_src['measurement_id'].nunique()}")
    return bundle_paired


def run_stage3_splitting(
    bundle_paired: SpectralDataBundle,
    *,
    splitting_config: Mapping[str, Any],
    second_stage_config: Mapping[str, Any],
    quantification_config: Mapping[str, Any],
) -> Stage3SplitSummary:
    """Execute Stage 3 session splitting and raw quantification."""
    print("\n=== Stage 3: Train-Val-Test Session Splitting ===")
    split_cfg = thaw_config_copy(splitting_config)
    sec_cfg = thaw_config_copy(second_stage_config)
    quant_cfg = thaw_config_copy(quantification_config)

    split_primary = split_measurement_sessions(bundle_paired, split_cfg)
    print(
        f"Session splits: train={len(split_primary.session_splits['train'])}, "
        f"val={len(split_primary.session_splits['val'])}, "
        f"test={len(split_primary.session_splits['test'])}"
    )

    split_second_stage: SplitResult | None = None
    active_bundle = split_primary.bundle
    if bool(sec_cfg.get("enabled", False)):
        split_2nd_cfg = {
            **sec_cfg["splitting"],
            "split_column": "split_2nd_model",
            "allow_unassigned": True,
        }
        split_second_stage = split_measurement_sessions(active_bundle, split_2nd_cfg)
        active_bundle = split_second_stage.bundle
        print(
            f"2nd-stage session splits: "
            f"train={len(split_second_stage.session_splits['train'])}, "
            f"val={len(split_second_stage.session_splits['val'])}, "
            f"test={len(split_second_stage.session_splits['test'])}"
        )

    validate_stage_transition(
        "stage_3_splitting",
        bundle_paired.df_meta.columns,
        active_bundle.df_meta.columns,
    )
    bundle_raw_quant = populate_bundle_quantification_columns(active_bundle, quant_cfg, tier="raw")
    validate_stage_transition(
        "stage_3_raw_quantification",
        active_bundle.df_meta.columns,
        bundle_raw_quant.df_meta.columns,
    )
    return Stage3SplitSummary(
        bundle=bundle_raw_quant,
        split_primary=split_primary,
        split_second_stage=split_second_stage,
    )


def run_stage5_preprocessing(
    bundle_in: SpectralDataBundle,
    config: Mapping[str, Any],
) -> Stage5PreprocessSummary:
    """Execute Stage 5 preprocessing, normalization, and RMS scaling."""
    print("\n=== Stage 5: Pre-processing ===")
    cfg = thaw_config_copy(config)
    prep_res = preprocess(bundle_in, config=cfg)
    validate_stage_transition(
        "stage_5a_preprocess",
        bundle_in.df_meta.columns,
        prep_res.bundle.df_meta.columns,
    )
    df_meta = prep_res.bundle.df_meta
    print(
        f"Calculated spectral metrics: "
        f"mean regional intensity="
        f"{df_meta['mean_intensity_single_region'].mean():.2f}, "
        f"mean die intensity="
        f"{df_meta['mean_intensity_single_die'].mean():.2f}, "
        f"mean regional flux="
        f"{df_meta['total_flux_single_region'].mean():.2f}, "
        f"mean die flux={df_meta['total_flux_single_die'].mean():.2f}"
    )

    norm_res = normalize_spectral_data(prep_res.bundle, cfg["normalization"])
    validate_stage_transition(
        "stage_5b_normalization",
        prep_res.bundle.df_meta.columns,
        norm_res.bundle.df_meta.columns,
    )
    std_res = standardize_spectral_intensity(norm_res.bundle, cfg["standardization"])
    validate_stage_transition(
        "stage_5c_standardization",
        norm_res.bundle.df_meta.columns,
        std_res.bundle.df_meta.columns,
    )
    print(
        f"Normalized intensity by {norm_res.normalization_mode}; "
        f"max={float(np.nanmax(norm_res.bundle.ary_intensity)):.4f}"
    )
    if std_res.enabled:
        print(
            f"Standardized model intensity by source-train RMS="
            f"{std_res.rms:.6g}; "
            f"max={float(np.nanmax(std_res.bundle.ary_intensity)):.4f}"
        )
    return Stage5PreprocessSummary(
        bundle_preprocessed=prep_res.bundle,
        bundle_normalized=norm_res.bundle,
        bundle_standardized=std_res.bundle,
        encoding_spec=prep_res.encoding_spec,
        normalization_mode=norm_res.normalization_mode,
        standardization=std_res,
    )


def _evaluate_second_stage_metrics(
    bundle_normalized: SpectralDataBundle,
    bundle_pred_1st: SpectralDataBundle,
    bundle_pred_2nd: SpectralDataBundle,
    second_stage_cfg: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    SpectralDataBundle,
    SpectralDataBundle,
]:
    """Compute Stage 11 spectral metrics and delta table on split_2nd_model."""
    report_cfg = {
        **dict(second_stage_cfg["metrics_report"]),
        "group_by": ["split", "region"],
    }
    eval_target = rebind_bundle_split_column(bundle_normalized, "split_2nd_model")
    eval_1st = rebind_bundle_split_column(bundle_pred_1st, "split_2nd_model")
    eval_2nd = rebind_bundle_split_column(bundle_pred_2nd, "split_2nd_model")

    df_metrics_1st_on_2nd, summary_1st = calculate_prediction_metrics(eval_target, eval_1st, config=report_cfg)
    df_metrics_2nd, summary_2nd = calculate_prediction_metrics(eval_target, eval_2nd, config=report_cfg)
    metric_cols = [c for c in SPECTRAL_COMPARISON_METRIC_COLS if c in summary_1st.columns and c in summary_2nd.columns]
    df_cmp = merge_stage_comparison_tables(summary_1st, summary_2nd, ["split", "region"], metric_cols)
    print(
        "\nMetrics - 2nd Model:\n",
        format_side_by_side_metrics(df_metrics_2nd, config=second_stage_cfg["metrics_report"]).to_string(index=False),
    )
    if not df_cmp.empty:
        print(
            "\nStage 11 Spectral Metrics (1st Model vs. 2-Layer Model):\n",
            df_cmp.to_string(index=False),
        )
    return (
        df_metrics_1st_on_2nd,
        df_metrics_2nd,
        summary_2nd,
        df_cmp,
        eval_target,
        eval_2nd,
    )


def run_stage12_evaluation(
    bundle_normalized: SpectralDataBundle,
    bundle_pred_1st: SpectralDataBundle,
    stage11: Stage11ResidualSummary,
    *,
    metrics_config: Mapping[str, Any],
    second_stage_config: Mapping[str, Any],
) -> Stage12EvaluationSummary:
    """Execute Stage 12 spectral evaluation for 1st and optional 2nd stage."""
    print("\n=== Stage 12: Quantitative Model Evaluation ===")
    metrics_cfg = thaw_config_copy(metrics_config)
    second_cfg = thaw_config_copy(second_stage_config)
    df_metrics_1st, df_summary_1st = calculate_prediction_metrics(
        bundle_normalized, bundle_pred_1st, config=metrics_cfg
    )
    print(
        "\nMetrics (Train vs. Test):\n",
        format_side_by_side_metrics(df_metrics_1st, config=metrics_cfg).to_string(index=False),
    )
    if not stage11.enabled or stage11.bundle_predicted_2nd is None:
        return Stage12EvaluationSummary(
            df_metrics_1st=df_metrics_1st,
            df_summary_1st=df_summary_1st,
        )
    df_m1_2nd, df_m2, df_s2, df_cmp, eval_tgt, eval_p2 = _evaluate_second_stage_metrics(
        bundle_normalized,
        bundle_pred_1st,
        stage11.bundle_predicted_2nd,
        second_cfg,
    )
    return Stage12EvaluationSummary(
        df_metrics_1st=df_metrics_1st,
        df_summary_1st=df_summary_1st,
        df_metrics_1st_on_2nd=df_m1_2nd,
        df_metrics_2nd=df_m2,
        df_summary_2nd=df_s2,
        df_spectral_comparison_2nd=df_cmp,
        bundle_target_2nd_eval=eval_tgt,
        bundle_pred_2nd_eval=eval_p2,
    )


def _quantify_second_stage_atomic(
    stage5: Stage5PreprocessSummary,
    bundle_pred_1st: SpectralDataBundle,
    stage12: Stage12EvaluationSummary,
    second_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Stage 11 atomic-% statistics and 1st-vs-2nd delta table."""
    report_cfg = {
        **dict(second_cfg["metrics_report"]),
        "normalization_mode": stage5.normalization_mode,
    }
    eval_1st = rebind_bundle_split_column(bundle_pred_1st, "split_2nd_model")
    assert stage12.bundle_target_2nd_eval is not None and stage12.bundle_pred_2nd_eval is not None
    df_samples_1st_on_2nd, sum_1st = calculate_atomic_percentage_split_statistics(
        stage12.bundle_target_2nd_eval, eval_1st, config=report_cfg
    )
    df_samples_2nd, df_sum_2nd = calculate_atomic_percentage_split_statistics(
        stage12.bundle_target_2nd_eval,
        stage12.bundle_pred_2nd_eval,
        config=report_cfg,
    )
    group_cols = [
        c for c in ("split", "subject", "recipe", "element") if c in sum_1st.columns and c in df_sum_2nd.columns
    ]
    atomic_cols = [c for c in ("mae", "base_mae") if c in sum_1st.columns and c in df_sum_2nd.columns]
    df_cmp = merge_stage_comparison_tables(sum_1st, df_sum_2nd, group_cols, atomic_cols)
    print(
        "\nAtomic % - 2nd Model:\n",
        format_side_by_side_atomic_percentages(df_sum_2nd, config=second_cfg["metrics_report"]).to_string(index=False),
    )
    if not df_cmp.empty:
        print(
            "\nStage 11 Atomic % MAE (1st Model vs. 2-Layer Model):\n",
            df_cmp.to_string(index=False),
        )
    return df_samples_1st_on_2nd, df_samples_2nd, df_sum_2nd, df_cmp


def compute_stage13_quantification(
    stage5: Stage5PreprocessSummary,
    stage4: Stage4NoiseDenoiseSummary,
    stage6: GPFluxResult | None,
    bundle_pred_1st: SpectralDataBundle,
    stage11: Stage11ResidualSummary,
    stage12: Stage12EvaluationSummary,
    *,
    config: Mapping[str, Any],
) -> tuple[Stage13QuantificationSummary, dict[str, pd.DataFrame | None]]:
    """Pure Stage 13 computation returning summary and CSV tables mapping."""
    cfg = thaw_config_copy(config)
    metrics_cfg = cfg["metrics_report"]
    quant_report_cfg = {
        **metrics_cfg,
        "normalization_mode": stage5.normalization_mode,
    }
    df_ap_samples, df_ap_summary = calculate_atomic_percentage_split_statistics(
        stage5.bundle_normalized, bundle_pred_1st, config=quant_report_cfg
    )
    print(
        "\nAtomic % (Train vs. Test):\n",
        format_side_by_side_atomic_percentages(df_ap_summary, config=metrics_cfg).to_string(index=False),
    )

    tables_to_save: dict[str, pd.DataFrame | None] = {
        "denoise_atomic_summary": stage4.df_denoise_atomic_summary,
        "gp_flux_metrics": stage6.df_metrics if stage6 is not None else None,
        "prediction_metrics": stage12.df_metrics_1st,
        "atomic_percentage_samples": df_ap_samples,
        "atomic_percentage_summary": df_ap_summary,
    }
    df_ap_samples_1st_on_2nd: pd.DataFrame | None = None
    df_ap_samples_2nd: pd.DataFrame | None = None
    df_ap_summary_2nd: pd.DataFrame | None = None
    df_ap_cmp_2nd: pd.DataFrame | None = None
    if stage11.enabled and stage12.bundle_target_2nd_eval is not None and stage12.bundle_pred_2nd_eval is not None:
        (
            df_ap_samples_1st_on_2nd,
            df_ap_samples_2nd,
            df_ap_summary_2nd,
            df_ap_cmp_2nd,
        ) = _quantify_second_stage_atomic(stage5, bundle_pred_1st, stage12, cfg["second_stage"])
        tables_to_save.update(
            {
                "prediction_metrics_2nd_model": stage12.df_metrics_2nd,
                "prediction_metrics_summary_2nd_model": stage12.df_summary_2nd,
                "spectral_comparison_2nd_model": (stage12.df_spectral_comparison_2nd),
                "atomic_percentage_samples_2nd_model": df_ap_samples_2nd,
                "atomic_percentage_summary_2nd_model": df_ap_summary_2nd,
                "atomic_comparison_2nd_model": df_ap_cmp_2nd,
            }
        )

    source_tool = str(cfg["pairing"]["source_tool"])
    df_peak_energy_shifts = compute_paired_energy_shifts(stage5.bundle_normalized, config={"source_tool": source_tool})
    tables_to_save["peak_energy_shifts"] = df_peak_energy_shifts
    summary = Stage13QuantificationSummary(
        df_atomic_samples_1st=df_ap_samples,
        df_atomic_summary_1st=df_ap_summary,
        df_peak_energy_shifts=df_peak_energy_shifts,
        saved_csv_paths=(),
        df_atomic_samples_1st_on_2nd=df_ap_samples_1st_on_2nd,
        df_atomic_samples_2nd=df_ap_samples_2nd,
        df_atomic_summary_2nd=df_ap_summary_2nd,
        df_atomic_comparison_2nd=df_ap_cmp_2nd,
    )
    return summary, tables_to_save


def save_stage13_metric_tables(
    tables_to_save: Mapping[str, pd.DataFrame | None],
    run_dir: Path,
) -> tuple[Path, ...]:
    """Persist Stage 13 metric summary DataFrames as CSV files."""
    return tuple(save_run_metric_tables(run_dir, dict(tables_to_save)))


def run_stage13_quantification(
    stage5: Stage5PreprocessSummary,
    stage4: Stage4NoiseDenoiseSummary,
    stage6: GPFluxResult | None,
    bundle_pred_1st: SpectralDataBundle,
    stage11: Stage11ResidualSummary,
    stage12: Stage12EvaluationSummary,
    *,
    config: Mapping[str, Any],
    run_dir: Path,
) -> Stage13QuantificationSummary:
    """Execute Stage 13 atomic-% quantification, peak shifts, and CSV save."""
    print("\n=== Stage 13: Atomic % Quantification ===")
    summary, tables_to_save = compute_stage13_quantification(
        stage5,
        stage4,
        stage6,
        bundle_pred_1st,
        stage11,
        stage12,
        config=config,
    )
    written = save_stage13_metric_tables(tables_to_save, run_dir)
    return Stage13QuantificationSummary(
        df_atomic_samples_1st=summary.df_atomic_samples_1st,
        df_atomic_summary_1st=summary.df_atomic_summary_1st,
        df_peak_energy_shifts=summary.df_peak_energy_shifts,
        saved_csv_paths=written,
        df_atomic_samples_1st_on_2nd=summary.df_atomic_samples_1st_on_2nd,
        df_atomic_samples_2nd=summary.df_atomic_samples_2nd,
        df_atomic_summary_2nd=summary.df_atomic_summary_2nd,
        df_atomic_comparison_2nd=summary.df_atomic_comparison_2nd,
    )


def _populate_matched_prediction_indices(viz_inputs: VisualizationInputs, plots_cfg: dict[str, PlotMode]) -> None:
    """Populate 1st- and 2nd-stage matched source/target/predicted indices."""
    wants_match = (
        is_plot_active(plots_cfg["prediction_comparison"])
        or is_plot_active(plots_cfg["regional_spectrum_distribution"])
        or is_plot_active(plots_cfg["second_stage_comparison"])
        or is_plot_active(plots_cfg["ranked_spectrum_comparison"])
    )
    if not wants_match:
        return
    if viz_inputs.data_predicted is not None:
        viz_inputs.matched_prediction_indices = match_prediction_source_target_indices(
            viz_inputs.data_original.df_meta,
            viz_inputs.data_predicted.df_meta,
        )
    if viz_inputs.data_predicted_2nd is not None:
        orig_2nd = viz_inputs.data_original_2nd or viz_inputs.data_original
        viz_inputs.matched_prediction_indices_2nd = match_prediction_source_target_indices(
            orig_2nd.df_meta,
            viz_inputs.data_predicted_2nd.df_meta,
        )


def _populate_utility_plot_precomputes(
    viz_inputs: VisualizationInputs,
    cfg: dict[str, Any],
    dispatch_cfg: dict[str, Any],
    plots_cfg: dict[str, PlotMode],
) -> None:
    """Populate Shirley, sliding-window, and matched-index plot payloads."""
    if is_plot_active(plots_cfg["shirley_background"]):
        shirley_cfg = {
            **(dispatch_cfg.get("quantification_config") or {}),
            "die": dispatch_cfg["die"],
            "seed": dispatch_cfg.get("seed"),
        }
        viz_inputs.shirley_background_plot = compute_shirley_background_plot_data(viz_inputs.data_original, shirley_cfg)
    if bool(cfg["global"]["use_sliding_window"]) and is_plot_active(plots_cfg["sliding_window_slices"]):
        viz_inputs.sliding_window_plot = compute_sliding_window_plot_data_for_bundle(
            viz_inputs.data_original,
            dispatch_cfg.get("dataset_config") or {},
            source_tool=cfg["global"]["source_tool"],
            region=cfg["global"]["example_region"],
        )
    _populate_matched_prediction_indices(viz_inputs, plots_cfg)
    if is_plot_active(plots_cfg["exploded_spectrum_view"]) and viz_inputs.data_standardized is not None:
        exp_sec = dict(dispatch_cfg.get("exploded_spectrum_view") or {})
        meta_cols = set(viz_inputs.data_standardized.df_meta.columns)
        has_precomputed_peaks = (
            exp_sec.get("peak_energies_ev") is not None
            or {"die_peak_positions", "region_index"}.issubset(meta_cols)
            or "peak_energy_ev" in meta_cols
        )
        if not has_precomputed_peaks:
            exp_sec["peak_energies_ev"] = estimate_peak_energies_batch(
                viz_inputs.data_standardized.ary_intensity,
                viz_inputs.data_standardized.ary_energy,
            )
            dispatch_cfg["exploded_spectrum_view"] = exp_sec


def prepare_stage14_utility_payloads(
    *,
    config: Mapping[str, Any],
    run_ctx: RunContext,
    stage3: Stage3SplitSummary,
    stage4: Stage4NoiseDenoiseSummary,
    stage5: Stage5PreprocessSummary,
    stage6: GPFluxResult | None,
    stage9: TrainingResult,
    stage10_pred: SpectralDataBundle,
    stage11: Stage11ResidualSummary,
    stage12: Stage12EvaluationSummary,
    stage13: Stage13QuantificationSummary,
    default_plot_toggles: Mapping[str, PlotMode],
) -> tuple[VisualizationInputs, dict[str, Any], dict[str, PlotMode], bool, bool]:
    """Assemble Stage 14 VisualizationInputs, dispatch_cfg, and utility data."""
    cfg = thaw_config_copy(config)
    viz_cfg = cfg["visualization"]
    plots_cfg: dict[str, PlotMode] = {
        **dict(default_plot_toggles),
        **(viz_cfg.get("plots") or {}),
    }
    plots_active = is_plot_active(run_ctx.show_plots)
    run_ratio = plots_active and is_plot_active(plots_cfg["intensity_ratio_diagnostics"])
    run_overlap = plots_active and is_plot_active(plots_cfg["spot_overlap_diagnostics"])

    denoise_pair = (
        (
            stage4.denoise_res.bundle_non_denoised.ary_intensity,
            stage4.denoise_res.bundle_denoised.ary_intensity,
        )
        if stage4.denoise_res is not None
        else None
    )
    noise_pair = (stage4.noise_res.ary_signal, stage4.noise_res.ary_noise) if stage4.noise_res is not None else None
    viz_inputs = VisualizationInputs(
        data_original=stage5.bundle_normalized,
        data_predicted=stage10_pred,
        data_original_2nd=stage12.bundle_target_2nd_eval,
        data_predicted_2nd=stage12.bundle_pred_2nd_eval,
        data_standardized=stage5.bundle_standardized,
        data_standardized_2nd=(
            rebind_bundle_split_column(stage5.bundle_standardized, "split_2nd_model")
            if plots_active and is_plot_active(plots_cfg["exploded_spectrum_view"]) and stage11.enabled
            else None
        ),
        training_results=stage9,
        training_results_2nd=stage11.training_results_2nd,
        df_atomic_percentage_samples=stage13.df_atomic_samples_1st,
        df_atomic_percentage_samples_1st_on_2nd=(stage13.df_atomic_samples_1st_on_2nd),
        df_atomic_percentage_samples_2nd=stage13.df_atomic_samples_2nd,
        df_atomic_comparison_2nd=stage13.df_atomic_comparison_2nd,
        df_metrics_1st=stage12.df_metrics_1st,
        df_metrics_1st_on_2nd=stage12.df_metrics_1st_on_2nd,
        df_metrics_2nd=stage12.df_metrics_2nd,
        df_spectral_comparison_2nd=stage12.df_spectral_comparison_2nd,
        gp_result=stage6,
        noise_analysis=noise_pair,
        denoise_intensity_pair=denoise_pair,
        df_denoise_atomic_samples=stage4.df_denoise_atomic_samples,
        df_peak_energy_shifts=stage13.df_peak_energy_shifts,
    )
    dispatch_cfg: dict[str, Any] = {
        **viz_cfg,
        "die": _resolve_visualization_die(viz_cfg),
        "output_directory": str(run_ctx.run_dir),
        "show_plots": run_ctx.show_plots,
        "seed": cfg.get("global", {}).get("seed"),
        "session_splits": stage3.split_primary.session_splits,
        "session_splits_2nd": (
            stage3.split_second_stage.session_splits if stage3.split_second_stage is not None else None
        ),
        "dataset_config": cfg.get("dataset"),
        "gp_flux_config": cfg.get("gp_flux"),
        "noise_analysis_config": cfg.get("noise_analysis"),
        "quantification_config": cfg.get("quantification"),
        "denoise_comparison_config": cfg.get("denoise", {}).get("denoise_comparison"),
        "apply_denoise": bool(cfg.get("global", {}).get("apply_denoise", False)),
        "apply_noise_analysis": bool(cfg.get("global", {}).get("apply_noise_analysis", False)),
        "apply_gp_flux": bool(cfg.get("global", {}).get("apply_gp_flux", False)),
        "second_stage_enabled": bool(stage11.enabled),
    }
    if plots_active:
        _populate_utility_plot_precomputes(viz_inputs, cfg, dispatch_cfg, plots_cfg)
    return viz_inputs, dispatch_cfg, plots_cfg, run_ratio, run_overlap


def build_stage14_plan(
    *,
    config: Mapping[str, Any],
    run_ctx: RunContext,
    stage3: Stage3SplitSummary,
    stage4: Stage4NoiseDenoiseSummary,
    stage5: Stage5PreprocessSummary,
    stage6: GPFluxResult | None,
    stage9: TrainingResult,
    stage10_pred: SpectralDataBundle,
    stage11: Stage11ResidualSummary,
    stage12: Stage12EvaluationSummary,
    stage13: Stage13QuantificationSummary,
    default_plot_toggles: Mapping[str, PlotMode],
) -> Stage14Plan:
    """Build typed Stage14Plan wrapping VisualizationInputs and active flags."""
    viz_inputs, dispatch_cfg, plots_cfg, _run_ratio, _run_overlap = prepare_stage14_utility_payloads(
        config=config,
        run_ctx=run_ctx,
        stage3=stage3,
        stage4=stage4,
        stage5=stage5,
        stage6=stage6,
        stage9=stage9,
        stage10_pred=stage10_pred,
        stage11=stage11,
        stage12=stage12,
        stage13=stage13,
        default_plot_toggles=default_plot_toggles,
    )
    plots_active = is_plot_active(run_ctx.show_plots)
    active = (
        frozenset(name for name, mode in plots_cfg.items() if is_plot_active(mode)) if plots_active else frozenset()
    )
    return Stage14Plan(
        visualization_inputs=viz_inputs,
        dispatch_config=dispatch_cfg,
        active_plots=active,
    )
