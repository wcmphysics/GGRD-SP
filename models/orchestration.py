"""Model training and Bayesian optimization orchestration module for GGRD-SP."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.nn as nn

from models.bayesian_opt import optimize_model_hyperparameters
from models.bo_recorder import BayesianOptTrialRecorder
from models.cost import SpectralLoss
from models.dataset import (
    SpectrumPatchDataset,
    combine_regional_bundles,
    create_regional_datasets,
)
from models.factory import (
    instantiate_model,
    validate_registered_model_capabilities,
)
from models.gp_flux import run_gp_flux_pipeline
from models.inference import predict_spectra
from models.trainer import train_model_region
from schemas.bundle import SpectralDataBundle
from schemas.contracts import (
    DatasetBundle,
    DatasetEncodingSpec,
    GPFluxResult,
    SplitResult,
    Stage5PreprocessSummary,
    TrainedModelEntry,
    TrainingResult,
)
from schemas.model_specs import FIXED_LENGTH_MODEL_TYPES
from schemas.reporting import PlotMode, PlotTogglesConfig, is_plot_active
from schemas.stage_contracts import (
    thaw_config_copy,
    validate_stage_transition,
)
from utility.patching import resolve_sw_context_halo
from utility.quantification import populate_bundle_quantification_columns
from utility.seeding import seed_random_generators
from utility.standardize import restore_prediction_standardization

_CONTAINER_KEYS = {
    "train_config",
    "bayesian_opt_config",
    "film_config",
    "region_configs",
    "window_size_ev",
    "sliding_stride_ev",
}


def _extract_cfg_value(
    primary: dict[str, Any],
    fallback: dict[str, Any],
    keys: tuple[str, ...],
    default: float,
) -> float:
    """Extract first matching float value from primary or fallback dict."""
    for key in keys:
        val = primary.get(key)
        if val is not None:
            return float(val)
        val = fallback.get(key)
        if val is not None:
            return float(val)
    return default


def _resolve_sliding_window_config(
    global_config: dict[str, Any],
    region_override: dict[str, Any],
    region: str,
) -> dict[str, Any]:
    """Resolve sliding-window config for a single region or unified layout."""
    raw_dataset_cfg = global_config.get("dataset")
    dataset_cfg: dict[str, Any] = raw_dataset_cfg if isinstance(raw_dataset_cfg, dict) else {}
    if region == "all":
        w_keys: tuple[str, ...] = ("unified_window_size_ev", "window_size_ev")
        s_keys: tuple[str, ...] = (
            "unified_window_stride_ev",
            "sliding_stride_ev",
        )
    else:
        w_keys = ("window_size_ev",)
        s_keys = ("sliding_stride_ev",)
    default_window_size_ev = _extract_cfg_value(global_config, dataset_cfg, w_keys, 6.0)
    default_sliding_stride_ev = _extract_cfg_value(global_config, dataset_cfg, s_keys, 2.0)
    window_size_points = region_override.get(
        "window_size",
        global_config.get("window_size") or dataset_cfg.get("window_size"),
    )
    stride_points = region_override.get(
        "stride",
        global_config.get("stride") or dataset_cfg.get("stride"),
    )
    return {
        "window_size_ev": region_override.get("window_size_ev", default_window_size_ev),
        "sliding_stride_ev": region_override.get("sliding_stride_ev", default_sliding_stride_ev),
        "window_size": window_size_points,
        "stride": stride_points,
    }


def _resolve_region_train_config(global_config: dict[str, Any], region_override: dict[str, Any]) -> dict[str, Any]:
    """Merge top-level defaults, train_config blocks, and flat overrides."""
    top_level_train_defaults = {k: v for k, v in global_config.items() if k not in _CONTAINER_KEYS}
    flat_region_overrides = {k: v for k, v in region_override.items() if k not in _CONTAINER_KEYS}
    return {
        **top_level_train_defaults,
        **dict(global_config.get("train_config") or {}),
        **dict(region_override.get("train_config") or {}),
        **flat_region_overrides,
    }


def _resolve_region_bo_config(
    global_config: dict[str, Any],
    region_override: dict[str, Any],
    bayesian_opt_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge base and per-region Bayesian optimization configs and spaces."""
    base_bo_cfg = (
        bayesian_opt_config if bayesian_opt_config is not None else (global_config.get("bayesian_opt_config") or {})
    )
    reg_bo_override = dict(region_override.get("bayesian_opt_config") or {})
    resolved_bo_config = {**dict(base_bo_cfg), **reg_bo_override}
    base_space = base_bo_cfg.get("search_space")
    reg_space = reg_bo_override.get("search_space")
    base_space_dict = base_space if isinstance(base_space, dict) else {}
    reg_space_dict = reg_space if isinstance(reg_space, dict) else {}
    if base_space_dict or reg_space_dict:
        resolved_bo_config["search_space"] = {
            **base_space_dict,
            **reg_space_dict,
        }
    return resolved_bo_config


def _resolve_region_config(
    global_config: dict[str, Any],
    region: str,
    bayesian_opt_config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve per-region sliding window, training, and BO configs."""
    raw_dataset_cfg = global_config.get("dataset")
    dataset_cfg: dict[str, Any] = raw_dataset_cfg if isinstance(raw_dataset_cfg, dict) else {}
    reg_cfgs = global_config.get("region_configs")
    if not isinstance(reg_cfgs, dict):
        reg_cfgs = dataset_cfg.get("region_configs", {})
    raw_ov = reg_cfgs.get(region) if isinstance(reg_cfgs, dict) else None
    if raw_ov is not None and not isinstance(raw_ov, dict):
        raise TypeError(f"region_configs[{region!r}] must be a dict or None, got {type(raw_ov).__name__}.")
    region_override = dict(raw_ov or {})
    sw_cfg = _resolve_sliding_window_config(global_config, region_override, region)
    train_cfg = _resolve_region_train_config(global_config, region_override)
    bo_cfg = _resolve_region_bo_config(global_config, region_override, bayesian_opt_config)
    return sw_cfg, train_cfg, bo_cfg


def _run_regional_bo(
    dataset_train: Any,
    dataset_train_full: Any,
    dataset_val: Any,
    region_train_config: dict[str, Any],
    region_bo_config: dict[str, Any],
    film_cfg: dict[str, Any],
    region_model_type: str,
    is_sw: bool,
    window_size_points: int,
    stride_points: int,
    input_sequence_length: int,
    region_use_film: bool,
    criterion: nn.Module,
    region: str = "all",
) -> tuple[dict[str, Any], Any, int, int, int]:
    """Execute BO for a region and update config and patch dataset."""
    bo_run_cfg = {
        **region_train_config,
        **film_cfg,
        **region_bo_config,
        "model_type": region_model_type,
        "region": region,
        "use_sliding_window": is_sw,
        "window_size": window_size_points,
        "stride": stride_points,
        "use_film": region_use_film,
        "criterion": criterion,
    }
    bo_out_dir = bo_run_cfg.get("output_directory")
    observer = (
        BayesianOptTrialRecorder(
            output_directory=bo_out_dir,
            model_type=region_model_type,
            region=region,
            config={
                "fixed_parameters": {},
                "search_space": dict(bo_run_cfg.get("search_space") or {}),
                "num_trials_requested": int(bo_run_cfg.get("num_trials", 0)),
                "epochs_per_trial": int(bo_run_cfg.get("epochs_per_trial", 0)),
            },
        )
        if bo_out_dir
        else None
    )
    raw_bo_result = optimize_model_hyperparameters(
        dataset_train_full if is_sw else dataset_train,
        dataset_val,
        config=bo_run_cfg,
        observer=observer,
    )
    bo_result: dict[str, Any] = {
        "best_parameters": dict(raw_bo_result.best_params),
        "best_val_loss": float(raw_bo_result.best_val_loss),
        "trials_data": list(raw_bo_result.trials),
        **raw_bo_result.metadata,
    }
    best_parameters = bo_result["best_parameters"]
    if best_parameters:
        region_train_config.update(best_parameters)
        if is_sw and ("window_size" in best_parameters or "stride" in best_parameters):
            window_size_points = int(best_parameters.get("window_size", window_size_points))
            selected_stride = int(best_parameters.get("stride", stride_points))
            stride_points = max(1, min(window_size_points, selected_stride))
            input_sequence_length = window_size_points
            dataset_train = SpectrumPatchDataset(
                dataset_train_full,
                window_size=window_size_points,
                stride=stride_points,
            )
            region_train_config.update(
                {
                    "window_size": window_size_points,
                    "stride": stride_points,
                    "n_points": input_sequence_length,
                }
            )
    return (
        bo_result,
        dataset_train,
        window_size_points,
        stride_points,
        input_sequence_length,
    )


def _merge_film_into_train_config(
    region_train_config: dict[str, Any],
    film_cfg: dict[str, Any],
    region_use_film: bool,
) -> None:
    """Merge FiLM config keys into training config, honoring energy_scale_ev."""
    for key, val in film_cfg.items():
        region_train_config.setdefault(key, val)
    if region_use_film and "energy_scale_ev" in film_cfg:
        region_train_config["energy_scale_ev"] = film_cfg["energy_scale_ev"]


def _train_single_region_pipeline(
    region: str,
    bundle: DatasetBundle,
    pipeline_config: dict[str, Any],
    bo_cfg_input: dict[str, Any] | None,
    default_model_type: str,
    default_use_bayesian_opt: bool,
    verbose: bool,
    film_cfg: dict[str, Any],
    criterion: nn.Module,
) -> tuple[TrainedModelEntry, float, dict[str, list[float]], dict[str, Any] | None]:
    """Train single region model optionally running Bayesian optimization."""
    dataset_train = bundle.dataset_train
    dataset_val = bundle.dataset_val
    dataset_train_full = bundle.dataset_train_full
    window_size_points = bundle.window_size_points
    stride_points = bundle.sliding_stride_points
    full_spectrum_length = bundle.full_spectrum_length

    _, region_train_config, region_bo_config = _resolve_region_config(
        pipeline_config, region, bayesian_opt_config=bo_cfg_input
    )
    region_model_type = str(region_train_config.get("model_type", default_model_type)).lower()
    region_use_film = bool(
        region_train_config.get(
            "use_film",
            film_cfg.get("use_film", pipeline_config.get("use_film", False)),
        )
    )
    region_use_bo = bool(
        region_bo_config.get(
            "use_bayesian_opt",
            region_train_config.get("use_bayesian_opt", default_use_bayesian_opt),
        )
    )

    is_sw = isinstance(dataset_train, SpectrumPatchDataset)
    bundle_lengths = bundle.spectrum_lengths if bundle.spectrum_lengths else (full_spectrum_length,)
    if not is_sw and len(set(bundle_lengths)) > 1 and region_model_type in FIXED_LENGTH_MODEL_TYPES:
        raise ValueError(
            f"Fixed-length model_type={region_model_type!r} cannot train with "
            f"use_sliding_window=False across multiple spectrum lengths "
            f"{bundle_lengths}. Enable 'use_sliding_window: true' or switch "
            "to 'basis_mlp' / 'basis_mlp_1homo'."
        )
    validate_registered_model_capabilities(
        region_model_type,
        use_sliding_window=is_sw or bool(region_train_config.get("use_sliding_window", False)),
        use_energy_input_channels=bool(
            region_train_config.get(
                "use_energy_input_channels",
                pipeline_config.get("use_energy_input_channels", False),
            )
        ),
    )
    input_seq_len = window_size_points if is_sw else full_spectrum_length

    _merge_film_into_train_config(region_train_config, film_cfg, region_use_film)
    region_train_config.update(
        {
            "model_type": region_model_type,
            "use_sliding_window": is_sw,
            "n_points": input_seq_len,
            "use_film": region_use_film,
        }
    )
    region_train_config.setdefault("window_size", window_size_points)
    region_train_config.setdefault("stride", stride_points)

    bo_result: dict[str, Any] | None = None
    if region_use_bo:
        (
            bo_result,
            dataset_train,
            window_size_points,
            stride_points,
            input_seq_len,
        ) = _run_regional_bo(
            dataset_train=dataset_train,
            dataset_train_full=dataset_train_full,
            dataset_val=dataset_val,
            region_train_config=region_train_config,
            region_bo_config=region_bo_config,
            film_cfg=film_cfg,
            region_model_type=region_model_type,
            is_sw=is_sw,
            window_size_points=window_size_points,
            stride_points=stride_points,
            input_sequence_length=input_seq_len,
            region_use_film=region_use_film,
            criterion=criterion,
            region=region,
        )

    seed_random_generators(region_train_config.get("seed"))
    model = instantiate_model(region_model_type, seq_len=input_seq_len, config=region_train_config)
    region_train_config.update({"model": model, "criterion": criterion})
    if verbose:
        region_train_config["verbose"] = True

    train_res = train_model_region(dataset_train, dataset_val, config=region_train_config)
    entry = (
        TrainedModelEntry(
            model=train_res.model,
            window_size=window_size_points,
            stride=stride_points,
            use_sliding_window_context_halo=resolve_sw_context_halo(train_res.config),
        )
        if is_sw
        else TrainedModelEntry(model=train_res.model)
    )
    return entry, float(train_res.best_val_loss), train_res.history, bo_result


def _setup_unified_training(
    film_cfg: dict[str, Any],
    regional_datasets: dict[str, DatasetBundle],
) -> tuple[dict[str, Any], dict[str, DatasetBundle]]:
    """Configure FiLM regions and combine bundles for unified training."""
    cfg_copy = dict(film_cfg)
    cfg_copy.setdefault("encode_region", True)
    actual_num = len(regional_datasets["all"].regions) if "all" in regional_datasets else len(regional_datasets)
    resolved_num = int(cfg_copy.get("num_regions") or actual_num)
    if resolved_num < 1:
        raise ValueError(f"Unified training requires at least 1 region to configure num_regions (got {resolved_num}).")
    cfg_copy["num_regions"] = resolved_num
    return cfg_copy, {"all": combine_regional_bundles(regional_datasets)}


def _fan_out_unified_results(
    regional_datasets: dict[str, DatasetBundle],
    trained_models: dict[str, TrainedModelEntry],
    val_evaluation_results: dict[str, float],
    training_histories: dict[str, dict[str, list[float]]],
    bayesian_opt_results: dict[str, dict[str, Any]],
) -> None:
    """Propagate unified model results to all individual regional entries."""
    single_entry = trained_models["all"]
    single_loss = val_evaluation_results["all"]
    single_hist = training_histories["all"]
    single_bo = bayesian_opt_results.get("all")
    for region in regional_datasets:
        if region != "all":
            trained_models[region] = single_entry
            val_evaluation_results[region] = single_loss
            training_histories[region] = single_hist
            if single_bo:
                bayesian_opt_results[region] = single_bo


def _resolve_orchestration_film_cfg(
    pipeline_config: dict[str, Any],
    encoding_spec: DatasetEncodingSpec | None,
) -> dict[str, Any]:
    """Return FiLM config enriched with DatasetEncodingSpec when provided."""
    raw_film = pipeline_config.get("film_config")
    if encoding_spec is not None:
        return encoding_spec.merge_into(raw_film)
    return dict(raw_film or {})


def perform_model_training_and_bayesian_optimization(
    regional_datasets: dict[str, DatasetBundle],
    criterion: nn.Module,
    config: dict[str, Any] | None = None,
    bayesian_opt_config: dict[str, Any] | None = None,
    encoding_spec: DatasetEncodingSpec | None = None,
) -> TrainingResult:
    """Train regional or unified spectral models with optional Ax BO."""
    pipeline_config = encoding_spec.merge_into(config) if encoding_spec is not None else dict(config or {})
    bo_cfg_input = dict(bayesian_opt_config) if bayesian_opt_config is not None else None
    default_model_type = str(pipeline_config.get("model_type", "resnet")).lower()
    default_use_bo = bool(
        (bo_cfg_input or {}).get(
            "use_bayesian_opt",
            pipeline_config.get("use_bayesian_opt", False),
        )
    )
    verbose = bool(pipeline_config.get("verbose", False))
    film_cfg = _resolve_orchestration_film_cfg(pipeline_config, encoding_spec)

    is_unified = bool(pipeline_config.get("unified_model", False))
    if is_unified:
        film_cfg, target_datasets = _setup_unified_training(film_cfg, regional_datasets)
    else:
        target_datasets = regional_datasets

    trained_models: dict[str, TrainedModelEntry] = {}
    val_evaluation_results: dict[str, float] = {}
    training_histories: dict[str, dict[str, list[float]]] = {}
    bayesian_opt_results: dict[str, dict[str, Any]] = {}

    for region, bundle in target_datasets.items():
        entry, val_loss, history, bo_res = _train_single_region_pipeline(
            region=region,
            bundle=bundle,
            pipeline_config=pipeline_config,
            bo_cfg_input=bo_cfg_input,
            default_model_type=default_model_type,
            default_use_bayesian_opt=default_use_bo,
            verbose=verbose,
            film_cfg=film_cfg,
            criterion=criterion,
        )
        trained_models[region] = entry
        val_evaluation_results[region] = val_loss
        training_histories[region] = history
        if bo_res is not None:
            bayesian_opt_results[region] = bo_res

    if is_unified:
        _fan_out_unified_results(
            regional_datasets,
            trained_models,
            val_evaluation_results,
            training_histories,
            bayesian_opt_results,
        )
        trained_regions = (
            tuple(target_datasets["all"].regions) if "all" in target_datasets else tuple(regional_datasets.keys())
        )
    else:
        trained_regions = tuple(trained_models.keys())

    return TrainingResult(
        models=trained_models,
        val_evaluation=val_evaluation_results,
        histories=training_histories,
        bayesian_opt_results=bayesian_opt_results,
        unified=is_unified,
        model_type=default_model_type,
        trained_regions=trained_regions,
    )


def _active_gp_plot_flags(
    visualization_config: Mapping[str, Any],
    show_plots: PlotMode,
) -> tuple[bool, bool]:
    """Return (precompute_timeline, precompute_kernel_contributions) flags."""
    if not is_plot_active(show_plots):
        return False, False
    plots_raw = visualization_config.get("plots")
    plots_cfg = thaw_config_copy(plots_raw) if isinstance(plots_raw, Mapping) else {}
    defaults = PlotTogglesConfig().model_dump()
    want_tl = is_plot_active(plots_cfg.get("gp_die_flux_timeline", defaults["gp_die_flux_timeline"]))
    want_kc = is_plot_active(
        plots_cfg.get(
            "gp_die_flux_kernel_contributions",
            defaults["gp_die_flux_kernel_contributions"],
        )
    )
    return want_tl, want_kc


def run_stage6_gp_flux(
    bundle_normalized: SpectralDataBundle,
    *,
    gp_flux_config: Mapping[str, Any],
    visualization_config: Mapping[str, Any],
    show_plots: PlotMode = True,
) -> GPFluxResult | None:
    """Execute gated Stage 6 GP die-flux modeling with plot-gated precompute."""
    print("\n=== Stage 6: Die Flux Prediction ===")
    gp_cfg = thaw_config_copy(gp_flux_config)
    if not bool(gp_cfg.get("apply_gp_flux", True)):
        print("Skipping GP die-flux modeling (apply_gp_flux=False).")
        return None
    want_tl, want_kc = _active_gp_plot_flags(visualization_config, show_plots)
    seed_random_generators(gp_cfg.get("seed"))
    gp_result = run_gp_flux_pipeline(
        bundle_normalized.df_meta,
        gp_cfg,
        precompute_timeline=want_tl,
        precompute_kernel_contributions=want_kc,
    )
    if not want_tl and not want_kc:
        print("Skipped GP die-flux plot precomputation (show_plots=False or GP plots disabled).")
    print("\nDie Flux Error Performance Summary:")
    print(gp_result.df_metrics.to_string(index=False))
    return gp_result


def run_stage7_datasets(
    bundle_standardized: SpectralDataBundle,
    dataset_config: Mapping[str, Any],
) -> dict[str, DatasetBundle]:
    """Execute Stage 7 regional dataset creation and patch augmentation."""
    print("\n=== Stage 7: Regional Dataset Definition & Patch Augmentation ===")
    ds_cfg = thaw_config_copy(dataset_config)
    regional_datasets = create_regional_datasets(
        bundle_standardized.df_meta,
        bundle_standardized.ary_intensity,
        bundle_standardized.ary_energy,
        config=ds_cfg,
    )
    for region_name, ds_b in regional_datasets.items():
        n_val = len(ds_b.dataset_val) if ds_b.dataset_val is not None else 0
        n_test = len(ds_b.dataset_test) if ds_b.dataset_test is not None else 0
        print(f"  [{region_name}] train samples={len(ds_b.dataset_train)}, val={n_val}, test={n_test}")
    return regional_datasets


def run_stage8_loss(cost_config: Mapping[str, Any]) -> SpectralLoss:
    """Execute Stage 8 multi-component spectral loss initialization."""
    print("\n=== Stage 8: Cost Function Preparation ===")
    criterion = SpectralLoss(config=thaw_config_copy(cost_config))
    print(f"Initialized criterion: {criterion.__class__.__name__}")
    return criterion


def run_stage9_training(
    regional_datasets: dict[str, DatasetBundle],
    criterion: SpectralLoss,
    *,
    training_config: Mapping[str, Any],
    bayesian_opt_config: Mapping[str, Any],
    encoding_spec: DatasetEncodingSpec,
    run_dir: Path | None = None,
) -> TrainingResult:
    """Execute Stage 9 model training and optional Ax BO with explicit dir."""
    train_cfg = thaw_config_copy(training_config)
    bo_cfg = thaw_config_copy(bayesian_opt_config)
    if run_dir is not None:
        bo_cfg["output_directory"] = str(run_dir)
    model_type = train_cfg["model_type"]
    print(f"\n=== Stage 9: Neural Model Training ({model_type}) ===")
    training_results = perform_model_training_and_bayesian_optimization(
        regional_datasets,
        criterion,
        config=train_cfg,
        bayesian_opt_config=bo_cfg,
        encoding_spec=encoding_spec,
    )
    print("Model training completed across all regions.")
    return training_results


def run_stage10_prediction(
    training_result: TrainingResult,
    stage5: Stage5PreprocessSummary,
    split_primary: SplitResult,
    *,
    prediction_config: Mapping[str, Any],
    quantification_config: Mapping[str, Any],
) -> SpectralDataBundle:
    """Execute Stage 10 inference, RMS inversion, and active quantification."""
    print("\n=== Stage 10: Transformed Spectrum Prediction ===")
    pred_cfg = {
        **thaw_config_copy(prediction_config),
        "session_splits": split_primary.session_splits,
        "trained_regions": training_result.trained_regions,
    }
    quant_cfg = thaw_config_copy(quantification_config)
    bundle_pred_std = predict_spectra(
        models=training_result.models,
        data=stage5.bundle_standardized,
        config=pred_cfg,
        encoding_spec=stage5.encoding_spec,
    )
    bundle_pred = restore_prediction_standardization(bundle_pred_std, stage5.standardization)
    bundle_pred = populate_bundle_quantification_columns(bundle_pred, quant_cfg, tier="active")
    validate_stage_transition(
        "stage_10_prediction",
        stage5.bundle_standardized.df_meta.columns,
        bundle_pred.df_meta.columns,
    )
    print(f"Predicted spectra shape: {bundle_pred.ary_intensity.shape} (total: {len(bundle_pred.df_meta)})")
    return bundle_pred
