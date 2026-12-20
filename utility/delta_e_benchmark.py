"""Cross-region delta-E heterogeneity benchmark for XPS transfer models.

Evaluates standard CNNs (resnet, unet, aspp), strictly 1-homogeneous CNNs
(resnet_1homo, unet_1homo, aspp_1homo), and the physical operator (1homo)
across increasing cross-region binding-energy step (delta E) heterogeneity.
"""

import argparse
import copy
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

import models
import utility
from utility.bundle import SpectralDataBundle
from utility.config_io import (
    load_yaml,
    merge_dedicated_model_config,
    merge_stage_configs,
)
from utility.config_loader import resolve_pipeline_config
from utility.config_schema import PipelineConfig
from utility.run_output import (
    TeeTerminalLogger,
    create_run_output_directory,
    get_git_revision_info,
    save_run_metric_tables,
)

DEFAULT_REGION_ORDER: tuple[str, ...] = ("Si2p", "Cl2p", "O1s", "N1s", "Ti2p")
DEFAULT_RATIOS: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0)

DEFAULT_RECEPTIVE_FIELD_OVERRIDES: dict[str, dict[str, Any]] = {
    "resnet": {"num_layers": 3, "kernel_size": 29},
    "resnet_1homo": {"num_layers": 3, "kernel_size": 29},
    "unet": {"depth": 3, "kernel_size": 3},
    "unet_1homo": {"depth": 3, "kernel_size": 3},
    "aspp": {
        "kernel_size": 5,
        "multi_grid": [1, 2, 4],
        "aspp_rates": [2, 4, 6],
    },
    "aspp_1homo": {
        "kernel_size": 5,
        "multi_grid": [1, 2, 4],
        "aspp_rates": [2, 4, 6],
    },
    "1homo": {},
}

_CNN_MODEL_TYPES: tuple[str, ...] = (
    "resnet",
    "unet",
    "aspp",
    "resnet_1homo",
    "unet_1homo",
    "aspp_1homo",
)

DEFAULT_MODEL_SPECS: list[dict[str, Any]] = [
    *[
        {
            "model_type": model_type,
            "use_film": use_film,
            "label": f"{model_type}_film_{'on' if use_film else 'off'}",
        }
        for model_type in _CNN_MODEL_TYPES
        for use_film in (False, True)
    ],
    {"model_type": "1homo", "use_film": False, "label": "1homo"},
]

ENERGY_INPUT_MODEL_SPECS: list[dict[str, Any]] = [
    {
        "model_type": "resnet",
        "use_film": True,
        "use_energy_input_channels": False,
        "label": "resnet_film_on_energy_off",
    },
    {
        "model_type": "resnet",
        "use_film": True,
        "use_energy_input_channels": True,
        "label": "resnet_film_on_energy_on",
    },
    {
        "model_type": "resnet_1homo",
        "use_film": True,
        "use_energy_input_channels": False,
        "label": "resnet_1homo_film_on",
    },
    {
        "model_type": "1homo",
        "use_film": False,
        "use_energy_input_channels": False,
        "label": "1homo",
    },
]

UNIFIED_VS_REGIONAL_MODEL_SPECS: list[dict[str, Any]] = [
    {
        "model_type": "resnet",
        "use_film": True,
        "use_energy_input_channels": True,
        "unified_model": True,
        "label": "resnet_unified_film_on_energy_on",
    },
    {
        "model_type": "resnet",
        "use_film": True,
        "use_energy_input_channels": True,
        "unified_model": False,
        "label": "resnet_regional_film_on_energy_on",
    },
    {
        "model_type": "resnet_1homo",
        "use_film": True,
        "use_energy_input_channels": False,
        "unified_model": True,
        "label": "resnet_1homo_unified_film_on",
    },
    {
        "model_type": "1homo",
        "use_film": False,
        "use_energy_input_channels": False,
        "unified_model": True,
        "label": "1homo",
    },
]

_METRIC_COLS: tuple[str, ...] = (
    "MSE_normalized_by_target",
    "rmse",
    "peak_error_percentage",
    "chebyshev_error_peak_normalized_percentage",
)

__all__ = [
    "DEFAULT_MODEL_SPECS",
    "DEFAULT_RATIOS",
    "DEFAULT_RECEPTIVE_FIELD_OVERRIDES",
    "DEFAULT_REGION_ORDER",
    "ENERGY_INPUT_MODEL_SPECS",
    "UNIFIED_VS_REGIONAL_MODEL_SPECS",
    "build_benchmark_model_config",
    "build_ratio_recipe_bounds",
    "format_benchmark_markdown_report",
    "get_default_delta_e_benchmark_config",
    "main",
    "run_delta_e_benchmark",
]


def get_default_delta_e_benchmark_config() -> dict[str, Any]:
    """Return default configuration for the delta-E heterogeneity sweep."""
    return {
        "experiment_path": "config/pmg_pmg_e.yaml",
        "base_config_dir": "config/base",
        "recipe_name": "TiN_RCP",
        "region_order": list(DEFAULT_REGION_ORDER),
        "ratios": list(DEFAULT_RATIOS),
        "n_points": 401,
        "max_span_ev": 40.0,
        "model_specs": copy.deepcopy(DEFAULT_MODEL_SPECS),
        "receptive_field_overrides": copy.deepcopy(
            DEFAULT_RECEPTIVE_FIELD_OVERRIDES
        ),
        "data_seed": 42,
        "split_seed": 42,
        "train_seed": 42,
        "epochs_override": None,
        "output_directory": "output",
        "verbose": False,
        "generate_plots": True,
    }


def _validate_positive_finite(value: Any, name: str, min_val: float) -> float:
    """Validate non-boolean finite float satisfying value >= min_val."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{name} must be a finite number >= {min_val}, got {value!r}."
        )
    parsed = float(value)
    if not np.isfinite(parsed) or parsed < min_val:
        raise ValueError(
            f"{name} must be a finite number >= {min_val}, got {parsed!r}."
        )
    return parsed


def _validate_positive_int(value: Any, name: str, min_val: int) -> int:
    """Validate non-boolean integer satisfying value >= min_val."""
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(
            f"{name} must be an integer >= {min_val}, got {value!r}."
        )
    return value


_REPLACE_DICT_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("pairing", "material_time_threshold_hours"),
        ("splitting", "material_splits"),
        ("splitting", "direct_assignment"),
        ("splitting", "code_name_assignment"),
        ("data_generation", "material_recipes"),
    }
)


def _deep_merge_dicts(
    base: dict[str, Any],
    override: dict[str, Any],
    _path: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Recursively merge override onto base, replacing map sections."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        next_path = (*_path, str(key))
        should_merge = (
            isinstance(val, dict)
            and isinstance(merged.get(key), dict)
            and next_path not in _REPLACE_DICT_PATHS
        )
        merged[key] = (
            _deep_merge_dicts(merged[key], val, next_path)
            if should_merge
            else copy.deepcopy(val)
        )
    return merged


def _collect_active_keys(
    mat_recipes: dict[str, Any], overlay: dict[str, Any]
) -> tuple[set[str], set[str]]:
    """Collect active material and recipe names from schedule and overlay."""
    active_mats = set(mat_recipes.keys())
    active_rcps = {
        rcp
        for rcp_map in mat_recipes.values()
        if isinstance(rcp_map, dict)
        for rcp in rcp_map.keys()
    }
    ov_dg = overlay.get("data_generation")
    if isinstance(ov_dg, dict):
        active_mats.update((ov_dg.get("materials") or {}).keys())
        active_rcps.update((ov_dg.get("recipes") or {}).keys())
    return active_mats, active_rcps


def _filter_dict_keys(
    data_gen: dict[str, Any], section: str, allowed: set[str]
) -> None:
    """Restrict a catalog sub-dict in data_gen to allowed keys."""
    mapping = data_gen.get(section)
    if isinstance(mapping, dict):
        data_gen[section] = {k: v for k, v in mapping.items() if k in allowed}


def _scope_active_catalog(
    merged: dict[str, Any], overlay: dict[str, Any]
) -> None:
    """Filter data_generation materials and recipes to active schedule keys."""
    data_gen = merged.get("data_generation")
    mat_recipes = (
        data_gen.get("material_recipes") if isinstance(data_gen, dict) else None
    )
    if not isinstance(mat_recipes, dict) or not mat_recipes:
        return
    active_mats, active_rcps = _collect_active_keys(mat_recipes, overlay)
    _filter_dict_keys(data_gen, "materials", active_mats)
    _filter_dict_keys(data_gen, "recipes", active_rcps)


def _sanitize_for_yaml(obj: Any) -> Any:
    """Convert Path objects recursively to POSIX strings for YAML dumping."""
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, dict):
        return {k: _sanitize_for_yaml(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_yaml(item) for item in obj]
    return obj


def _validate_grid_request(
    base_recipe: dict[str, Any],
    region_order: list[str],
    ratio: float,
    n_points: int,
    max_span_ev: float,
) -> tuple[float, int, float]:
    """Validate inputs for computing log-spaced regional energy bounds."""
    valid_ratio = _validate_positive_finite(ratio, "ratio", 1.0)
    valid_n_points = _validate_positive_int(n_points, "n_points", 3)
    valid_span = _validate_positive_finite(max_span_ev, "max_span_ev", 1e-6)
    if not region_order or len(set(region_order)) != len(region_order):
        raise ValueError(
            "region_order must be a non-empty list without duplicate regions, "
            f"got {region_order!r}."
        )
    if set(region_order) != set(base_recipe.keys()):
        raise ValueError(
            "region_order must match recipe regions exactly. "
            f"Got region_order={sorted(region_order)}, "
            f"recipe_regions={sorted(base_recipe.keys())}."
        )
    return valid_ratio, valid_n_points, valid_span


def build_ratio_recipe_bounds(
    base_recipe: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Compute log-spaced regional energy bounds for a target delta-E ratio.

    Parameters
    ----------
    base_recipe : dict[str, Any]
        Mapping of region name to original [e_min, e_max] bounds in eV.
    config : dict[str, Any]
        Dictionary containing 'region_order', 'ratio', 'n_points', and
        'max_span_ev'.

    Returns
    -------
    tuple[dict[str, list[float]], dict[str, float]]
        (recipe_bounds, region_delta_e) where recipe_bounds maps region name to
        [e_min, e_max] and region_delta_e maps region name to delta E in eV.
    """
    region_order = [str(r) for r in config["region_order"]]
    ratio, n_points, max_span_ev = _validate_grid_request(
        base_recipe,
        region_order,
        config["ratio"],
        config["n_points"],
        config["max_span_ev"],
    )

    # Compute log-spaced spans across [max_span_ev / ratio, max_span_ev].
    n_regions = len(region_order)
    recipe_bounds: dict[str, list[float]] = {}
    region_delta_e: dict[str, float] = {}
    for idx, region in enumerate(region_order):
        orig_bounds = base_recipe[region]
        midpoint = 0.5 * (float(orig_bounds[0]) + float(orig_bounds[1]))
        if n_regions == 1 or ratio == 1.0:
            span = max_span_ev
        else:
            exponent = -(n_regions - 1 - idx) / float(n_regions - 1)
            span = max_span_ev * (ratio ** exponent)
        half_span = 0.5 * span
        e_min = midpoint - half_span
        e_max = midpoint + half_span
        if e_min < 0.0:
            raise ValueError(
                f"Region '{region}' computed negative binding energy lower "
                f"bound {e_min:.4f} eV for max_span_ev={max_span_ev}, "
                f"midpoint={midpoint:.4f} eV. Reduce max_span_ev."
            )
        recipe_bounds[region] = [e_min, e_max]
        region_delta_e[region] = span / float(n_points - 1)
    return recipe_bounds, region_delta_e


def _load_overlay_without_model_type(experiment_path: Path) -> dict[str, Any]:
    """Load experiment YAML overlay while stripping global.model_type."""
    raw_overlay = copy.deepcopy(load_yaml(experiment_path))
    global_sec = raw_overlay.get("global")
    if isinstance(global_sec, dict):
        global_sec.pop("model_type", None)
    return raw_overlay


def build_benchmark_model_config(
    model_spec: dict[str, Any],
    recipe_bounds: dict[str, list[float]],
    benchmark_config: dict[str, Any],
) -> dict[str, Any]:
    """Build, validate, and resolve one model config for a ratio step."""
    model_type = str(model_spec["model_type"]).lower()
    use_film = bool(model_spec["use_film"])
    use_energy_ch = bool(model_spec.get("use_energy_input_channels", False))
    unified_model = bool(model_spec.get("unified_model", True))
    base_dir = Path(benchmark_config["base_config_dir"])
    experiment_path = Path(benchmark_config["experiment_path"])
    recipe_name = str(benchmark_config["recipe_name"])

    # Layer base config, stage configs, target model YAML, and overlay.
    merged = load_yaml(base_dir / "config.yaml")
    merge_stage_configs(merged, base_dir)
    global_sec = merged.setdefault("global", {})
    global_sec["model_type"] = model_type
    global_sec["unified_model"] = unified_model
    global_sec["use_sliding_window"] = False
    global_sec["use_energy_input_channels"] = use_energy_ch
    global_sec["apply_denoise"] = False
    merge_dedicated_model_config(merged, base_dir, override=True)

    overlay = _load_overlay_without_model_type(experiment_path)
    merged = _deep_merge_dicts(merged, overlay)
    _scope_active_catalog(merged, overlay)

    # Re-enforce benchmark-invariant global flags after overlay merge.
    global_post = merged.setdefault("global", {})
    global_post["model_type"] = model_type
    global_post["unified_model"] = unified_model
    global_post["use_sliding_window"] = False
    global_post["use_energy_input_channels"] = use_energy_ch
    global_post["apply_denoise"] = False

    # Apply shared grid, seeds, receptive-field match, and training overrides.
    data_gen = merged["data_generation"]
    data_gen["n_points"] = _validate_positive_int(
        benchmark_config["n_points"], "n_points", 3
    )
    data_gen["seed"] = benchmark_config["data_seed"]
    data_gen["recipes"][recipe_name] = copy.deepcopy(recipe_bounds)
    merged["splitting"]["seed"] = benchmark_config["split_seed"]
    merged.setdefault("bayesian_opt", {})["use_bayesian_opt"] = False

    train_cfg = merged.setdefault("training", {}).setdefault("train_config", {})
    rf_overrides = benchmark_config.get("receptive_field_overrides") or {}
    train_cfg.update(copy.deepcopy(rf_overrides.get(model_type, {})))
    train_cfg["use_film"] = use_film
    train_cfg["use_energy_input_channels"] = use_energy_ch
    train_cfg["verbose"] = bool(benchmark_config.get("verbose", False))
    if benchmark_config.get("epochs_override") is not None:
        train_cfg["epochs"] = _validate_positive_int(
            benchmark_config["epochs_override"], "epochs_override", 1
        )

    validated = PipelineConfig.model_validate(
        merged, context={"stage_configs_merged": True}
    ).to_dict()
    return resolve_pipeline_config(
        validated, config_dir=base_dir, stage_configs_merged=True
    )


def _compute_tool_shift_ev(data_gen_cfg: dict[str, Any], global_cfg: dict[str, Any]) -> float:
    """Return absolute physical shift difference in eV between tool pair."""
    offsets = data_gen_cfg.get("tool_offsets") or {}
    src_tool = str(global_cfg["source_tool"])
    tgt_tool = str(global_cfg["target_tool"])
    missing = [t for t in (src_tool, tgt_tool) if t not in offsets]
    if missing:
        raise KeyError(
            f"Missing tool_offsets entry for tool(s) {missing}. "
            f"Defined tools: {sorted(offsets.keys())}."
        )
    src_shift = float(offsets[src_tool]["shift_ev"])
    tgt_shift = float(offsets[tgt_tool]["shift_ev"])
    return abs(tgt_shift - src_shift)


def _build_grid_schedule_rows(
    ratio: float,
    region_order: list[str],
    recipe_bounds: dict[str, list[float]],
    region_delta_e: dict[str, float],
    shift_ev: float,
) -> list[dict[str, Any]]:
    """Create grid-schedule rows describing per-region span and delta E."""
    rows: list[dict[str, Any]] = []
    for region in region_order:
        e_min, e_max = float(recipe_bounds[region][0]), float(recipe_bounds[region][1])
        delta_e = float(region_delta_e[region])
        rows.append(
            {
                "delta_e_ratio": float(ratio),
                "region": region,
                "e_min_ev": e_min,
                "e_max_ev": e_max,
                "energy_span_ev": e_max - e_min,
                "delta_e_ev": delta_e,
                "shift_ev": shift_ev,
                "shift_pixels": shift_ev / delta_e,
            }
        )
    return rows


def _prepare_ratio_data(
    ratio: float,
    recipe_bounds: dict[str, list[float]],
    region_delta_e: dict[str, float],
    benchmark_config: dict[str, Any],
) -> dict[str, Any]:
    """Run Stages 1-3 and Stage 5 once for a given delta-E ratio."""
    ref_spec = benchmark_config["model_specs"][0]
    ref_cfg = build_benchmark_model_config(ref_spec, recipe_bounds, benchmark_config)

    # Generate, pair, and split synthetic spectra identically across models.
    bundle = SpectralDataBundle(
        *utility.generate_pseudo_measurements(ref_cfg["data_generation"])
    ).validate()
    df_meta = utility.pair_source_target_spectra(bundle.df_meta, ref_cfg["pairing"])
    df_meta, _, session_splits = utility.split_measurement_sessions(
        df_meta, ref_cfg["splitting"]
    )

    # Preprocess, normalize, and standardize intensity for training.
    prep_res = utility.preprocess(
        bundle.ary_intensity, bundle.ary_energy, df_meta, config=ref_cfg
    )
    dataset_metadata = prep_res.dataset_metadata
    ary_norm, ary_energy, df_meta_norm = utility.normalize_spectral_data(
        bundle.ary_intensity,
        bundle.ary_energy,
        prep_res[0],
        ref_cfg["normalization"],
    )
    ary_model, ary_energy, df_meta_model = utility.standardize_spectral_intensity(
        ary_norm, ary_energy, df_meta_norm.copy(), ref_cfg["standardization"]
    )
    bundle_norm = SpectralDataBundle(ary_norm, ary_energy, df_meta_norm).validate()
    bundle_model = SpectralDataBundle(ary_model, ary_energy, df_meta_model).validate()
    shift_ev = _compute_tool_shift_ev(ref_cfg["data_generation"], ref_cfg["global"])
    return {
        "ratio": float(ratio),
        "recipe_bounds": recipe_bounds,
        "region_delta_e": region_delta_e,
        "shift_ev": shift_ev,
        "bundle": bundle_norm,
        "bundle_model": bundle_model,
        "session_splits": session_splits,
        "dataset_metadata": dataset_metadata,
    }


def _extract_ap_lookup(
    df_ap_summary: pd.DataFrame,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Map (split, element) to mean (mae, base_mae) from Stage 12 summary."""
    lookup: dict[tuple[str, str], tuple[float, float]] = {}
    if df_ap_summary.empty:
        return lookup
    grouped = (
        df_ap_summary.groupby(["split", "element"], sort=False)[
            ["mae", "base_mae"]
        ]
        .mean()
        .reset_index()
    )
    for row in grouped.itertuples(index=False):
        key = (str(row.split), str(row.element))
        lookup[key] = (float(row.mae), float(row.base_mae))
    return lookup


def _format_per_region_delta_e(
    region_order: list[str], region_delta_e: dict[str, float]
) -> str:
    """Format per-region delta-E values compactly for summary tables."""
    return ", ".join(
        f"{region}:{region_delta_e[region]:.4f}" for region in region_order
    )


def _assemble_model_metric_rows(
    df_pred_metrics: pd.DataFrame,
    df_ap_summary: pd.DataFrame,
    ratio_data: dict[str, Any],
    run_info: dict[str, Any],
    region_order: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate per-region and overall metric rows for one trained model."""
    if df_pred_metrics.empty:
        return [], []
    ap_lookup = _extract_ap_lookup(df_ap_summary)
    region_delta_e = ratio_data["region_delta_e"]
    recipe_bounds = ratio_data["recipe_bounds"]
    shift_ev = float(ratio_data["shift_ev"])
    delta_e_vals = [float(region_delta_e[r]) for r in region_order]
    per_region_label = _format_per_region_delta_e(region_order, region_delta_e)

    # Compute per-region mean and std across splits for Stage 11 and Stage 12.
    grouped = (
        df_pred_metrics.groupby(["split", "region"], sort=False)[list(_METRIC_COLS)]
        .agg(["mean", "std"])
        .reset_index()
    )
    per_region_rows: list[dict[str, Any]] = []
    for _, row in grouped.iterrows():
        split_name = str(row[("split", "")])
        region = str(row[("region", "")])
        delta_e = float(region_delta_e[region])
        e_min, e_max = recipe_bounds[region]
        ap_mae, ap_base_mae = ap_lookup.get(
            (split_name, region), (float("nan"), float("nan"))
        )
        per_region_rows.append(
            {
                **run_info,
                "delta_e_ratio": float(ratio_data["ratio"]),
                "split": split_name,
                "region": region,
                "energy_span_ev": float(e_max) - float(e_min),
                "delta_e_ev": delta_e,
                "shift_pixels": shift_ev / delta_e,
                **{col: float(row[(col, "mean")]) for col in _METRIC_COLS},
                **{f"{col}_std": float(row[(col, "std")]) for col in _METRIC_COLS},
                "atomic_percentage_mae": ap_mae,
                "atomic_percentage_base_mae": ap_base_mae,
            }
        )

    # Average per-region rows to produce one overall record per split.
    df_tmp = pd.DataFrame(per_region_rows)
    overall_rows: list[dict[str, Any]] = []
    avg_cols = [*_METRIC_COLS, "atomic_percentage_mae", "atomic_percentage_base_mae"]
    for split_name, split_df in df_tmp.groupby("split", sort=False):
        overall_rows.append(
            {
                **run_info,
                "delta_e_ratio": float(ratio_data["ratio"]),
                "split": str(split_name),
                "delta_e_min_ev": min(delta_e_vals),
                "delta_e_max_ev": max(delta_e_vals),
                "per_region_delta_e_ev": per_region_label,
                **{col: float(split_df[col].mean()) for col in avg_cols},
            }
        )
    return per_region_rows, overall_rows


def _extract_training_summary(
    training_results: dict[str, Any],
) -> tuple[int, float]:
    """Extract (epochs_trained, best_val_loss) for unified or regional runs."""
    histories = training_results.get("histories") or {}
    val_eval = training_results.get("val_evaluation") or {}
    if "all" in histories:
        return (
            len(histories["all"].get("val_loss", [])),
            float(val_eval.get("all", float("nan"))),
        )
    epoch_counts = [
        len(hist.get("val_loss", []))
        for hist in histories.values()
        if isinstance(hist, dict)
    ]
    epochs_trained = int(round(float(np.mean(epoch_counts)))) if epoch_counts else 0
    finite_losses = [
        float(val) for val in val_eval.values() if np.isfinite(float(val))
    ]
    best_val_loss = (
        float(np.mean(finite_losses)) if finite_losses else float("nan")
    )
    return epochs_trained, best_val_loss


def _run_single_model_benchmark(
    model_spec: dict[str, Any],
    ratio_data: dict[str, Any],
    benchmark_config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Train, predict, evaluate, and quantify one model on shared ratio data."""
    model_cfg = build_benchmark_model_config(
        model_spec, ratio_data["recipe_bounds"], benchmark_config
    )
    utility.inject_dataset_metadata(model_cfg, ratio_data["dataset_metadata"])
    train_seed = int(benchmark_config["train_seed"])
    np.random.seed(train_seed)
    torch.manual_seed(train_seed)

    # Build unified dataset, loss criterion, and execute model training.
    bundle_model: SpectralDataBundle = ratio_data["bundle_model"]
    bundle_norm: SpectralDataBundle = ratio_data["bundle"]
    regional_datasets = models.create_regional_datasets(
        bundle_model.df_meta,
        bundle_model.ary_intensity,
        bundle_model.ary_energy,
        config=model_cfg["dataset"],
    )
    criterion = models.SpectralLoss(config=model_cfg["cost"])
    start_time = time.perf_counter()
    training_results = models.perform_model_training_and_bayesian_optimization(
        regional_datasets,
        criterion,
        config=model_cfg["training"],
        bayesian_opt_config=model_cfg["bayesian_opt"],
    )
    elapsed_seconds = time.perf_counter() - start_time

    # Predict spectra and invert RMS standardization when enabled.
    pred_cfg = {
        **model_cfg["prediction"],
        "session_splits": ratio_data["session_splits"],
    }
    pred_intensities, pred_energies, df_meta_pred = models.predict_spectra(
        models=training_results["models"],
        data=bundle_model,
        config=pred_cfg,
    )
    if model_cfg["standardization"]["enabled"]:
        pred_intensities, df_meta_pred = (
            utility.inverse_standardize_spectral_intensity(
                pred_intensities,
                df_meta_pred,
                reference_df_meta=bundle_model.df_meta,
            )
        )
    bundle_pred = SpectralDataBundle(
        pred_intensities, pred_energies, df_meta_pred
    ).validate()

    # Evaluate spectral metrics and atomic percentage MAE across all splits.
    metrics_cfg = {
        **model_cfg["metrics_report"],
        "splits": ["train", "val", "test"],
    }
    df_pred_metrics, _ = utility.calculate_prediction_metrics(
        bundle_norm, bundle_pred, config=metrics_cfg
    )
    _, df_ap_summary = utility.calculate_atomic_percentage_split_statistics(
        bundle_norm, bundle_pred, config=metrics_cfg
    )
    epochs_trained, best_val_loss = _extract_training_summary(training_results)
    run_info = {
        "model_label": str(model_spec["label"]),
        "model_type": str(model_spec["model_type"]).lower(),
        "unified_model": bool(model_spec.get("unified_model", True)),
        "use_film": bool(model_spec["use_film"]),
        "use_energy_input_channels": bool(
            model_spec.get("use_energy_input_channels", False)
        ),
        "epochs_trained": epochs_trained,
        "best_val_loss": best_val_loss,
        "runtime_seconds": float(elapsed_seconds),
    }
    return _assemble_model_metric_rows(
        df_pred_metrics,
        df_ap_summary,
        ratio_data,
        run_info,
        list(benchmark_config["region_order"]),
    )


def _format_grid_section(df_grid: pd.DataFrame, region_order: list[str]) -> list[str]:
    """Render Markdown table of per-region span and delta-E per ratio."""
    lines = ["## 1. Per-Region delta-E Schedule", ""]
    if df_grid.empty or "delta_e_ratio" not in df_grid.columns:
        return [*lines, "No grid-schedule rows available.", ""]
    header = ["Ratio", *[f"{reg} span / delta E (eV)" for reg in region_order]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for ratio, grp in df_grid.groupby("delta_e_ratio", sort=True):
        by_reg = {str(r.region): r for r in grp.itertuples(index=False)}
        cells = [f"{float(ratio):.2f}"]
        for reg in region_order:
            row = by_reg[reg]
            cells.append(f"{row.energy_span_ev:.2f} / {row.delta_e_ev:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _format_model_config_section(config: dict[str, Any]) -> list[str]:
    """Render Markdown table describing model variants and RF overrides."""
    rf_map = config.get("receptive_field_overrides") or {}
    lines = ["## 2. Model & Receptive-Field Configuration", ""]
    lines.append(
        "| Label | model_type | unified_model | use_film "
        "| use_energy_input_channels | Receptive-field overrides |"
    )
    lines.append("|---|---|---|---|---|---|")
    for spec in config["model_specs"]:
        m_type = str(spec["model_type"]).lower()
        overrides = rf_map.get(m_type, {})
        ov_str = ", ".join(f"{k}={v}" for k, v in overrides.items()) or "defaults"
        is_unified = bool(spec.get("unified_model", True))
        use_e_ch = bool(spec.get("use_energy_input_channels", False))
        lines.append(
            f"| {spec['label']} | {m_type} | {is_unified} "
            f"| {bool(spec['use_film'])} | {use_e_ch} | {ov_str} |"
        )
    lines.append("")
    return lines


def _format_overall_test_section(df_overall: pd.DataFrame) -> list[str]:
    """Render Markdown summary table for overall test-split metrics."""
    # Guard empty frames and select test-split rows.
    lines = ["## 3. Overall Test-Split Summary", ""]
    if df_overall.empty or "split" not in df_overall.columns:
        return [*lines, "No test-split rows available.", ""]
    df_test = df_overall[df_overall["split"] == "test"].copy()
    if df_test.empty:
        return [*lines, "No test-split rows available.", ""]

    # Render header and sorted metric rows with per-region delta E labels.
    cols = [
        "Ratio",
        "Per-region delta E (eV)",
        "Model",
        "Norm MSE",
        "Peak Err (%)",
        "Chebyshev Err (%)",
        "Atomic-% MAE",
        "Epochs",
        "Time (s)",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    df_test = df_test.sort_values(["delta_e_ratio", "model_label"])
    for row in df_test.itertuples(index=False):
        lines.append(
            f"| {row.delta_e_ratio:.2f} | {row.per_region_delta_e_ev} "
            f"| {row.model_label} | {row.MSE_normalized_by_target:.5f} "
            f"| {row.peak_error_percentage:.2f} "
            f"| {row.chebyshev_error_peak_normalized_percentage:.2f} "
            f"| {row.atomic_percentage_mae:.2f} | {row.epochs_trained} "
            f"| {row.runtime_seconds:.1f} |"
        )
    lines.append("")
    return lines


def _format_per_region_test_section(df_per_region: pd.DataFrame) -> list[str]:
    """Render Markdown breakdown table with per-region delta E and errors."""
    # Guard empty frames and select test-split rows.
    lines = ["## 4. Per-Region Test-Split Breakdown", ""]
    if df_per_region.empty or "split" not in df_per_region.columns:
        return [*lines, "No per-region test-split rows available.", ""]
    df_test = df_per_region[df_per_region["split"] == "test"].copy()
    if df_test.empty:
        return [*lines, "No per-region test-split rows available.", ""]

    # Render header and sorted per-region rows with delta E and shift pixels.
    cols = [
        "Ratio",
        "Region",
        "delta E (eV)",
        "Shift (px)",
        "Model",
        "Norm MSE",
        "Peak Err (%)",
        "Chebyshev Err (%)",
        "Atomic-% MAE",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    df_test = df_test.sort_values(["delta_e_ratio", "region", "model_label"])
    for row in df_test.itertuples(index=False):
        lines.append(
            f"| {row.delta_e_ratio:.2f} | {row.region} | {row.delta_e_ev:.4f} "
            f"| {row.shift_pixels:.1f} | {row.model_label} "
            f"| {row.MSE_normalized_by_target:.5f} "
            f"| {row.peak_error_percentage:.2f} "
            f"| {row.chebyshev_error_peak_normalized_percentage:.2f} "
            f"| {row.atomic_percentage_mae:.2f} |"
        )
    lines.append("")
    return lines


def format_benchmark_markdown_report(
    df_grid: pd.DataFrame,
    df_overall: pd.DataFrame,
    df_per_region: pd.DataFrame,
    config: dict[str, Any],
) -> str:
    """Format benchmark tables and per-region delta-E metadata as Markdown."""
    region_order = [str(r) for r in config["region_order"]]
    header = [
        "# Cross-Region delta-E Heterogeneity Benchmark Summary",
        "",
        f"- Experiment: `{config['experiment_path']}`",
        f"- Recipe: `{config['recipe_name']}`",
        f"- `n_points`: `{config['n_points']}`",
        f"- `max_span_ev`: `{config['max_span_ev']}`",
        f"- Ratios: `{config['ratios']}`",
        f"- Seeds (data/split/train): "
        f"`{config['data_seed']}/{config['split_seed']}/{config['train_seed']}`",
        f"- `epochs_override`: `{config.get('epochs_override')}`",
        "",
    ]
    sections = [
        *header,
        *_format_grid_section(df_grid, region_order),
        *_format_model_config_section(config),
        *_format_overall_test_section(df_overall),
        *_format_per_region_test_section(df_per_region),
    ]
    return "\n".join(sections)


def _save_benchmark_artifacts(
    run_dir: Path,
    cfg: dict[str, Any],
    df_grid: pd.DataFrame,
    df_overall: pd.DataFrame,
    df_per_region: pd.DataFrame,
) -> list[Path]:
    """Persist CSV tables, Markdown report, config snapshot, and plots."""
    save_run_metric_tables(
        run_dir,
        {
            "delta_e_grid_schedule": df_grid,
            "overall_summary": df_overall,
            "per_region_metrics": df_per_region,
        },
    )
    report_md = format_benchmark_markdown_report(
        df_grid, df_overall, df_per_region, cfg
    )
    (run_dir / "benchmark_summary.md").write_text(report_md, encoding="utf-8")

    meta = {"git": get_git_revision_info(), "config": _sanitize_for_yaml(cfg)}
    with open(run_dir / "benchmark_config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(meta, handle, sort_keys=False, default_flow_style=False)

    if not cfg.get("generate_plots", True):
        return []
    from visualization.plot_delta_e_benchmark import (
        generate_delta_e_benchmark_plots,
    )

    return generate_delta_e_benchmark_plots(
        df_overall, df_per_region, run_dir, config={"region_order": cfg["region_order"]}
    )


def _load_base_recipe(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load and return the target recipe energy-bound dict from base YAML."""
    base_dg = load_yaml(Path(cfg["base_config_dir"]) / "data_generation.yaml")
    recipes = base_dg.get("data_generation", {}).get("recipes", {})
    recipe_name = str(cfg["recipe_name"])
    if recipe_name not in recipes:
        raise KeyError(
            f"Recipe '{recipe_name}' not found in data_generation.yaml. "
            f"Available recipes: {sorted(recipes.keys())}."
        )
    return dict(recipes[recipe_name])


def _execute_sweep(
    cfg: dict[str, Any], base_recipe: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the full (ratio x model_spec) benchmark sweep."""
    grid_rows: list[dict[str, Any]] = []
    overall_rows: list[dict[str, Any]] = []
    per_region_rows: list[dict[str, Any]] = []
    region_order = [str(r) for r in cfg["region_order"]]

    # Iterate ratios outer so all models share identical generated datasets.
    for ratio in cfg["ratios"]:
        recipe_bounds, region_delta_e = build_ratio_recipe_bounds(
            base_recipe,
            {
                "region_order": region_order,
                "ratio": ratio,
                "n_points": int(cfg["n_points"]),
                "max_span_ev": float(cfg["max_span_ev"]),
            },
        )
        ratio_data = _prepare_ratio_data(ratio, recipe_bounds, region_delta_e, cfg)
        grid_rows.extend(
            _build_grid_schedule_rows(
                ratio, region_order, recipe_bounds, region_delta_e, ratio_data["shift_ev"]
            )
        )
        print(
            f"\n=== Ratio {float(ratio):.2f} | "
            f"delta E (eV): {_format_per_region_delta_e(region_order, region_delta_e)} ==="
        )
        for spec in cfg["model_specs"]:
            reg_rows, ov_rows = _run_single_model_benchmark(spec, ratio_data, cfg)
            per_region_rows.extend(reg_rows)
            overall_rows.extend(ov_rows)
            test_ov = next((r for r in ov_rows if r["split"] == "test"), None)
            if test_ov is not None:
                print(
                    f"  [{spec['label']:<22}] "
                    f"cheb={test_ov['chebyshev_error_peak_normalized_percentage']:6.2f}% | "
                    f"peak={test_ov['peak_error_percentage']:5.2f}% | "
                    f"at%_mae={test_ov['atomic_percentage_mae']:5.2f}% | "
                    f"epochs={test_ov['epochs_trained']:3d} | "
                    f"time={test_ov['runtime_seconds']:5.1f}s"
                )
    return (
        pd.DataFrame(grid_rows),
        pd.DataFrame(overall_rows),
        pd.DataFrame(per_region_rows),
    )


def _validate_rf_overrides(cfg: dict[str, Any]) -> None:
    """Reject unknown model_type keys in receptive_field_overrides."""
    rf_overrides = cfg.get("receptive_field_overrides") or {}
    known_types = set(DEFAULT_RECEPTIVE_FIELD_OVERRIDES.keys()) | {
        str(s["model_type"]).lower() for s in cfg["model_specs"]
    }
    bad_rf_keys = sorted(set(rf_overrides.keys()) - known_types)
    if bad_rf_keys:
        raise ValueError(
            f"Unknown model_type key(s) in receptive_field_overrides: "
            f"{bad_rf_keys}. Known types: {sorted(known_types)}."
        )


def _validate_benchmark_config(
    cfg: dict[str, Any], base_recipe: dict[str, Any]
) -> None:
    """Validate benchmark config values before creating an output directory."""
    # Validate model_specs, ratios, epochs, and receptive-field override keys.
    if not cfg.get("model_specs"):
        raise ValueError("model_specs must be a non-empty list of model specs.")
    ratios = cfg.get("ratios")
    if not ratios:
        raise ValueError("ratios must be a non-empty list of floats >= 1.0.")
    validated_ratios = [
        _validate_positive_finite(r, "ratios item", 1.0) for r in ratios
    ]
    if len(set(validated_ratios)) != len(validated_ratios):
        raise ValueError(
            f"ratios must not contain duplicate values, got {ratios!r}."
        )
    if cfg.get("epochs_override") is not None:
        _validate_positive_int(cfg["epochs_override"], "epochs_override", 1)
    _validate_rf_overrides(cfg)

    # Validate per-ratio energy grid bounds before creating any output dir.
    for ratio in validated_ratios:
        build_ratio_recipe_bounds(
            base_recipe,
            {
                "region_order": [str(r) for r in cfg["region_order"]],
                "ratio": ratio,
                "n_points": cfg["n_points"],
                "max_span_ev": cfg["max_span_ev"],
            },
        )


def run_delta_e_benchmark(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the cross-region delta-E heterogeneity benchmark and save reports."""
    # Merge user overrides onto defaults and validate before creating outputs.
    cfg = get_default_delta_e_benchmark_config()
    if config is not None:
        cfg.update(copy.deepcopy(config))
    base_recipe = _load_base_recipe(cfg)
    _validate_benchmark_config(cfg, base_recipe)

    # Create timestamped run folder, execute sweep, and persist artifacts.
    run_dir, _ = create_run_output_directory(
        cfg["output_directory"], "delta_e_benchmark"
    )
    with TeeTerminalLogger(run_dir / "terminal_output.log"):
        print(
            f"Starting delta-E benchmark: ratios={cfg['ratios']}, "
            f"n_points={cfg['n_points']}, models={len(cfg['model_specs'])}, "
            f"output_dir={run_dir.as_posix()}"
        )
        df_grid, df_overall, df_per_region = _execute_sweep(cfg, base_recipe)
        plot_paths = _save_benchmark_artifacts(
            run_dir, cfg, df_grid, df_overall, df_per_region
        )
        print(f"\nBenchmark complete. Artifacts written to: {run_dir.as_posix()}")
    return {
        "run_dir": run_dir,
        "df_grid": df_grid,
        "df_overall": df_overall,
        "df_per_region": df_per_region,
        "plot_paths": plot_paths,
    }


def _spec_matches_tokens(spec: dict[str, Any], wanted: set[str]) -> bool:
    """Return True if spec label or model_type is in wanted."""
    label = str(spec["label"]).lower()
    m_type = str(spec["model_type"]).lower()
    return label in wanted or m_type in wanted


def _filter_model_specs(
    all_specs: list[dict[str, Any]], requested: list[str]
) -> list[dict[str, Any]]:
    """Filter model_specs by matching model_type or label, rejecting typos."""
    valid_labels = [str(spec["label"]) for spec in all_specs]
    valid_types = {str(spec["model_type"]).lower() for spec in all_specs}
    valid_tokens = {label.lower() for label in valid_labels} | valid_types
    unknown = [item for item in requested if item.lower() not in valid_tokens]
    if unknown:
        raise ValueError(
            f"Unrecognized --models entry/entries {unknown}. "
            f"Available labels: {valid_labels}; "
            f"model types: {sorted(valid_types)}."
        )
    wanted = {item.lower() for item in requested}
    return [spec for spec in all_specs if _spec_matches_tokens(spec, wanted)]


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the delta-E benchmark runner."""
    parser = argparse.ArgumentParser(
        prog="python -m utility.delta_e_benchmark",
        description="Run cross-region delta-E heterogeneity benchmark.",
    )
    parser.add_argument(
        "--preset",
        choices=("default", "energy_input", "unified_vs_regional"),
        default="default",
        help="Model spec preset: 'default' (13), 'energy_input' (4), "
        "or 'unified_vs_regional' (4).",
    )
    parser.add_argument("--ratios", nargs="+", type=float, default=None)
    parser.add_argument("--models", nargs="+", type=str, default=None)
    parser.add_argument("--n-points", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Shortcut for --ratios 1.0 4.0 --epochs 3.",
    )
    return parser


_PRESET_MODEL_SPECS: dict[str, list[dict[str, Any]]] = {
    "default": DEFAULT_MODEL_SPECS,
    "energy_input": ENERGY_INPUT_MODEL_SPECS,
    "unified_vs_regional": UNIFIED_VS_REGIONAL_MODEL_SPECS,
}


def _resolve_cli_model_specs(args: argparse.Namespace) -> list[dict[str, Any]] | None:
    """Resolve CLI --preset and optional --models filter into specs."""
    base_specs = _PRESET_MODEL_SPECS[args.preset]
    if args.models is not None:
        return _filter_model_specs(base_specs, args.models)
    if args.preset != "default":
        return copy.deepcopy(base_specs)
    return None


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint executing the delta-E heterogeneity benchmark."""
    args = _build_arg_parser().parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.smoke:
        overrides["ratios"] = [1.0, 4.0]
        overrides["epochs_override"] = 3
    if args.ratios is not None:
        overrides["ratios"] = args.ratios
    resolved_specs = _resolve_cli_model_specs(args)
    if resolved_specs is not None:
        overrides["model_specs"] = resolved_specs
    if args.n_points is not None:
        overrides["n_points"] = args.n_points
    if args.epochs is not None:
        overrides["epochs_override"] = args.epochs
    if args.seed is not None:
        overrides["data_seed"] = args.seed
        overrides["split_seed"] = args.seed
        overrides["train_seed"] = args.seed
    if args.output_dir is not None:
        overrides["output_directory"] = args.output_dir
    if args.no_plots:
        overrides["generate_plots"] = False
    if args.verbose:
        overrides["verbose"] = True
    run_delta_e_benchmark(overrides)


if __name__ == "__main__":
    main()
