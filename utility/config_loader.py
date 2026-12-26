"""Configuration loader module for GGRD-SP.

Provides centralized YAML configuration loading, material element parsing,
and dynamic element vocabulary extraction.
"""

import copy
from pathlib import Path
from typing import Any

from schemas.common import GlobalConfig
from schemas.denoise import DenoiseConfig
from schemas.model_specs import (
    validate_effective_pipeline_capabilities,
)
from schemas.pipeline import PipelineConfig
from utility.config_io import (
    DEFAULT_EXPERIMENTS_DIR,
    backfill_stage_and_model_defaults,
    load_layered_raw_config,
    load_yaml,
    merge_subdict_defaults,
    parse_element_symbol,
)


def _validate_single_material_elements(
    mat_name: Any, mat_info: Any
) -> list[str]:
    """Validate and normalize the element symbol list for one material."""
    if not isinstance(mat_info, dict) or "elements" not in mat_info:
        raise ValueError(
            f"Material '{mat_name}' must be a dictionary with an 'elements' key."
        )
    elements = mat_info["elements"]
    if not isinstance(elements, (list, tuple)) or not elements:
        raise ValueError(
            f"Material '{mat_name}' must have a non-empty list of elements, "
            f"got {elements!r}."
        )
    cleaned: list[str] = []
    for elem in elements:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(
                f"Material '{mat_name}' contains invalid element {elem!r}; "
                "all elements must be non-empty strings."
            )
        cleaned.append(str(elem).strip())
    return cleaned


def load_material_elements(
    config_or_path: dict[str, Any] | str | Path,
) -> dict[str, list[str]]:
    """Extract and validate material element compositions."""
    raw_cfg = (
        load_yaml(config_or_path)
        if isinstance(config_or_path, (str, Path))
        else config_or_path
    )
    if not isinstance(raw_cfg, dict):
        raise ValueError(
            f"Expected dictionary or path, got {type(raw_cfg).__name__}."
        )
    if "materials" not in raw_cfg:
        raise KeyError(
            "Configuration missing required 'materials' section. "
            f"Available top-level keys: {sorted(raw_cfg.keys())}."
        )
    materials = raw_cfg["materials"]
    if not isinstance(materials, dict) or not materials:
        raise ValueError(
            "'materials' must be a non-empty dictionary mapping material names "
            "to element lists."
        )
    return {
        str(name): _validate_single_material_elements(name, info)
        for name, info in materials.items()
    }


def _parse_material_element_list(mat_name: str, mat_val: Any) -> list[str]:
    """Validate and extract stripped element symbols for one material."""
    if isinstance(mat_val, dict) and "elements" in mat_val:
        elems = mat_val["elements"]
    elif isinstance(mat_val, (list, tuple, set)):
        elems = mat_val
    else:
        raise ValueError(
            f"Material '{mat_name}' has invalid element specification: "
            f"{mat_val!r}."
        )
    result: list[str] = []
    for elem in elems:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(
                f"Material '{mat_name}' contains invalid element {elem!r}."
            )
        result.append(str(elem).strip())
    return result


def extract_element_vocabulary(
    material_elements: dict[str, Any],
) -> list[str]:
    """Dynamically extract the sorted unique element vocabulary from materials.

    Parameters
    ----------
    material_elements : dict[str, Any]
        Dictionary mapping material names to element lists or material
        definitions containing an 'elements' list.

    Returns
    -------
    list[str]
        Alphabetically sorted list of all unique element symbols.
    """
    if not material_elements:
        raise ValueError("material_elements dictionary must not be empty.")
    if "materials" in material_elements and isinstance(
        material_elements["materials"], dict
    ):
        material_elements = load_material_elements(material_elements)

    vocab_set: set[str] = set()
    for mat_name, mat_val in material_elements.items():
        vocab_set.update(_parse_material_element_list(mat_name, mat_val))
    return sorted(vocab_set)


def _set_if_none(d: dict[str, Any], key: str, value: Any) -> None:
    """Set d[key] to value if key is not present or has a None value."""
    if d.get(key) is None:
        d[key] = value


DECLARATIVE_GLOBAL_INJECTIONS: list[tuple[str, str, str]] = [
    ("pairing", "source_tool", "source_tool"),
    ("pairing", "target_tool", "target_tool"),
    ("pairing", "material", "material"),
    ("standardization", "source_tool", "source_tool"),
    ("splitting", "source_tool", "source_tool"),
    ("splitting", "target_tool", "target_tool"),
    ("gp_flux", "source_tool", "source_tool"),
    ("gp_flux", "target_tool", "target_tool"),
    ("denoise", "source_tool", "source_tool"),
    ("denoise", "target_tool", "target_tool"),
    ("denoise", "material", "material"),
    ("denoise", "apply_denoise", "apply_denoise"),
    ("dataset", "source_tool", "source_tool"),
    ("dataset", "target_tool", "target_tool"),
    ("dataset", "use_sliding_window", "use_sliding_window"),
    ("dataset", "regions", "regions"),
    ("dataset", "unified_model", "unified_model"),
    ("prediction", "source_tool", "source_tool"),
    ("prediction", "target_tool", "target_tool"),
    ("quantification", "material", "material"),
    ("visualization", "source_tool", "source_tool"),
    ("visualization", "target_tool", "target_tool"),
    ("visualization", "example_region", "example_region"),
    ("visualization", "use_sliding_window", "use_sliding_window"),
]


def _inject_declarative_defaults(
    resolved: dict[str, Any], context: dict[str, Any]
) -> None:
    """Inject global-to-stage defaults using the declarative mapping table."""
    for stage, target_key, ctx_key in DECLARATIVE_GLOBAL_INJECTIONS:
        if ctx_key in context:
            stage_sec = resolved.setdefault(stage, {})
            if isinstance(stage_sec, dict):
                _set_if_none(stage_sec, target_key, context[ctx_key])


def _inject_preprocessing_and_denoise_settings(
    resolved: dict[str, Any],
    example_region: str,
) -> None:
    """Inject noise analysis and noise plotting defaults."""
    noise_analysis = resolved.setdefault("noise_analysis", {})
    if isinstance(noise_analysis, dict):
        _set_if_none(noise_analysis, "regions", [example_region])

    denoise_cfg = resolved.setdefault("denoise", {})
    if isinstance(denoise_cfg, dict):
        _set_if_none(denoise_cfg, "regions", list(DenoiseConfig().regions))

    noise_plot = resolved.setdefault("noise_plot", {})
    if isinstance(noise_plot, dict):
        noise_plot.setdefault(
            "example",
            {
                "region": example_region,
            },
        )


def _resolve_use_film_flag(training: Any) -> bool:
    """Resolve effective use_film flag from train_config or training block."""
    if not isinstance(training, dict):
        return False
    train_cfg_raw = training.get("train_config", {})
    if isinstance(train_cfg_raw, dict) and "use_film" in train_cfg_raw:
        return bool(train_cfg_raw["use_film"])
    return bool(training.get("use_film", False))


def _inject_model_and_training_settings(
    resolved: dict[str, Any],
    model_type: str,
    unified_model: bool,
    regions: list[str],
    use_energy_input_channels: bool = False,
) -> None:
    """Inject FiLM, Bayesian optimization, and training defaults."""
    training = resolved.setdefault("training", {})
    use_film = _resolve_use_film_flag(training)
    film = resolved.setdefault("film", {})
    if isinstance(film, dict):
        film["use_film"] = use_film
        film.setdefault("num_regions", len(regions))

    resolved.setdefault("bayesian_opt", {})
    cost = resolved.get("cost", {})
    if isinstance(training, dict):
        training.setdefault("model_type", model_type)
        training.setdefault("unified_model", unified_model)
        training["use_film"] = use_film
        _set_if_none(
            training, "use_energy_input_channels", use_energy_input_channels
        )
        training.setdefault("film_config", copy.deepcopy(film))
        train_cfg = training.setdefault("train_config", {})
        if isinstance(train_cfg, dict):
            _set_if_none(
                train_cfg,
                "use_energy_input_channels",
                training["use_energy_input_channels"],
            )
            if isinstance(cost, dict) and "l2_weight" in cost:
                train_cfg.setdefault("l2_weight", cost["l2_weight"])

    prediction = resolved.setdefault("prediction", {})
    if isinstance(prediction, dict):
        prediction.setdefault("film_config", copy.deepcopy(film))
    _propagate_window_weight_mode(resolved)


def _propagate_window_weight_mode(resolved: dict[str, Any]) -> None:
    """Propagate model train_config.window_weight_mode to prediction sections."""
    training = resolved.get("training")
    train_cfg = (
        training.get("train_config") if isinstance(training, dict) else None
    )
    if isinstance(train_cfg, dict) and "window_weight_mode" in train_cfg:
        raw_mode = train_cfg["window_weight_mode"]
        mode = "uniform" if raw_mode is None else raw_mode
        pred = resolved.setdefault("prediction", {})
        if isinstance(pred, dict) and pred.get("window_weight_mode") is None:
            pred["window_weight_mode"] = mode
    else:
        mode = None

    second_stage = resolved.get("second_stage")
    if isinstance(second_stage, dict):
        sec_train = second_stage.get("training")
        sec_train_cfg = (
            sec_train.get("train_config") if isinstance(sec_train, dict) else None
        )
        sec_raw = (
            sec_train_cfg.get("window_weight_mode")
            if isinstance(sec_train_cfg, dict)
            else None
        )
        sec_mode = sec_raw if sec_raw is not None else mode
        sec_pred = second_stage.get("prediction")
        if (
            sec_mode is not None
            and isinstance(sec_pred, dict)
            and sec_pred.get("window_weight_mode") is None
        ):
            sec_pred["window_weight_mode"] = sec_mode


def _inject_quant_into_downstream_sections(
    resolved: dict[str, Any],
    quant: dict[str, Any],
    rsf_tbl: Any,
) -> None:
    """Propagate quantification and RSF table into downstream sections."""
    if rsf_tbl:
        norm_cfg = resolved.setdefault("normalization", {})
        if isinstance(norm_cfg, dict) and norm_cfg.get("rsf_table") is None:
            norm_cfg["rsf_table"] = copy.deepcopy(rsf_tbl)
    viz_cfg = resolved.setdefault("visualization", {})
    if isinstance(viz_cfg, dict):
        merge_subdict_defaults(
            viz_cfg, "quantification_config", copy.deepcopy(quant)
        )
    sec = resolved.get("second_stage")
    if isinstance(sec, dict):
        sec_metrics = sec.setdefault("metrics_report", {})
        if isinstance(sec_metrics, dict):
            merge_subdict_defaults(
                sec_metrics, "quantification_config", copy.deepcopy(quant)
            )
        merge_subdict_defaults(sec, "quantification", copy.deepcopy(quant))


def _inject_quantification_defaults(
    resolved: dict[str, Any], material: str
) -> None:
    """Propagate material and RSF table into denoise and metrics_report."""
    quant = resolved.setdefault("quantification", {})
    if not isinstance(quant, dict):
        return
    _set_if_none(quant, "material", material)
    rsf_tbl = quant.get("rsf_table")
    denoise_cfg = resolved.get("denoise", {})
    if rsf_tbl and isinstance(denoise_cfg, dict):
        if denoise_cfg.get("rsf_table") is None:
            denoise_cfg["rsf_table"] = copy.deepcopy(rsf_tbl)
        if denoise_cfg.get("quantification") is None:
            denoise_cfg["quantification"] = copy.deepcopy(quant)
    metrics_rep = resolved.get("metrics_report", {})
    if isinstance(metrics_rep, dict):
        merge_subdict_defaults(
            metrics_rep, "quantification_config", copy.deepcopy(quant)
        )
    _inject_quant_into_downstream_sections(resolved, quant, rsf_tbl)


def _inject_metrics_defaults(
    metrics_rep: dict[str, Any], norm_by_max: bool
) -> None:
    """Populate normalized_by_target_max and default MSE metric key."""
    metrics_rep.setdefault("normalized_by_target_max", norm_by_max)
    mse_metric = "MSE_normalized_by_target" if norm_by_max else "MSE"
    existing_metrics = list(
        metrics_rep.get(
            "metrics",
            [
                "peak_error_percentage",
                "chebyshev_error_peak_normalized_percentage",
            ],
        )
    )
    if mse_metric not in existing_metrics and "MSE" not in existing_metrics:
        existing_metrics = [mse_metric, *existing_metrics]
    metrics_rep["metrics"] = existing_metrics


def _inject_evaluation_settings(
    resolved: dict[str, Any],
    material: str,
) -> None:
    """Inject metrics, quantification, and visualization config defaults."""
    cost = resolved.get("cost", {})
    raw_norm_by_max = (
        cost.get("normalized_by_target_max", True)
        if isinstance(cost, dict)
        else True
    )
    norm_by_max = True if raw_norm_by_max is None else bool(raw_norm_by_max)
    metrics_rep = resolved.setdefault("metrics_report", {})
    if isinstance(metrics_rep, dict):
        _inject_metrics_defaults(metrics_rep, norm_by_max)
    sec = resolved.setdefault("second_stage", {})
    if isinstance(sec, dict):
        sec_cost = sec.get("cost", {})
        raw_sec_norm = (
            sec_cost.get("normalized_by_target_max", norm_by_max)
            if isinstance(sec_cost, dict)
            else norm_by_max
        )
        sec_norm = norm_by_max if raw_sec_norm is None else bool(raw_sec_norm)
        sec_metrics = sec.setdefault("metrics_report", {})
        if isinstance(sec_metrics, dict):
            _inject_metrics_defaults(sec_metrics, sec_norm)

    noise_plot = resolved.setdefault("noise_plot", {})
    vis = resolved.setdefault("visualization", {})
    if isinstance(vis, dict) and vis.get("noise_plot_config") is None:
        vis["noise_plot_config"] = copy.deepcopy(noise_plot)
    _inject_quantification_defaults(resolved, material)


def _extract_data_gen_material_elements(
    resolved: dict[str, Any],
) -> dict[str, list[str]]:
    """Derive material -> element lists from data_generation.materials."""
    data_gen = resolved.get("data_generation")
    if not isinstance(data_gen, dict):
        return {}
    raw_mats = data_gen.get("materials")
    if not isinstance(raw_mats, dict):
        return {}
    parsed: dict[str, list[str]] = {}
    for mat_name, mat_spec in raw_mats.items():
        if isinstance(mat_spec, dict) and isinstance(mat_spec.get("regions"), list):
            elems = sorted({parse_element_symbol(r) for r in mat_spec["regions"]})
            if elems:
                parsed[str(mat_name)] = elems
    return parsed


def _inject_second_stage_settings(
    resolved: dict[str, Any], context: dict[str, Any]
) -> None:
    """Inject global tool, region, and layout defaults into second_stage."""
    sec = resolved.get("second_stage")
    if not isinstance(sec, dict):
        return
    _set_if_none(sec, "unified_model", context["unified_model"])

    splitting = sec.setdefault("splitting", {})
    if isinstance(splitting, dict):
        _set_if_none(splitting, "source_tool", context["source_tool"])
        _set_if_none(splitting, "target_tool", context["target_tool"])

    prediction = sec.setdefault("prediction", {})
    if isinstance(prediction, dict):
        _set_if_none(prediction, "source_tool", context["source_tool"])
        _set_if_none(prediction, "target_tool", context["target_tool"])

    train_cfg = sec.setdefault("train_config", {})
    film_cfg = sec.setdefault("film", {})
    if isinstance(film_cfg, dict) and isinstance(train_cfg, dict):
        film_cfg.setdefault("num_regions", len(context["regions"]))
        use_film = bool(train_cfg.get("use_film", True))
        film_cfg["use_film"] = use_film
        sec["use_film"] = use_film
        main_film = resolved.get("film", {})
        if isinstance(main_film, dict):
            for meta_key in ("material_elements", "element_vocab"):
                if meta_key in main_film:
                    film_cfg.setdefault(
                        meta_key, copy.deepcopy(main_film[meta_key])
                    )
        sec.setdefault("film_config", copy.deepcopy(film_cfg))
        if isinstance(prediction, dict):
            prediction.setdefault("film_config", copy.deepcopy(film_cfg))


def _resolve_materials_and_vocab(resolved: dict[str, Any]) -> None:
    """Populate material elements and vocabulary in film config if present."""
    if "materials" in resolved and isinstance(resolved["materials"], dict):
        materials = load_material_elements(resolved)
    else:
        materials = _extract_data_gen_material_elements(resolved)

    if materials:
        film_sec = resolved.setdefault("film", {})
        if isinstance(film_sec, dict):
            film_sec.setdefault("material_elements", materials)
            film_sec.setdefault(
                "element_vocab", extract_element_vocabulary(materials)
            )


def _active_recipes_for_material(
    mat_recipes: dict[str, Any], material: str
) -> list[str]:
    """Return recipe names with positive measurement counts for material."""
    filter_all = material.lower() == "all"
    names: list[str] = []
    for mat_name, rcp_map in mat_recipes.items():
        if not filter_all and str(mat_name) != material:
            continue
        if not isinstance(rcp_map, dict):
            continue
        for rcp_name, tool_counts in rcp_map.items():
            if isinstance(tool_counts, dict) and sum(tool_counts.values()) > 0:
                names.append(str(rcp_name))
    return names


def _extract_active_recipe_regions(
    data_gen: dict[str, Any], material: str = "all"
) -> list[str]:
    """Collect ordered unique regions across active configured recipes."""
    recipes = data_gen.get("recipes")
    if not isinstance(recipes, dict):
        return []

    mat_recipes = data_gen.get("material_recipes")
    active_recipe_names = (
        _active_recipes_for_material(mat_recipes, material)
        if isinstance(mat_recipes, dict)
        else list(recipes.keys())
    )

    ordered_regions: list[str] = []
    seen: set[str] = set()
    for rcp_name in active_recipe_names:
        rcp_spec = recipes.get(rcp_name)
        if isinstance(rcp_spec, dict):
            for reg in rcp_spec:
                if reg not in seen:
                    seen.add(reg)
                    ordered_regions.append(str(reg))
    return ordered_regions


def _resolve_material_and_regions(
    resolved: dict[str, Any], global_cfg: dict[str, Any]
) -> tuple[str, list[str]]:
    """Determine global material filter and active regions for pipeline."""
    data_gen = resolved.setdefault("data_generation", {})
    material = str(global_cfg.get("material", "all"))
    if isinstance(data_gen, dict):
        regions = _extract_active_recipe_regions(data_gen, material=material)
        if not regions:
            regions = ["Al2p", "Ti2p", "O1s", "C1s", "Cl2p"]
    else:
        regions = ["Al2p", "Ti2p", "O1s", "C1s", "Cl2p"]
    return material, regions


def resolve_pipeline_config(
    config: dict[str, Any],
    config_dir: str | Path | None = None,
    *,
    stage_configs_merged: bool = False,
) -> dict[str, Any]:
    """Resolve and inject cross-section configuration defaults."""
    # Backfill stage and dedicated model YAML defaults when called standalone.
    resolved = copy.deepcopy(config)
    if not stage_configs_merged:
        backfill_stage_and_model_defaults(resolved, config_dir)

    # Extract canonical global settings and active recipe regions.
    global_defaults = GlobalConfig()
    raw_global = resolved.get("global")
    global_cfg = raw_global if isinstance(raw_global, dict) else {}
    source_tool = str(global_cfg.get("source_tool", global_defaults.source_tool))
    target_tool = str(global_cfg.get("target_tool", global_defaults.target_tool))
    material, regions = _resolve_material_and_regions(resolved, global_cfg)
    model_type = str(
        global_cfg.get("model_type", global_defaults.model_type)
    ).lower()
    use_sliding_window = bool(
        global_cfg.get("use_sliding_window", global_defaults.use_sliding_window)
    )
    use_energy_input_channels = bool(
        global_cfg.get(
            "use_energy_input_channels",
            global_defaults.use_energy_input_channels,
        )
    )

    # Validate global, dataset, training, and regional capability overrides.
    raw_dataset = resolved.get("dataset")
    raw_training = resolved.get("training")
    validate_effective_pipeline_capabilities(
        model_type,
        global_use_sliding_window=use_sliding_window,
        global_use_energy_input_channels=use_energy_input_channels,
        dataset_sec=raw_dataset if isinstance(raw_dataset, dict) else None,
        training_sec=raw_training if isinstance(raw_training, dict) else None,
    )

    # Propagate resolved global context into all downstream stage sections.
    unified_model = bool(
        global_cfg.get("unified_model", global_defaults.unified_model)
    )
    apply_denoise = bool(
        global_cfg.get("apply_denoise", global_defaults.apply_denoise)
    )
    example_region = str(
        global_cfg.get("example_region", global_defaults.example_region)
    )
    context: dict[str, Any] = {
        "source_tool": source_tool,
        "target_tool": target_tool,
        "material": material,
        "regions": regions,
        "model_type": model_type,
        "use_sliding_window": use_sliding_window,
        "unified_model": unified_model,
        "apply_denoise": apply_denoise,
        "example_region": example_region,
    }
    _inject_declarative_defaults(resolved, context)
    _inject_preprocessing_and_denoise_settings(
        resolved,
        example_region,
    )
    # Populate material elements and vocabulary before deep-copying film config.
    _resolve_materials_and_vocab(resolved)
    _inject_model_and_training_settings(
        resolved,
        model_type,
        unified_model,
        regions,
        use_energy_input_channels,
    )
    _inject_evaluation_settings(resolved, material)
    _inject_second_stage_settings(resolved, context)

    return resolved


def list_available_experiments(
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
) -> list[str]:
    """Return sorted experiment names (YAML stems) in experiments_dir."""
    exp_path = Path(experiments_dir)
    if not exp_path.is_dir():
        return []
    return sorted(p.stem for p in exp_path.glob("*.yaml") if p.is_file())


def _extract_cli_experiment_arg(cli_args: list[str] | None) -> str | None:
    """Extract value passed to --experiment in CLI args, or None."""
    if not cli_args:
        return None
    selected: str | None = None
    for idx, arg in enumerate(cli_args):
        if arg.startswith("--experiment="):
            selected = arg.split("=", 1)[1].strip()
            if not selected:
                raise ValueError(
                    "--experiment requires a non-empty experiment name or path."
                )
        elif arg == "--experiment":
            if idx + 1 >= len(cli_args) or cli_args[idx + 1].startswith("-"):
                raise ValueError(
                    "--experiment requires an experiment name or YAML path."
                )
            selected = cli_args[idx + 1].strip()
    return selected


def resolve_experiment_path(
    default_path: str | Path = "experiments/pmg_pmg_e.yaml",
    cli_args: list[str] | None = None,
    *,
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
) -> Path:
    """Resolve active experiment YAML path from CLI --experiment or default."""
    selected = _extract_cli_experiment_arg(cli_args)
    if not selected:
        return Path(default_path)

    exp_dir = Path(experiments_dir)
    candidates = [
        Path(selected),
        exp_dir / selected,
        exp_dir / f"{selected}.yaml",
    ]
    resolved = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        avail = list_available_experiments(exp_dir)
        raise FileNotFoundError(
            f"Experiment config '{selected}' not found. "
            f"Available experiments in '{exp_dir}': {avail}."
        )
    return resolved


def load_config(
    file_path: str | Path = "config/config.yaml",
    *,
    base_dir: str | Path | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Load, validate, and resolve pipeline configuration.

    Parameters
    ----------
    file_path : str | Path, optional
        Path to experiment or base configuration YAML (default:
        'config/config.yaml').
    base_dir : str | Path | None, optional
        Optional directory containing base defaults when loading an overlay.
    validate : bool, optional
        Whether to validate configuration using Pydantic schema
        (default: True).

    Returns
    -------
    dict[str, Any]
        Fully resolved top-level pipeline configuration dictionary.
    """
    raw, effective_dir = load_layered_raw_config(file_path, base_dir=base_dir)
    if validate:
        validated = PipelineConfig.model_validate(raw)
        raw = validated.to_dict()
    return resolve_pipeline_config(
        raw, config_dir=effective_dir, stage_configs_merged=True
    )
