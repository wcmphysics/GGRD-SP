"""Configuration loader module for GGRD-SP.

Provides centralized YAML configuration loading, subject element resolution,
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
from schemas.subjects import get_subject_elements
from utility.config_io import (
    DEFAULT_EXPERIMENTS_DIR,
    backfill_stage_and_model_defaults,
    load_layered_raw_config,
    load_yaml,
    merge_subdict_defaults,
)


def _validate_single_subject_elements(
    subj_name: Any, subj_info: Any
) -> list[str]:
    """Validate and normalize the element symbol list for one subject."""
    if not isinstance(subj_info, dict) or "elements" not in subj_info:
        raise ValueError(
            f"Subject '{subj_name}' must be a dictionary with an 'elements' key."
        )
    elements = subj_info["elements"]
    if not isinstance(elements, (list, tuple)) or not elements:
        raise ValueError(
            f"Subject '{subj_name}' must have a non-empty list of elements, "
            f"got {elements!r}."
        )
    cleaned: list[str] = []
    for elem in elements:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(
                f"Subject '{subj_name}' contains invalid element {elem!r}; "
                "all elements must be non-empty strings."
            )
        cleaned.append(str(elem).strip())
    return cleaned


def load_subject_elements(
    config_or_path: dict[str, Any] | str | Path,
) -> dict[str, list[str]]:
    """Extract and validate subject element compositions."""
    raw_cfg = (
        load_yaml(config_or_path)
        if isinstance(config_or_path, (str, Path))
        else config_or_path
    )
    if not isinstance(raw_cfg, dict):
        raise ValueError(
            f"Expected dictionary or path, got {type(raw_cfg).__name__}."
        )
    if "subjects" not in raw_cfg:
        raise KeyError(
            "Configuration missing required 'subjects' section. "
            f"Available top-level keys: {sorted(raw_cfg.keys())}."
        )
    subjects = raw_cfg["subjects"]
    if not isinstance(subjects, dict) or not subjects:
        raise ValueError(
            "'subjects' must be a non-empty dictionary mapping subject names "
            "to element lists."
        )
    return {
        str(name): _validate_single_subject_elements(name, info)
        for name, info in subjects.items()
    }


def _parse_subject_element_list(subj_name: str, subj_val: Any) -> list[str]:
    """Validate and extract stripped element symbols for one subject."""
    if isinstance(subj_val, dict) and "elements" in subj_val:
        elems = subj_val["elements"]
    elif isinstance(subj_val, (list, tuple, set)):
        elems = subj_val
    else:
        raise ValueError(
            f"Subject '{subj_name}' has invalid element specification: "
            f"{subj_val!r}."
        )
    if not isinstance(elems, (list, tuple, set)) or not elems:
        raise ValueError(
            f"Subject '{subj_name}' must specify a non-empty list of elements, "
            f"got {elems!r}."
        )
    result: list[str] = []
    for elem in elems:
        if not isinstance(elem, str) or not elem.strip():
            raise ValueError(
                f"Subject '{subj_name}' contains invalid element {elem!r}."
            )
        result.append(str(elem).strip())
    return result


def extract_element_vocabulary(
    subject_elements: dict[str, Any],
) -> list[str]:
    """Dynamically extract the sorted unique element vocabulary from subjects.

    Parameters
    ----------
    subject_elements : dict[str, Any]
        Dictionary mapping subject names to element lists or subject
        definitions containing an 'elements' list.

    Returns
    -------
    list[str]
        Alphabetically sorted list of all unique element symbols.
    """
    if not subject_elements:
        raise ValueError("subject_elements dictionary must not be empty.")
    if "subjects" in subject_elements and isinstance(
        subject_elements["subjects"], dict
    ):
        subject_elements = load_subject_elements(subject_elements)

    vocab_set: set[str] = set()
    for subj_name, subj_val in subject_elements.items():
        vocab_set.update(_parse_subject_element_list(subj_name, subj_val))
    return sorted(vocab_set)


def _set_if_none(d: dict[str, Any], key: str, value: Any) -> None:
    """Set d[key] to value if key is not present or has a None value."""
    if d.get(key) is None:
        d[key] = value


DECLARATIVE_GLOBAL_INJECTIONS: list[tuple[str, str, str]] = [
    ("data_generation", "seed", "seed"),
    ("pairing", "source_tool", "source_tool"),
    ("pairing", "target_tool", "target_tool"),
    ("pairing", "subject", "subject"),
    ("standardization", "source_tool", "source_tool"),
    ("splitting", "source_tool", "source_tool"),
    ("splitting", "target_tool", "target_tool"),
    ("splitting", "seed", "seed"),
    ("noise_analysis", "seed", "seed"),
    ("gp_flux", "source_tool", "source_tool"),
    ("gp_flux", "target_tool", "target_tool"),
    ("gp_flux", "seed", "seed"),
    ("bayesian_opt", "seed", "seed"),
    ("denoise", "source_tool", "source_tool"),
    ("denoise", "target_tool", "target_tool"),
    ("denoise", "subject", "subject"),
    ("denoise", "apply_denoise", "apply_denoise"),
    ("dataset", "source_tool", "source_tool"),
    ("dataset", "target_tool", "target_tool"),
    ("dataset", "use_sliding_window", "use_sliding_window"),
    ("dataset", "unified_model", "unified_model"),
    ("prediction", "source_tool", "source_tool"),
    ("prediction", "target_tool", "target_tool"),
    ("quantification", "subject", "subject"),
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
    explicit_regions: list[str] | None,
    use_energy_input_channels: bool = False,
    global_seed: int | None = None,
) -> None:
    """Inject FiLM, Bayesian optimization, and training defaults."""
    training = resolved.setdefault("training", {})
    use_film = _resolve_use_film_flag(training)
    film = resolved.setdefault("film", {})
    if isinstance(film, dict):
        film["use_film"] = use_film
        if explicit_regions is not None:
            film.setdefault("num_regions", len(explicit_regions))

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
            if isinstance(cost, dict) and "film_l2_weight" in cost:
                train_cfg.setdefault("film_l2_weight", cost["film_l2_weight"])
            _set_if_none(train_cfg, "seed", global_seed)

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
    resolved: dict[str, Any], subject: str
) -> None:
    """Propagate subject and RSF table into denoise and metrics_report."""
    quant = resolved.setdefault("quantification", {})
    if not isinstance(quant, dict):
        return
    _set_if_none(quant, "subject", subject)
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
    subject: str,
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
    _inject_quantification_defaults(resolved, subject)


def _extract_data_gen_subject_elements(
    resolved: dict[str, Any],
) -> dict[str, list[str]]:
    """Resolve subject -> element lists from explicit config or SUBJECT_COMPOSITIONS."""
    data_gen = resolved.get("data_generation")
    if not isinstance(data_gen, dict):
        return {}
    raw_subjects = data_gen.get("subjects")
    if not isinstance(raw_subjects, dict) or not raw_subjects:
        return {}
    parsed: dict[str, list[str]] = {}
    for subj_name, subj_spec in raw_subjects.items():
        name = str(subj_name)
        if not isinstance(subj_spec, dict):
            raise ValueError(
                f"data_generation.subjects['{name}'] must be a dict, "
                f"got {type(subj_spec).__name__}: {subj_spec!r}."
            )
        if subj_spec.get("elements") is not None:
            parsed[name] = sorted(
                set(_parse_subject_element_list(name, subj_spec["elements"]))
            )
        else:
            parsed[name] = sorted(get_subject_elements(name))
    return parsed


def _inject_second_stage_film_settings(
    resolved: dict[str, Any],
    sec: dict[str, Any],
    prediction: Any,
    explicit_regions: list[str] | None,
) -> None:
    """Propagate FiLM flags, vocab, and num_regions into second_stage."""
    train_cfg = sec.setdefault("train_config", {})
    film_cfg = sec.setdefault("film", {})
    if not (isinstance(film_cfg, dict) and isinstance(train_cfg, dict)):
        return
    if explicit_regions is not None:
        film_cfg.setdefault("num_regions", len(explicit_regions))
    use_film = bool(train_cfg.get("use_film", True))
    film_cfg["use_film"] = use_film
    sec["use_film"] = use_film
    main_film = resolved.get("film", {})
    if isinstance(main_film, dict):
        for meta_key in ("subject_elements", "element_vocab"):
            if meta_key in main_film:
                film_cfg.setdefault(meta_key, copy.deepcopy(main_film[meta_key]))
    sec.setdefault("film_config", copy.deepcopy(film_cfg))
    if isinstance(prediction, dict):
        prediction.setdefault("film_config", copy.deepcopy(film_cfg))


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
        _set_if_none(splitting, "seed", context.get("seed"))

    prediction = sec.setdefault("prediction", {})
    if isinstance(prediction, dict):
        _set_if_none(prediction, "source_tool", context["source_tool"])
        _set_if_none(prediction, "target_tool", context["target_tool"])

    train_cfg = sec.setdefault("train_config", {})
    if isinstance(train_cfg, dict):
        _set_if_none(train_cfg, "seed", context.get("seed"))
    _inject_second_stage_film_settings(
        resolved, sec, prediction, context.get("explicit_regions")
    )


def _resolve_subjects_and_vocab(resolved: dict[str, Any]) -> None:
    """Populate subject elements and vocabulary in film config strictly."""
    film_sec = resolved.get("film")
    if isinstance(film_sec, dict) and film_sec.get("subject_elements") is not None:
        raw_subj_elems = film_sec["subject_elements"]
        if not isinstance(raw_subj_elems, dict) or not raw_subj_elems:
            raise ValueError(
                "film.subject_elements must be a non-empty dict mapping "
                f"subject names to element lists, got {raw_subj_elems!r}."
            )
        validated = {
            str(s): sorted(set(_parse_subject_element_list(str(s), e)))
            for s, e in raw_subj_elems.items()
        }
        film_sec["subject_elements"] = validated
        film_sec.setdefault(
            "element_vocab", extract_element_vocabulary(validated)
        )
        return

    if "subjects" in resolved and isinstance(resolved["subjects"], dict):
        subjects = load_subject_elements(resolved)
        dg_subjects = _extract_data_gen_subject_elements(resolved)
        if dg_subjects:
            subjects = {**subjects, **dg_subjects}
    else:
        subjects = _extract_data_gen_subject_elements(resolved)

    if subjects:
        target_film = resolved.setdefault("film", {})
        if isinstance(target_film, dict):
            target_film.setdefault("subject_elements", subjects)
            target_film.setdefault(
                "element_vocab", extract_element_vocabulary(subjects)
            )


def _inject_active_data_gen_subjects(resolved: dict[str, Any]) -> None:
    """Populate data_generation.subjects from top-level subjects catalog."""
    data_gen = resolved.get("data_generation")
    top_subjects = resolved.get("subjects")
    if not isinstance(data_gen, dict) or not isinstance(top_subjects, dict):
        return
    if isinstance(data_gen.get("subjects"), dict) and data_gen["subjects"]:
        return
    subj_recipes = data_gen.get("subject_recipes")
    active_names = (
        list(subj_recipes.keys())
        if isinstance(subj_recipes, dict) and subj_recipes
        else list(top_subjects.keys())
    )
    data_gen["subjects"] = {
        str(name): copy.deepcopy(top_subjects[name])
        for name in active_names
        if name in top_subjects
    }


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

    # Extract canonical global settings and optional explicit dataset regions.
    global_defaults = GlobalConfig()
    raw_global = resolved.get("global")
    global_cfg = raw_global if isinstance(raw_global, dict) else {}
    source_tool = str(global_cfg.get("source_tool", global_defaults.source_tool))
    target_tool = str(global_cfg.get("target_tool", global_defaults.target_tool))
    subject = str(global_cfg.get("subject", "all"))
    raw_dataset = resolved.get("dataset")
    explicit_regions = (
        list(raw_dataset["regions"])
        if isinstance(raw_dataset, dict)
        and isinstance(raw_dataset.get("regions"), list)
        else None
    )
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
    global_seed = global_cfg.get("seed", global_defaults.seed)
    context: dict[str, Any] = {
        "source_tool": source_tool,
        "target_tool": target_tool,
        "subject": subject,
        "explicit_regions": explicit_regions,
        "model_type": model_type,
        "use_sliding_window": use_sliding_window,
        "unified_model": unified_model,
        "apply_denoise": apply_denoise,
        "example_region": example_region,
        "seed": global_seed,
    }
    _inject_active_data_gen_subjects(resolved)
    _inject_declarative_defaults(resolved, context)
    _inject_preprocessing_and_denoise_settings(
        resolved,
        example_region,
    )
    # Populate subject elements and vocabulary before deep-copying film config.
    _resolve_subjects_and_vocab(resolved)
    _inject_model_and_training_settings(
        resolved,
        model_type,
        unified_model,
        explicit_regions,
        use_energy_input_channels,
        global_seed=global_seed,
    )
    _inject_evaluation_settings(resolved, subject)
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
