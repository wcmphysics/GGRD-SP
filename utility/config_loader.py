"""Configuration loader module for GGRD-SP.

Provides centralized YAML configuration loading, material element parsing,
and dynamic element vocabulary extraction.
"""

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(file_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file.

    Parameters
    ----------
    file_path : str | Path
        Path to the YAML configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed dictionary from the YAML file.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If the YAML content is empty or does not parse into a dictionary.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: '{os.path.abspath(path)}'. "
            "Please ensure the file exists."
        )

    try:
        with open(path, "r", encoding="utf-8") as f:
            content = yaml.safe_load(f)
    except Exception as exc:
        raise ValueError(
            f"Failed to parse YAML configuration file '{path}': {exc}"
        ) from exc

    if not isinstance(content, dict):
        raise ValueError(
            f"Configuration file '{path}' must parse to a dictionary, "
            f"got {type(content).__name__}."
        )

    return content


MODEL_CONFIG_MAP: dict[str, str] = {
    "resnet": "resnet.yaml",
    "unet": "unet.yaml",
    "aspp": "aspp.yaml",
    "inception_time": "inception_time.yaml",
    "tcn": "tcn.yaml",
    "fpn": "fpn.yaml",
    "aspp_with_transformer": "aspp_with_transformer.yaml",
    "1homo": "1homo.yaml",
}

NO_SLIDING_WINDOW_MODEL_TYPES: frozenset[str] = frozenset(
    {"inception_time", "tcn", "fpn", "aspp_with_transformer", "1homo"}
)
NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES: frozenset[str] = frozenset(
    {"inception_time", "tcn", "fpn", "1homo"}
)


DEFAULT_CONFIG_DIR: Path = Path("config")
DEFAULT_BASE_CONFIG_DIR: Path = Path("config/base")

_REPLACE_DICT_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("pairing", "material_time_threshold_hours"),
        ("splitting", "material_splits"),
        ("splitting", "direct_assignment"),
        ("splitting", "code_name_assignment"),
        ("data_generation", "material_recipes"),
    }
)


def _merge_subdict_defaults(
    container: dict[str, Any],
    key: str,
    source_subdict: dict[str, Any] | None,
) -> None:
    """Merge missing keys from source_subdict into container[key]."""
    if not isinstance(source_subdict, dict):
        return
    dest = container.setdefault(key, {})
    if isinstance(dest, dict):
        for k, v in source_subdict.items():
            dest.setdefault(k, v)


def _deep_merge_override(
    base: dict[str, Any],
    override: dict[str, Any],
    path: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Recursively merge override onto base, replacing lists and map sections."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        next_path = (*path, str(key))
        if (
            isinstance(val, dict)
            and isinstance(merged.get(key), dict)
            and next_path not in _REPLACE_DICT_PATHS
        ):
            merged[key] = _deep_merge_override(merged[key], val, next_path)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _resolve_candidate_file(
    file_name: str, config_dir: str | Path | None = None
) -> Path | None:
    """Find first existing file across config_dir and DEFAULT_BASE_CONFIG_DIR."""
    candidates: list[Path] = []
    if config_dir is not None:
        cfg_path = Path(config_dir)
        candidates.append(cfg_path / file_name)
        if (cfg_path / "base").is_dir():
            candidates.append(cfg_path / "base" / file_name)
    candidates.append(DEFAULT_BASE_CONFIG_DIR / file_name)
    candidates.append(DEFAULT_CONFIG_DIR / file_name)
    return next((p for p in candidates if p.is_file()), None)


def merge_stage_configs(
    raw_config: dict[str, Any],
    config_dir: str | Path | None = None,
) -> None:
    """Merge stage configurations (data_generation, gp_flux, denoise)
    into raw config.
    """
    stage_files = {
        "data_generation": "data_generation.yaml",
        "gp_flux": "gp_flux.yaml",
        "denoise": "denoise.yaml",
    }
    for section_key, file_name in stage_files.items():
        stage_path = _resolve_candidate_file(file_name, config_dir)
        if stage_path is None:
            continue
        stage_raw = load_yaml(stage_path)
        if isinstance(stage_raw, dict):
            # Option B format: outer key matches section_key
            content = stage_raw.get(section_key, stage_raw)
            _merge_subdict_defaults(raw_config, section_key, content)


def merge_dedicated_model_config(
    raw_config: dict[str, Any],
    config_dir: str | Path | None = None,
    *,
    override: bool = False,
) -> None:
    """Merge dedicated per-model YAML configuration defaults into raw config."""
    global_cfg = raw_config.get("global", {})
    if not isinstance(global_cfg, dict):
        return
    model_type = str(global_cfg.get("model_type", "resnet")).lower()
    config_file_name = MODEL_CONFIG_MAP.get(model_type)
    if not config_file_name:
        return

    model_path = _resolve_candidate_file(config_file_name, config_dir)
    if model_path is None:
        return

    model_raw = load_yaml(model_path)
    if not isinstance(model_raw, dict):
        return

    def _apply_subdict(container: dict[str, Any], key: str, sub: Any) -> None:
        if not isinstance(sub, dict):
            return
        if override:
            existing = container.get(key)
            if isinstance(existing, dict):
                container[key] = _deep_merge_override(existing, sub)
            else:
                container[key] = copy.deepcopy(sub)
        else:
            _merge_subdict_defaults(container, key, sub)

    # Merge model-specific training, Bayesian opt, and FiLM settings.
    training = raw_config.setdefault("training", {})
    if isinstance(training, dict):
        _apply_subdict(training, "train_config", model_raw.get("train_config"))
        _apply_subdict(training, "region_configs", model_raw.get("region_configs"))

    model_bo = model_raw.get("bayesian_opt")
    if override and isinstance(model_bo, dict):
        existing_bo = raw_config.get("bayesian_opt")
        if isinstance(existing_bo, dict):
            raw_config["bayesian_opt"] = _deep_merge_override(existing_bo, model_bo)
        else:
            raw_config["bayesian_opt"] = copy.deepcopy(model_bo)
    else:
        _merge_subdict_defaults(raw_config, "bayesian_opt", model_bo)
        if isinstance(model_bo, dict) and isinstance(
            raw_config.get("bayesian_opt"), dict
        ):
            _merge_subdict_defaults(
                raw_config["bayesian_opt"],
                "search_space",
                model_bo.get("search_space"),
            )

    # Merge model film defaults (overriding base/config.yaml when override=True).
    _apply_subdict(raw_config, "film", model_raw.get("film"))
    base_yaml_path = _resolve_candidate_file("config.yaml", config_dir)
    if base_yaml_path is not None:
        base_cfg = load_yaml(base_yaml_path)
        _merge_subdict_defaults(raw_config, "film", base_cfg.get("film"))


def load_material_elements(
    config_or_path: dict[str, Any] | str | Path,
) -> dict[str, list[str]]:
    """Extract and validate material element compositions.

    Parameters
    ----------
    config_or_path : dict[str, Any] | str | Path
        Either an already loaded configuration dictionary or a file path to
        a YAML configuration file containing a 'materials' section.

    Returns
    -------
    dict[str, list[str]]
        Dictionary mapping material names to lists of element symbols.

    Raises
    ------
    KeyError
        If 'materials' section is missing.
    ValueError
        If materials is not a dictionary or any material has invalid elements.
    """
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

    validated: dict[str, list[str]] = {}
    for mat_name, mat_info in materials.items():
        if not isinstance(mat_info, dict) or "elements" not in mat_info:
            raise ValueError(
                f"Material '{mat_name}' must be a dictionary with an 'elements' "
                "key."
            )
        elements = mat_info["elements"]
        if not isinstance(elements, (list, tuple)) or not elements:
            raise ValueError(
                f"Material '{mat_name}' must have a non-empty list of elements, "
                f"got {elements!r}."
            )
        for elem in elements:
            if not isinstance(elem, str) or not elem.strip():
                raise ValueError(
                    f"Material '{mat_name}' contains invalid element {elem!r}; "
                    "all elements must be non-empty strings."
                )
        validated[str(mat_name)] = [str(elem).strip() for elem in elements]

    return validated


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

    if "materials" in material_elements and isinstance(material_elements["materials"], dict):
        material_elements = load_material_elements(material_elements)

    vocab_set: set[str] = set()
    for mat_name, mat_val in material_elements.items():
        if isinstance(mat_val, dict) and "elements" in mat_val:
            elems = mat_val["elements"]
        elif isinstance(mat_val, (list, tuple, set)):
            elems = mat_val
        else:
            raise ValueError(
                f"Material '{mat_name}' has invalid element specification: {mat_val!r}."
            )
        for elem in elems:
            if not isinstance(elem, str) or not elem.strip():
                raise ValueError(
                    f"Material '{mat_name}' contains invalid element {elem!r}."
                )
            vocab_set.add(str(elem).strip())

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
        from utility.config_schema import DenoiseConfig

        _set_if_none(denoise_cfg, "regions", list(DenoiseConfig().regions))

    noise_plot = resolved.setdefault("noise_plot", {})
    if isinstance(noise_plot, dict):
        noise_plot.setdefault(
            "example",
            {
                "region": example_region,
            },
        )


def _inject_model_and_training_settings(
    resolved: dict[str, Any],
    model_type: str,
    unified_model: bool,
    regions: list[str],
    use_energy_input_channels: bool = False,
) -> None:
    """Inject FiLM, Bayesian optimization, and training defaults."""
    training = resolved.setdefault("training", {})
    train_cfg_raw = (
        training.get("train_config", {}) if isinstance(training, dict) else {}
    )
    use_film = bool(
        train_cfg_raw.get("use_film")
        if isinstance(train_cfg_raw, dict) and "use_film" in train_cfg_raw
        else (
            training.get("use_film", False)
            if isinstance(training, dict)
            else False
        )
    )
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
        training.setdefault("film_config", film)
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
        prediction.setdefault("film_config", film)


def _inject_evaluation_settings(
    resolved: dict[str, Any],
    material: str,
) -> None:
    """Inject metrics, quantification, and visualization configuration defaults."""
    cost = resolved.get("cost", {})
    norm_by_max = (
        cost.get("normalized_by_target_max", True)
        if isinstance(cost, dict)
        else True
    )
    metrics_rep = resolved.setdefault("metrics_report", {})
    if isinstance(metrics_rep, dict):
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

    noise_plot = resolved.setdefault("noise_plot", {})
    vis = resolved.setdefault("visualization", {})
    if isinstance(vis, dict) and vis.get("noise_plot_config") is None:
        vis["noise_plot_config"] = noise_plot

    quant = resolved.setdefault("quantification", {})
    denoise_cfg = resolved.get("denoise", {})
    if isinstance(quant, dict):
        _set_if_none(quant, "material", material)
        rsf_tbl = quant.get("rsf_table")
        if rsf_tbl and isinstance(denoise_cfg, dict):
            if denoise_cfg.get("rsf_table") is None:
                denoise_cfg["rsf_table"] = rsf_tbl
            if denoise_cfg.get("quantification") is None:
                denoise_cfg["quantification"] = copy.deepcopy(quant)
        if isinstance(metrics_rep, dict):
            _merge_subdict_defaults(metrics_rep, "quantification_config", quant)


def _parse_element_symbol(region_name: str) -> str:
    """Extract leading chemical element symbol from a region name."""
    s = str(region_name).strip()
    if len(s) >= 2 and s[0].isupper() and s[1].islower():
        return s[:2]
    if s and s[0].isupper():
        return s[0]
    return s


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
            elems = sorted({_parse_element_symbol(r) for r in mat_spec["regions"]})
            if elems:
                parsed[str(mat_name)] = elems
    return parsed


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
) -> dict[str, Any]:
    """Resolve and inject cross-section configuration defaults.

    Extracts materials and element vocabulary and propagates global defaults
    (tools, sliding window settings, regions, FiLM config) into individual stage
    configuration dictionaries without mutating explicit overrides.

    Parameters
    ----------
    config : dict[str, Any]
        Raw configuration dictionary loaded from YAML.
    config_dir : str | Path | None, optional
        Directory containing configuration files.

    Returns
    -------
    dict[str, Any]
        Resolved configuration dictionary with fully populated stage configs.
    """
    resolved = copy.deepcopy(config)
    if not resolved.pop("_stage_configs_merged", False):
        merge_stage_configs(resolved, config_dir)
        merge_dedicated_model_config(resolved, config_dir)

    from utility.config_schema import GlobalConfig

    global_defaults = GlobalConfig()
    global_cfg = resolved.get("global", {})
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

    if use_sliding_window and model_type in NO_SLIDING_WINDOW_MODEL_TYPES:
        raise ValueError(
            f"Sliding window mode (use_sliding_window=True) is not supported "
            f"for model_type={model_type!r}. Multi-field-of-view architectures "
            "process full regional spectra directly. "
            "Please set 'global.use_sliding_window: false'."
        )

    training_sec = resolved.get("training", {})
    train_subcfg = (
        training_sec.get("train_config", {})
        if isinstance(training_sec, dict)
        else {}
    )
    effective_energy_ch = (
        use_energy_input_channels
        or bool(
            isinstance(training_sec, dict)
            and training_sec.get("use_energy_input_channels")
        )
        or bool(
            isinstance(train_subcfg, dict)
            and train_subcfg.get("use_energy_input_channels")
        )
    )
    if (
        effective_energy_ch
        and model_type in NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES
    ):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for model_type={model_type!r}. "
            "Expected use_energy_input_channels=False."
        )

    context = {
        "source_tool": source_tool,
        "target_tool": target_tool,
        "material": material,
        "regions": regions,
        "model_type": model_type,
        "use_sliding_window": use_sliding_window,
        "unified_model": bool(
            global_cfg.get("unified_model", global_defaults.unified_model)
        ),
        "apply_denoise": bool(
            global_cfg.get("apply_denoise", global_defaults.apply_denoise)
        ),
        "example_region": str(
            global_cfg.get("example_region", global_defaults.example_region)
        ),
    }
    _inject_declarative_defaults(resolved, context)
    _inject_preprocessing_and_denoise_settings(
        resolved,
        context["example_region"],
    )
    _inject_model_and_training_settings(
        resolved,
        model_type,
        context["unified_model"],
        regions,
        use_energy_input_channels,
    )
    _inject_evaluation_settings(resolved, material)
    _resolve_materials_and_vocab(resolved)

    return resolved


def _filter_catalog_section(
    catalog: Any,
    active_keys: set[str],
    section_name: str,
) -> dict[str, Any] | None:
    """Validate active_keys exist in catalog and return filtered copy."""
    if not isinstance(catalog, dict):
        return None
    missing = sorted(active_keys - set(catalog.keys()))
    if missing:
        raise ValueError(
            f"Unknown {section_name}(s) in data_generation.material_recipes: "
            f"{missing}. Available: {sorted(catalog.keys())}."
        )
    return {k: v for k, v in catalog.items() if k in active_keys}


def _scope_active_data_generation_catalog(
    raw_config: dict[str, Any],
    overlay_raw: dict[str, Any],
) -> None:
    """Filter data_generation materials and recipes to active selections."""
    data_gen = raw_config.get("data_generation")
    if not isinstance(data_gen, dict):
        return
    mat_recipes = data_gen.get("material_recipes")
    if not isinstance(mat_recipes, dict) or not mat_recipes:
        return

    # Collect active material and recipe names from material_recipes.
    active_mats = set(mat_recipes.keys())
    active_recipes = {
        rcp
        for rcp_map in mat_recipes.values()
        if isinstance(rcp_map, dict)
        for rcp in rcp_map.keys()
    }

    overlay_dg = overlay_raw.get("data_generation")
    if isinstance(overlay_dg, dict):
        active_mats.update((overlay_dg.get("materials") or {}).keys())
        active_recipes.update((overlay_dg.get("recipes") or {}).keys())

    filtered_mats = _filter_catalog_section(
        data_gen.get("materials"), active_mats, "material"
    )
    if filtered_mats is not None:
        data_gen["materials"] = filtered_mats

    filtered_recipes = _filter_catalog_section(
        data_gen.get("recipes"), active_recipes, "recipe"
    )
    if filtered_recipes is not None:
        data_gen["recipes"] = filtered_recipes


def list_available_experiments(
    config_dir: str | Path = DEFAULT_CONFIG_DIR,
) -> list[str]:
    """Return sorted experiment names (YAML stems) in config_dir."""
    cfg_path = Path(config_dir)
    if not cfg_path.is_dir():
        return []
    return sorted(p.stem for p in cfg_path.glob("*.yaml") if p.is_file())


def resolve_experiment_path(
    default_path: str | Path = "config/pmg_pmg_e.yaml",
    cli_args: list[str] | None = None,
    *,
    config_dir: str | Path = DEFAULT_CONFIG_DIR,
) -> Path:
    """Resolve active experiment YAML path from CLI --experiment or default."""
    args = list(cli_args) if cli_args is not None else []
    selected: str | None = None
    for idx, arg in enumerate(args):
        if arg.startswith("--experiment="):
            selected = arg.split("=", 1)[1].strip()
            if not selected:
                raise ValueError(
                    "--experiment requires a non-empty experiment name or path."
                )
        elif arg == "--experiment":
            if idx + 1 >= len(args) or args[idx + 1].startswith("-"):
                raise ValueError(
                    "--experiment requires an experiment name or YAML path."
                )
            selected = args[idx + 1].strip()

    if not selected:
        return Path(default_path)

    cfg_dir = Path(config_dir)
    candidates = [
        Path(selected),
        cfg_dir / selected,
        cfg_dir / f"{selected}.yaml",
    ]
    resolved = next((p for p in candidates if p.is_file()), None)
    if resolved is None:
        avail = list_available_experiments(cfg_dir)
        raise FileNotFoundError(
            f"Experiment config '{selected}' not found. "
            f"Available experiments in '{cfg_dir}': {avail}."
        )
    return resolved


def _load_layered_raw_config(
    file_path: str | Path,
    base_dir: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Load base + model defaults + optional experiment overlay into raw dict."""
    target_path = Path(file_path)
    raw_target = load_yaml(target_path)

    sibling_base = target_path.parent / "base"
    resolved_base_dir: Path | None = (
        Path(base_dir)
        if base_dir is not None
        else (sibling_base if (sibling_base / "config.yaml").is_file() else None)
    )

    if resolved_base_dir is not None:
        base_config_path = resolved_base_dir / "config.yaml"
        if base_config_path.resolve() != target_path.resolve():
            # Compose: base config -> base stage files -> model YAML -> overlay.
            merged = load_yaml(base_config_path)
            merge_stage_configs(merged, resolved_base_dir)
            overlay_global = raw_target.get("global")
            if isinstance(overlay_global, dict) and "model_type" in overlay_global:
                merged.setdefault("global", {})["model_type"] = overlay_global[
                    "model_type"
                ]
            merge_dedicated_model_config(
                merged, resolved_base_dir, override=True
            )
            merged = _deep_merge_override(merged, raw_target)
            _scope_active_data_generation_catalog(merged, raw_target)
            return merged, resolved_base_dir

    effective_dir = target_path.parent
    merge_stage_configs(raw_target, effective_dir)
    merge_dedicated_model_config(raw_target, effective_dir)
    _scope_active_data_generation_catalog(raw_target, {})
    return raw_target, effective_dir


def load_config(
    file_path: str | Path = "config/base/config.yaml",
    *,
    base_dir: str | Path | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Load, validate, and resolve pipeline configuration.

    Parameters
    ----------
    file_path : str | Path, optional
        Path to experiment or base configuration YAML (default:
        'config/base/config.yaml').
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
    raw, effective_dir = _load_layered_raw_config(file_path, base_dir=base_dir)
    raw["_stage_configs_merged"] = True
    if validate:
        from utility.config_schema import PipelineConfig

        validated = PipelineConfig.model_validate(raw)
        raw = validated.to_dict()
        raw["_stage_configs_merged"] = True
    return resolve_pipeline_config(raw, config_dir=effective_dir)
