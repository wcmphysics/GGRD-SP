"""Low-level YAML loading, layering, and shared config constants.

Kept free of schema/loader imports so both `utility.config_schema` and
`utility.config_loader` can depend on it without circular imports.
"""

import copy
import os
from pathlib import Path
from typing import Any

import yaml

MODEL_CONFIG_MAP: dict[str, str] = {
    "resnet": "resnet.yaml",
    "resnet_1homo": "resnet_1homo.yaml",
    "unet": "unet.yaml",
    "unet_1homo": "unet_1homo.yaml",
    "aspp": "aspp.yaml",
    "aspp_1homo": "aspp_1homo.yaml",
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
    {
        "inception_time",
        "tcn",
        "fpn",
        "1homo",
        "resnet_1homo",
        "unet_1homo",
        "aspp_1homo",
    }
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


def load_yaml(file_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file."""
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
    """Merge stage configurations (data_generation, gp_flux, denoise)."""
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

    _apply_subdict(raw_config, "film", model_raw.get("film"))
    base_yaml_path = _resolve_candidate_file("config.yaml", config_dir)
    if base_yaml_path is not None:
        base_cfg = load_yaml(base_yaml_path)
        _merge_subdict_defaults(raw_config, "film", base_cfg.get("film"))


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
