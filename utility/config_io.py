"""Low-level YAML loading, layering, and shared config constants."""

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

from schemas.common import GlobalConfig
from schemas.model_specs import MODEL_CONFIG_MAP

_VALID_APPLY_TO: tuple[str, ...] = ("both", "source", "target")


def resolve_allowed_tools(cfg: dict[str, Any], *, allow_override_list: bool = False) -> set[str]:
    """Resolve allowed tool names from apply_to and source/target tool keys."""
    if allow_override_list and cfg.get("allowed_tools") is not None:
        return {str(t) for t in cfg["allowed_tools"]}
    apply_to = str(cfg.get("apply_to", "both")).lower()
    if apply_to not in _VALID_APPLY_TO:
        raise ValueError(f"Invalid apply_to={apply_to!r}; choose one of {_VALID_APPLY_TO}.")
    global_defaults = GlobalConfig()
    source_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    target_tool = str(cfg.get("target_tool", global_defaults.target_tool))
    if apply_to == "source":
        return {source_tool}
    if apply_to == "target":
        return {target_tool}
    return {source_tool, target_tool}


def parse_element_symbol(region_name: str) -> str:
    """Extract leading chemical element symbol from a region string."""
    cleaned = str(region_name).strip()
    match = re.match(r"^([A-Z][a-z]?)", cleaned)
    return match.group(1) if match else cleaned


DEFAULT_CONFIG_DIR: Path = Path("config")
DEFAULT_EXPERIMENTS_DIR: Path = Path("experiments")

REPLACE_DICT_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("dataset", "region_configs"),
        ("denoise", "region_configs"),
        ("pairing", "subject_time_threshold_hours"),
        ("quantification", "region_endpoint_config"),
        ("splitting", "subject_splits"),
        ("splitting", "direct_assignment"),
        ("second_stage", "splitting", "subject_splits"),
        ("data_generation", "subject_recipes"),
    }
)


_YAML_CACHE: dict[tuple[Path, int], dict[str, Any]] = {}


def load_yaml(file_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file with mtime-keyed cache."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: '{os.path.abspath(path)}'. Please ensure the file exists."
        )

    resolved = path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    cache_key = (resolved, mtime_ns)
    cached = _YAML_CACHE.get(cache_key)
    if cached is not None:
        return copy.deepcopy(cached)

    try:
        with open(resolved, encoding="utf-8") as f:
            content = yaml.safe_load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse YAML configuration file '{path}': {exc}") from exc

    if not isinstance(content, dict):
        raise ValueError(f"Configuration file '{path}' must parse to a dictionary, got {type(content).__name__}.")

    _YAML_CACHE[cache_key] = copy.deepcopy(content)
    return copy.deepcopy(content)


def merge_subdict_defaults(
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


def deep_merge_override(
    base: dict[str, Any],
    override: dict[str, Any],
    path: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Recursively merge override onto base, replacing lists and maps."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        next_path = (*path, str(key))
        if isinstance(val, dict) and isinstance(merged.get(key), dict) and next_path not in REPLACE_DICT_PATHS:
            merged[key] = deep_merge_override(merged[key], val, next_path)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_model_yaml(
    file_path: str | Path,
    *,
    _seen: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Load a dedicated model YAML, recursively resolving 'extends'."""
    path = Path(file_path).resolve()
    if path in _seen:
        cycle_nodes = (*_seen[_seen.index(path) :], path)
        cycle = " -> ".join(str(p) for p in cycle_nodes)
        raise ValueError(f"Circular 'extends' inheritance detected: {cycle}.")

    model_cfg = load_yaml(path)
    if "extends" not in model_cfg:
        return model_cfg

    parent_ref = model_cfg.pop("extends")
    if not isinstance(parent_ref, str) or not parent_ref.strip():
        raise ValueError(
            f"Model YAML '{path}' has invalid 'extends' value {parent_ref!r}; "
            "expected a non-empty relative YAML filename."
        )
    ref_path = Path(parent_ref.strip())
    if ref_path.is_absolute():
        raise ValueError(
            f"Model YAML '{path}' 'extends' must be relative to '{path.parent}', got absolute path {parent_ref!r}."
        )
    parent_path = (path.parent / ref_path).resolve()
    if not parent_path.is_relative_to(path.parent):
        raise ValueError(f"Model YAML '{path}' 'extends' escapes '{path.parent}': {parent_ref!r}.")
    if not parent_path.is_file():
        raise FileNotFoundError(
            f"Parent model YAML '{parent_path}' referenced by 'extends: {parent_ref}' in '{path}' was not found."
        )
    parent_cfg = load_model_yaml(parent_path, _seen=(*_seen, path))
    return deep_merge_override(parent_cfg, model_cfg)


def _resolve_candidate_file(file_name: str, config_dir: str | Path | None = None) -> Path | None:
    """Find first existing file in config_dir or DEFAULT_CONFIG_DIR."""
    candidates: list[Path] = []
    if config_dir is not None:
        candidates.append(Path(config_dir) / file_name)
    candidates.append(DEFAULT_CONFIG_DIR / file_name)
    return next((p for p in candidates if p.is_file()), None)


def merge_stage_configs(
    raw_config: dict[str, Any],
    config_dir: str | Path | None = None,
) -> None:
    """Merge stage configurations (subjects, data_generation, gp_flux, denoise)."""
    stage_files = {
        "subjects": "subjects.yaml",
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
            merge_subdict_defaults(raw_config, section_key, content)


def _apply_model_subdict(
    container: dict[str, Any],
    key: str,
    sub: Any,
    *,
    override: bool,
) -> None:
    """Apply a dedicated model sub-dictionary as either override or defaults."""
    if not isinstance(sub, dict):
        return
    if override:
        existing = container.get(key)
        container[key] = deep_merge_override(existing, sub) if isinstance(existing, dict) else copy.deepcopy(sub)
        return
    merge_subdict_defaults(container, key, sub)


def _merge_model_sections(
    raw_config: dict[str, Any],
    model_raw: dict[str, Any],
    *,
    override: bool,
) -> None:
    """Merge training, bayesian_opt, and film blocks from a model YAML."""
    training = raw_config.setdefault("training", {})
    if isinstance(training, dict):
        for sub_key in ("train_config", "region_configs"):
            _apply_model_subdict(training, sub_key, model_raw.get(sub_key), override=override)

    model_bo = model_raw.get("bayesian_opt")
    _apply_model_subdict(raw_config, "bayesian_opt", model_bo, override=override)
    if not override and isinstance(model_bo, dict):
        bo_dest = raw_config.get("bayesian_opt")
        if isinstance(bo_dest, dict):
            merge_subdict_defaults(bo_dest, "search_space", model_bo.get("search_space"))

    _apply_model_subdict(raw_config, "film", model_raw.get("film"), override=override)


def merge_dedicated_model_config(
    raw_config: dict[str, Any],
    config_dir: str | Path | None = None,
    *,
    override: bool = False,
    base_cfg: dict[str, Any] | None = None,
) -> None:
    """Merge dedicated per-model YAML configuration defaults into raw config."""
    global_cfg = raw_config.get("global", {})
    if not isinstance(global_cfg, dict):
        return
    model_type = str(global_cfg.get("model_type", "resnet")).lower()
    config_file_name = MODEL_CONFIG_MAP.get(model_type)
    model_path = _resolve_candidate_file(config_file_name, config_dir) if config_file_name else None
    if model_path is None:
        return

    _merge_model_sections(raw_config, load_model_yaml(model_path), override=override)
    if not override:
        resolved_base = base_cfg
        if resolved_base is None:
            base_yaml_path = _resolve_candidate_file("config.yaml", config_dir)
            if base_yaml_path is not None:
                resolved_base = load_yaml(base_yaml_path)
        if resolved_base is not None:
            merge_subdict_defaults(raw_config, "film", resolved_base.get("film"))


def backfill_stage_and_model_defaults(
    raw_config: dict[str, Any],
    config_dir: str | Path | None = None,
) -> None:
    """Backfill stage and dedicated model YAML defaults without overwriting."""
    merge_stage_configs(raw_config, config_dir)
    merge_dedicated_model_config(raw_config, config_dir)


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
            f"Unknown {section_name}(s) in data_generation.subject_recipes: "
            f"{missing}. Available: {sorted(catalog.keys())}."
        )
    return {k: v for k, v in catalog.items() if k in active_keys}


def _collect_active_catalog_keys(
    subj_recipes: dict[str, Any], overlay_raw: dict[str, Any]
) -> tuple[set[str], set[str]]:
    """Collect active subject and recipe names from schedule and overlay."""
    active_subjs = set(subj_recipes.keys())
    active_recipes: set[str] = set()
    for rcp_map in subj_recipes.values():
        if isinstance(rcp_map, dict):
            active_recipes.update(rcp_map.keys())
    overlay_dg = overlay_raw.get("data_generation")
    if isinstance(overlay_dg, dict):
        active_subjs.update((overlay_dg.get("subjects") or {}).keys())
        active_recipes.update((overlay_dg.get("recipes") or {}).keys())
    return active_subjs, active_recipes


def _validate_active_catalog_keys(
    catalog: Any,
    active_keys: set[str],
    section_name: str,
) -> None:
    """Validate that all active_keys exist in catalog without pruning."""
    if not isinstance(catalog, dict):
        return
    missing = sorted(active_keys - set(catalog.keys()))
    if missing:
        raise ValueError(
            f"Unknown {section_name}(s) in data_generation.subject_recipes: "
            f"{missing}. Available: {sorted(catalog.keys())}."
        )


def scope_active_data_generation_catalog(
    raw_config: dict[str, Any],
    overlay_raw: dict[str, Any],
) -> None:
    """Filter data_generation recipes to active selections; keep full subjects."""
    data_gen = raw_config.get("data_generation")
    if not isinstance(data_gen, dict):
        return
    subj_recipes = data_gen.get("subject_recipes")
    if not isinstance(subj_recipes, dict) or not subj_recipes:
        return
    active_subjs, active_recipes = _collect_active_catalog_keys(subj_recipes, overlay_raw)
    subj_catalog = (
        raw_config.get("subjects") if isinstance(raw_config.get("subjects"), dict) else data_gen.get("subjects")
    )
    _validate_active_catalog_keys(subj_catalog, active_subjs, "subject")
    filtered_recipes = _filter_catalog_section(data_gen.get("recipes"), active_recipes, "recipe")
    if filtered_recipes is not None:
        data_gen["recipes"] = filtered_recipes


def load_layered_raw_config(
    file_path: str | Path,
    base_dir: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Load base + model defaults + optional experiment overlay as dict."""
    target_path = Path(file_path)
    raw_target = load_yaml(target_path)

    in_experiments_dir = target_path.resolve().is_relative_to(DEFAULT_EXPERIMENTS_DIR.resolve())
    resolved_base_dir: Path | None = (
        Path(base_dir)
        if base_dir is not None
        else (DEFAULT_CONFIG_DIR if in_experiments_dir and (DEFAULT_CONFIG_DIR / "config.yaml").is_file() else None)
    )

    if resolved_base_dir is not None:
        base_config_path = resolved_base_dir / "config.yaml"
        if base_config_path.resolve() != target_path.resolve():
            merged = load_yaml(base_config_path)
            merge_stage_configs(merged, resolved_base_dir)
            overlay_global = raw_target.get("global")
            if isinstance(overlay_global, dict) and "model_type" in overlay_global:
                merged.setdefault("global", {})["model_type"] = overlay_global["model_type"]
            merge_dedicated_model_config(merged, resolved_base_dir, override=True)
            merged = deep_merge_override(merged, raw_target)
            scope_active_data_generation_catalog(merged, raw_target)
            return merged, resolved_base_dir

    effective_dir = target_path.parent
    is_base_config = target_path.resolve() == (DEFAULT_CONFIG_DIR / "config.yaml").resolve() or (
        resolved_base_dir is not None and (resolved_base_dir / "config.yaml").resolve() == target_path.resolve()
    )
    merge_stage_configs(raw_target, effective_dir)
    merge_dedicated_model_config(
        raw_target,
        effective_dir,
        override=is_base_config,
        base_cfg=raw_target if is_base_config else None,
    )
    scope_active_data_generation_catalog(raw_target, {})
    return raw_target, effective_dir
