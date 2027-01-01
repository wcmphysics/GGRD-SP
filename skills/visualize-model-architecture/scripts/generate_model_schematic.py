"""Generate an offline interactive 3D HTML schematic for GGRD-SP models.

Parses ``MODEL_SPECS`` from ``schemas/model_specs.py`` and Pydantic defaults
from ``schemas/training.py`` via ``ast`` (no runtime imports from project
packages so ``check_architecture.py`` remains clean), merges YAML defaults
from ``config/config.yaml`` and ``config/<model>.yaml`` (following
``extends:`` chains), and embeds the JSON payload into the offline HTML
template.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_SKILL_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _SKILL_DIR.parents[1]
_DEFAULT_TEMPLATE = _SKILL_DIR / "assets" / "model_schematic_template.html"
_DEFAULT_HTML_OUTPUT = _REPO_ROOT / "output" / "model_schematic.html"
_JSON_PLACEHOLDER = "__MODEL_SCHEMATIC_JSON__"
_DEFAULT_SEQUENCE_LENGTH = 120
_DEFAULT_WINDOW_SIZE = 15
_DEFAULT_STRIDE = 5

_SCHEMA_CLASS_MAP: tuple[tuple[str, str], ...] = (
    ("dataset", "DatasetConfig"),
    ("film", "FiLMConfig"),
    ("train_config", "TrainConfig"),
    ("second_stage_train_config", "SecondStageTrainConfig"),
)

_ONE_HOMO_LOCKED_FILM_KEYS = (
    "encode_flux",
    "encode_relative_intensity",
    "encode_chemical_composition",
)


@dataclass(frozen=True)
class ModelMeta:
    """Display metadata and schematic capability flags for one architecture."""

    display_name: str
    family: str
    summary: str
    supports_context_halo: bool
    source_file: str


_MODEL_METADATA: dict[str, ModelMeta] = {
    "resnet": ModelMeta(
        display_name="ResNet1D",
        family="ResNet",
        summary="Length-preserving 1D residual CNN stack with optional FiLM and global shortcut.",
        supports_context_halo=True,
        source_file="models/resnet.py",
    ),
    "resnet_1homo": ModelMeta(
        display_name="ResNet1Homo1D",
        family="ResNet",
        summary="Strictly 1-homogeneous ResNet1D (bias-free, no BatchNorm, scale-only FiLM).",
        supports_context_halo=True,
        source_file="models/cnn_1homo.py",
    ),
    "unet": ModelMeta(
        display_name="UNet1D",
        family="U-Net",
        summary="Multi-scale encoder-decoder 1D U-Net with long skip bridges and bottleneck FiLM.",
        supports_context_halo=True,
        source_file="models/unet.py",
    ),
    "unet_1homo": ModelMeta(
        display_name="UNet1Homo1D",
        family="U-Net",
        summary="Strictly 1-homogeneous UNet1D (bias-free, no BatchNorm, scale-only FiLM).",
        supports_context_halo=True,
        source_file="models/cnn_1homo.py",
    ),
    "aspp": ModelMeta(
        display_name="ASPP1D",
        family="ASPP",
        summary="Multi-grid ResNet backbone with 5-branch Atrous Spatial Pyramid Pooling.",
        supports_context_halo=True,
        source_file="models/aspp.py",
    ),
    "aspp_1homo": ModelMeta(
        display_name="ASPP1Homo1D",
        family="ASPP",
        summary="Strictly 1-homogeneous ASPP1D (bias-free, no BatchNorm, scale-only FiLM).",
        supports_context_halo=True,
        source_file="models/cnn_1homo.py",
    ),
    "aspp_with_transformer": ModelMeta(
        display_name="ASPPWithTransformer1D",
        family="ASPP + Transformer",
        summary="Uncollapsed 5-branch ASPP fused via Cross-FOV and physical-eV RoPE Energy Transformers.",
        supports_context_halo=False,
        source_file="models/aspp_transformer.py",
    ),
    "fpn": ModelMeta(
        display_name="FPN1D",
        family="Multi-Scale CNN",
        summary="1D Feature Pyramid Network with bottom-up encoder, lateral 1x1, and multi-scale fusion.",
        supports_context_halo=False,
        source_file="models/fpn.py",
    ),
    "inception_time": ModelMeta(
        display_name="InceptionTime1D",
        family="Multi-Scale CNN",
        summary="Stacked residual blocks of parallel multi-kernel Inception modules with pooling branch.",
        supports_context_halo=False,
        source_file="models/inception.py",
    ),
    "tcn": ModelMeta(
        display_name="TCN1D",
        family="Multi-Scale CNN",
        summary="Non-causal dilated 1D TCN using symmetric reflection padding for binding-energy symmetry.",
        supports_context_halo=False,
        source_file="models/tcn.py",
    ),
    "1homo": ModelMeta(
        display_name="Homo1D",
        family="Physics 1-Homo",
        summary="Physical 1-homogeneous pipeline: energy warp, resolution stencil, tail/gain, micro-head.",
        supports_context_halo=False,
        source_file="models/homo1d.py",
    ),
    "mlp": ModelMeta(
        display_name="ResidualMLP1D",
        family="MLP",
        summary="Fixed-length residual dense MLP operating over flattened patch or single-region vectors.",
        supports_context_halo=False,
        source_file="models/mlp.py",
    ),
    "mlp_1homo": ModelMeta(
        display_name="ResidualMLP1Homo1D",
        family="MLP",
        summary="Strictly 1-homogeneous fixed-length residual MLP (bias-free, no BatchNorm, scale-only FiLM).",
        supports_context_halo=False,
        source_file="models/mlp.py",
    ),
    "basis_mlp": ModelMeta(
        display_name="BasisMLP1D",
        family="MLP",
        summary="Variable-length residual MLP operating in an orthonormal Type-II DCT coefficient basis.",
        supports_context_halo=False,
        source_file="models/mlp.py",
    ),
    "basis_mlp_1homo": ModelMeta(
        display_name="BasisMLP1Homo1D",
        family="MLP",
        summary="Strictly 1-homogeneous DCT basis residual MLP (bias-free, no BatchNorm, scale-only FiLM).",
        supports_context_halo=False,
        source_file="models/mlp.py",
    ),
}


def _eval_simple_ast(node: ast.AST, env: dict[str, Any]) -> Any:
    """Safely evaluate literal, name, container, and frozenset AST expressions."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_simple_ast(node.operand, env)
    if isinstance(node, (ast.List, ast.Tuple)):
        items = _eval_sequence_items(node.elts, env)
        return items if isinstance(node, ast.List) else tuple(items)
    if isinstance(node, ast.Set):
        return set(_eval_sequence_items(node.elts, env))
    if isinstance(node, ast.Dict):
        return {
            _eval_simple_ast(k, env): _eval_simple_ast(v, env)
            for k, v in zip(node.keys, node.values, strict=True)
            if k is not None
        }
    if isinstance(node, ast.Call):
        return _eval_call_ast(node, env)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _eval_simple_ast(node.left, env) | _eval_simple_ast(node.right, env)
    raise ValueError(f"Unsupported AST expression in schema extraction: {ast.dump(node)}.")


def _eval_sequence_items(elts: list[ast.expr], env: dict[str, Any]) -> list[Any]:
    """Evaluate sequence elements including starred references."""
    items: list[Any] = []
    for elt in elts:
        if isinstance(elt, ast.Starred):
            items.extend(_eval_simple_ast(elt.value, env))
        else:
            items.append(_eval_simple_ast(elt, env))
    return items


def _eval_call_ast(node: ast.Call, env: dict[str, Any]) -> Any:
    """Evaluate frozenset(...) and pydantic Field(...) AST calls."""
    func_name = node.func.id if isinstance(node.func, ast.Name) else ""
    if func_name == "frozenset":
        return frozenset(_eval_simple_ast(node.args[0], env)) if node.args else frozenset()
    if func_name == "Field":
        if node.args:
            return _eval_simple_ast(node.args[0], env)
        for kw in node.keywords:
            if kw.arg == "default":
                return _eval_simple_ast(kw.value, env)
            if kw.arg == "default_factory":
                return _eval_default_factory(kw.value, env)
    raise ValueError(f"Unsupported call expression {func_name!r} in AST extraction.")


def _eval_default_factory(node: ast.expr, env: dict[str, Any]) -> Any:
    """Evaluate simple Pydantic default_factory expressions."""
    if isinstance(node, ast.Name):
        if node.id == "dict":
            return {}
        if node.id == "list":
            return []
    if isinstance(node, ast.Lambda):
        return _eval_simple_ast(node.body, env)
    raise ValueError(f"Unsupported Field default_factory expression: {ast.dump(node)}.")


def _collect_set_constants(tree: ast.Module) -> dict[str, frozenset[str]]:
    """Collect module-level frozenset constants from model_specs.py."""
    env: dict[str, Any] = {}
    for stmt in tree.body:
        target_name, value = _extract_assign_pair(stmt)
        if target_name is None or value is None:
            continue
        if target_name == "MODEL_SPECS":
            continue
        if isinstance(value, (ast.Call, ast.BinOp)):
            try:
                resolved = _eval_simple_ast(value, env)
            except ValueError:
                continue
            if isinstance(resolved, (set, frozenset)):
                env[target_name] = frozenset(resolved)
    return env


def _extract_assign_pair(stmt: ast.stmt) -> tuple[str | None, ast.expr | None]:
    """Return (target_name, value_expr) for simple Assign or AnnAssign."""
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id, stmt.value
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id, stmt.value
    return None, None


def _parse_single_model_spec(call_node: ast.Call, env: dict[str, Any]) -> dict[str, Any]:
    """Parse one ModelSpec(...) call node into a plain JSON-serializable dict."""
    if not call_node.args:
        raise ValueError("ModelSpec call is missing required positional config_file argument.")
    spec: dict[str, Any] = {
        "config_file": str(_eval_simple_ast(call_node.args[0], env)),
        "supports_sliding_window": True,
        "supports_energy_input_channels": True,
        "is_1homo": False,
        "uses_conv_batch_norm_flag": True,
        "requires_fixed_input_length": False,
        "bo_search_keys": [],
    }
    for kw in call_node.keywords:
        if kw.arg is None:
            raise ValueError("ModelSpec keyword unpacking is not supported.")
        val = _eval_simple_ast(kw.value, env)
        if kw.arg == "bo_search_keys":
            spec[kw.arg] = sorted(str(item) for item in val)
        else:
            spec[kw.arg] = val
    return spec


def extract_model_specs(root: Path) -> dict[str, dict[str, Any]]:
    """Extract MODEL_SPECS dictionary entries from schemas/model_specs.py."""
    specs_path = root / "schemas" / "model_specs.py"
    if not specs_path.is_file():
        raise FileNotFoundError(f"Missing model specs file {specs_path}; expected schemas/model_specs.py under {root}.")
    tree = ast.parse(specs_path.read_text(encoding="utf-8"), filename=str(specs_path))
    env = _collect_set_constants(tree)
    specs_expr: ast.expr | None = None
    for stmt in tree.body:
        name, val = _extract_assign_pair(stmt)
        if name == "MODEL_SPECS":
            specs_expr = val
            break
    if not isinstance(specs_expr, ast.Dict):
        raise ValueError(f"Could not find MODEL_SPECS dict literal in {specs_path}.")

    parsed: dict[str, dict[str, Any]] = {}
    for key_node, val_node in zip(specs_expr.keys, specs_expr.values, strict=True):
        if key_node is None or not isinstance(val_node, ast.Call):
            raise ValueError(f"Malformed MODEL_SPECS entry in {specs_path}.")
        model_key = str(_eval_simple_ast(key_node, env))
        parsed[model_key] = _parse_single_model_spec(val_node, env)
    _validate_metadata_sync(parsed)
    return parsed


def _validate_metadata_sync(parsed_specs: dict[str, dict[str, Any]]) -> None:
    """Ensure _MODEL_METADATA covers MODEL_SPECS keys 1-to-1."""
    spec_keys = set(parsed_specs)
    meta_keys = set(_MODEL_METADATA)
    if spec_keys != meta_keys:
        missing = sorted(spec_keys - meta_keys)
        extra = sorted(meta_keys - spec_keys)
        raise ValueError(
            f"Model schematic metadata is out of sync with MODEL_SPECS: "
            f"missing={missing}, extra={extra}. Update _MODEL_METADATA in generate_model_schematic.py."
        )


def _extract_class_defaults(class_node: ast.ClassDef) -> dict[str, Any]:
    """Extract Pydantic field default literals from one ClassDef node."""
    defaults: dict[str, Any] = {}
    for stmt in class_node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        field_name = stmt.target.id
        if field_name == "model_config" or stmt.value is None:
            continue
        defaults[field_name] = _eval_simple_ast(stmt.value, {})
    return defaults


def _collect_class_defaults_with_bases(
    class_node: ast.ClassDef,
    classes: dict[str, ast.ClassDef],
) -> dict[str, Any]:
    """Extract Pydantic field defaults including inherited mixin base classes."""
    defaults: dict[str, Any] = {}
    for base in reversed(class_node.bases):
        if isinstance(base, ast.Name) and base.id in classes:
            defaults.update(_collect_class_defaults_with_bases(classes[base.id], classes))
    defaults.update(_extract_class_defaults(class_node))
    return defaults


def extract_schema_defaults(root: Path) -> dict[str, dict[str, Any]]:
    """Extract Pydantic field defaults from schemas/training.py and arch_configs.py via AST."""
    training_path = root / "schemas" / "training.py"
    if not training_path.is_file():
        raise FileNotFoundError(
            f"Missing training schema file {training_path}; expected schemas/training.py under {root}."
        )
    classes: dict[str, ast.ClassDef] = {}
    arch_path = root / "schemas" / "arch_configs.py"
    if arch_path.is_file():
        arch_tree = ast.parse(arch_path.read_text(encoding="utf-8"), filename=str(arch_path))
        for stmt in arch_tree.body:
            if isinstance(stmt, ast.ClassDef):
                classes[stmt.name] = stmt
    tree = ast.parse(training_path.read_text(encoding="utf-8"), filename=str(training_path))
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            classes[stmt.name] = stmt
    extracted: dict[str, dict[str, Any]] = {}
    for section_key, class_name in _SCHEMA_CLASS_MAP:
        class_node = classes.get(class_name)
        if class_node is None:
            raise ValueError(f"Expected class {class_name!r} in {training_path}, but it was not found.")
        extracted[section_key] = _collect_class_defaults_with_bases(class_node, classes)
    return extracted


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Load a YAML file and verify its root node is a mapping."""
    if not path.is_file():
        raise FileNotFoundError(f"Config YAML file not found: {path}.")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}.")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override mapping into a copy of base."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _load_model_yaml_with_extends(path: Path, seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Load a model config YAML while recursively resolving ``extends:`` chains."""
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Circular 'extends' chain detected while loading {path}.")
    raw = _load_yaml_mapping(resolved)
    extends_ref = raw.get("extends")
    if not extends_ref:
        return raw
    if not isinstance(extends_ref, str):
        raise ValueError(f"Invalid 'extends' value {extends_ref!r} in {path}; expected a YAML filename string.")
    parent_path = resolved.parent / extends_ref
    parent_cfg = _load_model_yaml_with_extends(parent_path, seen | {resolved})
    child_cfg = {k: v for k, v in raw.items() if k != "extends"}
    return _deep_merge(parent_cfg, child_cfg)


def _first_search_space_value(cfg: dict[str, Any], key: str, fallback: int) -> int:
    """Read the first strict int candidate from bayesian_opt.search_space.<key>."""
    search_space = cfg.get("bayesian_opt", {}).get("search_space", {})
    if isinstance(search_space, dict):
        candidates = search_space.get(key)
        if (
            isinstance(candidates, list)
            and candidates
            and isinstance(candidates[0], int)
            and not isinstance(candidates[0], bool)
        ):
            return int(candidates[0])
    return fallback


def _extract_second_stage_film_defaults(root: Path, base_film: dict[str, Any]) -> dict[str, Any]:
    """Extract _default_second_stage_film() keyword overrides from schemas/training.py."""
    training_path = root / "schemas" / "training.py"
    tree = ast.parse(training_path.read_text(encoding="utf-8"), filename=str(training_path))
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "_default_second_stage_film":
            for inner in stmt.body:
                if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Call):
                    overrides = {
                        kw.arg: _eval_simple_ast(kw.value, {}) for kw in inner.value.keywords if kw.arg is not None
                    }
                    return _deep_merge(base_film, overrides)
    return copy.deepcopy(base_film)


def _build_base_state(
    schema_defaults: dict[str, dict[str, Any]],
    root_cfg: dict[str, Any],
    second_stage_film_defaults: dict[str, Any],
) -> dict[str, Any]:
    """Build baseline state merging Pydantic defaults with config/config.yaml."""
    global_cfg = _deep_merge({}, root_cfg.get("global", {}))
    dataset_cfg = _deep_merge(schema_defaults["dataset"], root_cfg.get("dataset", {}))
    film_cfg = _deep_merge(schema_defaults["film"], root_cfg.get("film", {}))
    train_cfg = _deep_merge(
        schema_defaults["train_config"],
        root_cfg.get("training", {}).get("train_config", {}),
    )
    second_raw = root_cfg.get("second_stage", {})
    second_train = _deep_merge(
        schema_defaults["second_stage_train_config"],
        second_raw.get("train_config", {}),
    )
    second_film = _deep_merge(second_stage_film_defaults, second_raw.get("film", {}))
    return {
        "global": global_cfg,
        "dataset": {
            **dataset_cfg,
            "window_size": _DEFAULT_WINDOW_SIZE,
            "stride": _DEFAULT_STRIDE,
            "seq_len": _DEFAULT_SEQUENCE_LENGTH,
        },
        "train_config": train_cfg,
        "film": film_cfg,
        "second_stage": {
            "enabled": bool(second_raw.get("enabled", False)),
            "train_config": second_train,
            "film": second_film,
        },
    }


def _apply_override_sections(out: dict[str, Any], override_cfg: dict[str, Any]) -> None:
    """Merge standard top-level YAML sections into state in place."""
    for section in ("global", "dataset", "film", "second_stage"):
        if isinstance(override_cfg.get(section), dict):
            out[section] = _deep_merge(out[section], override_cfg[section])

    # Support both top-level train_config (config/*.yaml) and training.train_config (experiments/*.yaml).
    top_train = override_cfg.get("train_config")
    training_sec = override_cfg.get("training")
    nested_train = training_sec.get("train_config") if isinstance(training_sec, dict) else None
    if isinstance(top_train, dict):
        out["train_config"] = _deep_merge(out["train_config"], top_train)
    if isinstance(nested_train, dict):
        out["train_config"] = _deep_merge(out["train_config"], nested_train)


def _as_dict(value: Any) -> dict[str, Any]:
    """Return value when it is a dict, otherwise an empty dict."""
    return value if isinstance(value, dict) else {}


def _apply_explicit_flag_precedence(out: dict[str, Any], override_cfg: dict[str, Any]) -> None:
    """Propagate explicit global/stage capability flags without stale overwrites."""
    global_sec = _as_dict(override_cfg.get("global"))
    dataset_sec = _as_dict(override_cfg.get("dataset"))
    training_sec = _as_dict(override_cfg.get("training"))
    top_train = _as_dict(override_cfg.get("train_config"))
    nested_train = _as_dict(training_sec.get("train_config"))

    if isinstance(dataset_sec.get("use_sliding_window"), bool):
        out["global"]["use_sliding_window"] = dataset_sec["use_sliding_window"]
    if isinstance(training_sec.get("use_film"), bool):
        out["train_config"]["use_film"] = training_sec["use_film"]

    if isinstance(nested_train.get("use_energy_input_channels"), bool):
        out["global"]["use_energy_input_channels"] = nested_train["use_energy_input_channels"]
    elif isinstance(top_train.get("use_energy_input_channels"), bool):
        out["global"]["use_energy_input_channels"] = top_train["use_energy_input_channels"]
    elif isinstance(training_sec.get("use_energy_input_channels"), bool):
        out["global"]["use_energy_input_channels"] = training_sec["use_energy_input_channels"]
    elif isinstance(global_sec.get("use_energy_input_channels"), bool):
        out["global"]["use_energy_input_channels"] = global_sec["use_energy_input_channels"]


def _apply_model_override_layer(
    state: dict[str, Any],
    override_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Merge model YAML or experiment YAML sections into a state dictionary."""
    out = copy.deepcopy(state)
    _apply_override_sections(out, override_cfg)
    _apply_explicit_flag_precedence(out, override_cfg)
    out["dataset"]["window_size"] = _first_search_space_value(
        override_cfg, "window_size", int(out["dataset"]["window_size"])
    )
    out["dataset"]["stride"] = _first_search_space_value(override_cfg, "stride", int(out["dataset"]["stride"]))
    return out


def _sync_energy_input_flag(out: dict[str, Any], spec: dict[str, Any]) -> None:
    """Keep global and train_config use_energy_input_channels synchronized."""
    if not spec["supports_energy_input_channels"]:
        out["global"]["use_energy_input_channels"] = False
        out["train_config"]["use_energy_input_channels"] = False
        return
    effective = bool(out["global"].get("use_energy_input_channels", False))
    out["global"]["use_energy_input_channels"] = effective
    out["train_config"]["use_energy_input_channels"] = effective


def _enforce_spec_constraints(model_key: str, spec: dict[str, Any], out: dict[str, Any]) -> None:
    """Enforce static model capability locks on resolved config state."""
    if not spec["supports_sliding_window"]:
        out["global"]["use_sliding_window"] = False
    if spec["is_1homo"]:
        out["train_config"]["use_batch_norm"] = False
        for key in _ONE_HOMO_LOCKED_FILM_KEYS:
            out["film"][key] = False
    if model_key == "1homo":
        out["train_config"]["shortcut"] = True
        out["train_config"]["film_shortcut"] = False


def _sanitize_state_for_spec(
    model_key: str,
    spec: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    """Propagate global flags and enforce capability locks on a resolved state."""
    out = copy.deepcopy(state)
    out["global"]["model_type"] = model_key
    _sync_energy_input_flag(out, spec)
    _enforce_spec_constraints(model_key, spec, out)
    return out


def _validate_model_key(model_type: str, model_specs: dict[str, dict[str, Any]]) -> str:
    """Validate model_type against MODEL_SPECS keys and return canonical key."""
    norm = model_type.lower()
    if norm not in model_specs:
        valid = ", ".join(sorted(model_specs))
        raise ValueError(f"Unknown model_type {model_type!r}. Expected one of: {valid}.")
    return norm


def build_schematic_payload(
    root: Path,
    *,
    initial_model: str | None = None,
    experiment_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble full JSON payload of all models, defaults, and optional preset."""
    model_specs = extract_model_specs(root)
    schema_defaults = extract_schema_defaults(root)
    root_cfg = _load_yaml_mapping(root / "config" / "config.yaml")
    second_stage_film_defaults = _extract_second_stage_film_defaults(root, schema_defaults["film"])
    base_state = _build_base_state(schema_defaults, root_cfg, second_stage_film_defaults)

    models_payload: dict[str, dict[str, Any]] = {}
    for model_key, spec in model_specs.items():
        model_yaml_path = root / "config" / str(spec["config_file"])
        model_override = _load_model_yaml_with_extends(model_yaml_path)
        merged_state = _apply_model_override_layer(base_state, model_override)
        sanitized = _sanitize_state_for_spec(model_key, spec, merged_state)
        meta = _MODEL_METADATA[model_key]
        models_payload[model_key] = {
            "id": model_key,
            "display_name": meta.display_name,
            "family": meta.family,
            "summary": meta.summary,
            "source_file": meta.source_file,
            "config_file": spec["config_file"],
            "supports_context_halo": meta.supports_context_halo,
            "spec": spec,
            "defaults": sanitized,
        }

    default_global_model = str(root_cfg.get("global", {}).get("model_type", "resnet"))
    resolved_initial_model = _validate_model_key(initial_model or default_global_model, model_specs)

    experiment_preset: dict[str, Any] | None = None
    initial_preset = "defaults"
    if experiment_path is not None:
        exp_cfg = _load_yaml_mapping(experiment_path)
        exp_model_raw = str(exp_cfg.get("global", {}).get("model_type", resolved_initial_model))
        exp_model = _validate_model_key(exp_model_raw, model_specs)
        exp_state = _apply_model_override_layer(models_payload[exp_model]["defaults"], exp_cfg)
        exp_state = _sanitize_state_for_spec(exp_model, model_specs[exp_model], exp_state)
        experiment_preset = {
            "name": experiment_path.stem,
            "source_path": str(experiment_path),
            "model_type": exp_model,
            "state": exp_state,
        }
        if initial_model is None:
            resolved_initial_model = exp_model
            initial_preset = "experiment"

    return {
        "schema_version": 1,
        "initial_model": resolved_initial_model,
        "initial_preset": initial_preset,
        "model_order": list(model_specs.keys()),
        "experiment_preset": experiment_preset,
        "models": models_payload,
    }


def _check_output_target(path: Path, overwrite: bool) -> None:
    """Protect existing output files unless --overwrite is explicitly set."""
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing file {path}. Pass --overwrite or choose a different output path."
        )


def _load_html_template(template_path: Path) -> str:
    """Read HTML template and verify it contains the JSON placeholder."""
    if not template_path.is_file():
        raise FileNotFoundError(f"HTML template not found: {template_path}.")
    template = template_path.read_text(encoding="utf-8")
    if _JSON_PLACEHOLDER not in template:
        raise ValueError(f"HTML template {template_path} is missing required placeholder {_JSON_PLACEHOLDER!r}.")
    return template


def _write_html_from_template(
    template: str,
    output_path: Path,
    payload: dict[str, Any],
    overwrite: bool,
) -> None:
    """Embed serialized JSON payload into loaded HTML template and write file."""
    _check_output_target(output_path, overwrite)
    serialized = json.dumps(payload, indent=2).replace("</", "<\\/")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(template.replace(_JSON_PLACEHOLDER, serialized, 1), encoding="utf-8")


def _write_html_artifact(
    template_path: Path,
    output_path: Path,
    payload: dict[str, Any],
    overwrite: bool,
) -> None:
    """Load offline HTML template, embed JSON payload, and write file."""
    template = _load_html_template(template_path)
    _write_html_from_template(template, output_path, payload, overwrite=overwrite)


def _write_json_artifact(output_path: Path, payload: dict[str, Any], overwrite: bool) -> None:
    """Write standalone JSON schematic payload to disk."""
    _check_output_target(output_path, overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for generate_model_schematic.py."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=_REPO_ROOT, help="Repository root directory.")
    parser.add_argument("--template", type=Path, default=_DEFAULT_TEMPLATE, help="HTML template path.")
    parser.add_argument("--html", type=Path, default=_DEFAULT_HTML_OUTPUT, help="Output HTML file path.")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML output (useful with --json).")
    parser.add_argument("--json", type=Path, default=None, help="Optional output path for JSON payload.")
    parser.add_argument("--model", type=str, default=None, help="Initial model_type to select in the viewer.")
    parser.add_argument("--experiment", type=Path, default=None, help="Optional experiment YAML preset path.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run schematic payload extraction and emit requested HTML/JSON outputs."""
    args = _build_arg_parser().parse_args(argv)
    try:
        root = args.root.resolve()
        if not root.is_dir():
            raise ValueError(f"Invalid --root {root}: expected an existing repository directory.")
        payload = build_schematic_payload(
            root,
            initial_model=args.model,
            experiment_path=args.experiment,
        )
        # Validate all output targets and template before writing any file.
        template_text: str | None = None
        if args.json is not None:
            _check_output_target(args.json, overwrite=args.overwrite)
        if not args.no_html:
            _check_output_target(args.html, overwrite=args.overwrite)
            template_text = _load_html_template(args.template)
        if args.json is not None:
            _write_json_artifact(args.json, payload, overwrite=args.overwrite)
            print(f"Wrote schematic JSON: {args.json}")
        if not args.no_html and template_text is not None:
            _write_html_from_template(template_text, args.html, payload, overwrite=args.overwrite)
            print(f"Wrote schematic HTML: {args.html}")
        print(
            f"Included {len(payload['models'])} models "
            f"(initial={payload['initial_model']!r}, preset={payload['initial_preset']!r})."
        )
        return 0
    except (OSError, ValueError, KeyError, SyntaxError, yaml.YAMLError) as err:
        print(f"Model schematic generation FAILED: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
