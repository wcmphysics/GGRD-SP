"""Deterministic configuration, schema, template, and registry parity checker."""

import json
import sys
import time
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin

import yaml
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _unwrap_model(annotation: object) -> type[BaseModel] | None:
    """Return nested Pydantic BaseModel class from a field annotation."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    if get_origin(annotation) in (Union, UnionType):
        for arg in get_args(annotation):
            found = _unwrap_model(arg)
            if found is not None:
                return found
    return None


def _unwrap_list_item_model(annotation: object) -> type[BaseModel] | None:
    """Return item BaseModel class for list[T] or Union[..., list[T]]."""
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        return _unwrap_model(args[0]) if args else None
    if origin in (Union, UnionType):
        for arg in get_args(annotation):
            found = _unwrap_list_item_model(arg)
            if found is not None:
                return found
    return None


def _check_model_fields(
    model_cls: type[BaseModel],
    data: dict[str, Any],
    prefix: str,
    missing: list[str],
) -> None:
    """Recursively verify every schema field key exists in data."""
    for name, field in model_cls.model_fields.items():
        key = field.alias or name
        path = f"{prefix}.{key}" if prefix else key
        if key not in data:
            missing.append(path)
            continue
        val = data[key]
        sub_model = _unwrap_model(field.annotation)
        if sub_model is not None and isinstance(val, dict):
            _check_model_fields(sub_model, val, path, missing)
        item_model = _unwrap_list_item_model(field.annotation)
        if (
            item_model is not None
            and isinstance(val, list)
            and val
            and isinstance(val[0], dict)
        ):
            _check_model_fields(item_model, val[0], f"{path}[0]", missing)


def check_json_schemas_and_base_yaml(base_raw: dict[str, Any]) -> list[str]:
    """Verify committed JSON schemas and base config/config.yaml parity."""
    from schemas.common import GlobalConfig, strip_required_recursive
    from schemas.pipeline import PipelineConfig

    errors: list[str] = []
    expected_full = PipelineConfig.model_json_schema()
    expected_exp = strip_required_recursive(expected_full)
    full_path = _REPO_ROOT / "config" / "config.schema.json"
    exp_path = _REPO_ROOT / "config" / "experiment.schema.json"
    if json.loads(full_path.read_text(encoding="utf-8")) != expected_full:
        errors.append("config/config.schema.json is out of sync with PipelineConfig")
    if json.loads(exp_path.read_text(encoding="utf-8")) != expected_exp:
        errors.append(
            "config/experiment.schema.json is out of sync with PipelineConfig"
        )

    PipelineConfig.model_validate(base_raw)
    default_src = GlobalConfig().source_tool
    yaml_src = base_raw["global"]["source_tool"]
    if default_src != yaml_src:
        errors.append(
            f"GlobalConfig().source_tool ({default_src!r}) != "
            f"config.yaml global.source_tool ({yaml_src!r})"
        )
    return errors


def check_experiments_and_template() -> list[str]:
    """Validate all experiments/*.yaml overlays and template field coverage."""
    from schemas.data import MaterialGenerationSpec, SplittingConfig
    from schemas.pipeline import PipelineConfig
    from utility.config_loader import DEFAULT_EXPERIMENTS_DIR, load_config

    errors: list[str] = []
    exp_files = [
        p
        for p in sorted(DEFAULT_EXPERIMENTS_DIR.glob("*.yaml"))
        if p.name != "experiment_template.yaml"
    ]
    if len(exp_files) < 4:
        errors.append(f"Expected >= 4 experiments/*.yaml files, found {len(exp_files)}")
    for exp_path in exp_files:
        cfg = load_config(exp_path, validate=True)
        if "data_generation" not in cfg or "splitting" not in cfg:
            errors.append(f"{exp_path}: missing data_generation or splitting section")

    template_path = _REPO_ROOT / "experiments" / "experiment_template.yaml"
    raw_template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    PipelineConfig.model_validate(raw_template)
    missing: list[str] = []
    _check_model_fields(PipelineConfig, raw_template, "", missing)
    for mat_name in ("PMG", "PMG_E"):
        _check_model_fields(
            MaterialGenerationSpec,
            raw_template["data_generation"]["materials"][mat_name],
            f"data_generation.materials.{mat_name}",
            missing,
        )
    _check_model_fields(
        SplittingConfig,
        raw_template["second_stage"]["splitting"],
        "second_stage.splitting",
        missing,
    )
    if missing:
        errors.append(f"experiment_template.yaml missing schema keys: {missing}")
    return errors


def check_model_yamls() -> list[str]:
    """Validate every config/<model>.yaml listed in MODEL_CONFIG_MAP."""
    from schemas.model_specs import MODEL_CONFIG_MAP
    from schemas.training import BayesianOptConfig
    from utility.config_io import DEFAULT_CONFIG_DIR, load_model_yaml

    errors: list[str] = []
    for model_type, filename in MODEL_CONFIG_MAP.items():
        raw = load_model_yaml(DEFAULT_CONFIG_DIR / filename)
        if "extends" in raw:
            errors.append(f"{filename} ({model_type}): unresolved 'extends' key")
        bo_cfg = BayesianOptConfig.model_validate(raw["bayesian_opt"])
        if not bo_cfg.search_space.model_dump(exclude_none=True):
            errors.append(f"{filename} ({model_type}): empty bayesian_opt.search_space")
    return errors


def check_registries_and_defaults(base_raw: dict[str, Any]) -> list[str]:
    """Verify lockstep parity across plot toggles and model registries."""
    import models.factory as factory_mod
    import schemas.model_specs as model_specs
    from schemas.reporting import PlotTogglesConfig
    from visualization.dispatcher import DEFAULT_PLOT_TOGGLES
    from visualization.registry import PLOT_REGISTRY

    errors: list[str] = []
    schema_toggles = PlotTogglesConfig().model_dump()
    if set(PlotTogglesConfig.model_fields) != set(PLOT_REGISTRY):
        errors.append(
            "PlotTogglesConfig fields do not match PLOT_REGISTRY keys: "
            f"schema-only={sorted(set(PlotTogglesConfig.model_fields) - set(PLOT_REGISTRY))}, "
            f"registry-only={sorted(set(PLOT_REGISTRY) - set(PlotTogglesConfig.model_fields))}"
        )
    if DEFAULT_PLOT_TOGGLES != schema_toggles:
        errors.append("DEFAULT_PLOT_TOGGLES != PlotTogglesConfig().model_dump()")
    if schema_toggles != base_raw["visualization"]["plots"]:
        errors.append(
            "PlotTogglesConfig defaults != config/config.yaml visualization.plots"
        )

    spec_keys = set(model_specs.MODEL_SPECS)
    if spec_keys != set(factory_mod.MODEL_REGISTRY):
        errors.append("MODEL_SPECS keys != MODEL_REGISTRY keys")
    if spec_keys != set(factory_mod.MODEL_REGISTRATIONS):
        errors.append("MODEL_SPECS keys != MODEL_REGISTRATIONS keys")
    if (
        model_specs.NO_SLIDING_WINDOW_MODEL_TYPES
        != factory_mod.NO_SLIDING_WINDOW_MODEL_TYPES
    ):
        errors.append("NO_SLIDING_WINDOW_MODEL_TYPES mismatch between schemas and factory")
    if (
        model_specs.NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES
        != factory_mod.NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES
    ):
        errors.append(
            "NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES mismatch between schemas and factory"
        )
    return errors


def main() -> int:
    """Run all deterministic config, schema, template, and registry checks."""
    from utility.config_io import load_layered_raw_config

    t0 = time.perf_counter()
    base_raw, _ = load_layered_raw_config(_REPO_ROOT / "config" / "config.yaml")
    errors: list[str] = []
    errors.extend(check_json_schemas_and_base_yaml(base_raw))
    errors.extend(check_experiments_and_template())
    errors.extend(check_model_yamls())
    errors.extend(check_registries_and_defaults(base_raw))
    elapsed = time.perf_counter() - t0
    if errors:
        print(f"Config check FAILED ({len(errors)} finding(s)) in {elapsed:.2f}s:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"Config check PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
