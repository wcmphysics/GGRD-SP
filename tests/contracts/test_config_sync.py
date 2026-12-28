"""Deterministic configuration, schema, template, and registry parity tests."""

import json
import unittest
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin

import yaml
from pydantic import BaseModel

import models.factory as factory_mod
import schemas.model_specs as model_specs
from schemas.common import GlobalConfig, strip_required_recursive
from schemas.data import SplittingConfig, ToolOffsetConfig
from schemas.model_specs import MODEL_CONFIG_MAP
from schemas.pipeline import PipelineConfig
from schemas.reporting import PlotTogglesConfig
from schemas.subjects import SubjectInfoSpec
from schemas.training import BayesianOptConfig
from utility.config_io import DEFAULT_CONFIG_DIR, load_layered_raw_config, load_model_yaml
from utility.config_loader import DEFAULT_EXPERIMENTS_DIR, load_config
from visualization.dispatcher import DEFAULT_PLOT_TOGGLES
from visualization.registry import PLOT_REGISTRY

_REPO_ROOT = Path(__file__).resolve().parents[2]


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


class TestConfigSync(unittest.TestCase):
    """Verify parity across Pydantic schemas, JSON schemas, YAMLs, and registries."""

    base_raw: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Load the base layered YAML configuration once for all sync checks."""
        cls.base_raw, _ = load_layered_raw_config(_REPO_ROOT / "config" / "config.yaml")

    def test_json_schemas_and_base_yaml_sync(self) -> None:
        """Verify committed JSON schemas and base config/config.yaml parity."""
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

        PipelineConfig.model_validate(self.base_raw)
        default_src = GlobalConfig().source_tool
        yaml_src = self.base_raw["global"]["source_tool"]
        if default_src != yaml_src:
            errors.append(
                f"GlobalConfig().source_tool ({default_src!r}) != "
                f"config.yaml global.source_tool ({yaml_src!r})"
            )
        self.assertEqual(errors, [], msg="\n".join(errors))

    def test_experiments_and_template_coverage(self) -> None:
        """Validate all experiments/*.yaml overlays and template field coverage."""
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
        for mat_name in ("PMG_QC", "PMG_E"):
            _check_model_fields(
                SubjectInfoSpec,
                raw_template["subjects"][mat_name],
                f"subjects.{mat_name}",
                missing,
            )
        for tool_name in ("K4", "J5"):
            _check_model_fields(
                ToolOffsetConfig,
                raw_template["data_generation"]["tool_offsets"][tool_name],
                f"data_generation.tool_offsets.{tool_name}",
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
        self.assertEqual(errors, [], msg="\n".join(errors))

    def test_model_yamls_valid_and_nonempty_search_space(self) -> None:
        """Validate every config/<model>.yaml listed in MODEL_CONFIG_MAP."""
        errors: list[str] = []
        for model_type, filename in MODEL_CONFIG_MAP.items():
            raw = load_model_yaml(DEFAULT_CONFIG_DIR / filename)
            if "extends" in raw:
                errors.append(f"{filename} ({model_type}): unresolved 'extends' key")
            bo_cfg = BayesianOptConfig.model_validate(raw["bayesian_opt"])
            if not bo_cfg.search_space.model_dump(exclude_none=True):
                errors.append(f"{filename} ({model_type}): empty bayesian_opt.search_space")
        self.assertEqual(errors, [], msg="\n".join(errors))

    def test_plot_and_model_registries_and_defaults_parity(self) -> None:
        """Verify lockstep parity across plot toggles and model registries."""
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
        if schema_toggles != self.base_raw["visualization"]["plots"]:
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
        self.assertEqual(errors, [], msg="\n".join(errors))

    def test_subjects_catalog_estimated_atomic_percentage_sync(self) -> None:
        """Verify config/subjects.yaml estimated_atomic_percentage matches noise-free Shirley."""
        import re

        import utility

        subjects_cfg = yaml.safe_load(
            (_REPO_ROOT / "config" / "subjects.yaml").read_text(encoding="utf-8")
        )["subjects"]
        dg_cfg = yaml.safe_load(
            (_REPO_ROOT / "config" / "data_generation.yaml").read_text(
                encoding="utf-8"
            )
        )["data_generation"]
        quant_cfg = self.base_raw["quantification"]
        rcp_map = {
            "PMG_QC": "TiN_RCP",
            "PMG_E": "TiN_RCP",
            "PMG_E1": "TiN_RCP",
            "PMG_E2": "TiN_RCP",
            "NMG_QC": "NMG_RCP",
            "NMG_E": "NMG_RCP",
            "LAO_QC": "LAO_RCP",
            "LAO_E": "LAO_RCP",
            "ALO_QC": "ALO_RCP",
            "ALO_E": "ALO_RCP",
            "HFO_QC": "HFO_RCP",
            "HFO_E": "HFO_RCP",
        }
        dg_run = {
            **dg_cfg,
            "subjects": subjects_cfg,
            "subject_recipes": {
                s: {r: {"K4": 1}} for s, r in rcp_map.items()
            },
            "seed": 42,
            "noise_relative_std": 0.0,
            "boundary_fluctuation_ev": 0.0,
            "region_point_variation_ratio": 0.0,
            "n_die": 1,
        }
        bundle = utility.generate_pseudo_measurements(dg_run)
        bq = utility.populate_bundle_quantification_columns(
            bundle, quant_cfg, tier="raw"
        )
        df = bq.df_meta[bq.df_meta["tool"] == "K4"]
        errors: list[str] = []
        for subj_name, spec in subjects_cfg.items():
            validated = SubjectInfoSpec.model_validate(spec)
            sub_df = df[df["subject"] == subj_name]
            actual: dict[str, float] = {el: 0.0 for el in validated.elements}
            for reg, val in (
                sub_df.groupby("region")["atomic_percentage_raw"].mean().items()
            ):
                match = re.match(r"^([A-Z][a-z]?)", str(reg))
                elem = match.group(1) if match else str(reg)
                actual[elem] += float(val)
            for elem, expected_pct in validated.estimated_atomic_percentage.items():
                if abs(actual[elem] - expected_pct) > 0.5:
                    errors.append(
                        f"{subj_name}.{elem}: catalog={expected_pct:.2f}, "
                        f"computed={actual[elem]:.2f}"
                    )
        self.assertEqual(errors, [], msg="\n".join(errors))


if __name__ == "__main__":
    unittest.main()
