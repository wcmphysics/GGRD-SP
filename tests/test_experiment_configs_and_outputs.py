"""Tests for layered experiment configs, config CLI/notebook tools, and run outputs."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import yaml

from utility.config_cli import (
    diff_configs,
    list_experiments,
    show_config,
    validate_experiments,
)
from utility.config_loader import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_EXPERIMENTS_DIR,
    load_config,
    resolve_experiment_path,
)
from utility.run_output import (
    TeeTerminalLogger,
    bind_run_output_directory,
    create_run_output_directory,
    get_git_revision_info,
    save_resolved_config_snapshot,
    save_run_metric_tables,
)


class TestExperimentConfigsAndOverlays(unittest.TestCase):
    """Validate all experiment overlays and layered override semantics."""

    def test_all_root_experiment_configs_validate(self) -> None:
        """Every experiments/*.yaml overlay and config/ model YAML validates."""
        from schemas.model_specs import MODEL_CONFIG_MAP
        from schemas.training import BayesianOptConfig
        from utility.config_io import load_model_yaml

        exp_files = sorted(DEFAULT_EXPERIMENTS_DIR.glob("*.yaml"))
        self.assertGreaterEqual(len(exp_files), 4)
        for exp_path in exp_files:
            with self.subTest(experiment=exp_path.name):
                cfg = load_config(exp_path, validate=True)
                self.assertIn("data_generation", cfg)
                self.assertIn("splitting", cfg)

        for model_type, filename in MODEL_CONFIG_MAP.items():
            with self.subTest(model_type=model_type, file=filename):
                raw = load_model_yaml(DEFAULT_CONFIG_DIR / filename)
                bo_cfg = BayesianOptConfig.model_validate(raw["bayesian_opt"])
                self.assertGreater(
                    len(bo_cfg.search_space.model_dump(exclude_none=True)), 0
                )

    def test_single_material_pmg_and_nmg_split_ratios_and_isolation(self) -> None:
        """pmg.yaml and nmg.yaml must use 0.5/0.2/0.3 and isolate materials."""
        pmg_cfg = load_config("experiments/pmg.yaml", validate=True)
        self.assertEqual(
            pmg_cfg["splitting"]["material_splits"],
            {"PMG": {"train": 0.5, "val": 0.2, "test": 0.3}},
        )
        self.assertEqual(
            set(pmg_cfg["data_generation"]["materials"].keys()), {"PMG"}
        )
        self.assertEqual(
            pmg_cfg["film"]["element_vocab"], ["Cl", "N", "O", "Si", "Ti"]
        )

        nmg_cfg = load_config("experiments/nmg.yaml", validate=True)
        self.assertEqual(
            nmg_cfg["splitting"]["material_splits"],
            {"NMG": {"train": 0.5, "val": 0.2, "test": 0.3}},
        )
        self.assertEqual(
            set(nmg_cfg["data_generation"]["materials"].keys()), {"NMG"}
        )
        self.assertEqual(
            nmg_cfg["pairing"]["material_time_threshold_hours"], {"NMG": 12.0}
        )
        self.assertEqual(
            nmg_cfg["film"]["element_vocab"], ["Al", "C", "Cl", "O", "Ti"]
        )

    def test_overlay_overrides_model_denoise_and_gp_flux(self) -> None:
        """Experiment overlay must override model YAML, denoise, and gp_flux."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_path = Path(tmpdir) / "custom_exp.yaml"
            overlay = {
                "global": {"model_type": "unet"},
                "training": {"train_config": {"kernel_size": 7, "unet_channel": 48}},
                "denoise": {"method": "wavelet", "regions": ["Ti2p", "Al2p"]},
                "gp_flux": {"kernel": {"composition": "product"}},
                "data_generation": {"material_recipes": {"NMG": {"NMG_RCP": {"K4": 6, "J5": 6}}}},
                "pairing": {"material_time_threshold_hours": {"NMG": 12.0}},
                "splitting": {
                    "method": "material",
                    "material_splits": {
                        "NMG": {"train": 0.5, "val": 0.2, "test": 0.3}
                    },
                },
            }
            exp_path.write_text(yaml.safe_dump(overlay), encoding="utf-8")
            cfg = load_config(exp_path, base_dir="config", validate=True)
            self.assertEqual(cfg["training"]["model_type"], "unet")
            self.assertEqual(cfg["training"]["train_config"]["kernel_size"], 7)
            self.assertEqual(cfg["training"]["train_config"]["unet_channel"], 48)
            self.assertEqual(cfg["denoise"]["method"], "wavelet")
            self.assertEqual(cfg["denoise"]["regions"], ["Ti2p", "Al2p"])
            self.assertEqual(cfg["gp_flux"]["kernel"]["composition"], "product")

    def test_resolve_experiment_path_cli_override_and_default(self) -> None:
        """resolve_experiment_path uses explicit default unless --experiment is set."""
        default_p = resolve_experiment_path(
            "experiments/pmg_pmg_e.yaml", cli_args=["--headless"]
        )
        self.assertEqual(default_p, Path("experiments/pmg_pmg_e.yaml"))

        cli_p = resolve_experiment_path(
            "experiments/pmg_pmg_e.yaml", cli_args=["--experiment", "nmg"]
        )
        self.assertEqual(cli_p, Path("experiments/nmg.yaml"))

        yaml_p = resolve_experiment_path(
            "experiments/pmg_pmg_e.yaml", cli_args=["--experiment", "nmg.yaml"]
        )
        self.assertEqual(yaml_p, Path("experiments/nmg.yaml"))

        eq_p = resolve_experiment_path(
            "experiments/pmg_pmg_e.yaml", cli_args=["--experiment=pmg"]
        )
        self.assertEqual(eq_p, Path("experiments/pmg.yaml"))

        eq_yaml_p = resolve_experiment_path(
            "experiments/pmg_pmg_e.yaml", cli_args=["--experiment=pmg.yaml"]
        )
        self.assertEqual(eq_yaml_p, Path("experiments/pmg.yaml"))

        full_p = resolve_experiment_path(
            "experiments/pmg_pmg_e.yaml",
            cli_args=["--experiment", "experiments/pmg_pmg_e.yaml"],
        )
        self.assertEqual(full_p, Path("experiments/pmg_pmg_e.yaml"))

        with self.assertRaises(FileNotFoundError):
            resolve_experiment_path(
                "experiments/pmg_pmg_e.yaml",
                cli_args=["--experiment", "nonexistent_exp"],
            )

    def test_experiment_template_validates_and_covers_all_schema_fields(
        self,
    ) -> None:
        """Template YAML validates standalone and lists every schema field."""
        from types import UnionType
        from typing import Union, get_args, get_origin
        from pydantic import BaseModel
        from schemas.data import MaterialGenerationSpec, SplittingConfig
        from schemas.pipeline import PipelineConfig

        def _unwrap_model(annotation: object) -> type[BaseModel] | None:
            if isinstance(annotation, type) and issubclass(
                annotation, BaseModel
            ):
                return annotation
            origin = get_origin(annotation)
            if origin in (Union, UnionType):
                for arg in get_args(annotation):
                    found = _unwrap_model(arg)
                    if found is not None:
                        return found
            return None

        def _unwrap_list_item_model(
            annotation: object,
        ) -> type[BaseModel] | None:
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

        def _check_single_field(
            field: object,
            val: object,
            path: str,
            missing: list[str],
        ) -> None:
            sub_model = _unwrap_model(field.annotation)
            if sub_model is not None and isinstance(val, dict):
                _check_model_fields(sub_model, val, path, missing)
            item_model = _unwrap_list_item_model(field.annotation)
            if item_model is not None and isinstance(val, list) and val:
                if isinstance(val[0], dict):
                    _check_model_fields(
                        item_model, val[0], f"{path}[0]", missing
                    )

        def _check_model_fields(
            model_cls: type[BaseModel],
            data: dict[str, object],
            prefix: str,
            missing: list[str],
        ) -> None:
            for name, field in model_cls.model_fields.items():
                key = field.alias or name
                path = f"{prefix}.{key}" if prefix else key
                if key not in data:
                    missing.append(path)
                else:
                    _check_single_field(field, data[key], path, missing)

        template_path = Path("experiments/experiment_template.yaml")
        raw = yaml.safe_load(template_path.read_text(encoding="utf-8"))
        # Validate standalone without relying on base-config backfill.
        PipelineConfig.model_validate(
            raw, context={"stage_configs_merged": True}
        )
        cfg = load_config(template_path, validate=True)
        self.assertEqual(cfg["global"]["model_type"], "1homo")
        self.assertEqual(
            set(cfg["data_generation"]["materials"].keys()), {"PMG", "PMG_E"}
        )
        self.assertEqual(cfg["dataset"]["region_configs"], {})

        missing: list[str] = []
        _check_model_fields(PipelineConfig, raw, "", missing)
        for mat_name in ("PMG", "PMG_E"):
            _check_model_fields(
                MaterialGenerationSpec,
                raw["data_generation"]["materials"][mat_name],
                f"data_generation.materials.{mat_name}",
                missing,
            )
        _check_model_fields(
            SplittingConfig,
            raw["second_stage"]["splitting"],
            "second_stage.splitting",
            missing,
        )
        self.assertEqual(missing, [], f"Missing template keys: {missing}")

    def test_standalone_temp_yaml_does_not_backfill_base_config(self) -> None:
        """Temp YAML outside experiments/ must not silently load base config."""
        from pydantic import ValidationError

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "incomplete.yaml"
            tmp_path.write_text(
                yaml.safe_dump({"global": {"model_type": "1homo"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError):
                load_config(tmp_path, validate=True)


class TestConfigCliAndNotebookHelpers(unittest.TestCase):
    """Verify callable Python/notebook helpers in utility.config_cli."""

    def test_list_show_diff_and_validate(self) -> None:
        """list, show, diff (vs base and vs exp), and validate work via Python API."""
        exps = list_experiments(print_output=False)
        expected_exps = sorted(p.stem for p in DEFAULT_EXPERIMENTS_DIR.glob("*.yaml"))
        self.assertGreaterEqual(len(expected_exps), 4)
        self.assertEqual(exps, expected_exps)

        resolved = show_config("pmg", print_output=False)
        self.assertEqual(resolved["splitting"]["material_splits"]["PMG"]["test"], 0.3)

        diffs_vs_base = diff_configs("nmg", print_output=False)
        self.assertIn("splitting.material_splits.NMG.test", diffs_vs_base)
        self.assertEqual(diffs_vs_base["splitting.material_splits.NMG.test"][0], 0.3)

        diffs_zero = diff_configs("base", "base", print_output=False)
        self.assertEqual(diffs_zero, {})

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            val_res = validate_experiments(all_experiments=True, print_output=True)
        self.assertTrue(all(val_res.values()))
        self.assertIn("[OK] experiments/nmg.yaml", buf.getvalue())


class TestRunOutputAndVisualizationArchiving(unittest.TestCase):
    """Verify timestamped run directories, git metadata, logging, and plot saving."""

    def test_run_output_directory_snapshot_tables_and_tee_logger(self) -> None:
        """Verify run dir creation, resolved_config.yaml, CSVs, and terminal log."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, ts_label = create_run_output_directory(tmpdir, "experiments/nmg.yaml")
            self.assertTrue(run_dir.is_dir())
            self.assertTrue(run_dir.name.startswith(f"{ts_label}_nmg"))

            cfg = {"global": {}, "bayesian_opt": {}, "visualization": {}, "denoise": {"denoise_comparison": {}}}
            bind_run_output_directory(cfg, run_dir)
            self.assertEqual(cfg["global"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["bayesian_opt"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["visualization"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["denoise"]["denoise_comparison"]["output_directory"], str(run_dir))

            git_info = get_git_revision_info()
            self.assertIn("git_commit", git_info)
            self.assertIn("version_label", git_info)

            snap = save_resolved_config_snapshot(cfg, run_dir, {"experiment": "nmg", **git_info})
            loaded_snap = yaml.safe_load(snap.read_text(encoding="utf-8"))
            self.assertEqual(loaded_snap["run_metadata"]["experiment"], "nmg")
            self.assertIn("version_label", loaded_snap["run_metadata"])

            written = save_run_metric_tables(run_dir, {"summary": pd.DataFrame([{"a": 1}]), "empty": pd.DataFrame()})
            self.assertEqual([p.name for p in written], ["summary.csv"])

            with TeeTerminalLogger(run_dir / "terminal_output.log"):
                print("hello_run_log")
            self.assertIn("hello_run_log", (run_dir / "terminal_output.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
