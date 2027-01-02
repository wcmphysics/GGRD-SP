"""Unit tests for config loading, overlay resolution, CLI helpers, and run outputs."""

import copy
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import yaml
from pydantic import ValidationError

from utility.config_cli import (
    diff_configs,
    list_experiments,
    show_config,
    validate_experiments,
)
from utility.config_loader import (
    DEFAULT_EXPERIMENTS_DIR,
    load_config,
    load_yaml,
    resolve_experiment_path,
    resolve_pipeline_config,
)
from utility.run_output import (
    TeeTerminalLogger,
    bind_run_output_directory,
    create_run_output_directory,
    get_git_revision_info,
    save_resolved_config_snapshot,
    save_run_metric_tables,
)


class TestConfigLoader(unittest.TestCase):
    """Test suite for YAML loading, overlays, and configuration resolution."""

    base_raw: dict[str, Any]
    base_cfg: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        """Cache base YAML and resolved default config once per class."""
        cls.base_raw = load_yaml("config/config.yaml")
        cls.base_cfg = load_config("config/config.yaml")

    def test_load_yaml_errors(self) -> None:
        """Verify missing, non-mapping, and corrupt YAML files fail loudly."""
        with self.assertRaises(FileNotFoundError):
            load_yaml("nonexistent_path/fake_config.yaml")

        cases = [
            ("- item1\n- item2\n", "must parse to a dictionary"),
            ("key: [unclosed list\n", "Failed to parse YAML"),
        ]
        for content, msg in cases:
            with self.subTest(content=content.strip()):
                with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
                    f.write(content)
                    temp_path = f.name
                try:
                    with self.assertRaises(ValueError) as ctx:
                        load_yaml(temp_path)
                    self.assertIn(msg, str(ctx.exception))
                finally:
                    Path(temp_path).unlink(missing_ok=True)

    def test_load_config_pipeline(self) -> None:
        """Verify config.yaml loads with all required stages and isolated film copies."""
        cfg = self.base_cfg
        for stage in (
            "global",
            "data_generation",
            "pairing",
            "normalization",
            "standardization",
            "splitting",
            "gp_flux",
            "dataset",
            "cost",
            "noise_analysis",
            "denoise",
            "noise_plot",
            "film",
            "bayesian_opt",
            "training",
            "prediction",
            "metrics_report",
        ):
            self.assertIn(stage, cfg)
        self.assertEqual(cfg["pairing"]["source_tool"], cfg["global"]["source_tool"])
        self.assertEqual(cfg["standardization"]["source_tool"], cfg["global"]["source_tool"])
        self.assertTrue(cfg["standardization"]["enabled"])
        self.assertEqual(cfg["training"]["film_config"], cfg["film"])
        self.assertEqual(cfg["prediction"]["film_config"], cfg["film"])
        self.assertIsNot(cfg["training"]["film_config"], cfg["film"])
        self.assertIsNot(cfg["prediction"]["film_config"], cfg["film"])

    def test_resolve_pipeline_config_propagation_and_overrides(self) -> None:
        """Verify global defaults propagate and explicit overrides persist."""
        raw_cfg = {
            "global": {
                "source_tool": "ToolA",
                "target_tool": "ToolB",
                "model_type": "unet",
                "use_sliding_window": True,
                "use_film": True,
                "unified_model": False,
                "example_region": "Ti2p",
            },
            "data_generation": {
                "subjects": {"TiAlC": {"regions": ["Ti2p", "O1s"]}},
                "recipes": {"RCP_A": {"Ti2p": [452.0, 470.0], "O1s": [526.0, 536.0]}},
                "subject_recipes": {"TiAlC": {"RCP_A": {"ToolA": 2, "ToolB": 2}}},
            },
            "dataset": {"source_tool": "CustomTool"},
            "bayesian_opt": {
                "search_space": {"learning_rate": [1e-4, 1e-2], "l2_weight": [0.0, 1e-6, 1e-3]},
            },
        }
        resolved = resolve_pipeline_config(raw_cfg)
        self.assertEqual(resolved["dataset"]["source_tool"], "CustomTool")
        self.assertEqual(resolved["pairing"]["source_tool"], "ToolA")
        self.assertEqual(resolved["pairing"]["target_tool"], "ToolB")
        self.assertTrue(resolved["dataset"]["use_sliding_window"])
        self.assertIn("peak_error_percentage", resolved["metrics_report"]["metrics"])
        self.assertIn(
            "chebyshev_error_peak_normalized_percentage",
            resolved["metrics_report"]["metrics"],
        )
        self.assertIsNot(resolved["training"]["film_config"], resolved["film"])
        self.assertIsNot(resolved["prediction"]["film_config"], resolved["film"])
        resolved["film"]["test_mutability"] = 123
        self.assertNotIn("test_mutability", resolved["training"]["film_config"])
        self.assertEqual(resolved["bayesian_opt"]["search_space"]["learning_rate"], [1e-4, 1e-2])

    def test_quantification_settings_reach_metrics_report(self) -> None:
        """Forward nondefault quantification settings and preserve overrides."""
        raw = copy.deepcopy(self.base_raw)
        raw["global"]["subject"] = "PMG_QC"
        raw["quantification"].update(
            {
                "default_endpoint_strategy": "direct",
                "default_endpoint_average_ev": 0.5,
                "max_iter": 7,
                "tol": 0.02,
                "region_endpoint_config": {
                    "Ti2p": {"strategy": "direct", "energy_endpoints": [450, 470]},
                },
            }
        )
        resolved = resolve_pipeline_config(raw)
        self.assertEqual(
            resolved["metrics_report"]["quantification_config"],
            resolved["quantification"],
        )
        raw.setdefault("metrics_report", {})["quantification_config"] = {"tol": 0.03}
        resolved = resolve_pipeline_config(raw)
        self.assertEqual(resolved["metrics_report"]["quantification_config"]["tol"], 0.03)
        self.assertEqual(resolved["quantification"]["tol"], 0.02)

    def test_single_source_of_truth_propagation(self) -> None:
        """Verify train_config.use_film, global.subject, and cost.l2_weight."""
        raw = copy.deepcopy(self.base_raw)
        raw["training"] = {"train_config": {"use_film": True}}
        raw["global"]["apply_denoise"] = True
        raw["global"]["subject"] = "PMG_QC"
        raw["cost"]["l2_weight"] = 5e-5
        resolved = resolve_pipeline_config(raw)
        self.assertTrue(resolved["film"]["use_film"])
        self.assertTrue(resolved["training"]["use_film"])
        self.assertFalse(resolved["training"]["use_energy_input_channels"])
        self.assertFalse(resolved["training"]["train_config"]["use_energy_input_channels"])
        self.assertTrue(resolved["denoise"]["apply_denoise"])
        self.assertEqual(resolved["denoise"]["subject"], "PMG_QC")
        self.assertEqual(resolved["pairing"]["subject"], "PMG_QC")
        self.assertEqual(resolved["quantification"]["subject"], "PMG_QC")
        self.assertEqual(resolved["training"]["train_config"]["l2_weight"], 5e-5)

        raw["global"]["use_energy_input_channels"] = True
        resolved_e = resolve_pipeline_config(raw)
        self.assertTrue(resolved_e["training"]["use_energy_input_channels"])
        self.assertTrue(resolved_e["training"]["train_config"]["use_energy_input_channels"])

    def test_second_stage_nested_film_and_quantification_propagation(self) -> None:
        """Stage 11 receives isolated film_config and quantification copies."""
        cfg = load_config("experiments/pmg_2nd_stage.yaml", validate=True)
        sec = cfg["second_stage"]
        self.assertIn("film_config", sec)
        self.assertIsNot(sec["film_config"], sec["film"])
        self.assertIsNot(sec["film_config"], cfg["film"])
        self.assertIsNot(sec["prediction"]["film_config"], sec["film_config"])
        self.assertEqual(sec["quantification"], cfg["quantification"])
        self.assertIsNot(sec["quantification"], cfg["quantification"])
        self.assertEqual(sec["metrics_report"]["quantification_config"], cfg["quantification"])
        self.assertIsNot(sec["metrics_report"]["quantification_config"], cfg["quantification"])

    def test_overlay_overrides_model_denoise_and_gp_flux(self) -> None:
        """Experiment overlay must override model YAML, denoise, and gp_flux."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_path = Path(tmpdir) / "custom_exp.yaml"
            overlay = {
                "global": {"model_type": "unet"},
                "training": {"train_config": {"kernel_size": 7, "unet_channel": 48}},
                "denoise": {"method": "wavelet", "regions": ["Ti2p", "Al2p"]},
                "gp_flux": {"kernel": {"composition": "product"}},
                "data_generation": {"subject_recipes": {"NMG_QC": {"NMG_RCP": {"K4": 6, "J5": 6}}}},
                "pairing": {"subject_time_threshold_hours": {"NMG_QC": 12.0}},
                "splitting": {
                    "method": "subject",
                    "subject_splits": {"NMG_QC": {"train": 0.5, "val": 0.2, "test": 0.3}},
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
        self.assertEqual(
            resolve_experiment_path("experiments/pmg_pmg_e.yaml", cli_args=["--headless"]),
            Path("experiments/pmg_pmg_e.yaml"),
        )
        for args, expected in (
            (["--experiment", "nmg"], Path("experiments/nmg.yaml")),
            (["--experiment", "nmg.yaml"], Path("experiments/nmg.yaml")),
            (["--experiment=pmg"], Path("experiments/pmg.yaml")),
            (["--experiment=pmg.yaml"], Path("experiments/pmg.yaml")),
            (["--experiment", "experiments/pmg_pmg_e.yaml"], Path("experiments/pmg_pmg_e.yaml")),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    resolve_experiment_path("experiments/pmg_pmg_e.yaml", cli_args=args),
                    expected,
                )
        with self.assertRaises(FileNotFoundError):
            resolve_experiment_path("experiments/pmg_pmg_e.yaml", cli_args=["--experiment", "nonexistent_exp"])

    def test_standalone_temp_yaml_does_not_backfill_base_config(self) -> None:
        """Temp YAML outside experiments/ must not silently load base config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "incomplete.yaml"
            tmp_path.write_text(yaml.safe_dump({"global": {"model_type": "1homo"}}), encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_config(tmp_path, validate=True)

    def test_resolve_pipeline_config_fails_fast_on_unregistered_subject(self) -> None:
        """Unregistered subject without explicit elements must raise KeyError."""
        raw_cfg: dict[str, Any] = {
            "global": {"source_tool": "K4", "target_tool": "J5"},
            "data_generation": {
                "subjects": {"UNKNOWN_COHORT": {"regions": ["Ti2p", "O1s"]}},
                "recipes": {"RCP_A": {"Ti2p": [452.0, 470.0], "O1s": [526.0, 536.0]}},
                "subject_recipes": {"UNKNOWN_COHORT": {"RCP_A": {"K4": 2, "J5": 2}}},
            },
        }
        with self.assertRaises(KeyError):
            resolve_pipeline_config(raw_cfg)

        raw_cfg["data_generation"]["subjects"]["UNKNOWN_COHORT"]["elements"] = [
            "Ti",
            "O",
        ]
        resolved = resolve_pipeline_config(raw_cfg)
        self.assertEqual(resolved["film"]["subject_elements"]["UNKNOWN_COHORT"], ["O", "Ti"])
        self.assertIsNone(resolved["dataset"].get("regions"))


class TestConfigCliAndRunOutputs(unittest.TestCase):
    """Verify callable config_cli helpers and timestamped run output utilities."""

    def test_list_show_diff_and_validate_single(self) -> None:
        """Verify list, show, diff, and single-experiment validate helpers."""
        exps = list_experiments(print_output=False)
        expected_exps = sorted(p.stem for p in DEFAULT_EXPERIMENTS_DIR.glob("*.yaml"))
        self.assertGreaterEqual(len(expected_exps), 4)
        self.assertEqual(exps, expected_exps)

        resolved = show_config("pmg", print_output=False)
        self.assertEqual(resolved["splitting"]["subject_splits"]["PMG_QC"]["test"], 0.3)

        diffs_vs_base = diff_configs("nmg", print_output=False)
        self.assertIn("splitting.subject_splits.NMG_QC.test", diffs_vs_base)
        self.assertEqual(diffs_vs_base["splitting.subject_splits.NMG_QC.test"][0], 0.3)
        self.assertEqual(diff_configs("base", "base", print_output=False), {})

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            val_res = validate_experiments(target="nmg", print_output=True)
        self.assertEqual(val_res, {"nmg": True})
        self.assertIn("[OK] experiments/nmg.yaml", buf.getvalue())

    def test_run_output_directory_snapshot_tables_and_tee_logger(self) -> None:
        """Verify run dir creation, snapshot, CSV saving, and tee logging."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, ts_label = create_run_output_directory(tmpdir, "experiments/nmg.yaml")
            self.assertTrue(run_dir.is_dir())
            self.assertTrue(run_dir.name.startswith(f"{ts_label}_nmg"))

            cfg: dict[str, Any] = {
                "global": {},
                "bayesian_opt": {},
                "visualization": {},
                "denoise": {"denoise_comparison": {}},
            }
            bind_run_output_directory(cfg, run_dir)
            self.assertEqual(cfg["global"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["bayesian_opt"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["visualization"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["denoise"]["denoise_comparison"]["output_directory"], str(run_dir))

            with patch("utility.run_output.subprocess.run") as mock_git:
                mock_git.return_value.returncode = 0
                mock_git.return_value.stdout = "abc1234\n"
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
            self.assertIn(
                "hello_run_log",
                (run_dir / "terminal_output.log").read_text(encoding="utf-8"),
            )

    def test_replace_dict_paths_cover_stage_and_region_overrides(self) -> None:
        """Override replaces subject_splits, denoise.region_configs, and region_endpoint_config (B10)."""
        from utility.config_io import REPLACE_DICT_PATHS, deep_merge_override

        for expected_path in (
            ("second_stage", "splitting", "subject_splits"),
            ("denoise", "region_configs"),
            ("quantification", "region_endpoint_config"),
        ):
            self.assertIn(expected_path, REPLACE_DICT_PATHS)

        base: dict[str, Any] = {
            "second_stage": {"splitting": {"subject_splits": {"OLD": {"train": 1.0}}}},
            "denoise": {"region_configs": {"Ti2p": {"method": "savitzky_golay"}}},
            "quantification": {"region_endpoint_config": {"Ti2p": {"strategy": "minima"}}},
        }
        override: dict[str, Any] = {
            "second_stage": {"splitting": {"subject_splits": {"NEW": {"test": 1.0}}}},
            "denoise": {"region_configs": {"O1s": {"method": "fourier"}}},
            "quantification": {"region_endpoint_config": {"O1s": {"strategy": "edge"}}},
        }
        merged = deep_merge_override(base, override)
        self.assertEqual(merged["second_stage"]["splitting"]["subject_splits"], {"NEW": {"test": 1.0}})
        self.assertEqual(merged["denoise"]["region_configs"], {"O1s": {"method": "fourier"}})
        self.assertEqual(merged["quantification"]["region_endpoint_config"], {"O1s": {"strategy": "edge"}})


if __name__ == "__main__":
    unittest.main()
