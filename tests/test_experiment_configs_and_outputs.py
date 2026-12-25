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
from utility.config_loader import DEFAULT_CONFIG_DIR, load_config, resolve_experiment_path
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
        """Every config/*.yaml overlay and config/base/ model YAML validates."""
        from schemas.model_specs import MODEL_CONFIG_MAP
        from schemas.training import BayesianOptConfig
        from utility.config_io import load_model_yaml

        exp_files = sorted(DEFAULT_CONFIG_DIR.glob("*.yaml"))
        self.assertGreaterEqual(len(exp_files), 4)
        for exp_path in exp_files:
            with self.subTest(experiment=exp_path.name):
                cfg = load_config(exp_path, validate=True)
                self.assertIn("data_generation", cfg)
                self.assertIn("splitting", cfg)

        for model_type, filename in MODEL_CONFIG_MAP.items():
            with self.subTest(model_type=model_type, file=filename):
                raw = load_model_yaml(DEFAULT_CONFIG_DIR / "base" / filename)
                bo_cfg = BayesianOptConfig.model_validate(raw["bayesian_opt"])
                self.assertGreater(
                    len(bo_cfg.search_space.model_dump(exclude_none=True)), 0
                )

    def test_single_material_pmg_and_nmg_split_ratios_and_isolation(self) -> None:
        """pmg.yaml and nmg.yaml must use 0.5/0.2/0.3 and isolate materials."""
        pmg_cfg = load_config("config/pmg.yaml", validate=True)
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

        nmg_cfg = load_config("config/nmg.yaml", validate=True)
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
            cfg = load_config(exp_path, base_dir="config/base", validate=True)
            self.assertEqual(cfg["training"]["model_type"], "unet")
            self.assertEqual(cfg["training"]["train_config"]["kernel_size"], 7)
            self.assertEqual(cfg["training"]["train_config"]["unet_channel"], 48)
            self.assertEqual(cfg["denoise"]["method"], "wavelet")
            self.assertEqual(cfg["denoise"]["regions"], ["Ti2p", "Al2p"])
            self.assertEqual(cfg["gp_flux"]["kernel"]["composition"], "product")

    def test_resolve_experiment_path_cli_override_and_default(self) -> None:
        """resolve_experiment_path uses explicit default unless --experiment is set."""
        default_p = resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--headless"])
        self.assertEqual(default_p, Path("config/pmg_pmg_e.yaml"))

        cli_p = resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--experiment", "nmg"])
        self.assertEqual(cli_p, Path("config/nmg.yaml"))

        eq_p = resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--experiment=pmg"])
        self.assertEqual(eq_p, Path("config/pmg.yaml"))

        with self.assertRaises(FileNotFoundError):
            resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--experiment", "nonexistent_exp"])


class TestConfigCliAndNotebookHelpers(unittest.TestCase):
    """Verify callable Python/notebook helpers in utility.config_cli."""

    def test_list_show_diff_and_validate(self) -> None:
        """list, show, diff (vs base and vs exp), and validate work via Python API."""
        exps = list_experiments(print_output=False)
        expected_exps = sorted(p.stem for p in DEFAULT_CONFIG_DIR.glob("*.yaml"))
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
        self.assertIn("[OK] config/nmg.yaml", buf.getvalue())


class TestRunOutputAndVisualizationArchiving(unittest.TestCase):
    """Verify timestamped run directories, git metadata, logging, and plot saving."""

    def test_run_output_directory_snapshot_tables_and_tee_logger(self) -> None:
        """Verify run dir creation, resolved_config.yaml, CSVs, and terminal log."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, ts_label = create_run_output_directory(tmpdir, "config/nmg.yaml")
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
