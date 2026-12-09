"""Unit tests for list-driven Bayesian optimization and disk trial logging."""

import csv
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError
import torch

from models.bayesian_opt import optimize_model_hyperparameters, run_ax_search
from models.dataset import SpectrumPairDataset
from models.orchestration import perform_model_training_and_bayesian_optimization
from models.cost import SpectralLoss
from utility.config_loader import MODEL_CONFIG_MAP, load_yaml, merge_dedicated_model_config
from utility.config_schema import BayesianOptConfig, BayesianSearchSpaceConfig


class TestBayesianSearchSpaceSchema(unittest.TestCase):
    """Test Pydantic validation of BayesianSearchSpaceConfig and model YAMLs."""

    def test_search_space_rejects_unknown_empty_and_duplicate_keys(self) -> None:
        """Verify extra='forbid', non-empty lists, and uniqueness checks."""
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(unknown_param=[1, 2])
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(learning_rate=[])
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(kernel_size=[3, 3])
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(l2_weight=[-1e-6, 0.0])
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(aspp_rates=[[2, 4]])  # must have 3 rates

    def test_all_dedicated_model_yamls_validate_bo_search_space(self) -> None:
        """Verify every model YAML config validates under BayesianOptConfig."""
        seen_files: set[str] = set()
        for model_type, filename in MODEL_CONFIG_MAP.items():
            if filename in seen_files:
                continue
            seen_files.add(filename)
            with self.subTest(model_type=model_type, file=filename):
                raw = load_yaml(Path("config") / filename)
                bo_cfg = BayesianOptConfig.model_validate(raw["bayesian_opt"])
                self.assertEqual(bo_cfg.output_directory, "output")
                space = bo_cfg.search_space.model_dump(exclude_none=True)
                self.assertGreater(len(space), 0)

    def test_deep_merge_preserves_model_search_space_defaults(self) -> None:
        """Verify overriding one search_space key preserves sibling defaults."""
        raw_cfg = {
            "global": {"model_type": "resnet"},
            "bayesian_opt": {
                "search_space": {"learning_rate": [0.0005]},
            },
        }
        merge_dedicated_model_config(raw_cfg, "config")
        space = raw_cfg["bayesian_opt"]["search_space"]
        self.assertEqual(space["learning_rate"], [0.0005])
        self.assertIn("kernel_size", space)
        self.assertIn("resnet_channel", space)

    def test_default_seed_is_none_and_unseeded_bo_runs(self) -> None:
        """Verify BayesianOptConfig defaults seed to None for random BO."""
        self.assertIsNone(BayesianOptConfig().seed)


class TestListDrivenBayesianOptimization(unittest.TestCase):
    """Test 1-value fixed overrides, multi-value search, list-of-lists, and logs."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build lightweight synthetic datasets for BO tests."""
        rng = np.random.default_rng(7)
        x = rng.uniform(1.0, 10.0, size=(6, 32)).astype(np.float32)
        y = (x * 1.05).astype(np.float32)
        cls.dataset = SpectrumPairDataset(x, y)

    def test_single_value_lists_fixed_and_all_fixed_skips_ax(self) -> None:
        """Verify 1-element lists are fixed and all-fixed skips Ax cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            res = optimize_model_hyperparameters(
                self.dataset,
                self.dataset,
                config={
                    "model_type": "resnet",
                    "num_trials": 3,
                    "epochs_per_trial": 1,
                    "output_directory": tmpdir,
                    "search_space": {
                        "learning_rate": [0.0005],
                        "l2_weight": [0.0],
                        "batch_size": [3],
                        "dropout": [0.1],
                        "kernel_size": [3],
                        "resnet_channel": [8],
                        "num_layers": [2],
                    },
                },
            )
            self.assertIsNone(res["ax_client"])
            self.assertEqual(res["trials_data"], [])
            self.assertEqual(res["best_parameters"]["l2_weight"], 0.0)
            self.assertEqual(res["best_parameters"]["learning_rate"], 0.0005)
            json_data = json.loads(
                Path(res["log_paths"]["json"]).read_text(encoding="utf-8")
            )
            self.assertEqual(json_data["status"], "skipped_all_fixed")

    def test_mixed_types_and_list_of_lists_search(self) -> None:
        """Verify float (with 0.0), bool, int, and list-of-lists search."""
        with tempfile.TemporaryDirectory() as tmpdir:
            res = optimize_model_hyperparameters(
                self.dataset,
                self.dataset,
                config={
                    "model_type": "inception_time",
                    "num_trials": 3,
                    "epochs_per_trial": 1,
                    "output_directory": tmpdir,
                    "seed": 42,
                    "search_space": {
                        "learning_rate": [1e-4, 1e-3, 1e-2],
                        "l2_weight": [0.0, 1e-5, 1e-3],
                        "batch_size": [3],
                        "inception_channel": [4],
                        "bottleneck_channels": [4],
                        "kernel_sizes": [[3, 5], [3, 7, 11]],
                        "num_blocks": [1],
                        "modules_per_block": [1],
                        "use_bottleneck": [True],
                        "shortcut": [True, False],
                    },
                },
            )
            self.assertEqual(len(res["trials_data"]), 3)
            best = res["best_parameters"]
            self.assertIn(best["kernel_sizes"], ([3, 5], [3, 7, 11]))
            self.assertIn(best["shortcut"], (True, False))
            self.assertIn(best["l2_weight"], (0.0, 1e-5, 1e-3))
            self.assertIn(best["learning_rate"], (1e-4, 1e-3, 1e-2))

            csv_path = Path(res["log_paths"]["csv"])
            json_path = Path(res["log_paths"]["json"])
            self.assertRegex(
                json_path.name,
                r"^\d{8}_\d{6}(?:_\d+)?_bo_results_inception_time_all\.json$",
            )
            self.assertRegex(
                csv_path.name,
                r"^\d{8}_\d{6}(?:_\d+)?_bo_trials_inception_time_all\.csv$",
            )
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertIn("train_loss", row)
                self.assertTrue(float(row["train_loss"]) > 0.0)

    def test_partially_conflicting_grid_logs_invalid_without_crash(self) -> None:
        """Verify incompatible sampled pairs are logged and valid ones run."""
        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                res = optimize_model_hyperparameters(
                    self.dataset,
                    self.dataset,
                    config={
                        "model_type": "resnet",
                        "use_sliding_window": True,
                        "num_trials": 4,
                        "epochs_per_trial": 1,
                        "output_directory": tmpdir,
                        "verbose": True,
                        "seed": 42,
                        "dropout": 0.0,
                        "use_batch_norm": True,
                        "padding_mode": "reflect",
                        "use_film": False,
                        "search_space": {
                            "window_size": [9, 15],
                            "stride": [6, 12],
                            "kernel_size": [3],
                            "resnet_channel": [8],
                            "num_layers": [2],
                            "batch_size": [4],
                        },
                    },
                )
            output_text = buf.getvalue()
            # Only 3 of 4 combinations are valid (stride=12 > window_size=9 invalid).
            self.assertIn("Exploring 3/3 valid combinations (100.00%)", output_text)
            self.assertIn("% valid)", output_text)
            self.assertIn("Train Loss:", output_text)
            json_data = json.loads(
                Path(res["log_paths"]["json"]).read_text(encoding="utf-8")
            )
            self.assertEqual(json_data["total_valid_combinations"], 3)
            self.assertEqual(json_data["num_trials_executed"], 3)
            self.assertAlmostEqual(json_data["explored_valid_percentage"], 100.0)
            self.assertEqual(len(res["trials_data"]), 3)
            self.assertIsNotNone(res["trials_data"][0]["train_loss"])
            self.assertEqual(
                json_data["num_trials_recorded"], len(json_data["trials"])
            )
            self.assertLessEqual(
                res["best_parameters"]["stride"],
                res["best_parameters"]["window_size"],
            )

    def test_per_trial_flush_survives_mid_run_exception(self) -> None:
        """Verify completed trials are already on disk if a later trial fails."""
        call_count = 0

        def _flaky_train(train_ds, val_ds, config):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("Simulated mid-BO crash!")
            return {"best_val_loss": 0.01 * call_count, "best_epoch": 1}

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("models.trainer.train_model_region", side_effect=_flaky_train):
                res = optimize_model_hyperparameters(
                    self.dataset,
                    self.dataset,
                    config={
                        "model_type": "resnet",
                        "num_trials": 2,
                        "epochs_per_trial": 1,
                        "output_directory": tmpdir,
                        "seed": 42,
                        "search_space": {
                            "kernel_size": [3, 5],
                            "resnet_channel": [8],
                            "num_layers": [2],
                        },
                    },
                )
            json_data = json.loads(
                Path(res["log_paths"]["json"]).read_text(encoding="utf-8")
            )
            statuses = [t["status"] for t in json_data["trials"]]
            self.assertEqual(statuses, ["completed", "failed"])
            self.assertAlmostEqual(json_data["best_val_loss"], 0.01)

    def test_timestamped_runs_do_not_overwrite_previous_files(self) -> None:
        """Verify consecutive BO runs produce distinct timestamped files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "model_type": "resnet",
                "num_trials": 1,
                "epochs_per_trial": 1,
                "output_directory": tmpdir,
                "dropout": 0.0,
                "use_batch_norm": True,
                "padding_mode": "reflect",
                "use_film": False,
                "search_space": {
                    "kernel_size": [3],
                    "resnet_channel": [8],
                    "num_layers": [2],
                },
            }
            res1 = optimize_model_hyperparameters(self.dataset, self.dataset, cfg)
            res2 = optimize_model_hyperparameters(self.dataset, self.dataset, cfg)
            self.assertNotEqual(res1["log_paths"]["json"], res2["log_paths"]["json"])
            self.assertNotEqual(res1["log_paths"]["csv"], res2["log_paths"]["csv"])
            self.assertTrue(Path(res1["log_paths"]["json"]).is_file())
            self.assertTrue(Path(res2["log_paths"]["json"]).is_file())

    def test_use_film_and_film_shortcut_search_guards(self) -> None:
        """Verify use_film & film_shortcut BO search and compatibility checks."""
        rng = np.random.default_rng(11)
        x = rng.uniform(1.0, 10.0, size=(6, 32)).astype(np.float32)
        y = (x * 1.05).astype(np.float32)
        meta = [
            {
                "die_one_hot": np.eye(3, dtype=np.float32)[i % 3],
                "source_tool_one_hot": np.array([1.0, 0.0], dtype=np.float32),
                "target_tool_one_hot": np.array([0.0, 1.0], dtype=np.float32),
                "time_standardized": float(i) * 0.1,
                "total_flux_single_die_standardized": float(i) * 0.1,
                "region_one_hot": np.eye(2, dtype=np.float32)[0],
                "relative_intensity_single_region": 0.5,
                "energy_bounds": np.array([0.45, 0.47], dtype=np.float32),
            }
            for i in range(6)
        ]
        ds = SpectrumPairDataset(x, y, metadata=meta)
        film_opts = {
            "num_dies": 3,
            "num_tools": 2,
            "num_regions": 2,
            "hidden_dim": 8,
            "encode_die": True,
            "encode_tool": True,
            "encode_flux": True,
            "encode_time": True,
            "encode_energy": True,
            "encode_region": True,
            "encode_relative_intensity": True,
            "encode_elements": False,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            res = optimize_model_hyperparameters(
                ds,
                ds,
                config={
                    "model_type": "unet",
                    "num_trials": 4,
                    "epochs_per_trial": 1,
                    "output_directory": tmpdir,
                    "seed": 42,
                    "dropout": 0.0,
                    "use_batch_norm": True,
                    "padding_mode": "reflect",
                    **film_opts,
                    "search_space": {
                        "use_film": [True, False],
                        "film_shortcut": [True, False],
                        "shortcut": [True],
                        "kernel_size": [3],
                        "unet_channel": [8],
                        "depth": [2],
                        "batch_size": [3],
                    },
                },
            )
            # Only 3 of 4 combinations are valid (use_film=False & film_shortcut=True invalid).
            json_data = json.loads(
                Path(res["log_paths"]["json"]).read_text(encoding="utf-8")
            )
            self.assertEqual(json_data["total_valid_combinations"], 3)
            self.assertEqual(json_data["num_trials_executed"], 3)
            self.assertAlmostEqual(json_data["explored_valid_percentage"], 100.0)
            self.assertEqual(len(res["trials_data"]), 3)

            with self.assertRaisesRegex(ValueError, "No valid parameter"):
                optimize_model_hyperparameters(
                    ds,
                    ds,
                    config={
                        "model_type": "resnet",
                        "num_trials": 1,
                        "epochs_per_trial": 1,
                        "output_directory": tmpdir,
                        "dropout": 0.0,
                        "use_batch_norm": True,
                        "padding_mode": "reflect",
                        **film_opts,
                        "search_space": {
                            "use_film": [True],
                            "film_shortcut": [True],
                            "shortcut": [False],
                            "kernel_size": [3, 5],
                            "resnet_channel": [8],
                            "num_layers": [2],
                        },
                    },
                )

    def test_hierarchical_tree_and_deduplication_explore_all_unique_configs(
        self,
    ) -> None:
        """Verify Tree 1 hierarchy (4 & 6 valid configs), deduplication, and max_attempts."""
        rng = np.random.default_rng(19)
        x = rng.uniform(1.0, 10.0, size=(6, 32)).astype(np.float32)
        y = (x * 1.05).astype(np.float32)
        meta = [
            {
                "die_one_hot": np.eye(3, dtype=np.float32)[i % 3],
                "source_tool_one_hot": np.array([1.0, 0.0], dtype=np.float32),
                "target_tool_one_hot": np.array([0.0, 1.0], dtype=np.float32),
                "time_standardized": float(i) * 0.1,
                "total_flux_single_die_standardized": float(i) * 0.1,
                "region_one_hot": np.eye(2, dtype=np.float32)[0],
                "relative_intensity_single_region": 0.5,
                "energy_bounds": np.array([0.45, 0.47], dtype=np.float32),
            }
            for i in range(6)
        ]
        ds = SpectrumPairDataset(x, y, metadata=meta)
        base_cfg = {
            "model_type": "unet",
            "epochs_per_trial": 1,
            "seed": 42,
            "dropout": 0.0,
            "use_batch_norm": True,
            "padding_mode": "reflect",
            "num_dies": 3,
            "num_tools": 2,
            "num_regions": 2,
            "hidden_dim": 8,
            "encode_die": True,
            "encode_tool": True,
            "encode_flux": True,
            "encode_time": True,
            "encode_energy": True,
            "encode_region": True,
            "encode_relative_intensity": True,
            "encode_elements": False,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            # All 4 flags searched -> 6 distinct valid combinations.
            res6 = optimize_model_hyperparameters(
                ds,
                ds,
                config={
                    **base_cfg,
                    "num_trials": 6,
                    "max_attempts": 12,
                    "output_directory": tmpdir,
                    "search_space": {
                        "shortcut": [True, False],
                        "use_film": [True, False],
                        "film_shortcut": [True, False],
                        "film_internal_layers": [True, False],
                        "kernel_size": [3],
                        "unet_channel": [8],
                        "depth": [2],
                        "batch_size": [3],
                    },
                },
            )
            json_data = json.loads(
                Path(res6["log_paths"]["json"]).read_text(encoding="utf-8")
            )
            self.assertEqual(json_data["total_valid_combinations"], 6)
            self.assertEqual(json_data["num_trials_executed"], 6)
            self.assertAlmostEqual(json_data["explored_valid_percentage"], 100.0)
            self.assertNotIn("_shortcut_use_film", res6["best_parameters"])
            seen_tuples = {
                (
                    t["parameters"]["shortcut"],
                    t["parameters"]["use_film"],
                    t["parameters"]["film_shortcut"],
                    t["parameters"]["film_internal_layers"],
                )
                for t in res6["trials_data"]
            }
            self.assertEqual(len(seen_tuples), 6)
            self.assertTrue(
                all(t["status"] == "completed" for t in json_data["trials"])
            )

            # max_attempts=2 stops cleanly after 2 attempts.
            res_capped = optimize_model_hyperparameters(
                ds,
                ds,
                config={
                    **base_cfg,
                    "num_trials": 6,
                    "max_attempts": 2,
                    "output_directory": tmpdir,
                    "search_space": {
                        "shortcut": [True, False],
                        "use_film": [True, False],
                        "film_shortcut": [True, False],
                        "film_internal_layers": [True, False],
                        "kernel_size": [3],
                        "unet_channel": [8],
                        "depth": [2],
                        "batch_size": [3],
                    },
                },
            )
            self.assertEqual(len(res_capped["trials_data"]), 2)


if __name__ == "__main__":
    unittest.main()
