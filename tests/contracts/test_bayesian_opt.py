"""Unit tests for list-driven Bayesian optimization and disk trial logging."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from models.bayesian_opt import optimize_model_hyperparameters
from models.bo_recorder import BayesianOptTrialRecorder
from models.dataset import SpectrumPairDataset
from schemas.contracts import BayesianOptResult, RegionTrainResult
from schemas.training import BayesianOptConfig, BayesianSearchSpaceConfig


class TestBayesianSearchSpaceSchema(unittest.TestCase):
    """Test Pydantic validation of BayesianSearchSpaceConfig and model YAMLs."""

    def test_search_space_rejects_unknown_empty_and_duplicate_keys(self) -> None:
        """Verify extra='forbid', non-empty lists, and uniqueness checks."""
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig.model_validate({"unknown_param": [1, 2]})
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(learning_rate=[])
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(kernel_size=[3, 3])
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(l2_weight=[-1e-6, 0.0])
        with self.assertRaises(ValidationError):
            BayesianSearchSpaceConfig(aspp_rates=[[2, 4]])  # must have 3 rates

    def test_default_seed_is_none_and_unseeded_bo_runs(self) -> None:
        """Verify BayesianOptConfig defaults seed to None for random BO."""
        self.assertIsNone(BayesianOptConfig().seed)


class _FakeAxClient:
    """Deterministic in-memory stand-in for AxClient avoiding ax import overhead."""

    def __init__(
        self,
        search_params: list[dict[str, Any]],
        seed: int | None = None,
    ) -> None:
        """Store parameter specs and initialize deterministic RNG."""
        self._params = search_params
        self._rng = np.random.default_rng(0 if seed is None else seed)
        self._next_id = 0
        self._trials: dict[int, dict[str, Any]] = {}
        self._results: dict[int, float] = {}

    def _sample(self) -> dict[str, Any]:
        """Sample one parameter dictionary respecting Ax choice/range specs."""
        out: dict[str, Any] = {}
        for p in self._params:
            name = str(p["name"])
            if p.get("type") == "choice":
                values = list(p["values"])
                out[name] = values[int(self._rng.integers(len(values)))]
            else:
                lo, hi = p["bounds"]
                out[name] = float(self._rng.uniform(float(lo), float(hi)))
        return out

    def get_next_trial(self) -> tuple[dict[str, Any], int]:
        """Generate and register a new trial parameter dictionary."""
        tid = self._next_id
        self._next_id += 1
        params = self._sample()
        self._trials[tid] = params
        return dict(params), tid

    def attach_trial(self, parameters: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Attach an explicit parameter dictionary as a new trial."""
        tid = self._next_id
        self._next_id += 1
        self._trials[tid] = dict(parameters)
        return dict(parameters), tid

    def complete_trial(self, trial_index: int, raw_data: dict[str, Any]) -> None:
        """Record a completed trial objective value."""
        self._results[trial_index] = float(raw_data["val_loss"])

    def log_trial_failure(self, trial_index: int) -> None:
        """Mark a trial as failed without recording an objective value."""
        del trial_index

    def abandon_trial(self, trial_index: int, reason: str | None = None) -> None:
        """Mark an invalid/duplicate trial as abandoned."""
        del trial_index, reason

    def get_best_parameters(
        self,
        use_model_predictions: bool = False,
    ) -> tuple[dict[str, Any], tuple[dict[str, float], dict[str, dict[str, float]]]]:
        """Return parameters of the lowest-loss completed trial."""
        del use_model_predictions
        if not self._results:
            raise ValueError("No completed trials recorded.")
        best_id = min(self._results, key=lambda k: self._results[k])
        best_val = self._results[best_id]
        return dict(self._trials[best_id]), ({"val_loss": best_val}, {"val_loss": {"val_loss": 0.0}})


def _make_fake_ax_client(
    cfg: dict[str, Any],
    search_params: list[dict[str, Any]],
    seed: int | None,
    verbose: bool,
) -> _FakeAxClient:
    """Factory matching models.bayesian_opt._create_ax_client signature."""
    del cfg, verbose
    return _FakeAxClient(search_params, seed=seed)


class TestListDrivenBayesianOptimization(unittest.TestCase):
    """Test 1-value fixed overrides, multi-value search, list-of-lists, and logs."""

    dataset: SpectrumPairDataset
    _ax_patcher: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Build lightweight synthetic datasets and patch AxClient factory."""
        rng = np.random.default_rng(7)
        x = rng.uniform(1.0, 10.0, size=(6, 32)).astype(np.float32)
        y = (x * 1.05).astype(np.float32)
        cls.dataset = SpectrumPairDataset(x, y)
        cls._ax_patcher = patch(
            "models.bayesian_opt._create_ax_client",
            side_effect=_make_fake_ax_client,
        )
        cls._ax_patcher.start()

    @classmethod
    def tearDownClass(cls) -> None:
        """Stop AxClient factory patch after BO contract tests."""
        cls._ax_patcher.stop()

    def _make_recorder(self, tmpdir: str, model_type: str = "resnet", region: str = "all") -> BayesianOptTrialRecorder:
        """Create a TrialObserver disk recorder for BO contract verification."""
        return BayesianOptTrialRecorder(tmpdir, model_type=model_type, region=region)

    def test_single_value_lists_fixed_and_all_fixed_skips_ax(self) -> None:
        """Verify 1-element lists are fixed and all-fixed skips Ax cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = self._make_recorder(tmpdir)
            res = optimize_model_hyperparameters(
                self.dataset,
                self.dataset,
                config={
                    "model_type": "resnet",
                    "num_trials": 3,
                    "epochs_per_trial": 1,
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
                observer=rec,
            )
            self.assertIsInstance(res, BayesianOptResult)
            self.assertIsNone(res.metadata["ax_client"])
            self.assertEqual(res.trials, ())
            self.assertEqual(res.best_params["l2_weight"], 0.0)
            self.assertEqual(res.best_params["learning_rate"], 0.0005)
            json_data = json.loads(Path(res.metadata["log_paths"]["json"]).read_text(encoding="utf-8"))
            self.assertEqual(json_data["status"], "skipped_all_fixed")

    def test_mixed_types_and_list_of_lists_search(self) -> None:
        """Verify float (with 0.0), bool, int, and list-of-lists search."""

        def _stub_inception(_tr: object, _va: object, config: dict[str, object]) -> RegionTrainResult:
            del config
            return RegionTrainResult(
                model=None,
                best_val_loss=0.04,
                best_epoch=1,
                history={"train_loss": [0.05], "val_loss": [0.04]},
                config={},
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            rec = self._make_recorder(tmpdir, model_type="inception_time")
            with patch("models.trainer.train_model_region", side_effect=_stub_inception):
                res = optimize_model_hyperparameters(
                    self.dataset,
                    self.dataset,
                    config={
                        "model_type": "inception_time",
                        "num_trials": 2,
                        "epochs_per_trial": 1,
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
                    observer=rec,
                )
            self.assertEqual(len(res.trials), 2)
            best = res.best_params
            self.assertIn(best["kernel_sizes"], ([3, 5], [3, 7, 11]))
            self.assertIn(best["shortcut"], (True, False))
            self.assertIn(best["l2_weight"], (0.0, 1e-5, 1e-3))
            self.assertIn(best["learning_rate"], (1e-4, 1e-3, 1e-2))

            csv_path = Path(res.metadata["log_paths"]["csv"])
            json_path = Path(res.metadata["log_paths"]["json"])
            self.assertRegex(
                json_path.name,
                r"^bo_results_inception_time_all(?:_\d+)?\.json$",
            )
            self.assertRegex(
                csv_path.name,
                r"^bo_trials_inception_time_all(?:_\d+)?\.csv$",
            )
            with open(csv_path, encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertIn("train_loss", row)
                self.assertTrue(float(row["train_loss"]) > 0.0)

    def test_partially_conflicting_grid_logs_invalid_without_crash(self) -> None:
        """Verify incompatible sampled pairs are logged and valid ones run."""

        def _stub_train(_tr: object, _va: object, config: dict[str, object]) -> RegionTrainResult:
            del config
            return RegionTrainResult(
                model=None,
                best_val_loss=0.05,
                best_epoch=1,
                history={"train_loss": [0.04], "val_loss": [0.05]},
                config={},
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            rec = self._make_recorder(tmpdir)
            with (
                patch("sys.stdout", buf),
                patch("models.trainer.train_model_region", side_effect=_stub_train),
            ):
                res = optimize_model_hyperparameters(
                    self.dataset,
                    self.dataset,
                    config={
                        "model_type": "resnet",
                        "use_sliding_window": True,
                        "num_trials": 4,
                        "epochs_per_trial": 1,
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
                    observer=rec,
                )
            output_text = buf.getvalue()
            # Only 3 of 4 combinations are valid (stride=12 > window_size=9 invalid).
            self.assertIn("Exploring 3/3 valid combinations (100.00%)", output_text)
            self.assertIn("% valid)", output_text)
            self.assertIn("Train Loss:", output_text)
            json_data = json.loads(Path(res.metadata["log_paths"]["json"]).read_text(encoding="utf-8"))
            self.assertEqual(json_data["total_valid_combinations"], 3)
            self.assertEqual(json_data["num_trials_executed"], 3)
            self.assertAlmostEqual(json_data["explored_valid_percentage"], 100.0)
            self.assertEqual(len(res.trials), 3)
            self.assertIsNotNone(res.trials[0]["train_loss"])
            self.assertEqual(json_data["num_trials_recorded"], len(json_data["trials"]))
            self.assertLessEqual(
                res.best_params["stride"],
                res.best_params["window_size"],
            )

    def test_per_trial_flush_survives_mid_run_exception(self) -> None:
        """Verify completed trials are already on disk if a later trial fails."""
        call_count = 0

        def _flaky_train(train_ds: object, val_ds: object, config: dict[str, object]) -> RegionTrainResult:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("Simulated mid-BO crash!")
            return RegionTrainResult(
                model=None,
                best_val_loss=0.01 * call_count,
                best_epoch=1,
                history={},
                config={},
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            rec = self._make_recorder(tmpdir)
            with patch("models.trainer.train_model_region", side_effect=_flaky_train):
                res = optimize_model_hyperparameters(
                    self.dataset,
                    self.dataset,
                    config={
                        "model_type": "resnet",
                        "num_trials": 2,
                        "epochs_per_trial": 1,
                        "seed": 42,
                        "search_space": {
                            "kernel_size": [3, 5],
                            "resnet_channel": [8],
                            "num_layers": [2],
                        },
                    },
                    observer=rec,
                )
            json_data = json.loads(Path(res.metadata["log_paths"]["json"]).read_text(encoding="utf-8"))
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
            res1 = optimize_model_hyperparameters(self.dataset, self.dataset, cfg, observer=self._make_recorder(tmpdir))
            res2 = optimize_model_hyperparameters(self.dataset, self.dataset, cfg, observer=self._make_recorder(tmpdir))
            self.assertNotEqual(res1.metadata["log_paths"]["json"], res2.metadata["log_paths"]["json"])
            self.assertNotEqual(res1.metadata["log_paths"]["csv"], res2.metadata["log_paths"]["csv"])
            self.assertTrue(Path(res1.metadata["log_paths"]["json"]).is_file())
            self.assertTrue(Path(res2.metadata["log_paths"]["json"]).is_file())

    def test_use_film_and_film_shortcut_search_guards(self) -> None:
        """Verify use_film & film_shortcut BO search and compatibility checks."""
        rng = np.random.default_rng(11)
        x = rng.uniform(1.0, 10.0, size=(6, 32)).astype(np.float32)
        y = (x * 1.05).astype(np.float32)
        meta = [
            {
                "die_index": i % 3,
                "source_tool_index": 0,
                "target_tool_index": 1,
                "time_standardized": float(i) * 0.1,
                "total_flux_single_die_standardized": float(i) * 0.1,
                "region_index": 0,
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
            from schemas.contracts import RegionTrainResult

            def _stub_guard(_tr: object, _va: object, config: dict[str, object]) -> RegionTrainResult:
                del config
                return RegionTrainResult(
                    model=None,
                    best_val_loss=0.02,
                    best_epoch=1,
                    history={"train_loss": [0.02], "val_loss": [0.02]},
                    config={},
                )

            with patch("models.trainer.train_model_region", side_effect=_stub_guard):
                res = optimize_model_hyperparameters(
                    ds,
                    ds,
                    config={
                        "model_type": "unet",
                        "num_trials": 4,
                        "epochs_per_trial": 1,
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
                    observer=self._make_recorder(tmpdir, model_type="unet"),
                )
            # Only 3 of 4 combinations are valid (use_film=False & film_shortcut=True invalid).
            json_data = json.loads(Path(res.metadata["log_paths"]["json"]).read_text(encoding="utf-8"))
            self.assertEqual(json_data["total_valid_combinations"], 3)
            self.assertEqual(json_data["num_trials_executed"], 3)
            self.assertAlmostEqual(json_data["explored_valid_percentage"], 100.0)
            self.assertEqual(len(res.trials), 3)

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
                "die_index": i % 3,
                "source_tool_index": 0,
                "target_tool_index": 1,
                "time_standardized": float(i) * 0.1,
                "total_flux_single_die_standardized": float(i) * 0.1,
                "region_index": 0,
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
            from schemas.contracts import RegionTrainResult

            def _stub_tree(_tr: object, _va: object, config: dict[str, object]) -> RegionTrainResult:
                del config
                return RegionTrainResult(
                    model=None,
                    best_val_loss=0.03,
                    best_epoch=1,
                    history={"train_loss": [0.03], "val_loss": [0.03]},
                    config={},
                )

            # All 4 flags searched -> 6 distinct valid combinations.
            with patch("models.trainer.train_model_region", side_effect=_stub_tree):
                res6 = optimize_model_hyperparameters(
                    ds,
                    ds,
                    config={
                        **base_cfg,
                        "num_trials": 6,
                        "max_attempts": 12,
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
                    observer=self._make_recorder(tmpdir, model_type="unet"),
                )
            json_data = json.loads(Path(res6.metadata["log_paths"]["json"]).read_text(encoding="utf-8"))
            self.assertEqual(json_data["total_valid_combinations"], 6)
            self.assertEqual(json_data["num_trials_executed"], 6)
            self.assertAlmostEqual(json_data["explored_valid_percentage"], 100.0)
            self.assertNotIn("_shortcut_use_film", res6.best_params)
            seen_tuples = {
                (
                    t["parameters"]["shortcut"],
                    t["parameters"]["use_film"],
                    t["parameters"]["film_shortcut"],
                    t["parameters"]["film_internal_layers"],
                )
                for t in res6.trials
            }
            self.assertEqual(len(seen_tuples), 6)
            self.assertTrue(all(t["status"] == "completed" for t in json_data["trials"]))

            # max_attempts=2 stops cleanly after 2 attempts.
            with patch("models.trainer.train_model_region", side_effect=_stub_tree):
                res_capped = optimize_model_hyperparameters(
                    ds,
                    ds,
                    config={
                        **base_cfg,
                        "num_trials": 6,
                        "max_attempts": 2,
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
                    observer=self._make_recorder(tmpdir, model_type="unet"),
                )
            self.assertEqual(len(res_capped.trials), 2)

    def test_partition_search_space_warns_on_unsupported_key(self) -> None:
        """Unsupported keys warn and unknown model_type fails fast."""
        from models.bo_search_space import (
            partition_search_space,
            resolve_active_search_keys,
        )

        with self.assertRaises(ValueError):
            resolve_active_search_keys("nonexistent_arch", False)
        with self.assertWarnsRegex(UserWarning, "Ignoring unsupported search_space key 'unet_channel'"):
            fixed, searched = partition_search_space(
                {"learning_rate": [1e-3], "unet_channel": [8, 16]},
                model_type="resnet",
                use_sw=False,
            )
        self.assertEqual(fixed, {"learning_rate": 1e-3})
        self.assertEqual(searched, {})

    def test_phase6_tuple_keys_1homo_mlp_dedup_csv_and_sw_reuse(self) -> None:
        """Verify tuple keys, 1homo MLP combo collapse (12->7), append CSV, and SW reuse."""
        import csv
        from unittest.mock import patch

        import torch

        from models.bayesian_opt import _make_sw_cached_train_fn
        from models.bo_recorder import BayesianOptTrialRecorder
        from models.bo_search_space import (
            canonical_param_key,
            enumerate_valid_combinations,
            partition_search_space,
        )
        from models.dataset import SpectrumPatchDataset

        # Tuple keys distinguish bool True/False from int 1/0.
        k_bool = canonical_param_key({"a": True}, ["a"], already_canonical=True)
        k_int = canonical_param_key({"a": 1}, ["a"], already_canonical=True)
        self.assertIsInstance(k_bool, tuple)
        self.assertNotEqual(k_bool, k_int)

        # Inline 1homo search space collapses unused poly degrees in mlp mode.
        inline_space = {
            "energy_curve_mode": ["chebyshev", "mlp"],
            "shift_polynomial_degree": [1, 2, 3],
            "gain_polynomial_degree": [1, 2],
            "micro_refinement_type": ["none"],
        }
        fixed, searched = partition_search_space(inline_space, "1homo", False)
        _, n_valid, n_total = enumerate_valid_combinations({}, fixed, searched, "1homo", 100, False)
        # 2 * 3 * 2 = 12 total; chebyshev gives 6 + mlp collapses to 1 -> 7 valid.
        self.assertEqual(n_total, 12)
        self.assertEqual(n_valid, 7)

        # Append-only CSV writes header once + each recorded row cleanly.
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = BayesianOptTrialRecorder(
                tmpdir,
                model_type="resnet",
                region="Ti2p",
                config={
                    "fixed_parameters": {"batch_size": 8},
                    "search_space": {"learning_rate": [1e-3, 1e-4]},
                    "num_trials_requested": 2,
                    "total_valid_combinations": 2,
                    "epochs_per_trial": 1,
                },
            )
            rec.write_initial()
            for idx, lr in enumerate((1e-3, 1e-4), start=1):
                rec.record_trial(
                    {
                        "trial_number": idx,
                        "trial_id": idx - 1,
                        "status": "completed",
                        "parameters": {"learning_rate": lr},
                        "train_loss": 0.1 * idx,
                        "val_loss": 0.2 * idx,
                        "best_epoch": 1,
                        "is_best_so_far": idx == 1,
                        "elapsed_seconds": 0.5,
                        "error": None,
                    },
                    {"learning_rate": 1e-3},
                    0.2,
                )
            with open(rec.csv_path, encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["trial_number"] for r in rows], ["1", "2"])

        # SW patch cache reuses SpectrumPatchDataset for identical (ws, stride).
        ds_pair = SpectrumPairDataset(torch.randn(2, 16), torch.randn(2, 16))
        seen_ds: list[Any] = []

        def _fake_train(train_dataset: Any, val_dataset: Any, config: dict[str, Any]) -> RegionTrainResult:
            del val_dataset, config
            seen_ds.append(train_dataset)
            return RegionTrainResult(
                model=torch.nn.Identity(),
                best_val_loss=0.1,
                best_epoch=1,
                history={"train_loss": [0.1], "val_loss": [0.1]},
                config={},
            )

        with patch(
            "models.dataset.SpectrumPatchDataset",
            wraps=SpectrumPatchDataset,
        ) as spy_init:
            wrapped = _make_sw_cached_train_fn(_fake_train, True, 16)
            wrapped(ds_pair, ds_pair, {"window_size": 8, "stride": 4})
            wrapped(ds_pair, ds_pair, {"window_size": 8, "stride": 4})
            wrapped(ds_pair, ds_pair, {"window_size": 8, "stride": 2})
            wrapped(ds_pair, ds_pair, {"window_size_choice": 6, "stride": None})
        self.assertIs(seen_ds[0], seen_ds[1])
        self.assertIsNot(seen_ds[0], seen_ds[2])
        self.assertEqual(seen_ds[3].window_size, 6)
        self.assertEqual(seen_ds[3].stride, 3)
        self.assertEqual(spy_init.call_count, 3)

    def test_execute_trial_propagates_invalid_result_type_error(self) -> None:
        """_execute_trial propagates TypeError instead of swallowing non-RegionTrainResult returns (M3)."""
        import torch

        from models.bayesian_opt import _execute_trial

        def _bad_train_fn(train_dataset: Any, val_dataset: Any, config: dict[str, Any]) -> Any:
            del train_dataset, val_dataset, config
            return {"best_val_loss": 0.1}

        dummy = torch.utils.data.TensorDataset(torch.zeros(2, 1))
        with self.assertRaisesRegex(TypeError, "RegionTrainResult"):
            _execute_trial(_bad_train_fn, dummy, dummy, {}, None)


if __name__ == "__main__":
    unittest.main()
