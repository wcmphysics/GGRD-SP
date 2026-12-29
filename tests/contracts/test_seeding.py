"""Contract tests for deterministic global and stage RNG seeding."""

import unittest

import numpy as np
import torch
from pydantic import ValidationError

from models.cost import SpectralLoss
from models.dataset import SpectrumPairDataset
from models.residual_stage import train_second_stage_models
from models.trainer import train_model_region
from schemas.common import GlobalConfig
from schemas.contracts import DatasetBundle
from schemas.data import SplittingConfig
from schemas.denoise import NoiseAnalysisConfig
from schemas.gp_flux import GPFluxConfig
from schemas.training import (
    BayesianOptConfig,
    SecondStageTrainConfig,
    TrainConfig,
)
from utility.config_loader import resolve_pipeline_config
from utility.seeding import make_torch_generator, seed_random_generators


def _make_tiny_dataset_bundle(num_samples: int = 8, seq_len: int = 24) -> DatasetBundle:
    """Create a tiny deterministic synthetic DatasetBundle for training tests."""
    grid = np.linspace(450.0, 465.0, seq_len, dtype=np.float32)
    x_arr = np.stack(
        [np.sin(grid + 0.1 * i).astype(np.float32) + 1.5 for i in range(num_samples)]
    )
    y_arr = x_arr * 1.05 + 0.05
    e_arr = np.tile(grid, (num_samples, 1))
    ds_train = SpectrumPairDataset(x_arr[:6], y_arr[:6], energy=e_arr[:6])
    ds_val = SpectrumPairDataset(x_arr[6:], y_arr[6:], energy=e_arr[6:])
    return DatasetBundle(
        dataset_train=ds_train,
        dataset_val=ds_val,
        dataset_test=None,
        dataset_train_full=ds_train,
        full_spectrum_length=seq_len,
        window_size_points=seq_len,
        sliding_stride_points=1,
    )


def _train_resnet_once(bundle: DatasetBundle, seed: int) -> dict[str, torch.Tensor]:
    """Train a tiny ResNet1D for 2 epochs with the given seed and return weights."""
    cfg = {
        "model_type": "resnet",
        "resnet_channel": 8,
        "num_layers": 2,
        "kernel_size": 3,
        "dropout": 0.0,
        "use_batch_norm": False,
        "padding_mode": "reflect",
        "use_film": False,
        "shortcut": True,
        "epochs": 2,
        "batch_size": 3,
        "learning_rate": 1e-3,
        "early_stopping_patience": 5,
        "verbose": False,
        "seed": seed,
    }
    res = train_model_region(bundle.dataset_train, bundle.dataset_val, config=cfg)
    return {k: v.detach().clone() for k, v in res.model.state_dict().items()}


def _train_residual_once(bundle: DatasetBundle, seed: int) -> dict[str, torch.Tensor]:
    """Train a tiny Stage 11 residual model for 2 epochs and return weights."""
    criterion = SpectralLoss(config={"w_mse": 1.0, "l2_weight": 0.0})
    cfg = {
        "train_config": {
            "resnet_channel": 8,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": False,
            "epochs": 2,
            "batch_size": 3,
            "learning_rate": 1e-3,
            "patience": 5,
            "verbose": False,
            "seed": seed,
        },
        "film": {"use_film": False},
    }
    res = train_second_stage_models({"all": bundle}, criterion, config=cfg)
    return {k: v.detach().clone() for k, v in res.models["all"].state_dict().items()}


class TestDeterministicSeeding(unittest.TestCase):
    """Verify schema validation, config propagation, and bit-exact training."""

    def test_seed_validation_rejects_booleans_and_negatives(self) -> None:
        """Schema seed validators and helpers reject bools and negative ints."""
        for schema_cls in (
            GlobalConfig,
            NoiseAnalysisConfig,
            GPFluxConfig,
            TrainConfig,
            SecondStageTrainConfig,
            BayesianOptConfig,
            SplittingConfig,
        ):
            with self.assertRaises(ValidationError):
                schema_cls(seed=True)
            with self.assertRaises(ValidationError):
                schema_cls(seed=-1)

        with self.assertRaises(ValueError):
            seed_random_generators(True)
        with self.assertRaises(ValueError):
            make_torch_generator(-5)
        self.assertIsNone(make_torch_generator(None))

    def test_global_seed_propagates_to_stage_configs(self) -> None:
        """global.seed fills null stage seeds without overriding explicit ones."""
        resolved = resolve_pipeline_config(
            {
                "global": {"seed": 42, "model_type": "resnet"},
                "training": {"train_config": {"seed": None}},
                "second_stage": {"train_config": {"seed": 99}},
            }
        )
        self.assertEqual(resolved["data_generation"]["seed"], 42)
        self.assertEqual(resolved["splitting"]["seed"], 42)
        self.assertEqual(resolved["noise_analysis"]["seed"], 42)
        self.assertEqual(resolved["gp_flux"]["seed"], 42)
        self.assertEqual(resolved["bayesian_opt"]["seed"], 42)
        self.assertEqual(resolved["training"]["train_config"]["seed"], 42)
        self.assertEqual(resolved["second_stage"]["splitting"]["seed"], 42)
        self.assertEqual(resolved["second_stage"]["train_config"]["seed"], 99)

    def test_stage9_training_is_bit_exact_with_same_seed(self) -> None:
        """Identical seed yields identical weights; different seed diverges."""
        bundle = _make_tiny_dataset_bundle()
        state_a = _train_resnet_once(bundle, seed=42)
        state_b = _train_resnet_once(bundle, seed=42)
        state_c = _train_resnet_once(bundle, seed=99)

        for key in state_a:
            self.assertTrue(
                torch.equal(state_a[key], state_b[key]),
                msg=f"Stage 9 parameter {key} differed under identical seed=42.",
            )
        any_diff = any(not torch.equal(state_a[k], state_c[k]) for k in state_a)
        self.assertTrue(any_diff, msg="Expected seed=99 weights to differ from seed=42.")

    def test_stage11_training_is_bit_exact_with_same_seed(self) -> None:
        """Identical seed yields bit-exact Stage 11 residual model weights."""
        bundle = _make_tiny_dataset_bundle()
        state_a = _train_residual_once(bundle, seed=123)
        state_b = _train_residual_once(bundle, seed=123)
        state_c = _train_residual_once(bundle, seed=456)

        for key in state_a:
            self.assertTrue(
                torch.equal(state_a[key], state_b[key]),
                msg=f"Stage 11 parameter {key} differed under identical seed=123.",
            )
        any_diff = any(not torch.equal(state_a[k], state_c[k]) for k in state_a)
        self.assertTrue(any_diff, msg="Expected seed=456 weights to differ from seed=123.")


if __name__ == "__main__":
    unittest.main()
