"""Unit tests for ReduceLROnPlateau scheduler and trainer in
models/trainer.py.
"""

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from models.cost import SpectralLoss
from models.dataset import SpectrumPairDataset, SpectrumPatchDataset, default_spectrum_collate
from models.epoch_runner import (
    calculate_batch_loss,
    evaluate,
    train_one_epoch,
)
from models.inference import predict_spectra
from models.sw_eval import evaluate_sliding_window
from models.trainer import train_model_region
from schemas.bundle import SpectralDataBundle
from schemas.contracts import RegionTrainResult


class DummyConstantModel(nn.Module):
    """Dummy 1D model outputting constant predictions to simulate plateau."""

    def __init__(self, n_points: int = 20) -> None:
        super().__init__()
        self.n_points = n_points
        self.param = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return x * 1.0 + self.param * 0.0


class TestReduceLROnPlateau(unittest.TestCase):
    """Test suite for ReduceLROnPlateau dynamic scheduler and validations."""

    def test_epoch_loss_is_sample_weighted(self) -> None:
        """Keep fixed-model epoch losses invariant to partial final batches."""
        x = torch.zeros(3, 1, 5)
        y = torch.tensor([0.0, 0.0, 3.0]).view(3, 1, 1).expand_as(x)
        dataset = SpectrumPairDataset(x, y)
        criterion = SpectralLoss({"normalized_by_target_max": False})
        model = DummyConstantModel(n_points=5)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        for batch_size in (1, 2, 3):
            with self.subTest(batch_size=batch_size):
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    collate_fn=default_spectrum_collate,
                )
                self.assertAlmostEqual(evaluate(model, loader, criterion), 3.0)
                self.assertAlmostEqual(train_one_epoch(model, loader, optimizer, criterion), 3.0)

    def setUp(self) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        self.n_samples = 10
        self.n_points = 20
        self.x = np.random.uniform(0.1, 1.0, (self.n_samples, self.n_points)).astype(np.float32)
        self.y = self.x * 2.0

        self.train_ds = SpectrumPairDataset(self.x, self.y)
        self.val_ds = SpectrumPairDataset(self.x.copy(), self.y.copy())
        self.empty_val_ds = SpectrumPairDataset(
            np.empty((0, self.n_points), dtype=np.float32),
            np.empty((0, self.n_points), dtype=np.float32),
        )

    def test_dynamic_lr_reduction_and_limits(self) -> None:
        """Verify dynamic learning rate reduction and floor enforcement."""
        model = DummyConstantModel(n_points=self.n_points)
        init_lr = 1e-2
        custom_min_lr = 1e-3

        # Test custom reduction factor (0.5) and minimum floor
        config = {
            "model": model,
            "epochs": 10,
            "batch_size": 10,
            "learning_rate": init_lr,
            "learning_rate_reduce_factor": 0.5,
            "learning_rate_scheduler_patience": 1,
            "min_learning_rate": custom_min_lr,
            "early_stopping_patience": 10,
            "verbose": False,
        }
        res = train_model_region(self.train_ds, self.val_ds, config=config)
        self.assertIsInstance(res, RegionTrainResult)
        lr_history = res.history["learning_rate"]
        self.assertAlmostEqual(lr_history[-1], custom_min_lr, places=5)

        # Test default floor (initial_lr / 10000.0)
        res_default = train_model_region(
            self.train_ds,
            self.val_ds,
            config={
                "model": DummyConstantModel(n_points=self.n_points),
                "epochs": 1,
                "learning_rate": 2e-3,
                "use_learning_rate_scheduler": True,
                "verbose": False,
            },
        )
        self.assertAlmostEqual(res_default.config["min_learning_rate"], 2e-3 / 10000.0, places=8)

    def test_validation_fallback_and_scheduler_toggle(self) -> None:
        """Verify empty or None validation fallback and disabled scheduler."""
        model = DummyConstantModel(n_points=self.n_points)
        init_lr = 1e-2

        # Subtest 1: Empty or None validation set monitors train_loss
        for val_set in (self.empty_val_ds, None):
            with self.subTest(val_type="empty" if val_set is not None else "None"):
                res = train_model_region(
                    self.train_ds,
                    val_set,
                    config={
                        "model": model,
                        "epochs": 4,
                        "batch_size": 10,
                        "learning_rate": init_lr,
                        "use_learning_rate_scheduler": True,
                        "learning_rate_scheduler_patience": 1,
                        "early_stopping_patience": 10,
                        "verbose": False,
                    },
                )
                self.assertEqual(len(res.history["train_loss"]), 4)
                self.assertTrue(all(np.isnan(vl) for vl in res.history["val_loss"]))
                self.assertLess(res.history["learning_rate"][-1], init_lr)

        # Subtest 2: Disabled scheduler maintains constant learning rate
        res_disabled = train_model_region(
            self.train_ds,
            self.val_ds,
            config={
                "model": model,
                "epochs": 3,
                "batch_size": 4,
                "learning_rate": init_lr,
                "use_learning_rate_scheduler": False,
                "verbose": False,
            },
        )
        for lr_val in res_disabled.history["learning_rate"]:
            self.assertEqual(lr_val, init_lr)

    def test_invalid_scheduler_parameters_and_warnings(self) -> None:
        """Verify invalid scheduler parameter bounds and patience warning."""
        model = DummyConstantModel(n_points=self.n_points)
        base_cfg: dict[str, Any] = {"model": model, "epochs": 2, "learning_rate": 1e-3}

        # Table-driven invalid parameters
        invalid_params: list[dict[str, Any]] = [
            {"learning_rate_reduce_factor": 0.0},
            {"learning_rate_reduce_factor": 1.5},
            {"learning_rate_scheduler_patience": 0},
            {"min_learning_rate": -1e-4},
            {"learning_rate": 1e-4, "min_learning_rate": 1e-3},
        ]
        for bad_cfg in invalid_params:
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(ValueError):
                    train_model_region(self.train_ds, self.val_ds, config={**base_cfg, **bad_cfg})

        # Warning when stopping patience <= scheduler patience
        warning_cfg = {
            "model": model,
            "epochs": 15,
            "learning_rate": 1e-3,
            "use_learning_rate_scheduler": True,
            "learning_rate_scheduler_patience": 5,
            "early_stopping_patience": 5,
        }
        with self.assertWarns(UserWarning):
            train_model_region(self.train_ds, self.val_ds, config=warning_cfg)


class _ConstantPrediction(nn.Module):
    """Expose one trainable offset for checking weighted loss gradients."""

    def __init__(self) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.0 + self.offset


class _ZeroPrediction(nn.Module):
    """Return zero for both vectorized and per-sample prediction paths."""

    use_film: bool

    def __init__(self, *, use_film: bool = False) -> None:
        super().__init__()
        self.use_film = use_film

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.0


class TestRegionalLossTraining(unittest.TestCase):
    """Verify configured regional factors reach loss, updates, and SW validation."""

    def setUp(self) -> None:
        self.x = torch.zeros(4, 1, 5)
        self.y = torch.arange(1.0, 5.0).view(4, 1, 1).expand_as(self.x)
        self.metadata = [{"region": region} for region in ("Al2p", "Ti2p", "Al2p", "Ti2p")]
        self.dataset = SpectrumPairDataset(self.x, self.y, metadata=self.metadata)
        self.criterion = SpectralLoss(
            {
                "normalized_by_target_max": False,
                "region_weights": {"Al2p": 2.0, "Ti2p": 3.0},
            }
        )

    def test_weighted_validation_is_batch_size_invariant(self) -> None:
        """Verify regional weighted validation loss is invariant to batch size."""
        for batch_size in (1, 3, 4):
            with self.subTest(batch_size=batch_size):
                loader = DataLoader(self.dataset, batch_size=batch_size, collate_fn=default_spectrum_collate)
                self.assertAlmostEqual(evaluate(_ConstantPrediction(), loader, self.criterion), 20.0, places=5)

    def test_regional_weights_change_optimizer_update(self) -> None:
        """Verify regional weights scale optimizer gradient updates."""
        model = _ConstantPrediction()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loader = DataLoader(self.dataset, batch_size=4, collate_fn=default_spectrum_collate)
        self.assertAlmostEqual(train_one_epoch(model, loader, optimizer, self.criterion), 20.0)
        self.assertAlmostEqual(model.offset.item(), 0.13, places=6)

    def test_regularization_is_added_once(self) -> None:
        """Verify L2 regularization penalty is added once across regions."""
        model = nn.Linear(1, 1, bias=False)
        nn.init.constant_(model.weight, 2.0)
        self.criterion.l2_weight = 0.1
        loss = calculate_batch_loss(self.criterion, self.x, self.y, {"model": model, "meta": self.metadata})
        self.assertAlmostEqual(loss.item(), 20.4, places=5)

    def test_missing_region_metadata_rejected(self) -> None:
        """Reject missing or invalid region labels under regional weighting."""
        bad_meta_cases: tuple[list[dict[str, Any]] | None, ...] = (
            None,
            [{}] * 4,
            [{"region": float("nan")}] * 4,
            [{"region": ""}] * 4,
        )
        for bad_meta in bad_meta_cases:
            with self.subTest(metadata=bad_meta):
                with self.assertRaisesRegex(ValueError, "Regional loss weighting"):
                    calculate_batch_loss(self.criterion, self.x, self.y, {"meta": bad_meta})

    def test_sliding_window_patch_loss_and_reconstructed_weights(self) -> None:
        """Verify balanced SW patch loss matches full-spectrum weighted MSE."""
        x_sw = torch.zeros(2, 1, 9)
        y_sw = torch.tensor([1.0, 2.0]).view(2, 1, 1).expand_as(x_sw).clone()
        ds_sw = SpectrumPairDataset(x_sw, y_sw, metadata=[{"region": "Al2p"}, {"region": "Ti2p"}])
        crit_sw = SpectralLoss({"region_weights": {"Al2p": 2.0, "Ti2p": 3.0}})

        for sample_by_sample in (False, True):
            with self.subTest(sample_by_sample=sample_by_sample):
                model = _ZeroPrediction(use_film=sample_by_sample)
                loss = evaluate_sliding_window(model, ds_sw, crit_sw, {"window_size": 5, "stride": 2})
                self.assertAlmostEqual(loss, 2.5)

        ds_sw.y[:, :, -1] *= 10.0
        patches = SpectrumPatchDataset(ds_sw, window_size=5, stride=2)
        loader = DataLoader(patches, batch_size=4, collate_fn=default_spectrum_collate)
        # Default balanced loss matches exact full-spectrum weighted MSE (0.30).
        self.assertAlmostEqual(evaluate(_ZeroPrediction(), loader, crit_sw), 0.30, places=6)
        # Disabling balanced loss reproduces legacy endpoint-underweighted MSE (0.19).
        crit_legacy = SpectralLoss(
            {
                "region_weights": {"Al2p": 2.0, "Ti2p": 3.0},
                "balance_sliding_window_loss": False,
            }
        )
        self.assertAlmostEqual(evaluate(_ZeroPrediction(), loader, crit_legacy), 0.19, places=6)


class TestCPUExecution(unittest.TestCase):
    """Ensure device selection never automatically enables GPU execution."""

    def setUp(self) -> None:
        self.model = nn.Conv1d(1, 1, 1)
        self.intensity = np.ones((1, 5), dtype=np.float32)
        self.energy = np.arange(5, dtype=np.float32).reshape(1, -1)
        self.dataset = SpectrumPairDataset(self.intensity, self.intensity)
        self.metadata = pd.DataFrame(
            [
                {
                    "spectrum_index": 0,
                    "measurement_id": "source_01",
                    "tool": "J4",
                    "die": 0,
                    "region": "Al2p",
                    "split": "test",
                }
            ]
        )

    def test_defaults_remain_cpu_when_cuda_is_available(self) -> None:
        """Ensure training and prediction stay on CPU even if CUDA exists."""
        with patch("torch.cuda.is_available", return_value=True):
            result = train_model_region(
                self.dataset,
                self.dataset,
                config={"model": self.model, "epochs": 1, "verbose": False},
            )
            predicted, _, _ = predict_spectra(
                {"Al2p": result.model},
                SpectralDataBundle(self.intensity, self.energy, self.metadata),
                config={"source_tool": "J4"},
            )
        self.assertEqual(next(result.model.parameters()).device.type, "cpu")
        np.testing.assert_equal(predicted.shape, self.intensity.shape)

    def test_explicit_non_cpu_devices_rejected(self) -> None:
        """Reject explicit cuda/mps device strings."""
        for device in ("cuda", "mps"):
            with self.subTest(device=device):
                with self.assertRaisesRegex(ValueError, "expected a CPU device"):
                    train_model_region(self.dataset, self.dataset, config={"model": self.model, "device": device})
                with self.assertRaisesRegex(ValueError, "expected a CPU device"):
                    predict_spectra(
                        {"Al2p": self.model},
                        SpectralDataBundle(self.intensity, self.energy, self.metadata),
                        config={"device": device},
                    )

    def test_sliding_window_edge_cases_and_prebuilt_capabilities(self) -> None:
        """Verify nested Subset, channel checks, 1D bounds, prebuilt caps."""
        from torch.utils.data import Subset

        from models.film import FiLMGenerator, build_model_film_condition
        from models.sliding_window_inference import predict_sliding_window_tensor

        x = np.arange(30, dtype=np.float32).reshape(3, 10)
        ds = SpectrumPairDataset(x, x)
        nested = Subset(Subset(ds, [0, 2]), [1])
        single = Subset(ds, [2])
        crit = SpectralLoss()
        sw_cfg = {"window_size": 5, "stride": 2}
        self.assertAlmostEqual(
            evaluate_sliding_window(_ZeroPrediction(), nested, crit, sw_cfg),
            evaluate_sliding_window(_ZeroPrediction(), single, crit, sw_cfg),
        )

        # Multi-channel (2, L) item dataset must raise ValueError in both paths.
        bad_items = [{"x": np.ones((2, 10), dtype=np.float32), "y": np.ones((2, 10), dtype=np.float32)}]
        for film_flag in (False, True):
            m = _ZeroPrediction(use_film=film_flag)
            with self.assertRaises(ValueError):
                evaluate_sliding_window(m, bad_items, crit, sw_cfg)

        # Invalid window_size fires before shape check in tensor prediction.
        with self.assertRaisesRegex(ValueError, "window_size"):
            predict_sliding_window_tensor(_ZeroPrediction(), torch.ones(2, 2, 10), config={"window_size": 0})

        # Pre-built model with custom unregistered model_type works, while
        # supports_sliding_window=False on pre-built model rejects SW mode.
        custom_net = nn.Conv1d(1, 1, 1)
        res = train_model_region(
            ds,
            ds,
            config={
                "model": custom_net,
                "model_type": "custom_label",
                "epochs": 1,
                "verbose": False,
            },
        )
        self.assertIs(res.model, custom_net)

        class _NoSWConv(nn.Conv1d):
            supports_sliding_window: bool = False

        no_sw_net = _NoSWConv(1, 1, 1)
        with self.assertRaisesRegex(ValueError, "supports_sliding_window|Sliding window"):
            train_model_region(
                ds,
                ds,
                config={
                    "model": no_sw_net,
                    "use_sliding_window": True,
                    "window_size": 5,
                    "epochs": 1,
                },
            )

        # Unbatched 1D region_energy_bounds reshapes cleanly to (1, 2).
        class _FilmHolder(nn.Module):
            use_film: bool = True
            energy_scale_ev: float = 100.0
            shortcut_film_gen: FiLMGenerator

            def __init__(self, gen: FiLMGenerator) -> None:
                super().__init__()
                self.shortcut_film_gen = gen

        film_holder = _FilmHolder(
            FiLMGenerator(
                channels_list=[1],
                config={
                    "hidden_dim": 8,
                    "encode_die": False,
                    "encode_tool": False,
                    "encode_time": False,
                    "encode_flux": False,
                    "encode_region": False,
                    "encode_relative_intensity": False,
                    "encode_energy": True,
                    "encode_elements": False,
                },
            )
        )
        cond = build_model_film_condition(
            film_holder,
            metadata={"die": 0},
            device=torch.device("cpu"),
            energy_bounds=torch.tensor([[70.0, 75.0]]),
            region_energy_bounds=torch.tensor([70.0, 80.0]),
            num_samples=1,
        )
        assert cond is not None
        self.assertEqual(tuple(cond["region_energy_bounds"].shape), (1, 2))

    def test_cached_epoch_parity_and_scoped_threads(self) -> None:
        """Verify cached epoch eval matches DataLoader and threads restore."""
        from models.epoch_runner import (
            prepare_tensor_epoch_cache,
            run_cached_epoch,
        )
        from models.resnet import ResNet1D
        from utility.seeding import scoped_cpu_threads

        rng = np.random.default_rng(3)
        x_arr = rng.uniform(0.5, 2.0, (6, 16)).astype(np.float32)
        y_arr = (x_arr * 1.2).astype(np.float32)
        e_arr = np.tile(np.linspace(70.0, 80.0, 16, dtype=np.float32), (6, 1))
        meta = [
            {
                "region": "Al2p" if i % 2 == 0 else "Ti2p",
                "die_index": 0,
                "source_tool_index": 0,
                "target_tool_index": 1,
                "region_index": 0,
                "element_bitmask": 1,
                "total_flux_single_die_standardized": float(i) * 0.1,
                "time_standardized": float(i) * -0.1,
                "relative_intensity_single_region": 1.0,
            }
            for i in range(6)
        ]
        ds = SpectrumPairDataset(x_arr, y_arr, energy=e_arr, metadata=meta)
        model = ResNet1D(
            16,
            config={
                "resnet_channel": 8,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "shortcut": True,
                "use_film": True,
                "encode_die": True,
                "encode_tool": True,
                "encode_flux": True,
                "encode_time": True,
                "encode_energy": True,
                "encode_region": True,
                "encode_relative_intensity": True,
                "encode_elements": True,
                "num_dies": 2,
                "num_tools": 2,
                "num_regions": 2,
                "num_elements": 2,
                "hidden_dim": 8,
                "energy_scale_ev": 1000.0,
            },
        )
        crit = SpectralLoss({"region_weights": {"Al2p": 2.0, "Ti2p": 3.0}})
        loader = DataLoader(ds, batch_size=2, collate_fn=default_spectrum_collate)
        loss_dl = evaluate(model, loader, crit)
        cache = prepare_tensor_epoch_cache(ds, model, crit, torch.device("cpu"))
        assert cache is not None
        loss_cached = run_cached_epoch(
            model,
            cache,
            crit,
            {"device": torch.device("cpu"), "batch_size": 2},
        )
        self.assertAlmostEqual(loss_cached, loss_dl, places=5)

        orig_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            with scoped_cpu_threads(2, cap_only=True):
                self.assertEqual(torch.get_num_threads(), 2)
            self.assertEqual(torch.get_num_threads(), 4)

            with self.assertRaises(RuntimeError):
                with scoped_cpu_threads(1, cap_only=True):
                    self.assertEqual(torch.get_num_threads(), 1)
                    raise RuntimeError("boom")
            self.assertEqual(torch.get_num_threads(), 4)

            torch.set_num_threads(2)
            with scoped_cpu_threads(4, cap_only=True):
                self.assertEqual(torch.get_num_threads(), 2)
            self.assertEqual(torch.get_num_threads(), 2)
        finally:
            torch.set_num_threads(orig_threads)

    def test_train_model_region_sw_with_film(self) -> None:
        """Verify cached SW FiLM training path runs end-to-end cleanly."""
        from models.resnet import ResNet1D

        n_pts = 20
        x_arr = np.ones((4, n_pts), dtype=np.float32)
        e_arr = np.tile(np.linspace(10.0, 20.0, n_pts, dtype=np.float32), (4, 1))
        meta = [
            {
                "die_index": 0,
                "source_tool_index": 0,
                "target_tool_index": 1,
                "region_index": 0,
                "element_bitmask": 1,
                "total_flux_single_die_standardized": 0.0,
                "time_standardized": 0.0,
                "relative_intensity_single_region": 1.0,
            }
            for _ in range(4)
        ]
        ds = SpectrumPairDataset(x_arr, x_arr * 1.1, energy=e_arr, metadata=meta)
        film_cfg = {
            "resnet_channel": 8,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "shortcut": True,
            "use_film": True,
            "film_shortcut": True,
            "encode_die": True,
            "encode_tool": True,
            "encode_flux": True,
            "encode_time": True,
            "encode_energy": True,
            "encode_region": True,
            "encode_relative_intensity": True,
            "encode_elements": True,
            "num_dies": 2,
            "num_tools": 2,
            "num_regions": 2,
            "num_elements": 2,
            "hidden_dim": 8,
            "energy_scale_ev": 1000.0,
        }
        model = ResNet1D(8, config=film_cfg)
        res = train_model_region(
            ds,
            ds,
            config={
                **film_cfg,
                "model": model,
                "use_sliding_window": True,
                "window_size": 8,
                "stride": 4,
                "epochs": 2,
                "batch_size": 4,
                "verbose": False,
            },
        )
        self.assertEqual(len(res.history["val_loss"]), 2)
        self.assertTrue(np.all(np.isfinite(res.history["val_loss"])))

    def test_multi_backed_patch_cache_and_cached_l2_parity(self) -> None:
        """Verify multi-backed materialized cache, gather cap, and L2 parity."""
        from pydantic import ValidationError

        from models.epoch_runner import (
            prepare_tensor_epoch_cache,
            run_cached_epoch,
            run_dataloader_epoch,
        )
        from models.layers import compute_conv1d_l2_reg
        from models.residual_stage import ResidualCorrectionWrapper
        from schemas.training import TrainConfig

        # Schema validates positive sw_patch_cache_max_mb.
        self.assertEqual(TrainConfig().sw_patch_cache_max_mb, 512.0)
        with self.assertRaises(ValidationError):
            TrainConfig(sw_patch_cache_max_mb=0.0)

        # Concatenated multi-backed SpectrumPatchDataset materializes cleanly.
        ds_a = SpectrumPairDataset(torch.randn(2, 12), torch.randn(2, 12))
        ds_b = SpectrumPairDataset(torch.randn(2, 16), torch.randn(2, 16))
        merged = SpectrumPatchDataset.concatenate(
            [
                SpectrumPatchDataset(ds_a, window_size=6, stride=3),
                SpectrumPatchDataset(ds_b, window_size=6, stride=3),
            ]
        )
        crit = SpectralLoss({"l2_weight": 0.1})
        model_1 = nn.Conv1d(1, 1, 1)
        m_cache = prepare_tensor_epoch_cache(merged, model_1, crit, torch.device("cpu"))
        assert m_cache is not None
        self.assertEqual(m_cache["kind"], "patch_materialized")
        merged_loader = DataLoader(merged, batch_size=4, collate_fn=default_spectrum_collate)
        loss_m_loader = run_dataloader_epoch(model_1, merged_loader, crit, {"device": torch.device("cpu")})
        loss_m_cached = run_cached_epoch(
            model_1,
            m_cache,
            crit,
            {"device": torch.device("cpu"), "batch_size": 4},
        )
        self.assertAlmostEqual(loss_m_cached, loss_m_loader, places=5)

        # Tiny memory cap triggers gather fallback on same-length patches and
        # matches materialized cache loss exactly.
        ds_same = SpectrumPatchDataset(ds_a, window_size=6, stride=3)
        c_mat = prepare_tensor_epoch_cache(ds_same, model_1, crit, torch.device("cpu"), sw_patch_cache_max_mb=512.0)
        c_gat = prepare_tensor_epoch_cache(ds_same, model_1, crit, torch.device("cpu"), sw_patch_cache_max_mb=1e-6)
        assert c_mat is not None and c_gat is not None
        self.assertEqual(c_gat["kind"], "patch_gather")
        l_mat = run_cached_epoch(model_1, c_mat, crit, {"device": torch.device("cpu"), "batch_size": 4})
        l_gat = run_cached_epoch(model_1, c_gat, crit, {"device": torch.device("cpu"), "batch_size": 4})
        self.assertAlmostEqual(l_mat, l_gat, places=6)

        # Differing lengths above cap safely return None (DataLoader fallback).
        self.assertIsNone(
            prepare_tensor_epoch_cache(merged, model_1, crit, torch.device("cpu"), sw_patch_cache_max_mb=1e-6)
        )

        # Cached Conv1d L2 (_foreach_norm) matches reference value & gradients.
        wrapper = ResidualCorrectionWrapper(
            12,
            {
                "resnet_channel": 4,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": False,
            },
        )
        l2_fast = compute_conv1d_l2_reg(wrapper)
        l2_ref = sum(
            (torch.sum(m.weight**2) for m in wrapper.modules() if isinstance(m, nn.Conv1d) and m.weight.requires_grad),
            torch.tensor(0.0),
        )
        self.assertAlmostEqual(float(l2_fast.item()), float(l2_ref.item()), places=6)
        # Verify unfreezing/freezing updates cached Conv1d L2 weights accurately.
        conv_mod = next(m for m in wrapper.modules() if isinstance(m, nn.Conv1d))
        for m in wrapper.modules():
            if isinstance(m, nn.Conv1d):
                m.weight.requires_grad_(False)
        self.assertEqual(float(compute_conv1d_l2_reg(wrapper).item()), 0.0)
        conv_mod.weight.requires_grad_(True)
        self.assertAlmostEqual(
            float(compute_conv1d_l2_reg(wrapper).item()),
            float(torch.sum(conv_mod.weight**2).item()),
            places=6,
        )
        loader = DataLoader(ds_a, batch_size=2, collate_fn=default_spectrum_collate)
        loss_loader = run_dataloader_epoch(wrapper, loader, crit, {"device": torch.device("cpu")})
        cache = prepare_tensor_epoch_cache(ds_a, wrapper, crit, torch.device("cpu"))
        assert cache is not None
        loss_cached = run_cached_epoch(
            wrapper,
            cache,
            crit,
            {
                "device": torch.device("cpu"),
                "batch_size": 2,
                "pass_model_on_eval": False,
            },
        )
        self.assertAlmostEqual(loss_cached, loss_loader, places=5)

    def test_prepacked_film_and_batched_sw_film_inference_parity(self) -> None:
        """Pre-packed FiLM and vectorized SW FiLM inference match scalar."""
        from models.film import FiLMGenerator
        from models.inference import _predict_sw_region_with_film
        from models.resnet import ResNet1D
        from models.sliding_window_inference import predict_sliding_window_spectrum

        film_cfg = {
            "encode_die": False,
            "encode_die_position": False,
            "encode_tool": False,
            "encode_flux": True,
            "encode_time": True,
            "encode_energy": True,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
            "hidden_dim": 8,
            "num_hidden_layers": 1,
            "energy_scale_ev": 100.0,
        }
        gen = FiLMGenerator([4, 4], config=film_cfg)
        meta = [
            {"total_flux_single_die_standardized": 0.2, "time_standardized": -0.5},
            {"total_flux_single_die_standardized": -0.3, "time_standardized": 0.7},
        ]
        bounds = np.array([[70.0, 80.0], [72.0, 82.0]], dtype=np.float32)
        cond_dict = gen.prepare_condition_tensor(meta, energy_bounds=bounds, energy_scale_ev=100.0)
        packed = gen.pack_condition(cond_dict)
        out_dict = gen(cond_dict)
        out_packed = gen(packed)
        for (g1, b1), (g2, b2) in zip(out_dict, out_packed, strict=True):
            torch.testing.assert_close(g1, g2, rtol=0.0, atol=0.0)
            torch.testing.assert_close(b1, b2, rtol=0.0, atol=0.0)

        model = ResNet1D(
            8,
            {
                **film_cfg,
                "use_film": True,
                "resnet_channel": 4,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "padding_mode": "reflect",
                "use_batch_norm": False,
            },
        ).eval()
        ary_x = np.random.default_rng(0).random((2, 16)).astype(np.float32)
        ary_e = np.vstack([np.linspace(70.0, 85.0, 16), np.linspace(72.0, 87.0, 16)]).astype(np.float32)
        df_g = pd.DataFrame(meta)
        sw_cfg = {
            "window_size": 8,
            "stride": 4,
            "device": torch.device("cpu"),
            "clamp_non_negative": False,
            "batch_size": 4,
        }
        vec_out = _predict_sw_region_with_film(
            model,
            ary_x,
            np.array([0, 1]),
            df_g,
            torch.device("cpu"),
            sw_cfg,
            {"ary_energy": ary_e, "target_tool": "J5"},
        )
        scalar_rows = []
        assert model.film_gen is not None
        for i in range(2):
            c_i = model.film_gen.prepare_condition_tensor(
                [meta[i]],
                energy_bounds=np.array([[ary_e[i, 0], ary_e[i, -1]]]),
                energy_scale_ev=100.0,
            )
            scalar_rows.append(
                predict_sliding_window_spectrum(model, ary_x[i], config=sw_cfg, cond=c_i, energy=ary_e[i])
            )
        np.testing.assert_allclose(vec_out, np.vstack(scalar_rows), rtol=1e-5, atol=1e-6)

    def test_patch_dataset_auto_enables_sliding_window(self) -> None:
        """SpectrumPatchDataset enables SW even when flag is omitted."""
        patch_ds = SpectrumPatchDataset(self.dataset, window_size=4, stride=2)
        res = train_model_region(
            patch_ds,
            self.dataset,
            config={
                "model_type": "resnet",
                "resnet_channel": 4,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": False,
                "epochs": 1,
                "batch_size": 4,
                "verbose": False,
            },
        )
        self.assertEqual(res.window_size, 4)
        self.assertEqual(res.stride, 2)

    def test_optimizer_relative_lr_precedence_and_min_guard(self) -> None:
        """Top-level relative_learning_rate overrides nested film_config."""
        from models.epoch_runner import build_optimizer_and_scheduler
        from models.film import FiLMGenerator
        from tests.helpers import make_film_config

        class _DummyScaled(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = nn.Linear(4, 4)
                self.film_gen = FiLMGenerator([4], config=make_film_config())

        m = _DummyScaled()
        opt, sched = build_optimizer_and_scheduler(
            m,
            {
                "learning_rate": 1e-2,
                "min_learning_rate": 1e-5,
                "relative_learning_rate": 0.25,
                "film_config": {"relative_learning_rate": 0.05},
                "scheduler_type": "cosine",
                "epochs": 10,
            },
        )
        self.assertAlmostEqual(opt.param_groups[-1]["lr"], 2.5e-3)
        assert isinstance(sched, CosineAnnealingLR)
        self.assertAlmostEqual(sched.eta_min, 1e-5)

        with self.assertRaisesRegex(ValueError, "lower than min_learning_rate"):
            build_optimizer_and_scheduler(
                m,
                {
                    "learning_rate": 1e-4,
                    "min_learning_rate": 5e-5,
                    "relative_learning_rate": 0.1,
                },
            )

    def test_trainer_and_residual_stage_seed_dedicated_generator_and_skip_unused_loaders(self) -> None:
        """Both training entrypoints pass seed to run_training_loop and skip cached DataLoaders."""
        from unittest.mock import patch

        from models.dataset import SpectrumPairDataset
        from models.epoch_runner import run_training_loop
        from models.residual_stage import _train_single_residual_model
        from schemas.contracts import DatasetBundle

        rng = np.random.default_rng(17)
        x = rng.uniform(0.2, 1.5, (8, 16)).astype(np.float32)
        y = (x * 1.1).astype(np.float32)
        ds_tr = SpectrumPairDataset(x[:6], y[:6])
        ds_va = SpectrumPairDataset(x[6:], y[6:])
        base_cfg: dict[str, Any] = {
            "model_type": "resnet",
            "resnet_channel": 4,
            "num_layers": 1,
            "kernel_size": 3,
            "dropout": 0.0,
            "padding_mode": "reflect",
            "use_film": False,
            "use_batch_norm": False,
            "epochs": 2,
            "batch_size": 3,
            "seed": 123,
            "verbose": False,
        }
        # Verify trainer.py forwards seed and skips allocating unused DataLoaders.
        with (
            patch("models.trainer.run_training_loop", wraps=run_training_loop) as spy_loop,
            patch("models.trainer.create_dataloaders", side_effect=AssertionError("should not build DataLoader")),
        ):
            train_model_region(ds_tr, ds_va, config=base_cfg)
        self.assertEqual(spy_loop.call_args.args[5]["seed"], 123)
        self.assertIsNone(spy_loop.call_args.args[1])
        self.assertIsNone(spy_loop.call_args.args[2])

        # Verify residual_stage.py forwards seed and skips allocating unused DataLoaders.
        ds_bundle = DatasetBundle(
            dataset_train=ds_tr,
            dataset_train_full=ds_tr,
            dataset_val=ds_va,
            dataset_test=ds_va,
            window_size_points=16,
            sliding_stride_points=8,
            regions=("Al2p",),
            region_index_mapping={"Al2p": 0},
            full_spectrum_length=16,
        )
        with (
            patch("models.residual_stage.run_training_loop", wraps=run_training_loop) as spy_res,
            patch(
                "models.residual_stage.create_dataloaders",
                side_effect=AssertionError("should not build DataLoader"),
            ),
        ):
            _train_single_residual_model(
                ds_bundle,
                SpectralLoss({"w_mse": 1.0, "w_shape": 0.0, "w_gradient": 0.0, "l2_weight": 0.0}),
                {**base_cfg, "patience": 5},
                {"use_film": False},
                group_name="all",
            )
        self.assertEqual(spy_res.call_args.args[5]["seed"], 123)
        self.assertIsNone(spy_res.call_args.args[1])
        self.assertIsNone(spy_res.call_args.args[2])

    def test_seeded_run_training_loop_ignores_global_randperm_perturbation(self) -> None:
        """Seeded run_training_loop produces identical weights despite global RNG churn."""
        from models.epoch_runner import run_training_loop
        from models.resnet import ResNet1D

        x = torch.randn(10, 1, 16)
        y = x * 0.8 + 0.1
        ds_tr = SpectrumPairDataset(x, y)
        crit = SpectralLoss({"w_mse": 1.0, "w_shape": 0.0, "w_gradient": 0.0, "l2_weight": 0.0})
        cfg_model: dict[str, Any] = {
            "resnet_channel": 4,
            "num_layers": 1,
            "kernel_size": 3,
            "dropout": 0.0,
            "padding_mode": "reflect",
            "use_film": False,
            "use_batch_norm": False,
        }

        def _run(perturb_global: bool) -> dict[str, torch.Tensor]:
            torch.manual_seed(99)
            model = ResNet1D(16, cfg_model)
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            if perturb_global:
                _ = torch.randperm(100)
                _ = torch.randperm(100)
            run_training_loop(
                model,
                None,
                None,
                opt,
                None,
                {
                    "criterion": crit,
                    "epochs": 3,
                    "has_val": False,
                    "patience": 0,
                    "device": torch.device("cpu"),
                    "batch_size": 4,
                    "train_dataset": ds_tr,
                    "seed": 77,
                },
            )
            return {k: v.detach().clone() for k, v in model.state_dict().items()}

        state_a = _run(perturb_global=False)
        state_b = _run(perturb_global=True)
        for key in state_a:
            torch.testing.assert_close(state_a[key], state_b[key], atol=0.0, rtol=0.0)

    def test_folded_conv_l2_logs_detached_penalty_without_grad_double_count(self) -> None:
        """L2-folded Adam matches unfolded epoch-1 loss and weights without double-counting."""
        from models.epoch_runner import build_optimizer_and_scheduler, fold_conv_l2_for_adam, run_training_loop
        from models.resnet import ResNet1D

        torch.manual_seed(5)
        x = torch.randn(4, 1, 16)
        y = x * 0.9
        ds_tr = SpectrumPairDataset(x, y)
        l2_w = 0.05
        model_cfg: dict[str, Any] = {
            "resnet_channel": 4,
            "num_layers": 1,
            "kernel_size": 3,
            "dropout": 0.0,
            "padding_mode": "reflect",
            "use_film": False,
            "use_batch_norm": False,
        }
        torch.manual_seed(17)
        unfolded_model = ResNet1D(16, model_cfg)
        raw_crit = SpectralLoss({"w_mse": 1.0, "w_shape": 0.0, "w_gradient": 0.0, "l2_weight": l2_w})
        unfolded_opt, unfolded_sched = build_optimizer_and_scheduler(
            unfolded_model,
            {"learning_rate": 5e-2, "min_learning_rate": 1e-5, "use_learning_rate_scheduler": False},
        )
        _, _, unfolded_history = run_training_loop(
            unfolded_model,
            None,
            None,
            unfolded_opt,
            unfolded_sched,
            {
                "criterion": raw_crit,
                "epochs": 1,
                "has_val": False,
                "patience": 0,
                "device": torch.device("cpu"),
                "batch_size": 4,
                "train_dataset": ds_tr,
                "seed": 11,
            },
        )

        torch.manual_seed(17)
        folded_model = ResNet1D(16, model_cfg)
        folded_crit, opt_cfg = fold_conv_l2_for_adam(
            folded_model,
            raw_crit,
            {"learning_rate": 5e-2, "min_learning_rate": 1e-5, "use_learning_rate_scheduler": False},
        )
        self.assertEqual(folded_crit.l2_weight, 0.0)
        self.assertAlmostEqual(opt_cfg["weight_decay"], 2.0 * l2_w)
        folded_opt, folded_sched = build_optimizer_and_scheduler(folded_model, opt_cfg)
        _, _, folded_history = run_training_loop(
            folded_model,
            None,
            None,
            folded_opt,
            folded_sched,
            {
                "criterion": folded_crit,
                "epochs": 1,
                "has_val": False,
                "patience": 0,
                "device": torch.device("cpu"),
                "batch_size": 4,
                "train_dataset": ds_tr,
                "seed": 11,
            },
        )
        self.assertAlmostEqual(folded_history["train_loss"][0], unfolded_history["train_loss"][0], places=6)
        for p_u, p_f in zip(unfolded_model.parameters(), folded_model.parameters(), strict=True):
            torch.testing.assert_close(p_f, p_u, atol=0.0, rtol=0.0)

    def test_epoch_cache_attaches_target_loss_cache_and_matches_loss(self) -> None:
        """prepare_tensor_epoch_cache populates target_cache for pair, multi_pair, and patch_materialized."""
        from models.cost import TargetLossCache
        from models.dataset import MultiLengthSpectrumPairDataset, SpectrumPatchDataset
        from models.epoch_runner import prepare_tensor_epoch_cache, run_cached_epoch

        crit = SpectralLoss({"w_mse": 1.0, "w_shape": 0.5, "w_gradient": 0.25})
        model = nn.Sequential(nn.Conv1d(1, 1, kernel_size=3, padding=1))
        ds_pair = SpectrumPairDataset(torch.rand(4, 1, 12), torch.rand(4, 1, 12) + 0.1)
        ds_pair2 = SpectrumPairDataset(torch.rand(2, 1, 16), torch.rand(2, 1, 16) + 0.1)
        ds_multi = MultiLengthSpectrumPairDataset([ds_pair, ds_pair2])
        ds_patch = SpectrumPatchDataset(ds_pair, window_size=6, stride=3)

        dev = torch.device("cpu")
        c_pair = prepare_tensor_epoch_cache(ds_pair, model, crit, dev)
        assert c_pair is not None
        self.assertIsInstance(c_pair["target_cache"], TargetLossCache)
        c_pair_uncached = {**c_pair, "target_cache": None}
        l_cached = run_cached_epoch(model, c_pair, crit, {"batch_size": 2})
        l_uncached = run_cached_epoch(model, c_pair_uncached, crit, {"batch_size": 2})
        self.assertAlmostEqual(l_cached, l_uncached, places=6)

        c_multi = prepare_tensor_epoch_cache(ds_multi, model, crit, dev)
        assert c_multi is not None
        self.assertTrue(all(isinstance(bc["target_cache"], TargetLossCache) for bc in c_multi["buckets"]))

        c_patch = prepare_tensor_epoch_cache(ds_patch, model, crit, dev)
        assert c_patch is not None
        self.assertEqual(c_patch["kind"], "patch_materialized")
        self.assertIsInstance(c_patch["target_cache"], TargetLossCache)
        l_pc = run_cached_epoch(model, c_patch, crit, {"batch_size": 4})
        l_pu = run_cached_epoch(model, {**c_patch, "target_cache": None}, crit, {"batch_size": 4})
        self.assertAlmostEqual(l_pc, l_pu, places=6)

        # Regional weighting + balanced SW loss on patch_materialized cache.
        crit_reg = SpectralLoss(
            {
                "w_mse": 1.0,
                "w_shape": 0.5,
                "w_gradient": 0.25,
                "balance_sliding_window_loss": True,
                "region_weights": {"Ti2p": 2.0, "Cl2p": 0.5},
            }
        )
        ds_reg_pair = SpectrumPairDataset(
            torch.rand(4, 1, 12),
            torch.rand(4, 1, 12) + 0.1,
            metadata=[{"region": "Ti2p"}, {"region": "Cl2p"}, {"region": "Ti2p"}, {"region": "Cl2p"}],
        )
        ds_reg_patch = SpectrumPatchDataset(ds_reg_pair, window_size=6, stride=3)
        c_reg_patch = prepare_tensor_epoch_cache(ds_reg_patch, model, crit_reg, dev)
        assert c_reg_patch is not None
        self.assertIsInstance(c_reg_patch["target_cache"], TargetLossCache)
        l_rc = run_cached_epoch(model, c_reg_patch, crit_reg, {"batch_size": 4})
        l_ru = run_cached_epoch(model, {**c_reg_patch, "target_cache": None}, crit_reg, {"batch_size": 4})
        self.assertAlmostEqual(l_rc, l_ru, places=6)


if __name__ == "__main__":
    unittest.main()
