"""Unit tests for the sliding window model and pipeline in models/."""

import unittest
import numpy as np
import torch

import pandas as pd
from torch.utils.data import Dataset, Subset

from models.bayesian_opt import optimize_model_hyperparameters
from models.cost import SpectralLoss
from models.dataset import SpectrumPairDataset, SpectrumPatchDataset
from models.factory import instantiate_model
from models.inference import predict_spectra
from models.resnet import ResNet1D
from models.sliding_window_inference import (
    predict_sliding_window_spectra,
    predict_sliding_window_spectrum,
)
from models.sw_eval import (
    evaluate_sliding_window,
    evaluate_sliding_window_sample_by_sample,
)
from models.trainer import train_model_region
from tests.helpers import make_resnet_test_config
from schemas.bundle import SpectralDataBundle
from schemas.contracts import RegionTrainResult, TrainedModelEntry

_DEFAULT_RESNET_TEST_CONFIG = make_resnet_test_config()


class TestSlidingWindowPipeline(unittest.TestCase):
    """Test suite for sliding window dataset, training, inference, and
    BoTorch.
    """

    @classmethod
    def setUpClass(cls) -> None:
        np.random.seed(42)
        torch.manual_seed(42)
        n_points = 60
        x_raw = np.random.uniform(10.0, 50.0, size=(12, n_points)).astype(np.float32)
        y_raw = (x_raw * 1.05 + 1.0).astype(np.float32)

        cls.train_ds = SpectrumPairDataset(x_raw[:8], y_raw[:8])
        cls.val_ds = SpectrumPairDataset(x_raw[8:], y_raw[8:])

    def test_full_spectrum_search_ignores_window_architecture_limits(self) -> None:
        """Apply kernel and depth limits to the active model input length."""
        from models.bo_search_space import enumerate_valid_combinations

        configs = {
            "resnet": {"kernel_size": 21, "resnet_channel": 8, "window_size": 15},
            "unet": {"kernel_size": 3, "depth": 5, "unet_channel": 8, "window_size": 15},
        }
        for model_type, fixed in configs.items():
            with self.subTest(model_type=model_type):
                _, valid, _ = enumerate_valid_combinations(
                    {}, fixed, {}, model_type, 100, False
                )
                self.assertEqual(valid, 1)
                with self.assertRaises(ValueError):
                    enumerate_valid_combinations(
                        {}, fixed, {}, model_type, 100, True
                    )

    def test_numpy_spectra_with_different_lengths_use_validation_fallback(self) -> None:
        """Reconstruct heterogeneous NumPy spectra through identity inference."""
        spectra = [np.arange(1, length + 1, dtype=np.float32) for length in (8, 9)]
        dataset = [{"x": spectrum[None, :], "y": spectrum[None, :]} for spectrum in spectra]
        loss = evaluate_sliding_window(
            torch.nn.Identity(), dataset,
            config={"window_size": 3, "stride": 2},
        )
        self.assertAlmostEqual(loss, 0.0)

    def test_spectrum_patch_dataset_and_reconstruction(self) -> None:
        """Verify patch dataset slicing, window prediction, and reconstruction.
        """
        patch_ds = SpectrumPatchDataset(self.train_ds, window_size=15, stride=5)
        self.assertGreater(len(patch_ds), len(self.train_ds))
        self.assertEqual(patch_ds[0]["x"].shape, (1, 15))

        model = ResNet1D(15, config=_DEFAULT_RESNET_TEST_CONFIG)
        spectrum = self.train_ds[0]["x"].cpu().numpy().squeeze()
        pred = predict_sliding_window_spectrum(
            model, spectrum, config={"window_size": 15, "stride": 5, "batch_size": 16}
        )
        self.assertEqual(len(pred), len(spectrum))

        loss = evaluate_sliding_window(
            model=model,
            full_val_dataset=self.val_ds,
            criterion=SpectralLoss({"l2_weight": 0.0}),
            config={"window_size": 15, "stride": 5},
        )
        self.assertIsInstance(loss, float)
        self.assertGreater(loss, 0.0)

    def test_train_sliding_window_region(self) -> None:
        """Verify train_model_region training execution with sliding window."""
        train_res = train_model_region(
            self.train_ds,
            self.val_ds,
            config={
                **_DEFAULT_RESNET_TEST_CONFIG,
                "model_type": "resnet",
                "use_sliding_window": True,
                "window_size": 15,
                "stride": 5,
                "epochs": 2,
                "batch_size": 8,
                "verbose": False,
            },
        )
        self.assertIsInstance(train_res, RegionTrainResult)
        self.assertIsNotNone(train_res.model)
        self.assertEqual(len(train_res.history["train_loss"]), 2)

    def test_sliding_window_parameter_validations(self) -> None:
        """Verify validation errors for invalid sliding window parameters."""
        # Table-driven training parameter validation
        invalid_train_cfgs = [
            {"batch_size": [16]},                          # list instead of int
            {"window_size": [15]},                         # list instead of int
            {"window_size_choice": "15"},                  # invalid type
            {"window_size": 5, "kernel_size": 7},          # kernel > window
        ]
        for cfg in invalid_train_cfgs:
            with self.subTest(train_cfg=cfg):
                with self.assertRaises(ValueError):
                    train_model_region(
                        self.train_ds,
                        self.val_ds,
                        config={"model_type": "resnet", **cfg},
                    )

        # Table-driven optimization parameter validation
        from pydantic import ValidationError

        invalid_bo_cfgs = [
            {"search_space": {"kernel_size": [4]}},
            {"search_space": {"learning_rate": [-0.001, 0.01]}},
            {"search_space": {"l2_weight": [-1e-4, 1e-2]}},
            {"search_space": {"window_size": 15}},
            {"search_space": {"window_size": []}},
            {"search_space": {"window_size": [5], "kernel_size": [7]}},
        ]
        for cfg in invalid_bo_cfgs:
            with self.subTest(bo_cfg=cfg):
                with self.assertRaises((ValidationError, ValueError, TypeError)):
                    optimize_model_hyperparameters(
                        self.train_ds,
                        self.val_ds,
                        config={"model_type": "resnet", "use_sliding_window": True, **cfg},
                    )

    def test_evaluate_sliding_window_vectorized_and_fallbacks(self) -> None:
        """Verify vectorized evaluate_sliding_window numerical parity
        and fallbacks.
        """
        model = ResNet1D(15, config=_DEFAULT_RESNET_TEST_CONFIG)
        crit = SpectralLoss({"w_mse": 1.0, "w_shape": 0.5, "w_gradient": 0.5, "l2_weight": 0.0})

        # 1. Numerical parity against sample-by-sample
        eval_cfg = {"window_size": 15, "stride": 5, "batch_size": 4}
        loss_vec = evaluate_sliding_window(
            model=model, full_val_dataset=self.val_ds, criterion=crit, config=eval_cfg
        )

        # Compute sample-by-sample manually
        total_sample = 0.0
        for i in range(len(self.val_ds)):
            item = self.val_ds[i]
            rec = predict_sliding_window_spectrum(
                model,
                item["x"].cpu().numpy().squeeze(),
                config={"window_size": 15, "stride": 5, "clamp_non_negative": True},
            )
            yp = torch.from_numpy(rec).float().view(1, 1, -1)
            total_sample += crit(yp, item["y"].unsqueeze(0), model=None).item()
        expected_loss = total_sample / len(self.val_ds)
        self.assertAlmostEqual(loss_vec, expected_loss, places=6)

        # 2. Empty dataset error
        empty_ds = SpectrumPairDataset(np.zeros((0, 60)), np.zeros((0, 60)))
        with self.assertRaises(ValueError):
            evaluate_sliding_window(model, empty_ds, crit, eval_cfg)

        # 3. Invalid stride > window_size
        with self.assertRaises(ValueError):
            evaluate_sliding_window(model, self.val_ds, crit, {"window_size": 10, "stride": 12})

        # 4. Window size > sequence length
        with self.assertRaises(ValueError):
            evaluate_sliding_window(model, self.val_ds, crit, {"window_size": 100, "stride": 5})

        # 5. Heterogeneous dataset triggers safe fallback
        class HeterogeneousDataset(torch.utils.data.Dataset):
            def __len__(self) -> int:
                return 2

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                length = 60 if idx == 0 else 80
                return {
                    "x": torch.ones(1, length),
                    "y": torch.ones(1, length),
                }

        het_ds = HeterogeneousDataset()
        loss_het = evaluate_sliding_window(model, het_ds, crit, {"window_size": 15, "stride": 5})
        self.assertIsInstance(loss_het, float)
        self.assertGreater(loss_het, 0.0)

    def test_evaluate_sliding_window_robust_inputs(self) -> None:
        """Verify evaluate_sliding_window gracefully handles 1D, float64,
        NumPy, and Subset datasets.
        """
        model = ResNet1D(15, config=_DEFAULT_RESNET_TEST_CONFIG)
        crit = SpectralLoss()
        eval_cfg = {"window_size": 15, "stride": 5}

        # 1. Float64 inputs
        class F64Dataset(Dataset):
            def __len__(self) -> int:
                return 2

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                return {
                    "x": torch.ones(1, 60, dtype=torch.float64),
                    "y": torch.ones(1, 60, dtype=torch.float64),
                }

        loss_f64 = evaluate_sliding_window(model, F64Dataset(), crit, eval_cfg)
        self.assertIsInstance(loss_f64, float)

        # 2. NumPy ndarray inputs
        class NumpyDataset(Dataset):
            def __len__(self) -> int:
                return 2

            def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
                return {
                    "x": np.ones((1, 60), dtype=np.float32),
                    "y": np.ones((1, 60), dtype=np.float32),
                }

        loss_np = evaluate_sliding_window(model, NumpyDataset(), crit, eval_cfg)
        self.assertAlmostEqual(loss_f64, loss_np, places=5)

        # 3. 1D tensor inputs
        class OneDDataset(Dataset):
            def __len__(self) -> int:
                return 2

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                return {"x": torch.ones(60), "y": torch.ones(60)}

        loss_1d = evaluate_sliding_window(model, OneDDataset(), crit, eval_cfg)
        self.assertAlmostEqual(loss_np, loss_1d, places=5)

        # 4. PyTorch Subset wrapper
        sub = Subset(self.val_ds, [0, 1])
        loss_sub = evaluate_sliding_window(model, sub, crit, eval_cfg)
        self.assertIsInstance(loss_sub, float)

    def test_predict_sliding_window_spectra_and_region(self) -> None:
        """Verify vectorized SW and predict_spectra match sample-by-sample."""
        model = ResNet1D(15, config=_DEFAULT_RESNET_TEST_CONFIG)
        rx = np.random.RandomState(42).randn(4, 60).astype(np.float32)
        re = np.tile(np.linspace(450.0, 470.0, 60, dtype=np.float32), (4, 1))
        cfg = {"window_size": 15, "stride": 5, "clamp_non_negative": True}

        # 1. Vectorized spectra prediction parity
        vec_pred = predict_sliding_window_spectra(model, rx, config=cfg)
        seq_pred = np.vstack(
            [predict_sliding_window_spectrum(model, x, config=cfg) for x in rx]
        )
        np.testing.assert_allclose(vec_pred, seq_pred, rtol=1e-5, atol=1e-6)

        # 2. Public predict_spectra parity with TrainedModelEntry
        df_meta = pd.DataFrame(
            {
                "spectrum_index": np.arange(len(rx)),
                "measurement_id": [f"M{i}" for i in range(len(rx))],
                "tool": ["K4"] * len(rx),
                "target_tool": ["J5"] * len(rx),
                "die": [0] * len(rx),
                "region": ["Ti2p"] * len(rx),
                "region_index": [0] * len(rx),
                "split": ["test"] * len(rx),
            }
        )
        entry = TrainedModelEntry(
            model=model,
            window_size=cfg["window_size"],
            stride=cfg["stride"],
        )
        pred_bundle = predict_spectra(
            {"Ti2p": entry},
            SpectralDataBundle(rx, re, df_meta),
            config={
                "source_tool": "K4",
                "target_tool": "J5",
                "use_sliding_window": True,
                "clamp_non_negative": True,
            },
        )
        np.testing.assert_allclose(
            pred_bundle.ary_intensity, seq_pred, rtol=1e-5, atol=1e-6
        )

    def test_sliding_window_vectorized_parity_with_energy(self) -> None:
        """Verify vectorized SW prediction/eval parity with energy input."""
        rng = np.random.default_rng(7)
        x = rng.uniform(1.0, 5.0, size=(6, 40)).astype(np.float32)
        y = (x * 1.1).astype(np.float32)
        e = np.vstack(
            [
                np.tile(np.linspace(14.0, 22.0, 40, dtype=np.float32), (3, 1)),
                np.tile(np.linspace(452.0, 470.0, 40, dtype=np.float32), (3, 1)),
            ]
        )
        ds = SpectrumPairDataset(x, y, energy=e)
        model = instantiate_model(
            "unet",
            seq_len=12,
            config={
                "unet_channel": 8,
                "depth": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": True,
                "padding_mode": "reflect",
                "use_film": False,
                "use_energy_input_channels": True,
                "energy_scale_ev": 1000.0,
            },
        )
        model.eval()
        sw_cfg = {"window_size": 12, "stride": 4, "clamp_non_negative": True}
        vec = predict_sliding_window_spectra(model, x, config=sw_cfg, energy=e)
        seq = np.vstack(
            [
                predict_sliding_window_spectrum(
                    model, x[i], config=sw_cfg, energy=e[i]
                )
                for i in range(len(x))
            ]
        )
        np.testing.assert_allclose(vec, seq, rtol=1e-5, atol=1e-6)
        df_meta = pd.DataFrame(
            {
                "spectrum_index": np.arange(len(x)),
                "measurement_id": [f"M{i}" for i in range(len(x))],
                "tool": ["K4"] * len(x),
                "target_tool": ["J5"] * len(x),
                "die": [0] * len(x),
                "region": ["Ti2p"] * len(x),
                "region_index": [0] * len(x),
                "split": ["test"] * len(x),
            }
        )
        pred_bundle = predict_spectra(
            {"Ti2p": TrainedModelEntry(model=model, window_size=12, stride=4)},
            SpectralDataBundle(x, e, df_meta),
            config={
                "source_tool": "K4",
                "target_tool": "J5",
                "use_sliding_window": True,
                "clamp_non_negative": True,
            },
        )
        np.testing.assert_allclose(
            pred_bundle.ary_intensity, seq, rtol=1e-5, atol=1e-6
        )
        crit = SpectralLoss({"l2_weight": 0.0})
        loss_full = evaluate_sliding_window(model, ds, crit, sw_cfg)
        loss_sub = evaluate_sliding_window(
            model, Subset(ds, list(range(len(ds)))), crit, sw_cfg
        )
        self.assertAlmostEqual(loss_full, loss_sub, places=6)

    def test_vectorized_film_sw_eval_parity(self) -> None:
        """Verify vectorized FiLM SW eval matches sample-by-sample path."""

        rng = np.random.default_rng(7)
        n_samples, n_points = 4, 40
        x_arr = rng.uniform(1.0, 5.0, (n_samples, n_points)).astype(np.float32)
        y_arr = (x_arr * 1.1).astype(np.float32)
        e_arr = np.tile(
            np.linspace(450.0, 470.0, n_points, dtype=np.float32),
            (n_samples, 1),
        )
        meta = [
            {
                "die_index": 0,
                "source_tool_index": 0,
                "target_tool_index": 1,
                "region_index": 0,
                "element_bitmask": 1,
                "total_flux_single_die_standardized": float(i - 1.5),
                "time_standardized": float(i * 0.2),
                "relative_intensity_single_region": 1.0,
            }
            for i in range(n_samples)
        ]
        ds = SpectrumPairDataset(x_arr, y_arr, energy=e_arr, metadata=meta)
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
            "film_internal_layers": True,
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
        torch.manual_seed(11)
        model = ResNet1D(12, config=film_cfg)
        with torch.no_grad():
            for param in model.parameters():
                if param.dim() == 2:
                    param.add_(torch.randn_like(param) * 0.05)
        crit = SpectralLoss({"w_mse": 1.0, "l2_weight": 0.0})
        eval_cfg = {"window_size": 12, "stride": 5, "batch_size": 4}
        loss_vec = evaluate_sliding_window(model, ds, crit, config=eval_cfg)
        loss_seq = evaluate_sliding_window_sample_by_sample(
            model, ds, crit, eval_cfg
        )
        self.assertAlmostEqual(loss_vec, loss_seq, places=5)

        # Energy-conditioned SW inference must fail early when energy is None.
        energy_model = ResNet1D(
            12, config={**film_cfg, "film_shortcut": False}
        )
        with self.assertRaisesRegex(ValueError, "energy"):
            predict_sliding_window_spectra(
                energy_model, x_arr, config=eval_cfg, energy=None
            )

    def test_spectrum_pair_energy_bounds_caching(self) -> None:
        """Verify cached energy_bounds matches endpoints, single-pt, empty."""
        x = np.ones((3, 5), dtype=np.float32)
        e = np.array(
            [
                [10.0, 11.0, 12.0, 13.0, 14.0],
                [20.0, 22.0, 24.0, 26.0, 28.0],
                [30.0, 31.0, 32.0, 33.0, 34.0],
            ],
            dtype=np.float32,
        )
        ds = SpectrumPairDataset(x, x, energy=e)
        self.assertIsNotNone(ds.energy_bounds)
        np.testing.assert_allclose(
            ds[1]["energy_bounds"].numpy(), np.array([20.0, 28.0], dtype=np.float32)
        )

        ds_single = SpectrumPairDataset(
            np.ones((2, 1), dtype=np.float32),
            np.ones((2, 1), dtype=np.float32),
            energy=np.array([[5.0], [9.0]], dtype=np.float32),
        )
        np.testing.assert_allclose(
            ds_single[0]["energy_bounds"].numpy(),
            np.array([5.0, 5.0], dtype=np.float32),
        )

        ds_empty = SpectrumPairDataset(
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=np.float32),
            energy=np.empty((0, 0), dtype=np.float32),
        )
        self.assertIsNone(ds_empty.energy_bounds)

    def test_film_sw_eval_missing_energy_falls_back_cleanly(self) -> None:
        """Verify encode_energy=True FiLM SW eval falls back when energy absent."""
        ds_no_e = SpectrumPairDataset(
            np.ones((2, 20), dtype=np.float32),
            np.ones((2, 20), dtype=np.float32),
        )
        model = ResNet1D(
            8,
            config={
                "resnet_channel": 4,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "shortcut": True,
                "use_film": True,
                "encode_die": False,
                "encode_tool": False,
                "encode_flux": False,
                "encode_time": False,
                "encode_energy": True,
                "encode_region": False,
                "encode_relative_intensity": False,
                "encode_elements": False,
                "num_dies": 1,
                "num_tools": 1,
                "num_regions": 1,
                "num_elements": 1,
                "hidden_dim": 4,
                "energy_scale_ev": 1000.0,
            },
        )
        with self.assertRaises(ValueError):
            evaluate_sliding_window(
                model, ds_no_e, SpectralLoss(), {"window_size": 8, "stride": 4}
            )


if __name__ == "__main__":
    unittest.main()

