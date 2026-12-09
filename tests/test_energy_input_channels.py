"""Unit and integration tests for early 3-channel energy coordinate input."""

import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Subset

from models.bayesian_opt import optimize_model_hyperparameters
from models.cost import SpectralLoss
from models.dataset import SpectrumPairDataset, SpectrumPatchDataset
from models.factory import (
    NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
    instantiate_model,
)
from models.inference import (
    _predict_sliding_window_region,
    predict_sliding_window_spectra,
    predict_sliding_window_spectrum,
    predict_spectra,
)
from models.orchestration import perform_model_training_and_bayesian_optimization
from models.trainer import evaluate_sliding_window, train_model_region


def _make_energy(
    batch_size: int,
    seq_len: int,
    low_ev: float = 452.0,
    high_ev: float = 470.0,
) -> torch.Tensor:
    """Create a (batch_size, 1, seq_len) binding-energy tensor in eV."""
    grid = torch.linspace(low_ev, high_ev, steps=seq_len, dtype=torch.float32)
    return grid.view(1, 1, seq_len).expand(batch_size, 1, seq_len).clone()


def _base_film_cfg() -> dict[str, object]:
    """Return minimal valid FiLM config for film_shortcut tests."""
    return {
        "use_film": True,
        "encode_die": True,
        "encode_tool": True,
        "encode_flux": True,
        "encode_time": True,
        "encode_energy": True,
        "encode_region": True,
        "encode_relative_intensity": True,
        "encode_elements": False,
        "num_dies": 3,
        "num_tools": 2,
        "num_regions": 4,
        "num_elements": 2,
        "hidden_dim": 16,
    }


def _make_cond(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """Return matching FiLM condition dictionary."""
    return {
        "die_one_hot": torch.eye(3)[:batch_size],
        "source_tool_one_hot": torch.tensor([[1.0, 0.0]] * batch_size),
        "target_tool_one_hot": torch.tensor([[0.0, 1.0]] * batch_size),
        "time_standardized": torch.linspace(-0.5, 0.5, batch_size).unsqueeze(-1),
        "total_flux_single_die_standardized": torch.linspace(
            0.1, 0.9, batch_size
        ).unsqueeze(-1),
        "region_one_hot": torch.eye(4)[:batch_size],
        "relative_intensity_single_region": torch.full((batch_size, 1), 0.75),
        "energy_bounds": torch.tensor([[0.45, 0.47]] * batch_size),
    }


def _model_cfg(model_type: str, *, use_energy_ch: bool) -> dict[str, object]:
    """Build compact model config for one of the 5 supported architectures."""
    base: dict[str, object] = {
        "kernel_size": 3,
        "dropout": 0.0,
        "use_batch_norm": True,
        "padding_mode": "reflect",
        "use_film": False,
        "use_energy_input_channels": use_energy_ch,
        "energy_scale_ev": 1000.0,
    }
    if model_type == "resnet":
        return {**base, "resnet_channel": 8, "num_layers": 3}
    if model_type == "resnet_film_shortcut":
        return {
            **base,
            "resnet_channel": 8,
            "num_layers": 3,
            "film_shortcut": True,
            **_base_film_cfg(),
        }
    if model_type == "unet":
        return {**base, "unet_channel": 8, "depth": 2}
    if model_type == "aspp":
        return {**base, "aspp_backbone_channel": 8, "aspp_channel": 8}
    raise ValueError(f"Unexpected model_type {model_type!r}")


def _first_conv_in_channels(model: nn.Module) -> int:
    """Return input channels of the first Conv1d layer in model."""
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            return int(mod.in_channels)
    raise AssertionError("Model has no Conv1d layers.")


class TestEnergyInputChannelsModels(unittest.TestCase):
    """Architecture, gradient, disambiguation, and guard tests."""

    SUPPORTED_MODELS = (
        "resnet",
        "resnet_film_shortcut",
        "unet",
        "aspp",
    )

    def _assert_finite_grads(self, model: nn.Module, model_type: str) -> None:
        """Verify all active trainable parameters receive finite gradients."""
        for name, param in model.named_parameters():
            if (
                model_type == "resnet_film_shortcut"
                and "shortcut_film_gen.beta_projs" in name
            ):
                continue
            if param.requires_grad:
                self.assertIsNotNone(
                    param.grad, f"{model_type}.{name} has None grad"
                )
                self.assertTrue(
                    torch.isfinite(param.grad).all(),
                    f"{model_type}.{name} has non-finite grad",
                )

    def test_stem_channels_shapes_and_gradients(self) -> None:
        """Verify 3-channel stem, shapes, L2, and non-zero finite gradients."""
        torch.manual_seed(17)
        for model_type in self.SUPPORTED_MODELS:
            for use_e in (False, True):
                with self.subTest(model_type=model_type, use_energy_ch=use_e):
                    cfg = _model_cfg(model_type, use_energy_ch=use_e)
                    arch = (
                        "resnet"
                        if model_type == "resnet_film_shortcut"
                        else model_type
                    )
                    model = instantiate_model(arch, seq_len=25, config=cfg)
                    self.assertEqual(
                        _first_conv_in_channels(model), 3 if use_e else 1
                    )
                    x = torch.randn(2, 1, 25)
                    cond = (
                        _make_cond(2)
                        if model_type == "resnet_film_shortcut"
                        else None
                    )
                    e = _make_energy(2, 25) if use_e else None
                    y = model(x, cond=cond, energy=e)
                    self.assertEqual(y.shape, (2, 1, 25))
                    self.assertFalse(torch.isnan(y).any())

                    loss = (
                        torch.mean((y - x) ** 2)
                        + 1e-4 * model.get_l2_regularization()
                    )
                    loss.backward()
                    self._assert_finite_grads(model, model_type)

    def test_region_disambiguation_without_film(self) -> None:
        """Verify energy-channel models distinguish regions without FiLM."""
        x = torch.randn(1, 1, 24)
        e_hf = _make_energy(1, 24, 14.0, 22.0)
        e_ti = _make_energy(1, 24, 452.0, 468.0)

        for model_type in ("resnet", "unet", "aspp"):
            for use_e in (False, True):
                with self.subTest(model_type=model_type, use_energy_ch=use_e):
                    torch.manual_seed(29)
                    model = instantiate_model(
                        model_type,
                        seq_len=24,
                        config=_model_cfg(model_type, use_energy_ch=use_e),
                    )
                    model.eval()
                    with torch.no_grad():
                        y_hf = model(x, energy=e_hf)
                        y_ti = model(x, energy=e_ti)
                    if use_e:
                        self.assertFalse(torch.allclose(y_hf, y_ti, atol=1e-5))
                    else:
                        self.assertTrue(torch.allclose(y_hf, y_ti, atol=1e-6))

    def test_energy_validation_and_untouched_model_guards(self) -> None:
        """Verify missing/bad energy errors and untouched-model rejections."""
        model = instantiate_model(
            "resnet", seq_len=16, config=_model_cfg("resnet", use_energy_ch=True)
        )
        x = torch.randn(2, 1, 16)
        with self.assertRaisesRegex(ValueError, "requires binding-energy"):
            model(x)
        with self.assertRaisesRegex(ValueError, "must have shape"):
            model(x, energy=torch.randn(2, 2, 16))
        bad_e = _make_energy(2, 16)
        bad_e[0, 0, 2] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            model(x, energy=bad_e)

        with self.assertRaisesRegex(ValueError, "energy_scale_ev"):
            instantiate_model(
                "unet",
                seq_len=16,
                config={**_model_cfg("unet", use_energy_ch=True), "energy_scale_ev": 0.0},
            )

        ds = SpectrumPairDataset(
            np.ones((4, 32), dtype=np.float32),
            np.ones((4, 32), dtype=np.float32),
            energy=np.tile(np.linspace(450, 470, 32, dtype=np.float32), (4, 1)),
        )
        for bad_type in sorted(NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES):
            with self.subTest(model_type=bad_type):
                with self.assertRaisesRegex(ValueError, "use_energy_input_channels=True"):
                    instantiate_model(
                        bad_type, seq_len=32, config={"use_energy_input_channels": True}
                    )
                with self.assertRaisesRegex(ValueError, "use_energy_input_channels=True"):
                    train_model_region(
                        ds,
                        ds,
                        config={"model_type": bad_type, "use_energy_input_channels": True},
                    )
                with self.assertRaisesRegex(ValueError, "use_energy_input_channels=True"):
                    optimize_model_hyperparameters(
                        ds,
                        ds,
                        config={
                            "model_type": bad_type,
                            "use_energy_input_channels": True,
                            "num_trials": 1,
                        },
                    )


class TestEnergyInputChannelsSlidingWindowAndPipeline(unittest.TestCase):
    """Sliding-window parity and end-to-end training/prediction tests."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build multi-region synthetic spectra and energy arrays."""
        rng = np.random.default_rng(7)
        x = rng.uniform(1.0, 5.0, size=(6, 40)).astype(np.float32)
        y = (x * 1.1).astype(np.float32)
        e = np.vstack(
            [
                np.tile(np.linspace(14.0, 22.0, 40, dtype=np.float32), (3, 1)),
                np.tile(np.linspace(452.0, 470.0, 40, dtype=np.float32), (3, 1)),
            ]
        )
        cls.x = x
        cls.y = y
        cls.e = e
        cls.ds = SpectrumPairDataset(x, y, energy=e)

    def test_patch_dataset_energy_slicing_and_concat_guard(self) -> None:
        """Verify SpectrumPatchDataset slices energy and enforces parity."""
        p_with_e = SpectrumPatchDataset(self.ds, window_size=12, stride=4)
        self.assertIn("energy", p_with_e[0])
        self.assertEqual(p_with_e[0]["energy"].shape, (1, 12))

        ds_no_e = SpectrumPairDataset(self.x, self.y)
        p_no_e = SpectrumPatchDataset(ds_no_e, window_size=12, stride=4)
        with self.assertRaisesRegex(ValueError, "energy grids"):
            SpectrumPatchDataset.concatenate([p_with_e, p_no_e])

    def test_sliding_window_vectorized_parity_with_energy(self) -> None:
        """Verify vectorized SW prediction/evaluation parity with energy."""
        model = instantiate_model(
            "unet",
            seq_len=12,
            config=_model_cfg("unet", use_energy_ch=True),
        )
        model.eval()
        sw_cfg = {"window_size": 12, "stride": 4, "clamp_non_negative": True}

        vec = predict_sliding_window_spectra(
            model, self.x, config=sw_cfg, energy=self.e
        )
        seq = np.vstack(
            [
                predict_sliding_window_spectrum(
                    model, self.x[i], config=sw_cfg, energy=self.e[i]
                )
                for i in range(len(self.x))
            ]
        )
        np.testing.assert_allclose(vec, seq, rtol=1e-5, atol=1e-6)

        group = pd.DataFrame(
            {"region": ["Ti2p"] * len(self.x), "region_index": [0] * len(self.x)}
        )
        reg = _predict_sliding_window_region(
            model_entry=model,
            region_x=self.x,
            orig_indices=np.arange(len(self.x)),
            group=group,
            device=torch.device("cpu"),
            cfg={**sw_cfg, "ary_energy": self.e},
        )
        np.testing.assert_allclose(reg, seq, rtol=1e-5, atol=1e-6)

        crit = SpectralLoss({"l2_weight": 0.0})
        loss_full = evaluate_sliding_window(model, self.ds, crit, sw_cfg)
        loss_sub = evaluate_sliding_window(
            model, Subset(self.ds, list(range(len(self.ds)))), crit, sw_cfg
        )
        self.assertAlmostEqual(loss_full, loss_sub, places=6)

    def test_sliding_window_and_full_spectrum_training_and_prediction(self) -> None:
        """Verify end-to-end training + predict_spectra with energy channels."""
        df_meta = pd.DataFrame(
            {
                "spectrum_index": np.arange(6),
                "target_spectrum_index": np.arange(6),
                "measurement_id": [f"M{i // 2}" for i in range(6)],
                "target_measurement_id": [f"T{i // 2}" for i in range(6)],
                "tool": ["J4"] * 6,
                "target_tool": ["J5"] * 6,
                "material": ["TiAlC"] * 6,
                "die": [0, 1] * 3,
                "region": ["Hf4f"] * 3 + ["Ti2p"] * 3,
                "region_index": [0] * 3 + [1] * 3,
                "split": ["train", "train", "val", "train", "train", "test"],
            }
        )
        bundles = {
            "all": {
                "dataset_train": SpectrumPatchDataset(self.ds, 12, 4),
                "dataset_val": self.ds,
                "dataset_train_full": self.ds,
                "window_size_points": 12,
                "sliding_stride_points": 4,
                "full_spectrum_length": 40,
            }
        }
        res = perform_model_training_and_bayesian_optimization(
            bundles,
            SpectralLoss(),
            config={
                "model_type": "resnet",
                "unified_model": True,
                "use_energy_input_channels": True,
                "train_config": {
                    **_model_cfg("resnet", use_energy_ch=True),
                    "epochs": 2,
                    "batch_size": 4,
                    "learning_rate": 1e-3,
                    "verbose": False,
                },
            },
        )
        self.assertIn("all", res["models"])
        pred_i, pred_e, pred_meta = predict_spectra(
            models=res["models"],
            data=(self.x, self.e, df_meta),
            config={
                "source_tool": "J4",
                "target_tool": "J5",
                "use_sliding_window": True,
                "clamp_non_negative": True,
            },
        )
        self.assertEqual(pred_i.shape, (6, 40))
        self.assertEqual(pred_e.shape, (6, 40))
        self.assertEqual(len(pred_meta), 6)


if __name__ == "__main__":
    unittest.main()
