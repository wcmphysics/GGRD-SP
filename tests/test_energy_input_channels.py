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
    """Disambiguation tests for early energy input channels."""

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
        from utility.contracts import TrainedModelEntry

        reg = _predict_sliding_window_region(
            TrainedModelEntry(
                model=model,
                window_size=sw_cfg["window_size"],
                stride=sw_cfg["stride"],
            ),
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


if __name__ == "__main__":
    unittest.main()
