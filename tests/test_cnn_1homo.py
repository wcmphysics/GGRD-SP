"""Unit and integration tests for *_1homo CNN architectures."""

import unittest

import numpy as np
import torch
import torch.nn as nn

from models.bo_search_space import check_trial_compatibility
from models.cnn_1homo import (
    ASPP1Homo1D,
    ResNet1Homo1D,
    UNet1Homo1D,
)
from models.dataset import SpectrumPairDataset
from models.factory import (
    NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
    NO_SLIDING_WINDOW_MODEL_TYPES,
    instantiate_model,
)
from models.trainer import train_model_region
from utility.config_loader import load_config, resolve_pipeline_config
from utility.config_schema import PipelineConfig


def _make_hardware_film_config() -> dict:
    """Return a valid hardware-only FiLM configuration for *_1homo models."""
    return {
        "use_film": True,
        "hidden_dim": 16,
        "num_dies": 2,
        "num_tools": 2,
        "num_regions": 2,
        "num_elements": 2,
        "encode_die": True,
        "encode_tool": True,
        "encode_flux": False,
        "encode_time": True,
        "encode_energy": True,
        "encode_region": True,
        "encode_relative_intensity": False,
        "encode_elements": True,
    }


def _make_hardware_cond(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """Build hardware-only FiLM condition tensors for batch_size samples."""
    return {
        "die_one_hot": torch.tensor([[1.0, 0.0]] * batch_size),
        "source_tool_one_hot": torch.tensor([[1.0, 0.0]] * batch_size),
        "target_tool_one_hot": torch.tensor([[0.0, 1.0]] * batch_size),
        "region_one_hot": torch.tensor([[1.0, 0.0]] * batch_size),
        "element_multi_hot": torch.tensor([[1.0, 1.0]] * batch_size),
        "time_standardized": torch.tensor([[0.25]] * batch_size),
        "energy_bounds": torch.tensor([[0.45, 0.47]] * batch_size),
    }


def _perturb_all_params(model: nn.Module, seed: int = 42) -> None:
    """Perturb all parameters (including FiLM beta_projs) to test invariants."""
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.08 * torch.randn(p.shape, generator=rng, dtype=p.dtype))


def _base_model_cfg(model_type: str) -> dict:
    """Return minimal valid config dict for direct instantiation."""
    common = {
        "kernel_size": 5,
        "dropout": 0.0,
        "use_batch_norm": False,
        "padding_mode": "reflect",
        "use_film": False,
        "shortcut": True,
    }
    if model_type in ("resnet", "resnet_1homo"):
        return {**common, "resnet_channel": 8, "num_layers": 3}
    if model_type in ("unet", "unet_1homo"):
        return {**common, "unet_channel": 8, "depth": 2}
    return {
        **common,
        "kernel_size": 3,
        "aspp_backbone_channel": 8,
        "aspp_channel": 8,
        "multi_grid": [1, 2],
        "aspp_rates": [1, 2, 4],
    }


class TestCNN1HomoProperties(unittest.TestCase):
    """Test structural invariants and strict 1-homogeneity of *_1homo CNNs."""

    def test_conv_bias_none_and_no_batch_norm(self) -> None:
        """All Conv1d layers must have bias=None and no BatchNorm1d may exist."""
        for model_type in ("resnet_1homo", "unet_1homo", "aspp_1homo"):
            for pad_mode in ("reflect", "zeros"):
                cfg = {
                    **_base_model_cfg(model_type),
                    "padding_mode": pad_mode,
                    **_make_hardware_film_config(),
                }
                model = instantiate_model(model_type, 32, config=cfg)
                convs = [m for m in model.modules() if isinstance(m, nn.Conv1d)]
                bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
                self.assertGreater(len(convs), 0)
                self.assertTrue(
                    all(c.bias is None for c in convs),
                    f"Found non-None Conv1d bias in {model_type} ({pad_mode=}).",
                )
                self.assertEqual(
                    len(bns),
                    0,
                    f"Found BatchNorm1d in {model_type} ({pad_mode=}).",
                )

    def test_strict_one_homogeneity_across_variants(self) -> None:
        """Verify f(c * x) == c * f(x) for c > 0 across FiLM & shortcut modes."""
        torch.manual_seed(17)
        x = torch.rand(2, 1, 32) + 0.2
        cond = _make_hardware_cond(batch_size=2)
        variants = [
            {"use_film": False, "shortcut": True, "padding_mode": "reflect"},
            {"use_film": False, "shortcut": False, "padding_mode": "zeros"},
            {
                **_make_hardware_film_config(),
                "shortcut": True,
                "film_shortcut": False,
                "film_internal_layers": True,
            },
            {
                **_make_hardware_film_config(),
                "shortcut": True,
                "film_shortcut": True,
                "film_internal_layers": False,
            },
            {
                **_make_hardware_film_config(),
                "shortcut": True,
                "film_shortcut": True,
                "film_internal_layers": True,
            },
        ]
        for model_type in ("resnet_1homo", "unet_1homo", "aspp_1homo"):
            for idx, v_cfg in enumerate(variants):
                cfg = {**_base_model_cfg(model_type), **v_cfg}
                if model_type == "unet_1homo" and idx == 1:
                    cfg["activation"] = "leaky_relu"
                model = instantiate_model(model_type, 32, config=cfg)
                _perturb_all_params(model, seed=100 + idx)
                model.eval()
                call_cond = cond if cfg["use_film"] else None
                with torch.no_grad():
                    y_base = model(x, cond=call_cond)
                    for scale in (0.05, 0.37, 3.5, 42.0):
                        y_scaled = model(scale * x, cond=call_cond)
                        self.assertTrue(
                            torch.allclose(
                                y_scaled, scale * y_base, rtol=1e-4, atol=1e-5
                            ),
                            f"1-homogeneity failed for {model_type}, "
                            f"variant={idx}, scale={scale}.",
                        )

    def test_standard_models_keep_bias_and_beta_film(self) -> None:
        """Standard resnet, unet, aspp retain Conv1d biases and beta FiLM."""
        torch.manual_seed(5)
        x = torch.rand(2, 1, 32) + 0.2
        cond = _make_hardware_cond(batch_size=2)
        for model_type in ("resnet", "unet", "aspp"):
            cfg = {**_base_model_cfg(model_type), **_make_hardware_film_config()}
            model = instantiate_model(model_type, 32, config=cfg)
            convs = [m for m in model.modules() if isinstance(m, nn.Conv1d)]
            self.assertTrue(any(c.bias is not None for c in convs))
            _perturb_all_params(model, seed=77)
            model.eval()
            with torch.no_grad():
                y1 = model(x, cond=cond)
                y2 = model(5.0 * x, cond=cond)
            self.assertFalse(
                torch.allclose(y2, 5.0 * y1, rtol=1e-3, atol=1e-4),
                f"Standard {model_type} should not be 1-homogeneous with bias+beta.",
            )


class TestCNN1HomoValidationAndIntegration(unittest.TestCase):
    """Test strict validation, config loading, BO, SW, and training."""

    def test_registry_and_compatibility_sets(self) -> None:
        """*_1homo models reject energy channels and allow sliding window."""
        for model_type in ("resnet_1homo", "unet_1homo", "aspp_1homo"):
            self.assertIn(model_type, NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES)
            self.assertNotIn(model_type, NO_SLIDING_WINDOW_MODEL_TYPES)

    def test_rejects_forbidden_flags_at_init(self) -> None:
        """Model constructors raise ValueError on BatchNorm, energy, or flux."""
        cls_map = {
            "resnet_1homo": ResNet1Homo1D,
            "unet_1homo": UNet1Homo1D,
            "aspp_1homo": ASPP1Homo1D,
        }
        for model_type, cls in cls_map.items():
            base = _base_model_cfg(model_type)
            with self.assertRaises(ValueError):
                cls(32, config={**base, "use_batch_norm": True})
            with self.assertRaises(ValueError):
                cls(32, config={**base, "use_energy_input_channels": True})
            with self.assertRaises(ValueError):
                cls(
                    32,
                    config={
                        **base,
                        **_make_hardware_film_config(),
                        "encode_flux": True,
                    },
                )
            with self.assertRaises(ValueError):
                cls(
                    32,
                    config={
                        **base,
                        **_make_hardware_film_config(),
                        "encode_relative_intensity": True,
                    },
                )

    def test_bo_trial_compatibility_checks(self) -> None:
        """BO compatibility rejects use_batch_norm and intensity FiLM."""
        for model_type in ("resnet_1homo", "unet_1homo", "aspp_1homo"):
            self.assertIsNotNone(
                check_trial_compatibility(
                    {"use_batch_norm": True, "kernel_size": 3},
                    model_type,
                    32,
                    use_sw=False,
                )
            )
            self.assertIsNotNone(
                check_trial_compatibility(
                    {
                        "use_batch_norm": False,
                        "use_film": True,
                        "encode_flux": True,
                        "kernel_size": 3,
                    },
                    model_type,
                    32,
                    use_sw=False,
                )
            )
            self.assertIsNone(
                check_trial_compatibility(
                    {
                        "use_batch_norm": False,
                        "use_film": True,
                        "encode_flux": False,
                        "encode_relative_intensity": False,
                        "kernel_size": 3,
                    },
                    model_type,
                    32,
                    use_sw=False,
                )
            )

    def test_nmg_experiment_configs_and_schema_validation(self) -> None:
        """Dedicated nmg_nmg_e_*_1homo.yaml configs load and enforce rules."""
        for model_type in ("resnet_1homo", "unet_1homo", "aspp_1homo"):
            path = f"config/nmg_nmg_e_{model_type}.yaml"
            cfg = load_config(path, validate=True)
            resolved = resolve_pipeline_config(cfg)
            self.assertEqual(resolved["training"]["model_type"], model_type)
            self.assertFalse(resolved["training"]["train_config"]["use_batch_norm"])
            self.assertFalse(resolved["film"]["encode_flux"])
            self.assertFalse(resolved["film"]["encode_relative_intensity"])

            bad_bn = load_config(path, validate=False)
            bad_bn["training"]["train_config"]["use_batch_norm"] = True
            with self.assertRaises(ValueError):
                PipelineConfig.model_validate(bad_bn)

            bad_film = load_config(path, validate=False)
            bad_film["training"]["train_config"]["use_film"] = True
            bad_film["film"]["encode_flux"] = True
            with self.assertRaises(ValueError):
                PipelineConfig.model_validate(bad_film)

    def test_training_smoke_and_1homo_preserved(self) -> None:
        """Short training run preserves strict 1-homogeneity on *_1homo."""
        torch.manual_seed(9)
        n_samples, n_points = 6, 32
        x = np.random.default_rng(3).uniform(0.5, 2.0, (n_samples, n_points)).astype(
            np.float32
        )
        y = (1.1 * x).astype(np.float32)
        e = np.tile(np.linspace(450.0, 466.0, n_points, dtype=np.float32), (n_samples, 1))
        ds = SpectrumPairDataset(x, y, energy=e)

        for model_type in ("resnet_1homo", "unet_1homo", "aspp_1homo"):
            train_cfg = {
                **_base_model_cfg(model_type),
                "model_type": model_type,
                "epochs": 2,
                "batch_size": 3,
                "learning_rate": 1e-3,
                "early_stopping_patience": 5,
                "use_learning_rate_scheduler": False,
                "verbose": False,
                "device": "cpu",
                "n_points_generalized": n_points,
                "use_sliding_window": False,
            }
            result = train_model_region(ds, ds, config=train_cfg)
            model = result["model"]
            history = result["history"]
            self.assertEqual(len(history["train_loss"]), 2)
            model.eval()
            t_in = torch.from_numpy(x[:2]).unsqueeze(1)
            with torch.no_grad():
                out_1 = model(t_in)
                out_7 = model(7.5 * t_in)
            self.assertTrue(
                torch.allclose(out_7, 7.5 * out_1, rtol=1e-4, atol=1e-5)
            )


if __name__ == "__main__":
    unittest.main()
