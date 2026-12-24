"""Parametrized behavioral & scientific-invariant contract tests for all models."""

import unittest
import warnings

import torch
import torch.nn as nn

from models.aspp import ASPPModule1D, ResNet1DBackbone
from models.factory import (
    MODEL_REGISTRY,
    NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
    NO_SLIDING_WINDOW_MODEL_TYPES,
    instantiate_model,
    register_model,
)
from models.layers import BaseSpectralModel1D, _extract_and_clamp_shortcut_gain
from models.orchestration import perform_model_training_and_bayesian_optimization
from models.trainer import train_model_region
from models.dataset import SpectrumPairDataset
from models.cost import SpectralLoss


def _hardware_film_cfg() -> dict[str, object]:
    """Return minimal hardware-only FiLM config compatible with all models."""
    return {
        "use_film": True,
        "hidden_dim": 8,
        "num_dies": 3,
        "num_tools": 2,
        "num_regions": 4,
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


def _make_cond(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """Return matching FiLM condition dictionary."""
    return {
        "die_one_hot": torch.eye(3)[:batch_size],
        "source_tool_one_hot": torch.tensor([[1.0, 0.0]] * batch_size),
        "target_tool_one_hot": torch.tensor([[0.0, 1.0]] * batch_size),
        "region_one_hot": torch.eye(4)[:batch_size],
        "element_multi_hot": torch.tensor([[1.0, 1.0]] * batch_size),
        "time_standardized": torch.linspace(-0.5, 0.5, batch_size).unsqueeze(-1),
        "total_flux_single_die_standardized": torch.linspace(0.1, 0.9, batch_size).unsqueeze(-1),
        "relative_intensity_single_region": torch.full((batch_size, 1), 0.75),
        "energy_bounds": torch.tensor([[0.45, 0.47]] * batch_size),
    }


def _model_cfg(model_type: str, *, use_film: bool = False) -> dict[str, object]:
    """Return minimal valid config for any registered model_type."""
    base: dict[str, object] = {
        "kernel_size": 3,
        "dropout": 0.0,
        "use_batch_norm": False,
        "padding_mode": "reflect",
        "shortcut": True,
        "use_film": use_film,
    }
    if use_film:
        base.update(_hardware_film_cfg())

    if model_type in ("resnet", "resnet_1homo"):
        return {**base, "resnet_channel": 8, "num_layers": 3}
    if model_type in ("unet", "unet_1homo"):
        return {**base, "unet_channel": 8, "depth": 2}
    if model_type in ("aspp", "aspp_1homo"):
        return {
            **base,
            "aspp_backbone_channel": 8,
            "aspp_channel": 8,
            "multi_grid": [1, 2],
            "aspp_rates": [1, 2, 4],
        }
    if model_type == "aspp_with_transformer":
        return {
            **base,
            "aspp_backbone_channel": 8,
            "aspp_channel": 8,
            "multi_grid": [1, 2],
            "aspp_rates": [1, 2, 4],
            "transformer_heads": 2,
            "transformer_layers": 1,
            "transformer_dim_feedforward": 16,
            "energy_scale_ev": 1000.0,
        }
    if model_type == "inception_time":
        return {
            **base,
            "inception_channel": 4,
            "bottleneck_channels": 4,
            "kernel_sizes": [3, 5],
            "num_blocks": 1,
            "modules_per_block": 1,
        }
    if model_type == "tcn":
        return {**base, "tcn_channel": 8, "dilations": [1, 2]}
    if model_type == "fpn":
        return {**base, "fpn_base_channel": 8, "fpn_pyramid_channel": 8, "depth": 2}
    if model_type == "1homo":
        return {
            **base,
            "micro_refinement_type": "cnn",
            "micro_refinement_channels": 8,
            "micro_refinement_depth": 2,
            "micro_refinement_kernel_size": 3,
            "use_inelastic_tail": True,
        }
    raise ValueError(f"Missing test config builder for model_type={model_type!r}")


def _forward(model: nn.Module, model_type: str, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
    """Invoke model forward, passing energy when required by the architecture."""
    if model_type in ("1homo", "aspp_with_transformer"):
        e = torch.linspace(452.0, 470.0, x.shape[-1]).unsqueeze(0).expand(x.shape[0], -1)
        return model(x, energy=e, **kwargs)
    return model(x, **kwargs)


class TestModelContracts(unittest.TestCase):
    """Cross-architecture behavioral and scientific-invariant contracts."""

    def test_registry_covers_expected_architectures(self) -> None:
        """All 11 active architectures match MODEL_SPECS and capability sets."""
        import schemas.model_specs as cio

        self.assertEqual(set(cio.MODEL_SPECS.keys()), set(MODEL_REGISTRY.keys()))
        self.assertEqual(
            cio.NO_SLIDING_WINDOW_MODEL_TYPES, NO_SLIDING_WINDOW_MODEL_TYPES
        )
        self.assertEqual(
            cio.NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
            NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
        )
        with self.assertRaises(ValueError):
            instantiate_model("nonexistent_arch", seq_len=32)

    def test_custom_model_registration(self) -> None:
        """Custom BaseSpectralModel1D subclasses can be registered and instantiated."""
        class _DummyModel(BaseSpectralModel1D):
            def __init__(self, seq_len: int, config: dict | None = None) -> None:
                super().__init__()
                self.conv = nn.Conv1d(1, 1, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.validate_input(x)
                return self.conv(x)

        register_model("_test_dummy_spectral", _DummyModel)
        try:
            m = instantiate_model("_test_dummy_spectral", seq_len=24)
            self.assertEqual(m(torch.randn(2, 1, 24)).shape, (2, 1, 24))
            self.assertGreater(m.get_l2_regularization().item(), 0.0)
            with self.assertRaises(ValueError):
                m(torch.randn(2, 24))
        finally:
            from models.factory import MODEL_REGISTRATIONS

            MODEL_REGISTRATIONS.pop("_test_dummy_spectral", None)
            MODEL_REGISTRY.pop("_test_dummy_spectral", None)

    def test_forward_shapes_l2_and_gradients_all_models(self) -> None:
        """Every registered model preserves (B, 1, L), rejects 2D, and backprops."""
        for model_type in sorted(MODEL_REGISTRY):
            for seq_len in (25, 32):
                with self.subTest(model_type=model_type, seq_len=seq_len):
                    model = instantiate_model(model_type, seq_len, _model_cfg(model_type))
                    with self.assertRaises(ValueError):
                        _forward(model, model_type, torch.randn(2, seq_len))

                    x = torch.rand(2, 1, seq_len) + 0.2
                    y = _forward(model, model_type, x)
                    self.assertEqual(y.shape, (2, 1, seq_len))
                    self.assertFalse(torch.isnan(y).any())

                    l2 = model.get_l2_regularization()
                    self.assertTrue(torch.isfinite(l2) and l2.item() >= 0.0)
                    loss = y.pow(2).mean() + 1e-4 * l2
                    loss.backward()
                    self.assertTrue(
                        any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())
                    )

    def test_film_identity_init_and_modulation_all_models(self) -> None:
        """FiLM starts as identity at init and modulates output with gradients when perturbed."""
        cond = _make_cond(batch_size=2)
        for model_type in sorted(MODEL_REGISTRY):
            with self.subTest(model_type=model_type):
                model = instantiate_model(model_type, 32, _model_cfg(model_type, use_film=True))
                model.eval()
                x = torch.rand(2, 1, 32) + 0.2
                with torch.no_grad():
                    y_cond = _forward(model, model_type, x, cond=cond)
                    self.assertEqual(y_cond.shape, (2, 1, 32))
                    if model_type != "1homo":
                        y_none = _forward(model, model_type, x, cond=None)
                        torch.testing.assert_close(y_cond, y_none, atol=1e-5, rtol=1e-5)

                # Perturb FiLM projections and verify gradients reach FiLM
                with torch.no_grad():
                    for p in model.film_gen.parameters():
                        p.add_(0.25)
                model.train()
                y_mod = _forward(model, model_type, x, cond=cond)
                y_mod.pow(2).mean().backward()
                self.assertTrue(
                    any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.film_gen.parameters())
                )

    def test_film_shortcut_contract(self) -> None:
        """film_shortcut=True works across architectures and clamps negative gain per sample."""
        cond = _make_cond(batch_size=2)
        gains = torch.tensor([[1.0], [-1.0]], requires_grad=True)
        with self.assertWarns(UserWarning):
            clamped = _extract_and_clamp_shortcut_gain([(gains, torch.zeros_like(gains))], "Test")
        clamped.sum().backward()
        self.assertEqual(clamped[0].item(), 1.0)
        self.assertGreater(clamped[1].item(), 0.0)

        # Independence of batch composition
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            single = torch.tensor([[-1.0]], requires_grad=True)
            clamped_single = _extract_and_clamp_shortcut_gain([(single, torch.zeros_like(single))], "Test")
            clamped_single.sum().backward()
            torch.testing.assert_close(clamped[1], clamped_single[0])
            torch.testing.assert_close(gains.grad[1], single.grad[0])

        for model_type in ("resnet", "unet", "aspp", "aspp_with_transformer", "fpn", "inception_time", "tcn"):
            with self.subTest(model_type=model_type):
                cfg = {**_model_cfg(model_type, use_film=True), "film_shortcut": True}
                model = instantiate_model(model_type, 32, cfg)
                y = _forward(model, model_type, torch.randn(2, 1, 32), cond=cond)
                self.assertEqual(y.shape, (2, 1, 32))

    def test_strict_one_homogeneity_and_structural_guards(self) -> None:
        """1-homogeneous models satisfy f(c*x) == c*f(x), have no bias/BN, and reject stoichiometry FiLM."""
        homo_types = ("resnet_1homo", "unet_1homo", "aspp_1homo", "1homo")
        cond = _make_cond(batch_size=2)
        torch.manual_seed(17)
        x = torch.rand(2, 1, 32) + 0.2

        for model_type in homo_types:
            with self.subTest(model_type=model_type):
                cfg = _model_cfg(model_type, use_film=True)
                model = instantiate_model(model_type, 32, cfg)

                convs = [m for m in model.modules() if isinstance(m, nn.Conv1d)]
                bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
                self.assertTrue(all(c.bias is None for c in convs))
                self.assertEqual(len(bns), 0)

                # Perturb all parameters (including FiLM beta_projs) to verify structural 1-homogeneity
                rng = torch.Generator().manual_seed(42)
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(0.08 * torch.randn(p.shape, generator=rng, dtype=p.dtype))
                model.eval()
                with torch.no_grad():
                    y_1 = _forward(model, model_type, x, cond=cond)
                    for scale in (0.25, 3.5):
                        y_s = _forward(model, model_type, scale * x, cond=cond)
                        torch.testing.assert_close(y_s, scale * y_1, atol=1e-4, rtol=1e-4)

                # Reject stoichiometry-coupled FiLM flags
                for bad_flag in ("encode_flux", "encode_relative_intensity"):
                    bad_cfg = {**_model_cfg(model_type, use_film=True), bad_flag: True}
                    with self.assertRaises(ValueError):
                        instantiate_model(model_type, 32, bad_cfg)

    def test_capability_guards_sliding_window_and_energy_channels(self) -> None:
        """Unsupported models reject sliding window and early energy channels."""
        ds = SpectrumPairDataset(torch.ones(4, 24), torch.ones(4, 24))

        for model_type in sorted(NO_SLIDING_WINDOW_MODEL_TYPES):
            with self.subTest(guard="sliding_window", model_type=model_type):
                cfg = {**_model_cfg(model_type), "use_sliding_window": True}
                with self.assertRaises(ValueError):
                    instantiate_model(model_type, 24, cfg)
                with self.assertRaises(ValueError):
                    train_model_region(ds, ds, config={"model_type": model_type, **cfg})
                with self.assertRaises(ValueError):
                    from utility.contracts import DatasetBundle

                    perform_model_training_and_bayesian_optimization(
                        {
                            "Al2p": DatasetBundle(
                                dataset_train=ds,
                                dataset_val=ds,
                                dataset_test=None,
                                dataset_train_full=ds,
                                window_size_points=24,
                                sliding_stride_points=24,
                                full_spectrum_length=24,
                            )
                        },
                        SpectralLoss(),
                        config={"model_type": model_type, "use_sliding_window": True, "train_config": cfg},
                    )

        for model_type in sorted(NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES):
            with self.subTest(guard="energy_input_channels", model_type=model_type):
                cfg = {**_model_cfg(model_type), "use_energy_input_channels": True}
                with self.assertRaises(ValueError):
                    instantiate_model(model_type, 24, cfg)

    def test_aspp_multi_grid_and_atrous_branches(self) -> None:
        """ASPP backbone and module adapt to dynamic multi_grid and aspp_rates."""
        backbone = ResNet1DBackbone(1, 16, multi_grid=(1, 2, 4), kernel_size=3)
        self.assertEqual(len(backbone.blocks), 3)
        aspp = ASPPModule1D(16, 16, aspp_rates=(3, 6, 9), kernel_size=3)
        self.assertEqual(len(aspp.atrous_branches), 3)
        self.assertEqual(aspp(torch.randn(2, 16, 40)).shape, (2, 16, 40))

    def test_model_registry_lockstep_and_dynamic_registration(self) -> None:
        """MODEL_SPECS matches MODEL_REGISTRATIONS and register_model works."""
        import models.factory as factory_mod
        from models.bo_search_space import resolve_active_search_keys
        from schemas.model_specs import MODEL_SPECS

        self.assertFalse(hasattr(factory_mod, "MODEL_CLASS_MAP"))
        self.assertEqual(
            set(MODEL_SPECS.keys()), set(factory_mod.MODEL_REGISTRATIONS.keys())
        )

        class _DummyCustomModel(nn.Module):
            supports_sliding_window = False
            supports_energy_input_channels = False

            def __init__(self, seq_len: int, config: dict | None = None) -> None:
                super().__init__()
                self.seq_len = seq_len

            def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
                return x

        name = "_test_dynamic_custom_arch"
        try:
            factory_mod.register_model(name, _DummyCustomModel)
            inst = instantiate_model(name, 16, {})
            self.assertIsInstance(inst, _DummyCustomModel)
            keys = resolve_active_search_keys(name, False)
            self.assertIn("learning_rate", keys)
        finally:
            factory_mod.MODEL_REGISTRATIONS.pop(name, None)
            factory_mod.MODEL_REGISTRY.pop(name, None)


if __name__ == "__main__":
    unittest.main()
