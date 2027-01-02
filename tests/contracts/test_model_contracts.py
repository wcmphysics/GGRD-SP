"""Parametrized behavioral & scientific-invariant contract tests for all models."""

import unittest
import warnings

import numpy as np
import torch
import torch.nn as nn

from models.aspp import ASPPModule1D, ResNet1DBackbone
from models.cost import SpectralLoss
from models.dataset import SpectrumPairDataset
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
from tests.helpers import make_energy_tensor, make_film_cond, make_film_config


def _hardware_film_cfg() -> dict[str, object]:
    """Return minimal hardware-only FiLM config compatible with all models."""
    return make_film_config(
        hardware_only=True,
        use_film=True,
        hidden_dim=8,
        num_dies=3,
        num_tools=2,
        num_regions=4,
        num_elements=2,
        encode_region=True,
        encode_elements=True,
    )


def _make_cond(batch_size: int = 2) -> dict[str, torch.Tensor]:
    """Return matching FiLM condition dictionary."""
    return make_film_cond(
        batch_size=batch_size,
        num_dies=3,
        num_tools=2,
        num_regions=4,
        num_elements=2,
    )


_MODEL_EXTRA_CFGS: dict[str, dict[str, object]] = {
    "resnet": {"resnet_channel": 4, "num_layers": 3},
    "resnet_1homo": {"resnet_channel": 4, "num_layers": 3},
    "unet": {"unet_channel": 4, "depth": 2},
    "unet_1homo": {"unet_channel": 4, "depth": 2},
    "aspp": {
        "aspp_backbone_channel": 4,
        "aspp_channel": 4,
        "multi_grid": [1, 2],
        "aspp_rates": [1, 2, 4],
    },
    "aspp_1homo": {
        "aspp_backbone_channel": 4,
        "aspp_channel": 4,
        "multi_grid": [1, 2],
        "aspp_rates": [1, 2, 4],
    },
    "aspp_with_transformer": {
        "aspp_backbone_channel": 4,
        "aspp_channel": 4,
        "multi_grid": [1, 2],
        "aspp_rates": [1, 2, 4],
        "transformer_heads": 2,
        "transformer_layers": 1,
        "transformer_dim_feedforward": 8,
        "energy_scale_ev": 1000.0,
    },
    "inception_time": {
        "inception_channel": 4,
        "bottleneck_channels": 4,
        "kernel_sizes": [3, 5],
        "num_blocks": 1,
        "modules_per_block": 1,
    },
    "tcn": {"tcn_channel": 4, "dilations": [1, 2]},
    "fpn": {"fpn_base_channel": 4, "fpn_pyramid_channel": 4, "depth": 2},
    "1homo": {
        "micro_refinement_type": "cnn",
        "micro_refinement_channels": 4,
        "micro_refinement_depth": 2,
        "micro_refinement_kernel_size": 3,
        "use_inelastic_tail": True,
    },
    "mlp": {"mlp_hidden_dim": 8, "mlp_num_layers": 2},
    "mlp_1homo": {"mlp_hidden_dim": 8, "mlp_num_layers": 2},
    "basis_mlp": {"mlp_hidden_dim": 8, "mlp_num_layers": 2, "basis_modes": 8},
    "basis_mlp_1homo": {"mlp_hidden_dim": 8, "mlp_num_layers": 2, "basis_modes": 8},
}


def _model_cfg(model_type: str, *, use_film: bool = False) -> dict[str, object]:
    """Return minimal valid config for any registered model_type."""
    if model_type not in _MODEL_EXTRA_CFGS:
        raise ValueError(f"Missing test config builder for model_type={model_type!r}")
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
    return {**base, **_MODEL_EXTRA_CFGS[model_type]}


def _forward(model: nn.Module, model_type: str, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
    """Invoke model forward, passing energy when required by the architecture."""
    if model_type in ("1homo", "aspp_with_transformer"):
        e = torch.linspace(452.0, 470.0, x.shape[-1]).unsqueeze(0).expand(x.shape[0], -1)
        return model(x, energy=e, **kwargs)
    return model(x, **kwargs)


class TestModelContracts(unittest.TestCase):
    """Cross-architecture behavioral and scientific-invariant contracts."""

    def test_registry_lockstep_and_custom_registration(self) -> None:
        """MODEL_SPECS stays in lockstep with registry and register_model."""
        import models.factory as factory_mod
        import schemas.model_specs as cio
        from models.bo_search_space import resolve_active_search_keys

        self.assertEqual(set(cio.MODEL_SPECS.keys()), set(MODEL_REGISTRY.keys()))
        self.assertEqual(
            set(cio.MODEL_SPECS.keys()),
            set(factory_mod.MODEL_REGISTRATIONS.keys()),
        )
        self.assertEqual(cio.NO_SLIDING_WINDOW_MODEL_TYPES, NO_SLIDING_WINDOW_MODEL_TYPES)
        self.assertEqual(
            cio.NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
            NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES,
        )
        with self.assertRaises(ValueError):
            instantiate_model("nonexistent_arch", seq_len=32)

        class _DummyModel(BaseSpectralModel1D):
            def __init__(self, seq_len: int, config: dict | None = None) -> None:
                super().__init__()
                self.conv = nn.Conv1d(1, 1, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.validate_input(x)
                return self.conv(x)

        name = "_test_dummy_spectral"
        register_model(name, _DummyModel)
        try:
            m = instantiate_model(name, seq_len=24)
            out = m(torch.randn(2, 1, 24))
            assert isinstance(out, torch.Tensor)
            self.assertEqual(out.shape, (2, 1, 24))
            l2_fn = m.get_l2_regularization
            assert callable(l2_fn)
            self.assertGreater(l2_fn().item(), 0.0)
            with self.assertRaises(ValueError):
                m(torch.randn(2, 24))
            self.assertIn("learning_rate", resolve_active_search_keys(name, False))
        finally:
            factory_mod.MODEL_REGISTRATIONS.pop(name, None)
            MODEL_REGISTRY.pop(name, None)

    def test_forward_shapes_l2_and_gradients_all_models(self) -> None:
        """Every registered model preserves (B, 1, L), rejects 2D, and backprops."""
        for model_type in sorted(MODEL_REGISTRY):
            lengths = (25, 32) if model_type in ("unet", "1homo") else (25,)
            for seq_len in lengths:
                with self.subTest(model_type=model_type, seq_len=seq_len):
                    model = instantiate_model(model_type, seq_len, _model_cfg(model_type))
                    with self.assertRaises(ValueError):
                        _forward(model, model_type, torch.randn(2, seq_len))

                    x = torch.rand(2, 1, seq_len) + 0.2
                    y = _forward(model, model_type, x)
                    self.assertEqual(y.shape, (2, 1, seq_len))
                    self.assertFalse(torch.isnan(y).any())

                    l2_fn = model.get_l2_regularization
                    assert callable(l2_fn)
                    l2 = l2_fn()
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
                model = instantiate_model(model_type, 24, _model_cfg(model_type, use_film=True))
                model.eval()
                x = torch.rand(2, 1, 24) + 0.2
                with torch.no_grad():
                    y_cond = _forward(model, model_type, x, cond=cond)
                    self.assertEqual(y_cond.shape, (2, 1, 24))
                    if model_type != "1homo":
                        y_none = _forward(model, model_type, x, cond=None)
                        torch.testing.assert_close(y_cond, y_none, atol=1e-5, rtol=1e-5)

                # Perturb FiLM projections and verify gradients reach FiLM
                film_gen = model.film_gen
                assert isinstance(film_gen, torch.nn.Module)
                with torch.no_grad():
                    for p in film_gen.parameters():
                        p.add_(0.25)
                model.train()
                y_mod = _forward(model, model_type, x, cond=cond)
                y_mod.pow(2).mean().backward()
                self.assertTrue(
                    any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in film_gen.parameters())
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
            assert gains.grad is not None and single.grad is not None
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
                    from schemas.contracts import DatasetBundle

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

    def test_region_disambiguation_without_film(self) -> None:
        """Verify energy-channel models distinguish regions without FiLM."""
        x = torch.randn(1, 1, 24)
        e_hf = make_energy_tensor(1, 24, 14.0, 22.0)
        e_ti = make_energy_tensor(1, 24, 452.0, 468.0)
        for model_type in ("resnet", "unet", "aspp"):
            for use_e in (False, True):
                with self.subTest(model_type=model_type, use_energy_ch=use_e):
                    torch.manual_seed(29)
                    cfg = {
                        **_model_cfg(model_type, use_film=False),
                        "use_energy_input_channels": use_e,
                        "energy_scale_ev": 1000.0,
                    }
                    model = instantiate_model(model_type, seq_len=24, config=cfg)
                    model.eval()
                    with torch.no_grad():
                        y_hf = model(x, energy=e_hf)
                        y_ti = model(x, energy=e_ti)
                    if use_e:
                        self.assertFalse(torch.allclose(y_hf, y_ti, atol=1e-5))
                    else:
                        self.assertTrue(torch.allclose(y_hf, y_ti, atol=1e-6))

    def test_fuse_for_eval_fuses_all_batchnorms_and_sw_precomputed_shortcut(self) -> None:
        """fuse_for_eval removes all BatchNorm1d layers with tight parity and SW shortcut matches."""
        from models.layers import BaseSpectralModel1D
        from models.sliding_window_inference import (
            predict_sw_from_precomputed,
            prepare_sw_precomputed_patches,
        )

        x = torch.randn(4, 1, 64)
        for model_type in ("resnet", "unet", "aspp", "aspp_with_transformer", "fpn", "inception_time", "tcn"):
            with self.subTest(model_type=model_type):
                cfg = {**_model_cfg(model_type, use_film=False), "use_batch_norm": True}
                model = instantiate_model(model_type, seq_len=64, config=cfg)
                self.assertIsInstance(model, BaseSpectralModel1D)
                assert isinstance(model, BaseSpectralModel1D)
                model.train()
                _ = _forward(model, model_type, x)
                model.eval()
                fused = model.fuse_for_eval()
                remaining_bn = sum(1 for mod in fused.modules() if isinstance(mod, nn.BatchNorm1d))
                self.assertEqual(remaining_bn, 0)
                with torch.inference_mode():
                    torch.testing.assert_close(
                        _forward(model, model_type, x),
                        _forward(fused, model_type, x),
                        atol=1e-5,
                        rtol=1e-5,
                    )

        # Stage 10 _normalize_prediction_models fuses on a clone without mutating caller model.
        from models.inference import _normalize_prediction_models

        orig_resnet = instantiate_model(
            "resnet",
            seq_len=64,
            config={**_model_cfg("resnet", use_film=False), "use_batch_norm": True},
        )
        orig_bn_count = sum(1 for mod in orig_resnet.modules() if isinstance(mod, nn.BatchNorm1d))
        self.assertGreater(orig_bn_count, 0)
        norm_map = _normalize_prediction_models({"Ti2p": orig_resnet}, torch.device("cpu"))
        fused_entry_model = norm_map["Ti2p"].model
        self.assertIsNot(fused_entry_model, orig_resnet)
        self.assertEqual(sum(1 for mod in fused_entry_model.modules() if isinstance(mod, nn.BatchNorm1d)), 0)
        self.assertEqual(sum(1 for mod in orig_resnet.modules() if isinstance(mod, nn.BatchNorm1d)), orig_bn_count)

        resnet = instantiate_model("resnet", seq_len=64, config={**_model_cfg("resnet", use_film=False)})
        resnet.eval()
        sw_cfg = {
            "window_size": 16,
            "stride": 8,
            "clamp_non_negative": False,
            "use_sliding_window_context_halo": True,
        }
        pre = prepare_sw_precomputed_patches(resnet, x, sw_cfg)
        self.assertTrue(pre.get("single_pass_full", False))
        with torch.inference_mode():
            torch.testing.assert_close(
                resnet(x),
                predict_sw_from_precomputed(resnet, pre, sw_cfg),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_fpn_zeros_padding_mode_propagates_to_smooth_and_fuse_convs(self) -> None:
        """FPN1D with padding_mode='zeros' uses zero padding in smooth_convs and fuse_conv."""
        from models.fpn import FPN1D
        from models.layers import SafeReflectionPad1d

        cfg = {**_model_cfg("fpn", use_film=False), "padding_mode": "zeros"}
        model = instantiate_model("fpn", seq_len=64, config=cfg)
        self.assertIsInstance(model, FPN1D)
        assert isinstance(model, FPN1D)
        for mod in model.smooth_convs.modules():
            self.assertNotIsInstance(mod, SafeReflectionPad1d)
        for mod in model.fuse_conv.modules():
            self.assertNotIsInstance(mod, SafeReflectionPad1d)

    def test_inception_fusion_affine_false_zeros_and_maybe_fuse_skips_clone(self) -> None:
        """Inception fusion handles affine=False/zeros/float64 and maybe_fuse skips BN/Conv-free models."""
        from models.inception import InceptionTime1D
        from models.layers import maybe_fuse_model_for_eval
        from models.unet import UNet1D

        x = torch.randn(4, 1, 32)
        m = InceptionTime1D(
            32,
            {
                "inception_channel": 4,
                "bottleneck_channels": 4,
                "num_blocks": 1,
                "modules_per_block": 2,
                "kernel_sizes": [3, 5, 7],
                "use_batch_norm": True,
                "padding_mode": "zeros",
                "use_film": False,
            },
        )
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.affine = False
                mod.register_parameter("weight", None)
                mod.register_parameter("bias", None)
        m.train()
        _ = m(x)
        m.eval()
        fused = m.fuse_for_eval()
        self.assertEqual(sum(1 for mod in fused.modules() if isinstance(mod, nn.BatchNorm1d)), 0)
        with torch.inference_mode():
            torch.testing.assert_close(m(x), fused(x), atol=1e-5, rtol=1e-5)

        m64 = InceptionTime1D(
            32,
            {
                "inception_channel": 4,
                "bottleneck_channels": 4,
                "num_blocks": 1,
                "modules_per_block": 1,
                "kernel_sizes": [3, 5],
                "use_batch_norm": True,
                "padding_mode": "reflect",
                "use_film": False,
            },
        ).double()
        x64 = x.double()
        m64.train()
        _ = m64(x64)
        m64.eval()
        fused64 = m64.fuse_for_eval()
        with torch.inference_mode():
            torch.testing.assert_close(m64(x64), fused64(x64), atol=1e-12, rtol=1e-12)

        dev = torch.device("cpu")
        mlp = instantiate_model("mlp", seq_len=16, config=_model_cfg("mlp", use_film=False))
        self.assertIs(maybe_fuse_model_for_eval(mlp, dev), mlp)
        bn_free = UNet1D(
            16,
            {"unet_channel": 4, "depth": 2, "kernel_size": 3, "use_batch_norm": False, "use_film": False},
        )
        self.assertIs(maybe_fuse_model_for_eval(bn_free, dev), bn_free)
        self.assertFalse(any("warned" in k for k in bn_free.state_dict()))

        from models.layers import fuse_conv_bn_module

        conv = nn.Conv1d(1, 2, kernel_size=3, padding=1)
        bn_no_stats = nn.BatchNorm1d(2, track_running_stats=False)
        out_conv, out_bn = fuse_conv_bn_module(conv, bn_no_stats)
        self.assertIs(out_conv, conv)
        self.assertIs(out_bn, bn_no_stats)

    def test_shortcut_gain_rejects_nonfinite_values(self) -> None:
        """Non-finite shortcut gains raise ValueError instead of propagating NaN (M1)."""
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                gains = torch.tensor([[1.0], [bad_val]])
                with self.assertRaisesRegex(ValueError, "Non-finite shortcut gain"):
                    _extract_and_clamp_shortcut_gain([(gains, torch.zeros_like(gains))], "TestNet")

    def test_safe_reflection_pad1d_mirror_parity_and_empty_error(self) -> None:
        """SafeReflectionPad1d matches numpy mode='reflect' across short lengths and rejects L=0 (M7/Q9c)."""
        from models.layers import SafeReflectionPad1d

        pad = 4
        padder = SafeReflectionPad1d(pad)
        for length in (1, 2, 3, pad, pad + 1):
            with self.subTest(length=length):
                arr = np.arange(1.0, float(length) + 1.0, dtype=np.float32)
                x = torch.from_numpy(arr).view(1, 1, length)
                actual = padder(x).squeeze().numpy()
                expected = np.pad(arr, (pad, pad), mode="reflect")
                np.testing.assert_allclose(actual, expected, atol=0.0, rtol=0.0)
        with self.assertRaisesRegex(ValueError, "length >= 1"):
            padder(torch.empty(1, 1, 0))

    def test_region_index_mapping_sorted_and_mixed_length_and_empty_train(self) -> None:
        """Verify sorted region_index mapping (M4), mixed-length merge=None, and empty train error (M8)."""
        import pandas as pd

        from models.dataset import (
            SpectrumPairDataset,
            SpectrumPatchDataset,
            _filter_regions_with_train_rows,
            create_regional_datasets,
        )
        from models.prediction_metadata import resolve_region_index_mapping

        df_meta = pd.DataFrame(
            {
                "spectrum_index": [0, 1, 2, 3],
                "target_spectrum_index": [1, np.nan, 3, np.nan],
                "tool": ["K4", "J5", "K4", "J5"],
                "target_tool": ["J5", np.nan, "J5", np.nan],
                "region": ["Ti2p", "Ti2p", "Al2p", "Al2p"],
                "split": ["train", "train", "train", "train"],
                "die": [0, 0, 0, 0],
                "measurement_id": ["M1", "T1", "M1", "T1"],
                "target_measurement_id": ["T1", np.nan, "T1", np.nan],
                "subject": ["S", "S", "S", "S"],
                "time": pd.to_datetime(["2026-01-01"] * 4, utc=True),
            }
        )
        self.assertEqual(resolve_region_index_mapping(df_meta), {"Al2p": 0, "Ti2p": 1})
        ary_i = np.ones((4, 8), dtype=np.float32)
        ary_e = np.tile(np.linspace(1.0, 8.0, 8, dtype=np.float32), (4, 1))
        uni = create_regional_datasets(
            df_meta,
            ary_i,
            ary_e,
            {"source_tool": "K4", "target_tool": "J5", "unified_model": True, "regions": ["Ti2p", "Al2p"]},
        )
        uni_meta = uni["all"].dataset_train.metadata
        idx_by_reg = {m["region"]: m["region_index"] for m in uni_meta}
        self.assertEqual(idx_by_reg, {"Al2p": 0, "Ti2p": 1})

        p_short = SpectrumPatchDataset(
            SpectrumPairDataset(np.ones((1, 8), dtype=np.float32), np.ones((1, 8), dtype=np.float32)),
            window_size=4,
            stride=2,
        )
        p_long = SpectrumPatchDataset(
            SpectrumPairDataset(np.ones((1, 10), dtype=np.float32), np.ones((1, 10), dtype=np.float32)),
            window_size=4,
            stride=2,
        )
        self.assertIsNone(SpectrumPatchDataset.concatenate([p_short, p_long]).full_dataset)

        with self.assertRaises(ValueError):
            _filter_regions_with_train_rows(df_meta.assign(split="val"), ["Al2p", "Ti2p"])
        with self.assertRaises(ValueError):
            _filter_regions_with_train_rows(df_meta, ["O1s"])

    def test_resnet_shortcut_cond_only_and_mlp_1homo_scale_only(self) -> None:
        """ResNet1D accepts shortcut_cond without cond, and MLP 1homo models omit beta_projs (M2)."""
        from models.film import FiLMGenerator

        cond = _make_cond(batch_size=2)
        cfg = {**_model_cfg("resnet", use_film=True), "film_shortcut": True}
        net = instantiate_model("resnet", 16, cfg)
        y = net(torch.randn(2, 1, 16), cond=None, shortcut_cond=cond)
        self.assertEqual(y.shape, (2, 1, 16))

        for model_type in ("mlp_1homo", "basis_mlp_1homo"):
            with self.subTest(model_type=model_type):
                m_cfg = _model_cfg(model_type, use_film=True)
                model = instantiate_model(model_type, 16, m_cfg)
                self.assertIsInstance(model.film_gen, FiLMGenerator)
                assert isinstance(model.film_gen, FiLMGenerator)
                self.assertTrue(model.film_gen.scale_only)
                self.assertEqual(len(model.film_gen.beta_projs), 0)


if __name__ == "__main__":
    unittest.main()
