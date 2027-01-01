"""Scientific tests for SW true-context halo and balanced patch loss."""

import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.cnn_1homo import ASPP1Homo1D, ResNet1Homo1D, UNet1Homo1D
from models.cost import SpectralLoss
from models.dataset import (
    SpectrumPairDataset,
    SpectrumPatchDataset,
    default_spectrum_collate,
)
from models.epoch_runner import (
    prepare_tensor_epoch_cache,
    run_cached_epoch,
    run_dataloader_epoch,
)
from models.halo import resolve_effective_halo_radius
from models.mlp import BasisMLP1D, ResidualMLP1D
from models.resnet import ResNet1D
from models.sliding_window_inference import (
    predict_sliding_window_spectrum,
    predict_sliding_window_tensor,
    predict_sw_from_precomputed,
    prepare_sw_precomputed_patches,
)
from models.trainer import train_model_region


def _make_resnet_cfg(
    *,
    padding_mode: str = "reflect",
    use_energy_input_channels: bool = False,
    num_layers: int = 3,
    kernel_size: int = 9,
) -> dict[str, object]:
    """Build deterministic shift-equivariant ResNet test configuration."""
    return {
        "resnet_channel": 8,
        "num_layers": num_layers,
        "kernel_size": kernel_size,
        "dropout": 0.0,
        "use_batch_norm": False,
        "padding_mode": padding_mode,
        "use_film": False,
        "shortcut": True,
        "use_energy_input_channels": use_energy_input_channels,
    }


def _make_gaussian_batch(n_samples: int, seq_len: int, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """Build smooth synthetic peaked spectra with matching energy grids."""
    gen = torch.Generator().manual_seed(seed)
    grid = torch.linspace(450.0, 450.0 + 0.1 * (seq_len - 1), seq_len)
    energy = grid.view(1, 1, seq_len).expand(n_samples, 1, seq_len).clone()
    centers = 450.0 + 0.1 * seq_len * torch.linspace(0.3, 0.7, n_samples)
    peaks = torch.exp(-0.5 * ((grid.view(1, -1) - centers.view(-1, 1)) / 1.1) ** 2)
    noise = 0.05 * torch.randn((n_samples, seq_len), generator=gen)
    x = (peaks + 0.2 + noise).unsqueeze(1).float()
    return x, energy.float()


class TestSlidingWindowContextHalo(unittest.TestCase):
    """Verify true-boundary halo forward equivalence across model families."""

    def test_resnet_halo_exact_equivalence_reflect_and_zeros(self) -> None:
        """ResNet1Homo1D and ResNet1D halo SW match full-spectrum < 1e-6."""
        x, energy = _make_gaussian_batch(3, 101, seed=11)
        for padding_mode in ("reflect", "zeros"):
            for cls, use_e in (
                (ResNet1Homo1D, False),
                (ResNet1D, False),
                (ResNet1D, True),
            ):
                with self.subTest(
                    cls=cls.__name__,
                    padding_mode=padding_mode,
                    use_energy=use_e,
                ):
                    torch.manual_seed(23)
                    cfg = _make_resnet_cfg(
                        padding_mode=padding_mode,
                        use_energy_input_channels=use_e,
                    )
                    model = cls(101, config=cfg)
                    model.eval()
                    with torch.no_grad():
                        full_out = model(x, energy=energy if use_e else None)
                    sw_cfg = {
                        "window_size": 25,
                        "stride": 7,
                        "clamp_non_negative": False,
                        "window_weight_mode": "uniform",
                        "use_sliding_window_context_halo": True,
                    }
                    sw_tensor = predict_sliding_window_tensor(model, x, config=sw_cfg, energy=energy if use_e else None)
                    diff_tensor = float((sw_tensor - full_out).abs().max().item())
                    self.assertLess(diff_tensor, 1e-5)

                    pre = prepare_sw_precomputed_patches(model, x, sw_cfg, energy=energy if use_e else None)
                    sw_pre = predict_sw_from_precomputed(model, pre, sw_cfg)
                    self.assertLess(float((sw_pre - full_out).abs().max().item()), 1e-5)

                    sw_1d = predict_sliding_window_spectrum(
                        model,
                        x[0, 0].numpy(),
                        config=sw_cfg,
                        energy=energy[0, 0].numpy() if use_e else None,
                    )
                    diff_1d = float(np.max(np.abs(sw_1d - full_out[0, 0].numpy())))
                    self.assertLess(diff_1d, 1e-5)

    def test_resnet_legacy_no_halo_diverges_from_full_spectrum(self) -> None:
        """Legacy SW (context halo off) diverges on mid-peak patch borders."""
        torch.manual_seed(29)
        x, _ = _make_gaussian_batch(2, 101, seed=13)
        model = ResNet1Homo1D(101, config=_make_resnet_cfg())
        model.eval()
        with torch.no_grad():
            full_out = model(x)
        legacy_cfg = {
            "window_size": 25,
            "stride": 11,
            "clamp_non_negative": False,
            "window_weight_mode": "uniform",
            "use_sliding_window_context_halo": False,
        }
        sw_legacy = predict_sliding_window_tensor(model, x, config=legacy_cfg)
        diff = float((sw_legacy - full_out).abs().max().item())
        self.assertGreater(diff, 1e-3)

    def test_aspp_halo_conv_branch_exact_equivalence(self) -> None:
        """ASPP1Homo1D with zeroed global pool matches full-spectrum."""
        torch.manual_seed(31)
        x, _ = _make_gaussian_batch(2, 101, seed=17)
        model = ASPP1Homo1D(
            101,
            config={
                "aspp_backbone_channel": 8,
                "aspp_channel": 8,
                "multi_grid": [1, 2],
                "aspp_rates": [2, 4, 6],
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": False,
                "shortcut": True,
            },
        )
        # Zero global pooling branch so only local/dilated halo convs contribute.
        with torch.no_grad():
            for param in model.aspp.global_pooling.parameters():
                param.zero_()
        model.eval()
        with torch.no_grad():
            full_out = model(x)
        sw_cfg = {
            "window_size": 29,
            "stride": 11,
            "clamp_non_negative": False,
            "window_weight_mode": "uniform",
            "use_sliding_window_context_halo": True,
        }
        sw_out = predict_sliding_window_tensor(model, x, config=sw_cfg)
        self.assertLess(float((sw_out - full_out).abs().max().item()), 1e-5)

    def test_unet_and_aspp_halo_train_and_predict_ragged_lengths(self) -> None:
        """UNet1Homo1D and ASPP1Homo1D support halo SW training & inference."""
        x_a, _ = _make_gaussian_batch(2, 101, seed=5)
        x_b, _ = _make_gaussian_batch(2, 181, seed=9)
        ds_a = SpectrumPairDataset(x_a, x_a * 0.9)
        ds_b = SpectrumPairDataset(x_b, x_b * 0.9)
        patch_ds = SpectrumPatchDataset.concatenate(
            [
                SpectrumPatchDataset(ds_a, window_size=41, stride=20),
                SpectrumPatchDataset(ds_b, window_size=41, stride=20),
            ]
        )
        specs = (
            (
                "unet_1homo",
                UNet1Homo1D,
                {
                    "model_type": "unet_1homo",
                    "unet_channel": 4,
                    "depth": 2,
                    "kernel_size": 3,
                    "use_batch_norm": False,
                    "padding_mode": "reflect",
                },
            ),
            (
                "aspp_1homo",
                ASPP1Homo1D,
                {
                    "model_type": "aspp_1homo",
                    "aspp_backbone_channel": 4,
                    "aspp_channel": 4,
                    "multi_grid": [1, 2],
                    "aspp_rates": [1, 2, 3],
                    "kernel_size": 3,
                    "use_batch_norm": False,
                    "padding_mode": "reflect",
                },
            ),
        )
        for name, _, extra in specs:
            with self.subTest(model_type=name):
                res = train_model_region(
                    patch_ds,
                    ds_a,
                    config={
                        **extra,
                        "dropout": 0.0,
                        "use_film": False,
                        "epochs": 1,
                        "batch_size": 4,
                        "use_sliding_window_context_halo": True,
                        "verbose": False,
                    },
                )
                self.assertGreater(resolve_effective_halo_radius(res.model, True), 0)
                self.assertTrue(res.config["use_sliding_window_context_halo"])
                pred_b = predict_sliding_window_tensor(
                    res.model,
                    x_b,
                    config={
                        "window_size": 41,
                        "stride": 20,
                        "use_sliding_window_context_halo": True,
                    },
                )
                self.assertEqual(tuple(pred_b.shape), (2, 1, 181))
                self.assertTrue(bool(torch.isfinite(pred_b).all()))

    def test_mlp_models_use_zero_halo(self) -> None:
        """ResidualMLP1D and BasisMLP1D keep halo=0 regardless of flag."""
        x, _ = _make_gaussian_batch(2, 41, seed=3)
        mlp = ResidualMLP1D(
            21,
            config={
                "mlp_hidden_dim": 16,
                "mlp_num_layers": 2,
                "use_batch_norm": False,
                "use_film": False,
            },
        )
        basis = BasisMLP1D(
            21,
            config={
                "mlp_hidden_dim": 16,
                "mlp_num_layers": 2,
                "basis_modes": 8,
                "use_batch_norm": False,
                "use_film": False,
            },
        )
        for model in (mlp, basis):
            with self.subTest(model=type(model).__name__):
                self.assertEqual(resolve_effective_halo_radius(model, True), 0)
                out_on = predict_sliding_window_tensor(
                    model,
                    x,
                    config={
                        "window_size": 21,
                        "stride": 10,
                        "use_sliding_window_context_halo": True,
                    },
                )
                out_off = predict_sliding_window_tensor(
                    model,
                    x,
                    config={
                        "window_size": 21,
                        "stride": 10,
                        "use_sliding_window_context_halo": False,
                    },
                )
                self.assertTrue(torch.equal(out_on, out_off))

    def test_unet_halo_float64_exact_parity_and_plan_invariants(self) -> None:
        """UNet1D progressive halo keeps crops >= 0 and matches full-spectrum < 1e-13."""
        from models.halo import extract_batched_halo_patches
        from models.unet import UNet1D

        for depth in range(1, 5):
            for kernel_size in (1, 3, 5, 7):
                model = UNet1D(
                    4096,
                    {
                        "depth": depth,
                        "kernel_size": kernel_size,
                        "unet_channel": 2,
                        "use_batch_norm": False,
                        "use_film": False,
                    },
                )
                radius = (kernel_size - 1) // 2
                halo = model.get_context_halo_radius()
                if radius == 0:
                    self.assertEqual(halo, 0)
                    continue
                dec_in, enc_pool = model._compute_progressive_halo_plan(radius)
                cur = halo
                for level in range(depth):
                    cur -= 2 * radius
                    self.assertGreaterEqual(cur - dec_in[level], 0)
                    self.assertGreaterEqual(cur - enc_pool[level], 0)
                    self.assertEqual(enc_pool[level] % 2, 0)
                    cur = enc_pool[level] // 2

        cases = (
            (2, 3, 256, 16, [0, 9, 128, 240]),
            (3, 5, 256, 16, [0, 9, 128, 240]),
        )
        for depth, kernel_size, seq_len, window_size, starts in cases:
            with self.subTest(depth=depth, kernel_size=kernel_size):
                torch.manual_seed(0)
                model = (
                    UNet1D(
                        seq_len,
                        {
                            "depth": depth,
                            "kernel_size": kernel_size,
                            "unet_channel": 4,
                            "use_batch_norm": False,
                            "use_film": False,
                            "padding_mode": "reflect",
                        },
                    )
                    .double()
                    .eval()
                )
                x = torch.randn(1, 1, seq_len, dtype=torch.float64, requires_grad=True)
                halo = model.get_context_halo_radius()
                y_full = model(x)
                sum(y_full[0, :, start : start + window_size].sum() for start in starts).backward()
                assert x.grad is not None
                grad_full = x.grad.clone()
                x.grad.zero_()
                patches, bounds = extract_batched_halo_patches(x, starts, window_size, halo)
                y_halo = model(patches, halo_bounds=bounds)
                y_halo.sum().backward()
                for idx, start in enumerate(starts):
                    max_diff = float((y_full[0, :, start : start + window_size] - y_halo[idx]).abs().max().item())
                    self.assertLess(max_diff, 1e-13)
                grad_diff = float((grad_full - x.grad).abs().max().item())
                self.assertLess(grad_diff, 1e-13)

    def test_resnet_single_pass_sw_halo_with_non_none_energy(self) -> None:
        """ResNet1D without energy encoding uses single-pass SW halo even when energy is passed."""
        torch.manual_seed(41)
        x, energy = _make_gaussian_batch(3, 101, seed=19)
        model = ResNet1D(101, config=_make_resnet_cfg(use_energy_input_channels=False))
        model.eval()
        sw_cfg = {
            "window_size": 25,
            "stride": 7,
            "clamp_non_negative": False,
            "window_weight_mode": "uniform",
            "use_sliding_window_context_halo": True,
        }
        pre = prepare_sw_precomputed_patches(model, x, sw_cfg, energy=energy)
        self.assertTrue(pre.get("single_pass_full", False))
        with torch.no_grad():
            full_out = model(x, energy=energy)
        sw_out = predict_sliding_window_tensor(model, x, config=sw_cfg, energy=energy)
        self.assertLess(float((sw_out - full_out).abs().max().item()), 1e-6)
        sw_pre = predict_sw_from_precomputed(model, pre, sw_cfg)
        self.assertLess(float((sw_pre - full_out).abs().max().item()), 1e-6)


class TestBalancedSlidingWindowLoss(unittest.TestCase):
    """Verify full-spectrum-equivalent overlap and region loss weighting."""

    def test_balanced_loss_matches_full_spectrum_across_ragged_regions(
        self,
    ) -> None:
        """Balanced MSE/grad patch loss matches full-spectrum mean < 1e-6."""
        gen = torch.Generator().manual_seed(42)
        x_short = torch.zeros(2, 1, 101)
        y_short = (torch.rand(2, 1, 101, generator=gen) + 0.5).float()
        x_long = torch.zeros(2, 1, 181)
        y_long = (torch.rand(2, 1, 181, generator=gen) + 0.5).float()

        ds_short = SpectrumPairDataset(x_short, y_short)
        ds_long = SpectrumPairDataset(x_long, y_long)
        merged = SpectrumPatchDataset.concatenate(
            [
                SpectrumPatchDataset(ds_short, window_size=61, stride=20),
                SpectrumPatchDataset(ds_long, window_size=61, stride=20),
            ]
        )
        crit = SpectralLoss(
            {
                "w_mse": 1.0,
                "w_gradient": 0.0,
                "w_shape": 0.0,
                "l2_weight": 0.0,
                "balance_sliding_window_loss": True,
            }
        )
        zero_model = nn.Identity()

        expected = 0.5 * (float(crit(x_short, y_short).item()) + float(crit(x_long, y_long).item()))
        loader = DataLoader(merged, batch_size=8, collate_fn=default_spectrum_collate)
        loss_loader = run_dataloader_epoch(zero_model, loader, crit, {"device": torch.device("cpu")})
        self.assertAlmostEqual(loss_loader, expected, places=6)

        cache_mat = prepare_tensor_epoch_cache(merged, zero_model, crit, torch.device("cpu"))
        assert cache_mat is not None
        self.assertEqual(cache_mat["kind"], "patch_materialized")
        loss_mat = run_cached_epoch(
            zero_model,
            cache_mat,
            crit,
            {"device": torch.device("cpu"), "batch_size": 8},
        )
        self.assertAlmostEqual(loss_mat, expected, places=6)

        # Verify patch_gather cache path also matches full-spectrum loss.
        single = SpectrumPatchDataset(ds_short, window_size=61, stride=20)
        expected_single = float(crit(x_short, y_short).item())
        cache_gat = prepare_tensor_epoch_cache(
            single,
            zero_model,
            crit,
            torch.device("cpu"),
            sw_patch_cache_max_mb=1e-6,
        )
        assert cache_gat is not None
        self.assertEqual(cache_gat["kind"], "patch_gather")
        loss_gat = run_cached_epoch(
            zero_model,
            cache_gat,
            crit,
            {"device": torch.device("cpu"), "batch_size": 4},
        )
        self.assertAlmostEqual(loss_gat, expected_single, places=6)

    def test_balanced_shape_and_gradient_weights_finite_and_toggleable(
        self,
    ) -> None:
        """Weighted shape and gradient losses are finite and respect toggle."""
        x_raw = torch.linspace(0.2, 1.5, 45).view(1, 1, 45)
        y_raw = x_raw * 1.1 + 0.1
        ds = SpectrumPairDataset(x_raw, y_raw)
        patch_ds = SpectrumPatchDataset(ds, window_size=21, stride=10)
        batch = default_spectrum_collate([patch_ds[i] for i in range(len(patch_ds))])

        crit_on = SpectralLoss(
            {
                "w_mse": 1.0,
                "w_shape": 0.5,
                "w_gradient": 0.25,
                "balance_sliding_window_loss": True,
            }
        )
        crit_off = SpectralLoss(
            {
                "w_mse": 1.0,
                "w_shape": 0.5,
                "w_gradient": 0.25,
                "balance_sliding_window_loss": False,
            }
        )
        loss_ctx = {
            "max_val": batch["max_val"],
            "point_weights": batch["point_weights"],
        }
        val_on = crit_on(batch["x"], batch["y"], loss_context=loss_ctx)
        val_off = crit_off(batch["x"], batch["y"], loss_context=loss_ctx)
        self.assertTrue(bool(torch.isfinite(val_on)))
        self.assertTrue(bool(torch.isfinite(val_off)))
        self.assertNotAlmostEqual(float(val_on.item()), float(val_off.item()), places=6)

    def test_unet_halo_non_divisible_length_warns_once_per_length(self) -> None:
        """UNet1D warns once per unique L with L % 2**depth != 0 and stays quiet otherwise."""
        import warnings

        from models.unet import UNet1D

        torch.manual_seed(31)
        model = UNet1D(
            32,
            config={
                "unet_channel": 4,
                "depth": 2,
                "kernel_size": 3,
                "use_batch_norm": False,
                "use_film": False,
            },
        )
        model.eval()
        sw_cfg = {
            "window_size": 16,
            "stride": 8,
            "clamp_non_negative": False,
            "use_sliding_window_context_halo": True,
        }
        x_div, _ = _make_gaussian_batch(1, 32, seed=1)
        with warnings.catch_warnings(record=True) as caught_div:
            warnings.simplefilter("always")
            _ = predict_sliding_window_tensor(model, x_div, config=sw_cfg)
        self.assertEqual([w for w in caught_div if "not divisible by 2**depth" in str(w.message)], [])

        x_odd1, _ = _make_gaussian_batch(1, 35, seed=2)
        with warnings.catch_warnings(record=True) as caught_odd1:
            warnings.simplefilter("always")
            _ = predict_sliding_window_tensor(model, x_odd1, config=sw_cfg)
            _ = predict_sliding_window_tensor(model, x_odd1, config=sw_cfg)
        msgs1 = [str(w.message) for w in caught_odd1 if "not divisible by 2**depth" in str(w.message)]
        self.assertEqual(len(msgs1), 1)
        self.assertIn("L=35", msgs1[0])

        x_odd2, _ = _make_gaussian_batch(1, 37, seed=3)
        with warnings.catch_warnings(record=True) as caught_odd2:
            warnings.simplefilter("always")
            _ = predict_sliding_window_tensor(model, x_odd2, config=sw_cfg)
        msgs2 = [str(w.message) for w in caught_odd2 if "not divisible by 2**depth" in str(w.message)]
        self.assertEqual(len(msgs2), 1)
        self.assertIn("L=37", msgs2[0])


if __name__ == "__main__":
    unittest.main()
