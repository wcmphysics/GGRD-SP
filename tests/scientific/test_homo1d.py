"""Unit and integration tests for Homo1D (model_type: '1homo')."""

import unittest

import torch
import torch.nn as nn

from models.bo_search_space import (
    check_trial_compatibility,
    enumerate_valid_combinations,
    partition_search_space,
)
from models.cost import SpectralLoss
from models.dataset import SpectrumPairDataset
from models.homo1d import BiasFreeMicroUNet1D, Homo1D, PhysicalResolutionKernel1D
from models.trainer import train_model_region


def _make_hardware_film_config() -> dict:
    """Return a valid hardware-only FiLM configuration for Homo1D."""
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


def _perturb_parameters(model: nn.Module, seed: int = 123) -> None:
    """Assign small non-zero weights to all learnable parameters for testing."""
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.08 * torch.randn(p.shape, generator=rng, dtype=p.dtype))


class TestHomo1DProperties(unittest.TestCase):
    """Test identity initialization, strict 1-homogeneity, and eV invariance."""

    def test_identity_initialization(self) -> None:
        """At epoch 0, Homo1D equals exact identity for all micro types."""
        torch.manual_seed(7)
        for seq_len in (25, 32):
            x = torch.rand(3, 1, seq_len) + 0.5
            e = torch.linspace(452.0, 470.0, seq_len).unsqueeze(0).expand(3, -1)
            for curve_mode in ("chebyshev", "mlp"):
                for micro_type in ("none", "cnn", "unet"):
                    model = Homo1D(
                        seq_len,
                        config={
                            "energy_curve_mode": curve_mode,
                            "micro_refinement_type": micro_type,
                            "micro_refinement_depth": 2,
                            "use_inelastic_tail": True,
                        },
                    )
                    model.eval()
                    with torch.no_grad():
                        y = model(x, energy=e)
                    self.assertTrue(
                        torch.allclose(y, x, atol=1e-5),
                        f"Identity init failed for {seq_len=}, {curve_mode=}, {micro_type=}.",
                    )

    def test_micro_unet_structural_invariants_and_gradients(self) -> None:
        """Micro-UNet has no Conv1d biases or BatchNorm and receives grads."""
        model = Homo1D(
            48,
            config={
                "micro_refinement_type": "unet",
                "micro_refinement_channels": 8,
                "micro_refinement_depth": 2,
                "micro_refinement_kernel_size": 3,
                "activation": "leaky_relu",
                **_make_hardware_film_config(),
            },
        )
        refinement = model.micro_refinement
        assert isinstance(refinement, BiasFreeMicroUNet1D)
        convs = [m for m in refinement.modules() if isinstance(m, nn.Conv1d)]
        bns = [m for m in refinement.modules() if isinstance(m, nn.BatchNorm1d)]
        self.assertGreater(len(convs), 0)
        self.assertTrue(all(c.bias is None for c in convs))
        self.assertEqual(len(bns), 0)

        # Verify gradients reach final_conv on step 0 and encoder on step 1.
        x = torch.rand(2, 1, 48) + 0.5
        e = torch.linspace(450.0, 466.0, 48).unsqueeze(0).expand(2, -1)
        y_target = 1.2 * x
        cond = _make_hardware_cond(2)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        for step in range(2):
            opt.zero_grad()
            loss = torch.mean((model(x, cond=cond, energy=e) - y_target) ** 2)
            loss.backward()
            if step == 0:
                assert isinstance(refinement.final_conv, nn.Conv1d)
                final_grad = refinement.final_conv.weight.grad
                assert final_grad is not None
                self.assertGreater(float(final_grad.abs().sum()), 0.0)
            else:
                assert isinstance(refinement.encoders, nn.Module)
                enc_p = next(refinement.encoders.parameters())
                assert enc_p.grad is not None
                self.assertGreater(float(enc_p.grad.abs().sum()), 0.0)
            opt.step()

    def test_strict_one_homogeneity_across_configurations(self) -> None:
        """Verify f(c * x) == c * f(x) after perturbation and training."""
        torch.manual_seed(11)
        x = torch.rand(2, 1, 24) + 0.2
        e_asc = torch.linspace(450.0, 466.0, 24).unsqueeze(0).expand(2, -1)
        e_desc = e_asc.flip(-1)

        configs = [
            {"energy_curve_mode": "chebyshev", "use_inelastic_tail": False},
            {"energy_curve_mode": "chebyshev", "use_inelastic_tail": True},
            {"energy_curve_mode": "mlp", "use_inelastic_tail": True},
            {
                "energy_curve_mode": "chebyshev",
                "use_inelastic_tail": True,
                "micro_refinement_type": "cnn",
            },
            {
                "energy_curve_mode": "chebyshev",
                "use_inelastic_tail": True,
                "micro_refinement_type": "cnn",
                **_make_hardware_film_config(),
            },
            {
                "energy_curve_mode": "chebyshev",
                "use_inelastic_tail": True,
                "micro_refinement_type": "unet",
                "micro_refinement_channels": 8,
                "micro_refinement_depth": 2,
                "activation": "leaky_relu",
                "padding_mode": "clamp",
            },
            {
                "energy_curve_mode": "mlp",
                "use_inelastic_tail": True,
                "micro_refinement_type": "unet",
                "micro_refinement_channels": 8,
                "micro_refinement_depth": 2,
                "padding_mode": "reflect",
                **_make_hardware_film_config(),
            },
            {
                "padding_mode": "zeros",
                "micro_refinement_type": "cnn",
            },
            {
                "padding_mode": "zeros",
                "micro_refinement_type": "unet",
            },
        ]
        for cfg in configs:
            for e_grid in (e_asc, e_desc):
                model = Homo1D(24, config=cfg)
                _perturb_parameters(model)
                model.eval()
                cond = _make_hardware_cond(2) if cfg.get("use_film") else None
                with torch.no_grad():
                    y_base = model(x, cond=cond, energy=e_grid)
                    for scale in (0.05, 0.3, 2.7, 10.0):
                        y_scaled = model(scale * x, cond=cond, energy=e_grid)
                        err = float(torch.max(torch.abs(y_scaled - scale * y_base)))
                        self.assertLess(err, 1e-4)

    def test_physical_ev_kernel_grid_spacing_invariance(self) -> None:
        """PhysicalResolutionKernel1D matches eV smoothing across grid steps."""
        kern = PhysicalResolutionKernel1D(kernel_points=5, span_ev=1.2, padding_mode="reflect")
        with torch.no_grad():
            kern.raw_weights.copy_(torch.tensor([0.1, 0.2, -0.6, 0.2, 0.1]))

        def _gaussian(grid: torch.Tensor) -> torch.Tensor:
            return torch.exp(-0.5 * ((grid - 456.0) / 0.7) ** 2)

        e_fine = torch.linspace(450.0, 462.0, 151).unsqueeze(0)  # 0.08 eV/pt
        e_coarse = torch.linspace(450.0, 462.0, 61).unsqueeze(0)  # 0.20 eV/pt
        with torch.no_grad():
            y_fine = kern(_gaussian(e_fine), e_fine)
            y_coarse = kern(_gaussian(e_coarse), e_coarse)

        # Sample fine output at common 0.4 eV points (every 5th vs every 2nd).
        diff = torch.max(torch.abs(y_fine[0, ::5] - y_coarse[0, ::2])).item()
        self.assertLess(diff, 0.015)


class TestHomo1DValidationAndGuards(unittest.TestCase):
    """Test leakage guards and invalid input rejections."""

    def test_rejects_invalid_inputs_and_configs(self) -> None:
        """Verify energy, micro-refinement, padding, and FiLM cond guards."""
        model = Homo1D(20)
        x = torch.ones(2, 1, 20)
        with self.assertRaises(ValueError):
            model(x, energy=None)
        non_mono = torch.linspace(1.0, 10.0, 20).unsqueeze(0).expand(2, -1).clone()
        non_mono[:, 5] = non_mono[:, 4]
        with self.assertRaises(ValueError):
            model(x, energy=non_mono)

        invalid_configs: list[tuple[int, dict[str, object]]] = [
            (32, {"micro_refinement_type": "resnet"}),
            (32, {"micro_refinement_type": "unet", "activation": "gelu"}),
            (32, {"micro_refinement_type": "unet", "micro_refinement_depth": 0}),
            (6, {"micro_refinement_type": "unet", "micro_refinement_depth": 3, "micro_refinement_kernel_size": 3}),
            (10, {"micro_refinement_type": "unet", "micro_refinement_kernel_size": 11}),
            (20, {"padding_mode": "invalid"}),
        ]
        for seq_len, bad_cfg in invalid_configs:
            with self.subTest(seq_len=seq_len, cfg=bad_cfg):
                with self.assertRaises(ValueError):
                    Homo1D(seq_len, config=bad_cfg)

        film_model = Homo1D(20, config=_make_hardware_film_config())
        e = torch.linspace(450.0, 460.0, 20).unsqueeze(0).expand(2, -1)
        with self.assertRaises(ValueError):
            film_model(x, cond=None, energy=e)


class TestHomo1DConfigBOAndOODRecovery(unittest.TestCase):
    """Test BO micro-refinement deduplication, OOD recovery, and padding."""

    def test_bo_micro_refinement_deduplication_and_depth_check(self) -> None:
        """Verify inactive micro params collapse and unet depth bounds."""
        raw_space = {
            "micro_refinement_type": ["none", "cnn", "unet"],
            "micro_refinement_channels": [8, 16],
            "micro_refinement_layers": [2, 3],
            "micro_refinement_depth": [1, 2],
            "micro_refinement_kernel_size": [3],
        }
        fixed, searched = partition_search_space(raw_space, "1homo", False)
        pool, valid_count, total_count = enumerate_valid_combinations(
            {}, fixed, searched, "1homo", full_len=32, use_sw=False
        )
        # 1 (none) + 2*2 (cnn: ch*layers) + 2*2 (unet: ch*depth) = 9 unique.
        self.assertEqual(total_count, 24)
        self.assertEqual(valid_count, 9)
        self.assertEqual(len(pool), 9)

        # Depth=3 fails only for unet on seq_len=6, not for cnn or none.
        self.assertIsNone(
            check_trial_compatibility(
                {
                    "micro_refinement_type": "cnn",
                    "micro_refinement_depth": 3,
                    "micro_refinement_kernel_size": 3,
                },
                "1homo",
                full_len=6,
                use_sw=False,
            )
        )
        self.assertIsNotNone(
            check_trial_compatibility(
                {
                    "micro_refinement_type": "unet",
                    "micro_refinement_depth": 3,
                    "micro_refinement_kernel_size": 3,
                },
                "1homo",
                full_len=6,
                use_sw=False,
            )
        )

    def test_ood_scale_and_shift_generalization(self) -> None:
        """Trained on QC amplitude=1.0, Homo1D generalizes to 5x OOD peak."""
        torch.manual_seed(42)
        e_grid = torch.linspace(450.0, 468.0, 24)
        # QC training spectra: single representative curve (no duplicate copies in batch).
        x_train = (torch.exp(-0.5 * ((e_grid - 456.0) / 1.1) ** 2) + 0.15).unsqueeze(0)
        # Target: shifted by +0.3 eV and scaled by 1.25
        y_train = 1.25 * (torch.exp(-0.5 * ((e_grid + 0.3 - 456.0) / 1.1) ** 2) + 0.15).unsqueeze(0)
        e_train = e_grid.unsqueeze(0)

        ds_train = SpectrumPairDataset(x_train, y_train, energy=e_train)
        for micro_type in ("none", "unet"):
            with self.subTest(micro_refinement_type=micro_type):
                res = train_model_region(
                    ds_train,
                    ds_train,
                    config={
                        "model_type": "1homo",
                        "micro_refinement_type": micro_type,
                        "micro_refinement_channels": 4,
                        "micro_refinement_depth": 2,
                        "epochs": 18,
                        "batch_size": 1,
                        "learning_rate": 0.05,
                        "use_learning_rate_scheduler": False,
                        "verbose": False,
                        "criterion": SpectralLoss({"normalized_by_target_max": True}),
                    },
                )
                model = res.model.eval()

                # OOD test: 5x scaled peak at a shifted chemical state (459.0 eV)
                x_ood = 5.0 * (torch.exp(-0.5 * ((e_grid - 459.0) / 1.1) ** 2) + 0.15).view(1, 1, -1)
                y_ood_true = 1.25 * 5.0 * (torch.exp(-0.5 * ((e_grid + 0.3 - 459.0) / 1.1) ** 2) + 0.15).view(1, 1, -1)
                with torch.no_grad():
                    y_ood_pred = model(x_ood, energy=e_grid.unsqueeze(0))
                rel_err = float(torch.max(torch.abs(y_ood_pred - y_ood_true)) / torch.max(y_ood_true))
                self.assertLess(rel_err, 0.03)

    def test_uniform_grid_fast_path_autograd_and_nonuniform_fallback(self) -> None:
        """Uniform path matches searchsorted, autograd, and 1-homogeneity."""
        from models.homo1d import _interpolate_1d_on_energy

        torch.manual_seed(7)
        e_unif = torch.linspace(450.0, 460.0, 41).unsqueeze(0).expand(2, -1)
        e_nonunif = e_unif.clone()
        e_nonunif[:, 10] += 0.05
        x_base = torch.randn(2, 41, requires_grad=True)
        q_base = (e_unif + torch.tensor([[0.13], [-0.27]])).unsqueeze(1).requires_grad_(True)

        # Uniform fast path vs searchsorted reference.
        out_fast = _interpolate_1d_on_energy(x_base, e_unif, q_base, padding_mode="reflect", assume_ascending=True)
        out_fast.sum().backward()
        assert x_base.grad is not None and q_base.grad is not None
        gx_fast, gq_fast = x_base.grad.clone(), q_base.grad.clone()

        x_ref = x_base.detach().clone().requires_grad_(True)
        q_ref = q_base.detach().clone().requires_grad_(True)
        # Compare uniform fast path against searchsorted on exact same grid.
        e_exp = e_unif.unsqueeze(1)
        idx_r = torch.searchsorted(e_exp.contiguous(), q_ref.contiguous()).clamp(min=1, max=e_unif.shape[-1] - 1)
        idx_l = idx_r - 1
        span = (e_unif[:, -1:] - e_unif[:, :1]).unsqueeze(1)
        q_b = torch.remainder(q_ref - e_unif[:, :1].unsqueeze(1), 2.0 * span)
        q_b = e_unif[:, :1].unsqueeze(1) + torch.where(q_b > span, 2.0 * span - q_b, q_b)
        idx_r = torch.searchsorted(e_exp.contiguous(), q_b.contiguous()).clamp(min=1, max=e_unif.shape[-1] - 1)
        idx_l = idx_r - 1
        e_l, e_r = torch.gather(e_exp, -1, idx_l), torch.gather(e_exp, -1, idx_r)
        i_exp = x_ref.unsqueeze(1)
        i_l, i_r = torch.gather(i_exp, -1, idx_l), torch.gather(i_exp, -1, idx_r)
        alpha = ((q_b - e_l) / (e_r - e_l).clamp(min=1e-8)).clamp(0.0, 1.0)
        out_ref = i_l + alpha * (i_r - i_l)
        out_ref.sum().backward()
        torch.testing.assert_close(out_fast.detach(), out_ref.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gx_fast, x_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gq_fast, q_ref.grad, rtol=1e-4, atol=1e-4)

        # Non-uniform grid succeeds cleanly and preserves exact 1-homogeneity.
        out_nu_1 = _interpolate_1d_on_energy(x_base.detach(), e_nonunif, q_base.detach(), padding_mode="clamp")
        out_nu_c = _interpolate_1d_on_energy(x_base.detach() * 3.5, e_nonunif, q_base.detach(), padding_mode="clamp")
        torch.testing.assert_close(out_nu_c, out_nu_1 * 3.5, rtol=1e-6, atol=1e-6)

    def test_homo1d_film_beta_projs_live_only_on_shift_and_gain(self) -> None:
        """Homo1D keeps beta_projs[0..1] live and omits dead beta_projs[2:] (M2)."""
        cfg = {
            **_make_hardware_film_config(),
            "micro_refinement_type": "cnn",
            "micro_refinement_channels": 4,
            "micro_refinement_layers": 2,
        }
        model = Homo1D(20, config=cfg)
        self.assertIsNotNone(model.film_gen)
        assert model.film_gen is not None
        self.assertEqual(len(model.film_gen.beta_projs), 2)
        self.assertEqual(model.film_gen.scale_only_mask[:3], [False, False, True])
        self.assertTrue(all(model.film_gen.scale_only_mask[3:]))

        # Perturb zero-initialized heads so every live parameter receives gradient.
        with torch.no_grad():
            for param in model.film_gen.parameters():
                param.add_(0.05)
        e = torch.linspace(450.0, 460.0, 20).unsqueeze(0).expand(2, -1)
        x = torch.rand(2, 1, 20) + 0.2
        cond = _make_hardware_cond(2)
        out = model(x, cond=cond, energy=e)
        out.pow(2).mean().backward()
        for idx, proj in enumerate(model.film_gen.beta_projs):
            assert isinstance(proj, nn.Linear)
            self.assertIsNotNone(proj.weight.grad, msg=f"beta_projs[{idx}].weight has no grad")
            assert proj.weight.grad is not None
            self.assertGreater(float(proj.weight.grad.abs().sum().item()), 0.0)
        dead_params = [name for name, p in model.film_gen.named_parameters() if p.grad is None]
        self.assertEqual(dead_params, [])


if __name__ == "__main__":
    unittest.main()
