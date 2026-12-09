"""Unit tests for the 1D ASPP neural network architecture and pipeline."""

import unittest
import numpy as np
import torch

from models.aspp import ASPP1D, ASPPModule1D, ResNet1DBackbone
from models.bayesian_opt import optimize_model_hyperparameters
from models.dataset import SpectrumPairDataset
from models.orchestration import instantiate_model
from models.trainer import train_model_region


def _make_aspp_film_config_and_cond(
    batch_size: int = 2,
    *,
    backbone_channels: int = 8,
    aspp_channels: int = 12,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Create minimal valid FiLM config and conditioning dict for ASPP1D."""
    cfg: dict[str, object] = {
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
        "aspp_backbone_channel": backbone_channels,
        "aspp_channel": aspp_channels,
        "dropout": 0.0,
    }
    cond = {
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
    return cfg, cond


class TestASPPArchitecture(unittest.TestCase):
    """Test suite for ASPP1D model modules and forward transformations."""

    def test_film_construction_and_identity_init(self) -> None:
        """Verify two-stage FiLM setup and identity behavior at initialization."""
        torch.manual_seed(11)
        cfg, cond = _make_aspp_film_config_and_cond(
            batch_size=2, backbone_channels=8, aspp_channels=12
        )
        model = ASPP1D(n_points=30, config=cfg)
        factory_model = instantiate_model("aspp", seq_len=30, config=cfg)
        self.assertIsNotNone(model.film_gen)
        self.assertIsNotNone(factory_model.film_gen)
        assert model.film_gen is not None
        self.assertEqual(model.film_gen.channels_list, [8, 12])

        model.eval()
        x = torch.randn(2, 1, 30)
        with torch.no_grad():
            y_no_cond = model(x, cond=None)
            y_with_cond = model(x, cond=cond)
        self.assertTrue(torch.allclose(y_no_cond, y_with_cond, atol=1e-6))

    def test_two_stage_film_modulation_and_gradients(self) -> None:
        """Verify both FiLM stages affect outputs and receive gradients."""
        torch.manual_seed(23)
        cfg, cond = _make_aspp_film_config_and_cond(
            batch_size=2, backbone_channels=8, aspp_channels=12
        )
        model = ASPP1D(n_points=30, config=cfg)
        x = torch.randn(2, 1, 30)

        # Verify L2 regularization excludes FiLM parameters.
        base_l2 = model.get_l2_regularization().item()
        assert model.film_gen is not None
        with torch.no_grad():
            model.film_gen.gamma_projs[0].weight.add_(1.0)
            model.film_gen.beta_projs[1].bias.add_(0.5)
        self.assertAlmostEqual(
            model.get_l2_regularization().item(), base_l2, places=6
        )

        # Verify perturbed FiLM alters output and gradients reach both stages.
        model.eval()
        with torch.no_grad():
            y_uncond = model(x, cond=None)
        model.train()
        y_cond = model(x, cond=cond)
        self.assertFalse(torch.allclose(y_uncond, y_cond, atol=1e-4))

        loss = y_cond.pow(2).mean()
        loss.backward()
        for stage_idx in (0, 1):
            gamma_grad = model.film_gen.gamma_projs[stage_idx].weight.grad
            beta_grad = model.film_gen.beta_projs[stage_idx].weight.grad
            self.assertIsNotNone(gamma_grad)
            self.assertIsNotNone(beta_grad)
            assert gamma_grad is not None and beta_grad is not None
            self.assertGreater(gamma_grad.abs().sum().item(), 0.0)
            self.assertGreater(beta_grad.abs().sum().item(), 0.0)

    def test_input_dimension_enforcement(self) -> None:
        """Verify model enforces strictly (batch, 1, seq_len) shape."""
        model = ASPP1D(
            n_points=30,
            config={"aspp_backbone_channel": 8, "aspp_channel": 8},
        )
        invalid_shapes = [
            torch.randn(30),          # 1D
            torch.randn(2, 30),       # 2D
            torch.randn(2, 2, 30),    # 3D with 2 channels
            torch.randn(2, 1, 1, 30), # 4D
        ]
        for x in invalid_shapes:
            with self.subTest(shape=x.shape):
                with self.assertRaises(ValueError):
                    model(x)

    def test_forward_shapes_and_sequence_lengths(self) -> None:
        """Verify forward output preservation across short, odd, and normal
        lengths.
        """
        model = ASPP1D(
            n_points=50,
            config={
                "aspp_backbone_channel": 8,
                "aspp_channel": 8,
                "kernel_size": 3,
                "multi_grid": (1, 2, 4),
                "aspp_rates": (2, 4, 6),
            },
        )
        # Test odd, standard, and short patch lengths
        for seq_len in (3, 15, 53, 100):
            with self.subTest(seq_len=seq_len):
                x = torch.randn(2, 1, seq_len)
                m = ASPP1D(
                    n_points=seq_len,
                    config={
                        "aspp_backbone_channel": 8,
                        "aspp_channel": 8,
                        "aspp_rates": (2, 4, 6),
                    },
                )
                y = m(x)
                self.assertEqual(y.shape, (2, 1, seq_len))
                self.assertFalse(torch.isnan(y).any())

    def test_multi_grid_and_aspp_adaptation(self) -> None:
        """Verify dynamic multi_grid blocks and ASPP atrous branches."""
        # Multi-grid block scaling
        for multi_grid in ((1,), (1, 2, 4), (1, 2, 2, 4, 8)):
            with self.subTest(multi_grid=multi_grid):
                backbone = ResNet1DBackbone(
                    in_channels=1,
                    out_channels=16,
                    multi_grid=multi_grid,
                    kernel_size=3,
                )
                self.assertEqual(len(backbone.blocks), len(multi_grid))

        # ASPP branches and rates
        aspp = ASPPModule1D(
            in_channels=16,
            out_channels=16,
            aspp_rates=(3, 6, 9),
            kernel_size=3,
        )
        self.assertEqual(len(aspp.atrous_branches), 3)
        feat_out = aspp(torch.randn(2, 16, 40))
        self.assertEqual(feat_out.shape, (2, 16, 40))

    def test_modes_and_regularization(self) -> None:
        """Verify shortcut mode toggle, L2 regularization, and gradient flow."""
        # Shortcut vs direct prediction
        for shortcut_mode in (True, False):
            with self.subTest(shortcut=shortcut_mode):
                model = ASPP1D(
                    n_points=30,
                    config={
                        "shortcut": shortcut_mode,
                        "aspp_backbone_channel": 8,
                        "aspp_channel": 8,
                    },
                )
                out = model(torch.randn(2, 1, 30))
                self.assertEqual(out.shape, (2, 1, 30))

        # L2 penalty and gradient propagation on batch_size=1
        model_train = ASPP1D(
            n_points=30,
            config={"aspp_backbone_channel": 8, "aspp_channel": 8},
        )
        l2_reg = model_train.get_l2_regularization()
        self.assertGreater(l2_reg.item(), 0.0)

        x_single = torch.randn(1, 1, 30, requires_grad=True)
        y_single = model_train(x_single)
        loss = y_single.sum() + 1e-4 * l2_reg
        loss.backward()
        self.assertIsNotNone(x_single.grad)

    def test_instantiate_model_factory(self) -> None:
        """Verify instantiate_model resolves 'aspp' and rejects invalid
        names.
        """
        model = instantiate_model(
            "aspp", seq_len=40, config={"aspp_backbone_channel": 8}
        )
        self.assertIsInstance(model, ASPP1D)
        with self.assertRaises(ValueError):
            instantiate_model("deeplabv3", seq_len=40)


class TestASPPPipelineIntegration(unittest.TestCase):
    """Integration tests for ASPP1D training and Bayesian optimization."""

    def test_training_and_optimization_pipeline(self) -> None:
        """Verify training step and Ax hyperparameter search."""
        x_synth = np.random.uniform(10.0, 50.0, size=(8, 30)).astype(np.float32)
        y_synth = (x_synth * 1.05).astype(np.float32)
        dataset = SpectrumPairDataset(x_synth, y_synth)

        train_res = train_model_region(
            train_dataset=dataset,
            val_dataset=dataset,
            config={
                "model_type": "aspp",
                "epochs": 2,
                "batch_size": 4,
                "learning_rate": 1e-3,
                "aspp_backbone_channel": 8,
                "aspp_channel": 8,
                "kernel_size": 3,
                "verbose": False,
            },
        )
        self.assertIn("best_val_loss", train_res)
        self.assertLess(train_res["best_val_loss"], float("inf"))
        self.assertIsInstance(train_res["model"], ASPP1D)

        # Ax optimization minimal trial check
        ax_res = optimize_model_hyperparameters(
            dataset,
            dataset,
            config={
                "model_type": "aspp",
                "num_trials": 2,
                "epochs_per_trial": 2,
                "search_space": {
                    "kernel_size": [3],
                    "aspp_backbone_channel": [8],
                    "aspp_channel": [8],
                    "batch_size": [4],
                    "learning_rate": [1e-4, 1e-3],
                },
                "seed": 42,
            },
        )
        self.assertIn("best_parameters", ax_res)
        self.assertEqual(len(ax_res["trials_data"]), 2)

    def test_training_pipeline_with_film(self) -> None:
        """Verify train_model_region integrates with FiLM-enabled ASPP1D."""
        rng = np.random.default_rng(17)
        x_synth = rng.uniform(10.0, 50.0, size=(6, 30)).astype(np.float32)
        y_synth = (x_synth * 1.05).astype(np.float32)
        metadata = [
            {
                "die_one_hot": np.eye(3, dtype=np.float32)[i % 3],
                "source_tool_one_hot": np.array([1.0, 0.0], dtype=np.float32),
                "target_tool_one_hot": np.array([0.0, 1.0], dtype=np.float32),
                "time_standardized": float(i - 2) * 0.25,
                "total_flux_single_die_standardized": float(i) * 0.1,
                "region_one_hot": np.eye(4, dtype=np.float32)[0],
                "relative_intensity_single_region": 0.75,
                "energy_bounds": np.array([0.45, 0.47], dtype=np.float32),
            }
            for i in range(6)
        ]
        dataset = SpectrumPairDataset(x_synth, y_synth, metadata=metadata)
        film_cfg, _ = _make_aspp_film_config_and_cond(
            batch_size=3, backbone_channels=8, aspp_channels=8
        )
        res = train_model_region(
            train_dataset=dataset,
            val_dataset=dataset,
            config={
                **film_cfg,
                "model_type": "aspp",
                "epochs": 2,
                "batch_size": 3,
                "learning_rate": 1e-3,
                "kernel_size": 3,
                "verbose": False,
            },
        )
        self.assertLess(res["best_val_loss"], float("inf"))
        self.assertIsInstance(res["model"], ASPP1D)
        self.assertTrue(res["model"].use_film)


if __name__ == "__main__":
    unittest.main()
