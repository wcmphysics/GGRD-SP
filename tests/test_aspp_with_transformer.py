"""Unit and integration tests for ASPPWithTransformer1D."""

import unittest

import numpy as np
import pandas as pd
import torch

from models.aspp_transformer import (
    ASPPBranches1D,
    ASPPWithTransformer1D,
    CrossFOVTransformerFusion1D,
    PreNormTransformerBlock,
    SinusoidalPositionalEncoding1D,
)
from models.bayesian_opt import optimize_model_hyperparameters
from models.dataset import SpectrumPairDataset
from models.factory import NO_SLIDING_WINDOW_MODEL_TYPES, instantiate_model
from models.inference import predict_spectra
from models.trainer import train_model_region
from utility.config_loader import load_yaml, merge_dedicated_model_config


def _make_film_config_and_cond(
    batch_size: int = 2,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Create minimal valid FiLM model config and conditioning tensor dict."""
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
        "deeplabv3_backbone_channel": 8,
        "deeplabv3_aspp_channel": 8,
        "transformer_heads": 2,
        "fov_transformer_layers": 1,
        "energy_transformer_layers": 1,
        "transformer_dropout": 0.0,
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


class TestASPPWithTransformerArchitecture(unittest.TestCase):
    """Architecture, gradient, FiLM, and validation tests."""

    def test_input_dimension_enforcement(self) -> None:
        """Verify model enforces strictly (batch, 1, seq_len) shape."""
        model = ASPPWithTransformer1D(
            n_points=32,
            config={
                "deeplabv3_backbone_channel": 8,
                "deeplabv3_aspp_channel": 8,
                "transformer_heads": 2,
            },
        )
        for x in (
            torch.randn(32),
            torch.randn(2, 32),
            torch.randn(2, 2, 32),
            torch.randn(2, 1, 1, 32),
        ):
            with self.subTest(shape=x.shape):
                with self.assertRaises(ValueError):
                    model(x)

    def test_forward_shapes_across_lengths_and_batch_size_one(self) -> None:
        """Verify shape preservation across short, odd, and standard lengths."""
        for seq_len in (8, 33, 100):
            for batch_size in (1, 3):
                with self.subTest(seq_len=seq_len, batch_size=batch_size):
                    model = ASPPWithTransformer1D(
                        n_points=seq_len,
                        config={
                            "deeplabv3_backbone_channel": 8,
                            "deeplabv3_aspp_channel": 8,
                            "transformer_heads": 2,
                            "fov_transformer_layers": 1,
                            "energy_transformer_layers": 2,
                        },
                    )
                    x = torch.randn(batch_size, 1, seq_len)
                    y = model(x)
                    self.assertEqual(y.shape, (batch_size, 1, seq_len))
                    self.assertFalse(torch.isnan(y).any())

    def test_all_trainable_parameters_receive_gradients(self) -> None:
        """Verify zero dead parameters in unconditioned and FiLM modes."""
        torch.manual_seed(7)
        for use_film in (False, True):
            with self.subTest(use_film=use_film):
                if use_film:
                    cfg, cond = _make_film_config_and_cond(batch_size=2)
                else:
                    cfg = {
                        "deeplabv3_backbone_channel": 8,
                        "deeplabv3_aspp_channel": 8,
                        "transformer_heads": 2,
                        "fov_transformer_layers": 1,
                        "energy_transformer_layers": 1,
                        "transformer_dropout": 0.0,
                        "dropout": 0.0,
                    }
                    cond = None

                model = ASPPWithTransformer1D(n_points=24, config=cfg)
                x = torch.randn(2, 1, 24)
                y = model(x, cond=cond)
                loss = torch.mean((y - x) ** 2)
                loss.backward()

                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(
                            param.grad, f"Parameter '{name}' received None grad."
                        )
                        self.assertTrue(
                            torch.isfinite(param.grad).all(),
                            f"Parameter '{name}' received non-finite grad.",
                        )

    def test_cross_fov_pooling_starts_uniform_and_adapts(self) -> None:
        """Verify softmax pooling starts at 1/5 and adapts after updates."""
        torch.manual_seed(11)
        fusion = CrossFOVTransformerFusion1D(
            num_branches=5,
            channels=8,
            config={
                "fov_transformer_layers": 1,
                "transformer_heads": 2,
                "transformer_feedforward_multiplier": 2,
                "transformer_dropout": 0.0,
            },
        )
        branch_feats = torch.randn(2, 5, 8, 16)
        _, weights_init = fusion._encode_fov_tokens(branch_feats)
        expected_uniform = torch.full_like(weights_init, 0.2)
        self.assertTrue(torch.allclose(weights_init, expected_uniform, atol=1e-6))

        optimizer = torch.optim.Adam(fusion.parameters(), lr=1e-2)
        target = torch.randn(2, 8, 16)
        for _ in range(3):
            optimizer.zero_grad()
            loss = torch.mean((fusion(branch_feats) - target) ** 2)
            loss.backward()
            optimizer.step()

        _, weights_after = fusion._encode_fov_tokens(branch_feats)
        self.assertFalse(
            torch.allclose(weights_after, expected_uniform, atol=1e-4)
        )

    def test_pre_transformer_film_identity_at_init(self) -> None:
        """Verify zero-init FiLM matches unconditioned output at init."""
        torch.manual_seed(19)
        cfg, cond = _make_film_config_and_cond(batch_size=2)
        model = ASPPWithTransformer1D(n_points=30, config=cfg)
        model.eval()
        x = torch.randn(2, 1, 30)
        with torch.no_grad():
            y_no_cond = model(x, cond=None)
            y_with_cond = model(x, cond=cond)
        self.assertTrue(torch.allclose(y_no_cond, y_with_cond, atol=1e-6))

    def test_sinusoidal_positional_encoding_handles_arbitrary_length(self) -> None:
        """Verify continuous sinusoidal PE handles odd/even dims and lengths."""
        for d_model in (7, 8):
            pe_mod = SinusoidalPositionalEncoding1D(d_model=d_model)
            for seq_len in (1, 15, 100):
                out = pe_mod(seq_len, torch.device("cpu"), torch.float32)
                self.assertEqual(out.shape, (1, seq_len, d_model))
                self.assertTrue(torch.isfinite(out).all())

    def test_l2_regularization_scope(self) -> None:
        """Verify L2 covers Conv1d and Transformer weights, not norms/FiLM."""
        cfg, _ = _make_film_config_and_cond(batch_size=2)
        model = ASPPWithTransformer1D(n_points=24, config=cfg)
        base_l2 = model.get_l2_regularization().item()
        self.assertGreater(base_l2, 0.0)

        # Perturbing included weights must increase L2.
        with torch.no_grad():
            model.head.weight.add_(1.0)
        self.assertGreater(model.get_l2_regularization().item(), base_l2)

        mid_l2 = model.get_l2_regularization().item()
        with torch.no_grad():
            model.energy_layers[0].ffn[0].weight.add_(1.0)
        self.assertGreater(model.get_l2_regularization().item(), mid_l2)

        mid_l2_2 = model.get_l2_regularization().item()
        with torch.no_grad():
            model.fov_fusion.layers[0].attn.in_proj_weight.add_(1.0)
        self.assertGreater(model.get_l2_regularization().item(), mid_l2_2)

        # Perturbing excluded parameters must NOT change L2.
        excluded_ref = model.get_l2_regularization().item()
        with torch.no_grad():
            model.fov_fusion.fov_pool_proj.weight.add_(5.0)
            model.fov_fusion.fov_embedding.add_(5.0)
            model.pos_encoding.pos_scale.add_(5.0)
            model.energy_norm.weight.add_(5.0)
            if model.film_gen is not None:
                model.film_gen.gamma_projs[0].weight.add_(5.0)
        self.assertAlmostEqual(
            model.get_l2_regularization().item(), excluded_ref, places=6
        )

    def test_validation_guards(self) -> None:
        """Verify divisibility, sliding window, dropout, and type guards."""
        self.assertIn("aspp_with_transformer", NO_SLIDING_WINDOW_MODEL_TYPES)
        with self.assertRaisesRegex(ValueError, "Sliding window mode"):
            ASPPWithTransformer1D(30, config={"use_sliding_window": True})
        with self.assertRaisesRegex(ValueError, "divisible by transformer_heads"):
            ASPPWithTransformer1D(
                30,
                config={
                    "deeplabv3_aspp_channel": 10,
                    "transformer_heads": 4,
                },
            )
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(True, config={"kernel_size": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"kernel_size": 4})
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"dropout": -0.1})
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"transformer_dropout": float("nan")})
        with self.assertRaises(ValueError):
            ASPPWithTransformer1D(30, config={"multi_grid": [True]})
        with self.assertRaises(ValueError):
            ASPPBranches1D(8, 8, config={"aspp_rates": (2, 4)})
        with self.assertRaises(ValueError):
            PreNormTransformerBlock(d_model=10, num_heads=4, dim_feedforward=20)
        with self.assertRaises(ValueError):
            PreNormTransformerBlock(d_model=8, num_heads=0, dim_feedforward=16)

    def test_residual_false_and_factory_instantiation(self) -> None:
        """Verify factory lookup and residual=False mode."""
        model = instantiate_model(
            "aspp_with_transformer",
            seq_len=32,
            config={
                "deeplabv3_backbone_channel": 8,
                "deeplabv3_aspp_channel": 8,
                "transformer_heads": 2,
                "residual": False,
            },
        )
        self.assertIsInstance(model, ASPPWithTransformer1D)
        out = model(torch.randn(2, 1, 32))
        self.assertEqual(out.shape, (2, 1, 32))


class TestASPPWithTransformerPipelineIntegration(unittest.TestCase):
    """Config loading, training, inference, and Ax BO integration tests."""

    def test_dedicated_yaml_loading_and_merge(self) -> None:
        """Verify aspp_with_transformer.yaml parses and merges defaults."""
        raw_yaml = load_yaml("config/aspp_with_transformer.yaml")
        self.assertEqual(raw_yaml["train_config"]["fov_transformer_layers"], 1)
        self.assertEqual(
            raw_yaml["train_config"]["energy_transformer_layers"], 2
        )
        self.assertEqual(raw_yaml["train_config"]["transformer_heads"], 4)

        raw = {"global": {"model_type": "aspp_with_transformer"}}
        merge_dedicated_model_config(raw, "config")
        self.assertEqual(raw["training"]["train_config"]["epochs"], 50)
        self.assertEqual(
            raw["bayesian_opt"]["energy_transformer_layer_choices"], [1, 2]
        )

    def test_training_inference_and_bayesian_opt(self) -> None:
        """Verify train_model_region, predict_spectra, and Ax BO integration."""
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        x_synth = rng.uniform(10.0, 50.0, size=(6, 32)).astype(np.float32)
        y_synth = (x_synth * 1.05).astype(np.float32)
        dataset = SpectrumPairDataset(x_synth, y_synth)

        train_res = train_model_region(
            train_dataset=dataset,
            val_dataset=dataset,
            config={
                "model_type": "aspp_with_transformer",
                "epochs": 2,
                "batch_size": 3,
                "learning_rate": 1e-3,
                "deeplabv3_backbone_channel": 8,
                "deeplabv3_aspp_channel": 8,
                "transformer_heads": 2,
                "fov_transformer_layers": 1,
                "energy_transformer_layers": 1,
                "kernel_size": 3,
                "verbose": False,
            },
        )
        self.assertIsInstance(train_res["model"], ASPPWithTransformer1D)
        self.assertLess(train_res["best_val_loss"], float("inf"))

        # Verify full-spectrum inference via predict_spectra.
        ary_energy = np.tile(
            np.linspace(452.0, 470.0, 32, dtype=np.float32), (6, 1)
        )
        df_meta = pd.DataFrame(
            {
                "spectrum_index": list(range(6)),
                "material": ["PMG"] * 6,
                "tool": ["K4"] * 6,
                "target_tool": ["J5"] * 6,
                "measurement_id": [f"PMG-M-K4-{i}" for i in range(6)],
                "die": [0] * 6,
                "region": ["Ti2p"] * 6,
                "split": ["test"] * 6,
            }
        )
        pred_i, pred_e, pred_df = predict_spectra(
            models={"Ti2p": train_res["model"]},
            data=(x_synth, ary_energy, df_meta),
            config={"source_tool": "K4", "target_tool": "J5"},
        )
        self.assertEqual(pred_i.shape, (6, 32))
        self.assertEqual(pred_e.shape, (6, 32))
        self.assertEqual(len(pred_df), 6)

        # Verify Ax BO divisibility guard and 2-trial execution.
        with self.assertRaisesRegex(ValueError, "divisible by transformer_heads"):
            optimize_model_hyperparameters(
                dataset,
                dataset,
                config={
                    "model_type": "aspp_with_transformer",
                    "num_trials": 1,
                    "epochs_per_trial": 1,
                    "kernel_sizes": [3],
                    "deeplabv3_backbone_channels": [8],
                    "deeplabv3_aspp_channels": [10],
                    "transformer_heads": 4,
                },
            )

        ax_res = optimize_model_hyperparameters(
            dataset,
            dataset,
            config={
                "model_type": "aspp_with_transformer",
                "num_trials": 2,
                "epochs_per_trial": 2,
                "kernel_sizes": [3],
                "deeplabv3_backbone_channels": [8],
                "deeplabv3_aspp_channels": [8],
                "energy_transformer_layer_choices": [1, 2],
                "transformer_heads": 2,
                "batch_sizes": [3],
                "seed": 42,
            },
        )
        self.assertIn("best_parameters", ax_res)
        self.assertIn("energy_transformer_layers", ax_res["best_parameters"])
        self.assertEqual(len(ax_res["trials_data"]), 2)


if __name__ == "__main__":
    unittest.main()
