"""Unit tests for Feature-wise Linear Modulation (FiLM) in models/film.py."""

import unittest
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.cnn_1homo import ResNet1Homo1D
from models.film import FiLMGenerator, prepare_film_condition_tensor
from models.homo1d import Homo1D
from models.resnet import ResNet1D


class TestFiLMModulation(unittest.TestCase):
    """Test suite verifying FiLM condition preparation and modulation generator."""

    def setUp(self) -> None:
        self.sample_meta = [
            {
                "die_index": 0,
                "source_tool_index": 0,
                "target_tool_index": 1,
                "region_index": 1,
                "element_bitmask": 3,
                "total_flux_single_die_standardized": -0.5,
                "time_standardized": -1.0,
                "relative_intensity_single_region": 0.85,
            },
            {
                "die_index": 2,
                "source_tool_index": 0,
                "target_tool_index": 1,
                "region_index": 3,
                "element_bitmask": 6,
                "total_flux_single_die_standardized": 1.25,
                "time_standardized": 1.0,
                "relative_intensity_single_region": 1.30,
            },
        ]
        self.base_cfg = {
            "num_dies": 3,
            "num_tools": 2,
            "num_regions": 4,
            "num_elements": 3,
            "encode_die": True,
            "encode_tool": True,
            "encode_flux": True,
            "encode_time": True,
            "encode_energy": True,
            "encode_region": True,
            "encode_relative_intensity": True,
            "encode_elements": True,
            "energy_scale_ev": 1000.0,
            "hidden_dim": 32,
        }

    def test_prepare_film_condition_tensor_formats_and_features(self) -> None:
        """Verify feature extraction across dict, list, and DataFrame inputs."""
        we = np.array([[100.0, 106.0], [105.0, 111.0]])
        cfg = {**self.base_cfg, "num_samples": 2}
        cond = prepare_film_condition_tensor(
            metadata=self.sample_meta,
            energy_bounds=we,
            config=cfg,
        )

        self.assertEqual(cond["die_one_hot"].shape, (2, 3))
        self.assertEqual(cond["source_tool_one_hot"].shape, (2, 2))
        self.assertEqual(cond["target_tool_one_hot"].shape, (2, 2))
        self.assertEqual(cond["region_one_hot"].shape, (2, 4))
        self.assertEqual(cond["element_multi_hot"].shape, (2, 3))
        self.assertEqual(cond["total_flux_single_die_standardized"].shape, (2, 1))
        self.assertEqual(cond["time_standardized"].shape, (2, 1))
        self.assertEqual(cond["relative_intensity_single_region"].shape, (2, 1))
        self.assertEqual(cond["energy_bounds"].shape, (2, 2))
        self.assertAlmostEqual(cond["energy_bounds"][0, 0].item(), 0.1, places=4)

        # Test DataFrame format
        df_meta = pd.DataFrame(self.sample_meta)
        cond_df = prepare_film_condition_tensor(
            metadata=df_meta, energy_bounds=we, config=cfg
        )
        self.assertEqual(cond_df["die_one_hot"].tolist(), cond["die_one_hot"].tolist())

    def test_missing_metadata_fields_raise(self) -> None:
        """Verify missing mandatory metadata keys or unpaired rows raise error."""
        cfg = {**self.base_cfg, "num_samples": 1}

        # Missing die_index
        bad_meta = [{k: v for k, v in self.sample_meta[0].items() if k != "die_index"}]
        with self.assertRaises(ValueError):
            prepare_film_condition_tensor(bad_meta, config=cfg)

        # Unpaired row with target_tool_index = None
        unpaired_meta = [{**self.sample_meta[0], "target_tool_index": None}]
        with self.assertRaises(ValueError):
            prepare_film_condition_tensor(unpaired_meta, config=cfg)

        # Missing energy bounds when encode_energy is True
        with self.assertRaises(ValueError):
            prepare_film_condition_tensor(
                self.sample_meta, energy_bounds=None, config=cfg
            )

        # Missing required config flag without default
        with self.assertRaises(KeyError):
            prepare_film_condition_tensor(
                self.sample_meta,
                config={k: v for k, v in cfg.items() if k != "encode_die"},
            )

    def test_film_generator_identity_initialization(self) -> None:
        """Verify FiLMGenerator outputs gamma=1.0 and beta=0.0 initially."""
        film_gen = FiLMGenerator(channels_list=[16, 32], config=self.base_cfg)
        cond = prepare_film_condition_tensor(
            metadata=self.sample_meta[:1],
            energy_bounds=np.array([[100.0, 150.0]]),
            config=self.base_cfg,
        )

        mods = film_gen(cond)
        self.assertEqual(len(mods), 2)
        gamma1, beta1 = mods[0]
        gamma2, beta2 = mods[1]

        self.assertEqual(gamma1.shape, (1, 16))
        self.assertEqual(beta1.shape, (1, 16))
        self.assertEqual(gamma2.shape, (1, 32))
        self.assertEqual(beta2.shape, (1, 32))

        torch.testing.assert_close(gamma1, torch.ones_like(gamma1))
        torch.testing.assert_close(beta1, torch.zeros_like(beta1))
        torch.testing.assert_close(gamma2, torch.ones_like(gamma2))
        torch.testing.assert_close(beta2, torch.zeros_like(beta2))

    def test_film_generator_feature_toggles_and_dimensions(self) -> None:
        """Verify feature toggle permutations compute correct input dimension."""
        # die(3) + tools(2*2) + flux(1) + time(1) + rel_int(1) + region(4) + elem(3) + energy(2) = 19
        fg_all = FiLMGenerator(channels_list=[8], config=self.base_cfg)
        self.assertEqual(fg_all.in_dim, 19)
        self.assertEqual(fg_all.mlp[0].in_features, 19)

        # Toggle test: only die(3) + tools(4) = 7
        subset_cfg = {
            **self.base_cfg,
            "encode_flux": False,
            "encode_time": False,
            "encode_energy": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
        }
        fg_sub = FiLMGenerator(channels_list=[8], config=subset_cfg)
        self.assertEqual(fg_sub.in_dim, 7)
        self.assertEqual(fg_sub.mlp[0].in_features, 7)

        # Raising error when all encodings are disabled
        all_off_cfg = {
            **self.base_cfg,
            "encode_die": False,
            "encode_tool": False,
            "encode_flux": False,
            "encode_time": False,
            "encode_energy": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
        }
        with self.assertRaises(ValueError):
            FiLMGenerator([8], config=all_off_cfg)

    def test_condition_packing_helpers_and_modulation_application(self) -> None:
        """Verify helper configuration extractors and modulation application."""
        fg = FiLMGenerator([16], config=self.base_cfg)
        cfg = fg.get_condition_config(num_samples=2, energy_scale_ev=500.0)
        self.assertEqual(cfg["num_samples"], 2)
        self.assertEqual(cfg["energy_scale_ev"], 500.0)
        self.assertTrue(cfg["encode_die"])
        self.assertTrue(cfg["encode_energy"])

        cond = fg.prepare_condition_tensor(
            self.sample_meta, energy_bounds=np.array([[100.0, 150.0], [120.0, 170.0]])
        )
        self.assertIn("die_one_hot", cond)
        self.assertIn("energy_bounds", cond)

        # Verify modulation application gamma * h + beta
        h = torch.randn(2, 16, 20)
        gamma, beta = fg(cond)[0]
        h_modulated = gamma.unsqueeze(-1) * h + beta.unsqueeze(-1)
        self.assertEqual(h_modulated.shape, (2, 16, 20))
        # Initially gamma=1, beta=0, so h_modulated == h
        torch.testing.assert_close(h_modulated, h)

    def test_region_conditioning_validation_and_skip(self) -> None:
        """Region encoding rejects missing/null region_one_hot and skips when disabled."""
        region_cfg = {
            **self.base_cfg,
            "encode_die": False,
            "encode_tool": False,
            "encode_flux": False,
            "encode_time": False,
            "encode_energy": False,
            "encode_region": True,
            "encode_relative_intensity": False,
            "encode_elements": False,
        }
        bad_cases: tuple[list[dict[str, Any]], ...] = (
            [{}],
            [{"region_index": None}],
            [{"region_index": 9}],
        )
        for bad_meta in bad_cases:
            with self.assertRaises(ValueError):
                prepare_film_condition_tensor(bad_meta, config=region_cfg)

        elem_cfg: dict[str, Any] = {**region_cfg, "encode_region": False, "encode_elements": True}
        with self.assertRaises(ValueError):
            prepare_film_condition_tensor(
                [{"element_bitmask": 1 << elem_cfg["num_elements"]}],
                config=elem_cfg,
            )
        cond_b1 = prepare_film_condition_tensor(
            {"region_index": [2]}, config=region_cfg
        )
        self.assertEqual(cond_b1["region_one_hot"].tolist(), [[0.0, 0.0, 1.0, 0.0]])

        cond = prepare_film_condition_tensor([{"region_index": 1}], config=region_cfg)
        self.assertEqual(cond["region_one_hot"].tolist(), [[0.0, 1.0, 0.0, 0.0]])

        fg = FiLMGenerator(channels_list=[8], config=region_cfg)
        with self.assertRaisesRegex(KeyError, "expects 'region_one_hot'"):
            fg({})

        skip_cfg = {**region_cfg, "encode_region": False, "encode_flux": True}
        cond_skip = prepare_film_condition_tensor([{"total_flux_single_die_standardized": 0.5}], config=skip_cfg)
        self.assertNotIn("region_one_hot", cond_skip)

    def test_die_position_encoding_formats_and_scaling(self) -> None:
        """Verify die_x/die_y scaling across dict, batch, list, DataFrame."""
        pos_cfg = {
            **self.base_cfg,
            "encode_die": False,
            "encode_die_position": True,
            "encode_tool": False,
            "encode_flux": False,
            "encode_time": False,
            "encode_energy": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
        }
        records = [
            {"die_x": 75.0, "die_y": -150.0, "die_z": 0.5},
            {"die_x": -30.0, "die_y": 0.0, "die_z": -1.25},
        ]
        # Default scales: xy=150.0 mm, z_offset=0.0 mm, z_scale=1.0 mm
        cond_list = prepare_film_condition_tensor(records, config=pos_cfg)
        self.assertEqual(cond_list["die_position_scaled"].shape, (2, 3))
        torch.testing.assert_close(
            cond_list["die_position_scaled"],
            torch.tensor(
                [[0.5, -1.0, 0.5], [-0.2, 0.0, -1.25]], dtype=torch.float32
            ),
        )
        # Single-sample dict, DataFrame, and batched dict (list & ndarray)
        cond_single = prepare_film_condition_tensor(records[0], config=pos_cfg)
        torch.testing.assert_close(
            cond_single["die_position_scaled"],
            torch.tensor([[0.5, -1.0, 0.5]], dtype=torch.float32),
        )
        cond_df = prepare_film_condition_tensor(
            pd.DataFrame(records), config=pos_cfg
        )
        torch.testing.assert_close(
            cond_df["die_position_scaled"], cond_list["die_position_scaled"]
        )
        batch_dict = {
            "die_x": np.array([75.0, -30.0]),
            "die_y": [-150.0, 0.0],
            "die_z": [2.0, -2.0],
        }
        cond_batch = prepare_film_condition_tensor(
            batch_dict,
            config={
                **pos_cfg,
                "num_samples": 2,
                "die_position_scale_mm": 100.0,
                "die_z_offset_mm": 1.0,
                "die_z_scale_mm": 2.0,
            },
        )
        torch.testing.assert_close(
            cond_batch["die_position_scaled"],
            torch.tensor(
                [[0.75, -1.5, 0.5], [-0.3, 0.0, -1.5]], dtype=torch.float32
            ),
        )
        fg_pos = FiLMGenerator(
            [8],
            config={
                **pos_cfg,
                "die_position_scale_mm": 100.0,
                "die_z_offset_mm": 1.0,
                "die_z_scale_mm": 2.0,
            },
        )
        cond_fg_batch = fg_pos.prepare_condition_tensor(batch_dict)
        torch.testing.assert_close(
            cond_fg_batch["die_position_scaled"],
            cond_batch["die_position_scaled"],
        )

    def test_die_position_dimensions_skip_and_errors(self) -> None:
        """Verify die position dimension accounting, skipping, and errors."""
        both_cfg = {**self.base_cfg, "encode_die_position": True}
        fg_both = FiLMGenerator([8], config=both_cfg)
        self.assertEqual(fg_both.in_dim, 22)
        self.assertTrue(fg_both.get_condition_config()["encode_die_position"])

        only_pos_cfg = {
            **self.base_cfg,
            "encode_die": False,
            "encode_die_position": True,
            "encode_tool": False,
            "encode_flux": False,
            "encode_time": False,
            "encode_energy": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
        }
        fg_pos = FiLMGenerator([8], config=only_pos_cfg)
        self.assertEqual(fg_pos.in_dim, 3)
        with self.assertRaisesRegex(KeyError, "die_position_scaled"):
            fg_pos({})

        # Skip when disabled
        off_cfg = {**self.base_cfg, "encode_die_position": False}
        cond_off = prepare_film_condition_tensor(
            self.sample_meta,
            energy_bounds=np.array([[100.0, 106.0], [105.0, 111.0]]),
            config=off_cfg,
        )
        self.assertNotIn("die_position_scaled", cond_off)

        # Invalid coordinates
        bad_pos_cases: tuple[list[dict[str, Any]], ...] = (
            [{}],
            [{"die_x": 10.0}],
            [{"die_x": 10.0, "die_y": 10.0}],
            [{"die_x": None, "die_y": 10.0, "die_z": 0.0}],
            [{"die_x": float("nan"), "die_y": 10.0, "die_z": 0.0}],
            [{"die_x": 10.0, "die_y": float("inf"), "die_z": 0.0}],
            [{"die_x": 10.0, "die_y": 10.0, "die_z": float("nan")}],
        )
        for bad_pos_meta in bad_pos_cases:
            with self.subTest(bad_meta=bad_pos_meta):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(bad_pos_meta, config=only_pos_cfg)

        # Mismatched batch lengths must raise instead of truncating silently
        for bad_batch in (
            {"die_x": [75.0, -30.0], "die_y": [-150.0, 0.0, 99.0], "die_z": [0.0, 0.0]},
            {"die_x": [75.0, -30.0], "die_y": [-150.0], "die_z": [0.0, 0.0]},
            {"die_x": [75.0, -30.0], "die_y": [-150.0, 0.0], "die_z": [0.0]},
        ):
            with self.subTest(bad_batch=bad_batch):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    prepare_film_condition_tensor(
                        bad_batch,
                        config={**only_pos_cfg, "num_samples": 2},
                    )

        # Invalid scale and offset values
        valid_meta = [{"die_x": 10.0, "die_y": 20.0, "die_z": 0.5}]
        for bad_scale in (0.0, -10.0, float("nan"), float("inf"), True, "150"):
            with self.subTest(bad_scale=bad_scale):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(
                        valid_meta,
                        config={
                            **only_pos_cfg,
                            "die_position_scale_mm": bad_scale,
                        },
                    )
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(
                        valid_meta,
                        config={**only_pos_cfg, "die_z_scale_mm": bad_scale},
                    )
        for bad_offset in (float("nan"), float("inf"), True, "0"):
            with self.subTest(bad_offset=bad_offset):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(
                        valid_meta,
                        config={**only_pos_cfg, "die_z_offset_mm": bad_offset},
                    )

    def test_num_hidden_layers_structure_identity_and_grads(self) -> None:
        """Verify configurable FiLM MLP depth, identity init, and gradients."""
        pos_meta = [
            {**self.sample_meta[0], "die_x": 30.0, "die_y": -45.0, "die_z": 0.0},
            {**self.sample_meta[1], "die_x": -60.0, "die_y": 90.0, "die_z": 0.2},
        ]
        we = np.array([[100.0, 106.0], [105.0, 111.0]])
        for n_layers in (1, 2, 3, 4):
            with self.subTest(num_hidden_layers=n_layers):
                cfg = {
                    **self.base_cfg,
                    "encode_die_position": True,
                    "num_hidden_layers": n_layers,
                }
                fg = FiLMGenerator([8, 16], config=cfg)
                self.assertEqual(fg.num_hidden_layers, n_layers)
                self.assertEqual(len(fg.mlp), 2 * n_layers)
                linear_layers = [m for m in fg.mlp if isinstance(m, nn.Linear)]
                relu_layers = [m for m in fg.mlp if isinstance(m, nn.ReLU)]
                self.assertEqual(len(linear_layers), n_layers)
                self.assertEqual(len(relu_layers), n_layers)
                self.assertEqual(linear_layers[0].in_features, 22)
                for layer in linear_layers:
                    self.assertEqual(layer.out_features, 32)

                cond = fg.prepare_condition_tensor(pos_meta, energy_bounds=we)
                mods = fg(cond)
                for gamma, beta in mods:
                    torch.testing.assert_close(gamma, torch.ones_like(gamma))
                    torch.testing.assert_close(beta, torch.zeros_like(beta))

                # Perturb head weights to verify gradients reach every layer.
                for proj in (*fg.gamma_projs, *fg.beta_projs):
                    nn.init.normal_(proj.weight, std=0.1)
                loss = sum(g.sum() + b.sum() for g, b in fg(cond))
                loss.backward()
                for layer in linear_layers:
                    grad = layer.weight.grad
                    assert grad is not None
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(float(grad.abs().sum()), 0.0)

        for bad_layers in (0, -1, True, False, 1.5, "2"):
            with self.subTest(bad_layers=bad_layers):
                with self.assertRaises(ValueError):
                    FiLMGenerator(
                        [8],
                        config={**self.base_cfg, "num_hidden_layers": bad_layers},
                    )

    def test_models_with_die_position_and_custom_depth(self) -> None:
        """Verify ResNet1D and 1-homogeneous models support new FiLM options."""
        pos_meta = [
            {**self.sample_meta[0], "die_x": 45.0, "die_y": -30.0, "die_z": 0.1},
            {**self.sample_meta[1], "die_x": -75.0, "die_y": 60.0, "die_z": -0.2},
        ]
        we = np.array([[100.0, 110.0], [120.0, 130.0]])
        x = torch.rand(2, 1, 24) + 0.1
        energy = torch.stack(
            [torch.linspace(100.0, 110.0, 24), torch.linspace(120.0, 130.0, 24)]
        )
        shared_cfg = {
            **self.base_cfg,
            "encode_die_position": True,
            "num_hidden_layers": 3,
            "resnet_channel": 8,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": True,
        }
        resnet = ResNet1D(24, {**shared_cfg, "film_shortcut": True})
        assert resnet.film_gen is not None and resnet.shortcut_film_gen is not None
        self.assertEqual(resnet.film_gen.num_hidden_layers, 3)
        self.assertEqual(resnet.shortcut_film_gen.num_hidden_layers, 3)
        cond = resnet.film_gen.prepare_condition_tensor(pos_meta, energy_bounds=we)
        out = resnet(x, cond=cond)
        self.assertEqual(out.shape, x.shape)

        # Verify strict 1-homogeneity on ResNet1Homo1D and Homo1D.
        homo_cfg = {
            **shared_cfg,
            "encode_flux": False,
            "encode_relative_intensity": False,
        }
        for model in (ResNet1Homo1D(24, homo_cfg), Homo1D(24, homo_cfg)):
            assert model.film_gen is not None
            m_cond = model.film_gen.prepare_condition_tensor(
                pos_meta, energy_bounds=we
            )
            y_base = model(x, cond=m_cond, energy=energy)
            y_scaled = model(3.5 * x, cond=m_cond, energy=energy)
            torch.testing.assert_close(
                y_scaled, 3.5 * y_base, rtol=1e-4, atol=1e-5
            )

    def test_parse_required_int_index_rejects_lossy_float(self) -> None:
        """Floats with |val| >= 2**53 must fail instead of truncating."""
        from models.film import _parse_required_int_index

        self.assertEqual(_parse_required_int_index(float(2**52), "mask"), 2**52)
        self.assertEqual(_parse_required_int_index(2**53, "mask"), 2**53)
        with self.assertRaises(ValueError):
            _parse_required_int_index(float(2**53), "mask")
        with self.assertRaises(ValueError):
            _parse_required_int_index(-float(2**53), "mask")


if __name__ == "__main__":
    unittest.main()
