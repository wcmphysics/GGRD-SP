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
        self.assertAlmostEqual(cond["energy_bounds"][0, 0].item(), 0.103, places=5)
        self.assertAlmostEqual(cond["energy_bounds"][0, 1].item(), 0.6, places=5)
        self.assertAlmostEqual(cond["energy_bounds"][1, 0].item(), 0.108, places=5)
        self.assertAlmostEqual(cond["energy_bounds"][1, 1].item(), 0.6, places=5)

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
        # Default scales: xy=150.0 mm, r^2 = x^2 + y^2, z_offset=0.0 mm, z_scale=1.0 mm
        cond_list = prepare_film_condition_tensor(records, config=pos_cfg)
        self.assertEqual(cond_list["die_position_scaled"].shape, (2, 4))
        torch.testing.assert_close(
            cond_list["die_position_scaled"],
            torch.tensor(
                [
                    [0.5, -1.0, 1.25, 0.5],
                    [-0.2, 0.0, 0.04, -1.25],
                ],
                dtype=torch.float32,
            ),
        )
        # Single-sample dict, DataFrame, and batched dict (list & ndarray)
        cond_single = prepare_film_condition_tensor(records[0], config=pos_cfg)
        torch.testing.assert_close(
            cond_single["die_position_scaled"],
            torch.tensor([[0.5, -1.0, 1.25, 0.5]], dtype=torch.float32),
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
                [
                    [0.75, -1.5, 0.75**2 + 1.5**2, 0.5],
                    [-0.3, 0.0, 0.09, -1.5],
                ],
                dtype=torch.float32,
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
        self.assertEqual(fg_both.in_dim, 23)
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
        self.assertEqual(fg_pos.in_dim, 4)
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
        """Verify Pre-LN SwiGLU FiLM depth, identity init, and gradients."""
        from models.film import SwiGLUResidualBlock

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
                self.assertEqual(len(fg.mlp), n_layers + 2)
                self.assertIsInstance(fg.mlp[0], nn.Linear)
                self.assertEqual(fg.mlp[0].in_features, 23)
                self.assertEqual(fg.mlp[0].out_features, 32)
                swiglu_blocks = [
                    m for m in fg.mlp if isinstance(m, SwiGLUResidualBlock)
                ]
                self.assertEqual(len(swiglu_blocks), n_layers)
                self.assertIsInstance(fg.mlp[-1], nn.LayerNorm)
                linear_layers = [m for m in fg.mlp.modules() if isinstance(m, nn.Linear)]

                cond = fg.prepare_condition_tensor(pos_meta, energy_bounds=we)
                mods = fg(cond)
                for gamma, beta in mods:
                    torch.testing.assert_close(gamma, torch.ones_like(gamma))
                    torch.testing.assert_close(beta, torch.zeros_like(beta))

                # Perturb head weights to verify gradients reach every linear layer.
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

    def test_peak_positions_and_composition_formats_and_packing(self) -> None:
        """Verify peak positions and composition across list, DataFrame, and dicts."""
        cfg = {
            **self.base_cfg,
            "encode_peak_positions": True,
            "encode_chemical_composition": True,
            "energy_scale_ev": 1000.0,
            "peak_shift_scale_ev": 2.0,
            "region_peak_reference_ev": (100.0, 198.4, 397.0, 455.2),
        }
        rows = [
            {
                **self.sample_meta[0],
                "die_peak_positions": (99.3, 198.4, 397.2, 455.2),
                "die_chemical_composition": (0.20, 0.05, 0.30, 0.45),
            },
            {
                **self.sample_meta[1],
                "die_peak_positions": (102.8, 199.0, 396.2, 458.5),
                "die_chemical_composition": (0.15, 0.10, 0.25, 0.50),
            },
        ]
        we = np.array([[452.0, 470.0], [97.0, 107.0]])
        gen = FiLMGenerator(channels_list=[8], config=cfg)
        # Base flags: 3 + 2*2 + 4 + 3 + 1 + 1 + 1 + 2 = 19, plus 2*4 = 27.
        self.assertEqual(gen.in_dim, 27)
        cond_list = gen.prepare_condition_tensor(rows, energy_bounds=we)
        self.assertEqual(cond_list["die_peak_positions_scaled"].shape, (2, 4))
        self.assertEqual(cond_list["die_chemical_composition"].shape, (2, 4))
        self.assertAlmostEqual(
            cond_list["die_peak_positions_scaled"][0, 0].item(), -0.35, places=5
        )
        self.assertAlmostEqual(
            cond_list["die_peak_positions_scaled"][0, 3].item(), 0.0, places=5
        )
        self.assertAlmostEqual(
            cond_list["die_peak_positions_scaled"][1, 3].item(), 1.65, places=5
        )
        self.assertAlmostEqual(
            cond_list["die_chemical_composition"][1, 3].item(), 0.50, places=5
        )
        self.assertEqual(gen.pack_condition(cond_list).shape, (2, 27))
        gamma, beta = gen(cond_list)[0]
        torch.testing.assert_close(gamma, torch.ones_like(gamma))
        torch.testing.assert_close(beta, torch.zeros_like(beta))

        # Verify DataFrame input parity.
        cond_df = gen.prepare_condition_tensor(
            pd.DataFrame(rows), energy_bounds=we
        )
        torch.testing.assert_close(
            cond_df["die_peak_positions_scaled"],
            cond_list["die_peak_positions_scaled"],
        )
        torch.testing.assert_close(
            cond_df["die_chemical_composition"],
            cond_list["die_chemical_composition"],
        )

        # Verify batched dict input for both N=2 and N=1.
        batched_n2 = {
            k: [r[k] for r in rows] for k in rows[0]
        }
        cond_b2 = gen.prepare_condition_tensor(batched_n2, energy_bounds=we)
        torch.testing.assert_close(
            cond_b2["die_peak_positions_scaled"],
            cond_list["die_peak_positions_scaled"],
        )
        batched_n1 = {
            k: [rows[0][k]] for k in rows[0]
        }
        cond_b1 = gen.prepare_condition_tensor(
            batched_n1, energy_bounds=we[:1]
        )
        self.assertEqual(cond_b1["die_peak_positions_scaled"].shape, (1, 4))
        self.assertEqual(cond_b1["die_chemical_composition"].shape, (1, 4))

        # Verify unbatched single-sample dict and vector-only single-sample dict.
        cond_single = gen.prepare_condition_tensor(rows[0], energy_bounds=we[:1])
        self.assertEqual(cond_single["die_peak_positions_scaled"].shape, (1, 4))
        self.assertEqual(cond_single["die_chemical_composition"].shape, (1, 4))

        vec_only_cfg = {
            **self.base_cfg,
            "encode_die": False,
            "encode_tool": False,
            "encode_flux": False,
            "encode_time": False,
            "encode_energy": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
            "encode_peak_positions": True,
            "region_peak_reference_ev": (100.0, 198.4, 397.0, 455.2),
        }
        vec_gen = FiLMGenerator(channels_list=[8], config=vec_only_cfg)
        cond_vec = vec_gen.prepare_condition_tensor(
            {"die_peak_positions": (99.3, 198.4, 397.2, 455.2)}
        )
        self.assertEqual(cond_vec["die_peak_positions_scaled"].shape, (1, 4))

        # Verify 1D dtype=object ndarray of tuples (df[col].to_numpy()).
        obj_arr = np.empty(2, dtype=object)
        obj_arr[0] = (99.3, 198.4, 397.2, 455.2)
        obj_arr[1] = (102.8, 199.0, 396.2, 458.5)
        cond_obj = vec_gen.prepare_condition_tensor(
            {"die_peak_positions": obj_arr}
        )
        self.assertEqual(cond_obj["die_peak_positions_scaled"].shape, (2, 4))

        # Verify leading None in batched list is still treated as a batch of 2.
        from models.film import _infer_metadata_batch_size

        leading_none_meta = {
            "die_peak_positions": [None, (99.3, 198.4, 397.2, 455.2)]
        }
        self.assertEqual(_infer_metadata_batch_size(leading_none_meta), 2)
        with self.assertRaisesRegex(ValueError, "got None"):
            vec_gen.prepare_condition_tensor(leading_none_meta)

    def test_peak_positions_and_composition_validation_errors(self) -> None:
        """Verify strict error handling for invalid FiLM vector configs/values."""
        disabled_cfg = {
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
        peak_cfg = {
            **disabled_cfg,
            "encode_peak_positions": True,
            "region_peak_reference_ev": (100.0, 198.4, 397.0, 455.2),
        }
        comp_cfg = {**disabled_cfg, "encode_chemical_composition": True}

        with self.assertRaises(KeyError):
            FiLMGenerator(
                [8],
                config={k: v for k, v in peak_cfg.items() if k != "num_regions"},
            )
        with self.assertRaisesRegex(KeyError, "region_peak_reference_ev"):
            prepare_film_condition_tensor(
                [{"die_peak_positions": (1.0, 2.0, 3.0, 4.0)}],
                config={
                    k: v
                    for k, v in peak_cfg.items()
                    if k != "region_peak_reference_ev"
                },
            )
        for bad_refs in (
            (1.0, 2.0),
            (1.0, 2.0, float("nan"), 4.0),
            (True, 2.0, 3.0, 4.0),
        ):
            with self.subTest(bad_refs=bad_refs):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(
                        [{"die_peak_positions": (1.0, 2.0, 3.0, 4.0)}],
                        config={**peak_cfg, "region_peak_reference_ev": bad_refs},
                    )
        with self.assertRaises(ValueError):
            prepare_film_condition_tensor(
                [{"die_peak_positions": (1.0, 2.0, 3.0, 4.0)}],
                config={**peak_cfg, "peak_shift_scale_ev": 0.0},
            )
        with self.assertRaises(ValueError):
            prepare_film_condition_tensor(
                [{"die_peak_positions": (1.0, 2.0, 3.0, 4.0)}],
                config={**peak_cfg, "energy_span_scale_ev": 0.0, "encode_energy": True},
                energy_bounds=np.array([[100.0, 110.0]]),
            )
        for bad_peaks in (
            None,
            455.2,
            (99.3, 198.4),
            (99.3, 198.4, float("nan"), 455.2),
            (True, 198.4, 397.2, 455.2),
            np.zeros((2, 4)),
        ):
            with self.subTest(bad_peaks=bad_peaks):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(
                        [{"die_peak_positions": bad_peaks}], config=peak_cfg
                    )

        for bad_comp in (
            None,
            (0.2, 0.3),
            (-0.01, 0.3, 0.3, 0.4),
            (20.0, 30.0, 25.0, 25.0),
            (0.2, float("inf"), 0.3, 0.5),
            (False, 0.3, 0.3, 0.4),
        ):
            with self.subTest(bad_comp=bad_comp):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(
                        [{"die_chemical_composition": bad_comp}],
                        config=comp_cfg,
                    )

    def test_one_homo_models_guard_composition_but_allow_peak_positions(
        self,
    ) -> None:
        """1-homo models reject chemical composition FiLM but allow peak positions."""
        base_1homo = {
            **self.base_cfg,
            "encode_flux": False,
            "encode_relative_intensity": False,
            "use_film": True,
            "use_batch_norm": False,
            "dropout": 0.0,
            "padding_mode": "reflect",
            "kernel_size": 3,
            "num_layers": 2,
            "resnet_channel": 8,
            "micro_refinement_type": "none",
        }
        for model_cls in (ResNet1Homo1D, Homo1D):
            with self.subTest(model_cls=model_cls.__name__, mode="reject_comp"):
                with self.assertRaisesRegex(
                    ValueError, "encode_chemical_composition"
                ):
                    model_cls(
                        24, {**base_1homo, "encode_chemical_composition": True}
                    )
            with self.subTest(model_cls=model_cls.__name__, mode="allow_peaks"):
                model = model_cls(
                    24, {**base_1homo, "encode_peak_positions": True}
                )
                assert model.film_gen is not None
                self.assertTrue(model.film_gen.encode_peak_positions)
                self.assertFalse(model.film_gen.encode_chemical_composition)

    def test_t7_elapsed_time_formats_validation_and_propagation(self) -> None:
        """Verify t7_elapsed_hours FiLM extraction, guards, and Stage 10 propagation."""
        from models.inference import predict_spectra
        from schemas.bundle import SpectralDataBundle

        cfg = {
            **self.base_cfg,
            "encode_t7_elapsed_time": True,
            "t7_elapsed_time_scale_hours": 24.0,
        }
        rows = [
            {**self.sample_meta[0], "t7_code": "T7_001", "t7_elapsed_hours": 0.0},
            {**self.sample_meta[1], "t7_code": "T7_001", "t7_elapsed_hours": 12.0},
        ]
        we = np.array([[452.0, 470.0], [97.0, 107.0]])
        gen = FiLMGenerator(channels_list=[8], config=cfg)
        # Base 19 + 1 for t7_elapsed_time = 20.
        self.assertEqual(gen.in_dim, 20)
        cond_list = gen.prepare_condition_tensor(rows, energy_bounds=we)
        self.assertEqual(cond_list["t7_elapsed_time_scaled"].shape, (2, 1))
        self.assertAlmostEqual(
            cond_list["t7_elapsed_time_scaled"][0, 0].item(), 0.0, places=6
        )
        self.assertAlmostEqual(
            cond_list["t7_elapsed_time_scaled"][1, 0].item(), 0.5, places=6
        )
        gamma, beta = gen(cond_list)[0]
        torch.testing.assert_close(gamma, torch.ones_like(gamma))
        torch.testing.assert_close(beta, torch.zeros_like(beta))

        # Check DataFrame, batched dict, and single-sample dict formats.
        cond_df = gen.prepare_condition_tensor(
            pd.DataFrame(rows), energy_bounds=we
        )
        torch.testing.assert_close(
            cond_df["t7_elapsed_time_scaled"],
            cond_list["t7_elapsed_time_scaled"],
        )
        batched_dict = {k: [r[k] for r in rows] for k in rows[0]}
        cond_batched = gen.prepare_condition_tensor(
            batched_dict, energy_bounds=we
        )
        torch.testing.assert_close(
            cond_batched["t7_elapsed_time_scaled"],
            cond_list["t7_elapsed_time_scaled"],
        )
        cond_single = gen.prepare_condition_tensor(rows[1], energy_bounds=we[1:])
        self.assertEqual(cond_single["t7_elapsed_time_scaled"].shape, (1, 1))
        self.assertAlmostEqual(
            cond_single["t7_elapsed_time_scaled"][0, 0].item(), 0.5, places=6
        )

        # Reject invalid t7_code, elapsed hours, and scale configurations.
        minimal_cfg = {
            **self.base_cfg,
            "encode_die": False,
            "encode_tool": False,
            "encode_flux": False,
            "encode_time": False,
            "encode_energy": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
            "encode_t7_elapsed_time": True,
            "t7_elapsed_time_scale_hours": 24.0,
        }
        for bad_row in (
            {"t7_code": "T7_001"},
            {"t7_code": "T7_001", "t7_elapsed_hours": float("nan")},
            {"t7_code": "T7_001", "t7_elapsed_hours": -0.5},
            {"t7_code": "T7_001", "t7_elapsed_hours": True},
            {"t7_code": None, "t7_elapsed_hours": 0.0},
            {"t7_code": "   ", "t7_elapsed_hours": 0.0},
            {"t7_code": True, "t7_elapsed_hours": 0.0},
            {"t7_code": ["T7_001", "T7_002"], "t7_elapsed_hours": 0.0},
        ):
            with self.subTest(bad_row=bad_row):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor([bad_row], config=minimal_cfg)
        with self.assertRaisesRegex(ValueError, "t7_elapsed_hours"):
            prepare_film_condition_tensor(
                {"t7_code": ["T7_001", "T7_002"]},
                config={**minimal_cfg, "num_samples": 2},
            )
        for bad_scale in (0.0, -24.0, float("inf"), True):
            with self.subTest(bad_scale=bad_scale):
                with self.assertRaises(ValueError):
                    prepare_film_condition_tensor(
                        [{"t7_code": "T7_001", "t7_elapsed_hours": 1.0}],
                        config={
                            **minimal_cfg,
                            "t7_elapsed_time_scale_hours": bad_scale,
                        },
                    )

        # Verify Stage 10 predict_spectra propagates t7_elapsed_hours.
        df_src = pd.DataFrame(
            {
                "spectrum_index": [0, 1],
                "measurement_id": [
                    "PMG_QC-TiN_RCP-M-K4-00000",
                    "PMG_QC-TiN_RCP-M-K4-00001",
                ],
                "subject": ["PMG_QC", "PMG_QC"],
                "tool": ["K4", "K4"],
                "target_tool": ["J5", "J5"],
                "t7_code": ["T7_001", "T7_001"],
                "t7_elapsed_hours": [0.0, 6.0],
                "die": [0, 0],
                "region": ["Ti2p", "Ti2p"],
                "split": ["train", "test"],
            }
        )
        bundle = SpectralDataBundle(
            np.ones((2, 16), dtype=np.float32),
            np.tile(
                np.linspace(452.0, 470.0, 16, dtype=np.float32), (2, 1)
            ),
            df_src,
        ).validate()
        pred = predict_spectra(
            nn.Identity(),
            bundle,
            config={"source_tool": "K4", "target_tool": "J5"},
        )
        self.assertEqual(pred.df_meta["t7_elapsed_hours"].tolist(), [0.0, 6.0])

    def test_energy_span_scaling_and_film_l2_regularization(self) -> None:
        """Verify custom energy_span_scale_ev and deduplicated film L2 loss."""
        from models.cost import SpectralLoss
        from models.film import compute_film_l2_reg
        from models.residual_stage import ResidualCorrectionWrapper

        energy_cfg = {
            **self.base_cfg,
            "encode_die": False,
            "encode_tool": False,
            "encode_flux": False,
            "encode_time": False,
            "encode_region": False,
            "encode_relative_intensity": False,
            "encode_elements": False,
            "encode_energy": True,
            "energy_scale_ev": 500.0,
            "energy_span_scale_ev": 5.0,
        }
        cond = prepare_film_condition_tensor(
            metadata=self.sample_meta[:1],
            energy_bounds=np.array([[470.0, 452.0]]),
            config=energy_cfg,
        )
        # Center = 461 / 500 = 0.922; Span = |452 - 470| / 5 = 3.6.
        torch.testing.assert_close(
            cond["energy_bounds"],
            torch.tensor([[0.922, 3.6]], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )

        # FiLM L2 penalizes linear weights only (not biases or LayerNorm).
        fg = FiLMGenerator([8], config=energy_cfg)
        base_l2 = float(fg.get_l2_regularization().item())
        with torch.no_grad():
            for name, param in fg.named_parameters():
                if "bias" in name or "norm" in name:
                    param.add_(5.0)
        self.assertAlmostEqual(
            float(fg.get_l2_regularization().item()), base_l2, places=6
        )

        # Combined film_gen + shortcut_film_gen counted once each.
        resnet_cfg = {
            **self.base_cfg,
            "resnet_channel": 8,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": True,
            "film_shortcut": True,
        }
        resnet = ResNet1D(16, resnet_cfg)
        assert resnet.film_gen is not None and resnet.shortcut_film_gen is not None
        expected_res_l2 = (
            resnet.film_gen.get_l2_regularization()
            + resnet.shortcut_film_gen.get_l2_regularization()
        )
        torch.testing.assert_close(
            compute_film_l2_reg(resnet), expected_res_l2
        )

        # ResidualCorrectionWrapper aliases backbone.film_gen (no double count).
        wrapper = ResidualCorrectionWrapper(
            16, {**resnet_cfg, "film_shortcut": False}
        )
        assert wrapper.film_gen is not None
        torch.testing.assert_close(
            compute_film_l2_reg(wrapper),
            wrapper.film_gen.get_l2_regularization(),
        )

        # SpectralLoss adds film_l2_weight * film_l2 only when model is passed.
        x = torch.ones(1, 1, 16)
        crit_no_l2 = SpectralLoss(
            config={"l2_weight": 0.0, "film_l2_weight": 0.0}
        )
        crit_film_l2 = SpectralLoss(
            config={"l2_weight": 0.0, "film_l2_weight": 0.5}
        )
        loss_no_l2 = crit_no_l2(x, x, model=resnet)
        loss_with_l2 = crit_film_l2(x, x, model=resnet)
        loss_val_mode = crit_film_l2(x, x, model=None)
        torch.testing.assert_close(
            loss_with_l2 - loss_no_l2, 0.5 * expected_res_l2
        )
        self.assertEqual(float(loss_val_mode.item()), 0.0)
        loss_with_l2.backward()
        first_lin = resnet.film_gen.mlp[0]
        assert isinstance(first_lin, nn.Linear)
        assert first_lin.weight.grad is not None
        self.assertGreater(
            float(first_lin.weight.grad.abs().sum().item()), 0.0
        )

        # No FiLM modules -> zero penalty.
        no_film_model = ResNet1D(16, {**resnet_cfg, "use_film": False, "film_shortcut": False})
        self.assertEqual(float(compute_film_l2_reg(no_film_model).item()), 0.0)

    def test_sliding_window_energy_bounds_use_center_and_span(self) -> None:
        """Sliding-window patch bounds use [E_center, E_span] scaling."""
        from models.sliding_window_inference import _attach_patch_energy_bounds

        cfg = {
            **self.base_cfg,
            "resnet_channel": 8,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": True,
            "energy_scale_ev": 1000.0,
            "energy_span_scale_ev": 10.0,
        }
        model = ResNet1D(16, cfg)
        energy_np = np.linspace(450.0, 466.0, 17, dtype=np.float32)
        b_cond: dict[str, torch.Tensor] = {}
        _attach_patch_energy_bounds(
            b_cond, model, energy_np, [0, 8], 9, torch.device("cpu")
        )
        # Patch 0: [450, 458] -> center=0.454, span=0.8; Region: [450, 466] -> center=0.458, span=1.6.
        torch.testing.assert_close(
            b_cond["energy_bounds"][0],
            torch.tensor([0.454, 0.8], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            b_cond["region_energy_bounds"][0],
            torch.tensor([0.458, 1.6], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_film_edge_cases_and_peak_reference_isolation(self) -> None:
        """Cover empty batch, non-finite bounds, custom scale, SW, and peak refs."""
        from models.cost import SpectralLoss
        from models.sliding_window_inference import _expand_cond_for_patches
        from models.trainer import _validate_training_hyperparameters
        from utility.preprocessing import _compute_region_peak_references

        # Empty batch preserves (0, 4) shape for encode_die_position.
        empty_pos_cfg = {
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
            "num_samples": 0,
        }
        cond_empty = prepare_film_condition_tensor([], config=empty_pos_cfg)
        self.assertEqual(tuple(cond_empty["die_position_scaled"].shape), (0, 4))

        # Non-finite energy bounds fail fast.
        energy_cfg = {
            **empty_pos_cfg,
            "encode_die_position": False,
            "encode_energy": True,
            "energy_scale_ev": 500.0,
            "energy_span_scale_ev": 5.0,
            "num_samples": 1,
        }
        with self.assertRaisesRegex(ValueError, "non-finite"):
            prepare_film_condition_tensor(
                self.sample_meta[:1],
                energy_bounds=np.array([[450.0, float("nan")]]),
                config=energy_cfg,
            )

        # FiLMGenerator.prepare_condition_tensor preserves custom energy_scale_ev.
        fg_custom = FiLMGenerator([8], config=energy_cfg)
        cond_custom = fg_custom.prepare_condition_tensor(
            self.sample_meta[:1], energy_bounds=np.array([[450.0, 460.0]])
        )
        torch.testing.assert_close(
            cond_custom["energy_bounds"],
            torch.tensor([[0.91, 2.0]], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )

        # Strict film_l2_weight validation in SpectralLoss and trainer.
        for bad_w in (-1e-4, float("nan"), float("inf"), True):
            with self.subTest(bad_film_l2_weight=bad_w):
                with self.assertRaises(ValueError):
                    SpectralLoss(config={"film_l2_weight": bad_w})
                with self.assertRaises(ValueError):
                    _validate_training_hyperparameters(
                        {"film_l2_weight": bad_w}, epochs=10
                    )

        # _expand_cond_for_patches scales patch & region bounds with custom span scale.
        resnet_cfg = {
            **self.base_cfg,
            "resnet_channel": 8,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": True,
            "energy_scale_ev": 500.0,
            "energy_span_scale_ev": 5.0,
        }
        model = ResNet1D(16, resnet_cfg)
        e_dev = torch.linspace(450.0, 466.0, 17).view(1, 1, 17)
        expanded = _expand_cond_for_patches(
            model, {"die_one_hot": torch.ones(1, 3)}, e_dev, [0, 8], 9, torch.device("cpu")
        )
        assert expanded is not None
        # Patch 0: [450, 458] -> center=454/500=0.908, span=8/5=1.6.
        torch.testing.assert_close(
            expanded["energy_bounds"][0],
            torch.tensor([0.908, 1.6], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )
        # Region: [450, 466] -> center=458/500=0.916, span=16/5=3.2.
        torch.testing.assert_close(
            expanded["region_energy_bounds"][0],
            torch.tensor([0.916, 3.2], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )

        # _compute_region_peak_references avoids target-tool & val/test leakage.
        df_refs = pd.DataFrame(
            {
                "spectrum_index": [0, 1, 2, 3],
                "region_index": [0, 0, 1, 2],
                "split": ["train", "train", "train", "test"],
                "tool": ["K4", "J5", "J5", "K4"],
            }
        )
        peak_ev = np.array([100.0, 999.0, 888.0, 777.0])
        ary_energy = np.array(
            [
                [95.0, 100.0, 105.0, np.nan],
                [95.0, 100.0, 105.0, np.nan],
                [210.0, 205.0, 200.0, np.nan],
                [450.0, 460.0, 470.0, np.nan],
            ],
            dtype=np.float32,
        )
        refs = _compute_region_peak_references(
            df_refs, peak_ev, ary_energy, num_regions=3, cfg={"source_tool": "K4"}
        )
        # Region 0 uses K4 train peak (100.0), Region 1 has only J5 -> midpoint (205.0),
        # Region 2 is unseen in train -> midpoint (460.0), ignoring peak_ev=777.0.
        self.assertEqual(refs, (100.0, 205.0, 460.0))
        with self.assertRaisesRegex(ValueError, "no rows found"):
            _compute_region_peak_references(
                df_refs, peak_ev, ary_energy, num_regions=4, cfg={"source_tool": "K4"}
            )


if __name__ == "__main__":
    unittest.main()
