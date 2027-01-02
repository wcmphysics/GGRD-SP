"""Unit tests for Pydantic configuration schema and domain validators."""

import tempfile
import unittest
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from schemas.common import GlobalConfig
from schemas.data import DataGenerationConfig, SplittingConfig, ToolOffsetConfig
from schemas.denoise import DenoiseSavgolConfig
from schemas.pipeline import PipelineConfig
from schemas.reporting import PlotTogglesConfig, VisualizationConfig
from schemas.training import (
    BayesianSearchSpaceConfig,
    FiLMConfig,
    SecondStageConfig,
    TrainConfig,
)
from utility.config_io import load_layered_raw_config, load_model_yaml
from utility.config_loader import load_config


class TestConfigSchema(unittest.TestCase):
    """Test suite for Pydantic validation rules across pipeline schemas."""

    def test_odd_kernel_and_savgol_window_validation(self) -> None:
        """Verify TrainConfig.kernel_size and DenoiseSavgolConfig.window_length."""
        self.assertEqual(TrainConfig(kernel_size=9).kernel_size, 9)
        with self.assertRaisesRegex(ValidationError, "kernel_size must be an odd integer"):
            TrainConfig(kernel_size=8)

        self.assertEqual(DenoiseSavgolConfig(window_length=15).window_length, 15)
        with self.assertRaisesRegex(ValidationError, "window_length must be an odd integer"):
            DenoiseSavgolConfig(window_length=16)

    def test_splitting_config_validation_rules(self) -> None:
        """Verify random, direct, and material SplittingConfig rules."""
        sc_rand = SplittingConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
        self.assertAlmostEqual(sc_rand.train_ratio + sc_rand.val_ratio + sc_rand.test_ratio, 1.0)
        with self.assertRaisesRegex(ValidationError, "must sum to 1.0"):
            SplittingConfig(train_ratio=0.6, val_ratio=0.3, test_ratio=0.3)

        for train, val, test in ((1.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.0, 1.0, 0.0)):
            with self.subTest(ratios=(train, val, test)):
                with self.assertRaisesRegex(ValidationError, "Unsupported random split ratios"):
                    SplittingConfig(train_ratio=train, val_ratio=val, test_ratio=test)
        for train, val, test in ((0.7, 0.3, 0.0), (0.7, 0.0, 0.3)):
            SplittingConfig(train_ratio=train, val_ratio=val, test_ratio=test)

        sc_dir = SplittingConfig(
            method="direct",
            direct_assignment={"train": ["S1"], "val": ["S2"], "test": ["S3"]},
        )
        self.assertEqual(sc_dir.method, "direct")
        with self.assertRaisesRegex(ValidationError, "requires 'direct_assignment' mapping"):
            SplittingConfig(method="direct")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            SplittingConfig(
                method="direct",
                direct_assignment={"train": ["  M1  "], "val": ["M1"], "test": []},
            )
        with self.assertRaisesRegex(ValueError, "empty measurement ID"):
            SplittingConfig(
                method="direct",
                direct_assignment={"train": [" "], "val": ["M2"], "test": []},
            )

        sc_mat = SplittingConfig.model_validate(
            {
                "method": "subject",
                "subject_splits": {
                    "PMG_QC": {"train": 0.7, "val": 0.3},
                    "PMG_E": {"test": 1.0},
                },
            }
        )
        assert sc_mat.subject_splits is not None
        self.assertAlmostEqual(sc_mat.subject_splits["PMG_QC"].train, 0.7)
        self.assertAlmostEqual(sc_mat.subject_splits["PMG_E"].test, 1.0)
        for bad_mat in (
            {"method": "subject"},
            {"method": "subject", "subject_splits": {}},
            {"method": "subject", "subject_splits": {"PMG_QC": {"train": 0.5, "val": 0.2}, "PMG_E": {"test": 1.0}}},
            {"method": "subject", "subject_splits": {"PMG_QC": {"train": 0.7, "valid": 0.3}, "PMG_E": {"test": 1.0}}},
            {"method": "subject", "subject_splits": {"  ": {"train": 1.0}, "PMG_E": {"test": 1.0}}},
            {"method": "subject", "subject_splits": {"PMG_QC": {"train": 1.0}, " PMG_QC ": {"test": 1.0}}},
            {"method": "subject", "subject_splits": {"PMG_QC": {"val": 0.5, "test": 0.5}}},
            {"method": "subject", "subject_splits": {"PMG_QC": {"train": 1.0}}},
        ):
            with self.subTest(bad_mat=bad_mat):
                with self.assertRaises(ValidationError):
                    SplittingConfig.model_validate(bad_mat)

        with self.assertRaises(ValidationError):
            DataGenerationConfig.model_validate(
                {
                    "subjects": {"M": {"regions": ["Ti2p"]}},
                    "recipes": {"R": {"Ti2p": [450.0, 470.0]}},
                    "subject_recipes": {"M": {"R": {"K4": True, "J5": 2.0}}},
                }
            )
        with self.assertRaises(ValidationError):
            SplittingConfig.model_validate({"train_ratio": True, "val_ratio": 0.0, "test_ratio": 0.0})

    def test_energy_input_channels_compatibility(self) -> None:
        """Reject early coordinate input on unsupported architectures."""
        self.assertFalse(GlobalConfig().use_energy_input_channels)
        for model_type in ("inception_time", "tcn", "fpn"):
            with self.subTest(model_type=model_type):
                with self.assertRaisesRegex(ValidationError, "use_energy_input_channels=True"):
                    GlobalConfig(model_type=model_type, use_energy_input_channels=True)
                GlobalConfig(model_type=model_type, use_energy_input_channels=False)

        raw_data, _ = load_layered_raw_config("config/config.yaml")
        raw_data["global"]["model_type"] = "tcn"
        raw_data["global"]["use_energy_input_channels"] = False
        raw_data.setdefault("training", {}).setdefault("train_config", {})["use_energy_input_channels"] = True
        with self.assertRaisesRegex(ValidationError, "use_energy_input_channels=True"):
            PipelineConfig.model_validate(raw_data)

    def test_load_config_validation_toggle(self) -> None:
        """Verify load_config raises on invalid YAML only when validate=True."""
        raw_data, _ = load_layered_raw_config("config/config.yaml")
        raw_data.setdefault("training", {}).setdefault("train_config", {})["kernel_size"] = 4
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
            yaml.safe_dump(raw_data, tmp)
            tmp_path = tmp.name
        try:
            with self.assertRaises(ValidationError):
                load_config(tmp_path, validate=True)
            loaded_no_val = load_config(tmp_path, validate=False)
            self.assertEqual(loaded_no_val["training"]["train_config"]["kernel_size"], 4)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_micro_refinement_schema_validation(self) -> None:
        """Verify TrainConfig and BayesianSearchSpaceConfig micro_refinement_*."""
        default_tc = TrainConfig()
        self.assertEqual(default_tc.micro_refinement_type, "none")
        self.assertEqual(default_tc.micro_refinement_depth, 2)
        for micro_type in ("none", "cnn", "unet"):
            self.assertEqual(
                TrainConfig.model_validate({"micro_refinement_type": micro_type}).micro_refinement_type,
                micro_type,
            )
        with self.assertRaises(ValidationError):
            TrainConfig.model_validate({"micro_refinement_type": "resnet"})
        for bad_depth in (0, -1, "bad"):
            with self.assertRaises(ValidationError):
                TrainConfig.model_validate({"micro_refinement_depth": bad_depth})

        ss = BayesianSearchSpaceConfig(
            micro_refinement_type=["none", "cnn", "unet"],
            micro_refinement_depth=[1, 2, 3],
        )
        self.assertEqual(ss.micro_refinement_type, ["none", "cnn", "unet"])
        bad_spaces: list[dict[str, Any]] = [
            {"micro_refinement_type": []},
            {"micro_refinement_type": ["cnn", "cnn"]},
            {"micro_refinement_type": ["invalid"]},
            {"micro_refinement_depth": [0, 1]},
            {"micro_refinement_depth": [1, 1]},
            {"use_micro_refinement": [False, True]},
        ]
        for bad_ss in bad_spaces:
            with self.subTest(search_space=bad_ss):
                with self.assertRaises(ValidationError):
                    BayesianSearchSpaceConfig.model_validate(bad_ss)

    def test_unknown_model_type_and_1homo_film_schema_guards(self) -> None:
        """Reject unknown global.model_type and stoichiometry FiLM on 1homo."""
        with self.assertRaisesRegex(ValidationError, "Unknown global.model_type"):
            GlobalConfig(model_type="nonexistent_arch")

        raw_data, _ = load_layered_raw_config("config/config.yaml")
        raw_data["global"]["model_type"] = "1homo"
        raw_data["global"]["use_sliding_window"] = False
        raw_data.setdefault("training", {}).setdefault("train_config", {})["use_film"] = True
        raw_data.setdefault("film", {})["encode_flux"] = True
        with self.assertRaisesRegex(ValidationError, "forbids intensity-coupled FiLM features"):
            PipelineConfig.model_validate(raw_data)

        bad_spaces: list[dict[str, Any]] = [
            {"batch_size": [True]},
            {"batch_size": [2.0]},
            {"learning_rate": [True]},
            {"kernel_sizes": [[True]]},
            {"use_film": [1]},
        ]
        for bad_ss in bad_spaces:
            with self.subTest(bad_search_space=bad_ss):
                with self.assertRaises(ValidationError):
                    BayesianSearchSpaceConfig.model_validate(bad_ss)

    def test_film_die_position_and_hidden_layers_schema(self) -> None:
        """Verify FiLMConfig defaults and strict validation bounds."""
        film_def = FiLMConfig()
        self.assertTrue(film_def.encode_die_position)
        self.assertEqual(film_def.die_position_scale_mm, 150.0)
        self.assertEqual(film_def.die_z_offset_mm, 0.0)
        self.assertEqual(film_def.die_z_scale_mm, 1.0)
        self.assertEqual(film_def.num_hidden_layers, 2)
        self.assertFalse(SecondStageConfig().film.encode_die_position)

        for bad_layers in (0, -1, True, False, 1.5, "2"):
            with self.subTest(num_hidden_layers=bad_layers):
                with self.assertRaises(ValidationError):
                    FiLMConfig.model_validate({"num_hidden_layers": bad_layers})
        for bad_scale in (0.0, -5.0, True, float("nan"), float("inf")):
            with self.subTest(die_position_scale_mm=bad_scale):
                with self.assertRaises(ValidationError):
                    FiLMConfig.model_validate({"die_position_scale_mm": bad_scale})
            with self.subTest(die_z_scale_mm=bad_scale):
                with self.assertRaises(ValidationError):
                    FiLMConfig.model_validate({"die_z_scale_mm": bad_scale})
        for bad_offset in (True, float("nan"), float("inf"), "0"):
            with self.subTest(die_z_offset_mm=bad_offset):
                with self.assertRaises(ValidationError):
                    FiLMConfig.model_validate({"die_z_offset_mm": bad_offset})

    def test_unseen_region_prediction_behavior_schema_validation(self) -> None:
        """Validate unseen_region_prediction_behavior across model layouts."""
        from schemas.pipeline import PipelineConfig
        from schemas.training import PredictionConfig
        from utility.config_io import load_layered_raw_config

        self.assertEqual(
            PredictionConfig().unseen_region_prediction_behavior,
            "use_source_for_prediction",
        )
        base_raw, _ = load_layered_raw_config("config/config.yaml")

        # Reject just_predict on non-unified primary model.
        bad_non_unified = {
            **base_raw,
            "global": {**base_raw["global"], "unified_model": False},
            "prediction": {
                **base_raw["prediction"],
                "unseen_region_prediction_behavior": "just_predict",
            },
        }
        with self.assertRaisesRegex(ValidationError, "requires unified_model=True"):
            PipelineConfig.model_validate(bad_non_unified)

        # Reject just_predict on fixed-length MLP without sliding window.
        for model_name in ("mlp", "mlp_1homo"):
            bad_mlp = {
                **base_raw,
                "global": {
                    **base_raw["global"],
                    "model_type": model_name,
                    "unified_model": True,
                    "use_sliding_window": False,
                },
                "prediction": {
                    **base_raw["prediction"],
                    "unseen_region_prediction_behavior": "just_predict",
                },
            }
            with self.subTest(rejected_model=model_name):
                with self.assertRaisesRegex(ValidationError, "sequence-length-sensitive"):
                    PipelineConfig.model_validate(bad_mlp)

        # Accept just_predict on length-agnostic models and SW MLP.
        for model_name, use_sw in (
            ("resnet", False),
            ("1homo", False),
            ("basis_mlp", False),
            ("mlp", True),
        ):
            good = {
                **base_raw,
                "global": {
                    **base_raw["global"],
                    "model_type": model_name,
                    "unified_model": True,
                    "use_sliding_window": use_sw,
                },
                "training": {
                    **base_raw["training"],
                    "train_config": {
                        **base_raw["training"]["train_config"],
                        "use_batch_norm": False,
                    },
                },
                "prediction": {
                    **base_raw["prediction"],
                    "unseen_region_prediction_behavior": "just_predict",
                },
            }
            with self.subTest(accepted_model=model_name, use_sw=use_sw):
                PipelineConfig.model_validate(good)

    def test_load_model_yaml_extends_and_errors(self) -> None:
        """load_model_yaml resolves extends and rejects missing/cyclic parents."""
        resolved = load_model_yaml("config/resnet_1homo.yaml")
        self.assertNotIn("extends", resolved)
        self.assertFalse(resolved["train_config"]["use_batch_norm"])
        self.assertEqual(resolved["train_config"]["kernel_size"], 9)
        self.assertFalse(resolved["film"]["encode_flux"])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing_child = tmp / "missing_parent.yaml"
            missing_child.write_text("extends: nonexistent.yaml\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                load_model_yaml(missing_child)

            cyc_a = tmp / "a.yaml"
            cyc_b = tmp / "b.yaml"
            cyc_a.write_text("extends: b.yaml\n", encoding="utf-8")
            cyc_b.write_text("extends: a.yaml\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Circular 'extends'"):
                load_model_yaml(cyc_a)

            abs_child = tmp / "abs.yaml"
            abs_parent = Path("config/resnet.yaml").resolve()
            abs_child.write_text(f"extends: '{abs_parent}'\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be relative"):
                load_model_yaml(abs_child)

            esc_child = tmp / "esc.yaml"
            esc_child.write_text("extends: ../outside.yaml\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_model_yaml(esc_child)

    def test_plot_toggles_config_validation(self) -> None:
        """PlotTogglesConfig rejects typos/bad modes and allows save_only."""
        with self.assertRaises(ValidationError):
            PlotTogglesConfig.model_validate({"train_history": True})
        with self.assertRaises(ValidationError):
            PlotTogglesConfig.model_validate({"training_history": "yes"})
        with self.assertRaises(ValidationError):
            VisualizationConfig.model_validate({"show_plots": "always"})
        vis = VisualizationConfig(
            show_plots="save_only",
            plots=PlotTogglesConfig(denoise_comparison="save_only"),
        )
        self.assertEqual(vis.show_plots, "save_only")
        self.assertEqual(vis.plots.denoise_comparison, "save_only")

    def test_tool_offset_and_peak_containment_validation(self) -> None:
        """Verify ToolOffsetConfig ranges, monotonicity, and window containment."""
        default_off = ToolOffsetConfig()
        self.assertEqual(default_off.shift_coefficient_ranges, [(0.0, 0.0)])
        valid_off = ToolOffsetConfig(
            shift_coefficient_ranges=[[0.1, 1.0], [-1.0, 1.2], [-0.1, 0.1]],
            scale=12000.0,
        )
        self.assertEqual(len(valid_off.shift_coefficient_ranges), 3)

        bad_offsets: list[dict[str, Any]] = [
            {"shift_coefficient_ranges": []},
            {"shift_coefficient_ranges": [[True, 0.1]]},
            {"shift_coefficient_ranges": [[0.5, 0.2]]},
            {"shift_coefficient_ranges": [[0.0, 1.0, 2.0]]},
            {"shift_coefficient_ranges": [[0.0, float("nan")]]},
            {"shift_coefficient_ranges": [[0.0, 0.0], [-1500.0, -1000.0]]},
            # Narrow sub-grid dip below 0.05 caught by interval branch-and-bound.
            {
                "shift_coefficient_ranges": [
                    [0.0, 0.0],
                    [33083.29864724245, 33083.29864724245],
                    [-60939.188345473456, -60939.188345473456],
                    [36371.00242802636, 36371.00242802636],
                ]
            },
            {"shift_coefficient_ranges": [[0.0, 0.0]], "scale": True},
        ]
        for bad_cfg in bad_offsets:
            with self.subTest(bad_offset=bad_cfg):
                with self.assertRaises(ValidationError):
                    ToolOffsetConfig.model_validate(bad_cfg)

        # Peak pushed past worst-case fluctuated boundary minus 0.5*FWHM fails fast.
        bad_gen: dict[str, Any] = {
            "subjects": {
                "TiN": {
                    "regions": ["O1s"],
                    "region_profiles": {
                        "O1s": {
                            "baseline": 10.0,
                            "peaks": [{"center": 532.0, "amplitude": 100.0, "fwhm": 1.6}],
                        }
                    },
                }
            },
            "recipes": {"RCP": {"O1s": [526.0, 536.0]}},
            "subject_recipes": {"TiN": {"RCP": {"K4": 1}}},
            "boundary_fluctuation_ev": 1.0,
            "tool_offsets": {
                "K4": {
                    "shift_coefficient_ranges": [[0.5, 0.5], [5.0, 5.0]],
                    "scale": 1000.0,
                }
            },
        }
        with self.assertRaisesRegex(ValueError, "outside required window"):
            DataGenerationConfig.model_validate(bad_gen)

    def test_film_peak_positions_and_composition_schema_rules(self) -> None:
        """Verify defaults and 1-homo rules for peak positions and composition."""
        from schemas.pipeline import PipelineConfig
        from utility.config_io import load_layered_raw_config

        film_def = FiLMConfig()
        self.assertFalse(film_def.encode_peak_positions)
        self.assertFalse(film_def.encode_chemical_composition)
        sec_film = SecondStageConfig().film
        self.assertFalse(sec_film.encode_peak_positions)
        self.assertFalse(sec_film.encode_chemical_composition)

        base_raw, _ = load_layered_raw_config("config/config.yaml")
        base_1homo = {
            **base_raw,
            "global": {**base_raw["global"], "model_type": "1homo"},
            "training": {
                **base_raw["training"],
                "train_config": {
                    **base_raw["training"]["train_config"],
                    "use_film": True,
                    "use_batch_norm": False,
                },
            },
            "film": {
                **base_raw["film"],
                "encode_flux": False,
                "encode_relative_intensity": False,
                "encode_peak_positions": True,
                "encode_chemical_composition": False,
            },
        }
        PipelineConfig.model_validate(base_1homo)

        bad_1homo = {
            **base_1homo,
            "film": {
                **base_1homo["film"],
                "encode_chemical_composition": True,
            },
        }
        with self.assertRaisesRegex(ValidationError, "encode_chemical_composition"):
            PipelineConfig.model_validate(bad_1homo)

    def test_film_t7_elapsed_time_schema_and_one_homo_support(self) -> None:
        """Verify t7_elapsed_time FiLM defaults, scale validation, and 1homo support."""
        from schemas.pipeline import PipelineConfig
        from utility.config_io import load_layered_raw_config

        film_def = FiLMConfig()
        self.assertFalse(film_def.encode_t7_elapsed_time)
        self.assertEqual(film_def.t7_elapsed_time_scale_hours, 24.0)
        sec_film = SecondStageConfig().film
        self.assertFalse(sec_film.encode_t7_elapsed_time)
        self.assertEqual(sec_film.t7_elapsed_time_scale_hours, 24.0)

        for bad_scale in (0.0, -12.0, True, float("nan"), float("inf"), "24"):
            with self.subTest(t7_elapsed_time_scale_hours=bad_scale):
                with self.assertRaises(ValidationError):
                    FiLMConfig.model_validate({"t7_elapsed_time_scale_hours": bad_scale})

        base_raw, _ = load_layered_raw_config("config/config.yaml")
        valid_1homo = {
            **base_raw,
            "global": {**base_raw["global"], "model_type": "1homo"},
            "training": {
                **base_raw["training"],
                "train_config": {
                    **base_raw["training"]["train_config"],
                    "use_film": True,
                    "use_batch_norm": False,
                },
            },
            "film": {
                **base_raw["film"],
                "encode_flux": False,
                "encode_relative_intensity": False,
                "encode_chemical_composition": False,
                "encode_t7_elapsed_time": True,
            },
        }
        PipelineConfig.model_validate(valid_1homo)

    def test_film_energy_peak_scales_and_cost_film_l2_validation(self) -> None:
        """Validate energy_span_scale_ev, peak_shift_scale_ev, and film_l2_weight."""
        from schemas.training import CostConfig

        film_def = FiLMConfig()
        self.assertEqual(film_def.energy_span_scale_ev, 10.0)
        self.assertEqual(film_def.peak_shift_scale_ev, 1.0)
        self.assertEqual(SecondStageConfig().film.energy_span_scale_ev, 10.0)
        self.assertEqual(SecondStageConfig().film.peak_shift_scale_ev, 1.0)
        self.assertEqual(CostConfig().film_l2_weight, 1e-5)
        self.assertEqual(SecondStageConfig().cost.film_l2_weight, 1e-5)

        for field_name in ("energy_span_scale_ev", "peak_shift_scale_ev"):
            for bad_val in (0.0, -1.0, True, float("nan"), float("inf"), "10"):
                with self.subTest(field=field_name, value=bad_val):
                    with self.assertRaises(ValidationError):
                        FiLMConfig.model_validate({field_name: bad_val})
        for bad_l2 in (-1e-5, True, False, float("nan"), float("inf"), "1e-5"):
            with self.subTest(film_l2_weight=bad_l2):
                with self.assertRaises(ValidationError):
                    CostConfig.model_validate({"film_l2_weight": bad_l2})

    def test_rejects_non_finite_and_bool_numeric_fields(self) -> None:
        """Numeric/kernel config validators reject NaN, inf, and bools (B7/B8)."""
        from schemas.data import NormalizationConfig, PairingConfig, StandardizationConfig
        from schemas.training import CostConfig, SecondStageTrainConfig, TrainConfig

        for bad_thresh in (float("nan"), float("inf"), True, False, 0.0, -1.0):
            with self.subTest(subject_time_threshold_hours=bad_thresh):
                with self.assertRaises(ValidationError):
                    PairingConfig(subject_time_threshold_hours={"A": bad_thresh})
        for bad_val in (float("nan"), float("inf"), True):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValidationError):
                    PairingConfig(time_threshold_hours=bad_val)
                with self.assertRaises(ValidationError):
                    NormalizationConfig(eps=bad_val)
                with self.assertRaises(ValidationError):
                    StandardizationConfig(eps=bad_val)
                with self.assertRaises(ValidationError):
                    CostConfig(w_mse=bad_val)
        for bad_k in (True, False, 0, 2, -3):
            with self.subTest(kernel_size=bad_k):
                with self.assertRaises(ValidationError):
                    TrainConfig(kernel_size=bad_k)
                with self.assertRaises(ValidationError):
                    TrainConfig(kernel_sizes=[bad_k])
                with self.assertRaises(ValidationError):
                    SecondStageTrainConfig(kernel_size=bad_k)


if __name__ == "__main__":
    unittest.main()
