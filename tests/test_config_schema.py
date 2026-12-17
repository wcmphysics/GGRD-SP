"""Unit tests for Pydantic configuration schema and validation."""

import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

from pydantic import ValidationError
import yaml

from utility.config_loader import load_config
from utility.config_schema import (
    BayesianOptConfig,
    BayesianSearchSpaceConfig,
    DataGenerationConfig,
    DenoiseSavgolConfig,
    GlobalConfig,
    PipelineConfig,
    SplittingConfig,
    StandardizationConfig,
    TrainConfig,
)


class TestConfigSchema(unittest.TestCase):
    """Test suite for PipelineConfig Pydantic validation."""

    def test_pipeline_config_from_default_yaml(self) -> None:
        """Verify default config.yaml passes full Pydantic validation."""
        config_path = "config/base/config.yaml"
        cfg = PipelineConfig.from_yaml(config_path)

        self.assertIsInstance(cfg, PipelineConfig)
        self.assertEqual(cfg.global_.source_tool, "K4")
        self.assertEqual(cfg.global_.target_tool, "J5")

        dumped = cfg.to_dict()
        self.assertIn("global", dumped)
        self.assertNotIn("global_", dumped)
        self.assertEqual(dumped["global"]["source_tool"], "K4")

    def test_export_json_schema(self) -> None:
        """Verify JSON Schema export creates valid, non-empty JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "test_schema.json"
            exported = PipelineConfig.export_json_schema(out_path)
            self.assertTrue(exported.exists())

            with open(exported, "r", encoding="utf-8") as f:
                schema_data = json.load(f)

            self.assertEqual(schema_data.get("title"), "PipelineConfig")
            self.assertIn("properties", schema_data)
            self.assertIn("global", schema_data["properties"])

    def test_kernel_size_odd_validation(self) -> None:
        """Verify TrainConfig rejects even kernel sizes."""
        # Valid odd kernel size
        tc_valid = TrainConfig(kernel_size=9)
        self.assertEqual(tc_valid.kernel_size, 9)

        # Invalid even kernel size
        with self.assertRaises(ValidationError) as ctx:
            TrainConfig(kernel_size=8)
        self.assertIn("kernel_size must be an odd integer", str(ctx.exception))

    def test_train_config_num_layers_validation(self) -> None:
        """Verify TrainConfig enforces num_layers >= 2."""
        tc_valid = TrainConfig(num_layers=3)
        self.assertEqual(tc_valid.num_layers, 3)

        with self.assertRaises(ValidationError):
            TrainConfig(num_layers=1)

    def test_bayesian_opt_num_layer_choices_validation(self) -> None:
        """Verify BayesianOptConfig validates search_space['num_layers'] >= 2."""
        bo_default = BayesianOptConfig()
        self.assertIsNone(bo_default.search_space.num_layers)

        bo_valid = BayesianOptConfig(search_space={"num_layers": [2, 5, 8]})
        self.assertEqual(bo_valid.search_space.num_layers, [2, 5, 8])

        for invalid in ([], [1, 3], [0], [True, 3]):
            with self.subTest(num_layers=invalid):
                with self.assertRaises(ValidationError):
                    BayesianOptConfig(search_space={"num_layers": invalid})

    def test_savgol_window_length_odd_validation(self) -> None:
        """Verify DenoiseSavgolConfig rejects even window lengths."""
        # Valid odd window length
        sg_valid = DenoiseSavgolConfig(window_length=15)
        self.assertEqual(sg_valid.window_length, 15)

        # Invalid even window length
        with self.assertRaises(ValidationError) as ctx:
            DenoiseSavgolConfig(window_length=16)
        self.assertIn(
            "window_length must be an odd integer", str(ctx.exception)
        )

    def test_splitting_ratio_sum_validation(self) -> None:
        """Verify SplittingConfig enforces train + val + test == 1.0."""
        # Valid ratios summing to 1.0
        sc_valid = SplittingConfig(
            train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
        )
        self.assertAlmostEqual(
            sc_valid.train_ratio + sc_valid.val_ratio + sc_valid.test_ratio, 1.0
        )

        # Invalid ratios summing to 1.2
        with self.assertRaises(ValidationError) as ctx:
            SplittingConfig(train_ratio=0.6, val_ratio=0.3, test_ratio=0.3)
        self.assertIn("must sum to 1.0", str(ctx.exception))

    def test_direct_assignment_validation(self) -> None:
        """Verify SplittingConfig validates direct_assignment for direct splitting."""
        sc = SplittingConfig(
            method="direct",
            direct_assignment={
                "train": ["S1"],
                "val": ["S2"],
                "test": ["S3"],
            },
        )
        self.assertEqual(sc.method, "direct")
        self.assertIsNotNone(sc.direct_assignment)

        with self.assertRaises(ValidationError) as ctx:
            SplittingConfig(method="direct")
        self.assertIn("requires 'direct_assignment' mapping", str(ctx.exception))

    def test_code_name_assignment_validation(self) -> None:
        """Verify SplittingConfig validates code_name_assignment and ratios."""
        sc = SplittingConfig(
            method="code_name",
            train_ratio=0.7,
            val_ratio=0.3,
            test_ratio=0.0,
            code_name_assignment={
                "train": ["PMGA"],
                "val": ["PMGA"],
                "test": ["PMGB"],
            },
        )
        self.assertEqual(sc.method, "code_name")
        self.assertEqual(sc.code_name_assignment["test"], ["PMGB"])

        with self.assertRaisesRegex(ValidationError, "requires 'code_name_assignment'"):
            SplittingConfig(method="code_name")

        with self.assertRaisesRegex(ValidationError, "at least one code name"):
            SplittingConfig(
                method="code_name",
                code_name_assignment={"train": [], "val": [], "test": []},
            )

        with self.assertRaisesRegex(ValidationError, "Duplicate code name"):
            SplittingConfig(
                method="code_name",
                code_name_assignment={"train": ["PMGA", "PMGA"], "test": ["PMGB"]},
            )

        with self.assertRaisesRegex(ValidationError, "assigned to multiple splits"):
            SplittingConfig(
                method="code_name",
                train_ratio=0.7,
                val_ratio=0.0,
                test_ratio=0.3,
                code_name_assignment={"train": ["PMGA"], "val": ["PMGA"], "test": ["PMGB"]},
            )

        with self.assertRaisesRegex(ValidationError, "in 'train'"):
            SplittingConfig(
                method="code_name",
                code_name_assignment={"val": ["PMGA"], "test": ["PMGB"]},
            )

        with self.assertRaisesRegex(ValidationError, "in 'val' or 'test'"):
            SplittingConfig(
                method="code_name",
                code_name_assignment={"train": ["PMGA"]},
            )

    def test_material_splits_validation(self) -> None:
        """Verify SplittingConfig validates per-material split ratios."""
        sc = SplittingConfig(
            method="material",
            material_splits={
                "PMG": {"train": 0.7, "val": 0.3},
                "PMG_E": {"test": 1.0},
            },
        )
        self.assertEqual(sc.method, "material")
        self.assertAlmostEqual(sc.material_splits["PMG"].train, 0.7)
        self.assertAlmostEqual(sc.material_splits["PMG"].val, 0.3)
        self.assertAlmostEqual(sc.material_splits["PMG"].test, 0.0)
        self.assertAlmostEqual(sc.material_splits["PMG_E"].test, 1.0)

        with self.assertRaisesRegex(ValidationError, "requires non-empty 'material_splits'"):
            SplittingConfig(method="material")

        with self.assertRaisesRegex(ValidationError, "requires non-empty 'material_splits'"):
            SplittingConfig(method="material", material_splits={})

        with self.assertRaisesRegex(ValidationError, "must sum to 1.0"):
            SplittingConfig(
                method="material",
                material_splits={
                    "PMG": {"train": 0.5, "val": 0.2},
                    "PMG_E": {"test": 1.0},
                },
            )

        with self.assertRaises(ValidationError):
            SplittingConfig(
                method="material",
                material_splits={
                    "PMG": {"train": 0.7, "valid": 0.3},
                    "PMG_E": {"test": 1.0},
                },
            )

        with self.assertRaisesRegex(ValidationError, "empty material name"):
            SplittingConfig(
                method="material",
                material_splits={"  ": {"train": 1.0}, "PMG_E": {"test": 1.0}},
            )

        with self.assertRaisesRegex(ValidationError, "Duplicate material name"):
            SplittingConfig(
                method="material",
                material_splits={
                    "PMG": {"train": 1.0},
                    " PMG ": {"test": 1.0},
                },
            )

        with self.assertRaisesRegex(ValidationError, "train > 0.0"):
            SplittingConfig(
                method="material",
                material_splits={"PMG": {"val": 0.5, "test": 0.5}},
            )

        with self.assertRaisesRegex(ValidationError, "val > 0.0 or test > 0.0"):
            SplittingConfig(
                method="material",
                material_splits={"PMG": {"train": 1.0}},
            )

    def test_unsupported_random_split_ratios_rejected(self) -> None:
        """Require training data and at least one evaluation partition."""
        for train, val, test in ((1.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.0, 1.0, 0.0)):
            with self.subTest(ratios=(train, val, test)):
                with self.assertRaisesRegex(ValidationError, "Unsupported random split ratios"):
                    SplittingConfig(train_ratio=train, val_ratio=val, test_ratio=test)
        for train, val, test in ((0.7, 0.3, 0.0), (0.7, 0.0, 0.3)):
            with self.subTest(ratios=(train, val, test)):
                SplittingConfig(train_ratio=train, val_ratio=val, test_ratio=test)

    def test_aspp_film_allowed(self) -> None:
        """Verify FiLM configuration is accepted in TrainConfig."""
        from utility.config_schema import TrainConfig

        cfg_true = TrainConfig(use_film=True)
        cfg_false = TrainConfig(use_film=False)
        self.assertTrue(cfg_true.use_film)
        self.assertFalse(cfg_false.use_film)

    def test_energy_input_channels_compatibility(self) -> None:
        """Reject early coordinate input on untouched architectures."""
        self.assertFalse(GlobalConfig().use_energy_input_channels)
        for model_type in ("inception_time", "tcn", "fpn"):
            with self.subTest(model_type=model_type):
                with self.assertRaisesRegex(
                    ValidationError, "use_energy_input_channels=True"
                ):
                    GlobalConfig(
                        model_type=model_type,
                        use_energy_input_channels=True,
                    )
                GlobalConfig(
                    model_type=model_type,
                    use_energy_input_channels=False,
                )

        with open("config/base/config.yaml", "r", encoding="utf-8") as f:
            raw_data: dict[str, Any] = yaml.safe_load(f)
        raw_data["global"]["model_type"] = "tcn"
        raw_data["global"]["use_energy_input_channels"] = False
        raw_data.setdefault("training", {}).setdefault("train_config", {})[
            "use_energy_input_channels"
        ] = True
        with self.assertRaisesRegex(
            ValidationError, "use_energy_input_channels=True"
        ):
            PipelineConfig.model_validate(raw_data)

    def test_normalization_mode_enum_validation(self) -> None:
        """Verify normalization rejects unknown normalization modes."""
        valid_modes = [
            "by_total_flux_single_die",
            "by_regional_max_intensity",
            "by_regional_max_intensity_of_source",
            "by_mean_intensity_single_die",
            "no_normalization",
        ]
        with open("config/base/config.yaml", "r", encoding="utf-8") as f:
            raw_data: dict[str, Any] = yaml.safe_load(f)

        for mode in valid_modes:
            raw_data["normalization"]["normalization_mode"] = mode
            cfg = PipelineConfig.model_validate(raw_data)
            self.assertEqual(cfg.normalization.normalization_mode, mode)

        raw_data["normalization"]["normalization_mode"] = "invalid_mode"
        with self.assertRaises(ValidationError) as ctx:
            PipelineConfig.model_validate(raw_data)
        self.assertIn("Input should be", str(ctx.exception))

    def test_standardization_config_validation(self) -> None:
        """Verify StandardizationConfig defaults and positive eps constraint."""
        sc = StandardizationConfig()
        self.assertFalse(sc.enabled)
        self.assertAlmostEqual(sc.eps, 1e-6)
        self.assertIsNone(sc.source_tool)

        sc_custom = StandardizationConfig(
            enabled=True, eps=1e-5, source_tool="J4"
        )
        self.assertTrue(sc_custom.enabled)
        self.assertAlmostEqual(sc_custom.eps, 1e-5)
        self.assertEqual(sc_custom.source_tool, "J4")

        with self.assertRaises(ValidationError):
            StandardizationConfig(eps=0.0)
        with self.assertRaises(ValidationError):
            StandardizationConfig(eps=-1e-6)

    def test_negative_values_rejected(self) -> None:
        """Verify positive/non-negative constraints on numeric parameters."""
        with open("config/base/config.yaml", "r", encoding="utf-8") as f:
            raw_data: dict[str, Any] = yaml.safe_load(f)

        # Negative time_threshold_hours
        raw_data["pairing"]["time_threshold_hours"] = -5.0
        with self.assertRaises(ValidationError):
            PipelineConfig.model_validate(raw_data)

    def test_load_config_with_validation_success(self) -> None:
        """Verify load_config executes schema validation by default."""
        cfg = load_config("config/base/config.yaml", validate=True)
        self.assertIsInstance(cfg, dict)
        self.assertIn("global", cfg)
        self.assertIn("film", cfg)

    def test_load_config_validation_failure_on_corrupted_data(self) -> None:
        """Verify load_config raises ValidationError on invalid data."""
        with open("config/base/config.yaml", "r", encoding="utf-8") as f:
            raw_data: dict[str, Any] = yaml.safe_load(f)

        raw_data.setdefault("training", {}).setdefault("train_config", {})["kernel_size"] = 4  # Even number!

        with tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as tmp:
            yaml.dump(raw_data, tmp)
            tmp_path = tmp.name

        try:
            with self.assertRaises(ValidationError):
                load_config(tmp_path, validate=True)
            # Should pass when validate=False
            loaded_no_val = load_config(tmp_path, validate=False)
            self.assertEqual(
                loaded_no_val["training"]["train_config"]["kernel_size"], 4
            )
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_data_generation_schema_validation(self) -> None:
        """Verify DataGenerationConfig validates identifiers, bounds, and counts."""
        valid = DataGenerationConfig(
            materials={"TiAlC": {"regions": ["Ti2p", "O1s"]}},
            recipes={"RCP_NMG_A": {"Ti2p": [452.0, 470.0], "O1s": [526.0, 536.0]}},
            material_recipes={"TiAlC": {"RCP_NMG_A": {"J4": 2, "J5": 3}}},
        )
        self.assertEqual(valid.background_relative_strength, 0.5)

        invalid_cases = [
            (
                "hyphen in material",
                dict(
                    materials={"Ti-AlC": {"regions": ["Ti2p"]}},
                    recipes={"RCP_A": {"Ti2p": [452.0, 470.0]}},
                    material_recipes={"Ti-AlC": {"RCP_A": {"J4": 1}}},
                ),
            ),
            (
                "hyphen in recipe",
                dict(
                    materials={"TiAlC": {"regions": ["Ti2p"]}},
                    recipes={"RCP-A": {"Ti2p": [452.0, 470.0]}},
                    material_recipes={"TiAlC": {"RCP-A": {"J4": 1}}},
                ),
            ),
            (
                "underscore in tool",
                dict(
                    materials={"TiAlC": {"regions": ["Ti2p"]}},
                    recipes={"RCP_A": {"Ti2p": [452.0, 470.0]}},
                    material_recipes={"TiAlC": {"RCP_A": {"J_4": 1}}},
                ),
            ),
            (
                "inverted energy bounds",
                dict(
                    materials={"TiAlC": {"regions": ["Ti2p"]}},
                    recipes={"RCP_A": {"Ti2p": [470.0, 452.0]}},
                    material_recipes={"TiAlC": {"RCP_A": {"J4": 1}}},
                ),
            ),
            (
                "unknown recipe in schedule",
                dict(
                    materials={"TiAlC": {"regions": ["Ti2p"]}},
                    recipes={"RCP_A": {"Ti2p": [452.0, 470.0]}},
                    material_recipes={"TiAlC": {"RCP_MISSING": {"J4": 1}}},
                ),
            ),
            (
                "all zero counts",
                dict(
                    materials={"TiAlC": {"regions": ["Ti2p"]}},
                    recipes={"RCP_A": {"Ti2p": [452.0, 470.0]}},
                    material_recipes={"TiAlC": {"RCP_A": {"J4": 0, "J5": 0}}},
                ),
            ),
        ]
        for label, kwargs in invalid_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValidationError):
                    DataGenerationConfig(**kwargs)

    def test_micro_refinement_schema_validation(self) -> None:
        """Verify TrainConfig and search_space validate micro_refinement_*."""
        default_tc = TrainConfig()
        self.assertEqual(default_tc.micro_refinement_type, "none")
        self.assertEqual(default_tc.micro_refinement_depth, 2)

        for micro_type in ("none", "cnn", "unet"):
            tc = TrainConfig(micro_refinement_type=micro_type)
            self.assertEqual(tc.micro_refinement_type, micro_type)

        with self.assertRaises(ValidationError):
            TrainConfig(micro_refinement_type="resnet")
        for bad_depth in (0, -1, "bad"):
            with self.assertRaises(ValidationError):
                TrainConfig(micro_refinement_depth=bad_depth)

        ss = BayesianSearchSpaceConfig(
            micro_refinement_type=["none", "cnn", "unet"],
            micro_refinement_depth=[1, 2, 3],
        )
        self.assertEqual(ss.micro_refinement_type, ["none", "cnn", "unet"])
        self.assertEqual(ss.micro_refinement_depth, [1, 2, 3])

        for bad_ss in (
            {"micro_refinement_type": []},
            {"micro_refinement_type": ["cnn", "cnn"]},
            {"micro_refinement_type": ["invalid"]},
            {"micro_refinement_depth": [0, 1]},
            {"micro_refinement_depth": [1, 1]},
            {"use_micro_refinement": [False, True]},
        ):
            with self.subTest(search_space=bad_ss):
                with self.assertRaises(ValidationError):
                    BayesianSearchSpaceConfig(**bad_ss)

    def test_wafer_properties_schema_validation(self) -> None:
        """Verify DataGenerationConfig validates wafer property ranges."""
        valid = DataGenerationConfig(
            materials={
                "PMG": {"regions": ["Ti2p"]},
                "PMG_E": {
                    "regions": ["Ti2p"],
                    "wafer_properties": {"thickness_range": [0.5, 6.0]},
                },
            },
            recipes={"RCP": {"Ti2p": [452.0, 470.0]}},
            material_recipes={"PMG": {"RCP": {"J4": 1}}, "PMG_E": {"RCP": {"J4": 1}}},
        )
        self.assertEqual(tuple(valid.wafer_properties.thickness_range), (3.0, 3.0))
        self.assertEqual(tuple(valid.wafer_properties.temperature_range), (350.0, 350.0))
        self.assertIsNone(valid.materials["PMG"].wafer_properties)
        self.assertEqual(
            list(valid.materials["PMG_E"].wafer_properties.thickness_range),
            [0.5, 6.0],
        )
        self.assertIsNone(valid.materials["PMG_E"].wafer_properties.temperature_range)

        for bad_wp in (
            {"thickness_range": [0.0, 3.0]},
            {"thickness_range": [5.0, 2.0]},
            {"temperature_range": [400.0, 300.0]},
            {"thickness_range": [1.0]},
            {"thickness_range": [True, True]},
        ):
            with self.subTest(wafer_properties=bad_wp):
                with self.assertRaises(ValidationError):
                    DataGenerationConfig(
                        materials={"PMG": {"regions": ["Ti2p"]}},
                        recipes={"RCP": {"Ti2p": [452.0, 470.0]}},
                        material_recipes={"PMG": {"RCP": {"J4": 1}}},
                        wafer_properties=bad_wp,
                    )

    def test_atomic_percentage_and_second_stage_verbose_defaults(self) -> None:
        """Schema defaults set atomic_percentage.splits and verbose=True."""
        from utility.config_schema import (
            SecondStageTrainConfig,
            VisualizationConfig,
        )

        self.assertTrue(SecondStageTrainConfig().verbose)
        self.assertEqual(
            VisualizationConfig().atomic_percentage.splits, ["train", "test"]
        )


if __name__ == "__main__":
    unittest.main()
