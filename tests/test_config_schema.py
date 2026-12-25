"""Unit tests for Pydantic configuration schema and validation."""

import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

from pydantic import ValidationError
import yaml

from schemas.common import GlobalConfig, strip_required_recursive
from schemas.data import DataGenerationConfig, SplittingConfig
from schemas.denoise import DenoiseSavgolConfig
from schemas.pipeline import PipelineConfig
from schemas.reporting import PlotTogglesConfig, VisualizationConfig
from schemas.training import (
    BayesianSearchSpaceConfig,
    FiLMConfig,
    SecondStageConfig,
    TrainConfig,
)
from utility.config_io import load_model_yaml
from utility.config_loader import load_config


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

    def test_unknown_model_type_and_1homo_film_schema_guards(self) -> None:
        """Reject unknown global.model_type and stoichiometry FiLM on 1homo."""
        with self.assertRaisesRegex(ValidationError, "Unknown global.model_type"):
            GlobalConfig(model_type="nonexistent_arch")

        with open("config/base/config.yaml", "r", encoding="utf-8") as f:
            raw_data: dict[str, Any] = yaml.safe_load(f)
        raw_data["global"]["model_type"] = "1homo"
        raw_data["global"]["use_sliding_window"] = False
        raw_data.setdefault("training", {}).setdefault("train_config", {})[
            "use_film"
        ] = True
        raw_data.setdefault("film", {})["encode_flux"] = True
        with self.assertRaisesRegex(
            ValidationError, "forbids intensity-coupled FiLM features"
        ):
            PipelineConfig.model_validate(raw_data)

        for bad_ss in (
            {"batch_size": [True]},
            {"batch_size": [2.0]},
            {"learning_rate": [True]},
            {"kernel_sizes": [[True]]},
            {"use_film": [1]},
        ):
            with self.subTest(bad_search_space=bad_ss):
                with self.assertRaises(ValidationError):
                    BayesianSearchSpaceConfig(**bad_ss)

    def test_film_die_position_and_hidden_layers_schema(self) -> None:
        """Verify FiLMConfig defaults, validation, and JSON schema exports."""
        film_def = FiLMConfig()
        self.assertTrue(film_def.encode_die_position)
        self.assertEqual(film_def.die_position_scale_mm, 150.0)
        self.assertEqual(film_def.num_hidden_layers, 2)

        sec_film = SecondStageConfig().film
        self.assertFalse(sec_film.encode_die_position)
        self.assertEqual(sec_film.die_position_scale_mm, 150.0)
        self.assertEqual(sec_film.num_hidden_layers, 2)

        loaded = PipelineConfig.from_yaml("config/base/config.yaml")
        self.assertTrue(loaded.film.encode_die_position)
        self.assertFalse(loaded.second_stage.film.encode_die_position)
        self.assertEqual(loaded.film.num_hidden_layers, 2)

        for bad_layers in (0, -1, True, False, 1.5, "2"):
            with self.subTest(num_hidden_layers=bad_layers):
                with self.assertRaises(ValidationError):
                    FiLMConfig(num_hidden_layers=bad_layers)

        for bad_scale in (0.0, -5.0, True, float("nan"), float("inf")):
            with self.subTest(die_position_scale_mm=bad_scale):
                with self.assertRaises(ValidationError):
                    FiLMConfig(die_position_scale_mm=bad_scale)

        for schema_path in (
            Path("config/config.schema.json"),
            Path("config/experiment.schema.json"),
        ):
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            film_props = schema["$defs"]["FiLMConfig"]["properties"]
            for key in (
                "encode_die_position",
                "die_position_scale_mm",
                "num_hidden_layers",
            ):
                self.assertIn(key, film_props)

    def test_committed_json_schemas_match_pipeline_config(self) -> None:
        """Committed JSON schemas must stay exactly synced with PipelineConfig."""
        expected_full = PipelineConfig.model_json_schema()
        expected_exp = strip_required_recursive(expected_full)
        committed_full = json.loads(
            Path("config/config.schema.json").read_text(encoding="utf-8")
        )
        committed_exp = json.loads(
            Path("config/experiment.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual(committed_full, expected_full)
        self.assertEqual(committed_exp, expected_exp)

    def test_global_default_source_tool_matches_base_yaml(self) -> None:
        """GlobalConfig default source_tool must match config/base/config.yaml."""
        base_raw = yaml.safe_load(
            Path("config/base/config.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(
            GlobalConfig().source_tool, base_raw["global"]["source_tool"]
        )

    def test_load_model_yaml_extends_and_errors(self) -> None:
        """load_model_yaml resolves extends and rejects missing/cyclic parents."""
        resolved = load_model_yaml("config/base/resnet_1homo.yaml")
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
            abs_parent = Path("config/base/resnet.yaml").resolve()
            abs_child.write_text(f"extends: '{abs_parent}'\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be relative"):
                load_model_yaml(abs_child)

            esc_child = tmp / "esc.yaml"
            esc_child.write_text("extends: ../outside.yaml\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_model_yaml(esc_child)

    def test_strict_data_gen_and_splitting_edge_cases(self) -> None:
        """Reject boolean/float tool counts, bool ratios, and bad direct IDs."""
        with self.assertRaises(ValidationError):
            DataGenerationConfig(
                materials={"M": {"regions": ["Ti2p"]}},
                recipes={"R": {"Ti2p": [450.0, 470.0]}},
                material_recipes={"M": {"R": {"K4": True, "J5": 2.0}}},
            )
        with self.assertRaises(ValidationError):
            SplittingConfig(train_ratio=True, val_ratio=0.0, test_ratio=0.0)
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

    def test_plot_toggles_config_validation(self) -> None:
        """PlotTogglesConfig rejects typos/bad modes and allows save_only."""
        with self.assertRaises(ValidationError):
            PlotTogglesConfig(train_history=True)  # typo
        with self.assertRaises(ValidationError):
            PlotTogglesConfig(training_history="yes")
        with self.assertRaises(ValidationError):
            VisualizationConfig(show_plots="always")
        vis = VisualizationConfig(
            show_plots="save_only",
            plots=PlotTogglesConfig(denoise_comparison="save_only"),
        )
        self.assertEqual(vis.show_plots, "save_only")
        self.assertEqual(vis.plots.denoise_comparison, "save_only")


if __name__ == "__main__":
    unittest.main()
