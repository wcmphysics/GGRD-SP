"""Unit tests for utility.config_loader module."""

import tempfile
import unittest
from pathlib import Path

from utility.config_loader import (
    load_config,
    load_yaml,
    resolve_pipeline_config,
)


class TestConfigLoader(unittest.TestCase):
    """Test suite for YAML loading and configuration resolution."""

    def test_load_yaml_missing_file_raises(self) -> None:
        """Verify FileNotFoundError is raised when file does not exist."""
        with self.assertRaises(FileNotFoundError):
            load_yaml("nonexistent_path/fake_config.yaml")

    def test_load_yaml_invalid_content_raises(self) -> None:
        """Verify ValueError is raised when file content is not a mapping."""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("- item1\n- item2\n")
            temp_path = f.name
        try:
            with self.assertRaises(ValueError) as ctx:
                load_yaml(temp_path)
            self.assertIn("must parse to a dictionary", str(ctx.exception))
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_yaml_corrupt_syntax_raises(self) -> None:
        """Verify ValueError is raised on corrupt YAML syntax."""
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("key: [unclosed list\n")
            temp_path = f.name
        try:
            with self.assertRaises(ValueError) as ctx:
                load_yaml(temp_path)
            self.assertIn("Failed to parse YAML", str(ctx.exception))
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_config_pipeline(self) -> None:
        """Verify config.yaml loads with all required stages."""
        cfg = load_config("config/config.yaml")
        required_stages = [
            "global",
            "data_generation",
            "pairing",
            "normalization",
            "standardization",
            "splitting",
            "gp_flux",
            "dataset",
            "cost",
            "noise_analysis",
            "denoise",
            "noise_plot",
            "film",
            "bayesian_opt",
            "training",
            "prediction",
            "metrics_report",
        ]
        for stage in required_stages:
            self.assertIn(stage, cfg, f"Stage '{stage}' missing from default config.")

        # Verify resolve_pipeline_config resolution inside load_config
        self.assertEqual(cfg["pairing"]["source_tool"], cfg["global"]["source_tool"])
        self.assertEqual(
            cfg["standardization"]["source_tool"], cfg["global"]["source_tool"]
        )
        self.assertFalse(cfg["standardization"]["enabled"])
        self.assertIs(cfg["training"]["film_config"], cfg["film"])
        self.assertIs(cfg["prediction"]["film_config"], cfg["film"])

    def test_resolve_pipeline_config_propagation_and_overrides(self) -> None:
        """Verify global defaults propagate and explicit overrides persist."""
        raw_cfg = {
            "global": {
                "source_tool": "ToolA",
                "target_tool": "ToolB",
                "model_type": "residual_unet",
                "use_sliding_window": True,
                "use_film": True,
                "unified_model": False,
                "example_region": "Ti2p",
                "sample_measurement_id": "Meas_01",
            },
            "data_generation": {
                "materials": {"TiAlC": {"regions": ["Ti2p", "O1s"]}},
                "recipes": {
                    "RCP_A": {"Ti2p": [452.0, 470.0], "O1s": [526.0, 536.0]}
                },
                "material_recipes": {"TiAlC": {"RCP_A": {"ToolA": 2, "ToolB": 2}}},
            },
            "dataset": {
                "source_tool": "CustomTool",  # Explicit override
            },
            "bayesian_opt": {
                "learning_rate_bounds": [1e-4, 1e-2],
                "l2_bounds": [1e-6, 1e-3],
            },
        }
        resolved = resolve_pipeline_config(raw_cfg)

        # Overridden tool persists in dataset
        self.assertEqual(resolved["dataset"]["source_tool"], "CustomTool")
        # Global propagates to pairing
        self.assertEqual(resolved["pairing"]["source_tool"], "ToolA")
        self.assertEqual(resolved["pairing"]["target_tool"], "ToolB")
        # Global sliding window propagates to dataset
        self.assertTrue(resolved["dataset"]["use_sliding_window"])
        # Metrics report defaults to canonical names
        self.assertIn("peak_error_percentage", resolved["metrics_report"]["metrics"])
        self.assertIn(
            "chebyshev_error_peak_normalized_percentage",
            resolved["metrics_report"]["metrics"],
        )
        self.assertNotIn("peak_err%", resolved["metrics_report"]["metrics"])
        # Training and prediction share film_config reference
        self.assertIs(resolved["training"]["film_config"], resolved["film"])
        self.assertIs(resolved["prediction"]["film_config"], resolved["film"])
        # Modifying film modifies training film_config
        resolved["film"]["test_mutability"] = 123
        self.assertEqual(
            resolved["training"]["film_config"]["test_mutability"], 123
        )
        # Bayesian opt bounds converted to tuples
        self.assertIsInstance(
            resolved["bayesian_opt"]["learning_rate_bounds"], tuple
        )
        self.assertIsInstance(
            resolved["bayesian_opt"]["l2_bounds"], tuple
        )

    def test_quantification_settings_reach_metrics_report(self) -> None:
        """Forward nondefault quantification settings and preserve overrides."""
        raw = load_yaml("config/config.yaml")
        raw["global"]["material"] = "PMG"
        raw["quantification"].update({
            "default_endpoint_strategy": "direct",
            "default_endpoint_average_ev": 0.5,
            "max_iter": 7,
            "tol": 0.02,
            "region_endpoint_config": {
                "Ti2p": {"strategy": "direct", "energy_endpoints": [450, 470]},
            },
        })
        resolved = resolve_pipeline_config(raw)
        self.assertEqual(
            resolved["metrics_report"]["quantification_config"],
            resolved["quantification"],
        )

        raw.setdefault("metrics_report", {})["quantification_config"] = {"tol": 0.03}
        resolved = resolve_pipeline_config(raw)
        self.assertEqual(
            resolved["metrics_report"]["quantification_config"]["tol"], 0.03
        )
        self.assertEqual(resolved["quantification"]["tol"], 0.02)

    def test_single_source_of_truth_propagation(self) -> None:
        """Verify global.use_film, global.material, and cost.l2_weight."""
        raw = load_yaml("config/config.yaml")
        raw["global"]["use_film"] = True
        raw["global"]["apply_denoise"] = True
        raw["global"]["material"] = "PMG"
        raw["cost"]["l2_weight"] = 5e-5
        resolved = resolve_pipeline_config(raw)

        self.assertTrue(resolved["film"]["use_film"])
        self.assertTrue(resolved["training"]["use_film"])
        self.assertTrue(resolved["denoise"]["apply_denoise"])
        self.assertEqual(resolved["denoise"]["material"], "PMG")
        self.assertEqual(resolved["pairing"]["material"], "PMG")
        self.assertEqual(resolved["quantification"]["material"], "PMG")
        self.assertEqual(resolved["training"]["train_config"]["l2_weight"], 5e-5)

    def test_load_config_propagates_nondefault_global_to_pairing(self) -> None:
        """Verify load_config propagates global tools/material to pairing."""
        import tempfile
        import yaml

        raw = load_yaml("config/config.yaml")
        raw["global"]["source_tool"] = "K1"
        raw["global"]["target_tool"] = "K4"
        raw["global"]["material"] = "HfO2"
        raw.setdefault("pairing", {}).pop("source_tool", None)
        raw["pairing"].pop("target_tool", None)
        raw["pairing"].pop("material", None)

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "config.yaml"
            with open(cfg_path, "w", encoding="utf-8") as fh:
                yaml.safe_dump(raw, fh)
            resolved = load_config(cfg_path)

        self.assertEqual(resolved["pairing"]["source_tool"], "K1")
        self.assertEqual(resolved["pairing"]["target_tool"], "K4")
        self.assertEqual(resolved["pairing"]["material"], "HfO2")


if __name__ == "__main__":
    unittest.main()
