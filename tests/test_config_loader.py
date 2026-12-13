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
        cfg = load_config("config/base/config.yaml")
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
                "model_type": "unet",
                "use_sliding_window": True,
                "use_film": True,
                "unified_model": False,
                "example_region": "Ti2p",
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
                "search_space": {
                    "learning_rate": [1e-4, 1e-2],
                    "l2_weight": [0.0, 1e-6, 1e-3],
                },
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
        # Search space lists preserved
        self.assertEqual(
            resolved["bayesian_opt"]["search_space"]["learning_rate"],
            [1e-4, 1e-2],
        )
        self.assertEqual(
            resolved["bayesian_opt"]["search_space"]["l2_weight"],
            [0.0, 1e-6, 1e-3],
        )

    def test_quantification_settings_reach_metrics_report(self) -> None:
        """Forward nondefault quantification settings and preserve overrides."""
        raw = load_yaml("config/base/config.yaml")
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
        """Verify train_config.use_film, global.material, and cost.l2_weight."""
        raw = load_yaml("config/base/config.yaml")
        raw["training"] = {"train_config": {"use_film": True}}
        raw["global"]["apply_denoise"] = True
        raw["global"]["material"] = "PMG"
        raw["cost"]["l2_weight"] = 5e-5
        resolved = resolve_pipeline_config(raw)

        self.assertTrue(resolved["film"]["use_film"])
        self.assertTrue(resolved["training"]["use_film"])
        self.assertFalse(resolved["training"]["use_energy_input_channels"])
        self.assertFalse(
            resolved["training"]["train_config"]["use_energy_input_channels"]
        )
        self.assertTrue(resolved["denoise"]["apply_denoise"])

        raw["global"]["use_energy_input_channels"] = True
        resolved_energy = resolve_pipeline_config(raw)
        self.assertTrue(resolved_energy["training"]["use_energy_input_channels"])
        self.assertTrue(
            resolved_energy["training"]["train_config"][
                "use_energy_input_channels"
            ]
        )

        raw_bad = load_yaml("config/base/config.yaml")
        raw_bad["global"]["model_type"] = "tcn"
        raw_bad["global"]["use_energy_input_channels"] = True
        with self.assertRaisesRegex(ValueError, "use_energy_input_channels=True"):
            resolve_pipeline_config(raw_bad)
        self.assertEqual(resolved["denoise"]["material"], "PMG")
        self.assertEqual(resolved["pairing"]["material"], "PMG")
        self.assertEqual(resolved["quantification"]["material"], "PMG")
        self.assertEqual(resolved["training"]["train_config"]["l2_weight"], 5e-5)

    def test_load_config_propagates_nondefault_global_to_pairing(self) -> None:
        """Verify load_config propagates global tools/material to pairing."""
        import tempfile
        import yaml

        raw = load_yaml("config/base/config.yaml")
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
        self.assertEqual(resolved["quantification"]["material"], "HfO2")
        self.assertEqual(
            resolved["metrics_report"]["quantification_config"]["material"],
            "HfO2",
        )
        self.assertEqual(
            resolved["denoise"]["quantification"]["material"], "HfO2"
        )
        self.assertNotIn("sample_measurement_id", resolved["global"])
        self.assertNotIn("sample_measurement_id", resolved["visualization"])
        self.assertNotIn("measurement_id", resolved["noise_plot"]["example"])

    def test_denoise_method_snr_and_confidence_not_overwritten(self) -> None:
        """Verify per-method snr_definition/confidence_z survive resolution."""
        from denoise.orchestration import (
            _resolve_denoise_config,
            _resolve_region_denoise_spec,
        )

        cfg = _resolve_denoise_config(
            {
                "method": "savgol",
                "savgol": {
                    "window_length": 11,
                    "polynomial_order": 3,
                    "snr_definition": "std",
                    "confidence_z": 2.58,
                },
            }
        )
        _, method_cfg = _resolve_region_denoise_spec("Ti2p", cfg)
        self.assertEqual(method_cfg["snr_definition"], "std")
        self.assertAlmostEqual(method_cfg["confidence_z"], 2.58)

    def test_bayesian_opt_unknown_model_type_raises(self) -> None:
        """Verify unknown model_type raises instead of silently falling back."""
        from models.bo_search_space import resolve_active_search_keys

        with self.assertRaises(ValueError):
            resolve_active_search_keys("nonexistent_arch", False)

    def test_dispatcher_denoise_comparison_enabled_not_shadowed(self) -> None:
        """Verify denoise_comparison.enabled triggers when plots omits key."""
        from unittest.mock import patch
        import numpy as np
        import pandas as pd
        from visualization.dispatcher import dispatch_visualizations

        df_meta = pd.DataFrame(
            [{"measurement_id": "M1", "die": 0, "region": "Ti2p", "spectrum_index": 0}]
        )
        data = {
            "df_meta": df_meta,
            "ary_intensity": np.ones((1, 10)),
            "ary_energy": np.linspace(450, 460, 10).reshape(1, 10),
        }
        disabled_keys = (
            "pairing_timeline",
            "spectral_noise_analysis",
            "gp_hyperparameter_convergence",
            "training_history",
            "prediction_comparison",
            "regional_spectrum_distribution",
            "split_spectrum_distribution",
            "atomic_percentage_distributions",
            "atomic_percentage_mae",
            "sliding_window_slices",
            "denoise_spectrum_comparison",
            "denoise_atomic_percentage_mae",
        )
        cfg = {
            "show_plots": True,
            "plots": {k: False for k in disabled_keys},
            "denoise_comparison_config": {"enabled": True},
        }
        with patch("visualization.dispatcher.plot_denoise_comparison") as mock_plot:
            rendered = dispatch_visualizations(data, config=cfg)
        self.assertIn("denoise_comparison", rendered)
        mock_plot.assert_called_once()


if __name__ == "__main__":
    unittest.main()
