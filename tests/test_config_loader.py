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
        self.assertTrue(cfg["standardization"]["enabled"])
        self.assertEqual(cfg["training"]["film_config"], cfg["film"])
        self.assertEqual(cfg["prediction"]["film_config"], cfg["film"])
        self.assertIsNot(cfg["training"]["film_config"], cfg["film"])
        self.assertIsNot(cfg["prediction"]["film_config"], cfg["film"])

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
        # Training and prediction receive isolated deep copies of film_config
        self.assertEqual(resolved["training"]["film_config"], resolved["film"])
        self.assertEqual(resolved["prediction"]["film_config"], resolved["film"])
        self.assertIsNot(resolved["training"]["film_config"], resolved["film"])
        self.assertIsNot(resolved["prediction"]["film_config"], resolved["film"])
        # Modifying film does not mutate training film_config
        resolved["film"]["test_mutability"] = 123
        self.assertNotIn("test_mutability", resolved["training"]["film_config"])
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

    def test_bayesian_opt_unknown_model_type_raises(self) -> None:
        """Verify unknown model_type raises instead of silently falling back."""
        from models.bo_search_space import resolve_active_search_keys

        with self.assertRaises(ValueError):
            resolve_active_search_keys("nonexistent_arch", False)

    def test_plot_toggles_single_source_and_validation(self) -> None:
        """PlotTogglesConfig rejects typos/invalid modes and drives denoise_comparison."""
        from unittest.mock import patch
        import numpy as np
        import pandas as pd
        from pydantic import ValidationError
        from schemas.reporting import PlotTogglesConfig, VisualizationConfig
        from utility.bundle import SpectralDataBundle
        from utility.contracts import VisualizationInputs
        from visualization.dispatcher import (
            DEFAULT_PLOT_TOGGLES,
            dispatch_visualizations,
        )

        # Unknown toggle key and invalid mode string must fail validation.
        with self.assertRaises(ValidationError):
            PlotTogglesConfig(train_history=True)  # typo
        with self.assertRaises(ValidationError):
            PlotTogglesConfig(training_history="yes")
        with self.assertRaises(ValidationError):
            VisualizationConfig(show_plots="always")

        # Valid 'save_only' mode accepted both globally and per plot.
        vis = VisualizationConfig(
            show_plots="save_only",
            plots=PlotTogglesConfig(denoise_comparison="save_only"),
        )
        self.assertEqual(vis.show_plots, "save_only")
        self.assertEqual(vis.plots.denoise_comparison, "save_only")

        df_meta = pd.DataFrame(
            [{"measurement_id": "M1", "die": 0, "region": "Ti2p", "spectrum_index": 0}]
        )
        data = VisualizationInputs(
            data_original=SpectralDataBundle(
                np.ones((1, 10)),
                np.linspace(450, 460, 10).reshape(1, 10),
                df_meta,
            )
        )
        plots = {k: False for k in DEFAULT_PLOT_TOGGLES}
        plots["denoise_comparison"] = "save_only"
        cfg = {
            "show_plots": True,
            "plots": plots,
            "denoise_comparison_config": {"spectrum": {"die": 0, "region": "Ti2p"}},
        }
        with patch("visualization.dispatcher.plot_denoise_comparison") as mock_plot:
            rendered = dispatch_visualizations(data, config=cfg)
        self.assertEqual(rendered, ["denoise_comparison"])
        mock_plot.assert_called_once()

        # Without visualization.plots.denoise_comparison enabled, it stays off.
        plots["denoise_comparison"] = False
        with patch("visualization.dispatcher.plot_denoise_comparison") as mock_plot:
            rendered = dispatch_visualizations(data, config={**cfg, "plots": plots})
        self.assertEqual(rendered, [])
        mock_plot.assert_not_called()

    def test_second_stage_nested_film_and_quantification_propagation(self) -> None:
        """Stage 9B receives isolated film_config and quantification copies."""
        cfg = load_config("config/pmg_2nd_stage.yaml", validate=True)
        sec = cfg["second_stage"]
        self.assertIn("film_config", sec)
        self.assertIsNot(sec["film_config"], sec["film"])
        self.assertIsNot(sec["film_config"], cfg["film"])
        self.assertIsNot(
            sec["prediction"]["film_config"], sec["film_config"]
        )
        self.assertNotIn("encode_thickness", sec["train_config"])
        self.assertEqual(sec["quantification"], cfg["quantification"])
        self.assertIsNot(sec["quantification"], cfg["quantification"])
        self.assertEqual(
            sec["metrics_report"]["quantification_config"],
            cfg["quantification"],
        )
        self.assertIsNot(
            sec["metrics_report"]["quantification_config"],
            cfg["quantification"],
        )


if __name__ == "__main__":
    unittest.main()
