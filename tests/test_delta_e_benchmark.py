"""Unit and integration tests for the cross-region delta-E benchmark."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from utility.config_io import load_yaml
from benchmarks.delta_e_benchmark import (
    DEFAULT_MODEL_SPECS,
    DEFAULT_REGION_ORDER,
    ENERGY_INPUT_MODEL_SPECS,
    UNIFIED_VS_REGIONAL_MODEL_SPECS,
    _assemble_model_metric_rows,
    _compute_tool_shift_ev,
    _extract_training_summary,
    _filter_model_specs,
    build_benchmark_model_config,
    build_ratio_recipe_bounds,
    format_benchmark_markdown_report,
    get_default_delta_e_benchmark_config,
    run_delta_e_benchmark,
)
from utility.pseudo_measurement import generate_pseudo_measurements
from benchmarks.plot_delta_e_benchmark import (
    _style_for_model,
    plot_film_ablation_heatmap,
    plot_metric_vs_delta_e_ratio,
    plot_per_region_error_vs_delta_e,
)


def _load_tin_rcp() -> dict[str, list[float]]:
    """Load original TiN_RCP regional energy bounds from base config."""
    base_dg = load_yaml(Path("config/base/data_generation.yaml"))
    return dict(base_dg["data_generation"]["recipes"]["TiN_RCP"])


class TestBuildRatioRecipeBounds(unittest.TestCase):
    """Tests for log-spaced regional binding-energy grid construction."""

    def setUp(self) -> None:
        """Load baseline TiN_RCP bounds for each grid test."""
        self.base_recipe = _load_tin_rcp()

    def test_ratio_one_uniform_delta_e(self) -> None:
        """Ratio 1.0 yields identical 40 eV span and 0.10 eV step."""
        bounds, delta_es = build_ratio_recipe_bounds(
            self.base_recipe,
            {
                "region_order": list(DEFAULT_REGION_ORDER),
                "ratio": 1.0,
                "n_points": 401,
                "max_span_ev": 40.0,
            },
        )
        for region in DEFAULT_REGION_ORDER:
            orig_mid = 0.5 * sum(self.base_recipe[region])
            e_min, e_max = bounds[region]
            self.assertAlmostEqual(e_max - e_min, 40.0, places=9)
            self.assertAlmostEqual(0.5 * (e_min + e_max), orig_mid, places=9)
            self.assertAlmostEqual(delta_es[region], 0.10, places=9)

    def test_nonzero_ratios_exact_spread_and_no_clipping(self) -> None:
        """Ratios 1.5..4.0 hit exact spread without clipping original spans."""
        for ratio in (1.5, 2.0, 3.0, 4.0):
            with self.subTest(ratio=ratio):
                bounds, delta_es = build_ratio_recipe_bounds(
                    self.base_recipe,
                    {
                        "region_order": list(DEFAULT_REGION_ORDER),
                        "ratio": ratio,
                        "n_points": 401,
                        "max_span_ev": 40.0,
                    },
                )
                vals = [delta_es[r] for r in DEFAULT_REGION_ORDER]
                self.assertAlmostEqual(max(vals), 0.10, places=9)
                self.assertAlmostEqual(max(vals) / min(vals), ratio, places=9)
                self.assertEqual(vals, sorted(vals))
                for region in DEFAULT_REGION_ORDER:
                    orig_lo, orig_hi = self.base_recipe[region]
                    lo, hi = bounds[region]
                    self.assertGreater(lo, 0.0)
                    self.assertAlmostEqual(
                        0.5 * (lo + hi), 0.5 * (orig_lo + orig_hi), places=9
                    )
                    self.assertGreaterEqual(hi - lo + 1e-9, orig_hi - orig_lo)

    def test_validation_errors(self) -> None:
        """Invalid ratio, n_points, max_span_ev, or region_order raise."""
        base_cfg = {
            "region_order": list(DEFAULT_REGION_ORDER),
            "ratio": 2.0,
            "n_points": 401,
            "max_span_ev": 40.0,
        }
        invalid_cases = [
            {**base_cfg, "ratio": 0.5},
            {**base_cfg, "n_points": 2},
            {**base_cfg, "n_points": True},
            {**base_cfg, "max_span_ev": 0.0},
            {**base_cfg, "region_order": ["Si2p", "Cl2p"]},
            {**base_cfg, "region_order": ["Si2p", "Si2p", "O1s", "N1s", "Ti2p"]},
        ]
        for bad_cfg in invalid_cases:
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(ValueError):
                    build_ratio_recipe_bounds(self.base_recipe, bad_cfg)


    def test_negative_lower_bound_rejected(self) -> None:
        """Span exceeding 2x region midpoint raises ValueError."""
        low_be_recipe = {"Hf4f": [13.0, 23.0]}
        with self.assertRaises(ValueError):
            build_ratio_recipe_bounds(
                low_be_recipe,
                {
                    "region_order": ["Hf4f"],
                    "ratio": 1.0,
                    "n_points": 401,
                    "max_span_ev": 40.0,
                },
            )


class TestBuildBenchmarkModelConfig(unittest.TestCase):
    """Tests for schema-validated per-model config generation."""

    def setUp(self) -> None:
        """Prepare default benchmark config and ratio-4.0 bounds."""
        self.bench_cfg = get_default_delta_e_benchmark_config()
        self.recipe_bounds, _ = build_ratio_recipe_bounds(
            _load_tin_rcp(),
            {
                "region_order": self.bench_cfg["region_order"],
                "ratio": 4.0,
                "n_points": self.bench_cfg["n_points"],
                "max_span_ev": self.bench_cfg["max_span_ev"],
            },
        )

    def test_all_13_model_specs_validate_with_matched_rf(self) -> None:
        """All 13 specs validate and apply matched receptive-field settings."""
        self.assertEqual(len(DEFAULT_MODEL_SPECS), 13)
        expected_kernels = {
            "resnet": 29,
            "resnet_1homo": 29,
            "unet": 3,
            "unet_1homo": 3,
            "aspp": 5,
            "aspp_1homo": 5,
        }
        for spec in DEFAULT_MODEL_SPECS:
            with self.subTest(label=spec["label"]):
                cfg = build_benchmark_model_config(
                    spec, self.recipe_bounds, self.bench_cfg
                )
                m_type = spec["model_type"]
                self.assertEqual(cfg["global"]["model_type"], m_type)
                self.assertTrue(cfg["global"]["unified_model"])
                self.assertFalse(cfg["global"]["use_sliding_window"])
                self.assertFalse(cfg["bayesian_opt"]["use_bayesian_opt"])
                self.assertEqual(cfg["data_generation"]["n_points"], 401)
                train_cfg = cfg["training"]["train_config"]
                self.assertEqual(train_cfg["use_film"], spec["use_film"])
                if m_type in expected_kernels:
                    self.assertEqual(
                        train_cfg["kernel_size"], expected_kernels[m_type]
                    )
                if m_type.endswith("_1homo"):
                    self.assertFalse(cfg["film"]["encode_flux"])
                    self.assertFalse(cfg["film"]["encode_relative_intensity"])
                    self.assertFalse(train_cfg["use_batch_norm"])

    def test_energy_input_preset_validation(self) -> None:
        """All 4 energy-input preset specs validate and honor capabilities."""
        self.assertEqual(len(ENERGY_INPUT_MODEL_SPECS), 4)
        for spec in ENERGY_INPUT_MODEL_SPECS:
            with self.subTest(label=spec["label"]):
                cfg = build_benchmark_model_config(
                    spec, self.recipe_bounds, self.bench_cfg
                )
                expected_e = bool(spec["use_energy_input_channels"])
                self.assertEqual(
                    cfg["global"]["use_energy_input_channels"], expected_e
                )
                self.assertEqual(
                    cfg["training"]["train_config"]["use_energy_input_channels"],
                    expected_e,
                )

    def test_unified_vs_regional_preset_validation(self) -> None:
        """All 4 unified-vs-regional preset specs validate and propagate flags."""
        self.assertEqual(len(UNIFIED_VS_REGIONAL_MODEL_SPECS), 4)
        for spec in UNIFIED_VS_REGIONAL_MODEL_SPECS:
            with self.subTest(label=spec["label"]):
                cfg = build_benchmark_model_config(
                    spec, self.recipe_bounds, self.bench_cfg
                )
                expected_u = bool(spec["unified_model"])
                expected_e = bool(spec["use_energy_input_channels"])
                self.assertEqual(cfg["global"]["unified_model"], expected_u)
                self.assertEqual(cfg["dataset"]["unified_model"], expected_u)
                self.assertEqual(cfg["training"]["unified_model"], expected_u)
                self.assertEqual(
                    cfg["global"]["use_energy_input_channels"], expected_e
                )
                self.assertEqual(
                    cfg["training"]["train_config"]["use_film"],
                    bool(spec["use_film"]),
                )

    def test_extract_training_summary_unified_and_regional(self) -> None:
        """Summary extractor handles both unified ('all') and regional runs."""
        from utility.contracts import TrainingResult

        ep_u, loss_u = _extract_training_summary(
            TrainingResult(
                models={},
                val_evaluation={"all": 0.5},
                histories={"all": {"val_loss": [1.0, 0.5]}},
                bayesian_opt_results={},
                unified=True,
                model_type="resnet",
            )
        )
        self.assertEqual(ep_u, 2)
        self.assertAlmostEqual(loss_u, 0.5)
        ep_r, loss_r = _extract_training_summary(
            TrainingResult(
                models={},
                val_evaluation={"Si2p": 0.2, "Ti2p": 0.6},
                histories={
                    "Si2p": {"val_loss": [1.0, 0.4, 0.2]},
                    "Ti2p": {"val_loss": [1.0]},
                },
                bayesian_opt_results={},
                unified=False,
                model_type="resnet",
            )
        )
        self.assertEqual(ep_r, 2)
        self.assertAlmostEqual(loss_r, 0.4)

    def test_energy_input_rejected_for_1homo_models(self) -> None:
        """resnet_1homo and 1homo reject use_energy_input_channels=True."""
        for model_type, use_film in (("resnet_1homo", True), ("1homo", False)):
            with self.subTest(model_type=model_type):
                with self.assertRaises(ValueError):
                    build_benchmark_model_config(
                        {
                            "model_type": model_type,
                            "use_film": use_film,
                            "use_energy_input_channels": True,
                            "label": f"{model_type}_bad",
                        },
                        self.recipe_bounds,
                        self.bench_cfg,
                    )

    def test_filter_model_specs_rejects_unknown(self) -> None:
        """Unknown or partially invalid --models names raise ValueError."""
        with self.assertRaises(ValueError):
            _filter_model_specs(DEFAULT_MODEL_SPECS, ["nonexistent_model"])
        with self.assertRaises(ValueError):
            _filter_model_specs(DEFAULT_MODEL_SPECS, ["1homo", "typo_model"])

    def test_overlay_cannot_override_forced_global_flags(self) -> None:
        """Benchmark keeps unified/non-SW/non-denoise flags over overlays."""
        # Write an overlay attempting to override benchmark-invariant flags.
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_yaml = Path(tmpdir) / "override.yaml"
            overlay = {
                "global": {
                    "model_type": "unet",
                    "unified_model": False,
                    "use_sliding_window": True,
                    "apply_denoise": True,
                },
                "data_generation": {
                    "material_recipes": {
                        "PMG": {"TiN_RCP": {"K4": 4, "J5": 4}},
                        "PMG_E": {"TiN_RCP": {"K4": 2, "J5": 2}},
                    }
                },
                "splitting": {
                    "method": "material",
                    "material_splits": {
                        "PMG": {"train": 0.5, "val": 0.5},
                        "PMG_E": {"test": 1.0},
                    },
                },
            }
            exp_yaml.write_text(
                yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8"
            )

            # Verify forced flags and map-section replacement both hold.
            cfg = build_benchmark_model_config(
                {"model_type": "resnet", "use_film": False, "label": "resnet"},
                self.recipe_bounds,
                {**self.bench_cfg, "experiment_path": str(exp_yaml)},
            )
            self.assertEqual(cfg["global"]["model_type"], "resnet")
            self.assertTrue(cfg["global"]["unified_model"])
            self.assertFalse(cfg["global"]["use_sliding_window"])
            self.assertFalse(cfg["global"]["apply_denoise"])
            self.assertEqual(
                cfg["splitting"]["material_splits"]["PMG"],
                {"train": 0.5, "val": 0.5, "test": 0.0},
            )
            self.assertEqual(
                cfg["splitting"]["material_splits"]["PMG_E"],
                {"train": 0.0, "val": 0.0, "test": 1.0},
            )

    def test_compute_tool_shift_rejects_missing_tool(self) -> None:
        """Missing tool_offsets entry raises KeyError rather than defaulting."""
        with self.assertRaises(KeyError):
            _compute_tool_shift_ev(
                {"tool_offsets": {"K4": {"shift_ev": 1.1}}},
                {"source_tool": "K4", "target_tool": "J5"},
            )


class TestEmptyAndEdgeCases(unittest.TestCase):
    """Tests for empty DataFrames, NaNs, and invalid config handling."""

    def test_empty_aggregation_and_markdown_report(self) -> None:
        """Empty inputs produce empty rows and valid Markdown without crash."""
        cfg = get_default_delta_e_benchmark_config()
        reg_rows, ov_rows = _assemble_model_metric_rows(
            pd.DataFrame(),
            pd.DataFrame(),
            {"ratio": 1.0, "region_delta_e": {}, "recipe_bounds": {}, "shift_ev": 0.9},
            {"model_label": "1homo"},
            list(DEFAULT_REGION_ORDER),
        )
        self.assertEqual(reg_rows, [])
        self.assertEqual(ov_rows, [])
        report = format_benchmark_markdown_report(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), cfg
        )
        self.assertIn("No grid-schedule rows available.", report)
        self.assertIn("No test-split rows available.", report)

    def test_invalid_benchmark_config_creates_no_run_dir(self) -> None:
        """Duplicate ratios or invalid epochs fail before creating run dir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "runs"
            for bad_override in (
                {"ratios": [1.0, 1.0]},
                {"ratios": [0.5]},
                {"epochs_override": 0},
                {"epochs_override": True},
            ):
                with self.subTest(bad_override=bad_override):
                    with self.assertRaises(ValueError):
                        run_delta_e_benchmark(
                            {**bad_override, "output_directory": str(out_dir)}
                        )
            self.assertFalse(out_dir.exists())

    def test_plot_empty_and_nan_edge_cases(self) -> None:
        """Plots handle empty frames, missing columns, and NaN heatmaps."""
        # Empty DataFrames should render cleanly for all three plot functions.
        for fn in (
            plot_metric_vs_delta_e_ratio,
            plot_per_region_error_vs_delta_e,
            plot_film_ablation_heatmap,
        ):
            fig = fn(pd.DataFrame())
            plt.close(fig)

        # Missing MSE column and all-NaN heatmap values must not crash.
        df_no_mse = pd.DataFrame(
            [
                {
                    "split": "test",
                    "model_label": "1homo",
                    "model_type": "1homo",
                    "use_film": False,
                    "delta_e_ratio": 1.0,
                    "peak_error_percentage": 2.0,
                    "chebyshev_error_peak_normalized_percentage": float("nan"),
                    "atomic_percentage_mae": float("nan"),
                }
            ]
        )
        fig_m = plot_metric_vs_delta_e_ratio(df_no_mse)
        self.assertGreater(len(fig_m.legends), 0)
        plt.close(fig_m)

        fig_h = plot_film_ablation_heatmap(df_no_mse)
        plt.close(fig_h)

        # Non-finite delta_e_ratio values should produce an empty-state figure.
        df_nan_ratio = pd.DataFrame(
            [
                {
                    "split": "test",
                    "delta_e_ratio": float("nan"),
                    "region": "Si2p",
                    "model_label": "1homo",
                }
            ]
        )
        fig_r = plot_per_region_error_vs_delta_e(df_nan_ratio)
        plt.close(fig_r)

    def test_plot_distinguishes_energy_input_style(self) -> None:
        """Energy-input-on style differs from energy-input-off for resnet."""
        style_off = _style_for_model("resnet", True, False)
        style_on = _style_for_model("resnet", True, True)
        self.assertNotEqual(style_off["color"], style_on["color"])
        self.assertNotEqual(style_off["marker"], style_on["marker"])
        df_e = pd.DataFrame(
            [
                {
                    "split": "test",
                    "model_label": "resnet_film_on_energy_off",
                    "model_type": "resnet",
                    "use_film": True,
                    "use_energy_input_channels": False,
                    "delta_e_ratio": 1.0,
                    "region": "Si2p",
                    "delta_e_ev": 0.1,
                    "MSE_normalized_by_target": 0.0003,
                    "peak_error_percentage": 1.5,
                    "chebyshev_error_peak_normalized_percentage": 6.0,
                    "atomic_percentage_mae": 0.8,
                },
                {
                    "split": "test",
                    "model_label": "resnet_film_on_energy_on",
                    "model_type": "resnet",
                    "use_film": True,
                    "use_energy_input_channels": True,
                    "delta_e_ratio": 1.0,
                    "region": "Si2p",
                    "delta_e_ev": 0.1,
                    "MSE_normalized_by_target": 0.0002,
                    "peak_error_percentage": 1.2,
                    "chebyshev_error_peak_normalized_percentage": 5.5,
                    "atomic_percentage_mae": 0.7,
                },
            ]
        )
        fig_m = plot_metric_vs_delta_e_ratio(df_e)
        plt.close(fig_m)
        fig_r = plot_per_region_error_vs_delta_e(df_e)
        plt.close(fig_r)
        style_reg = _style_for_model("resnet", True, True, False)
        self.assertNotEqual(style_reg["color"], style_on["color"])
        self.assertNotEqual(style_reg["marker"], style_on["marker"])


class TestRunDeltaEBenchmarkIntegration(unittest.TestCase):
    """End-to-end integration test with minimal synthetic counts."""

    def test_minimal_benchmark_and_artifacts(self) -> None:
        """Minimal 2-ratio x 4-model sweep produces CSVs, report, and PNGs."""
        # Build minimal PMG -> PMG_E overlay YAML in a temporary directory.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            exp_yaml = tmp_path / "mini_pmg.yaml"
            mini_exp = {
                "data_generation": {
                    "material_recipes": {
                        "PMG": {"TiN_RCP": {"K4": 4, "J5": 4}},
                        "PMG_E": {"TiN_RCP": {"K4": 2, "J5": 2}},
                    }
                },
                "pairing": {
                    "material_time_threshold_hours": {"PMG": 24.0, "PMG_E": 24.0},
                    "time_threshold_hours": 24.0,
                },
                "splitting": {
                    "method": "material",
                    "material_splits": {
                        "PMG": {"train": 0.5, "val": 0.5},
                        "PMG_E": {"test": 1.0},
                    },
                },
            }
            exp_yaml.write_text(
                yaml.safe_dump(mini_exp, sort_keys=False), encoding="utf-8"
            )

            # Run 2-ratio x 4-model sweep and confirm shared data generation.
            subset_labels = {
                "resnet_film_off",
                "resnet_film_on",
                "resnet_1homo_film_on",
                "1homo",
            }
            subset_specs = [
                s for s in DEFAULT_MODEL_SPECS if s["label"] in subset_labels
            ]
            out_root = tmp_path / "outputs"

            with patch(
                "benchmarks.delta_e_benchmark.utility.generate_pseudo_measurements",
                wraps=generate_pseudo_measurements,
            ) as gen_spy:
                result = run_delta_e_benchmark(
                    {
                        "experiment_path": str(exp_yaml),
                        "ratios": [1.0, 2.0],
                        "n_points": 61,
                        "epochs_override": 2,
                        "model_specs": subset_specs,
                        "output_directory": str(out_root),
                        "generate_plots": True,
                    }
                )
                # Data generation runs once per ratio, not once per model.
                self.assertEqual(gen_spy.call_count, 2)

            # Verify CSV, Markdown, config, log, and PNG artifacts exist.
            run_dir = Path(result["run_dir"])
            for filename in (
                "delta_e_grid_schedule.csv",
                "overall_summary.csv",
                "per_region_metrics.csv",
                "benchmark_summary.md",
                "benchmark_config.yaml",
                "terminal_output.log",
            ):
                artifact = run_dir / filename
                self.assertTrue(artifact.is_file(), f"Missing {filename}")
                self.assertGreater(artifact.stat().st_size, 0)

            self.assertEqual(len(result["plot_paths"]), 3)
            for plot_path in result["plot_paths"]:
                self.assertTrue(Path(plot_path).is_file())
                self.assertGreater(Path(plot_path).stat().st_size, 0)

            # Assert finite metrics and per-region delta-E report contents.
            df_per_region = result["df_per_region"]
            df_overall = result["df_overall"]
            self.assertEqual(len(df_per_region), 2 * 4 * 3 * 5)
            self.assertEqual(len(df_overall), 2 * 4 * 3)
            self.assertTrue(
                np.all(np.isfinite(df_per_region["delta_e_ev"].to_numpy()))
            )
            self.assertTrue(
                np.all(
                    np.isfinite(
                        df_per_region[
                            "chebyshev_error_peak_normalized_percentage"
                        ].to_numpy()
                    )
                )
            )
            self.assertTrue(
                np.all(
                    np.isfinite(
                        df_per_region["atomic_percentage_mae"].to_numpy()
                    )
                )
            )
            report_text = (run_dir / "benchmark_summary.md").read_text(
                encoding="utf-8"
            )
            for region in DEFAULT_REGION_ORDER:
                self.assertIn(region, report_text)
            self.assertIn("0.6667", report_text)
            self.assertIn("0.3333", report_text)

    def test_minimal_regional_resnet_benchmark(self) -> None:
        """Minimal regional (unified_model=False) run succeeds end-to-end."""
        # Build minimal PMG -> PMG_E overlay YAML in a temporary directory.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            exp_yaml = tmp_path / "mini_reg.yaml"
            mini_exp = {
                "data_generation": {
                    "material_recipes": {
                        "PMG": {"TiN_RCP": {"K4": 4, "J5": 4}},
                        "PMG_E": {"TiN_RCP": {"K4": 2, "J5": 2}},
                    }
                },
                "pairing": {
                    "material_time_threshold_hours": {"PMG": 24.0, "PMG_E": 24.0},
                    "time_threshold_hours": 24.0,
                },
                "splitting": {
                    "method": "material",
                    "material_splits": {
                        "PMG": {"train": 0.5, "val": 0.5},
                        "PMG_E": {"test": 1.0},
                    },
                },
            }
            exp_yaml.write_text(
                yaml.safe_dump(mini_exp, sort_keys=False), encoding="utf-8"
            )

            # Run 1-ratio regional resnet with FiLM and energy channels on.
            reg_spec = [
                s
                for s in UNIFIED_VS_REGIONAL_MODEL_SPECS
                if not s["unified_model"]
            ]
            result = run_delta_e_benchmark(
                {
                    "experiment_path": str(exp_yaml),
                    "ratios": [2.0],
                    "n_points": 61,
                    "epochs_override": 2,
                    "model_specs": reg_spec,
                    "output_directory": str(tmp_path / "outputs"),
                    "generate_plots": True,
                }
            )
            df_ov = result["df_overall"]
            self.assertEqual(len(df_ov), 3)
            self.assertTrue((df_ov["epochs_trained"] == 2).all())
            self.assertTrue((~df_ov["unified_model"]).all())
            self.assertTrue(
                np.all(np.isfinite(df_ov["best_val_loss"].to_numpy()))
            )
            self.assertTrue(
                np.all(
                    np.isfinite(
                        df_ov[
                            "chebyshev_error_peak_normalized_percentage"
                        ].to_numpy()
                    )
                )
            )
            self.assertEqual(len(result["plot_paths"]), 3)


if __name__ == "__main__":
    unittest.main()
