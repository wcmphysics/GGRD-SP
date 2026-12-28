"""Pipeline stage immutability, column contract, and plot-independence tests."""

import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import denoise
import diagnostics
import models
import utility
import visualization
from schemas.bundle import SpectralDataBundle
from schemas.contracts import RunContext
from schemas.reporting import PlotMode, PlotTogglesConfig, is_plot_active
from schemas.stage_contracts import freeze_config, validate_stage_transition
from tests.scientific.test_scientific_fitness import make_mini_experiment_config


def _make_fast_contract_config(
    experiment_path: str,
    *,
    second_stage_epochs: int | None = None,
) -> dict[str, Any]:
    """Build an ultra-fast seeded pipeline config for contract verification."""
    cfg = make_mini_experiment_config(
        experiment_path, second_stage_epochs=second_stage_epochs
    )
    cfg["data_generation"]["n_points"] = 16
    cfg["data_generation"]["region_point_variation_ratio"] = 0.25
    cfg["data_generation"]["boundary_fluctuation_ev"] = 1.0
    cfg["data_generation"]["delta_e_ev"] = 0.50
    cfg["data_generation"]["n_die"] = 2
    keep_regions = ["Ti2p", "Cl2p"]
    for mat_spec in cfg["data_generation"]["subjects"].values():
        mat_spec["regions"] = list(keep_regions)
    cfg["data_generation"]["recipes"]["TiN_RCP"] = {
        reg: bounds
        for reg, bounds in cfg["data_generation"]["recipes"]["TiN_RCP"].items()
        if reg in keep_regions
    }
    mat_recipes = cfg["data_generation"]["subject_recipes"]
    mat_recipes["PMG_QC"]["TiN_RCP"] = {"K4": 2, "J5": 2}
    if "PMG_E" in mat_recipes:
        mat_recipes["PMG_E"]["TiN_RCP"] = {"K4": 2, "J5": 2}
    else:
        mat_recipes["PMG_E1"]["TiN_RCP"] = {"K4": 2, "J5": 2}
        mat_recipes["PMG_E2"]["TiN_RCP"] = {"K4": 2, "J5": 2}
    cfg["splitting"]["subject_splits"]["PMG_QC"] = {"train": 0.5, "val": 0.5, "test": 0.0}
    cfg["noise_analysis"]["method"] = "savgol"
    cfg["gp_flux"]["kernel"]["die"]["num_dies"] = 2
    cfg["gp_flux"]["training"]["num_iterations"] = 2
    cfg["training"]["train_config"]["epochs"] = 1
    if second_stage_epochs is not None:
        cfg["second_stage"]["splitting"]["subject_splits"]["PMG_E1"] = {
            "train": 1.0, "val": 0.0, "test": 0.0
        }
        cfg["second_stage"]["splitting"]["subject_splits"]["PMG_E2"] = {
            "train": 0.0, "val": 0.5, "test": 0.5
        }
    return cfg


def _assert_bundle_frozen(
    test_case: unittest.TestCase, bundle: SpectralDataBundle, label: str
) -> None:
    """Assert both NumPy arrays on a SpectralDataBundle are read-only."""
    test_case.assertFalse(
        bundle.ary_intensity.flags.writeable,
        msg=f"{label}.ary_intensity must be read-only",
    )
    test_case.assertFalse(
        bundle.ary_energy.flags.writeable,
        msg=f"{label}.ary_energy must be read-only",
    )


def _run_mini_pipeline_with_stage14(
    cfg: dict[str, Any],
    run_dir: Path,
    show_plots: PlotMode,
) -> dict[str, Any]:
    """Run Stages 1-14 into run_dir and return key outputs for comparison."""
    torch.manual_seed(12345)
    np.random.seed(12345)
    frozen = freeze_config(cfg)
    run_ctx = RunContext(
        experiment_name="contract_test",
        experiment_path=Path("experiments/pmg_pmg_e.yaml"),
        run_dir=run_dir,
        run_timestamp="20261226_000000",
        log_path=run_dir / "terminal_output.log",
        resolved_config_path=run_dir / "resolved_config.yaml",
        show_plots=show_plots,
        git_info=freeze_config({"version_label": "test"}),
    )
    s1_plan = utility.run_stage1_recipe_region_metadata(
        frozen["data_generation"]
    )
    s1_fluct = utility.run_stage1_fluctuated_raw_spectra(
        s1_plan, frozen["data_generation"]
    )
    s1_interp = utility.run_stage1_spline_grid_interpolation(
        s1_fluct, frozen["data_generation"]
    )
    s1 = utility.run_stage1_nan_padding(s1_interp)
    s2 = utility.run_stage2_pairing(s1, frozen["pairing"])
    s3 = utility.run_stage3_splitting(
        s2,
        splitting_config=frozen["splitting"],
        second_stage_config=frozen["second_stage"],
        quantification_config=frozen["quantification"],
    )
    s4 = denoise.run_stage4_noise_and_denoise(
        s3.bundle,
        noise_config=frozen["noise_analysis"],
        denoise_config=frozen["denoise"],
        quantification_config=frozen["quantification"],
    )
    s5 = utility.run_stage5_preprocessing(s4.bundle_active, frozen)
    s6 = models.run_stage6_gp_flux(
        s5.bundle_normalized,
        gp_flux_config=frozen["gp_flux"],
        visualization_config=frozen["visualization"],
        show_plots=run_ctx.show_plots,
    )
    s7 = models.run_stage7_datasets(s5.bundle_standardized, frozen["dataset"])
    s8 = models.run_stage8_loss(frozen["cost"])
    s9 = models.run_stage9_training(
        s7,
        s8,
        training_config=frozen["training"],
        bayesian_opt_config=frozen["bayesian_opt"],
        encoding_spec=s5.encoding_spec,
        run_dir=run_dir,
    )
    s10 = models.run_stage10_prediction(
        s9,
        s5,
        s3.split_primary,
        prediction_config=frozen["prediction"],
        quantification_config=frozen["quantification"],
    )
    s11 = models.run_stage11_residual_correction(s5, s10, frozen["second_stage"])
    s12 = utility.run_stage12_evaluation(
        s5.bundle_normalized,
        s10,
        s11,
        metrics_config=frozen["metrics_report"],
        second_stage_config=frozen["second_stage"],
    )
    s13 = utility.run_stage13_quantification(
        s5, s4, s6, s10, s11, s12, config=frozen, run_dir=run_dir
    )
    viz_inputs, dispatch_cfg, plots_cfg, run_ratio, run_overlap = (
        utility.prepare_stage14_utility_payloads(
            config=frozen,
            run_ctx=run_ctx,
            stage3=s3,
            stage4=s4,
            stage5=s5,
            stage6=s6,
            stage9=s9,
            stage10_pred=s10,
            stage11=s11,
            stage12=s12,
            stage13=s13,
            default_plot_toggles=visualization.DEFAULT_PLOT_TOGGLES,
        )
    )
    viz_inputs.diagnostics_result = diagnostics.run_data_diagnostics(
        viz_inputs.data_original,
        dispatch_cfg,
        run_ratio=run_ratio,
        run_overlap=run_overlap,
    )
    denoise.prepare_stage14_denoise_payloads(
        viz_inputs,
        plots_cfg=plots_cfg,
        noise_analysis_config=dispatch_cfg.get("noise_analysis_config"),
        denoise_comparison_config=dispatch_cfg.get("denoise_comparison_config"),
        apply_denoise=bool(frozen["denoise"]["apply_denoise"]),
        die=int(dispatch_cfg["die"]),
        plots_active=is_plot_active(run_ctx.show_plots),
    )
    rendered = visualization.run_stage14_visualization(
        viz_inputs, config=dispatch_cfg
    )
    plt.close("all")
    return {
        "s4": s4,
        "s10": s10,
        "s12": s12,
        "s13": s13,
        "rendered": rendered,
    }


class TestPipelineContracts(unittest.TestCase):
    """Enforce bundle/config immutability, column contracts, and plot purity."""

    def test_stage_input_immutability_and_column_contracts(self) -> None:
        """Every stage leaves input df_meta & frozen config untouched."""
        cfg = _make_fast_contract_config(
            "experiments/pmg_2nd_stage.yaml", second_stage_epochs=1
        )
        cfg["denoise"]["apply_denoise"] = True
        cfg["denoise"]["method"] = "savgol"
        cfg["denoise"]["regions"] = ["Cl2p"]
        cfg["denoise"]["region_configs"] = {}
        frozen = freeze_config(cfg)
        with self.assertRaises(TypeError):
            cast(Any, frozen["global"])["model_type"] = "mutated"

        torch.manual_seed(12345)
        np.random.seed(12345)
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            s1_plan = utility.run_stage1_recipe_region_metadata(
                frozen["data_generation"]
            )
            self.assertTrue(
                all(not arr.flags.writeable for arr in s1_plan.unit_noise_draws)
            )
            s1_plan_snap = s1_plan.df_meta.copy(deep=True)
            s1_fluct = utility.run_stage1_fluctuated_raw_spectra(
                s1_plan, frozen["data_generation"]
            )
            pd.testing.assert_frame_equal(s1_plan.df_meta, s1_plan_snap)
            self.assertTrue(
                all(not arr.flags.writeable for arr in s1_fluct.intensities)
            )
            self.assertTrue(
                all(not arr.flags.writeable for arr in s1_fluct.energies)
            )

            s1_fluct_snap = s1_fluct.df_meta.copy(deep=True)
            s1_interp = utility.run_stage1_spline_grid_interpolation(
                s1_fluct, frozen["data_generation"]
            )
            pd.testing.assert_frame_equal(s1_fluct.df_meta, s1_fluct_snap)
            self.assertTrue(
                all(not arr.flags.writeable for arr in s1_interp.intensities)
            )
            self.assertTrue(
                all(not arr.flags.writeable for arr in s1_interp.energies)
            )

            s1_interp_snap = s1_interp.df_meta.copy(deep=True)
            s1 = utility.run_stage1_nan_padding(s1_interp)
            pd.testing.assert_frame_equal(s1_interp.df_meta, s1_interp_snap)
            _assert_bundle_frozen(self, s1, "s1")
            validate_stage_transition("stage_1_generation", (), s1.df_meta.columns)

            s1_snap = s1.df_meta.copy(deep=True)
            s2 = utility.run_stage2_pairing(s1, frozen["pairing"])
            _assert_bundle_frozen(self, s2, "s2")
            pd.testing.assert_frame_equal(s1.df_meta, s1_snap)

            s2_snap = s2.df_meta.copy(deep=True)
            s3 = utility.run_stage3_splitting(
                s2,
                splitting_config=frozen["splitting"],
                second_stage_config=frozen["second_stage"],
                quantification_config=frozen["quantification"],
            )
            _assert_bundle_frozen(self, s3.bundle, "s3.bundle")
            pd.testing.assert_frame_equal(s2.df_meta, s2_snap)

            s3_snap = s3.bundle.df_meta.copy(deep=True)
            s4 = denoise.run_stage4_noise_and_denoise(
                s3.bundle,
                noise_config=frozen["noise_analysis"],
                denoise_config=frozen["denoise"],
                quantification_config=frozen["quantification"],
            )
            _assert_bundle_frozen(self, s4.bundle_active, "s4.bundle_active")
            pd.testing.assert_frame_equal(s3.bundle.df_meta, s3_snap)
            self.assertIsNotNone(s4.denoise_res)

            s4_snap = s4.bundle_active.df_meta.copy(deep=True)
            s5 = utility.run_stage5_preprocessing(s4.bundle_active, frozen)
            _assert_bundle_frozen(self, s5.bundle_normalized, "s5.normalized")
            _assert_bundle_frozen(self, s5.bundle_standardized, "s5.standardized")
            pd.testing.assert_frame_equal(s4.bundle_active.df_meta, s4_snap)

            s5_norm_snap = s5.bundle_normalized.df_meta.copy(deep=True)
            s5_std_snap = s5.bundle_standardized.df_meta.copy(deep=True)
            s6 = models.run_stage6_gp_flux(
                s5.bundle_normalized,
                gp_flux_config=frozen["gp_flux"],
                visualization_config=frozen["visualization"],
                show_plots=False,
            )
            s7 = models.run_stage7_datasets(s5.bundle_standardized, frozen["dataset"])
            s8 = models.run_stage8_loss(frozen["cost"])
            s9 = models.run_stage9_training(
                s7,
                s8,
                training_config=frozen["training"],
                bayesian_opt_config=frozen["bayesian_opt"],
                encoding_spec=s5.encoding_spec,
                run_dir=run_dir,
            )
            s10 = models.run_stage10_prediction(
                s9,
                s5,
                s3.split_primary,
                prediction_config=frozen["prediction"],
                quantification_config=frozen["quantification"],
            )
            _assert_bundle_frozen(self, s10, "s10")
            pd.testing.assert_frame_equal(s5.bundle_standardized.df_meta, s5_std_snap)

            s10_snap = s10.df_meta.copy(deep=True)
            s11 = models.run_stage11_residual_correction(s5, s10, frozen["second_stage"])
            self.assertTrue(s11.enabled)
            assert s11.bundle_predicted_2nd is not None
            _assert_bundle_frozen(self, s11.bundle_predicted_2nd, "s11.pred_2nd")
            pd.testing.assert_frame_equal(s10.df_meta, s10_snap)
            pd.testing.assert_frame_equal(s5.bundle_normalized.df_meta, s5_norm_snap)

            s12 = utility.run_stage12_evaluation(
                s5.bundle_normalized,
                s10,
                s11,
                metrics_config=frozen["metrics_report"],
                second_stage_config=frozen["second_stage"],
            )
            utility.run_stage13_quantification(
                s5, s4, s6, s10, s11, s12, config=frozen, run_dir=run_dir
            )
            self.assertEqual(frozen, freeze_config(cfg))

    def test_plot_independence_with_disabled_denoise(self) -> None:
        """show_plots='save_only' vs False yields identical scientific outputs."""
        cfg = _make_fast_contract_config("experiments/pmg_pmg_e.yaml")
        cfg["denoise"]["apply_denoise"] = False
        cfg["visualization"]["plots"] = {
            k: False for k in PlotTogglesConfig.model_fields
        }
        cfg["visualization"]["prediction_comparison"]["die"] = 0
        cfg["visualization"]["plots"]["denoise_spectrum_comparison"] = True
        cfg["visualization"]["plots"]["denoise_atomic_percentage_mae"] = "save_only"
        cfg["visualization"]["plots"]["shirley_background"] = "save_only"

        with (
            patch.dict(plt.rcParams, {"figure.dpi": 50, "savefig.dpi": 50}),
            tempfile.TemporaryDirectory() as dir_off,
            tempfile.TemporaryDirectory() as dir_save,
        ):
            out_off = _run_mini_pipeline_with_stage14(
                cfg, Path(dir_off), show_plots=False
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out_save = _run_mini_pipeline_with_stage14(
                    cfg, Path(dir_save), show_plots="save_only"
                )
            warn_messages = [str(w.message) for w in caught]
            self.assertTrue(
                any("apply_denoise is False" in m for m in warn_messages),
                msg=f"Expected raw-vs-denoised UserWarning, got {warn_messages}",
            )
            self.assertIsNone(out_off["s4"].denoise_res)
            self.assertIsNone(out_save["s4"].denoise_res)
            self.assertNotIn("denoise_spectrum_comparison", out_save["rendered"])
            self.assertNotIn("denoise_atomic_percentage_mae", out_save["rendered"])
            self.assertIn("shirley_background", out_save["rendered"])

            csv_off = sorted(p.name for p in Path(dir_off).glob("*.csv"))
            csv_save = sorted(p.name for p in Path(dir_save).glob("*.csv"))
            self.assertNotIn("denoise_atomic_summary.csv", csv_off)
            self.assertEqual(csv_off, csv_save)
            for name in csv_off:
                self.assertEqual(
                    (Path(dir_off) / name).read_text(encoding="utf-8"),
                    (Path(dir_save) / name).read_text(encoding="utf-8"),
                    msg=f"CSV mismatch for {name}",
                )

            np.testing.assert_array_equal(
                out_off["s10"].ary_intensity, out_save["s10"].ary_intensity
            )
            pd.testing.assert_frame_equal(
                out_off["s10"].df_meta, out_save["s10"].df_meta
            )
            pd.testing.assert_frame_equal(
                out_off["s12"].df_metrics_1st, out_save["s12"].df_metrics_1st
            )
            pd.testing.assert_frame_equal(
                out_off["s13"].df_atomic_summary_1st,
                out_save["s13"].df_atomic_summary_1st,
            )


if __name__ == "__main__":
    unittest.main()
