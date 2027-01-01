"""Contracts for production raw ingestion, mixed recipes, and unseen regions."""

import copy
import tempfile
import unittest
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import denoise
import models
import utility
from models.mlp import ResidualMLP1D
from models.prediction_metadata import EXTRA_PREDICTION_METRIC_COLS
from schemas.bundle import SpectralDataBundle
from schemas.contracts import TrainedModelEntry
from schemas.stage_contracts import freeze_config
from tests.helpers import make_gaussian_peak


def _build_production_ragged_inputs() -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], pd.DataFrame]:
    """Build multi-subject, multi-recipe ragged raw production inputs."""
    base_time = datetime(2026, 2, 1, 8, 0, 0)
    # Two real recipes with different raw counts for shared Ti2p and O1s regions.
    recipe_specs: dict[str, dict[str, tuple[float, float, int, float]]] = {
        "PROD_RCP_ALPHA": {
            "Ti2p": (452.0, 464.0, 25, 456.0),
            "N1s": (394.0, 404.0, 21, 397.2),
            "O1s": (526.0, 536.0, 21, 530.2),
        },
        "PROD_RCP_BETA": {
            "Ti2p": (451.5, 465.5, 33, 456.0),
            "O1s": (525.5, 537.5, 29, 530.2),
            "Al2p": (70.0, 78.0, 17, 73.5),
        },
    }
    sessions = [
        ("PMG_QC", "PROD_RCP_ALPHA", "K4", 0, 0.0),
        ("PMG_QC", "PROD_RCP_ALPHA", "J5", 0, 1.0),
        ("PMG_QC", "PROD_RCP_ALPHA", "K4", 1, 24.0),
        ("PMG_QC", "PROD_RCP_ALPHA", "J5", 1, 25.0),
        ("PMG_E", "PROD_RCP_ALPHA", "K4", 2, 48.0),
        ("PMG_E", "PROD_RCP_ALPHA", "J5", 2, 49.0),
        ("NMG_QC", "PROD_RCP_BETA", "K4", 3, 72.0),
        ("NMG_QC", "PROD_RCP_BETA", "J5", 3, 73.0),
    ]
    intensities: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    spec_idx = 0
    for subj, rcp, tool, meas_num, hrs in sessions:
        meas_id = f"{subj}-{rcp}-M-{tool}-{meas_num:05d}"
        t_val = pd.Timestamp(base_time + timedelta(hours=hrs))
        for die in (0, 1):
            for reg, (e0, e1, n_pts, center) in recipe_specs[rcp].items():
                jitter = 0.05 * ((meas_num + die) % 3 - 1)
                e_arr = np.linspace(e0 + jitter, e1 + jitter, n_pts)
                amp = 100.0 if tool == "K4" else 115.0
                i_arr = make_gaussian_peak(e_arr, center, amp, sigma=0.9)
                energies.append(e_arr)
                intensities.append(i_arr)
                rows.append(
                    {
                        "spectrum_index": spec_idx,
                        "subject": subj,
                        "recipe": rcp,
                        "tool": tool,
                        "measurement_id": meas_id,
                        "t7_code": f"T7_{meas_num + 1:03d}",
                        "time": t_val,
                        "die": die,
                        "die_x": float(-20.0 + 40.0 * die),
                        "die_y": float(10.0 * die),
                        "die_z": float(0.25 * (die - 0.5)),
                        "region": reg,
                        "thickness": 3.0 + 0.2 * meas_num,
                        "temperature": 350.0 + 10.0 * meas_num,
                    }
                )
                spec_idx += 1
    return tuple(intensities), tuple(energies), pd.DataFrame(rows)


def _make_mini_unseen_config(base_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a minimal CPU config for mixed-recipe and unseen-region runs."""
    cfg = (
        copy.deepcopy(base_cfg)
        if base_cfg is not None
        else utility.load_config("experiments/pmg_pmg_e.yaml", base_dir="config")
    )
    cfg["global"]["model_type"] = "resnet_1homo"
    cfg["global"]["unified_model"] = True
    cfg["pairing"]["subject_time_threshold_hours"] = {
        "PMG_QC": 12.0,
        "PMG_E": 12.0,
        "NMG_QC": 12.0,
    }
    cfg["splitting"]["subject_splits"] = {
        "PMG_QC": {"train": 0.5, "val": 0.5, "test": 0.0},
        "PMG_E": {"train": 0.0, "val": 0.0, "test": 1.0},
        "NMG_QC": {"train": 0.0, "val": 0.0, "test": 1.0},
    }
    cfg["splitting"]["seed"] = 7
    cfg["noise_analysis"]["apply_noise_analysis"] = False
    cfg["noise_analysis"]["method"] = "savgol"
    cfg["noise_analysis"]["show_progress"] = False
    cfg["gp_flux"]["apply_gp_flux"] = False
    cfg["gp_flux"]["kernel"]["die"]["num_dies"] = 2
    cfg["gp_flux"]["training"]["num_iterations"] = 2
    cfg["training"]["train_config"]["epochs"] = 1
    cfg["training"]["train_config"]["verbose"] = False
    cfg["training"]["model_type"] = "resnet_1homo"
    cfg["training"]["unified_model"] = True
    cfg["data_generation"]["delta_e_ev"] = 0.5
    return cfg


class TestProductionIngestionAndUnseenRegions(unittest.TestCase):
    """Verify production ingestion, mixed-recipe runs, and unseen regions."""

    _base_cfg: dict[str, Any]
    _ragged_inputs: tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], pd.DataFrame]

    @classmethod
    def setUpClass(cls) -> None:
        """Cache base experiment config and synthetic ragged production inputs."""
        cls._base_cfg = utility.load_config("experiments/pmg_pmg_e.yaml", base_dir="config")
        cls._ragged_inputs = _build_production_ragged_inputs()

    def test_raw_ingestion_validation_and_fail_fast(self) -> None:
        """Validate derived n_points, mixed recipe counts, and error checks."""
        raw_i, raw_e, df_meta = self._ragged_inputs
        self.assertNotIn("n_points", df_meta.columns)
        self.assertNotIn("scale_total", df_meta.columns)
        self.assertIn("die_z", EXTRA_PREDICTION_METRIC_COLS)

        ingested = utility.run_stage1_raw_ingestion(raw_i, raw_e, df_meta)
        self.assertIn("n_points", ingested.df_meta.columns)
        ti_counts = sorted(
            int(v) for v in ingested.df_meta.loc[ingested.df_meta["region"] == "Ti2p", "n_points"].unique()
        )
        self.assertEqual(ti_counts, [25, 33])

        # Inconsistent raw n_points within the SAME (recipe, region) must fail.
        bad_e = list(raw_e)
        bad_i = list(raw_i)
        bad_e[0] = np.linspace(452.0, 464.0, len(bad_e[0]) + 1)
        bad_i[0] = np.ones_like(bad_e[0])
        with self.assertRaisesRegex(ValueError, "Inconsistent raw n_points"):
            utility.run_stage1_raw_ingestion(tuple(bad_i), tuple(bad_e), df_meta)

        # NaN in required production metadata columns must fail loudly.
        for col in ("die_z", "thickness", "temperature"):
            df_nan = df_meta.copy()
            df_nan.loc[0, col] = np.nan
            with self.subTest(nan_col=col):
                with self.assertRaisesRegex(ValueError, col):
                    utility.run_stage1_raw_ingestion(raw_i, raw_e, df_nan)

        # Unregistered subject must fail loudly.
        df_unknown = df_meta.copy()
        df_unknown["subject"] = "UNREGISTERED_PROD"
        with self.assertRaises(KeyError):
            utility.run_stage1_raw_ingestion(raw_i, raw_e, df_unknown)

    def test_synthetic_explicit_recipe_n_points_and_die_z(self) -> None:
        """Verify synthetic recipes support per-(recipe, region) n_points and die_z."""
        cfg = copy.deepcopy(self._base_cfg)
        cfg["data_generation"]["seed"] = 99
        cfg["data_generation"]["n_die"] = 2
        cfg["data_generation"]["region_point_variation_ratio"] = 0.0
        cfg["data_generation"]["boundary_fluctuation_ev"] = 0.0
        cfg["data_generation"]["delta_e_ev"] = None
        cfg["data_generation"]["wafer_properties"]["die_z_range"] = [-1.5, 1.5]
        cfg["data_generation"]["subjects"]["PMG_QC"]["wafer_properties"]["die_z_range"] = [-1.5, 1.5]
        cfg["data_generation"]["recipes"] = {
            "RCP_1": {
                "Ti2p": {"bounds": [452.0, 470.0], "n_points": 20},
                "O1s": [526.0, 536.0],
            },
            "RCP_2": {
                "Ti2p": {"bounds": [452.0, 470.0], "n_points": 28},
                "O1s": [526.0, 536.0],
            },
        }
        cfg["data_generation"]["subject_recipes"] = {"PMG_QC": {"RCP_1": {"K4": 1}, "RCP_2": {"K4": 1}}}
        cfg["data_generation"]["n_points"] = 16
        plan = utility.run_stage1_recipe_region_metadata(cfg["data_generation"])
        self.assertEqual(plan.recipe_region_n_points[("RCP_1", "Ti2p")], 20)
        self.assertEqual(plan.recipe_region_n_points[("RCP_2", "Ti2p")], 28)
        self.assertEqual(plan.recipe_region_n_points[("RCP_1", "O1s")], 16)
        self.assertTrue((plan.df_meta["die_z"] >= -1.5).all())
        self.assertTrue((plan.df_meta["die_z"] <= 1.5).all())
        self.assertGreater(plan.df_meta["die_z"].nunique(), 1)

    def test_production_mixed_recipes_and_unseen_region_modes(self) -> None:
        """Run Stages 1c-13 on mixed-recipe raw data across all 3 unseen modes."""
        raw_i, raw_e, df_meta = self._ragged_inputs
        cfg = _make_mini_unseen_config(self._base_cfg)
        frozen = freeze_config(cfg)

        s1_fluct = utility.run_stage1_raw_ingestion(raw_i, raw_e, df_meta, subjects=frozen["subjects"])
        s1_interp = utility.run_stage1_spline_grid_interpolation(s1_fluct, frozen["data_generation"])
        s1_raw = utility.run_stage1_nan_padding(s1_interp)
        s2 = utility.run_stage2_pairing(s1_raw, frozen["pairing"])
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
        self.assertIsNone(cfg["dataset"].get("regions"))
        self.assertEqual(s5.encoding_spec.num_regions, 4)

        s6 = models.run_stage6_gp_flux(
            s5.bundle_normalized,
            gp_flux_config=frozen["gp_flux"],
            visualization_config=frozen["visualization"],
            show_plots=False,
        )
        with warnings.catch_warnings(record=True) as ds_warns:
            warnings.simplefilter("always")
            s7 = models.run_stage7_datasets(s5.bundle_standardized, frozen["dataset"])
        self.assertTrue(
            any("Al2p" in str(w.message) for w in ds_warns),
            "Expected warning skipping test-only unseen region 'Al2p'.",
        )
        self.assertNotIn("Al2p", s7["all"].regions)

        s8 = models.run_stage8_loss(frozen["cost"])
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            torch.manual_seed(0)
            s9 = models.run_stage9_training(
                s7,
                s8,
                training_config=frozen["training"],
                bayesian_opt_config=frozen["bayesian_opt"],
                encoding_spec=s5.encoding_spec,
                run_dir=run_dir,
            )
            self.assertNotIn("Al2p", s9.trained_regions)

            for behavior in (
                "use_source_for_prediction",
                "use_target_for_prediction",
                "just_predict",
            ):
                with self.subTest(behavior=behavior):
                    pred_cfg = {
                        **cfg["prediction"],
                        "unseen_region_prediction_behavior": behavior,
                    }
                    with warnings.catch_warnings(record=True) as pred_warns:
                        warnings.simplefilter("always")
                        s10 = models.run_stage10_prediction(
                            s9,
                            s5,
                            s3.split_primary,
                            prediction_config=pred_cfg,
                            quantification_config=frozen["quantification"],
                        )
                    self.assertTrue(any("Al2p" in str(w.message) for w in pred_warns))
                    al_meta = s10.df_meta[s10.df_meta["region"] == "Al2p"]
                    self.assertFalse(al_meta.empty)
                    self.assertEqual(set(al_meta["prediction_mode"].unique()), {behavior})
                    p_idx = int(al_meta["spectrum_index"].iloc[0])
                    s_idx = int(al_meta["source_spectrum_index"].iloc[0])
                    t_idx = int(al_meta["target_spectrum_index"].iloc[0])
                    n_pts = int(al_meta["n_points"].iloc[0])
                    if behavior == "use_source_for_prediction":
                        np.testing.assert_allclose(
                            s10.ary_intensity[p_idx, :n_pts],
                            s5.bundle_normalized.ary_intensity[s_idx, :n_pts],
                            rtol=1e-5,
                            atol=1e-5,
                        )
                    elif behavior == "use_target_for_prediction":
                        np.testing.assert_allclose(
                            s10.ary_intensity[p_idx, :n_pts],
                            s5.bundle_normalized.ary_intensity[t_idx, :n_pts],
                            rtol=1e-5,
                            atol=1e-5,
                        )
                    s11 = models.run_stage11_residual_correction(s5, s10, frozen["second_stage"])
                    s12 = utility.run_stage12_evaluation(
                        s5.bundle_normalized,
                        s10,
                        s11,
                        metrics_config=frozen["metrics_report"],
                        second_stage_config=frozen["second_stage"],
                    )
                    if behavior == "use_source_for_prediction":
                        s13 = utility.run_stage13_quantification(
                            s5,
                            s4,
                            s6,
                            s10,
                            s11,
                            s12,
                            config=frozen,
                            run_dir=run_dir,
                        )
                        self.assertIn("Al2p", s13.df_atomic_samples_1st["element"].unique())
                    else:
                        self.assertIn("Al2p", s12.df_metrics_1st["region"].unique())

    def test_just_predict_runtime_rejects_non_unified_and_fixed_mlp(
        self,
    ) -> None:
        """Runtime inference rejects just_predict on non-unified or fixed MLP."""
        e_arr = np.tile(np.linspace(1.0, 10.0, 16, dtype=np.float32), (2, 1))
        i_arr = np.ones((2, 16), dtype=np.float32)
        df_meta = pd.DataFrame(
            [
                {
                    "spectrum_index": 0,
                    "subject": "PMG_QC",
                    "tool": "K4",
                    "target_tool": "J5",
                    "measurement_id": "PMG_QC-R-M-K4-00001",
                    "target_measurement_id": "PMG_QC-R-M-J5-00001",
                    "target_spectrum_index": 1,
                    "die": 0,
                    "region": "O1s",
                    "split": "test",
                },
                {
                    "spectrum_index": 1,
                    "subject": "PMG_QC",
                    "tool": "J5",
                    "measurement_id": "PMG_QC-R-M-J5-00001",
                    "die": 0,
                    "region": "O1s",
                    "split": "test",
                },
            ]
        )
        bundle = SpectralDataBundle(i_arr, e_arr, df_meta)
        mlp = ResidualMLP1D(16, {"mlp_hidden_dim": 8, "mlp_num_layers": 2})

        with self.assertRaisesRegex(ValueError, "requires a unified model"):
            models.predict_spectra(
                {"Ti2p": TrainedModelEntry(model=mlp)},
                bundle,
                config={
                    "source_tool": "K4",
                    "target_tool": "J5",
                    "trained_regions": ("Ti2p",),
                    "unseen_region_prediction_behavior": "just_predict",
                },
            )
        with self.assertRaisesRegex(ValueError, "sequence-length-sensitive"):
            models.predict_spectra(
                {"all": TrainedModelEntry(model=mlp)},
                bundle,
                config={
                    "source_tool": "K4",
                    "target_tool": "J5",
                    "trained_regions": ("Ti2p",),
                    "unseen_region_prediction_behavior": "just_predict",
                },
            )

    def test_stage1_raw_ingestion_rejects_bool_and_float_ids(self) -> None:
        """Raw ingestion rejects boolean or non-integral ID columns."""
        ary_i, ary_e, df_meta = self._ragged_inputs
        subjects: dict[str, Any] = {"PMG_QC": {}, "PMG_E": {}, "NMG_QC": {}}

        for col, bad_val in (
            ("die", True),
            ("die", 1.5),
            ("spectrum_index", False),
            ("spectrum_index", 0.5),
        ):
            df_bad = df_meta.copy()
            df_bad[col] = df_bad[col].astype(object)
            df_bad.loc[0, col] = bad_val
            with self.subTest(column=col, value=bad_val):
                with self.assertRaises(ValueError):
                    utility.run_stage1_raw_ingestion(ary_i, ary_e, df_bad, subjects=subjects)

    def test_use_target_for_prediction_validates_bounds_and_lengths(
        self,
    ) -> None:
        """Unseen target fallback rejects out-of-bounds or mismatched rows."""
        e_arr = np.tile(np.linspace(1.0, 10.0, 16, dtype=np.float32), (2, 1))
        i_oob = np.ones((2, 16), dtype=np.float32)
        df_oob = pd.DataFrame(
            [
                {
                    "spectrum_index": 0,
                    "subject": "PMG_QC",
                    "tool": "K4",
                    "target_tool": "J5",
                    "measurement_id": "PMG_QC-R-M-K4-00001",
                    "target_measurement_id": "PMG_QC-R-M-J5-00001",
                    "die": 0,
                    "region": "O1s",
                    "split": "test",
                    "n_points": 16,
                },
                {
                    "spectrum_index": 1,
                    "subject": "PMG_QC",
                    "tool": "J5",
                    "measurement_id": "PMG_QC-R-M-J5-00001",
                    "die": 0,
                    "region": "O1s",
                    "split": "test",
                    "n_points": 16,
                },
            ]
        )
        df_oob["target_spectrum_index"] = pd.Series([99, pd.NA], dtype="Int64")
        bundle_oob = SpectralDataBundle(i_oob, e_arr, df_oob)
        mlp = ResidualMLP1D(16, {"mlp_hidden_dim": 8, "mlp_num_layers": 2})

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with self.assertRaisesRegex(ValueError, "out-of-bounds"):
                models.predict_spectra(
                    {"Ti2p": TrainedModelEntry(model=mlp)},
                    bundle_oob,
                    config={
                        "source_tool": "K4",
                        "target_tool": "J5",
                        "trained_regions": ("Ti2p",),
                        "unseen_region_prediction_behavior": ("use_target_for_prediction"),
                    },
                )

        i_mismatch = np.ones((2, 16), dtype=np.float32)
        i_mismatch[1, 12:] = np.nan
        df_mismatch = df_oob.copy()
        df_mismatch.loc[0, "target_spectrum_index"] = 1
        bundle_mismatch = SpectralDataBundle(i_mismatch, e_arr, df_mismatch)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with self.assertRaisesRegex(ValueError, "valid lengths differ"):
                models.predict_spectra(
                    {"Ti2p": TrainedModelEntry(model=mlp)},
                    bundle_mismatch,
                    config={
                        "source_tool": "K4",
                        "target_tool": "J5",
                        "trained_regions": ("Ti2p",),
                        "unseen_region_prediction_behavior": ("use_target_for_prediction"),
                    },
                )
