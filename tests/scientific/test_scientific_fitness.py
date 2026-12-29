"""Scientific numerical baseline and invariance fitness tests for GGRD-SP."""

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import denoise
import models
import utility
from schemas.bundle import SpectralDataBundle
from schemas.model_specs import ONE_HOMO_MODEL_TYPES
from schemas.stage_contracts import freeze_config
from tests.helpers import make_film_config

_SINGLE_STAGE_BASELINE: dict[str, Any] = {
    "raw_shape": (300, 32),
    "pred_shape": (150, 32),
    "std_rms": 1.4355334713712604,
    "gp_k4_mae_train": 33105.83,
    "gp_k4_mae_val": 41128.71,
    "gp_j5_mae_train": 19588.79,
    "gp_j5_mae_val": 29242.51,
    "pred_intensity_mean": 0.9971590042114258,
    "peak_error_percentage_mean": 5.0092345123613615,
    "norm_mse_mean": 0.055044933457042866,
    "atomic_percentage_mae_mean": 1.2471,
}

_TWO_STAGE_BASELINE: dict[str, Any] = {
    "raw_shape": (420, 32),
    "pred_shape": (210, 32),
    "pred2_shape": (210, 32),
    "std_rms": 1.4355334713712604,
    "gp_k4_mae_train": 33105.83,
    "gp_k4_mae_val": 41128.71,
    "gp_j5_mae_train": 19588.79,
    "gp_j5_mae_val": 29242.51,
    "pred_intensity_mean": 0.9762559533119202,
    "peak_error_percentage_mean": 8.458843115878585,
    "norm_mse_mean": 0.04998240556744724,
    "atomic_percentage_mae_mean": 1.7286666666666666,
    "pred2_intensity_mean": 0.8853679299354553,
    "s2_peak_error_percentage_mean": 11.872145146019768,
    "s2_norm_mse_mean": 0.049206894705083694,
    "s2_atomic_percentage_mae_mean": 1.3778666666666666,
}


def make_mini_experiment_config(
    experiment_path: str,
    *,
    second_stage_epochs: int | None = None,
) -> dict[str, Any]:
    """Build a fast, seeded miniature CPU config from an experiment YAML."""
    cfg = utility.load_config(experiment_path, base_dir="config")
    cfg["data_generation"]["seed"] = 42
    cfg["data_generation"]["n_points"] = 32
    cfg["data_generation"]["region_point_variation_ratio"] = 0.0
    cfg["data_generation"]["boundary_fluctuation_ev"] = 0.0
    cfg["data_generation"]["delta_e_ev"] = None
    cfg["data_generation"]["n_die"] = 3
    cfg["data_generation"]["tool_offsets"] = {
        "K4": {"shift_coefficient_ranges": [[1.1, 1.1]], "scale": 14000.0},
        "J5": {"shift_coefficient_ranges": [[0.2, 0.2]], "scale": 11000.0},
    }
    mat_recipes = cfg["data_generation"]["subject_recipes"]
    mat_recipes["PMG_QC"]["TiN_RCP"] = {"K4": 6, "J5": 6}
    if "PMG_E" in mat_recipes:
        mat_recipes["PMG_E"]["TiN_RCP"] = {"K4": 4, "J5": 4}
    else:
        mat_recipes["PMG_E1"]["TiN_RCP"] = {"K4": 4, "J5": 4}
        mat_recipes["PMG_E2"]["TiN_RCP"] = {"K4": 4, "J5": 4}

    cfg["splitting"]["seed"] = 42
    cfg["noise_analysis"]["training"]["num_iterations"] = 10
    cfg["noise_analysis"]["show_progress"] = False
    cfg["gp_flux"]["kernel"]["die"]["num_dies"] = 3
    cfg["gp_flux"]["training"]["num_iterations"] = 15
    cfg["training"]["train_config"]["epochs"] = 2
    cfg["training"]["train_config"]["verbose"] = False
    cfg["bayesian_opt"]["use_bayesian_opt"] = False
    if second_stage_epochs is not None:
        cfg["second_stage"]["train_config"]["epochs"] = second_stage_epochs
        cfg["second_stage"]["train_config"]["verbose"] = False
        cfg["second_stage"]["splitting"]["seed"] = 42
    return cfg


def _extract_gp_tool_mean(
    df_metrics: pd.DataFrame, tool_label: str, col: str
) -> float:
    """Return a GP die-flux summary scalar for a given mean-row label."""
    row = df_metrics[df_metrics["tool"] == tool_label]
    if len(row) != 1:
        raise AssertionError(
            f"Expected 1 GP summary row for tool={tool_label!r}, got {len(row)}"
        )
    return float(row[col].iloc[0])


def _run_staged_mini_pipeline(
    cfg: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    """Execute miniature CPU pipeline via run_stage1-run_stage13 runners."""
    torch.manual_seed(12345)
    np.random.seed(12345)
    frozen = freeze_config(cfg)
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
    s11 = models.run_stage11_residual_correction(
        s5, s10, frozen["second_stage"]
    )
    s12 = utility.run_stage12_evaluation(
        s5.bundle_normalized,
        s10,
        s11,
        metrics_config=frozen["metrics_report"],
        second_stage_config=frozen["second_stage"],
    )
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
    out: dict[str, Any] = {
        "raw_shape": s1.ary_intensity.shape,
        "pred_shape": s10.ary_intensity.shape,
        "std_rms": s5.standardization.rms,
        "gp_k4_mae_train": _extract_gp_tool_mean(
            s6.df_metrics, "K4 (Mean)", "mae_train"
        ),
        "gp_k4_mae_val": _extract_gp_tool_mean(
            s6.df_metrics, "K4 (Mean)", "mae_val"
        ),
        "gp_j5_mae_train": _extract_gp_tool_mean(
            s6.df_metrics, "J5 (Mean)", "mae_train"
        ),
        "gp_j5_mae_val": _extract_gp_tool_mean(
            s6.df_metrics, "J5 (Mean)", "mae_val"
        ),
        "pred_intensity_mean": float(s10.ary_intensity.mean()),
        "peak_error_percentage_mean": float(
            s12.df_summary_1st["peak_error_percentage_mean"].mean()
        ),
        "norm_mse_mean": float(
            s12.df_summary_1st["MSE_normalized_by_target_mean"].mean()
        ),
        "atomic_percentage_mae_mean": float(
            s13.df_atomic_summary_1st["mae"].mean()
        ),
    }
    if s11.enabled and s11.bundle_predicted_2nd is not None:
        assert s12.df_summary_2nd is not None
        assert s13.df_atomic_summary_2nd is not None
        out.update(
            {
                "pred2_shape": s11.bundle_predicted_2nd.ary_intensity.shape,
                "pred2_intensity_mean": float(
                    s11.bundle_predicted_2nd.ary_intensity.mean()
                ),
                "s2_peak_error_percentage_mean": float(
                    s12.df_summary_2nd["peak_error_percentage_mean"].mean()
                ),
                "s2_norm_mse_mean": float(
                    s12.df_summary_2nd["MSE_normalized_by_target_mean"].mean()
                ),
                "s2_atomic_percentage_mae_mean": float(
                    s13.df_atomic_summary_2nd["mae"].mean()
                ),
            }
        )
    return out


class TestScientificFitness(unittest.TestCase):
    """Numerical baseline, leakage, reversibility, split, and 1-homo tests."""

    def _assert_matches_baseline(
        self, actual: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        """Compare pipeline metrics against pinned baseline constants."""
        self.assertEqual(set(actual.keys()), set(expected.keys()))
        for key, exp_val in expected.items():
            if isinstance(exp_val, tuple):
                self.assertEqual(actual[key], exp_val, msg=key)
            else:
                np.testing.assert_allclose(
                    actual[key], exp_val, rtol=1e-5, atol=1e-6, err_msg=key
                )

    def test_single_stage_1homo_numerical_baseline(self) -> None:
        """Single-stage 1homo miniature pipeline matches pinned baseline."""
        cfg = make_mini_experiment_config("experiments/pmg_pmg_e.yaml")
        with tempfile.TemporaryDirectory() as tmpdir:
            staged = _run_staged_mini_pipeline(cfg, Path(tmpdir))
        self._assert_matches_baseline(staged, _SINGLE_STAGE_BASELINE)

    def test_two_stage_residual_numerical_baseline(self) -> None:
        """Two-stage residual miniature pipeline matches pinned baseline."""
        cfg = make_mini_experiment_config(
            "experiments/pmg_2nd_stage.yaml", second_stage_epochs=2
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            staged = _run_staged_mini_pipeline(cfg, Path(tmpdir))
        self._assert_matches_baseline(staged, _TWO_STAGE_BASELINE)

    def test_no_train_to_val_test_leakage(self) -> None:
        """Perturbing val/test rows leaves train scalers bit-identical."""
        cfg = make_mini_experiment_config("experiments/pmg_pmg_e.yaml")
        raw = utility.generate_pseudo_measurements(cfg["data_generation"])
        paired = utility.pair_source_target_spectra(raw, cfg["pairing"])
        split_res = utility.split_measurement_sessions(paired, cfg["splitting"])
        base_bundle = split_res.bundle

        # Perturb val and test intensities, times, and target metadata.
        df_pert = base_bundle.df_meta.copy()
        ary_pert = base_bundle.ary_intensity.copy()
        non_train_mask = df_pert["split"].isin(["val", "test"])
        non_train_idx = df_pert.loc[non_train_mask, "spectrum_index"].to_numpy(
            dtype=int
        )
        self.assertGreater(non_train_idx.size, 0)
        ary_pert[non_train_idx] = ary_pert[non_train_idx] * 100.0 + 500.0
        df_pert.loc[non_train_mask, "time"] = pd.to_datetime(
            df_pert.loc[non_train_mask, "time"]
        ) + pd.Timedelta(days=180)
        pert_bundle = SpectralDataBundle(
            ary_pert, base_bundle.ary_energy.copy(), df_pert
        ).validate()

        prep_base = utility.preprocess(base_bundle, config=cfg)
        prep_pert = utility.preprocess(pert_bundle, config=cfg)
        self.assertEqual(
            prep_base.encoding_spec.region_peak_reference_ev,
            prep_pert.encoding_spec.region_peak_reference_ev,
        )
        train_mask = prep_base.bundle.df_meta["split"] == "train"
        for col in ("total_flux_single_die_standardized", "time_standardized"):
            np.testing.assert_array_equal(
                prep_base.bundle.df_meta.loc[train_mask, col].to_numpy(),
                prep_pert.bundle.df_meta.loc[train_mask, col].to_numpy(),
            )

        norm_base = utility.normalize_spectral_data(
            prep_base.bundle, cfg["normalization"]
        )
        norm_pert = utility.normalize_spectral_data(
            prep_pert.bundle, cfg["normalization"]
        )
        rms_base = utility.fit_intensity_standardization(
            norm_base.bundle, cfg["standardization"]
        )
        rms_pert = utility.fit_intensity_standardization(
            norm_pert.bundle, cfg["standardization"]
        )
        self.assertEqual(rms_base, rms_pert)

        # Also perturb total_flux_single_die on val/test for Stage 6 GP scaler.
        df_gp_pert = norm_base.bundle.df_meta.copy()
        df_gp_pert.loc[non_train_mask, "total_flux_single_die"] = (
            df_gp_pert.loc[non_train_mask, "total_flux_single_die"] * 50.0
            + 1.0e6
        )
        for tool in ("K4", "J5"):
            ds_base = models.build_gp_flux_dataset(
                norm_base.bundle.df_meta,
                tool,
                cfg["gp_flux"],
                subject="PMG_QC",
                recipe="TiN_RCP",
            )
            ds_pert = models.build_gp_flux_dataset(
                df_gp_pert,
                tool,
                cfg["gp_flux"],
                subject="PMG_QC",
                recipe="TiN_RCP",
            )
            self.assertEqual(
                ds_base["scaler"]["mean"], ds_pert["scaler"]["mean"]
            )
            self.assertEqual(ds_base["scaler"]["std"], ds_pert["scaler"]["std"])

    def test_scaling_reversibility_and_unpaired_preservation(self) -> None:
        """Standardize + inverse round-trips active rows and keeps none intact."""
        n_rows, n_pts = 4, 16
        rng = np.random.default_rng(7)
        ary_i = rng.uniform(0.5, 5.0, size=(n_rows, n_pts)).astype(np.float32)
        ary_e = np.tile(
            np.linspace(100.0, 115.0, n_pts, dtype=np.float32), (n_rows, 1)
        )
        df_meta = pd.DataFrame(
            {
                "spectrum_index": np.arange(n_rows),
                "measurement_id": ["M0", "M1", "M2", "M3"],
                "tool": ["K4", "J5", "K4", "K4"],
                "die": [0, 0, 0, 0],
                "region": ["Ti2p"] * n_rows,
                "split": ["train", "val", "test", "none"],
                "net_area": [10.0, 20.0, 30.0, 40.0],
                "area": [8.0, 16.0, 24.0, 32.0],
            }
        )
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta).validate()
        cfg = {"enabled": True, "source_tool": "K4", "eps": 1e-6}
        std_res = utility.standardize_spectral_intensity(bundle, cfg)
        inv_bundle = utility.inverse_standardize_spectral_intensity(
            std_res.bundle, rms=std_res.rms
        )

        active_idx = np.array([0, 1, 2])
        none_idx = np.array([3])
        np.testing.assert_allclose(
            inv_bundle.ary_intensity[active_idx],
            bundle.ary_intensity[active_idx],
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            inv_bundle.ary_intensity[none_idx],
            bundle.ary_intensity[none_idx],
        )
        for col in ("net_area", "area"):
            np.testing.assert_allclose(
                inv_bundle.df_meta.loc[active_idx, col].to_numpy(),
                bundle.df_meta.loc[active_idx, col].to_numpy(),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_array_equal(
                inv_bundle.df_meta.loc[none_idx, col].to_numpy(),
                bundle.df_meta.loc[none_idx, col].to_numpy(),
            )

        # Power-of-two RMS gives exact bit-level float32 round-trip.
        inv_pow2 = utility.inverse_standardize_spectral_intensity(
            SpectralDataBundle(
                np.where(
                    np.arange(n_rows)[:, None] < 3,
                    ary_i / np.float32(2.0),
                    ary_i,
                ),
                ary_e.copy(),
                df_meta.copy(),
            ).validate(),
            rms=2.0,
        )
        np.testing.assert_allclose(
            inv_pow2.ary_intensity[active_idx],
            bundle.ary_intensity[active_idx],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_array_equal(
            inv_pow2.ary_intensity[none_idx],
            bundle.ary_intensity[none_idx],
        )

    def _assert_split_column_integrity(
        self, df_meta: pd.DataFrame, split_col: str
    ) -> None:
        """Verify session, pair, and die/region split consistency."""
        # Every (die, region) row inside a measurement session shares one split.
        per_session = df_meta.groupby("measurement_id")[split_col].nunique()
        self.assertTrue(
            bool((per_session == 1).all()),
            msg=f"Inconsistent {split_col} within measurement sessions",
        )
        # Paired source and target measurement sessions share the same split.
        session_split = (
            df_meta[["measurement_id", split_col]]
            .drop_duplicates()
            .set_index("measurement_id")[split_col]
            .to_dict()
        )
        pairs = df_meta.dropna(subset=["target_measurement_id"])[
            ["measurement_id", "target_measurement_id"]
        ].drop_duplicates()
        for row in pairs.itertuples(index=False):
            self.assertEqual(
                session_split[row.measurement_id],
                session_split[row.target_measurement_id],
                msg=f"Pair {row} split mismatch on {split_col}",
            )
        # Train, val, and test session sets are pairwise disjoint.
        sets = {
            name: {
                mid for mid, sp in session_split.items() if sp == name
            }
            for name in ("train", "val", "test")
        }
        self.assertEqual(sets["train"] & sets["val"], set())
        self.assertEqual(sets["train"] & sets["test"], set())
        self.assertEqual(sets["val"] & sets["test"], set())

    def test_split_integrity_primary_and_second_stage(self) -> None:
        """Paired sessions and all die/region rows share a single split."""
        cfg = make_mini_experiment_config(
            "experiments/pmg_2nd_stage.yaml", second_stage_epochs=1
        )
        raw = utility.generate_pseudo_measurements(cfg["data_generation"])
        paired = utility.pair_source_target_spectra(raw, cfg["pairing"])
        s1 = utility.split_measurement_sessions(paired, cfg["splitting"])
        s2_cfg = {
            **cfg["second_stage"]["splitting"],
            "split_column": "split_2nd_model",
            "allow_unassigned": True,
        }
        s2 = utility.split_measurement_sessions(s1.bundle, s2_cfg)
        self._assert_split_column_integrity(s2.bundle.df_meta, "split")
        self._assert_split_column_integrity(
            s2.bundle.df_meta, "split_2nd_model"
        )

    def test_one_homo_end_to_end_inference_scaling(self) -> None:
        """predict_spectra satisfies f(c*x) == c*f(x) for all 1-homo models."""
        seq_len = 32
        n_rows = 4
        scale_c = 3.7
        rng = np.random.default_rng(99)
        ary_i = rng.uniform(0.2, 2.0, size=(n_rows, seq_len)).astype(np.float32)
        ary_e = np.tile(
            np.linspace(452.0, 470.0, seq_len, dtype=np.float32), (n_rows, 1)
        )
        df_meta = pd.DataFrame(
            {
                "spectrum_index": np.arange(n_rows),
                "measurement_id": [f"PMG_QC-TiN_RCP-M-K4-{i:05d}" for i in range(n_rows)],
                "subject": ["PMG_QC"] * n_rows,
                "tool": ["K4"] * n_rows,
                "target_tool": ["J5"] * n_rows,
                "die": [0, 1, 2, 0],
                "die_index": [0, 1, 2, 0],
                "source_tool_index": [0] * n_rows,
                "target_tool_index": [1] * n_rows,
                "region": ["Ti2p"] * n_rows,
                "region_index": [0] * n_rows,
                "element_bitmask": [1] * n_rows,
                "time_standardized": np.linspace(-0.5, 0.5, n_rows),
                "split": ["train", "train", "val", "test"],
            }
        )
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta).validate()
        bundle_scaled = SpectralDataBundle(
            ary_i * np.float32(scale_c), ary_e.copy(), df_meta.copy()
        ).validate()

        film_cfg = make_film_config(hardware_only=True)
        for model_type in sorted(ONE_HOMO_MODEL_TYPES):
            with self.subTest(model_type=model_type):
                torch.manual_seed(7)
                model_cfg = {
                    **film_cfg,
                    "use_film": True,
                    "use_batch_norm": False,
                    "dropout": 0.0,
                    "padding_mode": "reflect",
                    "kernel_size": 3,
                    "num_layers": 2,
                    "depth": 2,
                    "resnet_channel": 8,
                    "unet_channel": 8,
                    "aspp_backbone_channel": 8,
                    "aspp_channel": 8,
                    "multi_grid": [1, 2, 4],
                    "aspp_rates": [2, 4, 6],
                    "micro_refinement_type": "none",
                }
                model = models.instantiate_model(
                    model_type, seq_len=seq_len, config=model_cfg
                )
                pred_cfg = {
                    "source_tool": "K4",
                    "target_tool": "J5",
                    "clamp_non_negative": False,
                    "batch_size": 2,
                }
                pred = models.predict_spectra(model, bundle, config=pred_cfg)
                pred_scaled = models.predict_spectra(
                    model, bundle_scaled, config=pred_cfg
                )
                np.testing.assert_allclose(
                    pred_scaled.ary_intensity,
                    pred.ary_intensity * np.float32(scale_c),
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_one_homo_scale_equivariance_with_peak_position_film(self) -> None:
        """All 1-homo models preserve f(c*x)=c*f(x) with encode_peak_positions=True."""
        seq_len = 32
        n_rows = 4
        scale_c = 4.2
        rng = np.random.default_rng(123)
        e_grid = np.linspace(452.0, 470.0, seq_len, dtype=np.float32)
        ary_e = np.tile(e_grid, (n_rows, 1))
        peaks = [455.2, 458.5, 456.9, 461.1]
        ary_i = np.stack(
            [
                (
                    1.0
                    + 5.0 * np.exp(-0.5 * ((e_grid - p) / 1.1) ** 2)
                    + rng.uniform(0.0, 0.05, size=seq_len)
                ).astype(np.float32)
                for p in peaks
            ]
        )
        df_meta = pd.DataFrame(
            {
                "spectrum_index": np.arange(n_rows),
                "measurement_id": [
                    f"PMG_QC-TiN_RCP-M-K4-{i:05d}" for i in range(n_rows)
                ],
                "subject": ["PMG_QC"] * n_rows,
                "tool": ["K4"] * n_rows,
                "target_tool": ["J5"] * n_rows,
                "time": pd.date_range("2026-01-01", periods=n_rows, freq="h"),
                "die": [0, 1, 2, 0],
                "region": ["Ti2p"] * n_rows,
                "split": ["train", "train", "val", "test"],
            }
        )
        prep = utility.preprocess(
            SpectralDataBundle(ary_i, ary_e, df_meta).validate()
        )
        prep_scaled = utility.preprocess(
            SpectralDataBundle(
                ary_i * np.float32(scale_c), ary_e.copy(), df_meta.copy()
            ).validate()
        )
        film_cfg = prep.encoding_spec.merge_into(
            make_film_config(hardware_only=True, encode_peak_positions=True)
        )
        for model_type in sorted(ONE_HOMO_MODEL_TYPES):
            with self.subTest(model_type=model_type):
                torch.manual_seed(11)
                model_cfg = {
                    **film_cfg,
                    "use_film": True,
                    "use_batch_norm": False,
                    "dropout": 0.0,
                    "padding_mode": "reflect",
                    "kernel_size": 3,
                    "num_layers": 2,
                    "depth": 2,
                    "resnet_channel": 8,
                    "unet_channel": 8,
                    "aspp_backbone_channel": 8,
                    "aspp_channel": 8,
                    "multi_grid": [1, 2, 4],
                    "aspp_rates": [2, 4, 6],
                    "micro_refinement_type": "none",
                }
                model = models.instantiate_model(
                    model_type, seq_len=seq_len, config=model_cfg
                )
                film_gen = getattr(model, "film_gen", None)
                assert film_gen is not None
                with torch.no_grad():
                    for proj in (*film_gen.gamma_projs, *film_gen.beta_projs):
                        proj.weight.normal_(mean=0.0, std=0.05)
                pred_cfg = {
                    "source_tool": "K4",
                    "target_tool": "J5",
                    "clamp_non_negative": False,
                    "batch_size": 2,
                }
                pred = models.predict_spectra(
                    model, prep.bundle, config=pred_cfg
                )
                pred_scaled = models.predict_spectra(
                    model, prep_scaled.bundle, config=pred_cfg
                )
                np.testing.assert_allclose(
                    pred_scaled.ary_intensity,
                    pred.ary_intensity * np.float32(scale_c),
                    rtol=1e-4,
                    atol=1e-4,
                )

    def test_one_homo_scale_equivariance_with_t7_elapsed_time_film(
        self,
    ) -> None:
        """All 1-homo models preserve f(c*x)=c*f(x) with encode_t7_elapsed_time=True."""
        seq_len = 32
        n_rows = 4
        scale_c = 3.3
        rng = np.random.default_rng(77)
        ary_e = np.tile(
            np.linspace(452.0, 470.0, seq_len, dtype=np.float32), (n_rows, 1)
        )
        ary_i = rng.uniform(0.5, 2.5, size=(n_rows, seq_len)).astype(np.float32)
        df_meta = pd.DataFrame(
            {
                "spectrum_index": np.arange(n_rows),
                "measurement_id": [
                    f"PMG_QC-TiN_RCP-M-K4-{i:05d}" for i in range(n_rows)
                ],
                "subject": ["PMG_QC", "PMG_QC", "PMG_E", "PMG_E"],
                "tool": ["K4"] * n_rows,
                "target_tool": ["J5"] * n_rows,
                "t7_code": ["T7_001", "T7_001", "T7_001", "T7_002"],
                "time": pd.date_range(
                    "2026-01-01", periods=n_rows, freq="6h"
                ),
                "die": [0, 0, 0, 0],
                "region": ["Ti2p"] * n_rows,
                "split": ["train", "train", "val", "test"],
            }
        )
        prep = utility.preprocess(
            SpectralDataBundle(ary_i, ary_e, df_meta).validate()
        )
        prep_scaled = utility.preprocess(
            SpectralDataBundle(
                ary_i * np.float32(scale_c), ary_e.copy(), df_meta.copy()
            ).validate()
        )
        self.assertEqual(
            prep.bundle.df_meta["t7_elapsed_hours"].tolist(),
            [0.0, 6.0, 12.0, 0.0],
        )
        film_cfg = prep.encoding_spec.merge_into(
            make_film_config(hardware_only=True, encode_t7_elapsed_time=True)
        )
        for model_type in sorted(ONE_HOMO_MODEL_TYPES):
            with self.subTest(model_type=model_type):
                torch.manual_seed(17)
                model_cfg = {
                    **film_cfg,
                    "use_film": True,
                    "use_batch_norm": False,
                    "dropout": 0.0,
                    "padding_mode": "reflect",
                    "kernel_size": 3,
                    "num_layers": 2,
                    "depth": 2,
                    "resnet_channel": 8,
                    "unet_channel": 8,
                    "aspp_backbone_channel": 8,
                    "aspp_channel": 8,
                    "multi_grid": [1, 2, 4],
                    "aspp_rates": [2, 4, 6],
                    "micro_refinement_type": "none",
                }
                model = models.instantiate_model(
                    model_type, seq_len=seq_len, config=model_cfg
                )
                film_gen = getattr(model, "film_gen", None)
                assert film_gen is not None
                with torch.no_grad():
                    for proj in (*film_gen.gamma_projs, *film_gen.beta_projs):
                        proj.weight.normal_(mean=0.0, std=0.05)
                pred_cfg = {
                    "source_tool": "K4",
                    "target_tool": "J5",
                    "clamp_non_negative": False,
                    "batch_size": 2,
                }
                pred = models.predict_spectra(
                    model, prep.bundle, config=pred_cfg
                )
                pred_scaled = models.predict_spectra(
                    model, prep_scaled.bundle, config=pred_cfg
                )
                np.testing.assert_allclose(
                    pred_scaled.ary_intensity,
                    pred.ary_intensity * np.float32(scale_c),
                    rtol=1e-4,
                    atol=1e-4,
                )


if __name__ == "__main__":
    unittest.main()
