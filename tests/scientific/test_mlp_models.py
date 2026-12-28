"""Scientific tests for MLP / Basis-MLP models and fixed-dE pipeline parity."""

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

import denoise
import models
import utility
from models.mlp import (
    BasisMLP1D,
    BasisMLP1Homo1D,
    ResidualMLP1D,
    ResidualMLP1Homo1D,
)
from schemas.bundle import SpectralDataBundle
from schemas.stage_contracts import freeze_config
from tests.helpers import make_film_config
from utility.flux_and_intensity import trapezoid_integral
from utility.shirley import calculate_shirley_background


def _make_fixed_de_mini_config(model_type: str, *, use_sw: bool) -> dict[str, Any]:
    """Build a small seeded fixed-delta_e_ev multi-length pipeline config."""
    cfg = utility.load_config("experiments/pmg_pmg_e.yaml", base_dir="config")
    cfg["global"]["model_type"] = model_type
    cfg["global"]["use_sliding_window"] = use_sw
    cfg["data_generation"]["seed"] = 17
    cfg["data_generation"]["delta_e_ev"] = 0.25
    cfg["data_generation"]["n_die"] = 2
    cfg["data_generation"]["subject_recipes"] = {
        "PMG_QC": {"TiN_RCP": {"K4": 4, "J5": 4}},
        "PMG_E": {"TiN_RCP": {"K4": 2, "J5": 2}},
    }
    cfg["splitting"]["seed"] = 17
    cfg["noise_analysis"]["method"] = "savgol"
    cfg["noise_analysis"]["show_progress"] = False
    cfg["gp_flux"]["kernel"]["die"]["num_dies"] = 2
    cfg["gp_flux"]["training"]["num_iterations"] = 5
    cfg["training"]["model_type"] = model_type
    cfg["training"]["use_sliding_window"] = use_sw
    cfg["training"]["train_config"]["epochs"] = 2
    cfg["training"]["train_config"]["mlp_hidden_dim"] = 32
    cfg["training"]["train_config"]["mlp_num_layers"] = 2
    cfg["training"]["train_config"]["basis_modes"] = 16
    cfg["training"]["train_config"]["verbose"] = False
    cfg["training"]["train_config"]["use_film"] = False
    cfg["training"]["train_config"]["use_batch_norm"] = False
    cfg["dataset"]["use_sliding_window"] = use_sw
    cfg["dataset"]["unified_window_size_ev"] = 6.0
    cfg["dataset"]["unified_window_stride_ev"] = 2.0
    cfg["bayesian_opt"]["use_bayesian_opt"] = False
    return cfg


def _run_stages_1_to_13(cfg: dict[str, Any], run_dir: Path) -> tuple[Any, ...]:
    """Execute pipeline Stages 1-13 and return key stage outputs."""
    torch.manual_seed(123)
    np.random.seed(123)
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
    return s1, s5, s10, s12, s13


class TestMLPModelsAndFixedDeParity(unittest.TestCase):
    """Verify MLP / Basis-MLP properties and fixed-dE numerical parity."""

    def test_one_homogeneity_across_scales_for_mlp_and_basis_mlp(self) -> None:
        """mlp_1homo and basis_mlp_1homo satisfy f(c*x) == c*f(x) for c > 0."""
        torch.manual_seed(0)
        x = torch.rand(4, 1, 32) + 0.1
        film_cfg = make_film_config(hardware_only=True)
        for cls, extra in (
            (ResidualMLP1Homo1D, {}),
            (BasisMLP1Homo1D, {"basis_modes": 16}),
        ):
            model = cls(
                32,
                {
                    **film_cfg,
                    "mlp_hidden_dim": 24,
                    "mlp_num_layers": 3,
                    "use_batch_norm": False,
                    "use_film": False,
                    **extra,
                },
            )
            # Perturb zero-initialized output head so delta branch is active.
            with torch.no_grad():
                model.trunk.out_proj.weight.normal_(0.0, 0.05)
            model.eval()
            with torch.no_grad():
                y_base = model(x)
                for scale_c in (0.1, 3.7, 10.0):
                    y_scaled = model(x * scale_c)
                    max_err = float(
                        torch.max(torch.abs(y_scaled - y_base * scale_c)).item()
                    )
                    self.assertLess(
                        max_err, 1e-5, msg=f"{cls.__name__} c={scale_c}"
                    )

    def test_basis_mlp_handles_length_shorter_than_modes_and_mlp_rejects_mismatch(self) -> None:
        """BasisMLP pads modes when L < basis_modes; ResidualMLP rejects mismatch."""
        basis_model = BasisMLP1D(
            12, {"basis_modes": 32, "mlp_hidden_dim": 16, "mlp_num_layers": 2}
        )
        for seq_len in (12, 32, 73):
            out = basis_model(torch.rand(2, 1, seq_len))
            self.assertEqual(tuple(out.shape), (2, 1, seq_len))
        self.assertGreater(float(basis_model.get_l2_regularization().item()), 0.0)

        mlp_model = ResidualMLP1D(
            20, {"mlp_hidden_dim": 16, "mlp_num_layers": 2}
        )
        with self.assertRaisesRegex(ValueError, "use_sliding_window"):
            mlp_model(torch.rand(2, 1, 30))

    def test_nan_padded_flux_rms_and_shirley_match_unpadded(self) -> None:
        """NaN-padded 2D integrals, RMS, and Shirley areas match unpadded 1D math."""
        cfg = _make_fixed_de_mini_config("basis_mlp", use_sw=False)
        raw = utility.generate_pseudo_measurements(cfg["data_generation"])
        paired = utility.pair_source_target_spectra(raw, cfg["pairing"])
        split_res = utility.split_measurement_sessions(paired, cfg["splitting"])
        quant_res = utility.populate_bundle_quantification_columns(
            split_res.bundle, cfg["quantification"], tier="raw"
        )
        prep = utility.preprocess(quant_res, config=cfg)

        # Compare first row per region against unpadded 1D trapezoid and Shirley.
        for _, grp in prep.bundle.df_meta.groupby("region"):
            row = grp.iloc[0]
            idx = int(row["spectrum_index"])
            i_1d, e_1d = prep.bundle.valid_row(idx)
            expected_flux = float(abs(float(trapezoid_integral(i_1d, e_1d))))
            np.testing.assert_allclose(
                float(row["total_flux_single_region"]),
                expected_flux,
                rtol=1e-5,
            )
            _, expected_area = calculate_shirley_background(
                i_1d,
                e_1d,
                {**cfg["quantification"], "region": str(row["region"])},
            )
            np.testing.assert_allclose(
                float(row["area_raw"]), expected_area, rtol=1e-5
            )

        # Verify source-train RMS matches concatenated valid 1D arrays exactly.
        norm_res = utility.normalize_spectral_data(
            prep.bundle, cfg["normalization"]
        )
        rms_padded = utility.fit_intensity_standardization(
            norm_res.bundle, cfg["standardization"]
        )
        src_train = norm_res.bundle.df_meta[
            (norm_res.bundle.df_meta["split"] == "train")
            & (norm_res.bundle.df_meta["tool"] == "K4")
        ]
        all_valid = np.concatenate(
            [
                norm_res.bundle.valid_row(int(i))[0].astype(np.float64)
                for i in src_train["spectrum_index"]
            ]
        )
        rms_unpadded = float(np.sqrt(np.mean(np.square(all_valid))))
        np.testing.assert_allclose(rms_padded, rms_unpadded, rtol=1e-7)

    def test_end_to_end_fixed_de_patch_mlp_and_basis_mlp(self) -> None:
        """Both Patch-MLP (SW) and Basis-MLP (full-region) run Stages 1-13 cleanly."""
        for model_type, use_sw in (("mlp_1homo", True), ("basis_mlp_1homo", False)):
            with self.subTest(model_type=model_type, use_sw=use_sw):
                cfg = _make_fixed_de_mini_config(model_type, use_sw=use_sw)
                with tempfile.TemporaryDirectory() as tmpdir:
                    s1, _s5, s10, s12, s13 = _run_stages_1_to_13(
                        cfg, Path(tmpdir)
                    )
                self.assertEqual(s1.ary_intensity.shape[1], s10.ary_intensity.shape[1])
                self.assertTrue(
                    bool(np.all(np.isfinite(s12.df_summary_1st["peak_error_percentage_mean"])))
                )
                self.assertTrue(
                    bool(np.all(np.isfinite(s13.df_atomic_summary_1st["mae"])))
                )
                self.assertIsInstance(s10, SpectralDataBundle)

    def test_fixed_length_mlp_rejects_multilength_full_region_training(self) -> None:
        """mlp without sliding windows fails loudly on multi-length bundles."""
        cfg = _make_fixed_de_mini_config("mlp", use_sw=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "use_sliding_window"):
                _run_stages_1_to_13(cfg, Path(tmpdir))


if __name__ == "__main__":
    unittest.main()
