"""Unit tests for denoise package and noise visualization routines."""

import os
import tempfile
import unittest

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Non-interactive backend for testing

from denoise import (
    compute_denoise_comparison_data,
    compute_gp_hyperparameter_convergence_data,
    create_mean_and_confidence_curves,
    denoise_regional_spectra,
    denoise_spectrum_fourier,
    denoise_spectrum_savgol,
    denoise_spectrum_wavelet,
    fit_regional_spectrum_by_gp,
    perform_spectral_noise_analysis,
    trace_gp_hyperparameter_convergence,
)
from utility.bundle import SpectralDataBundle
from utility.contracts import GPHyperparameterConvergenceResult
from utility.quantification import compare_denoised_atomic_percentages
from visualization.plot_denoise_comparison import plot_denoise_comparison
from visualization.plot_noise_analysis import (
    plot_denoise_atomic_percentage_mae,
    plot_denoise_spectrum_comparison,
    plot_gp_hyperparameter_convergence,
    plot_spectral_noise_analysis,
)

_FAST = {"training": {"num_iterations": 40, "learning_rate": 0.1}, "show_progress": False}


def _make_data(
    noise_levels: dict[str, float], n_points: int = 100, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build canonical 2-region x 2-die test dataset."""
    rng = np.random.default_rng(seed)
    rows, intensity, energy = [], [], []
    for m_idx, (split, tool) in enumerate([("train", "J4"), ("test", "J5"), (None, "J4")]):
        for die in range(2):
            for region, center in (("Ti2p", 460.0), ("O1s", 530.0)):
                grid = np.linspace(center - 10, center + 10, n_points)
                clean = 1.0 + 3.0 * np.exp(-((grid - center) ** 2) / (2 * 1.2**2))
                intensity.append(clean + rng.normal(0, noise_levels[region], n_points))
                energy.append(grid)
                rows.append({
                    "spectrum_index": len(rows),
                    "measurement_id": f"M{m_idx}",
                    "tool": tool,
                    "time": pd.Timestamp("2026-01-01") + pd.Timedelta(days=m_idx),
                    "die": die,
                    "region": region,
                    "split": split,
                })
    return np.array(intensity), np.array(energy), pd.DataFrame(rows)


class TestNoiseAnalysisAndDenoising(unittest.TestCase):
    """Test suite for GP noise modeling, deterministic filtering, and pipeline orchestration."""

    def test_gp_noise_estimation_and_confidence(self) -> None:
        """Verify GP fit estimates noise level, confidence bounds, and respects latent vs observation mode."""
        ary_i, ary_e, _ = _make_data({"Ti2p": 0.05, "O1s": 0.05})
        for noise_model in ("homoscedastic", "poisson_scaled"):
            with self.subTest(noise_model=noise_model):
                cfg = {**_FAST, "noise_model": noise_model}
                model = fit_regional_spectrum_by_gp(ary_i[0], ary_e[0], cfg)
                mean, half = create_mean_and_confidence_curves(model, ary_e[0], cfg)
                self.assertEqual(mean.shape, ary_e[0].shape)
                self.assertTrue((half > 0).all())

        # Latent vs observation confidence intervals
        model = fit_regional_spectrum_by_gp(ary_i[0], ary_e[0], _FAST)
        _, obs = create_mean_and_confidence_curves(model, ary_e[0], {"confidence_type": "observation"})
        _, lat = create_mean_and_confidence_curves(model, ary_e[0], {"confidence_type": "latent"})
        self.assertTrue((obs >= lat).all())
        self.assertGreater(obs.mean(), lat.mean())

    def test_deterministic_denoising_methods(self) -> None:
        """Table-driven test for Savitzky-Golay, Wavelet, and Fourier denoising routines."""
        rng = np.random.default_rng(42)
        energy = np.linspace(450.0, 470.0, 100)
        clean = 100.0 + 500.0 * np.exp(-((energy - 460.0) ** 2) / (2 * 1.5**2))
        noisy = clean + rng.normal(0.0, 20.0, energy.size)
        raw_rmse = float(np.sqrt(np.mean((noisy - clean) ** 2)))

        # SavGol
        sig_sg, conf_sg, (sigma_sg, snr_sg, _) = denoise_spectrum_savgol(
            noisy, energy, {"window_length": 11, "polynomial_order": 3}
        )
        self.assertLess(float(np.sqrt(np.mean((sig_sg - clean) ** 2))), raw_rmse)
        self.assertGreater(snr_sg, 5.0)

        # Wavelet (discrete & stationary)
        for tt in ("stationary", "discrete"):
            with self.subTest(wavelet=tt):
                sig_wv, _, (_, snr_wv, _) = denoise_spectrum_wavelet(
                    noisy, energy, {"transform_type": tt, "wavelet_name": "sym4", "decomposition_level": 2}
                )
                self.assertLess(float(np.sqrt(np.mean((sig_wv - clean) ** 2))), raw_rmse)
                self.assertGreater(snr_wv, 5.0)

        # Fourier (DCT & Butterworth)
        for ft in ("dct", "butterworth"):
            with self.subTest(fourier=ft):
                sig_ft, _, (_, snr_ft, _) = denoise_spectrum_fourier(
                    noisy, energy, {"filter_type": ft, "cutoff_ratio": 0.25}
                )
                self.assertLess(float(np.sqrt(np.mean((sig_ft - clean) ** 2))), raw_rmse)
                self.assertGreater(snr_ft, 5.0)

    def test_orchestration_and_selective_denoising(self) -> None:
        """Verify perform_spectral_noise_analysis and selective region denoise masking."""
        ary_i, ary_e, df_meta = _make_data({"Ti2p": 0.02, "O1s": 0.2})
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta)
        noise_res = perform_spectral_noise_analysis(
            bundle, {"method": "savgol", "show_progress": False}
        )
        sig, df_out = noise_res.ary_signal, noise_res.bundle.df_meta
        self.assertEqual(sig.shape, (8, 100))
        analysed = df_out[df_out["noise_analysis_index"].notna()]
        by_reg = analysed.groupby("region")[["gp_noise_sigma", "gp_snr"]].mean()
        self.assertGreater(by_reg.loc["O1s", "gp_noise_sigma"], by_reg.loc["Ti2p", "gp_noise_sigma"])

        # Selective regional denoise and apply_denoise toggle
        raw_backup = ary_i.copy()
        den_res = denoise_regional_spectra(
            bundle, {"apply_denoise": False, "regions": ["Ti2p"], "method": "savgol"}
        )
        active_f = den_res.bundle_active.ary_intensity
        non_den = den_res.bundle_non_denoised.ary_intensity
        den = den_res.bundle_denoised.ary_intensity
        np.testing.assert_array_equal(active_f, raw_backup)
        np.testing.assert_array_equal(non_den, raw_backup)

        # Ti2p modified in den, O1s untouched
        ti_mask = (df_meta["region"] == "Ti2p").to_numpy()
        self.assertFalse(np.allclose(den[ti_mask], raw_backup[ti_mask]))
        self.assertTrue(np.allclose(den[~ti_mask], raw_backup[~ti_mask]))

    def test_defensive_error_handling(self) -> None:
        """Table-driven test for invalid noise and denoise configurations."""
        ary_i, ary_e, df_meta = _make_data({"Ti2p": 0.05, "O1s": 0.05})
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta)
        with self.assertRaises(ValueError):
            denoise_spectrum_savgol(ary_i[0], ary_e[0], {"window_length": 10})  # Even window
        with self.assertRaises(ValueError):
            denoise_spectrum_fourier(ary_i[0], ary_e[0], {"cutoff_ratio": 1.5})
        with self.assertRaises(ValueError):
            perform_spectral_noise_analysis(bundle, {**_FAST, "regions": ["BadRegion"]})


class TestNoiseVisualization(unittest.TestCase):
    """Test suite for convergence tracking and noise diagnostic plots."""

    @classmethod
    def setUpClass(cls) -> None:
        """Generate test data for noise plots."""
        cls.ary_i, cls.ary_e, cls.df_meta = _make_data({"Ti2p": 0.05, "O1s": 0.1})
        cls.df_meta["material"] = "NMG"

    def tearDown(self) -> None:
        """Close open matplotlib figures."""
        import matplotlib.pyplot as plt
        plt.close("all")

    def test_plot_spectral_noise_analysis_and_convergence(self) -> None:
        """Verify diagnostic multi-panel noise plots and GP parameter convergence tracing."""
        h = trace_gp_hyperparameter_convergence(
            self.ary_i[0], self.ary_e[0], {"training": {"num_iterations": 10, "learning_rate": 0.1}}
        )
        self.assertIn("loss", h)
        self.assertEqual(len(h["loss"]), 10)

        bundle = SpectralDataBundle(self.ary_i, self.ary_e, self.df_meta)
        with self.assertRaises(TypeError):
            plot_gp_hyperparameter_convergence(
                (self.ary_i, self.ary_e, self.df_meta),
            )
        with self.assertRaises(TypeError):
            plot_gp_hyperparameter_convergence(bundle)
        with self.assertRaises(ValueError):
            plot_gp_hyperparameter_convergence(
                GPHyperparameterConvergenceResult(
                    measurement_id="M0",
                    die=0,
                    regions=(),
                    traces={},
                    num_iterations=10,
                )
            )
        with self.assertRaisesRegex(ValueError, "must match"):
            plot_gp_hyperparameter_convergence(
                GPHyperparameterConvergenceResult(
                    measurement_id="M0",
                    die=0,
                    regions=("Ti2p",),
                    traces={"O1s": {"loss": [1.0], "noise_sigma": [0.1], "lengthscale": [1.0]}},
                    num_iterations=1,
                )
            )
        with self.assertRaisesRegex(ValueError, "expected 2"):
            plot_gp_hyperparameter_convergence(
                GPHyperparameterConvergenceResult(
                    measurement_id="M0",
                    die=0,
                    regions=("Ti2p",),
                    traces={"Ti2p": {"loss": [1.0], "noise_sigma": [0.1], "lengthscale": [1.0]}},
                    num_iterations=2,
                )
            )
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            compute_gp_hyperparameter_convergence_data(
                bundle,
                {"measurement_id": "M0", "die": 0, "regions": []},
            )
        with self.assertRaises(ValueError):
            compute_gp_hyperparameter_convergence_data(
                bundle,
                {"measurement_id": "M0", "die": 0, "training": {"num_iterations": 0}},
            )
        with self.assertRaisesRegex(KeyError, "die"):
            compute_gp_hyperparameter_convergence_data(
                bundle,
                {"measurement_id": "M0"},
            )
        df_unsplit = self.df_meta.copy()
        df_unsplit["split"] = "none"
        with self.assertRaisesRegex(ValueError, "No valid split session"):
            compute_gp_hyperparameter_convergence_data(
                SpectralDataBundle(self.ary_i, self.ary_e, df_unsplit),
                {"die": 0, "training": {"num_iterations": 5}},
            )
        conv_data = compute_gp_hyperparameter_convergence_data(
            bundle,
            {
                "measurement_id": "M0",
                "die": 0,
                "training": {"num_iterations": 10},
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_file = os.path.join(tmp, "convergence.png")
            fig = plot_gp_hyperparameter_convergence(
                conv_data,
                {"save_path": save_file},
            )
            self.assertIsInstance(fig, matplotlib.figure.Figure)
            self.assertTrue(os.path.exists(save_file))

    def test_denoise_comparison_compute_then_render(self) -> None:
        """Verify denoise comparison precomputation feeds pure renderer."""
        df_meta = self.df_meta.copy()
        df_meta["n_points"] = self.ary_i.shape[1]
        bundle = SpectralDataBundle(self.ary_i, self.ary_e, df_meta)
        cfg = {
            "spectrum": {"measurement_id": "M0", "die": 0, "region": "Ti2p"},
            "fourier": [
                {"filter_type": "dct", "cutoff_ratio": 0.2, "filter_order": 2}
            ],
            "savgol": [{"window_length": 7, "polynomial_order": 2}],
            "wavelet": [
                {
                    "wavelet_name": "sym4",
                    "decomposition_level": 2,
                    "threshold_rule": "universal",
                    "threshold_scale": 1.0,
                    "threshold_mode": "soft",
                }
            ],
        }
        result = compute_denoise_comparison_data(bundle, cfg)
        with self.assertRaisesRegex(ValueError, "non-empty list of configs"):
            compute_denoise_comparison_data(bundle, {**cfg, "savgol": []})
        with self.assertRaisesRegex(ValueError, "non-empty list of configs"):
            compute_denoise_comparison_data(bundle, {**cfg, "wavelet": []})
        with tempfile.TemporaryDirectory() as tmp:
            plot_denoise_comparison(result, {"output_directory": tmp})
            expected = {
                "fourier_comparison.png",
                "savgol_comparison.png",
                "wavelet_comparison.png",
            }
            created = set(os.listdir(tmp))
            self.assertEqual(created, expected)

    def test_plot_denoise_comparisons(self) -> None:
        """Verify raw vs denoised spectral comparison and atomic percentage MAE plots."""
        bundle = SpectralDataBundle(self.ary_i, self.ary_e, self.df_meta)
        den_res = denoise_regional_spectra(
            bundle, {"regions": ["Ti2p"], "method": "savgol"}
        )
        ary_raw = den_res.bundle_non_denoised.ary_intensity
        ary_den = den_res.bundle_denoised.ary_intensity
        fig_spec, axes = plot_denoise_spectrum_comparison(
            (ary_raw, ary_den), self.ary_e, self.df_meta, {"die": 0}
        )
        self.assertIsInstance(fig_spec, matplotlib.figure.Figure)
        lines = axes.ravel()[0].get_lines()
        self.assertEqual(len(lines), 2)

        df_samples, df_summary = compare_denoised_atomic_percentages(
            den_res.bundle_non_denoised,
            den_res.bundle_denoised,
            config={"rsf_table": {"Ti2p": 2.001, "O1s": 0.78, "Al2p": 0.537, "C1s": 0.296, "Cl2p": 0.891}},
        )
        fig_box, ax_box = plot_denoise_atomic_percentage_mae(df_samples)
        self.assertIsInstance(fig_box, matplotlib.figure.Figure)
        self.assertIsNotNone(ax_box)

    def test_plot_spectral_noise_analysis_save_dir(self) -> None:
        """Regression test: save_dir saves noise PNGs without NameError."""
        import tempfile
        from pathlib import Path
        from visualization.plot_noise_analysis import (
            plot_spectral_noise_analysis,
        )

        df_meta = self.df_meta.copy()
        df_meta["noise_analysis_index"] = np.arange(len(df_meta))
        df_meta["gp_noise_sigma"] = 0.05
        df_meta["gp_snr"] = 20.0
        with tempfile.TemporaryDirectory() as tmpdir:
            figs = plot_spectral_noise_analysis(
                (self.ary_i, self.ary_e, df_meta, self.ary_i, self.ary_i * 0.05),
                {
                    "plots": ["noise_vs_time", "snr_by_region"],
                    "save_dir": tmpdir,
                },
            )
            self.assertEqual(set(figs.keys()), {"noise_vs_time", "snr_by_region"})
            saved = {p.name for p in Path(tmpdir).glob("*.png")}
            self.assertEqual(saved, {"noise_vs_time.png", "snr_by_region.png"})

    def test_validate_spectrum_returns_named_tuple_in_canonical_order(self) -> None:
        """ValidatedSpectrum exposes (intensity, energy, spacing, ...)."""
        from denoise.common import ValidatedSpectrum, validate_spectrum

        energy = np.linspace(100.0, 110.0, 11)
        intensity = np.linspace(1.0, 5.0, 11)
        spec = validate_spectrum(intensity, energy, "test_spec")
        self.assertIsInstance(spec, ValidatedSpectrum)
        self.assertEqual(
            ValidatedSpectrum._fields,
            ("intensity", "energy", "point_spacing", "energy_range", "intensity_scale"),
        )
        np.testing.assert_array_equal(spec.intensity, intensity)
        np.testing.assert_array_equal(spec.energy, energy)
        self.assertAlmostEqual(spec.point_spacing, 1.0)
        self.assertAlmostEqual(spec.energy_range, 10.0)
        self.assertAlmostEqual(spec.intensity_scale, 5.0)


if __name__ == "__main__":
    unittest.main()
