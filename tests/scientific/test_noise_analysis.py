"""Unit tests for denoise package noise estimation and filtering routines."""

import unittest

import numpy as np
import pandas as pd

from denoise import (
    compute_gp_hyperparameter_convergence_data,
    create_mean_and_confidence_curves,
    denoise_regional_spectra,
    denoise_spectrum_fourier,
    denoise_spectrum_savgol,
    denoise_spectrum_wavelet,
    fit_regional_spectrum_by_gp,
    perform_spectral_noise_analysis,
)
from schemas.bundle import SpectralDataBundle

_FAST = {"training": {"num_iterations": 12, "learning_rate": 0.1}, "show_progress": False}


def _make_data(
    noise_levels: dict[str, float], n_points: int = 48, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build canonical 2-region x 2-die test dataset."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    intensity: list[np.ndarray] = []
    energy: list[np.ndarray] = []
    for m_idx, (split, tool) in enumerate([("train", "J4"), ("test", "J5"), (None, "J4")]):
        for die in range(2):
            for region, center in (("Ti2p", 460.0), ("O1s", 530.0)):
                grid = np.linspace(center - 10, center + 10, n_points)
                clean = 1.0 + 3.0 * np.exp(-((grid - center) ** 2) / (2 * 1.2**2))
                intensity.append(clean + rng.normal(0, noise_levels[region], n_points))
                energy.append(grid)
                rows.append(
                    {
                        "spectrum_index": len(rows),
                        "measurement_id": f"M{m_idx}",
                        "tool": tool,
                        "time": pd.Timestamp("2026-01-01") + pd.Timedelta(days=m_idx),
                        "die": die,
                        "region": region,
                        "split": split,
                    }
                )
    return np.array(intensity), np.array(energy), pd.DataFrame(rows)


class TestNoiseAnalysisAndDenoising(unittest.TestCase):
    """Test suite for GP noise modeling, deterministic filtering, and orchestration."""

    def test_gp_noise_estimation_and_confidence(self) -> None:
        """Verify GP fit estimates noise level and latent vs observation bounds."""
        ary_i, ary_e, _ = _make_data({"Ti2p": 0.05, "O1s": 0.05})
        for noise_model in ("homoscedastic", "poisson_scaled"):
            with self.subTest(noise_model=noise_model):
                cfg = {**_FAST, "noise_model": noise_model}
                model = fit_regional_spectrum_by_gp(ary_i[0], ary_e[0], cfg)
                mean, half = create_mean_and_confidence_curves(model, ary_e[0], cfg)
                self.assertEqual(mean.shape, ary_e[0].shape)
                self.assertTrue((half > 0).all())

        model = fit_regional_spectrum_by_gp(ary_i[0], ary_e[0], _FAST)
        _, obs = create_mean_and_confidence_curves(model, ary_e[0], {"confidence_type": "observation"})
        _, lat = create_mean_and_confidence_curves(model, ary_e[0], {"confidence_type": "latent"})
        self.assertTrue((obs >= lat).all())
        self.assertGreater(obs.mean(), lat.mean())

    def test_deterministic_denoising_methods(self) -> None:
        """Table-driven test for Savitzky-Golay, Wavelet, and Fourier denoising."""
        rng = np.random.default_rng(42)
        energy = np.linspace(450.0, 470.0, 100)
        clean = 100.0 + 500.0 * np.exp(-((energy - 460.0) ** 2) / (2 * 1.5**2))
        noisy = clean + rng.normal(0.0, 20.0, energy.size)
        raw_rmse = float(np.sqrt(np.mean((noisy - clean) ** 2)))

        sig_sg, _, (_, snr_sg, _) = denoise_spectrum_savgol(noisy, energy, {"window_length": 11, "polynomial_order": 3})
        self.assertLess(float(np.sqrt(np.mean((sig_sg - clean) ** 2))), raw_rmse)
        self.assertGreater(snr_sg, 5.0)

        for tt in ("stationary", "discrete"):
            with self.subTest(wavelet=tt):
                sig_wv, _, (_, snr_wv, _) = denoise_spectrum_wavelet(
                    noisy, energy, {"transform_type": tt, "wavelet_name": "sym4", "decomposition_level": 2}
                )
                self.assertLess(float(np.sqrt(np.mean((sig_wv - clean) ** 2))), raw_rmse)
                self.assertGreater(snr_wv, 5.0)

        for ft in ("dct", "butterworth"):
            with self.subTest(fourier=ft):
                sig_ft, _, (_, snr_ft, _) = denoise_spectrum_fourier(
                    noisy, energy, {"filter_type": ft, "cutoff_ratio": 0.25}
                )
                self.assertLess(float(np.sqrt(np.mean((sig_ft - clean) ** 2))), raw_rmse)
                self.assertGreater(snr_ft, 5.0)

    def test_orchestration_and_selective_denoising(self) -> None:
        """Verify perform_spectral_noise_analysis and selective region masking."""
        ary_i, ary_e, df_meta = _make_data({"Ti2p": 0.02, "O1s": 0.2})
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta)
        noise_res = perform_spectral_noise_analysis(bundle, {"method": "savgol", "show_progress": False})
        sig, df_out = noise_res.ary_signal, noise_res.bundle.df_meta
        self.assertEqual(sig.shape, (8, 48))
        analysed = df_out[df_out["noise_analysis_index"].notna()]
        by_reg = analysed.groupby("region")[["gp_noise_sigma", "gp_snr"]].mean()
        self.assertGreater(by_reg.loc["O1s", "gp_noise_sigma"], by_reg.loc["Ti2p", "gp_noise_sigma"])

        raw_backup = ary_i.copy()
        den_res = denoise_regional_spectra(bundle, {"apply_denoise": False, "regions": ["Ti2p"], "method": "savgol"})
        np.testing.assert_array_equal(den_res.bundle_active.ary_intensity, raw_backup)
        np.testing.assert_array_equal(den_res.bundle_non_denoised.ary_intensity, raw_backup)
        den = den_res.bundle_denoised.ary_intensity
        ti_mask = (df_meta["region"] == "Ti2p").to_numpy()
        self.assertFalse(np.allclose(den[ti_mask], raw_backup[ti_mask]))
        self.assertTrue(np.allclose(den[~ti_mask], raw_backup[~ti_mask]))

    def test_defensive_error_handling(self) -> None:
        """Table-driven test for invalid noise and denoise configurations."""
        ary_i, ary_e, df_meta = _make_data({"Ti2p": 0.05, "O1s": 0.05})
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta)
        with self.assertRaises(ValueError):
            denoise_spectrum_savgol(ary_i[0], ary_e[0], {"window_length": 10})
        with self.assertRaises(ValueError):
            denoise_spectrum_fourier(ary_i[0], ary_e[0], {"cutoff_ratio": 1.5})
        with self.assertRaises(ValueError):
            perform_spectral_noise_analysis(bundle, {**_FAST, "regions": ["BadRegion"]})

    def test_gp_hyperparameter_convergence_data_contract(self) -> None:
        """Verify compute_gp_hyperparameter_convergence_data trace structure."""
        ary_i, ary_e, df_meta = _make_data({"Ti2p": 0.05, "O1s": 0.05})
        bundle = SpectralDataBundle(ary_i, ary_e, df_meta)
        mid = str(df_meta[df_meta["split"] == "train"]["measurement_id"].iloc[0])
        conv = compute_gp_hyperparameter_convergence_data(
            bundle,
            {"measurement_id": mid, "die": 0, "regions": ["Ti2p"], "training": {"num_iterations": 2}},
        )
        self.assertEqual(conv.measurement_id, mid)
        self.assertEqual(conv.regions, ("Ti2p",))
        self.assertEqual(conv.num_iterations, 2)
        for key in ("loss", "noise_sigma", "lengthscale"):
            self.assertEqual(len(conv.traces["Ti2p"][key]), 2)

    def test_fourier_comparison_matches_rolloff_cutoff_ev_and_seed(self) -> None:
        """Fourier comparison honors rolloff_type, cutoff_ev, and seed determinism (M5)."""
        from denoise.common import select_spectra
        from denoise.comparison import _compute_fourier_filter_entry, _resolve_comparison_selector

        energy = np.linspace(450.0, 460.0, 51)
        raw = 10.0 + 50.0 * np.exp(-0.5 * ((energy - 455.0) / 0.8) ** 2)
        freqs = np.arange(len(raw)) / max(len(raw) - 1, 1)
        phys_freqs = np.arange(len(raw)) / len(raw)
        entry_gauss = _compute_fourier_filter_entry(
            raw,
            energy,
            freqs,
            phys_freqs,
            {"filter_type": "dct", "rolloff_type": "gaussian", "cutoff_ev": 1.0},
        )
        expected_ratio = (2.0 * float(energy[1] - energy[0])) / 1.0
        np.testing.assert_allclose(
            entry_gauss.response,
            np.exp(-0.5 * (freqs / expected_ratio) ** 2),
            rtol=1e-10,
            atol=1e-12,
        )
        entry_bw = _compute_fourier_filter_entry(
            raw,
            energy,
            freqs,
            phys_freqs,
            {"filter_type": "butterworth", "cutoff_ratio": 0.25, "filter_order": 3},
        )
        self.assertEqual(entry_bw.marker, 0.25)
        self.assertEqual(len(entry_bw.response), len(raw))

        df_meta = pd.DataFrame(
            {
                "spectrum_index": [0, 1, 2],
                "measurement_id": ["M0", "M1", "M2"],
                "die": [0, 0, 0],
                "region": ["Ti2p", "Ti2p", "Ti2p"],
                "split": ["train", "val", "test"],
            }
        )
        sel_a = _resolve_comparison_selector(df_meta, {"die": 0, "region": "Ti2p"}, seed=123)
        sel_b = _resolve_comparison_selector(df_meta, {"die": 0, "region": "Ti2p"}, seed=123)
        self.assertEqual(sel_a["measurement_id"], sel_b["measurement_id"])

        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            select_spectra(df_meta, {"splits": []})


if __name__ == "__main__":
    unittest.main()
