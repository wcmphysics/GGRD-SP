"""Compact rendering smoke tests relocated from scientific and contract suites."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from denoise import (
    compute_denoise_comparison_data,
    denoise_regional_spectra,
)
from models.gp_flux import run_gp_flux_pipeline
from schemas.bundle import SpectralDataBundle
from schemas.contracts import GPFluxResult, GPHyperparameterConvergenceResult
from utility.flux_and_intensity import calculate_flux_and_intensity
from utility.pairing import pair_source_target_spectra
from utility.pseudo_measurement import generate_pseudo_measurements
from utility.quantification import (
    compare_denoised_atomic_percentages,
    compute_shirley_background_plot_data,
)
from utility.splitting import split_measurement_sessions
from visualization import (
    plot_atomic_percentage_distributions,
    plot_atomic_percentage_mae,
    plot_pairing_timeline,
    plot_regional_spectra,
    plot_shirley_background,
    plot_tool_comparison,
)
from visualization.plot_denoise_comparison import plot_denoise_comparison
from visualization.plot_gp_flux import (
    plot_gp_die_flux_timeline,
    plot_gp_flux_kernel_contributions,
)
from visualization.plot_intensity_timeline import (
    plot_flux_and_averaged_intensity_vs_time,
    plot_normalized_max_intensity_vs_time,
)
from visualization.plot_noise_analysis import (
    plot_denoise_atomic_percentage_mae,
    plot_denoise_spectrum_comparison,
    plot_gp_hyperparameter_convergence,
    plot_spectral_noise_analysis,
)


class TestStagePlotsSmoke(unittest.TestCase):
    """Lightweight figure/axes and error-guard checks across stage plotters."""

    bundle: SpectralDataBundle
    gp_res: GPFluxResult

    @classmethod
    def setUpClass(cls) -> None:
        raw = generate_pseudo_measurements(
            {
                "materials": {"TiAlC": {"regions": ["Al2p", "Ti2p"]}},
                "recipes": {"RCP_A": {"Al2p": (70.0, 78.0), "Ti2p": (452.0, 470.0)}},
                "material_recipes": {"TiAlC": {"RCP_A": {"J4": 3, "J5": 3}}},
                "n_die": 2,
                "n_points": 24,
                "seed": 42,
            }
        )
        meta = calculate_flux_and_intensity(raw.ary_intensity, raw.ary_energy, raw.df_meta)
        paired = pair_source_target_spectra(
            SpectralDataBundle(raw.ary_intensity, raw.ary_energy, meta),
            {"source_tool": "J4", "target_tool": "J5", "time_threshold_hours": 12.0, "material": "all"},
        )
        split_res = split_measurement_sessions(
            paired,
            {"source_tool": "J4", "target_tool": "J5", "train_ratio": 0.5, "val_ratio": 0.25, "test_ratio": 0.25},
        )
        cls.bundle = split_res.bundle
        cls.gp_res = run_gp_flux_pipeline(
            cls.bundle.df_meta,
            {"training": {"num_iterations": 2, "learning_rate": 0.05}, "plot": {"plot_die": 0}},
        )

    def setUp(self) -> None:
        self._rc_patch = patch.dict(plt.rcParams, {"figure.dpi": 50, "savefig.dpi": 50})
        self._rc_patch.start()

    def tearDown(self) -> None:
        plt.close("all")
        self._rc_patch.stop()

    def test_pseudo_pairing_and_timeline_plots(self) -> None:
        """Smoke check regional spectra, tool comparison, pairing, and intensity."""
        ai, ae, dm = self.bundle.ary_intensity, self.bundle.ary_energy, self.bundle.df_meta
        _, ax_r = plot_regional_spectra(ai, ae, dm, plot_config={"filters": {"tool": "J4", "region": "Al2p"}})
        self.assertGreaterEqual(len(ax_r.lines), 1)
        _, ax_t = plot_tool_comparison(ai, ae, dm, plot_config={"region": "Al2p", "die": 0, "tools": ["J4", "J5"]})
        self.assertEqual(len(ax_t.lines), 2)
        with self.assertRaises(ValueError):
            plot_tool_comparison(ai, ae, dm, plot_config={"tools": ["J4"]})

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "pairing.png"
            fig_p, ax_p = plot_pairing_timeline(
                dm,
                plot_config={"show": False, "source_tool": "J4", "target_tool": "J5", "save_path": str(out_path)},
            )
            self.assertIsNotNone(fig_p)
            self.assertGreaterEqual(len(ax_p.get_yticklabels()), 2)
            self.assertTrue(out_path.is_file())
        with self.assertRaises(KeyError):
            plot_pairing_timeline(pd.DataFrame({"dummy": [1, 2]}))

        fig_f, axes_f = plot_flux_and_averaged_intensity_vs_time(dm)
        fig_n, ax_n = plot_normalized_max_intensity_vs_time(ai, dm)
        self.assertIsNotNone(fig_f)
        self.assertEqual(len(axes_f), 2)
        self.assertIsNotNone(fig_n)
        self.assertIsNotNone(ax_n)

    def test_quantification_plots_and_guards(self) -> None:
        """Smoke check Shirley overlays, atomic-% distributions, and MAE plots."""
        single = compute_shirley_background_plot_data(self.bundle, {"region": "Ti2p", "die": 0})
        _, ax_s = plot_shirley_background(single, plot_config={"show": False})
        self.assertEqual(len(ax_s.lines), 2)
        multi = compute_shirley_background_plot_data(self.bundle, {"die": 0})
        _, axes_m = plot_shirley_background(multi, plot_config={"show": False})
        self.assertIsNotNone(axes_m)

        df_samples = pd.DataFrame(
            [
                {
                    "split": "train", "element": "Al", "die": 0,
                    "target_atomic_percentage": 30.5, "predicted_atomic_percentage": 31.0,
                    "diff_atomic_percentage": 0.5, "abs_diff_atomic_percentage": 0.5,
                },
                {
                    "split": "test", "element": "Ti", "die": 0,
                    "target_atomic_percentage": 69.5, "predicted_atomic_percentage": 69.0,
                    "diff_atomic_percentage": -0.5, "abs_diff_atomic_percentage": 0.5,
                },
            ]
        )
        _, (ax_abs, ax_diff) = plot_atomic_percentage_distributions(df_samples, plot_config={"show": False})
        self.assertIn("Atomic % Distribution", ax_abs.get_title())
        self.assertIn("Difference Distribution", ax_diff.get_title())
        _, (ax_strip, ax_ecdf) = plot_atomic_percentage_mae(df_samples, plot_config={"show": False})
        self.assertIn("Sample Absolute Errors", ax_strip.get_title())
        self.assertIn("Empirical Cumulative Error", ax_ecdf.get_title())
        with self.assertRaises(ValueError):
            plot_atomic_percentage_distributions(pd.DataFrame())
        with self.assertRaises(KeyError):
            plot_atomic_percentage_mae(pd.DataFrame({"split": ["train"]}))

    def test_gp_flux_plots_reuse_cache_and_fail_fast(self) -> None:
        """Smoke check GP timeline/kernel plots reuse cache and reject uncached dies."""
        cfg = {"plot": {"plot_die": 0}}
        with patch("models.gp_flux_analysis.predict_gp_die_flux") as mock_pred:
            fig_tl, (ax_s, _) = plot_gp_die_flux_timeline(self.gp_res, cfg)
            fig_k, _ = plot_gp_flux_kernel_contributions(self.gp_res, cfg)
            self.assertEqual(mock_pred.call_count, 0)
        self.assertIsNotNone(fig_tl)
        self.assertIsNotNone(fig_k)
        self.assertIn("Die 0", ax_s.get_title())
        with self.assertRaisesRegex(ValueError, "plot_die=1"):
            plot_gp_die_flux_timeline(self.gp_res, {"plot": {"plot_die": 1}})
        empty_res = GPFluxResult(
            models={}, datasets={}, config=self.gp_res.config, plot_data={}, df_metrics=pd.DataFrame()
        )
        _, axes_empty = plot_gp_flux_kernel_contributions(empty_res, cfg)
        self.assertEqual(axes_empty, ())

    def test_noise_convergence_and_denoise_comparison_plots(self) -> None:
        """Smoke check noise, convergence, and denoise comparison plots."""
        ai, ae, dm = self.bundle.ary_intensity, self.bundle.ary_energy, self.bundle.df_meta
        mid = str(dm[dm["split"] == "train"]["measurement_id"].iloc[0])
        den_res = denoise_regional_spectra(self.bundle, {"regions": ["Ti2p"], "method": "savgol"})
        _, axes = plot_denoise_spectrum_comparison(
            (den_res.bundle_non_denoised.ary_intensity, den_res.bundle_denoised.ary_intensity),
            ae, dm, {"die": 0},
        )
        self.assertEqual(len(axes.ravel()[0].get_lines()), 2)
        df_ap, _ = compare_denoised_atomic_percentages(
            den_res.bundle_non_denoised,
            den_res.bundle_denoised,
            config={"rsf_table": {"Ti2p": 2.001, "Al2p": 0.537}},
        )
        fig_box, _ = plot_denoise_atomic_percentage_mae(df_ap)
        self.assertIsNotNone(fig_box)

        conv_data = GPHyperparameterConvergenceResult(
            measurement_id=mid,
            die=0,
            regions=("Ti2p",),
            traces={
                "Ti2p": {
                    "loss": [1.2, 0.9],
                    "noise_sigma": [0.06, 0.05],
                    "lengthscale": [1.1, 1.0],
                }
            },
            num_iterations=2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_file = os.path.join(tmp, "conv.png")
            fig_c = plot_gp_hyperparameter_convergence(conv_data, {"save_path": save_file, "dpi": 40})
            self.assertIsNotNone(fig_c)
            self.assertTrue(os.path.exists(save_file))
        with self.assertRaises(ValueError):
            plot_gp_hyperparameter_convergence(
                GPHyperparameterConvergenceResult(
                    measurement_id=mid, die=0, regions=(), traces={}, num_iterations=5
                )
            )

        cmp_cfg = {
            "spectrum": {"measurement_id": mid, "die": 0, "region": "Ti2p"},
            "fourier": [{"filter_type": "dct", "cutoff_ratio": 0.2, "filter_order": 2}],
            "savgol": [{"window_length": 7, "polynomial_order": 2}],
            "wavelet": [
                {
                    "wavelet_name": "sym4", "decomposition_level": 2,
                    "threshold_rule": "universal", "threshold_scale": 1.0, "threshold_mode": "soft",
                }
            ],
        }
        cmp_res = compute_denoise_comparison_data(self.bundle, cmp_cfg)
        with tempfile.TemporaryDirectory() as tmp:
            plot_denoise_comparison(cmp_res, {"output_directory": tmp})
            self.assertEqual(
                set(os.listdir(tmp)),
                {"fourier_comparison.png", "savgol_comparison.png", "wavelet_comparison.png"},
            )

        df_noise = dm.copy()
        df_noise["noise_analysis_index"] = np.arange(len(df_noise))
        df_noise["gp_noise_sigma"] = 0.05
        df_noise["gp_snr"] = 20.0
        figs = plot_spectral_noise_analysis(
            (ai, ae, df_noise, ai, ai * 0.05),
            {"plots": ["noise_vs_time", "snr_by_region"]},
        )
        self.assertEqual(set(figs.keys()), {"noise_vs_time", "snr_by_region"})


if __name__ == "__main__":
    unittest.main()
