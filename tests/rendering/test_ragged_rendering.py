"""Lightweight rendering tests for variable-length NaN-padded bundles."""

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import utility
from tests.contracts.test_fixed_de_pipeline import _make_fixed_de_config
from visualization.plot_noise_analysis import plot_denoise_spectrum_comparison
from visualization.plot_split_distribution import (
    plot_split_spectrum_distribution,
)


class TestRaggedBundleRendering(unittest.TestCase):
    """Verify Stage 14 renderers handle NaN-padded fixed-dE bundles cleanly."""

    def test_split_and_denoise_plots_handle_ragged_bundle(self) -> None:
        """Split distribution and denoise overlay render without NaN crashes."""
        cfg = _make_fixed_de_config(delta_e_ev=0.25)
        raw = utility.generate_pseudo_measurements(cfg)
        paired = utility.pair_source_target_spectra(
            raw,
            {
                "source_tool": "K4",
                "target_tool": "J5",
                "material": "all",
                "time_threshold_hours": 1000.0,
            },
        )
        split_res = utility.split_measurement_sessions(
            paired,
            {
                "method": "random",
                "train_ratio": 0.5,
                "val_ratio": 0.5,
                "test_ratio": 0.0,
                "seed": 3,
                "source_tool": "K4",
                "target_tool": "J5",
            },
        )
        bundle = split_res.bundle

        fig_split, _ = plot_split_spectrum_distribution(
            bundle, {"die": 0, "show": False}
        )
        try:
            self.assertIsNotNone(fig_split)
        finally:
            plt.close(fig_split)

        fig_den, _ = plot_denoise_spectrum_comparison(
            (bundle.ary_intensity, bundle.ary_intensity),
            bundle.ary_energy,
            bundle.df_meta,
            {"die": 0, "show": False},
        )
        try:
            self.assertIsNotNone(fig_den)
        finally:
            plt.close(fig_den)


if __name__ == "__main__":
    unittest.main()
