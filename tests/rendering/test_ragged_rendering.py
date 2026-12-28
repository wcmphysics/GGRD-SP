"""Lightweight rendering tests for variable-length NaN-padded bundles."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import utility
from tests.contracts.test_fixed_de_pipeline import _make_fixed_de_config
from visualization.plot_energy_shift import (
    plot_energy_shift_diagnostics,
    plot_energy_shift_vs_binding_energy,
)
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
                "subject": "all",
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

    def test_energy_shift_diagnostics_renders_binding_energy_figure(self) -> None:
        """Verify plot_energy_shift_diagnostics returns 4 figures and saves BE plot."""
        df_shifts = pd.DataFrame(
            {
                "subject": ["PMG_QC", "PMG_QC", "PMG_QC", "PMG_E", "PMG_E", "PMG_E"],
                "region": ["Si2p", "Ti2p", "O1s", "Si2p", "Ti2p", "O1s"],
                "time": pd.to_datetime(
                    [
                        "2026-01-01 00:00:00",
                        "2026-01-01 00:00:00",
                        "2026-01-01 00:00:00",
                        "2026-01-02 00:00:00",
                        "2026-01-02 00:00:00",
                        "2026-01-02 00:00:00",
                    ]
                ),
                "die": [0, 0, 0, 0, 0, 0],
                "source_peak_energy": [99.5, 455.2, 530.4, 99.6, 455.3, 530.5],
                "target_peak_energy": [99.6, 455.8, 531.2, 99.7, 455.9, 531.3],
                "delta_e": [0.1, 0.6, 0.8, 0.1, 0.6, 0.8],
            }
        )
        fig_single = plot_energy_shift_vs_binding_energy(
            df_shifts, {"show": False}
        )
        try:
            self.assertIsNotNone(fig_single)
        finally:
            plt.close(fig_single)

        with tempfile.TemporaryDirectory() as tmpdir:
            be_path = Path(tmpdir) / "energy_shift_vs_binding_energy.png"
            fig_saved = plot_energy_shift_vs_binding_energy(
                df_shifts, {"save_path": str(be_path), "show": False}
            )
            try:
                self.assertTrue(be_path.is_file())
            finally:
                plt.close(fig_saved)

            with (
                patch(
                    "visualization.plot_energy_shift.plot_energy_shift_vs_time",
                    return_value="fig_time",
                ) as mock_time,
                patch(
                    "visualization.plot_energy_shift.plot_energy_shift_vs_die",
                    return_value="fig_die",
                ) as mock_die,
                patch(
                    "visualization.plot_energy_shift.plot_target_vs_source_peak_energy",
                    return_value="fig_scatter",
                ) as mock_scatter,
                patch(
                    "visualization.plot_energy_shift.plot_energy_shift_vs_binding_energy",
                    return_value="fig_be",
                ) as mock_be,
            ):
                figs = plot_energy_shift_diagnostics(
                    df_shifts, {"output_dir": tmpdir, "show": False}
                )
            self.assertEqual(
                figs, ["fig_time", "fig_die", "fig_scatter", "fig_be"]
            )
            self.assertEqual(mock_time.call_count, 1)
            self.assertEqual(mock_die.call_count, 1)
            self.assertEqual(mock_scatter.call_count, 1)
            self.assertEqual(
                mock_be.call_args.args[1]["save_path"],
                f"{tmpdir}/energy_shift_vs_binding_energy.png",
            )
            plt.close("all")


if __name__ == "__main__":
    unittest.main()
