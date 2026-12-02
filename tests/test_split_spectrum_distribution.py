"""Unit tests for split-level regional spectrum distribution plotting."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from visualization.dispatcher import dispatch_visualizations
from visualization.plot_split_distribution import (
    SPLIT_COLORS,
    plot_split_spectrum_distribution,
)


def _make_synthetic_bundle() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build synthetic paired spectra across train, val, and test splits."""
    rows: list[dict[str, object]] = []
    intensities: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    idx = 0

    for split_name, offset in (("train", 1.0), ("val", 1.2), ("test", 1.5)):
        for reg, e_lo, e_hi in (("Ti2p", 452.0, 470.0), ("Al2p", 69.0, 79.0)):
            e_grid = np.linspace(e_lo, e_hi, 20)
            src_idx = idx
            tgt_idx = idx + 1
            rows.append(
                {
                    "measurement_id": f"M_{split_name}",
                    "die": 0,
                    "region": reg,
                    "split": split_name,
                    "spectrum_index": src_idx,
                    "target_spectrum_index": tgt_idx,
                }
            )
            rows.append(
                {
                    "measurement_id": f"T_{split_name}",
                    "die": 0,
                    "region": reg,
                    "split": split_name,
                    "spectrum_index": tgt_idx,
                    "target_spectrum_index": np.nan,
                }
            )
            intensities.append(np.full(20, offset))
            intensities.append(np.full(20, offset * 1.1))
            energies.append(e_grid)
            energies.append(e_grid)
            idx += 2

    return np.vstack(intensities), np.vstack(energies), pd.DataFrame(rows)


class TestSplitSpectrumDistribution(unittest.TestCase):
    """Tests for plot_split_spectrum_distribution and its dispatcher wiring."""

    def tearDown(self) -> None:
        plt.close("all")

    def test_plot_layout_colors_and_save(self) -> None:
        """Verify 2-column layout, split colors, and output directory saving."""
        data_orig = _make_synthetic_bundle()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "output" / "split_spectrum_distribution.png"
            fig, axes = plot_split_spectrum_distribution(
                data_orig,
                config={"save_path": str(out_path)},
            )
            self.assertEqual(axes.shape, (2, 2))
            self.assertTrue(out_path.is_file())

            # Verify plotted line colors match train/val/test specification.
            line_colors = [line.get_color() for line in axes[0, 0].get_lines()]
            self.assertEqual(
                line_colors,
                [
                    SPLIT_COLORS["train"],
                    SPLIT_COLORS["val"],
                    SPLIT_COLORS["test"],
                ],
            )
            self.assertIsNotNone(fig)

    def test_missing_split_handled_gracefully(self) -> None:
        """Verify plotting succeeds when only a subset of splits is present."""
        ary_i, ary_e, df_meta = _make_synthetic_bundle()
        df_sub = df_meta[df_meta["split"] != "val"].copy()
        fig, axes = plot_split_spectrum_distribution((ary_i, ary_e, df_sub))
        self.assertEqual(axes.shape, (2, 2))
        line_colors = [line.get_color() for line in axes[0, 0].get_lines()]
        self.assertEqual(
            line_colors, [SPLIT_COLORS["train"], SPLIT_COLORS["test"]]
        )
        self.assertIsNotNone(fig)

    def test_raises_when_no_paired_splits(self) -> None:
        """Verify ValueError is raised when no paired train/val/test rows exist."""
        ary_i, ary_e, df_meta = _make_synthetic_bundle()
        df_empty = df_meta.copy()
        df_empty["split"] = "none"
        with self.assertRaises(ValueError):
            plot_split_spectrum_distribution((ary_i, ary_e, df_empty))

    @patch("visualization.dispatcher.plot_split_spectrum_distribution")
    @patch("visualization.dispatcher.plot_regional_spectrum_distribution")
    def test_dispatcher_saves_both_distribution_plots_to_output_dir(
        self,
        mock_reg_dist: unittest.mock.MagicMock,
        mock_split_dist: unittest.mock.MagicMock,
    ) -> None:
        """Verify dispatcher saves both distribution plots into output_directory."""
        data_orig = _make_synthetic_bundle()
        pipeline_data = {
            "data_original": data_orig,
            "data_predicted": data_orig,
        }
        cfg = {
            "show_plots": True,
            "output_directory": "custom_out",
            "plots": {
                "pairing_timeline": False,
                "spectral_noise_analysis": False,
                "gp_hyperparameter_convergence": False,
                "training_history": False,
                "prediction_comparison": False,
                "regional_spectrum_distribution": True,
                "split_spectrum_distribution": True,
                "atomic_percentage_distributions": False,
                "atomic_percentage_mae": False,
                "sliding_window_slices": False,
                "denoise_spectrum_comparison": False,
                "denoise_atomic_percentage_mae": False,
            },
        }
        rendered = dispatch_visualizations(pipeline_data, config=cfg)
        self.assertIn("regional_spectrum_distribution", rendered)
        self.assertIn("split_spectrum_distribution", rendered)
        self.assertEqual(
            mock_reg_dist.call_args.kwargs["config"]["save_path"],
            "custom_out/regional_spectrum_distribution.png",
        )
        self.assertEqual(
            mock_split_dist.call_args.kwargs["config"]["save_path"],
            "custom_out/split_spectrum_distribution.png",
        )


if __name__ == "__main__":
    unittest.main()
