"""Rendering tests for unseen-region styling and multi-recipe split plots."""

import unittest

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from utility.evaluation import match_prediction_source_target_indices
from visualization.plot_prediction_comparison import plot_prediction_comparison
from visualization.plot_regional_distribution import (
    plot_regional_spectrum_distribution,
)
from visualization.plot_split_distribution import (
    plot_split_spectrum_distribution,
)

matplotlib.use("Agg")


def _make_seen_and_unseen_bundles() -> tuple[
    SpectralDataBundle, SpectralDataBundle, dict[str, list[tuple[int, int, int]]]
]:
    """Build paired bundles with one trained region and one unseen region."""
    e_grid = np.linspace(450.0, 460.0, 12, dtype=np.float32)
    i_orig = np.vstack(
        [
            np.linspace(1.0, 2.0, 12, dtype=np.float32),
            np.linspace(1.1, 2.1, 12, dtype=np.float32),
            np.linspace(0.5, 1.5, 12, dtype=np.float32),
            np.linspace(0.6, 1.6, 12, dtype=np.float32),
        ]
    )
    e_orig = np.tile(e_grid, (4, 1))
    df_orig = pd.DataFrame(
        [
            {
                "spectrum_index": 0,
                "subject": "PMG_QC",
                "recipe": "RCP_A",
                "tool": "K4",
                "target_tool": "J5",
                "measurement_id": "PMG_QC-RCP_A-M-K4-00001",
                "target_measurement_id": "PMG_QC-RCP_A-M-J5-00001",
                "target_spectrum_index": 1,
                "die": 0,
                "region": "Ti2p",
                "n_points": 12,
                "split": "test",
            },
            {
                "spectrum_index": 1,
                "subject": "PMG_QC",
                "recipe": "RCP_A",
                "tool": "J5",
                "measurement_id": "PMG_QC-RCP_A-M-J5-00001",
                "die": 0,
                "region": "Ti2p",
                "n_points": 12,
                "split": "test",
            },
            {
                "spectrum_index": 2,
                "subject": "PMG_QC",
                "recipe": "RCP_A",
                "tool": "K4",
                "target_tool": "J5",
                "measurement_id": "PMG_QC-RCP_A-M-K4-00001",
                "target_measurement_id": "PMG_QC-RCP_A-M-J5-00001",
                "target_spectrum_index": 3,
                "die": 0,
                "region": "Al2p",
                "n_points": 12,
                "split": "test",
            },
            {
                "spectrum_index": 3,
                "subject": "PMG_QC",
                "recipe": "RCP_A",
                "tool": "J5",
                "measurement_id": "PMG_QC-RCP_A-M-J5-00001",
                "die": 0,
                "region": "Al2p",
                "n_points": 12,
                "split": "test",
            },
        ]
    )
    i_pred = np.vstack([i_orig[1], i_orig[2]])
    e_pred = np.tile(e_grid, (2, 1))
    df_pred = pd.DataFrame(
        [
            {
                "spectrum_index": 0,
                "subject": "PMG_QC",
                "recipe": "RCP_A",
                "tool": "J5",
                "source_tool": "K4",
                "target_tool": "J5",
                "measurement_id": "PMG_QC-RCP_A-P-K4_J5-00001",
                "source_measurement_id": "PMG_QC-RCP_A-M-K4-00001",
                "target_measurement_id": "PMG_QC-RCP_A-M-J5-00001",
                "source_spectrum_index": 0,
                "target_spectrum_index": 1,
                "die": 0,
                "region": "Ti2p",
                "n_points": 12,
                "split": "test",
                "prediction_mode": "trained_model",
            },
            {
                "spectrum_index": 1,
                "subject": "PMG_QC",
                "recipe": "RCP_A",
                "tool": "J5",
                "source_tool": "K4",
                "target_tool": "J5",
                "measurement_id": "PMG_QC-RCP_A-P-K4_J5-00001",
                "source_measurement_id": "PMG_QC-RCP_A-M-K4-00001",
                "target_measurement_id": "PMG_QC-RCP_A-M-J5-00001",
                "source_spectrum_index": 2,
                "target_spectrum_index": 3,
                "die": 0,
                "region": "Al2p",
                "n_points": 12,
                "split": "test",
                "prediction_mode": "use_source_for_prediction",
            },
        ]
    )
    b_orig = SpectralDataBundle(i_orig, e_orig, df_orig)
    b_pred = SpectralDataBundle(i_pred, e_pred, df_pred)
    matched = match_prediction_source_target_indices(df_orig, df_pred)
    return b_orig, b_pred, matched


class TestUnseenRegionAndMultirecipePlots(unittest.TestCase):
    """Verify green dotted unseen styling and multi-recipe split rows."""

    def tearDown(self) -> None:
        """Close all Matplotlib figures created during tests."""
        plt.close("all")

    def test_prediction_comparison_uses_green_dotted_for_unseen_fallback(
        self,
    ) -> None:
        """Unseen source/target fallback renders green dotted ls=':'."""
        b_orig, b_pred, matched = _make_seen_and_unseen_bundles()
        fig, axes = plot_prediction_comparison(
            b_orig,
            b_pred,
            config={
                "split": "test",
                "die": 0,
                "matched_indices": matched,
                "show": False,
            },
        )
        try:
            ti_lines = {
                line.get_label(): (line.get_color(), line.get_linestyle())
                for line in axes[0].get_lines()
            }
            al_lines = {
                line.get_label(): (line.get_color(), line.get_linestyle())
                for line in axes[1].get_lines()
            }
            self.assertEqual(ti_lines["Transformed (K4->J5)"], ("blue", ":"))
            self.assertEqual(
                al_lines["Transformed (K4->J5) [unseen: source]"],
                ("green", ":"),
            )
        finally:
            plt.close(fig)

    def test_regional_distribution_uses_green_dotted_for_unseen_fallback(
        self,
    ) -> None:
        """Regional distribution renders green dotted ls=':' for fallback."""
        b_orig, b_pred, matched = _make_seen_and_unseen_bundles()
        fig, axes = plot_regional_spectrum_distribution(
            b_orig,
            b_pred,
            config={
                "split": "test",
                "die": 0,
                "matched_indices": matched,
                "show": False,
            },
        )
        try:
            al_lines = {
                line.get_label(): (line.get_color(), line.get_linestyle())
                for line in axes[0].get_lines()
            }
            ti_lines = {
                line.get_label(): (line.get_color(), line.get_linestyle())
                for line in axes[1].get_lines()
            }
            self.assertEqual(
                al_lines["Predicted [unseen: source]"], ("green", ":")
            )
            self.assertEqual(ti_lines["Predicted"], ("blue", ":"))
        finally:
            plt.close(fig)

    def test_split_distribution_handles_multi_recipe_region_lengths(
        self,
    ) -> None:
        """Different n_points for same region across recipes plot cleanly."""
        i_arr = np.full((4, 16), np.nan, dtype=np.float32)
        e_arr = np.full((4, 16), np.nan, dtype=np.float32)
        i_arr[:2, :10] = 1.0
        e_arr[:2, :10] = np.linspace(450.0, 460.0, 10, dtype=np.float32)
        i_arr[2:, :16] = 2.0
        e_arr[2:, :16] = np.linspace(450.0, 465.0, 16, dtype=np.float32)
        df_meta = pd.DataFrame(
            [
                {
                    "spectrum_index": 0,
                    "recipe": "RCP_SHORT",
                    "tool": "K4",
                    "target_tool": "J5",
                    "measurement_id": "M1",
                    "target_measurement_id": "M2",
                    "target_spectrum_index": 1,
                    "die": 0,
                    "region": "Ti2p",
                    "n_points": 10,
                    "split": "train",
                },
                {
                    "spectrum_index": 1,
                    "recipe": "RCP_SHORT",
                    "tool": "J5",
                    "measurement_id": "M2",
                    "die": 0,
                    "region": "Ti2p",
                    "n_points": 10,
                    "split": "train",
                },
                {
                    "spectrum_index": 2,
                    "recipe": "RCP_LONG",
                    "tool": "K4",
                    "target_tool": "J5",
                    "measurement_id": "M3",
                    "target_measurement_id": "M4",
                    "target_spectrum_index": 3,
                    "die": 0,
                    "region": "Ti2p",
                    "n_points": 16,
                    "split": "test",
                },
                {
                    "spectrum_index": 3,
                    "recipe": "RCP_LONG",
                    "tool": "J5",
                    "measurement_id": "M4",
                    "die": 0,
                    "region": "Ti2p",
                    "n_points": 16,
                    "split": "test",
                },
            ]
        )
        fig, axes = plot_split_spectrum_distribution(
            SpectralDataBundle(i_arr, e_arr, df_meta),
            config={"die": 0, "show": False},
        )
        try:
            self.assertEqual(axes.shape, (2, 2))
            self.assertIn("RCP_LONG | Ti2p", axes[0, 0].get_title())
            self.assertIn("RCP_SHORT | Ti2p", axes[1, 0].get_title())
        finally:
            plt.close(fig)
