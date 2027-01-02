"""Rendering and dispatcher tests for Stage 14 1st-vs-2nd comparison plots."""

import unittest
import warnings
from typing import Any
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import VisualizationInputs
from schemas.reporting import PlotMode
from utility.evaluation import match_prediction_source_target_indices
from visualization.dispatcher import DEFAULT_PLOT_TOGGLES, dispatch_visualizations
from visualization.plot_second_stage_comparison import (
    plot_second_stage_atomic_comparison,
    plot_second_stage_chebyshev_comparison,
    plot_second_stage_spectrum_comparison,
)


def _make_comparison_bundles() -> tuple[
    SpectralDataBundle,
    SpectralDataBundle,
    SpectralDataBundle,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Build tiny synthetic 1st and 2nd prediction bundles and metric tables."""
    n_pts = 20
    energy = np.linspace(450.0, 460.0, n_pts, dtype=np.float64)
    peak = np.exp(-0.5 * ((energy - 455.0) / 1.5) ** 2)
    source = 0.2 + 0.9 * peak
    target = 0.2 + 1.0 * peak
    predicted_first = 0.2 + 0.85 * peak
    predicted_second = 0.2 + 0.97 * peak

    ary_i_orig = np.stack([source, target, source, target])
    ary_e_orig = np.tile(energy, (4, 1))
    df_meta_orig = pd.DataFrame(
        [
            {
                "spectrum_index": 0,
                "measurement_id": "PMG_E1-TiN_RCP-M-K4-00000",
                "target_measurement_id": "PMG_E1-TiN_RCP-M-J5-00000",
                "tool": "K4",
                "target_tool": "J5",
                "die": 0,
                "region": "Ti2p",
                "split": "train",
                "normalization_scale": 100.0,
            },
            {
                "spectrum_index": 1,
                "measurement_id": "PMG_E1-TiN_RCP-M-J5-00000",
                "target_measurement_id": None,
                "tool": "J5",
                "target_tool": None,
                "die": 0,
                "region": "Ti2p",
                "split": "train",
                "normalization_scale": 100.0,
            },
            {
                "spectrum_index": 2,
                "measurement_id": "PMG_E2-TiN_RCP-M-K4-00000",
                "target_measurement_id": "PMG_E2-TiN_RCP-M-J5-00000",
                "tool": "K4",
                "target_tool": "J5",
                "die": 0,
                "region": "Ti2p",
                "split": "test",
                "normalization_scale": 120.0,
            },
            {
                "spectrum_index": 3,
                "measurement_id": "PMG_E2-TiN_RCP-M-J5-00000",
                "target_measurement_id": None,
                "tool": "J5",
                "target_tool": None,
                "die": 0,
                "region": "Ti2p",
                "split": "test",
                "normalization_scale": 120.0,
            },
        ]
    )
    meta_pred = pd.DataFrame(
        [
            {
                "spectrum_index": 0,
                "source_measurement_id": "PMG_E1-TiN_RCP-M-K4-00000",
                "target_measurement_id": "PMG_E1-TiN_RCP-M-J5-00000",
                "die": 0,
                "region": "Ti2p",
                "split": "train",
            },
            {
                "spectrum_index": 1,
                "source_measurement_id": "PMG_E2-TiN_RCP-M-K4-00000",
                "target_measurement_id": "PMG_E2-TiN_RCP-M-J5-00000",
                "die": 0,
                "region": "Ti2p",
                "split": "test",
            },
        ]
    )
    orig = SpectralDataBundle(ary_i_orig, ary_e_orig, df_meta_orig)
    pred_first = SpectralDataBundle(
        np.stack([predicted_first, predicted_first]),
        np.tile(energy, (2, 1)),
        meta_pred.copy(),
    )
    pred_second = SpectralDataBundle(
        np.stack([predicted_second, predicted_second]),
        np.tile(energy, (2, 1)),
        meta_pred.copy(),
    )
    df_at_first = pd.DataFrame(
        [
            {
                "split": "train",
                "element": "Ti2p",
                "abs_diff_atomic_percentage": 1.2,
                "base_abs_diff_atomic_percentage": 0.9,
            },
            {
                "split": "test",
                "element": "Ti2p",
                "abs_diff_atomic_percentage": 1.5,
                "base_abs_diff_atomic_percentage": 0.8,
            },
        ]
    )
    df_at_second = pd.DataFrame(
        [
            {
                "split": "train",
                "element": "Ti2p",
                "abs_diff_atomic_percentage": 0.6,
                "base_abs_diff_atomic_percentage": 0.9,
            },
            {
                "split": "test",
                "element": "Ti2p",
                "abs_diff_atomic_percentage": 0.7,
                "base_abs_diff_atomic_percentage": 0.8,
            },
        ]
    )
    df_m_first = pd.DataFrame(
        [
            {
                "split": "train",
                "region": "Ti2p",
                "chebyshev_error_peak_normalized_percentage": 8.0,
            },
            {
                "split": "test",
                "region": "Ti2p",
                "chebyshev_error_peak_normalized_percentage": 9.5,
            },
        ]
    )
    df_m_second = pd.DataFrame(
        [
            {
                "split": "train",
                "region": "Ti2p",
                "chebyshev_error_peak_normalized_percentage": 3.0,
            },
            {
                "split": "test",
                "region": "Ti2p",
                "chebyshev_error_peak_normalized_percentage": 3.5,
            },
        ]
    )
    return orig, pred_first, pred_second, df_at_first, df_at_second, df_m_first, df_m_second


class TestSecondStageComparisonPlots(unittest.TestCase):
    """Verify rendering and Stage 14 dispatch of 1st-vs-2nd comparison plots."""

    _rc_patch: Any
    _fixture: tuple[
        SpectralDataBundle,
        SpectralDataBundle,
        SpectralDataBundle,
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
    ]

    @classmethod
    def setUpClass(cls) -> None:
        """Lower figure DPI for fast rendering tests and cache fixture."""
        cls._rc_patch = patch.dict(plt.rcParams, {"figure.dpi": 50, "savefig.dpi": 50})
        cls._rc_patch.start()
        cls._fixture = _make_comparison_bundles()

    @classmethod
    def tearDownClass(cls) -> None:
        """Restore matplotlib rcParams after rendering tests."""
        cls._rc_patch.stop()

    def tearDown(self) -> None:
        """Close all matplotlib figures created during each test."""
        plt.close("all")

    def test_atomic_and_chebyshev_comparison_figures(self) -> None:
        """AT% and Chebyshev comparison plotters return valid two-panel figures."""
        _, _, _, at_1st, at_2nd, m_1st, m_2nd = self._fixture
        fig_at, axes_at = plot_second_stage_atomic_comparison(at_1st, at_2nd, plot_config={"show": False})
        fig_ch, axes_ch = plot_second_stage_chebyshev_comparison(m_1st, m_2nd, plot_config={"show": False})
        self.assertEqual(len(axes_at), 2)
        self.assertEqual(len(axes_ch), 2)
        plt.close(fig_at)
        plt.close(fig_ch)

    def test_raw_spectrum_comparison_rescales_and_plots_errors(self) -> None:
        """Spectrum comparison rescales counts and draws 4 spectrum + 2 error lines."""
        orig, pred_1st, pred_2nd, _, _, _, _ = self._fixture
        matched_1st = match_prediction_source_target_indices(orig.df_meta, pred_1st.df_meta)
        matched_2nd = match_prediction_source_target_indices(orig.df_meta, pred_2nd.df_meta)
        fig, axes = plot_second_stage_spectrum_comparison(
            orig,
            pred_1st,
            pred_2nd,
            config={
                "split": "test",
                "die": 0,
                "matched_indices_1st": matched_1st,
                "matched_indices_2nd": matched_2nd,
                "use_original_intensity": True,
                "show": False,
            },
        )
        self.assertEqual(axes.shape, (1, 2))
        self.assertEqual(len(axes[0, 0].lines), 4)
        self.assertEqual(len(axes[0, 1].lines), 2)
        self.assertEqual(axes[0, 0].lines[3].get_color(), "#00D936")
        self.assertGreater(float(np.max(axes[0, 0].lines[1].get_ydata())), 100.0)
        plt.close(fig)

    def test_bar_panels_group_splits_within_each_element(self) -> None:
        """AT% bar panel clusters train/val/test side-by-side per element."""
        rows_1st = []
        rows_2nd = []
        for elem in ("Si2p", "Ti2p"):
            for split_name in ("train", "val", "test"):
                rows_1st.append(
                    {
                        "split": split_name,
                        "element": elem,
                        "abs_diff_atomic_percentage": 1.2,
                        "base_abs_diff_atomic_percentage": 1.0,
                    }
                )
                rows_2nd.append(
                    {
                        "split": split_name,
                        "element": elem,
                        "abs_diff_atomic_percentage": 0.9,
                        "base_abs_diff_atomic_percentage": 1.0,
                    }
                )
        fig, (ax_bar, _) = plot_second_stage_atomic_comparison(
            pd.DataFrame(rows_1st),
            pd.DataFrame(rows_2nd),
            plot_config={"show": False},
        )
        tick_labels = [t.get_text() for t in ax_bar.get_xticklabels()]
        self.assertEqual(
            tick_labels,
            ["Tr", "Val", "Te", "Tr", "Val", "Te", "Tr", "Val", "Te"],
        )
        group_labels = [
            t.get_text() for t in ax_bar.texts if t.get_rotation() == 0 and t.get_text() in ("Si2p", "Ti2p", "Overall")
        ]
        self.assertEqual(group_labels, ["Si2p", "Ti2p", "Overall"])
        plt.close(fig)

    def test_dispatcher_warns_when_second_stage_disabled(self) -> None:
        """Dispatcher warns and skips when second_stage_comparison has no 2nd data."""
        orig, pred_1st, _, _, _, _, _ = self._fixture
        inputs = VisualizationInputs(data_original=orig, data_predicted=pred_1st)
        toggles: dict[str, PlotMode] = {k: False for k in DEFAULT_PLOT_TOGGLES}
        toggles["second_stage_comparison"] = "save_only"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rendered = dispatch_visualizations(
                inputs,
                config={"show_plots": "save_only", "plots": toggles},
            )
        self.assertEqual(rendered, [])
        self.assertTrue(any("2nd-stage predictions are unavailable" in str(w.message) for w in caught))

    def test_mismatched_triplets_raise_without_leaking_figure(self) -> None:
        """Non-overlapping (source_idx, target_idx) pairs raise ValueError cleanly."""
        orig, pred_1st, pred_2nd, _, _, _, _ = self._fixture
        matched_1st = match_prediction_source_target_indices(orig.df_meta, pred_1st.df_meta)
        matched_bad = {"Ti2p": [(99, 98, 1)]}
        before = set(plt.get_fignums())
        with self.assertRaises(ValueError):
            plot_second_stage_spectrum_comparison(
                orig,
                pred_1st,
                pred_2nd,
                config={
                    "split": "test",
                    "die": 0,
                    "matched_indices_1st": matched_1st,
                    "matched_indices_2nd": matched_bad,
                    "show": False,
                },
            )
        self.assertEqual(set(plt.get_fignums()), before)

    def test_missing_normalization_scale_warns_and_all_nan_raises(self) -> None:
        """Missing normalization_scale warns; all-NaN metrics raise ValueError."""
        orig, pred_1st, pred_2nd, at_1st, at_2nd, _, _ = self._fixture
        meta_no_scale = orig.df_meta.drop(columns=["normalization_scale"])
        orig_no_scale = SpectralDataBundle(orig.ary_intensity, orig.ary_energy, meta_no_scale)
        matched_1st = match_prediction_source_target_indices(orig_no_scale.df_meta, pred_1st.df_meta)
        matched_2nd = match_prediction_source_target_indices(orig_no_scale.df_meta, pred_2nd.df_meta)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, _ = plot_second_stage_spectrum_comparison(
                orig_no_scale,
                pred_1st,
                pred_2nd,
                config={
                    "split": "test",
                    "die": 0,
                    "matched_indices_1st": matched_1st,
                    "matched_indices_2nd": matched_2nd,
                    "use_original_intensity": True,
                    "show": False,
                },
            )
            plt.close(fig)
        self.assertTrue(any("normalization_scale" in str(w.message) for w in caught))
        at_nan = at_2nd.copy()
        at_nan["abs_diff_atomic_percentage"] = np.nan
        with self.assertRaises(ValueError):
            plot_second_stage_atomic_comparison(at_1st, at_nan, plot_config={"show": False})

    def test_dispatcher_saves_all_comparison_pngs(self) -> None:
        """Dispatcher routes AT%, Chebyshev, and split spectrum comparison calls."""
        orig, pred_1st, pred_2nd, at_1st, at_2nd, m_1st, m_2nd = _make_comparison_bundles()
        matched_1st = match_prediction_source_target_indices(orig.df_meta, pred_1st.df_meta)
        matched_2nd = match_prediction_source_target_indices(orig.df_meta, pred_2nd.df_meta)
        inputs = VisualizationInputs(
            data_original=orig,
            data_predicted=pred_1st,
            data_original_2nd=orig,
            data_predicted_2nd=pred_2nd,
            df_atomic_percentage_samples_1st_on_2nd=at_1st,
            df_atomic_percentage_samples_2nd=at_2nd,
            df_metrics_1st_on_2nd=m_1st,
            df_metrics_2nd=m_2nd,
            matched_prediction_indices=matched_1st,
            matched_prediction_indices_2nd=matched_2nd,
        )
        toggles: dict[str, PlotMode] = {k: False for k in DEFAULT_PLOT_TOGGLES}
        toggles["second_stage_comparison"] = "save_only"
        import tempfile

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("visualization.dispatcher.plot_second_stage_atomic_comparison") as mock_at,
            patch("visualization.dispatcher.plot_second_stage_chebyshev_comparison") as mock_ch,
            patch("visualization.dispatcher.plot_second_stage_spectrum_comparison") as mock_sp,
        ):
            rendered = dispatch_visualizations(
                inputs,
                config={
                    "show_plots": "save_only",
                    "output_directory": tmpdir,
                    "session_splits_2nd": {
                        "train": ["PMG_E1-TiN_RCP-M-K4-00000"],
                        "val": [],
                        "test": ["PMG_E2-TiN_RCP-M-K4-00000"],
                    },
                    "plots": toggles,
                },
            )
            expected = [
                "second_stage_atomic_percentage_comparison",
                "second_stage_chebyshev_comparison",
                "second_stage_spectrum_comparison_train",
                "second_stage_spectrum_comparison_test",
            ]
            self.assertEqual(rendered, expected)
            self.assertEqual(mock_at.call_count, 1)
            self.assertEqual(mock_ch.call_count, 1)
            self.assertEqual(mock_sp.call_count, 2)


if __name__ == "__main__":
    unittest.main()
