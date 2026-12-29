"""Rendering and dispatch tests for ranked Bottom/Middle/Top spectrum plot."""

import tempfile
import unittest
from pathlib import Path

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
from visualization.plot_ranked_spectrum_comparison import (
    plot_ranked_spectrum_comparison,
)


def _build_ranked_fixture() -> tuple[
    SpectralDataBundle,
    SpectralDataBundle,
    SpectralDataBundle,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Build 3 test sessions x 2 regions (Ti2p, O1s) with distinct AT% ranks."""
    n_pts = 16
    regions = ("O1s", "Ti2p")
    energies = {
        "O1s": np.linspace(528.0, 535.0, n_pts, dtype=np.float64),
        "Ti2p": np.linspace(454.0, 464.0, n_pts, dtype=np.float64),
    }
    ti_target_at = [20.0, 25.0, 32.0]
    orig_i: list[np.ndarray] = []
    orig_e: list[np.ndarray] = []
    orig_rows: list[dict[str, object]] = []
    p1_i: list[np.ndarray] = []
    p2_i: list[np.ndarray] = []
    p_e: list[np.ndarray] = []
    p_rows: list[dict[str, object]] = []
    at_1_rows: list[dict[str, object]] = []
    at_2_rows: list[dict[str, object]] = []
    m_1_rows: list[dict[str, object]] = []
    m_2_rows: list[dict[str, object]] = []

    idx_o = 0
    idx_p = 0
    for s_idx, ti_at in enumerate(ti_target_at):
        src_id = f"PMG_E2-TiN_RCP-M-K4-0000{s_idx}"
        tgt_id = f"PMG_E2-TiN_RCP-M-J5-0000{s_idx}"
        for reg in regions:
            grid = energies[reg]
            center = float(np.mean(grid))
            peak = np.exp(-0.5 * ((grid - center) / 1.2) ** 2)
            src = 0.2 + (0.85 + 0.05 * s_idx) * peak
            tgt = 0.2 + (1.0 + 0.05 * s_idx) * peak
            pred_1 = 0.2 + (0.90 + 0.05 * s_idx) * peak
            pred_2 = 0.2 + (0.98 + 0.05 * s_idx) * peak
            orig_i.extend([src, tgt])
            orig_e.extend([grid, grid])
            orig_rows.append(
                {
                    "spectrum_index": idx_o,
                    "measurement_id": src_id,
                    "target_measurement_id": tgt_id,
                    "tool": "K4",
                    "target_tool": "J5",
                    "die": 0,
                    "region": reg,
                    "split": "test",
                    "normalization_scale": 100.0,
                }
            )
            orig_rows.append(
                {
                    "spectrum_index": idx_o + 1,
                    "measurement_id": tgt_id,
                    "target_measurement_id": None,
                    "tool": "J5",
                    "target_tool": None,
                    "die": 0,
                    "region": reg,
                    "split": "test",
                    "normalization_scale": 100.0,
                }
            )
            idx_o += 2
            p1_i.append(pred_1)
            p2_i.append(pred_2)
            p_e.append(grid)
            p_rows.append(
                {
                    "spectrum_index": idx_p,
                    "source_measurement_id": src_id,
                    "target_measurement_id": tgt_id,
                    "die": 0,
                    "region": reg,
                    "split": "test",
                }
            )
            idx_p += 1
            at_tgt = ti_at if reg == "Ti2p" else 18.0
            at_1_rows.append(
                {
                    "split": "test",
                    "element": reg,
                    "die": 0,
                    "source_measurement_id": src_id,
                    "target_measurement_id": tgt_id,
                    "source_atomic_percentage": at_tgt - 1.5,
                    "target_atomic_percentage": at_tgt,
                    "predicted_atomic_percentage": at_tgt - 0.8,
                }
            )
            at_2_rows.append(
                {
                    "split": "test",
                    "element": reg,
                    "die": 0,
                    "source_measurement_id": src_id,
                    "target_measurement_id": tgt_id,
                    "source_atomic_percentage": at_tgt - 1.5,
                    "target_atomic_percentage": at_tgt,
                    "predicted_atomic_percentage": at_tgt - 0.2,
                }
            )
            m_1_rows.append(
                {
                    "split": "test",
                    "region": reg,
                    "die": 0,
                    "source_measurement_id": src_id,
                    "chebyshev_error_peak_normalized_percentage": 8.0 + s_idx,
                }
            )
            m_2_rows.append(
                {
                    "split": "test",
                    "region": reg,
                    "die": 0,
                    "source_measurement_id": src_id,
                    "chebyshev_error_peak_normalized_percentage": 3.0 + s_idx,
                }
            )

    return (
        SpectralDataBundle(np.stack(orig_i), np.stack(orig_e), pd.DataFrame(orig_rows)),
        SpectralDataBundle(np.stack(p1_i), np.stack(p_e), pd.DataFrame(p_rows)),
        SpectralDataBundle(np.stack(p2_i), np.stack(p_e), pd.DataFrame(p_rows)),
        pd.DataFrame(at_1_rows),
        pd.DataFrame(at_2_rows),
        pd.DataFrame(m_1_rows),
        pd.DataFrame(m_2_rows),
    )


class TestRankedSpectrumComparison(unittest.TestCase):
    """Verify ranking, overrides, error annotations, and Stage 14 dispatch."""

    def tearDown(self) -> None:
        """Close all matplotlib figures created during each test."""
        plt.close("all")

    def test_second_stage_auto_major_and_cards(self) -> None:
        """Auto-detects Ti2p in Row 0, plots 4 lines with #00D936 2nd curve."""
        orig, p1, p2, at1, at2, m1, m2 = _build_ranked_fixture()
        matched_1 = match_prediction_source_target_indices(orig.df_meta, p1.df_meta)
        matched_2 = match_prediction_source_target_indices(orig.df_meta, p2.df_meta)
        fig, axes = plot_ranked_spectrum_comparison(
            orig,
            p1,
            df_atomic_1st=at1,
            data_predicted_2nd=p2,
            df_atomic_2nd=at2,
            df_metrics_1st=m1,
            df_metrics_2nd=m2,
            config={
                "matched_indices_1st": matched_1,
                "matched_indices_2nd": matched_2,
                "show": False,
            },
        )
        self.assertEqual(axes.shape, (2, 3))
        self.assertIn("Ti2p [Major]", axes[0, 0].get_title())
        self.assertIn("O1s", axes[1, 0].get_title())
        self.assertEqual(len(axes[0, 0].lines), 4)
        self.assertEqual(axes[0, 0].lines[3].get_color(), "#00D936")
        card_bottom = axes[0, 0].texts[0].get_text()
        card_mid = axes[0, 1].texts[0].get_text()
        card_top = axes[0, 2].texts[0].get_text()
        self.assertIn("00000", card_bottom)
        self.assertIn("00001", card_mid)
        self.assertIn("00002", card_top)
        for card in (card_bottom, card_mid, card_top):
            self.assertIn("2nd", card)
            self.assertIn("Die MAE", card)
            self.assertIn("Cheb Err", card)
        plt.close(fig)

    def test_first_only_mode_omits_second_curve(self) -> None:
        """1st-only mode renders 3 lines per cell and omits 2nd metrics."""
        orig, p1, _, at1, _, m1, _ = _build_ranked_fixture()
        matched_1 = match_prediction_source_target_indices(orig.df_meta, p1.df_meta)
        fig, axes = plot_ranked_spectrum_comparison(
            orig,
            p1,
            df_atomic_1st=at1,
            df_metrics_1st=m1,
            config={"matched_indices_1st": matched_1, "show": False},
        )
        self.assertEqual(axes.shape, (2, 3))
        self.assertEqual(len(axes[0, 0].lines), 3)
        self.assertNotIn("2nd", axes[0, 0].texts[0].get_text())
        plt.close(fig)

    def test_overrides_and_invalid_inputs_no_leak(self) -> None:
        """Explicit major_element and measurement_ids override; invalid raises."""
        orig, p1, _, at1, _, m1, _ = _build_ranked_fixture()
        matched_1 = match_prediction_source_target_indices(orig.df_meta, p1.df_meta)
        fig, axes = plot_ranked_spectrum_comparison(
            orig,
            p1,
            df_atomic_1st=at1,
            df_metrics_1st=m1,
            config={
                "matched_indices_1st": matched_1,
                "major_element": "O1s",
                "measurement_ids": {
                    "bottom": "PMG_E2-TiN_RCP-M-K4-00002",
                    "middle": None,
                    "top": "PMG_E2-TiN_RCP-M-J5-00000",
                },
                "show": False,
            },
        )
        self.assertIn("O1s [Major]", axes[0, 0].get_title())
        self.assertIn("00002", axes[0, 0].texts[0].get_text())
        self.assertIn("00000", axes[0, 2].texts[0].get_text())
        plt.close(fig)

        before = set(plt.get_fignums())
        with self.assertRaises(ValueError):
            plot_ranked_spectrum_comparison(
                orig,
                p1,
                df_atomic_1st=at1,
                config={
                    "matched_indices_1st": matched_1,
                    "major_element": "Al2p",
                    "show": False,
                },
            )
        with self.assertRaises(ValueError):
            plot_ranked_spectrum_comparison(
                orig,
                p1,
                df_atomic_1st=at1,
                config={
                    "matched_indices_1st": matched_1,
                    "measurement_ids": {"bottom": "MISSING_ID"},
                    "show": False,
                },
            )
        self.assertEqual(set(plt.get_fignums()), before)

    def test_boundary_match_descending_energy_and_default_norm(self) -> None:
        """Bare element 'C' avoids 'Cl2p', descending BE works, default is norm."""
        from visualization.plot_ranked_spectrum_comparison import (
            _interpolate_to_target_grid,
            _order_regions_with_major_first,
        )

        ordered, major_reg = _order_regions_with_major_first(["Cl2p", "C1s"], "C")
        self.assertEqual(major_reg, "C1s")
        self.assertEqual(ordered, ["C1s", "Cl2p"])

        tgt_e = np.array([10.0, 12.0, 14.0])
        src_e_desc = np.array([14.0, 12.0, 10.0])
        src_i_desc = np.array([3.0, 2.0, 1.0])
        interp_vals = _interpolate_to_target_grid(src_e_desc, src_i_desc, tgt_e)
        np.testing.assert_allclose(interp_vals, [1.0, 2.0, 3.0])

        orig, p1, _, at1, _, m1, _ = _build_ranked_fixture()
        matched_1 = match_prediction_source_target_indices(orig.df_meta, p1.df_meta)
        fig, axes = plot_ranked_spectrum_comparison(
            orig,
            p1,
            df_atomic_1st=at1,
            df_metrics_1st=m1,
            config={"matched_indices_1st": matched_1, "show": False},
        )
        self.assertEqual(axes[0, 0].get_ylabel(), "Normalized Intensity")
        plt.close(fig)

        with self.assertRaises(ValueError):
            plot_ranked_spectrum_comparison(
                orig,
                p1,
                df_atomic_1st=at1,
                config={
                    "matched_indices_1st": matched_1,
                    "measurement_ids": {"invalid_slot": "X"},
                    "show": False,
                },
            )

    def test_dispatcher_saves_ranked_png_for_both_modes(self) -> None:
        """Dispatcher writes ranked_spectrum_comparison_test.png in both modes."""
        orig, p1, p2, at1, at2, m1, m2 = _build_ranked_fixture()
        matched_1 = match_prediction_source_target_indices(orig.df_meta, p1.df_meta)
        matched_2 = match_prediction_source_target_indices(orig.df_meta, p2.df_meta)
        toggles: dict[str, PlotMode] = {k: False for k in DEFAULT_PLOT_TOGGLES}
        toggles["ranked_spectrum_comparison"] = "save_only"

        with tempfile.TemporaryDirectory() as tmp_1st:
            rendered_1 = dispatch_visualizations(
                VisualizationInputs(
                    data_original=orig,
                    data_predicted=p1,
                    df_atomic_percentage_samples=at1,
                    df_metrics_1st=m1,
                    matched_prediction_indices=matched_1,
                ),
                config={
                    "show_plots": "save_only",
                    "output_directory": tmp_1st,
                    "plots": toggles,
                },
            )
            self.assertEqual(rendered_1, ["ranked_spectrum_comparison"])
            self.assertTrue(
                (Path(tmp_1st) / "ranked_spectrum_comparison_test.png").is_file()
            )

        with tempfile.TemporaryDirectory() as tmp_2nd:
            rendered_2 = dispatch_visualizations(
                VisualizationInputs(
                    data_original=orig,
                    data_predicted=p1,
                    data_original_2nd=orig,
                    data_predicted_2nd=p2,
                    df_atomic_percentage_samples_1st_on_2nd=at1,
                    df_atomic_percentage_samples_2nd=at2,
                    df_metrics_1st_on_2nd=m1,
                    df_metrics_2nd=m2,
                    matched_prediction_indices=matched_1,
                    matched_prediction_indices_2nd=matched_2,
                ),
                config={
                    "show_plots": "save_only",
                    "output_directory": tmp_2nd,
                    "plots": toggles,
                },
            )
            self.assertEqual(rendered_2, ["ranked_spectrum_comparison"])
            self.assertTrue(
                (Path(tmp_2nd) / "ranked_spectrum_comparison_test.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
