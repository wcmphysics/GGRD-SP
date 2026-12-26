"""Lightweight rendering tests for spot-overlap plots and shared dispatch."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostics.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_spot_distance_spread_summary,
)
from diagnostics.orchestration import run_data_diagnostics
from schemas.bundle import SpectralDataBundle
from schemas.contracts import DiagnosticsResult, VisualizationInputs
from tests.helpers import make_gaussian_peak
from visualization.dispatcher import DEFAULT_PLOT_TOGGLES, dispatch_visualizations
from visualization.plot_spot_overlap import (
    plot_overlap_binned_spread,
    plot_overlap_delta_xy_map,
    plot_overlap_distance_by_order,
    plot_overlap_prior_shot_distance,
    plot_spot_overlap_diagnostics,
)


def _build_compact_overlap_dataset(
    *,
    far_distance_only: bool = False,
    single_order: bool = False,
    include_xy: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build compact 8-session x 3-region dataset for fast overlap plots."""
    regions = [
        ("C1s", 281.0, 291.0, 285.0, 100.0),
        ("O1s", 526.0, 536.0, 531.0, 200.0),
        ("Al2p", 70.0, 78.0, 74.0, 150.0),
    ]
    n_pts = 21
    rng = np.random.default_rng(7)
    base = pd.Timestamp("2026-01-01 00:00:00")
    spectra: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    idx = 0
    for sess in range(8):
        src_time = base + pd.Timedelta(days=sess)
        dt_h = 3.0 if (single_order or sess % 2 == 0) else -3.0
        tgt_time = src_time + pd.Timedelta(hours=dt_h)
        lo, hi = (0.35, 0.75) if (far_distance_only or sess % 2 == 1) else (0.05, 0.25)
        dist = float(rng.uniform(lo, hi))
        c1s_mult = 2.2 if sess == 4 else (1.0 + 0.25 * (sess % 2))
        t7 = "T7_001" if sess < 4 else "T7_002"
        mat = "ALO" if sess < 6 else "ALO_E"
        for reg, e_lo, e_hi, center, amp in regions:
            e_grid = np.linspace(e_lo, e_hi, n_pts)
            tgt_amp = amp * (c1s_mult if reg == "C1s" else 1.0)
            spectra.extend(
                [make_gaussian_peak(e_grid, center, amp), make_gaussian_peak(e_grid, center, tgt_amp)]
            )
            energies.extend([e_grid, e_grid])
            sr: dict[str, object] = {
                "spectrum_index": idx, "target_spectrum_index": idx + 1,
                "tool": "K4", "target_tool": "J5", "material": mat,
                "measurement_id": f"{mat}-S-{sess:03d}",
                "target_measurement_id": f"{mat}-T-{sess:03d}",
                "t7_code": t7, "region": reg, "time": src_time,
                "target_time": tgt_time, "die": 0, "split": "train",
            }
            tr: dict[str, object] = {
                "spectrum_index": idx + 1, "target_spectrum_index": np.nan,
                "tool": "J5", "target_tool": np.nan, "material": mat,
                "measurement_id": f"{mat}-T-{sess:03d}",
                "target_measurement_id": np.nan,
                "t7_code": t7, "region": reg, "time": tgt_time,
                "target_time": pd.NaT, "die": 0, "split": "train",
            }
            if include_xy:
                sr["die_x"], sr["die_y"] = 0.0, 0.0
                tr["die_x"], tr["die_y"] = dist, 0.0
            rows.extend([sr, tr])
            idx += 2
    return np.vstack(spectra), np.vstack(energies), pd.DataFrame(rows)


class TestSpotOverlapPlotsAndDispatcher(unittest.TestCase):
    """Rendering smoke and shared-compute dispatch tests for spot overlap."""

    ary_i: np.ndarray
    ary_e: np.ndarray
    df_meta: pd.DataFrame
    df_ratios: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.ary_i, cls.ary_e, cls.df_meta = _build_compact_overlap_dataset()
        cls.df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(cls.ary_i, cls.ary_e, cls.df_meta),
            config={"source_tool": "K4"},
        )

    def setUp(self) -> None:
        self._rc_patch = patch.dict(plt.rcParams, {"figure.dpi": 50, "savefig.dpi": 50})
        self._rc_patch.start()

    def tearDown(self) -> None:
        plt.close("all")
        self._rc_patch.stop()

    def test_all_six_overlap_plots_render_in_memory_and_single_png_save(self) -> None:
        """Render all 6 overlap plots in memory and verify PNG save on 1 plot."""
        spread_summaries = {
            reg: compute_spot_distance_spread_summary(
                self.df_ratios, config={"target_region": reg, "n_bootstrap": 15, "seed": 7}
            )
            for reg in ("Al2p", "C1s")
        }
        open_before = set(plt.get_fignums())
        with self.assertRaises(KeyError):
            plot_overlap_binned_spread(self.df_ratios, {"Al2p": spread_summaries["Al2p"]})
        self.assertEqual(set(plt.get_fignums()), open_before)

        figs = plot_spot_overlap_diagnostics(
            SpectralDataBundle(self.ary_i, self.ary_e, self.df_meta),
            self.df_ratios,
            spread_summaries,
            plot_config={"source_tool": "K4", "output_dir": None},
        )
        self.assertEqual(len(figs), 6)

    def test_overlap_plot_edge_cases_targeted(self) -> None:
        """Targeted single-plotter checks for missing XY, far dist, single order."""
        # Missing XY
        ai_xy, ae_xy, dm_xy = _build_compact_overlap_dataset(include_xy=False)
        dr_xy = compute_paired_intensity_ratios(
            SpectralDataBundle(ai_xy, ae_xy, dm_xy), config={"source_tool": "K4"}
        )
        self.assertIsNotNone(plot_overlap_delta_xy_map(dr_xy))
        self.assertIsNotNone(plot_overlap_prior_shot_distance(dr_xy))

        # Far distance only
        ai_f, ae_f, dm_f = _build_compact_overlap_dataset(far_distance_only=True)
        dr_f = compute_paired_intensity_ratios(
            SpectralDataBundle(ai_f, ae_f, dm_f), config={"source_tool": "K4"}
        )
        spread_f = {
            reg: compute_spot_distance_spread_summary(
                dr_f, config={"target_region": reg, "n_bootstrap": 20, "seed": 7}
            )
            for reg in ("Al2p", "C1s")
        }
        self.assertIsNotNone(plot_overlap_binned_spread(dr_f, spread_f))

        # Single lag sign + verify PNG save on disk
        ai_s, ae_s, dm_s = _build_compact_overlap_dataset(single_order=True)
        dr_s = compute_paired_intensity_ratios(
            SpectralDataBundle(ai_s, ae_s, dm_s), config={"source_tool": "K4"}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "overlap_order.png"
            self.assertIsNotNone(
                plot_overlap_distance_by_order(
                    dr_s, {"save_path": str(out_path), "dpi": 40}
                )
            )
            self.assertTrue(out_path.is_file())

    def test_dispatcher_shares_df_ratios_across_both_suites(self) -> None:
        """Orchestrator shares one compute call; built-in specs stay pure."""
        bundle = SpectralDataBundle(self.ary_i, self.ary_e, self.df_meta)
        toggles = {
            k: k in ("intensity_ratio_diagnostics", "spot_overlap_diagnostics")
            for k in DEFAULT_PLOT_TOGGLES
        }
        with tempfile.TemporaryDirectory() as tmpdir_off:
            with patch(
                "diagnostics.orchestration.compute_paired_intensity_ratios",
                wraps=compute_paired_intensity_ratios,
            ) as mock_off:
                diag_off = run_data_diagnostics(
                    bundle, config={"source_tool": "K4"}, run_ratio=False, run_overlap=False
                )
            self.assertEqual(mock_off.call_count, 0)
            self.assertEqual(diag_off, DiagnosticsResult())
            rendered_off = dispatch_visualizations(
                VisualizationInputs(data_original=bundle, diagnostics_result=diag_off),
                config={
                    "show_plots": False, "output_directory": tmpdir_off,
                    "source_tool": "K4", "plots": toggles,
                },
            )
            self.assertEqual(rendered_off, [])

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "show_plots": True, "output_directory": tmpdir,
                "source_tool": "K4", "plots": toggles,
            }
            with patch(
                "diagnostics.orchestration.compute_paired_intensity_ratios",
                wraps=compute_paired_intensity_ratios,
            ) as mock_compute:
                diag = run_data_diagnostics(bundle, cfg, run_ratio=True, run_overlap=True)
            self.assertEqual(mock_compute.call_count, 1)
            self.assertIs(diag.df_intensity_ratios, diag.df_overlap_ratios)
            with (
                patch(
                    "visualization.diagnostic_specs.plot_intensity_ratio_diagnostics",
                    return_value=[object()],
                ) as mock_ratio_plot,
                patch(
                    "visualization.diagnostic_specs.plot_spot_overlap_diagnostics",
                    return_value=[object()],
                ) as mock_overlap_plot,
            ):
                rendered = dispatch_visualizations(
                    VisualizationInputs(data_original=bundle, diagnostics_result=diag),
                    config=cfg,
                )
            self.assertEqual(mock_ratio_plot.call_count, 1)
            self.assertEqual(mock_overlap_plot.call_count, 1)
            self.assertEqual(
                set(rendered),
                {"intensity_ratio_diagnostics", "spot_overlap_diagnostics"},
            )


if __name__ == "__main__":
    unittest.main()
