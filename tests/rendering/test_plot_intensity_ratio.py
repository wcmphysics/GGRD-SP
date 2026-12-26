"""Lightweight rendering tests for intensity ratio diagnostic plots."""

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
    compute_ratio_variance_decomposition,
)
from schemas.bundle import SpectralDataBundle
from tests.helpers import make_gaussian_peak
from visualization.plot_intensity_ratio import (
    plot_intensity_ratio_diagnostics,
    plot_ratio_calendar_timeline,
    plot_ratio_spatial_xy,
    plot_ratio_spectral_overlay,
    plot_ratio_t7_reuse_and_residuals,
)


def _build_compact_ratio_dataset(
    *,
    include_excursion: bool = True,
    include_xy: bool = True,
    include_t7: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build compact 6-session x 3-region dataset for fast plot checks."""
    regions = [
        ("C1s", 281.0, 291.0, 285.0, 100.0),
        ("O1s", 526.0, 536.0, 531.0, 200.0),
        ("Al2p", 70.0, 78.0, 74.0, 150.0),
    ]
    n_pts = 25
    rng = np.random.default_rng(42)
    spectra: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    meta_rows: list[dict[str, object]] = []
    base = pd.Timestamp("2026-01-01 00:00:00")
    idx = 0
    for sess in range(6):
        src_time = base + pd.Timedelta(days=sess * 2)
        dt_h = 3.0 if sess % 2 == 0 else -4.0
        tgt_time = src_time + pd.Timedelta(hours=dt_h)
        c1s_mult = 2.0 if (include_excursion and sess in (2, 3)) else 1.0
        t7 = "T7_001" if sess < 3 else "T7_002"
        mat = "ALO" if sess % 2 == 0 else "ALO_E"
        src_x = float(rng.uniform(-0.75, 0.75))
        src_y = float(rng.uniform(-0.75, 0.75))
        for reg, e_lo, e_hi, center, amp in regions:
            e_grid = np.linspace(e_lo, e_hi, n_pts)
            tgt_amp = amp * (c1s_mult if reg == "C1s" else 1.0)
            spectra.extend(
                [
                    make_gaussian_peak(e_grid, center, amp),
                    make_gaussian_peak(e_grid, center + 0.2, tgt_amp),
                ]
            )
            energies.extend([e_grid, e_grid])
            sr: dict[str, object] = {
                "spectrum_index": idx, "target_spectrum_index": idx + 1,
                "tool": "K4", "target_tool": "J5", "material": mat,
                "measurement_id": f"{mat}-S-{sess:03d}",
                "target_measurement_id": f"{mat}-T-{sess:03d}",
                "region": reg, "time": src_time, "target_time": tgt_time,
                "die": 0, "split": "train",
            }
            tr: dict[str, object] = {
                "spectrum_index": idx + 1, "target_spectrum_index": np.nan,
                "tool": "J5", "target_tool": np.nan, "material": mat,
                "measurement_id": f"{mat}-T-{sess:03d}",
                "target_measurement_id": np.nan,
                "region": reg, "time": tgt_time, "target_time": pd.NaT,
                "die": 0, "split": "train",
            }
            if include_t7:
                sr["t7_code"] = tr["t7_code"] = t7
            if include_xy:
                sr["die_x"], sr["die_y"] = src_x, src_y
                tr["die_x"], tr["die_y"] = src_x + 0.2, src_y - 0.1
            meta_rows.extend([sr, tr])
            idx += 2
    return np.vstack(spectra), np.vstack(energies), pd.DataFrame(meta_rows)


class TestIntensityRatioPlots(unittest.TestCase):
    """Compact rendering smoke tests for all 6 intensity-ratio plotters."""

    ary_i: np.ndarray
    ary_e: np.ndarray
    df_meta: pd.DataFrame
    df_ratios: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.ary_i, cls.ary_e, cls.df_meta = _build_compact_ratio_dataset()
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

    def test_all_six_plots_render_in_memory_and_single_png_save(self) -> None:
        """Render all diagnostics in memory, check legends, and verify PNG save."""
        df_r2 = compute_ratio_variance_decomposition(
            self.df_ratios, config={"metric": "area"}
        )
        figs = plot_intensity_ratio_diagnostics(
            SpectralDataBundle(self.ary_i, self.ary_e, self.df_meta),
            self.df_ratios,
            df_r2,
            plot_config={"source_tool": "K4", "output_dir": None, "metric": "area"},
        )
        # 5 multi-view figures + 2 non-anchor overlays (Al2p, C1s).
        self.assertEqual(len(figs), 7)

        # Verify order labels on signed time diff (figs[2]) and material legends on reuse (figs[3]).
        lag_labels = figs[2].axes[0].get_legend_handles_labels()[1]
        self.assertTrue(any("Source first" in lbl for lbl in lag_labels))
        self.assertTrue(any("Target first" in lbl for lbl in lag_labels))
        reuse_labels = figs[3].axes[1].get_legend_handles_labels()[1]
        self.assertIn("ALO", reuse_labels)
        self.assertIn("ALO_E", reuse_labels)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "ratio_lag.png"
            figs[2].savefig(out_path, dpi=40)
            self.assertTrue(out_path.is_file())

    def test_plot_fallbacks_and_edge_cases(self) -> None:
        """Handles missing XY/t7/excursion, absent region, and missing cols."""
        ary_i, ary_e, df_meta = _build_compact_ratio_dataset(
            include_excursion=False, include_xy=False, include_t7=False
        )
        df_fb = compute_paired_intensity_ratios(
            SpectralDataBundle(ary_i, ary_e, df_meta), config={"source_tool": "K4"}
        )
        self.assertIsNotNone(plot_ratio_calendar_timeline(df_fb))
        self.assertIsNotNone(plot_ratio_spatial_xy(df_fb))
        self.assertIsNotNone(plot_ratio_t7_reuse_and_residuals(df_fb))

        df_nan_die = self.df_ratios.copy()
        df_nan_die["die"] = np.nan
        self.assertIsNotNone(plot_ratio_spatial_xy(df_nan_die, {"target_region": "UNKNOWN"}))

        ary_e_shifted = self.ary_e.copy()
        exc_idx = self.df_ratios.loc[
            self.df_ratios["is_excursion"], "source_spectrum_index"
        ].to_numpy(dtype=int)
        ary_e_shifted[exc_idx] += 0.25
        self.assertIsNotNone(plot_ratio_spectral_overlay(self.ary_i, ary_e_shifted, self.df_ratios))

        with self.assertRaises(KeyError):
            plot_ratio_spectral_overlay(
                self.ary_i,
                self.ary_e,
                self.df_ratios.drop(columns=["anchor_source_peak_intensity"]),
            )


if __name__ == "__main__":
    unittest.main()
