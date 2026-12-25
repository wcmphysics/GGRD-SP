"""Unit tests for intensity ratio computations, plots, and dispatcher."""

from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostics.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_ratio_variance_decomposition,
)
from diagnostics.plot_specs import get_diagnostic_plot_specs
from utility.bundle import SpectralDataBundle
from utility.contracts import VisualizationInputs
from visualization.dispatcher import DEFAULT_PLOT_TOGGLES, dispatch_visualizations
from diagnostics.plot_intensity_ratio import (
    plot_intensity_ratio_diagnostics,
    plot_ratio_calendar_timeline,
    plot_ratio_spatial_xy,
    plot_ratio_spectral_overlay,
    plot_ratio_t7_reuse_and_residuals,
    plot_ratio_variance_decomposition,
    plot_ratio_vs_signed_time_diff,
)


def _make_gaussian(
    energy: np.ndarray, center: float, amp: float, sigma: float = 0.7
) -> np.ndarray:
    """Build a noiseless Gaussian peak on a flat baseline."""
    return 10.0 + amp * np.exp(-0.5 * ((energy - center) / sigma) ** 2)


def _make_pair_meta_rows(
    pair_ctx: dict[str, object],
    include_t7: bool,
    include_xy: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build paired source and target metadata row dicts for one spectrum."""
    # Construct base paired source/target dicts and optional t7/XY fields.
    src_row: dict[str, object] = {
        "spectrum_index": pair_ctx["src_idx"],
        "target_spectrum_index": pair_ctx["tgt_idx"],
        "tool": "K4",
        "target_tool": "J5",
        "material": pair_ctx["material"],
        "measurement_id": f"{pair_ctx['material']}-S-{pair_ctx['sess']:03d}",
        "target_measurement_id": f"{pair_ctx['material']}-T-{pair_ctx['sess']:03d}",
        "region": pair_ctx["reg"],
        "time": pair_ctx["src_time"],
        "target_time": pair_ctx["tgt_time"],
        "die": pair_ctx["die"],
        "split": "train",
    }
    tgt_row: dict[str, object] = {
        "spectrum_index": pair_ctx["tgt_idx"],
        "target_spectrum_index": np.nan,
        "tool": "J5",
        "target_tool": np.nan,
        "material": pair_ctx["material"],
        "measurement_id": f"{pair_ctx['material']}-T-{pair_ctx['sess']:03d}",
        "target_measurement_id": np.nan,
        "region": pair_ctx["reg"],
        "time": pair_ctx["tgt_time"],
        "target_time": pd.NaT,
        "die": pair_ctx["die"],
        "split": "train",
    }
    if include_t7:
        src_row["t7_code"] = pair_ctx["t7"]
        tgt_row["t7_code"] = pair_ctx["t7"]
    if include_xy:
        src_row["die_x"], src_row["die_y"] = pair_ctx["src_x"], pair_ctx["src_y"]
        tgt_row["die_x"], tgt_row["die_y"] = pair_ctx["tgt_x"], pair_ctx["tgt_y"]
    return src_row, tgt_row


def _build_synthetic_paired_dataset(
    *,
    include_excursion: bool = True,
    include_xy: bool = True,
    include_t7: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build paired ALO-like dataset with controllable C1s ratio excursion."""
    regions = [
        ("C1s", 281.0, 291.0, 285.0, 100.0),
        ("O1s", 526.0, 536.0, 531.0, 200.0),
        ("Al2p", 70.0, 78.0, 74.0, 150.0),
        ("Si2p", 97.0, 107.0, 102.0, 80.0),
    ]
    n_pts = 81
    rng = np.random.default_rng(42)
    spectra: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    meta_rows: list[dict[str, object]] = []
    base_time = pd.Timestamp("2026-01-01 00:00:00")
    idx = 0

    # Synthesize sessions with optional C1s excursion, t7 swaps, and jitter.
    for sess in range(18):
        src_time = base_time + pd.Timedelta(days=sess * 2)
        dt_h = 3.0 if sess % 2 == 0 else -4.0
        tgt_time = src_time + pd.Timedelta(hours=dt_h)
        is_exc = include_excursion and (7 <= sess <= 10)
        c1s_mult = 2.0 if is_exc else (1.0 + 0.015 * (sess % 6))
        t7 = "T7_001" if sess < 9 else "T7_002"

        for die in (0, 1):
            src_x = float(rng.uniform(-0.75, 0.75)) + die * 50.0
            src_y = float(rng.uniform(-0.75, 0.75)) + die * 50.0
            tgt_x = src_x + float(rng.uniform(-0.4, 0.4))
            tgt_y = src_y + float(rng.uniform(-0.4, 0.4))
            for reg, e_lo, e_hi, center, amp in regions:
                e_grid = np.linspace(e_lo, e_hi, n_pts)
                tgt_amp = amp * (c1s_mult if reg == "C1s" else 1.0)
                spectra.extend(
                    [
                        _make_gaussian(e_grid, center, amp),
                        _make_gaussian(e_grid, center + 0.2, tgt_amp),
                    ]
                )
                energies.extend([e_grid, e_grid])
                src_row, tgt_row = _make_pair_meta_rows(
                    {
                        "sess": sess,
                        "src_idx": idx,
                        "tgt_idx": idx + 1,
                        "material": "ALO" if sess % 3 != 0 else "ALO_E",
                        "reg": reg,
                        "src_time": src_time,
                        "tgt_time": tgt_time,
                        "die": die,
                        "t7": t7,
                        "src_x": src_x,
                        "src_y": src_y,
                        "tgt_x": tgt_x,
                        "tgt_y": tgt_y,
                    },
                    include_t7=include_t7,
                    include_xy=include_xy,
                )
                meta_rows.extend([src_row, tgt_row])
                idx += 2

    return np.vstack(spectra), np.vstack(energies), pd.DataFrame(meta_rows)


class TestIntensityRatioComputation(unittest.TestCase):
    """Tests for double ratios, lag, reuse counts, and R^2 decomposition."""

    def test_double_ratio_signed_lag_reuse_and_spot_distance(self) -> None:
        """Verifies double ratios, signed dt, t7 reuse count, and distance."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset()
        df_ratios = compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta), config={"source_tool": "K4"}
        )
        self.assertEqual(len(df_ratios), 18 * 2 * 4)
        self.assertEqual(df_ratios["anchor_region"].iloc[0], "O1s")
        self.assertEqual(df_ratios["target_region"].iloc[0], "C1s")

        # Signed pairing lag preserves positive and negative order signs.
        dts = set(df_ratios["signed_time_diff_hours"].round(3).unique())
        self.assertEqual(dts, {-4.0, 3.0})

        # Chronological t7_reuse_count resets for each physical t7_code.
        t7_1 = df_ratios[df_ratios["t7_code"] == "T7_001"]["t7_reuse_count"]
        t7_2 = df_ratios[df_ratios["t7_code"] == "T7_002"]["t7_reuse_count"]
        self.assertEqual(int(t7_1.min()), 1)
        self.assertEqual(int(t7_1.max()), 9)
        self.assertEqual(int(t7_2.min()), 1)
        self.assertEqual(int(t7_2.max()), 9)

        # Inter-tool spot distance matches hypot(delta_die_x, delta_die_y).
        expected_d = np.hypot(df_ratios["delta_die_x"], df_ratios["delta_die_y"])
        np.testing.assert_allclose(
            df_ratios["inter_tool_spot_distance"], expected_d
        )

        # Net-area double ratio captures the exact 2.0x excursion cleanly.
        c1s = df_ratios[df_ratios["region"] == "C1s"]
        exc = c1s[c1s["is_excursion"]]
        self.assertGreater(len(exc), 0)
        np.testing.assert_allclose(exc["area_double_ratio"], 2.0, atol=0.05)

        # Non-drifting bulk region Al2p stays at ~1.0 (discrete 0.2 eV shift).
        al2p = df_ratios[df_ratios["region"] == "Al2p"]
        np.testing.assert_allclose(al2p["peak_double_ratio"], 1.0, atol=0.01)
        np.testing.assert_allclose(al2p["area_double_ratio"], 1.0, atol=1e-4)

    def test_explicit_excursion_window_and_invalid_inputs(self) -> None:
        """Verifies explicit excursion_window override and error handling."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset()
        df_win = compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta),
            config={
                "source_tool": "K4",
                "excursion_window": ["2026-01-15", "2026-01-21"],
            },
        )
        exc_times = df_win.loc[df_win["is_excursion"], "time"]
        self.assertTrue(
            ((exc_times >= "2026-01-15") & (exc_times <= "2026-01-21")).all()
        )
        self.assertGreater(len(exc_times), 0)

        with self.assertRaises(ValueError):
            compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta), config={"anchor_region": "MISSING"}
            )
        with self.assertRaises(ValueError):
            compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta), config={"excursion_window": ["2026-01-01"]}
            )

    def test_variance_decomposition_tracks_signal_and_handles_missing(self) -> None:
        """Progressive R^2 detects excursion signal and handles missing cols."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset(
            include_xy=False, include_t7=False
        )
        df_ratios = compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta), config={"source_tool": "K4"}
        )
        df_r2 = compute_ratio_variance_decomposition(
            df_ratios, config={"metric": "net_area"}
        )
        self.assertEqual(len(df_r2), 6)
        self.assertGreater(float(df_r2["r2_score"].iloc[0]), 0.3)
        self.assertFalse(bool(df_r2.loc[df_r2["step_index"] == 2, "active"].iloc[0]))
        self.assertFalse(bool(df_r2.loc[df_r2["step_index"] == 5, "active"].iloc[0]))

    def test_nan_metadata_nat_time_and_missing_columns(self) -> None:
        """Handles NaN trace metadata, NaT timestamps, and missing meas ID."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset()
        df_bad = df_meta.copy()
        df_bad.loc[df_bad.index[0], "measurement_id"] = np.nan
        df_bad.loc[df_bad.index[0], "split"] = np.nan
        df_ratios = compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_bad), config={"source_tool": "K4"}
        )
        self.assertTrue(df_ratios["measurement_id"].isna().any())
        self.assertTrue(df_ratios["split"].isna().any())
        self.assertTrue(df_ratios["t7_reuse_count"].notna().all())

        # Missing measurement_id and NaT time must not crash R^2 decomposition.
        df_no_id = df_ratios.drop(columns=["measurement_id"]).copy()
        df_no_id.loc[df_no_id.index[0], "time"] = pd.NaT
        df_r2 = compute_ratio_variance_decomposition(df_no_id)
        self.assertEqual(len(df_r2), 6)


class TestIntensityRatioPlotsAndDispatcher(unittest.TestCase):
    """Tests for all 6 diagnostic plots, fallbacks, and dispatcher wiring."""

    def tearDown(self) -> None:
        """Close all matplotlib figures created during each test."""
        plt.close("all")

    def test_all_six_plots_render_and_save(self) -> None:
        """End-to-end diagnostics write 5 multi-view + 3 overlay PNGs."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset()
        with tempfile.TemporaryDirectory() as tmpdir:
            figs = plot_intensity_ratio_diagnostics(
                ary_i,
                ary_e,
                df_meta,
                plot_config={
                    "source_tool": "K4",
                    "output_dir": tmpdir,
                    "metric": "net_area",
                },
            )
            # 5 multi-view figures + 3 non-anchor per-region spectral overlays.
            self.assertEqual(len(figs), 8)
            self.assertEqual(len(figs[0].axes), 6)  # 3 rows x 2 materials
            self.assertEqual(len(figs[1].axes), 15)  # 3 rows x (3 + 2 cbars)
            self.assertEqual(len(figs[2].axes), 3)  # 3 non-anchor regions
            self.assertEqual(len(figs[3].axes), 9)  # 3 region rows x 3 panels
            expected_files = (
                "intensity_ratio_calendar_timeline.png",
                "intensity_ratio_spatial_xy.png",
                "intensity_ratio_signed_time_diff.png",
                "intensity_ratio_t7_reuse_residuals.png",
                "intensity_ratio_variance_decomposition.png",
                "intensity_ratio_spectral_overlay_Al2p.png",
                "intensity_ratio_spectral_overlay_C1s.png",
                "intensity_ratio_spectral_overlay_Si2p.png",
            )
            for fname in expected_files:
                self.assertTrue((Path(tmpdir) / fname).is_file())

    def test_multimaterial_and_order_coloring_labels(self) -> None:
        """Verifies material legends in reuse plot and order labels in lag."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset()
        df_ratios = compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta), config={"source_tool": "K4"}
        )
        fig_lag = plot_ratio_vs_signed_time_diff(df_ratios)
        lag_labels = fig_lag.axes[0].get_legend_handles_labels()[1]
        self.assertTrue(any("Source first" in lbl for lbl in lag_labels))
        self.assertTrue(any("Target first" in lbl for lbl in lag_labels))

        fig_reuse = plot_ratio_t7_reuse_and_residuals(df_ratios)
        # Panel B (index 1) and Panel C (index 2) carry material legends.
        panel_b_labels = fig_reuse.axes[1].get_legend_handles_labels()[1]
        panel_c_labels = fig_reuse.axes[2].get_legend_handles_labels()[1]
        self.assertIn("ALO", panel_b_labels)
        self.assertIn("ALO_E", panel_b_labels)
        self.assertIn("ALO", panel_c_labels)
        self.assertIn("ALO_E", panel_c_labels)

    def test_plot_fallbacks_without_xy_t7_or_excursion(self) -> None:
        """Plots handle missing die_x/die_y, t7_code, or excursion rows."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset(
            include_excursion=False, include_xy=False, include_t7=False
        )
        df_ratios = compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta), config={"source_tool": "K4"}
        )
        df_r2 = compute_ratio_variance_decomposition(df_ratios)

        self.assertIsNotNone(plot_ratio_calendar_timeline(df_ratios))
        self.assertIsNotNone(plot_ratio_spatial_xy(df_ratios))
        self.assertIsNotNone(plot_ratio_spectral_overlay(ary_i, ary_e, df_ratios))
        self.assertIsNotNone(plot_ratio_vs_signed_time_diff(df_ratios))
        self.assertIsNotNone(plot_ratio_t7_reuse_and_residuals(df_ratios))
        self.assertIsNotNone(plot_ratio_variance_decomposition(df_r2))

    def test_plot_edge_cases_missing_region_shifted_grid_and_cols(self) -> None:
        """Handles absent target_region, shifted grids, and missing columns."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset()
        df_ratios = compute_paired_intensity_ratios(SpectralDataBundle(ary_i, ary_e, df_meta), config={"source_tool": "K4"}
        )
        df_nan_die = df_ratios.copy()
        df_nan_die["die"] = np.nan
        self.assertIsNotNone(
            plot_ratio_spatial_xy(df_nan_die, {"target_region": "UNKNOWN"})
        )

        # Shifted energy grid on excursion rows still overlays cleanly.
        ary_e_shifted = ary_e.copy()
        exc_idx = df_ratios.loc[
            df_ratios["is_excursion"], "source_spectrum_index"
        ].to_numpy(dtype=int)
        ary_e_shifted[exc_idx] += 0.25
        self.assertIsNotNone(
            plot_ratio_spectral_overlay(ary_i, ary_e_shifted, df_ratios)
        )

        with self.assertRaises(KeyError):
            plot_ratio_spectral_overlay(
                ary_i,
                ary_e,
                df_ratios.drop(columns=["anchor_source_peak_intensity"]),
            )

    def test_dispatcher_default_toggle_and_dispatch(self) -> None:
        """intensity_ratio_diagnostics defaults True and dispatches cleanly."""
        self.assertTrue(DEFAULT_PLOT_TOGGLES["intensity_ratio_diagnostics"])
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset()
        with tempfile.TemporaryDirectory() as tmpdir:
            rendered = dispatch_visualizations(
                VisualizationInputs(
                    data_original=SpectralDataBundle(ary_i, ary_e, df_meta)
                ),
                config={
                    "show_plots": True,
                    "output_directory": tmpdir,
                    "source_tool": "K4",
                    "plots": {
                        k: (k == "intensity_ratio_diagnostics")
                        for k in DEFAULT_PLOT_TOGGLES
                    },
                },
                extra_specs=get_diagnostic_plot_specs(),
            )
            self.assertEqual(rendered, ["intensity_ratio_diagnostics"])
            self.assertTrue(
                (Path(tmpdir) / "intensity_ratio_calendar_timeline.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
