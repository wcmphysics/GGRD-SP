"""Unit tests for spot-overlap metrics, 6 diagnostic plots, and dispatcher."""

import tempfile
import unittest
from pathlib import Path
from typing import Any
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
    plot_overlap_distance_vs_time,
    plot_overlap_multiregion_and_shape,
    plot_overlap_prior_shot_distance,
    plot_spot_overlap_diagnostics,
)


def _make_gaussian(
    energy: np.ndarray, center: float, amp: float, sigma: float = 0.7
) -> np.ndarray:
    """Build a noiseless Gaussian peak on a flat baseline."""
    return make_gaussian_peak(energy, center, amp, sigma=sigma)


def _build_overlap_row_pair(
    ctx: dict[str, object],
    *,
    include_xy: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    """Build paired source/target metadata dicts for one overlap sample."""
    # Populate base paired metadata fields and optional die coordinates.
    src_row: dict[str, object] = {
        "spectrum_index": ctx["src_idx"],
        "target_spectrum_index": ctx["tgt_idx"],
        "tool": "K4",
        "target_tool": "J5",
        "material": ctx["material"],
        "measurement_id": f"{ctx['material']}-S-{ctx['sess']:03d}",
        "target_measurement_id": f"{ctx['material']}-T-{ctx['sess']:03d}",
        "t7_code": ctx["t7"],
        "region": ctx["reg"],
        "time": ctx["src_time"],
        "target_time": ctx["tgt_time"],
        "die": 0,
        "split": "train",
    }
    tgt_row: dict[str, object] = {
        "spectrum_index": ctx["tgt_idx"],
        "target_spectrum_index": np.nan,
        "tool": "J5",
        "target_tool": np.nan,
        "material": ctx["material"],
        "measurement_id": f"{ctx['material']}-T-{ctx['sess']:03d}",
        "target_measurement_id": np.nan,
        "t7_code": ctx["t7"],
        "region": ctx["reg"],
        "time": ctx["tgt_time"],
        "target_time": pd.NaT,
        "die": 0,
        "split": "train",
    }
    if include_xy:
        src_row["die_x"], src_row["die_y"] = ctx["src_x"], ctx["src_y"]
        tgt_row["die_x"], tgt_row["die_y"] = ctx["tgt_x"], ctx["tgt_y"]
    return src_row, tgt_row


def _compute_c1s_mult(sess: int, is_near: bool, dt_h: float) -> float:
    """Compute synthetic C1s ratio multiplier for one session."""
    if sess in (10, 11):
        return 2.2
    if not is_near:
        return 1.0
    return 1.0 + (0.35 if dt_h >= 0 else -0.25)


def _sample_session_geometry(
    sess: int,
    opts: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Sample timestamps, coordinates, and C1s multiplier for one session."""
    src_time = opts["base"] + pd.Timedelta(days=sess)
    dt_h = 3.0 if (opts["single_order"] or sess % 2 == 0) else -3.0
    is_near = opts["small_distance_only"] or (
        not opts["far_distance_only"] and sess % 2 == 0
    )
    lo, hi = (0.05, 0.25) if is_near else (0.35, 0.75)
    dist = float(rng.uniform(lo, hi))
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    src_x = float(rng.uniform(-0.2, 0.2))
    src_y = float(rng.uniform(-0.2, 0.2))
    return {
        "src_time": src_time,
        "tgt_time": src_time + pd.Timedelta(hours=dt_h),
        "src_x": src_x,
        "src_y": src_y,
        "tgt_x": src_x + dist * float(np.cos(angle)),
        "tgt_y": src_y + dist * float(np.sin(angle)),
        "c1s_mult": _compute_c1s_mult(sess, is_near, dt_h),
        "t7": "T7_001" if sess < 12 else "T7_002",
        "material": "ALO" if sess < 16 else "ALO_E",
    }


def _append_overlap_session(
    sess: int,
    opts: dict[str, Any],
    rng: np.random.Generator,
    buffers: tuple[list[np.ndarray], list[np.ndarray], list[dict[str, object]]],
    idx: int,
) -> int:
    """Append paired spectra and metadata rows for one synthetic session."""
    spectra, energies, rows = buffers
    geom = _sample_session_geometry(sess, opts, rng)
    for reg, e_lo, e_hi, center, amp in opts["regions"]:
        e_grid = np.linspace(e_lo, e_hi, opts["n_pts"])
        tgt_amp = amp * (geom["c1s_mult"] if reg == "C1s" else 1.0)
        spectra.extend(
            [
                _make_gaussian(e_grid, center, amp),
                _make_gaussian(e_grid, center, tgt_amp),
            ]
        )
        energies.extend([e_grid, e_grid])
        sr, tr = _build_overlap_row_pair(
            {"sess": sess, "src_idx": idx, "tgt_idx": idx + 1, "reg": reg, **geom},
            include_xy=opts["include_xy"],
        )
        rows.extend([sr, tr])
        idx += 2
    return idx


def _build_overlap_dataset(
    *,
    small_distance_only: bool = False,
    far_distance_only: bool = False,
    single_order: bool = False,
    include_xy: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build synthetic dataset with controllable spot distance and lag sign."""
    opts: dict[str, Any] = {
        "regions": [
            ("C1s", 281.0, 291.0, 285.0, 100.0),
            ("O1s", 526.0, 536.0, 531.0, 200.0),
            ("Al2p", 70.0, 78.0, 74.0, 150.0),
        ],
        "n_pts": 31,
        "base": pd.Timestamp("2026-01-01 00:00:00"),
        "small_distance_only": small_distance_only,
        "far_distance_only": far_distance_only,
        "single_order": single_order,
        "include_xy": include_xy,
    }
    rng = np.random.default_rng(7)
    buffers: tuple[list[np.ndarray], list[np.ndarray], list[dict[str, object]]] = (
        [],
        [],
        [],
    )
    idx = 0
    for sess in range(24):
        idx = _append_overlap_session(sess, opts, rng, buffers, idx)
    return np.vstack(buffers[0]), np.vstack(buffers[1]), pd.DataFrame(buffers[2])


class TestSpotOverlapMetrics(unittest.TestCase):
    """Tests for prior-shot d_prev_min and binned spread summary metrics."""

    def test_prior_shot_min_distance_resets_per_t7_and_uses_unpaired(self) -> None:
        """d_prev_min uses earlier shots across both tools and resets per t7."""
        e_grid = np.linspace(280.0, 290.0, 21)
        spec = _make_gaussian(e_grid, 285.0, 100.0)
        ary_i = np.vstack([spec] * 6)
        ary_e = np.vstack([e_grid] * 6)
        rows = [
            # Paired shot 1 on T7_001 (src t=0h at (0,0), tgt t=2h at (0.3,0.4))
            {
                "spectrum_index": 0, "target_spectrum_index": 1,
                "tool": "K4", "target_tool": "J5", "measurement_id": "S1",
                "t7_code": "T7_001", "region": "C1s",
                "time": "2026-01-01 00:00", "target_time": "2026-01-01 02:00",
                "die": 0, "die_x": 0.0, "die_y": 0.0,
            },
            {
                "spectrum_index": 1, "target_spectrum_index": np.nan,
                "tool": "J5", "target_tool": np.nan, "measurement_id": "T1",
                "t7_code": "T7_001", "region": "C1s",
                "time": "2026-01-01 02:00", "target_time": pd.NaT,
                "die": 0, "die_x": 0.3, "die_y": 0.4,
            },
            # Unpaired intermediate shot on T7_001 at t=3h at (1.0, 0.0)
            {
                "spectrum_index": 2, "target_spectrum_index": np.nan,
                "tool": "K4", "target_tool": np.nan, "measurement_id": "U1",
                "t7_code": "T7_001", "region": "C1s",
                "time": "2026-01-01 03:00", "target_time": pd.NaT,
                "die": 0, "die_x": 1.0, "die_y": 0.0,
            },
            # Paired shot 2 on T7_001 (src t=4h at (1.0, 0.1) -> 0.1 from U1)
            {
                "spectrum_index": 3, "target_spectrum_index": 4,
                "tool": "K4", "target_tool": "J5", "measurement_id": "S2",
                "t7_code": "T7_001", "region": "C1s",
                "time": "2026-01-01 04:00", "target_time": "2026-01-01 05:00",
                "die": 0, "die_x": 1.0, "die_y": 0.1,
            },
            {
                "spectrum_index": 4, "target_spectrum_index": np.nan,
                "tool": "J5", "target_tool": np.nan, "measurement_id": "T2",
                "t7_code": "T7_001", "region": "C1s",
                "time": "2026-01-01 05:00", "target_time": pd.NaT,
                "die": 0, "die_x": 0.3, "die_y": 0.5,
            },
            # Unpaired first shot on NEW wafer T7_002 (should reset to NaN).
            {
                "spectrum_index": 5, "target_spectrum_index": np.nan,
                "tool": "K4", "target_tool": np.nan, "measurement_id": "N1",
                "t7_code": "T7_002", "region": "C1s",
                "time": "2026-01-02 00:00", "target_time": pd.NaT,
                "die": 0, "die_x": 0.0, "die_y": 0.0,
            },
        ]
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(ary_i, ary_e, pd.DataFrame(rows)),
            config={"source_tool": "K4"},
        )
        s1 = df_ratios[df_ratios["measurement_id"] == "S1"].iloc[0]
        s2 = df_ratios[df_ratios["measurement_id"] == "S2"].iloc[0]
        self.assertTrue(np.isnan(s1["source_prior_shot_min_distance"]))
        self.assertAlmostEqual(s1["target_prior_shot_min_distance"], 0.5, places=6)
        self.assertAlmostEqual(s2["source_prior_shot_min_distance"], 0.1, places=6)
        self.assertAlmostEqual(s2["target_prior_shot_min_distance"], 0.1, places=6)
        self.assertTrue(np.isfinite(s1["source_die_center_distance"]))

    def test_spread_summary_counts_std_and_bootstrap_ci(self) -> None:
        """Verifies bin counts, std_log_ratio, and bootstrap CI ordering."""
        ary_i, ary_e, df_meta = _build_overlap_dataset()
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(ary_i, ary_e, df_meta),
            config={"source_tool": "K4"},
        )
        df_sum = compute_spot_distance_spread_summary(
            df_ratios,
            config={"target_region": "C1s", "n_bootstrap": 100, "seed": 7},
        )
        self.assertEqual(set(df_sum["subset"].unique()), {"all", "normal"})
        all_rows = df_sum[df_sum["subset"] == "all"]
        self.assertEqual(int(all_rows["n_samples"].sum()), 24)
        with_ci = all_rows[all_rows["std_ci_low"].notna()]
        self.assertGreater(len(with_ci), 0)
        self.assertTrue(
            (with_ci["std_ci_low"] <= with_ci["std_log_ratio"] + 1e-12).all()
        )
        self.assertTrue(
            (with_ci["std_log_ratio"] <= with_ci["std_ci_high"] + 1e-12).all()
        )


class TestSpotOverlapPlotsAndDispatcher(unittest.TestCase):
    """Tests for all 6 multi-region spot-overlap plots and shared dispatch."""

    @classmethod
    def setUpClass(cls) -> None:
        """Cache default synthetic overlap dataset and ratios for fast tests."""
        cls.ary_i, cls.ary_e, cls.df_meta = _build_overlap_dataset()
        cls.df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(cls.ary_i, cls.ary_e, cls.df_meta),
            config={"source_tool": "K4"},
        )

    def setUp(self) -> None:
        """Lower matplotlib DPI during unit tests to speed PNG encoding."""
        self._rc_patch = patch.dict(
            plt.rcParams, {"figure.dpi": 50, "savefig.dpi": 50}
        )
        self._rc_patch.start()

    def tearDown(self) -> None:
        """Restore matplotlib rcParams and close figures."""
        plt.close("all")
        self._rc_patch.stop()

    def test_all_six_overlap_plots_render_and_save(self) -> None:
        """End-to-end plot_spot_overlap_diagnostics writes all 6 PNG files."""
        spread_summaries = {
            reg: compute_spot_distance_spread_summary(
                self.df_ratios, config={"target_region": reg}
            )
            for reg in ("Al2p", "C1s")
        }
        open_before = set(plt.get_fignums())
        with self.assertRaises(KeyError):
            plot_overlap_binned_spread(
                self.df_ratios, {"Al2p": spread_summaries["Al2p"]}
            )
        self.assertEqual(set(plt.get_fignums()), open_before)
        with tempfile.TemporaryDirectory() as tmpdir:
            figs = plot_spot_overlap_diagnostics(
                SpectralDataBundle(self.ary_i, self.ary_e, self.df_meta),
                self.df_ratios,
                spread_summaries,
                plot_config={
                    "source_tool": "K4",
                    "output_dir": tmpdir,
                },
            )
            self.assertEqual(len(figs), 6)
            # 2 non-anchor regions (Al2p, C1s) produce 2 rows on Plots 1-4 & 6.
            self.assertEqual(len(figs[0].axes), 4)  # 2 rows x 2 cols
            self.assertEqual(len(figs[1].axes), 6)  # 2 rows x (2 + twin IQR)
            self.assertEqual(len(figs[3].axes), 8)  # 2 rows x (2 + 2 cbars)
            expected = (
                "spot_overlap_distance_by_order.png",
                "spot_overlap_binned_spread.png",
                "spot_overlap_distance_vs_time.png",
                "spot_overlap_delta_xy_map.png",
                "spot_overlap_multiregion_and_shape.png",
                "spot_overlap_prior_shot_distance.png",
            )
            for fname in expected:
                self.assertTrue((Path(tmpdir) / fname).is_file())

    def test_overlap_plot_edge_cases(self) -> None:
        """Handles missing XY, no d < 0.3 mm points, and single lag sign."""
        for kwargs in (
            {"include_xy": False},
            {"far_distance_only": True},
            {"single_order": True},
        ):
            ary_i, ary_e, df_meta = _build_overlap_dataset(**kwargs)
            df_ratios = compute_paired_intensity_ratios(
                SpectralDataBundle(ary_i, ary_e, df_meta),
                config={"source_tool": "K4"},
            )
            spread_summaries = {
                reg: compute_spot_distance_spread_summary(
                    df_ratios, config={"target_region": reg}
                )
                for reg in ("Al2p", "C1s")
            }
            self.assertIsNotNone(plot_overlap_distance_by_order(df_ratios))
            self.assertIsNotNone(
                plot_overlap_binned_spread(df_ratios, spread_summaries)
            )
            self.assertIsNotNone(plot_overlap_distance_vs_time(df_ratios))
            self.assertIsNotNone(plot_overlap_delta_xy_map(df_ratios))
            self.assertIsNotNone(
                plot_overlap_multiregion_and_shape(ary_i, ary_e, df_ratios)
            )
            self.assertIsNotNone(plot_overlap_prior_shot_distance(df_ratios))
            plt.close("all")

    def test_missing_t7_code_not_pooled_as_fake_wafer(self) -> None:
        """Missing t7_code shots stay NaN instead of pooling together."""
        e_grid = np.linspace(280.0, 290.0, 21)
        spec = _make_gaussian(e_grid, 285.0, 100.0)
        ary_i = np.vstack([spec] * 6)
        ary_e = np.vstack([e_grid] * 6)
        rows = [
            {
                "spectrum_index": 0, "target_spectrum_index": 1,
                "tool": "K4", "target_tool": "J5", "measurement_id": "A1",
                "t7_code": "T7_001", "region": "C1s",
                "time": "2026-01-01 00:00", "target_time": "2026-01-01 01:00",
                "die": 0, "die_x": 0.0, "die_y": 0.0,
            },
            {
                "spectrum_index": 1, "target_spectrum_index": np.nan,
                "tool": "J5", "target_tool": np.nan, "measurement_id": "A2",
                "t7_code": "T7_001", "region": "C1s",
                "time": "2026-01-01 01:00", "target_time": pd.NaT,
                "die": 0, "die_x": 0.1, "die_y": 0.0,
            },
            {
                "spectrum_index": 2, "target_spectrum_index": 3,
                "tool": "K4", "target_tool": "J5", "measurement_id": "M1",
                "t7_code": np.nan, "region": "C1s",
                "time": "2026-01-02 00:00", "target_time": "2026-01-02 01:00",
                "die": 0, "die_x": 0.0, "die_y": 0.0,
            },
            {
                "spectrum_index": 3, "target_spectrum_index": np.nan,
                "tool": "J5", "target_tool": np.nan, "measurement_id": "M2",
                "t7_code": np.nan, "region": "C1s",
                "time": "2026-01-02 01:00", "target_time": pd.NaT,
                "die": 0, "die_x": 0.05, "die_y": 0.0,
            },
            {
                "spectrum_index": 4, "target_spectrum_index": 5,
                "tool": "K4", "target_tool": "J5", "measurement_id": "M3",
                "t7_code": np.nan, "region": "C1s",
                "time": "2026-01-10 00:00", "target_time": "2026-01-10 01:00",
                "die": 0, "die_x": 0.0, "die_y": 0.0,
            },
            {
                "spectrum_index": 5, "target_spectrum_index": np.nan,
                "tool": "J5", "target_tool": np.nan, "measurement_id": "M4",
                "t7_code": np.nan, "region": "C1s",
                "time": "2026-01-10 01:00", "target_time": pd.NaT,
                "die": 0, "die_x": 0.05, "die_y": 0.0,
            },
        ]
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(ary_i, ary_e, pd.DataFrame(rows)),
            config={"source_tool": "K4"},
        )
        m3 = df_ratios[df_ratios["measurement_id"] == "M3"].iloc[0]
        self.assertTrue(np.isnan(m3["source_prior_shot_min_distance"]))
        self.assertTrue(np.isnan(m3["target_prior_shot_min_distance"]))

    def test_dispatcher_shares_df_ratios_across_both_suites(self) -> None:
        """Orchestrator shares one compute call; built-in specs stay pure."""
        # Full PNG saving is covered by test_all_six_*_render_and_save.
        self.assertTrue(DEFAULT_PLOT_TOGGLES["intensity_ratio_diagnostics"])
        self.assertTrue(DEFAULT_PLOT_TOGGLES["spot_overlap_diagnostics"])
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
                    bundle,
                    config={"source_tool": "K4"},
                    run_ratio=False,
                    run_overlap=False,
                )
            self.assertEqual(mock_off.call_count, 0)
            self.assertEqual(diag_off, DiagnosticsResult())
            rendered_off = dispatch_visualizations(
                VisualizationInputs(
                    data_original=bundle, diagnostics_result=diag_off
                ),
                config={
                    "show_plots": False,
                    "output_directory": tmpdir_off,
                    "source_tool": "K4",
                    "plots": toggles,
                },
            )
            self.assertEqual(rendered_off, [])
            self.assertEqual(list(Path(tmpdir_off).glob("*.png")), [])

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "show_plots": True,
                "output_directory": tmpdir,
                "source_tool": "K4",
                "plots": toggles,
            }
            with patch(
                "diagnostics.orchestration.compute_paired_intensity_ratios",
                wraps=compute_paired_intensity_ratios,
            ) as mock_compute:
                diag = run_data_diagnostics(
                    bundle, cfg, run_ratio=True, run_overlap=True
                )
            self.assertEqual(mock_compute.call_count, 1)
            self.assertIs(diag.df_intensity_ratios, diag.df_overlap_ratios)
            self.assertIsNotNone(diag.df_variance_decomposition)
            self.assertIsNotNone(diag.spot_spread_summaries)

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
                    VisualizationInputs(
                        data_original=bundle, diagnostics_result=diag
                    ),
                    config=cfg,
                )
            self.assertEqual(mock_ratio_plot.call_count, 1)
            self.assertEqual(mock_overlap_plot.call_count, 1)
            self.assertIs(
                mock_ratio_plot.call_args.args[1], diag.df_intensity_ratios
            )
            self.assertIs(
                mock_ratio_plot.call_args.args[2],
                diag.df_variance_decomposition,
            )
            self.assertIs(
                mock_overlap_plot.call_args.args[1], diag.df_overlap_ratios
            )
            self.assertIs(
                mock_overlap_plot.call_args.args[2], diag.spot_spread_summaries
            )
            self.assertEqual(
                set(rendered),
                {"intensity_ratio_diagnostics", "spot_overlap_diagnostics"},
            )


if __name__ == "__main__":
    unittest.main()
