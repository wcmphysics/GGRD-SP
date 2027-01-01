"""Contract tests for shared diagnostic compute, GP plot cache, and shift CSV archival."""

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

from diagnostics.intensity_ratio import compute_paired_intensity_ratios
from diagnostics.orchestration import run_data_diagnostics
from schemas.bundle import SpectralDataBundle
from schemas.contracts import DiagnosticsResult, GPFluxResult, VisualizationInputs
from tests.helpers import make_gaussian_peak
from utility.energy_shift import compute_paired_energy_shifts
from utility.run_output import save_run_metric_tables
from visualization.dispatcher import DEFAULT_PLOT_TOGGLES, dispatch_visualizations
from visualization.plot_gp_flux import (
    plot_gp_die_flux_timeline,
    plot_gp_flux_kernel_contributions,
)


def _build_minimal_overlap_bundle() -> SpectralDataBundle:
    """Build a compact 4-session x 3-region x 11-point paired bundle."""
    regions = (
        ("C1s", 281.0, 291.0, 285.0, 100.0),
        ("O1s", 526.0, 536.0, 531.0, 200.0),
        ("Al2p", 70.0, 78.0, 74.0, 150.0),
    )
    base = pd.Timestamp("2026-01-01 00:00:00")
    spectra: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    idx = 0
    for sess in range(4):
        src_time = base + pd.Timedelta(days=sess)
        tgt_time = src_time + pd.Timedelta(hours=3.0 if sess % 2 == 0 else -3.0)
        t7 = "T7_001" if sess < 2 else "T7_002"
        mat = "ALO_QC" if sess < 3 else "ALO_E"
        dist = 0.1 + 0.15 * sess
        for reg, e_lo, e_hi, center, amp in regions:
            e_grid = np.linspace(e_lo, e_hi, 11)
            tgt_amp = amp * (1.8 if (reg == "C1s" and sess == 2) else 1.0)
            spectra.extend([make_gaussian_peak(e_grid, center, amp), make_gaussian_peak(e_grid, center, tgt_amp)])
            energies.extend([e_grid, e_grid])
            rows.append(
                {
                    "spectrum_index": idx,
                    "target_spectrum_index": idx + 1,
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": mat,
                    "measurement_id": f"{mat}-S-{sess:03d}",
                    "target_measurement_id": f"{mat}-T-{sess:03d}",
                    "t7_code": t7,
                    "region": reg,
                    "time": src_time,
                    "target_time": tgt_time,
                    "die": 0,
                    "die_x": 0.0,
                    "die_y": 0.0,
                    "split": "train",
                }
            )
            rows.append(
                {
                    "spectrum_index": idx + 1,
                    "target_spectrum_index": np.nan,
                    "tool": "J5",
                    "target_tool": np.nan,
                    "subject": mat,
                    "measurement_id": f"{mat}-T-{sess:03d}",
                    "target_measurement_id": np.nan,
                    "t7_code": t7,
                    "region": reg,
                    "time": tgt_time,
                    "target_time": pd.NaT,
                    "die": 0,
                    "die_x": dist,
                    "die_y": 0.0,
                    "split": "train",
                }
            )
            idx += 2
    return SpectralDataBundle(np.vstack(spectra), np.vstack(energies), pd.DataFrame(rows))


def _build_synthetic_gp_result() -> GPFluxResult:
    """Build a minimal precomputed GPFluxResult without GPyTorch training."""
    from schemas.contracts import GPFluxGroupDataset, StandardScalerStats

    keys = (("J4", "TiAlC", "RCP_A"), ("J5", "TiAlC", "RCP_A"))
    datasets: dict[Any, GPFluxGroupDataset] = {}
    timeline_cache: dict[Any, dict[str, Any] | None] = {}
    contrib_cache: dict[Any, dict[str, Any] | None] = {}
    for key in keys:
        datasets[key] = GPFluxGroupDataset(
            tool=key[0],
            subject=key[1],
            recipe=key[2],
            die_df=pd.DataFrame(
                {
                    "die_idx": [0, 0],
                    "time_days": [0.0, 1.0],
                    "total_flux_single_die": [100.0, 95.0],
                    "split": ["train", "val"],
                }
            ),
            train_x=None,
            train_y=None,
            val_x=None,
            val_y=None,
            test_x=None,
            test_y=None,
            scaler=StandardScalerStats(mean=97.5, std=2.5),
            target_column="total_flux_single_die",
        )
        timeline_cache[key] = {
            "grid_t": np.array([0.0, 1.0]),
            "pred_mean": np.array([100.0, 95.0]),
            "pred_lower": np.array([90.0, 85.0]),
            "pred_upper": np.array([110.0, 105.0]),
            "pts_pred": np.array([100.0, 95.0]),
        }
        contrib_cache[key] = {
            "times": np.array([0.0, 1.0]),
            "baseline": np.array([98.0, 98.0]),
            "terms": [("RBF 1", np.array([2.0, -3.0]))],
            "total": np.array([100.0, 95.0]),
        }
    return GPFluxResult(
        models={key: (None, None) for key in keys},
        datasets=datasets,
        config={"plot": {"plot_die": 0}},
        plot_data={
            0: {
                "timeline": timeline_cache,
                "kernel_contributions": contrib_cache,
            }
        },
        df_metrics=pd.DataFrame(),
    )


def _build_minimal_shift_bundle() -> SpectralDataBundle:
    """Build a compact 2-material x 2-region x 21-point paired bundle."""
    spectra: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    idx = 0
    for code, ts, shift in (
        ("PMG_QC", "2026-01-01 00:00:00", 0.35),
        ("PMG_E1", "2026-01-03 00:00:00", 0.50),
    ):
        for region, center in (("Ti2p", 458.0), ("O1s", 530.0)):
            e_grid = np.linspace(center - 6.0, center + 6.0, 21)
            src_y = 5.0 + 80.0 * np.exp(-0.5 * ((e_grid - center) / 0.7) ** 2)
            tgt_y = 5.0 + 80.0 * np.exp(-0.5 * ((e_grid - (center + shift)) / 0.7) ** 2)
            spectra.extend([src_y, tgt_y])
            energies.extend([e_grid, e_grid])
            rows.append(
                {
                    "spectrum_index": idx,
                    "target_spectrum_index": idx + 1,
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": code,
                    "region": region,
                    "time": ts,
                    "die": 0,
                }
            )
            rows.append(
                {
                    "spectrum_index": idx + 1,
                    "target_spectrum_index": np.nan,
                    "tool": "J5",
                    "target_tool": np.nan,
                    "subject": code,
                    "region": region,
                    "time": ts,
                    "die": 0,
                }
            )
            idx += 2
    return SpectralDataBundle(np.vstack(spectra), np.vstack(energies), pd.DataFrame(rows))


class TestDiagnosticAndPlotContracts(unittest.TestCase):
    """Fast contract checks for shared diagnostic compute, GP cache, and CSV archival."""

    def setUp(self) -> None:
        self._rc_patch = patch.dict(plt.rcParams, {"figure.dpi": 50, "savefig.dpi": 50})
        self._rc_patch.start()

    def tearDown(self) -> None:
        plt.close("all")
        self._rc_patch.stop()

    def test_dispatcher_shares_df_ratios_across_both_suites(self) -> None:
        """Orchestrator shares one compute call across ratio and overlap specs."""
        bundle = _build_minimal_overlap_bundle()
        toggles = {k: k in ("intensity_ratio_diagnostics", "spot_overlap_diagnostics") for k in DEFAULT_PLOT_TOGGLES}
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
                    "show_plots": False,
                    "output_directory": tmpdir_off,
                    "source_tool": "K4",
                    "plots": toggles,
                },
            )
            self.assertEqual(rendered_off, [])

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
                diag = run_data_diagnostics(bundle, cfg, run_ratio=True, run_overlap=True)
            self.assertEqual(mock_compute.call_count, 1)
            self.assertIs(diag.df_intensity_ratios, diag.df_overlap_ratios)
            from schemas.protocols import NamedFigure

            with (
                patch(
                    "visualization.diagnostic_specs.build_intensity_ratio_diagnostic_figures",
                    return_value=[
                        NamedFigure(stem="ir_test", figure=object(), rendered_name="intensity_ratio_diagnostics")
                    ],
                ) as mock_ratio_plot,
                patch(
                    "visualization.diagnostic_specs.build_spot_overlap_diagnostic_figures",
                    return_value=[
                        NamedFigure(stem="so_test", figure=object(), rendered_name="spot_overlap_diagnostics")
                    ],
                ) as mock_overlap_plot,
                patch("visualization.dispatcher.save_figure") as mock_save,
            ):
                rendered = dispatch_visualizations(
                    VisualizationInputs(data_original=bundle, diagnostics_result=diag),
                    config=cfg,
                )
            self.assertEqual(mock_ratio_plot.call_count, 1)
            self.assertEqual(mock_overlap_plot.call_count, 1)
            self.assertEqual(mock_save.call_count, 2)
            self.assertEqual(
                set(rendered),
                {"intensity_ratio_diagnostics", "spot_overlap_diagnostics"},
            )

    def test_gp_flux_plots_reuse_cache_and_fail_fast(self) -> None:
        """GP timeline and kernel plots reuse plot_data cache and reject uncached dies."""
        gp_res = _build_synthetic_gp_result()
        cfg = {"plot": {"plot_die": 0}}
        with patch("models.gp_flux_analysis.predict_gp_die_flux") as mock_pred:
            fig_tl, (ax_s, _) = plot_gp_die_flux_timeline(gp_res, cfg)
            fig_k, _ = plot_gp_flux_kernel_contributions(gp_res, cfg)
            self.assertEqual(mock_pred.call_count, 0)
        self.assertIsNotNone(fig_tl)
        self.assertIsNotNone(fig_k)
        self.assertIn("Die 0", ax_s.get_title())
        with self.assertRaisesRegex(ValueError, "plot_die=1"):
            plot_gp_die_flux_timeline(gp_res, {"plot": {"plot_die": 1}})
        empty_res = GPFluxResult(models={}, datasets={}, config=gp_res.config, plot_data={}, df_metrics=pd.DataFrame())
        _, axes_empty = plot_gp_flux_kernel_contributions(empty_res, cfg)
        self.assertEqual(axes_empty, ())

    def test_compute_paired_shifts_includes_path_and_trace_metadata(self) -> None:
        """Peak shift DataFrame carries path, trace metadata, and saves cleanly to CSV."""
        base_bundle = _build_minimal_shift_bundle()
        df_with_meta = base_bundle.df_meta.copy()
        df_with_meta["path"] = [f"/data/spec_{i}.vms" for i in range(len(df_with_meta))]
        df_with_meta["measurement_id"] = [f"M_{i // 2}" for i in range(len(df_with_meta))]
        df_with_meta["target_measurement_id"] = [
            f"M_{i // 2}_T" if pd.notna(v) else None for i, v in enumerate(df_with_meta["target_spectrum_index"])
        ]
        df_with_meta["split"] = "train"
        df_shifts = compute_paired_energy_shifts(
            SpectralDataBundle(base_bundle.ary_intensity, base_bundle.ary_energy, df_with_meta),
            config={"source_tool": "K4"},
        )
        for col in (
            "path",
            "measurement_id",
            "target_measurement_id",
            "source_tool",
            "target_tool",
            "split",
            "source_peak_energy",
            "target_peak_energy",
            "delta_e",
        ):
            self.assertIn(col, df_shifts.columns)
        self.assertTrue(df_shifts["path"].str.endswith(".vms").all())

        df_no_path = compute_paired_energy_shifts(base_bundle, config={"source_tool": "K4"})
        self.assertIn("path", df_no_path.columns)
        self.assertTrue(df_no_path["path"].isna().all())

        with tempfile.TemporaryDirectory() as tmpdir:
            written = save_run_metric_tables(Path(tmpdir), {"peak_energy_shifts": df_shifts})
            csv_path = Path(tmpdir) / "peak_energy_shifts.csv"
            self.assertIn(csv_path, written)
            loaded = pd.read_csv(csv_path)
            self.assertEqual(len(loaded), len(df_shifts))
            self.assertIn("path", loaded.columns)


if __name__ == "__main__":
    unittest.main()
