"""Unit tests for cross-tool binding-energy shift diagnostic plots."""

from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utility.bundle import SpectralDataBundle
from utility.energy_shift import (
    _estimate_peak_energies_batch,
    compute_paired_energy_shifts,
    estimate_peak_energy,
)
from visualization.plot_energy_shift import plot_energy_shift_diagnostics


class TestPeakEnergyEstimator(unittest.TestCase):
    """Tests for sub-grid Savitzky-Golay + centroid peak energy estimation."""

    def tearDown(self) -> None:
        plt.close("all")

    def test_subgrid_peak_accuracy_and_noise_robustness(self) -> None:
        """Estimator recovers sub-grid peak despite a single-point spike."""
        energy = np.linspace(450.0, 466.0, 161)  # 0.1 eV step
        true_peak = 458.34
        clean = 10.0 + 100.0 * np.exp(-0.5 * ((energy - true_peak) / 0.8) ** 2)

        # Inject a sharp single-point spike away from the true peak.
        spiky = clean.copy()
        spiky[20] = 150.0  # raw argmax would jump to 452.0 eV
        est = estimate_peak_energy(spiky, energy)
        self.assertAlmostEqual(est, true_peak, delta=0.08)

    def test_descending_energy_and_flat_spectrum(self) -> None:
        """Handles descending energy grids and flat spectra safely."""
        energy = np.linspace(110.0, 95.0, 100)
        true_peak = 102.4
        y = 50.0 * np.exp(-0.5 * ((energy - true_peak) / 0.7) ** 2)
        est = estimate_peak_energy(y, energy)
        self.assertAlmostEqual(est, true_peak, delta=0.08)

        flat_est = estimate_peak_energy(np.ones_like(energy), energy)
        self.assertTrue(np.isfinite(flat_est))

    def test_invalid_inputs_raise(self) -> None:
        """Empty or mismatched arrays raise ValueError."""
        with self.assertRaises(ValueError):
            estimate_peak_energy(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            estimate_peak_energy(np.ones(5), np.ones(6))

    def test_batch_peak_energy_matches_scalar_exact(self) -> None:
        """Batched savgol peak estimator matches scalar on all edge cases."""
        e_asc_1 = np.linspace(450.0, 466.0, 161)  # 0.1 eV step
        e_asc_2 = np.linspace(525.0, 535.0, 161)  # 0.0625 eV step (diff win)
        e_desc = e_asc_1[::-1].copy()
        y_1 = 10.0 + 90.0 * np.exp(-0.5 * ((e_asc_1 - 458.34) / 0.8) ** 2)
        y_2 = 5.0 + 70.0 * np.exp(-0.5 * ((e_asc_2 - 530.12) / 0.6) ** 2)
        y_desc = 10.0 + 90.0 * np.exp(-0.5 * ((e_desc - 457.61) / 0.9) ** 2)
        y_flat = np.full_like(e_asc_1, 20.0)
        y_nan = y_1.copy()
        y_nan[5] = np.nan
        ary_y = np.vstack([y_1, y_2, y_desc, y_flat, y_nan])
        ary_e = np.vstack([e_asc_1, e_asc_2, e_desc, e_asc_1, e_asc_1])

        batch_res = _estimate_peak_energies_batch(
            ary_y, ary_e, smooth_window_ev=0.8, top_fraction=0.85
        )
        scalar_res = np.array(
            [
                estimate_peak_energy(
                    ary_y[i], ary_e[i], smooth_window_ev=0.8, top_fraction=0.85
                )
                for i in range(len(ary_y))
            ]
        )
        np.testing.assert_array_equal(batch_res, scalar_res)


class TestEnergyShiftPlots(unittest.TestCase):
    """Tests for paired energy shift computation, plots, and dispatcher."""

    def setUp(self) -> None:
        self.energy = np.linspace(452.0, 464.0, 121)
        rows_meta: list[dict[str, object]] = []
        spectra: list[np.ndarray] = []

        configs = [
            ("PMG", "2026-01-01 00:00:00", 0, 0.35),
            ("PMG", "2026-01-02 00:00:00", 1, -0.25),
            ("PMG_E1", "2026-01-03 00:00:00", 0, 0.50),
            ("PMG_E2", "2026-01-04 00:00:00", 2, -0.40),
        ]
        idx = 0
        for code, ts, die, shift in configs:
            for region, center in [("Ti2p", 458.0), ("O1s", 530.0)]:
                e_grid = np.linspace(center - 6.0, center + 6.0, 121)
                src_y = 5.0 + 80.0 * np.exp(-0.5 * ((e_grid - center) / 0.7) ** 2)
                tgt_y = 5.0 + 80.0 * np.exp(
                    -0.5 * ((e_grid - (center + shift)) / 0.7) ** 2
                )
                src_idx = idx
                tgt_idx = idx + 1
                spectra.extend([src_y, tgt_y])
                rows_meta.append(
                    {
                        "spectrum_index": src_idx,
                        "target_spectrum_index": tgt_idx,
                        "tool": "K4",
                        "target_tool": "J5",
                        "material": code,
                        "region": region,
                        "time": ts,
                        "die": die,
                    }
                )
                rows_meta.append(
                    {
                        "spectrum_index": tgt_idx,
                        "target_spectrum_index": np.nan,
                        "tool": "J5",
                        "target_tool": np.nan,
                        "material": code,
                        "region": region,
                        "time": ts,
                        "die": die,
                    }
                )
                idx += 2

        self.ary_intensity = np.vstack(spectra)
        self.ary_energy = np.vstack(
            [
                np.linspace(r["region"] == "Ti2p" and 452.0 or 524.0,
                            r["region"] == "Ti2p" and 464.0 or 536.0,
                            121)
                for r in rows_meta
            ]
        )
        self.df_meta = pd.DataFrame(rows_meta)

    def tearDown(self) -> None:
        plt.close("all")

    def test_compute_paired_shifts_distinguishes_codes_and_signs(self) -> None:
        """Computes positive/negative delta_e and preserves material codes."""
        df_shifts = compute_paired_energy_shifts(
            SpectralDataBundle(
                self.ary_intensity, self.ary_energy, self.df_meta
            ),
            config={"source_tool": "K4"},
        )
        self.assertEqual(len(df_shifts), 8)
        self.assertEqual(
            set(df_shifts["material"].unique()), {"PMG", "PMG_E1", "PMG_E2"}
        )
        pmg_e1 = df_shifts[df_shifts["material"] == "PMG_E1"]["delta_e"].mean()
        pmg_e2 = df_shifts[df_shifts["material"] == "PMG_E2"]["delta_e"].mean()
        self.assertAlmostEqual(pmg_e1, 0.50, delta=0.05)
        self.assertAlmostEqual(pmg_e2, -0.40, delta=0.05)

    def test_compute_paired_shifts_includes_path_and_trace_metadata(self) -> None:
        """Peak shift DataFrame carries path, trace metadata, and saves to CSV."""
        from utility.run_output import save_run_metric_tables

        df_with_meta = self.df_meta.copy()
        df_with_meta["path"] = [
            f"/data/spec_{i}.vms" for i in range(len(df_with_meta))
        ]
        df_with_meta["measurement_id"] = [
            f"M_{i // 2}" for i in range(len(df_with_meta))
        ]
        df_with_meta["target_measurement_id"] = [
            f"M_{i // 2}_T" if pd.notna(v) else None
            for i, v in enumerate(df_with_meta["target_spectrum_index"])
        ]
        df_with_meta["split"] = "train"

        df_shifts = compute_paired_energy_shifts(
            SpectralDataBundle(
                self.ary_intensity, self.ary_energy, df_with_meta
            ),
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

        # Missing 'path' in df_meta still yields a 'path' column (None values).
        df_no_path = compute_paired_energy_shifts(
            SpectralDataBundle(
                self.ary_intensity, self.ary_energy, self.df_meta
            ),
            config={"source_tool": "K4"},
        )
        self.assertIn("path", df_no_path.columns)
        self.assertTrue(df_no_path["path"].isna().all())

        with tempfile.TemporaryDirectory() as tmpdir:
            written = save_run_metric_tables(
                Path(tmpdir), {"peak_energy_shifts": df_shifts}
            )
            csv_path = Path(tmpdir) / "peak_energy_shifts.csv"
            self.assertIn(csv_path, written)
            loaded = pd.read_csv(csv_path)
            self.assertEqual(len(loaded), len(df_shifts))
            self.assertIn("path", loaded.columns)

            # Reuse precomputed df_shifts inside plot_energy_shift_diagnostics.
            figs = plot_energy_shift_diagnostics(
                self.ary_intensity,
                self.ary_energy,
                df_with_meta,
                plot_config={
                    "source_tool": "K4",
                    "output_dir": tmpdir,
                    "df_shifts": df_shifts,
                },
            )
            self.assertEqual(len(figs), 3)


if __name__ == "__main__":
    unittest.main()
