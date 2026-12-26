"""Unit tests for energy-shift diagnostic rendering and CSV archival."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from utility.energy_shift import compute_paired_energy_shifts
from utility.run_output import save_run_metric_tables
from visualization.plot_energy_shift import plot_energy_shift_diagnostics


class TestEnergyShiftPlots(unittest.TestCase):
    """Tests for paired energy shift metadata archival and diagnostic plots."""

    ary_intensity: np.ndarray
    ary_energy: np.ndarray
    df_meta: pd.DataFrame

    def setUp(self) -> None:
        self._rc_patch = patch.dict(
            plt.rcParams, {"figure.dpi": 50, "savefig.dpi": 50}
        )
        self._rc_patch.start()
        rows_meta: list[dict[str, object]] = []
        spectra: list[np.ndarray] = []
        energies: list[np.ndarray] = []
        configs = [
            ("PMG", "2026-01-01 00:00:00", 0, 0.35),
            ("PMG_E1", "2026-01-03 00:00:00", 0, 0.50),
        ]
        idx = 0
        for code, ts, die, shift in configs:
            for region, center in [("Ti2p", 458.0), ("O1s", 530.0)]:
                e_grid = np.linspace(center - 6.0, center + 6.0, 41)
                src_y = 5.0 + 80.0 * np.exp(-0.5 * ((e_grid - center) / 0.7) ** 2)
                tgt_y = 5.0 + 80.0 * np.exp(
                    -0.5 * ((e_grid - (center + shift)) / 0.7) ** 2
                )
                spectra.extend([src_y, tgt_y])
                energies.extend([e_grid, e_grid])
                rows_meta.append(
                    {
                        "spectrum_index": idx,
                        "target_spectrum_index": idx + 1,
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
                        "spectrum_index": idx + 1,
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
        self.ary_energy = np.vstack(energies)
        self.df_meta = pd.DataFrame(rows_meta)

    def tearDown(self) -> None:
        plt.close("all")
        self._rc_patch.stop()

    def test_compute_paired_shifts_includes_path_and_trace_metadata(self) -> None:
        """Peak shift DataFrame carries path, trace metadata, and renders."""
        df_with_meta = self.df_meta.copy()
        df_with_meta["path"] = [f"/data/spec_{i}.vms" for i in range(len(df_with_meta))]
        df_with_meta["measurement_id"] = [f"M_{i // 2}" for i in range(len(df_with_meta))]
        df_with_meta["target_measurement_id"] = [
            f"M_{i // 2}_T" if pd.notna(v) else None
            for i, v in enumerate(df_with_meta["target_spectrum_index"])
        ]
        df_with_meta["split"] = "train"
        df_shifts = compute_paired_energy_shifts(
            SpectralDataBundle(self.ary_intensity, self.ary_energy, df_with_meta),
            config={"source_tool": "K4"},
        )
        for col in (
            "path", "measurement_id", "target_measurement_id",
            "source_tool", "target_tool", "split",
            "source_peak_energy", "target_peak_energy", "delta_e",
        ):
            self.assertIn(col, df_shifts.columns)
        self.assertTrue(df_shifts["path"].str.endswith(".vms").all())

        df_no_path = compute_paired_energy_shifts(
            SpectralDataBundle(self.ary_intensity, self.ary_energy, self.df_meta),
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
            figs = plot_energy_shift_diagnostics(
                df_shifts, plot_config={"output_dir": tmpdir}
            )
            self.assertEqual(len(figs), 3)


if __name__ == "__main__":
    unittest.main()
