"""Pure compute scientific tests for peak-shift, ratio, and overlap metrics."""

import unittest

import numpy as np
import pandas as pd

from diagnostics.intensity_ratio import (
    compute_paired_intensity_ratios,
    compute_ratio_variance_decomposition,
    compute_spot_distance_spread_summary,
)
from schemas.bundle import SpectralDataBundle
from tests.helpers import make_gaussian_peak
from utility.energy_shift import (
    _estimate_peak_energies_batch,
    compute_paired_energy_shifts,
    estimate_peak_energy,
)


class TestPeakEnergyEstimator(unittest.TestCase):
    """Tests for sub-grid Savitzky-Golay + centroid peak energy estimation."""

    def test_subgrid_peak_accuracy_and_noise_robustness(self) -> None:
        """Estimator recovers sub-grid peak despite a single-point spike."""
        energy = np.linspace(450.0, 466.0, 161)
        true_peak = 458.34
        clean = 10.0 + 100.0 * np.exp(-0.5 * ((energy - true_peak) / 0.8) ** 2)
        spiky = clean.copy()
        spiky[20] = 150.0
        est = estimate_peak_energy(spiky, energy)
        self.assertAlmostEqual(est, true_peak, delta=0.08)

    def test_descending_energy_and_flat_spectrum(self) -> None:
        """Handles descending energy grids and flat spectra safely."""
        energy = np.linspace(110.0, 95.0, 100)
        true_peak = 102.4
        y = 50.0 * np.exp(-0.5 * ((energy - true_peak) / 0.7) ** 2)
        self.assertAlmostEqual(estimate_peak_energy(y, energy), true_peak, delta=0.08)
        self.assertTrue(np.isfinite(estimate_peak_energy(np.ones_like(energy), energy)))

    def test_invalid_inputs_raise(self) -> None:
        """Empty or mismatched arrays raise ValueError."""
        with self.assertRaises(ValueError):
            estimate_peak_energy(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            estimate_peak_energy(np.ones(5), np.ones(6))

    def test_batch_peak_energy_matches_scalar_exact(self) -> None:
        """Batched savgol peak estimator matches scalar on all edge cases."""
        e_asc_1 = np.linspace(450.0, 466.0, 161)
        e_asc_2 = np.linspace(525.0, 535.0, 161)
        e_desc = e_asc_1[::-1].copy()
        y_1 = 10.0 + 90.0 * np.exp(-0.5 * ((e_asc_1 - 458.34) / 0.8) ** 2)
        y_2 = 5.0 + 70.0 * np.exp(-0.5 * ((e_asc_2 - 530.12) / 0.6) ** 2)
        y_desc = 10.0 + 90.0 * np.exp(-0.5 * ((e_desc - 457.61) / 0.9) ** 2)
        y_flat = np.full_like(e_asc_1, 20.0)
        y_nan = y_1.copy()
        y_nan[5] = np.nan
        ary_y = np.vstack([y_1, y_2, y_desc, y_flat, y_nan])
        ary_e = np.vstack([e_asc_1, e_asc_2, e_desc, e_asc_1, e_asc_1])
        batch_res = _estimate_peak_energies_batch(ary_y, ary_e, smooth_window_ev=0.8, top_fraction=0.85)
        scalar_res = np.array(
            [
                estimate_peak_energy(ary_y[i], ary_e[i], smooth_window_ev=0.8, top_fraction=0.85)
                for i in range(len(ary_y))
            ]
        )
        np.testing.assert_array_equal(batch_res, scalar_res)

    def test_unsorted_and_leading_tie_descending_energy_grids(self) -> None:
        """Handles unsorted grids with e[1] >= e[0] and descending grids with leading tie (B9)."""
        e_sorted = np.linspace(450.0, 460.0, 21)
        y_sorted = 10.0 + 80.0 * np.exp(-0.5 * ((e_sorted - 455.2) / 0.8) ** 2)
        ref = estimate_peak_energy(y_sorted, e_sorted)

        # Unsorted array where e[1] >= e[0] still sorts before smoothing.
        perm = np.array([10, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20])
        est_unsorted = estimate_peak_energy(y_sorted[perm], e_sorted[perm])
        self.assertAlmostEqual(est_unsorted, ref, places=10)

        # Batch descending grid starting with equal first two energies matches scalar.
        e_tie_desc = e_sorted[::-1].copy()
        e_tie_desc[1] = e_tie_desc[0]
        y_tie_desc = 10.0 + 80.0 * np.exp(-0.5 * ((e_tie_desc - 455.2) / 0.8) ** 2)
        batch_val = _estimate_peak_energies_batch(
            y_tie_desc[None, :],
            e_tie_desc[None, :],
            smooth_window_ev=0.8,
            top_fraction=0.85,
        )
        scalar_val = estimate_peak_energy(y_tie_desc, e_tie_desc)
        np.testing.assert_allclose(batch_val, [scalar_val], atol=1e-12)

    def test_compute_paired_shifts_distinguishes_codes_and_signs(self) -> None:
        """Computes positive/negative delta_e and preserves material codes."""
        rows_meta: list[dict[str, object]] = []
        spectra: list[np.ndarray] = []
        energies: list[np.ndarray] = []
        configs = [
            ("PMG_QC", "2026-01-01 00:00:00", 0, 0.35),
            ("PMG_QC", "2026-01-02 00:00:00", 1, -0.25),
            ("PMG_E1", "2026-01-03 00:00:00", 0, 0.50),
            ("PMG_E2", "2026-01-04 00:00:00", 2, -0.40),
        ]
        idx = 0
        for code, ts, die, shift in configs:
            for region, center in [("Ti2p", 458.0), ("O1s", 530.0)]:
                e_grid = np.linspace(center - 6.0, center + 6.0, 121)
                src_y = 5.0 + 80.0 * np.exp(-0.5 * ((e_grid - center) / 0.7) ** 2)
                tgt_y = 5.0 + 80.0 * np.exp(-0.5 * ((e_grid - (center + shift)) / 0.7) ** 2)
                spectra.extend([src_y, tgt_y])
                energies.extend([e_grid, e_grid])
                rows_meta.append(
                    {
                        "spectrum_index": idx,
                        "target_spectrum_index": idx + 1,
                        "tool": "K4",
                        "target_tool": "J5",
                        "subject": code,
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
                        "subject": code,
                        "region": region,
                        "time": ts,
                        "die": die,
                    }
                )
                idx += 2
        df_shifts = compute_paired_energy_shifts(
            SpectralDataBundle(np.vstack(spectra), np.vstack(energies), pd.DataFrame(rows_meta)),
            config={"source_tool": "K4"},
        )
        self.assertEqual(len(df_shifts), 8)
        self.assertEqual(set(df_shifts["subject"].unique()), {"PMG_QC", "PMG_E1", "PMG_E2"})
        self.assertAlmostEqual(
            float(df_shifts[df_shifts["subject"] == "PMG_E1"]["delta_e"].mean()),
            0.50,
            delta=0.05,
        )
        self.assertAlmostEqual(
            float(df_shifts[df_shifts["subject"] == "PMG_E2"]["delta_e"].mean()),
            -0.40,
            delta=0.05,
        )


def _build_synthetic_paired_dataset(
    *,
    include_excursion: bool = True,
    include_xy: bool = True,
    include_t7: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build compact paired ALO_QC-like dataset with controllable C1s excursion."""
    regions = [
        ("C1s", 281.0, 291.0, 285.0, 100.0),
        ("O1s", 526.0, 536.0, 531.0, 200.0),
        ("Al2p", 70.0, 78.0, 74.0, 150.0),
        ("Si2p", 97.0, 107.0, 102.0, 80.0),
    ]
    n_pts = 51
    rng = np.random.default_rng(42)
    spectra: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    meta_rows: list[dict[str, object]] = []
    base_time = pd.Timestamp("2026-01-01 00:00:00")
    idx = 0
    for sess in range(18):
        src_time = base_time + pd.Timedelta(days=sess * 2)
        dt_h = 3.0 if sess % 2 == 0 else -4.0
        tgt_time = src_time + pd.Timedelta(hours=dt_h)
        c1s_mult = 2.0 if (include_excursion and 7 <= sess <= 10) else (1.0 + 0.015 * (sess % 6))
        t7 = "T7_001" if sess < 9 else "T7_002"
        mat = "ALO_QC" if sess % 3 != 0 else "ALO_E"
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
                        make_gaussian_peak(e_grid, center, amp),
                        make_gaussian_peak(e_grid, center + 0.2, tgt_amp),
                    ]
                )
                energies.extend([e_grid, e_grid])
                src_row: dict[str, object] = {
                    "spectrum_index": idx,
                    "target_spectrum_index": idx + 1,
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": mat,
                    "measurement_id": f"{mat}-S-{sess:03d}",
                    "target_measurement_id": f"{mat}-T-{sess:03d}",
                    "region": reg,
                    "time": src_time,
                    "target_time": tgt_time,
                    "die": die,
                    "split": "train",
                }
                tgt_row: dict[str, object] = {
                    "spectrum_index": idx + 1,
                    "target_spectrum_index": np.nan,
                    "tool": "J5",
                    "target_tool": np.nan,
                    "subject": mat,
                    "measurement_id": f"{mat}-T-{sess:03d}",
                    "target_measurement_id": np.nan,
                    "region": reg,
                    "time": tgt_time,
                    "target_time": pd.NaT,
                    "die": die,
                    "split": "train",
                }
                if include_t7:
                    src_row["t7_code"] = t7
                    tgt_row["t7_code"] = t7
                if include_xy:
                    src_row["die_x"], src_row["die_y"] = src_x, src_y
                    tgt_row["die_x"], tgt_row["die_y"] = tgt_x, tgt_y
                meta_rows.extend([src_row, tgt_row])
                idx += 2
    return np.vstack(spectra), np.vstack(energies), pd.DataFrame(meta_rows)


class TestIntensityRatioComputation(unittest.TestCase):
    """Tests for double ratios, lag, reuse counts, and R^2 decomposition."""

    ary_i: np.ndarray
    ary_e: np.ndarray
    df_meta: pd.DataFrame
    df_ratios: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        """Cache default synthetic dataset and paired ratios."""
        cls.ary_i, cls.ary_e, cls.df_meta = _build_synthetic_paired_dataset()
        cls.df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(cls.ary_i, cls.ary_e, cls.df_meta),
            config={"source_tool": "K4"},
        )

    def test_double_ratio_signed_lag_reuse_and_spot_distance(self) -> None:
        """Verifies double ratios, signed dt, t7 reuse count, and distance."""
        df_ratios = self.df_ratios
        self.assertEqual(len(df_ratios), 18 * 2 * 4)
        self.assertEqual(df_ratios["anchor_region"].iloc[0], "O1s")
        self.assertEqual(df_ratios["target_region"].iloc[0], "C1s")
        self.assertEqual(set(df_ratios["signed_time_diff_hours"].round(3).unique()), {-4.0, 3.0})
        t7_1 = df_ratios[df_ratios["t7_code"] == "T7_001"]["t7_reuse_count"]
        t7_2 = df_ratios[df_ratios["t7_code"] == "T7_002"]["t7_reuse_count"]
        self.assertEqual((int(t7_1.min()), int(t7_1.max())), (1, 9))
        self.assertEqual((int(t7_2.min()), int(t7_2.max())), (1, 9))
        np.testing.assert_allclose(
            df_ratios["inter_tool_spot_distance"],
            np.hypot(df_ratios["delta_die_x"], df_ratios["delta_die_y"]),
        )
        exc = df_ratios[(df_ratios["region"] == "C1s") & df_ratios["is_excursion"]]
        self.assertGreater(len(exc), 0)
        np.testing.assert_allclose(exc["area_double_ratio"], 2.0, atol=0.05)
        al2p = df_ratios[df_ratios["region"] == "Al2p"]
        np.testing.assert_allclose(al2p["peak_double_ratio"], 1.0, atol=0.01)
        np.testing.assert_allclose(al2p["area_double_ratio"], 1.0, atol=1e-4)

    def test_explicit_excursion_window_and_invalid_inputs(self) -> None:
        """Verifies explicit excursion_window override and error handling."""
        bundle = SpectralDataBundle(self.ary_i, self.ary_e, self.df_meta)
        df_win = compute_paired_intensity_ratios(
            bundle,
            config={"source_tool": "K4", "excursion_window": ["2026-01-15", "2026-01-21"]},
        )
        exc_times = df_win.loc[df_win["is_excursion"], "time"]
        self.assertTrue(((exc_times >= "2026-01-15") & (exc_times <= "2026-01-21")).all())
        self.assertGreater(len(exc_times), 0)
        with self.assertRaises(ValueError):
            compute_paired_intensity_ratios(bundle, config={"anchor_region": "MISSING"})
        with self.assertRaises(ValueError):
            compute_paired_intensity_ratios(bundle, config={"excursion_window": ["2026-01-01"]})

    def test_variance_decomposition_tracks_signal_and_handles_missing(self) -> None:
        """Progressive R^2 detects excursion signal and handles missing cols."""
        ary_i, ary_e, df_meta = _build_synthetic_paired_dataset(include_xy=False, include_t7=False)
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(ary_i, ary_e, df_meta),
            config={"source_tool": "K4"},
        )
        df_r2 = compute_ratio_variance_decomposition(df_ratios, config={"metric": "area"})
        self.assertEqual(len(df_r2), 6)
        self.assertGreater(float(df_r2["r2_score"].iloc[0]), 0.3)
        self.assertFalse(bool(df_r2.loc[df_r2["step_index"] == 2, "active"].iloc[0]))
        self.assertFalse(bool(df_r2.loc[df_r2["step_index"] == 5, "active"].iloc[0]))

    def test_nan_metadata_nat_time_and_missing_columns(self) -> None:
        """Handles NaN trace metadata, NaT timestamps, and missing meas ID."""
        df_bad = self.df_meta.copy()
        df_bad.loc[df_bad.index[0], "measurement_id"] = np.nan
        df_bad.loc[df_bad.index[0], "split"] = np.nan
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(self.ary_i, self.ary_e, df_bad),
            config={"source_tool": "K4"},
        )
        self.assertTrue(df_ratios["measurement_id"].isna().any())
        self.assertTrue(df_ratios["split"].isna().any())
        self.assertTrue(df_ratios["t7_reuse_count"].notna().all())
        df_no_id = df_ratios.drop(columns=["measurement_id"]).copy()
        df_no_id.loc[df_no_id.index[0], "time"] = pd.NaT
        self.assertEqual(len(compute_ratio_variance_decomposition(df_no_id)), 6)


class TestSpotOverlapMetrics(unittest.TestCase):
    """Tests for prior-shot d_prev_min, t7 isolation, and spread summary."""

    def test_prior_shot_min_distance_resets_per_t7_and_uses_unpaired(self) -> None:
        """d_prev_min uses earlier shots across both tools and resets per t7."""
        e_grid = np.linspace(280.0, 290.0, 21)
        spec = make_gaussian_peak(e_grid, 285.0, 100.0)
        rows = [
            {
                "spectrum_index": 0,
                "target_spectrum_index": 1,
                "tool": "K4",
                "target_tool": "J5",
                "measurement_id": "S1",
                "t7_code": "T7_001",
                "region": "C1s",
                "time": "2026-01-01 00:00",
                "target_time": "2026-01-01 02:00",
                "die": 0,
                "die_x": 0.0,
                "die_y": 0.0,
            },
            {
                "spectrum_index": 1,
                "target_spectrum_index": np.nan,
                "tool": "J5",
                "target_tool": np.nan,
                "measurement_id": "T1",
                "t7_code": "T7_001",
                "region": "C1s",
                "time": "2026-01-01 02:00",
                "target_time": pd.NaT,
                "die": 0,
                "die_x": 0.3,
                "die_y": 0.4,
            },
            {
                "spectrum_index": 2,
                "target_spectrum_index": np.nan,
                "tool": "K4",
                "target_tool": np.nan,
                "measurement_id": "U1",
                "t7_code": "T7_001",
                "region": "C1s",
                "time": "2026-01-01 03:00",
                "target_time": pd.NaT,
                "die": 0,
                "die_x": 1.0,
                "die_y": 0.0,
            },
            {
                "spectrum_index": 3,
                "target_spectrum_index": 4,
                "tool": "K4",
                "target_tool": "J5",
                "measurement_id": "S2",
                "t7_code": "T7_001",
                "region": "C1s",
                "time": "2026-01-01 04:00",
                "target_time": "2026-01-01 05:00",
                "die": 0,
                "die_x": 1.0,
                "die_y": 0.1,
            },
            {
                "spectrum_index": 4,
                "target_spectrum_index": np.nan,
                "tool": "J5",
                "target_tool": np.nan,
                "measurement_id": "T2",
                "t7_code": "T7_001",
                "region": "C1s",
                "time": "2026-01-01 05:00",
                "target_time": pd.NaT,
                "die": 0,
                "die_x": 0.3,
                "die_y": 0.5,
            },
            {
                "spectrum_index": 5,
                "target_spectrum_index": np.nan,
                "tool": "K4",
                "target_tool": np.nan,
                "measurement_id": "N1",
                "t7_code": "T7_002",
                "region": "C1s",
                "time": "2026-01-02 00:00",
                "target_time": pd.NaT,
                "die": 0,
                "die_x": 0.0,
                "die_y": 0.0,
            },
        ]
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(np.vstack([spec] * 6), np.vstack([e_grid] * 6), pd.DataFrame(rows)),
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
        rng = np.random.default_rng(7)
        e_grid = np.linspace(281.0, 291.0, 21)
        e_o1s = np.linspace(526.0, 536.0, 21)
        spectra: list[np.ndarray] = []
        energies: list[np.ndarray] = []
        rows: list[dict[str, object]] = []
        base = pd.Timestamp("2026-01-01 00:00:00")
        idx = 0
        for sess in range(12):
            src_time = base + pd.Timedelta(days=sess)
            tgt_time = src_time + pd.Timedelta(hours=3.0 if sess % 2 == 0 else -3.0)
            dist = float(rng.uniform(0.05, 0.75))
            c1s_mult = 2.2 if sess in (4, 5) else (1.0 + 0.25 * (sess % 2))
            for reg, grid, center, amp in (("C1s", e_grid, 285.0, 100.0), ("O1s", e_o1s, 531.0, 200.0)):
                spectra.extend(
                    [
                        make_gaussian_peak(grid, center, amp),
                        make_gaussian_peak(grid, center, amp * (c1s_mult if reg == "C1s" else 1.0)),
                    ]
                )
                energies.extend([grid, grid])
                rows.append(
                    {
                        "spectrum_index": idx,
                        "target_spectrum_index": idx + 1,
                        "tool": "K4",
                        "target_tool": "J5",
                        "subject": "ALO_QC",
                        "measurement_id": f"ALO_QC-S-{sess:03d}",
                        "target_measurement_id": f"ALO_QC-T-{sess:03d}",
                        "t7_code": "T7_001",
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
                        "subject": "ALO_QC",
                        "measurement_id": f"ALO_QC-T-{sess:03d}",
                        "target_measurement_id": np.nan,
                        "t7_code": "T7_001",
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
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(np.vstack(spectra), np.vstack(energies), pd.DataFrame(rows)),
            config={"source_tool": "K4"},
        )
        df_sum = compute_spot_distance_spread_summary(
            df_ratios,
            config={"target_region": "C1s", "n_bootstrap": 40, "seed": 7},
        )
        self.assertEqual(set(df_sum["subset"].unique()), {"all", "normal"})
        all_rows = df_sum[df_sum["subset"] == "all"]
        self.assertEqual(int(all_rows["n_samples"].sum()), 12)
        with_ci = all_rows[all_rows["std_ci_low"].notna()]
        self.assertGreater(len(with_ci), 0)
        self.assertTrue((with_ci["std_ci_low"] <= with_ci["std_log_ratio"] + 1e-12).all())
        self.assertTrue((with_ci["std_log_ratio"] <= with_ci["std_ci_high"] + 1e-12).all())

    def test_missing_t7_code_not_pooled_as_fake_wafer(self) -> None:
        """Missing t7_code shots stay NaN instead of pooling together."""
        e_grid = np.linspace(280.0, 290.0, 21)
        spec = make_gaussian_peak(e_grid, 285.0, 100.0)
        rows = [
            {
                "spectrum_index": 0,
                "target_spectrum_index": 1,
                "tool": "K4",
                "target_tool": "J5",
                "measurement_id": "A1",
                "t7_code": "T7_001",
                "region": "C1s",
                "time": "2026-01-01 00:00",
                "target_time": "2026-01-01 01:00",
                "die": 0,
                "die_x": 0.0,
                "die_y": 0.0,
            },
            {
                "spectrum_index": 1,
                "target_spectrum_index": np.nan,
                "tool": "J5",
                "target_tool": np.nan,
                "measurement_id": "A2",
                "t7_code": "T7_001",
                "region": "C1s",
                "time": "2026-01-01 01:00",
                "target_time": pd.NaT,
                "die": 0,
                "die_x": 0.1,
                "die_y": 0.0,
            },
            {
                "spectrum_index": 2,
                "target_spectrum_index": 3,
                "tool": "K4",
                "target_tool": "J5",
                "measurement_id": "M1",
                "t7_code": np.nan,
                "region": "C1s",
                "time": "2026-01-02 00:00",
                "target_time": "2026-01-02 01:00",
                "die": 0,
                "die_x": 0.0,
                "die_y": 0.0,
            },
            {
                "spectrum_index": 3,
                "target_spectrum_index": np.nan,
                "tool": "J5",
                "target_tool": np.nan,
                "measurement_id": "M2",
                "t7_code": np.nan,
                "region": "C1s",
                "time": "2026-01-02 01:00",
                "target_time": pd.NaT,
                "die": 0,
                "die_x": 0.05,
                "die_y": 0.0,
            },
            {
                "spectrum_index": 4,
                "target_spectrum_index": 5,
                "tool": "K4",
                "target_tool": "J5",
                "measurement_id": "M3",
                "t7_code": np.nan,
                "region": "C1s",
                "time": "2026-01-10 00:00",
                "target_time": "2026-01-10 01:00",
                "die": 0,
                "die_x": 0.0,
                "die_y": 0.0,
            },
            {
                "spectrum_index": 5,
                "target_spectrum_index": np.nan,
                "tool": "J5",
                "target_tool": np.nan,
                "measurement_id": "M4",
                "t7_code": np.nan,
                "region": "C1s",
                "time": "2026-01-10 01:00",
                "target_time": pd.NaT,
                "die": 0,
                "die_x": 0.05,
                "die_y": 0.0,
            },
        ]
        df_ratios = compute_paired_intensity_ratios(
            SpectralDataBundle(np.vstack([spec] * 6), np.vstack([e_grid] * 6), pd.DataFrame(rows)),
            config={"source_tool": "K4"},
        )
        m3 = df_ratios[df_ratios["measurement_id"] == "M3"].iloc[0]
        self.assertTrue(np.isnan(m3["source_prior_shot_min_distance"]))
        self.assertTrue(np.isnan(m3["target_prior_shot_min_distance"]))

    def test_bspline_ridge_parity_against_normal_equations(self) -> None:
        """SciPy BSpline + SVD Ridge matches exact closed-form Ridge to < 1e-12."""
        from diagnostics.intensity_ratio import _build_bspline_basis, _fit_predict_scaled_ridge

        rng = np.random.default_rng(7)
        x = np.linspace(0.0, 10.0, 40)
        y = np.sin(x) + 0.1 * rng.standard_normal(40)
        basis = _build_bspline_basis(x, n_knots=5, degree=3)
        tr, te = np.arange(0, 30), np.arange(30, 40)
        pred_svd = _fit_predict_scaled_ridge(basis[tr], y[tr], basis[te], alpha=1.5)
        mu = basis[tr].mean(axis=0)
        sd = basis[tr].std(axis=0)
        keep = sd > 0.0
        x_tr = (basis[tr][:, keep] - mu[keep]) / sd[keep]
        x_te = (basis[te][:, keep] - mu[keep]) / sd[keep]
        y_mu = y[tr].mean()
        weights = np.linalg.solve(x_tr.T @ x_tr + 1.5 * np.eye(x_tr.shape[1]), x_tr.T @ (y[tr] - y_mu))
        pred_ref = x_te @ weights + y_mu
        np.testing.assert_allclose(pred_svd, pred_ref, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
