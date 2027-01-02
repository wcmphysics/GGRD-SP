"""Unit tests for utility/quantification.py and Shirley background subtraction."""

import unittest

import numpy as np
import pandas as pd

from models.prediction_metadata import EXTRA_PREDICTION_METRIC_COLS
from schemas.bundle import SpectralDataBundle
from utility.normalization import normalize_spectral_data
from utility.pseudo_measurement import generate_pseudo_measurements
from utility.quantification import (
    calculate_atomic_percentage_split_statistics,
    calculate_atomic_percentages,
    compare_denoised_atomic_percentages,
    format_side_by_side_atomic_percentages,
    get_default_quantification_config,
    load_rsf_table,
    populate_bundle_quantification_columns,
)
from utility.shirley import (
    calculate_shirley_background,
    calculate_shirley_backgrounds_batch,
    determine_shirley_endpoints,
)
from utility.standardize import (
    inverse_standardize_spectral_intensity,
    standardize_spectral_intensity,
)

_TEST_RSF_TABLE: dict[str, float] = {
    "Al2p": 0.537,
    "Ti2p": 2.001,
    "O1s": 0.78,
    "C1s": 0.296,
    "Cl2p": 0.891,
    "Hf4f": 7.52,
}


class TestShirleyBackground(unittest.TestCase):
    """Test suite for Shirley background algorithms and endpoint resolution strategies."""

    def setUp(self) -> None:
        """Create standard synthetic regional spectrum with single peak."""
        self.energy = np.linspace(70.0, 80.0, 101)  # 0.1 eV step
        self.intensity = 20.0 + 80.0 * np.exp(-0.5 * ((self.energy - 75.0) / 0.8) ** 2)

    def test_shirley_shape_invariants(self) -> None:
        """Verify Shirley routines handle flat, inverted, and mismatched grids."""
        # Flat spectrum produces zero net area
        energy_flat = np.linspace(100, 110, 50)
        intensity_flat = np.full(50, 25.0)
        bg_flat, area_flat = calculate_shirley_background(intensity_flat, energy_flat)
        np.testing.assert_allclose(bg_flat, intensity_flat, atol=1e-6)
        self.assertAlmostEqual(area_flat, 0.0, places=4)

        # Descending energy grid works identically
        energy_desc = np.linspace(80, 70, 50)
        intensity_desc = 10.0 + 30.0 * np.exp(-0.5 * ((energy_desc - 75.0) / 0.8) ** 2)
        bg_desc, area_desc = calculate_shirley_background(intensity_desc, energy_desc)
        self.assertGreater(area_desc, 0.0)
        self.assertEqual(len(bg_desc), len(intensity_desc))

        # Length mismatch raises ValueError
        with self.assertRaises(ValueError):
            calculate_shirley_background(np.array([1, 2]), np.array([1, 2, 3]))

    def test_shirley_endpoint_determination_strategies(self) -> None:
        """Verify edge, minima, and direct endpoint resolution with averaging."""
        # 1. Edge strategy
        idx_1, idx_2, i_1, i_2 = determine_shirley_endpoints(
            self.intensity, self.energy, config={"strategy": "edge", "average_width_ev": 0.0}
        )
        self.assertEqual((idx_1, idx_2), (0, len(self.intensity) - 1))
        self.assertAlmostEqual(i_1, self.intensity[0], places=5)
        self.assertAlmostEqual(i_2, self.intensity[-1], places=5)

        # 2. Minima strategy with shoulders
        int_shoulders = self.intensity.copy()
        int_shoulders[:10] += 30.0
        int_shoulders[-10:] += 30.0
        idx_m1, idx_m2, _, _ = determine_shirley_endpoints(
            int_shoulders, self.energy, config={"strategy": "minima", "average_width_ev": 0.0}
        )
        self.assertTrue(0 < idx_m1 < idx_m2 < len(self.intensity) - 1)

        # 3. Direct strategy with endpoints
        idx_d1, idx_d2, i_d1, i_d2 = determine_shirley_endpoints(
            self.intensity,
            self.energy,
            config={"strategy": "direct", "energy_endpoints": (72.0, 78.0), "average_width_ev": 0.0},
        )
        expected_d1 = int(np.argmin(np.abs(self.energy - 72.0)))
        expected_d2 = int(np.argmin(np.abs(self.energy - 78.0)))
        self.assertEqual((idx_d1, idx_d2), (expected_d1, expected_d2))
        self.assertAlmostEqual(i_d1, self.intensity[expected_d1], places=5)
        self.assertAlmostEqual(i_d2, self.intensity[expected_d2], places=5)

        # Reversed order produces identical indices
        idx_r1, idx_r2, _, _ = determine_shirley_endpoints(
            self.intensity,
            self.energy,
            config={"strategy": "direct", "energy_endpoints": (78.0, 72.0), "average_width_ev": 0.0},
        )
        self.assertEqual((idx_d1, idx_d2), (idx_r1, idx_r2))

    def test_shirley_averaging_and_mirror_padding(self) -> None:
        """Verify mirror reflection padding and smoothing around boundary noise."""
        noisy_int = np.full(101, 100.0)
        noisy_int[0] = 50.0  # Noise dip at boundary
        noisy_int[1] = 100.0

        # Without averaging
        _, _, raw_i1, _ = determine_shirley_endpoints(
            noisy_int, self.energy, config={"strategy": "edge", "average_width_ev": 0.0}
        )
        self.assertEqual(raw_i1, 50.0)

        # With averaging
        _, _, avg_i1, _ = determine_shirley_endpoints(
            noisy_int, self.energy, config={"strategy": "edge", "average_width_ev": 1.0}
        )
        self.assertGreater(avg_i1, 90.0)
        self.assertLess(avg_i1, 100.0)

        # Background calculation with B(E) <= I(E)
        bg, net_area = calculate_shirley_background(
            self.intensity, self.energy, config={"strategy": "minima", "average_width_ev": 1.0}
        )
        self.assertTrue(np.all(bg <= self.intensity + 1e-6))
        self.assertGreater(net_area, 0.0)

    def test_shirley_endpoint_error_handling(self) -> None:
        """Table-driven test for invalid endpoint strategies and parameters."""
        error_cases: list[tuple[str, dict[str, object], type[Exception]]] = [
            ("invalid strategy", {"strategy": "INVALID"}, ValueError),
            ("missing direct endpoints", {"strategy": "direct"}, ValueError),
            ("malformed direct tuple", {"strategy": "direct", "energy_endpoints": (72.0,)}, ValueError),
            ("degenerate direct range", {"strategy": "direct", "energy_endpoints": (75.0, 75.0)}, ValueError),
            ("out of bounds direct points", {"strategy": "direct", "energy_endpoints": (10.0, 20.0)}, ValueError),
            ("non-finite points", {"strategy": "direct", "energy_endpoints": (float("nan"), 75.0)}, ValueError),
        ]
        for name, cfg, expected_error in error_cases:
            with self.subTest(case=name):
                with self.assertRaises(expected_error):
                    determine_shirley_endpoints(self.intensity, self.energy, config=cfg)


class TestAtomicPercentageQuantification(unittest.TestCase):
    """Test suite for atomic percentage quantification, RSF loading, and split statistics."""

    bundle: SpectralDataBundle
    ary_int: np.ndarray
    ary_ene: np.ndarray
    meta_df: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        """Generate pseudo-measurement data for quantification tests."""
        config = {
            "subjects": {"TiAlC": {"regions": ["Al2p", "Ti2p", "O1s", "C1s", "Cl2p"]}},
            "recipes": {
                "RCP_NMG_A": {
                    "Al2p": (70.0, 78.0),
                    "Ti2p": (452.0, 470.0),
                    "O1s": (526.0, 536.0),
                    "C1s": (280.0, 292.0),
                    "Cl2p": (196.0, 206.0),
                }
            },
            "subject_recipes": {"TiAlC": {"RCP_NMG_A": {"J4": 2, "J5": 2}}},
            "n_die": 3,
            "n_points": 60,
            "seed": 42,
        }

        cls.bundle = generate_pseudo_measurements(config)
        cls.ary_int, cls.ary_ene, cls.meta_df = cls.bundle

    def test_calculate_atomic_percentages_normalization_and_overrides(self) -> None:
        """Verify atomic percentages sum to 100%, respect custom RSF, and handle zero area."""
        from schemas.bundle import SpectralDataBundle

        meas_id = "TiAlC-RCP_NMG_A-M-J4-00000"
        df_per_die, df_summary = calculate_atomic_percentages(
            self.bundle,
            config={"measurement_id": meas_id, "rsf_table": _TEST_RSF_TABLE},
        )
        at_cols = [c for c in df_per_die.columns if c.endswith("_atomic_percentage")]
        self.assertEqual(len(df_per_die), 3)
        np.testing.assert_allclose(df_per_die[at_cols].sum(axis=1), 100.0, atol=0.01)
        self.assertEqual(list(df_summary["metric"]), ["mean", "std"])

        # RSF override alters relative atomic percentages
        custom_rsf = dict(_TEST_RSF_TABLE)
        custom_rsf["Al2p"] = _TEST_RSF_TABLE["Al2p"] * 2.0
        df_custom, _ = calculate_atomic_percentages(
            self.bundle,
            config={"measurement_id": meas_id, "rsf_table": custom_rsf},
        )
        self.assertLess(
            df_custom["Al2p_atomic_percentage"].iloc[0],
            df_per_die["Al2p_atomic_percentage"].iloc[0],
        )

        # Flat / zero area spectra safely yield 0.0% without NaNs
        flat_int = np.full_like(self.ary_int, 10.0)
        df_flat, _ = calculate_atomic_percentages(
            SpectralDataBundle(flat_int, self.ary_ene, self.meta_df),
            config={"measurement_id": meas_id, "rsf_table": _TEST_RSF_TABLE},
        )
        self.assertTrue((df_flat[at_cols] == 0.0).all().all())
        self.assertFalse(df_flat.isna().any().any())

    def test_quantification_defensive_errors_and_rsf_loading(self) -> None:
        """Verify error handling on invalid/missing RSF and RSF table loading."""
        # Non-positive RSF
        with self.assertRaises(ValueError):
            calculate_atomic_percentages(self.bundle, config={"rsf_table": {"Al2p": -1.0}})
        # Missing or empty RSF table fails early with ValueError.
        for bad_cfg in (
            {"measurement_id": "M1"},
            {"rsf_table": None, "measurement_id": "M1"},
            {"rsf_table": {}, "measurement_id": "M1"},
        ):
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(ValueError):
                    calculate_atomic_percentages(self.bundle, config=bad_cfg)
        default_q_cfg = get_default_quantification_config()
        self.assertIsNone(default_q_cfg.get("rsf_table"))
        with self.assertRaises(ValueError):
            calculate_atomic_percentages(self.bundle, config=default_q_cfg)
        # Non-matching filter raises ValueError (not NameError).
        with self.assertRaisesRegex(ValueError, "No spectra found matching"):
            calculate_atomic_percentages(
                self.bundle,
                config={
                    "measurement_id": "NON_EXISTENT",
                    "rsf_table": _TEST_RSF_TABLE,
                },
            )
        # Missing element RSF in table raises KeyError naming the missing region
        with self.assertRaises(KeyError):
            calculate_atomic_percentages(
                self.bundle,
                config={
                    "rsf_table": {"Al2p": 0.537},
                    "measurement_id": "TiAlC-RCP_NMG_A-M-J4-00000",
                },
            )

        # Normalization mode warning via explicit config (no df_meta.attrs)
        with self.assertWarns(UserWarning):
            calculate_atomic_percentages(
                self.bundle,
                config={
                    "measurement_id": "TiAlC-RCP_NMG_A-M-J4-00000",
                    "normalization_mode": "by_regional_max_intensity_of_source",
                    "rsf_table": _TEST_RSF_TABLE,
                },
            )

        # load_rsf_table requires an explicit dict or YAML path.
        loaded = load_rsf_table({"quantification": {"rsf_table": {"C1s": 1.23}}})
        self.assertEqual(loaded["C1s"], 1.23)
        with self.assertRaises(ValueError):
            load_rsf_table({"quantification": {"rsf_table": {}}})
        with self.assertRaises(FileNotFoundError):
            load_rsf_table("nonexistent_path_123.yaml")

    def test_split_statistics_and_side_by_side_reporting(self) -> None:
        """Verify split-level statistical aggregation and side-by-side formatting."""
        from models.prediction_metadata import format_predicted_measurement_id

        meta_orig = self.meta_df.copy()
        meta_orig.loc[
            meta_orig["measurement_id"] == "TiAlC-RCP_NMG_A-M-J4-00000",
            "target_measurement_id",
        ] = "TiAlC-RCP_NMG_A-M-J5-00000"
        meta_orig.loc[
            meta_orig["measurement_id"] == "TiAlC-RCP_NMG_A-M-J4-00001",
            "target_measurement_id",
        ] = "TiAlC-RCP_NMG_A-M-J5-00001"

        meta_pred = meta_orig[meta_orig["tool"] == "J4"].copy()
        meta_pred["source_measurement_id"] = meta_pred["measurement_id"]
        meta_pred["measurement_id"] = meta_pred["measurement_id"].map(
            lambda m: format_predicted_measurement_id(str(m), "J4", "J5")
        )
        self.assertEqual(
            meta_pred["measurement_id"].iloc[0],
            "TiAlC-RCP_NMG_A-P-J4_J5-00000",
        )
        meta_pred["split"] = np.where(
            meta_pred["source_measurement_id"] == "TiAlC-RCP_NMG_A-M-J4-00000",
            "train",
            "test",
        )
        meta_pred["spectrum_index"] = np.arange(len(meta_pred))

        from schemas.bundle import SpectralDataBundle

        ary_pred = self.ary_int[: len(meta_pred)] * 1.05
        df_samples, df_summary = calculate_atomic_percentage_split_statistics(
            SpectralDataBundle(self.ary_int, self.ary_ene, meta_orig),
            SpectralDataBundle(ary_pred, self.ary_ene[: len(meta_pred)], meta_pred),
            config={"splits": ["train", "test"], "rsf_table": _TEST_RSF_TABLE},
        )
        self.assertFalse(df_samples.empty)
        self.assertIn("mae", df_summary.columns)
        self.assertIn("recipe", df_summary.columns)

        # Formatted string mode
        df_side = format_side_by_side_atomic_percentages(df_summary, config={"splits": ["train", "test"]})
        self.assertIn("Overall (MAE)", df_side["element"].values)
        self.assertTrue(df_side["mae_train"].str.contains("±").all())

        # Unformatted numerical mode
        df_side_num = format_side_by_side_atomic_percentages(
            df_summary, config={"splits": ["train", "test"], "format_str": False}
        )
        self.assertIn("mae_train", df_side_num.columns)
        self.assertIsInstance(df_side_num["mae_train"].iloc[0], (float, np.floating))

    def test_multi_material_recipe_quantification_skips_unprobed(self) -> None:
        """Verify quantification groups by (material, recipe) and skips unprobed regions."""
        cfg = {
            "subjects": {
                "TiAlC": {"regions": ["Al2p", "Ti2p", "O1s"]},
                "HfO2": {"regions": ["Hf4f", "O1s"]},
            },
            "recipes": {
                "RCP_A": {"Al2p": (70.0, 78.0), "Ti2p": (452.0, 470.0), "O1s": (526.0, 536.0)},
                "RCP_B": {"Hf4f": (13.0, 23.0), "O1s": (526.0, 536.0)},
            },
            "subject_recipes": {
                "TiAlC": {"RCP_A": {"J4": 1}},
                "HfO2": {"RCP_B": {"J4": 1}},
            },
            "n_die": 1,
            "n_points": 50,
            "seed": 42,
        }
        bundle = generate_pseudo_measurements(cfg)
        df_die, _ = calculate_atomic_percentages(bundle, config={"rsf_table": _TEST_RSF_TABLE})
        tialc_row = df_die[df_die["subject"] == "TiAlC"].iloc[0]
        hfo2_row = df_die[df_die["subject"] == "HfO2"].iloc[0]
        # Unprobed regions must be NaN, while probed regions sum to 100%
        self.assertTrue(pd.isna(tialc_row["Hf4f_atomic_percentage"]))
        self.assertTrue(pd.isna(hfo2_row["Al2p_atomic_percentage"]))
        self.assertAlmostEqual(
            float(tialc_row[["Al2p_atomic_percentage", "Ti2p_atomic_percentage", "O1s_atomic_percentage"]].sum()),
            100.0,
            places=2,
        )
        self.assertAlmostEqual(
            float(hfo2_row[["Hf4f_atomic_percentage", "O1s_atomic_percentage"]].sum()),
            100.0,
            places=2,
        )


class TestPhase6QuantificationContract(unittest.TestCase):
    """Tests for relative tol, 2D batch Shirley, and 3-tier df_meta sync."""

    def test_shirley_relative_tol_1_homogeneity_and_warning(self) -> None:
        """Verify B(c*I)=c*B(I), area(c*I)=c*area(I), and non-convergence."""
        import warnings

        energy = np.linspace(70.0, 80.0, 81)
        base = 20.0 + 80.0 * np.exp(-0.5 * ((energy - 75.0) / 0.8) ** 2)
        cfg = {"strategy": "edge", "average_width_ev": 0.5, "tol": 1e-6}
        bg_1, area_1 = calculate_shirley_background(base, energy, config=cfg)
        for scale in (1e-4, 1e-2, 1e2, 1e5):
            with self.subTest(scale=scale):
                bg_s, area_s = calculate_shirley_background(base * scale, energy, config=cfg)
                np.testing.assert_allclose(bg_s, bg_1 * scale, rtol=1e-12)
                self.assertAlmostEqual(area_s / (area_1 * scale), 1.0, places=11)

        # Confirm relative effective_tol triggers warning when max_iter=1.
        asym = base + np.linspace(0.0, 25.0, len(energy))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calculate_shirley_background(
                asym * 100.0,
                energy,
                config={"strategy": "edge", "max_iter": 1, "tol": 1e-12},
            )
        self.assertTrue(any("effective_tol=" in str(w.message) for w in caught))

    def test_batch_shirley_matches_scalar_across_strategies(self) -> None:
        """2D vectorized Shirley matches scalar solver within rtol < 1e-12."""
        energy = np.linspace(70.0, 80.0, 61)
        peak = 15.0 + 90.0 * np.exp(-0.5 * ((energy - 75.0) / 0.9) ** 2)
        shoulder = peak.copy()
        shoulder[:6] += 25.0
        shoulder[-6:] += 20.0
        flat = np.full_like(energy, 30.0)
        ary_i = np.vstack([peak, shoulder, flat, peak * 1e3])
        ary_e = np.vstack([energy, energy, energy, energy[::-1]])

        cases = [
            {"strategy": "minima", "average_width_ev": 1.0},
            {"strategy": "edge", "average_width_ev": 0.5},
            {
                "strategy": "direct",
                "energy_endpoints": (72.0, 78.0),
                "average_width_ev": 0.0,
            },
        ]
        for cfg in cases:
            with self.subTest(strategy=cfg["strategy"]):
                batch_areas = calculate_shirley_backgrounds_batch(ary_i, ary_e, config=cfg)
                scalar_areas = np.array(
                    [calculate_shirley_background(ary_i[r], ary_e[r], config=cfg)[1] for r in range(len(ary_i))]
                )
                np.testing.assert_allclose(batch_areas, scalar_areas, rtol=1e-12, atol=1e-12)

    def test_three_tier_lifecycle_and_zero_shirley_downstream(self) -> None:
        """Verify raw->denoise->norm->std->inv->pred sync and 0-Shirley reuse."""
        from unittest.mock import patch

        from diagnostics.intensity_ratio import compute_paired_intensity_ratios
        from utility.pairing import pair_source_target_spectra
        from utility.splitting import split_measurement_sessions

        bundle = generate_pseudo_measurements(
            {
                "subjects": {"TiAlC": {"regions": ["Al2p", "Ti2p", "O1s"]}},
                "recipes": {
                    "RCP_A": {
                        "Al2p": (70.0, 78.0),
                        "Ti2p": (452.0, 470.0),
                        "O1s": (526.0, 536.0),
                    }
                },
                "subject_recipes": {"TiAlC": {"RCP_A": {"J4": 2, "J5": 2}}},
                "n_die": 2,
                "n_points": 40,
                "seed": 11,
            }
        )
        paired = pair_source_target_spectra(
            bundle,
            {"source_tool": "J4", "target_tool": "J5", "subject": "all"},
        )
        split_res = split_measurement_sessions(
            paired,
            {"mode": "random", "train_ratio": 0.5, "val_ratio": 0.0, "test_ratio": 0.5, "seed": 1},
        )
        quant_cfg = {"rsf_table": _TEST_RSF_TABLE}
        b_raw = populate_bundle_quantification_columns(split_res.bundle, quant_cfg, tier="raw")
        for col in ("net_area_raw", "area_raw", "atomic_percentage_raw"):
            self.assertIn(col, b_raw.df_meta.columns)
        np.testing.assert_allclose(b_raw.df_meta["area"], b_raw.df_meta["area_raw"])

        # Stage 4b selective denoise: untouched rows reuse raw exactly.
        ary_den = b_raw.ary_intensity.copy()
        mod_mask = (b_raw.df_meta["region"] == "Ti2p").to_numpy()
        ary_den[mod_mask] *= 1.1
        b_den_in = SpectralDataBundle(ary_den, b_raw.ary_energy, b_raw.df_meta)
        b_den_kept = populate_bundle_quantification_columns(
            b_den_in,
            quant_cfg,
            tier="denoised",
            activate=False,
            base_bundle=b_raw,
            modified_mask=mod_mask,
        )
        np.testing.assert_allclose(b_den_kept.df_meta["area"], b_raw.df_meta["area_raw"])
        b_den = populate_bundle_quantification_columns(
            b_den_in,
            quant_cfg,
            tier="denoised",
            activate=True,
            base_bundle=b_raw,
            modified_mask=mod_mask,
        )
        self.assertGreater(
            float(np.max(np.abs(b_den.df_meta["area_denoised"] - b_raw.df_meta["area_raw"]))),
            0.0,
        )
        with patch(
            "utility.quantification.calculate_shirley_backgrounds_batch",
            side_effect=AssertionError("Unexpected Shirley call"),
        ):
            compare_denoised_atomic_percentages(b_raw, b_den, {"rsf_table": _TEST_RSF_TABLE})

        # Per-region normalization scales active area and resyncs active AT%.
        norm_res = normalize_spectral_data(
            b_den,
            {
                "normalization_mode": "by_regional_max_intensity",
                "rsf_table": _TEST_RSF_TABLE,
            },
        )
        np.testing.assert_allclose(norm_res.bundle.df_meta["area_raw"], b_den.df_meta["area_raw"])
        np.testing.assert_allclose(
            norm_res.bundle.df_meta["area"],
            b_den.df_meta["area"] / norm_res.bundle.df_meta["normalization_scale"],
        )

        # Standardize & inverse restore active area exactly.
        std_res = standardize_spectral_intensity(norm_res.bundle, {"enabled": True, "source_tool": "J4"})
        inv_bundle = inverse_standardize_spectral_intensity(std_res.bundle, rms=std_res.rms)
        np.testing.assert_allclose(
            inv_bundle.df_meta["area"],
            norm_res.bundle.df_meta["area"],
            rtol=1e-12,
        )

        # Downstream Stage 12 & 13 make zero Shirley calls when pre-populated.
        pred_meta = inv_bundle.df_meta[inv_bundle.df_meta["tool"] == "J4"].copy()
        pred_idx = pred_meta["spectrum_index"].to_numpy(dtype=int)
        pred_meta["spectrum_index"] = np.arange(len(pred_meta))
        pred_meta["source_measurement_id"] = pred_meta["measurement_id"]
        pred_meta["measurement_id"] = pred_meta["measurement_id"] + "_PRED"
        b_pred = populate_bundle_quantification_columns(
            SpectralDataBundle(
                inv_bundle.ary_intensity[pred_idx],
                inv_bundle.ary_energy[pred_idx],
                pred_meta,
            ),
            quant_cfg,
            tier="active",
        )
        with (
            patch(
                "utility.quantification.calculate_shirley_backgrounds_batch",
                side_effect=AssertionError("Stage 12 Shirley call"),
            ),
            patch(
                "diagnostics.intensity_ratio.calculate_shirley_backgrounds_batch",
                side_effect=AssertionError("Stage 13 Shirley call"),
            ),
        ):
            df_s, _ = calculate_atomic_percentage_split_statistics(
                inv_bundle,
                b_pred,
                config={"quantification_config": quant_cfg},
            )
            df_r = compute_paired_intensity_ratios(inv_bundle, config={"source_tool": "J4"})
        self.assertFalse(df_s.empty)
        self.assertFalse(df_r.empty)

        # Precomputed df_meta['area'] is reused even when full Shirley keys exist in config (B2).
        full_shirley_cfg = {
            **quant_cfg,
            "default_endpoint_strategy": "minima",
            "default_endpoint_average_ev": 1.0,
            "smooth_search": False,
            "max_iter": 50,
            "tol": 1e-5,
        }
        with (
            patch(
                "utility.quantification.calculate_shirley_backgrounds_batch",
                side_effect=AssertionError("Stage 13 Shirley call with full config"),
            ),
            patch(
                "diagnostics.intensity_ratio.calculate_shirley_backgrounds_batch",
                side_effect=AssertionError("Stage 14 Shirley call with full config"),
            ),
        ):
            df_s_full, _ = calculate_atomic_percentage_split_statistics(
                inv_bundle,
                b_pred,
                config={"quantification_config": full_shirley_cfg},
            )
            df_r_full = compute_paired_intensity_ratios(
                inv_bundle,
                config={"source_tool": "J4", "quantification_config": full_shirley_cfg},
            )
        self.assertFalse(df_s_full.empty)
        self.assertFalse(df_r_full.empty)

        # Explicit recompute_shirley=True bypasses df_meta['area'] fast path.
        with patch(
            "diagnostics.intensity_ratio.calculate_shirley_backgrounds_batch",
            side_effect=RuntimeError("override_used"),
        ):
            with self.assertRaisesRegex(RuntimeError, "override_used"):
                compute_paired_intensity_ratios(
                    inv_bundle,
                    config={
                        "source_tool": "J4",
                        "quantification_config": {"strategy": "edge"},
                    },
                    recompute_shirley=True,
                )

    def test_prediction_metadata_excludes_quantification_columns(self) -> None:
        """EXTRA_PREDICTION_METRIC_COLS must never copy quantification cols."""
        for col in EXTRA_PREDICTION_METRIC_COLS:
            self.assertFalse(col.startswith("net_area"))
            self.assertFalse(col.startswith("area"))
            self.assertFalse(col.startswith("atomic_percentage"))

    def test_summarize_split_atomic_samples_skips_nan_base_mae(self) -> None:
        """base_mae ignores NaN values matching Pandas skipna=True semantics."""
        from utility.quantification import _summarize_split_atomic_samples

        df_samples = pd.DataFrame(
            {
                "split": ["test", "test", "val"],
                "subject": ["PMG_E", "PMG_E", "PMG_E"],
                "element": ["Ti2p", "Ti2p", "Ti2p"],
                "source_atomic_percentage": [10.0, 12.0, 11.0],
                "target_atomic_percentage": [11.0, 11.0, 11.0],
                "predicted_atomic_percentage": [10.5, 11.5, 11.0],
                "diff_atomic_percentage": [-0.5, 0.5, 0.0],
                "abs_diff_atomic_percentage": [0.5, 0.5, 0.0],
                "base_abs_diff_atomic_percentage": [1.0, np.nan, np.nan],
            }
        )
        summary = _summarize_split_atomic_samples(df_samples, ["test", "val"], ["Ti2p_atomic_percentage"], False)
        test_row = summary[summary["split"] == "test"].iloc[0]
        val_row = summary[summary["split"] == "val"].iloc[0]
        self.assertEqual(test_row["base_mae"], 1.0)
        self.assertTrue(pd.isna(val_row["base_mae"]))

    def test_compare_denoised_fallback_recomputes_without_stale_raw_area(self) -> None:
        """Fallback compares denoised intensities instead of reusing raw df_meta['area'] (B1)."""
        energy = np.linspace(525.0, 535.0, 21, dtype=np.float64)
        e_ti = np.linspace(453.0, 463.0, 21, dtype=np.float64)
        o_peak = 100.0 * np.exp(-0.5 * ((energy - 530.0) / 1.0) ** 2)
        ti_peak = 100.0 * np.exp(-0.5 * ((e_ti - 458.0) / 1.0) ** 2)
        df_raw = pd.DataFrame(
            {
                "spectrum_index": [0, 1],
                "measurement_id": ["M0", "M0"],
                "subject": ["TiN", "TiN"],
                "tool": ["J4", "J4"],
                "die": [0, 0],
                "region": ["O1s", "Ti2p"],
                "area": [250.0, 250.0],
            }
        )
        b_raw = SpectralDataBundle(np.vstack([o_peak, ti_peak]), np.vstack([energy, e_ti]), df_raw)
        # Copy raw df_meta (stale 'area') onto denoised bundle whose O1s peak is scaled 0.1x.
        b_den = SpectralDataBundle(np.vstack([o_peak * 0.1, ti_peak]), np.vstack([energy, e_ti]), df_raw.copy())
        df_samples, _ = compare_denoised_atomic_percentages(
            b_raw,
            b_den,
            {"source_tool": "J4", "target_tool": "J4", "rsf_table": {"O1s": 1.0, "Ti2p": 1.0}},
        )
        diffs = dict(zip(df_samples["region"], df_samples["diff_atomic_percentage"], strict=True))
        self.assertLess(diffs["O1s"], -20.0)
        self.assertGreater(diffs["Ti2p"], 20.0)

    def test_compare_denoised_aligns_permuted_rows_and_rejects_mismatch(self) -> None:
        """Fast path aligns by spectrum_index and fails fast on mismatched keys (B11)."""
        ary_i = np.ones((2, 5), dtype=np.float64)
        ary_e = np.tile(np.linspace(0.0, 4.0, 5), (2, 1))
        df_raw = pd.DataFrame(
            {
                "spectrum_index": [0, 1],
                "measurement_id": ["M0", "M0"],
                "subject": ["TiN", "TiN"],
                "tool": ["J4", "J4"],
                "die": [0, 0],
                "region": ["O1s", "Ti2p"],
                "atomic_percentage_raw": [30.0, 70.0],
            }
        )
        df_den_perm = pd.DataFrame(
            {
                "spectrum_index": [1, 0],
                "measurement_id": ["M0", "M0"],
                "subject": ["TiN", "TiN"],
                "tool": ["J4", "J4"],
                "die": [0, 0],
                "region": ["Ti2p", "O1s"],
                "atomic_percentage_denoised": [68.0, 32.0],
            }
        )
        den_cfg = {"source_tool": "J4", "target_tool": "J4", "rsf_table": {"O1s": 1.0, "Ti2p": 1.0}}
        df_samples, _ = compare_denoised_atomic_percentages(
            SpectralDataBundle(ary_i, ary_e, df_raw),
            SpectralDataBundle(ary_i, ary_e, df_den_perm),
            den_cfg,
        )
        by_reg = dict(zip(df_samples["region"], df_samples["diff_atomic_percentage"], strict=True))
        self.assertEqual(by_reg, {"O1s": 2.0, "Ti2p": -2.0})

        df_den_bad = df_den_perm.copy()
        df_den_bad.loc[0, "region"] = "C1s"
        with self.assertRaisesRegex(ValueError, "alignment mismatch"):
            compare_denoised_atomic_percentages(
                SpectralDataBundle(ary_i, ary_e, df_raw),
                SpectralDataBundle(ary_i, ary_e, df_den_bad),
                den_cfg,
            )

    def test_select_shirley_measurement_id_is_seeded(self) -> None:
        """_select_shirley_measurement_id produces deterministic choices when seed is given (B3)."""
        from utility.quantification import _select_shirley_measurement_id

        subset = pd.DataFrame(
            {
                "measurement_id": [f"M{i:02d}" for i in range(12)],
                "split": ["train"] * 12,
            }
        )
        picks_a = [_select_shirley_measurement_id(subset, {"seed": 7}) for _ in range(5)]
        picks_b = [_select_shirley_measurement_id(subset, {"seed": 7}) for _ in range(5)]
        self.assertEqual(picks_a, picks_b)

    def test_calculate_atomic_percentages_reuses_sentinel_area_with_shirley_keys(self) -> None:
        """calculate_atomic_percentages reuses precomputed area unless recompute_shirley=True (B2)."""
        energy = np.linspace(525.0, 535.0, 11, dtype=np.float64)
        e_ti = np.linspace(453.0, 463.0, 11, dtype=np.float64)
        intens = np.vstack([np.ones(11), np.ones(11)])
        df_meta = pd.DataFrame(
            {
                "spectrum_index": [0, 1],
                "measurement_id": ["M0", "M0"],
                "subject": ["TiN", "TiN"],
                "die": [0, 0],
                "region": ["O1s", "Ti2p"],
                "area": [750.0, 250.0],
            }
        )
        bundle = SpectralDataBundle(intens, np.vstack([energy, e_ti]), df_meta)
        df_die, _ = calculate_atomic_percentages(
            bundle,
            config={"rsf_table": {"O1s": 1.0, "Ti2p": 1.0}, "default_endpoint_strategy": "minima", "max_iter": 50},
        )
        self.assertAlmostEqual(float(df_die["O1s_atomic_percentage"].iloc[0]), 75.0)
        self.assertAlmostEqual(float(df_die["Ti2p_atomic_percentage"].iloc[0]), 25.0)
        df_recomp, _ = calculate_atomic_percentages(
            bundle,
            config={"rsf_table": {"O1s": 1.0, "Ti2p": 1.0}},
            recompute_shirley=True,
        )
        self.assertEqual(float(df_recomp["O1s_atomic_percentage"].iloc[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
