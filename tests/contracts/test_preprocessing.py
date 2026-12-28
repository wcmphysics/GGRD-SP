"""Unit tests for utility.preprocessing module."""

import unittest

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from utility.preprocessing import preprocess


class TestPreprocessing(unittest.TestCase):
    """Test cases for the preprocess utility function."""

    def setUp(self) -> None:
        """Create synthetic spectrum data and metadata."""
        self.n_samples = 4
        self.n_points = 50
        self.ary_energy = np.tile(
            np.linspace(100.0, 150.0, self.n_points, dtype=np.float32),
            (self.n_samples, 1),
        )
        self.ary_intensity = (
            np.ones((self.n_samples, self.n_points), dtype=np.float32) * 10.0
        )

        self.df_meta = pd.DataFrame([
            {
                "spectrum_index": 0,
                "tool": "J4",
                "target_tool": "J5",
                "measurement_id": "M1",
                "subject": "NMG_QC",
                "die": 0,
                "region": "Al2p",
                "time": "2026-01-01T00:00:00",
                "split": "train",
            },
            {
                "spectrum_index": 1,
                "tool": "J4",
                "target_tool": "J5",
                "measurement_id": "M1",
                "subject": "NMG_QC",
                "die": 0,
                "region": "Ti2p",
                "time": "2026-01-01T00:00:00",
                "split": "train",
            },
            {
                "spectrum_index": 2,
                "tool": "J5",
                "target_tool": "J4",
                "measurement_id": "M2",
                "subject": "NMG_QC",
                "die": 1,
                "region": "Al2p",
                "time": "2026-01-01T06:00:00",
                "split": "val",
            },
            {
                "spectrum_index": 3,
                "tool": "J4",
                "target_tool": "J5",
                "measurement_id": "M3",
                "subject": "NMG_QC",
                "die": 1,
                "region": "Ti2p",
                "time": "2026-01-01T12:00:00",
                "split": "test",
            },
        ])
        self.bundle = SpectralDataBundle(
            self.ary_intensity, self.ary_energy, self.df_meta
        )

    def test_preprocess_physical_metrics_and_scalar_mappings(self) -> None:
        """Verify metrics, scalar indices/bitmask, and no list one-hot cols."""
        res = preprocess(self.bundle)
        df_out = res.bundle.df_meta
        spec = res.encoding_spec

        # Physical metrics present.
        self.assertIn("total_flux_single_region", df_out.columns)
        self.assertIn("mean_intensity_single_region", df_out.columns)
        self.assertIn("total_flux_single_die", df_out.columns)
        self.assertIn("mean_intensity_single_die", df_out.columns)

        # Scalar indices and element bitmask present.
        for col in (
            "die_index",
            "source_tool_index",
            "target_tool_index",
            "region_index",
            "element_bitmask",
        ):
            self.assertIn(col, df_out.columns)

        self.assertEqual(
            df_out["source_tool_index"].iloc[0], spec.tool_index_mapping["J4"]
        )
        self.assertEqual(
            df_out["target_tool_index"].iloc[0], spec.tool_index_mapping["J5"]
        )
        self.assertEqual(spec.num_regions, 2)
        self.assertEqual(spec.num_elements, 5)

    def test_preprocess_feature_standardization_on_train_split(self) -> None:
        """Verify continuous features are standardized when split is present."""
        res = preprocess(self.bundle)
        self.assertIn("time_standardized", res.bundle.df_meta.columns)
        self.assertIn(
            "total_flux_single_die_standardized", res.bundle.df_meta.columns
        )

    def test_preprocess_does_not_mutate_config(self) -> None:
        """Verify preprocess returns encoding_spec without mutating config."""
        config: dict[str, dict] = {"training": {}, "prediction": {}, "film": {}}
        res = preprocess(self.bundle, config=config)
        self.assertEqual(config["training"], {})
        self.assertEqual(config["prediction"], {})
        self.assertEqual(config["film"], {})
        self.assertEqual(res.encoding_spec.num_tools, 2)
        merged = res.encoding_spec.merge_into(config["training"])
        self.assertEqual(merged["num_tools"], 2)
        self.assertEqual(config["training"], {})

    def test_preprocess_without_target_tool_or_split(self) -> None:
        """Verify robust execution when target_tool or split are absent."""
        df_minimal = self.df_meta[
            [
                "spectrum_index",
                "tool",
                "measurement_id",
                "subject",
                "die",
                "region",
            ]
        ].copy()
        res = preprocess(
            SpectralDataBundle(self.ary_intensity, self.ary_energy, df_minimal)
        )
        self.assertIn("source_tool_index", res.bundle.df_meta.columns)
        self.assertNotIn("target_tool_index", res.bundle.df_meta.columns)
        self.assertNotIn("time_standardized", res.bundle.df_meta.columns)
        self.assertEqual(res.encoding_spec.num_tools, 2)

    def test_preprocess_missing_required_columns(self) -> None:
        """Verify ValueError is raised when required columns are missing."""
        for col in [
            "spectrum_index",
            "measurement_id",
            "subject",
            "die",
            "region",
            "tool",
        ]:
            df_missing = self.df_meta.drop(columns=[col])
            with self.assertRaises(ValueError) as ctx:
                preprocess(
                    SpectralDataBundle(
                        self.ary_intensity, self.ary_energy, df_missing
                    )
                )
            self.assertIn("missing required columns", str(ctx.exception))

    def test_preprocess_custom_fit_split(self) -> None:
        """Verify continuous feature standardization uses custom fit_split."""
        res = preprocess(self.bundle, config={"fit_split": "val"})
        self.assertIn("time_standardized", res.bundle.df_meta.columns)
        self.assertIn(
            "total_flux_single_die_standardized", res.bundle.df_meta.columns
        )

    def test_spectral_data_bundle_validation(self) -> None:
        """Verify SpectralDataBundle validates dimensions, shapes, and metadata."""
        bundle = SpectralDataBundle(
            self.ary_intensity, self.ary_energy, self.df_meta
        )
        self.assertIs(bundle.validate(), bundle)
        with self.assertRaises(ValueError):
            SpectralDataBundle(
                np.ones((2, 3, 4)), self.ary_energy, self.df_meta
            ).validate()
        with self.assertRaises(ValueError):
            SpectralDataBundle(
                self.ary_intensity, np.ones((2, 3)), self.df_meta
            ).validate()

    def test_element_bitmask_53_element_precision_guard(self) -> None:
        """Enforce <= 53 unique elements for lossless float64 bitmask."""
        from utility.preprocessing import _compute_element_mappings

        elems_53 = [f"E{i:02d}" for i in range(52)] + ["O"]
        df_53 = pd.DataFrame(
            {"measurement_id": ["M1"], "subject": ["M"], "region": ["O1s"]}
        )
        mapping, count = _compute_element_mappings(
            df_53,
            cfg={"film": {"subject_elements": {"M": elems_53}}},
        )
        self.assertEqual(count, 53)
        self.assertEqual(len(mapping), 53)

        elems_54 = elems_53 + ["X"]
        with self.assertRaises(ValueError):
            _compute_element_mappings(
                df_53,
                cfg={"film": {"subject_elements": {"M": elems_54}}},
            )

    def test_subject_composition_registry_and_validation(self) -> None:
        """Verify SubjectComposition dataclass rules and built-in registry."""
        from schemas.subjects import (
            SUBJECT_COMPOSITIONS,
            SubjectComposition,
            get_subject_composition,
            get_subject_elements,
        )

        for name in (
            "PMG_QC",
            "PMG_E",
            "NMG_QC",
            "NMG_E",
            "LAO_QC",
            "LAO_E",
            "ALO_QC",
            "ALO_E",
            "HFO_QC",
            "HFO_E",
        ):
            self.assertIn(name, SUBJECT_COMPOSITIONS)
            self.assertGreater(len(get_subject_elements(name)), 0)
        self.assertEqual(
            get_subject_composition("PMG_QC").elements,
            ("Ti", "N", "O", "Cl", "Si"),
        )
        self.assertEqual(
            SubjectComposition("WAFER_1", ("Ti", "O", "Ti")).elements,
            ("Ti", "O"),
        )
        for bad_subject, bad_elems in (
            ("", ("O",)),
            ("BAD-ID", ("O",)),
            ("WAFER_1", ()),
            ("WAFER_1", ("O", " ")),
        ):
            with self.subTest(bad_subject=bad_subject, bad_elems=bad_elems):
                with self.assertRaises(ValueError):
                    SubjectComposition(bad_subject, bad_elems)
        with self.assertRaises(KeyError):
            get_subject_composition("UNREGISTERED_SUBJECT")

    def test_preprocess_fails_fast_on_unknown_or_invalid_subject(self) -> None:
        """Unregistered, missing, blank, or conflicting subjects fail loudly."""
        df_unknown = self.df_meta.copy()
        df_unknown["subject"] = "UNREGISTERED_COHORT"
        with self.assertRaises(KeyError):
            preprocess(
                SpectralDataBundle(
                    self.ary_intensity, self.ary_energy, df_unknown
                )
            )

        df_nan = self.df_meta.copy()
        df_nan.loc[0, "subject"] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            preprocess(
                SpectralDataBundle(self.ary_intensity, self.ary_energy, df_nan)
            )

        df_blank = self.df_meta.copy()
        df_blank.loc[0, "subject"] = "   "
        with self.assertRaisesRegex(ValueError, "empty"):
            preprocess(
                SpectralDataBundle(self.ary_intensity, self.ary_energy, df_blank)
            )

        df_conflict = self.df_meta.copy()
        df_conflict.loc[1, "subject"] = "PMG_QC"
        with self.assertRaisesRegex(ValueError, "multiple 'subject' values"):
            preprocess(
                SpectralDataBundle(
                    self.ary_intensity, self.ary_energy, df_conflict
                )
            )

    def test_format_predicted_measurement_id_non_material_subject(self) -> None:
        """format_predicted_measurement_id preserves arbitrary subject prefix."""
        from models.prediction_metadata import format_predicted_measurement_id

        self.assertEqual(
            format_predicted_measurement_id(
                "WAFER42-RCP1-M-K4-00007", "K4", "J5"
            ),
            "WAFER42-RCP1-P-K4_J5-00007",
        )
        self.assertEqual(
            format_predicted_measurement_id("WAFER42_M_K4_007", "K4", "J5"),
            "WAFER42_P_K4J5_007",
        )

    def test_preprocess_computes_die_peak_positions_and_absent_comp(
        self,
    ) -> None:
        """Per-die peak positions follow region_index_mapping with 0.0 for missing."""
        energy_grid = np.linspace(100.0, 110.0, self.n_points, dtype=np.float32)
        ary_e = np.tile(energy_grid, (self.n_samples, 1))
        centers = [102.5, 107.0, 104.2, 108.1]
        ary_i = np.stack(
            [
                (
                    10.0
                    + 100.0 * np.exp(-0.5 * ((energy_grid - c) / 0.6) ** 2)
                ).astype(np.float32)
                for c in centers
            ]
        )
        res = preprocess(SpectralDataBundle(ary_i, ary_e, self.df_meta))
        df_out = res.bundle.df_meta
        self.assertIn("die_peak_positions", df_out.columns)
        self.assertNotIn("die_chemical_composition", df_out.columns)
        self.assertEqual(
            res.encoding_spec.region_index_mapping, {"Al2p": 0, "Ti2p": 1}
        )

        # M1 die 0 has both Al2p and Ti2p.
        m1_vec = df_out.loc[0, "die_peak_positions"]
        self.assertIsInstance(m1_vec, tuple)
        self.assertEqual(m1_vec, df_out.loc[1, "die_peak_positions"])
        self.assertAlmostEqual(m1_vec[0], 102.5, delta=0.1)
        self.assertAlmostEqual(m1_vec[1], 107.0, delta=0.1)

        # M2 die 1 has only Al2p (Ti2p slot stays 0.0); M3 die 1 has only Ti2p.
        m2_vec = df_out.loc[2, "die_peak_positions"]
        m3_vec = df_out.loc[3, "die_peak_positions"]
        self.assertAlmostEqual(m2_vec[0], 104.2, delta=0.1)
        self.assertEqual(m2_vec[1], 0.0)
        self.assertEqual(m3_vec[0], 0.0)
        self.assertAlmostEqual(m3_vec[1], 108.1, delta=0.1)

    def test_stage5_captures_composition_before_regional_normalization(
        self,
    ) -> None:
        """Stage 5a captures Shirley composition fractions before Stage 5b distorts them."""
        from utility.stage_runners import run_stage5_preprocessing

        df_quant = self.df_meta.copy()
        df_quant["net_area"] = [100.0, 200.0, 50.0, 80.0]
        df_quant["area"] = [80.0, 160.0, 40.0, 60.0]
        df_quant["atomic_percentage"] = [30.0, 70.0, 100.0, 100.0]
        bundle_q = SpectralDataBundle(
            self.ary_intensity, self.ary_energy, df_quant
        )
        cfg = {
            "normalization": {
                "normalization_mode": "by_regional_max_intensity",
                "eps": 1e-6,
                "rsf_table": {"Al2p": 0.5, "Ti2p": 8.0},
            },
            "standardization": {"enabled": False, "eps": 1e-6},
        }
        s5 = run_stage5_preprocessing(bundle_q, cfg)
        df_norm = s5.bundle_normalized.df_meta
        self.assertIn("die_chemical_composition", df_norm.columns)
        m1_comp = df_norm.loc[0, "die_chemical_composition"]
        self.assertIsInstance(m1_comp, tuple)
        self.assertAlmostEqual(m1_comp[0], 0.30, places=6)
        self.assertAlmostEqual(m1_comp[1], 0.70, places=6)
        # Ensure regional normalization did mutate active atomic_percentage,
        # while die_chemical_composition retained the pre-normalization values.
        self.assertNotAlmostEqual(
            float(df_norm.loc[0, "atomic_percentage"]) / 100.0, 0.30, places=3
        )
        self.assertAlmostEqual(
            df_norm.loc[2, "die_chemical_composition"][0], 1.0, places=6
        )
        self.assertEqual(df_norm.loc[2, "die_chemical_composition"][1], 0.0)

    def test_preprocess_rejects_duplicate_die_region_and_bad_composition(
        self,
    ) -> None:
        """Duplicate (measurement_id, die, region), NaN region, and bad AT% fail loudly."""
        df_dup = self.df_meta.copy()
        df_dup.loc[1, "region"] = "Al2p"
        with self.assertRaisesRegex(ValueError, "Duplicate entry"):
            preprocess(
                SpectralDataBundle(
                    self.ary_intensity, self.ary_energy, df_dup
                )
            )

        df_nan_reg = self.df_meta.copy()
        df_nan_reg.loc[0, "region"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or unmapped"):
            preprocess(
                SpectralDataBundle(
                    self.ary_intensity, self.ary_energy, df_nan_reg
                )
            )

        for bad_pct in (-1.0, 105.0, float("nan")):
            df_bad_pct = self.df_meta.copy()
            df_bad_pct["atomic_percentage"] = [bad_pct, 50.0, 100.0, 100.0]
            with self.subTest(bad_pct=bad_pct):
                with self.assertRaisesRegex(ValueError, "atomic_percentage"):
                    preprocess(
                        SpectralDataBundle(
                            self.ary_intensity, self.ary_energy, df_bad_pct
                        )
                    )

    def test_t7_elapsed_hours_groups_across_subjects_per_tool(self) -> None:
        """t7_elapsed_hours groups strictly by (t7_code, tool) across subjects."""
        df_t7 = pd.DataFrame(
            [
                {
                    "spectrum_index": 0,
                    "tool": "K4",
                    "target_tool": "J5",
                    "measurement_id": "M1",
                    "subject": "NMG_QC",
                    "t7_code": "T7_SHARED",
                    "die": 0,
                    "region": "Al2p",
                    "time": "2026-01-01T00:00:00",
                    "split": "train",
                },
                {
                    "spectrum_index": 1,
                    "tool": "K4",
                    "target_tool": "J5",
                    "measurement_id": "M2",
                    "subject": "NMG_E",
                    "t7_code": "T7_SHARED",
                    "die": 0,
                    "region": "Al2p",
                    "time": "2026-01-01T06:00:00",
                    "split": "test",
                },
                {
                    "spectrum_index": 2,
                    "tool": "J5",
                    "target_tool": "K4",
                    "measurement_id": "M3",
                    "subject": "NMG_QC",
                    "t7_code": "T7_SHARED",
                    "die": 0,
                    "region": "Al2p",
                    "time": "2026-01-01T02:00:00",
                    "split": "val",
                },
                {
                    "spectrum_index": 3,
                    "tool": "J5",
                    "target_tool": "K4",
                    "measurement_id": "M4",
                    "subject": "NMG_E",
                    "t7_code": "T7_SHARED",
                    "die": 0,
                    "region": "Al2p",
                    "time": "2026-01-01T14:00:00",
                    "split": "test",
                },
            ]
        )
        res = preprocess(
            SpectralDataBundle(self.ary_intensity, self.ary_energy, df_t7)
        )
        elapsed = res.bundle.df_meta["t7_elapsed_hours"].tolist()
        self.assertEqual(elapsed, [0.0, 6.0, 0.0, 12.0])

        # Missing or blank t7_code rows stay NaN instead of pooling together.
        df_uncoded = df_t7.copy()
        df_uncoded["t7_code"] = [np.nan, "   ", None, "T7_ONLY"]
        res_uncoded = preprocess(
            SpectralDataBundle(self.ary_intensity, self.ary_energy, df_uncoded)
        )
        uncoded_vals = res_uncoded.bundle.df_meta["t7_elapsed_hours"].tolist()
        self.assertTrue(np.isnan(uncoded_vals[0]))
        self.assertTrue(np.isnan(uncoded_vals[1]))
        self.assertTrue(np.isnan(uncoded_vals[2]))
        self.assertEqual(uncoded_vals[3], 0.0)

        # Boolean (Python and NumPy) t7_code and unparseable time fail fast.
        for bad_flag in (True, np.bool_(True)):
            df_bool = df_t7.copy()
            df_bool["t7_code"] = pd.Series(
                [bad_flag, "T7_A", "T7_A", "T7_A"], dtype=object
            )
            with self.subTest(bad_flag=bad_flag):
                with self.assertRaisesRegex(ValueError, "bool"):
                    preprocess(
                        SpectralDataBundle(
                            self.ary_intensity, self.ary_energy, df_bool
                        )
                    )
        df_bad_time = df_t7.copy()
        df_bad_time.loc[1, "time"] = "not-a-timestamp"
        with self.assertRaisesRegex(ValueError, "unparseable"):
            preprocess(
                SpectralDataBundle(
                    self.ary_intensity, self.ary_energy, df_bad_time
                )
            )

        # Mixed timezone-naive and timezone-aware ISO strings parse cleanly.
        df_mixed = df_t7.drop(columns=["split"]).copy()
        df_mixed["t7_code"] = "T7_MIX"
        df_mixed["tool"] = "K4"
        df_mixed["time"] = [
            "2026-01-01T00:00:00",
            "2026-01-01T03:00:00+02:00",
            "2026-01-01 03:00:00Z",
            "2026-01-01",
        ]
        res_mixed = preprocess(
            SpectralDataBundle(self.ary_intensity, self.ary_energy, df_mixed)
        )
        self.assertEqual(
            res_mixed.bundle.df_meta["t7_elapsed_hours"].tolist(),
            [0.0, 1.0, 3.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
