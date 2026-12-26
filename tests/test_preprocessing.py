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

        # Scalar indices and element bitmask present; list columns removed.
        for col in (
            "die_index",
            "source_tool_index",
            "target_tool_index",
            "region_index",
            "element_bitmask",
        ):
            self.assertIn(col, df_out.columns)
        for old_col in (
            "die_one_hot",
            "source_tool_one_hot",
            "target_tool_one_hot",
            "region_one_hot",
            "element_multi_hot",
        ):
            self.assertNotIn(old_col, df_out.columns)

        self.assertEqual(
            df_out["source_tool_index"].iloc[0], spec.tool_index_mapping["J4"]
        )
        self.assertEqual(
            df_out["target_tool_index"].iloc[0], spec.tool_index_mapping["J5"]
        )
        self.assertEqual(spec.num_regions, 2)
        self.assertEqual(spec.num_elements, 2)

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
            ["spectrum_index", "tool", "measurement_id", "die", "region"]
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
        for col in ["spectrum_index", "measurement_id", "die", "region", "tool"]:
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
            {"measurement_id": ["M1"], "material": ["M"], "region": ["O1s"]}
        )
        mapping, count = _compute_element_mappings(
            df_53,
            ["O1s"],
            cfg={"film": {"material_elements": {"M": elems_53}}},
        )
        self.assertEqual(count, 53)
        self.assertEqual(len(mapping), 53)

        elems_54 = elems_53 + ["X"]
        with self.assertRaises(ValueError):
            _compute_element_mappings(
                df_53,
                ["O1s"],
                cfg={"film": {"material_elements": {"M": elems_54}}},
            )


if __name__ == "__main__":
    unittest.main()
