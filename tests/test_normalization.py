"""Unit tests for Stage 5 spectral normalization."""

import unittest
import warnings

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from utility.normalization import normalize_spectral_data


class TestNormalization(unittest.TestCase):
    """Test suite for normalize_spectral_data."""

    def setUp(self) -> None:
        """Create sample spectral arrays and metadata DataFrame."""
        n_points = 20
        self.ary_energy = np.tile(np.linspace(10.0, 20.0, n_points), (4, 1))
        self.ary_intensity = np.array(
            [
                np.full(n_points, 100.0, dtype=np.float32),
                np.full(n_points, 200.0, dtype=np.float32),
                np.full(n_points, 300.0, dtype=np.float32),
                np.full(n_points, 400.0, dtype=np.float32),
            ],
            dtype=np.float32,
        )
        self.df_meta = pd.DataFrame(
            [
                {
                    "spectrum_index": 0,
                    "measurement_id": "M1",
                    "die": 0,
                    "region": "Al2p",
                    "mean_intensity_single_die": 150.0,
                },
                {
                    "spectrum_index": 1,
                    "measurement_id": "M1",
                    "die": 0,
                    "region": "Ti2p",
                    "mean_intensity_single_die": 150.0,
                },
                {
                    "spectrum_index": 2,
                    "measurement_id": "M2",
                    "die": 1,
                    "region": "Al2p",
                    "mean_intensity_single_die": 350.0,
                },
                {
                    "spectrum_index": 3,
                    "measurement_id": "M2",
                    "die": 1,
                    "region": "Ti2p",
                    "mean_intensity_single_die": 350.0,
                },
            ]
        )
        self.bundle = SpectralDataBundle(
            self.ary_intensity, self.ary_energy, self.df_meta
        )

    def test_normalize_by_total_flux_single_die(self) -> None:
        """Verify by_total_flux_single_die mode divides each region by die flux."""
        res = normalize_spectral_data(
            self.bundle,
            config={"normalization_mode": "by_total_flux_single_die"},
        )
        self.assertEqual(res.normalization_mode, "by_total_flux_single_die")
        norm_i, norm_e = res.bundle.ary_intensity, res.bundle.ary_energy
        self.assertEqual(norm_i.shape, self.ary_intensity.shape)
        np.testing.assert_array_equal(norm_e, self.ary_energy)
        np.testing.assert_allclose(norm_i[0], 100.0 / 3000.0, rtol=1e-5)

    def test_normalize_by_mean_intensity_single_die(self) -> None:
        """Verify by_mean_intensity_single_die divides each region by die mean."""
        res = normalize_spectral_data(
            self.bundle,
            config={"normalization_mode": "by_mean_intensity_single_die"},
        )
        norm_i = res.bundle.ary_intensity
        np.testing.assert_allclose(norm_i[0], 100.0 / 150.0, rtol=1e-5)
        np.testing.assert_allclose(norm_i[1], 200.0 / 150.0, rtol=1e-5)
        np.testing.assert_allclose(norm_i[2], 300.0 / 350.0, rtol=1e-5)
        np.testing.assert_allclose(norm_i[3], 400.0 / 350.0, rtol=1e-5)

    def test_normalize_by_mean_intensity_single_die_missing_column_raises(
        self,
    ) -> None:
        """Verify ValueError is raised if mean_intensity_single_die missing."""
        df_no_col = self.df_meta.drop(columns=["mean_intensity_single_die"])
        with self.assertRaises(ValueError) as ctx:
            normalize_spectral_data(
                SpectralDataBundle(
                    self.ary_intensity, self.ary_energy, df_no_col
                ),
                config={"normalization_mode": "by_mean_intensity_single_die"},
            )
        self.assertIn("mean_intensity_single_die", str(ctx.exception))

    def test_normalize_by_regional_max_intensity(self) -> None:
        """Verify by_regional_max_intensity normalizes each spectrum to peak 1.0."""
        res = normalize_spectral_data(
            self.bundle,
            config={"normalization_mode": "by_regional_max_intensity"},
        )
        for idx in range(4):
            self.assertAlmostEqual(
                float(res.bundle.ary_intensity[idx].max()), 1.0, places=5
            )

    def test_normalize_no_normalization(self) -> None:
        """Verify no_normalization leaves intensity unscaled without attrs."""
        res = normalize_spectral_data(
            self.bundle,
            config={"normalization_mode": "no_normalization"},
        )
        meta = res.bundle.df_meta
        self.assertEqual(res.normalization_mode, "no_normalization")
        self.assertNotIn("normalization_mode", meta.attrs)
        np.testing.assert_array_equal(
            res.bundle.ary_intensity, self.ary_intensity
        )
        np.testing.assert_array_equal(meta["normalization_scale"].to_numpy(), 1.0)
        pd.testing.assert_frame_equal(
            meta.drop(columns=["normalization_scale"]), self.df_meta
        )

    def test_normalize_by_regional_max_intensity_of_source(self) -> None:
        """Paired source & target divided by source peak; unpaired untouched."""
        paired_meta = pd.DataFrame(
            [
                {
                    "spectrum_index": 0,
                    "measurement_id": "M1",
                    "die": 0,
                    "region": "Al2p",
                    "tool": "J4",
                    "target_spectrum_index": 2,
                },
                {
                    "spectrum_index": 1,
                    "measurement_id": "M1",
                    "die": 0,
                    "region": "Ti2p",
                    "tool": "J4",
                    "target_spectrum_index": None,
                },
                {
                    "spectrum_index": 2,
                    "measurement_id": "M2",
                    "die": 0,
                    "region": "Al2p",
                    "tool": "H1",
                    "target_spectrum_index": None,
                },
                {
                    "spectrum_index": 3,
                    "measurement_id": "M2",
                    "die": 0,
                    "region": "Ti2p",
                    "tool": "H1",
                    "target_spectrum_index": None,
                },
            ]
        )
        res = normalize_spectral_data(
            SpectralDataBundle(
                self.ary_intensity, self.ary_energy, paired_meta
            ),
            config={"normalization_mode": "by_regional_max_intensity_of_source"},
        )
        norm_i = res.bundle.ary_intensity
        np.testing.assert_allclose(norm_i[0], 1.0, rtol=1e-5)
        np.testing.assert_allclose(norm_i[2], 3.0, rtol=1e-5)
        np.testing.assert_allclose(norm_i[1], 200.0, rtol=1e-5)
        np.testing.assert_allclose(norm_i[3], 400.0, rtol=1e-5)

    def test_normalize_scale_less_than_eps_emits_warning(self) -> None:
        """Verify warning is emitted and scale clamped when scale <= eps."""
        zero_intensity = np.zeros_like(self.ary_intensity)
        df_zero = self.df_meta.copy()
        df_zero["mean_intensity_single_die"] = 0.0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            normalize_spectral_data(
                SpectralDataBundle(zero_intensity, self.ary_energy, df_zero),
                config={
                    "normalization_mode": "by_mean_intensity_single_die",
                    "eps": 1e-6,
                },
            )
            self.assertTrue(
                any(issubclass(w.category, UserWarning) for w in caught)
            )
            self.assertTrue(any("<= eps" in str(w.message) for w in caught))

    def test_invalid_normalization_mode_raises(self) -> None:
        """Verify ValueError is raised for unrecognized normalization_mode."""
        with self.assertRaises(ValueError) as ctx:
            normalize_spectral_data(
                self.bundle,
                config={"normalization_mode": "invalid_mode"},
            )
        self.assertIn("invalid_mode", str(ctx.exception))

    def test_normalization_scale_attached(self) -> None:
        """Verify normalization_scale column is attached across modes."""
        res_flux = normalize_spectral_data(
            self.bundle,
            config={"normalization_mode": "by_total_flux_single_die"},
        )
        self.assertNotIn("normalization_mode", res_flux.bundle.df_meta.attrs)
        self.assertAlmostEqual(
            res_flux.bundle.df_meta["normalization_scale"].iloc[0], 3000.0
        )

        res_mean = normalize_spectral_data(
            self.bundle,
            config={"normalization_mode": "by_mean_intensity_single_die"},
        )
        self.assertAlmostEqual(
            res_mean.bundle.df_meta["normalization_scale"].iloc[0], 150.0
        )


if __name__ == "__main__":
    unittest.main()
