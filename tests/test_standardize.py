"""Unit and smoke tests for RMS spectral intensity standardization."""

import unittest
import warnings

import numpy as np
import pandas as pd

import models
import utility
from utility.bundle import SpectralDataBundle
from utility.standardize import (
    fit_intensity_standardization,
    inverse_standardize_spectral_intensity,
    standardize_spectral_intensity,
)


def _build_synthetic_spectral_fixture() -> SpectralDataBundle:
    """Build deterministic fixture with source/target tools and all splits."""
    rng = np.random.default_rng(42)
    rows = [
        ("M_J4_0", "J4", "train"),
        ("M_J4_1", "J4", "train"),
        ("M_J4_2", "J4", "val"),
        ("M_J4_3", "J4", "test"),
        ("M_J4_4", "J4", "none"),
        ("M_J5_0", "J5", "train"),
        ("M_J5_1", "J5", "train"),
        ("M_J5_2", "J5", "val"),
        ("M_J5_3", "J5", "test"),
        ("M_J5_4", "J5", "none"),
    ]
    n_rows = len(rows)
    n_points = 32
    ary_intensity = (rng.uniform(0.05, 0.5, size=(n_rows, n_points))).astype(
        np.float32
    )
    ary_energy = np.tile(
        np.linspace(450.0, 470.0, n_points, dtype=np.float32), (n_rows, 1)
    )
    records = [
        {
            "spectrum_index": idx,
            "measurement_id": mid,
            "tool": tool,
            "die": 0,
            "region": "Ti2p",
            "split": split,
            "n_points": n_points,
        }
        for idx, (mid, tool, split) in enumerate(rows)
    ]
    return SpectralDataBundle(ary_intensity, ary_energy, pd.DataFrame(records))


class TestIntensityStandardization(unittest.TestCase):
    """Test suite for source-tool train-only RMS intensity standardization."""

    def test_strict_no_data_leakage_across_splits_and_target_tool(self) -> None:
        """Perturbing val/test/none and target_tool rows keeps RMS exact."""
        bundle = _build_synthetic_spectral_fixture()
        ary_int, ary_eng, df_meta = bundle
        cfg = {"enabled": True, "eps": 1e-6, "source_tool": "J4"}

        rms_base = fit_intensity_standardization(bundle, config=cfg)
        res_base = standardize_spectral_intensity(bundle, config=cfg)

        ary_perturbed = ary_int.copy()
        leak_mask = ~((df_meta["tool"] == "J4") & (df_meta["split"] == "train"))
        leak_idx = df_meta.loc[leak_mask, "spectrum_index"].to_numpy(dtype=int)
        ary_perturbed[leak_idx] += np.float32(1e6)
        bundle_p = SpectralDataBundle(ary_perturbed, ary_eng, df_meta)

        rms_perturbed = fit_intensity_standardization(bundle_p, config=cfg)
        res_perturbed = standardize_spectral_intensity(bundle_p, config=cfg)

        self.assertEqual(rms_base, rms_perturbed)
        src_train_idx = df_meta.loc[
            (df_meta["tool"] == "J4") & (df_meta["split"] == "train"),
            "spectrum_index",
        ].to_numpy(dtype=int)
        np.testing.assert_array_equal(
            res_base.bundle.ary_intensity[src_train_idx],
            res_perturbed.bundle.ary_intensity[src_train_idx],
        )

    def test_exact_rms_formula_and_split_application(self) -> None:
        """Verify RMS formula, active-split scaling, and untouched none rows."""
        bundle = _build_synthetic_spectral_fixture()
        ary_int, ary_eng, df_meta = bundle
        cfg = {"enabled": True, "eps": 1e-6, "source_tool": "J4"}

        src_train_idx = df_meta.loc[
            (df_meta["tool"] == "J4") & (df_meta["split"] == "train"),
            "spectrum_index",
        ].to_numpy(dtype=int)
        expected_rms = float(
            np.sqrt(np.mean(np.square(ary_int[src_train_idx].astype(np.float64))))
        )

        rms = fit_intensity_standardization(bundle, config=cfg)
        self.assertAlmostEqual(rms, expected_rms, places=12)

        res = standardize_spectral_intensity(bundle, config=cfg)
        ary_std, df_out = res.bundle.ary_intensity, res.bundle.df_meta
        self.assertIs(res.bundle.ary_energy, ary_eng)
        self.assertTrue(res.enabled)
        self.assertNotIn("intensity_standardization_enabled", df_out.attrs)
        self.assertAlmostEqual(res.rms, expected_rms, places=12)

        active_mask = df_out["split"].isin(("train", "val", "test"))
        active_idx = df_out.loc[active_mask, "spectrum_index"].to_numpy(dtype=int)
        none_mask = df_out["split"] == "none"
        none_idx = df_out.loc[none_mask, "spectrum_index"].to_numpy(dtype=int)

        np.testing.assert_allclose(
            ary_std[active_idx],
            ary_int[active_idx] / np.float32(expected_rms),
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_array_equal(ary_std[none_idx], ary_int[none_idx])
        np.testing.assert_allclose(
            df_out.loc[active_mask, "intensity_standardization_rms"].to_numpy(),
            expected_rms,
        )
        np.testing.assert_array_equal(
            df_out.loc[none_mask, "intensity_standardization_rms"].to_numpy(),
            np.ones(len(none_idx), dtype=np.float64),
        )

    def test_near_zero_rms_clamps_to_eps_with_warning(self) -> None:
        """Zero/near-zero source training spectra emit UserWarning and clamp."""
        bundle = _build_synthetic_spectral_fixture()
        ary_int, ary_eng, df_meta = bundle
        src_train_idx = df_meta.loc[
            (df_meta["tool"] == "J4") & (df_meta["split"] == "train"),
            "spectrum_index",
        ].to_numpy(dtype=int)
        ary_int[src_train_idx] = 0.0
        bundle_z = SpectralDataBundle(ary_int, ary_eng, df_meta)
        eps = 1e-5
        cfg = {"enabled": True, "eps": eps, "source_tool": "J4"}

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rms = fit_intensity_standardization(bundle_z, config=cfg)
        self.assertEqual(rms, eps)
        self.assertTrue(
            any(issubclass(w.category, UserWarning) for w in caught)
        )

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res = standardize_spectral_intensity(bundle_z, config=cfg)
        self.assertTrue(np.all(np.isfinite(res.bundle.ary_intensity)))
        self.assertEqual(res.rms, eps)

    def test_disabled_flag_is_noop(self) -> None:
        """enabled=False leaves intensities unchanged and records factor 1.0."""
        bundle = _build_synthetic_spectral_fixture()
        res = standardize_spectral_intensity(
            bundle, config={"enabled": False, "source_tool": "J4"}
        )
        self.assertFalse(res.enabled)
        self.assertEqual(res.rms, 1.0)
        self.assertNotIn(
            "intensity_standardization_enabled", res.bundle.df_meta.attrs
        )
        np.testing.assert_array_equal(
            res.bundle.ary_intensity, bundle.ary_intensity
        )

    def test_metadata_recovery_of_normalized_and_raw_intensity(self) -> None:
        """Recorded normalization_scale and RMS recover I_norm and I_raw."""
        bundle = _build_synthetic_spectral_fixture()
        ary_raw = bundle.ary_intensity * np.float32(5000.0)
        bundle_raw = SpectralDataBundle(
            ary_raw, bundle.ary_energy, bundle.df_meta
        )
        norm_res = utility.normalize_spectral_data(
            bundle_raw,
            config={"normalization_mode": "by_total_flux_single_die", "eps": 1e-6},
        )
        std_res = standardize_spectral_intensity(
            norm_res.bundle,
            config={"enabled": True, "eps": 1e-6, "source_tool": "J4"},
        )
        df_std = std_res.bundle.df_meta
        idx = df_std["spectrum_index"].to_numpy(dtype=int)
        rms_col = df_std["intensity_standardization_rms"].to_numpy(dtype=np.float64)[:, None]
        norm_col = df_std["normalization_scale"].to_numpy(dtype=np.float64)[:, None]

        recovered_norm = std_res.bundle.ary_intensity[idx].astype(np.float64) * rms_col
        recovered_raw = recovered_norm * norm_col
        np.testing.assert_allclose(
            recovered_norm, norm_res.bundle.ary_intensity[idx], rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(recovered_raw, ary_raw[idx], rtol=1e-5, atol=1e-3)

    def test_inverse_standardize_on_predictions_and_full_bundle(self) -> None:
        """Inverse standardization restores normalized scale with explicit rms."""
        bundle = _build_synthetic_spectral_fixture()
        cfg = {"enabled": True, "eps": 1e-6, "source_tool": "J4"}
        std_res = standardize_spectral_intensity(bundle, config=cfg)
        df_std = std_res.bundle.df_meta

        # Direct inversion preserves 'none' rows untouched.
        inv_full = inverse_standardize_spectral_intensity(
            std_res.bundle, rms=std_res.rms
        )
        active_mask = df_std["split"].isin(("train", "val", "test"))
        active_idx = df_std.loc[active_mask, "spectrum_index"].to_numpy(dtype=int)
        none_idx = df_std.loc[df_std["split"] == "none", "spectrum_index"].to_numpy(dtype=int)
        np.testing.assert_allclose(
            inv_full.ary_intensity[active_idx],
            bundle.ary_intensity[active_idx],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            inv_full.ary_intensity[none_idx],
            bundle.ary_intensity[none_idx],
        )

    def test_fit_and_inverse_error_cases(self) -> None:
        """Invalid config, missing columns, bad rms, and duplicates raise."""
        bundle = _build_synthetic_spectral_fixture()
        ary_int, ary_eng, df_meta = bundle

        with self.assertRaises(ValueError):
            fit_intensity_standardization(bundle, config={})
        with self.assertRaises(ValueError):
            fit_intensity_standardization(
                bundle, config={"source_tool": "J4", "eps": 0.0}
            )
        for col in ("split", "tool", "spectrum_index"):
            with self.subTest(missing_col=col):
                with self.assertRaises(ValueError):
                    fit_intensity_standardization(
                        SpectralDataBundle(
                            ary_int, ary_eng, df_meta.drop(columns=[col])
                        ),
                        config={"source_tool": "J4"},
                    )
        with self.assertRaises(ValueError):
            fit_intensity_standardization(
                bundle, config={"source_tool": "NON_EXISTENT_TOOL"}
            )
        for bad_rms in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(bad_rms=bad_rms):
                with self.assertRaises(ValueError):
                    inverse_standardize_spectral_intensity(bundle, rms=bad_rms)

        # Missing 'split' column raises ValueError on inverse standardization.
        with self.assertRaises(ValueError):
            inverse_standardize_spectral_intensity(
                SpectralDataBundle(
                    ary_int, ary_eng, df_meta.drop(columns=["split"])
                ),
                rms=2.0,
            )

        # Inactive split labels ('none', 'unpaired', 'unassigned', NaN) untouched.
        df_mixed = df_meta.copy()
        df_mixed["intensity_standardization_rms"] = 2.0
        inactive_labels = ("none", "unpaired", "unassigned", np.nan)
        for i, lbl in enumerate(inactive_labels):
            df_mixed.loc[df_mixed.index[i], "split"] = lbl
        inv_mixed = inverse_standardize_spectral_intensity(
            SpectralDataBundle(ary_int.copy(), ary_eng, df_mixed), rms=2.0
        )
        np.testing.assert_array_equal(
            inv_mixed.ary_intensity[: len(inactive_labels)],
            ary_int[: len(inactive_labels)],
        )

        df_dup = df_meta.copy()
        df_dup.loc[df_dup.index[1], "spectrum_index"] = 0
        with self.assertRaises(ValueError):
            standardize_spectral_intensity(
                SpectralDataBundle(ary_int, ary_eng, df_dup),
                config={"enabled": True, "source_tool": "J4"},
            )

    def test_end_to_end_smoke_predict_and_inverse(self) -> None:
        """Smoke test of standardize -> predict_spectra -> inverse round-trip."""
        import torch.nn as nn

        ary_norm = np.array(
            [[2.0, 4.0], [1.0, 3.0], [2.0, 4.0], [1.0, 3.0]], dtype=np.float32
        )
        ary_eng = np.tile(np.array([[70.0, 72.0]], dtype=np.float32), (4, 1))
        df_meta = pd.DataFrame(
            {
                "spectrum_index": [0, 1, 2, 3],
                "measurement_id": ["S0", "T0", "S1", "T1"],
                "target_measurement_id": ["T0", None, "T1", None],
                "target_spectrum_index": [1, None, 3, None],
                "tool": ["J4", "J5", "J4", "J5"],
                "target_tool": ["J5", None, "J5", None],
                "die": [0, 0, 0, 0],
                "region": ["Al2p"] * 4,
                "split": ["train", "train", "test", "test"],
            }
        )
        std_res = standardize_spectral_intensity(
            SpectralDataBundle(ary_norm, ary_eng, df_meta),
            {"enabled": True, "source_tool": "J4"},
        )
        pred_std = models.predict_spectra(
            models={"Al2p": nn.Identity()},
            data=std_res.bundle,
            config={"source_tool": "J4", "target_tool": "J5"},
        )
        pred_inv = inverse_standardize_spectral_intensity(
            pred_std, rms=std_res.rms
        )
        self.assertIn("intensity_standardization_rms", pred_inv.df_meta.columns)
        np.testing.assert_allclose(pred_inv.ary_intensity[0], ary_norm[0], rtol=1e-5)
        np.testing.assert_allclose(pred_inv.ary_intensity[1], ary_norm[2], rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
