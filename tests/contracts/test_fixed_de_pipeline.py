"""Contract tests for fixed delta_e_ev grids, NaN bundles, and bucketing."""

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from models.cost import SpectralLoss
from models.dataset import (
    LengthBucketBatchSampler,
    MultiLengthSpectrumPairDataset,
    SpectrumPairDataset,
    SpectrumPatchDataset,
    create_dataloaders,
    create_unified_dataset,
)
from models.epoch_runner import prepare_tensor_epoch_cache, run_cached_epoch
from models.mlp import BasisMLP1D
from models.sw_eval import (
    evaluate_sliding_window,
    evaluate_sw_from_cache,
    prepare_sw_val_cache,
)
from schemas.bundle import SpectralDataBundle, infer_valid_lengths
from schemas.data import DataGenerationConfig
from utility.patching import build_patch_blend_weights, reconstruct_from_patches
from utility.pseudo_measurement import (
    generate_pseudo_measurements,
    get_default_measurement_config,
)


def _make_fixed_de_config(delta_e_ev: float = 0.10) -> dict[str, Any]:
    """Build a multi-recipe fixed-delta_e_ev data generation config."""
    cfg = get_default_measurement_config()
    cfg.update(
        {
            "materials": {
                "TiN": {"regions": ["O1s", "C1s", "Ti2p"]},
                "TiAlC": {
                    "regions": ["Si2p", "Al2p", "La3d"],
                    "relative_strengths": {"La3d": 4.0},
                    "region_profiles": {
                        "La3d": {
                            "baseline": 15.0,
                            "peaks": [
                                {"center": 845.0, "amplitude": 120.0, "fwhm": 1.6, "eta": 0.35}
                            ],
                        }
                    },
                },
            },
            "recipes": {
                "RCP_A": {
                    "O1s": [526.0, 536.0],
                    "C1s": [279.0, 291.0],
                    "Ti2p": [452.0, 470.0],
                },
                "RCP_B": {
                    "Si2p": [96.0, 112.0],
                    "Al2p": [69.0, 80.0],
                    "La3d": [830.0, 860.0],
                },
            },
            "material_recipes": {
                "TiN": {"RCP_A": {"K4": 2, "J5": 2}},
                "TiAlC": {"RCP_B": {"K4": 2, "J5": 2}},
            },
            "n_die": 1,
            "delta_e_ev": delta_e_ev,
            "seed": 7,
        }
    )
    return cfg


def _make_pair_bucket(n_rows: int, seq_len: int, region: str) -> SpectrumPairDataset:
    """Create a synthetic SpectrumPairDataset bucket of fixed seq_len."""
    rng = np.random.default_rng(seq_len)
    x = rng.uniform(0.2, 2.0, size=(n_rows, seq_len)).astype(np.float32)
    y = (x * 1.1 + 0.05).astype(np.float32)
    e = np.tile(
        np.linspace(100.0, 100.0 + 0.1 * (seq_len - 1), seq_len, dtype=np.float32),
        (n_rows, 1),
    )
    meta = [{"region": region, "n_points": seq_len} for _ in range(n_rows)]
    return SpectrumPairDataset(x, y, energy=e, metadata=meta)


class TestFixedDePipelineContracts(unittest.TestCase):
    """Verify fixed delta_e_ev grids, NaN-guarded bundles, and bucketing."""

    def test_fixed_de_generates_expected_lengths_and_nan_suffix(self) -> None:
        """delta_e_ev=0.10 produces exact lengths with finite prefixes and NaN tails."""
        bundle = generate_pseudo_measurements(_make_fixed_de_config(0.10))
        expected = {
            "O1s": 101,
            "Al2p": 111,
            "C1s": 121,
            "Si2p": 161,
            "Ti2p": 181,
            "La3d": 301,
        }
        self.assertEqual(bundle.ary_intensity.shape[1], 301)
        self.assertEqual(bundle.ary_energy.shape[1], 301)
        for region, exp_len in expected.items():
            row = bundle.df_meta[bundle.df_meta["region"] == region].iloc[0]
            self.assertEqual(int(row["n_points"]), exp_len)
            idx = int(row["spectrum_index"])
            self.assertTrue(np.all(np.isfinite(bundle.ary_intensity[idx, :exp_len])))
            self.assertTrue(np.all(np.isfinite(bundle.ary_energy[idx, :exp_len])))
            self.assertTrue(np.all(np.isnan(bundle.ary_intensity[idx, exp_len:])))
            self.assertTrue(np.all(np.isnan(bundle.ary_energy[idx, exp_len:])))
            i_view, e_view = bundle.valid_row(idx)
            self.assertEqual(i_view.shape, (exp_len,))
            self.assertEqual(e_view.shape, (exp_len,))
            np.testing.assert_allclose(np.diff(e_view), 0.10, rtol=1e-6, atol=1e-9)

        inferred = infer_valid_lengths(bundle.ary_intensity, bundle.df_meta)
        np.testing.assert_array_equal(
            inferred[bundle.df_meta["spectrum_index"].to_numpy(dtype=int)],
            bundle.df_meta["n_points"].to_numpy(dtype=np.int64),
        )

    def test_delta_e_schema_rejects_coarse_step_and_nonfinite(self) -> None:
        """DataGenerationConfig rejects delta_e_ev producing < 3 points or bools."""
        base = _make_fixed_de_config(delta_e_ev=10.0)
        with self.assertRaisesRegex(ValueError, "expected >= 3"):
            DataGenerationConfig.model_validate(base)
        bad_bool = _make_fixed_de_config(delta_e_ev=0.10)
        bad_bool["delta_e_ev"] = True
        with self.assertRaises(ValueError):
            DataGenerationConfig.model_validate(bad_bool)

    def test_ragged_bundle_rejects_non_nan_padding_and_bad_prefix(self) -> None:
        """SpectralDataBundle rejects non-NaN trailing pad and NaN inside valid prefix."""
        ary_i = np.array([[1.0, 2.0, np.nan], [1.0, 2.0, 3.0]], dtype=np.float64)
        ary_e = np.array([[10.0, 11.0, np.nan], [10.0, 11.0, 12.0]], dtype=np.float64)
        df_meta = pd.DataFrame(
            {
                "spectrum_index": [0, 1],
                "measurement_id": ["M0", "M1"],
                "die": [0, 0],
                "region": ["O1s", "Ti2p"],
                "n_points": [2, 3],
            }
        )
        SpectralDataBundle(ary_i.copy(), ary_e.copy(), df_meta).validate()

        zero_pad = ary_i.copy()
        zero_pad[0, 2] = 0.0
        with self.assertRaisesRegex(ValueError, "must be NaN"):
            SpectralDataBundle(zero_pad, ary_e.copy(), df_meta).validate()

        nan_prefix = ary_i.copy()
        nan_prefix[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "within valid n_points"):
            SpectralDataBundle(nan_prefix, ary_e.copy(), df_meta).validate()

    def test_multilength_dataset_sampler_and_multi_pair_cache(self) -> None:
        """LengthBucketBatchSampler and multi_pair cache emit pure single-length batches."""
        ds = MultiLengthSpectrumPairDataset(
            [_make_pair_bucket(5, 101, "O1s"), _make_pair_bucket(4, 181, "Ti2p")]
        )
        self.assertEqual(ds.bucket_lengths, (101, 181))
        self.assertEqual(ds.min_length, 101)
        self.assertEqual(ds.max_length, 181)
        self.assertEqual(len(ds), 9)

        sampler = LengthBucketBatchSampler(
            ds.bucket_index_ranges(), batch_size=3, shuffle=True
        )
        self.assertEqual(len(sampler), 4)
        seen_indices: list[int] = []
        for batch_indices in sampler:
            seen_indices.extend(batch_indices)
            lens = {int(ds[i]["x"].shape[-1]) for i in batch_indices}
            self.assertEqual(len(lens), 1)
        self.assertEqual(sorted(seen_indices), list(range(9)))

        train_loader, _ = create_dataloaders(ds, ds, config={"batch_size": 3})
        for batch in train_loader:
            self.assertEqual(batch["x"].dim(), 3)
            self.assertTrue(torch.isfinite(batch["x"]).all())

        model = BasisMLP1D(101, {"basis_modes": 16, "mlp_hidden_dim": 16, "mlp_num_layers": 2})
        criterion = SpectralLoss()
        cache = prepare_tensor_epoch_cache(ds, model, criterion, torch.device("cpu"))
        self.assertIsNotNone(cache)
        assert cache is not None
        self.assertEqual(cache["kind"], "multi_pair")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_val = run_cached_epoch(
            model,
            cache,
            criterion,
            {"optimizer": optimizer, "batch_size": 3, "device": torch.device("cpu")},
        )
        self.assertTrue(np.isfinite(loss_val))

    def test_multilength_patch_dataset_and_sw_val_cache(self) -> None:
        """SpectrumPatchDataset and prepare_sw_val_cache support variable lengths."""
        ds_multi = MultiLengthSpectrumPairDataset(
            [_make_pair_bucket(3, 101, "O1s"), _make_pair_bucket(2, 181, "Ti2p")]
        )
        patch_ds = SpectrumPatchDataset(ds_multi, window_size=21, stride=10)
        self.assertGreater(len(patch_ds), 10)
        self.assertEqual(patch_ds[0]["x"].shape, (1, 21))

        model = BasisMLP1D(21, {"basis_modes": 12, "mlp_hidden_dim": 16, "mlp_num_layers": 2})
        criterion = SpectralLoss()
        eval_cfg = {
            "device": torch.device("cpu"),
            "window_size": 21,
            "stride": 10,
            "clamp_non_negative": False,
            "window_weight_mode": "hann",
            "batch_size": 16,
        }
        sw_cache = prepare_sw_val_cache(model, ds_multi, criterion, eval_cfg)
        self.assertIsNotNone(sw_cache)
        assert sw_cache is not None
        self.assertEqual(sw_cache["kind"], "multi_sw_val")
        cached_loss = evaluate_sw_from_cache(model, sw_cache, criterion, eval_cfg)
        direct_loss = evaluate_sliding_window(
            model, ds_multi, criterion, config=eval_cfg
        )
        self.assertAlmostEqual(cached_loss, direct_loss, places=5)

    def test_hann_blend_weights_and_unified_window_warning_suppression(self) -> None:
        """Raised-cosine weights stay strictly positive and reconstruct constants exactly."""
        w_hann = build_patch_blend_weights(15, "hann")
        self.assertEqual(w_hann.shape, (15,))
        self.assertTrue(np.all(w_hann > 0.0))
        const_patches = np.full((5, 15), 2.5, dtype=np.float32)
        recon = reconstruct_from_patches(
            const_patches,
            [0, 5, 10, 15, 20],
            35,
            {"window_size": 15, "window_weight_mode": "hann"},
        )
        np.testing.assert_allclose(recon, 2.5, rtol=1e-6, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "window_weight_mode"):
            build_patch_blend_weights(15, "invalid")

        # Unified sliding window under fixed delta_e_ev emits no span warning.
        bundle = generate_pseudo_measurements(_make_fixed_de_config(0.10))
        df = bundle.df_meta.copy()
        df["target_measurement_id"] = df["measurement_id"]
        df["target_tool"] = "J5"
        df["target_spectrum_index"] = df["spectrum_index"]
        df["split"] = "train"
        with patch("warnings.warn") as mock_warn:
            ds_bundle = create_unified_dataset(
                df,
                bundle.ary_intensity,
                bundle.ary_energy,
                {
                    "source_tool": "K4",
                    "target_tool": "J5",
                    "use_sliding_window": True,
                    "unified_window_size_ev": 6.0,
                    "unified_window_stride_ev": 2.0,
                },
            )
            mock_warn.assert_not_called()
        self.assertEqual(ds_bundle.window_size_points, 61)
        self.assertEqual(ds_bundle.spectrum_lengths, (101, 111, 121, 161, 181, 301))

    def test_reviewer_regressions_none_weight_mode_validation_and_plots(
        self,
    ) -> None:
        """Verify None weight mode, strict validators, and plot length guards."""
        from utility.config_loader import load_config
        from visualization.plot_prediction_comparison import (
            _render_comparison_residual,
        )
        from visualization.plot_regional_distribution import (
            _compute_regional_distribution_statistics,
        )

        # Explicit None defaults to uniform while invalid empty string fails fast.
        recon = reconstruct_from_patches(
            np.full((2, 5), 3.0, dtype=np.float32),
            [0, 5],
            10,
            {"window_size": 5, "window_weight_mode": None},
        )
        np.testing.assert_allclose(recon, 3.0, rtol=1e-6, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "window_weight_mode"):
            reconstruct_from_patches(
                np.full((2, 5), 3.0, dtype=np.float32),
                [0, 5],
                10,
                {"window_size": 5, "window_weight_mode": ""},
            )

        # Config loader propagates window_weight_mode into second_stage.prediction.
        loaded = load_config("experiments/pmg_pmg_e.yaml", base_dir="config")
        self.assertEqual(
            loaded["second_stage"]["prediction"]["window_weight_mode"],
            loaded["prediction"]["window_weight_mode"],
        )

        # MultiLengthSpectrumPairDataset rejects mixed energy across buckets.
        ds_e = SpectrumPairDataset(
            np.ones((2, 8), dtype=np.float32),
            np.ones((2, 8), dtype=np.float32),
            energy=np.tile(np.linspace(0.0, 1.0, 8, dtype=np.float32), (2, 1)),
        )
        ds_no_e = SpectrumPairDataset(
            np.ones((2, 12), dtype=np.float32),
            np.ones((2, 12), dtype=np.float32),
            energy=None,
        )
        with self.assertRaisesRegex(ValueError, "energy"):
            MultiLengthSpectrumPairDataset([ds_e, ds_no_e])

        # LengthBucketBatchSampler rejects non-integer float batch_size.
        bad_batch: Any = 2.5
        with self.assertRaisesRegex(ValueError, "batch_size"):
            LengthBucketBatchSampler([(0, 4)], batch_size=bad_batch)

        # SpectralDataBundle rejects float/bool n_points and non-int spectrum_index.
        arr = np.tile(np.linspace(0.0, 1.0, 5), (2, 1))
        for bad_n_pts in ([5.0, 5.0], [True, True]):
            df_bad = pd.DataFrame(
                {
                    "measurement_id": ["m0", "m1"],
                    "die": [0, 1],
                    "region": ["R", "R"],
                    "spectrum_index": [0, 1],
                    "n_points": bad_n_pts,
                }
            )
            with self.assertRaisesRegex(ValueError, "n_points"):
                SpectralDataBundle(arr.copy(), arr.copy(), df_bad).validate()
        df_bad_idx = pd.DataFrame(
            {
                "measurement_id": ["m0", "m1"],
                "die": [0, 1],
                "region": ["R", "R"],
                "spectrum_index": [0.5, 1.0],
                "n_points": [4, 5],
            }
        )
        with self.assertRaisesRegex(ValueError, "spectrum_index"):
            infer_valid_lengths(
                np.array([[1.0, 2.0, 3.0, 4.0, np.nan], [1.0, 2.0, 3.0, 4.0, 5.0]]),
                df_bad_idx,
            )

        # Distribution and residual comparison plots reject length mismatches.
        ary_e = np.array([[0.0, 1.0, 2.0, np.nan], [0.0, 1.0, 2.0, 3.0]])
        ary_i = np.array([[1.0, 2.0, 3.0, np.nan], [1.0, 2.0, 3.0, 4.0]])
        with self.assertRaisesRegex(ValueError, "conflicting lengths"):
            _compute_regional_distribution_statistics(
                [(0, 0, 0), (1, 1, 1)], ary_i, ary_e, ary_i, region="Si2p"
            )
        dummy_ax: Any = None
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            _render_comparison_residual(
                dummy_ax,
                (0, 0, 1),
                (ary_i, ary_e),
                (ary_i, ary_e),
                {},
            )


if __name__ == "__main__":
    unittest.main()
