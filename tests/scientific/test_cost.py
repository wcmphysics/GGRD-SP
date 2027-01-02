"""Unit tests for cost function definitions in models/cost.py."""

import unittest
import warnings

import torch
import torch.nn as nn

from models.cost import SpectralLoss, format_loss_log10


class TestCostFunctions(unittest.TestCase):
    """Test suite for SpectralLoss and logging utilities."""

    def test_input_validation(self) -> None:
        """Verify 2D tensors are rejected with informative ValueError."""
        criterion = SpectralLoss()
        y_2d = torch.tensor([[1.0, 2.0, 3.0]])
        y_3d = torch.tensor([[[1.0, 2.0, 3.0]]])
        with self.assertRaises(ValueError):
            criterion(y_2d, y_3d)
        with self.assertRaises(ValueError):
            criterion(y_3d, y_2d)

    def test_loss_components_and_weighting(self) -> None:
        """Verify MSE, Cosine Shape, Gradient MSE, and normalization options."""
        # Test 1: Standard Normalized MSE
        y_true = torch.tensor([[[10.0, 20.0, 10.0]]])
        y_pred = torch.tensor([[[5.0, 20.0, 10.0]]])
        crit_mse = SpectralLoss({"w_mse": 1.0, "w_shape": 0.0, "w_gradient": 0.0})
        self.assertAlmostEqual(crit_mse(y_true, y_true).item(), 0.0, places=6)
        self.assertAlmostEqual(crit_mse(y_pred, y_true).item(), 0.0625 / 3.0, places=5)

        # Test 2: Unnormalized MSE toggle
        crit_unnorm = SpectralLoss({"normalized_by_target_max": False})
        self.assertAlmostEqual(crit_unnorm(y_pred, y_true).item(), 25.0 / 3.0, places=5)

        # Test 3: Cosine Shape scale-invariance and non-negative clamping
        crit_shape = SpectralLoss({"w_mse": 0.0, "w_shape": 1.0})
        y_scaled = y_true * 2.5
        self.assertAlmostEqual(crit_shape(y_scaled, y_true).item(), 0.0, places=5)
        self.assertGreaterEqual(crit_shape(y_true, y_true).item(), 0.0)

        # Test 4: Gradient MSE with central differences (normalized vs
        # unnormalized)
        y_ramp_true = torch.tensor([[[0.0, 4.0, 8.0, 12.0]]])
        y_ramp_pred = torch.tensor([[[0.0, 2.0, 4.0, 6.0]]])
        crit_grad_norm = SpectralLoss({"w_mse": 0.0, "w_gradient": 1.0, "normalized_by_target_max": True})
        self.assertAlmostEqual(crit_grad_norm(y_ramp_pred, y_ramp_true).item(), 1.0 / 36.0, places=5)

        crit_grad_unnorm = SpectralLoss({"w_mse": 0.0, "w_gradient": 1.0, "normalized_by_target_max": False})
        self.assertAlmostEqual(crit_grad_unnorm(y_ramp_pred, y_ramp_true).item(), 4.0, places=5)

        # Test 5: Composite weights and regional context weighting
        crit_composite = SpectralLoss({"w_mse": 0.5, "w_shape": 0.5, "region_weights": {"Al2p": 2.0}})
        base_loss = crit_composite(y_pred, y_true, loss_context={"region": "Al2p"})
        unweighted_loss = crit_composite(y_pred, y_true)
        self.assertAlmostEqual(base_loss.item(), 2.0 * unweighted_loss.item(), places=5)

    def test_l2_regularization(self) -> None:
        """Verify L2 parameter penalty calculation for models."""

        class SimpleNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv1d(1, 1, kernel_size=3, bias=False)
                nn.init.constant_(self.conv.weight, 2.0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x)

        net = SimpleNet()
        criterion = SpectralLoss({"w_mse": 1.0, "l2_weight": 0.01})
        y = torch.ones((1, 1, 10))
        # Base loss is 0.0, weight norm = 3 * 4 = 12, L2 penalty = 0.01 * 12
        # = 0.12
        loss = criterion(y, y, model=net)
        self.assertAlmostEqual(loss.item(), 0.12, places=4)

    def test_format_loss_log10(self) -> None:
        """Verify format_loss_log10 outputs raw and log10 strings."""
        self.assertIn("log10: -2.0000", format_loss_log10(0.01))
        self.assertIn("log10: N/A", format_loss_log10(0.0))
        self.assertIn("log10: N/A", format_loss_log10(-0.5))

    def test_dynamic_eps_warning_on_tiny_scale(self) -> None:
        """Verify warning when denominator scale <= eps in loss normalization."""
        criterion = SpectralLoss({"normalized_by_target_max": True})
        y_zero = torch.zeros((1, 1, 10))
        with self.assertWarns(UserWarning):
            loss = criterion(y_zero, y_zero)
        self.assertAlmostEqual(loss.item(), 0.0)

    def test_target_loss_cache_exact_parity_and_fallback(self) -> None:
        """TargetLossCache matches uncached loss bit-for-bit across modes and falls back on large scales."""
        from models.cost import slice_target_cache

        torch.manual_seed(0)
        y_pred = torch.rand(6, 1, 16, requires_grad=True)
        y_true = torch.rand(6, 1, 16) + 0.1
        pw = torch.rand(6, 1, 16) + 0.05
        max_vals = torch.amax(y_true, dim=-1, keepdim=True)

        crit_full = SpectralLoss({"w_mse": 1.0, "w_shape": 0.5, "w_gradient": 0.25})
        cache_unw = crit_full.prepare_target_loss_cache(y_true)
        assert cache_unw is not None
        self.assertIsNotNone(cache_unw.scale)
        self.assertIsNotNone(cache_unw.t_unit)
        self.assertIsNotNone(cache_unw.g_true)
        torch.testing.assert_close(
            crit_full(y_pred, y_true, loss_context={"target_cache": cache_unw}),
            crit_full(y_pred, y_true),
            atol=0.0,
            rtol=0.0,
        )

        # Slice parity for regional weighting paths.
        sub_cache = slice_target_cache(cache_unw, [1, 3, 5])
        torch.testing.assert_close(
            crit_full(y_pred[[1, 3, 5]], y_true[[1, 3, 5]], loss_context={"target_cache": sub_cache}),
            crit_full(y_pred[[1, 3, 5]], y_true[[1, 3, 5]]),
            atol=0.0,
            rtol=0.0,
        )

        # Weighted patch cache parity.
        cache_w = crit_full.prepare_target_loss_cache(y_true, max_val=max_vals, point_weights=pw)
        assert cache_w is not None
        self.assertIsNotNone(cache_w.wt)
        self.assertIsNotNone(cache_w.sqrt_w)
        torch.testing.assert_close(
            crit_full(
                y_pred,
                y_true,
                loss_context={"max_val": max_vals, "point_weights": pw, "target_cache": cache_w},
            ),
            crit_full(y_pred, y_true, loss_context={"max_val": max_vals, "point_weights": pw}),
            atol=0.0,
            rtol=0.0,
        )

        # Large target scale (1e-7 * global_max > eps) returns None to preserve dynamic batch scale_ref.
        y_huge = y_true * 1e5
        self.assertIsNone(crit_full.prepare_target_loss_cache(y_huge))

        # Tiny target emits UserWarning once during prepare_target_loss_cache.
        with self.assertWarns(UserWarning):
            tiny_cache = crit_full.prepare_target_loss_cache(torch.zeros((2, 1, 16)))
        self.assertIsNotNone(tiny_cache)

    def test_target_loss_cache_cross_criterion_and_broadcast_guards(self) -> None:
        """Cache ignores normalization mismatch and safely slices broadcast weights/scales."""
        from models.cost import slice_target_cache

        torch.manual_seed(7)
        y_pred = torch.rand(4, 1, 16) + 0.1
        y_true = torch.rand(4, 1, 16) + 0.5
        crit_norm = SpectralLoss({"w_mse": 1.0, "w_shape": 0.5, "normalized_by_target_max": True})
        crit_raw = SpectralLoss({"w_mse": 1.0, "w_shape": 0.5, "normalized_by_target_max": False})

        cache_norm = crit_norm.prepare_target_loss_cache(y_true)
        assert cache_norm is not None
        torch.testing.assert_close(
            crit_raw(y_pred, y_true, loss_context={"target_cache": cache_norm}),
            crit_raw(y_pred, y_true),
            atol=0.0,
            rtol=0.0,
        )

        # Broadcast point_weights and max_val must expand along batch dim for slicing.
        pw_bcast = torch.rand(1, 1, 16) + 0.1
        max_bcast = torch.tensor([[[1.5]]])
        crit_sw = SpectralLoss({"w_mse": 1.0, "w_shape": 1.0, "balance_sliding_window_loss": True})
        cache_bcast = crit_sw.prepare_target_loss_cache(y_true, max_val=max_bcast, point_weights=pw_bcast)
        assert cache_bcast is not None
        sub = slice_target_cache(cache_bcast, [0, 2])
        torch.testing.assert_close(
            crit_sw(
                y_pred[[0, 2]],
                y_true[[0, 2]],
                loss_context={"max_val": max_bcast, "point_weights": pw_bcast, "target_cache": sub},
            ),
            crit_sw(
                y_pred[[0, 2]],
                y_true[[0, 2]],
                loss_context={"max_val": max_bcast, "point_weights": pw_bcast},
            ),
            atol=0.0,
            rtol=0.0,
        )

        # Unnormalized cache (scale=None) matches uncached loss on float32 inputs.
        cache_raw = crit_raw.prepare_target_loss_cache(y_true)
        assert cache_raw is not None
        self.assertIsNone(cache_raw.scale)
        torch.testing.assert_close(
            crit_raw(y_pred, y_true, loss_context={"target_cache": cache_raw}),
            crit_raw(y_pred, y_true),
            atol=0.0,
            rtol=0.0,
        )

    def test_target_loss_cache_eps_and_input_presence_fallback(self) -> None:
        """Cache falls back cleanly on eps, max_val presence, or point_weights presence mismatch."""
        torch.manual_seed(11)
        y_pred = torch.rand(4, 1, 16) + 0.05
        y_true = torch.full((4, 1, 16), 0.05)
        crit_small_eps = SpectralLoss({"w_mse": 1.0, "w_shape": 0.5, "eps": 1e-4, "normalized_by_target_max": True})
        crit_large_eps = SpectralLoss({"w_mse": 1.0, "w_shape": 0.5, "eps": 0.5, "normalized_by_target_max": True})

        cache_small = crit_small_eps.prepare_target_loss_cache(y_true)
        assert cache_small is not None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cached_val = crit_large_eps(y_pred, y_true, loss_context={"target_cache": cache_small})
            uncached_val = crit_large_eps(y_pred, y_true)
        torch.testing.assert_close(cached_val, uncached_val, atol=0.0, rtol=0.0)

        # max_val presence mismatch (both directions).
        explicit_max = torch.full((4, 1, 1), 2.0)
        torch.testing.assert_close(
            crit_small_eps(y_pred, y_true, loss_context={"max_val": explicit_max, "target_cache": cache_small}),
            crit_small_eps(y_pred, y_true, loss_context={"max_val": explicit_max}),
            atol=0.0,
            rtol=0.0,
        )
        cache_explicit_max = crit_small_eps.prepare_target_loss_cache(y_true, max_val=explicit_max)
        assert cache_explicit_max is not None
        torch.testing.assert_close(
            crit_small_eps(y_pred, y_true, loss_context={"target_cache": cache_explicit_max}),
            crit_small_eps(y_pred, y_true),
            atol=0.0,
            rtol=0.0,
        )

        # point_weights presence mismatch (both directions).
        crit_sw = SpectralLoss({"w_mse": 1.0, "w_shape": 1.0, "balance_sliding_window_loss": True})
        cache_unweighted = crit_sw.prepare_target_loss_cache(y_true)
        assert cache_unweighted is not None
        pw = torch.rand(4, 1, 16) + 0.1
        torch.testing.assert_close(
            crit_sw(y_pred, y_true, loss_context={"point_weights": pw, "target_cache": cache_unweighted}),
            crit_sw(y_pred, y_true, loss_context={"point_weights": pw}),
            atol=0.0,
            rtol=0.0,
        )
        cache_weighted = crit_sw.prepare_target_loss_cache(y_true, point_weights=pw)
        assert cache_weighted is not None
        torch.testing.assert_close(
            crit_sw(y_pred, y_true, loss_context={"target_cache": cache_weighted}),
            crit_sw(y_pred, y_true),
            atol=0.0,
            rtol=0.0,
        )

    def test_cost_config_exposes_validated_eps(self) -> None:
        """CostConfig exposes eps and SpectralLoss adopts configured eps (M6)."""
        from schemas.training import CostConfig

        self.assertEqual(CostConfig().eps, 1e-4)
        self.assertEqual(SpectralLoss().eps, 1e-4)
        self.assertEqual(SpectralLoss({"eps": 1e-2}).eps, 1e-2)
        for bad_eps in (0.0, -1e-4, float("nan"), float("inf"), True):
            with self.subTest(bad_eps=bad_eps):
                with self.assertRaises(ValueError):
                    CostConfig(eps=bad_eps)


if __name__ == "__main__":
    unittest.main()
