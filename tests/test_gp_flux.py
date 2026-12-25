"""Unit tests for models.gp_flux and visualization.plot_gp_die_flux_timeline."""

import unittest

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")  # Non-interactive backend for testing

from models.gp_flux import (
    build_gp_flux_dataset,
    get_default_gp_flux_config,
    run_gp_flux_pipeline,
    train_gp_die_flux_model,
)
from models.gp_flux_analysis import (
    evaluate_gp_die_flux_models,
    predict_gp_die_flux,
)
from models.gp_flux_kernel import (
    DieFluxExactGPModel,
    SigmoidStepKernel,
    build_composite_kernel,
)
from utility.contracts import GPFluxResult
from utility.flux_and_intensity import calculate_flux_and_intensity
from utility.pairing import pair_source_target_spectra
from utility.pseudo_measurement import generate_pseudo_measurements
from utility.splitting import split_measurement_sessions
from visualization.plot_gp_flux import (
    plot_gp_die_flux_timeline,
    plot_gp_flux_kernel_contributions,
)


class TestSigmoidStepKernel(unittest.TestCase):
    """Test suite for SigmoidStepKernel covariance mathematics."""

    def test_kernel_forward_shape_and_symmetry(self) -> None:
        """Verify step kernel evaluation shape, symmetry, and bounds."""
        kern = SigmoidStepKernel(step_time=5.0, steepness=2.0)
        x = torch.tensor([[1.0], [5.0], [9.0]], dtype=torch.float32)
        k_mat = kern(x, x).to_dense()

        self.assertEqual(k_mat.shape, (3, 3))
        # Symmetry check
        np.testing.assert_allclose(
            k_mat.detach().numpy(),
            k_mat.detach().numpy().T,
            atol=1e-6,
        )
        # Bounded between 0 and 1
        self.assertTrue((k_mat >= 0.0).all())
        self.assertTrue((k_mat <= 1.0).all())

    def test_kernel_diag(self) -> None:
        """Verify diag=True matches diagonal of full covariance evaluation."""
        kern = SigmoidStepKernel(step_time=4.0, steepness=1.5)
        x = torch.tensor([[2.0], [4.0], [6.0]], dtype=torch.float32)
        full_diag = torch.diagonal(kern(x, x).to_dense())
        fast_diag = kern(x, x, diag=True)
        np.testing.assert_allclose(
            fast_diag.detach().numpy(),
            full_diag.detach().numpy(),
            atol=1e-6,
        )

    def test_cross_covariance_diagonal_uses_both_inputs(self) -> None:
        """Match cross-covariance diagonals for distinct input sets."""
        kern = SigmoidStepKernel(step_time=4.0, steepness=1.5)
        x1 = torch.tensor([[2.0], [4.0], [6.0]])
        x2 = torch.tensor([[4.0], [6.0], [8.0]])
        expected = torch.diagonal(kern(x1, x2).to_dense())
        torch.testing.assert_close(kern(x1, x2, diag=True), expected)

    def test_learnable_step_time_toggle(self) -> None:
        """Verify learn_step_time flag toggles Parameter vs Buffer."""
        kern_learn = SigmoidStepKernel(learn_step_time=True)
        self.assertIn("raw_step_time", dict(kern_learn.named_parameters()))

        kern_fixed = SigmoidStepKernel(learn_step_time=False)
        self.assertNotIn("raw_step_time", dict(kern_fixed.named_parameters()))
        self.assertIn("raw_step_time", dict(kern_fixed.named_buffers()))


class TestBuildCompositeKernel(unittest.TestCase):
    """Test suite for configurable kernel composition factory."""

    def test_multiple_components_are_independent(self) -> None:
        """Ensure each configured component has independent parameters."""
        cfg = {
            "time_continuous": [{"initial_lengthscale": 3.0}, {"initial_lengthscale": 30.0}],
            "time_jump": [{"initial_step_time_days": 5.0}, {"initial_step_time_days": 10.0}],
            "die": {"type": "index", "num_dies": 2},
        }
        kernel = build_composite_kernel(cfg)
        components = kernel.kernels[0].kernels
        self.assertEqual(len(components), 4)
        self.assertIsNot(components[0].base_kernel.raw_lengthscale, components[1].base_kernel.raw_lengthscale)
        self.assertIsNot(components[2].base_kernel.raw_step_time, components[3].base_kernel.raw_step_time)

    def test_kernel_factory_options(self) -> None:
        """Verify building kernels with various continuous types."""
        for k_type in ["rbf", "matern52", "matern32", "matern12"]:
            cfg = {
                "time_continuous": [{"type": k_type, "initial_lengthscale": 3.0}],
                "time_jump": [{"initial_step_time_days": 8.0}],
                "die": {"type": "index", "num_dies": 9, "rank": 2},
                "composition": "product_with_jump",
            }
            kernel = build_composite_kernel(cfg)
            x = torch.tensor([[1.0, 0], [5.0, 1]], dtype=torch.float32)
            cov = kernel(x, x).to_dense()
            self.assertEqual(cov.shape, (2, 2))

    def test_kernel_without_jump(self) -> None:
        """Verify building kernel with time jump disabled."""
        cfg = {
            "time_continuous": [{"type": "rbf"}],
            "time_jump": [],
            "die": {"type": "rbf"},
            "composition": "product",
        }
        kernel = build_composite_kernel(cfg)
        x = torch.tensor([[1.0, 0.0], [3.0, 1.0]], dtype=torch.float32)
        cov = kernel(x, x).to_dense()
        self.assertEqual(cov.shape, (2, 2))


class TestGPFluxPipeline(unittest.TestCase):
    """Integration test suite for dataset building, training, and evaluation."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create deterministic multi-tool dataset through Stage 4 splitting."""
        gen_cfg = {
            "materials": {"TiAlC": {"regions": ["Al2p", "Ti2p"]}},
            "recipes": {
                "RCP_NMG_A": {"Al2p": (70.0, 78.0), "Ti2p": (452.0, 470.0)}
            },
            "material_recipes": {"TiAlC": {"RCP_NMG_A": {"J4": 6, "J5": 6}}},
            "n_points": 50,
            "measurements_per_t7_code": 3,
            "interval_hours_range": (2.0, 6.0),
            "die_variation_std": 0.02,
            "noise_relative_std": 0.01,
            "seed": 42,
        }
        from utility.bundle import SpectralDataBundle

        raw_bundle = generate_pseudo_measurements(gen_cfg)
        meta = calculate_flux_and_intensity(
            raw_bundle.ary_intensity, raw_bundle.ary_energy, raw_bundle.df_meta
        )
        bundle = SpectralDataBundle(
            raw_bundle.ary_intensity, raw_bundle.ary_energy, meta
        )
        bundle = pair_source_target_spectra(
            bundle,
            {
                "source_tool": "J4",
                "target_tool": "J5",
                "time_threshold_hours": 12.0,
                "material": "all",
            },
        )
        split_res = split_measurement_sessions(
            bundle,
            {
                "source_tool": "J4",
                "target_tool": "J5",
                "train_ratio": 0.5,
                "val_ratio": 0.25,
                "test_ratio": 0.25,
            },
        )
        cls.df_meta = split_res.bundle.df_meta

    def test_build_gp_flux_dataset(self) -> None:
        """Verify dataset extraction, absolute elapsed days, and splitting."""
        cfg = get_default_gp_flux_config()
        cfg["reference_date"] = "2026-01-01"
        ds = build_gp_flux_dataset(self.df_meta, "J4", cfg)

        self.assertEqual(ds["tool"], "J4")
        self.assertGreater(len(ds["train_x"]), 0)
        self.assertEqual(ds["train_x"].shape[1], 2)
        # Check continuous absolute elapsed days are positive
        self.assertTrue((ds["train_x"][:, 0] >= 0.0).all())
        # Target normalization check: train mean ~ 0, std ~ 1
        self.assertAlmostEqual(float(ds["train_y"].mean()), 0.0, places=4)
        self.assertAlmostEqual(float(ds["train_y"].std(unbiased=False)), 1.0, places=4)

    def test_unpaired_session_routing(self) -> None:
        """Verify unpaired sessions (split='none') route to unpaired_split."""
        meta_with_none = self.df_meta.copy()
        # Set one measurement to 'none'
        first_m = meta_with_none["measurement_id"].iloc[0]
        meta_with_none.loc[meta_with_none["measurement_id"] == first_m, "split"] = "none"

        cfg = {"unpaired_split": "train"}
        ds = build_gp_flux_dataset(meta_with_none, "J4", cfg)
        unpaired_rows = ds["die_df"][ds["die_df"]["measurement_id"] == first_m]
        self.assertTrue((unpaired_rows["split"] == "train").all())

    def test_train_and_predict(self) -> None:
        """Verify model training convergence and posterior prediction bounds."""
        cfg = {
            "training": {"num_iterations": 20, "learning_rate": 0.05},
            "kernel": {"time_jump": [{}]},
        }
        ds = build_gp_flux_dataset(self.df_meta, "J4", cfg)
        model, likelihood = train_gp_die_flux_model(ds["train_x"], ds["train_y"], cfg)

        self.assertIsInstance(model, DieFluxExactGPModel)
        pred_mean, pred_lower, pred_upper = predict_gp_die_flux(
            model, likelihood, ds["train_x"][:5], ds["scaler"]
        )

        self.assertEqual(len(pred_mean), 5)
        # Check 2-sigma bounds: lower <= mean <= upper
        self.assertTrue((pred_lower <= pred_mean + 1e-4).all())
        self.assertTrue((pred_mean <= pred_upper + 1e-4).all())
        # Check physical scale flux is positive
        self.assertTrue((pred_mean > 0.0).all())

    def test_run_gp_flux_pipeline_and_evaluate(self) -> None:
        """Verify pipeline orchestration and evaluation table output."""
        cfg = {
            "training": {"num_iterations": 15, "learning_rate": 0.05},
        }
        gp_res = run_gp_flux_pipeline(self.df_meta, cfg)
        self.assertIsInstance(gp_res, GPFluxResult)
        df_metrics = gp_res.df_metrics

        self.assertIn(("J4", "TiAlC", "RCP_NMG_A"), gp_res.models)
        self.assertIn(("J5", "TiAlC", "RCP_NMG_A"), gp_res.models)

        # Check metrics DataFrame columns
        expected_cols = [
            "tool",
            "material",
            "recipe",
            "die",
            "mae_train",
            "mape_train_percentage",
            "mae_val",
            "mape_val_percentage",
            "mae_test",
            "mape_test_percentage",
        ]
        self.assertEqual(list(df_metrics.columns), expected_cols)
        # Check presence of tool mean rows
        self.assertTrue((df_metrics["die"] == "All").any())

    def test_plot_gp_die_flux_timeline(self) -> None:
        """Verify two-panel timeline visualization generates cleanly."""
        cfg = {
            "training": {"num_iterations": 10, "learning_rate": 0.05},
            "plot": {"plot_die": 0},
            "kernel": {
                "time_continuous": [{"initial_lengthscale": 3.0}, {"initial_lengthscale": 30.0}],
                "time_jump": [{"initial_step_time_days": 5.0}, {"initial_step_time_days": 10.0}],
            },
        }
        gp_res = run_gp_flux_pipeline(self.df_meta, cfg)
        fig, (ax_s, ax_t) = plot_gp_die_flux_timeline(gp_res, cfg)

        self.assertIsNotNone(fig)
        self.assertIsNotNone(ax_s)
        self.assertIsNotNone(ax_t)
        self.assertIn("Die 0", ax_s.get_title())
        self.assertIn("Die 0", ax_t.get_title())

        # Verify custom split_colors support
        cfg_custom = {**cfg, "split_colors": {"test": "limegreen"}}
        fig_cust, _ = plot_gp_die_flux_timeline(gp_res, cfg_custom)
        self.assertIsNotNone(fig_cust)

        # Contributions and baseline must reconstruct the actual posterior mean.
        fig_components, axes = plot_gp_flux_kernel_contributions(gp_res, cfg)
        for axis, (tool, dataset) in zip(axes, gp_res.datasets.items()):
            total_line = next(line for line in axis.lines if line.get_label() == "Total prediction")
            times = total_line.get_xdata()
            inputs = torch.tensor(np.column_stack([times, np.zeros_like(times)]), dtype=torch.float32)
            model, likelihood = gp_res.models[tool]
            expected, _, _ = predict_gp_die_flux(model, likelihood, inputs, dataset["scaler"])
            np.testing.assert_allclose(total_line.get_ydata(), expected, rtol=1e-4, atol=1e-2)
        self.assertIsNotNone(fig_components)

    def test_tool_ordering_robustness(self) -> None:
        """Verify pipeline correctly identifies tools when rows are inverted."""
        inverted_meta = self.df_meta.sort_values(by="tool", ascending=False)
        cfg = {"training": {"num_iterations": 5, "learning_rate": 0.05}}
        gp_res = run_gp_flux_pipeline(inverted_meta, cfg)
        self.assertIn(("J4", "TiAlC", "RCP_NMG_A"), gp_res.models)
        self.assertIn(("J5", "TiAlC", "RCP_NMG_A"), gp_res.models)

    def test_gp_plot_data_cache_and_die_override_fallback(self) -> None:
        """Verify plot_data cache reuse and plot_die override fallback."""
        from dataclasses import replace
        from unittest.mock import patch

        cfg = {
            "training": {"num_iterations": 5, "learning_rate": 0.05},
            "plot": {"plot_die": 0},
        }
        gp_res = run_gp_flux_pipeline(self.df_meta, cfg)
        self.assertIn(0, gp_res.plot_data)

        with patch("models.gp_flux_analysis.predict_gp_die_flux") as mock_pred:
            fig_cached, _ = plot_gp_die_flux_timeline(gp_res, cfg)
            fig_kernel, _ = plot_gp_flux_kernel_contributions(gp_res, cfg)
            self.assertEqual(mock_pred.call_count, 0)
            self.assertIsNotNone(fig_cached)
            self.assertIsNotNone(fig_kernel)

        gp_analysis = __import__(
            "models.gp_flux_analysis",
            fromlist=[
                "compute_gp_die_flux_timeline_data",
                "compute_gp_kernel_contributions",
            ],
        )
        with patch(
            "models.gp_flux_analysis.compute_gp_die_flux_timeline_data",
            wraps=gp_analysis.compute_gp_die_flux_timeline_data,
        ) as mock_tl, patch(
            "models.gp_flux_analysis.compute_gp_kernel_contributions",
            wraps=gp_analysis.compute_gp_kernel_contributions,
        ) as mock_kc:
            fig_die1, (ax_s, _) = plot_gp_die_flux_timeline(
                gp_res, {**cfg, "plot": {"plot_die": 1}}
            )
            fig_k1, _ = plot_gp_flux_kernel_contributions(
                gp_res, {**cfg, "plot": {"plot_die": 1}}
            )
            self.assertEqual(mock_tl.call_count, 1)
            self.assertEqual(mock_kc.call_count, 1)
            self.assertIn("Die 1", ax_s.get_title())
            self.assertIsNotNone(fig_die1)
            self.assertIsNotNone(fig_k1)

            # Top-level plot_die must supersede base config plot.plot_die.
            _, (ax_top, _) = plot_gp_die_flux_timeline(gp_res, {"plot_die": 1})
            _, axes_top = plot_gp_flux_kernel_contributions(gp_res, {"plot_die": 1})
            self.assertIn("Die 1", ax_top.get_title())
            self.assertIn("Die 1", axes_top[0].get_title())

            # Empty plot_data and partial cache fall back cleanly.
            _, (ax_none, _) = plot_gp_die_flux_timeline(
                replace(gp_res, plot_data={}), {"plot": None}
            )
            self.assertIn("Die 0", ax_none.get_title())
            partial_res = replace(
                gp_res,
                plot_data={0: {"timeline": {}, "kernel_contributions": {}}},
            )
            mock_tl.reset_mock()
            mock_kc.reset_mock()
            plot_gp_die_flux_timeline(partial_res, cfg)
            plot_gp_flux_kernel_contributions(partial_res, cfg)
            self.assertEqual(mock_tl.call_count, 1)
            self.assertEqual(mock_kc.call_count, 1)

        # Empty datasets dict must not crash subplot creation.
        empty_res = GPFluxResult(
            models={},
            datasets={},
            config=gp_res.config,
            plot_data={},
            df_metrics=pd.DataFrame(),
        )
        fig_empty, axes_empty = plot_gp_flux_kernel_contributions(empty_res, cfg)
        self.assertIsNotNone(fig_empty)
        self.assertEqual(axes_empty, ())

    def test_gp_fail_early_on_unknown_kernel_and_single_tool(self) -> None:
        """Fail early on unknown time/die kernel types or < 2 inferred tools."""
        with self.assertRaisesRegex(ValueError, "time_continuous kernel type"):
            build_composite_kernel(
                {"time_continuous": [{"type": "invalid_kern"}]}
            )
        with self.assertRaisesRegex(ValueError, "die kernel type"):
            build_composite_kernel(
                {"die": {"type": "invalid_die"}}
            )
        single_tool_meta = self.df_meta[self.df_meta["tool"] == "J4"].drop(
            columns=["target_tool"], errors="ignore"
        )
        with self.assertRaisesRegex(ValueError, "explicit 'source_tool'"):
            run_gp_flux_pipeline(single_tool_meta, {})

    def test_gp_plot_precomputation_gating(self) -> None:
        """Skipping GP plot precomputation returns empty plot_data."""
        cfg = {"training": {"num_iterations": 5, "learning_rate": 0.05}}
        gp_none = run_gp_flux_pipeline(
            self.df_meta,
            cfg,
            precompute_timeline=False,
            precompute_kernel_contributions=False,
        )
        self.assertEqual(gp_none.plot_data, {})

        gp_tl_only = run_gp_flux_pipeline(
            self.df_meta,
            cfg,
            precompute_timeline=True,
            precompute_kernel_contributions=False,
        )
        self.assertIn("timeline", gp_tl_only.plot_data[0])
        self.assertNotIn("kernel_contributions", gp_tl_only.plot_data[0])

    def test_multi_material_recipe_separate_gp_models(self) -> None:
        """Verify separate GP models are trained per (tool, material, recipe)."""
        gen_cfg = {
            "materials": {
                "TiAlC": {"regions": ["Ti2p", "O1s"]},
                "HfO2": {"regions": ["Hf4f", "O1s"]},
            },
            "recipes": {
                "RCP_A": {"Ti2p": (452.0, 470.0), "O1s": (526.0, 536.0)},
                "RCP_B": {"Hf4f": (13.0, 23.0), "O1s": (526.0, 536.0)},
            },
            "material_recipes": {
                "TiAlC": {"RCP_A": {"J4": 4, "J5": 4}},
                "HfO2": {"RCP_B": {"J4": 4, "J5": 4}},
            },
            "n_die": 2,
            "n_points": 30,
            "interval_hours_range": (2.0, 5.0),
            "seed": 7,
        }
        from utility.bundle import SpectralDataBundle

        raw_bundle = generate_pseudo_measurements(gen_cfg)
        meta = calculate_flux_and_intensity(
            raw_bundle.ary_intensity, raw_bundle.ary_energy, raw_bundle.df_meta
        )
        sb = SpectralDataBundle(
            raw_bundle.ary_intensity, raw_bundle.ary_energy, meta
        )
        sb = pair_source_target_spectra(
            sb,
            {"source_tool": "J4", "target_tool": "J5", "material": "all"},
        )
        split_res = split_measurement_sessions(
            sb,
            {"source_tool": "J4", "target_tool": "J5", "seed": 7},
        )
        gp_res = run_gp_flux_pipeline(
            split_res.bundle.df_meta,
            {"training": {"num_iterations": 5, "learning_rate": 0.05}},
        )
        df_m = gp_res.df_metrics
        self.assertEqual(len(gp_res.models), 4)
        self.assertIn(("J4", "TiAlC", "RCP_A"), gp_res.models)
        self.assertIn(("J5", "HfO2", "RCP_B"), gp_res.models)
        self.assertEqual(set(df_m["material"].unique()), {"TiAlC", "HfO2"})
        fig, _ = plot_gp_die_flux_timeline(gp_res, {"plot": {"plot_die": 0}})
        self.assertIsNotNone(fig)

    def test_convergence_early_stopping_and_thread_restore(self) -> None:
        """Verify GP early stopping, tol=0 override, and thread restore."""
        from unittest.mock import patch
        import gpytorch

        ds = build_gp_flux_dataset(self.df_meta, "J4", {})
        orig_threads = torch.get_num_threads()
        orig_fwd = gpytorch.mlls.ExactMarginalLogLikelihood.forward

        def _count_iters(cfg: dict) -> tuple[int, tuple]:
            calls = [0]

            def _wrapped(mll_self, *args, **kwargs):
                calls[0] += 1
                return orig_fwd(mll_self, *args, **kwargs)

            torch.manual_seed(42)
            with patch.object(
                gpytorch.mlls.ExactMarginalLogLikelihood, "forward", _wrapped
            ):
                model, likelihood = train_gp_die_flux_model(
                    ds["train_x"], ds["train_y"], cfg
                )
            self.assertEqual(torch.get_num_threads(), orig_threads)
            preds = predict_gp_die_flux(
                model, likelihood, ds["train_x"][:5], ds["scaler"]
            )
            return calls[0], preds

        # Loose tolerance must terminate well before num_iterations.
        early_iters, _ = _count_iters(
            {
                "training": {
                    "num_iterations": 80,
                    "learning_rate": 0.05,
                    "convergence_tolerance": 1.0,
                    "convergence_patience": 3,
                }
            }
        )
        self.assertLess(early_iters, 80)

        # convergence_tolerance=0.0 must run every configured iteration.
        full_iters, full_preds = _count_iters(
            {
                "training": {
                    "num_iterations": 150,
                    "learning_rate": 0.05,
                    "convergence_tolerance": 0.0,
                }
            }
        )
        self.assertEqual(full_iters, 150)

        # Default convergence tolerance stays close to full 150-iter output.
        default_iters, default_preds = _count_iters(
            {
                "training": {
                    "num_iterations": 150,
                    "learning_rate": 0.05,
                    "convergence_tolerance": 1e-4,
                    "convergence_patience": 10,
                }
            }
        )
        self.assertLessEqual(default_iters, 150)
        np.testing.assert_allclose(
            default_preds[0], full_preds[0], rtol=0.05, atol=1e-2
        )

        # Thread count must restore even on non-finite MLL loss exception.
        try:
            torch.set_num_threads(2)
            with patch.object(
                gpytorch.mlls.ExactMarginalLogLikelihood,
                "forward",
                return_value=torch.tensor(float("nan")),
            ):
                with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                    train_gp_die_flux_model(ds["train_x"], ds["train_y"], {})
            self.assertEqual(torch.get_num_threads(), 2)
        finally:
            torch.set_num_threads(orig_threads)

        # Direct callers passing negative tol or patience < 1 are rejected.
        with self.assertRaisesRegex(ValueError, "convergence_tolerance"):
            train_gp_die_flux_model(
                ds["train_x"],
                ds["train_y"],
                {"training": {"convergence_tolerance": -1e-4}},
            )
        with self.assertRaisesRegex(ValueError, "convergence_patience"):
            train_gp_die_flux_model(
                ds["train_x"],
                ds["train_y"],
                {"training": {"convergence_patience": 0}},
            )


if __name__ == "__main__":
    unittest.main()
