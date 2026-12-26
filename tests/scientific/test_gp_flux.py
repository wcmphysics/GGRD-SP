"""Scientific and contract unit tests for models.gp_flux."""

import unittest
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import gpytorch
import numpy as np
import pandas as pd
import torch

from models.gp_flux import (
    build_gp_flux_dataset,
    get_default_gp_flux_config,
    run_gp_flux_pipeline,
    train_gp_die_flux_model,
)
from models.gp_flux_analysis import (
    compute_gp_kernel_contributions,
    precompute_gp_plot_data,
    predict_gp_die_flux,
)
from models.gp_flux_kernel import (
    DieFluxExactGPModel,
    SigmoidStepKernel,
    build_composite_kernel,
)
from schemas.bundle import SpectralDataBundle
from schemas.contracts import GPFluxResult
from utility.flux_and_intensity import calculate_flux_and_intensity
from utility.pairing import pair_source_target_spectra
from utility.pseudo_measurement import generate_pseudo_measurements
from utility.splitting import split_measurement_sessions


class TestSigmoidStepKernel(unittest.TestCase):
    """Test suite for SigmoidStepKernel covariance mathematics."""

    def test_kernel_forward_shape_and_symmetry(self) -> None:
        """Verify step kernel evaluation shape, symmetry, and bounds."""
        kern = SigmoidStepKernel(step_time=5.0, steepness=2.0)
        x = torch.tensor([[1.0], [5.0], [9.0]], dtype=torch.float32)
        k_mat = kern(x, x).to_dense()
        self.assertEqual(k_mat.shape, (3, 3))
        np.testing.assert_allclose(k_mat.detach().numpy(), k_mat.detach().numpy().T, atol=1e-6)
        self.assertTrue((k_mat >= 0.0).all())
        self.assertTrue((k_mat <= 1.0).all())

    def test_kernel_diag(self) -> None:
        """Verify diag=True matches diagonal of full covariance evaluation."""
        kern = SigmoidStepKernel(step_time=4.0, steepness=1.5)
        x = torch.tensor([[2.0], [4.0], [6.0]], dtype=torch.float32)
        full_diag = torch.diagonal(kern(x, x).to_dense())
        np.testing.assert_allclose(
            kern(x, x, diag=True).detach().numpy(), full_diag.detach().numpy(), atol=1e-6
        )

    def test_cross_covariance_diagonal_uses_both_inputs(self) -> None:
        """Match cross-covariance diagonals for distinct input sets."""
        kern = SigmoidStepKernel(step_time=4.0, steepness=1.5)
        x1 = torch.tensor([[2.0], [4.0], [6.0]])
        x2 = torch.tensor([[4.0], [6.0], [8.0]])
        torch.testing.assert_close(kern(x1, x2, diag=True), torch.diagonal(kern(x1, x2).to_dense()))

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
        x = torch.tensor([[1.0, 0], [5.0, 1]], dtype=torch.float32)
        for k_type in ("rbf", "matern52", "matern32", "matern12"):
            cfg = {
                "time_continuous": [{"type": k_type, "initial_lengthscale": 3.0}],
                "time_jump": [{"initial_step_time_days": 8.0}],
                "die": {"type": "index", "num_dies": 9, "rank": 2},
                "composition": "product_with_jump",
            }
            self.assertEqual(build_composite_kernel(cfg)(x, x).to_dense().shape, (2, 2))

    def test_kernel_without_jump(self) -> None:
        """Verify building kernel with time jump disabled."""
        cfg = {"time_continuous": [{"type": "rbf"}], "time_jump": [], "die": {"type": "rbf"}, "composition": "product"}
        x = torch.tensor([[1.0, 0.0], [3.0, 1.0]], dtype=torch.float32)
        self.assertEqual(build_composite_kernel(cfg)(x, x).to_dense().shape, (2, 2))


class TestGPFluxPipeline(unittest.TestCase):
    """Integration tests sharing a single cached GPFluxResult fixture."""

    df_meta: pd.DataFrame
    gp_cfg: dict[str, Any]
    gp_res: GPFluxResult

    @classmethod
    def setUpClass(cls) -> None:
        """Create deterministic multi-tool dataset and one shared GP fit."""
        gen_cfg = {
            "materials": {"TiAlC": {"regions": ["Al2p", "Ti2p"]}},
            "recipes": {"RCP_NMG_A": {"Al2p": (70.0, 78.0), "Ti2p": (452.0, 470.0)}},
            "material_recipes": {"TiAlC": {"RCP_NMG_A": {"J4": 4, "J5": 4}}},
            "n_die": 2,
            "n_points": 32,
            "measurements_per_t7_code": 2,
            "interval_hours_range": (2.0, 6.0),
            "die_variation_std": 0.02,
            "noise_relative_std": 0.01,
            "seed": 42,
        }
        raw_bundle = generate_pseudo_measurements(gen_cfg)
        meta = calculate_flux_and_intensity(
            raw_bundle.ary_intensity, raw_bundle.ary_energy, raw_bundle.df_meta
        )
        bundle = pair_source_target_spectra(
            SpectralDataBundle(raw_bundle.ary_intensity, raw_bundle.ary_energy, meta),
            {"source_tool": "J4", "target_tool": "J5", "time_threshold_hours": 12.0, "material": "all"},
        )
        split_res = split_measurement_sessions(
            bundle,
            {"source_tool": "J4", "target_tool": "J5", "train_ratio": 0.5, "val_ratio": 0.25, "test_ratio": 0.25},
        )
        cls.df_meta = split_res.bundle.df_meta
        cls.gp_cfg = {
            "training": {"num_iterations": 10, "learning_rate": 0.05},
            "plot": {"plot_die": 0},
            "kernel": {
                "time_continuous": [{"initial_lengthscale": 3.0}, {"initial_lengthscale": 30.0}],
                "time_jump": [{"initial_step_time_days": 5.0}, {"initial_step_time_days": 10.0}],
                "die": {"num_dies": 2},
            },
        }
        cls.gp_res = run_gp_flux_pipeline(cls.df_meta, cls.gp_cfg)

    def test_build_gp_flux_dataset(self) -> None:
        """Verify dataset extraction, absolute elapsed days, and normalization."""
        cfg = get_default_gp_flux_config()
        cfg["reference_date"] = "2026-01-01"
        ds = build_gp_flux_dataset(self.df_meta, "J4", cfg)
        self.assertEqual(ds["tool"], "J4")
        self.assertGreater(len(ds["train_x"]), 0)
        self.assertEqual(ds["train_x"].shape[1], 2)
        self.assertTrue((ds["train_x"][:, 0] >= 0.0).all())
        self.assertAlmostEqual(float(ds["train_y"].mean()), 0.0, places=4)
        self.assertAlmostEqual(float(ds["train_y"].std(unbiased=False)), 1.0, places=4)

    def test_unpaired_session_routing(self) -> None:
        """Verify unpaired sessions (split='none') route to unpaired_split."""
        meta_with_none = self.df_meta.copy()
        first_m = meta_with_none["measurement_id"].iloc[0]
        meta_with_none.loc[meta_with_none["measurement_id"] == first_m, "split"] = "none"
        ds = build_gp_flux_dataset(meta_with_none, "J4", {"unpaired_split": "train"})
        unpaired_rows = ds["die_df"][ds["die_df"]["measurement_id"] == first_m]
        self.assertTrue((unpaired_rows["split"] == "train").all())

    def test_cached_pipeline_outputs_bounds_and_decomposition(self) -> None:
        """Verify shared GP result models, bounds, metrics, and kernel sum parity."""
        gp_res = self.gp_res
        self.assertIsInstance(gp_res, GPFluxResult)
        self.assertIn(("J4", "TiAlC", "RCP_NMG_A"), gp_res.models)
        self.assertIn(("J5", "TiAlC", "RCP_NMG_A"), gp_res.models)
        expected_cols = [
            "tool", "material", "recipe", "die",
            "mae_train", "mape_train_percentage",
            "mae_val", "mape_val_percentage",
            "mae_test", "mape_test_percentage",
        ]
        self.assertEqual(list(gp_res.df_metrics.columns), expected_cols)
        self.assertTrue((gp_res.df_metrics["die"] == "All").any())

        key = ("J4", "TiAlC", "RCP_NMG_A")
        model, likelihood = gp_res.models[key]
        ds = gp_res.datasets[key]
        self.assertIsInstance(model, DieFluxExactGPModel)
        pred_mean, pred_lower, pred_upper = predict_gp_die_flux(
            model, likelihood, ds["train_x"][:5], ds["scaler"]
        )
        self.assertTrue((pred_lower <= pred_mean + 1e-4).all())
        self.assertTrue((pred_mean <= pred_upper + 1e-4).all())
        self.assertTrue((pred_mean > 0.0).all())

        # Kernel contribution reconstruction matches exact posterior mean.
        contrib_data = compute_gp_kernel_contributions(gp_res, plot_die=0)
        for tool_key, dataset in gp_res.datasets.items():
            entry = contrib_data[tool_key]
            assert entry is not None
            times = entry["times"]
            inputs = torch.tensor(np.column_stack([times, np.zeros_like(times)]), dtype=torch.float32)
            m_k, lik_k = gp_res.models[tool_key]
            expected, _, _ = predict_gp_die_flux(m_k, lik_k, inputs, dataset["scaler"])
            np.testing.assert_allclose(entry["total"], expected, rtol=1e-4, atol=1e-2)

    def test_gp_plot_data_cache_and_precomputation_gating(self) -> None:
        """Verify plot_data cache keys, gating, and die-1 precomputation."""
        self.assertIn(0, self.gp_res.plot_data)
        self.assertIn("timeline", self.gp_res.plot_data[0])
        self.assertIn("kernel_contributions", self.gp_res.plot_data[0])

        die1_data = precompute_gp_plot_data(
            self.gp_res.models,
            self.gp_res.datasets,
            {**self.gp_res.config, "plot": {"plot_die": 1}},
            self.gp_res.df_metrics,
        )
        self.assertIn(1, die1_data)
        self.assertIn("timeline", replace(self.gp_res, plot_data={**self.gp_res.plot_data, **die1_data}).plot_data[1])

        gp_none = run_gp_flux_pipeline(
            self.df_meta,
            {"training": {"num_iterations": 2, "learning_rate": 0.05}},
            precompute_timeline=False,
            precompute_kernel_contributions=False,
        )
        self.assertEqual(gp_none.plot_data, {})

    def test_tool_ordering_robustness_and_fail_early(self) -> None:
        """Verify inverted tool ordering and fail-early kernel/tool errors."""
        inverted_meta = self.df_meta.sort_values(by="tool", ascending=False)
        gp_inv = run_gp_flux_pipeline(
            inverted_meta,
            {"training": {"num_iterations": 2, "learning_rate": 0.05}},
            precompute_timeline=False,
            precompute_kernel_contributions=False,
        )
        self.assertIn(("J4", "TiAlC", "RCP_NMG_A"), gp_inv.models)
        self.assertIn(("J5", "TiAlC", "RCP_NMG_A"), gp_inv.models)

        with self.assertRaisesRegex(ValueError, "time_continuous kernel type"):
            build_composite_kernel({"time_continuous": [{"type": "invalid_kern"}]})
        with self.assertRaisesRegex(ValueError, "die kernel type"):
            build_composite_kernel({"die": {"type": "invalid_die"}})
        single_tool_meta = self.df_meta[self.df_meta["tool"] == "J4"].drop(
            columns=["target_tool"], errors="ignore"
        )
        with self.assertRaisesRegex(ValueError, "explicit 'source_tool'"):
            run_gp_flux_pipeline(single_tool_meta, {})

    def test_multi_material_recipe_separate_gp_models(self) -> None:
        """Verify separate GP models are trained per (tool, material, recipe)."""
        gen_cfg = {
            "materials": {"TiAlC": {"regions": ["Ti2p", "O1s"]}, "HfO2": {"regions": ["Hf4f", "O1s"]}},
            "recipes": {
                "RCP_A": {"Ti2p": (452.0, 470.0), "O1s": (526.0, 536.0)},
                "RCP_B": {"Hf4f": (13.0, 23.0), "O1s": (526.0, 536.0)},
            },
            "material_recipes": {
                "TiAlC": {"RCP_A": {"J4": 2, "J5": 2}},
                "HfO2": {"RCP_B": {"J4": 2, "J5": 2}},
            },
            "n_die": 2,
            "n_points": 24,
            "interval_hours_range": (2.0, 5.0),
            "seed": 7,
        }
        raw_bundle = generate_pseudo_measurements(gen_cfg)
        meta = calculate_flux_and_intensity(
            raw_bundle.ary_intensity, raw_bundle.ary_energy, raw_bundle.df_meta
        )
        sb = pair_source_target_spectra(
            SpectralDataBundle(raw_bundle.ary_intensity, raw_bundle.ary_energy, meta),
            {"source_tool": "J4", "target_tool": "J5", "material": "all"},
        )
        split_res = split_measurement_sessions(sb, {"source_tool": "J4", "target_tool": "J5", "seed": 7})
        gp_res = run_gp_flux_pipeline(
            split_res.bundle.df_meta,
            {"training": {"num_iterations": 3, "learning_rate": 0.05}},
            precompute_timeline=False,
            precompute_kernel_contributions=False,
        )
        self.assertEqual(len(gp_res.models), 4)
        self.assertIn(("J4", "TiAlC", "RCP_A"), gp_res.models)
        self.assertIn(("J5", "HfO2", "RCP_B"), gp_res.models)
        self.assertEqual(set(gp_res.df_metrics["material"].unique()), {"TiAlC", "HfO2"})

    def test_convergence_early_stopping_and_thread_restore(self) -> None:
        """Verify GP early stopping, tol=0 override, and thread restore."""
        ds = build_gp_flux_dataset(self.df_meta, "J4", {})
        orig_threads = torch.get_num_threads()
        orig_fwd = gpytorch.mlls.ExactMarginalLogLikelihood.forward

        def _count_iters(cfg: dict[str, Any]) -> tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
            calls = [0]

            def _wrapped(mll_self: Any, *args: Any, **kwargs: Any) -> Any:
                calls[0] += 1
                return orig_fwd(mll_self, *args, **kwargs)

            torch.manual_seed(42)
            with patch.object(gpytorch.mlls.ExactMarginalLogLikelihood, "forward", _wrapped):
                model, likelihood = train_gp_die_flux_model(ds["train_x"], ds["train_y"], cfg)
            self.assertEqual(torch.get_num_threads(), orig_threads)
            return calls[0], predict_gp_die_flux(model, likelihood, ds["train_x"][:5], ds["scaler"])

        early_iters, _ = _count_iters(
            {
                "training": {
                    "num_iterations": 15,
                    "learning_rate": 0.05,
                    "convergence_tolerance": 1.0,
                    "convergence_patience": 2,
                }
            }
        )
        self.assertLess(early_iters, 15)

        full_iters, full_preds = _count_iters(
            {"training": {"num_iterations": 15, "learning_rate": 0.05, "convergence_tolerance": 0.0}}
        )
        self.assertEqual(full_iters, 15)

        default_iters, default_preds = _count_iters(
            {
                "training": {
                    "num_iterations": 15,
                    "learning_rate": 0.05,
                    "convergence_tolerance": 1e-4,
                    "convergence_patience": 4,
                }
            }
        )
        self.assertLessEqual(default_iters, 15)
        np.testing.assert_allclose(default_preds[0], full_preds[0], rtol=0.05, atol=1e-2)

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

        with self.assertRaisesRegex(ValueError, "convergence_tolerance"):
            train_gp_die_flux_model(ds["train_x"], ds["train_y"], {"training": {"convergence_tolerance": -1e-4}})
        with self.assertRaisesRegex(ValueError, "convergence_patience"):
            train_gp_die_flux_model(ds["train_x"], ds["train_y"], {"training": {"convergence_patience": 0}})


if __name__ == "__main__":
    unittest.main()
