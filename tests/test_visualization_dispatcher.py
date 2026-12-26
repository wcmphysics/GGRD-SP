"""Unit tests for the visualization dispatcher module."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from dataclasses import replace

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import (
    DenoiseComparisonResult,
    FourierComparisonData,
    GPFluxResult,
    GPHyperparameterConvergenceResult,
    SavgolComparisonData,
    SecondStageResult,
    ShirleyBackgroundPlotData,
    TrainingResult,
    VisualizationInputs,
    WaveletComparisonData,
)
from utility.evaluation import match_prediction_source_target_indices
from visualization.dispatcher import (
    DEFAULT_PLOT_TOGGLES,
    dispatch_visualizations,
)


class TestVisualizationDispatcher(unittest.TestCase):
    """Test suite verifying selective rendering and toggles in dispatcher."""

    def setUp(self) -> None:
        """Create minimal synthetic pipeline artifacts."""
        n_pts = 20
        self.ary_intensity = np.ones((4, n_pts), dtype=np.float32)
        self.ary_energy = np.tile(
            np.linspace(100.0, 120.0, n_pts, dtype=np.float32), (4, 1)
        )
        self.df_meta = pd.DataFrame(
            [
                {
                    "spectrum_index": i,
                    "measurement_id": f"M_{i}",
                    "tool": "J4" if i < 2 else "J5",
                    "target_tool": "J5" if i < 2 else "J4",
                    "time": f"2026-01-01 0{i}:00:00",
                    "die": 0,
                    "region": "Al2p",
                    "split": "train",
                }
                for i in range(4)
            ]
        )
        self.bundle_orig = SpectralDataBundle(
            self.ary_intensity, self.ary_energy, self.df_meta
        )
        self.pipeline_data = VisualizationInputs(
            data_original=self.bundle_orig,
            data_predicted=self.bundle_orig,
            training_results=TrainingResult(
                models={},
                val_evaluation={},
                histories={"Al2p": {"train_loss": [1.0], "val_loss": [0.9]}},
                bayesian_opt_results={},
                unified=False,
                model_type="resnet",
            ),
            df_atomic_percentage_samples=pd.DataFrame({"Al": [50.0], "O": [50.0]}),
        )

    def _make_paired_split_data(
        self, splits: tuple[str, ...] = ("train", "val", "test")
    ) -> tuple[SpectralDataBundle, SpectralDataBundle]:
        """Build minimal paired original/predicted bundles for given splits."""
        n_rows = len(splits)
        n_pts = 20
        ary_i = np.ones((n_rows, n_pts), dtype=np.float32)
        ary_e = np.tile(np.linspace(100.0, 120.0, n_pts, dtype=np.float32), (n_rows, 1))
        df_orig = pd.DataFrame(
            [
                {
                    "spectrum_index": idx,
                    "measurement_id": f"M_{split}",
                    "tool": "J4",
                    "target_tool": "J5",
                    "time": f"2026-01-01 0{idx}:00:00",
                    "die": 0,
                    "region": "Al2p",
                    "split": split,
                }
                for idx, split in enumerate(splits)
            ]
        )
        df_pred = pd.DataFrame(
            [
                {
                    "spectrum_index": idx,
                    "source_measurement_id": f"M_{split}",
                    "tool": "J5",
                    "die": 0,
                    "region": "Al2p",
                    "split": split,
                }
                for idx, split in enumerate(splits)
            ]
        )
        return (
            SpectralDataBundle(ary_i, ary_e, df_orig),
            SpectralDataBundle(ary_i, ary_e, df_pred),
        )

    def test_show_plots_false_renders_nothing(self) -> None:
        """Verify show_plots=False returns empty list and skips rendering."""
        rendered = dispatch_visualizations(
            self.pipeline_data, config={"show_plots": False}
        )
        self.assertEqual(rendered, [])

    @patch("visualization.dispatcher.plot_pairing_timeline")
    @patch("visualization.dispatcher.plot_training_history")
    def test_selective_plot_enablement(
        self, mock_train_hist: unittest.mock.MagicMock, mock_pairing: unittest.mock.MagicMock
    ) -> None:
        """Verify enabling specific plots only dispatches the enabled ones."""
        cfg = {
            "show_plots": True,
            "plots": {
                "pairing_timeline": True,
                "training_history": False,
                "gp_die_flux_timeline": False,
                "spectral_noise_analysis": False,
                "gp_hyperparameter_convergence": False,
                "prediction_comparison": False,
                "regional_spectrum_distribution": False,
                "split_spectrum_distribution": False,
                "atomic_percentage_distributions": False,
                "atomic_percentage_mae": False,
                "sliding_window_slices": False,
            },
        }
        rendered = dispatch_visualizations(self.pipeline_data, config=cfg)
        self.assertIn("pairing_timeline", rendered)
        self.assertNotIn("training_history", rendered)
        mock_pairing.assert_called_once()
        mock_train_hist.assert_not_called()

    def test_default_plot_toggles_structure(self) -> None:
        """Verify default plot toggles cover expected diagnostic figures."""
        expected_keys = [
            "pairing_timeline",
            "flux_and_averaged_intensity",
            "max_intensity",
            "normalized_max_intensity",
            "tool_comparison",
            "shirley_background",
            "spectral_noise_analysis",
            "gp_hyperparameter_convergence",
            "training_history",
            "prediction_comparison",
            "regional_spectrum_distribution",
            "split_spectrum_distribution",
            "atomic_percentage_distributions",
            "atomic_percentage_mae",
            "sliding_window_slices",
            "denoise_spectrum_comparison",
            "denoise_atomic_percentage_mae",
        ]
        for k in expected_keys:
            self.assertIn(k, DEFAULT_PLOT_TOGGLES)

    @patch("visualization.dispatcher.plot_denoise_atomic_percentage_mae")
    @patch("visualization.dispatcher.plot_denoise_spectrum_comparison")
    def test_denoise_plots_dispatched(
        self,
        mock_denoise_spec: unittest.mock.MagicMock,
        mock_denoise_at: unittest.mock.MagicMock,
    ) -> None:
        """Verify denoise comparison plots dispatch when toggles active."""
        data = replace(
            self.pipeline_data,
            denoise_intensity_pair=(self.ary_intensity, self.ary_intensity),
            df_denoise_atomic_samples=pd.DataFrame(
                {"region": ["Al2p"], "abs_diff_atomic_percentage": [0.1]}
            ),
        )
        cfg = {
            "show_plots": True,
            "plots": {
                k: k
                in (
                    "denoise_spectrum_comparison",
                    "denoise_atomic_percentage_mae",
                )
                for k in DEFAULT_PLOT_TOGGLES
            },
        }
        rendered = dispatch_visualizations(data, config=cfg)
        self.assertIn("denoise_spectrum_comparison", rendered)
        self.assertIn("denoise_atomic_percentage_mae", rendered)
        mock_denoise_spec.assert_called_once()
        mock_denoise_at.assert_called_once()

    @patch("visualization.dispatcher.plot_gp_die_flux_timeline")
    def test_gp_die_flux_timeline_dispatched(
        self,
        mock_gp_timeline: unittest.mock.MagicMock,
    ) -> None:
        """Verify gp_die_flux_timeline dispatches plot_gp_die_flux_timeline."""
        gp_result = GPFluxResult(
            models={},
            datasets={},
            config={},
            plot_data={},
            df_metrics=pd.DataFrame(),
        )
        gp_flux_cfg = {"plots": {"gp_die_flux_timeline": True}}
        data = replace(self.pipeline_data, gp_result=gp_result)
        cfg = {
            "show_plots": True,
            "gp_flux_config": gp_flux_cfg,
            "plots": {
                k: k == "gp_die_flux_timeline"
                for k in DEFAULT_PLOT_TOGGLES
            },
        }
        rendered = dispatch_visualizations(data, config=cfg)
        self.assertIn("gp_die_flux_timeline", rendered)
        mock_gp_timeline.assert_called_once_with(
            gp_result,
            {**gp_flux_cfg, "save_path": "output/gp_die_flux_timeline.png"},
        )

    @patch("visualization.dispatcher.plot_denoise_comparison")
    @patch("visualization.dispatcher.plot_gp_hyperparameter_convergence")
    @patch("visualization.dispatcher.plot_spectral_noise_analysis")
    @patch("visualization.dispatcher.plot_shirley_background")
    def test_single_sample_plots_pick_valid_split_measurement(
        self,
        mock_shirley,
        mock_noise,
        mock_gp_conv,
        mock_denoise_comp,
    ) -> None:
        """Verify single-sample plots select valid split measurement IDs."""
        df_meta = pd.DataFrame(
            [
                {
                    "measurement_id": "M_UNPAIRED",
                    "die": 0,
                    "region": "Hf4f",
                    "split": "none",
                    "spectrum_index": 0,
                    "noise_analysis_index": 0,
                },
                {
                    "measurement_id": "M_VAL",
                    "die": 0,
                    "region": "Hf4f",
                    "split": "val",
                    "spectrum_index": 1,
                    "noise_analysis_index": 1,
                },
            ]
        )
        ary = np.ones((2, 10))
        dummy_conv = GPHyperparameterConvergenceResult(
            measurement_id="M_VAL",
            die=0,
            regions=("Hf4f",),
            traces={"Hf4f": {"loss": [1.0], "noise_sigma": [0.1], "lengthscale": [1.0]}},
            num_iterations=1,
        )
        dummy_comp = DenoiseComparisonResult(
            selector={"measurement_id": "M_VAL", "die": 0, "region": "Hf4f"},
            fourier=FourierComparisonData(
                selector={"measurement_id": "M_VAL", "die": 0, "region": "Hf4f"},
                energy=np.linspace(13, 23, 10),
                raw=np.ones(10),
                physical_frequencies=np.linspace(0, 1, 10),
                dct_magnitude=np.ones(10),
                entries=(),
            ),
            savgol=SavgolComparisonData(
                energy=np.linspace(13, 23, 10),
                raw=np.ones(10),
                center_index=5,
                window_energy=np.linspace(13, 23, 5),
                window_raw=np.ones(5),
                entries=(),
            ),
            wavelet=WaveletComparisonData(
                energy=np.linspace(13, 23, 10),
                raw=np.ones(10),
                entries=(),
            ),
        )
        dummy_shirley = ShirleyBackgroundPlotData(
            measurement_id="M_VAL", die=0, panels=()
        )
        data = VisualizationInputs(
            data_original=SpectralDataBundle(
                ary, np.tile(np.linspace(13, 23, 10), (2, 1)), df_meta
            ),
            noise_analysis=(ary, ary * 0.1),
            gp_hyperparameter_convergence=dummy_conv,
            denoise_comparison=dummy_comp,
            shirley_background_plot=dummy_shirley,
        )
        enabled = {
            "shirley_background",
            "spectral_noise_analysis",
            "gp_hyperparameter_convergence",
            "denoise_comparison",
        }
        cfg = {
            "show_plots": True,
            "die": 0,
            "plots": {k: k in enabled for k in DEFAULT_PLOT_TOGGLES},
            "noise_plot_config": {"example": {"region": "Hf4f"}},
        }
        rendered = dispatch_visualizations(data, config=cfg)
        self.assertEqual(set(rendered), enabled)
        self.assertIs(mock_shirley.call_args.args[0], dummy_shirley)
        self.assertIs(mock_gp_conv.call_args.args[0], dummy_conv)
        self.assertEqual(
            mock_noise.call_args.args[1]["example"]["measurement_id"],
            "M_VAL",
        )
        self.assertIs(mock_denoise_comp.call_args.args[0], dummy_comp)

        # Missing precomputed contracts must skip cleanly without rendering.
        mock_shirley.reset_mock()
        mock_gp_conv.reset_mock()
        mock_denoise_comp.reset_mock()
        data_none = replace(
            data,
            shirley_background_plot=None,
            gp_hyperparameter_convergence=None,
            denoise_comparison=None,
        )
        rendered_none = dispatch_visualizations(data_none, config=cfg)
        self.assertEqual(
            set(rendered_none),
            {"spectral_noise_analysis"},
        )
        mock_shirley.assert_not_called()
        mock_gp_conv.assert_not_called()
        mock_denoise_comp.assert_not_called()

    @patch("visualization.dispatcher.plot_prediction_comparison")
    def test_prediction_comparison_dispatches_all_splits_to_output(
        self, mock_pred_comp: unittest.mock.MagicMock
    ) -> None:
        """Verify prediction_comparison saves train, val, and test plots."""
        data_orig, data_pred = self._make_paired_split_data(("train", "val", "test"))
        data = replace(
            self.pipeline_data,
            data_original=data_orig,
            data_predicted=data_pred,
            matched_prediction_indices=match_prediction_source_target_indices(
                data_orig.df_meta, data_pred.df_meta
            ),
        )
        cfg = {
            "show_plots": True,
            "die": 0,
            "plots": {
                k: (k == "prediction_comparison") for k in DEFAULT_PLOT_TOGGLES
            },
        }
        rendered = dispatch_visualizations(data, config=cfg)
        self.assertEqual(rendered, ["prediction_comparison"])
        self.assertEqual(mock_pred_comp.call_count, 3)
        calls = [c.kwargs["config"] for c in mock_pred_comp.call_args_list]
        self.assertEqual([c["split"] for c in calls], ["train", "val", "test"])
        self.assertEqual(
            [c["save_path"] for c in calls],
            [
                "output/prediction_comparison_train.png",
                "output/prediction_comparison_val.png",
                "output/prediction_comparison_test.png",
            ],
        )
        self.assertFalse(any(c["use_original_intensity"] for c in calls))

    @patch("visualization.dispatcher.plot_prediction_comparison")
    def test_prediction_comparison_skips_missing_splits(
        self, mock_pred_comp: unittest.mock.MagicMock
    ) -> None:
        """Verify prediction_comparison skips splits without paired sessions."""
        data_orig, data_pred = self._make_paired_split_data(("train",))
        data = replace(
            self.pipeline_data,
            data_original=data_orig,
            data_predicted=data_pred,
            matched_prediction_indices=match_prediction_source_target_indices(
                data_orig.df_meta, data_pred.df_meta
            ),
        )
        cfg = {
            "show_plots": True,
            "die": 0,
            "plots": {
                k: (k == "prediction_comparison") for k in DEFAULT_PLOT_TOGGLES
            },
        }
        rendered = dispatch_visualizations(data, config=cfg)
        self.assertEqual(rendered, ["prediction_comparison"])
        self.assertEqual(mock_pred_comp.call_count, 1)
        self.assertEqual(mock_pred_comp.call_args.kwargs["config"]["split"], "train")

    @patch("visualization.dispatcher.plot_prediction_comparison")
    def test_prediction_comparison_forwards_use_original_intensity(
        self, mock_pred_comp: unittest.mock.MagicMock
    ) -> None:
        """Verify prediction_comparison forwards use_original_intensity flag."""
        data_orig, data_pred = self._make_paired_split_data(("train", "val", "test"))
        data = replace(
            self.pipeline_data,
            data_original=data_orig,
            data_predicted=data_pred,
            matched_prediction_indices=match_prediction_source_target_indices(
                data_orig.df_meta, data_pred.df_meta
            ),
        )
        cfg = {
            "show_plots": True,
            "die": 0,
            "plots": {
                k: (k == "prediction_comparison") for k in DEFAULT_PLOT_TOGGLES
            },
            "prediction_comparison": {"use_original_intensity": True},
        }
        dispatch_visualizations(data, config=cfg)
        calls = [c.kwargs["config"] for c in mock_pred_comp.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(c["use_original_intensity"] for c in calls))

    def test_plot_prediction_comparison_use_original_intensity(self) -> None:
        """Verify plot_prediction_comparison rescales curves when enabled."""
        import matplotlib.pyplot as plt

        from visualization.plot_prediction_comparison import plot_prediction_comparison

        ary_e = np.tile(np.linspace(100.0, 110.0, 5), (3, 1))
        ary_i_orig = np.array(
            [
                [1.0, 2.0, 3.0, 2.0, 1.0],
                [0.5, 1.0, 1.5, 1.0, 0.5],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        ary_i_pred = np.array([[0.6, 1.1, 1.6, 1.1, 0.6]], dtype=np.float64)
        df_orig = pd.DataFrame(
            [
                {
                    "measurement_id": "M1",
                    "target_measurement_id": "M2",
                    "tool": "K4",
                    "target_tool": "J5",
                    "die": 0,
                    "region": "Ti2p",
                    "split": "test",
                    "spectrum_index": 0,
                    "normalization_scale": 10.0,
                    "intensity_standardization_rms": 1.0,
                },
                {
                    "measurement_id": "M2",
                    "target_measurement_id": None,
                    "tool": "J5",
                    "target_tool": None,
                    "die": 0,
                    "region": "Ti2p",
                    "split": "test",
                    "spectrum_index": 1,
                    "normalization_scale": 20.0,
                    "intensity_standardization_rms": 1.0,
                },
            ]
        )
        df_pred = pd.DataFrame(
            [
                {
                    "source_measurement_id": "M1",
                    "die": 0,
                    "region": "Ti2p",
                    "split": "test",
                    "spectrum_index": 0,
                    "intensity_standardization_rms": 2.0,
                }
            ]
        )
        orig_bundle = SpectralDataBundle(ary_i_orig[:2], ary_e[:2], df_orig)
        pred_bundle = SpectralDataBundle(ary_i_pred, ary_e[:1], df_pred)
        with self.assertRaises(TypeError):
            plot_prediction_comparison(
                (ary_i_orig[:2], ary_e[:2], df_orig),
                (ary_i_pred, ary_e[:1], df_pred),
                config={"measurement_id": "M1", "die": 0, "region": "Ti2p"},
            )
        matched = match_prediction_source_target_indices(
            orig_bundle.df_meta, pred_bundle.df_meta
        )
        with self.assertRaisesRegex(ValueError, "matched_indices"):
            plot_prediction_comparison(
                orig_bundle,
                pred_bundle,
                config={"measurement_id": "M1", "die": 0, "region": "Ti2p"},
            )
        fig, axes = plot_prediction_comparison(
            orig_bundle,
            pred_bundle,
            config={
                "measurement_id": "M1",
                "die": 0,
                "region": "Ti2p",
                "matched_indices": matched,
                "show_residual": False,
                "use_original_intensity": True,
            },
        )
        primary_ax = np.asarray(axes).ravel()[0]
        lines = primary_ax.get_lines()
        np.testing.assert_allclose(lines[0].get_ydata(), ary_i_orig[0] * 10.0)
        np.testing.assert_allclose(lines[1].get_ydata(), ary_i_orig[1] * 20.0)
        np.testing.assert_allclose(lines[2].get_ydata(), ary_i_pred[0] * 20.0)
        plt.close(fig)

    @patch("visualization.dispatcher.plot_atomic_percentage_mae")
    @patch("visualization.dispatcher.plot_atomic_percentage_distributions")
    @patch("visualization.dispatcher.plot_regional_spectrum_distribution")
    @patch("visualization.dispatcher.plot_prediction_comparison")
    @patch("visualization.dispatcher.plot_training_history")
    def test_second_stage_plots_rendered_alongside_first_stage(
        self,
        mock_train_hist: unittest.mock.MagicMock,
        mock_pred_cmp: unittest.mock.MagicMock,
        mock_reg_dist: unittest.mock.MagicMock,
        mock_atom_dist: unittest.mock.MagicMock,
        mock_atom_mae: unittest.mock.MagicMock,
    ) -> None:
        """Both 1st-model and 2nd-model evaluation/quantification plots render."""
        data_orig_1st, data_pred_1st = self._make_paired_split_data(
            ("train", "val", "test")
        )
        data_orig_2nd, data_pred_2nd = self._make_paired_split_data(
            ("train", "val", "test")
        )
        splits_1st = {"train": ["M_train"], "val": ["M_val"], "test": ["M_test"]}
        splits_2nd = {"train": ["M_train"], "val": ["M_val"], "test": ["M_test"]}
        pipeline_data = replace(
            self.pipeline_data,
            data_original=data_orig_1st,
            data_predicted=data_pred_1st,
            data_original_2nd=data_orig_2nd,
            data_predicted_2nd=data_pred_2nd,
            matched_prediction_indices=match_prediction_source_target_indices(
                data_orig_1st.df_meta, data_pred_1st.df_meta
            ),
            matched_prediction_indices_2nd=match_prediction_source_target_indices(
                data_orig_2nd.df_meta, data_pred_2nd.df_meta
            ),
            training_results_2nd=SecondStageResult(
                models={},
                histories={"Al2p": {"train_loss": [0.5], "val_loss": [0.4]}},
                best_val_losses={"Al2p": 0.4},
            ),
            df_atomic_percentage_samples_2nd=pd.DataFrame(
                {"Al": [50.0], "O": [50.0]}
            ),
        )
        cfg = {
            "show_plots": True,
            "output_directory": "out_test",
            "session_splits": splits_1st,
            "session_splits_2nd": splits_2nd,
            "plots": {
                k: k
                in {
                    "training_history",
                    "prediction_comparison",
                    "regional_spectrum_distribution",
                    "atomic_percentage_distributions",
                    "atomic_percentage_mae",
                }
                for k in DEFAULT_PLOT_TOGGLES
            },
        }
        rendered = dispatch_visualizations(pipeline_data, config=cfg)

        for base_key in (
            "training_history",
            "prediction_comparison",
            "regional_spectrum_distribution",
            "atomic_percentage_distributions",
            "atomic_percentage_mae",
        ):
            self.assertIn(base_key, rendered)
            self.assertIn(f"{base_key}_2nd_model", rendered)

        self.assertEqual(mock_train_hist.call_count, 2)
        self.assertEqual(mock_reg_dist.call_count, 2)
        self.assertEqual(mock_atom_dist.call_count, 2)
        self.assertEqual(mock_atom_mae.call_count, 2)
        self.assertEqual(mock_pred_cmp.call_count, 6)  # 3 splits x 2 models
        first_stage_calls = mock_pred_cmp.call_args_list[:3]
        second_stage_calls = mock_pred_cmp.call_args_list[3:]
        for call in first_stage_calls:
            self.assertIs(call.args[0], data_orig_1st)
            self.assertEqual(call.kwargs["config"]["session_splits"], splits_1st)
        for call in second_stage_calls:
            self.assertIs(call.args[0], data_orig_2nd)
            self.assertEqual(call.kwargs["config"]["session_splits"], splits_2nd)

    @patch("visualization.dispatcher.plot_atomic_percentage_mae")
    @patch("visualization.dispatcher.plot_atomic_percentage_distributions")
    def test_atomic_percentage_splits_forwarded(
        self,
        mock_atom_dist: unittest.mock.MagicMock,
        mock_atom_mae: unittest.mock.MagicMock,
    ) -> None:
        """Verify atomic_percentage.splits filters both 1st and 2nd models."""
        data = replace(
            self.pipeline_data,
            df_atomic_percentage_samples_2nd=pd.DataFrame(
                {"Al": [50.0], "O": [50.0]}
            ),
        )
        cfg = {
            "show_plots": True,
            "output_directory": "out_test",
            "atomic_percentage": {"splits": ["train", "test"]},
            "plots": {
                k: k in {"atomic_percentage_distributions", "atomic_percentage_mae"}
                for k in DEFAULT_PLOT_TOGGLES
            },
        }
        dispatch_visualizations(data, config=cfg)
        self.assertEqual(mock_atom_dist.call_count, 2)
        self.assertEqual(mock_atom_mae.call_count, 2)
        for call in mock_atom_dist.call_args_list + mock_atom_mae.call_args_list:
            self.assertEqual(call.kwargs["plot_config"]["splits"], ["train", "test"])

        mock_atom_dist.reset_mock()
        mock_atom_mae.reset_mock()
        dispatch_visualizations(
            data, config={**cfg, "atomic_percentage": {"splits": None}}
        )
        for call in mock_atom_dist.call_args_list + mock_atom_mae.call_args_list:
            self.assertNotIn("splits", call.kwargs["plot_config"])

    def test_denoise_plots_save_exactly_once(self) -> None:
        """Verify denoise comparison and MAE plots call savefig only once."""
        import tempfile
        from pathlib import Path

        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        from visualization.plot_noise_analysis import (
            plot_denoise_atomic_percentage_mae,
            plot_denoise_spectrum_comparison,
        )

        energy = np.array([[70.0, 71.0, 72.0], [452.0, 453.0, 454.0]])
        raw = np.array([[10.0, 12.0, 11.0], [20.0, 25.0, 22.0]])
        den = raw * 0.99
        meta = pd.DataFrame(
            {
                "spectrum_index": [0, 1],
                "measurement_id": ["M1", "M1"],
                "die": [0, 0],
                "region": ["Al2p", "Ti2p"],
                "split": ["train", "train"],
            }
        )
        df_mae = pd.DataFrame(
            {
                "region": ["Al2p", "Al2p", "Ti2p", "Ti2p"],
                "abs_diff_atomic_percentage": [0.1, 0.2, 0.15, 0.25],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            cmp_path = str(Path(tmp) / "cmp.png")
            mae_path = str(Path(tmp) / "mae.png")
            with patch.object(Figure, "savefig") as mock_save:
                plot_denoise_spectrum_comparison(
                    (raw, den),
                    energy,
                    meta,
                    {"die": 0, "measurement_id": "M1", "save_path": cmp_path},
                )
                self.assertEqual(mock_save.call_count, 1)
                mock_save.reset_mock()
                plot_denoise_atomic_percentage_mae(
                    df_mae, {"save_path": mae_path}
                )
                self.assertEqual(mock_save.call_count, 1)
        plt.close("all")

    def test_plot_pairing_timeline_missing_material_no_matching_tools(self) -> None:
        """Raise ValueError when material is absent and no tools match."""
        from visualization.plot_pairing import plot_pairing_timeline

        df_meta = pd.DataFrame(
            {
                "tool": ["OTHER"],
                "measurement_id": ["M1"],
                "time": ["2026-01-01 00:00:00"],
            }
        )
        with self.assertRaises(ValueError):
            plot_pairing_timeline(
                df_meta, {"source_tool": "J4", "target_tool": "J5"}
            )

    def test_per_plot_save_only_closes_only_save_only_figures(self) -> None:
        """Per-plot 'save_only' closes its figures while True keeps them."""
        import tempfile
        from pathlib import Path

        import matplotlib.pyplot as plt

        from visualization.registry import PLOT_REGISTRY, PlotSpec, register_plot

        plt.close("all")
        created: dict[str, int] = {}

        def _render_kept(_data, ctx):
            fig = plt.figure()
            created["kept"] = fig.number
            fig.savefig(Path(ctx.output_dir) / "kept.png")
            return ["_test_kept"]

        def _render_saved(_data, ctx):
            fig = plt.figure()
            created["saved"] = fig.number
            fig.savefig(Path(ctx.output_dir) / "saved.png")
            return ["_test_saved"]

        specs = (
            PlotSpec(name="_test_kept", render_fn=_render_kept, order=900),
            PlotSpec(name="_test_saved", render_fn=_render_saved, order=901),
        )
        try:
            for spec in specs:
                register_plot(spec)
            with tempfile.TemporaryDirectory() as tmp:
                cfg = {
                    "show_plots": True,
                    "output_directory": tmp,
                    "plots": {
                        **{k: False for k in DEFAULT_PLOT_TOGGLES},
                        "_test_kept": True,
                        "_test_saved": "save_only",
                    },
                }
                rendered = dispatch_visualizations(self.pipeline_data, config=cfg)
                self.assertEqual(rendered, ["_test_kept", "_test_saved"])
                self.assertTrue((Path(tmp) / "kept.png").exists())
                self.assertTrue((Path(tmp) / "saved.png").exists())
                self.assertIn(created["kept"], plt.get_fignums())
                self.assertNotIn(created["saved"], plt.get_fignums())
        finally:
            for spec in specs:
                PLOT_REGISTRY.pop(spec.name, None)
            plt.close("all")

    def test_global_show_plots_save_only_closes_all_new_figures(self) -> None:
        """Global show_plots='save_only' saves active plots and closes figs."""
        import tempfile
        from pathlib import Path

        import matplotlib.pyplot as plt

        from visualization.registry import PLOT_REGISTRY, PlotSpec, register_plot

        plt.close("all")
        preexisting = plt.figure()

        def _render_tmp(_data, ctx):
            fig = plt.figure()
            fig.savefig(Path(ctx.output_dir) / "global_saved.png")
            return ["_test_global_saved"]

        spec = PlotSpec(
            name="_test_global_saved", render_fn=_render_tmp, order=902
        )
        try:
            register_plot(spec)
            with tempfile.TemporaryDirectory() as tmp:
                cfg = {
                    "show_plots": "save_only",
                    "output_directory": tmp,
                    "plots": {
                        **{k: False for k in DEFAULT_PLOT_TOGGLES},
                        "_test_global_saved": True,
                    },
                }
                rendered = dispatch_visualizations(self.pipeline_data, config=cfg)
                self.assertEqual(rendered, ["_test_global_saved"])
                self.assertTrue((Path(tmp) / "global_saved.png").exists())
                self.assertEqual(plt.get_fignums(), [preexisting.number])
        finally:
            PLOT_REGISTRY.pop(spec.name, None)
            plt.close("all")

    def test_invalid_plot_mode_and_unknown_toggle_raise_value_error(self) -> None:
        """Invalid modes and unknown toggle keys must fail fast."""
        with self.assertRaises(ValueError):
            dispatch_visualizations(
                self.pipeline_data, config={"show_plots": "invalid"}
            )
        with self.assertRaises(ValueError):
            dispatch_visualizations(
                self.pipeline_data,
                config={"show_plots": True, "plots": {"typo_plot": True}},
            )
        with self.assertRaises(ValueError):
            dispatch_visualizations(
                self.pipeline_data,
                config={
                    "show_plots": True,
                    "plots": {
                        **{k: False for k in DEFAULT_PLOT_TOGGLES},
                        "pairing_timeline": "invalid",
                    },
                },
            )

    def test_plot_toggles_single_source_parity(self) -> None:
        """DEFAULT_PLOT_TOGGLES, schema defaults, and base YAML must match."""
        from pathlib import Path

        import yaml

        from schemas.reporting import PlotTogglesConfig

        base_yaml = yaml.safe_load(
            Path("config/config.yaml").read_text(encoding="utf-8")
        )
        schema_defaults = PlotTogglesConfig().model_dump()
        self.assertEqual(DEFAULT_PLOT_TOGGLES, schema_defaults)
        self.assertEqual(
            schema_defaults, base_yaml["visualization"]["plots"]
        )

    def test_register_plot_dynamic_extension(self) -> None:
        """Caller-provided extra_specs integrate into dispatch ordering."""
        from visualization.registry import PlotSpec

        def _render_extra(_data, _ctx):
            return ["_extra_plot"]

        extra = (PlotSpec(name="_extra_plot", render_fn=_render_extra, order=1),)
        rendered = dispatch_visualizations(
            self.pipeline_data,
            config={
                "show_plots": True,
                "plots": {
                    **{k: False for k in DEFAULT_PLOT_TOGGLES},
                    "_extra_plot": True,
                },
            },
            extra_specs=extra,
        )
        self.assertEqual(rendered, ["_extra_plot"])

    def test_visualization_does_not_import_diagnostics(self) -> None:
        """Verify strict one-way DAG: visualization never imports diagnostics."""
        import ast
        from pathlib import Path

        offenders: list[str] = []
        for path in sorted(Path("visualization").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "diagnostics" or alias.name.startswith(
                            "diagnostics."
                        ):
                            offenders.append(f"{path}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "diagnostics" or mod.startswith("diagnostics."):
                        offenders.append(f"{path}:{node.lineno}")
        self.assertEqual(offenders, [])

    def test_save_only_closes_figures_on_plotter_exception(self) -> None:
        """Figures created before an exception are still closed on save_only."""
        import matplotlib.pyplot as plt

        from visualization.registry import PLOT_REGISTRY, PlotSpec, register_plot

        plt.close("all")
        created: dict[str, int] = {}

        def _render_fail(_data, _ctx):
            fig = plt.figure()
            created["fail"] = fig.number
            raise RuntimeError("boom")

        spec = PlotSpec(name="_test_fail", render_fn=_render_fail, order=905)
        try:
            register_plot(spec)
            with self.assertRaises(RuntimeError):
                dispatch_visualizations(
                    self.pipeline_data,
                    config={
                        "show_plots": "save_only",
                        "plots": {
                            **{k: False for k in DEFAULT_PLOT_TOGGLES},
                            "_test_fail": True,
                        },
                    },
                )
            self.assertNotIn(created["fail"], plt.get_fignums())
        finally:
            PLOT_REGISTRY.pop(spec.name, None)
            plt.close("all")

    def test_invalid_mode_on_unregistered_toggle_and_tab20_colors(self) -> None:
        """Unregistered toggle modes validate and tab20 uses discrete colors."""
        import matplotlib.pyplot as plt

        from visualization.common import build_category_color_map

        with self.assertRaises(ValueError):
            dispatch_visualizations(
                self.pipeline_data,
                config={
                    "show_plots": True,
                    "plots": {
                        **{k: False for k in DEFAULT_PLOT_TOGGLES},
                        "intensity_ratio_diagnostics": "invalid",
                    },
                },
            )
        labels = [f"C{i:02d}" for i in range(12)]
        cmap = plt.get_cmap("tab20")
        colors = build_category_color_map(labels, cmap_name="tab20")
        self.assertEqual(colors["C01"], cmap(1))
        self.assertEqual(colors["C11"], cmap(11))

    def test_strict_bundle_guards_on_plotters(self) -> None:
        """All migrated plotters and helpers reject wrong input types."""
        from denoise.comparison import select_comparison_spectrum
        from visualization.plot_denoise_comparison import plot_denoise_comparison
        from visualization.plot_fourier_comparison import (
            plot_fourier_comparison,
        )
        from visualization.plot_regional_distribution import (
            plot_regional_spectrum_distribution,
        )
        from visualization.plot_split_distribution import (
            plot_split_spectrum_distribution,
        )

        raw = (self.ary_intensity, self.ary_energy, self.df_meta)
        with self.assertRaises(TypeError):
            plot_regional_spectrum_distribution(raw, self.bundle_orig)
        with self.assertRaises(TypeError):
            plot_split_spectrum_distribution(raw)
        with self.assertRaises(TypeError):
            plot_denoise_comparison(raw, {"output_directory": "."})
        with self.assertRaises(TypeError):
            plot_fourier_comparison(raw, {"output_path": "."})
        with self.assertRaises(TypeError):
            select_comparison_spectrum(raw, {})


if __name__ == "__main__":
    unittest.main()
