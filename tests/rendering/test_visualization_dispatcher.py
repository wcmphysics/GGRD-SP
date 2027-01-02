"""Unit tests for the visualization dispatcher module."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from dataclasses import replace
from typing import Any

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
        self.ary_energy = np.tile(np.linspace(100.0, 120.0, n_pts, dtype=np.float32), (4, 1))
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
        self.bundle_orig = SpectralDataBundle(self.ary_intensity, self.ary_energy, self.df_meta)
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
        rendered = dispatch_visualizations(self.pipeline_data, config={"show_plots": False})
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
        """Verify plot toggles map includes core figures (parity checked by test_config_sync.py)."""
        self.assertIn("pairing_timeline", DEFAULT_PLOT_TOGGLES)
        self.assertIn("prediction_comparison", DEFAULT_PLOT_TOGGLES)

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
            df_denoise_atomic_samples=pd.DataFrame({"region": ["Al2p"], "abs_diff_atomic_percentage": [0.1]}),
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
            "plots": {k: k == "gp_die_flux_timeline" for k in DEFAULT_PLOT_TOGGLES},
        }
        rendered = dispatch_visualizations(data, config=cfg)
        self.assertIn("gp_die_flux_timeline", rendered)
        mock_gp_timeline.assert_called_once_with(gp_result, gp_flux_cfg)

    @patch("visualization.dispatcher.save_figure")
    @patch("visualization.dispatcher.build_denoise_comparison_figures")
    @patch("visualization.dispatcher.plot_gp_hyperparameter_convergence")
    @patch("visualization.dispatcher.plot_spectral_noise_analysis")
    @patch("visualization.dispatcher.plot_shirley_background")
    def test_single_sample_plots_pick_valid_split_measurement(
        self,
        mock_shirley: unittest.mock.MagicMock,
        mock_noise: unittest.mock.MagicMock,
        mock_gp_conv: unittest.mock.MagicMock,
        mock_denoise_comp: unittest.mock.MagicMock,
        _mock_save: unittest.mock.MagicMock,
    ) -> None:
        """Verify single-sample plots select valid split measurement IDs."""
        from schemas.protocols import NamedFigure

        mock_noise.return_value = {"noise_vs_time": object()}
        mock_denoise_comp.return_value = [
            NamedFigure(stem="fourier_comparison", figure=object(), rendered_name="denoise_comparison")
        ]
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
        dummy_shirley = ShirleyBackgroundPlotData(measurement_id="M_VAL", die=0, panels=())
        data = VisualizationInputs(
            data_original=SpectralDataBundle(ary, np.tile(np.linspace(13, 23, 10), (2, 1)), df_meta),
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

    @patch("visualization.dispatcher.save_figure")
    @patch("visualization.dispatcher.plot_prediction_comparison")
    def test_prediction_comparison_dispatches_all_splits_to_output(
        self, mock_pred_comp: unittest.mock.MagicMock, mock_save: unittest.mock.MagicMock
    ) -> None:
        """Verify prediction_comparison saves train, val, and test plots."""
        data_orig, data_pred = self._make_paired_split_data(("train", "val", "test"))
        data = replace(
            self.pipeline_data,
            data_original=data_orig,
            data_predicted=data_pred,
            matched_prediction_indices=match_prediction_source_target_indices(data_orig.df_meta, data_pred.df_meta),
        )
        cfg = {
            "show_plots": True,
            "die": 0,
            "plots": {k: (k == "prediction_comparison") for k in DEFAULT_PLOT_TOGGLES},
        }
        rendered = dispatch_visualizations(data, config=cfg)
        self.assertEqual(rendered, ["prediction_comparison"])
        self.assertEqual(mock_pred_comp.call_count, 3)
        calls = [c.kwargs["config"] for c in mock_pred_comp.call_args_list]
        self.assertEqual([c["split"] for c in calls], ["train", "val", "test"])
        self.assertTrue(all("save_path" not in c for c in calls))
        self.assertEqual(
            [c.args[1]["save_path"] for c in mock_save.call_args_list],
            [
                "output/prediction_comparison_train.png",
                "output/prediction_comparison_val.png",
                "output/prediction_comparison_test.png",
            ],
        )
        self.assertFalse(any(c["use_original_intensity"] for c in calls))

    @patch("visualization.dispatcher.plot_prediction_comparison")
    def test_prediction_comparison_skips_missing_splits(self, mock_pred_comp: unittest.mock.MagicMock) -> None:
        """Verify prediction_comparison skips splits without paired sessions."""
        data_orig, data_pred = self._make_paired_split_data(("train",))
        data = replace(
            self.pipeline_data,
            data_original=data_orig,
            data_predicted=data_pred,
            matched_prediction_indices=match_prediction_source_target_indices(data_orig.df_meta, data_pred.df_meta),
        )
        cfg = {
            "show_plots": True,
            "die": 0,
            "plots": {k: (k == "prediction_comparison") for k in DEFAULT_PLOT_TOGGLES},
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
            matched_prediction_indices=match_prediction_source_target_indices(data_orig.df_meta, data_pred.df_meta),
        )
        cfg = {
            "show_plots": True,
            "die": 0,
            "plots": {k: (k == "prediction_comparison") for k in DEFAULT_PLOT_TOGGLES},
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
        matched = match_prediction_source_target_indices(orig_bundle.df_meta, pred_bundle.df_meta)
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
        data_orig_1st, data_pred_1st = self._make_paired_split_data(("train", "val", "test"))
        data_orig_2nd, data_pred_2nd = self._make_paired_split_data(("train", "val", "test"))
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
            df_atomic_percentage_samples_2nd=pd.DataFrame({"Al": [50.0], "O": [50.0]}),
        )
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "show_plots": True,
                "output_directory": tmpdir,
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
        import tempfile

        data = replace(
            self.pipeline_data,
            df_atomic_percentage_samples_2nd=pd.DataFrame({"Al": [50.0], "O": [50.0]}),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "show_plots": True,
                "output_directory": tmpdir,
                "atomic_percentage": {"splits": ["train", "test"]},
                "plots": {
                    k: k in {"atomic_percentage_distributions", "atomic_percentage_mae"} for k in DEFAULT_PLOT_TOGGLES
                },
            }
            dispatch_visualizations(data, config=cfg)
            self.assertEqual(mock_atom_dist.call_count, 2)
            self.assertEqual(mock_atom_mae.call_count, 2)
            for call in mock_atom_dist.call_args_list + mock_atom_mae.call_args_list:
                self.assertEqual(call.kwargs["plot_config"]["splits"], ["train", "test"])

            mock_atom_dist.reset_mock()
            mock_atom_mae.reset_mock()
            dispatch_visualizations(data, config={**cfg, "atomic_percentage": {"splits": None}})
            for call in mock_atom_dist.call_args_list + mock_atom_mae.call_args_list:
                self.assertNotIn("splits", call.kwargs["plot_config"])

    def test_denoise_plot_builders_do_not_call_savefig_directly(self) -> None:
        """Verify denoise comparison and MAE renderers never call savefig directly."""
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
                self.assertEqual(mock_save.call_count, 0)
                plot_denoise_atomic_percentage_mae(df_mae, {"save_path": mae_path})
                self.assertEqual(mock_save.call_count, 0)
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
            plot_pairing_timeline(df_meta, {"source_tool": "J4", "target_tool": "J5"})

    def test_per_plot_save_only_closes_only_save_only_figures(self) -> None:
        """Per-plot 'save_only' closes its figures while True keeps them."""
        from pathlib import Path

        import matplotlib.pyplot as plt

        from visualization.registry import PLOT_REGISTRY, PlotSpec, register_plot

        plt.close("all")
        created: dict[str, int | str] = {}

        def _render_kept(_data: Any, ctx: Any) -> list[str]:
            fig = plt.figure()
            created["kept"] = fig.number
            fig.savefig(Path(ctx.output_dir) / "kept.png")
            return ["_test_kept"]

        def _render_saved(_data: Any, ctx: Any) -> list[str]:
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
            with patch.object(plt.Figure, "savefig") as mock_save:
                cfg = {
                    "show_plots": True,
                    "output_directory": "mem_tmp",
                    "plots": {
                        **{k: False for k in DEFAULT_PLOT_TOGGLES},
                        "_test_kept": True,
                        "_test_saved": "save_only",
                    },
                }
                rendered = dispatch_visualizations(self.pipeline_data, config=cfg)
                self.assertEqual(rendered, ["_test_kept", "_test_saved"])
                self.assertEqual(mock_save.call_count, 2)
                self.assertIn(created["kept"], plt.get_fignums())
                self.assertNotIn(created["saved"], plt.get_fignums())
        finally:
            for spec in specs:
                PLOT_REGISTRY.pop(spec.name, None)
            plt.close("all")

    def test_global_show_plots_save_only_closes_all_new_figures(self) -> None:
        """Global show_plots='save_only' saves active plots and closes figs."""
        from pathlib import Path

        import matplotlib.pyplot as plt

        from visualization.registry import PLOT_REGISTRY, PlotSpec, register_plot

        plt.close("all")
        preexisting = plt.figure()

        def _render_tmp(_data: Any, ctx: Any) -> list[str]:
            fig = plt.figure()
            fig.savefig(Path(ctx.output_dir) / "global_saved.png")
            return ["_test_global_saved"]

        spec = PlotSpec(name="_test_global_saved", render_fn=_render_tmp, order=902)
        try:
            register_plot(spec)
            with patch.object(plt.Figure, "savefig") as mock_save:
                cfg = {
                    "show_plots": "save_only",
                    "output_directory": "mem_tmp",
                    "plots": {
                        **{k: False for k in DEFAULT_PLOT_TOGGLES},
                        "_test_global_saved": True,
                    },
                }
                rendered = dispatch_visualizations(self.pipeline_data, config=cfg)
                self.assertEqual(rendered, ["_test_global_saved"])
                self.assertEqual(mock_save.call_count, 1)
                self.assertEqual(plt.get_fignums(), [preexisting.number])
        finally:
            PLOT_REGISTRY.pop(spec.name, None)
            plt.close("all")

    def test_invalid_plot_mode_and_unknown_toggle_raise_value_error(self) -> None:
        """Invalid modes and unknown toggle keys must fail fast."""
        with self.assertRaises(ValueError):
            dispatch_visualizations(self.pipeline_data, config={"show_plots": "invalid"})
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

    def test_register_plot_dynamic_extension(self) -> None:
        """Caller-provided extra_specs integrate into dispatch ordering."""
        from visualization.registry import PlotSpec

        def _render_extra(_data: Any, _ctx: Any) -> list[str]:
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

    def test_save_only_closes_figures_on_plotter_exception(self) -> None:
        """Figures created before an exception are still closed on save_only."""
        import matplotlib.pyplot as plt

        from visualization.registry import PLOT_REGISTRY, PlotSpec, register_plot

        plt.close("all")
        created: dict[str, int | str] = {}

        def _render_fail(_data: Any, _ctx: Any) -> list[str]:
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

    def test_save_figures_false_performs_no_disk_writes(self) -> None:
        """save_figures=False renders built-in specs in memory with zero savefig/mkdir."""
        from pathlib import Path

        import matplotlib.pyplot as plt

        df_meta = self.df_meta.copy()
        df_meta["target_spectrum_index"] = [2, 3, np.nan, np.nan]
        data = replace(
            self.pipeline_data,
            data_original=SpectralDataBundle(self.ary_intensity, self.ary_energy, df_meta),
        )
        cfg = {
            "show_plots": "save_only",
            "source_tool": "J4",
            "target_tool": "J5",
            "example_region": "Al2p",
            "output_directory": "should_not_be_created_test_dir",
            "plots": {
                **{k: False for k in DEFAULT_PLOT_TOGGLES},
                "pairing_timeline": True,
                "training_history": True,
                "tool_comparison": True,
                "split_spectrum_distribution": True,
            },
        }
        with (
            patch.object(plt.Figure, "savefig") as mock_savefig,
            patch.object(Path, "mkdir") as mock_mkdir,
        ):
            rendered = dispatch_visualizations(data, config=cfg, save_figures=False)
        self.assertEqual(
            set(rendered),
            {"pairing_timeline", "tool_comparison", "training_history", "split_spectrum_distribution"},
        )
        mock_savefig.assert_not_called()
        mock_mkdir.assert_not_called()
        plt.close("all")

    def test_noise_analysis_example_selection_is_seeded_and_propagated(self) -> None:
        """_plot_example_spectrum and dispatcher honor seeded example selection."""
        import matplotlib.pyplot as plt

        from visualization.dispatcher import _resolve_noise_plot_config
        from visualization.plot_noise_analysis import _plot_example_spectrum

        n_spec = 10
        energy = np.tile(np.linspace(70.0, 74.0, 5), (n_spec, 1))
        intensity = np.linspace(1.0, 10.0, n_spec)[:, None] + energy * 0.01
        signal = intensity.copy()
        noise = np.full_like(intensity, 0.1)
        df_meta = pd.DataFrame(
            {
                "spectrum_index": list(range(n_spec)),
                "noise_analysis_index": list(range(n_spec)),
                "measurement_id": [f"M{i}" for i in range(n_spec)],
                "die": [0] * n_spec,
                "region": ["Al2p"] * n_spec,
                "tool": ["J4"] * n_spec,
                "time": pd.date_range("2026-01-01", periods=n_spec, freq="h"),
                "split": ["train"] * n_spec,
                "gp_noise_sigma": [0.1] * n_spec,
                "gp_snr": [10.0] * n_spec,
            }
        )
        data = (intensity, energy, df_meta, signal, noise)
        fig_a = _plot_example_spectrum(data, {}, seed=42)
        fig_b = _plot_example_spectrum(data, {}, seed=42)
        self.assertEqual(fig_a.axes[0].get_title(), fig_b.axes[0].get_title())
        plt.close("all")

        resolved = _resolve_noise_plot_config({"seed": 42, "noise_plot_config": {"example": {}}}, df_meta)
        self.assertEqual(resolved["seed"], 42)
        self.assertIn("measurement_id", resolved["example"])

        override_a = _resolve_noise_plot_config({"seed": 42, "noise_plot_config": {"seed": 99, "example": {}}}, df_meta)
        override_b = _resolve_noise_plot_config(
            {"seed": 777, "noise_plot_config": {"seed": 99, "example": {}}}, df_meta
        )
        self.assertEqual(override_a["seed"], 99)
        self.assertEqual(override_a["example"]["measurement_id"], override_b["example"]["measurement_id"])

    def test_dispatcher_closes_figures_on_error_when_not_save_only(self) -> None:
        """Dispatcher closes newly allocated figures on error even when save_only=False (V1)."""
        import matplotlib.pyplot as plt

        from visualization.registry import PlotSpec

        def _boom(_data: Any, _ctx: Any) -> list[str]:
            plt.figure()
            raise RuntimeError("boom")

        spec = PlotSpec(
            name="boom_plot",
            order=999,
            required_inputs=(),
            render_fn=_boom,
        )
        before = set(plt.get_fignums())
        cfg = {"show_plots": True, "plots": {**dict.fromkeys(DEFAULT_PLOT_TOGGLES, False), "boom_plot": True}}
        try:
            with self.assertRaisesRegex(RuntimeError, "boom"):
                dispatch_visualizations(self.pipeline_data, config=cfg, extra_specs=[spec])
            self.assertEqual(set(plt.get_fignums()), before)
        finally:
            plt.close("all")

    def test_finalize_plot_config_overrides_kwargs(self) -> None:
        """finalize_plot lets config labels override kwargs defaults (V2)."""
        import matplotlib.pyplot as plt

        from visualization.common import finalize_plot

        fig, ax = plt.subplots()
        try:
            finalize_plot(
                ax,
                {"title": "Custom Title", "xlabel": "Custom X", "ylabel": "Custom Y"},
                title="Default Title",
                xlabel="Default X",
                ylabel="Default Y",
            )
            self.assertEqual(ax.get_title(), "Custom Title")
            self.assertEqual(ax.get_xlabel(), "Custom X")
            self.assertEqual(ax.get_ylabel(), "Custom Y")
        finally:
            plt.close(fig)

    def test_all_excursion_scatter_and_die_fallback_warning(self) -> None:
        """All-excursion spatial/overlap plots render colorbars and die fallback warns & updates suptitle (V3/V4)."""
        import matplotlib.pyplot as plt

        from visualization.plot_intensity_ratio import plot_ratio_spatial_xy
        from visualization.plot_spot_overlap import plot_overlap_distance_vs_time

        df_ratios = pd.DataFrame(
            {
                "region": ["C1s", "C1s"],
                "target_region": ["C1s", "C1s"],
                "anchor_region": ["O1s", "O1s"],
                "die": [3, 3],
                "time": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True),
                "peak_double_ratio": [1.5, 2.0],
                "log_peak_double_ratio": [np.log(1.5), np.log(2.0)],
                "inter_tool_spot_distance": [0.1, 0.4],
                "source_die_x": [0.0, 0.2],
                "source_die_y": [0.0, 0.3],
                "is_excursion": [True, True],
            }
        )
        with self.assertWarnsRegex(UserWarning, "falling back to die 3"):
            fig_xy = plot_ratio_spatial_xy(df_ratios, {"die": 0, "anchor_region": "O1s"})
        try:
            self.assertIn("Die 3", fig_xy.get_suptitle())
        finally:
            plt.close(fig_xy)

        fig_ov = plot_overlap_distance_vs_time(df_ratios, {"anchor_region": "O1s"})
        try:
            self.assertGreater(len(fig_ov.axes), 2)
        finally:
            plt.close(fig_ov)

    def test_exploded_spectrum_mode_marks_only_first_curve_as_reference(self) -> None:
        """_prepare_spectrum_curves sets is_reference=True only on the first curve per t7_code (V5)."""
        from visualization.plot_exploded_spectra import _prepare_spectrum_curves, _RegionCurve

        energy = np.linspace(280.0, 290.0, 5)
        intensity = np.array([1.0, 2.0, 5.0, 2.0, 1.0])
        curves = [
            _RegionCurve(
                measurement_id="M1",
                t7_code="T1",
                energy=energy,
                intensity=intensity,
                peak_energy_ev=285.0,
            ),
            _RegionCurve(
                measurement_id="M2",
                t7_code="T1",
                energy=energy,
                intensity=intensity * 1.1,
                peak_energy_ev=285.0,
            ),
        ]
        prepared = _prepare_spectrum_curves(curves, "C1s")
        self.assertEqual([c.is_reference for c in prepared], [True, False])


if __name__ == "__main__":
    unittest.main()
