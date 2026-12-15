"""Tests for layered experiment configs, config CLI/notebook tools, and run outputs."""

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import yaml

import utility
from utility.config_cli import (
    diff_configs,
    list_experiments,
    show_config,
    validate_experiments,
)
from utility.config_loader import DEFAULT_CONFIG_DIR, load_config, resolve_experiment_path
from utility.run_output import (
    TeeTerminalLogger,
    bind_run_output_directory,
    create_run_output_directory,
    get_git_revision_info,
    save_resolved_config_snapshot,
    save_run_metric_tables,
)
from visualization.dispatcher import DEFAULT_PLOT_TOGGLES, dispatch_visualizations
from visualization.plot_evaluation import plot_prediction_comparison


class TestExperimentConfigsAndOverlays(unittest.TestCase):
    """Validate all experiment overlays and layered override semantics."""

    def test_all_root_experiment_configs_validate(self) -> None:
        """Every YAML in config/ must load and validate against PipelineConfig."""
        exp_files = sorted(DEFAULT_CONFIG_DIR.glob("*.yaml"))
        self.assertGreaterEqual(len(exp_files), 4)
        for exp_path in exp_files:
            with self.subTest(experiment=exp_path.name):
                cfg = load_config(exp_path, validate=True)
                self.assertIn("data_generation", cfg)
                self.assertIn("splitting", cfg)

    def test_single_material_pmg_and_nmg_split_ratios_and_isolation(self) -> None:
        """pmg.yaml and nmg.yaml must use 0.5/0.2/0.3 and isolate materials."""
        pmg_cfg = load_config("config/pmg.yaml", validate=True)
        self.assertEqual(
            pmg_cfg["splitting"]["material_splits"],
            {"PMG": {"train": 0.5, "val": 0.2, "test": 0.3}},
        )
        self.assertEqual(
            set(pmg_cfg["data_generation"]["materials"].keys()), {"PMG"}
        )
        self.assertEqual(
            pmg_cfg["film"]["element_vocab"], ["Cl", "N", "O", "Si", "Ti"]
        )

        nmg_cfg = load_config("config/nmg.yaml", validate=True)
        self.assertEqual(
            nmg_cfg["splitting"]["material_splits"],
            {"NMG": {"train": 0.5, "val": 0.2, "test": 0.3}},
        )
        self.assertEqual(
            set(nmg_cfg["data_generation"]["materials"].keys()), {"NMG"}
        )
        self.assertEqual(
            nmg_cfg["pairing"]["material_time_threshold_hours"], {"NMG": 12.0}
        )
        self.assertEqual(
            nmg_cfg["film"]["element_vocab"], ["Al", "C", "Cl", "O", "Ti"]
        )

    def test_overlay_overrides_model_denoise_and_gp_flux(self) -> None:
        """Experiment overlay must override model YAML, denoise, and gp_flux."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_path = Path(tmpdir) / "custom_exp.yaml"
            overlay = {
                "global": {"model_type": "unet"},
                "training": {"train_config": {"kernel_size": 7, "unet_channel": 48}},
                "denoise": {"method": "wavelet", "regions": ["Ti2p", "Al2p"]},
                "gp_flux": {"kernel": {"composition": "product"}},
                "data_generation": {"material_recipes": {"NMG": {"NMG_RCP": {"K4": 6, "J5": 6}}}},
                "pairing": {"material_time_threshold_hours": {"NMG": 12.0}},
                "splitting": {
                    "method": "material",
                    "material_splits": {
                        "NMG": {"train": 0.5, "val": 0.2, "test": 0.3}
                    },
                },
            }
            exp_path.write_text(yaml.safe_dump(overlay), encoding="utf-8")
            cfg = load_config(exp_path, base_dir="config/base", validate=True)
            self.assertEqual(cfg["training"]["model_type"], "unet")
            self.assertEqual(cfg["training"]["train_config"]["kernel_size"], 7)
            self.assertEqual(cfg["training"]["train_config"]["unet_channel"], 48)
            self.assertEqual(cfg["denoise"]["method"], "wavelet")
            self.assertEqual(cfg["denoise"]["regions"], ["Ti2p", "Al2p"])
            self.assertEqual(cfg["gp_flux"]["kernel"]["composition"], "product")

    def test_resolve_experiment_path_cli_override_and_default(self) -> None:
        """resolve_experiment_path uses explicit default unless --experiment is set."""
        default_p = resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--headless"])
        self.assertEqual(default_p, Path("config/pmg_pmg_e.yaml"))

        cli_p = resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--experiment", "nmg"])
        self.assertEqual(cli_p, Path("config/nmg.yaml"))

        eq_p = resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--experiment=pmg"])
        self.assertEqual(eq_p, Path("config/pmg.yaml"))

        with self.assertRaises(FileNotFoundError):
            resolve_experiment_path("config/pmg_pmg_e.yaml", cli_args=["--experiment", "nonexistent_exp"])


class TestConfigCliAndNotebookHelpers(unittest.TestCase):
    """Verify callable Python/notebook helpers in utility.config_cli."""

    def test_list_show_diff_and_validate(self) -> None:
        """list, show, diff (vs base and vs exp), and validate work via Python API."""
        exps = list_experiments(print_output=False)
        self.assertEqual(
            exps,
            [
                "alo",
                "alo_alo_e",
                "hfo",
                "hfo_hfo_e",
                "lao",
                "lao_lao_e",
                "nmg",
                "nmg_nmg_e",
                "nmg_nmg_e_aspp_1homo",
                "nmg_nmg_e_resnet_1homo",
                "nmg_nmg_e_unet_1homo",
                "pmg",
                "pmg_2nd_stage",
                "pmg_pmg_e",
            ],
        )

        resolved = show_config("pmg", print_output=False)
        self.assertEqual(resolved["splitting"]["material_splits"]["PMG"]["test"], 0.3)

        diffs_vs_base = diff_configs("nmg", print_output=False)
        self.assertIn("splitting.material_splits.NMG.test", diffs_vs_base)
        self.assertEqual(diffs_vs_base["splitting.material_splits.NMG.test"][0], 0.3)

        diffs_zero = diff_configs("base", "base", print_output=False)
        self.assertEqual(diffs_zero, {})

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            val_res = validate_experiments(all_experiments=True, print_output=True)
        self.assertTrue(all(val_res.values()))
        self.assertIn("[OK] config/nmg.yaml", buf.getvalue())


class TestRunOutputAndVisualizationArchiving(unittest.TestCase):
    """Verify timestamped run directories, git metadata, logging, and plot saving."""

    def test_run_output_directory_snapshot_tables_and_tee_logger(self) -> None:
        """Verify run dir creation, resolved_config.yaml, CSVs, and terminal log."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir, ts_label = create_run_output_directory(tmpdir, "config/nmg.yaml")
            self.assertTrue(run_dir.is_dir())
            self.assertTrue(run_dir.name.startswith(f"{ts_label}_nmg"))

            cfg = {"global": {}, "bayesian_opt": {}, "visualization": {}, "denoise": {"denoise_comparison": {}}}
            bind_run_output_directory(cfg, run_dir)
            self.assertEqual(cfg["global"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["bayesian_opt"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["visualization"]["output_directory"], str(run_dir))
            self.assertEqual(cfg["denoise"]["denoise_comparison"]["output_directory"], str(run_dir))

            git_info = get_git_revision_info()
            self.assertIn("git_commit", git_info)
            self.assertIn("version_label", git_info)

            snap = save_resolved_config_snapshot(cfg, run_dir, {"experiment": "nmg", **git_info})
            loaded_snap = yaml.safe_load(snap.read_text(encoding="utf-8"))
            self.assertEqual(loaded_snap["run_metadata"]["experiment"], "nmg")
            self.assertIn("version_label", loaded_snap["run_metadata"])

            written = save_run_metric_tables(run_dir, {"summary": pd.DataFrame([{"a": 1}]), "empty": pd.DataFrame()})
            self.assertEqual([p.name for p in written], ["summary.csv"])

            with TeeTerminalLogger(run_dir / "terminal_output.log"):
                print("hello_run_log")
            self.assertIn("hello_run_log", (run_dir / "terminal_output.log").read_text(encoding="utf-8"))

    def test_dispatcher_saves_plots_in_run_dir_only_when_show_plots_true(self) -> None:
        """Enabled plots save into output_directory when show_plots=True and skip when False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            df_meta = pd.DataFrame(
                [
                    {"measurement_id": "M1", "tool": "K4", "target_tool": "J5", "target_measurement_id": "M2",
                     "time": pd.Timestamp("2026-01-01"), "target_time": pd.Timestamp("2026-01-01 01:00:00"),
                     "time_diff_hours": 1.0, "die": 0, "region": "Ti2p", "split": "train", "spectrum_index": 0},
                    {"measurement_id": "M2", "tool": "J5", "target_tool": np.nan, "target_measurement_id": np.nan,
                     "time": pd.Timestamp("2026-01-01 01:00:00"), "target_time": pd.NaT,
                     "time_diff_hours": np.nan, "die": 0, "region": "Ti2p", "split": "train", "spectrum_index": 1},
                ]
            )
            ary_e = np.tile(np.linspace(450.0, 470.0, 16), (2, 1))
            ary_i = np.ones((2, 16))
            data = {
                "df_meta": df_meta,
                "ary_intensity": ary_i,
                "ary_energy": ary_e,
                "training_results": {"histories": {"Ti2p": {"train_loss": [1.0, 0.5], "val_loss": [1.1, 0.6]}}},
            }
            toggles = {k: False for k in DEFAULT_PLOT_TOGGLES}
            toggles["training_history"] = True
            toggles["pairing_timeline"] = True

            rendered_off = dispatch_visualizations(
                data, config={"show_plots": False, "output_directory": tmpdir, "plots": toggles}
            )
            self.assertEqual(rendered_off, [])
            self.assertEqual(list(Path(tmpdir).glob("*.png")), [])

            rendered_on = dispatch_visualizations(
                data,
                config={
                    "show_plots": True,
                    "output_directory": tmpdir,
                    "source_tool": "K4",
                    "target_tool": "J5",
                    "plots": toggles,
                },
            )
            self.assertEqual(set(rendered_on), {"pairing_timeline", "training_history"})
            saved_names = {p.name for p in Path(tmpdir).glob("*.png")}
            self.assertEqual(saved_names, {"pairing_timeline.png", "training_history.png"})

    def test_prediction_comparison_single_row_title_error_axis_and_config(self) -> None:
        """Verify single-row layout, source+target title, twinx % error, and config."""
        rows_orig = []
        rows_pred = []
        idx_o = 0
        idx_p = 0
        for reg in ("Ti2p", "N1s", "O1s", "Cl2p"):
            rows_orig.append(
                {
                    "measurement_id": "SRC_01",
                    "tool": "K4",
                    "target_tool": "J5",
                    "target_measurement_id": "TGT_01",
                    "die": 2,
                    "region": reg,
                    "split": "test",
                    "spectrum_index": idx_o,
                }
            )
            idx_o += 1
            rows_orig.append(
                {
                    "measurement_id": "TGT_01",
                    "tool": "J5",
                    "target_tool": np.nan,
                    "target_measurement_id": np.nan,
                    "die": 2,
                    "region": reg,
                    "split": "test",
                    "spectrum_index": idx_o,
                }
            )
            idx_o += 1
            rows_pred.append(
                {
                    "measurement_id": "PRED_01",
                    "source_measurement_id": "SRC_01",
                    "die": 2,
                    "region": reg,
                    "split": "test",
                    "spectrum_index": idx_p,
                }
            )
            idx_p += 1

        ary_e_o = np.tile(np.linspace(100.0, 110.0, 16), (idx_o, 1))
        ary_i_o = np.full((idx_o, 16), 100.0)
        ary_e_p = np.tile(np.linspace(100.0, 110.0, 16), (idx_p, 1))
        ary_i_p = np.full((idx_p, 16), 110.0)

        data_orig = (ary_i_o, ary_e_o, pd.DataFrame(rows_orig))
        data_pred = (ary_i_p, ary_e_p, pd.DataFrame(rows_pred))

        with tempfile.TemporaryDirectory() as tmpdir:
            fig, axes = plot_prediction_comparison(
                data_orig,
                data_pred,
                config={
                    "measurement_id": "SRC_01",
                    "die": 2,
                    "split": "test",
                    "save_path": f"{tmpdir}/cmp.png",
                },
            )
            self.assertEqual(axes.shape, (4,))
            self.assertEqual(fig.axes[0].get_subplotspec().get_gridspec().get_geometry(), (4, 1))
            suptitle_txt = fig._suptitle.get_text() if fig._suptitle else ""
            self.assertIn("SRC_01", suptitle_txt)
            self.assertIn("TGT_01", suptitle_txt)
            self.assertIn("Die 2", suptitle_txt)
            # Each region panel must have a secondary y-axis with >=10% top and lower zorder.
            self.assertEqual(len(fig.axes), 8)
            err_axes = [ax for ax in fig.axes if ax.get_ylabel() == "Absolute Error (%)"]
            self.assertEqual(len(err_axes), 4)
            self.assertTrue(all(ax.get_ylim()[1] >= 10.0 for ax in err_axes))
            self.assertTrue(all(ax.get_zorder() < fig.axes[0].get_zorder() for ax in err_axes))
            self.assertFalse(fig.axes[0].patch.get_visible())
            self.assertTrue((Path(tmpdir) / "cmp.png").is_file())

            toggles = {k: False for k in DEFAULT_PLOT_TOGGLES}
            toggles["prediction_comparison"] = True
            rendered = dispatch_visualizations(
                {"data_original": data_orig, "data_predicted": data_pred},
                config={
                    "show_plots": True,
                    "output_directory": tmpdir,
                    "plots": toggles,
                    "prediction_comparison": {
                        "die": 2,
                        "measurement_ids": {"test": "SRC_01"},
                    },
                },
            )
            self.assertEqual(rendered, ["prediction_comparison"])
            self.assertTrue(
                (Path(tmpdir) / "prediction_comparison_test.png").is_file()
            )

    def test_prediction_comparison_suptitle_does_not_overlap_first_panel(
        self,
    ) -> None:
        """Verify suptitle stays above row-0 title across varying row counts."""
        import matplotlib.pyplot as plt
        from visualization.plot_evaluation import plot_prediction_comparison

        for n_regions in (1, 7):
            regions = [f"Reg{i}" for i in range(n_regions)]
            rows_orig, rows_pred = [], []
            idx_o, idx_p = 0, 0
            for reg in regions:
                rows_orig.append(
                    {
                        "measurement_id": "LAO_E-LAO_RCP-M-K4-00009",
                        "target_measurement_id": "LAO_E-LAO_RCP-M-J5-00008",
                        "tool": "K4",
                        "target_tool": "J5",
                        "die": 0,
                        "region": reg,
                        "split": "test",
                        "spectrum_index": idx_o,
                    }
                )
                src_idx = idx_o
                idx_o += 1
                rows_orig.append(
                    {
                        "measurement_id": "LAO_E-LAO_RCP-M-J5-00008",
                        "target_measurement_id": None,
                        "tool": "J5",
                        "target_tool": None,
                        "die": 0,
                        "region": reg,
                        "split": "test",
                        "spectrum_index": idx_o,
                    }
                )
                tgt_idx = idx_o
                idx_o += 1
                rows_pred.append(
                    {
                        "source_measurement_id": "LAO_E-LAO_RCP-M-K4-00009",
                        "source_spectrum_index": src_idx,
                        "target_spectrum_index": tgt_idx,
                        "die": 0,
                        "region": reg,
                        "split": "test",
                        "spectrum_index": idx_p,
                    }
                )
                idx_p += 1

            ary_e_o = np.tile(np.linspace(100.0, 110.0, 16), (idx_o, 1))
            ary_i_o = np.full((idx_o, 16), 100.0)
            ary_e_p = np.tile(np.linspace(100.0, 110.0, 16), (idx_p, 1))
            ary_i_p = np.full((idx_p, 16), 102.0)

            fig, axes = plot_prediction_comparison(
                (ary_i_o, ary_e_o, pd.DataFrame(rows_orig)),
                (ary_i_p, ary_e_p, pd.DataFrame(rows_pred)),
                config={"die": 0, "split": "test"},
            )
            try:
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                sup_bbox = fig._suptitle.get_window_extent(renderer=renderer)
                ax0_title_bbox = axes[0].title.get_window_extent(
                    renderer=renderer
                )
                self.assertGreater(
                    sup_bbox.y0,
                    ax0_title_bbox.y1,
                    msg=(
                        f"Suptitle overlapped first panel title for "
                        f"n_regions={n_regions}"
                    ),
                )
            finally:
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
