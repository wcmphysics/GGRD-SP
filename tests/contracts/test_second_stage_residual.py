"""Unit and integration tests for Stage 9B 2nd-stage residual modeling."""

import unittest
from typing import Any

import numpy as np
import pandas as pd
import torch

from models.cost import SpectralLoss
from models.film import FiLMGenerator, prepare_film_condition_tensor
from models.inference import assemble_prediction_metadata
from models.residual_stage import (
    ResidualCorrectionWrapper,
    build_second_stage_datasets,
    evaluate_second_stage_comparison,
    predict_second_stage_spectra,
    train_second_stage_models,
)
from models.resnet import ResNet1D
from schemas.bundle import SpectralDataBundle
from utility.splitting import split_measurement_sessions


def _base_film_cfg(**overrides: object) -> dict[str, object]:
    """Build a minimal FiLM config dict with all standard encode_* keys."""
    cfg: dict[str, object] = {
        "encode_die": False,
        "encode_tool": False,
        "encode_flux": False,
        "encode_time": False,
        "encode_energy": False,
        "encode_region": False,
        "encode_relative_intensity": False,
        "encode_elements": False,
        "encode_thickness": True,
        "encode_temperature": True,
        "thickness_scale_nm": 10.0,
        "temperature_offset_c": 400.0,
        "temperature_scale_c": 1000.0,
        "energy_scale_ev": 1000.0,
        "hidden_dim": 8,
        "num_dies": 2,
        "num_tools": 2,
        "num_regions": 2,
        "num_elements": 2,
    }
    cfg.update(overrides)
    return cfg


def _make_three_material_bundles(
    n_points: int = 16,
) -> tuple[SpectralDataBundle, SpectralDataBundle]:
    """Create paired target and 1st-model prediction bundles for 3 materials."""
    rng = np.random.default_rng(7)
    energy_grid = np.linspace(450.0, 465.0, n_points, dtype=np.float32)

    rows_meta: list[dict[str, object]] = []
    target_spectra: list[np.ndarray] = []
    pred_1st_spectra: list[np.ndarray] = []

    specs = [
        ("PMG_QC", "none", 3.0, 350.0, 4),
        ("PMG_E1", "train", 2.0, 300.0, 4),
        ("PMG_E2", "val", 4.5, 450.0, 2),
        ("PMG_E2", "test", 5.5, 480.0, 2),
    ]
    spec_idx = 0
    subj_counts: dict[str, int] = {}
    for mat, split_2nd, thick, temp, n_sess in specs:
        for _ in range(n_sess):
            seq = subj_counts.get(mat, 0)
            subj_counts[mat] = seq + 1
            meas_id = f"{mat}-TiN_RCP-M-K4-{seq:03d}"
            tgt_id = f"{mat}-TiN_RCP-M-J5-{seq:03d}"
            for reg in ("Ti2p", "N1s"):
                base_peak = np.exp(-0.5 * ((energy_grid - 457.0) / 1.5) ** 2).astype(np.float32)
                y_tgt = (1.0 + 0.1 * (thick / 10.0)) * base_peak + 0.1
                y_1st = base_peak + 0.1 + 0.01 * rng.normal(size=n_points)
                y_1st = np.clip(y_1st, 0.0, None).astype(np.float32)

                # Source row (carries prediction & split_2nd_model)
                src_idx = spec_idx
                spec_idx += 1
                tgt_idx = spec_idx
                spec_idx += 1

                target_spectra.append(y_1st)
                target_spectra.append(y_tgt.astype(np.float32))
                pred_1st_spectra.append(y_1st)

                rows_meta.append(
                    {
                        "measurement_id": meas_id,
                        "target_measurement_id": tgt_id,
                        "tool": "K4",
                        "target_tool": "J5",
                        "subject": mat,
                        "region": reg,
                        "die": 0,
                        "spectrum_index": src_idx,
                        "target_spectrum_index": tgt_idx,
                        "split": "train" if mat == "PMG_QC" else "test",
                        "split_2nd_model": split_2nd,
                        "thickness": thick,
                        "temperature": temp,
                    }
                )
                rows_meta.append(
                    {
                        "measurement_id": tgt_id,
                        "target_measurement_id": None,
                        "tool": "J5",
                        "target_tool": None,
                        "subject": mat,
                        "region": reg,
                        "die": 0,
                        "spectrum_index": tgt_idx,
                        "target_spectrum_index": np.nan,
                        "split": "train" if mat == "PMG_QC" else "test",
                        "split_2nd_model": split_2nd,
                        "thickness": thick,
                        "temperature": temp,
                    }
                )

    df_target = pd.DataFrame(rows_meta)
    ary_target = np.vstack(target_spectra)
    ary_energy_target = np.tile(energy_grid, (len(df_target), 1))
    bundle_target = SpectralDataBundle(ary_target, ary_energy_target, df_target).validate()

    df_pred = df_target[df_target["tool"] == "K4"].copy().reset_index(drop=True)
    df_pred["source_measurement_id"] = df_pred["measurement_id"]
    df_pred["measurement_id"] = "pred_" + df_pred["measurement_id"]
    df_pred["source_spectrum_index"] = df_pred["spectrum_index"]
    df_pred["spectrum_index"] = np.arange(len(df_pred))
    ary_pred = np.vstack(pred_1st_spectra)
    ary_energy_pred = np.tile(energy_grid, (len(df_pred), 1))
    bundle_pred = SpectralDataBundle(ary_pred, ary_energy_pred, df_pred).validate()
    return bundle_target, bundle_pred


class TestSecondStageSplitting(unittest.TestCase):
    """Tests for split_2nd_model and allow_unassigned splitting."""

    def test_material_split_allows_unassigned_qc(self) -> None:
        """Allow unassigned QC rows when allow_unassigned=True."""
        df_meta = pd.DataFrame(
            [
                {
                    "measurement_id": "PMG_QC-R-M-K4-0",
                    "target_measurement_id": "PMG_QC-R-M-J5-0",
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": "PMG_QC",
                },
                {
                    "measurement_id": "PMG_E1-R-M-K4-0",
                    "target_measurement_id": "PMG_E1-R-M-J5-0",
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": "PMG_E1",
                },
                {
                    "measurement_id": "PMG_E2-R-M-K4-0",
                    "target_measurement_id": "PMG_E2-R-M-J5-0",
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": "PMG_E2",
                },
                {
                    "measurement_id": "PMG_E2-R-M-K4-1",
                    "target_measurement_id": "PMG_E2-R-M-J5-1",
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": "PMG_E2",
                },
            ]
        )
        from schemas.bundle import SpectralDataBundle

        def _wrap(df: pd.DataFrame) -> SpectralDataBundle:
            df = df.copy()
            if "die" not in df.columns:
                df["die"] = 0
            if "region" not in df.columns:
                df["region"] = "Ti2p"
            if "spectrum_index" not in df.columns:
                df["spectrum_index"] = np.arange(len(df))
            n = len(df)
            return SpectralDataBundle(
                np.ones((n, 8), dtype=np.float32),
                np.tile(np.linspace(450.0, 460.0, 8, dtype=np.float32), (n, 1)),
                df,
            )

        split_res = split_measurement_sessions(
            _wrap(df_meta),
            {
                "method": "subject",
                "split_column": "split_2nd_model",
                "allow_unassigned": True,
                "seed": 42,
                "subject_splits": {
                    "PMG_E1": {"train": 1.0},
                    "PMG_E2": {"val": 0.5, "test": 0.5},
                },
            },
        )
        df_out, splits = split_res.bundle.df_meta, split_res.session_splits
        self.assertIn("split_2nd_model", df_out.columns)
        self.assertEqual(
            df_out.loc[df_out["subject"] == "PMG_QC", "split_2nd_model"].iloc[0],
            "none",
        )
        self.assertEqual(
            df_out.loc[df_out["subject"] == "PMG_E1", "split_2nd_model"].iloc[0],
            "train",
        )
        self.assertEqual(len(splits["val"]), 1)
        self.assertEqual(len(splits["test"]), 1)

    def test_unknown_material_still_raises(self) -> None:
        """Raise ValueError when subject_splits names an unknown subject."""
        df_meta = pd.DataFrame(
            [
                {
                    "measurement_id": "PMG_QC-R-M-K4-0",
                    "target_measurement_id": "PMG_QC-R-M-J5-0",
                    "tool": "K4",
                    "target_tool": "J5",
                    "subject": "PMG_QC",
                }
            ]
        )
        from schemas.bundle import SpectralDataBundle

        df_meta = df_meta.assign(die=0, region="Ti2p", spectrum_index=[0])
        bundle = SpectralDataBundle(
            np.ones((1, 8), dtype=np.float32),
            np.linspace(450.0, 460.0, 8, dtype=np.float32).reshape(1, 8),
            df_meta,
        )
        with self.assertRaises(ValueError):
            split_measurement_sessions(
                bundle,
                {
                    "method": "subject",
                    "split_column": "split_2nd_model",
                    "allow_unassigned": True,
                    "subject_splits": {"UNKNOWN": {"train": 1.0, "test": 0.0}},
                },
            )


class TestWaferFiLMAndResNet(unittest.TestCase):
    """Tests for wafer thickness/temperature FiLM and 1-3 layer ResNet1D."""

    def test_wafer_film_scaling_and_generator(self) -> None:
        """Verify thickness and temperature scaling and FiLMGenerator shape."""
        cfg = _base_film_cfg()
        meta = [
            {"thickness": 5.0, "temperature": 400.0},
            {"thickness": 2.5, "temperature": 900.0},
        ]
        cond = prepare_film_condition_tensor(meta, config=cfg)
        self.assertAlmostEqual(float(cond["thickness_scaled"][0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(cond["thickness_scaled"][1, 0]), 0.25, places=6)
        self.assertAlmostEqual(float(cond["temperature_scaled"][0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(cond["temperature_scaled"][1, 0]), 0.5, places=6)

        gen = FiLMGenerator([8], config=cfg)
        self.assertEqual(gen.in_dim, 2)
        mods = gen(cond)
        self.assertEqual(len(mods), 1)
        self.assertEqual(mods[0][0].shape, (2, 8))

    def test_missing_thickness_raises(self) -> None:
        """Reject NaN wafer thickness metadata in FiLM preparation."""
        cfg = _base_film_cfg()
        with self.assertRaises(ValueError):
            prepare_film_condition_tensor([{"thickness": np.nan, "temperature": 400.0}], config=cfg)

    def test_resnet_1_to_3_layers_without_shortcut(self) -> None:
        """Verify 1-3 layer shortcut-free ResNet1D shapes and FiLM guard."""
        x = torch.randn(3, 1, 24)
        for n_layers in (1, 2, 3):
            cfg = {
                "resnet_channel": 8,
                "num_layers": n_layers,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": False,
                "shortcut": False,
            }
            net = ResNet1D(24, cfg)
            out = net(x)
            self.assertEqual(out.shape, x.shape)

        with self.assertRaises(ValueError):
            ResNet1D(
                24,
                {
                    "resnet_channel": 8,
                    "num_layers": 1,
                    "kernel_size": 3,
                    "dropout": 0.0,
                    "use_batch_norm": False,
                    "padding_mode": "reflect",
                    "use_film": True,
                    "shortcut": False,
                    **_base_film_cfg(),
                },
            )

    def test_wrapper_forward_equals_input_plus_residual(self) -> None:
        """Verify ResidualCorrectionWrapper output equals x + r_pred."""
        cfg = {
            "resnet_channel": 8,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": True,
            **_base_film_cfg(),
        }
        wrapper = ResidualCorrectionWrapper(24, cfg)
        x = torch.randn(2, 1, 24)
        cond = prepare_film_condition_tensor(
            [
                {"thickness": 3.0, "temperature": 350.0},
                {"thickness": 5.0, "temperature": 450.0},
            ],
            config=cfg,
        )
        r = wrapper.predict_residual(x, cond=cond)
        y = wrapper(x, cond=cond)
        self.assertTrue(torch.allclose(y, x + r, atol=1e-6))

    def test_second_stage_deep_layers_validated_and_forward(self) -> None:
        """Verify num_layers >= 4 validates cleanly and preserves shape."""
        from schemas.training import SecondStageTrainConfig

        for n_layers in (4, 5):
            parsed = SecondStageTrainConfig(num_layers=n_layers, use_film=True)
            self.assertEqual(parsed.num_layers, n_layers)

        cfg = {
            "resnet_channel": 8,
            "num_layers": 5,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": True,
            **_base_film_cfg(),
        }
        wrapper = ResidualCorrectionWrapper(24, cfg)
        x = torch.randn(2, 1, 24)
        cond = prepare_film_condition_tensor(
            [
                {"thickness": 3.0, "temperature": 350.0},
                {"thickness": 5.0, "temperature": 450.0},
            ],
            config=cfg,
        )
        y = wrapper(x, cond=cond)
        self.assertEqual(y.shape, x.shape)


class TestSecondStageEndToEnd(unittest.TestCase):
    """End-to-end Stage 9B dataset, training, inference, and comparison tests."""

    _bundles: tuple[SpectralDataBundle, SpectralDataBundle]

    @classmethod
    def setUpClass(cls) -> None:
        """Cache shared three-material target and 1st-stage prediction bundles."""
        cls._bundles = _make_three_material_bundles()

    def _run_layout(self, unified_model: bool) -> None:
        bundle_target, bundle_pred_1st = self._bundles
        sec_cfg: dict[str, Any] = {
            "unified_model": unified_model,
            "train_config": {
                "resnet_channel": 4,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": True,
                "use_energy_input_channels": False,
                "learning_rate": 0.005,
                "epochs": 1,
                "batch_size": 4,
                "patience": 5,
                "scheduler_type": "plateau",
                **_base_film_cfg(),
            },
            "prediction": {"clamp_non_negative": True},
            "metrics_report": {
                "splits": ["train", "val", "test"],
                "metrics": [
                    "peak_error_percentage",
                    "chebyshev_error_peak_normalized_percentage",
                ],
                "rsf_table": {"Ti2p": 7.91, "N1s": 1.8},
            },
        }
        datasets = build_second_stage_datasets(bundle_target, bundle_pred_1st, config=sec_cfg)
        criterion = SpectralLoss({"w_mse": 1.0, "normalized_by_target_max": True})
        res = train_second_stage_models(datasets, criterion, config=sec_cfg)
        bundle_pred_2nd, ary_res = predict_second_stage_spectra(
            res.models, bundle_pred_1st, config=sec_cfg["prediction"]
        )

        # QC rows ('none') must keep zero residual and identical predictions
        qc_mask = (bundle_pred_1st.df_meta["split_2nd_model"] == "none").to_numpy()
        self.assertTrue(np.allclose(ary_res[qc_mask], 0.0))
        self.assertTrue(
            np.allclose(
                bundle_pred_2nd.ary_intensity[qc_mask],
                bundle_pred_1st.ary_intensity[qc_mask],
            )
        )
        self.assertGreaterEqual(float(bundle_pred_2nd.ary_intensity.min()), 0.0)

        tables = evaluate_second_stage_comparison(bundle_target, bundle_pred_1st, bundle_pred_2nd, config=sec_cfg)
        self.assertFalse(tables["spectral_comparison_2nd_model"].empty)
        self.assertFalse(tables["atomic_comparison_2nd_model"].empty)
        self.assertIn("atomic_percentage_samples_2nd_model", tables)
        self.assertFalse(tables["atomic_percentage_samples_2nd_model"].empty)

    def test_unified_and_regional_layouts(self) -> None:
        """Verify unified and regional Stage 11 residual training layouts."""
        self._run_layout(unified_model=True)
        self._run_layout(unified_model=False)

    def test_die_position_propagation_and_second_stage_film_depth(self) -> None:
        """Verify die_x/die_y propagate into Stage 9B and custom depth works."""
        bundle_target, bundle_pred_1st = self._bundles
        df_src = bundle_pred_1st.df_meta.copy()
        df_src["die_x"] = np.linspace(-75.0, 75.0, len(df_src))
        df_src["die_y"] = np.linspace(30.0, -30.0, len(df_src))
        df_src["die_z"] = np.linspace(-1.0, 1.0, len(df_src))

        df_pred_meta = assemble_prediction_metadata(
            df_src,
            config={
                "source_tool": "K4",
                "target_tool": "J5",
                "n_points": bundle_pred_1st.ary_intensity.shape[1],
            },
        )
        self.assertIn("die_x", df_pred_meta.columns)
        self.assertIn("die_y", df_pred_meta.columns)
        self.assertIn("die_z", df_pred_meta.columns)
        np.testing.assert_allclose(df_pred_meta["die_x"], df_src["die_x"])
        np.testing.assert_allclose(df_pred_meta["die_y"], df_src["die_y"])
        np.testing.assert_allclose(df_pred_meta["die_z"], df_src["die_z"])

        bundle_pred_with_xy = SpectralDataBundle(bundle_pred_1st.ary_intensity, bundle_pred_1st.ary_energy, df_src)
        sec_cfg: dict[str, Any] = {
            "unified_model": True,
            "train_config": {
                "resnet_channel": 4,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": True,
                "use_energy_input_channels": False,
                "learning_rate": 0.005,
                "epochs": 1,
                "batch_size": 4,
                "patience": 5,
                "scheduler_type": "plateau",
                **_base_film_cfg(
                    encode_die_position=True,
                    die_position_scale_mm=150.0,
                    die_z_offset_mm=0.0,
                    die_z_scale_mm=1.0,
                    num_hidden_layers=3,
                ),
            },
            "prediction": {"clamp_non_negative": True},
        }
        datasets = build_second_stage_datasets(bundle_target, bundle_pred_with_xy, config=sec_cfg)
        criterion = SpectralLoss({"w_mse": 1.0, "normalized_by_target_max": True})
        res = train_second_stage_models(datasets, criterion, config=sec_cfg)
        self.assertEqual(res.models["all"].film_gen.num_hidden_layers, 3)
        self.assertEqual(res.models["all"].film_gen.in_dim, 6)
        bundle_pred_2nd, _ = predict_second_stage_spectra(res.models, bundle_pred_with_xy, config=sec_cfg["prediction"])
        self.assertEqual(
            bundle_pred_2nd.ary_intensity.shape,
            bundle_pred_with_xy.ary_intensity.shape,
        )

    def test_stage_9b_categorical_film_survives_predict_spectra(self) -> None:
        """Stage 9B categorical FiLM trains & predicts using scalar indices."""
        import torch.nn as nn

        from models.inference import predict_spectra
        from utility.preprocessing import preprocess

        bundle_target, bundle_pred_1st = self._bundles
        prep_res = preprocess(bundle_target)
        df_src = prep_res.bundle.df_meta.copy()
        df_src = df_src[df_src["tool"] == "K4"].reset_index(drop=True)
        df_src["spectrum_index"] = np.arange(len(df_src))
        bundle_src = SpectralDataBundle(
            bundle_pred_1st.ary_intensity[: len(df_src)],
            bundle_pred_1st.ary_energy[: len(df_src)],
            df_src,
        )
        bundle_pred_from_model = predict_spectra(
            models={"all": nn.Identity()},
            data=bundle_src,
            config={"source_tool": "K4", "target_tool": "J5"},
            encoding_spec=prep_res.encoding_spec,
        )
        for col in (
            "die_index",
            "source_tool_index",
            "target_tool_index",
            "region_index",
            "element_bitmask",
        ):
            self.assertIn(col, bundle_pred_from_model.df_meta.columns)

        sec_cfg: dict[str, Any] = {
            "unified_model": True,
            "train_config": {
                "resnet_channel": 4,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": True,
                "use_energy_input_channels": False,
                "learning_rate": 0.005,
                "epochs": 1,
                "batch_size": 4,
                "patience": 5,
                "scheduler_type": "plateau",
                **_base_film_cfg(
                    encode_die=True,
                    encode_tool=True,
                    encode_region=True,
                    encode_elements=True,
                    encode_thickness=False,
                    encode_temperature=False,
                ),
            },
            "prediction": {"clamp_non_negative": True},
        }
        datasets = build_second_stage_datasets(prep_res.bundle, bundle_pred_from_model, config=sec_cfg)
        criterion = SpectralLoss({"w_mse": 1.0, "normalized_by_target_max": True})
        res = train_second_stage_models(datasets, criterion, config=sec_cfg, encoding_spec=prep_res.encoding_spec)
        bundle_pred_2nd, _ = predict_second_stage_spectra(
            res.models,
            bundle_pred_from_model,
            config=sec_cfg["prediction"],
            encoding_spec=prep_res.encoding_spec,
        )
        self.assertEqual(
            bundle_pred_2nd.ary_intensity.shape,
            bundle_pred_from_model.ary_intensity.shape,
        )

    def test_stage_9b_option_b_scheduler_and_fail_early_guards(self) -> None:
        """Verify BaseSpectralModel1D, cosine scheduler, and fail-early checks."""
        from models.layers import BaseSpectralModel1D

        bundle_target, bundle_pred_1st = self._bundles
        datasets = build_second_stage_datasets(bundle_target, bundle_pred_1st, config={"unified_model": True})
        criterion = SpectralLoss({"w_mse": 1.0, "normalized_by_target_max": True})
        base_train = {
            "resnet_channel": 4,
            "num_layers": 2,
            "kernel_size": 3,
            "dropout": 0.0,
            "use_batch_norm": False,
            "padding_mode": "reflect",
            "use_film": False,
            "learning_rate": 0.005,
            "epochs": 1,
            "batch_size": 4,
            "patience": 5,
            "verbose": False,
        }
        res = train_second_stage_models(
            datasets,
            criterion,
            config={"train_config": {**base_train, "scheduler_type": "cosine"}},
        )
        self.assertIsInstance(res.models["all"], BaseSpectralModel1D)
        self.assertIn("learning_rate", res.histories["all"])

        with self.assertRaisesRegex(ValueError, "Unknown scheduler_type"):
            train_second_stage_models(
                datasets,
                criterion,
                config={"train_config": {**base_train, "scheduler_type": "bad"}},
            )

        with self.assertWarnsRegex(UserWarning, "no trained residual model"):
            bundle_unseen, ary_res_unseen = predict_second_stage_spectra(
                {"OtherRegion": res.models["all"]},
                bundle_pred_1st,
                config={"clamp_non_negative": True},
            )
        np.testing.assert_allclose(bundle_unseen.ary_intensity, bundle_pred_1st.ary_intensity)
        np.testing.assert_allclose(ary_res_unseen[np.isfinite(ary_res_unseen)], 0.0)

    def _enrich_bundle_for_all_film_encodings(
        self, bundle: SpectralDataBundle, quant_cfg: dict[str, Any]
    ) -> SpectralDataBundle:
        """Add timestamp, wafer, die coords, and Stage 3 raw quantification."""
        from utility.quantification import populate_bundle_quantification_columns

        df_meta = bundle.df_meta.copy()
        n_rows = len(df_meta)
        base_time = pd.Timestamp("2026-01-01T00:00:00Z")
        meas_ids = df_meta["measurement_id"].unique()
        time_map = {mid: base_time + pd.Timedelta(hours=4 * i) for i, mid in enumerate(meas_ids)}
        df_meta["time"] = df_meta["measurement_id"].map(time_map)
        df_meta["t7_code"] = "T7_001"
        df_meta["die_x"] = np.linspace(-75.0, 75.0, n_rows)
        df_meta["die_y"] = np.linspace(30.0, -30.0, n_rows)
        df_meta["die_z"] = np.linspace(-1.0, 1.0, n_rows)
        enriched = SpectralDataBundle(bundle.ary_intensity.copy(), bundle.ary_energy.copy(), df_meta).validate()
        return populate_bundle_quantification_columns(enriched, quant_cfg, tier="raw")

    def _all_enabled_film_overrides(self) -> dict[str, bool]:
        """Return dict enabling all 14 FiLMConfig encode_* flags."""
        return {
            "encode_die": True,
            "encode_die_position": True,
            "encode_tool": True,
            "encode_flux": True,
            "encode_time": True,
            "encode_t7_elapsed_time": True,
            "encode_energy": True,
            "encode_region": True,
            "encode_relative_intensity": True,
            "encode_elements": True,
            "encode_peak_positions": True,
            "encode_chemical_composition": True,
            "encode_thickness": True,
            "encode_temperature": True,
        }

    _cached_all_film: tuple[dict[str, Any], Any, SpectralDataBundle] | None = None

    def _make_stage5_and_stage10_for_all_film(
        self,
    ) -> tuple[dict[str, Any], Any, SpectralDataBundle]:
        """Build Stage 5 and quantified Stage 10 bundles with all FiLM cols."""
        if TestSecondStageEndToEnd._cached_all_film is not None:
            return TestSecondStageEndToEnd._cached_all_film
        import torch.nn as nn

        from models.inference import predict_spectra
        from utility.config_loader import load_config
        from utility.quantification import populate_bundle_quantification_columns
        from utility.stage_runners import run_stage5_preprocessing

        cfg = load_config("experiments/pmg_2nd_stage.yaml", validate=True)
        bundle_target, _ = self._bundles
        bundle_enriched = self._enrich_bundle_for_all_film_encodings(bundle_target, cfg["quantification"])
        s5 = run_stage5_preprocessing(bundle_enriched, cfg)
        stage10_raw = predict_spectra(
            models={"all": nn.Identity()},
            data=s5.bundle_standardized,
            config={
                "source_tool": "K4",
                "target_tool": "J5",
                "clamp_non_negative": True,
            },
            encoding_spec=s5.encoding_spec,
        )
        stage10_pred = populate_bundle_quantification_columns(stage10_raw, cfg["quantification"], tier="active")
        TestSecondStageEndToEnd._cached_all_film = (cfg, s5, stage10_pred)
        return cfg, s5, stage10_pred

    def test_stage11_all_14_film_encodings_end_to_end(self) -> None:
        """All 14 FiLMConfig encode_* flags work through Stage 5 -> 10 -> 11."""
        from models.residual_stage import run_stage11_residual_correction

        base_cfg, s5, stage10_pred = self._make_stage5_and_stage10_for_all_film()
        spec = s5.encoding_spec
        expected_in_dim = spec.num_dies + 2 * spec.num_tools + 3 * spec.num_regions + spec.num_elements + 12
        for unified_model in (True, False):
            with self.subTest(unified_model=unified_model):
                sec_cfg = {**base_cfg["second_stage"]}
                sec_cfg["enabled"] = True
                sec_cfg["unified_model"] = unified_model
                sec_cfg["train_config"] = {
                    **sec_cfg["train_config"],
                    "epochs": 1,
                    "batch_size": 4,
                    "verbose": False,
                    "use_film": True,
                }
                sec_cfg["film"] = {
                    **sec_cfg["film"],
                    **self._all_enabled_film_overrides(),
                }
                s11 = run_stage11_residual_correction(s5, stage10_pred, sec_cfg)
                self.assertTrue(s11.enabled)
                self.assertIsNotNone(s11.training_results_2nd)
                self.assertIsNotNone(s11.bundle_predicted_2nd)
                assert s11.training_results_2nd is not None
                assert s11.bundle_predicted_2nd is not None
                for model in s11.training_results_2nd.models.values():
                    self.assertEqual(model.film_gen.in_dim, expected_in_dim)
                pred_arr = s11.bundle_predicted_2nd.ary_intensity
                self.assertTrue(np.all(np.isfinite(pred_arr)))
                self.assertGreaterEqual(float(pred_arr.min()), 0.0)
                none_mask = (stage10_pred.df_meta["split_2nd_model"] == "none").to_numpy()
                np.testing.assert_allclose(pred_arr[none_mask], stage10_pred.ary_intensity[none_mask])

    def test_post_load_film_mutation_and_schema_dict_take_precedence(
        self,
    ) -> None:
        """Canonical second_stage.film overrides stale film_config or works standalone."""
        from models.residual_stage import run_stage11_residual_correction
        from schemas.training import SecondStageConfig

        cfg, s5, stage10_pred = self._make_stage5_and_stage10_for_all_film()

        # Mutate canonical second_stage.film without updating stale film_config.
        sec_mutated = dict(cfg["second_stage"])
        sec_mutated["train_config"] = {
            **sec_mutated["train_config"],
            "epochs": 1,
            "batch_size": 4,
            "verbose": False,
        }
        sec_mutated["film"] = {
            **sec_mutated["film"],
            "encode_flux": True,
            "encode_time": True,
            "encode_t7_elapsed_time": True,
            "encode_energy": True,
            "encode_relative_intensity": True,
            "encode_peak_positions": True,
            "encode_chemical_composition": True,
        }
        s11_mut = run_stage11_residual_correction(s5, stage10_pred, sec_mutated)
        assert s11_mut.training_results_2nd is not None
        expected_mut_dim = 2 + 1 + 1 + 1 + 2 + 1 + s5.encoding_spec.num_regions * 2
        self.assertEqual(
            s11_mut.training_results_2nd.models["all"].film_gen.in_dim,
            expected_mut_dim,
        )

        # Direct SecondStageConfig().model_dump() has no film_config key.
        sec_direct = SecondStageConfig(
            enabled=True,
            unified_model=True,
            splitting=cfg["second_stage"]["splitting"],
        ).model_dump()
        sec_direct["train_config"]["epochs"] = 1
        sec_direct["train_config"]["batch_size"] = 4
        sec_direct["train_config"]["verbose"] = False
        sec_direct["film"]["encode_energy"] = True
        sec_direct["quantification"] = cfg["quantification"]
        s11_dir = run_stage11_residual_correction(s5, stage10_pred, sec_direct)
        assert s11_dir.training_results_2nd is not None
        self.assertEqual(s11_dir.training_results_2nd.models["all"].film_gen.in_dim, 4)

    def test_standalone_encode_region_derives_index_without_mutating_columns(
        self,
    ) -> None:
        """Standalone encode_region=True derives region_index and preserves columns."""
        bundle_target, bundle_pred_1st = self._bundles
        self.assertNotIn("region_index", bundle_pred_1st.df_meta.columns)
        orig_cols = list(bundle_pred_1st.df_meta.columns)
        sec_cfg: dict[str, Any] = {
            "unified_model": True,
            "train_config": {
                "resnet_channel": 8,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": True,
                "learning_rate": 0.005,
                "epochs": 1,
                "batch_size": 4,
                "patience": 5,
                "verbose": False,
            },
            "film": {
                **_base_film_cfg(
                    encode_region=True,
                    encode_thickness=False,
                    encode_temperature=False,
                ),
                "num_regions": None,
            },
            "prediction": {"clamp_non_negative": True},
        }
        datasets = build_second_stage_datasets(bundle_target, bundle_pred_1st, config=sec_cfg)
        criterion = SpectralLoss({"w_mse": 1.0, "normalized_by_target_max": True})
        res = train_second_stage_models(datasets, criterion, config=sec_cfg)
        self.assertEqual(res.models["all"].film_gen.in_dim, 2)
        bundle_pred_2nd, _ = predict_second_stage_spectra(
            res.models,
            bundle_pred_1st,
            config={**sec_cfg["prediction"], "film": sec_cfg["film"]},
        )
        self.assertEqual(list(bundle_pred_2nd.df_meta.columns), orig_cols)

    def test_standalone_region_index_handles_alphabetically_earlier_unseen(
        self,
    ) -> None:
        """Standalone num_regions covers unseen regions sorting before trained ones."""
        bundle_target, bundle_pred_1st = self._bundles
        df_pred = bundle_pred_1st.df_meta.copy()
        extra_row = df_pred.iloc[[0]].copy()
        extra_row["region"] = "C1s"
        extra_row["split_2nd_model"] = "test"
        extra_row["spectrum_index"] = len(df_pred)
        df_pred_ext = pd.concat([df_pred, extra_row], ignore_index=True)
        ary_int_ext = np.vstack([bundle_pred_1st.ary_intensity, bundle_pred_1st.ary_intensity[:1]])
        ary_e_ext = np.vstack([bundle_pred_1st.ary_energy, bundle_pred_1st.ary_energy[:1]])
        bundle_ext = SpectralDataBundle(ary_int_ext, ary_e_ext, df_pred_ext).validate()
        sec_cfg: dict[str, Any] = {
            "unified_model": True,
            "train_config": {
                "resnet_channel": 8,
                "num_layers": 2,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": False,
                "padding_mode": "reflect",
                "use_film": True,
                "learning_rate": 0.005,
                "epochs": 1,
                "batch_size": 4,
                "patience": 5,
                "verbose": False,
            },
            "film": {
                **_base_film_cfg(
                    encode_region=True,
                    encode_thickness=False,
                    encode_temperature=False,
                ),
                "num_regions": None,
            },
            "prediction": {"clamp_non_negative": True},
        }
        datasets = build_second_stage_datasets(bundle_target, bundle_ext, config=sec_cfg)
        criterion = SpectralLoss({"w_mse": 1.0, "normalized_by_target_max": True})
        res = train_second_stage_models(datasets, criterion, config=sec_cfg)
        self.assertEqual(res.models["all"].film_gen.in_dim, 3)

    def test_stage11_rejects_split_none_in_active_2nd_stage_when_standardized(self) -> None:
        """Stage 11 fails fast when split=='none' intersects active split_2nd_model under RMS scaling."""
        from models.residual_stage import run_stage11_residual_correction
        from schemas.contracts import (
            DatasetEncodingSpec,
            Stage5PreprocessSummary,
            StandardizationResult,
        )

        bundle_target, bundle_pred_1st = self._bundles
        df_bad = bundle_target.df_meta.copy()
        df_bad.loc[df_bad.index[0], "split"] = "none"
        df_bad.loc[df_bad.index[0], "split_2nd_model"] = "train"
        bad_target = SpectralDataBundle(bundle_target.ary_intensity.copy(), bundle_target.ary_energy.copy(), df_bad)
        bad_pred = SpectralDataBundle(bundle_pred_1st.ary_intensity.copy(), bundle_pred_1st.ary_energy.copy(), df_bad)
        std_res = StandardizationResult(bundle=bad_target, enabled=True, rms=2.0)
        stage5 = Stage5PreprocessSummary(
            bundle_preprocessed=bad_target,
            bundle_normalized=bad_target,
            bundle_standardized=bad_target,
            normalization_mode="none",
            standardization=std_res,
            encoding_spec=DatasetEncodingSpec(
                num_dies=1,
                num_tools=2,
                num_regions=1,
                num_elements=1,
                die_index_mapping={0: 0},
                tool_index_mapping={"K4": 0, "J5": 1},
                region_index_mapping={"Ti2p": 0},
                element_index_mapping={"Ti": 0},
            ),
        )
        with self.assertRaisesRegex(ValueError, "split=='none'"):
            run_stage11_residual_correction(stage5, bad_pred, {"enabled": True})

    def test_residual_wrapper_fuse_for_eval_and_non_mutating_predict(self) -> None:
        """ResidualCorrectionWrapper fuses backbone BN without mutating caller model."""
        bundle_target, bundle_pred_1st = self._bundles
        model = ResidualCorrectionWrapper(
            16,
            {
                "resnet_channel": 8,
                "kernel_size": 3,
                "dropout": 0.0,
                "use_batch_norm": True,
                "padding_mode": "reflect",
                "use_film": False,
            },
        )
        x = torch.randn(4, 1, 16)
        model.train()
        _ = model(x)
        model.eval()
        orig_bns = sum(1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d))
        self.assertGreater(orig_bns, 0)
        fused = model.fuse_for_eval()
        self.assertEqual(sum(1 for m in fused.modules() if isinstance(m, torch.nn.BatchNorm1d)), 0)
        with torch.inference_mode():
            torch.testing.assert_close(model(x), fused(x), atol=1e-5, rtol=1e-5)

        out_bundle, _ = predict_second_stage_spectra(
            {"all": model},
            bundle_pred_1st,
            config={"clamp_non_negative": False, "bundle_target": bundle_target},
        )
        self.assertEqual(sum(1 for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)), orig_bns)
        self.assertEqual(len(out_bundle.df_meta), len(bundle_pred_1st.df_meta))


if __name__ == "__main__":
    unittest.main()
