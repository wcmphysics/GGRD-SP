"""Unit tests for utility/pseudo_measurement.py, material_profiles.py, and plots."""

import ast
import copy
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas.contracts import RaggedSpectralData
from utility.material_profiles import resolve_material_region_profile
from utility.pseudo_measurement import (
    _calculate_shirley_step,
    _synthesize_regional_spectrum,
    build_pseudo_measurement_metadata,
    evaluate_tool_energy_calibration,
    generate_pseudo_measurements,
    get_default_measurement_config,
    interpolate_ragged_spectra_to_common_grids,
    invert_tool_energy_calibration,
    pad_ragged_spectra_to_bundle,
    pseudo_voigt,
    synthesize_fluctuated_raw_spectra,
)


def _single_material_cfg(
    *,
    material: str = "TiAlC",
    recipe: str = "RCP_NMG_A",
    active_regions: list[str] | None = None,
    recipe_regions: dict[str, tuple[float, float]] | None = None,
    tool_counts: dict[str, int] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a compact canonical data_generation config for unit tests."""
    regs = active_regions or ["Al2p", "Ti2p", "O1s", "C1s", "Cl2p"]
    default_bounds = {
        "Al2p": (70.0, 78.0),
        "Ti2p": (452.0, 470.0),
        "O1s": (526.0, 536.0),
        "C1s": (280.0, 292.0),
        "Cl2p": (196.0, 206.0),
        "N1s": (394.0, 404.0),
        "Si2p": (97.0, 107.0),
        "Hf4f": (13.0, 23.0),
    }
    rcp_map = recipe_regions or {r: default_bounds[r] for r in regs}
    counts = tool_counts if tool_counts is not None else {"J4": 2, "J5": 2}
    cfg: dict[str, Any] = {
        "materials": {material: {"regions": regs}},
        "recipes": {recipe: rcp_map},
        "material_recipes": {material: {recipe: counts}},
    }
    cfg.update(overrides)
    return cfg


class TestPseudoMeasurementGeneration(unittest.TestCase):
    """Test suite for multi-material, recipe-driven pseudo-measurement generation."""

    def test_default_shapes_and_invariants(self) -> None:
        """Verify default multi-material config generates exact shapes and grids."""
        cfg = get_default_measurement_config()
        cfg["n_die"] = 2
        cfg["n_points"] = 32
        ary_intensity, ary_energy, meta_df = generate_pseudo_measurements(cfg)

        expected_total = sum(
            sum(tool_counts.values()) * cfg["n_die"] * len(cfg["recipes"][rcp])
            for rcp_map in cfg["material_recipes"].values()
            for rcp, tool_counts in rcp_map.items()
        )
        self.assertEqual(ary_intensity.shape, (expected_total, 32))
        self.assertEqual(ary_energy.shape, (expected_total, 32))
        self.assertEqual(len(meta_df), expected_total)
        self.assertTrue(np.all(ary_intensity >= 0.0))
        self.assertIn("recipe", meta_df.columns)
        self.assertEqual(set(meta_df["material"].unique()), {"TiAlC", "TiN", "HfO2"})

        # Ascending energy grid must be identical within each (recipe, region)
        for (_recipe, _region), grp in meta_df.groupby(["recipe", "region"]):
            indices = grp["spectrum_index"].to_numpy(dtype=int)
            first_be = ary_energy[indices[0]]
            self.assertTrue(np.all(np.diff(first_be) > 0))
            for idx in indices[1:]:
                np.testing.assert_array_equal(ary_energy[idx], first_be)

    def test_material_specific_peak_physics(self) -> None:
        """Verify TiAlC vs TiN vs HfO2 exhibit distinct chemical-state peaks."""
        cfg = {
            "materials": {
                "TiAlC": {"regions": ["Ti2p", "C1s", "O1s"]},
                "TiN": {"regions": ["Ti2p", "N1s", "C1s", "O1s"]},
                "HfO2": {"regions": ["Hf4f", "O1s", "C1s"]},
            },
            "recipes": {
                "RCP_TI": {
                    "Ti2p": (451.0, 469.0),
                    "C1s": (280.0, 292.0),
                    "O1s": (526.0, 536.0),
                },
                "RCP_HF": {
                    "Hf4f": (13.0, 23.0),
                    "O1s": (526.0, 536.0),
                    "C1s": (280.0, 292.0),
                },
            },
            "material_recipes": {
                "TiAlC": {"RCP_TI": {"J4": 1}},
                "TiN": {"RCP_TI": {"J4": 1}},
                "HfO2": {"RCP_HF": {"J4": 1}},
            },
            "n_die": 1,
            "n_points": 200,
            "die_repeatability_std": 0.0,
            "noise_relative_std": 0.0,
            "shirley_background": {"enabled": False},
            "seed": 42,
        }
        ary_i, ary_e, meta = generate_pseudo_measurements(cfg)

        # Ti2p: TiAlC has Ti-Al/Ti-C near 453.8-454.8 eV; TiN peaks at ~455.2 eV
        idx_tialc_ti = int(
            meta[(meta["material"] == "TiAlC") & (meta["region"] == "Ti2p")][
                "spectrum_index"
            ].iloc[0]
        )
        idx_tin_ti = int(
            meta[(meta["material"] == "TiN") & (meta["region"] == "Ti2p")][
                "spectrum_index"
            ].iloc[0]
        )
        be_ti = ary_e[idx_tialc_ti]
        peak_e_tialc = float(be_ti[np.argmax(ary_i[idx_tialc_ti])])
        peak_e_tin = float(be_ti[np.argmax(ary_i[idx_tin_ti])])
        self.assertLess(peak_e_tialc, peak_e_tin)

        # C1s: TiAlC has Ti-C carbide peak near 281.8 eV; TiN and HfO2 do not
        idx_tialc_c = int(
            meta[(meta["material"] == "TiAlC") & (meta["region"] == "C1s")][
                "spectrum_index"
            ].iloc[0]
        )
        idx_tin_c = int(
            meta[(meta["material"] == "TiN") & (meta["region"] == "C1s")][
                "spectrum_index"
            ].iloc[0]
        )
        be_c = ary_e[idx_tialc_c]
        carbide_idx = int(np.argmin(np.abs(be_c - 281.8)))
        self.assertGreater(
            ary_i[idx_tialc_c, carbide_idx] / np.max(ary_i[idx_tialc_c]),
            ary_i[idx_tin_c, carbide_idx] / np.max(ary_i[idx_tin_c]) * 3.0,
        )

        # Hf4f: HfO2 has strong doublet peaks near 17.0 and 18.7 eV
        idx_hf = int(
            meta[(meta["material"] == "HfO2") & (meta["region"] == "Hf4f")][
                "spectrum_index"
            ].iloc[0]
        )
        be_hf = ary_e[idx_hf]
        self.assertAlmostEqual(float(be_hf[np.argmax(ary_i[idx_hf])]), 17.0, delta=0.3)

    def test_absent_region_generates_scaled_background_noise(self) -> None:
        """Verify probing a region absent from a material produces flat continuum + noise."""
        cfg = _single_material_cfg(
            material="HfO2",
            recipe="RCP_HK_A",
            active_regions=["Hf4f", "O1s"],
            recipe_regions={
                "Hf4f": (13.0, 23.0),
                "O1s": (526.0, 536.0),
                "Ti2p": (452.0, 470.0),
            },
            tool_counts={"J4": 1, "J5": 1},
            tool_offsets={
                "J4": {"shift_coefficient_ranges": [[0.0, 0.0]], "scale": 1000.0},
                "J5": {"shift_coefficient_ranges": [[0.5, 0.5]], "scale": 2000.0},
            },
            n_die=1,
            n_points=100,
            die_repeatability_std=0.0,
            noise_relative_std=0.0,
            background_relative_strength=0.5,
            shirley_background={"enabled": True, "step_ratio": 0.15},
            seed=42,
        )
        ary_i, _, meta = generate_pseudo_measurements(cfg)
        j4_bg_idx = int(
            meta[(meta["tool"] == "J4") & (meta["region"] == "Ti2p")][
                "spectrum_index"
            ].iloc[0]
        )
        j5_bg_idx = int(
            meta[(meta["tool"] == "J5") & (meta["region"] == "Ti2p")][
                "spectrum_index"
            ].iloc[0]
        )
        # With zero noise, absent region is flat at 0.5 * total_scale (no Shirley step)
        j4_scale = float(meta.loc[j4_bg_idx, "scale_total"])
        j5_scale = float(meta.loc[j5_bg_idx, "scale_total"])
        np.testing.assert_allclose(ary_i[j4_bg_idx], 0.5 * j4_scale, rtol=1e-6)
        np.testing.assert_allclose(ary_i[j5_bg_idx], 0.5 * j5_scale, rtol=1e-6)

    def test_recipe_energy_ranges_and_per_group_tool_counts(self) -> None:
        """Verify distinct recipe energy windows, asymmetric counts, and 5-part IDs."""
        cfg = {
            "materials": {"TiAlC": {"regions": ["Ti2p", "O1s"]}},
            "recipes": {
                "RCP_NMG_A": {"Ti2p": (452.0, 470.0), "O1s": (526.0, 536.0)},
                "RCP_NMG_B": {"Ti2p": (450.0, 466.0)},
            },
            "material_recipes": {
                "TiAlC": {
                    "RCP_NMG_A": {"J4": 3, "J5": 2},
                    "RCP_NMG_B": {"J4": 2, "J5": 0},
                }
            },
            "n_die": 1,
            "n_points": 80,
            "seed": 42,
        }
        ary_i, ary_e, meta = generate_pseudo_measurements(cfg)
        # (3+2)*2 + (2+0)*1 = 12 spectra
        self.assertEqual(len(meta), 12)
        self.assertEqual(ary_i.shape, (12, 80))

        ids_a_j4 = sorted(
            meta[(meta["recipe"] == "RCP_NMG_A") & (meta["tool"] == "J4")][
                "measurement_id"
            ].unique()
        )
        self.assertEqual(
            ids_a_j4,
            [
                "TiAlC-RCP_NMG_A-M-J4-00000",
                "TiAlC-RCP_NMG_A-M-J4-00001",
                "TiAlC-RCP_NMG_A-M-J4-00002",
            ],
        )
        # Recipe B has 0 J5 sessions
        self.assertTrue(
            meta[(meta["recipe"] == "RCP_NMG_B") & (meta["tool"] == "J5")].empty
        )
        # Same region Ti2p has different energy bounds per recipe
        idx_a = int(
            meta[(meta["recipe"] == "RCP_NMG_A") & (meta["region"] == "Ti2p")][
                "spectrum_index"
            ].iloc[0]
        )
        idx_b = int(
            meta[(meta["recipe"] == "RCP_NMG_B") & (meta["region"] == "Ti2p")][
                "spectrum_index"
            ].iloc[0]
        )
        self.assertAlmostEqual(float(ary_e[idx_a, 0]), 452.0)
        self.assertAlmostEqual(float(ary_e[idx_a, -1]), 470.0)
        self.assertAlmostEqual(float(ary_e[idx_b, 0]), 450.0)
        self.assertAlmostEqual(float(ary_e[idx_b, -1]), 466.0)

    def test_tool_offsets_decay_and_die_zones(self) -> None:
        """Verify tool scale ratios, time decay / maintenance jumps, and die hierarchy."""
        config = _single_material_cfg(
            tool_counts={"J4": 4, "J5": 4},
            n_points=16,
            interval_hours_range=(36.0, 48.0),
            maintenance_interval_days=15.0,
            die_repeatability_std=0.0,
            seed=42,
        )
        _, _, meta_df = generate_pseudo_measurements(config)

        computed = meta_df["scale_tool"] * meta_df["scale_time"] * meta_df["scale_die"]
        np.testing.assert_allclose(meta_df["scale_total"], computed, rtol=1e-5)

        j4_dies = (
            meta_df[meta_df["tool"] == "J4"]
            .drop_duplicates(subset=["die"])
            .set_index("die")
        )
        center_s = j4_dies.loc[0, "scale_die"]
        mid_s = [j4_dies.loc[d, "scale_die"] for d in (5, 6, 7, 8)]
        edge_s = [j4_dies.loc[d, "scale_die"] for d in (1, 2, 3, 4)]
        self.assertTrue(all(center_s > s for s in mid_s))
        self.assertGreater(min(mid_s), max(edge_s))

    def test_region_relative_strengths_and_t7_distribution(self) -> None:
        """Verify regional peak strength proportionality and t7_code grouping."""
        strengths = {"Al2p": 5.0, "Ti2p": 7.0, "O1s": 10.0, "C1s": 8.0, "Cl2p": 1.0}
        cfg = _single_material_cfg(
            tool_counts={"J4": 6, "J5": 6},
            measurements_per_t7_code=3,
            n_die=2,
            n_points=128,
            die_variation_std=0.0,
            noise_relative_std=0.0,
            shirley_background={"enabled": False},
            seed=42,
        )
        cfg["materials"]["TiAlC"]["relative_strengths"] = strengths
        ary_i, _, meta_df = generate_pseudo_measurements(cfg)

        die0 = meta_df[
            (meta_df["measurement_id"] == "TiAlC-RCP_NMG_A-M-J4-00000")
            & (meta_df["die"] == 0)
        ]
        max_vals = {
            row["region"]: float(np.max(ary_i[int(row["spectrum_index"])]))
            for _, row in die0.iterrows()
        }
        self.assertAlmostEqual(max_vals["Ti2p"] / max_vals["Cl2p"], 7.0, delta=0.05)
        self.assertAlmostEqual(max_vals["O1s"] / max_vals["Cl2p"], 10.0, delta=0.05)

        j4_t7 = (
            meta_df[meta_df["tool"] == "J4"]
            .drop_duplicates(subset=["measurement_id"])["t7_code"]
            .tolist()
        )
        self.assertEqual(j4_t7, ["T7_001"] * 3 + ["T7_002"] * 3)

    def test_shirley_background_invariants_and_overrides(self) -> None:
        """Verify Shirley elevation, monotonicity, disablement, and per-region overrides."""
        base = _single_material_cfg(
            active_regions=["Ti2p", "Cl2p"],
            tool_counts={"J4": 1},
            n_die=1,
            noise_relative_std=0.0,
            seed=42,
        )
        ary_en, _, meta_en = generate_pseudo_measurements(
            {**base, "shirley_background": {"enabled": True, "step_ratio": 0.15}}
        )
        ary_dis, _, _ = generate_pseudo_measurements(
            {**base, "shirley_background": {"enabled": False, "step_ratio": 0.15}}
        )
        ary_zero, _, _ = generate_pseudo_measurements(
            {**base, "shirley_background": {"enabled": True, "step_ratio": 0.0}}
        )
        np.testing.assert_allclose(ary_dis, ary_zero, atol=1e-12)

        ti_idx = int(meta_en[meta_en["region"] == "Ti2p"]["spectrum_index"].iloc[0])
        step = ary_en[ti_idx] - ary_dis[ti_idx]
        self.assertTrue(np.all(np.diff(step) >= -1e-12))
        self.assertGreater(step[-1] - step[0], 0.0)

        # Per-region shirley_enabled override inside material spec
        custom_cfg = copy.deepcopy(base)
        ti_profile = resolve_material_region_profile("TiAlC", "Ti2p")
        ti_profile["shirley_enabled"] = False
        custom_cfg["materials"]["TiAlC"]["region_profiles"] = {"Ti2p": ti_profile}
        ary_ov, _, meta_ov = generate_pseudo_measurements(
            {**custom_cfg, "shirley_background": {"enabled": True, "step_ratio": 0.10}}
        )
        ary_ov_dis, _, _ = generate_pseudo_measurements(
            {**custom_cfg, "shirley_background": {"enabled": False}}
        )
        ti_ov = int(meta_ov[meta_ov["region"] == "Ti2p"]["spectrum_index"].iloc[0])
        cl_ov = int(meta_ov[meta_ov["region"] == "Cl2p"]["spectrum_index"].iloc[0])
        np.testing.assert_allclose(ary_ov[ti_ov], ary_ov_dis[ti_ov], atol=1e-12)
        self.assertGreater(ary_ov[cl_ov][-1] - ary_ov_dis[cl_ov][-1], 0.0)

    def test_shirley_descending_and_degenerate_grids(self) -> None:
        """Verify Shirley helper handles descending energy and degenerate inputs."""
        e_asc = np.linspace(50.0, 60.0, 100)
        e_desc = e_asc[::-1]
        profile = {
            "peaks": [{"center": 55.0, "amplitude": 100.0, "fwhm": 1.2, "eta": 0.3}],
            "baseline": 0.0,
        }
        params = {
            "tool_shift_coefficients": (0.0,),
            "total_scale": 1.0,
            "noise_relative_std": 0.0,
            "shirley_background": {"enabled": True, "step_ratio": 0.10},
        }
        spec_asc = _synthesize_regional_spectrum(
            e_asc, profile, params, np.random.default_rng(42)
        )
        spec_desc = _synthesize_regional_spectrum(
            e_desc, profile, params, np.random.default_rng(42)
        )
        np.testing.assert_allclose(spec_desc, spec_asc[::-1], atol=1e-12)
        np.testing.assert_allclose(
            _calculate_shirley_step(e_asc, np.zeros_like(e_asc), 0.10), 0.0
        )
        np.testing.assert_allclose(
            _calculate_shirley_step(np.array([50.0]), np.array([10.0]), 0.10), 0.0
        )

    def test_defensive_error_handling(self) -> None:
        """Table-driven test for invalid generator configuration parameters."""
        error_configs = [
            ("negative count", _single_material_cfg(tool_counts={"J4": -1})),
            ("all zero counts", _single_material_cfg(tool_counts={"J4": 0, "J5": 0})),
            ("invalid n_points", _single_material_cfg(n_points=1)),
            ("invalid intervals", _single_material_cfg(interval_hours_range=(24.0, 4.0))),
            ("non-positive t7", _single_material_cfg(measurements_per_t7_code=0)),
            ("non-positive bg strength", _single_material_cfg(background_relative_strength=0.0)),
            ("hyphen in material", _single_material_cfg(material="Ti-AlC")),
            ("hyphen in recipe", _single_material_cfg(recipe="RCP-NMG-A")),
            ("underscore in tool", _single_material_cfg(tool_counts={"J_4": 1})),
            ("negative shirley step", _single_material_cfg(shirley_background={"step_ratio": -0.1})),
            ("excessive shirley step", _single_material_cfg(shirley_background={"step_ratio": 1.5})),
            ("unknown material region", _single_material_cfg(material="TiN", active_regions=["Al2p"])),
            ("non-positive thickness", _single_material_cfg(wafer_properties={"thickness_range": (0.0, 3.0)})),
            ("inverted thickness", _single_material_cfg(wafer_properties={"thickness_range": (5.0, 2.0)})),
            ("inverted temperature", _single_material_cfg(wafer_properties={"temperature_range": (400.0, 300.0)})),
        ]
        for name, cfg in error_configs:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    generate_pseudo_measurements(cfg)

        with self.assertRaises(ValueError):
            pseudo_voigt(
                np.linspace(70, 78, 10),
                {"center": 72.0, "amplitude": 10.0, "fwhm": 0.0},
            )

    def test_wafer_properties_defaults_and_overrides(self) -> None:
        """Verify wafer thickness and temperature defaults and overrides."""
        _, _, meta_default = generate_pseudo_measurements(
            _single_material_cfg(tool_counts={"J4": 3, "J5": 3}, n_die=3, seed=42)
        )
        np.testing.assert_allclose(meta_default["thickness"], 3.0)
        np.testing.assert_allclose(meta_default["temperature"], 350.0)

        cfg = {
            "materials": {
                "TiAlC": {"regions": ["Ti2p", "O1s"]},
                "TiN": {
                    "regions": ["Ti2p", "O1s"],
                    "wafer_properties": {
                        "thickness_range": (0.5, 6.0),
                        "temperature_range": (250.0, 500.0),
                    },
                },
            },
            "recipes": {"RCP": {"Ti2p": (452.0, 470.0), "O1s": (526.0, 536.0)}},
            "material_recipes": {
                "TiAlC": {"RCP": {"J4": 3, "J5": 3}},
                "TiN": {"RCP": {"J4": 4, "J5": 4}},
            },
            "n_die": 3,
            "seed": 123,
        }
        ary_i1, ary_e1, meta1 = generate_pseudo_measurements(cfg)
        ary_i2, ary_e2, meta2 = generate_pseudo_measurements(cfg)
        np.testing.assert_array_equal(ary_i1, ary_i2)
        np.testing.assert_array_equal(ary_e1, ary_e2)
        pd.testing.assert_frame_equal(meta1, meta2)

        # QC material (TiAlC) stays at defaults
        qc_rows = meta1[meta1["material"] == "TiAlC"]
        np.testing.assert_allclose(qc_rows["thickness"], 3.0)
        np.testing.assert_allclose(qc_rows["temperature"], 350.0)

        # EXP material (TiN) varies across measurements, constant per die
        exp_rows = meta1[meta1["material"] == "TiN"]
        self.assertTrue(((exp_rows["thickness"] >= 0.5) & (exp_rows["thickness"] <= 6.0)).all())
        self.assertTrue(((exp_rows["temperature"] >= 250.0) & (exp_rows["temperature"] <= 500.0)).all())
        self.assertGreater(exp_rows["thickness"].nunique(), 1)
        self.assertGreater(exp_rows["temperature"].nunique(), 1)
        for _, grp in meta1.groupby("measurement_id"):
            self.assertEqual(grp["thickness"].nunique(), 1)
            self.assertEqual(grp["temperature"].nunique(), 1)

    def test_die_xy_coordinates_bounds_jitter_and_determinism(self) -> None:
        """Verify die_x/die_y lie in [-150, 150], share per die, and jitter."""
        cfg = _single_material_cfg(tool_counts={"J4": 4, "J5": 4}, n_die=3, seed=77)
        _, _, meta1 = generate_pseudo_measurements(cfg)
        _, _, meta2 = generate_pseudo_measurements(cfg)

        for col in ("die_x", "die_y"):
            self.assertIn(col, meta1.columns)
            self.assertTrue(((meta1[col] >= -150.0) & (meta1[col] <= 150.0)).all())
            np.testing.assert_array_equal(meta1[col].to_numpy(), meta2[col].to_numpy())

        # All regions within the same (measurement_id, die) share coordinates.
        for _, grp in meta1.groupby(["measurement_id", "die"]):
            self.assertEqual(grp["die_x"].nunique(), 1)
            self.assertEqual(grp["die_y"].nunique(), 1)

        # Across measurements, each die clusters within +-0.75 mm of its center.
        per_die = meta1.drop_duplicates(subset=["measurement_id", "die"])
        for _, grp in per_die.groupby("die"):
            self.assertGreater(grp["die_x"].nunique(), 1)
            self.assertGreater(grp["die_y"].nunique(), 1)
            self.assertLessEqual(grp["die_x"].max() - grp["die_x"].min(), 1.500001)
            self.assertLessEqual(grp["die_y"].max() - grp["die_y"].min(), 1.500001)

    def test_four_step_stage1_pipeline_fixed_delta_e_and_n_points(self) -> None:
        """Verify recipe-region point counts, per-row boundary jitter, spline, and NaN pad."""
        cfg: dict[str, Any] = {
            "materials": {
                "TiAlC": {
                    "regions": ["Ti2p", "O1s", "C1s", "Si2p"],
                    "wafer_properties": {
                        "thickness_range": (1.0, 5.0),
                        "temperature_range": (300.0, 450.0),
                    },
                },
                "TiN": {"regions": ["Ti2p", "O1s", "C1s", "Si2p"]},
            },
            "recipes": {
                "RCP_SHARED": {
                    "Ti2p": (452.0, 470.0),
                    "O1s": (526.0, 536.0),
                    "C1s": (280.0, 292.0),
                    "Si2p": (97.0, 107.0),
                },
            },
            "material_recipes": {
                "TiAlC": {"RCP_SHARED": {"J4": 3, "J5": 3}},
                "TiN": {"RCP_SHARED": {"J4": 2, "J5": 2}},
            },
            "n_die": 2,
            "n_points": 120,
            "region_point_variation_ratio": 0.25,
            "boundary_fluctuation_ev": 1.0,
            "delta_e_ev": 0.10,
            "noise_relative_std": 0.0,
            "seed": 2026,
        }

        # Step 1: per-(recipe, region) raw point counts and wafer metadata.
        plan = build_pseudo_measurement_metadata(cfg)
        self.assertIn("thickness", plan.df_meta.columns)
        self.assertIn("temperature", plan.df_meta.columns)
        self.assertGreater(
            plan.df_meta[plan.df_meta["material"] == "TiAlC"]["thickness"].nunique(),
            1,
        )
        raw_counts = dict(plan.recipe_region_n_points)
        self.assertGreater(len(set(raw_counts.values())), 1)
        for count in raw_counts.values():
            self.assertGreaterEqual(count, 90)
            self.assertLessEqual(count, 150)
        for (rcp, reg), grp in plan.df_meta.groupby(["recipe", "region"]):
            self.assertEqual(grp["n_points"].nunique(), 1)
            self.assertEqual(int(grp["n_points"].iloc[0]), raw_counts[(str(rcp), str(reg))])

        # Step 2: independent per-row < 1 eV boundary fluctuations at fixed raw length.
        fluct = synthesize_fluctuated_raw_spectra(plan, cfg)
        for (rcp, reg), grp in fluct.df_meta.groupby(["recipe", "region"]):
            idxs = grp["spectrum_index"].to_numpy(dtype=int)
            nom_lo, nom_hi = cfg["recipes"][str(rcp)][str(reg)]
            starts = [float(fluct.energies[i][0]) for i in idxs]
            ends = [float(fluct.energies[i][-1]) for i in idxs]
            self.assertGreater(len(set(starts)), 1)
            self.assertGreater(len(set(ends)), 1)
            self.assertTrue(all(nom_lo - 0.5 <= s <= nom_lo + 0.5 for s in starts))
            self.assertTrue(all(nom_hi - 0.5 <= e <= nom_hi + 0.5 for e in ends))
            self.assertTrue(
                all(len(fluct.energies[i]) == raw_counts[(str(rcp), str(reg))] for i in idxs)
            )

        # Step 3 (fixed delta_e_ev): overlap [max(starts), min(ends)] + cubic spline.
        interp_de = interpolate_ragged_spectra_to_common_grids(fluct, cfg)
        for (_rcp, _reg), grp in interp_de.df_meta.groupby(["recipe", "region"]):
            idxs = grp["spectrum_index"].to_numpy(dtype=int)
            exp_start = max(float(fluct.energies[i][0]) for i in idxs)
            exp_end = min(float(fluct.energies[i][-1]) for i in idxs)
            ref_grid = interp_de.energies[idxs[0]]
            self.assertAlmostEqual(float(ref_grid[0]), exp_start, places=12)
            self.assertLessEqual(float(ref_grid[-1]), exp_end + 1e-9)
            np.testing.assert_allclose(np.diff(ref_grid), 0.10, rtol=1e-6, atol=1e-9)
            for i in idxs[1:]:
                np.testing.assert_array_equal(interp_de.energies[i], ref_grid)

        # Verify spline accuracy against exact analytic evaluation on common grid.
        ti_row = interp_de.df_meta[
            (interp_de.df_meta["material"] == "TiN")
            & (interp_de.df_meta["tool"] == "J4")
            & (interp_de.df_meta["region"] == "Ti2p")
        ].iloc[0]
        ti_idx = int(ti_row["spectrum_index"])
        ti_grid = interp_de.energies[ti_idx]
        ti_profile = resolve_material_region_profile("TiN", "Ti2p")
        from utility.material_profiles import (
            compute_intrinsic_profile_max,
            resolve_material_region_strength,
        )

        reg_factor = resolve_material_region_strength(
            "TiN", "Ti2p"
        ) / compute_intrinsic_profile_max(ti_profile)
        exact_ti = _synthesize_regional_spectrum(
            ti_grid,
            ti_profile,
            {
                "tool_shift_coefficients": (0.0,),
                "total_scale": float(ti_row["scale_total"]) * reg_factor,
                "noise_relative_std": 0.0,
                "shirley_background": {"enabled": True, "step_ratio": 0.10},
            },
            np.random.default_rng(0),
        )
        np.testing.assert_allclose(
            interp_de.intensities[ti_idx], exact_ti, rtol=2e-3, atol=1e-2
        )

        # Step 4: NaN right-padding matches generate_pseudo_measurements exactly.
        bundle = pad_ragged_spectra_to_bundle(interp_de)
        direct = generate_pseudo_measurements(cfg)
        np.testing.assert_array_equal(bundle.ary_intensity, direct.ary_intensity)
        np.testing.assert_array_equal(bundle.ary_energy, direct.ary_energy)
        pd.testing.assert_frame_equal(bundle.df_meta, direct.df_meta)

        # Step 3 (delta_e_ev=None): uniform n_points per region without NaN tail.
        cfg_npts = {**cfg, "delta_e_ev": None}
        interp_npts = interpolate_ragged_spectra_to_common_grids(fluct, cfg_npts)
        bundle_npts = pad_ragged_spectra_to_bundle(interp_npts)
        self.assertEqual(bundle_npts.ary_intensity.shape[1], 120)
        self.assertTrue(np.all(np.isfinite(bundle_npts.ary_intensity)))

    def test_stage1_variation_validation_and_main_explicit_calls(self) -> None:
        """Verify validation of new Stage 1 parameters and 4 explicit main.py calls."""
        bad_cases = [
            ("negative ratio", _single_material_cfg(region_point_variation_ratio=-0.1)),
            ("ratio >= 1", _single_material_cfg(region_point_variation_ratio=1.0)),
            ("bool ratio", _single_material_cfg(region_point_variation_ratio=True)),
            (
                "small n_points with ratio > 0",
                _single_material_cfg(n_points=3, region_point_variation_ratio=0.25),
            ),
            ("negative fluctuation", _single_material_cfg(boundary_fluctuation_ev=-0.2)),
            ("bool fluctuation", _single_material_cfg(boundary_fluctuation_ev=False)),
            ("bool seed", _single_material_cfg(seed=True)),
            ("negative seed", _single_material_cfg(seed=-1)),
            (
                "fluctuation >= span",
                _single_material_cfg(
                    active_regions=["Al2p"],
                    recipe_regions={"Al2p": (70.0, 78.0)},
                    boundary_fluctuation_ev=8.0,
                ),
            ),
        ]
        for label, bad_cfg in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    generate_pseudo_measurements(bad_cfg)

        # Verify large delta_e_ev (> 1 eV) rounding tolerance and duplicate df_meta index.
        dup_idx_ragged = RaggedSpectralData(
            intensities=(
                np.linspace(1.0, 5.0, 5),
                np.linspace(2.0, 6.0, 8),
            ),
            energies=(
                np.linspace(100.0, 120.0 - 4e-9, 5),
                np.linspace(200.0, 230.0, 8),
            ),
            df_meta=pd.DataFrame(
                {
                    "spectrum_index": [0, 1],
                    "measurement_id": ["M0", "M0"],
                    "recipe": ["RCP", "RCP"],
                    "die": [0, 0],
                    "region": ["R_A", "R_B"],
                    "n_points": [5, 8],
                },
                index=[0, 0],
            ),
        ).validate()
        aligned_dup = interpolate_ragged_spectra_to_common_grids(
            dup_idx_ragged, {"delta_e_ev": 5.0}
        )
        self.assertEqual(aligned_dup.df_meta["n_points"].tolist(), [5, 7])
        for bad_interp_cfg in (
            {"n_points": 10.5},
            {"n_points": None},
            {"delta_e_ev": "abc"},
            {"delta_e_ev": False},
        ):
            with self.assertRaises(ValueError):
                interpolate_ragged_spectra_to_common_grids(
                    dup_idx_ragged, bad_interp_cfg
                )

        # Disjoint raw energy grids fail fast during Step 3 overlap computation.
        disjoint = RaggedSpectralData(
            intensities=(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])),
            energies=(np.array([10.0, 11.0, 12.0]), np.array([13.0, 14.0, 15.0])),
            df_meta=pd.DataFrame(
                {
                    "spectrum_index": [0, 1],
                    "measurement_id": ["M0", "M1"],
                    "recipe": ["RCP", "RCP"],
                    "die": [0, 0],
                    "region": ["O1s", "O1s"],
                    "n_points": [3, 3],
                }
            ),
        ).validate()
        with self.assertRaisesRegex(ValueError, "overlap energy range"):
            interpolate_ragged_spectra_to_common_grids(disjoint, {"n_points": 5})

        # Verify main.py explicitly invokes all 4 descriptive Stage 1 runners in order.
        main_path = Path(__file__).resolve().parents[2] / "main.py"
        tree = ast.parse(main_path.read_text(encoding="utf-8"))
        stage1_calls: list[str] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr.startswith("run_stage1_")
            ):
                stage1_calls.append(node.func.attr)
        self.assertEqual(
            stage1_calls,
            [
                "run_stage1_recipe_region_metadata",
                "run_stage1_fluctuated_raw_spectra",
                "run_stage1_spline_grid_interpolation",
                "run_stage1_nan_padding",
            ],
        )

    def test_polynomial_calibration_inversion_and_energy_axis_warp(self) -> None:
        """Verify inversion precision, energy-dependent shifts, and FWHM scaling."""
        energy_asc = np.linspace(10.0, 900.0, 200)
        energy_desc = energy_asc[::-1]
        for coeffs in (
            (0.4,),
            (0.2, 1.5),
            (0.15, -0.8, 0.25),
            (-0.1, 1.2, -0.2, 0.05),
        ):
            with self.subTest(coeffs=coeffs):
                for grid in (energy_asc, energy_desc):
                    warped = evaluate_tool_energy_calibration(grid, coeffs)
                    recovered = invert_tool_energy_calibration(warped, coeffs)
                    np.testing.assert_allclose(
                        recovered, grid, rtol=1e-12, atol=1e-12
                    )
        # High-degree and tight-vertex monotonic polynomials must invert cleanly.
        coeffs_quartic = (0.0, 0.0, 0.0, 0.0, 10000.0)
        warped_q = evaluate_tool_energy_calibration(energy_asc, coeffs_quartic)
        recovered_q = invert_tool_energy_calibration(warped_q, coeffs_quartic)
        np.testing.assert_allclose(
            recovered_q, energy_asc, rtol=1e-12, atol=1e-12
        )
        energy_tight = np.linspace(0.0, 1500.0, 301)
        coeffs_tight = (0.0, 0.0, -316.0)
        warped_t = evaluate_tool_energy_calibration(energy_tight, coeffs_tight)
        recovered_t = invert_tool_energy_calibration(warped_t, coeffs_tight)
        np.testing.assert_allclose(
            recovered_t, energy_tight, rtol=1e-10, atol=1e-10
        )
        # Non-monotonic polynomial and non-finite inputs must fail fast.
        with self.assertRaisesRegex(ValueError, "derivative"):
            invert_tool_energy_calibration(np.array([500.0]), (0.0, -1200.0))
        with self.assertRaisesRegex(ValueError, "finite"):
            invert_tool_energy_calibration(np.array([np.nan]), (1.0,))
        with self.assertRaisesRegex(ValueError, "finite"):
            invert_tool_energy_calibration(np.array([500.0, np.inf]), (0.0, 1.0))

        # Verify peak centers move to g(center) and FWHM stretches by g'(center).
        true_center = 500.0
        true_fwhm = 2.0
        coeffs_lin = (0.1, 20.0)
        e_dense = np.linspace(490.0, 530.0, 4001)
        profile = {
            "peaks": [
                {
                    "center": true_center,
                    "amplitude": 100.0,
                    "fwhm": true_fwhm,
                    "eta": 0.3,
                }
            ],
            "baseline": 0.0,
        }
        warped_spec = _synthesize_regional_spectrum(
            e_dense,
            profile,
            {
                "tool_shift_coefficients": coeffs_lin,
                "total_scale": 1.0,
                "noise_relative_std": 0.0,
                "shirley_background": {"enabled": False},
            },
        )
        expected_center = float(
            evaluate_tool_energy_calibration(np.array([true_center]), coeffs_lin)[0]
        )
        observed_center = float(e_dense[np.argmax(warped_spec)])
        self.assertAlmostEqual(observed_center, expected_center, delta=0.02)
        half_max = 0.5 * float(np.max(warped_spec))
        above_half = e_dense[warped_spec >= half_max]
        observed_fwhm = float(above_half[-1] - above_half[0])
        expected_slope = 1.0 + coeffs_lin[1] / 1000.0
        self.assertAlmostEqual(
            observed_fwhm, true_fwhm * expected_slope, delta=0.03
        )

    def test_cross_region_shift_and_static_tool_sampling_determinism(self) -> None:
        """Verify inter-tool shift grows with binding energy and is deterministic."""
        cfg: dict[str, Any] = {
            "materials": {
                "TiAlC": {"regions": ["Al2p", "Cl2p", "Ti2p", "O1s"]},
            },
            "recipes": {
                "RCP_WIDE": {
                    "Al2p": (69.0, 79.0),
                    "Cl2p": (195.0, 205.0),
                    "Ti2p": (451.0, 470.0),
                    "O1s": (526.0, 537.0),
                },
            },
            "material_recipes": {"TiAlC": {"RCP_WIDE": {"K4": 2, "J5": 2}}},
            "tool_offsets": {
                "K4": {
                    "shift_coefficient_ranges": [
                        [0.0, 0.0],
                        [0.0, 0.0],
                        [0.0, 0.0],
                    ],
                    "scale": 1000.0,
                },
                "J5": {
                    "shift_coefficient_ranges": [
                        [0.1, 0.1],
                        [1.5, 1.5],
                        [0.5, 0.5],
                    ],
                    "scale": 1000.0,
                },
            },
            "n_die": 1,
            "n_points": 400,
            "noise_relative_std": 0.0,
            "shirley_background": {"enabled": False},
            "seed": 314,
        }
        plan1 = build_pseudo_measurement_metadata(cfg)
        plan2 = build_pseudo_measurement_metadata(cfg)
        self.assertEqual(
            dict(plan1.tool_shift_coefficients),
            dict(plan2.tool_shift_coefficients),
        )
        self.assertEqual(plan1.tool_shift_coefficients["J5"], (0.1, 1.5, 0.5))

        bundle = generate_pseudo_measurements(cfg)
        shifts_by_region: list[tuple[float, float]] = []
        for region in ("Al2p", "Cl2p", "Ti2p", "O1s"):
            k4_idx = int(
                bundle.df_meta[
                    (bundle.df_meta["tool"] == "K4")
                    & (bundle.df_meta["region"] == region)
                ]["spectrum_index"].iloc[0]
            )
            j5_idx = int(
                bundle.df_meta[
                    (bundle.df_meta["tool"] == "J5")
                    & (bundle.df_meta["region"] == region)
                ]["spectrum_index"].iloc[0]
            )
            e_k4 = bundle.ary_energy[k4_idx]
            e_j5 = bundle.ary_energy[j5_idx]
            peak_k4 = float(e_k4[np.argmax(bundle.ary_intensity[k4_idx])])
            peak_j5 = float(e_j5[np.argmax(bundle.ary_intensity[j5_idx])])
            shifts_by_region.append((peak_k4, peak_j5 - peak_k4))
            expected_delta = (
                float(
                    evaluate_tool_energy_calibration(
                        np.array([peak_k4]), (0.1, 1.5, 0.5)
                    )[0]
                )
                - peak_k4
            )
            self.assertAlmostEqual(peak_j5 - peak_k4, expected_delta, delta=0.08)

        deltas = [d for _, d in shifts_by_region]
        self.assertTrue(all(b > a for a, b in zip(deltas, deltas[1:], strict=False)))

    def test_builtin_profile_peak_containment_and_metadata_validation(self) -> None:
        """Verify built-in profile peaks and Stage 1 contract validate strictly."""
        # No region_profiles override: built-in O1s peak must still fail containment.
        bad_builtin = _single_material_cfg(
            material="TiN",
            active_regions=["O1s"],
            recipe_regions={"O1s": (526.0, 536.0)},
            tool_counts={"K4": 1},
            tool_offsets={
                "K4": {
                    "shift_coefficient_ranges": [[0.0, 0.0], [6.0, 6.0]],
                    "scale": 1000.0,
                }
            },
            boundary_fluctuation_ev=1.0,
        )
        with self.assertRaisesRegex(ValueError, "outside required window"):
            build_pseudo_measurement_metadata(bad_builtin)

        # Missing tool entry in Stage1RecipeRegionMetadata.tool_shift_coefficients.
        good_plan = build_pseudo_measurement_metadata(
            _single_material_cfg(tool_counts={"K4": 1, "J5": 1}, n_die=1)
        )
        from dataclasses import replace

        with self.assertRaisesRegex(ValueError, "missing entries for tools"):
            replace(
                good_plan,
                tool_shift_coefficients={"K4": (0.0,)},
            ).validate()
        with self.assertRaisesRegex(ValueError, "finite number"):
            replace(
                good_plan,
                tool_shift_coefficients={"K4": (True,), "J5": (0.0,)},
            ).validate()


if __name__ == "__main__":
    unittest.main()
