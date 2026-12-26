"""Unit tests for utility/pairing.py and pairing timeline visualization."""

import unittest
from datetime import datetime, timedelta

import pandas as pd

from tests.helpers import wrap_meta_as_bundle
from utility.pairing import pair_source_target_spectra as _pair_bundle
from utility.pseudo_measurement import generate_pseudo_measurements
from visualization import plot_pairing_timeline


def pair_source_target_spectra(
    df_meta: pd.DataFrame, config: dict | None = None
) -> pd.DataFrame:
    """Wrap DataFrame into SpectralDataBundle for pairing unit tests."""
    return _pair_bundle(
        wrap_meta_as_bundle(df_meta, n_points=4), config=config
    ).df_meta


class TestPairing(unittest.TestCase):
    """Test suite for 1-to-1 source-to-target spectrum pairing and constraints."""

    @classmethod
    def setUpClass(cls) -> None:
        """Generate realistic pseudo-measurement dataset for pairing tests."""
        config = {
            "materials": {"TiAlC": {"regions": ["Al2p", "Ti2p", "O1s"]}},
            "recipes": {
                "RCP_NMG_A": {
                    "Al2p": (70.0, 78.0),
                    "Ti2p": (452.0, 470.0),
                    "O1s": (526.0, 536.0),
                }
            },
            "material_recipes": {"TiAlC": {"RCP_NMG_A": {"J4": 6, "J5": 6}}},
            "n_die": 3,
            "n_points": 50,
            "seed": 42,
        }
        cls.ary_int, cls.ary_ene, cls.meta_df = generate_pseudo_measurements(config)
        cls.pairing_cfg = {
            "source_tool": "J4",
            "target_tool": "J5",
            "time_threshold_hours": 12.0,
            "material": "all",
        }

    def test_default_pairing_columns_and_invariants(self) -> None:
        """Verify appended metadata columns, 1-to-1 mapping, and die/region consistency."""
        paired_df = pair_source_target_spectra(self.meta_df, config=self.pairing_cfg)

        expected_new_cols = {
            "target_tool",
            "target_measurement_id",
            "target_spectrum_index",
            "target_time",
            "time_diff_hours",
        }
        self.assertTrue(expected_new_cols.issubset(set(paired_df.columns)))

        src_mask = paired_df["tool"] == "J4"
        self.assertTrue((paired_df.loc[src_mask, "target_tool"] == "J5").all())
        self.assertTrue(paired_df.loc[~src_mask, "target_tool"].isna().all())

        # Check strictly 1-to-1 session mapping and threshold adherence
        paired_sessions = (
            paired_df[src_mask & paired_df["target_measurement_id"].notna()][
                ["measurement_id", "target_measurement_id", "time_diff_hours"]
            ]
            .drop_duplicates(subset=["measurement_id"])
        )
        self.assertEqual(
            len(paired_sessions["target_measurement_id"]),
            paired_sessions["target_measurement_id"].nunique(),
        )
        self.assertTrue((paired_sessions["time_diff_hours"] <= 12.0).all())

        # Die and region correspondence
        paired_rows = paired_df[src_mask & paired_df["target_spectrum_index"].notna()]
        first_row = paired_rows.iloc[0]
        tgt_row = self.meta_df.loc[int(first_row["target_spectrum_index"])]
        self.assertEqual(tgt_row["tool"], "J5")
        self.assertEqual(tgt_row["die"], first_row["die"])
        self.assertEqual(tgt_row["region"], first_row["region"])

    def test_greedy_and_optimal_collision_scenarios(self) -> None:
        """Verify greedy and optimal assignment resolution under competing sessions."""
        t0 = datetime(2026, 1, 1, 10, 0, 0)
        df_compete = pd.DataFrame([
            {
                "spectrum_index": 0, "tool": "J4", "measurement_id": "M_J4_1",
                "time": t0, "die": 0, "region": "Al2p",
            },
            {
                "spectrum_index": 1, "tool": "J4", "measurement_id": "M_J4_2",
                "time": t0 + timedelta(hours=1), "die": 0, "region": "Al2p",
            },
            {
                "spectrum_index": 2, "tool": "J5", "measurement_id": "M_J5_1",
                "time": t0 + timedelta(hours=2), "die": 0, "region": "Al2p",
            },
        ])

        # Optimal method assigns closest session 1-to-1
        paired_opt = pair_source_target_spectra(
            df_compete, config={**self.pairing_cfg, "time_threshold_hours": 5.0}
        )
        assigned = paired_opt[paired_opt["tool"] == "J4"]["target_measurement_id"].dropna().tolist()
        self.assertEqual(len(assigned), 1)
        self.assertEqual(assigned[0], "M_J5_1")

        # Greedy method
        paired_greedy = pair_source_target_spectra(
            self.meta_df, config={**self.pairing_cfg, "method": "greedy"}
        )
        src_mask = paired_greedy["tool"] == "J4"
        greedy_sessions = (
            paired_greedy[src_mask & paired_greedy["target_measurement_id"].notna()][
                ["measurement_id", "target_measurement_id"]
            ]
            .drop_duplicates(subset=["measurement_id"])
        )
        self.assertEqual(
            len(greedy_sessions["target_measurement_id"]),
            greedy_sessions["target_measurement_id"].nunique(),
        )

    def test_material_and_t7_code_isolation(self) -> None:
        """Verify pairing isolates cross-material sessions and respects t7_code."""
        t0 = datetime(2026, 1, 1, 10, 0, 0)
        df_multi = pd.DataFrame([
            {
                "spectrum_index": 0, "material": "MatA", "t7_code": "T1",
                "tool": "J4", "measurement_id": "M1", "time": t0,
                "die": 0, "region": "R1",
            },
            {
                "spectrum_index": 1, "material": "MatB", "t7_code": "T2",
                "tool": "J5", "measurement_id": "M2",
                "time": t0 + timedelta(hours=1), "die": 0, "region": "R1",
            },
            {
                "spectrum_index": 2, "material": "MatA", "t7_code": "T1",
                "tool": "J5", "measurement_id": "M3",
                "time": t0 + timedelta(hours=3), "die": 0, "region": "R1",
            },
        ])
        paired = pair_source_target_spectra(df_multi, config={**self.pairing_cfg, "time_threshold_hours": 10.0})
        src_row = paired[paired["measurement_id"] == "M1"].iloc[0]
        # M1 must pair with M3 (same material & t7_code), skipping closer M2
        self.assertEqual(src_row["target_measurement_id"], "M3")
        self.assertEqual(src_row["target_t7_code"], "T1")

    def test_recipe_isolation(self) -> None:
        """Verify pairing isolates cross-recipe sessions for the same material."""
        t0 = datetime(2026, 1, 1, 10, 0, 0)
        df_rcp = pd.DataFrame([
            {
                "spectrum_index": 0, "material": "TiAlC", "recipe": "RCP_A",
                "tool": "J4", "measurement_id": "M1", "time": t0,
                "die": 0, "region": "Ti2p",
            },
            {
                "spectrum_index": 1, "material": "TiAlC", "recipe": "RCP_B",
                "tool": "J5", "measurement_id": "M2",
                "time": t0 + timedelta(hours=1), "die": 0, "region": "Ti2p",
            },
            {
                "spectrum_index": 2, "material": "TiAlC", "recipe": "RCP_A",
                "tool": "J5", "measurement_id": "M3",
                "time": t0 + timedelta(hours=4), "die": 0, "region": "Ti2p",
            },
        ])
        paired = pair_source_target_spectra(df_rcp, config={**self.pairing_cfg, "time_threshold_hours": 10.0})
        src_row = paired[paired["measurement_id"] == "M1"].iloc[0]
        self.assertEqual(src_row["target_measurement_id"], "M3")
        self.assertEqual(src_row["target_recipe"], "RCP_A")

    def test_defensive_error_handling(self) -> None:
        """Table-driven test for invalid pairing parameters and missing columns."""
        error_cases = [
            ("same source and target", {**self.pairing_cfg, "source_tool": "J4", "target_tool": "J4"}, ValueError),
            ("negative threshold", {**self.pairing_cfg, "time_threshold_hours": -1.0}, ValueError),
            ("invalid method", {**self.pairing_cfg, "method": "unknown"}, ValueError),
            ("none material", {**self.pairing_cfg, "material": None}, ValueError),
        ]
        for name, cfg, expected_err in error_cases:
            with self.subTest(case=name):
                with self.assertRaises(expected_err):
                    pair_source_target_spectra(self.meta_df, config=cfg)

        with self.assertRaises(KeyError):
            pair_source_target_spectra(self.meta_df.drop(columns=["tool"]), config=self.pairing_cfg)

    def test_per_material_time_threshold_hours(self) -> None:
        """Verify material_time_threshold_hours overrides global threshold per material."""
        t0 = pd.Timestamp("2026-01-01 00:00:00")
        df_multi = pd.DataFrame([
            {
                "spectrum_index": 0, "material": "NMG", "tool": "J4",
                "measurement_id": "A_S", "time": t0, "die": 0, "region": "Ti2p",
            },
            {
                "spectrum_index": 1, "material": "NMG", "tool": "J5",
                "measurement_id": "A_T", "time": t0 + timedelta(hours=10),
                "die": 0, "region": "Ti2p",
            },
            {
                "spectrum_index": 2, "material": "NMG_E", "tool": "J4",
                "measurement_id": "B_S", "time": t0, "die": 0, "region": "Ti2p",
            },
            {
                "spectrum_index": 3, "material": "NMG_E", "tool": "J5",
                "measurement_id": "B_T", "time": t0 + timedelta(hours=10),
                "die": 0, "region": "Ti2p",
            },
            {
                "spectrum_index": 4, "material": "PMG", "tool": "J4",
                "measurement_id": "C_S", "time": t0, "die": 0, "region": "Ti2p",
            },
            {
                "spectrum_index": 5, "material": "PMG", "tool": "J5",
                "measurement_id": "C_T", "time": t0 + timedelta(hours=10),
                "die": 0, "region": "Ti2p",
            },
        ])
        cfg = {
            **self.pairing_cfg,
            "time_threshold_hours": 12.0,
            "material_time_threshold_hours": {"NMG": 6.0, "NMG_E": 15.0},
        }
        paired = pair_source_target_spectra(df_multi, config=cfg)
        a_row = paired[paired["measurement_id"] == "A_S"].iloc[0]
        b_row = paired[paired["measurement_id"] == "B_S"].iloc[0]
        c_row = paired[paired["measurement_id"] == "C_S"].iloc[0]

        self.assertTrue(pd.isna(a_row["target_measurement_id"]))
        self.assertEqual(b_row["target_measurement_id"], "B_T")
        self.assertEqual(c_row["target_measurement_id"], "C_T")

    def test_per_material_threshold_validation(self) -> None:
        """Verify invalid per-material thresholds raise ValueError / ValidationError."""
        from pydantic import ValidationError

        from schemas.data import PairingConfig

        with self.assertRaises(ValueError):
            pair_source_target_spectra(
                self.meta_df,
                config={
                    **self.pairing_cfg,
                    "material_time_threshold_hours": {"NMG": 0.0},
                },
            )
        with self.assertRaises(ValidationError):
            PairingConfig(material_time_threshold_hours={"NMG": -2.0})


class TestPairingVisualization(unittest.TestCase):
    """Test suite for timeline visualization and label staggering."""

    @classmethod
    def setUpClass(cls) -> None:
        """Generate paired dataset for timeline visualization."""
        config = {
            "materials": {"TiAlC": {"regions": ["Al2p", "Ti2p"]}},
            "recipes": {
                "RCP_NMG_A": {"Al2p": (70.0, 78.0), "Ti2p": (452.0, 470.0)}
            },
            "material_recipes": {"TiAlC": {"RCP_NMG_A": {"J4": 3, "J5": 3}}},
            "n_die": 2,
            "n_points": 30,
            "seed": 42,
        }
        _, _, meta = generate_pseudo_measurements(config)
        cls.paired_df = pair_source_target_spectra(
            meta,
            config={
                "source_tool": "J4",
                "target_tool": "J5",
                "time_threshold_hours": 12.0,
                "material": "all",
            },
        )

    def tearDown(self) -> None:
        """Close open matplotlib figures."""
        import matplotlib.pyplot as plt
        plt.close("all")

    def test_plot_pairing_timeline_and_staggering(self) -> None:
        """Verify dumbbell timeline renders per-event y-ticks and string dates."""
        fig, ax = plot_pairing_timeline(
            self.paired_df,
            plot_config={"show": False, "source_tool": "J4", "target_tool": "J5"},
        )
        self.assertIsNotNone(fig)
        self.assertGreaterEqual(len(ax.get_yticklabels()), 3)
        self.assertIn("TiAlC", ax.get_title())

        # String target time compatibility
        df_str = self.paired_df.copy()
        df_str["target_time"] = df_str["target_time"].astype(str)
        fig_str, _ = plot_pairing_timeline(
            df_str, plot_config={"show": False, "source_tool": "J4", "target_tool": "J5"}
        )
        self.assertIsNotNone(fig_str)

        with self.assertRaises(KeyError):
            plot_pairing_timeline(pd.DataFrame({"dummy": [1, 2]}))

    def test_plot_pairing_timeline_multi_material_and_save(self) -> None:
        """Verify multi-material panel separation and output file saving."""
        import tempfile
        from pathlib import Path

        df_a = self.paired_df.copy()
        df_a["material"] = "NMG"
        df_b = self.paired_df.copy()
        df_b["material"] = "NMG_E"
        df_b["measurement_id"] = df_b["measurement_id"].astype(str) + "_E"
        df_b["target_measurement_id"] = df_b["target_measurement_id"].apply(
            lambda v: f"{v}_E" if pd.notna(v) else v
        )
        df_multi = pd.concat([df_a, df_b], ignore_index=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "output" / "pairing_timeline.png"
            fig, axes = plot_pairing_timeline(
                df_multi,
                plot_config={
                    "show": False,
                    "source_tool": "J4",
                    "target_tool": "J5",
                    "save_path": str(out_path),
                },
            )
            self.assertIsNotNone(fig)
            self.assertEqual(len(axes), 2)
            self.assertIn("NMG", axes[0].get_title())
            self.assertIn("NMG_E", axes[1].get_title())
            self.assertTrue(out_path.is_file())


if __name__ == "__main__":
    unittest.main()
