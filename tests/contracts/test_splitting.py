"""Unit tests for Stage 4 measurement session splitting."""

import unittest

import numpy as np
import pandas as pd

from tests.helpers import wrap_meta_as_bundle
from utility.splitting import split_measurement_sessions as _split_bundle


def split_measurement_sessions(df_meta: pd.DataFrame, config: dict | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """Wrap DataFrame into SpectralDataBundle for splitting unit tests."""
    df = df_meta.copy()
    if "die" not in df.columns:
        df["die"] = 0
    if "region" not in df.columns:
        df["region"] = "Ti2p"
    res = _split_bundle(wrap_meta_as_bundle(df, n_points=4), config=config)
    return res.bundle.df_meta, res.measurement_mapping, res.session_splits


class TestSplitting(unittest.TestCase):
    """Test suite for split_measurement_sessions."""

    def setUp(self) -> None:
        """Create paired metadata DataFrame with 6 paired source sessions and 1 unpaired."""
        records: list[dict[str, object]] = []
        for i in range(6):
            meas_src = f"SRC_{i}"
            meas_tgt = f"TGT_{i}"
            for die in range(2):
                for reg in ("Al2p", "Ti2p"):
                    records.append(
                        {
                            "spectrum_index": len(records),
                            "measurement_id": meas_src,
                            "tool": "J4",
                            "die": die,
                            "region": reg,
                            "target_measurement_id": meas_tgt,
                            "target_tool": "J5",
                        }
                    )
        # Add 1 unpaired measurement session
        for die in range(2):
            records.append(
                {
                    "spectrum_index": len(records),
                    "measurement_id": "SRC_UNPAIRED",
                    "tool": "J4",
                    "die": die,
                    "region": "Al2p",
                    "target_measurement_id": None,
                    "target_tool": None,
                }
            )
        self.df_meta = pd.DataFrame(records)

    def test_random_splitting(self) -> None:
        """Verify random splitting correctly assigns train, val, test, and none splits."""
        cfg = {
            "method": "random",
            "source_tool": "J4",
            "target_tool": "J5",
            "train_ratio": 0.5,
            "val_ratio": 0.25,
            "test_ratio": 0.25,
            "seed": 42,
        }
        df_split, mapping, splits = split_measurement_sessions(self.df_meta, cfg)

        self.assertIn("split", df_split.columns)
        self.assertEqual(len(mapping), 6)

        # Unpaired session must have split == 'none'
        unpaired_rows = df_split[df_split["measurement_id"] == "SRC_UNPAIRED"]
        self.assertTrue((unpaired_rows["split"] == "none").all())

        # All dies and regions of each measurement session must share the same split
        for _meas_id, group in df_split.groupby("measurement_id"):
            self.assertEqual(group["split"].nunique(), 1)

        self.assertTrue(len(splits["train"]) > 0)
        self.assertTrue(len(splits["val"]) > 0)
        self.assertTrue(len(splits["test"]) > 0)

    def test_direct_assignment(self) -> None:
        """Verify direct assignment explicitly maps specified sessions."""
        cfg = {
            "method": "direct",
            "source_tool": "J4",
            "target_tool": "J5",
            "direct_assignment": {
                "train": ["SRC_0", "SRC_1", "SRC_2"],
                "val": ["SRC_3"],
                "test": ["SRC_4", "SRC_5"],
            },
        }
        df_split, mapping, splits = split_measurement_sessions(self.df_meta, cfg)
        self.assertEqual(splits["train"], {"SRC_0", "SRC_1", "SRC_2"})
        self.assertEqual(splits["val"], {"SRC_3"})
        self.assertEqual(splits["test"], {"SRC_4", "SRC_5"})

        row_0 = df_split[df_split["measurement_id"] == "SRC_0"]
        self.assertTrue((row_0["split"] == "train").all())

    def test_direct_assignment_overlap_raises(self) -> None:
        """Verify ValueError when direct assignment contains overlapping sessions."""
        cfg = {
            "method": "direct",
            "source_tool": "J4",
            "target_tool": "J5",
            "direct_assignment": {
                "train": ["SRC_0", "SRC_1"],
                "val": ["SRC_1"],  # Overlap with train
                "test": ["SRC_2", "SRC_3", "SRC_4", "SRC_5"],
            },
        }
        with self.assertRaises(ValueError):
            split_measurement_sessions(self.df_meta, cfg)

    def test_direct_assignment_incomplete_coverage_raises(self) -> None:
        """Verify ValueError when direct assignment misses paired sessions."""
        cfg = {
            "method": "direct",
            "source_tool": "J4",
            "target_tool": "J5",
            "direct_assignment": {
                "train": ["SRC_0", "SRC_1"],
                "val": ["SRC_2"],
                "test": ["SRC_3"],  # Misses SRC_4 and SRC_5
            },
        }
        with self.assertRaises(ValueError):
            split_measurement_sessions(self.df_meta, cfg)


def _build_material_meta(material_counts: dict[str, int]) -> pd.DataFrame:
    """Build paired and unpaired metadata with arbitrary IDs and materials."""
    records: list[dict[str, object]] = []
    seq = 0
    for mat, count in material_counts.items():
        for _ in range(count):
            meas_src = f"RUN_K1_{seq:05d}"
            meas_tgt = f"RUN_K4_{seq:05d}"
            seq += 1
            for die in range(2):
                for reg in ("Hf4f", "O1s"):
                    records.append(
                        {
                            "spectrum_index": len(records),
                            "measurement_id": meas_src,
                            "subject": mat,
                            "tool": "K1",
                            "die": die,
                            "region": reg,
                            "target_measurement_id": meas_tgt,
                            "target_tool": "K4",
                        }
                    )
                    records.append(
                        {
                            "spectrum_index": len(records),
                            "measurement_id": meas_tgt,
                            "subject": mat,
                            "tool": "K4",
                            "die": die,
                            "region": reg,
                            "target_measurement_id": None,
                            "target_tool": None,
                        }
                    )
    records.append(
        {
            "spectrum_index": len(records),
            "measurement_id": "RUN_K1_UNPAIRED",
            "subject": next(iter(material_counts)),
            "tool": "K1",
            "die": 0,
            "region": "Hf4f",
            "target_measurement_id": None,
            "target_tool": None,
        }
    )
    return pd.DataFrame(records)


class TestMaterialSplitting(unittest.TestCase):
    """Test suite for method='subject' session splitting."""

    def test_pmg_train_val_and_pmg_e_test(self) -> None:
        """Verify per-material ratios split PMG_QC (train/val) and PMG_E (test)."""
        df_meta = _build_material_meta({"PMG_QC": 10, "PMG_E": 3})
        cfg = {
            "method": "subject",
            "source_tool": "K1",
            "target_tool": "K4",
            "seed": 42,
            "subject_splits": {
                "PMG_QC": {"train": 0.7, "val": 0.3},
                "PMG_E": {"test": 1.0},
            },
        }
        df_split, _, splits = split_measurement_sessions(df_meta, cfg)

        self.assertEqual(len(splits["train"]), 7)
        self.assertEqual(len(splits["val"]), 3)
        self.assertEqual(len(splits["test"]), 3)

        # Verify material isolation across train/val vs test.
        src_paired = df_split[(df_split["tool"] == "K1") & (df_split["target_measurement_id"].notna())]
        self.assertEqual(
            set(src_paired.loc[src_paired["split"] == "train", "subject"]),
            {"PMG_QC"},
        )
        self.assertEqual(
            set(src_paired.loc[src_paired["split"] == "val", "subject"]),
            {"PMG_QC"},
        )
        self.assertEqual(
            set(src_paired.loc[src_paired["split"] == "test", "subject"]),
            {"PMG_E"},
        )

        # Target sessions inherit source split; unpaired remains 'none'.
        tgt_test = df_split[(df_split["tool"] == "K4") & (df_split["subject"] == "PMG_E")]
        self.assertTrue((tgt_test["split"] == "test").all())
        unpaired = df_split[df_split["measurement_id"] == "RUN_K1_UNPAIRED"]
        self.assertTrue((unpaired["split"] == "none").all())

    def test_independent_multi_material_ratios_and_reproducibility(self) -> None:
        """Verify independent material ratios, ignored global ratios, and seed."""
        df_meta = _build_material_meta({"PMG_QC": 10, "TiN": 8, "PMG_E": 3})
        cfg = {
            "method": "subject",
            "source_tool": "K1",
            "target_tool": "K4",
            # Global ratios should be ignored in material mode.
            "train_ratio": 0.1,
            "val_ratio": 0.1,
            "test_ratio": 0.8,
            "seed": 99,
            "subject_splits": {
                "PMG_QC": {"train": 0.8, "val": 0.2},
                "TiN": {"train": 0.5, "val": 0.25, "test": 0.25},
                "PMG_E": {"test": 1.0},
            },
        }
        df_a, _, splits_a = split_measurement_sessions(df_meta, cfg)
        _, _, splits_b = split_measurement_sessions(df_meta, cfg)
        self.assertEqual(splits_a, splits_b)

        src = df_a[(df_a["tool"] == "K1") & (df_a["target_measurement_id"].notna())]
        pmg_counts = src[src["subject"] == "PMG_QC"].groupby("split")["measurement_id"].nunique()
        self.assertEqual(pmg_counts.to_dict(), {"train": 8, "val": 2})

        tin_counts = src[src["subject"] == "TiN"].groupby("split")["measurement_id"].nunique()
        self.assertEqual(tin_counts.to_dict(), {"train": 4, "val": 2, "test": 2})

        self.assertEqual(set(src.loc[src["subject"] == "PMG_E", "split"]), {"test"})

    def test_material_error_cases(self) -> None:
        """Verify ValueError on missing column, bad values, or bad configs."""
        df_meta = _build_material_meta({"PMG_QC": 3, "PMG_E": 2})

        # Missing 'subject' column in df_meta.
        df_no_mat = df_meta.drop(columns=["subject"])
        with self.assertRaisesRegex(ValueError, "'subject' column"):
            split_measurement_sessions(
                df_no_mat,
                {
                    "method": "subject",
                    "source_tool": "K1",
                    "target_tool": "K4",
                    "subject_splits": {"PMG_QC": {"train": 1.0}, "PMG_E": {"test": 1.0}},
                },
            )

        # Unassigned material in paired data (PMG_E omitted).
        with self.assertRaisesRegex(ValueError, "unassigned subject name"):
            split_measurement_sessions(
                df_meta,
                {
                    "method": "subject",
                    "source_tool": "K1",
                    "target_tool": "K4",
                    "subject_splits": {"PMG_QC": {"train": 0.7, "val": 0.3}},
                },
            )

        # Unknown material in config (TiN not present).
        with self.assertRaisesRegex(ValueError, "unknown subject name"):
            split_measurement_sessions(
                df_meta,
                {
                    "method": "subject",
                    "source_tool": "K1",
                    "target_tool": "K4",
                    "subject_splits": {
                        "PMG_QC": {"train": 1.0},
                        "PMG_E": {"test": 1.0},
                        "TiN": {"test": 1.0},
                    },
                },
            )

        # Null material in a paired session.
        df_nan = df_meta.copy()
        df_nan.loc[0, "subject"] = None
        with self.assertRaisesRegex(ValueError, "missing \\(NaN\\) subject"):
            split_measurement_sessions(
                df_nan,
                {
                    "method": "subject",
                    "source_tool": "K1",
                    "target_tool": "K4",
                    "subject_splits": {"PMG_QC": {"train": 1.0}, "PMG_E": {"test": 1.0}},
                },
            )

        # Empty/whitespace-only material in a paired session.
        df_blank = df_meta.copy()
        df_blank.loc[0, "subject"] = "   "
        with self.assertRaisesRegex(ValueError, "empty subject value"):
            split_measurement_sessions(
                df_blank,
                {
                    "method": "subject",
                    "source_tool": "K1",
                    "target_tool": "K4",
                    "subject_splits": {"PMG_QC": {"train": 1.0}, "PMG_E": {"test": 1.0}},
                },
            )

        # Conflicting materials within a single session.
        df_conflict = df_meta.copy()
        first_src = df_conflict.loc[0, "measurement_id"]
        first_rows = df_conflict.index[df_conflict["measurement_id"] == first_src]
        df_conflict.loc[first_rows[1], "subject"] = "TiN"
        with self.assertRaisesRegex(ValueError, "multiple subjects"):
            split_measurement_sessions(
                df_conflict,
                {
                    "method": "subject",
                    "source_tool": "K1",
                    "target_tool": "K4",
                    "subject_splits": {"PMG_QC": {"train": 1.0}, "PMG_E": {"test": 1.0}},
                },
            )

        # Insufficient sessions for multi-split material.
        df_small = _build_material_meta({"PMG_QC": 1, "PMG_E": 2})
        with self.assertRaisesRegex(ValueError, "need >= 2"):
            split_measurement_sessions(
                df_small,
                {
                    "method": "subject",
                    "source_tool": "K1",
                    "target_tool": "K4",
                    "subject_splits": {
                        "PMG_QC": {"train": 0.7, "val": 0.3},
                        "PMG_E": {"test": 1.0},
                    },
                },
            )

    def test_chronological_splitting_orders_by_min_pair_time(self) -> None:
        """Chronological mode assigns oldest pairs to train, middle to val, newest to test."""
        df = pd.DataFrame(
            {
                "measurement_id": [
                    "S-R-M-K4-00002",
                    "S-R-M-K4-00000",
                    "S-R-M-K4-00003",
                    "S-R-M-K4-00001",
                    "S-R-M-J5-00002",
                    "S-R-M-J5-00000",
                    "S-R-M-J5-00003",
                    "S-R-M-J5-00001",
                ],
                "subject": ["S"] * 8,
                "recipe": ["R"] * 8,
                "tool": ["K4"] * 4 + ["J5"] * 4,
                "target_tool": ["J5"] * 4 + [None] * 4,
                "time": pd.to_datetime(
                    [
                        "2026-01-01 02:00",
                        "2026-01-01 01:00",
                        "2026-01-01 03:00",
                        "2026-01-01 01:30",
                        "2026-01-01 02:10",
                        "2026-01-01 00:10",
                        "2026-01-01 03:10",
                        "2026-01-01 01:20",
                    ]
                ),
                "target_measurement_id": [
                    "S-R-M-J5-00002",
                    "S-R-M-J5-00000",
                    "S-R-M-J5-00003",
                    "S-R-M-J5-00001",
                ]
                + [None] * 4,
                "paired": [True] * 4 + [False] * 4,
                "pair_id": [2, 0, 3, 1, 2, 0, 3, 1],
                "die": [0] * 8,
                "region": ["Ti2p"] * 8,
                "spectrum_index": list(range(8)),
            }
        )
        _, _, splits = split_measurement_sessions(
            df,
            {
                "method": "chronological",
                "split_ratio": {"train": 0.5, "val": 0.25, "test": 0.25},
                "source_tool": "K4",
                "target_tool": "J5",
            },
        )
        self.assertEqual(splits["train"], {"S-R-M-K4-00000", "S-R-M-K4-00001"})
        self.assertEqual(splits["val"], {"S-R-M-K4-00002"})
        self.assertEqual(splits["test"], {"S-R-M-K4-00003"})

    def test_session_mapping_rejects_non_bijective_pairs(self) -> None:
        """_build_session_mapping fails fast on conflicting or shared target IDs (B22a)."""
        from utility.splitting import _build_session_mapping

        df_dup_tgt = pd.DataFrame(
            [
                {
                    "measurement_id": "S1",
                    "target_measurement_id": "T1",
                    "tool": "K4",
                    "target_tool": "J5",
                },
                {
                    "measurement_id": "S2",
                    "target_measurement_id": "T1",
                    "tool": "K4",
                    "target_tool": "J5",
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "multiple source sessions"):
            _build_session_mapping(df_dup_tgt, {"source_tool": "K4", "target_tool": "J5"})

        df_conflict = pd.DataFrame(
            [
                {
                    "measurement_id": "S1",
                    "target_measurement_id": "T1",
                    "tool": "K4",
                    "target_tool": "J5",
                },
                {
                    "measurement_id": "S1",
                    "target_measurement_id": "T2",
                    "tool": "K4",
                    "target_tool": "J5",
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "Conflicting target_measurement_id"):
            _build_session_mapping(df_conflict, {"source_tool": "K4", "target_tool": "J5"})

    def test_uniform_bundle_validates_strict_unique_spectrum_index_and_valid_row(self) -> None:
        """Uniform SpectralDataBundle rejects duplicate/bool spectrum_index and checks intensity finiteness (B30)."""
        from schemas.bundle import SpectralDataBundle

        ary_i = np.ones((2, 4), dtype=np.float32)
        ary_e = np.tile(np.linspace(0.0, 3.0, 4, dtype=np.float32), (2, 1))
        df_dup = pd.DataFrame(
            {"measurement_id": ["M0", "M1"], "die": [0, 0], "region": ["Ti2p", "Ti2p"], "spectrum_index": [0, 0]}
        )
        with self.assertRaisesRegex(ValueError, "unique 'spectrum_index'"):
            SpectralDataBundle(ary_i, ary_e, df_dup).validate()

        df_bool = df_dup.copy()
        df_bool["spectrum_index"] = [False, True]
        with self.assertRaises(ValueError):
            SpectralDataBundle(ary_i, ary_e, df_bool).validate()

        ary_i_nan = ary_i.copy()
        ary_i_nan[0, 1] = np.nan
        df_ok = pd.DataFrame(
            {"measurement_id": ["M0", "M1"], "die": [0, 0], "region": ["Ti2p", "Ti2p"], "spectrum_index": [0, 1]}
        )
        with self.assertRaisesRegex(ValueError, "interior non-finite"):
            SpectralDataBundle(ary_i_nan, ary_e, df_ok).valid_row(0)


if __name__ == "__main__":
    unittest.main()
