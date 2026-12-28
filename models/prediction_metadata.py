"""Prediction session ID formatting, metadata assembly, and source filtering."""

from typing import Any

import pandas as pd

EXTRA_PREDICTION_METRIC_COLS: tuple[str, ...] = (
    "recipe",
    "t7_code",
    "die_index",
    "source_tool_index",
    "target_tool_index",
    "region_index",
    "element_bitmask",
    "die_peak_positions",
    "die_chemical_composition",
    "die_x",
    "die_y",
    "die_z",
    "thickness",
    "temperature",
    "split_2nd_model",
    "relative_strength",
    "mean_intensity_single_region",
    "mean_intensity_single_die",
    "relative_intensity_single_region",
    "total_flux_single_region",
    "mean_flux_across_regions_single_die",
    "total_flux_single_die",
    "mean_flux_across_dies_single_measurement",
    "total_flux_single_measurement",
    "total_flux_single_die_standardized",
    "time_standardized",
    "t7_elapsed_hours",
)


def format_predicted_measurement_id(
    source_measurement_id: str, source_tool: str, target_tool: str
) -> str:
    """Format a predicted measurement session ID deterministically."""
    prefix, sep, rest = source_measurement_id.rpartition("-M-")
    if sep:
        seq = rest.removeprefix(f"{source_tool}-")
        return f"{prefix}-P-{source_tool}_{target_tool}-{seq}"
    pair_tag, src_prefix = f"{source_tool}{target_tool}", f"{source_tool}_"
    subject, _, legacy_rest = source_measurement_id.rpartition("_M_")
    if subject:
        return f"{subject}_P_{pair_tag}_{legacy_rest.removeprefix(src_prefix)}"
    return (
        f"P_{pair_tag}_{legacy_rest.removeprefix('M_').removeprefix(src_prefix)}"
    )


def _resolve_predicted_split(
    mid: str, cur_split: Any, session_splits: dict[str, Any] | None
) -> str:
    """Resolve partition label for a predicted measurement row."""
    if not session_splits:
        return str(cur_split) if pd.notna(cur_split) else "unassigned"
    return next(
        (
            s
            for s in ("train", "val", "test")
            if mid in session_splits.get(s, set())
        ),
        "unpaired",
    )


def _build_predicted_meta_record(
    idx: int,
    row: Any,
    source_tool: str,
    target_tool: str,
    n_points: int,
    session_splits: dict[str, Any] | None,
    prediction_modes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble one standardized prediction metadata record."""
    raw_row_n = getattr(row, "n_points", None)
    row_n_points = (
        int(raw_row_n)
        if raw_row_n is not None and pd.notna(raw_row_n)
        else n_points
    )
    mid = str(row.measurement_id)
    reg_val = getattr(row, "region", None)
    pred_mode = (
        prediction_modes.get(str(reg_val), "trained_model")
        if prediction_modes is not None and reg_val is not None
        else "trained_model"
    )
    rec: dict[str, Any] = {
        "spectrum_index": idx,
        "subject": getattr(row, "subject", None),
        "tool": target_tool,
        "target_tool": target_tool,
        "measurement_id": format_predicted_measurement_id(
            mid, source_tool, target_tool
        ),
        "die": getattr(row, "die", 0),
        "region": reg_val,
        "n_points": row_n_points,
        "time": getattr(row, "time", None),
        "source_tool": source_tool,
        "source_measurement_id": mid,
        "source_spectrum_index": int(row.spectrum_index),
        "split": _resolve_predicted_split(
            mid, getattr(row, "split", None), session_splits
        ),
        "is_predicted": True,
        "prediction_mode": pred_mode,
    }

    # Propagate optional target references and preprocessing metric columns.
    tgt_m = getattr(row, "target_measurement_id", None)
    if pd.notna(tgt_m):
        rec["target_measurement_id"] = str(tgt_m)
    tgt_s = getattr(row, "target_spectrum_index", None)
    if tgt_s is not None and pd.notna(tgt_s):
        rec["target_spectrum_index"] = int(tgt_s)
    for col in EXTRA_PREDICTION_METRIC_COLS:
        if hasattr(row, col):
            rec[col] = getattr(row, col)
    return rec


def assemble_prediction_metadata(
    source_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build standardized prediction metadata DataFrame for spectra."""
    cfg = config or {}
    source_tool = str(cfg.get("source_tool", ""))
    target_tool = str(cfg.get("target_tool", ""))
    n_points = int(cfg.get("n_points", 0))
    session_splits = cfg.get("session_splits")
    prediction_modes = cfg.get("prediction_modes")
    records = [
        _build_predicted_meta_record(
            idx,
            r,
            source_tool,
            target_tool,
            n_points,
            session_splits,
            prediction_modes=prediction_modes,
        )
        for idx, r in enumerate(source_df.itertuples())
    ]
    return pd.DataFrame(records)


def filter_source_metadata(
    df_meta: pd.DataFrame,
    source_tool: str,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Filter df_meta for active source tool records in evaluation splits."""
    measurement_ids = cfg.get("measurement_ids")
    mask = df_meta["tool"] == source_tool
    if "split" in df_meta.columns:
        mask = mask & df_meta["split"].isin(["train", "val", "test"])
    if measurement_ids:
        mask = mask & df_meta["measurement_id"].isin(measurement_ids)
    source_df = df_meta[mask].copy()
    if source_df.empty:
        raise ValueError(
            f"No source spectra found for {source_tool=} in train/val/test splits"
        )

    if (
        "region_index" not in source_df.columns
        and "region" in source_df.columns
    ):
        unique_regs = sorted(source_df["region"].dropna().astype(str).unique())
        reg_map = cfg.get("region_index_mapping") or {
            r: i for i, r in enumerate(unique_regs)
        }
        source_df["region_index"] = source_df["region"].map(reg_map)

    return source_df
