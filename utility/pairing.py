"""Spectrum pairing module for GGRD-SP.

Provides 1-to-1 matching between source tool and target tool measurement
sessions within a user-defined time threshold, fulfilling Stage 2 of AGENTS.md.
"""

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from schemas.bundle import SpectralDataBundle
from schemas.common import resolve_subconfig
from schemas.data import PairingConfig


def get_default_pairing_config() -> dict[str, Any]:
    """Return the default configuration dictionary for spectrum pairing.

    Returns
    -------
    dict[str, Any]
        Dictionary packaging default pairing options from PairingConfig schema.
    """
    return resolve_subconfig(PairingConfig)


def parse_utc_timestamps(series: pd.Series) -> pd.Series:
    """Parse timestamps strictly to timezone-aware UTC datetime64."""
    if pd.api.types.is_datetime64_any_dtype(series):
        if getattr(series.dt, "tz", None) is None:
            return series.dt.tz_localize("UTC")
        return series.dt.tz_convert("UTC")
    return pd.to_datetime(series, format="mixed", utc=True)


def _validate_runtime_pairing_config(config: dict[str, Any]) -> None:
    """Validate runtime-required tool and subject fields for pairing."""
    source_tool = config.get("source_tool")
    target_tool = config.get("target_tool")
    if not source_tool or not target_tool:
        raise ValueError("Both 'source_tool' and 'target_tool' must be specified.")
    if source_tool == target_tool:
        raise ValueError(f"source_tool and target_tool cannot be identical ('{source_tool}').")
    subject = config.get("subject")
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError(f"'subject' in pairing config must be a non-empty string or 'all', got {subject!r}.")


def _extract_tool_sessions(
    df_pool: pd.DataFrame,
    tool_name: str,
) -> pd.DataFrame:
    """Return unique chronological measurement sessions for a specific tool."""
    return (
        df_pool[df_pool["tool"] == tool_name][["measurement_id", "time"]]
        .drop_duplicates(subset=["measurement_id"])
        .sort_values("time")
    )


def _compute_cost_matrix(
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Compute pairwise absolute time delta matrix in hours between sessions.

    Parameters
    ----------
    src_df : pd.DataFrame
        Source sessions DataFrame containing 'measurement_id' and 'time'.
    tgt_df : pd.DataFrame
        Target sessions DataFrame containing 'measurement_id' and 'time'.

    Returns
    -------
    tuple[np.ndarray, list[str], list[str]]
        (cost_matrix_hours, src_ids, tgt_ids)
    """
    src_times = pd.to_datetime(src_df["time"], utc=True).values[:, None]
    tgt_times = pd.to_datetime(tgt_df["time"], utc=True).values[None, :]
    delta_hours = (np.abs(src_times - tgt_times) / np.timedelta64(1, "h")).astype(np.float64)
    return delta_hours, list(src_df["measurement_id"]), list(tgt_df["measurement_id"])


def _match_sessions_optimal(
    src_ids: list[str],
    tgt_ids: list[str],
    cost_matrix: np.ndarray,
    threshold: float,
) -> dict[str, tuple[str, float]]:
    """Perform globally optimal 1-to-1 matching via Hungarian algorithm.

    Raises
    ------
    RuntimeError
        If Hungarian matching fails.
    """
    if cost_matrix.size == 0:
        return {}
    if np.isnan(cost_matrix).any():
        bad_r, bad_c = np.argwhere(np.isnan(cost_matrix))[0]
        raise ValueError(
            f"Pairing cost_matrix contains NaN at ({src_ids[int(bad_r)]!r}, {tgt_ids[int(bad_c)]!r}); "
            "expected finite time differences (check for missing/NaT timestamps)."
        )

    # Assign prohibitive penalty cost to pairs exceeding threshold
    penalty = 1e9
    masked_cost = np.where(cost_matrix <= threshold, cost_matrix, penalty)
    try:
        row_ind, col_ind = linear_sum_assignment(masked_cost)
    except Exception as err:
        raise RuntimeError(f"Hungarian optimal matching (linear_sum_assignment) failed: {err}") from err

    return {
        src_ids[r]: (tgt_ids[c], float(cost_matrix[r, c]))
        for r, c in zip(row_ind, col_ind, strict=True)
        if float(cost_matrix[r, c]) <= threshold
    }


def _match_sessions_greedy(
    src_ids: list[str],
    tgt_ids: list[str],
    cost_matrix: np.ndarray,
    threshold: float,
) -> dict[str, tuple[str, float]]:
    """Perform greedy 1-to-1 matching by smallest time difference first."""
    if cost_matrix.size == 0:
        return {}

    valid_indices = np.argwhere(cost_matrix <= threshold)
    if valid_indices.size == 0:
        return {}

    # Sort candidates by cost ascending
    costs = cost_matrix[valid_indices[:, 0], valid_indices[:, 1]]
    order = np.argsort(costs)

    pairs: dict[str, tuple[str, float]] = {}
    used_src: set[int] = set()
    used_tgt: set[int] = set()

    for idx in order:
        i, j = int(valid_indices[idx, 0]), int(valid_indices[idx, 1])
        if i not in used_src and j not in used_tgt:
            used_src.add(i)
            used_tgt.add(j)
            pairs[src_ids[i]] = (tgt_ids[j], float(costs[idx]))

    return pairs


def _split_by_column(df: pd.DataFrame, col: str, enabled: bool) -> list[pd.DataFrame]:
    """Partition df by unique values of col (including NaN) when enabled."""
    if not enabled:
        return [df]
    pools = [df[df[col] == val] for val in df[col].dropna().unique()]
    if df[col].isna().any():
        pools.append(df[df[col].isna()])
    return pools


def _resolve_subject_threshold(
    subject: str | None,
    default_threshold: float,
    subject_thresholds: dict[str, float] | None,
) -> float:
    """Return per-subject threshold if configured, else default threshold."""
    if subject is not None and subject_thresholds and subject in subject_thresholds:
        return float(subject_thresholds[subject])
    return default_threshold


def _find_all_session_pairs(
    result_df: pd.DataFrame,
    source_tool: str,
    target_tool: str,
    threshold_hours: float,
    matcher: Any,
    subjects: list[str | None],
    has_t7: bool,
    has_recipe: bool = False,
    subject_thresholds: dict[str, float] | None = None,
) -> dict[str, tuple[str, float]]:
    """Find 1-to-1 pairs across subject, recipe, and t7 partitions."""
    all_session_pairs: dict[str, tuple[str, float]] = {}

    for subj in subjects:
        subj_threshold = _resolve_subject_threshold(subj, threshold_hours, subject_thresholds)
        df_subj = result_df[result_df["subject"] == subj] if subj is not None else result_df
        for df_rcp in _split_by_column(df_subj, "recipe", has_recipe):
            for df_pool in _split_by_column(df_rcp, "t7_code", has_t7):
                src_sessions_df = _extract_tool_sessions(df_pool, source_tool)
                tgt_sessions_df = _extract_tool_sessions(df_pool, target_tool)
                if src_sessions_df.empty or tgt_sessions_df.empty:
                    continue

                cost_matrix, src_ids, tgt_ids = _compute_cost_matrix(src_sessions_df, tgt_sessions_df)
                all_session_pairs.update(matcher(src_ids, tgt_ids, cost_matrix, subj_threshold))

    return all_session_pairs


def _build_target_lookups(
    result_df: pd.DataFrame, target_tool: str
) -> tuple[dict[tuple[str, int, str], tuple[int, pd.Timestamp]], dict[str, Any], dict[str, Any]]:
    """Build O(1) lookups for target spectra, t7_code, and recipe."""
    tgt_spectra = result_df[result_df["tool"] == target_tool]
    tgt_lookup: dict[tuple[str, int, str], tuple[int, pd.Timestamp]] = {}
    for r in tgt_spectra.itertuples():
        key = (str(r.measurement_id), int(r.die), str(r.region))
        if key in tgt_lookup:
            raise ValueError(f"Duplicate target spectrum key {key!r} found for tool {target_tool!r}.")
        tgt_lookup[key] = (int(r.spectrum_index), pd.Timestamp(r.time))
    tgt_ids = tgt_spectra["measurement_id"].astype(str)
    tgt_t7_lookup = _build_unique_measurement_lookup(tgt_ids, tgt_spectra, "t7_code", target_tool)
    tgt_recipe_lookup = _build_unique_measurement_lookup(tgt_ids, tgt_spectra, "recipe", target_tool)
    return tgt_lookup, tgt_t7_lookup, tgt_recipe_lookup


def _build_unique_measurement_lookup(
    tgt_ids: pd.Series,
    tgt_spectra: pd.DataFrame,
    col: str,
    target_tool: str,
) -> dict[str, Any]:
    """Map target measurement_id to a single consistent attribute value."""
    if col not in tgt_spectra.columns:
        return {}
    lookup: dict[str, Any] = {}
    for mid, val in zip(tgt_ids, tgt_spectra[col], strict=True):
        if mid in lookup and not (pd.isna(lookup[mid]) and pd.isna(val)) and lookup[mid] != val:
            raise ValueError(
                f"Inconsistent {col!r} for target measurement_id={mid!r} (tool={target_tool!r}): "
                f"{lookup[mid]!r} vs {val!r}."
            )
        lookup[mid] = val
    return lookup


def _warn_if_no_session_pairs(
    result_df: pd.DataFrame,
    source_tool: str,
    target_tool: str,
    all_session_pairs: dict[str, tuple[str, float]],
    threshold_hours: float,
    subject_thresholds: dict[str, float] | None,
) -> None:
    """Warn if source sessions exist but no pairs formed within threshold."""
    src_mask = result_df["tool"] == source_tool
    if not src_mask.any() or all_session_pairs:
        return
    thresh_desc = f"{threshold_hours} hours"
    if subject_thresholds:
        thresh_desc += f" (overrides: {subject_thresholds})"
    warnings.warn(
        f"No session pairs could be formed between source tool "
        f"'{source_tool}' and target tool '{target_tool}' within time "
        f"threshold of {thresh_desc}. All target metadata "
        "columns will remain null.",
        stacklevel=4,
    )


def _populate_paired_target_arrays(
    result_df: pd.DataFrame,
    all_session_pairs: dict[str, tuple[str, float]],
    source_tool: str,
    tgt_lookup: dict[tuple[str, int, str], tuple[int, pd.Timestamp]],
    tgt_t7_lookup: dict[str, Any],
    tgt_recipe_lookup: dict[str, Any],
) -> dict[str, list[Any]]:
    """Populate aligned target column lists for every row in result_df."""
    n_rows = len(result_df)
    cols: dict[str, list[Any]] = {
        "meas": [None] * n_rows,
        "spec": [None] * n_rows,
        "time": [None] * n_rows,
        "diff": [None] * n_rows,
        "t7": [None] * n_rows,
        "recipe": [None] * n_rows,
    }
    has_t7 = "t7_code" in result_df.columns
    has_recipe = "recipe" in result_df.columns
    for row_idx, row in enumerate(result_df.itertuples()):
        if row.tool != source_tool:
            continue
        pair = all_session_pairs.get(str(row.measurement_id))
        if pair is None:
            continue
        tgt_meas, diff_h = pair
        key = (tgt_meas, int(row.die), str(row.region))
        if key not in tgt_lookup:
            continue
        cols["meas"][row_idx] = tgt_meas
        cols["spec"][row_idx], cols["time"][row_idx] = tgt_lookup[key]
        cols["diff"][row_idx] = diff_h
        if has_t7:
            cols["t7"][row_idx] = tgt_t7_lookup.get(tgt_meas)
        if has_recipe:
            cols["recipe"][row_idx] = tgt_recipe_lookup.get(tgt_meas)
    return cols


def _assemble_paired_columns(
    result_df: pd.DataFrame,
    all_session_pairs: dict[str, tuple[str, float]],
    source_tool: str,
    target_tool: str,
    threshold_hours: float,
    subject_thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Populate and append paired target columns to the result DataFrame."""
    tgt_lookup, tgt_t7_lookup, tgt_recipe_lookup = _build_target_lookups(result_df, target_tool)
    _warn_if_no_session_pairs(
        result_df,
        source_tool,
        target_tool,
        all_session_pairs,
        threshold_hours,
        subject_thresholds,
    )
    cols = _populate_paired_target_arrays(
        result_df,
        all_session_pairs,
        source_tool,
        tgt_lookup,
        tgt_t7_lookup,
        tgt_recipe_lookup,
    )

    # Assign populated series back to dataframe columns.
    idx = result_df.index
    col_tool = [target_tool if t == source_tool else None for t in result_df["tool"]]
    result_df["target_tool"] = pd.Series(col_tool, index=idx, dtype="object")
    result_df["target_measurement_id"] = pd.Series(cols["meas"], index=idx, dtype="object")
    result_df["target_spectrum_index"] = pd.Series(cols["spec"], index=idx, dtype="Int64")
    result_df["target_time"] = parse_utc_timestamps(pd.Series(cols["time"], index=idx))
    result_df["time_diff_hours"] = pd.Series(cols["diff"], index=idx, dtype="float64")
    if "t7_code" in result_df.columns:
        result_df["target_t7_code"] = pd.Series(cols["t7"], index=idx, dtype="object")
    if "recipe" in result_df.columns:
        result_df["target_recipe"] = pd.Series(cols["recipe"], index=idx, dtype="object")
    return result_df


def _prepare_pairing_setup(
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None,
) -> tuple[pd.DataFrame, dict[str, Any], list[str | None], bool, Any]:
    """Validate inputs, resolve config, and prepare subjects list."""
    # Validate required subject configuration key and load defaults.
    if config is None or "subject" not in config:
        raise KeyError("Missing required configuration key 'subject' in pairing config.")
    if config["subject"] is None:
        raise ValueError(
            "'subject' in pairing config cannot be None. "
            "Set 'subject': 'all' to pair within each subject separately, "
            "or specify a specific subject string."
        )

    merged_config = resolve_subconfig(PairingConfig, config)
    _validate_runtime_pairing_config(merged_config)

    # Validate metadata required columns and normalize measurement time.
    required_cols = {
        "tool",
        "measurement_id",
        "time",
        "die",
        "region",
        "spectrum_index",
    }
    missing_cols = required_cols - set(df_meta.columns)
    if missing_cols:
        raise KeyError(f"df_meta is missing required columns: {sorted(missing_cols)}")

    result_df = df_meta.copy()
    result_df["time"] = parse_utc_timestamps(result_df["time"])
    has_t7 = "t7_code" in result_df.columns and bool(merged_config.get("match_t7_code", True))
    matcher = _match_sessions_optimal if merged_config["method"] == "optimal" else _match_sessions_greedy

    # Determine unique target subjects for per-subject pairing execution.
    subject_filter = str(merged_config["subject"]).strip()
    if subject_filter.lower() == "all":
        subjects: list[str | None] = (
            list(result_df["subject"].dropna().unique()) if "subject" in result_df.columns else [None]
        )
    else:
        subjects = [subject_filter]

    return result_df, merged_config, subjects, has_t7, matcher


def pair_source_target_spectra(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> SpectralDataBundle:
    """Pair source tool spectra to target tool spectra with 1-to-1 matching.

    Fulfills Stage 2 of AGENTS.md:
    - Performs session-level 1-to-1 matching between source and target tools.
    - Pairs within each specimen subject separately.
    - If t7_code is present, enforces identical t7_code for paired sessions.
    - Adheres to a configurable time threshold (default 12 hours).
    - Appends target pairing information to the metadata DataFrame:
      'target_tool', 'target_measurement_id', 'target_spectrum_index',
      'target_time', 'time_diff_hours', and 'target_t7_code' (if present).
    - For source tool rows, 'target_tool' is always populated with the target
      tool name, even if no matching target session was found.

    Parameters
    ----------
    data : SpectralDataBundle
        Input spectral bundle containing metadata with 'tool',
        'measurement_id', 'time', 'die', 'region', and 'spectrum_index'.
    config : dict[str, Any] | None
        Configuration dictionary containing pairing options.

    Returns
    -------
    SpectralDataBundle
        Validated bundle with pairing columns appended to df_meta.

    Raises
    ------
    KeyError
        If required columns are missing from df_meta.
    ValueError
        If configuration parameters are invalid.
    """
    result_df, cfg, subjects, has_t7, matcher = _prepare_pairing_setup(data.df_meta, config)
    source_tool = cfg["source_tool"]
    target_tool = cfg["target_tool"]
    threshold_hours = float(cfg["time_threshold_hours"])
    subject_thresholds = {str(k): float(v) for k, v in (cfg.get("subject_time_threshold_hours") or {}).items()}

    has_recipe = "recipe" in result_df.columns and bool(cfg.get("match_recipe", True))
    all_session_pairs = _find_all_session_pairs(
        result_df,
        source_tool,
        target_tool,
        threshold_hours,
        matcher,
        subjects,
        has_t7,
        has_recipe=has_recipe,
        subject_thresholds=subject_thresholds,
    )
    df_paired = _assemble_paired_columns(
        result_df,
        all_session_pairs,
        source_tool,
        target_tool,
        threshold_hours,
        subject_thresholds=subject_thresholds,
    )
    return SpectralDataBundle(data.ary_intensity, data.ary_energy, df_paired).validate()
