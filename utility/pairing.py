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


def _safe_to_datetime(series: pd.Series) -> pd.Series:
    """Safely convert a Series to datetime64 handling mixed formats/timezones.

    Parameters
    ----------
    series : pd.Series
        Series containing datetime strings, objects, or timestamps.

    Returns
    -------
    pd.Series
        Converted datetime Series.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    try:
        return pd.to_datetime(series, format="mixed")
    except ValueError:
        return pd.to_datetime(series, format="mixed", utc=True)


def _validate_runtime_pairing_config(config: dict[str, Any]) -> None:
    """Validate runtime-required tool and material fields for pairing."""
    source_tool = config.get("source_tool")
    target_tool = config.get("target_tool")
    if not source_tool or not target_tool:
        raise ValueError(
            "Both 'source_tool' and 'target_tool' must be specified."
        )
    if source_tool == target_tool:
        raise ValueError(
            f"source_tool and target_tool cannot be identical ('{source_tool}')."
        )
    material = config.get("material")
    if not isinstance(material, str) or not material.strip():
        raise ValueError(
            "'material' in pairing config must be a non-empty string or 'all', "
            f"got {material!r}."
        )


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
    delta_hours = (
        np.abs(src_times - tgt_times) / np.timedelta64(1, "h")
    ).astype(np.float64)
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

    # Assign prohibitive penalty cost to pairs exceeding threshold
    penalty = 1e9
    masked_cost = np.where(cost_matrix <= threshold, cost_matrix, penalty)
    try:
        row_ind, col_ind = linear_sum_assignment(masked_cost)
    except Exception as err:
        raise RuntimeError(
            f"Hungarian optimal matching (linear_sum_assignment) failed: {err}"
        ) from err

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


def _split_by_column(
    df: pd.DataFrame, col: str, enabled: bool
) -> list[pd.DataFrame]:
    """Partition df by unique values of col (including NaN) when enabled."""
    if not enabled:
        return [df]
    pools = [df[df[col] == val] for val in df[col].dropna().unique()]
    if df[col].isna().any():
        pools.append(df[df[col].isna()])
    return pools


def _resolve_material_threshold(
    material: str | None,
    default_threshold: float,
    material_thresholds: dict[str, float] | None,
) -> float:
    """Return per-material threshold if configured, else default threshold."""
    if material is not None and material_thresholds and material in material_thresholds:
        return float(material_thresholds[material])
    return default_threshold


def _find_all_session_pairs(
    result_df: pd.DataFrame,
    source_tool: str,
    target_tool: str,
    threshold_hours: float,
    matcher: Any,
    materials: list[str | None],
    has_t7: bool,
    has_recipe: bool = False,
    material_thresholds: dict[str, float] | None = None,
) -> dict[str, tuple[str, float]]:
    """Find 1-to-1 pairs across material, recipe, and t7 partitions."""
    all_session_pairs: dict[str, tuple[str, float]] = {}

    for mat in materials:
        mat_threshold = _resolve_material_threshold(
            mat, threshold_hours, material_thresholds
        )
        df_mat = (
            result_df[result_df["material"] == mat]
            if mat is not None
            else result_df
        )
        for df_rcp in _split_by_column(df_mat, "recipe", has_recipe):
            for df_pool in _split_by_column(df_rcp, "t7_code", has_t7):
                src_sessions_df = _extract_tool_sessions(df_pool, source_tool)
                tgt_sessions_df = _extract_tool_sessions(df_pool, target_tool)
                if src_sessions_df.empty or tgt_sessions_df.empty:
                    continue

                cost_matrix, src_ids, tgt_ids = _compute_cost_matrix(
                    src_sessions_df, tgt_sessions_df
                )
                all_session_pairs.update(
                    matcher(src_ids, tgt_ids, cost_matrix, mat_threshold)
                )

    return all_session_pairs


def _build_target_lookups(
    result_df: pd.DataFrame, target_tool: str
) -> tuple[dict[tuple[str, int, str], tuple[int, pd.Timestamp]], dict[str, Any], dict[str, Any]]:
    """Build O(1) lookups for target spectra, t7_code, and recipe."""
    tgt_spectra = result_df[result_df["tool"] == target_tool]
    tgt_lookup: dict[tuple[str, int, str], tuple[int, pd.Timestamp]] = {
        (str(r.measurement_id), int(r.die), str(r.region)): (
            int(r.spectrum_index),
            pd.Timestamp(r.time),
        )
        for r in tgt_spectra.itertuples()
    }
    tgt_ids = tgt_spectra["measurement_id"].astype(str)
    tgt_t7_lookup: dict[str, Any] = (
        dict(zip(tgt_ids, tgt_spectra["t7_code"], strict=True))
        if "t7_code" in result_df.columns
        else {}
    )
    tgt_recipe_lookup: dict[str, Any] = (
        dict(zip(tgt_ids, tgt_spectra["recipe"], strict=True))
        if "recipe" in result_df.columns
        else {}
    )
    return tgt_lookup, tgt_t7_lookup, tgt_recipe_lookup


def _warn_if_no_session_pairs(
    result_df: pd.DataFrame,
    source_tool: str,
    target_tool: str,
    all_session_pairs: dict[str, tuple[str, float]],
    threshold_hours: float,
    material_thresholds: dict[str, float] | None,
) -> None:
    """Warn if source sessions exist but no pairs formed within threshold."""
    src_mask = result_df["tool"] == source_tool
    if not src_mask.any() or all_session_pairs:
        return
    thresh_desc = f"{threshold_hours} hours"
    if material_thresholds:
        thresh_desc += f" (overrides: {material_thresholds})"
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
    material_thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Populate and append paired target columns to the result DataFrame."""
    tgt_lookup, tgt_t7_lookup, tgt_recipe_lookup = _build_target_lookups(
        result_df, target_tool
    )
    _warn_if_no_session_pairs(
        result_df,
        source_tool,
        target_tool,
        all_session_pairs,
        threshold_hours,
        material_thresholds,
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
    col_tool = [
        target_tool if t == source_tool else None for t in result_df["tool"]
    ]
    result_df["target_tool"] = pd.Series(col_tool, index=idx, dtype="object")
    result_df["target_measurement_id"] = pd.Series(
        cols["meas"], index=idx, dtype="object"
    )
    result_df["target_spectrum_index"] = pd.Series(
        cols["spec"], index=idx, dtype="Int64"
    )
    result_df["target_time"] = pd.to_datetime(pd.Series(cols["time"], index=idx))
    result_df["time_diff_hours"] = pd.Series(
        cols["diff"], index=idx, dtype="float64"
    )
    if "t7_code" in result_df.columns:
        result_df["target_t7_code"] = pd.Series(
            cols["t7"], index=idx, dtype="object"
        )
    if "recipe" in result_df.columns:
        result_df["target_recipe"] = pd.Series(
            cols["recipe"], index=idx, dtype="object"
        )
    return result_df


def _prepare_pairing_setup(
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None,
) -> tuple[pd.DataFrame, dict[str, Any], list[str | None], bool, Any]:
    """Validate inputs, resolve config, and prepare materials list."""
    # Validate required material configuration key and load defaults.
    if config is None or "material" not in config:
        raise KeyError(
            "Missing required configuration key 'material' in pairing config."
        )
    if config["material"] is None:
        raise ValueError(
            "'material' in pairing config cannot be None. "
            "Set 'material': 'all' to pair within each material separately, "
            "or specify a specific material string."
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
        raise KeyError(
            f"df_meta is missing required columns: {sorted(missing_cols)}"
        )

    result_df = df_meta.copy()
    result_df["time"] = _safe_to_datetime(result_df["time"])
    has_t7 = "t7_code" in result_df.columns and bool(
        merged_config.get("match_t7_code", True)
    )
    matcher = (
        _match_sessions_optimal
        if merged_config["method"] == "optimal"
        else _match_sessions_greedy
    )

    # Determine unique target materials for per-material pairing execution.
    material_filter = str(merged_config["material"]).strip()
    if material_filter.lower() == "all":
        materials: list[str | None] = (
            list(result_df["material"].dropna().unique())
            if "material" in result_df.columns
            else [None]
        )
    else:
        materials = [material_filter]

    return result_df, merged_config, materials, has_t7, matcher


def pair_source_target_spectra(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> SpectralDataBundle:
    """Pair source tool spectra to target tool spectra with 1-to-1 matching.

    Fulfills Stage 2 of AGENTS.md:
    - Performs session-level 1-to-1 matching between source and target tools.
    - Pairs within each specimen material separately.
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
    result_df, cfg, materials, has_t7, matcher = _prepare_pairing_setup(
        data.df_meta, config
    )
    source_tool = cfg["source_tool"]
    target_tool = cfg["target_tool"]
    threshold_hours = float(cfg["time_threshold_hours"])
    material_thresholds = {
        str(k): float(v)
        for k, v in (cfg.get("material_time_threshold_hours") or {}).items()
    }

    has_recipe = "recipe" in result_df.columns and bool(
        cfg.get("match_recipe", True)
    )
    all_session_pairs = _find_all_session_pairs(
        result_df,
        source_tool,
        target_tool,
        threshold_hours,
        matcher,
        materials,
        has_t7,
        has_recipe=has_recipe,
        material_thresholds=material_thresholds,
    )
    df_paired = _assemble_paired_columns(
        result_df,
        all_session_pairs,
        source_tool,
        target_tool,
        threshold_hours,
        material_thresholds=material_thresholds,
    )
    return SpectralDataBundle(
        data.ary_intensity, data.ary_energy, df_paired
    ).validate()
