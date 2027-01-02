"""Paired cross-tool intensity ratio and variance decomposition utilities.

Provides pure numerical computation of anchor-normalized double ratios (peak
height and Shirley-subtracted net area), signed pairing lag, physical wafer
reuse counts (grouped by ``t7_code``), inter-tool spot offsets, excursion
flagging, and progressive cross-validated R^2 decomposition.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

from schemas.bundle import SpectralDataBundle, resolve_row_valid_lengths
from utility.pairing import parse_utc_timestamps
from utility.shirley import calculate_shirley_backgrounds_batch

__all__ = [
    "compute_paired_intensity_ratios",
    "compute_ratio_variance_decomposition",
    "compute_spot_distance_spread_summary",
]

_VALID_METRICS: tuple[str, ...] = ("peak", "area")
_REQUIRED_META_COLS: set[str] = {
    "spectrum_index",
    "target_spectrum_index",
    "region",
    "time",
    "die",
}


def _validate_ratio_inputs(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
) -> None:
    """Validate array row counts and required df_meta columns."""
    if df_meta.empty:
        raise ValueError("df_meta cannot be empty.")
    missing = _REQUIRED_META_COLS - set(df_meta.columns)
    if missing:
        raise KeyError(f"df_meta missing columns: {sorted(missing)}")
    if len(ary_intensity) != len(ary_energy):
        raise ValueError(
            f"ary_intensity and ary_energy must have equal row counts, got {len(ary_intensity)} vs {len(ary_energy)}."
        )


def _validate_metric_name(metric: str) -> str:
    """Validate metric selector is 'peak' or 'area'."""
    norm = str(metric).lower()
    if norm not in _VALID_METRICS:
        raise ValueError(f"Invalid metric '{metric}'. Supported options: {list(_VALID_METRICS)}.")
    return norm


def _resolve_anchor_region(
    available_regions: list[str],
    configured_anchor: str | None,
) -> str:
    """Resolve anchor region, raising if an explicit anchor is missing."""
    if configured_anchor is not None:
        anchor = str(configured_anchor)
        if anchor not in available_regions:
            raise ValueError(f"Configured anchor_region '{anchor}' not found in paired regions: {available_regions}.")
        return anchor
    if "O1s" in available_regions:
        return "O1s"
    return available_regions[0]


def _resolve_target_region(
    available_regions: list[str],
    anchor_region: str,
    cfg: dict[str, Any],
) -> str:
    """Resolve primary diagnostic region (preferring C1s if present)."""
    explicit = cfg.get("target_region")
    if explicit is not None:
        target = str(explicit)
        if target not in available_regions:
            raise ValueError(f"Configured target_region '{target}' not found in paired regions: {available_regions}.")
        return target
    if "C1s" in available_regions:
        return "C1s"
    example_reg = cfg.get("example_region")
    if example_reg is not None and str(example_reg) in available_regions:
        return str(example_reg)
    non_anchor = [r for r in available_regions if r != anchor_region]
    return non_anchor[0] if non_anchor else available_regions[0]


def _parse_utc_timestamp(value: Any) -> pd.Timestamp:
    """Parse a single timestamp scalar strictly to timezone-aware UTC."""
    return parse_utc_timestamps(pd.Series([value])).iloc[0]


def _build_spectrum_lookups(
    df_meta: pd.DataFrame,
) -> tuple[dict[int, pd.Timestamp], dict[int, float], dict[int, float]]:
    """Build O(1) lookups by spectrum_index for time, die_x, and die_y."""
    spec_idx = df_meta["spectrum_index"].to_numpy(dtype=int)
    times = parse_utc_timestamps(df_meta["time"])
    time_map = dict(zip(spec_idx, times, strict=True))
    x_map = (
        dict(zip(spec_idx, pd.to_numeric(df_meta["die_x"], errors="coerce"), strict=True))
        if "die_x" in df_meta.columns
        else {}
    )
    y_map = (
        dict(zip(spec_idx, pd.to_numeric(df_meta["die_y"], errors="coerce"), strict=True))
        if "die_y" in df_meta.columns
        else {}
    )
    return time_map, x_map, y_map


def _compute_t7_reuse_counts(paired: pd.DataFrame) -> pd.Series:
    """Assign 1-based chronological reuse count per physical t7_code."""
    if "t7_code" not in paired.columns:
        return pd.Series(np.nan, index=paired.index, dtype="float64")

    # Use measurement_id when present, falling back per-row to timestamp.
    work = paired.copy()
    work["time_dt"] = parse_utc_timestamps(work["time"])
    if "measurement_id" in work.columns:
        work["session_key"] = np.where(
            work["measurement_id"].notna(),
            work["measurement_id"].astype(str),
            work["time_dt"].astype(str),
        )
    else:
        work["session_key"] = work["time_dt"].astype(str)

    valid = work[work["t7_code"].notna()]
    if valid.empty:
        return pd.Series(np.nan, index=paired.index, dtype="float64")

    sessions = (
        valid.groupby(["t7_code", "session_key"], as_index=False)["time_dt"]
        .min()
        .sort_values(["t7_code", "time_dt", "session_key"])
    )
    sessions["reuse_count"] = sessions.groupby("t7_code").cumcount() + 1
    reuse_map = {(str(r.t7_code), str(r.session_key)): float(r.reuse_count) for r in sessions.itertuples(index=False)}
    return pd.Series(
        [
            reuse_map.get((str(t7), str(sk)), np.nan) if pd.notna(t7) else np.nan
            for t7, sk in zip(work["t7_code"], work["session_key"], strict=True)
        ],
        index=paired.index,
        dtype="float64",
    )


def _compute_spot_offsets(
    src_idx: int,
    tgt_idx: int,
    x_map: dict[int, float],
    y_map: dict[int, float],
) -> dict[str, float]:
    """Extract source/target die coordinates and inter-tool spot offset."""
    src_x = float(x_map.get(src_idx, np.nan))
    src_y = float(y_map.get(src_idx, np.nan))
    tgt_x = float(x_map.get(tgt_idx, np.nan))
    tgt_y = float(y_map.get(tgt_idx, np.nan))
    dx = tgt_x - src_x
    dy = tgt_y - src_y
    dist = float(np.hypot(dx, dy)) if np.isfinite(dx) and np.isfinite(dy) else np.nan
    return {
        "source_die_x": src_x,
        "source_die_y": src_y,
        "target_die_x": tgt_x,
        "target_die_y": tgt_y,
        "delta_die_x": dx,
        "delta_die_y": dy,
        "inter_tool_spot_distance": dist,
    }


def _safe_divide(num: np.ndarray, den: np.ndarray, eps: float) -> np.ndarray:
    """Divide arrays elementwise, returning NaN where denominator <= eps."""
    out = np.full(len(num), np.nan, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den > eps)
    out[valid] = num[valid] / den[valid]
    return out


def _safe_log(vals: np.ndarray, eps: float) -> np.ndarray:
    """Compute natural log safely, returning NaN where value <= eps."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    valid = np.isfinite(vals) & (vals > eps)
    out[valid] = np.log(vals[valid])
    return out


def _optional_str(
    row: Any,
    col: str,
    columns: set[str],
    default: str | None = None,
) -> str | None:
    """Extract non-null string field from a namedtuple row or return default."""
    if col not in columns:
        return default
    val = getattr(row, col, None)
    if pd.isna(val):
        return default
    text = str(val)
    return text if text else default


def _extract_row_trace_metadata(
    row: Any,
    columns: set[str],
    reuse_count: float,
) -> dict[str, Any]:
    """Extract optional identifier and split metadata for one paired row."""
    return {
        "subject": _optional_str(row, "subject", columns, default="Unknown"),
        "measurement_id": _optional_str(row, "measurement_id", columns),
        "target_measurement_id": _optional_str(row, "target_measurement_id", columns),
        "source_tool": _optional_str(row, "tool", columns),
        "target_tool": _optional_str(row, "target_tool", columns),
        "split": _optional_str(row, "split", columns),
        "t7_code": _optional_str(row, "t7_code", columns),
        "t7_reuse_count": reuse_count,
    }


def _resolve_target_timestamp(
    row: Any,
    columns: set[str],
    tgt_idx: int,
    time_map: dict[int, pd.Timestamp],
) -> pd.Timestamp:
    """Resolve paired target measurement timestamp from row or lookup map."""
    if "target_time" in columns and pd.notna(row.target_time):
        return _parse_utc_timestamp(row.target_time)
    return _parse_utc_timestamp(time_map.get(tgt_idx, pd.NaT))


def _attach_double_ratios(
    df_out: pd.DataFrame,
    anchor_region: str,
    eps: float,
) -> pd.DataFrame:
    """Compute anchor-normalized intensities and double ratios per die."""
    session_key = ["measurement_id", "die"] if df_out["measurement_id"].notna().all() else ["time", "die"]
    anchor_rows = df_out[df_out["region"] == anchor_region][
        session_key
        + [
            "source_peak_intensity",
            "target_peak_intensity",
            "source_area",
            "target_area",
        ]
    ].rename(
        columns={
            "source_peak_intensity": "anchor_source_peak_intensity",
            "target_peak_intensity": "anchor_target_peak_intensity",
            "source_area": "anchor_source_area",
            "target_area": "anchor_target_area",
        }
    )
    anchor_rows = anchor_rows.drop_duplicates(subset=session_key, keep="first")
    merged = df_out.merge(anchor_rows, on=session_key, how="left")
    merged["anchor_region"] = anchor_region

    # Compute peak-height and area anchor-normalized double ratios.
    for prefix, src_col, tgt_col, a_src_col, a_tgt_col in (
        (
            "peak",
            "source_peak_intensity",
            "target_peak_intensity",
            "anchor_source_peak_intensity",
            "anchor_target_peak_intensity",
        ),
        (
            "area",
            "source_area",
            "target_area",
            "anchor_source_area",
            "anchor_target_area",
        ),
    ):
        src_norm = _safe_divide(
            merged[src_col].to_numpy(dtype=np.float64),
            merged[a_src_col].to_numpy(dtype=np.float64),
            eps,
        )
        tgt_norm = _safe_divide(
            merged[tgt_col].to_numpy(dtype=np.float64),
            merged[a_tgt_col].to_numpy(dtype=np.float64),
            eps,
        )
        dbl = _safe_divide(tgt_norm, src_norm, eps)
        merged[f"source_anchor_normalized_{prefix}"] = src_norm
        merged[f"target_anchor_normalized_{prefix}"] = tgt_norm
        merged[f"{prefix}_double_ratio"] = dbl
        merged[f"log_{prefix}_double_ratio"] = _safe_log(dbl, eps)
    return merged


def _metric_column_prefix(metric: str) -> str:
    """Map validated metric selector ('peak' or 'area') to column prefix."""
    return _validate_metric_name(metric)


def _flag_excursion_rows(
    df_out: pd.DataFrame,
    target_region: str,
    cfg: dict[str, Any],
) -> pd.Series:
    """Flag excursion rows via explicit window or robust MAD outlier rule."""
    excursion_window = cfg.get("excursion_window")
    if excursion_window is not None:
        if not isinstance(excursion_window, (list, tuple)) or len(excursion_window) != 2:
            raise ValueError(f"excursion_window must be a 2-element [start, end] pair, got {excursion_window!r}.")
        t_start = _parse_utc_timestamp(excursion_window[0])
        t_end = _parse_utc_timestamp(excursion_window[1])
        return (df_out["time"] >= t_start) & (df_out["time"] <= t_end)

    # Auto-detect excursion sessions using MAD on target log double ratio.
    default_metric = str(cfg.get("metric", "peak"))
    prefix = _metric_column_prefix(str(cfg.get("excursion_metric", default_metric)))
    log_col = f"log_{prefix}_double_ratio"
    mad_thresh = float(cfg.get("excursion_mad_threshold", 3.0))
    sub = df_out[df_out["region"] == target_region]
    vals = sub[log_col].to_numpy(dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size < 4:
        return pd.Series(False, index=df_out.index, dtype=bool)
    med = float(np.median(finite))
    mad_sigma = 1.4826 * float(np.median(np.abs(finite - med)))
    if mad_sigma <= 1e-12:
        return pd.Series(False, index=df_out.index, dtype=bool)

    flagged = np.isfinite(vals) & (np.abs(vals - med) > mad_thresh * mad_sigma)
    key_col = "measurement_id" if df_out["measurement_id"].notna().all() else "time"
    excursion_keys = set(sub.loc[flagged, key_col].tolist())
    return df_out[key_col].isin(excursion_keys)


def _resolve_pair_areas(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    paired: pd.DataFrame,
    quant_cfg: dict[str, Any],
    *,
    recompute_shirley: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Read precomputed df_meta['area'] or compute via 2D batch Shirley."""
    src_indices = paired["spectrum_index"].to_numpy(dtype=int)
    tgt_indices = paired["target_spectrum_index"].to_numpy(dtype=int)
    if "area" in df_meta.columns and not recompute_shirley:
        all_idx = df_meta["spectrum_index"].to_numpy(dtype=int)
        all_area = df_meta["area"].to_numpy(dtype=np.float64)
        area_map = dict(zip(all_idx.tolist(), all_area.tolist(), strict=True))
        src_areas = np.array(
            [area_map.get(int(i), np.nan) for i in src_indices],
            dtype=np.float64,
        )
        tgt_areas = np.array(
            [area_map.get(int(i), np.nan) for i in tgt_indices],
            dtype=np.float64,
        )
        if np.all(np.isfinite(src_areas)) and np.all(np.isfinite(tgt_areas)):
            return src_areas, tgt_areas

    # Standalone fallback: batch 2D Shirley once per (region, n_points).
    regions = paired["region"].astype(str).to_numpy()
    src_lengths = resolve_row_valid_lengths(paired, ary_intensity, src_indices)
    tgt_lengths = np.sum(np.isfinite(ary_intensity[tgt_indices]), axis=1).astype(int)
    src_areas = np.empty(len(paired), dtype=np.float64)
    tgt_areas = np.empty(len(paired), dtype=np.float64)
    for reg in pd.unique(regions):
        reg_mask = regions == reg
        r_cfg = {**quant_cfg, "region": str(reg)}
        for n_pts in np.unique(src_lengths[reg_mask]):
            n_int = int(n_pts)
            pos = np.flatnonzero(reg_mask & (src_lengths == n_int))
            src_areas[pos] = calculate_shirley_backgrounds_batch(
                ary_intensity[src_indices[pos], :n_int],
                ary_energy[src_indices[pos], :n_int],
                config=r_cfg,
            )
        for n_pts in np.unique(tgt_lengths[reg_mask]):
            n_int = int(n_pts)
            pos = np.flatnonzero(reg_mask & (tgt_lengths == n_int))
            tgt_areas[pos] = calculate_shirley_backgrounds_batch(
                ary_intensity[tgt_indices[pos], :n_int],
                ary_energy[tgt_indices[pos], :n_int],
                config=r_cfg,
            )
    return src_areas, tgt_areas


def _compute_paired_row_metrics(
    row: Any,
    ary_intensity: np.ndarray,
    lookups: tuple[dict[int, pd.Timestamp], dict[int, float], dict[int, float]],
    columns: set[str],
    pair_areas: tuple[float, float],
    reuse_count: float,
) -> dict[str, Any]:
    """Compute peak height, Shirley area, lag, and spot offset for one pair."""
    time_map, x_map, y_map = lookups
    src_idx = int(row.spectrum_index)
    tgt_idx = int(row.target_spectrum_index)
    src_area, tgt_area = pair_areas

    # Resolve source/target timestamps and signed inter-tool lag in hours.
    src_time = _parse_utc_timestamp(row.time)
    tgt_time = _resolve_target_timestamp(row, columns, tgt_idx, time_map)
    signed_dt_h = (
        float((tgt_time - src_time).total_seconds() / 3600.0) if pd.notna(tgt_time) and pd.notna(src_time) else np.nan
    )

    # Combine trace metadata, spectral metrics, and die spot offsets.
    return {
        **_extract_row_trace_metadata(row, columns, reuse_count),
        "region": str(row.region),
        "time": src_time,
        "target_time": tgt_time,
        "signed_time_diff_hours": signed_dt_h,
        "die": int(row.die),
        "source_spectrum_index": src_idx,
        "target_spectrum_index": tgt_idx,
        "source_peak_intensity": float(np.nanmax(ary_intensity[src_idx])),
        "target_peak_intensity": float(np.nanmax(ary_intensity[tgt_idx])),
        "source_area": float(src_area),
        "target_area": float(tgt_area),
        **_compute_spot_offsets(src_idx, tgt_idx, x_map, y_map),
    }


def compute_paired_intensity_ratios(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
    *,
    recompute_shirley: bool = False,
) -> pd.DataFrame:
    """Compute anchor-normalized double ratios and diagnostics for paired data.

    Parameters
    ----------
    data : SpectralDataBundle
        Canonical spectral bundle containing paired metadata including
        ``spectrum_index``, ``target_spectrum_index``, ``region``, ``time``,
        and ``die``.
    config : dict[str, Any] | None, optional
        Optional settings: ``source_tool``, ``anchor_region``,
        ``target_region``, ``example_region``, ``excursion_window``,
        ``excursion_mad_threshold``, ``excursion_metric``, ``eps``, and
        ``quantification_config``.
    recompute_shirley : bool, default False
        When True, ignore precomputed ``df_meta['area']`` and recompute Shirley areas.

    Returns
    -------
    pd.DataFrame
        Tidy paired intensity-ratio diagnostic table (empty if no pairs exist).
    """
    ary_intensity, ary_energy, df_meta = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    _validate_ratio_inputs(ary_intensity, ary_energy, df_meta)
    cfg = config or {}
    eps = float(cfg.get("eps", 1e-12))
    src_tool = cfg.get("source_tool")
    quant_cfg = dict(cfg.get("quantification_config") or {})

    # Filter to paired source rows and compute reuse counts before row loop.
    paired = df_meta[df_meta["target_spectrum_index"].notna()].copy()
    if src_tool is not None and "tool" in paired.columns:
        paired = paired[paired["tool"].astype(str) == str(src_tool)]
    if paired.empty:
        return pd.DataFrame()

    avail_regions = sorted(paired["region"].dropna().astype(str).unique())
    anchor_region = _resolve_anchor_region(avail_regions, cfg.get("anchor_region"))
    target_region = _resolve_target_region(avail_regions, anchor_region, cfg)
    lookups = _build_spectrum_lookups(df_meta)
    reuse_counts = _compute_t7_reuse_counts(paired)
    src_areas, tgt_areas = _resolve_pair_areas(
        ary_intensity,
        ary_energy,
        df_meta,
        paired,
        quant_cfg,
        recompute_shirley=recompute_shirley,
    )
    columns = set(paired.columns)

    # Extract peak heights, Shirley areas, signed lag, and spot offsets.
    records = [
        _compute_paired_row_metrics(row, ary_intensity, lookups, columns, (sa, ta), rc)
        for row, sa, ta, rc in zip(
            paired.itertuples(index=False),
            src_areas.tolist(),
            tgt_areas.tolist(),
            reuse_counts.tolist(),
            strict=True,
        )
    ]
    df_out = _attach_double_ratios(pd.DataFrame(records), anchor_region, eps)
    df_out["target_region"] = target_region
    df_out["is_excursion"] = _flag_excursion_rows(df_out, target_region, cfg)
    return _attach_prior_shot_and_center_distances(df_out, df_meta)


def _extract_unique_shots(df_meta: pd.DataFrame) -> pd.DataFrame:
    """Extract one row per physical (measurement, die) shot across tools."""
    # Normalize timestamps, coordinates, and shot identifiers across tools.
    work = df_meta.copy()
    work["time_dt"] = parse_utc_timestamps(work["time"])
    work["die_x_num"] = pd.to_numeric(work["die_x"], errors="coerce")
    work["die_y_num"] = pd.to_numeric(work["die_y"], errors="coerce")
    tool_s = work["tool"].astype(str) if "tool" in work.columns else "unknown"
    if "measurement_id" in work.columns:
        work["shot_key"] = np.where(
            work["measurement_id"].notna(),
            work["measurement_id"].astype(str),
            tool_s + "|" + work["time_dt"].astype(str),
        )
    else:
        work["shot_key"] = tool_s + "|" + work["time_dt"].astype(str)

    # Preserve missing t7_code as None so unknown wafers are never grouped.
    if "t7_code" in work.columns:
        work["t7_key"] = work["t7_code"].where(work["t7_code"].notna(), None)
    else:
        work["t7_key"] = None

    return work.groupby(["shot_key", "die"], as_index=False, dropna=False).agg(
        t7_key=("t7_key", "first"),
        time_dt=("time_dt", "min"),
        die_x_num=("die_x_num", "first"),
        die_y_num=("die_y_num", "first"),
    )


def _compute_group_prior_distances(grp: pd.DataFrame) -> dict[Any, float]:
    """Compute min Euclidean distance to strictly earlier shots in a group."""
    ordered = grp.sort_values(["time_dt", "shot_key"], kind="mergesort")
    times = ordered["time_dt"].to_numpy()
    xs = ordered["die_x_num"].to_numpy(dtype=np.float64)
    ys = ordered["die_y_num"].to_numpy(dtype=np.float64)
    shot_keys = ordered["shot_key"].tolist()
    dies = ordered["die"].tolist()
    result: dict[tuple[Any, Any], float] = {}
    for k in range(len(ordered)):
        key = (shot_keys[k], dies[k])
        if not (np.isfinite(xs[k]) and np.isfinite(ys[k]) and pd.notna(times[k])):
            result[key] = np.nan
            continue
        prior = (times < times[k]) & np.isfinite(xs) & np.isfinite(ys)
        if not np.any(prior):
            result[key] = np.nan
            continue
        dists = np.hypot(xs[k] - xs[prior], ys[k] - ys[prior])
        result[key] = float(np.min(dists))
    return result


def _compute_die_center_distances(shots: pd.DataFrame) -> dict[Any, float]:
    """Compute Euclidean distance from each die's median (die_x, die_y)."""
    medians = shots.dropna(subset=["die_x_num", "die_y_num"]).groupby("die")[["die_x_num", "die_y_num"]].median()
    center_map: dict[tuple[Any, Any], float] = {}
    for row in shots.itertuples(index=False):
        key = (row.shot_key, row.die)
        if row.die not in medians.index or not np.isfinite(row.die_x_num) or not np.isfinite(row.die_y_num):
            center_map[key] = np.nan
            continue
        mx = float(medians.loc[row.die, "die_x_num"])
        my = float(medians.loc[row.die, "die_y_num"])
        center_map[key] = float(np.hypot(row.die_x_num - mx, row.die_y_num - my))
    return center_map


def _build_shot_key_by_spectrum(df_meta: pd.DataFrame) -> dict[int, tuple[Any, Any]]:
    """Map spectrum_index to (shot_key, die) matching _extract_unique_shots."""
    work = df_meta.copy()
    time_s = parse_utc_timestamps(work["time"]).astype(str)
    tool_s = work["tool"].astype(str) if "tool" in work.columns else "unknown"
    if "measurement_id" in work.columns:
        keys = np.where(
            work["measurement_id"].notna(),
            work["measurement_id"].astype(str),
            tool_s + "|" + time_s,
        )
    else:
        keys = (tool_s + "|" + time_s).to_numpy()
    return {
        int(idx): (str(sk), d)
        for idx, sk, d in zip(
            work["spectrum_index"].to_numpy(dtype=int),
            keys,
            work["die"].tolist(),
            strict=True,
        )
    }


def _map_shot_values(
    shot_keys: list[tuple[Any, Any] | None],
    value_map: dict[tuple[Any, Any], float],
) -> list[float]:
    """Map a list of optional (shot_key, die) tuples through value_map."""
    return [value_map.get(key, np.nan) if key is not None else np.nan for key in shot_keys]


def _has_finite_die_xy(df_meta: pd.DataFrame) -> bool:
    """Return True when both die_x and die_y exist with non-null entries."""
    if not {"die_x", "die_y"}.issubset(df_meta.columns):
        return False
    has_x = pd.to_numeric(df_meta["die_x"], errors="coerce").notna().any()
    has_y = pd.to_numeric(df_meta["die_y"], errors="coerce").notna().any()
    return bool(has_x and has_y)


def _attach_prior_shot_and_center_distances(
    df_out: pd.DataFrame,
    df_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Attach prior-shot min distances and die-center offsets to df_out."""
    out_cols = (
        "source_prior_shot_min_distance",
        "target_prior_shot_min_distance",
        "source_die_center_distance",
        "target_die_center_distance",
    )
    if not _has_finite_die_xy(df_meta):
        for col in out_cols:
            df_out[col] = np.nan
        return df_out

    # Deduplicate shots across tools; skip null t7_key when t7_code is used.
    shots = _extract_unique_shots(df_meta)
    use_t7 = shots["t7_key"].notna().any()
    group_cols = ["t7_key", "die"] if use_t7 else ["die"]
    prior_map: dict[tuple[Any, Any], float] = {}
    for _, grp in shots.groupby(group_cols, dropna=use_t7):
        prior_map.update(_compute_group_prior_distances(grp))
    center_map = _compute_die_center_distances(shots)

    # Map shot-level distances back onto paired source and target spectrum rows.
    spec_to_shot = _build_shot_key_by_spectrum(df_meta)
    src_shots = [spec_to_shot.get(int(i)) for i in df_out["source_spectrum_index"].to_numpy(dtype=int)]
    tgt_shots = [spec_to_shot.get(int(i)) for i in df_out["target_spectrum_index"].to_numpy(dtype=int)]
    df_out["source_prior_shot_min_distance"] = _map_shot_values(src_shots, prior_map)
    df_out["target_prior_shot_min_distance"] = _map_shot_values(tgt_shots, prior_map)
    df_out["source_die_center_distance"] = _map_shot_values(src_shots, center_map)
    df_out["target_die_center_distance"] = _map_shot_values(tgt_shots, center_map)
    return df_out


def _bootstrap_std_ci(
    vals: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Compute bootstrap 95% CI for sample standard deviation (ddof=1)."""
    n_vals = vals.size
    if n_vals < 3 or n_bootstrap <= 0:
        return np.nan, np.nan
    indices = rng.integers(0, n_vals, size=(n_bootstrap, n_vals))
    boot_stds = np.std(vals[indices], axis=1, ddof=1)
    return float(np.quantile(boot_stds, 0.025)), float(np.quantile(boot_stds, 0.975))


def _format_bin_label(lo: float, hi: float) -> str:
    """Format half-open distance bin label in mm."""
    if not np.isfinite(hi):
        return f"≥{lo:g}"
    return f"[{lo:g}, {hi:g})"


def _summarize_distance_bin(
    log_vals: np.ndarray,
    ratio_vals: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    """Compute sample count, std, bootstrap CI, IQR, and median for one bin."""
    n_samples = int(log_vals.size)
    if n_samples == 0:
        return {
            "n_samples": 0,
            "std_log_ratio": np.nan,
            "std_ci_low": np.nan,
            "std_ci_high": np.nan,
            "iqr_ratio": np.nan,
            "median_ratio": np.nan,
        }
    std_val = float(np.std(log_vals, ddof=1)) if n_samples >= 2 else np.nan
    ci_lo, ci_hi = _bootstrap_std_ci(log_vals, n_bootstrap, rng)
    q25, q50, q75 = np.quantile(ratio_vals, [0.25, 0.5, 0.75])
    return {
        "n_samples": n_samples,
        "std_log_ratio": std_val,
        "std_ci_low": ci_lo,
        "std_ci_high": ci_hi,
        "iqr_ratio": float(q75 - q25),
        "median_ratio": float(q50),
    }


def _compute_spread_bin_rows(
    dist_all: np.ndarray,
    log_all: np.ndarray,
    ratio_all: np.ndarray,
    subsets: tuple[tuple[str, np.ndarray], ...],
    edges: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Compute binned spread and bootstrap CI rows across subset masks."""
    rows: list[dict[str, Any]] = []
    n_bins = len(edges) - 1
    for subset_name, sub_mask in subsets:
        for b_idx in range(n_bins):
            lo, hi = float(edges[b_idx]), float(edges[b_idx + 1])
            upper = dist_all <= hi if b_idx == n_bins - 1 else dist_all < hi
            in_bin = sub_mask & (dist_all >= lo) & upper
            stats = _summarize_distance_bin(log_all[in_bin], ratio_all[in_bin], n_bootstrap, rng)
            rows.append(
                {
                    "subset": subset_name,
                    "bin_index": b_idx,
                    "bin_label": _format_bin_label(lo, hi),
                    "bin_low": lo,
                    "bin_high": hi,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def compute_spot_distance_spread_summary(
    df_ratios: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Summarize double-ratio spread and counts binned by spot distance.

    Parameters
    ----------
    df_ratios : pd.DataFrame
        Output DataFrame from ``compute_paired_intensity_ratios``.
    config : dict[str, Any] | None, optional
        Optional settings: ``target_region``, ``metric`` ('peak' or
        'area'), ``bin_edges`` (mm), ``n_bootstrap`` (default 200),
        and ``seed`` (default 42).

    Returns
    -------
    pd.DataFrame
        Tidy summary table across ``subset`` ('all' or 'normal') and distance
        bins containing ``bin_index``, ``bin_label``, ``bin_low``, ``bin_high``,
        ``n_samples``, ``std_log_ratio``, ``std_ci_low``, ``std_ci_high``,
        ``iqr_ratio``, and ``median_ratio``.
    """
    if df_ratios.empty or "inter_tool_spot_distance" not in df_ratios.columns:
        return pd.DataFrame()
    cfg = config or {}
    prefix = _metric_column_prefix(str(cfg.get("metric", "peak")))
    ratio_col = f"{prefix}_double_ratio"
    log_col = f"log_{prefix}_double_ratio"
    default_target = (
        str(df_ratios["target_region"].iloc[0])
        if "target_region" in df_ratios.columns
        else str(df_ratios["region"].iloc[0])
    )
    target_region = str(cfg.get("target_region") or default_target)
    edges = np.asarray(
        cfg.get("bin_edges", [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.5, np.inf]),
        dtype=np.float64,
    )
    n_bootstrap = int(cfg.get("n_bootstrap", 200))
    rng = np.random.default_rng(int(cfg.get("seed", 42)))

    # Filter to finite target-region rows before binning across subsets.
    sub = df_ratios[df_ratios["region"] == target_region].copy()
    if sub.empty:
        return pd.DataFrame()
    dist_all = sub["inter_tool_spot_distance"].to_numpy(dtype=np.float64)
    ratio_all = sub[ratio_col].to_numpy(dtype=np.float64)
    log_all = sub[log_col].to_numpy(dtype=np.float64)
    valid = np.isfinite(dist_all) & np.isfinite(ratio_all) & np.isfinite(log_all)
    if not np.any(valid):
        return pd.DataFrame()

    exc_mask = (
        sub["is_excursion"].fillna(False).to_numpy(dtype=bool)
        if "is_excursion" in sub.columns
        else np.zeros(len(sub), dtype=bool)
    )
    subsets = (("all", valid), ("normal", valid & ~exc_mask))
    return _compute_spread_bin_rows(dist_all, log_all, ratio_all, subsets, edges, n_bootstrap, rng)


def _fit_transform_bspline_basis(
    train_vals: np.ndarray,
    val_vals: np.ndarray,
    n_knots: int,
    degree: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit B-spline knots strictly on train_vals and transform both folds."""
    lo = float(np.min(train_vals))
    hi = float(np.max(train_vals))
    if hi <= lo:
        return (
            np.zeros((len(train_vals), 1), dtype=np.float64),
            np.zeros((len(val_vals), 1), dtype=np.float64),
        )
    base_knots = np.linspace(lo, hi, n_knots)
    step = float(base_knots[1] - base_knots[0])
    left = base_knots[0] - step * np.arange(degree, 0, -1)
    right = base_knots[-1] + step * np.arange(1, degree + 1)
    knots = np.concatenate([left, base_knots, right])
    # Clip validation coordinates to training domain to avoid spline extrapolation errors.
    tr_design = BSpline.design_matrix(train_vals, knots, degree).toarray()[:, :-1]
    va_design = BSpline.design_matrix(np.clip(val_vals, lo, hi), knots, degree).toarray()[:, :-1]
    return tr_design, va_design


def _fit_transform_time_features(
    time_dt: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit calendar-time anchor, median, and spline knots strictly on train fold."""
    t_train = time_dt.iloc[train_idx]
    t_val = time_dt.iloc[val_idx]
    valid_train = t_train.dropna()
    if valid_train.empty:
        return (
            np.empty((len(train_idx), 0), dtype=np.float64),
            np.empty((len(val_idx), 0), dtype=np.float64),
        )
    origin = valid_train.min()
    tr_days = (t_train - origin).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    va_days = (t_val - origin).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    finite_tr = tr_days[np.isfinite(tr_days)]
    med = float(np.median(finite_tr))
    tr_rel = np.where(np.isfinite(tr_days), tr_days, med)
    va_rel = np.where(np.isfinite(va_days), va_days, med)
    n_unique = len(np.unique(finite_tr))
    if n_unique >= 4:
        n_knots = min(6, max(3, n_unique // 3 + 1))
        return _fit_transform_bspline_basis(tr_rel, va_rel, n_knots=n_knots, degree=3)
    return tr_rel.reshape(-1, 1), va_rel.reshape(-1, 1)


def _fit_transform_numeric_block(
    df_sub: pd.DataFrame,
    cols: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit median imputation and constant-column filtering strictly on train fold."""
    tr_blocks: list[np.ndarray] = []
    va_blocks: list[np.ndarray] = []
    for col in cols:
        if col not in df_sub.columns:
            continue
        arr = pd.to_numeric(df_sub[col], errors="coerce").to_numpy(dtype=np.float64)
        tr_arr = arr[train_idx]
        va_arr = arr[val_idx]
        finite_tr = tr_arr[np.isfinite(tr_arr)]
        if finite_tr.size == 0 or np.nanstd(finite_tr) <= 1e-12:
            continue
        med = float(np.median(finite_tr))
        tr_blocks.append(np.where(np.isfinite(tr_arr), tr_arr, med).reshape(-1, 1))
        va_blocks.append(np.where(np.isfinite(va_arr), va_arr, med).reshape(-1, 1))
    if not tr_blocks:
        return (
            np.empty((len(train_idx), 0), dtype=np.float64),
            np.empty((len(val_idx), 0), dtype=np.float64),
        )
    return np.hstack(tr_blocks), np.hstack(va_blocks)


def _fit_transform_one_hot_block(
    df_sub: pd.DataFrame,
    col: str,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one-hot categories strictly on train fold (unseen val -> all zeros)."""
    if col not in df_sub.columns:
        return (
            np.empty((len(train_idx), 0), dtype=np.float64),
            np.empty((len(val_idx), 0), dtype=np.float64),
        )
    tr_series = df_sub[col].iloc[train_idx]
    categories = sorted(tr_series.dropna().astype(str).unique())
    if len(categories) < 2:
        return (
            np.empty((len(train_idx), 0), dtype=np.float64),
            np.empty((len(val_idx), 0), dtype=np.float64),
        )
    kept_cats = categories[1:]
    tr_vals = tr_series.astype(str).to_numpy()
    va_vals = df_sub[col].iloc[val_idx].astype(str).to_numpy()
    tr_enc = np.column_stack([(tr_vals == cat).astype(np.float64) for cat in kept_cats])
    va_enc = np.column_stack([(va_vals == cat).astype(np.float64) for cat in kept_cats])
    return tr_enc, va_enc


def _prepare_source_ratio_frame(
    df_all: pd.DataFrame,
    df_sub: pd.DataFrame,
    target_region: str,
    metric: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Pivot per-shot source anchor-normalized intensities of other regions."""
    src_col = f"source_anchor_normalized_{metric}"
    if src_col not in df_all.columns:
        return df_sub.iloc[:, 0:0], []
    key_cols = (
        ["measurement_id", "die"]
        if "measurement_id" in df_all.columns and df_all["measurement_id"].notna().all()
        else ["time", "die"]
    )
    anchor_reg = str(df_all["anchor_region"].iloc[0]) if "anchor_region" in df_all.columns else ""
    other = df_all[(df_all["region"] != target_region) & (df_all["region"] != anchor_reg)]
    if other.empty:
        return df_sub.iloc[:, 0:0], []
    pivoted = other.pivot_table(index=key_cols, columns="region", values=src_col, aggfunc="mean").reset_index()
    merged = df_sub[key_cols].merge(pivoted, on=key_cols, how="left")
    ratio_cols = [c for c in merged.columns if c not in key_cols]
    return merged, ratio_cols


def _fit_predict_scaled_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Exact standardized Ridge regression via centered SVD (zero sklearn)."""
    x_mean = np.mean(x_train, axis=0)
    x_std = np.std(x_train, axis=0)
    x_scale = np.where(x_std > 0.0, x_std, 1.0)
    z_train = (x_train - x_mean) / x_scale
    z_val = (x_val - x_mean) / x_scale
    y_mean = float(np.mean(y_train))
    y_centered = y_train - y_mean
    # Solve (Z^T Z + alpha I) w = Z^T y in float64 via SVD for numerical parity.
    u, s, vt = np.linalg.svd(z_train, full_matrices=False)
    denom = s * s + alpha
    weights = vt.T @ ((s / denom) * (u.T @ y_centered))
    return z_val @ weights + y_mean


def _resolve_session_groups(df_sub: pd.DataFrame) -> np.ndarray:
    """Build session group keys (measurement_id with timestamp fallback)."""
    if "measurement_id" in df_sub.columns and df_sub["measurement_id"].notna().all():
        return df_sub["measurement_id"].astype(str).to_numpy()
    if "time" in df_sub.columns:
        t_dt = parse_utc_timestamps(df_sub["time"])
        fallback = np.where(t_dt.notna(), t_dt.astype(str), df_sub.index.astype(str))
        if "measurement_id" in df_sub.columns:
            return np.where(df_sub["measurement_id"].notna(), df_sub["measurement_id"].astype(str), fallback)
        return fallback
    return np.arange(len(df_sub)).astype(str)


def _group_kfold_indices(
    groups: np.ndarray,
    max_splits: int,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic session-grouped K-fold (train_idx, val_idx) splits."""
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        return []
    n_splits = max(2, min(max_splits, len(unique_groups)))
    perm_groups = np.random.default_rng(seed).permutation(unique_groups)
    group_folds = np.array_split(perm_groups, n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_mask = np.isin(groups, group_folds[k])
        splits.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))
    return splits


_FoldBuilder = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def _concat_feature_pair(blocks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally stack non-empty (train, val) 2D feature block pairs."""
    non_empty = [(tr, va) for tr, va in blocks if tr.shape[1] > 0]
    if not non_empty:
        return (
            np.empty((0, 0), dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
        )
    return (
        np.hstack([tr for tr, _ in non_empty]),
        np.hstack([va for _, va in non_empty]),
    )


def _build_variance_step_builders(
    df_ratios: pd.DataFrame,
    df_sub: pd.DataFrame,
    target_region: str,
    metric_prefix: str,
) -> list[tuple[str, _FoldBuilder]]:
    """Build the 6 leak-free per-fold feature builders for R^2 decomposition."""
    time_dt = (
        parse_utc_timestamps(df_sub["time"]) if "time" in df_sub.columns else pd.Series(pd.NaT, index=df_sub.index)
    )
    ratio_frame, ratio_cols = _prepare_source_ratio_frame(df_ratios, df_sub, target_region, metric_prefix)
    spatial_cols = ["source_die_x", "source_die_y", "delta_die_x", "delta_die_y", "inter_tool_spot_distance"]
    return [
        ("smooth(time)", lambda tr, va: _fit_transform_time_features(time_dt, tr, va)),
        (
            "+ t7_code & reuse",
            lambda tr, va: _concat_feature_pair(
                [
                    _fit_transform_one_hot_block(df_sub, "t7_code", tr, va),
                    _fit_transform_numeric_block(df_sub, ["t7_reuse_count"], tr, va),
                ]
            ),
        ),
        ("+ die", lambda tr, va: _fit_transform_one_hot_block(df_sub, "die", tr, va)),
        ("+ signed Δt", lambda tr, va: _fit_transform_numeric_block(df_sub, ["signed_time_diff_hours"], tr, va)),
        ("+ (X, Y) & offset", lambda tr, va: _fit_transform_numeric_block(df_sub, spatial_cols, tr, va)),
        ("+ source ratios", lambda tr, va: _fit_transform_numeric_block(ratio_frame, ratio_cols, tr, va)),
    ]


def _score_cumulative_grouped_cv(
    active_builders: list[_FoldBuilder],
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    alpha: float,
) -> tuple[bool, int, float]:
    """Fit all active builders strictly inside each training fold and score OOF R^2."""
    if not folds or len(y) < 4 or np.std(y) <= 1e-12:
        return False, 0, float("nan")
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-12:
        return False, 0, float("nan")
    preds = np.empty(len(y), dtype=np.float64)
    step_active = False
    max_features = 0
    for train_idx, val_idx in folds:
        pairs = [builder(train_idx, val_idx) for builder in active_builders]
        step_active = step_active or pairs[-1][0].shape[1] > 0
        x_tr, x_va = _concat_feature_pair(pairs)
        if x_tr.shape[1] == 0:
            preds[val_idx] = float(np.mean(y[train_idx]))
        else:
            max_features = max(max_features, int(x_tr.shape[1]))
            preds[val_idx] = _fit_predict_scaled_ridge(x_tr, y[train_idx], x_va, alpha)
    if not step_active:
        return False, max_features, float("nan")
    ss_res = float(np.sum((y - preds) ** 2))
    return True, max_features, float(1.0 - ss_res / ss_tot)


def _evaluate_cumulative_r2_steps(
    step_builders: list[tuple[str, _FoldBuilder]],
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    alpha: float,
) -> pd.DataFrame:
    """Evaluate leak-free cumulative session-grouped CV R^2 across steps."""
    accumulated: list[_FoldBuilder] = []
    prev_r2 = float("nan")
    prev_n_feat = 0
    rows: list[dict[str, Any]] = []
    for idx, (label, builder) in enumerate(step_builders, start=1):
        accumulated.append(builder)
        is_active, n_feat, r2_val = _score_cumulative_grouped_cv(accumulated, y, folds, alpha)
        if is_active:
            baseline = prev_r2 if np.isfinite(prev_r2) else 0.0
            delta_r2 = r2_val - baseline if np.isfinite(r2_val) else float("nan")
            prev_r2 = r2_val if np.isfinite(r2_val) else prev_r2
            prev_n_feat = n_feat
        else:
            r2_val = prev_r2
            delta_r2 = 0.0 if np.isfinite(prev_r2) else float("nan")
            n_feat = prev_n_feat
        rows.append(
            {
                "step_index": idx,
                "step_label": label,
                "r2_score": r2_val,
                "delta_r2": delta_r2,
                "n_features": n_feat,
                "n_samples": len(y),
                "active": is_active,
            }
        )
    return pd.DataFrame(rows)


def compute_ratio_variance_decomposition(
    df_ratios: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute progressive CV R^2 decomposition predicting log double ratio.

    Parameters
    ----------
    df_ratios : pd.DataFrame
        Output DataFrame from ``compute_paired_intensity_ratios``.
    config : dict[str, Any] | None, optional
        Optional settings: ``target_region``, ``metric`` ('peak' or
        'area'), ``ridge_alpha`` (default 1.0), and ``n_splits`` (def 5).

    Returns
    -------
    pd.DataFrame
        Progressive variance-explained table with columns ``step_index``,
        ``step_label``, ``r2_score``, ``delta_r2``, ``n_features``,
        ``n_samples``, and ``active``. Degenerate CV splits return ``NaN``.
    """
    if df_ratios.empty:
        return pd.DataFrame()
    cfg = config or {}
    metric_prefix = _metric_column_prefix(str(cfg.get("metric", "peak")))
    target_col = f"log_{metric_prefix}_double_ratio"
    if target_col not in df_ratios.columns:
        raise KeyError(f"df_ratios missing required column '{target_col}'.")
    default_target = (
        str(df_ratios["target_region"].iloc[0])
        if "target_region" in df_ratios.columns
        else str(df_ratios["region"].iloc[0])
    )
    target_region = str(cfg.get("target_region") or default_target)
    alpha = float(cfg.get("ridge_alpha", 1.0))
    n_splits = int(cfg.get("n_splits", 5))

    # Select finite log-ratio rows for the diagnostic target region.
    df_sub = df_ratios[df_ratios["region"] == target_region].copy()
    df_sub = df_sub[np.isfinite(df_sub[target_col].to_numpy(dtype=np.float64))]
    if df_sub.empty:
        return pd.DataFrame()
    y = df_sub[target_col].to_numpy(dtype=np.float64)
    folds = _group_kfold_indices(_resolve_session_groups(df_sub), max_splits=n_splits, seed=42)

    # Fit transforms strictly inside each training fold and score grouped CV R^2.
    step_builders = _build_variance_step_builders(df_ratios, df_sub, target_region, metric_prefix)
    return _evaluate_cumulative_r2_steps(step_builders, y, folds, alpha)
