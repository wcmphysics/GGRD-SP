"""Quantitative model evaluation and prediction metrics for GGRD-SP.

Provides numerical metrics comparing predicted spectra against ground truth
target spectra, fulfilling Part 4 of AGENTS.md independently from plotting
libraries.
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.protocols import SpectralMetricSpec
from utility.reporting import format_split_comparison_table


@dataclass(frozen=True)
class _VectorizedMetric:
    """Built-in vectorized spectral evaluation metric implementing SpectralMetricSpec."""

    name: str
    column: str
    _fn: Any

    def compute(
        self,
        target_2d: np.ndarray,
        predicted_2d: np.ndarray,
        target_max_1d: np.ndarray,
    ) -> np.ndarray:
        """Compute per-spectrum metric vector of shape (N,)."""
        return self._fn(target_2d, predicted_2d, target_max_1d)


METRIC_REGISTRY: dict[str, SpectralMetricSpec] = {
    "mse": _VectorizedMetric(
        "mse",
        "MSE",
        lambda y_t, y_p, _m: np.mean((y_p - y_t) ** 2, axis=1),
    ),
    "mse_normalized_by_target": _VectorizedMetric(
        "mse_normalized_by_target",
        "MSE_normalized_by_target",
        lambda y_t, y_p, m: np.mean(((y_p - y_t) / m[:, None]) ** 2, axis=1),
    ),
    "rmse": _VectorizedMetric(
        "rmse",
        "rmse",
        lambda y_t, y_p, _m: np.sqrt(np.mean((y_p - y_t) ** 2, axis=1)),
    ),
    "peak_error_percentage": _VectorizedMetric(
        "peak_error_percentage",
        "peak_error_percentage",
        lambda y_t, y_p, m: np.abs(np.max(y_p, axis=1) - np.max(y_t, axis=1)) / m * 100.0,
    ),
    "chebyshev_error_peak_normalized_percentage": _VectorizedMetric(
        "chebyshev_error_peak_normalized_percentage",
        "chebyshev_error_peak_normalized_percentage",
        lambda y_t, y_p, m: np.max(np.abs(y_p - y_t), axis=1) / m * 100.0,
    ),
}


def _normalize_die_str(die_val: Any) -> str:
    """Normalize die identifier into a consistent lookup string."""
    if isinstance(die_val, (int, np.integer)):
        return str(int(die_val))
    if isinstance(die_val, (float, np.floating)):
        if np.isnan(die_val):
            return "nan"
        if die_val.is_integer():
            return str(int(die_val))
        return str(die_val)
    s = str(die_val).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except (ValueError, TypeError):
        pass
    return s


def _build_original_index_lookup(
    df_meta_orig: pd.DataFrame,
) -> tuple[
    dict[tuple[str, str, str], int],
    set[int],
    dict[int, tuple[str | None, int | None]],
    dict[tuple[str, str, str], tuple[str | None, int | None]],
]:
    """Index original metadata for O(1) coordinate and target lookup."""
    meas_die_reg_to_spec: dict[tuple[str, str, str], int] = {}
    valid_orig_indices: set[int] = set()
    src_idx_to_tgt: dict[int, tuple[str | None, int | None]] = {}
    meas_die_reg_to_tgt: dict[tuple[str, str, str], tuple[str | None, int | None]] = {}

    for row in df_meta_orig.itertuples():
        m_id = str(row.measurement_id)
        die_key = _normalize_die_str(row.die)
        reg = str(row.region)
        s_idx = int(row.spectrum_index)
        valid_orig_indices.add(s_idx)
        key = (m_id, die_key, reg)
        meas_die_reg_to_spec[key] = s_idx

        tgt_m = getattr(row, "target_measurement_id", None)
        tgt_s = getattr(row, "target_spectrum_index", None)
        tgt_m_str = str(tgt_m) if tgt_m is not None and pd.notna(tgt_m) else None
        tgt_s_int = int(tgt_s) if tgt_s is not None and pd.notna(tgt_s) else None
        if tgt_m_str is not None or tgt_s_int is not None:
            src_idx_to_tgt[s_idx] = (tgt_m_str, tgt_s_int)
            meas_die_reg_to_tgt[key] = (tgt_m_str, tgt_s_int)

    return (
        meas_die_reg_to_spec,
        valid_orig_indices,
        src_idx_to_tgt,
        meas_die_reg_to_tgt,
    )


def _resolve_source_index(
    pred_row: Any,
    die_key: str,
    reg: str,
    meas_die_reg_to_spec: dict[tuple[str, str, str], int],
    valid_orig_indices: set[int],
) -> int | None:
    """Resolve original source spectrum index for a prediction record."""
    if hasattr(pred_row, "source_spectrum_index") and pd.notna(pred_row.source_spectrum_index):
        cand_src = int(pred_row.source_spectrum_index)
        if cand_src in valid_orig_indices:
            return cand_src

    s_meas = str(
        getattr(
            pred_row,
            "source_measurement_id",
            getattr(pred_row, "measurement_id", ""),
        )
    )
    return meas_die_reg_to_spec.get((s_meas, die_key, reg))


def _resolve_target_index(
    pred_row: Any,
    src_idx: int,
    die_key: str,
    reg: str,
    src_idx_to_tgt: dict[int, tuple[str | None, int | None]],
    meas_die_reg_to_tgt: dict[tuple[str, str, str], tuple[str | None, int | None]],
    meas_die_reg_to_spec: dict[tuple[str, str, str], int],
    valid_orig_indices: set[int],
) -> int | None:
    """Resolve target spectrum index corresponding to a predicted row."""
    if hasattr(pred_row, "target_spectrum_index") and pd.notna(pred_row.target_spectrum_index):
        cand_tgt = int(pred_row.target_spectrum_index)
        if cand_tgt in valid_orig_indices:
            return cand_tgt

    tgt_m_str, tgt_s_int = src_idx_to_tgt.get(src_idx, (None, None))
    if tgt_m_str is None and tgt_s_int is None:
        s_meas = str(
            getattr(
                pred_row,
                "source_measurement_id",
                getattr(pred_row, "measurement_id", ""),
            )
        )
        tgt_m_str, tgt_s_int = meas_die_reg_to_tgt.get((s_meas, die_key, reg), (None, None))

    if tgt_s_int is not None and tgt_s_int in valid_orig_indices:
        return tgt_s_int
    if tgt_m_str is not None:
        return meas_die_reg_to_spec.get((tgt_m_str, die_key, reg))
    return None


def _build_die_filter_set(die_filter: Any) -> set[str] | None:
    """Normalize user-specified die filter into a string set."""
    if die_filter is None:
        return None
    if isinstance(die_filter, (str, int, float)):
        return {_normalize_die_str(die_filter)}
    return {_normalize_die_str(d) for d in die_filter}


def _match_single_prediction_row(
    pred_row: Any,
    regions_set: set[str] | None,
    dies_set: set[str] | None,
    lookups: tuple[
        dict[tuple[str, str, str], int],
        set[int],
        dict[int, tuple[str | None, int | None]],
        dict[tuple[str, str, str], tuple[str | None, int | None]],
    ],
) -> tuple[str, tuple[int, int, int]] | None:
    """Match one prediction record to its source and target indices."""
    reg = str(pred_row.region)
    if regions_set is not None and reg not in regions_set:
        return None
    die_key = _normalize_die_str(pred_row.die)
    if dies_set is not None and die_key not in dies_set:
        return None

    meas_die_reg_to_spec, valid_orig_indices, src_idx_to_tgt, meas_die_reg_to_tgt = lookups
    src_idx = _resolve_source_index(pred_row, die_key, reg, meas_die_reg_to_spec, valid_orig_indices)
    if src_idx is None:
        return None

    tgt_idx = _resolve_target_index(
        pred_row,
        src_idx,
        die_key,
        reg,
        src_idx_to_tgt,
        meas_die_reg_to_tgt,
        meas_die_reg_to_spec,
        valid_orig_indices,
    )
    if tgt_idx is None or tgt_idx not in valid_orig_indices:
        return None

    return reg, (src_idx, tgt_idx, int(pred_row.spectrum_index))


def match_prediction_source_target_indices(
    df_meta_orig: pd.DataFrame,
    df_meta_pred: pd.DataFrame,
    regions_filter: list[str] | None = None,
    die_filter: Sequence[int | str] | int | str | None = None,
) -> dict[str, list[tuple[int, int, int]]]:
    """Match source, target, and prediction spectrum indices grouped by region.

    Matches triplets of (source_spectrum_index, target_spectrum_index,
    pred_spectrum_index) across df_meta_orig and df_meta_pred.

    Parameters
    ----------
    df_meta_orig : pd.DataFrame
        Original metadata containing source and target spectrum records.
    df_meta_pred : pd.DataFrame
        Predicted metadata containing prediction records and source links.
    regions_filter : list[str] | None, optional
        List of spectral region names to filter by.
    die_filter : Sequence[int | str] | int | str | None, optional
        Die identifier(s) or integer(s) to filter by.

    Returns
    -------
    dict[str, list[tuple[int, int, int]]]
        Dictionary mapping each region to a list of index triplets
        (source_spectrum_index, target_spectrum_index, pred_spectrum_index).
    """
    regions_set = set(regions_filter) if regions_filter is not None else None
    dies_set = _build_die_filter_set(die_filter)
    lookups = _build_original_index_lookup(df_meta_orig)

    matched: dict[str, list[tuple[int, int, int]]] = {}
    for pred_row in df_meta_pred.itertuples():
        res = _match_single_prediction_row(pred_row, regions_set, dies_set, lookups)
        if res is not None:
            reg, triplet = res
            matched.setdefault(reg, []).append(triplet)

    return matched


def _build_empty_metrics_summary(mse_col: str) -> pd.DataFrame:
    """Return an empty regional metrics summary DataFrame with schema cols."""
    return pd.DataFrame(
        columns=[
            "region",
            f"{mse_col}_mean",
            f"{mse_col}_std",
            "rmse_mean",
            "rmse_std",
            "peak_error_percentage_mean",
            "peak_error_percentage_std",
            "chebyshev_error_peak_normalized_percentage_mean",
            "chebyshev_error_peak_normalized_percentage_std",
        ]
    )


def _require_spectral_bundle(value: Any, arg_name: str, caller: str) -> SpectralDataBundle:
    """Validate that value is a SpectralDataBundle or raise TypeError."""
    if not isinstance(value, SpectralDataBundle):
        raise TypeError(f"{caller} requires {arg_name} to be a SpectralDataBundle, got {type(value).__name__}.")
    return value


def _compute_sliced_metric_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    norm_by_tgt_max: bool,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized MSE, RMSE, peak error %, and Chebyshev error %."""
    raw_max_true = np.max(np.abs(y_true), axis=1)
    low_mask = raw_max_true < eps
    if np.any(low_mask):
        for r_val in raw_max_true[low_mask]:
            warnings.warn(
                f"Target spectrum max intensity {float(r_val)} is smaller "
                f"than {eps}; flooring denominator to {eps} to prevent "
                "division by zero.",
                UserWarning,
                stacklevel=4,
            )
    max_true = np.where(low_mask, eps, raw_max_true)
    mse_key = "mse_normalized_by_target" if norm_by_tgt_max else "mse"
    return (
        METRIC_REGISTRY[mse_key].compute(y_true, y_pred, max_true),
        METRIC_REGISTRY["rmse"].compute(y_true, y_pred, max_true),
        METRIC_REGISTRY["peak_error_percentage"].compute(y_true, y_pred, max_true),
        METRIC_REGISTRY["chebyshev_error_peak_normalized_percentage"].compute(y_true, y_pred, max_true),
    )


def _compute_region_metrics_batch(
    ary_orig: np.ndarray,
    ary_pred: np.ndarray,
    region: str,
    triplets: list[tuple[int, int, int]],
    lookups: tuple[dict[int, Any], dict[int, Any]],
    metric_opts: tuple[str, bool, float],
) -> list[dict[str, Any]]:
    """Vectorize per-sample evaluation metrics grouped by valid n_points."""
    pred_lookup, orig_lookup = lookups
    mse_col, norm_by_tgt_max, eps = metric_opts
    tgt_idx = np.array([t for _, t, _ in triplets], dtype=int)
    pred_idx = np.array([p for _, _, p in triplets], dtype=int)
    n_pts_vec = np.sum(np.isfinite(ary_orig[tgt_idx]), axis=1).astype(int)

    n_items = len(triplets)
    mse_vals = np.empty(n_items, dtype=np.float64)
    rmse_vals = np.empty(n_items, dtype=np.float64)
    peak_err = np.empty(n_items, dtype=np.float64)
    cheb_err = np.empty(n_items, dtype=np.float64)
    for n_pts in np.unique(n_pts_vec):
        n_pts_int = int(n_pts)
        pos = np.flatnonzero(n_pts_vec == n_pts_int)
        y_true = ary_orig[tgt_idx[pos], :n_pts_int].astype(np.float64, copy=False)
        y_pred = ary_pred[pred_idx[pos], :n_pts_int].astype(np.float64, copy=False)
        m_sub, r_sub, p_sub, c_sub = _compute_sliced_metric_arrays(y_true, y_pred, norm_by_tgt_max, eps)
        mse_vals[pos] = m_sub
        rmse_vals[pos] = r_sub
        peak_err[pos] = p_sub
        cheb_err[pos] = c_sub

    records: list[dict[str, Any]] = []
    for k, (src_i, tgt_i, pred_i) in enumerate(triplets):
        p_row = pred_lookup[pred_i]
        s_row = orig_lookup.get(src_i)
        t_row = orig_lookup.get(tgt_i)
        die_raw = p_row.die
        try:
            die: int | str = int(die_raw)
        except (ValueError, TypeError):
            die = str(die_raw)
        records.append(
            {
                "source_measurement_id": str(
                    getattr(
                        p_row,
                        "source_measurement_id",
                        s_row.measurement_id if s_row else "",
                    )
                ),
                "target_measurement_id": str(t_row.measurement_id) if t_row else "",
                "region": region,
                "die": die,
                "split": str(getattr(p_row, "split", "all")),
                mse_col: float(mse_vals[k]),
                "rmse": float(rmse_vals[k]),
                "peak_error_percentage": float(peak_err[k]),
                "chebyshev_error_peak_normalized_percentage": float(cheb_err[k]),
            }
        )
    return records


def _build_orig_lookups_and_row_map(
    df_meta_orig: pd.DataFrame,
) -> tuple[
    tuple[
        dict[tuple[str, str, str], int],
        set[int],
        dict[int, tuple[str | None, int | None]],
        dict[tuple[str, str, str], tuple[str | None, int | None]],
    ],
    dict[int, Any],
]:
    """Build target matching indices and row lookup in a single pass."""
    meas_die_reg_to_spec: dict[tuple[str, str, str], int] = {}
    valid_orig_indices: set[int] = set()
    src_idx_to_tgt: dict[int, tuple[str | None, int | None]] = {}
    meas_die_reg_to_tgt: dict[tuple[str, str, str], tuple[str | None, int | None]] = {}
    orig_lookup: dict[int, Any] = {}

    for row in df_meta_orig.itertuples():
        s_idx = int(row.spectrum_index)
        orig_lookup[s_idx] = row
        valid_orig_indices.add(s_idx)
        key = (str(row.measurement_id), _normalize_die_str(row.die), str(row.region))
        meas_die_reg_to_spec[key] = s_idx
        tgt_m = getattr(row, "target_measurement_id", None)
        tgt_s = getattr(row, "target_spectrum_index", None)
        tgt_m_str = str(tgt_m) if tgt_m is not None and pd.notna(tgt_m) else None
        tgt_s_int = int(tgt_s) if tgt_s is not None and pd.notna(tgt_s) else None
        if tgt_m_str is not None or tgt_s_int is not None:
            src_idx_to_tgt[s_idx] = (tgt_m_str, tgt_s_int)
            meas_die_reg_to_tgt[key] = (tgt_m_str, tgt_s_int)

    return (
        (
            meas_die_reg_to_spec,
            valid_orig_indices,
            src_idx_to_tgt,
            meas_die_reg_to_tgt,
        ),
        orig_lookup,
    )


def calculate_prediction_metrics(
    data_original: SpectralDataBundle,
    data_predicted: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate quantitative metrics comparing predicted and target spectra.

    Computes Normalized MSE, Raw RMSE, and Peak Relative Error % per paired
    sample.

    Parameters
    ----------
    data_original : SpectralDataBundle
        Original measured bundle (ary_intensity, ary_energy, df_meta).
    data_predicted : SpectralDataBundle
        Predicted bundle (ary_intensity_pred, ary_energy_pred, df_meta_pred).
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'regions' (list[str] | None): Specific regions to evaluate.
        - 'eps' (float): Epsilon floor for max normalization (default 1e-12).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (df_per_sample, df_summary_by_region)
    """
    orig_bundle = _require_spectral_bundle(data_original, "data_original", "calculate_prediction_metrics")
    pred_bundle = _require_spectral_bundle(data_predicted, "data_predicted", "calculate_prediction_metrics")
    ary_intensity_orig = orig_bundle.ary_intensity
    df_meta_orig = orig_bundle.df_meta
    ary_intensity_pred = pred_bundle.ary_intensity
    df_meta_pred = pred_bundle.df_meta
    cfg = config or {}
    eps = max(float(cfg.get("eps", 1e-12)), 1e-12)
    norm_by_tgt_max = bool(cfg.get("normalized_by_target_max", True))
    mse_col = "MSE_normalized_by_target" if norm_by_tgt_max else "MSE"

    # Match prediction rows against original source/target indices in one pass.
    regions_set = set(cfg["regions"]) if cfg.get("regions") is not None else None
    lookups, orig_lookup = _build_orig_lookups_and_row_map(df_meta_orig)
    matched_by_region: dict[str, list[tuple[int, int, int]]] = {}
    pred_lookup: dict[int, Any] = {}
    for pred_row in df_meta_pred.itertuples():
        pred_lookup[int(pred_row.spectrum_index)] = pred_row
        res = _match_single_prediction_row(pred_row, regions_set, None, lookups)
        if res is not None:
            reg, triplet = res
            matched_by_region.setdefault(reg, []).append(triplet)

    records: list[dict[str, Any]] = []
    for region, triplets in matched_by_region.items():
        records.extend(
            _compute_region_metrics_batch(
                ary_intensity_orig,
                ary_intensity_pred,
                region,
                triplets,
                (pred_lookup, orig_lookup),
                (mse_col, norm_by_tgt_max, eps),
            )
        )
    df_per_sample = pd.DataFrame(records)
    if df_per_sample.empty:
        if not df_meta_pred.empty:
            warnings.warn(
                "calculate_prediction_metrics found zero matching target "
                f"records for {len(df_meta_pred)} prediction rows in "
                "df_meta_orig.",
                stacklevel=2,
            )
        return df_per_sample, _build_empty_metrics_summary(mse_col)

    # Aggregate per-sample metrics by group_by columns (default region).
    group_cols = list(cfg.get("group_by", ["region"]))
    metrics_to_agg = [
        mse_col,
        "rmse",
        "peak_error_percentage",
        "chebyshev_error_peak_normalized_percentage",
    ]
    df_summary = df_per_sample.groupby(group_cols)[metrics_to_agg].agg(["mean", "std"]).reset_index()
    df_summary.columns = ["_".join(col).strip("_") for col in df_summary.columns.values]
    return df_per_sample, df_summary


_MSE_SPEC = ("MSE", "MSE", lambda m, s: f"{m:.6f} ± {s:.6f}")
_NORM_MSE_SPEC = (
    "MSE_normalized_by_target",
    "norm_mse",
    lambda m, s: f"{m:.4f} ± {s:.4f}",
)
_RMSE_SPEC = ("rmse", "rmse", lambda m, s: f"{m:.2f} ± {s:.2f}")
_PEAK_ERR_SPEC = (
    "peak_error_percentage",
    "peak_error_percentage",
    lambda m, s: f"{m:.2f}% ± {s:.2f}%",
)
_CHEBYSHEV_ERR_SPEC = (
    "chebyshev_error_peak_normalized_percentage",
    "chebyshev_error_peak_normalized_percentage",
    lambda m, s: f"{m:.2f}% ± {s:.2f}%",
)

METRIC_SPECS: dict[str, tuple[str, str, Any]] = {
    "mse": _MSE_SPEC,
    "mse_normalized_by_target": _NORM_MSE_SPEC,
    "rmse": _RMSE_SPEC,
    "peak_error_percentage": _PEAK_ERR_SPEC,
    "chebyshev_error_peak_normalized_percentage": _CHEBYSHEV_ERR_SPEC,
}


def _resolve_metric_column(
    columns: pd.Index,
    col_name: str,
    label: str,
    is_normalized: bool,
) -> tuple[str, str]:
    """Resolve metric column name and display label, failing if missing."""
    if col_name not in columns:
        hint = (
            " Ensure 'normalized_by_target_max' matches between "
            "calculate_prediction_metrics and format_side_by_side_metrics."
            if col_name in ("MSE", "MSE_normalized_by_target")
            else ""
        )
        raise ValueError(
            f"Requested metric column {col_name!r} is missing from "
            f"df_per_sample (available columns: {sorted(columns.tolist())})."
            f"{hint}"
        )
    actual_label = "MSE" if (not is_normalized and label == "norm_mse") else label
    return col_name, actual_label


def _resolve_requested_metric_specs(
    df_per_sample: pd.DataFrame,
    chosen_metrics: list[str],
    is_normalized: bool,
) -> list[dict[str, Any]]:
    """Resolve requested metric names into formatting specification dicts."""
    metric_specs: list[dict[str, Any]] = []
    for m in chosen_metrics:
        m_lower = str(m).lower()
        if m_lower not in METRIC_SPECS:
            raise ValueError(f"Unknown metric '{m}'. Choose from: {list(METRIC_SPECS.keys())}")
        col_name, label, fmt_fn = METRIC_SPECS[m_lower]
        actual_col, actual_label = _resolve_metric_column(df_per_sample.columns, col_name, label, is_normalized)
        metric_specs.append(
            {
                "col": actual_col,
                "label": actual_label,
                "formatter": fmt_fn,
            }
        )
    return metric_specs


def format_side_by_side_metrics(
    df_per_sample: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Format sample prediction metrics into side-by-side split comparisons.

    Produces a clean comparison table comparing model performance across
    configured splits ('train', 'test', etc.) and metrics ('norm_mse',
    'peak_error_percentage', 'chebyshev_error_peak_normalized_percentage', etc.)
    for each spectral region, with columns grouped by split.

    Parameters
    ----------
    df_per_sample : pd.DataFrame
        DataFrame of per-sample evaluation metrics containing 'region',
        'split', 'MSE_normalized_by_target' (or 'MSE'), 'rmse',
        'peak_error_percentage', and
        'chebyshev_error_peak_normalized_percentage'.
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'splits' (list[str]): Splits to display (default ['train', 'test']).
        - 'metrics' (list[str]): Metrics to display (default
          ['mse_normalized_by_target', 'peak_error_percentage',
          'chebyshev_error_peak_normalized_percentage']).
        - 'format_str' (bool): Format as 'mean ± std' string (default True).

    Returns
    -------
    pd.DataFrame
        DataFrame with regions as rows and metric columns grouped by split.
    """
    if df_per_sample.empty or "split" not in df_per_sample.columns or "region" not in df_per_sample.columns:
        return pd.DataFrame()

    cfg = config or {}
    preferred_splits = cfg.get("splits", ["train", "test"])
    present_splits = set(df_per_sample["split"].dropna().unique())
    if not any(s in present_splits for s in preferred_splits):
        return pd.DataFrame()

    is_normalized = cfg.get("normalized_by_target_max")
    if is_normalized is None:
        is_normalized = "MSE_normalized_by_target" in df_per_sample.columns
    default_mse_key = "mse_normalized_by_target" if is_normalized else "mse"
    chosen_metrics = list(
        cfg.get(
            "metrics",
            [
                default_mse_key,
                "peak_error_percentage",
                "chebyshev_error_peak_normalized_percentage",
            ],
        )
    )

    # Resolve metric specifications
    metric_specs = _resolve_requested_metric_specs(df_per_sample, chosen_metrics, bool(is_normalized))

    return format_split_comparison_table(
        df_per_sample,
        group_col="region",
        metric_specs=metric_specs,
        config=config,
    )
