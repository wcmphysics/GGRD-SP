"""Pure numerical sub-grid XPS peak energy estimation and shift computation."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from schemas.bundle import SpectralDataBundle

__all__ = [
    "estimate_peak_energies_batch",
    "estimate_peak_energy",
    "compute_paired_energy_shifts",
]


def _validate_shift_meta(df_meta: pd.DataFrame, req_cols: set[str]) -> None:
    """Validate metadata DataFrame is non-empty with required columns."""
    if df_meta.empty:
        raise ValueError("df_meta cannot be empty.")
    missing = req_cols - set(df_meta.columns)
    if missing:
        raise KeyError(f"df_meta missing columns: {sorted(missing)}")


def _smooth_spectrum_for_peak(
    intensity: np.ndarray,
    energy: np.ndarray,
    smooth_window_ev: float,
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing over a physical eV window."""
    n_pts = intensity.size
    if n_pts < 5 or smooth_window_ev <= 0.0:
        return intensity
    de = float(np.median(np.abs(np.diff(energy))))
    if de <= 0.0 or not np.isfinite(de):
        return intensity
    win = int(round(smooth_window_ev / de))
    if win % 2 == 0:
        win += 1
    max_odd = n_pts if n_pts % 2 == 1 else n_pts - 1
    win = max(5, min(win, max_odd))
    if win < 5:
        return intensity
    return savgol_filter(intensity, window_length=win, polyorder=2, mode="interp")


def _contiguous_peak_slice(mask: np.ndarray, peak_idx: int) -> slice:
    """Return contiguous True slice around peak_idx in a boolean mask."""
    left = peak_idx
    while left > 0 and mask[left - 1]:
        left -= 1
    right = peak_idx + 1
    n_pts = mask.size
    while right < n_pts and mask[right]:
        right += 1
    return slice(left, right)


def estimate_peak_energy(
    intensity: np.ndarray,
    energy: np.ndarray,
    *,
    smooth_window_ev: float = 0.8,
    top_fraction: float = 0.85,
) -> float:
    """Estimate sub-grid peak binding energy stably under shot noise.

    Smooths the spectrum with a quadratic Savitzky-Golay filter over
    ``smooth_window_ev``, locates the maximum, and computes an
    intensity-weighted centroid over the contiguous peak top above
    ``top_fraction`` of the peak prominence.
    """
    y = np.asarray(intensity, dtype=np.float64)
    e = np.asarray(energy, dtype=np.float64)
    if y.ndim != 1 or e.ndim != 1 or y.size != e.size or y.size == 0:
        raise ValueError(
            "intensity and energy must be non-empty 1D arrays of equal length."
        )
    valid = np.isfinite(y) & np.isfinite(e)
    if not np.any(valid):
        return float("nan")
    y, e = y[valid], e[valid]

    # Sort by ascending energy so smoothing and slicing are consistent.
    if e.size > 1 and e[1] < e[0]:
        order = np.argsort(e)
        e, y = e[order], y[order]

    y_smooth = _smooth_spectrum_for_peak(y, e, smooth_window_ev)
    y_min = float(np.min(y_smooth))
    peak_idx = int(np.argmax(y_smooth))
    prominence = float(y_smooth[peak_idx] - y_min)
    if prominence <= 0.0:
        return float(e[peak_idx])

    # Compute weighted centroid over the contiguous top above top_fraction.
    thresh = y_min + float(top_fraction) * prominence
    peak_slice = _contiguous_peak_slice(y_smooth >= thresh, peak_idx)
    weights = np.maximum(y_smooth[peak_slice] - thresh, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return float(e[peak_idx])
    return float(np.sum(e[peak_slice] * weights) / w_sum)


def _extract_optional_shift_metadata(
    row: Any, columns: set[str]
) -> dict[str, Any]:
    """Extract optional trace metadata columns from a paired row."""
    extra: dict[str, Any] = {"path": getattr(row, "path", None)}
    col_mapping = (
        ("measurement_id", "measurement_id"),
        ("target_measurement_id", "target_measurement_id"),
        ("tool", "source_tool"),
        ("target_tool", "target_tool"),
        ("split", "split"),
    )
    for src_col, out_col in col_mapping:
        if src_col in columns:
            extra[out_col] = getattr(row, src_col, None)
    return extra


def _peak_centroid_from_smoothed(
    y_smooth: np.ndarray, e_work: np.ndarray, top_fraction: float
) -> float:
    """Compute weighted centroid around max of a smoothed 1D spectrum."""
    y_min = float(np.min(y_smooth))
    peak_idx = int(np.argmax(y_smooth))
    prominence = float(y_smooth[peak_idx] - y_min)
    if prominence <= 0.0:
        return float(e_work[peak_idx])
    thresh = y_min + float(top_fraction) * prominence
    peak_slice = _contiguous_peak_slice(y_smooth >= thresh, peak_idx)
    weights = np.maximum(y_smooth[peak_slice] - thresh, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return float(e_work[peak_idx])
    return float(np.sum(e_work[peak_slice] * weights) / w_sum)


def _compute_savgol_window_lengths(
    e_work: np.ndarray, smooth_window_ev: float
) -> np.ndarray:
    """Compute per-row odd Savitzky-Golay window lengths (0 = skip)."""
    n_rows, n_pts = e_work.shape
    if n_pts < 5 or smooth_window_ev <= 0.0:
        return np.zeros(n_rows, dtype=np.int64)
    de = np.median(np.abs(np.diff(e_work, axis=1)), axis=1)
    valid_de = np.isfinite(de) & (de > 0.0)
    safe_de = np.where(valid_de, de, 1.0)
    wins = np.rint(smooth_window_ev / safe_de).astype(np.int64)
    wins = np.where(wins % 2 == 0, wins + 1, wins)
    max_odd = n_pts if n_pts % 2 == 1 else n_pts - 1
    wins = np.clip(wins, 5, max_odd)
    return np.where(valid_de & (wins >= 5), wins, 0)


def _partition_trailing_nan_lengths(
    y_arr: np.ndarray, e_arr: np.ndarray
) -> np.ndarray | None:
    """Return valid prefix lengths when rows use pure trailing-NaN padding."""
    n_pts = y_arr.shape[1]
    both_fin = np.isfinite(y_arr) & np.isfinite(e_arr)
    counts = np.sum(both_fin, axis=1)
    if np.all(counts == n_pts) or np.any(counts < 1):
        return None
    cols = np.arange(n_pts)[None, :]
    valid_prefix = cols < counts[:, None]
    if not np.array_equal(both_fin, valid_prefix):
        return None
    if not np.all(np.isnan(np.where(~valid_prefix, y_arr, np.nan))):
        return None
    if not np.all(np.isnan(np.where(~valid_prefix, e_arr, np.nan))):
        return None
    return counts


def _estimate_trailing_nan_batch(
    y_arr: np.ndarray,
    e_arr: np.ndarray,
    trailing_lengths: np.ndarray,
    *,
    smooth_window_ev: float,
    top_fraction: float,
) -> np.ndarray:
    """Dispatch strictly trailing-NaN batches grouped by valid prefix length."""
    out = np.full(y_arr.shape[0], np.nan, dtype=np.float64)
    for length in np.unique(trailing_lengths):
        length_int = int(length)
        grp = np.flatnonzero(trailing_lengths == length_int)
        out[grp] = _estimate_peak_energies_batch(
            y_arr[grp, :length_int],
            e_arr[grp, :length_int],
            smooth_window_ev=smooth_window_ev,
            top_fraction=top_fraction,
        )
    return out


def _estimate_peak_energies_batch(
    ary_y: np.ndarray,
    ary_e: np.ndarray,
    *,
    smooth_window_ev: float,
    top_fraction: float,
) -> np.ndarray:
    """Estimate sub-grid peak energies across a 2D batch with batched SavGol."""
    y_arr = np.asarray(ary_y, dtype=np.float64)
    e_arr = np.asarray(ary_e, dtype=np.float64)
    n_rows, n_pts = y_arr.shape
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if n_rows == 0:
        return out

    # Partition strictly trailing-NaN padded batches by valid prefix length.
    trailing_lengths = _partition_trailing_nan_lengths(y_arr, e_arr)
    if trailing_lengths is not None:
        return _estimate_trailing_nan_batch(
            y_arr,
            e_arr,
            trailing_lengths,
            smooth_window_ev=smooth_window_ev,
            top_fraction=top_fraction,
        )

    # Route non-finite, short, or non-monotonic rows to scalar estimator.
    finite = np.all(np.isfinite(y_arr), axis=1) & np.all(
        np.isfinite(e_arr), axis=1
    )
    if n_pts >= 5:
        diffs = np.diff(e_arr, axis=1)
        asc = np.all(diffs >= 0.0, axis=1)
        desc = np.all(diffs <= 0.0, axis=1) & (e_arr[:, 1] < e_arr[:, 0])
        fast_mask = finite & (asc | desc)
    else:
        desc = np.zeros(n_rows, dtype=bool)
        fast_mask = np.zeros(n_rows, dtype=bool)

    for r_i in np.flatnonzero(~fast_mask):
        out[r_i] = estimate_peak_energy(
            y_arr[r_i],
            e_arr[r_i],
            smooth_window_ev=smooth_window_ev,
            top_fraction=top_fraction,
        )
    if not np.any(fast_mask):
        return out

    # Flip strictly descending rows and batch savgol_filter by window length.
    f_idx = np.flatnonzero(fast_mask)
    y_work = y_arr[f_idx].copy()
    e_work = e_arr[f_idx].copy()
    flip = desc[f_idx]
    if np.any(flip):
        y_work[flip] = y_work[flip, ::-1]
        e_work[flip] = e_work[flip, ::-1]

    wins = _compute_savgol_window_lengths(e_work, smooth_window_ev)
    y_smooth = y_work.copy()
    for win in np.unique(wins):
        if win < 5:
            continue
        grp = np.flatnonzero(wins == win)
        y_smooth[grp] = savgol_filter(
            y_work[grp],
            window_length=int(win),
            polyorder=2,
            mode="interp",
            axis=-1,
        )

    for local_i, global_i in enumerate(f_idx):
        out[global_i] = _peak_centroid_from_smoothed(
            y_smooth[local_i], e_work[local_i], top_fraction
        )
    return out


def estimate_peak_energies_batch(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    *,
    smooth_window_ev: float = 0.8,
    top_fraction: float = 0.85,
) -> np.ndarray:
    """Estimate sub-grid major peak binding energies (eV) for a 2D batch."""
    return _estimate_peak_energies_batch(
        ary_intensity,
        ary_energy,
        smooth_window_ev=smooth_window_ev,
        top_fraction=top_fraction,
    )


def compute_paired_energy_shifts(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute source/target peak energies and delta_e for paired spectra."""
    ary_intensity, ary_energy, df_meta = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    _validate_shift_meta(
        df_meta,
        {"spectrum_index", "target_spectrum_index", "region", "time", "die"},
    )
    cfg = config or {}
    smooth_ev = float(cfg.get("smooth_window_ev", 0.8))
    top_frac = float(cfg.get("top_fraction", 0.85))
    src_tool = cfg.get("source_tool")

    # Restrict to paired source rows (optionally filtered by source_tool).
    paired = df_meta[df_meta["target_spectrum_index"].notna()].copy()
    if src_tool is not None and "tool" in paired.columns:
        paired = paired[paired["tool"].astype(str) == str(src_tool)]
    if paired.empty:
        return pd.DataFrame()

    # Batch-estimate sub-grid peak energies for source and target spectra.
    src_indices = paired["spectrum_index"].to_numpy(dtype=int)
    tgt_indices = paired["target_spectrum_index"].to_numpy(dtype=int)
    e_src_all = _estimate_peak_energies_batch(
        ary_intensity[src_indices],
        ary_energy[src_indices],
        smooth_window_ev=smooth_ev,
        top_fraction=top_frac,
    )
    e_tgt_all = _estimate_peak_energies_batch(
        ary_intensity[tgt_indices],
        ary_energy[tgt_indices],
        smooth_window_ev=smooth_ev,
        top_fraction=top_frac,
    )

    cols = set(paired.columns)
    rows: list[dict[str, Any]] = []
    for row, e_src, e_tgt in zip(
        paired.itertuples(index=False),
        e_src_all.tolist(),
        e_tgt_all.tolist(),
        strict=True,
    ):
        subj_val = getattr(row, "subject", None)
        code = str(subj_val) if pd.notna(subj_val) and str(subj_val) else "Unknown"
        rows.append(
            {
                **_extract_optional_shift_metadata(row, cols),
                "subject": code,
                "region": str(row.region),
                "time": pd.to_datetime(row.time),
                "die": int(row.die),
                "source_peak_energy": e_src,
                "target_peak_energy": e_tgt,
                "delta_e": e_tgt - e_src,
            }
        )
    return pd.DataFrame(rows)
