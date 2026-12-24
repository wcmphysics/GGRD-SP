"""Pure numerical sub-grid XPS peak energy estimation and shift computation."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from utility.bundle import SpectralDataBundle

__all__ = [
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

    # Estimate sub-grid peak energies for each paired source/target spectrum.
    cols = set(paired.columns)
    rows: list[dict[str, Any]] = []
    for row in paired.itertuples(index=False):
        src_idx = int(row.spectrum_index)
        tgt_idx = int(row.target_spectrum_index)
        e_src = estimate_peak_energy(
            ary_intensity[src_idx],
            ary_energy[src_idx],
            smooth_window_ev=smooth_ev,
            top_fraction=top_frac,
        )
        e_tgt = estimate_peak_energy(
            ary_intensity[tgt_idx],
            ary_energy[tgt_idx],
            smooth_window_ev=smooth_ev,
            top_fraction=top_frac,
        )
        mat_val = getattr(row, "material", None)
        code = str(mat_val) if pd.notna(mat_val) and str(mat_val) else "Unknown"
        rows.append(
            {
                **_extract_optional_shift_metadata(row, cols),
                "material": code,
                "region": str(row.region),
                "time": pd.to_datetime(row.time),
                "die": int(row.die),
                "source_peak_energy": e_src,
                "target_peak_energy": e_tgt,
                "delta_e": e_tgt - e_src,
            }
        )
    return pd.DataFrame(rows)
