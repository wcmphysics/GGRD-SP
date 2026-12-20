"""Spectral normalization utilities for GGRD-SP."""

from typing import Any
import warnings
import numpy as np
import pandas as pd

from utility.flux_and_intensity import compute_die_total_flux

_VALID_NORMALIZATION_MODES = (
    "by_total_flux_single_die",
    "by_regional_max_intensity",
    "by_regional_max_intensity_of_source",
    "by_mean_intensity_single_die",
    "no_normalization",
)


def _clamp_scales(
    scales: np.ndarray,
    eps: float,
    mode: str,
    stacklevel: int = 3,
) -> np.ndarray:
    """Clamp scale vector to eps and emit a warning if any scale <= eps."""
    low_mask = scales <= eps
    if np.any(low_mask):
        warnings.warn(
            f"Normalization scale <= eps ({eps:.4e}) encountered in "
            f"{int(np.sum(low_mask))} spectra for mode '{mode}'. "
            "Clamping scale to eps.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return np.maximum(scales, eps).astype(np.float32)[:, None]


def _compute_unpaired_mode_raw_scales(
    norm_mode: str,
    df_meta: pd.DataFrame,
    valid_df: pd.DataFrame,
    idx: np.ndarray,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
) -> np.ndarray:
    """Compute raw per-spectrum normalization scales for non-paired modes."""
    if norm_mode == "by_total_flux_single_die":
        flux_map = compute_die_total_flux(df_meta, ary_intensity, ary_energy)
        return np.array(
            [
                float(flux_map.get((str(m), int(d)), 0.0))
                for m, d in zip(valid_df["measurement_id"], valid_df["die"])
            ],
            dtype=np.float64,
        )
    if norm_mode == "by_mean_intensity_single_die":
        if "mean_intensity_single_die" not in df_meta.columns:
            raise ValueError(
                "normalization_mode='by_mean_intensity_single_die' requires "
                "'mean_intensity_single_die' in df_meta. Please run "
                "calculate_flux_and_intensity before normalization."
            )
        return valid_df["mean_intensity_single_die"].to_numpy(dtype=np.float64)
    return np.max(ary_intensity[idx], axis=1)


def _apply_paired_source_max_normalization(
    ary_norm: np.ndarray,
    ary_intensity: np.ndarray,
    df_meta: pd.DataFrame,
    valid_df: pd.DataFrame,
    scales_record: np.ndarray,
    eps: float,
) -> None:
    """Scale paired source and target spectra by the source regional max."""
    if "target_spectrum_index" not in df_meta.columns:
        raise ValueError(
            "normalization_mode='by_regional_max_intensity_of_source' "
            "requires paired metadata containing 'target_spectrum_index'. "
            "Run pairing before normalization."
        )
    n_total = len(ary_norm)
    paired = valid_df[valid_df["target_spectrum_index"].notna()]
    paired = paired[
        (paired["target_spectrum_index"] >= 0)
        & (paired["target_spectrum_index"] < n_total)
    ]
    if paired.empty:
        return
    src_idx = paired["spectrum_index"].to_numpy(dtype=int)
    tgt_idx = paired["target_spectrum_index"].to_numpy(dtype=int)
    raw_scales = np.max(ary_intensity[src_idx], axis=1)
    scales = _clamp_scales(
        raw_scales, eps, "by_regional_max_intensity_of_source", stacklevel=4
    )
    ary_norm[src_idx] /= scales
    ary_norm[tgt_idx] /= scales
    scales_record[src_idx] = scales.ravel()
    scales_record[tgt_idx] = scales.ravel()


def _assign_normalization_scale_column(
    df_meta: pd.DataFrame, scales_record: np.ndarray
) -> None:
    """Assign recorded scale vector to df_meta using vectorized indexing."""
    n_total = len(scales_record)
    raw_si = pd.to_numeric(df_meta["spectrum_index"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    valid_mask = np.isfinite(raw_si) & (raw_si >= 0) & (raw_si < n_total)
    safe_vals = np.where(valid_mask, raw_si, 0.0)
    si_int = safe_vals.astype(np.int64)
    out_scales = np.ones(len(df_meta), dtype=np.float64)
    out_scales[valid_mask] = scales_record[si_int[valid_mask]]
    df_meta["normalization_scale"] = out_scales


def normalize_spectral_data(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    df_meta: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Normalize spectral intensity arrays.

    Parameters
    ----------
    ary_intensity : np.ndarray
        2D intensity array of shape (N_total, N_points).
    ary_energy : np.ndarray
        2D binding energy array of shape (N_total, N_points).
    df_meta : pd.DataFrame
        Metadata DataFrame containing 'measurement_id', 'die', and
        'spectrum_index' (and 'target_spectrum_index' for
        'by_regional_max_intensity_of_source').
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'normalization_mode': 'by_total_flux_single_die' (default),
          'by_regional_max_intensity', 'by_regional_max_intensity_of_source',
          'by_mean_intensity_single_die', or 'no_normalization'.
        - 'eps': minimum positive floor (default 1e-6).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, pd.DataFrame]
        Tuple of (ary_intensity_normalized, ary_energy, df_meta).

    Raises
    ------
    ValueError
        If normalization_mode is unknown, or required metadata columns are
        missing.
    """
    # Validate normalization mode and epsilon floor before mutating copies.
    cfg = config or {}
    norm_mode = str(
        cfg.get("normalization_mode", "by_total_flux_single_die")
    ).lower()
    eps = float(cfg.get("eps", 1e-6))
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(
            f"normalization.eps must be a finite positive float, got {eps}."
        )
    if norm_mode not in _VALID_NORMALIZATION_MODES:
        raise ValueError(
            f"Unknown normalization_mode '{norm_mode}'. "
            f"Supported options are {list(_VALID_NORMALIZATION_MODES)}."
        )

    df_meta = df_meta.copy()
    ary_norm = ary_intensity.astype(np.float32, copy=True)
    n_total = len(ary_norm)
    valid_df = df_meta[
        (df_meta["spectrum_index"] >= 0) & (df_meta["spectrum_index"] < n_total)
    ]
    if norm_mode == "no_normalization" or valid_df.empty:
        df_meta["normalization_scale"] = 1.0
        df_meta.attrs["normalization_mode"] = norm_mode
        return ary_norm, ary_energy, df_meta

    # Apply paired source-max or per-spectrum scaling and record scale factor.
    scales_record = np.ones(n_total, dtype=np.float64)
    if norm_mode == "by_regional_max_intensity_of_source":
        _apply_paired_source_max_normalization(
            ary_norm, ary_intensity, df_meta, valid_df, scales_record, eps
        )
    else:
        idx = valid_df["spectrum_index"].to_numpy(dtype=int)
        raw_scales = _compute_unpaired_mode_raw_scales(
            norm_mode, df_meta, valid_df, idx, ary_intensity, ary_energy
        )
        scales = _clamp_scales(raw_scales, eps, norm_mode)
        ary_norm[idx] /= scales
        scales_record[idx] = scales.ravel()

    _assign_normalization_scale_column(df_meta, scales_record)
    df_meta.attrs["normalization_mode"] = norm_mode
    return ary_norm, ary_energy, df_meta
