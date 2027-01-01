"""Spectral normalization utilities for GGRD-SP."""

import warnings
from typing import Any, Self

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import NormalizationResult
from utility.flux_and_intensity import compute_die_total_flux
from utility.quantification import recompute_active_atomic_percentage_from_area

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
        if "total_flux_single_die" in df_meta.columns:
            col_vals = df_meta["total_flux_single_die"].to_numpy(dtype=np.float64)
            if np.all(np.isfinite(col_vals)):
                return valid_df["total_flux_single_die"].to_numpy(dtype=np.float64)
        flux_map = compute_die_total_flux(df_meta, ary_intensity, ary_energy)
        return np.array(
            [
                float(flux_map.get((str(m), int(d)), 0.0))
                for m, d in zip(valid_df["measurement_id"], valid_df["die"], strict=True)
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
    return np.nanmax(ary_intensity[idx], axis=1)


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
    paired = paired[(paired["target_spectrum_index"] >= 0) & (paired["target_spectrum_index"] < n_total)]
    if paired.empty:
        return
    src_idx = paired["spectrum_index"].to_numpy(dtype=int)
    tgt_idx = paired["target_spectrum_index"].to_numpy(dtype=int)
    raw_scales = np.nanmax(ary_intensity[src_idx], axis=1)
    scales = _clamp_scales(raw_scales, eps, "by_regional_max_intensity_of_source", stacklevel=4)
    ary_norm[src_idx] /= scales
    ary_norm[tgt_idx] /= scales
    scales_record[src_idx] = scales.ravel()
    scales_record[tgt_idx] = scales.ravel()


def _assign_normalization_scale_column(df_meta: pd.DataFrame, scales_record: np.ndarray) -> None:
    """Assign recorded scale vector to df_meta using vectorized indexing."""
    n_total = len(scales_record)
    raw_si = pd.to_numeric(df_meta["spectrum_index"], errors="coerce").to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(raw_si) & (raw_si >= 0) & (raw_si < n_total)
    safe_vals = np.where(valid_mask, raw_si, 0.0)
    si_int = safe_vals.astype(np.int64)
    out_scales = np.ones(len(df_meta), dtype=np.float64)
    out_scales[valid_mask] = scales_record[si_int[valid_mask]]
    df_meta["normalization_scale"] = out_scales


def normalize_spectral_data(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> NormalizationResult:
    """Normalize spectral intensity arrays and return typed result.

    Parameters
    ----------
    data : SpectralDataBundle
        Input bundle containing intensity, energy, and metadata with
        'measurement_id', 'die', and 'spectrum_index' (plus
        'target_spectrum_index' for 'by_regional_max_intensity_of_source').
    config : dict[str, Any] | None, optional
        Configuration dictionary with 'normalization_mode' and 'eps'.

    Returns
    -------
    NormalizationResult
        Typed container with normalized ``bundle`` and ``normalization_mode``.

    Raises
    ------
    ValueError
        If normalization_mode is unknown, or required metadata columns are
        missing.
    """
    ary_intensity, ary_energy, df_meta_in = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    # Validate normalization mode and epsilon floor before mutating copies.
    cfg = config or {}
    norm_mode = str(cfg.get("normalization_mode", "by_total_flux_single_die")).lower()
    eps = float(cfg.get("eps", 1e-6))
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"normalization.eps must be a finite positive float, got {eps}.")
    if norm_mode not in _VALID_NORMALIZATION_MODES:
        raise ValueError(
            f"Unknown normalization_mode '{norm_mode}'. Supported options are {list(_VALID_NORMALIZATION_MODES)}."
        )

    df_meta = df_meta_in.copy()
    ary_norm = ary_intensity.astype(np.float32, copy=True)
    n_total = len(ary_norm)
    valid_df = df_meta[(df_meta["spectrum_index"] >= 0) & (df_meta["spectrum_index"] < n_total)]
    if norm_mode == "no_normalization" or valid_df.empty:
        df_meta["normalization_scale"] = 1.0
        bundle_out = SpectralDataBundle(ary_norm, ary_energy, df_meta).validate()
        return NormalizationResult(bundle=bundle_out, normalization_mode=norm_mode)

    # Apply paired source-max or per-spectrum scaling and record scale factor.
    scales_record = np.ones(n_total, dtype=np.float64)
    if norm_mode == "by_regional_max_intensity_of_source":
        _apply_paired_source_max_normalization(ary_norm, ary_intensity, df_meta, valid_df, scales_record, eps)
    else:
        idx = valid_df["spectrum_index"].to_numpy(dtype=int)
        raw_scales = _compute_unpaired_mode_raw_scales(norm_mode, df_meta, valid_df, idx, ary_intensity, ary_energy)
        scales = _clamp_scales(raw_scales, eps, norm_mode)
        ary_norm[idx] /= scales
        scales_record[idx] = scales.ravel()

    _assign_normalization_scale_column(df_meta, scales_record)
    _sync_active_quantification_after_normalization(df_meta, norm_mode, cfg)
    bundle_out = SpectralDataBundle(ary_norm, ary_energy, df_meta).validate()
    return NormalizationResult(bundle=bundle_out, normalization_mode=norm_mode)


def _sync_active_quantification_after_normalization(df_meta: pd.DataFrame, norm_mode: str, cfg: dict[str, Any]) -> None:
    """Scale active net_area/area by normalization_scale (keep *_raw intact)."""
    scale_vec = df_meta["normalization_scale"].to_numpy(dtype=np.float64)
    for col in ("net_area", "area"):
        if col in df_meta.columns:
            df_meta[col] = df_meta[col].to_numpy(dtype=np.float64) / scale_vec
    per_region_modes = (
        "by_regional_max_intensity",
        "by_regional_max_intensity_of_source",
    )
    if norm_mode in per_region_modes and "area" in df_meta.columns and "atomic_percentage" in df_meta.columns:
        rsf_table = cfg.get("rsf_table")
        if not isinstance(rsf_table, dict) or not rsf_table:
            raise ValueError(
                f"normalization_mode '{norm_mode}' requires 'rsf_table' in "
                "normalization config to resync active 'atomic_percentage'."
            )
        df_meta["atomic_percentage"] = recompute_active_atomic_percentage_from_area(df_meta, rsf_table).to_numpy(
            dtype=np.float64
        )


class SpectralNormalizer:
    """Stage 5 normalization wrapper implementing BundleTransformer."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Store normalization configuration."""
        self.config = dict(config or {})
        self.normalization_mode: str = str(self.config.get("normalization_mode", "by_total_flux_single_die"))

    def fit(self, bundle: SpectralDataBundle) -> Self:
        """Validate normalization mode against bundle metadata."""
        if self.normalization_mode not in _VALID_NORMALIZATION_MODES:
            raise ValueError(
                f"Unknown normalization_mode {self.normalization_mode!r}; expected one of {_VALID_NORMALIZATION_MODES}."
            )
        return self

    def transform(self, bundle: SpectralDataBundle) -> SpectralDataBundle:
        """Apply spectral normalization and return a new bundle."""
        return normalize_spectral_data(bundle, self.config).bundle
