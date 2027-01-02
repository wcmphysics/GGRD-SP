"""Source-tool train-only RMS spectral intensity standardization utilities."""

import warnings
from typing import Any, Self

import numpy as np
import pandas as pd

from schemas.bundle import SpectralDataBundle
from schemas.contracts import StandardizationResult

_ACTIVE_SPLITS: tuple[str, ...] = ("train", "val", "test")
_RMS_COLUMN: str = "intensity_standardization_rms"


def _validate_intensity_array(ary_intensity: np.ndarray, context: str) -> None:
    """Validate that ary_intensity is a 2D NumPy array."""
    if ary_intensity.ndim != 2:
        raise ValueError(f"{context} requires a 2D ary_intensity array; got shape {ary_intensity.shape}.")


def _validate_required_columns(
    df_meta: pd.DataFrame,
    required: tuple[str, ...],
    context: str,
) -> None:
    """Validate that required columns exist in df_meta."""
    missing = [col for col in required if col not in df_meta.columns]
    if missing:
        raise ValueError(f"{context} requires columns {list(required)} in df_meta; missing {missing}.")


def _validate_unique_spectrum_indices(
    df_meta: pd.DataFrame,
    valid_mask: pd.Series,
    context: str,
) -> None:
    """Validate that valid spectrum_index values in df_meta are unique."""
    valid_indices = df_meta.loc[valid_mask, "spectrum_index"]
    dup_mask = valid_indices.duplicated()
    if bool(dup_mask.any()):
        dup_vals = sorted(valid_indices[dup_mask].unique().tolist())
        raise ValueError(
            f"{context} requires unique valid 'spectrum_index' values in "
            f"df_meta; found duplicate indices {dup_vals[:10]}."
        )


def _parse_fit_config(config: dict[str, Any] | None) -> tuple[str, float]:
    """Validate and extract (source_tool, eps) from standardization config."""
    cfg = config or {}
    eps = float(cfg.get("eps", 1e-6))
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"Standardization 'eps' must be a finite positive float; got {eps!r}.")

    source_tool = cfg.get("source_tool")
    if not isinstance(source_tool, str) or not source_tool.strip():
        raise ValueError(
            f"Intensity standardization requires a non-empty 'source_tool' string in config; got {source_tool!r}."
        )
    return source_tool.strip(), eps


def _validate_positive_rms(rms: float) -> float:
    """Validate that an explicit RMS scaling factor is finite and positive."""
    if isinstance(rms, bool) or not isinstance(rms, (int, float, np.number)):
        raise ValueError(f"Inverse intensity standardization 'rms' must be a finite positive float; got {rms!r}.")
    rms_val = float(rms)
    if not np.isfinite(rms_val) or rms_val <= 0.0:
        raise ValueError(f"Inverse intensity standardization 'rms' must be finite and > 0; got {rms_val!r}.")
    return rms_val


def fit_intensity_standardization(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> float:
    """Fit scalar RMS intensity scale strictly on source-tool training rows."""
    ary_intensity, df_meta = data.ary_intensity, data.df_meta
    # Validate config, intensity shape, and required metadata columns.
    source_tool, eps = _parse_fit_config(config)
    _validate_intensity_array(ary_intensity, "fit_intensity_standardization")
    _validate_required_columns(
        df_meta,
        ("split", "tool", "spectrum_index"),
        "fit_intensity_standardization",
    )

    # Filter strictly to source-tool training rows to prevent data leakage.
    n_total = len(ary_intensity)
    valid_mask = (df_meta["spectrum_index"] >= 0) & (df_meta["spectrum_index"] < n_total)
    _validate_unique_spectrum_indices(df_meta, valid_mask, "fit_intensity_standardization")
    train_src_mask = valid_mask & (df_meta["split"] == "train") & (df_meta["tool"].astype(str) == source_tool)
    train_src_df = df_meta[train_src_mask]
    if train_src_df.empty:
        raise ValueError(
            f"No training spectra found for source_tool={source_tool!r} with split == 'train' and valid spectrum_index."
        )

    # Compute scalar RMS in float64 across all points of source training rows.
    idx = train_src_df["spectrum_index"].to_numpy(dtype=int)
    x_train = ary_intensity[idx].astype(np.float64, copy=False)
    if x_train.size == 0 or not np.any(np.isfinite(x_train)):
        raise ValueError(f"Training intensity slice is empty for source_tool={source_tool!r}.")
    raw_rms = float(np.sqrt(np.nanmean(np.square(x_train))))
    if not np.isfinite(raw_rms):
        raise ValueError(f"Computed non-finite RMS ({raw_rms!r}) for source_tool={source_tool!r}.")
    if raw_rms <= eps:
        warnings.warn(
            f"Intensity standardization RMS ({raw_rms:.4e}) <= eps "
            f"({eps:.4e}) for source_tool={source_tool!r}. "
            "Clamping RMS to eps.",
            UserWarning,
            stacklevel=2,
        )
        return eps
    return raw_rms


def _apply_rms_scale(
    ary_out: np.ndarray,
    df_out: pd.DataFrame,
    active_mask: pd.Series,
    rms_val: float,
    *,
    inverse: bool,
) -> None:
    """Scale active intensity rows and quantification area columns in-place."""
    df_out[_RMS_COLUMN] = np.float64(1.0)
    idx = df_out.loc[active_mask, "spectrum_index"].to_numpy(dtype=int)
    if idx.size == 0:
        return
    scale_f32 = np.float32(rms_val)
    scale_f64 = np.float64(rms_val)
    if inverse:
        ary_out[idx] *= scale_f32
    else:
        ary_out[idx] /= scale_f32
    df_out.loc[active_mask, _RMS_COLUMN] = scale_f64
    for col in ("net_area", "area"):
        if col in df_out.columns:
            values = df_out.loc[active_mask, col].to_numpy(dtype=np.float64)
            df_out.loc[active_mask, col] = values * scale_f64 if inverse else values / scale_f64


def standardize_spectral_intensity(
    data: SpectralDataBundle,
    config: dict[str, Any] | None = None,
) -> StandardizationResult:
    """Apply scale-only RMS standardization to normalized spectral intensities.

    Fits the scalar RMS strictly on source-tool training rows and divides all
    source and target spectra with split in ('train', 'val', 'test') by RMS,
    leaving unpaired rows (split == 'none') untouched.
    """
    ary_intensity, ary_energy, df_meta = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    _validate_intensity_array(ary_intensity, "standardize_spectral_intensity")
    cfg = config or {}
    enabled = bool(cfg.get("enabled", False))
    df_out = df_meta.copy()
    ary_out = ary_intensity.astype(np.float32, copy=True)

    if not enabled:
        df_out[_RMS_COLUMN] = np.float64(1.0)
        bundle_out = SpectralDataBundle(ary_out, ary_energy, df_out).validate()
        return StandardizationResult(bundle=bundle_out, enabled=False, rms=1.0)

    # Fit scalar RMS on source-train rows and scale all active split spectra.
    rms = fit_intensity_standardization(data, config=cfg)
    n_total = len(ary_out)
    active_mask = (
        df_out["split"].isin(_ACTIVE_SPLITS) & (df_out["spectrum_index"] >= 0) & (df_out["spectrum_index"] < n_total)
    )
    _apply_rms_scale(ary_out, df_out, active_mask, rms, inverse=False)

    bundle_out = SpectralDataBundle(ary_out, ary_energy, df_out).validate()
    return StandardizationResult(bundle=bundle_out, enabled=True, rms=rms)


def inverse_standardize_spectral_intensity(
    data: SpectralDataBundle,
    rms: float,
) -> SpectralDataBundle:
    """Invert RMS intensity standardization with an explicit scalar factor."""
    ary_intensity, ary_energy, df_meta = (
        data.ary_intensity,
        data.ary_energy,
        data.df_meta,
    )
    _validate_intensity_array(ary_intensity, "inverse_standardize_spectral_intensity")
    rms_val = _validate_positive_rms(rms)

    df_out = df_meta.copy()
    ary_inv = ary_intensity.astype(np.float32, copy=True)
    if df_out.empty:
        df_out[_RMS_COLUMN] = pd.Series(dtype=np.float64)
        return SpectralDataBundle(ary_inv, ary_energy, df_out).validate()

    # Validate spectrum indices and split column, then select active rows.
    _validate_required_columns(
        df_out,
        ("spectrum_index", "split"),
        "inverse_standardize_spectral_intensity",
    )
    n_total = len(ary_inv)
    valid_mask = (df_out["spectrum_index"] >= 0) & (df_out["spectrum_index"] < n_total)
    _validate_unique_spectrum_indices(df_out, valid_mask, "inverse_standardize_spectral_intensity")
    active_mask = valid_mask & df_out["split"].isin(_ACTIVE_SPLITS)
    _apply_rms_scale(ary_inv, df_out, active_mask, rms_val, inverse=True)

    return SpectralDataBundle(ary_inv, ary_energy, df_out).validate()


def restore_prediction_standardization(
    bundle_pred_std: SpectralDataBundle,
    std_res: StandardizationResult,
) -> SpectralDataBundle:
    """Invert RMS scaling on predictions or attach rms=1.0 when disabled."""
    if std_res.enabled:
        return inverse_standardize_spectral_intensity(bundle_pred_std, rms=std_res.rms)
    df_meta_pred = bundle_pred_std.df_meta.copy()
    df_meta_pred["intensity_standardization_rms"] = np.float64(1.0)
    return SpectralDataBundle(
        bundle_pred_std.ary_intensity,
        bundle_pred_std.ary_energy,
        df_meta_pred,
    ).validate()


class IntensityRMSStandardizer:
    """Invertible Stage 5 RMS transformer implementing InvertibleBundleTransformer."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Store standardization config."""
        self.config = dict(config or {})
        self.enabled: bool = bool(self.config.get("enabled", False))
        self.rms: float = 1.0

    def fit(self, bundle: SpectralDataBundle) -> Self:
        """Fit scalar RMS strictly on source-tool train rows."""
        if not self.enabled:
            self.rms = 1.0
            return self
        self.rms = fit_intensity_standardization(bundle, config=self.config)
        return self

    def transform(self, bundle: SpectralDataBundle) -> SpectralDataBundle:
        """Scale active split rows by fitted RMS without mutating input."""
        if not self.enabled:
            df_out = bundle.df_meta.copy()
            df_out[_RMS_COLUMN] = np.float64(1.0)
            return SpectralDataBundle(
                bundle.ary_intensity.astype(np.float32, copy=True),
                bundle.ary_energy,
                df_out,
            ).validate()
        ary_out = bundle.ary_intensity.astype(np.float32, copy=True)
        df_out = bundle.df_meta.copy()
        df_out[_RMS_COLUMN] = np.float64(1.0)
        n_total = len(ary_out)
        active_mask = (
            df_out["split"].isin(_ACTIVE_SPLITS)
            & (df_out["spectrum_index"] >= 0)
            & (df_out["spectrum_index"] < n_total)
        )
        idx = df_out.loc[active_mask, "spectrum_index"].to_numpy(dtype=int)
        if idx.size > 0:
            ary_out[idx] /= np.float32(self.rms)
            df_out.loc[active_mask, _RMS_COLUMN] = np.float64(self.rms)
            for col in ("net_area", "area"):
                if col in df_out.columns:
                    df_out.loc[active_mask, col] = df_out.loc[active_mask, col].to_numpy(dtype=np.float64) / np.float64(
                        self.rms
                    )
        return SpectralDataBundle(ary_out, bundle.ary_energy, df_out).validate()

    def inverse_transform(self, bundle: SpectralDataBundle) -> SpectralDataBundle:
        """Invert RMS scaling back to the normalized intensity scale."""
        if not self.enabled:
            df_out = bundle.df_meta.copy()
            df_out[_RMS_COLUMN] = np.float64(1.0)
            return SpectralDataBundle(bundle.ary_intensity, bundle.ary_energy, df_out).validate()
        return inverse_standardize_spectral_intensity(bundle, rms=self.rms)
