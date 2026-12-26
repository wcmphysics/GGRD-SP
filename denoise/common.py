"""Shared validation, SNR calculation, and selection utilities for denoise."""

from typing import Any, NamedTuple, Protocol

import numpy as np
import pandas as pd

_VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
_SNR_DEFINITIONS: tuple[str, ...] = ("range", "std")
_VALID_METHODS: tuple[str, ...] = ("savgol", "wavelet", "fourier", "gp")
_VALID_APPLY_TO: tuple[str, ...] = ("both", "source", "target")


class ValidatedSpectrum(NamedTuple):
    """Validated 1D regional spectrum arrays and scale statistics."""

    intensity: np.ndarray
    energy: np.ndarray
    point_spacing: float
    energy_range: float
    intensity_scale: float


def validate_spectrum(
    intensity: np.ndarray,
    energy: np.ndarray,
    label: str = "spectrum",
) -> ValidatedSpectrum:
    """Validate one 1D regional spectrum and return array and scale statistics.

    Parameters
    ----------
    intensity : np.ndarray
        1D array of spectral intensities.
    energy : np.ndarray
        1D array of binding energies in eV.
    label : str, optional
        Diagnostic label used in error messages (default 'spectrum').

    Returns
    -------
    ValidatedSpectrum
        Named tuple of (intensity, energy, point_spacing, energy_range,
        intensity_scale).
    """
    energy_arr = np.asarray(energy, dtype=np.float64)
    intensity_arr = np.asarray(intensity, dtype=np.float64)
    if (
        energy_arr.ndim != 1
        or energy_arr.shape != intensity_arr.shape
        or energy_arr.size < 5
    ):
        raise ValueError(
            f"{label}: energy and intensity must be 1D arrays of equal length "
            f">= 5, got shapes {energy_arr.shape} and {intensity_arr.shape}."
        )
    if not (np.isfinite(energy_arr).all() and np.isfinite(intensity_arr).all()):
        raise ValueError(f"{label}: non-finite values in energy or intensity.")
    if np.unique(energy_arr).size != energy_arr.size:
        raise ValueError(
            f"{label}: duplicate energy values are not supported."
        )
    point_spacing = float(np.median(np.abs(np.diff(np.sort(energy_arr)))))
    energy_range = float(energy_arr.max() - energy_arr.min())
    intensity_scale = float(np.max(np.abs(intensity_arr)))
    if point_spacing <= 0 or energy_range <= 0 or intensity_scale <= 0:
        raise ValueError(
            f"{label}: degenerate spectrum (point spacing={point_spacing}, "
            f"energy range={energy_range}, max |intensity|={intensity_scale})."
        )
    return ValidatedSpectrum(
        intensity=intensity_arr,
        energy=energy_arr,
        point_spacing=point_spacing,
        energy_range=energy_range,
        intensity_scale=intensity_scale,
    )


def summarize_denoised_spectrum(
    intensity: np.ndarray,
    denoised_signal: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Calculate confidence band, noise sigma, and SNR from denoised signal.

    Parameters
    ----------
    intensity : np.ndarray
        1D array of measured intensities.
    denoised_signal : np.ndarray
        1D array of filtered/denoised signal intensities.
    config : dict[str, Any] | None, optional
        Configuration dictionary supporting:
        - 'snr_definition': 'range' (default) or 'std'.
        - 'confidence_z': z-score multiplier for confidence band (default 1.96).

    Returns
    -------
    tuple[np.ndarray, float, float]
        Tuple of (confidence_half_width_curve, noise_sigma, snr).
    """
    cfg = config or {}
    snr_definition = str(cfg.get("snr_definition", "range"))
    if snr_definition not in _SNR_DEFINITIONS:
        raise ValueError(
            f"Invalid snr_definition={snr_definition!r}; "
            f"choose one of {_SNR_DEFINITIONS}."
        )
    confidence_z = float(cfg.get("confidence_z", 1.96))
    if confidence_z <= 0:
        raise ValueError(f"confidence_z must be > 0, got {confidence_z}.")

    residual = np.asarray(intensity, dtype=np.float64) - np.asarray(
        denoised_signal, dtype=np.float64
    )
    ddof = 1 if residual.size > 1 else 0
    noise_sigma = float(np.std(residual, ddof=ddof))
    safe_sigma = max(noise_sigma, 1e-12)

    if snr_definition == "range":
        signal_strength = float(
            np.max(denoised_signal) - np.min(denoised_signal)
        )
    else:
        signal_strength = float(np.std(denoised_signal))

    snr = float(signal_strength / safe_sigma)
    confidence_curve = np.full_like(
        denoised_signal, confidence_z * noise_sigma, dtype=np.float64
    )
    return confidence_curve, noise_sigma, snr


def _validate_meta_indexing(df_meta: pd.DataFrame, required: set[str]) -> None:
    """Validate required columns and spectrum_index integrity in df_meta."""
    missing = required - set(df_meta.columns)
    if missing:
        raise ValueError(
            f"df_meta is missing required columns: {sorted(missing)}."
        )
    if not df_meta.index.is_unique:
        raise ValueError("df_meta.index must be unique for noise analysis.")
    if not pd.api.types.is_integer_dtype(df_meta["spectrum_index"]):
        raise ValueError(
            f"df_meta['spectrum_index'] must be integer, got dtype "
            f"{df_meta['spectrum_index'].dtype}."
        )
    if df_meta["spectrum_index"].duplicated().any():
        duplicated = df_meta.loc[
            df_meta["spectrum_index"].duplicated(), "spectrum_index"
        ]
        raise ValueError(
            f"Duplicate spectrum_index values in df_meta: "
            f"{duplicated.unique()[:5]}."
        )


def _resolve_effective_splits(
    df_meta: pd.DataFrame, unpaired_split: str | None
) -> pd.Series:
    """Validate split labels and fill unpaired rows when configured."""
    if unpaired_split is not None and unpaired_split not in _VALID_SPLITS:
        raise ValueError(
            f"unpaired_split must be None or one of {_VALID_SPLITS}, "
            f"got {unpaired_split!r}."
        )
    if "split" in df_meta.columns:
        unpaired = df_meta["split"].isna() | (df_meta["split"] == "none")
        invalid = df_meta.loc[
            ~unpaired & ~df_meta["split"].isin(_VALID_SPLITS), "split"
        ]
        if not invalid.empty:
            bad_labels = sorted(invalid.unique().astype(str))
            raise ValueError(
                f"Invalid split labels {bad_labels}; "
                f"valid labels: {_VALID_SPLITS} or missing (unpaired)."
            )
        split = df_meta["split"].astype(object).where(~unpaired, None)
    elif unpaired_split is None:
        raise ValueError(
            "df_meta has no 'split' column and unpaired_split is None, so no "
            "spectra can be selected. Run splitting first or set unpaired_split."
        )
    else:
        split = pd.Series([None] * len(df_meta), index=df_meta.index, dtype=object)

    if unpaired_split is not None:
        return split.where(split.notna(), unpaired_split)
    return split


def _filter_by_dies_and_regions(
    selected: pd.DataFrame, cfg: dict[str, Any], splits: list[str]
) -> pd.DataFrame:
    """Validate and apply optional die and region filters to selected rows."""
    for column, key in (("die", "dies"), ("region", "regions")):
        if cfg.get(key) is None:
            continue
        absent = set(cfg[key]) - set(selected[column].unique())
        if absent:
            avail = sorted(selected[column].unique())
            raise ValueError(
                f"{key.capitalize()} {sorted(absent)} not found in splits "
                f"{splits}; available {key}: {avail}."
            )
        selected = selected[selected[column].isin(cfg[key])]
    return selected


def select_spectra(
    df_meta: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Select df_meta rows to analyse by split, die, and region."""
    _validate_meta_indexing(df_meta, {"spectrum_index", "die", "region"})
    unpaired_split = cfg.get("unpaired_split")
    split = _resolve_effective_splits(df_meta, unpaired_split)

    splits = cfg.get("splits") or list(_VALID_SPLITS)
    bad_splits = [s for s in splits if s not in _VALID_SPLITS]
    if bad_splits:
        raise ValueError(
            f"Invalid splits {bad_splits}; valid splits: {_VALID_SPLITS}."
        )
    selected = _filter_by_dies_and_regions(
        df_meta[split.isin(splits)], cfg, splits
    )
    if selected.empty:
        raise ValueError(
            f"No spectra selected (splits={splits}, dies={cfg.get('dies')}, "
            f"regions={cfg.get('regions')}, unpaired_split={unpaired_split})."
        )
    return selected


def resolve_allowed_denoise_tools(cfg: dict[str, Any]) -> set[str]:
    """Resolve allowed tool names for denoising from apply_to and tool keys."""
    apply_to = str(cfg.get("apply_to", "both")).lower()
    if apply_to not in _VALID_APPLY_TO:
        raise ValueError(
            f"Invalid apply_to={apply_to!r}; choose one of {_VALID_APPLY_TO}."
        )
    from schemas.common import GlobalConfig

    global_defaults = GlobalConfig()
    source_tool = str(cfg.get("source_tool", global_defaults.source_tool))
    target_tool = str(cfg.get("target_tool", global_defaults.target_tool))
    if apply_to == "source":
        return {source_tool}
    if apply_to == "target":
        return {target_tool}
    return {source_tool, target_tool}


def select_denoise_rows(
    df_meta: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Select df_meta rows to denoise by tool scope and target regions."""
    _validate_meta_indexing(
        df_meta, {"spectrum_index", "tool", "die", "region"}
    )
    allowed_tools = resolve_allowed_denoise_tools(cfg)
    selected = df_meta[df_meta["tool"].astype(str).isin(allowed_tools)]
    regions = cfg.get("regions")
    if regions is not None:
        if isinstance(regions, str) or len(regions) == 0:
            raise ValueError(
                f"'regions' must be None or a non-empty list, got {regions!r}."
            )
        available_regions = set(df_meta["region"].astype(str).unique())
        missing_regions = set(regions) - available_regions
        if missing_regions:
            raise ValueError(
                f"Configured denoise regions {sorted(missing_regions)} not "
                f"found in df_meta; available: {sorted(available_regions)}."
            )
        selected = selected[selected["region"].isin(regions)]

    return selected


class _SingleDenoiseFn(Protocol):
    """Protocol for single-spectrum denoise callables with optional meta."""

    def __call__(
        self,
        intensity: np.ndarray,
        energy: np.ndarray,
        config: dict[str, Any] | None = None,
        *,
        meta: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]: ...


def run_batch_denoise(
    single_fn: _SingleDenoiseFn,
    intensities: np.ndarray,
    energies: np.ndarray,
    metas: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute spectrum-level denoising across a batch of spectra.

    Parameters
    ----------
    single_fn : Callable
        Function with signature (intensity, energy, config, meta) ->
        (signal, confidence, (m1, m2, m3)).
    intensities : np.ndarray
        2D array of measured intensities of shape (B, N_points).
    energies : np.ndarray
        2D array of binding energies of shape (B, N_points).
    metas : list[dict[str, Any]]
        List of metadata dictionaries for each spectrum.
    config : dict[str, Any] | None, optional
        Method configuration dictionary.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        3-tuple of (signal_curves (B, N), confidence_curves (B, N),
        summary_metrics (B, 3)).
    """
    num_spectra, num_points = intensities.shape
    signal_curves = np.empty((num_spectra, num_points), dtype=np.float64)
    confidence_curves = np.empty((num_spectra, num_points), dtype=np.float64)
    summary_metrics = np.empty((num_spectra, 3), dtype=np.float64)

    for idx, meta in enumerate(metas):
        (
            signal_curves[idx],
            confidence_curves[idx],
            summary_metrics[idx],
        ) = single_fn(intensities[idx], energies[idx], config, meta=meta)

    return signal_curves, confidence_curves, summary_metrics
