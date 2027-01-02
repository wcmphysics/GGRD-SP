"""Precomputation helpers for denoising comparison and GP convergence plots."""

from typing import Any

import numpy as np
import pandas as pd
import pywt
from scipy.fft import dct
from scipy.signal import butter, sosfreqz

from denoise.common import validate_spectrum
from denoise.fourier import (
    denoise_spectrum_fourier,
    resolve_effective_fourier_config,
    resolve_fourier_config,
)
from denoise.gp import trace_gp_hyperparameter_convergence
from denoise.savgol import denoise_spectrum_savgol
from denoise.wavelet import (
    compute_level_threshold,
    denoise_spectrum_wavelet,
    estimate_mad_noise_sigma,
)
from schemas.bundle import SpectralDataBundle
from schemas.common import resolve_subconfig
from schemas.contracts import (
    DenoiseComparisonResult,
    FourierComparisonData,
    FourierFilterComparisonEntry,
    GPHyperparameterConvergenceResult,
    SavgolComparisonData,
    SavgolFilterComparisonEntry,
    WaveletComparisonData,
    WaveletFilterComparisonEntry,
)
from schemas.denoise import NoiseAnalysisConfig

__all__ = [
    "compute_denoise_comparison_data",
    "compute_fourier_comparison_data",
    "compute_gp_hyperparameter_convergence_data",
    "select_comparison_spectrum",
]

_VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")


def _require_bundle(data: Any, caller: str) -> SpectralDataBundle:
    """Validate that caller received a SpectralDataBundle."""
    if not isinstance(data, SpectralDataBundle):
        raise TypeError(f"{caller} requires a SpectralDataBundle, got {type(data).__name__}.")
    return data


def select_comparison_spectrum(
    data: SpectralDataBundle,
    selector: dict[str, Any],
    label: str = "Comparison",
) -> tuple[np.ndarray, np.ndarray]:
    """Select exactly one spectrum (raw, energies) and strip padding."""
    bundle = _require_bundle(data, "select_comparison_spectrum")
    matches = bundle.df_meta
    for key in ("measurement_id", "die", "region"):
        matches = matches[matches[key] == selector[key]]
    if len(matches) != 1:
        raise ValueError(f"{label} plot spectrum {selector} matched {len(matches)} rows; expected exactly one.")
    row = matches.iloc[0]
    index, num_points = int(row["spectrum_index"]), int(row["n_points"])
    if num_points < 1:
        raise ValueError(f"{label} plot spectrum {selector} has n_points={num_points}; expected >= 1.")
    return (
        bundle.ary_intensity[index, :num_points],
        bundle.ary_energy[index, :num_points],
    )


def _resolve_comparison_selector(
    metadata: pd.DataFrame,
    selector: dict[str, Any],
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Fill missing measurement_id with a deterministic-when-seeded split session."""
    if selector.get("measurement_id") is not None:
        return dict(selector)
    if "measurement_id" not in metadata.columns:
        raise ValueError(
            f"Metadata is missing required 'measurement_id' column for denoise comparison selector {selector}."
        )
    subset = metadata
    if "split" in subset.columns:
        subset = subset[subset["split"].isin(_VALID_SPLITS)]
    for key in ("die", "region"):
        if selector.get(key) is not None and key in subset.columns:
            subset = subset[subset[key] == selector[key]]
    candidates = subset["measurement_id"].dropna().astype(str).unique()
    if len(candidates) == 0:
        raise ValueError(f"No split spectrum matches denoise comparison selector {selector}.")
    chosen = str(np.random.default_rng(seed).choice(candidates))
    return {**selector, "measurement_id": chosen}


def _compute_dct_response(frequencies: np.ndarray, cutoff: float, order: int, rolloff_type: str) -> np.ndarray:
    """Compute theoretical DCT low-pass gain matching denoise/fourier.py."""
    if rolloff_type == "butterworth":
        return np.asarray(1.0 / (1.0 + (frequencies / cutoff) ** (2 * order)), dtype=np.float64)
    if rolloff_type == "gaussian":
        return np.asarray(np.exp(-0.5 * (frequencies / cutoff) ** 2), dtype=np.float64)
    return (frequencies <= cutoff).astype(np.float64)


def _compute_fourier_filter_entry(
    raw: np.ndarray,
    energies: np.ndarray,
    frequencies: np.ndarray,
    physical_frequencies: np.ndarray,
    settings: dict[str, Any],
) -> FourierFilterComparisonEntry:
    """Compute theoretical gain curve and filtered spectrum for one filter."""
    resolved = resolve_fourier_config(settings)
    spec = validate_spectrum(raw, energies, "denoise comparison spectrum")
    effective = resolve_effective_fourier_config(resolved, spec.point_spacing)
    cutoff = float(effective["cutoff_ratio"])
    order = int(effective["filter_order"])
    kind = str(effective["filter_type"])
    if kind == "dct":
        response = _compute_dct_response(frequencies, cutoff, order, str(effective["rolloff_type"]))
        marker = float(cutoff * (len(raw) - 1) / len(raw))
    else:
        sos = butter(N=order, Wn=cutoff, btype="low", analog=False, output="sos")
        _, transfer = sosfreqz(sos, worN=physical_frequencies * np.pi)
        response = np.abs(transfer) ** 2
        marker = cutoff
    filtered, _, _ = denoise_spectrum_fourier(raw, energies, resolved)
    label = f"{kind}: cutoff={cutoff:g}, order={order}"
    return FourierFilterComparisonEntry(
        label=label,
        marker=marker,
        response=response,
        filtered=filtered,
    )


def _compute_fourier_from_arrays(
    selector: dict[str, Any],
    raw: np.ndarray,
    energies: np.ndarray,
    filters: list[dict[str, Any]],
) -> FourierComparisonData:
    """Compute DCT spectrum and filter response entries from raw arrays."""
    frequencies = np.arange(len(raw)) / max(len(raw) - 1, 1)
    physical_frequencies = np.arange(len(raw)) / len(raw)
    dct_magnitude = np.abs(dct(raw, type=2, norm="ortho"))
    entries = tuple(
        _compute_fourier_filter_entry(raw, energies, frequencies, physical_frequencies, settings)
        for settings in filters
    )
    return FourierComparisonData(
        selector=dict(selector),
        energy=energies,
        raw=raw,
        physical_frequencies=physical_frequencies,
        dct_magnitude=dct_magnitude,
        entries=entries,
    )


def compute_fourier_comparison_data(data: SpectralDataBundle, config: dict[str, Any]) -> FourierComparisonData:
    """Precompute Fourier/Butterworth comparison data for one spectrum."""
    bundle = _require_bundle(data, "compute_fourier_comparison_data")
    selector = dict(config["spectrum"])
    raw, energies = select_comparison_spectrum(bundle, selector, label="Fourier")
    return _compute_fourier_from_arrays(selector, raw, energies, config["filters"])


def _compute_savgol_comparison_data(
    energy: np.ndarray,
    raw: np.ndarray,
    configs: list[dict[str, Any]],
) -> SavgolComparisonData:
    """Precompute local polynomial fits and smoothed Savitzky-Golay curves."""
    if not configs:
        raise ValueError("Savitzky-Golay comparison requires a non-empty list of configs.")
    max_raw_window = len(raw) if len(raw) % 2 else len(raw) - 1
    largest_window = min(max(item["window_length"] for item in configs), max_raw_window)
    half = largest_window // 2
    center = int(np.clip(np.argmax(raw), half, len(raw) - half - 1))
    window_slice = slice(center - half, center + half + 1)

    # Evaluate each window's local polynomial fit around the peak center.
    entries: list[SavgolFilterComparisonEntry] = []
    for settings in configs:
        filtered, _, _ = denoise_spectrum_savgol(raw, energy, settings)
        window = min(settings["window_length"], max_raw_window)
        radius = window // 2
        section = slice(center - radius, center + radius + 1)
        offsets = energy[section] - energy[center]
        coeffs = np.polynomial.polynomial.polyfit(offsets, raw[section], settings["polynomial_order"])
        local_fit = np.polynomial.polynomial.polyval(offsets, coeffs)
        label = f"window={window}, order={settings['polynomial_order']}"
        entries.append(
            SavgolFilterComparisonEntry(
                label=label,
                section_energy=energy[section],
                local_fit=local_fit,
                center_filtered=float(filtered[center]),
                filtered=filtered,
            )
        )
    return SavgolComparisonData(
        energy=energy,
        raw=raw,
        center_index=center,
        window_energy=energy[window_slice],
        window_raw=raw[window_slice],
        entries=tuple(entries),
    )


def _stationary_details(raw: np.ndarray, settings: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute finest stationary-wavelet detail coefficients and threshold."""
    level = settings["decomposition_level"]
    divisor = 2**level
    padding = (divisor - len(raw) % divisor) % divisor
    if len(raw) + padding < divisor * 2:
        padding += divisor
    left = padding // 2
    padded = np.pad(raw, (left, padding - left), mode="symmetric")
    details = pywt.swt(padded, settings["wavelet_name"], level=level)[-1][1]
    sigma = estimate_mad_noise_sigma(details)
    threshold = float(
        compute_level_threshold(
            details,
            sigma,
            len(raw),
            settings["threshold_rule"],
            settings["threshold_scale"],
        )
    )
    reduced = pywt.threshold(details, threshold, mode=settings["threshold_mode"])
    stop = left + len(raw)
    return details[left:stop], reduced[left:stop], threshold


def _compute_wavelet_comparison_data(
    energy: np.ndarray,
    raw: np.ndarray,
    configs: list[dict[str, Any]],
) -> WaveletComparisonData:
    """Precompute stationary wavelet detail thresholding for all settings."""
    if not configs:
        raise ValueError("Wavelet comparison requires a non-empty list of configs.")
    entries: list[WaveletFilterComparisonEntry] = []
    for settings in configs:
        detail, reduced, threshold = _stationary_details(raw, settings)
        filtered, _, _ = denoise_spectrum_wavelet(raw, energy, settings)
        label = (
            f"{settings['wavelet_name']}, "
            f"level={settings['decomposition_level']}, "
            f"{settings['threshold_rule']}, "
            f"scale={settings['threshold_scale']:g}, "
            f"{settings['threshold_mode']}"
        )
        entries.append(
            WaveletFilterComparisonEntry(
                label=label,
                detail=detail,
                reduced=reduced,
                threshold=threshold,
                filtered=filtered,
            )
        )
    return WaveletComparisonData(
        energy=energy,
        raw=raw,
        entries=tuple(entries),
    )


def compute_denoise_comparison_data(data: SpectralDataBundle, config: dict[str, Any]) -> DenoiseComparisonResult:
    """Precompute Fourier, Savgol, and Wavelet comparison plot payloads."""
    bundle = _require_bundle(data, "compute_denoise_comparison_data")
    selector = _resolve_comparison_selector(bundle.df_meta, config["spectrum"], seed=config.get("seed"))
    raw, energy = select_comparison_spectrum(bundle, selector, label="Denoise")
    fourier = _compute_fourier_from_arrays(selector, raw, energy, config["fourier"])
    savgol = _compute_savgol_comparison_data(energy, raw, config["savgol"])
    wavelet = _compute_wavelet_comparison_data(energy, raw, config["wavelet"])
    return DenoiseComparisonResult(
        selector=selector,
        fourier=fourier,
        savgol=savgol,
        wavelet=wavelet,
    )


def _pick_convergence_measurement_id(
    matching_df: pd.DataFrame,
    *,
    seed: int | None = None,
) -> str:
    """Pick a deterministic-when-seeded valid split measurement_id."""
    if "split" in matching_df.columns:
        subset = matching_df[matching_df["split"].isin(_VALID_SPLITS)]
        candidates = subset["measurement_id"].dropna().astype(str).unique()
        if len(candidates) == 0:
            raise ValueError(
                f"No valid split session found for GP convergence tracing (expected split in {_VALID_SPLITS})."
            )
        return str(np.random.default_rng(seed).choice(candidates))
    candidates = matching_df["measurement_id"].dropna().astype(str).unique()
    if len(candidates) == 0:
        raise ValueError("No non-null measurement_id found in matching spectra for GP convergence tracing.")
    return str(np.random.default_rng(seed).choice(candidates))


def _select_convergence_session_rows(
    df_meta: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, str, int, list[str]]:
    """Filter session rows and validate regions for GP convergence tracing."""
    # Filter metadata to one die, optional tool, and session.
    die = cfg["die"]
    meas_id = cfg.get("measurement_id")
    tool = cfg.get("tool")
    cond = df_meta["die"] == die
    if meas_id is not None:
        cond = cond & (df_meta["measurement_id"] == meas_id)
    if tool is not None:
        cond = cond & (df_meta["tool"] == tool)
    matching_df = df_meta[cond]
    if matching_df.empty:
        raise ValueError(f"No matching spectra found for measurement_id={meas_id!r}, die={die}, tool={tool!r}.")
    if meas_id is None:
        meas_id = _pick_convergence_measurement_id(matching_df, seed=cfg.get("seed"))
        matching_df = matching_df[matching_df["measurement_id"] == meas_id]
    # Validate requested regions exist inside the selected session.
    available = list(matching_df["region"].unique())
    requested = cfg.get("regions")
    if requested is None:
        return matching_df, meas_id, die, available
    missing = set(requested) - set(available)
    if missing:
        raise ValueError(
            f"Requested regions {sorted(missing)} not found in session "
            f"'{meas_id}' die {die}; available: {sorted(available)}."
        )
    return matching_df, meas_id, die, list(requested)


def compute_gp_hyperparameter_convergence_data(
    data: SpectralDataBundle,
    config: dict[str, Any],
) -> GPHyperparameterConvergenceResult:
    """Trace per-region GP noise hyperparameter optimization histories."""
    # Validate bundle and schema-typed GP config without hardcoded defaults.
    bundle = _require_bundle(data, "compute_gp_hyperparameter_convergence_data")
    if bundle.df_meta.empty:
        raise ValueError("df_meta is empty.")
    if not isinstance(config, dict):
        raise TypeError(
            f"compute_gp_hyperparameter_convergence_data requires config to be a dict, got {type(config).__name__}."
        )
    if "die" not in config or config["die"] is None:
        raise KeyError("Missing required key 'die' in GP convergence config.")
    gp_cfg = resolve_subconfig(NoiseAnalysisConfig, config)
    matching_df, meas_id, die, regions = _select_convergence_session_rows(
        bundle.df_meta, {**config, "regions": gp_cfg["regions"]}
    )
    # Build GP trace config and record optimization history per region.
    num_iterations = gp_cfg["training"]["num_iterations"]
    trace_cfg: dict[str, Any] = {
        "noise_model": gp_cfg["noise_model"],
        "training": dict(gp_cfg["training"]),
        "kernel": dict(gp_cfg["kernel"]),
        "device": "cpu",
    }

    traces: dict[str, dict[str, list[float]]] = {}
    for reg in regions:
        row = matching_df[matching_df["region"] == reg].iloc[0]
        idx = int(row["spectrum_index"])
        intensity, energy = bundle.valid_row(idx)
        traces[reg] = trace_gp_hyperparameter_convergence(
            intensity=intensity,
            energy=energy,
            config=trace_cfg,
            meta=row.to_dict(),
        )
    return GPHyperparameterConvergenceResult(
        measurement_id=meas_id,
        die=die,
        regions=tuple(regions),
        traces=traces,
        num_iterations=num_iterations,
    )
