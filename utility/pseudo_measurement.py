"""Pseudo-measurement generation module for GGRD-SP.

Generates synthetic XPS regional spectra and associated metadata according to
project specifications in AGENTS.md.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from schemas.bundle import SpectralDataBundle, _validate_strict_int_array
from schemas.common import resolve_subconfig
from schemas.contracts import RaggedSpectralData, Stage1RecipeRegionMetadata
from schemas.data import (
    CALIBRATION_ENERGY_REFERENCE_EV,
    DataGenerationConfig,
    _validate_identifier_token,
    compute_delta_e_point_count,
    extract_recipe_region_bounds_and_points,
    validate_peak_window_containment,
)
from schemas.stage_contracts import thaw_config_copy
from schemas.subjects import get_subject_elements
from utility.material_profiles import (
    compute_intrinsic_profile_max,
    resolve_material_region_profile,
    resolve_material_region_strength,
)

# Default die-to-die spatial baseline factors for NMG (center > mid > edge)
DEFAULT_DIE_FACTORS_NMG: dict[int, float] = {
    0: 1.20,  # Center (Die 0)
    1: 0.82,  # Edge (Die 1)
    2: 0.78,  # Edge (Die 2)
    3: 0.81,  # Edge (Die 3)
    4: 0.77,  # Edge (Die 4)
    5: 1.02,  # Mid (Die 5)
    6: 0.99,  # Mid (Die 6)
    7: 1.01,  # Mid (Die 7)
    8: 0.98,  # Mid (Die 8)
}

DIE_POSITION_MIN_MM: float = -150.0
DIE_POSITION_MAX_MM: float = 150.0
DIE_POSITION_JITTER_MM: float = 0.75


def _parse_start_time(start_time: str | datetime) -> datetime:
    """Parse start_time string or return datetime directly."""
    return (
        datetime.fromisoformat(start_time)
        if isinstance(start_time, str)
        else start_time
    )


def pseudo_voigt(
    energy: np.ndarray,
    peak_params: dict[str, Any],
) -> np.ndarray:
    """Calculate a pseudo-Voigt profile (Gaussian + Lorentzian combination).

    Parameters
    ----------
    energy : np.ndarray
        1D array of binding energy points.
    peak_params : dict[str, Any]
        Dictionary packaging peak configuration:
        - 'center' (float): Peak center position in eV.
        - 'amplitude' (float): Peak height/amplitude.
        - 'fwhm' (float): Full width at half maximum in eV (must be > 0).
        - 'eta' (float, optional): Lorentzian fraction in [0.0, 1.0] (def 0.3).

    Returns
    -------
    np.ndarray
        Evaluated peak intensity profile.

    Raises
    ------
    ValueError
        If fwhm is not strictly positive or required keys are missing.
    """
    for req_key in ("center", "amplitude", "fwhm"):
        if req_key not in peak_params:
            raise ValueError(f"Missing required key '{req_key}' in peak_params")

    center = float(peak_params["center"])
    amplitude = float(peak_params["amplitude"])
    fwhm = float(peak_params["fwhm"])
    eta = float(peak_params.get("eta", 0.3))

    if fwhm <= 0.0:
        raise ValueError(f"fwhm must be strictly positive, got {fwhm}")

    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gamma = fwhm / 2.0

    gaussian = np.exp(-0.5 * ((energy - center) / sigma) ** 2)
    lorentzian = 1.0 / (1.0 + ((energy - center) / gamma) ** 2)

    return amplitude * ((1.0 - eta) * gaussian + eta * lorentzian)


def _resolve_cycle_base_level(
    cycle_idx: int,
    jump_std: float,
    rng: np.random.Generator,
    cycle_cache: dict[int, float] | None,
) -> float:
    """Return cached or newly sampled post-maintenance baseline level."""
    if cycle_cache is None:
        return 1.0
    if cycle_idx not in cycle_cache:
        reset_level = (
            1.0
            if (cycle_idx == 0 or jump_std == 0.0)
            else float(rng.normal(1.0, jump_std))
        )
        cycle_cache[cycle_idx] = float(np.clip(reset_level, 0.8, 1.3))
    return cycle_cache[cycle_idx]


def calculate_time_decay_factor(
    meas_time: datetime,
    base_time: datetime,
    config: dict[str, Any] | None = None,
    rng: np.random.Generator | None = None,
    cycle_cache: dict[int, float] | None = None,
) -> float:
    """Calculate the time decay scale factor with maintenance jump resets.

    Models linear decay over operating days with periodic maintenance resets,
    capturing renewed intensity (jump up) after optics cleaning or filament
    replacement.

    Parameters
    ----------
    meas_time : datetime
        Timestamp of the measurement.
    base_time : datetime
        Reference start timestamp.
    config : dict[str, Any] | None, optional
        Configuration dictionary with decay parameters (can package 'rng',
        'cycle_cache').
    rng : np.random.Generator | None, optional
        Random number generator.
    cycle_cache : dict[int, float] | None, optional
        Dictionary caching post-maintenance renewed intensity levels per cycle.

    Returns
    -------
    float
        Multiplicative time-dependent intensity scale factor.
    """
    cfg = dict(config or {})
    rng = rng or cfg.get("rng") or np.random.default_rng()
    cycle_cache = (
        cycle_cache if cycle_cache is not None else cfg.get("cycle_cache")
    )

    decay_rate = float(cfg.get("time_decay_rate", 0.005))
    if decay_rate <= 0.0:
        return 1.0

    interval_days = float(cfg.get("maintenance_interval_days", 30.0))
    if interval_days <= 0.0:
        interval_days = 30.0
    jump_std = max(0.0, float(cfg.get("maintenance_jump_noise_std", 0.03)))
    decay_floor = float(cfg.get("decay_floor", 0.2))

    delta_days = max(0.0, (meas_time - base_time).total_seconds() / 86400.0)
    cycle_idx = int(delta_days // interval_days)
    days_in_cycle = delta_days - (cycle_idx * interval_days)
    base_level = _resolve_cycle_base_level(
        cycle_idx, jump_std, rng, cycle_cache
    )
    scale = base_level - (decay_rate * days_in_cycle)
    return float(np.clip(scale, decay_floor, 2.0))


def get_default_measurement_config() -> dict[str, Any]:
    """Return the default configuration dictionary for pseudo-measurements.

    Returns
    -------
    dict[str, Any]
        Configuration options bundling multi-subject and recipe parameters.
    """
    return {
        "subjects": {
            "TiAlC": {
                "regions": ["Al2p", "Ti2p", "C1s", "O1s", "Si2p", "Cl2p"],
            },
            "TiN": {
                "regions": ["Ti2p", "N1s", "O1s", "C1s", "Si2p"],
            },
            "HfO2": {
                "regions": ["Hf4f", "O1s", "C1s", "Si2p"],
            },
        },
        "recipes": {
            "RCP_NMG_A": {
                "Al2p": (70.0, 78.0),
                "Ti2p": (452.0, 470.0),
                "C1s": (280.0, 292.0),
                "O1s": (526.0, 536.0),
                "Cl2p": (196.0, 206.0),
            },
            "RCP_NMG_B": {
                "Ti2p": (450.0, 468.0),
                "O1s": (527.0, 537.0),
                "Si2p": (97.0, 107.0),
            },
            "RCP_PMG_A": {
                "Ti2p": (452.0, 470.0),
                "N1s": (394.0, 404.0),
                "O1s": (526.0, 536.0),
                "C1s": (280.0, 292.0),
            },
            "RCP_PMG_B": {
                "Ti2p": (451.0, 469.0),
                "N1s": (395.0, 405.0),
                "O1s": (527.0, 537.0),
                "Al2p": (70.0, 78.0),
                "Si2p": (97.0, 107.0),
            },
            "RCP_HK_A": {
                "Hf4f": (13.0, 23.0),
                "O1s": (526.0, 536.0),
                "Si2p": (97.0, 107.0),
                "Ti2p": (452.0, 470.0),
            },
        },
        "subject_recipes": {
            "TiAlC": {
                "RCP_NMG_A": {"J4": 6, "J5": 8},
                "RCP_NMG_B": {"J4": 5, "J5": 6},
                "RCP_PMG_A": {"J4": 5, "J5": 5},
            },
            "TiN": {
                "RCP_PMG_A": {"J4": 6, "J5": 8},
                "RCP_PMG_B": {"J4": 5, "J5": 6},
            },
            "HfO2": {
                "RCP_HK_A": {"J4": 6, "J5": 8},
            },
        },
        "n_die": 9,
        "n_points": 100,
        "region_point_variation_ratio": 0.0,
        "boundary_fluctuation_ev": 0.0,
        "delta_e_ev": None,
        "measurements_per_t7_code": 3,
        "start_time": "2026-01-01 00:00:00",
        "interval_hours_range": (4.0, 24.0),
        "tool_offsets": {
            "J4": {"shift_coefficient_ranges": [(0.0, 0.0)], "scale": 1.0},
            "J5": {"shift_coefficient_ranges": [(0.2, 0.2)], "scale": 1.1},
        },
        "die_variation_std": 0.015,
        "die_base_factors": DEFAULT_DIE_FACTORS_NMG,
        "time_decay_rate": 0.005,
        "maintenance_interval_days": 30.0,
        "maintenance_jump_noise_std": 0.03,
        "decay_floor": 0.2,
        "noise_relative_std": 0.015,
        "background_relative_strength": 0.5,
        "shirley_background": {"enabled": True, "step_ratio": 0.10},
        "wafer_properties": {
            "thickness_range": (3.0, 3.0),
            "temperature_range": (350.0, 350.0),
            "die_z_range": (0.0, 0.0),
        },
        "seed": 42,
    }


def _as_dict(val: Any) -> dict[str, Any]:
    """Convert a dict or Pydantic model to a plain dictionary."""
    if hasattr(val, "model_dump"):
        return dict(val.model_dump())
    if isinstance(val, dict):
        return val
    return {}


def generate_tool_timeline(
    tools: list[str],
    timeline_config: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, list[datetime]]:
    """Generate independent measurement timestamps per tool.

    Parameters
    ----------
    tools : list[str]
        List of tool identifiers (e.g. ['J4', 'J5']).
    timeline_config : dict[str, Any]
        Configuration dictionary containing:
        - 'measurements_per_tool' (dict[str, int])
        - 'start_time' (str | datetime)
        - 'interval_hours_range' (tuple[float, float])
    rng : np.random.Generator
        NumPy random number generator.

    Returns
    -------
    dict[str, list[datetime]]
        Mapping of tool name to chronological list of measurement datetimes.
    """
    measurements_per_tool: dict[str, int] = timeline_config.get(
        "measurements_per_tool", {}
    )
    base_dt = _parse_start_time(
        timeline_config.get("start_time", "2026-01-01 00:00:00")
    )
    interval_range: tuple[float, float] = timeline_config.get(
        "interval_hours_range", (4.0, 24.0)
    )

    timeline: dict[str, list[datetime]] = {}
    for tool in tools:
        n_meas = measurements_per_tool.get(tool, 0)
        current_dt = base_dt + timedelta(hours=float(rng.uniform(0.0, 4.0)))
        tool_times: list[datetime] = []
        for _ in range(n_meas):
            tool_times.append(current_dt)
            delta_hours = float(
                rng.uniform(interval_range[0], interval_range[1])
            )
            current_dt += timedelta(hours=delta_hours)
        timeline[tool] = tool_times

    return timeline


def _calculate_shirley_step(
    e_grid: np.ndarray,
    peak_intensity: np.ndarray,
    step_ratio: float,
) -> np.ndarray:
    """Calculate the Shirley background step along ascending binding energy.

    Parameters
    ----------
    e_grid : np.ndarray
        1D array of binding energies.
    peak_intensity : np.ndarray
        Pure photoelectron peak intensity before baseline or noise.
    step_ratio : float
        Inelastic step height relative to regional peak maximum.

    Returns
    -------
    np.ndarray
        Shirley inelastic scattering background array of same shape as e_grid.
    """
    if step_ratio <= 0.0 or len(e_grid) < 2:
        return np.zeros_like(peak_intensity)

    peak_max = float(np.max(peak_intensity))
    if peak_max <= 0.0:
        return np.zeros_like(peak_intensity)

    # Ensure cumulative integral runs along ascending binding energy order
    is_descending = bool(e_grid[0] > e_grid[-1])
    e_work = e_grid[::-1] if is_descending else e_grid
    i_work = peak_intensity[::-1] if is_descending else peak_intensity

    dx = np.diff(e_work)
    trap_steps = 0.5 * (i_work[:-1] + i_work[1:]) * dx
    cum_area = np.concatenate(([0.0], np.cumsum(trap_steps)))
    total_area = float(cum_area[-1])

    if total_area <= 0.0:
        return np.zeros_like(peak_intensity)

    step_work = step_ratio * peak_max * (cum_area / total_area)
    return step_work[::-1] if is_descending else step_work


def _normalize_shift_coefficients(
    shift_coefficients: tuple[float, ...] | list[float],
) -> tuple[float, ...]:
    """Validate and convert shift coefficients to a non-empty float tuple."""
    if (
        not isinstance(shift_coefficients, (tuple, list))
        or len(shift_coefficients) == 0
    ):
        raise ValueError(
            "shift_coefficients must be a non-empty tuple or list of finite "
            f"numbers, got {shift_coefficients!r}."
        )
    normalized: list[float] = []
    for order, value in enumerate(shift_coefficients):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(float(value))
        ):
            raise ValueError(
                f"shift_coefficients[{order}] must be a finite number, "
                f"got {value!r}."
            )
        normalized.append(float(value))
    return tuple(normalized)


def evaluate_tool_energy_calibration(
    energy_true: np.ndarray,
    shift_coefficients: tuple[float, ...] | list[float],
) -> np.ndarray:
    """Evaluate normalized tool energy calibration g(E_true) via Horner."""
    coeffs = _normalize_shift_coefficients(shift_coefficients)
    e_true = np.asarray(energy_true, dtype=np.float64)
    u = e_true / CALIBRATION_ENERGY_REFERENCE_EV
    shift = np.zeros_like(e_true, dtype=np.float64)
    for coef in reversed(coeffs):
        shift = shift * u + coef
    return e_true + shift


def _evaluate_calibration_and_derivative(
    energy_true: np.ndarray,
    coeffs: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate g(E_true) and g'(E_true) simultaneously via Horner's method."""
    u = energy_true / CALIBRATION_ENERGY_REFERENCE_EV
    shift = np.zeros_like(energy_true, dtype=np.float64)
    deriv_u = np.zeros_like(energy_true, dtype=np.float64)
    for coef in reversed(coeffs):
        deriv_u = deriv_u * u + shift
        shift = shift * u + coef
    g_val = energy_true + shift
    g_deriv = 1.0 + deriv_u / CALIBRATION_ENERGY_REFERENCE_EV
    return g_val, g_deriv


def _advance_monotone_endpoint(
    current: np.ndarray,
    step: np.ndarray,
    need_move: np.ndarray,
    direction: float,
    e_tool: np.ndarray,
    coeffs: tuple[float, ...],
    *,
    floor_zero: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance bracket endpoint along monotone side, halving past vertices."""
    if not np.any(need_move):
        return current, step
    cand = current + direction * step
    if floor_zero is not None:
        cand = np.where(floor_zero, np.maximum(0.0, cand), cand)
    _, d_cand = _evaluate_calibration_and_derivative(cand, coeffs)
    valid = np.isfinite(d_cand) & (d_cand > 0.0)
    next_val = np.where(need_move & valid, cand, current)
    next_step = np.where(
        need_move, np.where(valid, step * 1.5, step * 0.5), step
    )
    return next_val, next_step


def _bracket_calibration_roots(
    e_tool: np.ndarray,
    coeffs: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Expand initial brackets [lo, hi] within monotone side g'(E) > 0."""
    g_zero = np.full_like(e_tool, coeffs[0])
    above_zero = e_tool >= g_zero
    lo = np.where(above_zero, 0.0, e_tool - coeffs[0])
    hi = np.where(above_zero, np.maximum(0.0, e_tool - coeffs[0]), 0.0)

    # Ensure starting endpoints lie inside the monotone derivative domain.
    _, d_lo0 = _evaluate_calibration_and_derivative(lo, coeffs)
    _, d_hi0 = _evaluate_calibration_and_derivative(hi, coeffs)
    hi = np.where(above_zero & ~(np.isfinite(d_hi0) & (d_hi0 > 0.0)), 0.0, hi)
    lo = np.where(~above_zero & ~(np.isfinite(d_lo0) & (d_lo0 > 0.0)), 0.0, lo)

    step_lo = np.maximum(1.0, 0.1 * np.abs(e_tool))
    step_hi = step_lo.copy()
    for _ in range(80):
        g_lo, d_lo = _evaluate_calibration_and_derivative(lo, coeffs)
        g_hi, d_hi = _evaluate_calibration_and_derivative(hi, coeffs)
        if not np.all(np.isfinite(d_lo) & (d_lo > 0.0)) or not np.all(
            np.isfinite(d_hi) & (d_hi > 0.0)
        ):
            raise ValueError(
                "Non-positive or non-finite calibration derivative encountered "
                f"at bracket endpoints for shift_coefficients={coeffs!r} over "
                f"bounds [{float(np.min(e_tool))}, {float(np.max(e_tool))}] eV."
            )
        need_lo = g_lo > e_tool
        need_hi = g_hi < e_tool
        if not np.any(need_lo | need_hi):
            return lo, hi
        lo, step_lo = _advance_monotone_endpoint(
            lo, step_lo, need_lo, -1.0, e_tool, coeffs, floor_zero=above_zero
        )
        hi, step_hi = _advance_monotone_endpoint(
            hi, step_hi, need_hi, 1.0, e_tool, coeffs
        )
    raise ValueError(
        "Failed to bracket root while inverting tool energy calibration "
        f"(shift_coefficients={coeffs!r}, bounds="
        f"[{float(np.min(e_tool))}, {float(np.max(e_tool))}] eV)."
    )


def _validate_inversion_residual(
    e_true: np.ndarray,
    e_tool: np.ndarray,
    coeffs: tuple[float, ...],
) -> None:
    """Verify final forward calibration residual is within relative tolerance."""
    g_final, _ = _evaluate_calibration_and_derivative(e_true, coeffs)
    max_err = float(np.max(np.abs(g_final - e_tool)))
    tol_final = 1e-10 * max(1.0, float(np.max(np.abs(e_tool))))
    if not np.isfinite(max_err) or max_err > tol_final:
        raise ValueError(
            "Safeguarded Newton-Raphson failed to invert tool energy "
            f"calibration (shift_coefficients={coeffs!r}, "
            f"max_residual_ev={max_err:.3e}, expected <= {tol_final:.3e})."
        )


def invert_tool_energy_calibration(
    energy_tool: np.ndarray,
    shift_coefficients: tuple[float, ...] | list[float],
) -> np.ndarray:
    """Invert E_tool = g(E_true) via bracketed safeguarded Newton-Raphson."""
    coeffs = _normalize_shift_coefficients(shift_coefficients)
    e_tool = np.asarray(energy_tool, dtype=np.float64)
    if e_tool.size == 0:
        return e_tool.copy()
    if not np.all(np.isfinite(e_tool)):
        bad_count = int(np.sum(~np.isfinite(e_tool)))
        raise ValueError(
            "energy_tool must contain only finite values when inverting tool "
            f"energy calibration; found {bad_count} non-finite value(s)."
        )
    if all(c == 0.0 for c in coeffs[1:]):
        return e_tool - coeffs[0]

    lo, hi = _bracket_calibration_roots(e_tool, coeffs)
    e_true = 0.5 * (lo + hi)
    tol = 1e-13 * np.maximum(1.0, np.abs(e_tool))
    for _ in range(64):
        g_val, g_deriv = _evaluate_calibration_and_derivative(e_true, coeffs)
        if not np.all(np.isfinite(g_deriv) & (g_deriv > 0.0)):
            raise ValueError(
                "Non-positive or non-finite calibration derivative encountered "
                f"while inverting shift_coefficients={coeffs!r} over energy "
                f"bounds [{float(np.min(e_tool))}, {float(np.max(e_tool))}] eV."
            )
        residual = g_val - e_tool
        if np.all(np.abs(residual) <= tol):
            break
        lo = np.where(residual < 0.0, e_true, lo)
        hi = np.where(residual > 0.0, e_true, hi)
        cand = e_true - residual / g_deriv
        use_newton = np.isfinite(cand) & (cand > lo) & (cand < hi)
        e_true = np.where(use_newton, cand, 0.5 * (lo + hi))

    _validate_inversion_residual(e_true, e_tool, coeffs)
    return e_true


def _resolve_tool_shift_ranges(
    tool_offsets: Mapping[str, Any],
    tool: str,
) -> list[tuple[float, float]]:
    """Extract normalized [(min_k, max_k), ...] shift ranges for one tool."""
    t_off = _as_dict(tool_offsets.get(tool, {}))
    raw_ranges = t_off.get("shift_coefficient_ranges", [(0.0, 0.0)])
    return [(float(pair[0]), float(pair[1])) for pair in raw_ranges]


def _validate_group_resolved_peaks(
    merged_config: Mapping[str, Any],
    mat_name: str,
    rcp_name: str,
    tool_counts: Mapping[str, int],
    common_regions: set[str],
    mat_profiles: Mapping[tuple[str, str], dict[str, Any]],
) -> None:
    """Validate resolved peak containment across all active tools in a group."""
    rcp_regions = merged_config["recipes"][rcp_name]
    tool_offsets = merged_config.get("tool_offsets", {})
    fluct_ev = float(merged_config["boundary_fluctuation_ev"])
    for tool_name, count in tool_counts.items():
        if count <= 0:
            continue
        ranges = _resolve_tool_shift_ranges(tool_offsets, tool_name)
        for reg_name in common_regions:
            peaks = mat_profiles[(mat_name, reg_name)].get("peaks", [])
            bounds, _ = extract_recipe_region_bounds_and_points(
                rcp_regions[reg_name]
            )
            validate_peak_window_containment(
                subject_name=mat_name,
                recipe_name=rcp_name,
                tool_name=tool_name,
                region_name=reg_name,
                region_bounds=bounds,
                boundary_fluctuation_ev=fluct_ev,
                shift_coefficient_ranges=ranges,
                peaks=peaks,
            )


def _validate_all_resolved_peaks_in_windows(
    merged_config: Mapping[str, Any],
    active_regions: Mapping[str, set[str]],
    mat_profiles: Mapping[tuple[str, str], dict[str, Any]],
) -> None:
    """Validate all resolved (custom + built-in) peaks fit in recipe windows."""
    recipes = merged_config["recipes"]
    for mat_name, rcp_map in merged_config["subject_recipes"].items():
        mat_active = active_regions[mat_name]
        for rcp_name, tool_counts in rcp_map.items():
            common_regions = mat_active & set(recipes[rcp_name])
            _validate_group_resolved_peaks(
                merged_config,
                mat_name,
                rcp_name,
                tool_counts,
                common_regions,
                mat_profiles,
            )


def _collect_calibration_tools(merged_config: Mapping[str, Any]) -> list[str]:
    """Collect active tools in schedule order plus any extra tool_offsets keys."""
    tools: list[str] = []
    seen: set[str] = set()
    for rcp_map in merged_config["subject_recipes"].values():
        for tool_counts in rcp_map.values():
            for tool_name, count in tool_counts.items():
                if count > 0 and tool_name not in seen:
                    seen.add(tool_name)
                    tools.append(tool_name)
    for tool_name in merged_config.get("tool_offsets", {}):
        if tool_name not in seen:
            seen.add(tool_name)
            tools.append(tool_name)
    return tools


def _sample_tool_shift_coefficients(
    merged_config: Mapping[str, Any],
) -> dict[str, tuple[float, ...]]:
    """Sample one static normalized shift polynomial per tool using stream 5."""
    seed = merged_config.get("seed")
    cal_rng = np.random.default_rng(
        None if seed is None else np.random.SeedSequence([int(seed), 5])
    )
    tool_offsets = merged_config.get("tool_offsets", {})
    sampled: dict[str, tuple[float, ...]] = {}
    for tool_name in _collect_calibration_tools(merged_config):
        ranges = _resolve_tool_shift_ranges(tool_offsets, tool_name)
        coeffs = tuple(
            float(lo) if lo == hi else float(cal_rng.uniform(lo, hi))
            for lo, hi in ranges
        )
        sampled[tool_name] = coeffs
    return sampled


def _resolve_shirley_step_params(
    profile: dict[str, Any],
    synth_params: dict[str, Any],
) -> tuple[bool, float]:
    """Extract (is_enabled, step_ratio) for synthetic Shirley step addition."""
    shirley_cfg = synth_params.get("shirley_background") or {}
    if hasattr(shirley_cfg, "model_dump"):
        shirley_cfg = shirley_cfg.model_dump()
    elif not isinstance(shirley_cfg, dict):
        shirley_cfg = {}
    is_enabled = bool(
        profile.get("shirley_enabled", shirley_cfg.get("enabled", True))
    )
    step_ratio_raw = profile.get(
        "shirley_step_ratio", shirley_cfg.get("step_ratio", 0.10)
    )
    step_ratio = float(step_ratio_raw) if step_ratio_raw is not None else 0.0
    return is_enabled, step_ratio


def _synthesize_regional_spectrum(
    e_grid: np.ndarray,
    profile: dict[str, Any],
    synth_params: dict[str, Any],
    rng: np.random.Generator | None = None,
    unit_noise: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize a regional XPS spectrum with warped energy axis and noise."""
    coeffs = _normalize_shift_coefficients(
        synth_params["tool_shift_coefficients"]
    )
    total_scale = float(synth_params["total_scale"])
    noise_relative_std = float(synth_params["noise_relative_std"])
    intensity = np.zeros_like(e_grid)

    # Preserve bit-identical degree-0 path; invert g(E_true) for higher orders.
    is_constant_shift = all(c == 0.0 for c in coeffs[1:])
    eval_energy = (
        e_grid
        if is_constant_shift
        else invert_tool_energy_calibration(e_grid, coeffs)
    )
    center_offset = coeffs[0] if is_constant_shift else 0.0

    # 1. Synthesize pure pseudo-Voigt peaks on the true energy coordinate
    for peak in profile["peaks"]:
        peak_shifted = {
            "center": peak["center"] + center_offset,
            "amplitude": peak["amplitude"] * total_scale,
            "fwhm": peak["fwhm"],
            "eta": peak.get("eta", 0.3),
        }
        intensity += pseudo_voigt(energy=eval_energy, peak_params=peak_shifted)

    # 2. Add Shirley inelastic scattering background step if enabled
    is_enabled, step_ratio = _resolve_shirley_step_params(profile, synth_params)
    if is_enabled:
        intensity += _calculate_shirley_step(eval_energy, intensity, step_ratio)

    # 3. Add flat baseline and Gaussian noise
    intensity += profile.get("baseline", 10.0) * total_scale
    noise_sigma = float(np.max(intensity)) * noise_relative_std
    if unit_noise is not None:
        intensity += unit_noise * noise_sigma
    else:
        active_rng = rng if rng is not None else np.random.default_rng()
        intensity += active_rng.normal(0.0, noise_sigma, size=len(e_grid))
    return np.clip(intensity, 0.0, None)


def _synthesize_background_spectrum(
    e_grid: np.ndarray,
    synth_params: dict[str, Any],
    rng: np.random.Generator | None = None,
    unit_noise: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize flat XPS continuum baseline and noise for absent regions."""
    baseline_level = float(synth_params["total_scale"])
    noise_sigma = baseline_level * float(synth_params["noise_relative_std"])
    if unit_noise is not None:
        intensity = baseline_level + unit_noise * noise_sigma
    else:
        active_rng = rng if rng is not None else np.random.default_rng()
        intensity = baseline_level + active_rng.normal(
            0.0, noise_sigma, size=len(e_grid)
        )
    return np.clip(intensity, 0.0, None)


def _build_subject_resources(
    subjects: dict[str, Any],
) -> tuple[
    dict[str, set[str]],
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
]:
    """Precompute active regions, peak profiles, strengths, and norm factors."""
    active_regions: dict[str, set[str]] = {}
    profiles: dict[tuple[str, str], dict[str, Any]] = {}
    strengths: dict[tuple[str, str], float] = {}
    norm_factors: dict[tuple[str, str], float] = {}

    for subj_name, raw_spec in subjects.items():
        spec = _as_dict(raw_spec)
        reg_list = [str(r) for r in spec["regions"]]
        active_regions[subj_name] = set(reg_list)
        custom_profiles = spec.get("region_profiles")
        custom_strengths = spec.get("relative_strengths")
        for reg_name in reg_list:
            profile = resolve_material_region_profile(
                subj_name, reg_name, custom_profiles=custom_profiles
            )
            strength = resolve_material_region_strength(
                subj_name, reg_name, custom_strengths=custom_strengths
            )
            base_max = compute_intrinsic_profile_max(profile)
            profiles[(subj_name, reg_name)] = profile
            strengths[(subj_name, reg_name)] = strength
            norm_factors[(subj_name, reg_name)] = strength / base_max

    return active_regions, profiles, strengths, norm_factors


def _resolve_subject_wafer_ranges(
    subjects: dict[str, Any], default_wafer_cfg: Any
) -> dict[
    str, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
]:
    """Resolve (thickness_range, temperature_range, die_z_range) per subject."""
    base_cfg = _as_dict(default_wafer_cfg)
    base_thick = tuple(
        float(v) for v in (base_cfg.get("thickness_range") or (3.0, 3.0))
    )
    base_temp = tuple(
        float(v) for v in (base_cfg.get("temperature_range") or (350.0, 350.0))
    )
    base_die_z = tuple(
        float(v) for v in (base_cfg.get("die_z_range") or (0.0, 0.0))
    )
    resolved: dict[
        str,
        tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    ] = {}
    for subj_name, raw_spec in subjects.items():
        subj_wafer = _as_dict(_as_dict(raw_spec).get("wafer_properties"))
        thick_raw = subj_wafer.get("thickness_range")
        temp_raw = subj_wafer.get("temperature_range")
        die_z_raw = subj_wafer.get("die_z_range")
        thick = (
            (float(thick_raw[0]), float(thick_raw[1]))
            if thick_raw is not None
            else (base_thick[0], base_thick[1])
        )
        temp = (
            (float(temp_raw[0]), float(temp_raw[1]))
            if temp_raw is not None
            else (base_temp[0], base_temp[1])
        )
        die_z = (
            (float(die_z_raw[0]), float(die_z_raw[1]))
            if die_z_raw is not None
            else (base_die_z[0], base_die_z[1])
        )
        resolved[subj_name] = (thick, temp, die_z)
    return resolved


def _sample_die_z(
    die_z_range: tuple[float, float],
    die_z_rng: np.random.Generator,
) -> float:
    """Sample die z-height in mm from an isolated RNG stream."""
    z_lo, z_hi = die_z_range
    return float(z_lo) if z_lo == z_hi else float(die_z_rng.uniform(z_lo, z_hi))


def _sample_wafer_properties(
    thickness_range: tuple[float, float],
    temperature_range: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Sample wafer-level thickness and deposition temperature."""
    t_lo, t_hi = thickness_range
    thickness = (
        float(t_lo) if t_lo == t_hi else float(rng.uniform(t_lo, t_hi))
    )
    temp_lo, temp_hi = temperature_range
    temperature = (
        float(temp_lo)
        if temp_lo == temp_hi
        else float(rng.uniform(temp_lo, temp_hi))
    )
    return thickness, temperature


def _resolve_die_scales_config(
    merged_config: Mapping[str, Any], config: Mapping[str, Any] | None
) -> tuple[dict[int, float], float]:
    """Resolve per-die base factors and repeatability standard deviation."""
    n_die = int(merged_config["n_die"])
    die_base_factors_cfg = merged_config.get("die_base_factors")
    if die_base_factors_cfg is None:
        die_base_factors = (
            DEFAULT_DIE_FACTORS_NMG
            if n_die == 9
            else {i: 1.0 for i in range(n_die)}
        )
    else:
        die_base_factors = {
            int(k): float(v) for k, v in die_base_factors_cfg.items()
        }

    die_rep_std = float(merged_config["die_variation_std"])
    return die_base_factors, die_rep_std


def _build_nominal_die_positions(
    n_die: int,
    die_pos_rng: np.random.Generator,
) -> dict[int, tuple[float, float]]:
    """Sample nominal (x, y) wafer coordinates in mm for each die index."""
    low = DIE_POSITION_MIN_MM + DIE_POSITION_JITTER_MM
    high = DIE_POSITION_MAX_MM - DIE_POSITION_JITTER_MM
    return {
        die_idx: (
            float(die_pos_rng.uniform(low, high)),
            float(die_pos_rng.uniform(low, high)),
        )
        for die_idx in range(n_die)
    }


def _sample_die_position(
    die_idx: int,
    nominal_positions: dict[int, tuple[float, float]],
    die_pos_rng: np.random.Generator,
) -> tuple[float, float]:
    """Sample jittered (die_x, die_y) around a die's nominal wafer center."""
    nom_x, nom_y = nominal_positions[die_idx]
    dx = float(
        die_pos_rng.uniform(-DIE_POSITION_JITTER_MM, DIE_POSITION_JITTER_MM)
    )
    dy = float(
        die_pos_rng.uniform(-DIE_POSITION_JITTER_MM, DIE_POSITION_JITTER_MM)
    )
    die_x = float(np.clip(nom_x + dx, DIE_POSITION_MIN_MM, DIE_POSITION_MAX_MM))
    die_y = float(np.clip(nom_y + dy, DIE_POSITION_MIN_MM, DIE_POSITION_MAX_MM))
    return die_x, die_y


def _sample_die_scale(
    die_idx: int,
    die_base_factors: dict[int, float],
    die_rep_std: float,
    rng: np.random.Generator,
) -> float:
    """Sample multiplicative illumination scale for a single die."""
    base_die = float(die_base_factors.get(die_idx, 1.0))
    if die_rep_std <= 0.0:
        return base_die
    die_noise = float(rng.normal(0.0, die_rep_std))
    return float(np.clip(base_die * (1.0 + die_noise), 0.1, 3.0))


def _resolve_validated_generation_config(
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge user overrides onto defaults and validate DataGenerationConfig."""
    merged_config = get_default_measurement_config()
    if config is not None:
        merged_config.update(thaw_config_copy(config))
    return resolve_subconfig(DataGenerationConfig, merged_config)


def _sample_recipe_region_point_counts(
    recipes: dict[str, dict[str, Any]],
    n_points: int,
    variation_ratio: float,
    seed: int | None,
) -> dict[tuple[str, str], int]:
    """Sample fixed raw point counts per (recipe, region) around n_points."""
    counts: dict[tuple[str, str], int] = {}
    point_rng = (
        np.random.default_rng(
            None if seed is None else np.random.SeedSequence([int(seed), 3])
        )
        if variation_ratio > 0.0
        else None
    )
    min_pts = max(4, int(round((1.0 - variation_ratio) * n_points)))
    max_pts = max(min_pts, int(round((1.0 + variation_ratio) * n_points)))
    for recipe_name, region_map in recipes.items():
        for region_name, region_spec in region_map.items():
            _, explicit_n_pts = extract_recipe_region_bounds_and_points(
                region_spec
            )
            if explicit_n_pts is not None:
                counts[(recipe_name, region_name)] = int(explicit_n_pts)
            elif point_rng is None:
                counts[(recipe_name, region_name)] = n_points
            else:
                counts[(recipe_name, region_name)] = int(
                    point_rng.integers(min_pts, max_pts + 1)
                )
    return counts


def _synthesize_single_region_row(
    mat_name: str,
    reg_name: str,
    e_grid: np.ndarray,
    is_present: bool,
    ctx: dict[str, Any],
    unit_noise: np.ndarray,
) -> np.ndarray:
    """Synthesize one regional spectrum (peaks or continuum background)."""
    total_scale = float(ctx["total_scale"])
    noise_rel_std = float(ctx["noise_rel_std"])
    if is_present:
        reg_factor = ctx["mat_norm_factors"][(mat_name, reg_name)]
        return _synthesize_regional_spectrum(
            e_grid=e_grid,
            profile=ctx["mat_profiles"][(mat_name, reg_name)],
            synth_params={
                "tool_shift_coefficients": ctx["tool_shift_coefficients"],
                "total_scale": total_scale * reg_factor,
                "noise_relative_std": noise_rel_std,
                "shirley_background": ctx["shirley_cfg"],
            },
            unit_noise=unit_noise,
        )

    bg_strength = float(ctx["bg_rel_strength"])
    return _synthesize_background_spectrum(
        e_grid=e_grid,
        synth_params={
            "total_scale": total_scale * bg_strength,
            "noise_relative_std": noise_rel_std,
        },
        unit_noise=unit_noise,
    )


def _plan_tool_sessions(
    plan_state: dict[str, Any],
    mat_name: str,
    rcp_name: str,
    tool: str,
    tool_times: list[datetime],
    spectrum_idx: int,
) -> int:
    """Populate df_meta records and unit-noise draws for one tool group."""
    merged_config = plan_state["merged_config"]
    t_off = _as_dict(plan_state["tool_offsets"].get(tool, {}))
    tool_scale = float(t_off.get("scale", 1.0))
    maint_cache = plan_state["tool_maint_caches"].setdefault(tool, {})
    rng = plan_state["rng"]
    wafer_rng = plan_state["wafer_rng"]
    n_die = plan_state["n_die"]
    mat_active = plan_state["active_regions"][mat_name]
    rcp_regions = plan_state["recipes"][rcp_name].keys()
    bg_strength = float(merged_config["background_relative_strength"])

    # Preserve exact RNG call order across sessions, dies, and regions.
    for meas_num, meas_time in enumerate(tool_times):
        meas_id = f"{mat_name}-{rcp_name}-M-{tool}-{meas_num:05d}"
        t7_code = f"T7_{(meas_num // plan_state['meas_per_t7']) + 1:03d}"
        thickness_range, temperature_range, die_z_range = plan_state[
            "mat_wafer_ranges"
        ][mat_name]
        thickness, temperature = _sample_wafer_properties(
            thickness_range, temperature_range, wafer_rng
        )
        time_scale = calculate_time_decay_factor(
            meas_time=meas_time,
            base_time=plan_state["base_time"],
            config=merged_config,
            rng=rng,
            cycle_cache=maint_cache,
        )
        for die_idx in range(n_die):
            die_scale = _sample_die_scale(
                die_idx, plan_state["die_base_factors"], plan_state["die_rep_std"], rng
            )
            die_x, die_y = _sample_die_position(
                die_idx,
                plan_state["nominal_die_positions"],
                plan_state["die_pos_rng"],
            )
            die_z = _sample_die_z(die_z_range, plan_state["die_z_rng"])
            total_scale = float(tool_scale * time_scale * die_scale)
            for reg_name in rcp_regions:
                reg_n_pts = plan_state["recipe_region_n_points"][(rcp_name, reg_name)]
                unit_noise = rng.normal(0.0, 1.0, size=reg_n_pts)
                unit_noise.flags.writeable = False
                plan_state["unit_noise_draws"].append(unit_noise)
                rel_strength = (
                    float(plan_state["mat_strengths"][(mat_name, reg_name)])
                    if reg_name in mat_active
                    else bg_strength
                )
                plan_state["meta_records"].append(
                    {
                        "spectrum_index": spectrum_idx,
                        "subject": mat_name,
                        "recipe": rcp_name,
                        "tool": tool,
                        "measurement_id": meas_id,
                        "t7_code": t7_code,
                        "time": pd.Timestamp(meas_time),
                        "die": die_idx,
                        "die_x": die_x,
                        "die_y": die_y,
                        "die_z": die_z,
                        "region": reg_name,
                        "n_points": reg_n_pts,
                        "thickness": thickness,
                        "temperature": temperature,
                        "relative_strength": rel_strength,
                        "scale_tool": tool_scale,
                        "scale_time": time_scale,
                        "scale_die": die_scale,
                        "scale_total": total_scale,
                    }
                )
                spectrum_idx += 1
    return spectrum_idx


def build_pseudo_measurement_metadata(
    config: Mapping[str, Any] | None = None,
) -> Stage1RecipeRegionMetadata:
    """Build Stage 1 session/wafer metadata and per-(recipe, region) point counts."""
    merged_config = _resolve_validated_generation_config(config)
    subjects = merged_config["subjects"]
    recipes = merged_config["recipes"]
    subject_recipes = merged_config["subject_recipes"]
    n_die = int(merged_config["n_die"])
    n_points = int(merged_config["n_points"])
    variation_ratio = float(merged_config["region_point_variation_ratio"])
    seed = merged_config.get("seed")
    rng = np.random.default_rng(seed)
    wafer_rng = np.random.default_rng(
        None if seed is None else np.random.SeedSequence([int(seed), 1])
    )
    die_pos_rng = np.random.default_rng(
        None if seed is None else np.random.SeedSequence([int(seed), 2])
    )
    die_z_rng = np.random.default_rng(
        None if seed is None else np.random.SeedSequence([int(seed), 6])
    )
    base_time = _parse_start_time(
        merged_config.get("start_time", "2026-01-01 00:00:00")
    )
    die_base_factors, die_rep_std = _resolve_die_scales_config(
        merged_config, config
    )
    active_regions, mat_profiles, mat_strengths, _ = _build_subject_resources(
        subjects
    )
    _validate_all_resolved_peaks_in_windows(
        merged_config, active_regions, mat_profiles
    )
    tool_shift_coefficients = _sample_tool_shift_coefficients(merged_config)
    recipe_region_n_points = _sample_recipe_region_point_counts(
        recipes, n_points, variation_ratio, seed
    )

    plan_state: dict[str, Any] = {
        "merged_config": merged_config,
        "recipes": recipes,
        "tool_offsets": merged_config.get("tool_offsets", {}),
        "n_die": n_die,
        "meas_per_t7": int(merged_config.get("measurements_per_t7_code", 10)),
        "rng": rng,
        "wafer_rng": wafer_rng,
        "die_pos_rng": die_pos_rng,
        "die_z_rng": die_z_rng,
        "nominal_die_positions": _build_nominal_die_positions(n_die, die_pos_rng),
        "base_time": base_time,
        "die_base_factors": die_base_factors,
        "die_rep_std": die_rep_std,
        "recipe_region_n_points": recipe_region_n_points,
        "active_regions": active_regions,
        "mat_strengths": mat_strengths,
        "mat_wafer_ranges": _resolve_subject_wafer_ranges(
            subjects, merged_config.get("wafer_properties")
        ),
        "meta_records": [],
        "unit_noise_draws": [],
        "tool_maint_caches": {},
    }

    # Build session timelines, wafer properties, and metadata per group.
    spectrum_idx = 0
    pair_idx = 0
    for mat_name, rcp_map in subject_recipes.items():
        for rcp_name, tool_counts in rcp_map.items():
            active_tools = [t for t, c in tool_counts.items() if c > 0]
            group_start = base_time + timedelta(minutes=15 * pair_idx)
            timelines = generate_tool_timeline(
                tools=active_tools,
                timeline_config={
                    "measurements_per_tool": tool_counts,
                    "start_time": group_start,
                    "interval_hours_range": merged_config["interval_hours_range"],
                },
                rng=rng,
            )
            pair_idx += 1
            for tool in active_tools:
                spectrum_idx = _plan_tool_sessions(
                    plan_state, mat_name, rcp_name, tool, timelines[tool], spectrum_idx
                )

    return Stage1RecipeRegionMetadata(
        df_meta=pd.DataFrame(plan_state["meta_records"]),
        recipe_region_n_points=MappingProxyType(dict(recipe_region_n_points)),
        unit_noise_draws=tuple(plan_state["unit_noise_draws"]),
        tool_shift_coefficients=MappingProxyType(tool_shift_coefficients),
    ).validate()


def _sample_fluctuated_energy_grid(
    bounds: tuple[float, float] | list[float],
    n_pts: int,
    half_fluctuation_ev: float,
    boundary_rng: np.random.Generator,
    recipe_name: str,
    region_name: str,
) -> np.ndarray:
    """Sample a 1D ascending energy grid with independent boundary jitter."""
    e_min, e_max = float(bounds[0]), float(bounds[1])
    if half_fluctuation_ev > 0.0:
        e_start = e_min + float(
            boundary_rng.uniform(-half_fluctuation_ev, half_fluctuation_ev)
        )
        e_end = e_max + float(
            boundary_rng.uniform(-half_fluctuation_ev, half_fluctuation_ev)
        )
    else:
        e_start, e_end = e_min, e_max
    if e_start >= e_end:
        raise ValueError(
            f"Fluctuated energy bounds [{e_start}, {e_end}] inverted for "
            f"recipe={recipe_name!r}, region={region_name!r}."
        )
    return np.linspace(e_start, e_end, n_pts, dtype=np.float64)


def _resolve_row_nominal_bounds(
    recipes: Mapping[str, Mapping[str, Any]],
    active_regions: Mapping[str, set[str]],
    mat_name: str,
    rcp_name: str,
    reg_name: str,
) -> tuple[float, float] | list[float]:
    """Validate subject/recipe/region lookup in config and return bounds."""
    if mat_name not in active_regions:
        raise ValueError(
            f"plan.df_meta references unknown subject {mat_name!r}; "
            f"configured subjects: {sorted(active_regions)}."
        )
    if rcp_name not in recipes:
        raise ValueError(
            f"plan.df_meta references unknown recipe {rcp_name!r}; "
            f"configured recipes: {sorted(recipes)}."
        )
    if reg_name not in recipes[rcp_name]:
        raise ValueError(
            f"plan.df_meta references unknown region {reg_name!r} for "
            f"recipe {rcp_name!r}; configured regions: "
            f"{sorted(recipes[rcp_name])}."
        )
    bounds, _ = extract_recipe_region_bounds_and_points(
        recipes[rcp_name][reg_name]
    )
    return bounds


def synthesize_fluctuated_raw_spectra(
    plan: Stage1RecipeRegionMetadata,
    config: Mapping[str, Any] | None = None,
) -> RaggedSpectralData:
    """Synthesize ragged 1D spectra on per-row fluctuated energy boundaries."""
    plan.validate()
    merged_config = _resolve_validated_generation_config(config)
    recipes = merged_config["recipes"]
    active_regions, mat_profiles, mat_strengths, mat_norm_factors = (
        _build_subject_resources(merged_config["subjects"])
    )
    _validate_all_resolved_peaks_in_windows(
        merged_config, active_regions, mat_profiles
    )
    tool_shift_map = plan.tool_shift_coefficients
    half_fluct = 0.5 * float(merged_config["boundary_fluctuation_ev"])
    seed = merged_config.get("seed")
    boundary_rng = np.random.default_rng(
        None if seed is None else np.random.SeedSequence([int(seed), 4])
    )
    synth_ctx: dict[str, Any] = {
        "mat_profiles": mat_profiles,
        "mat_strengths": mat_strengths,
        "mat_norm_factors": mat_norm_factors,
        "noise_rel_std": float(merged_config["noise_relative_std"]),
        "bg_rel_strength": float(merged_config["background_relative_strength"]),
        "shirley_cfg": _as_dict(merged_config.get("shirley_background")),
    }

    # Synthesize each row on its own fluctuated energy grid in index order.
    n_rows = len(plan.df_meta)
    intensities: list[np.ndarray] = [np.empty(0)] * n_rows
    energies: list[np.ndarray] = [np.empty(0)] * n_rows
    df_ordered = plan.df_meta.sort_values("spectrum_index", kind="mergesort")
    for row in df_ordered.itertuples(index=False):
        idx = int(row.spectrum_index)
        mat_name = str(row.subject)
        rcp_name = str(row.recipe)
        reg_name = str(row.region)
        tool = str(row.tool)
        n_pts = int(row.n_points)
        bounds = _resolve_row_nominal_bounds(
            recipes, active_regions, mat_name, rcp_name, reg_name
        )
        e_grid = _sample_fluctuated_energy_grid(
            bounds,
            n_pts,
            half_fluct,
            boundary_rng,
            rcp_name,
            reg_name,
        )
        if tool not in tool_shift_map:
            raise KeyError(
                f"plan.tool_shift_coefficients missing entry for tool {tool!r}; "
                f"available tools: {sorted(tool_shift_map)}."
            )
        synth_ctx["tool_shift_coefficients"] = tool_shift_map[tool]
        synth_ctx["total_scale"] = float(row.scale_total)
        spec = _synthesize_single_region_row(
            mat_name,
            reg_name,
            e_grid,
            reg_name in active_regions[mat_name],
            synth_ctx,
            plan.unit_noise_draws[idx],
        )
        intensities[idx] = spec
        energies[idx] = e_grid

    return RaggedSpectralData(
        intensities=tuple(intensities),
        energies=tuple(energies),
        df_meta=plan.df_meta.copy(deep=True),
    ).validate()


def _build_common_target_energy_grid(
    energies: tuple[np.ndarray, ...],
    indices: np.ndarray,
    n_points: int,
    delta_e_ev: float | None,
    recipe_name: str,
    region_name: str,
) -> np.ndarray:
    """Build canonical overlap energy grid [max(starts), min(ends)] for group."""
    e_start_common = max(float(energies[int(idx)][0]) for idx in indices)
    e_end_common = min(float(energies[int(idx)][-1]) for idx in indices)
    if (
        not (np.isfinite(e_start_common) and np.isfinite(e_end_common))
        or e_start_common >= e_end_common
    ):
        raise ValueError(
            f"Empty or inverted overlap energy range "
            f"[{e_start_common}, {e_end_common}] for recipe={recipe_name!r}, "
            f"region={region_name!r}."
        )
    if delta_e_ev is not None:
        step = float(delta_e_ev)
        n_target = compute_delta_e_point_count(
            e_start_common, e_end_common, step, recipe_name, region_name
        )
        grid = e_start_common + np.arange(n_target, dtype=np.float64) * step
    else:
        grid = np.linspace(
            e_start_common, e_end_common, n_points, dtype=np.float64
        )
    grid.flags.writeable = False
    return grid


def _spline_interpolate_single_spectrum(
    e_raw: np.ndarray,
    i_raw: np.ndarray,
    e_target: np.ndarray,
) -> np.ndarray:
    """Resample one 1D spectrum onto e_target via not-a-knot cubic spline."""
    if np.array_equal(e_raw, e_target):
        return i_raw.copy()
    scale = max(
        1.0,
        float(e_target[-1] - e_target[0]),
        abs(float(e_raw[0])),
        abs(float(e_raw[-1])),
    )
    tol = 2e-9 * scale
    if e_target[0] < e_raw[0] - tol or e_target[-1] > e_raw[-1] + tol:
        raise ValueError(
            f"Target energy grid [{e_target[0]}, {e_target[-1]}] exceeds raw "
            f"spectrum bounds [{e_raw[0]}, {e_raw[-1]}]; extrapolation is "
            "forbidden."
        )
    e_eval = np.clip(e_target, e_raw[0], e_raw[-1])
    spline = CubicSpline(e_raw, i_raw, bc_type="not-a-knot", extrapolate=False)
    return np.clip(np.asarray(spline(e_eval), dtype=np.float64), 0.0, None)


def _resolve_interpolation_grid_params(
    config: Mapping[str, Any] | None,
) -> tuple[int, float | None]:
    """Validate and extract (n_points, delta_e_ev) using schema defaults."""
    cfg = config if config is not None else {}
    default_n_pts = int(DataGenerationConfig.model_fields["n_points"].default)
    n_pts_raw = cfg.get("n_points", default_n_pts)
    if (
        isinstance(n_pts_raw, bool)
        or not isinstance(n_pts_raw, (int, np.integer))
        or int(n_pts_raw) <= 1
    ):
        raise ValueError(
            f"n_points must be an integer > 1, got {n_pts_raw!r}."
        )
    delta_default = DataGenerationConfig.model_fields["delta_e_ev"].default
    delta_raw = cfg.get("delta_e_ev", delta_default)
    if delta_raw is None:
        return int(n_pts_raw), None
    if (
        isinstance(delta_raw, bool)
        or not isinstance(delta_raw, (int, float, np.number))
        or not np.isfinite(float(delta_raw))
        or float(delta_raw) <= 0.0
    ):
        raise ValueError(
            f"delta_e_ev must be a positive finite float or None, got {delta_raw!r}."
        )
    return int(n_pts_raw), float(delta_raw)


def interpolate_ragged_spectra_to_common_grids(
    ragged: RaggedSpectralData,
    config: Mapping[str, Any] | None = None,
) -> RaggedSpectralData:
    """Align ragged spectra per (recipe, region) via spline interpolation."""
    ragged.validate()
    if "recipe" not in ragged.df_meta.columns:
        raise ValueError(
            "interpolate_ragged_spectra_to_common_grids requires 'recipe' "
            "column in ragged.df_meta."
        )
    n_points, delta_e_ev = _resolve_interpolation_grid_params(config)

    df_out = ragged.df_meta.copy(deep=True)
    n_rows = len(df_out)
    out_intensities: list[np.ndarray] = [np.empty(0)] * n_rows
    out_energies: list[np.ndarray] = [np.empty(0)] * n_rows
    new_n_pts_by_idx = np.empty(n_rows, dtype=np.int64)

    for (rcp_raw, reg_raw), grp in df_out.groupby(["recipe", "region"], sort=False):
        rcp_name, reg_name = str(rcp_raw), str(reg_raw)
        indices = grp["spectrum_index"].to_numpy(dtype=np.int64)
        e_target = _build_common_target_energy_grid(
            ragged.energies, indices, n_points, delta_e_ev, rcp_name, reg_name
        )
        target_len = int(len(e_target))
        for idx in indices.tolist():
            out_intensities[idx] = _spline_interpolate_single_spectrum(
                ragged.energies[idx], ragged.intensities[idx], e_target
            )
            out_energies[idx] = e_target.copy()
            new_n_pts_by_idx[idx] = target_len

    spec_idx_col = df_out["spectrum_index"].to_numpy(dtype=np.int64)
    df_out["n_points"] = new_n_pts_by_idx[spec_idx_col]
    return RaggedSpectralData(
        intensities=tuple(out_intensities),
        energies=tuple(out_energies),
        df_meta=df_out,
    ).validate()


def pad_ragged_spectra_to_bundle(
    ragged: RaggedSpectralData,
) -> SpectralDataBundle:
    """Right-pad ragged 1D spectra and energies with NaN into a 2D bundle."""
    ragged.validate()
    n_rows = len(ragged.df_meta)
    max_n_points = max((len(e) for e in ragged.energies), default=0)
    ary_intensity = np.full((n_rows, max_n_points), np.nan, dtype=np.float64)
    ary_energy = np.full((n_rows, max_n_points), np.nan, dtype=np.float64)
    for idx in range(n_rows):
        n_pt = len(ragged.energies[idx])
        ary_intensity[idx, :n_pt] = ragged.intensities[idx]
        ary_energy[idx, :n_pt] = ragged.energies[idx]
    return SpectralDataBundle(
        ary_intensity,
        ary_energy,
        ragged.df_meta.copy(deep=True),
    ).validate()


_PRODUCTION_REQUIRED_COLS: tuple[str, ...] = (
    "spectrum_index",
    "subject",
    "recipe",
    "tool",
    "measurement_id",
    "t7_code",
    "time",
    "die",
    "die_x",
    "die_y",
    "die_z",
    "region",
    "thickness",
    "temperature",
)

_PRODUCTION_STR_COLS: tuple[str, ...] = (
    "subject",
    "recipe",
    "tool",
    "measurement_id",
    "t7_code",
    "region",
)

_PRODUCTION_FLOAT_COLS: tuple[str, ...] = (
    "die_x",
    "die_y",
    "die_z",
    "thickness",
    "temperature",
)


def _validate_production_string_col(df_out: pd.DataFrame, col: str) -> None:
    """Validate non-null, non-blank strings and identifier delimiter rules."""
    series = df_out[col]
    if series.isna().any():
        bad_row = int(np.flatnonzero(series.isna().to_numpy())[0])
        raise ValueError(
            f"Production df_meta['{col}'] contains missing/NaN value at "
            f"row {bad_row}."
        )
    vals = [str(v).strip() for v in series.tolist()]
    for pos, text in enumerate(vals):
        if not text:
            raise ValueError(
                f"Production df_meta['{col}'] contains blank value at row {pos}."
            )
    if col in ("subject", "recipe", "tool"):
        for token in dict.fromkeys(vals):
            _validate_identifier_token(
                token,
                col.capitalize(),
                forbid_underscore=(col == "tool"),
            )


def _validate_production_float_col(df_out: pd.DataFrame, col: str) -> None:
    """Validate required numeric metadata column contains only finite floats."""
    series = df_out[col]
    if series.isna().any():
        bad_row = int(np.flatnonzero(series.isna().to_numpy())[0])
        raise ValueError(
            f"Production df_meta['{col}'] contains missing/NaN value at "
            f"row {bad_row}."
        )
    raw_list = series.tolist()
    for pos, val in enumerate(raw_list):
        if isinstance(val, bool) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"Production df_meta['{col}'] must be a real number, got "
                f"{val!r} at row {pos}."
            )
        if not np.isfinite(float(val)):
            raise ValueError(
                f"Production df_meta['{col}'] contains non-finite value "
                f"{val!r} at row {pos}."
            )


def _validate_production_meta(
    df_out: pd.DataFrame,
    subjects: Mapping[str, Any] | None,
) -> np.ndarray:
    """Validate production metadata columns, values, time, and subjects."""
    missing = [c for c in _PRODUCTION_REQUIRED_COLS if c not in df_out.columns]
    if missing:
        raise ValueError(
            f"Production df_meta missing required columns: {missing}."
        )
    for col in _PRODUCTION_STR_COLS:
        _validate_production_string_col(df_out, col)
    for col in _PRODUCTION_FLOAT_COLS:
        _validate_production_float_col(df_out, col)
    _validate_strict_int_array(df_out["die"], "die")
    if df_out["time"].isna().any():
        bad_row = int(np.flatnonzero(df_out["time"].isna().to_numpy())[0])
        raise ValueError(
            f"Production df_meta['time'] contains NaN at row {bad_row}."
        )
    df_out["time"] = pd.to_datetime(df_out["time"])

    for subj in dict.fromkeys(str(s).strip() for s in df_out["subject"].tolist()):
        if subjects is not None and subj in subjects:
            continue
        get_subject_elements(subj)

    idx_vals = _validate_strict_int_array(
        df_out["spectrum_index"], "spectrum_index"
    )
    if len(np.unique(idx_vals)) != len(df_out) or (
        len(idx_vals) > 0
        and ((idx_vals < 0).any() or (idx_vals >= len(df_out)).any())
    ):
        raise ValueError(
            "Production df_meta['spectrum_index'] must be a unique permutation "
            f"covering [0, {len(df_out)})."
        )
    return idx_vals


def _extract_ragged_spectrum_tuples(
    intensities: Sequence[np.ndarray],
    energies: Sequence[np.ndarray],
    n_rows: int,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], np.ndarray]:
    """Validate and freeze raw 1D intensity and energy array sequences."""
    if isinstance(intensities, (str, bytes)) or isinstance(energies, (str, bytes)):
        raise TypeError(
            "intensities and energies must be sequences of 1D NumPy arrays."
        )
    if len(intensities) != n_rows or len(energies) != n_rows:
        raise ValueError(
            f"Sequence length mismatch: intensities={len(intensities)}, "
            f"energies={len(energies)}, df_meta rows={n_rows}."
        )
    out_i: list[np.ndarray] = []
    out_e: list[np.ndarray] = []
    lengths = np.empty(n_rows, dtype=np.int64)
    for pos in range(n_rows):
        raw_i = np.asarray(intensities[pos])
        raw_e = np.asarray(energies[pos])
        if raw_i.dtype.kind not in ("i", "u", "f") or raw_e.dtype.kind not in (
            "i",
            "u",
            "f",
        ):
            raise ValueError(
                f"Spectrum {pos} arrays must have real numeric dtype, got "
                f"intensity={raw_i.dtype}, energy={raw_e.dtype}."
            )
        arr_i = np.array(raw_i, dtype=np.float64, copy=True)
        arr_e = np.array(raw_e, dtype=np.float64, copy=True)
        if arr_i.ndim != 1 or arr_e.ndim != 1 or len(arr_i) != len(arr_e):
            raise ValueError(
                f"Spectrum {pos} must have matching 1D intensity and energy "
                f"arrays, got shapes {arr_i.shape} and {arr_e.shape}."
            )
        if len(arr_e) < 2:
            raise ValueError(
                f"Spectrum {pos} must have >= 2 points, got {len(arr_e)}."
            )
        arr_i.flags.writeable = False
        arr_e.flags.writeable = False
        out_i.append(arr_i)
        out_e.append(arr_e)
        lengths[pos] = len(arr_e)
    return tuple(out_i), tuple(out_e), lengths


def _assign_and_check_recipe_region_n_points(
    df_out: pd.DataFrame,
    derived_lengths: np.ndarray,
    idx_vals: np.ndarray,
) -> None:
    """Populate n_points and enforce uniform raw counts per (recipe, region)."""
    row_lengths = derived_lengths[idx_vals]
    if "n_points" in df_out.columns:
        existing = _validate_strict_int_array(df_out["n_points"], "n_points")
        for pos, (exp_len, got_len) in enumerate(
            zip(row_lengths.tolist(), existing.tolist(), strict=True)
        ):
            if got_len != exp_len:
                raise ValueError(
                    f"Production df_meta['n_points']={got_len!r} at row {pos} "
                    f"does not match energy array length {exp_len}."
                )
    df_out["n_points"] = row_lengths.astype(np.int64)
    for (rcp_val, reg_val), grp in df_out.groupby(
        ["recipe", "region"], sort=False
    ):
        uniq_pts = sorted(int(v) for v in grp["n_points"].unique())
        if len(uniq_pts) != 1:
            raise ValueError(
                f"Inconsistent raw n_points for recipe={rcp_val!r}, "
                f"region={reg_val!r}: got {uniq_pts}. Every scan within the "
                "same (recipe, region) must share the same raw grid count."
            )


def ingest_raw_ragged_spectra(
    intensities: Sequence[np.ndarray],
    energies: Sequence[np.ndarray],
    df_meta: pd.DataFrame,
    *,
    subjects: Mapping[str, Any] | None = None,
) -> RaggedSpectralData:
    """Validate raw production ragged spectra and return Stage 1 hand-off."""
    if df_meta.empty:
        raise ValueError(
            "Production df_meta must be non-empty for raw ingestion."
        )
    df_out = df_meta.copy(deep=True)
    idx_vals = _validate_production_meta(df_out, subjects)
    frozen_i, frozen_e, derived_lengths = _extract_ragged_spectrum_tuples(
        intensities, energies, len(df_out)
    )
    _assign_and_check_recipe_region_n_points(df_out, derived_lengths, idx_vals)
    return RaggedSpectralData(
        intensities=frozen_i,
        energies=frozen_e,
        df_meta=df_out,
    ).validate()


def generate_pseudo_measurements(
    config: Mapping[str, Any] | None = None,
) -> SpectralDataBundle:
    """Generate multi-subject, recipe-driven synthetic XPS spectra.

    Executes the 4-step Stage 1 pipeline:
    1. Build session/wafer metadata and per-(recipe, region) raw point counts.
    2. Perturb binding-energy boundaries and synthesize ragged 1D raw spectra.
    3. Resample onto canonical overlap energy grids via cubic spline.
    4. Right-pad ragged 1D arrays with NaN into a 2D SpectralDataBundle.

    Parameters
    ----------
    config : Mapping[str, Any] | None, optional
        Configuration mapping. If None, default settings from
        `get_default_measurement_config()` are used.

    Returns
    -------
    SpectralDataBundle
        Validated bundle of (ary_intensity, ary_energy, df_meta).
    """
    plan = build_pseudo_measurement_metadata(config)
    fluctuated = synthesize_fluctuated_raw_spectra(plan, config)
    interpolated = interpolate_ragged_spectra_to_common_grids(fluctuated, config)
    return pad_ragged_spectra_to_bundle(interpolated)


