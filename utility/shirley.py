"""Shirley background subtraction and spectral endpoint determination.

This module provides specialized algorithms for XPS Shirley background
subtraction, including boundary endpoint determination strategies
(minima, edge, direct), mirror reflection padding for baseline averaging,
and iterative Shirley convergence routines.
"""

import warnings
from typing import Any

import numpy as np

from utility.flux_and_intensity import trapezoid_integral

__all__ = [
    "determine_shirley_endpoints",
    "calculate_shirley_background",
    "calculate_shirley_backgrounds_batch",
]


def _calculate_endpoint_intensity(
    intensity: np.ndarray,
    energy: np.ndarray,
    idx: int,
    average_width_ev: float | None = 1.0,
) -> float:
    """Calculate boundary intensity averaged over a mirror-padded eV window.

    If the averaging window extends outside available spectral data, reflection
    padding without edge repetition (matching CNN ReflectionPad1d / np.pad
    mode='reflect') is used.

    Parameters
    ----------
    intensity : np.ndarray
        Measured intensity array.
    energy : np.ndarray
        Binding energy array (ascending order).
    idx : int
        Index of the endpoint (0 <= idx < len(intensity)).
    average_width_ev : float | None, optional
        Averaging window width in eV. If None or <= 0.0, raw intensity at idx
        is returned. Default is 1.0 eV.

    Returns
    -------
    float
        Averaged intensity value.
    """
    if average_width_ev is None or average_width_ev <= 0.0 or len(intensity) < 2:
        return float(intensity[idx])

    half_w = float(average_width_ev) / 2.0
    de = float(np.mean(np.abs(np.diff(energy))))
    if de <= 0.0:
        return float(intensity[idx])

    n_half = max(1, int(round(half_w / de)))
    pad_len = min(n_half, len(intensity) - 1)
    if pad_len < 1:
        return float(intensity[idx])

    padded_i = np.pad(intensity, pad_len, mode="reflect")
    e_left = energy[0] - np.arange(pad_len, 0, -1) * de
    e_right = energy[-1] + np.arange(1, pad_len + 1) * de
    padded_e = np.concatenate([e_left, energy, e_right])

    target_e = float(energy[idx])
    mask = (padded_e >= target_e - half_w - 1e-9) & (
        padded_e <= target_e + half_w + 1e-9
    )
    if not np.any(mask):
        return float(intensity[idx])
    return float(np.mean(padded_i[mask]))


def _find_minima_endpoints(
    intensity: np.ndarray,
    energy: np.ndarray,
    smooth_search: bool = False,
    region: str = "",
) -> tuple[int, int]:
    """Determine low and high BE endpoints via directional minima search.

    Procedure:
    1. Locate maximum intensity index in the regional spectrum.
    2. Search in the high BE direction for the lowest intensity -> E2 index.
    3. Search in the low BE direction for the lowest intensity -> E1 index.
    If E1 >= E2:
        Fallback to full spectrum bounds [0, n_pts - 1] with a warning.

    Parameters
    ----------
    intensity : np.ndarray
        Intensity array.
    energy : np.ndarray
        Binding energy array (ascending order).
    smooth_search : bool, optional
        Whether to apply a 3-point moving average filter before minima search.
    region : str, optional
        Region identifier for warning messages.

    Returns
    -------
    tuple[int, int]
        (idx_1, idx_2) where idx_1 < idx_2.
    """
    del energy
    n_pts = len(intensity)
    if n_pts < 2:
        return 0, max(0, n_pts - 1)

    if smooth_search and n_pts >= 3:
        kernel = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        padded = np.pad(intensity, 1, mode="edge")
        i_search = np.convolve(padded, kernel, mode="valid")
    else:
        i_search = intensity

    # Flat spectrum edge case
    if np.max(i_search) == np.min(i_search):
        return 0, n_pts - 1

    idx_max = int(np.argmax(i_search))
    idx_1 = int(np.argmin(i_search[: idx_max + 1]))
    idx_2 = idx_max + int(np.argmin(i_search[idx_max:]))

    if idx_1 >= idx_2:
        region_label = f" for '{region}'" if region else ""
        warnings.warn(
            f"Degenerate minima{region_label} endpoints detected "
            f"(idx_1={idx_1} >= idx_2={idx_2}). "
            f"Falling back to full spectrum bounds [0, {n_pts - 1}].",
            stacklevel=2,
        )
        return 0, n_pts - 1

    return idx_1, idx_2


def _extract_direct_endpoint_pair(
    cfg: dict[str, Any],
    region_cfg: dict[str, Any],
    region: str,
    strategy: str,
) -> tuple[float, float]:
    """Extract and validate finite (e_start, e_end) direct endpoints."""
    direct_pts = region_cfg.get(
        "energy_endpoints", cfg.get("energy_endpoints")
    )
    if isinstance(direct_pts, dict):
        direct_pts = direct_pts.get(region)

    if direct_pts is None:
        raise ValueError(
            f"Strategy '{strategy}' specified for region '{region}', but no "
            "endpoint coordinates ('energy_endpoints': (e_start, e_end)) "
            "were provided in config."
        )
    if not isinstance(direct_pts, (tuple, list)) or len(direct_pts) != 2:
        raise ValueError(
            f"Invalid energy_endpoints format for region '{region}': expected "
            f"tuple or list of 2 numbers (e_start, e_end), got {direct_pts}"
        )

    p1, p2 = float(direct_pts[0]), float(direct_pts[1])
    if not (np.isfinite(p1) and np.isfinite(p2)):
        raise ValueError(
            f"Invalid non-finite energy_endpoints coordinates for region "
            f"'{region}': got ({p1}, {p2})"
        )
    return p1, p2


def _resolve_direct_endpoints(
    energy: np.ndarray,
    cfg: dict[str, Any],
    region_cfg: dict[str, Any],
    strategy: str,
) -> tuple[int, int]:
    """Resolve and validate direct energy endpoints to index bounds."""
    region = str(cfg.get("region", ""))
    p1, p2 = _extract_direct_endpoint_pair(cfg, region_cfg, region, strategy)

    # Validate overlap with spectral energy span and warn on clamping.
    e_min = float(min(energy[0], energy[-1]))
    e_max = float(max(energy[0], energy[-1]))
    if max(p1, p2) <= e_min or min(p1, p2) >= e_max:
        raise ValueError(
            f"Direct energy_endpoints ({p1}, {p2}) lie entirely outside "
            f"spectral energy range [{e_min:.2f}, {e_max:.2f}] for region "
            f"'{region}'."
        )
    if p1 < e_min or p1 > e_max or p2 < e_min or p2 > e_max:
        warnings.warn(
            f"Direct energy_endpoints ({p1}, {p2}) for region '{region}' "
            f"extend beyond spectral energy range [{e_min:.2f}, {e_max:.2f}]; "
            "out-of-bounds endpoint(s) will be clamped to boundary.",
            UserWarning,
            stacklevel=3,
        )

    idx_a = int(np.argmin(np.abs(energy - p1)))
    idx_b = int(np.argmin(np.abs(energy - p2)))
    idx_1, idx_2 = min(idx_a, idx_b), max(idx_a, idx_b)
    if idx_1 >= idx_2:
        raise ValueError(
            f"Direct energy_endpoints ({p1}, {p2}) resolve to degenerate "
            f"index range [idx_1={idx_1}, idx_2={idx_2}] on energy span "
            f"[{energy[0]:.2f}, {energy[-1]:.2f}] for region '{region}'. "
            "Endpoints must map to distinct spectral indices."
        )
    return idx_1, idx_2


def _resolve_region_endpoint_options(
    cfg: dict[str, Any], region: str
) -> tuple[dict[str, Any], Any, Any, bool]:
    """Resolve per-region Shirley endpoint strategy, width, and smoothing."""
    per_region_map = cfg.get("region_endpoint_config") or {}
    region_cfg = (
        per_region_map.get(region, {})
        if isinstance(per_region_map, dict)
        else {}
    )
    strategy = region_cfg.get(
        "strategy",
        cfg.get("strategy", cfg.get("default_endpoint_strategy", "minima")),
    )
    if "average_width_ev" in region_cfg:
        avg_ev = region_cfg["average_width_ev"]
    elif "average_width_ev" in cfg:
        avg_ev = cfg["average_width_ev"]
    else:
        avg_ev = cfg.get("default_endpoint_average_ev", 1.0)
    smooth_search = bool(
        region_cfg.get("smooth_search", cfg.get("smooth_search", False))
    )
    return region_cfg, strategy, avg_ev, smooth_search


def determine_shirley_endpoints(
    intensity: np.ndarray,
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[int, int, float, float]:
    """Determine endpoint indices and baseline intensities for Shirley baseline.

    Supports three strategies:
    1. 'minima': Directional minima search on both sides of peak maximum.
    2. 'edge': Boundary points of the spectral region [0, N-1].
    3. 'direct': Directly user-specified start and end points in eV.

    All strategies support optional boundary intensity averaging over an energy
    window centered at each endpoint with mirror reflection padding.

    Parameters
    ----------
    intensity : np.ndarray
        Measured intensity array.
    energy : np.ndarray
        Binding energy array (ascending order).
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'region' (str): Name of spectral region (e.g. 'Ti2p', 'Al2p').
        - 'strategy' (str): Strategy ('minima', 'edge', or 'direct').
        - 'energy_endpoints' (tuple[float, float] | None): Energy
          coordinates (e_start, e_end) for the 'direct' strategy.
        - 'average_width_ev' (float | None): Window width in eV
          for intensity averaging (default 1.0 eV).
        - 'smooth_search' (bool): Smooth curve before minima search.
        - 'region_endpoint_config' (dict[str, dict[str, Any]] | None):
          Per-region overrides.

    Returns
    -------
    tuple[int, int, float, float]
        (idx_1, idx_2, i_1, i_2) where:
        - idx_1, idx_2: Start and end indices (idx_1 < idx_2).
        - i_1, i_2: Baseline intensities at idx_1 and idx_2 after averaging.
    """
    cfg = dict(config or {})
    region = str(cfg.get("region", ""))
    n_pts = len(intensity)
    if n_pts < 2:
        val = float(intensity[0]) if n_pts == 1 else 0.0
        return 0, max(0, n_pts - 1), val, val

    # Resolve per-region endpoint strategy and averaging width options.
    region_cfg, strategy, avg_ev, smooth_search = (
        _resolve_region_endpoint_options(cfg, region)
    )

    # Locate endpoint indices via strategy and average boundary intensities.
    norm_strategy = str(strategy).lower().strip()
    if norm_strategy == "minima":
        idx_1, idx_2 = _find_minima_endpoints(
            intensity, energy, smooth_search=smooth_search, region=region
        )
    elif norm_strategy == "edge":
        idx_1, idx_2 = 0, n_pts - 1
    elif norm_strategy == "direct":
        idx_1, idx_2 = _resolve_direct_endpoints(
            energy, cfg, region_cfg, str(strategy)
        )
    else:
        raise ValueError(
            f"Unknown endpoint strategy '{strategy}' for region '{region}'. "
            "Supported strategies are: 'minima', 'edge', 'direct'."
        )

    i_1 = _calculate_endpoint_intensity(
        intensity, energy, idx_1, average_width_ev=avg_ev
    )
    i_2 = _calculate_endpoint_intensity(
        intensity, energy, idx_2, average_width_ev=avg_ev
    )
    return idx_1, idx_2, i_1, i_2


def _solve_shirley_subwindow(
    e_sub: np.ndarray,
    i_sub: np.ndarray,
    i_1: float,
    i_2: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, float]:
    """Iteratively solve Shirley background and subtracted area in [E1, E2]."""
    e_span = float(e_sub[-1] - e_sub[0])
    if e_span == 0.0 or len(e_sub) < 2:
        return i_sub.copy(), 0.0

    # Scale tol relative to subwindow amplitude for strict 1-homogeneity.
    effective_tol = tol * max(float(np.max(np.abs(i_sub))), 1e-12)
    b_sub = i_1 + (i_2 - i_1) * (e_sub - e_sub[0]) / e_span
    dx = np.diff(e_sub)
    max_change = 0.0
    converged = False
    for _ in range(max_iter):
        peak = np.maximum(0.0, i_sub - b_sub)
        trap_steps = 0.5 * (peak[:-1] + peak[1:]) * dx
        cum_area = np.concatenate(([0.0], np.cumsum(trap_steps)))
        total_peak_area = float(cum_area[-1])
        if total_peak_area <= 0.0:
            converged = True
            break
        b_new = i_1 + (i_2 - i_1) * (cum_area / total_peak_area)
        max_change = float(np.max(np.abs(b_new - b_sub)))
        b_sub = b_new
        if max_change < effective_tol:
            converged = True
            break

    if not converged:
        warnings.warn(
            f"Shirley background failed to converge within {max_iter} "
            f"iterations (max_change={max_change:.3e} >= "
            f"effective_tol={effective_tol:.3e}).",
            UserWarning,
            stacklevel=3,
        )

    # Physical safeguard: background cannot exceed measured intensity.
    b_sub = np.minimum(b_sub, i_sub)
    area = float(trapezoid_integral(np.maximum(0.0, i_sub - b_sub), e_sub))
    return b_sub, area


def _compute_batch_endpoint_intensities(
    i_mat: np.ndarray,
    e_mat: np.ndarray,
    idx_vec: np.ndarray,
    average_width_ev: float | None,
) -> np.ndarray:
    """Compute mirror-padded averaged boundary intensities for 2D rows."""
    n_rows, n_pts = i_mat.shape
    row_ids = np.arange(n_rows)
    if average_width_ev is None or average_width_ev <= 0.0 or n_pts < 2:
        return i_mat[row_ids, idx_vec].astype(np.float64, copy=False)

    half_w = float(average_width_ev) / 2.0
    de = np.mean(np.abs(np.diff(e_mat, axis=1)), axis=1)
    out = i_mat[row_ids, idx_vec].astype(np.float64, copy=True)
    valid_de = de > 0.0
    if not np.any(valid_de):
        return out

    # Process rows grouped by identical reflection pad_len in 2D.
    n_half = np.maximum(1, np.rint(half_w / np.where(valid_de, de, 1.0)).astype(int))
    pad_lens = np.where(valid_de, np.minimum(n_half, n_pts - 1), 0)
    for pad_len in np.unique(pad_lens):
        if pad_len < 1:
            continue
        sel = np.flatnonzero(pad_lens == pad_len)
        i_sel = i_mat[sel]
        e_sel = e_mat[sel]
        de_sel = de[sel, None]
        padded_i = np.pad(i_sel, ((0, 0), (pad_len, pad_len)), mode="reflect")
        left_steps = np.arange(pad_len, 0, -1, dtype=np.float64)[None, :]
        right_steps = np.arange(1, pad_len + 1, dtype=np.float64)[None, :]
        e_left = e_sel[:, :1] - left_steps * de_sel
        e_right = e_sel[:, -1:] + right_steps * de_sel
        padded_e = np.concatenate([e_left, e_sel, e_right], axis=1)
        target_e = e_sel[np.arange(len(sel)), idx_vec[sel]][:, None]
        mask = (padded_e >= target_e - half_w - 1e-9) & (
            padded_e <= target_e + half_w + 1e-9
        )
        counts = np.sum(mask, axis=1)
        sums = np.sum(np.where(mask, padded_i, 0.0), axis=1)
        has_pts = counts > 0
        out[sel[has_pts]] = sums[has_pts] / counts[has_pts]
    return out


def _compute_batch_endpoints(
    i_mat: np.ndarray,
    e_mat: np.ndarray,
    cfg: dict[str, Any],
    region: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve vectorized Shirley endpoints and intensities for a 2D batch."""
    n_rows, n_pts = i_mat.shape
    region_cfg, strategy, avg_ev, smooth_search = (
        _resolve_region_endpoint_options(cfg, region)
    )
    norm_strategy = str(strategy).lower().strip()
    if norm_strategy == "edge":
        idx_1 = np.zeros(n_rows, dtype=np.int64)
        idx_2 = np.full(n_rows, n_pts - 1, dtype=np.int64)
    elif norm_strategy == "minima":
        idx_1, idx_2 = _find_batch_minima_endpoints(
            i_mat, smooth_search=smooth_search, region=region
        )
    elif norm_strategy == "direct":
        r_cfg = dict(cfg, region=region)
        idx_1 = np.empty(n_rows, dtype=np.int64)
        idx_2 = np.empty(n_rows, dtype=np.int64)
        for r_i in range(n_rows):
            a, b = _resolve_direct_endpoints(
                e_mat[r_i], r_cfg, region_cfg, str(strategy)
            )
            idx_1[r_i], idx_2[r_i] = a, b
    else:
        raise ValueError(
            f"Unknown endpoint strategy '{strategy}' for region '{region}'. "
            "Supported strategies are: 'minima', 'edge', 'direct'."
        )
    i_1 = _compute_batch_endpoint_intensities(i_mat, e_mat, idx_1, avg_ev)
    i_2 = _compute_batch_endpoint_intensities(i_mat, e_mat, idx_2, avg_ev)
    return idx_1, idx_2, i_1, i_2


def _find_batch_minima_endpoints(
    i_mat: np.ndarray, *, smooth_search: bool, region: str
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized directional minima search across 2D spectral rows."""
    n_rows, n_pts = i_mat.shape
    if smooth_search and n_pts >= 3:
        padded = np.pad(i_mat, ((0, 0), (1, 1)), mode="edge")
        i_search = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3.0
    else:
        i_search = i_mat

    idx_max = np.argmax(i_search, axis=1)
    cols = np.arange(n_pts)[None, :]
    left_masked = np.where(cols <= idx_max[:, None], i_search, np.inf)
    right_masked = np.where(cols >= idx_max[:, None], i_search, np.inf)
    idx_1 = np.argmin(left_masked, axis=1)
    idx_2 = np.argmin(right_masked, axis=1)

    flat = np.max(i_search, axis=1) == np.min(i_search, axis=1)
    idx_1 = np.where(flat, 0, idx_1)
    idx_2 = np.where(flat, n_pts - 1, idx_2)
    degen = (~flat) & (idx_1 >= idx_2)
    if np.any(degen):
        region_label = f" for '{region}'" if region else ""
        for r_i in np.flatnonzero(degen):
            warnings.warn(
                f"Degenerate minima{region_label} endpoints detected "
                f"(idx_1={int(idx_1[r_i])} >= idx_2={int(idx_2[r_i])}). "
                f"Falling back to full spectrum bounds [0, {n_pts - 1}].",
                stacklevel=2,
            )
        idx_1 = np.where(degen, 0, idx_1)
        idx_2 = np.where(degen, n_pts - 1, idx_2)
    return idx_1.astype(np.int64), idx_2.astype(np.int64)


def _solve_shirley_batch_core(
    i_mat: np.ndarray,
    e_mat: np.ndarray,
    idx_1: np.ndarray,
    idx_2: np.ndarray,
    endpoints_i: tuple[np.ndarray, np.ndarray],
    iter_cfg: tuple[int, float],
) -> np.ndarray:
    """Solve masked 2D Shirley iteration with active-row compaction."""
    i_1, i_2 = endpoints_i
    max_iter, tol = iter_cfg
    n_rows, n_pts = i_mat.shape
    areas = np.zeros(n_rows, dtype=np.float64)
    cols = np.arange(n_pts)[None, :]
    win_mask = (cols >= idx_1[:, None]) & (cols <= idx_2[:, None])
    row_ids = np.arange(n_rows)
    e_start = e_mat[row_ids, idx_1]
    e_end = e_mat[row_ids, idx_2]
    e_span = e_end - e_start
    valid = (e_span != 0.0) & (idx_2 > idx_1)
    if not np.any(valid):
        return areas

    # Initialize linear baseline and precompute masked dx intervals.
    sub_amp = np.max(np.where(win_mask, np.abs(i_mat), 0.0), axis=1)
    eff_tol = tol * np.maximum(sub_amp, 1e-12)
    safe_span = np.where(valid, e_span, 1.0)[:, None]
    delta_i = (i_2 - i_1)[:, None]
    b_cur = np.where(
        win_mask,
        i_1[:, None] + delta_i * (e_mat - e_start[:, None]) / safe_span,
        i_mat,
    )
    dx = np.diff(e_mat, axis=1)
    step_mask = win_mask[:, :-1] & win_mask[:, 1:]

    # Compact active rows after each iteration until all rows converge.
    active = np.flatnonzero(valid)
    max_change = np.zeros(n_rows, dtype=np.float64)
    for _ in range(max_iter):
        if active.size == 0:
            break
        ia = i_mat[active]
        ba = b_cur[active]
        wm = win_mask[active]
        sm = step_mask[active]
        peak = np.where(wm, np.maximum(0.0, ia - ba), 0.0)
        trap = np.where(sm, 0.5 * (peak[:, :-1] + peak[:, 1:]) * dx[active], 0.0)
        cum = np.concatenate(
            [np.zeros((active.size, 1), dtype=np.float64), np.cumsum(trap, axis=1)],
            axis=1,
        )
        total = cum[:, -1]
        pos = total > 0.0
        if not np.any(pos):
            active = np.empty(0, dtype=np.int64)
            break
        pa = active[pos]
        frac = cum[pos] / total[pos, None]
        b_new = np.where(
            wm[pos], i_1[pa, None] + delta_i[pa] * frac, i_mat[pa]
        )
        chg = np.max(np.abs(b_new - ba[pos]), axis=1)
        b_cur[pa] = b_new
        max_change[pa] = chg
        active = pa[chg >= eff_tol[pa]]

    if active.size > 0:
        for r_i in active:
            warnings.warn(
                f"Shirley background failed to converge within {max_iter} "
                f"iterations (max_change={max_change[r_i]:.3e} >= "
                f"effective_tol={eff_tol[r_i]:.3e}).",
                UserWarning,
                stacklevel=3,
            )

    b_final = np.minimum(b_cur, i_mat)
    peak_final = np.where(win_mask, np.maximum(0.0, i_mat - b_final), 0.0)
    trap_final = np.where(
        step_mask, 0.5 * (peak_final[:, :-1] + peak_final[:, 1:]) * dx, 0.0
    )
    areas[valid] = np.maximum(0.0, np.sum(trap_final[valid], axis=1))
    return areas


def calculate_shirley_backgrounds_batch(
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute Shirley background-subtracted peak areas for a 2D batch.

    Uses scale-invariant relative tolerance matching
    ``calculate_shirley_background`` without retaining 2D background arrays.
    """
    i_arr = np.asarray(ary_intensity, dtype=np.float64)
    e_arr = np.asarray(ary_energy, dtype=np.float64)
    if i_arr.ndim != 2 or e_arr.ndim != 2 or i_arr.shape != e_arr.shape:
        raise ValueError(
            "ary_intensity and ary_energy must be matching 2D arrays, "
            f"got {i_arr.shape} vs {e_arr.shape}."
        )
    if not np.all(np.isfinite(e_arr)) or not np.all(np.isfinite(i_arr)):
        raise ValueError(
            "ary_energy and ary_intensity arrays must contain only finite values."
        )
    n_rows, n_pts = i_arr.shape
    if n_rows == 0 or n_pts < 2:
        return np.zeros(n_rows, dtype=np.float64)

    cfg = config or {}
    max_iter = int(cfg.get("max_iter", 50))
    tol = float(cfg.get("tol", 1e-5))
    region = str(cfg.get("region", ""))

    # Flip any descending-energy rows to ascending order before batch solve.
    desc = e_arr[:, 0] > e_arr[:, -1]
    if np.any(desc):
        e_work = np.where(desc[:, None], e_arr[:, ::-1], e_arr)
        i_work = np.where(desc[:, None], i_arr[:, ::-1], i_arr)
    else:
        e_work, i_work = e_arr, i_arr

    idx_1, idx_2, i_1, i_2 = _compute_batch_endpoints(
        i_work, e_work, cfg, region
    )
    return _solve_shirley_batch_core(
        i_work, e_work, idx_1, idx_2, (i_1, i_2), (max_iter, tol)
    )


def calculate_shirley_background(
    intensity: np.ndarray,
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, float]:
    """Calculate the Shirley background and net integrated area for a spectrum.

    Parameters
    ----------
    intensity : np.ndarray
        1D array of measured intensities.
    energy : np.ndarray
        1D array of binding energies.
    config : dict[str, Any] | None, optional
        Dictionary bundling options:
        - 'region' (str): Name of the spectral region (e.g. 'Ti2p', 'Al2p').
        - 'strategy' (str): 'minima', 'edge', or 'direct' (default 'minima').
        - 'energy_endpoints' (tuple[float, float] | None): Energy endpoints
          for 'direct'.
        - 'average_width_ev' (float | None): Averaging width in eV (def 1.0).
        - 'region_endpoint_config' (dict | None): Per-region overrides.
        - 'max_iter' (int): Maximum Shirley iterations (default 50).
        - 'tol' (float): Convergence threshold (default 1e-5).

    Returns
    -------
    tuple[np.ndarray, float]
        - background: 1D array of the same shape as intensity. Outside active
          [E1, E2], background equals intensity B(E) = I(E).
        - area: Background-subtracted peak area integral(max(0, I - B) dE).

    Raises
    ------
    ValueError
        If energy and intensity arrays have mismatched lengths.
    """
    if len(energy) != len(intensity):
        raise ValueError(
            f"energy and intensity arrays must have matching lengths, "
            f"got {len(energy)} vs {len(intensity)}"
        )
    if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(intensity)):
        raise ValueError("energy and intensity arrays must contain only finite values.")

    cfg = config or {}
    max_iter = int(cfg.get("max_iter", 50))
    tol = float(cfg.get("tol", 1e-5))

    if len(intensity) < 2:
        return intensity.copy(), 0.0

    # Ensure internal calculations operate on ascending energy order
    is_descending = energy[0] > energy[-1]
    e_work = energy[::-1] if is_descending else energy
    i_work = intensity[::-1] if is_descending else intensity

    idx_1, idx_2, i_1, i_2 = determine_shirley_endpoints(
        i_work, e_work, config=cfg
    )
    e_sub = e_work[idx_1 : idx_2 + 1]
    i_sub = i_work[idx_1 : idx_2 + 1]
    b_sub, net_area = _solve_shirley_subwindow(
        e_sub, i_sub, i_1, i_2, max_iter, tol
    )

    # Construct full background array: B(E) = I(E) outside [E1, E2]
    b_work = i_work.copy()
    b_work[idx_1 : idx_2 + 1] = b_sub
    background = b_work[::-1] if is_descending else b_work

    return background, max(0.0, net_area)
