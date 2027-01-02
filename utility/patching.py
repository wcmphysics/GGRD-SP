"""Spectral patching and sliding window geometric transformations.

Provides sequence slicing, window-to-point calculations, and overlap
reconstruction utilities independent of neural network models.
"""

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from schemas.bundle import SpectralDataBundle
from schemas.contracts import SlidingWindowPlotData


def _resolve_step_points(
    cfg: dict[str, Any],
    delta_e: float,
    pts_key: str,
    ev_spec: tuple[str, float],
) -> int:
    """Resolve a step or window size in data points from points or eV."""
    pts_val = cfg.get(pts_key)
    if pts_val is not None:
        points = int(pts_val)
        if points <= 0:
            raise ValueError(f"{pts_key} must be strictly positive, got {points}.")
        return points

    ev_key, default_ev = ev_spec
    ev_val = float(cfg.get(ev_key, default_ev))
    if ev_val <= 0.0:
        raise ValueError(f"{ev_key} must be strictly positive, got {ev_val}.")
    return int(round(ev_val / delta_e))


def calculate_window_points(
    energy: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Calculate window size and stride in data points from binding energy grid.

    Parameters
    ----------
    energy : np.ndarray
        1D array of binding energies for the spectral region.
    config : dict[str, Any] | None, optional
        Configuration dictionary:
        - 'window_size_ev' (float): Window width in eV (default 6.0).
        - 'sliding_stride_ev' (float): Sliding stride in eV (default 2.0).
        - 'window_size' (int | None): Explicit window size in points.
        - 'stride' (int | None): Explicit stride in points.
        - 'force_odd_window' (bool): Ensure window size is odd (default True).

    Returns
    -------
    tuple[int, int]
        (window_size, stride)

    Raises
    ------
    ValueError
        If energy length < 3 or spacing delta_e <= 0.
    """
    cfg = config or {}
    n_total = len(energy)
    if n_total < 3:
        raise ValueError(f"Energy array length must be >= 3, got {n_total}")

    delta_e = float(np.mean(np.abs(np.diff(energy))))
    if delta_e <= 0.0:
        raise ValueError("Energy spacing delta_e must be strictly positive.")

    window_size = _resolve_step_points(cfg, delta_e, "window_size", ("window_size_ev", 6.0))
    force_odd = bool(cfg.get("force_odd_window", True))
    window_size = min(n_total, window_size)
    if force_odd and window_size % 2 == 0:
        window_size = window_size - 1 if window_size == n_total else window_size + 1
    window_size = max(3, window_size)

    stride = _resolve_step_points(cfg, delta_e, "stride", ("sliding_stride_ev", 2.0))
    stride = max(1, min(window_size, stride))

    return window_size, stride


def compute_right_anchored_window_starts(
    seq_len: int,
    window_size: int,
    stride: int,
) -> list[int]:
    """Return right-anchored window start indices covering [0, seq_len)."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if window_size > seq_len:
        raise ValueError(f"window_size ({window_size}) cannot exceed spectrum length ({seq_len})")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if stride > window_size:
        raise ValueError(
            f"stride ({stride}) cannot exceed window_size ({window_size}) as it creates reconstruction gaps."
        )
    start_indices = list(range(0, seq_len - window_size + 1, stride))
    last_possible = seq_len - window_size
    if start_indices and start_indices[-1] < last_possible:
        start_indices.append(last_possible)
    return start_indices


def extract_sliding_windows(
    spectrum: np.ndarray,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, list[int]]:
    """Slice a 1D regional spectrum into overlapping window patches.

    Extracts valid sub-sequences [start : start + window_size] directly from
    the unpadded spectrum. Anchors the final window to the right edge
    (N - window_size) if not aligned by stride, guaranteeing complete 100%
    spectral coverage using only real physical measurements without artificial
    boundary padding.

    Parameters
    ----------
    spectrum : np.ndarray
        1D array of spectral intensities of length N (squeezed/raveled if 2D).
    window_size : int
        Number of points in each window (W).
    stride : int
        Step size in points between consecutive window starts (S).

    Returns
    -------
    tuple[np.ndarray, list[int]]
        - windows: 2D array of shape (N_windows, window_size).
        - start_indices: List of starting indices in the spectrum.

    Raises
    ------
    ValueError
        If window_size < 1, window_size > len(spectrum), stride < 1, or
        stride > window_size.
    """
    spectrum_1d = np.asarray(spectrum).ravel()
    n_points = len(spectrum_1d)
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if window_size > n_points:
        raise ValueError(f"window_size ({window_size}) cannot exceed spectrum length ({n_points})")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if stride > window_size:
        raise ValueError(
            f"stride ({stride}) cannot exceed window_size ({window_size}) as it creates reconstruction gaps."
        )

    start_indices = list(range(0, n_points - window_size + 1, stride))

    # Ensure the rightmost edge of the spectrum is fully covered
    last_possible = n_points - window_size
    if start_indices and start_indices[-1] < last_possible:
        start_indices.append(last_possible)

    windows_list = [spectrum_1d[j : j + window_size] for j in start_indices]
    windows = np.vstack(windows_list).astype(np.float32)

    return windows, start_indices


def resolve_window_weight_mode(cfg: dict[str, Any] | None) -> str:
    """Return patch blend mode from config, defaulting None to 'uniform'."""
    raw = (cfg or {}).get("window_weight_mode")
    if raw is None:
        return "uniform"
    return str(raw).lower()


def resolve_sw_context_halo(cfg: Mapping[str, Any] | None, default: bool = True) -> bool:
    """Return validated boolean use_sliding_window_context_halo flag."""
    raw = (cfg or {}).get("use_sliding_window_context_halo")
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise ValueError(f"use_sliding_window_context_halo must be a boolean or None, got {raw!r}.")
    return raw


def compute_window_overlap_counts(
    seq_len: int,
    start_indices: Sequence[int],
    window_size: int,
) -> np.ndarray:
    """Return float32 overlap coverage counts (>= 1) per spectrum index."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
    if window_size < 1 or window_size > seq_len:
        raise ValueError(f"window_size must be in [1, {seq_len}], got {window_size}.")
    counts = np.zeros(seq_len, dtype=np.float32)
    max_start = seq_len - window_size
    for start in start_indices:
        if start < 0 or start > max_start:
            raise ValueError(
                f"Window start {start} out of valid range [0, {max_start}] "
                f"(seq_len={seq_len}, window_size={window_size})."
            )
        counts[start : start + window_size] += 1.0
    if np.any(counts <= 0.0):
        missing = int(np.argmax(counts <= 0.0))
        raise ValueError(
            f"Sliding windows leave uncovered index {missing} in length {seq_len} (window_size={window_size})."
        )
    return counts


def extract_halo_windows_1d(
    arr_1d: np.ndarray,
    start_indices: Sequence[int],
    window_size: int,
    halo: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 1D halo-extended windows with edge-clamped fill and true bounds.

    Target window [s, s + window_size) sits at [halo, halo + window_size)
    inside each buffer of length window_size + 2 * halo. Returned true boundary
    indices (b_left, b_right) locate original endpoints 0 and N - 1 in buffer.
    """
    if halo < 0:
        raise ValueError(f"halo must be >= 0, got {halo}.")
    src = np.asarray(arr_1d, dtype=np.float32).ravel()
    seq_len = int(src.shape[0])
    if seq_len < 1:
        raise ValueError("Cannot extract halo windows from an empty array.")
    starts = np.asarray(list(start_indices), dtype=np.int64)
    offsets = np.arange(-halo, window_size + halo, dtype=np.int64)
    indices = np.clip(starts[:, None] + offsets[None, :], 0, seq_len - 1)
    windows = src[indices].astype(np.float32, copy=False)
    b_left = (halo - starts).astype(np.int64)
    b_right = (halo + (seq_len - 1) - starts).astype(np.int64)
    return windows, b_left, b_right


def build_patch_blend_weights(
    window_size: int,
    mode: str = "uniform",
) -> np.ndarray:
    """Build strictly positive 1D overlap-add blending weights for patches."""
    if isinstance(window_size, bool) or window_size < 1:
        raise ValueError(f"window_size must be a positive integer, got {window_size!r}.")
    norm_mode = str(mode).lower()
    if norm_mode == "uniform":
        return np.ones(window_size, dtype=np.float32)
    if norm_mode == "hann":
        k = np.arange(1, window_size + 1, dtype=np.float64)
        return (np.sin(np.pi * k / float(window_size + 1)) ** 2).astype(np.float32)
    raise ValueError(f"window_weight_mode must be 'uniform' or 'hann', got {mode!r}.")


def reconstruct_from_patches(
    patches: np.ndarray | torch.Tensor,
    start_indices: list[int],
    original_length: int,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Reconstruct a 1D spectrum by averaging overlapping predicted patches.

    Bundles optional parameters into config dictionary adhering to project
    interface rules.

    Parameters
    ----------
    patches : np.ndarray | torch.Tensor
        2D array of predicted window patches of shape (N_windows, window_size).
    start_indices : list[int]
        Starting index of each window in the spectrum sequence.
    original_length : int
        Length of the target spectrum (N).
    config : dict[str, Any] | None, optional
        Configuration dictionary containing:
        - 'window_size' (int | None): Window width in points.
        - 'clamp_non_negative' (bool): Whether to clamp final reconstructed
          spectrum to non-negative (default False).

    Returns
    -------
    np.ndarray
        Reconstructed 1D spectrum of length original_length.
    """
    cfg = dict(config or {})

    if isinstance(patches, torch.Tensor):
        patches_np = patches.detach().cpu().numpy()
    else:
        patches_np = np.asarray(patches)
    patches_np = np.atleast_2d(patches_np)

    raw_w = cfg.get("window_size")
    w_size = int(patches_np.shape[1] if raw_w is None else raw_w)
    if w_size != patches_np.shape[1]:
        raise ValueError(f"window_size ({w_size}) does not match patch width ({patches_np.shape[1]}).")
    clamp_non_negative = bool(cfg.get("clamp_non_negative", False))
    weight_mode = resolve_window_weight_mode(cfg)
    weights = build_patch_blend_weights(w_size, mode=weight_mode)

    accum = np.zeros(original_length, dtype=np.float32)
    counts = np.zeros(original_length, dtype=np.float32)

    for patch, j in zip(patches_np, start_indices, strict=True):
        if j < 0 or j + w_size > original_length:
            raise ValueError(
                f"Patch start_index {j} out of bounds for original_length={original_length} "
                f"and window_size={w_size}; expected 0 <= start_index <= {original_length - w_size}."
            )
        accum[j : j + w_size] += patch * weights
        counts[j : j + w_size] += weights

    if original_length > 0 and np.any(counts <= 0.0):
        missing = np.where(counts <= 0.0)[0]
        warnings.warn(
            f"Patch reconstruction left {len(missing)} uncovered points in spectrum (e.g. index {missing[0]}).",
            stacklevel=2,
        )

    reconstructed = accum / np.where(counts > 0.0, counts, 1.0)
    if clamp_non_negative:
        reconstructed = np.clip(reconstructed, 0.0, None)

    return reconstructed


def _build_sliding_window_config(dataset_config: dict[str, Any], region: str) -> dict[str, Any]:
    """Extract window/stride settings for one region from dataset config."""
    sw_cfg: dict[str, Any] = {"region": region}
    if dataset_config.get("unified_model"):
        if "unified_window_size_ev" in dataset_config:
            sw_cfg["window_size_ev"] = dataset_config["unified_window_size_ev"]
        if "unified_window_stride_ev" in dataset_config:
            sw_cfg["sliding_stride_ev"] = dataset_config["unified_window_stride_ev"]
        return sw_cfg
    reg_cfg = (dataset_config.get("region_configs") or {}).get(region) or {}
    for key in ("window_size_ev", "sliding_stride_ev"):
        if key in reg_cfg:
            sw_cfg[key] = reg_cfg[key]
        elif key in dataset_config:
            sw_cfg[key] = dataset_config[key]
    return sw_cfg


def compute_sliding_window_plot_data(
    spectrum: np.ndarray,
    energy: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> SlidingWindowPlotData:
    """Precompute sliding-window slice geometry for a 1D spectrum."""
    # Validate spectrum/energy arrays and resolve window width and stride.
    cfg = config or {}
    s1d = np.asarray(spectrum).ravel()
    if len(s1d) == 0:
        raise ValueError("Cannot compute sliding window slices for an empty spectrum.")
    if energy is None:
        missing = [k for k in ("window_size", "stride") if cfg.get(k) is None]
        if missing:
            raise KeyError(
                f"Missing required key(s) {missing} when energy is None in compute_sliding_window_plot_data."
            )
        w_size = cfg["window_size"]
        s_step = cfg["stride"]
        e1d: np.ndarray | None = None
        x_vals = np.arange(len(s1d))
        x_label = "Data Point Index"
    else:
        e1d = np.asarray(energy).ravel()
        if len(e1d) != len(s1d):
            raise ValueError(f"Length mismatch: spectrum has {len(s1d)} points but energy has {len(e1d)} points.")
        w_size, s_step = calculate_window_points(e1d, config=cfg)
        x_vals = e1d
        x_label = "Binding Energy (eV)"
    # Extract patch windows and detect right-edge anchoring.
    windows, starts = extract_sliding_windows(s1d, window_size=w_size, stride=s_step)
    has_anch = ((len(s1d) - w_size) % s_step != 0) and len(windows) > 1 and starts[-1] == len(s1d) - w_size
    return SlidingWindowPlotData(
        spectrum=s1d,
        energy=e1d,
        x_values=x_vals,
        x_label=x_label,
        window_size=w_size,
        stride=s_step,
        windows=windows,
        starts=tuple(starts),
        has_anchored_right=has_anch,
        region=cfg.get("region"),
    )


def compute_sliding_window_plot_data_for_bundle(
    data: SpectralDataBundle,
    dataset_config: dict[str, Any],
    *,
    source_tool: str,
    region: str,
) -> SlidingWindowPlotData | None:
    """Precompute sliding-window slice payload for one region/tool row."""
    if not isinstance(data, SpectralDataBundle):
        raise TypeError(
            f"compute_sliding_window_plot_data_for_bundle requires a SpectralDataBundle, got {type(data).__name__}."
        )
    df_meta = data.df_meta
    ex_row = df_meta[(df_meta["region"] == region) & (df_meta["tool"] == source_tool)]
    if ex_row.empty:
        return None
    spec_idx = int(ex_row.iloc[0]["spectrum_index"])
    sw_cfg = _build_sliding_window_config(dataset_config, region)
    intensity, energy = data.valid_row(spec_idx)
    return compute_sliding_window_plot_data(
        intensity,
        energy,
        config=sw_cfg,
    )
