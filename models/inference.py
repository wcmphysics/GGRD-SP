"""Inference and standardized prediction utilities for spectral
transfer.
"""

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.film import build_model_film_condition
from models.layers import forward_spectral_model, resolve_model_device
from utility.patching import extract_sliding_windows, reconstruct_from_patches

_EXTRA_PREDICTION_METRIC_COLS: tuple[str, ...] = (
    "recipe",
    "t7_code",
    "die_x",
    "die_y",
    "thickness",
    "temperature",
    "split_2nd_model",
    "relative_strength",
    "mean_intensity_single_region",
    "mean_intensity_single_die",
    "relative_intensity_single_region",
    "total_flux_single_region",
    "mean_flux_across_regions_single_die",
    "total_flux_single_die",
    "mean_flux_across_dies_single_measurement",
    "total_flux_single_measurement",
    "total_flux_single_die_standardized",
    "time_standardized",
)


def _default_tools() -> tuple[str, str]:
    """Return canonical default (source_tool, target_tool) from GlobalConfig."""
    from utility.config_schema import GlobalConfig

    defaults = GlobalConfig()
    return defaults.source_tool, defaults.target_tool


def resolve_window_and_stride(
    cfg: dict[str, Any], seq_len: int | None = None
) -> tuple[int, int]:
    """Validate and return (window_size, stride) for sliding-window ops."""
    w_size = int(cfg.get("window_size", 15))
    s_step = int(cfg.get("stride", max(1, w_size // 2)))
    if w_size < 1:
        raise ValueError(f"window_size must be >= 1, got {w_size}")
    if s_step < 1:
        raise ValueError(f"stride must be >= 1, got {s_step}")
    if s_step > w_size:
        raise ValueError(
            f"stride ({s_step}) cannot exceed window_size ({w_size}) "
            "as it creates reconstruction gaps."
        )
    if seq_len is not None and w_size > seq_len:
        raise ValueError(
            f"window_size ({w_size}) cannot exceed spectrum length ({seq_len})"
        )
    return w_size, s_step


def _model_encodes_energy(model: nn.Module) -> bool:
    """Return True if either internal or shortcut FiLM encodes energy."""
    return any(
        bool(getattr(gen, "encode_energy", False))
        for gen in (
            getattr(model, "film_gen", None),
            getattr(model, "shortcut_film_gen", None),
        )
        if gen is not None
    )


def _slice_energy_windows(
    energy: np.ndarray | torch.Tensor | None,
    spectrum_len: int,
    w_size: int,
    s_step: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate 1D energy grid and slice matching sliding-window patches."""
    if energy is None:
        return None, None
    energy_np = (
        energy.cpu().numpy().ravel()
        if isinstance(energy, torch.Tensor)
        else np.asarray(energy).ravel()
    )
    if len(energy_np) != spectrum_len:
        raise ValueError(
            f"Length mismatch: spectrum has {spectrum_len} points "
            f"but energy has {len(energy_np)} points."
        )
    energy_windows, _ = extract_sliding_windows(
        energy_np, window_size=w_size, stride=s_step
    )
    return energy_np, energy_windows


def _attach_patch_energy_bounds(
    b_cond: dict[str, torch.Tensor] | None,
    model: nn.Module,
    energy_np: np.ndarray | None,
    batch_starts: list[int],
    w_size: int,
    batch_len: int,
    device: torch.device,
) -> None:
    """Populate scaled patch and regional energy bounds on repeated cond."""
    if b_cond is None or not _model_encodes_energy(model):
        return
    if energy_np is not None:
        last_idx = len(energy_np) - 1
        bounds = [
            [float(energy_np[s]), float(energy_np[min(s + w_size - 1, last_idx)])]
            for s in batch_starts
        ]
        reg_bounds = [[float(energy_np[0]), float(energy_np[-1])]] * batch_len
    else:
        bounds = [[0.0, 0.0]] * batch_len
        reg_bounds = [[0.0, 0.0]] * batch_len

    scale_floor = max(float(getattr(model, "energy_scale_ev", 1000.0)), 1e-6)
    b_cond["energy_bounds"] = (
        torch.tensor(bounds, dtype=torch.float32, device=device) / scale_floor
    )
    b_cond["region_energy_bounds"] = (
        torch.tensor(reg_bounds, dtype=torch.float32, device=device)
        / scale_floor
    )


def _repeat_cond(
    c_dict: dict[str, torch.Tensor] | None, n: int
) -> dict[str, torch.Tensor] | None:
    if not c_dict:
        return None
    return {
        k: (
            v.repeat(n, *([1] * (v.dim() - 1)))
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in c_dict.items()
    }


def predict_sliding_window_spectrum(
    model: nn.Module,
    spectrum: np.ndarray,
    config: dict[str, Any] | None = None,
    cond: dict[str, torch.Tensor] | None = None,
    energy: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Transform a full 1D spectrum using a trained sliding-window model."""
    cfg = config or {}
    w_size = int(cfg.get("window_size", 15))
    s_step = int(cfg.get("stride", max(1, w_size // 2)))
    clamp_non_negative = bool(cfg.get("clamp_non_negative", True))
    device = resolve_model_device(model, cfg)
    bs = int(cfg.get("batch_size", 64))

    # Slice spectrum and optional energy grid into right-anchored windows.
    spectrum_1d = np.asarray(spectrum).ravel()
    windows, start_indices = extract_sliding_windows(
        spectrum_1d, window_size=w_size, stride=s_step
    )
    energy_np, energy_windows = _slice_energy_windows(
        energy, len(spectrum_1d), w_size, s_step
    )

    # Evaluate window batches with optional FiLM bounds and energy coordinates.
    model.eval()
    with torch.no_grad():
        patches = []
        for i in range(0, len(windows), bs):
            b_wins = torch.as_tensor(
                windows[i : i + bs], dtype=torch.float32, device=device
            ).unsqueeze(1)
            b_cond = _repeat_cond(cond, len(b_wins)) if cond is not None else None
            _attach_patch_energy_bounds(
                b_cond,
                model,
                energy_np,
                start_indices[i : i + bs],
                w_size,
                len(b_wins),
                device,
            )
            b_energy = (
                torch.as_tensor(
                    energy_windows[i : i + bs], dtype=torch.float32, device=device
                ).unsqueeze(1)
                if energy_windows is not None
                else None
            )
            out = forward_spectral_model(
                model, b_wins, cond=b_cond, energy=b_energy
            )
            patches.append(out.squeeze(1).cpu().numpy())

    recon = reconstruct_from_patches(
        np.vstack(patches),
        start_indices,
        len(spectrum_1d),
        {"window_size": w_size},
    )
    return np.clip(recon, 0.0, None) if clamp_non_negative else recon


def _accumulate_overlapping_patches(
    preds: torch.Tensor,
    start_indices: list[int],
    seq_len: int,
    window_size: int,
    device: torch.device,
    clamp_non_negative: bool,
) -> torch.Tensor:
    """Accumulate overlapping window predictions and normalize by overlap
    count.
    """
    n_samples = preds.shape[0]
    accum = torch.zeros(
        n_samples, 1, seq_len, device=device, dtype=preds.dtype
    )
    counts = torch.zeros(1, 1, seq_len, device=device, dtype=preds.dtype)

    # Accumulate overlapping patch predictions and track patch counts.
    for k, s in enumerate(start_indices):
        accum[:, :, s : s + window_size] += preds[:, k, :, :]
        counts[:, :, s : s + window_size] += 1.0

    recon = accum / counts.clamp(min=1.0)
    if clamp_non_negative:
        recon = torch.clamp(recon, min=0.0)
    return recon


def _format_energy_tensor(
    energy: torch.Tensor | np.ndarray | None,
    expected_shape: tuple[int, int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Validate and move optional energy tensor to (N, 1, L) on device."""
    if energy is None:
        return None
    e_t = torch.as_tensor(energy, dtype=dtype)
    if e_t.dim() == 1:
        e_t = e_t.unsqueeze(0).unsqueeze(0)
    elif e_t.dim() == 2:
        e_t = e_t.unsqueeze(1)
    if tuple(e_t.shape) != expected_shape:
        raise ValueError(
            f"Expected energy tensor of shape {expected_shape}, "
            f"got {tuple(e_t.shape)}."
        )
    return e_t.to(device=device, dtype=dtype)


def _slice_energy_patches(
    e_dev: torch.Tensor | None,
    model: nn.Module,
    start_indices: list[int],
    window_size: int,
) -> torch.Tensor | None:
    """Slice preformatted energy tensor into flattened patches when used."""
    if e_dev is None or not getattr(model, "accepts_energy", False):
        return None
    e_patches = torch.stack(
        [e_dev[:, :, s : s + window_size] for s in start_indices], dim=1
    )
    return e_patches.view(-1, 1, window_size)


def _expand_cond_for_patches(
    model: nn.Module,
    cond: dict[str, torch.Tensor] | None,
    e_dev: torch.Tensor | None,
    start_indices: list[int],
    w_size: int,
    n_samples: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor] | None:
    """Repeat per-spectrum FiLM tensors and attach patch energy bounds."""
    if cond is None:
        return None
    n_windows = len(start_indices)
    flat_cond: dict[str, torch.Tensor] = {
        k: (
            v.to(device=device).repeat_interleave(n_windows, dim=0)
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in cond.items()
    }
    if not _model_encodes_energy(model):
        return flat_cond
    scale_floor = max(float(getattr(model, "energy_scale_ev", 1000.0)), 1e-6)
    if e_dev is not None:
        last_idx = e_dev.shape[-1] - 1
        end_indices = [min(s + w_size - 1, last_idx) for s in start_indices]
        patch_bounds = torch.stack(
            [e_dev[:, 0, start_indices], e_dev[:, 0, end_indices]], dim=-1
        ).reshape(-1, 2)
        reg_bounds = torch.stack(
            [e_dev[:, 0, 0], e_dev[:, 0, -1]], dim=-1
        ).repeat_interleave(n_windows, dim=0)
        flat_cond["energy_bounds"] = patch_bounds / scale_floor
        flat_cond["region_energy_bounds"] = reg_bounds / scale_floor
    else:
        zeros = torch.zeros(
            (n_samples * n_windows, 2), dtype=dtype, device=device
        )
        flat_cond["energy_bounds"] = zeros
        flat_cond["region_energy_bounds"] = zeros
    return flat_cond


def _predict_patch_batches(
    model: nn.Module,
    flat_patches: torch.Tensor,
    flat_e_patches: torch.Tensor | None,
    batch_size: int,
    flat_cond: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Evaluate flattened sliding-window patches in mini-batches."""
    def _call_batch(start: int, end: int) -> torch.Tensor:
        eb = flat_e_patches[start:end] if flat_e_patches is not None else None
        bc = (
            {
                k: (v[start:end] if isinstance(v, torch.Tensor) else v)
                for k, v in flat_cond.items()
            }
            if flat_cond is not None
            else None
        )
        return forward_spectral_model(
            model, flat_patches[start:end], cond=bc, energy=eb
        )

    if flat_patches.shape[0] <= batch_size:
        return _call_batch(0, flat_patches.shape[0])
    return torch.cat(
        [
            _call_batch(i, i + batch_size)
            for i in range(0, flat_patches.shape[0], batch_size)
        ],
        dim=0,
    )


def _right_anchored_starts(seq_len: int, w_size: int, s_step: int) -> list[int]:
    """Build right-edge-anchored window start indices for 100% coverage."""
    starts = list(range(0, seq_len - w_size + 1, s_step))
    last_possible = seq_len - w_size
    if starts and starts[-1] < last_possible:
        starts.append(last_possible)
    return starts


def predict_sliding_window_tensor(
    model: nn.Module,
    x: torch.Tensor,
    config: dict[str, Any] | None = None,
    energy: torch.Tensor | np.ndarray | None = None,
    cond: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Predict and reconstruct full spectra using vectorized window batches."""
    cfg = config or {}
    clamp_non_negative = bool(cfg.get("clamp_non_negative", True))
    batch_size = int(cfg.get("batch_size", 64))

    # Validate window geometry first, then standardize input to (N, 1, L).
    w_size, s_step = resolve_window_and_stride(cfg, seq_len=None)
    x_tensor = x.unsqueeze(1) if x.dim() == 2 else x
    if x_tensor.dim() != 3 or x_tensor.shape[1] != 1:
        raise ValueError(
            f"Expected input tensor of shape (N, 1, L) or (N, L), "
            f"got {tuple(x.shape)}"
        )
    n_samples, _, seq_len = x_tensor.shape
    if w_size > seq_len:
        raise ValueError(
            f"window_size ({w_size}) cannot exceed spectrum length ({seq_len})"
        )

    device = resolve_model_device(model, cfg)
    model_dtype = next((p.dtype for p in model.parameters()), torch.float32)
    x_dev = x_tensor.to(device=device, dtype=model_dtype)

    # Extract patches, expand FiLM cond, evaluate in mini-batches, and average.
    start_indices = _right_anchored_starts(seq_len, w_size, s_step)
    patches = torch.stack(
        [x_dev[:, :, s : s + w_size] for s in start_indices], dim=1
    )
    raw_energy = energy if energy is not None else cfg.get("energy")
    e_dev = _format_energy_tensor(
        raw_energy, (n_samples, 1, seq_len), device, model_dtype
    )
    flat_e_patches = _slice_energy_patches(e_dev, model, start_indices, w_size)
    flat_cond = _expand_cond_for_patches(
        model, cond, e_dev, start_indices, w_size, n_samples, device, model_dtype
    )

    model.eval()
    with torch.no_grad():
        flat_preds = _predict_patch_batches(
            model,
            patches.view(-1, 1, w_size),
            flat_e_patches,
            batch_size,
            flat_cond=flat_cond,
        )

    preds = flat_preds.view(n_samples, len(start_indices), 1, w_size)
    return _accumulate_overlapping_patches(
        preds, start_indices, seq_len, w_size, device, clamp_non_negative
    )


def predict_sliding_window_spectra(
    model: nn.Module,
    spectra: np.ndarray | torch.Tensor,
    config: dict[str, Any] | None = None,
    energy: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Predict and reconstruct multiple full spectra using vectorized
    PyTorch batches.

    Parameters
    ----------
    model : nn.Module
        Trained patch model.
    spectra : np.ndarray | torch.Tensor
        Array or tensor of spectra of shape (N, L) or (N, 1, L).
    config : dict[str, Any] | None, optional
        Configuration dictionary containing 'window_size', 'stride',
        'clamp_non_negative', 'batch_size', 'device'.
    energy : np.ndarray | torch.Tensor | None, optional
        Optional binding-energy array or tensor matching spectra.

    Returns
    -------
    np.ndarray
        Reconstructed 2D NumPy array of shape (N, L).
    """
    arr = torch.as_tensor(spectra, dtype=torch.float32)
    if arr.dim() == 1:
        arr = arr.unsqueeze(0).unsqueeze(0)
    elif arr.dim() == 2:
        arr = arr.unsqueeze(1)
    recon = predict_sliding_window_tensor(
        model, arr, config=config, energy=energy
    )
    return recon.squeeze(1).detach().cpu().numpy()


def format_predicted_measurement_id(
    source_measurement_id: str, source_tool: str, target_tool: str
) -> str:
    """Format a predicted measurement session ID uniquely and
    deterministically.
    """
    prefix, sep, rest = source_measurement_id.rpartition("-M-")
    if sep:
        seq = rest.removeprefix(f"{source_tool}-")
        return f"{prefix}-P-{source_tool}_{target_tool}-{seq}"
    pair_tag, src_prefix = f"{source_tool}{target_tool}", f"{source_tool}_"
    mat, _, legacy_rest = source_measurement_id.rpartition("_M_")
    if mat:
        return f"{mat}_P_{pair_tag}_{legacy_rest.removeprefix(src_prefix)}"
    return f"P_{pair_tag}_{legacy_rest.removeprefix('M_').removeprefix(src_prefix)}"


def _resolve_predicted_split(
    mid: str, cur_split: Any, session_splits: dict[str, Any] | None
) -> str:
    """Resolve partition label for a predicted measurement row."""
    if not session_splits:
        return str(cur_split) if pd.notna(cur_split) else "unassigned"
    return next(
        (
            s
            for s in ("train", "val", "test")
            if mid in session_splits.get(s, set())
        ),
        "unpaired",
    )


def _build_predicted_meta_record(
    idx: int,
    row: Any,
    source_tool: str,
    target_tool: str,
    n_points: int,
    session_splits: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble one standardized prediction metadata record."""
    # Build core predicted spectrum metadata fields and split assignment.
    mid = str(row.measurement_id)
    rec: dict[str, Any] = {
        "spectrum_index": idx,
        "material": getattr(row, "material", None),
        "tool": target_tool,
        "target_tool": target_tool,
        "measurement_id": format_predicted_measurement_id(
            mid, source_tool, target_tool
        ),
        "die": getattr(row, "die", 0),
        "region": getattr(row, "region", None),
        "n_points": n_points,
        "time": getattr(row, "time", None),
        "source_tool": source_tool,
        "source_measurement_id": mid,
        "source_spectrum_index": int(row.spectrum_index),
        "split": _resolve_predicted_split(
            mid, getattr(row, "split", None), session_splits
        ),
        "is_predicted": True,
    }

    # Propagate optional target references and preprocessing metric columns.
    tgt_m = getattr(row, "target_measurement_id", None)
    if pd.notna(tgt_m):
        rec["target_measurement_id"] = str(tgt_m)
    tgt_s = getattr(row, "target_spectrum_index", None)
    if pd.notna(tgt_s):
        rec["target_spectrum_index"] = int(tgt_s)
    for col in _EXTRA_PREDICTION_METRIC_COLS:
        if hasattr(row, col):
            rec[col] = getattr(row, col)
    return rec


def assemble_prediction_metadata(
    source_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build standardized prediction metadata DataFrame for spectra."""
    cfg = config or {}
    source_tool = str(cfg.get("source_tool", ""))
    target_tool = str(cfg.get("target_tool", ""))
    n_points = int(cfg.get("n_points", 0))
    session_splits = cfg.get("session_splits")
    records = [
        _build_predicted_meta_record(
            idx, r, source_tool, target_tool, n_points, session_splits
        )
        for idx, r in enumerate(source_df.itertuples())
    ]
    return pd.DataFrame(records)


def _is_missing_one_hot(val: Any) -> bool:
    """Return True if a one-hot column entry is None, NA, or scalar NaN."""
    if val is None or val is pd.NA:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    return False


def _prepare_inference_film_records(
    sub_df: pd.DataFrame, target_tool: str, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Populate target_tool and missing target_tool_one_hot on records."""
    tool_map = cfg.get("tool_index_mapping")
    num_tools = len(tool_map) if tool_map else cfg.get("num_tools")
    fallback_vec: list[float] | None = None
    if tool_map and target_tool in tool_map and num_tools:
        fallback_vec = [0.0] * int(num_tools)
        fallback_vec[int(tool_map[target_tool])] = 1.0

    records: list[dict[str, Any]] = []
    for raw_rec in sub_df.to_dict("records"):
        rec = {**raw_rec, "target_tool": target_tool}
        if fallback_vec is not None and _is_missing_one_hot(
            rec.get("target_tool_one_hot")
        ):
            rec["target_tool_one_hot"] = fallback_vec
        records.append(rec)
    return records


def _extract_film_condition(
    m: nn.Module,
    sub_df: pd.DataFrame,
    target_tool: str,
    dev: torch.device,
    cfg: dict[str, Any],
    energy_bounds: torch.Tensor | np.ndarray | None = None,
) -> dict[str, torch.Tensor] | None:
    """Extract unified FiLM condition dictionary for model conditioning."""
    if not getattr(m, "use_film", False):
        return None
    records = _prepare_inference_film_records(sub_df, target_tool, cfg)
    eff_bounds = (
        np.zeros((len(records), 2), dtype=np.float32)
        if energy_bounds is None and _model_encodes_energy(m)
        else energy_bounds
    )
    return build_model_film_condition(
        m,
        records,
        device=dev,
        energy_bounds=eff_bounds,
        num_samples=len(records),
    )


def _filter_source_metadata(
    df_meta: pd.DataFrame,
    source_tool: str,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Filter df_meta for active source tool records in evaluation splits."""
    measurement_ids = cfg.get("measurement_ids")
    mask = df_meta["tool"] == source_tool
    if "split" in df_meta.columns:
        mask = mask & df_meta["split"].isin(["train", "val", "test"])
    if measurement_ids:
        mask = mask & df_meta["measurement_id"].isin(measurement_ids)
    source_df = df_meta[mask].copy()
    if source_df.empty:
        raise ValueError(
            f"No source spectra found for {source_tool=} in train/val/test splits"
        )

    if "region_index" not in source_df.columns and "region" in source_df.columns:
        unique_regs = sorted(source_df["region"].dropna().astype(str).unique())
        reg_map = cfg.get("region_index_mapping") or {
            r: i for i, r in enumerate(unique_regs)
        }
        source_df["region_index"] = source_df["region"].map(reg_map)

    return source_df


def _unpack_sw_model_entry(
    model_entry: Any, cfg: dict[str, Any]
) -> tuple[nn.Module, int, int]:
    """Extract (model, window_size, stride) from tuple/list or bare model."""
    if isinstance(model_entry, (tuple, list)):
        return model_entry[0], int(model_entry[1]), int(model_entry[2])
    w_size = int(cfg.get("window_size", 15))
    s_step = int(cfg.get("stride", max(1, w_size // 2)))
    return model_entry, w_size, s_step


def _predict_sliding_window_region(
    model_entry: Any,
    region_x: np.ndarray,
    orig_indices: np.ndarray,
    group: pd.DataFrame,
    device: torch.device,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Predict target spectra for a region using sliding-window patch models."""
    if len(region_x) == 0:
        n_cols = region_x.shape[1] if region_x.ndim == 2 else 0
        return np.zeros((0, n_cols), dtype=np.float32)

    # Resolve window geometry, device, and fast vectorized non-FiLM path.
    m_obj, w_size, s_step = _unpack_sw_model_entry(model_entry, cfg)
    m_dev = next((p.device for p in m_obj.parameters()), device)
    sw_cfg = {
        "window_size": w_size,
        "stride": s_step,
        "device": m_dev,
        "clamp_non_negative": bool(cfg.get("clamp_non_negative", True)),
        "batch_size": int(cfg.get("batch_size", 64)),
    }
    energy_arr = cfg.get("ary_energy")
    if not getattr(m_obj, "use_film", False):
        region_e = energy_arr[orig_indices] if energy_arr is not None else None
        return predict_sliding_window_spectra(
            m_obj, region_x, config=sw_cfg, energy=region_e
        )

    # Predict per sample with FiLM conditioning and stack rows.
    _, default_tgt = _default_tools()
    target_tool = str(cfg.get("target_tool", default_tgt))
    rows = []
    for i, x_s in enumerate(region_x):
        cur_e = energy_arr[orig_indices[i]] if energy_arr is not None else None
        sample_bounds = (
            np.array([[float(cur_e[0]), float(cur_e[-1])]], dtype=np.float32)
            if cur_e is not None
            else None
        )
        c = _extract_film_condition(
            m_obj,
            group.iloc[i : i + 1],
            target_tool,
            m_dev,
            cfg,
            energy_bounds=sample_bounds,
        )
        rows.append(
            predict_sliding_window_spectrum(
                m_obj, x_s, config=sw_cfg, cond=c, energy=cur_e
            )
        )
    return np.vstack(rows)


def _predict_full_spectrum_region(
    model_entry: nn.Module,
    region_x: np.ndarray,
    orig_indices: np.ndarray,
    group: pd.DataFrame,
    device: torch.device,
    batch_size: int,
    ary_energy: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Predict target spectra for a region without sliding window."""
    if len(region_x) == 0:
        n_cols = region_x.shape[1] if region_x.ndim == 2 else 0
        return np.zeros((0, n_cols), dtype=np.float32)

    # Resolve target tool label for FiLM conditioning across mini-batches.
    config_dict = cfg or {}
    _, default_tgt = _default_tools()
    fallback_tgt = (
        group["target_tool"].iloc[0]
        if "target_tool" in group.columns and not group.empty
        else default_tgt
    )
    target_tool = str(config_dict.get("target_tool", fallback_tgt))

    # Predict regional spectra in mini-batches with energy and FiLM inputs.
    with torch.no_grad():
        preds = []
        for i in range(0, len(region_x), batch_size):
            bx = torch.as_tensor(
                region_x[i : i + batch_size], dtype=torch.float32, device=device
            ).unsqueeze(1)
            batch_e = ary_energy[orig_indices[i : i + batch_size]]
            bounds = np.column_stack([batch_e[:, 0], batch_e[:, -1]])
            cond = _extract_film_condition(
                model_entry,
                group.iloc[i : i + batch_size],
                target_tool,
                device,
                config_dict,
                energy_bounds=bounds,
            )
            be = torch.as_tensor(
                batch_e, dtype=torch.float32, device=device
            ).unsqueeze(1)
            out = forward_spectral_model(model_entry, bx, cond=cond, energy=be)
            preds.append(out.squeeze(1).cpu().numpy())
    return np.vstack(preds)


def _predict_all_regions(
    source_df: pd.DataFrame,
    models_dict: dict[str, Any],
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    device: torch.device,
    batch_size: int,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Predict transformed intensities across all spectral regions."""
    predicted_intensities = np.zeros(
        (len(source_df), ary_intensity.shape[1]), dtype=np.float32
    )

    # Iterate over unique spectral regions and apply corresponding models.
    for region, group in source_df.groupby("region"):
        group_new_indices = np.flatnonzero(
            (source_df["region"] == region).to_numpy()
        )
        orig_indices = group["spectrum_index"].astype(int).to_numpy()

        if region not in models_dict and "all" not in models_dict:
            warnings.warn(
                f"Region '{region}' not in models dictionary; "
                "falling back to identity pass-through."
            )
            predicted_intensities[group_new_indices] = ary_intensity[orig_indices]
            continue
        model_entry = models_dict.get(str(region), models_dict.get("all"))
        region_x = ary_intensity[orig_indices]

        is_sw = bool(cfg.get("use_sliding_window", False)) or isinstance(
            model_entry, (tuple, list)
        )
        if is_sw:
            sw_cfg = {**cfg, "ary_energy": ary_energy}
            predicted_intensities[group_new_indices] = (
                _predict_sliding_window_region(
                    model_entry, region_x, orig_indices, group, device, sw_cfg
                )
            )
        else:
            predicted_intensities[group_new_indices] = (
                _predict_full_spectrum_region(
                    model_entry,
                    region_x,
                    orig_indices,
                    group,
                    device,
                    batch_size,
                    ary_energy,
                    cfg=cfg,
                )
            )
    return predicted_intensities


def _extract_prediction_inputs(
    data: tuple[np.ndarray, np.ndarray, pd.DataFrame] | dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract intensity, energy arrays and metadata dataframe from input
    container.
    """
    if not isinstance(data, (tuple, list, dict)):
        raise TypeError(f"Expected tuple/dict, got {type(data)}")
    if isinstance(data, dict):
        return data["ary_intensity"], data["ary_energy"], data["df_meta"]
    return data[0], data[1], data[2]


def _normalize_prediction_models(
    models: dict[str, nn.Module] | nn.Module | tuple[Any, ...] | list[Any],
    device: torch.device,
) -> dict[str, Any]:
    """Normalize model container into a dictionary and transfer to target
    device.
    """
    models_dict = (
        {"all": models}
        if isinstance(models, (nn.Module, tuple, list))
        else dict(models)
    )
    for m in models_dict.values():
        mod = m[0] if isinstance(m, (tuple, list)) else m
        if isinstance(mod, nn.Module):
            mod.eval().to(device)
    return models_dict


def _assemble_prediction_outputs(
    source_df: pd.DataFrame,
    ary_intensity: np.ndarray,
    ary_energy: np.ndarray,
    source_tool: str,
    target_tool: str,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Assemble prediction energies array and metadata dataframe."""
    pred_energies = np.array(
        ary_energy[source_df["spectrum_index"].astype(int).to_numpy()],
        dtype=np.float32,
    )
    df_meta_pred = assemble_prediction_metadata(
        source_df,
        {
            "source_tool": source_tool,
            "target_tool": target_tool,
            "session_splits": cfg.get("session_splits"),
            "n_points": ary_intensity.shape[1],
        },
    )
    return pred_energies, df_meta_pred


def predict_spectra(
    models: dict[str, nn.Module],
    data: tuple[np.ndarray, np.ndarray, pd.DataFrame] | dict[str, Any],
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Apply trained models to source spectra to predict target spectra."""
    ary_intensity, ary_energy, df_meta = _extract_prediction_inputs(data)
    cfg = dict(config or {})
    default_src, default_tgt = _default_tools()
    source_tool = str(cfg.get("source_tool", default_src))
    target_tool = str(cfg.get("target_tool", default_tgt))
    cfg.setdefault("target_tool", target_tool)
    batch_size = int(cfg.get("batch_size", 64))
    device = resolve_model_device(
        config=cfg, enforce_cpu=True, context_label="Prediction"
    )

    source_df = _filter_source_metadata(df_meta, source_tool, cfg)
    models_dict = _normalize_prediction_models(models, device)
    pred_intensities = _predict_all_regions(
        source_df, models_dict, ary_intensity, ary_energy, device, batch_size, cfg
    )
    if bool(cfg.get("clamp_non_negative", True)):
        pred_intensities = np.clip(pred_intensities, 0.0, None)

    pred_energies, df_meta_pred = _assemble_prediction_outputs(
        source_df, ary_intensity, ary_energy, source_tool, target_tool, cfg
    )
    return pred_intensities, pred_energies, df_meta_pred
