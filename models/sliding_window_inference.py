"""Sliding-window patch slicing, batched inference, and reconstruction."""

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from models.film import (
    resolve_model_energy_bound_scales,
    scale_energy_bounds_tensor,
)
from models.halo import (
    HaloBounds,
    extract_batched_halo_patches,
    resolve_effective_halo_radius,
)
from models.layers import (
    forward_spectral_model,
    model_encodes_energy,
    resolve_model_device,
)
from utility.patching import (
    build_patch_blend_weights,
    compute_right_anchored_window_starts,
    extract_halo_windows_1d,
    extract_sliding_windows,
    reconstruct_from_patches,
    resolve_sw_context_halo,
    resolve_window_weight_mode,
)


def resolve_window_and_stride(cfg: dict[str, Any], seq_len: int | None = None) -> tuple[int, int]:
    """Validate and return (window_size, stride) for sliding-window ops."""
    w_size = int(cfg.get("window_size", 15))
    s_step = int(cfg.get("stride", max(1, w_size // 2)))
    if w_size < 1:
        raise ValueError(f"window_size must be >= 1, got {w_size}")
    if s_step < 1:
        raise ValueError(f"stride must be >= 1, got {s_step}")
    if s_step > w_size:
        raise ValueError(f"stride ({s_step}) cannot exceed window_size ({w_size}) as it creates reconstruction gaps.")
    if seq_len is not None and w_size > seq_len:
        raise ValueError(f"window_size ({w_size}) cannot exceed spectrum length ({seq_len})")
    return w_size, s_step


def _slice_energy_windows(
    energy: np.ndarray | torch.Tensor | None,
    spectrum_len: int,
    w_size: int,
    s_step: int,
    halo: int = 0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate 1D energy grid and slice matching (optional halo) windows."""
    if energy is None:
        return None, None
    energy_np = energy.cpu().numpy().ravel() if isinstance(energy, torch.Tensor) else np.asarray(energy).ravel()
    if len(energy_np) != spectrum_len:
        raise ValueError(f"Length mismatch: spectrum has {spectrum_len} points but energy has {len(energy_np)} points.")
    if halo > 0:
        starts = _right_anchored_starts(spectrum_len, w_size, s_step)
        energy_windows, _, _ = extract_halo_windows_1d(energy_np, starts, w_size, halo)
    else:
        energy_windows, _ = extract_sliding_windows(energy_np, window_size=w_size, stride=s_step)
    return energy_np, energy_windows


def _attach_patch_energy_bounds(
    b_cond: dict[str, torch.Tensor] | None,
    model: nn.Module,
    energy_np: np.ndarray | None,
    batch_starts: list[int],
    w_size: int,
    device: torch.device,
) -> None:
    """Populate scaled patch and regional energy bounds on repeated cond."""
    if b_cond is None or not model_encodes_energy(model):
        return
    if energy_np is None:
        raise ValueError(
            "Energy-conditioned sliding-window inference requires an explicit "
            "energy array (energy=None is not allowed)."
        )
    last_idx = len(energy_np) - 1
    bounds = [[float(energy_np[s]), float(energy_np[min(s + w_size - 1, last_idx)])] for s in batch_starts]
    reg_bounds = [[float(energy_np[0]), float(energy_np[-1])]] * len(batch_starts)
    e_scale, span_scale = resolve_model_energy_bound_scales(model)
    b_cond["energy_bounds"] = scale_energy_bounds_tensor(
        torch.tensor(bounds, dtype=torch.float32, device=device),
        e_scale,
        span_scale,
    )
    b_cond["region_energy_bounds"] = scale_energy_bounds_tensor(
        torch.tensor(reg_bounds, dtype=torch.float32, device=device),
        e_scale,
        span_scale,
    )


def _repeat_cond(c_dict: dict[str, torch.Tensor] | None, n: int) -> dict[str, torch.Tensor] | None:
    """Repeat per-spectrum FiLM condition tensors along the batch axis."""
    if not c_dict:
        return None
    return {k: (v.repeat(n, *([1] * (v.dim() - 1))) if isinstance(v, torch.Tensor) else v) for k, v in c_dict.items()}


def predict_sliding_window_spectrum(
    model: nn.Module,
    spectrum: np.ndarray,
    config: dict[str, Any] | None = None,
    cond: dict[str, torch.Tensor] | None = None,
    energy: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Transform a full 1D spectrum using a trained sliding-window model."""
    cfg = config or {}
    # Slice spectrum and optional energy grid into right-anchored windows.
    spectrum_1d = np.asarray(spectrum).ravel()
    w_size, s_step = resolve_window_and_stride(cfg, seq_len=len(spectrum_1d))
    clamp_non_negative = bool(cfg.get("clamp_non_negative", True))
    device = resolve_model_device(model, cfg)
    bs = int(cfg.get("batch_size", 64))
    halo = resolve_effective_halo_radius(model, resolve_sw_context_halo(cfg))
    b_left_t: torch.Tensor | None = None
    b_right_t: torch.Tensor | None = None
    if halo > 0:
        start_indices = compute_right_anchored_window_starts(len(spectrum_1d), w_size, s_step)
        windows, b_left_np, b_right_np = extract_halo_windows_1d(spectrum_1d, start_indices, w_size, halo)
        b_left_t = torch.as_tensor(b_left_np, dtype=torch.long, device=device)
        b_right_t = torch.as_tensor(b_right_np, dtype=torch.long, device=device)
    else:
        windows, start_indices = extract_sliding_windows(spectrum_1d, window_size=w_size, stride=s_step)
    energy_np, energy_windows = _slice_energy_windows(energy, len(spectrum_1d), w_size, s_step, halo=halo)

    # Evaluate window batches with optional FiLM bounds and energy coordinates.
    model.eval()
    with torch.no_grad():
        patches = []
        for i in range(0, len(windows), bs):
            b_wins = torch.as_tensor(windows[i : i + bs], dtype=torch.float32, device=device).unsqueeze(1)
            b_cond = _repeat_cond(cond, len(b_wins)) if cond is not None else None
            _attach_patch_energy_bounds(
                b_cond,
                model,
                energy_np,
                start_indices[i : i + bs],
                w_size,
                device,
            )
            b_energy = (
                torch.as_tensor(
                    energy_windows[i : i + bs],
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(1)
                if energy_windows is not None
                else None
            )
            b_halo: HaloBounds | None = (
                (b_left_t[i : i + bs], b_right_t[i : i + bs])
                if b_left_t is not None and b_right_t is not None
                else None
            )
            out = forward_spectral_model(model, b_wins, cond=b_cond, energy=b_energy, halo_bounds=b_halo)
            patches.append(out.squeeze(1).cpu().numpy())

    recon = reconstruct_from_patches(
        np.vstack(patches),
        start_indices,
        len(spectrum_1d),
        {
            "window_size": w_size,
            "window_weight_mode": resolve_window_weight_mode(cfg),
        },
    )
    return np.clip(recon, 0.0, None) if clamp_non_negative else recon


def _accumulate_overlapping_patches(
    preds: torch.Tensor,
    start_indices: list[int],
    seq_len: int,
    window_size: int,
    device: torch.device,
    clamp_non_negative: bool,
    window_weight_mode: str = "uniform",
) -> torch.Tensor:
    """Accumulate overlapping window predictions with uniform or Hann weights."""
    n_samples = preds.shape[0]
    accum = torch.zeros(n_samples, 1, seq_len, device=device, dtype=preds.dtype)
    counts = torch.zeros(1, 1, seq_len, device=device, dtype=preds.dtype)
    weights = torch.as_tensor(
        build_patch_blend_weights(window_size, mode=window_weight_mode),
        device=device,
        dtype=preds.dtype,
    ).view(1, 1, window_size)

    for k, s in enumerate(start_indices):
        accum[:, :, s : s + window_size] += preds[:, k, :, :] * weights
        counts[:, :, s : s + window_size] += weights

    recon = accum / counts.clamp(min=1e-12)
    return torch.clamp(recon, min=0.0) if clamp_non_negative else recon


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
        raise ValueError(f"Expected energy tensor of shape {expected_shape}, got {tuple(e_t.shape)}.")
    return e_t.to(device=device, dtype=dtype)


def _slice_energy_patches(
    e_dev: torch.Tensor | None,
    model: nn.Module,
    start_indices: list[int],
    window_size: int,
    halo: int = 0,
) -> torch.Tensor | None:
    """Slice preformatted energy tensor into flattened (optional halo) patches."""
    if e_dev is None or not getattr(model, "accepts_energy", False):
        return None
    if halo > 0:
        flat_e, _ = extract_batched_halo_patches(e_dev, start_indices, window_size, halo)
        return flat_e
    e_patches = torch.stack([e_dev[:, :, s : s + window_size] for s in start_indices], dim=1)
    return e_patches.view(-1, 1, window_size)


def _expand_cond_for_patches(
    model: nn.Module,
    cond: dict[str, torch.Tensor] | None,
    e_dev: torch.Tensor | None,
    start_indices: list[int],
    w_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    """Repeat per-spectrum FiLM tensors and attach patch energy bounds."""
    if cond is None:
        return None
    n_windows = len(start_indices)
    flat_cond: dict[str, torch.Tensor] = {
        k: (v.to(device=device).repeat_interleave(n_windows, dim=0) if isinstance(v, torch.Tensor) else v)
        for k, v in cond.items()
    }
    if not model_encodes_energy(model):
        return flat_cond
    if e_dev is None:
        raise ValueError(
            "Energy-conditioned batched sliding-window inference requires an "
            "explicit energy tensor (energy=None is not allowed)."
        )
    e_scale, span_scale = resolve_model_energy_bound_scales(model)
    last_idx = e_dev.shape[-1] - 1
    end_indices = [min(s + w_size - 1, last_idx) for s in start_indices]
    patch_bounds = torch.stack([e_dev[:, 0, start_indices], e_dev[:, 0, end_indices]], dim=-1).reshape(-1, 2)
    reg_bounds = torch.stack([e_dev[:, 0, 0], e_dev[:, 0, -1]], dim=-1).repeat_interleave(n_windows, dim=0)
    flat_cond["energy_bounds"] = scale_energy_bounds_tensor(patch_bounds, e_scale, span_scale)
    flat_cond["region_energy_bounds"] = scale_energy_bounds_tensor(reg_bounds, e_scale, span_scale)
    return flat_cond


def _predict_patch_batches(
    model: nn.Module,
    flat_patches: torch.Tensor,
    flat_e_patches: torch.Tensor | None,
    batch_size: int,
    flat_cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
    flat_halo_bounds: HaloBounds | None = None,
) -> torch.Tensor:
    """Evaluate flattened sliding-window patches in mini-batches."""

    def _call_batch(start: int, end: int) -> torch.Tensor:
        eb = flat_e_patches[start:end] if flat_e_patches is not None else None
        hb: HaloBounds | None = (
            (flat_halo_bounds[0][start:end], flat_halo_bounds[1][start:end]) if flat_halo_bounds is not None else None
        )
        if isinstance(flat_cond, torch.Tensor):
            bc: dict[str, torch.Tensor] | torch.Tensor | None = flat_cond[start:end]
        elif flat_cond is not None:
            bc = {k: (v[start:end] if isinstance(v, torch.Tensor) else v) for k, v in flat_cond.items()}
        else:
            bc = None
        return forward_spectral_model(model, flat_patches[start:end], cond=bc, energy=eb, halo_bounds=hb)

    if flat_patches.shape[0] <= batch_size:
        return _call_batch(0, flat_patches.shape[0])
    return torch.cat(
        [_call_batch(i, i + batch_size) for i in range(0, flat_patches.shape[0], batch_size)],
        dim=0,
    )


def _can_use_single_pass_sw_halo(
    model: nn.Module,
    halo: int,
) -> bool:
    """Return True when SW-halo inference equals one exact full-spectrum pass."""
    return (
        halo > 0
        and bool(getattr(model, "is_shift_equivariant_halo", False))
        and not model_encodes_energy(model)
        and not getattr(model, "requires_energy", False)
    )


def prepare_sw_precomputed_patches(
    model: nn.Module,
    x: torch.Tensor,
    config: dict[str, Any] | None = None,
    *,
    energy: torch.Tensor | np.ndarray | None = None,
    cond: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Pre-slice static sliding-window patches and pack expanded FiLM cond."""
    cfg = config or {}
    w_size, s_step = resolve_window_and_stride(cfg, seq_len=None)
    x_tensor, n_samples, seq_len = _validate_batched_sw_input(x, w_size)
    device = resolve_model_device(model, cfg)
    model_dtype = next((p.dtype for p in model.parameters()), torch.float32)
    x_dev = x_tensor.to(device=device, dtype=model_dtype)
    halo = resolve_effective_halo_radius(model, resolve_sw_context_halo(cfg))
    raw_energy = energy if energy is not None else cfg.get("energy")
    if _can_use_single_pass_sw_halo(model, halo):
        film_gen = getattr(model, "film_gen", None)
        packed_cond: dict[str, torch.Tensor] | torch.Tensor | None = (
            film_gen.pack_condition(cond)
            if cond is not None and film_gen is not None and getattr(model, "shortcut_film_gen", None) is None
            else cond
        )
        return {
            "single_pass_full": True,
            "x_full": x_dev,
            "cond_full": packed_cond,
            "n_samples": n_samples,
            "seq_len": seq_len,
            "device": device,
        }

    start_indices = _right_anchored_starts(seq_len, w_size, s_step)
    flat_halo_bounds: HaloBounds | None = None
    if halo > 0:
        flat_patches, flat_halo_bounds = extract_batched_halo_patches(x_dev, start_indices, w_size, halo)
    else:
        patches = torch.stack([x_dev[:, :, s : s + w_size] for s in start_indices], dim=1)
        flat_patches = patches.view(-1, 1, w_size)
    e_dev = _resolve_batched_energy(model, raw_energy, (n_samples, 1, seq_len), device, model_dtype)
    flat_e_patches = _slice_energy_patches(e_dev, model, start_indices, w_size, halo=halo)
    raw_flat_cond = _expand_cond_for_patches(model, cond, e_dev, start_indices, w_size, device)
    film_gen = getattr(model, "film_gen", None)
    flat_cond: dict[str, torch.Tensor] | torch.Tensor | None = (
        film_gen.pack_condition(raw_flat_cond)
        if raw_flat_cond is not None and film_gen is not None and getattr(model, "shortcut_film_gen", None) is None
        else raw_flat_cond
    )
    return {
        "n_samples": n_samples,
        "seq_len": seq_len,
        "window_size": w_size,
        "start_indices": start_indices,
        "device": device,
        "flat_patches": flat_patches,
        "flat_e_patches": flat_e_patches,
        "flat_cond": flat_cond,
        "flat_halo_bounds": flat_halo_bounds,
    }


def predict_sw_from_precomputed(
    model: nn.Module,
    precomputed: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Run sliding-window inference directly on precomputed patch tensors."""
    cfg = config or {}
    clamp_non_negative = bool(cfg.get("clamp_non_negative", True))
    if precomputed.get("single_pass_full"):
        model.eval()
        with torch.inference_mode():
            out_full = forward_spectral_model(model, precomputed["x_full"], cond=precomputed["cond_full"])
            return torch.clamp(out_full, min=0.0) if clamp_non_negative else out_full
    batch_size = int(cfg.get("batch_size", 256))
    model.eval()
    with torch.inference_mode():
        flat_preds = _predict_patch_batches(
            model,
            precomputed["flat_patches"],
            precomputed["flat_e_patches"],
            batch_size,
            flat_cond=precomputed["flat_cond"],
            flat_halo_bounds=precomputed.get("flat_halo_bounds"),
        )
    start_indices = precomputed["start_indices"]
    w_size = precomputed["window_size"]
    preds = flat_preds.view(precomputed["n_samples"], len(start_indices), 1, w_size)
    return _accumulate_overlapping_patches(
        preds,
        start_indices,
        precomputed["seq_len"],
        w_size,
        precomputed["device"],
        clamp_non_negative,
        window_weight_mode=resolve_window_weight_mode(cfg),
    )


def _right_anchored_starts(seq_len: int, w_size: int, s_step: int) -> list[int]:
    """Build right-edge-anchored window start indices for 100% coverage."""
    return compute_right_anchored_window_starts(seq_len, w_size, s_step)


def _validate_batched_sw_input(x: torch.Tensor, w_size: int) -> tuple[torch.Tensor, int, int]:
    """Validate (N, 1, L) or (N, L) tensor and window bound."""
    x_tensor = x.unsqueeze(1) if x.dim() == 2 else x
    if x_tensor.dim() != 3 or x_tensor.shape[1] != 1:
        raise ValueError(f"Expected input tensor of shape (N, 1, L) or (N, L), got {tuple(x.shape)}")
    n_samples, _, seq_len = x_tensor.shape
    if w_size > seq_len:
        raise ValueError(f"window_size ({w_size}) cannot exceed spectrum length ({seq_len})")
    return x_tensor, n_samples, seq_len


def _resolve_batched_energy(
    model: nn.Module,
    raw_energy: Any,
    expected_shape: tuple[int, int, int],
    device: torch.device,
    model_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Format batched energy tensor and fail early if energy is required."""
    e_dev = _format_energy_tensor(raw_energy, expected_shape, device, model_dtype)
    if e_dev is None and model_encodes_energy(model):
        raise ValueError(
            "Energy-conditioned batched sliding-window inference requires an "
            "explicit energy tensor (energy=None is not allowed)."
        )
    return e_dev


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
    x_tensor, n_samples, seq_len = _validate_batched_sw_input(x, w_size)

    device = resolve_model_device(model, cfg)
    model_dtype = next((p.dtype for p in model.parameters()), torch.float32)
    x_dev = x_tensor.to(device=device, dtype=model_dtype)
    if n_samples == 0:
        return x_dev

    # Fast exact 1-pass full-spectrum shortcut for shift-equivariant halo models.
    halo = resolve_effective_halo_radius(model, resolve_sw_context_halo(cfg))
    raw_energy = energy if energy is not None else cfg.get("energy")
    if _can_use_single_pass_sw_halo(model, halo):
        model.eval()
        with torch.inference_mode():
            out_full = forward_spectral_model(model, x_dev, cond=cond)
            return torch.clamp(out_full, min=0.0) if clamp_non_negative else out_full

    # Extract patches, expand FiLM cond, evaluate in mini-batches, and average.
    start_indices = _right_anchored_starts(seq_len, w_size, s_step)
    flat_halo_bounds: HaloBounds | None = None
    if halo > 0:
        flat_patches, flat_halo_bounds = extract_batched_halo_patches(x_dev, start_indices, w_size, halo)
    else:
        patches = torch.stack([x_dev[:, :, s : s + w_size] for s in start_indices], dim=1)
        flat_patches = patches.view(-1, 1, w_size)
    e_dev = _resolve_batched_energy(model, raw_energy, (n_samples, 1, seq_len), device, model_dtype)
    flat_e_patches = _slice_energy_patches(e_dev, model, start_indices, w_size, halo=halo)
    flat_cond = _expand_cond_for_patches(model, cond, e_dev, start_indices, w_size, device)

    model.eval()
    with torch.inference_mode():
        flat_preds = _predict_patch_batches(
            model,
            flat_patches,
            flat_e_patches,
            batch_size,
            flat_cond=flat_cond,
            flat_halo_bounds=flat_halo_bounds,
        )

    preds = flat_preds.view(n_samples, len(start_indices), 1, w_size)
    return _accumulate_overlapping_patches(
        preds,
        start_indices,
        seq_len,
        w_size,
        device,
        clamp_non_negative,
        window_weight_mode=resolve_window_weight_mode(cfg),
    )


def predict_sliding_window_spectra(
    model: nn.Module,
    spectra: np.ndarray | torch.Tensor,
    config: dict[str, Any] | None = None,
    energy: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Predict and reconstruct multiple full spectra in vectorized batches."""
    arr = torch.as_tensor(spectra, dtype=torch.float32)
    if arr.dim() == 1:
        arr = arr.unsqueeze(0).unsqueeze(0)
    elif arr.dim() == 2:
        arr = arr.unsqueeze(1)
    recon = predict_sliding_window_tensor(model, arr, config=config, energy=energy)
    return recon.squeeze(1).detach().cpu().numpy()
