"""Dataset tensor extraction and sliding-window validation evaluation."""

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from models.cost import SpectralLoss
from models.dataset import MultiLengthSpectrumPairDataset, SpectrumPairDataset
from models.epoch_runner import build_batch_film_condition, calculate_batch_loss
from models.film import build_model_film_condition
from models.layers import model_encodes_energy, resolve_model_device
from models.sliding_window_inference import (
    predict_sliding_window_spectrum,
    predict_sliding_window_tensor,
    predict_sw_from_precomputed,
    prepare_sw_precomputed_patches,
    resolve_window_and_stride,
)
from utility.patching import (
    resolve_sw_context_halo,
    resolve_window_weight_mode,
)


def _get_dataset_tensor_attr(
    dataset: Any, attr_name: str
) -> torch.Tensor | None:
    """Retrieve a tensor attribute directly or through nested Subsets."""
    direct = getattr(dataset, attr_name, None)
    if isinstance(direct, torch.Tensor):
        return direct
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        parent_val = _get_dataset_tensor_attr(dataset.dataset, attr_name)
        if isinstance(parent_val, torch.Tensor):
            return parent_val[dataset.indices]
    return None


def _coerce_2d_item_tensor(
    raw_val: Any,
    expected_len: int | None = None,
    *,
    strict_channels: bool = True,
) -> torch.Tensor | None:
    """Normalize a 1D/2D item array/tensor to (1, L) if shape is valid."""
    if raw_val is None:
        return None
    t = torch.as_tensor(raw_val, dtype=torch.float32)
    t = t.unsqueeze(0) if t.dim() == 1 else t
    if t.dim() != 2 or t.shape[0] != 1:
        if strict_channels:
            raise ValueError(
                f"Expected single-channel item spectrum of shape (L,) or "
                f"(1, L), got {tuple(torch.as_tensor(raw_val).shape)}."
            )
        return None
    if expected_len is not None and t.shape[-1] != expected_len:
        return None
    return t


def _extract_from_tensor_attrs(
    dataset: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract stacked (x, y) tensors from direct attributes or Subset."""
    raw_x = _get_dataset_tensor_attr(dataset, "x")
    raw_y = _get_dataset_tensor_attr(dataset, "y")
    if raw_x is None or raw_y is None:
        return None
    x = raw_x.unsqueeze(1) if raw_x.dim() == 2 else raw_x
    y = raw_y.unsqueeze(1) if raw_y.dim() == 2 else raw_y
    if (x.dim(), x.shape[1:2]) != (3, (1,)) or (y.dim(), y.shape[1:2]) != (
        3,
        (1,),
    ):
        raise ValueError(
            "Expected single-channel spectrum tensors of shape (N, 1, L) or "
            f"(N, L), got x={tuple(raw_x.shape)}, y={tuple(raw_y.shape)}."
        )
    same_grid = x.shape[0] == y.shape[0] and x.shape[-1] == y.shape[-1]
    return (x.float(), y.float()) if same_grid else None


def _extract_from_items(
    dataset: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract and validate stacked (x, y) tensors from dataset items."""
    try:
        n = len(dataset)
    except TypeError:
        return None
    if n == 0:
        return None
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    seq_len: int | None = None
    for i in range(n):
        item = dataset[i]
        if not isinstance(item, dict):
            return None
        x_t = _coerce_2d_item_tensor(item.get("x"), seq_len)
        if x_t is None:
            return None
        seq_len = x_t.shape[-1]
        y_t = _coerce_2d_item_tensor(item.get("y"), seq_len)
        if y_t is None:
            return None
        xs.append(x_t)
        ys.append(y_t)
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def extract_dataset_tensors(
    dataset: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract stacked (x, y) tensors if dataset is homogeneous, else None."""
    tensors = _extract_from_tensor_attrs(dataset)
    return tensors if tensors is not None else _extract_from_items(dataset)


def _format_energy_3d(
    raw_e: Any, expected_shape: tuple[int, int, int]
) -> torch.Tensor | None:
    """Normalize 2D/3D energy array/tensor to (N, 1, L) if shape matches."""
    e_t = torch.as_tensor(raw_e, dtype=torch.float32)
    e_t = e_t.unsqueeze(1) if e_t.dim() == 2 else e_t
    return e_t if tuple(e_t.shape) == expected_shape else None


def extract_dataset_energy(
    dataset: Any, expected_shape: tuple[int, int, int]
) -> torch.Tensor | None:
    """Extract stacked (N, 1, L) energy tensor if available and homogeneous."""
    attr_e = _get_dataset_tensor_attr(dataset, "energy")
    if attr_e is not None:
        return _format_energy_3d(attr_e, expected_shape)
    try:
        n = len(dataset)
    except TypeError:
        return None
    if n == 0:
        return None
    energies: list[torch.Tensor] = []
    for i in range(n):
        item = dataset[i]
        if not isinstance(item, dict):
            return None
        e_t = _coerce_2d_item_tensor(
            item.get("energy"), expected_shape[-1], strict_channels=False
        )
        if e_t is None:
            return None
        energies.append(e_t)
    return torch.stack(energies, dim=0)


def _to_1d_spectrum_array(raw_val: Any, label: str) -> np.ndarray:
    """Validate a 1D or (1, L) spectrum and return a 1D NumPy array."""
    arr = (
        raw_val.detach().cpu().numpy()
        if isinstance(raw_val, torch.Tensor)
        else np.asarray(raw_val)
    )
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2 and arr.shape[0] == 1:
        return arr[0]
    raise ValueError(
        f"Expected {label} spectrum of shape (L,) or (1, L), got {arr.shape}."
    )


def extract_dataset_metadata(dataset: Any) -> list[Any]:
    """Extract per-sample metadata list directly or through nested Subsets."""
    if (
        isinstance(dataset, SpectrumPairDataset)
        and len(dataset.metadata) == len(dataset)
    ):
        return dataset.metadata
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        parent_meta = extract_dataset_metadata(dataset.dataset)
        return [parent_meta[i] for i in dataset.indices]
    return [dataset[idx].get("meta") for idx in range(len(dataset))]


def evaluate_sliding_window_sample_by_sample(
    model: nn.Module,
    full_val_dataset: Any,
    criterion: SpectralLoss,
    config: dict[str, Any],
) -> float:
    """Evaluate sliding-window loss sequentially sample by sample."""
    model.eval()
    device = resolve_model_device(model, config)
    window_size, stride = resolve_window_and_stride(config)
    p_cfg = {
        "device": device,
        "window_size": window_size,
        "stride": stride,
        "clamp_non_negative": bool(config.get("clamp_non_negative", True)),
        "window_weight_mode": resolve_window_weight_mode(config),
        "use_sliding_window_context_halo": resolve_sw_context_halo(config),
    }
    total = 0.0
    for idx in range(len(full_val_dataset)):
        item = full_val_dataset[idx]
        x_np = _to_1d_spectrum_array(item["x"], "input")
        y_np = _to_1d_spectrum_array(item["y"], "target")
        cond = build_batch_film_condition(model, item, device, 1)
        rec = predict_sliding_window_spectrum(
            model, x_np, config=p_cfg, cond=cond, energy=item.get("energy")
        )
        yp = torch.as_tensor(rec, dtype=torch.float32, device=device).view(
            1, 1, -1
        )
        yt = torch.as_tensor(y_np, dtype=torch.float32, device=device).view(
            1, 1, -1
        )
        total += calculate_batch_loss(
            criterion, yp, yt, {"meta": item.get("meta")}
        ).item()
    return total / len(full_val_dataset)


def _try_prepare_vectorized_sw_inputs(
    model: nn.Module,
    full_val_dataset: Any,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    dict[str, torch.Tensor] | None,
] | None:
    """Prepare homogeneous (x, y, energy, cond) tensors for fast SW eval."""
    tensors = extract_dataset_tensors(full_val_dataset)
    if tensors is None:
        return None
    val_x, val_y = tensors
    resolve_window_and_stride(cfg, seq_len=val_x.shape[-1])
    needs_energy = (
        getattr(model, "accepts_energy", False) or model_encodes_energy(model)
    )
    b_size, c_size, s_size = val_x.shape
    val_energy = (
        extract_dataset_energy(full_val_dataset, (b_size, c_size, s_size))
        if needs_energy
        else None
    )
    if getattr(model, "requires_energy", False) and val_energy is None:
        return None

    val_cond: dict[str, torch.Tensor] | None = None
    if getattr(model, "use_film", False):
        if model_encodes_energy(model) and val_energy is None:
            return None
        val_meta = extract_dataset_metadata(full_val_dataset)
        val_bounds = (
            torch.stack([val_energy[:, 0, 0], val_energy[:, 0, -1]], dim=-1)
            if val_energy is not None
            else None
        )
        val_cond = build_model_film_condition(
            model,
            val_meta,
            device=device,
            energy_bounds=val_bounds,
            num_samples=len(val_x),
        )
    return val_x, val_y, val_energy, val_cond


def prepare_sw_val_cache(
    model: nn.Module,
    val_dataset: Any,
    criterion: SpectralLoss,
    eval_cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Precompute static patches and packed FiLM cond for SW validation."""
    if val_dataset is None or len(val_dataset) == 0:
        return None
    if isinstance(val_dataset, MultiLengthSpectrumPairDataset):
        bucket_caches: list[tuple[int, dict[str, Any]]] = []
        for bucket in val_dataset.buckets:
            bc = prepare_sw_val_cache(model, bucket, criterion, eval_cfg)
            if bc is None:
                return None
            bucket_caches.append((len(bucket), bc))
        return {"kind": "multi_sw_val", "buckets": bucket_caches}
    device: torch.device = eval_cfg["device"]
    prepared = _try_prepare_vectorized_sw_inputs(
        model, val_dataset, eval_cfg, device
    )
    if prepared is None:
        return None
    val_x, val_y, val_energy, val_cond = prepared
    precomputed = prepare_sw_precomputed_patches(
        model, val_x, eval_cfg, energy=val_energy, cond=val_cond
    )
    metadata = (
        extract_dataset_metadata(val_dataset)
        if criterion.region_weights
        else None
    )
    return {
        "precomputed": precomputed,
        "val_y": val_y.to(device=device),
        "metadata": metadata,
    }


def evaluate_sw_from_cache(
    model: nn.Module,
    cache: dict[str, Any],
    criterion: SpectralLoss,
    eval_cfg: dict[str, Any],
) -> float:
    """Evaluate reconstructed sliding-window loss using cached val patches."""
    if cache.get("kind") == "multi_sw_val":
        total_n = 0
        weighted_loss = 0.0
        for n_b, bc in cache["buckets"]:
            weighted_loss += n_b * evaluate_sw_from_cache(
                model, bc, criterion, eval_cfg
            )
            total_n += n_b
        return weighted_loss / total_n
    recon = predict_sw_from_precomputed(model, cache["precomputed"], eval_cfg)
    val_y_dev = cache["val_y"].to(dtype=recon.dtype)
    return float(
        calculate_batch_loss(
            criterion, recon, val_y_dev, {"meta": cache["metadata"]}
        ).item()
    )


def evaluate_sliding_window(
    model: nn.Module,
    full_val_dataset: Any,
    criterion: SpectralLoss | None = None,
    config: dict[str, Any] | None = None,
) -> float:
    """Evaluate reconstructed full-spectrum loss on validation dataset."""
    if len(full_val_dataset) == 0:
        raise ValueError("full_val_dataset is empty.")
    crit = criterion or SpectralLoss()
    cfg = config or {}
    if isinstance(full_val_dataset, MultiLengthSpectrumPairDataset):
        total_n = 0
        weighted_loss = 0.0
        for bucket in full_val_dataset.buckets:
            n_b = len(bucket)
            weighted_loss += n_b * evaluate_sliding_window(
                model, bucket, crit, config=cfg
            )
            total_n += n_b
        return weighted_loss / total_n
    w_size, s_step = resolve_window_and_stride(cfg)
    device = resolve_model_device(model, cfg)
    model.eval()

    prepared = _try_prepare_vectorized_sw_inputs(
        model, full_val_dataset, cfg, device
    )
    if prepared is None:
        return evaluate_sliding_window_sample_by_sample(
            model,
            full_val_dataset,
            crit,
            {
                **cfg,
                "device": device,
                "window_size": w_size,
                "stride": s_step,
            },
        )
    val_x, val_y, val_energy, val_cond = prepared
    p_cfg = {
        "window_size": w_size,
        "stride": s_step,
        "device": device,
        "clamp_non_negative": bool(cfg.get("clamp_non_negative", True)),
        "window_weight_mode": resolve_window_weight_mode(cfg),
        "use_sliding_window_context_halo": resolve_sw_context_halo(cfg),
        "batch_size": int(cfg.get("batch_size", 64)),
    }
    recon = predict_sliding_window_tensor(
        model, val_x, config=p_cfg, energy=val_energy, cond=val_cond
    )
    val_y_dev = val_y.to(device=device, dtype=recon.dtype)
    metadata = (
        extract_dataset_metadata(full_val_dataset)
        if crit.region_weights
        else None
    )
    return float(
        calculate_batch_loss(
            crit, recon, val_y_dev, {"meta": metadata}
        ).item()
    )
