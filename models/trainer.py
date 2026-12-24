"""Unified training and evaluation routines for spectral
transformation models.
"""

from collections.abc import Iterator
import contextlib
import copy
import math
import warnings
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from models.cost import SpectralLoss, format_loss_log10
from models.dataset import (
    SpectrumPairDataset,
    SpectrumPatchDataset,
    create_dataloaders,
    default_spectrum_collate,
)
from models.factory import (
    MODEL_CLASS_MAP,
    MODEL_REGISTRY,
    instantiate_model,
    validate_registered_model_capabilities,
)
from models.film import build_model_film_condition
from models.inference import (
    predict_sliding_window_spectrum,
    predict_sliding_window_tensor,
    resolve_window_and_stride,
)
from models.layers import (
    forward_spectral_model,
    model_encodes_energy,
    resolve_model_device,
    validate_odd_kernel_size,
    validate_positive_int,
)

_MODEL_CLASS_MAP = MODEL_CLASS_MAP

_POSITIVE_INT_CONFIG_KEYS = (
    "window_size_choice",
    "window_size",
    "stride",
    "depth",
    "resnet_channel",
    "unet_channel",
    "aspp_backbone_channel",
    "aspp_channel",
    "inception_channel",
    "bottleneck_channels",
    "num_blocks",
    "modules_per_block",
    "tcn_channel",
    "fpn_base_channel",
    "fpn_pyramid_channel",
    "fov_transformer_layers",
    "energy_transformer_layers",
    "transformer_heads",
    "transformer_feedforward_multiplier",
    "channel_attention_reduction",
)


def _bounds_from_batch_energy(batch: dict[str, Any]) -> Any:
    """Derive [e_start, e_end] energy bounds from batch if not precomputed."""
    bounds = batch.get("energy_bounds")
    if bounds is not None or batch.get("energy") is None:
        return bounds
    e_tensor = torch.as_tensor(batch["energy"], dtype=torch.float32)
    if e_tensor.dim() == 1 and e_tensor.numel() >= 2:
        return torch.stack([e_tensor[0], e_tensor[-1]]).unsqueeze(0)
    if e_tensor.dim() >= 2:
        e_flat = e_tensor.view(e_tensor.shape[0], -1)
        return torch.stack([e_flat[:, 0], e_flat[:, -1]], dim=-1)
    return None


def _batch_cond(
    model: nn.Module,
    batch: dict[str, Any],
    dev: torch.device,
    n: int | None = None,
) -> dict[str, torch.Tensor] | None:
    """Prepare unified conditioning dictionary for model FiLM generators."""
    if not getattr(model, "use_film", False):
        return None
    num_samples = n if n is not None else len(batch["x"])
    return build_model_film_condition(
        model,
        batch.get("meta"),
        device=dev,
        energy_bounds=_bounds_from_batch_energy(batch),
        region_energy_bounds=batch.get("region_energy_bounds"),
        num_samples=num_samples,
    )


def _resolve_device(
    model: nn.Module, config: dict[str, Any] | None = None
) -> torch.device:
    """Resolve active device from config or model parameters."""
    return resolve_model_device(model, config)


def _region_name(record: Any, index: int) -> str:
    """Require an identifiable regional name for weighted sample metadata."""
    region = record.get("region") if isinstance(record, dict) else None
    if not isinstance(region, str) or not region.strip():
        raise ValueError(
            f"Regional loss weighting received metadata[{index}]={record!r}; "
            "expected a record containing a nonempty string 'region'."
        )
    return region


def _calculate_batch_loss(
    criterion: SpectralLoss,
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    context: dict[str, Any],
) -> torch.Tensor:
    """Pass regional context to the loss while retaining sample averaging."""
    model = context.get("model")
    max_val = context.get("max_val")
    if not criterion.region_weights:
        return criterion(y_pred, y_true, model=model, loss_context=max_val)

    metadata = context.get("meta")
    if isinstance(metadata, dict):
        metadata = [metadata]
    if not isinstance(metadata, list) or len(metadata) != len(y_pred):
        raise ValueError(
            f"Regional loss weighting received metadata {metadata!r}; "
            f"expected one region record per sample ({len(y_pred)} records)."
        )

    # Group only the loss calculation; model batches remain unchanged.
    indices_by_region: dict[str, list[int]] = {}
    for index, record in enumerate(metadata):
        region = _region_name(record, index)
        indices_by_region.setdefault(region, []).append(index)
    total_loss = y_pred.sum() * 0.0
    for region, indices in indices_by_region.items():
        loss_context = {
            "region": region,
            "max_val": max_val[indices] if isinstance(max_val, torch.Tensor) else None,
        }
        regional_loss = criterion(
            y_pred[indices], y_true[indices], model=model, loss_context=loss_context
        )
        total_loss = total_loss + regional_loss * (len(indices) / len(y_pred))
    return total_loss


def _forward_model(
    model: nn.Module,
    x: torch.Tensor,
    cond: dict[str, torch.Tensor] | None,
    energy: torch.Tensor | None,
) -> torch.Tensor:
    """Invoke model forward pass with optional FiLM conditioning and energy."""
    return forward_spectral_model(model, x, cond=cond, energy=energy)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: SpectralLoss,
    exec_ctx: dict[str, Any],
) -> float:
    device: torch.device = exec_ctx["device"]
    optimizer: torch.optim.Optimizer | None = exec_ctx.get("optimizer")
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, num_samples = 0.0, 0
    with torch.set_grad_enabled(is_train):
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mv = batch.get("max_val")
            max_v = mv.to(device) if isinstance(mv, torch.Tensor) else None
            raw_e = batch.get("energy")
            energy_dev = (
                raw_e.to(device) if isinstance(raw_e, torch.Tensor) else None
            )
            cond = _batch_cond(model, batch, device)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            yp = _forward_model(model, x, cond, energy_dev)
            loss = _calculate_batch_loss(
                criterion, yp, y,
                {"model": model if is_train else None, "max_val": max_v, "meta": batch.get("meta")},
            )
            if is_train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(x)
            num_samples += len(x)
    if num_samples == 0:
        label = "Training" if is_train else "Validation"
        raise ValueError(f"{label} dataloader is empty.")
    return total_loss / num_samples


@contextlib.contextmanager
def _scoped_cpu_threads(max_threads: int) -> Iterator[None]:
    """Temporarily cap PyTorch CPU threads without raising current count."""
    prev_threads = torch.get_num_threads()
    capped = max_threads >= 1 and prev_threads > max_threads
    if capped:
        torch.set_num_threads(max_threads)
    try:
        yield
    finally:
        if capped:
            torch.set_num_threads(prev_threads)


def _clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot model state tensors without deepcopy Python overhead."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _prepare_pair_cache(
    dataset: SpectrumPairDataset,
    model: nn.Module,
    criterion: SpectralLoss,
    device: torch.device,
) -> dict[str, Any]:
    """Build contiguous tensor and precomputed FiLM cache for pair dataset."""
    n_samples = len(dataset)
    cond = (
        build_model_film_condition(
            model,
            dataset.metadata,
            device=device,
            energy_bounds=dataset.energy_bounds,
            num_samples=n_samples,
        )
        if getattr(model, "use_film", False)
        else None
    )
    return {
        "kind": "pair",
        "n": n_samples,
        "x": dataset.x.to(device),
        "y": dataset.y.to(device),
        "energy": (
            dataset.energy.to(device) if dataset.energy is not None else None
        ),
        "cond": cond,
        "meta": dataset.metadata if criterion.region_weights else None,
    }


def _prepare_patch_cache(
    dataset: SpectrumPatchDataset,
    model: nn.Module,
    criterion: SpectralLoss,
    device: torch.device,
) -> dict[str, Any]:
    """Build patch-index and precomputed FiLM cache for single-backed set."""
    n_samples = len(dataset)
    full_ds = dataset.full_datasets[0]
    cond = (
        build_model_film_condition(
            model,
            dataset.meta_list,
            device=device,
            energy_bounds=dataset.energy_bounds,
            region_energy_bounds=dataset.region_energy_bounds,
            num_samples=n_samples,
        )
        if getattr(model, "use_film", False)
        else None
    )
    return {
        "kind": "patch",
        "n": n_samples,
        "full_x": full_ds.x.to(device),
        "full_y": full_ds.y.to(device),
        "full_energy": (
            full_ds.energy.to(device) if full_ds.energy is not None else None
        ),
        "patch_indices": dataset.patch_indices,
        "max_vals": dataset.max_vals.to(device),
        "cond": cond,
        "meta": dataset.meta_list if criterion.region_weights else None,
    }


def _prepare_tensor_epoch_cache(
    dataset: Any,
    model: nn.Module,
    criterion: SpectralLoss,
    device: torch.device,
) -> dict[str, Any] | None:
    """Cache in-memory pair/patch tensors and FiLM cond, or return None."""
    if dataset is None or len(dataset) == 0:
        return None
    if isinstance(dataset, SpectrumPairDataset):
        return _prepare_pair_cache(dataset, model, criterion, device)
    if (
        isinstance(dataset, SpectrumPatchDataset)
        and len(dataset.full_datasets) == 1
        and isinstance(dataset.full_datasets[0], SpectrumPairDataset)
    ):
        return _prepare_patch_cache(dataset, model, criterion, device)
    return None


def _slice_cond_and_meta(
    cond: dict[str, torch.Tensor] | None,
    meta: list[Any] | None,
    idx_tensor: torch.Tensor | None,
    start: int,
    end: int,
) -> tuple[dict[str, torch.Tensor] | None, list[Any] | None]:
    """Slice precomputed FiLM condition tensors and optional metadata list."""
    sel: slice | torch.Tensor = (
        slice(start, end) if idx_tensor is None else idx_tensor
    )
    b_cond = (
        {
            k: (v[sel] if isinstance(v, torch.Tensor) else v)
            for k, v in cond.items()
        }
        if cond is not None
        else None
    )
    if meta is None:
        return b_cond, None
    b_meta = (
        meta[start:end]
        if idx_tensor is None
        else [meta[i] for i in idx_tensor.tolist()]
    )
    return b_cond, b_meta


def _slice_patch_batch(
    cache: dict[str, Any],
    idx_tensor: torch.Tensor | None,
    start: int,
    end: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]:
    """Gather patch tensors and max scales from a single-backed cache."""
    idxs = (
        list(range(start, end)) if idx_tensor is None else idx_tensor.tolist()
    )
    coords = [cache["patch_indices"][i] for i in idxs]
    full_x, full_y, full_e = (
        cache["full_x"],
        cache["full_y"],
        cache["full_energy"],
    )
    bx = torch.stack([full_x[s_i, :, s:e] for s_i, s, e in coords], dim=0)
    by = torch.stack([full_y[s_i, :, s:e] for s_i, s, e in coords], dim=0)
    be = (
        torch.stack([full_e[s_i, :, s:e] for s_i, s, e in coords], dim=0)
        if full_e is not None
        else None
    )
    sel: slice | torch.Tensor = (
        slice(start, end) if idx_tensor is None else idx_tensor
    )
    return bx, by, be, cache["max_vals"][sel]


def _slice_cached_batch(
    cache: dict[str, Any],
    idx_tensor: torch.Tensor | None,
    start: int,
    end: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    dict[str, torch.Tensor] | None,
    list[Any] | None,
]:
    """Slice one mini-batch directly from a precomputed pair or patch cache."""
    b_cond, b_meta = _slice_cond_and_meta(
        cache["cond"], cache["meta"], idx_tensor, start, end
    )
    if cache["kind"] == "pair":
        sel: slice | torch.Tensor = (
            slice(start, end) if idx_tensor is None else idx_tensor
        )
        e_all = cache["energy"]
        be = e_all[sel] if e_all is not None else None
        return cache["x"][sel], cache["y"][sel], be, None, b_cond, b_meta

    bx, by, be, bmax = _slice_patch_batch(cache, idx_tensor, start, end)
    return bx, by, be, bmax, b_cond, b_meta


def _step_cached_batch(
    model: nn.Module,
    batch: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        dict[str, torch.Tensor] | None,
        list[Any] | None,
    ],
    criterion: SpectralLoss,
    optimizer: torch.optim.Optimizer | None,
    pass_model: bool,
) -> tuple[float, int]:
    """Execute one forward/loss (and optional backward) cached batch step."""
    bx, by, be, bmax, bcond, bmeta = batch
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    yp = _forward_model(model, bx, bcond, be)
    loss = _calculate_batch_loss(
        criterion,
        yp,
        by,
        {
            "model": model if pass_model else None,
            "max_val": bmax,
            "meta": bmeta,
        },
    )
    if optimizer is not None:
        loss.backward()
        optimizer.step()
    return loss.item(), len(bx)


def _run_cached_epoch(
    model: nn.Module,
    cache: dict[str, Any],
    criterion: SpectralLoss,
    exec_ctx: dict[str, Any],
) -> float:
    """Run one train or eval epoch directly over precomputed tensor cache."""
    optimizer: torch.optim.Optimizer | None = exec_ctx.get("optimizer")
    is_train = optimizer is not None
    pass_model = is_train or bool(exec_ctx.get("pass_model_on_eval", False))
    base_bs = int(exec_ctx["batch_size"])
    batch_size = base_bs if is_train else max(base_bs, 256)
    n_samples = int(cache["n"])
    if n_samples == 0:
        label = "Training" if is_train else "Validation"
        raise ValueError(f"{label} cached dataset is empty.")

    model.train(is_train)
    perm = torch.randperm(n_samples) if is_train else None
    total_loss, seen = 0.0, 0
    with torch.set_grad_enabled(is_train):
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            idx = perm[start:end] if perm is not None else None
            batch = _slice_cached_batch(cache, idx, start, end)
            loss_val, count = _step_cached_batch(
                model, batch, criterion, optimizer, pass_model
            )
            total_loss += loss_val * count
            seen += count
    return total_loss / seen


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None = None,
    criterion: SpectralLoss | None = None,
    config: dict[str, Any] | None = None,
) -> float:
    """Train the model for a single epoch.

    Parameters
    ----------
    model : nn.Module
        The neural network model.
    loader : DataLoader
        DataLoader for the training dataset.
    optimizer : torch.optim.Optimizer | None, optional
        Optimizer instance (or pass via config['optimizer']).
    criterion : SpectralLoss | None, optional
        Loss function instance (or pass via config['criterion']).
    config : dict[str, Any] | None, optional
        Configuration dictionary containing 'optimizer', 'criterion',
        'device'.

    Returns
    -------
    float
        Sample-weighted average training loss.
    """
    cfg = config or {}
    opt = optimizer or cfg.get("optimizer")
    crit = criterion or cfg.get("criterion")
    if opt is None or crit is None:
        raise ValueError("train_one_epoch requires 'optimizer' and 'criterion'.")
    return _run_epoch(
        model,
        loader,
        crit,
        {"device": _resolve_device(model, cfg), "optimizer": opt},
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: SpectralLoss,
    config: dict[str, Any] | None = None,
) -> float:
    """Evaluate model reconstruction loss on validation dataset without
    L2 penalty.

    Parameters
    ----------
    model : nn.Module
        The neural network model.
    loader : DataLoader
        DataLoader for the validation dataset.
    criterion : SpectralLoss
        Loss function instance.
    config : dict[str, Any] | None, optional
        Configuration dictionary containing 'device'.

    Returns
    -------
    float
        Sample-weighted average validation loss.
    """
    return _run_epoch(
        model, loader, criterion, {"device": _resolve_device(model, config)}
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


def _extract_dataset_tensors(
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


def _extract_dataset_energy(
    dataset: Any, expected_shape: tuple[int, int, int]
) -> torch.Tensor | None:
    """Extract stacked (N, 1, L) energy tensor if available and homogeneous."""
    attr_e = _get_dataset_tensor_attr(dataset, "energy")
    if attr_e is not None:
        return _format_energy_3d(attr_e, expected_shape)
    try:
        n = len(dataset)
        if n == 0:
            return None
        energies: list[torch.Tensor] = []
        for i in range(n):
            e_t = _coerce_2d_item_tensor(
                dataset[i].get("energy"),
                expected_shape[-1],
                strict_channels=False,
            )
            if e_t is None:
                return None
            energies.append(e_t)
        return torch.stack(energies, dim=0)
    except Exception:
        return None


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


def _evaluate_sliding_window_sample_by_sample(
    model: nn.Module,
    full_val_dataset: Any,
    criterion: SpectralLoss,
    config: dict[str, Any],
    device: torch.device,
    window_size: int,
    stride: int,
) -> float:
    """Evaluate sliding-window loss sequentially sample by sample."""
    model.eval()
    p_cfg = {
        "device": device,
        "window_size": window_size,
        "stride": stride,
        "clamp_non_negative": bool(config.get("clamp_non_negative", True)),
    }
    total = 0.0
    for idx in range(len(full_val_dataset)):
        item = full_val_dataset[idx]
        x_np = _to_1d_spectrum_array(item["x"], "input")
        y_np = _to_1d_spectrum_array(item["y"], "target")
        c = _batch_cond(model, item, device, 1)
        rec = predict_sliding_window_spectrum(
            model,
            x_np,
            config=p_cfg,
            cond=c,
            energy=item.get("energy"),
        )
        yp = torch.as_tensor(
            rec, dtype=torch.float32, device=device
        ).view(1, 1, -1)
        yt = torch.as_tensor(
            y_np, dtype=torch.float32, device=device
        ).view(1, 1, -1)
        total += _calculate_batch_loss(
            criterion, yp, yt, {"meta": item.get("meta")}
        ).item()
    return total / len(full_val_dataset)


def _extract_dataset_metadata(dataset: Any) -> list[Any]:
    """Extract per-sample metadata list directly or through nested Subsets."""
    if (
        isinstance(dataset, SpectrumPairDataset)
        and len(dataset.metadata) == len(dataset)
    ):
        return dataset.metadata
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        parent_meta = _extract_dataset_metadata(dataset.dataset)
        return [parent_meta[i] for i in dataset.indices]
    return [dataset[idx].get("meta") for idx in range(len(dataset))]


def _vectorized_sliding_window_predict(
    model: nn.Module,
    val_x: torch.Tensor,
    window_size: int,
    stride: int,
    device: torch.device,
    clamp_non_negative: bool = True,
    batch_size: int = 64,
    energy: torch.Tensor | None = None,
    cond: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Predict and reconstruct full spectra using vectorized window batches
    in PyTorch.
    """
    p_cfg = {
        "window_size": window_size,
        "stride": stride,
        "device": device,
        "clamp_non_negative": clamp_non_negative,
        "batch_size": batch_size,
    }
    return predict_sliding_window_tensor(
        model, val_x, config=p_cfg, energy=energy, cond=cond
    )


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
    tensors = _extract_dataset_tensors(full_val_dataset)
    if tensors is None:
        return None
    val_x, val_y = tensors
    resolve_window_and_stride(cfg, seq_len=val_x.shape[-1])
    needs_energy = (
        getattr(model, "accepts_energy", False) or model_encodes_energy(model)
    )
    val_energy = (
        _extract_dataset_energy(full_val_dataset, tuple(val_x.shape))
        if needs_energy
        else None
    )
    if getattr(model, "requires_energy", False) and val_energy is None:
        return None

    val_cond: dict[str, torch.Tensor] | None = None
    if getattr(model, "use_film", False):
        if model_encodes_energy(model) and val_energy is None:
            return None
        val_meta = _extract_dataset_metadata(full_val_dataset)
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


def _prepare_sw_val_cache(
    model: nn.Module,
    val_dataset: Any,
    criterion: SpectralLoss,
    eval_cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Precompute tensors and FiLM cond once for vectorized SW validation."""
    if val_dataset is None or len(val_dataset) == 0:
        return None
    device: torch.device = eval_cfg["device"]
    prepared = _try_prepare_vectorized_sw_inputs(
        model, val_dataset, eval_cfg, device
    )
    if prepared is None:
        return None
    val_x, val_y, val_energy, val_cond = prepared
    metadata = (
        _extract_dataset_metadata(val_dataset)
        if criterion.region_weights
        else None
    )
    return {
        "val_x": val_x,
        "val_y": val_y.to(device=device),
        "val_energy": val_energy,
        "val_cond": val_cond,
        "metadata": metadata,
    }


def _evaluate_sw_from_cache(
    model: nn.Module,
    cache: dict[str, Any],
    criterion: SpectralLoss,
    eval_cfg: dict[str, Any],
) -> float:
    """Evaluate reconstructed sliding-window loss using cached val tensors."""
    model.eval()
    recon = _vectorized_sliding_window_predict(
        model,
        cache["val_x"],
        int(eval_cfg["window_size"]),
        int(eval_cfg["stride"]),
        eval_cfg["device"],
        clamp_non_negative=bool(eval_cfg.get("clamp_non_negative", True)),
        batch_size=int(eval_cfg.get("batch_size", 64)),
        energy=cache["val_energy"],
        cond=cache["val_cond"],
    )
    val_y_dev = cache["val_y"].to(dtype=recon.dtype)
    return float(
        _calculate_batch_loss(
            criterion, recon, val_y_dev, {"meta": cache["metadata"]}
        ).item()
    )


def evaluate_sliding_window(
    model: nn.Module,
    full_val_dataset: SpectrumPairDataset,
    criterion: SpectralLoss | None = None,
    config: dict[str, Any] | None = None,
) -> float:
    """Evaluate reconstructed full-spectrum loss on validation dataset."""
    # Validate inputs, resolve window geometry, and set evaluation mode.
    if len(full_val_dataset) == 0:
        raise ValueError("full_val_dataset is empty.")
    crit = criterion or SpectralLoss()
    cfg = config or {}
    w_size, s_step = resolve_window_and_stride(cfg)
    device = _resolve_device(model, cfg)
    model.eval()

    # Fall back to sample-by-sample path or run vectorized batch evaluation.
    prepared = _try_prepare_vectorized_sw_inputs(
        model, full_val_dataset, cfg, device
    )
    if prepared is None:
        return _evaluate_sliding_window_sample_by_sample(
            model, full_val_dataset, crit, cfg, device, w_size, s_step
        )
    val_x, val_y, val_energy, val_cond = prepared

    recon = _vectorized_sliding_window_predict(
        model,
        val_x,
        w_size,
        s_step,
        device,
        clamp_non_negative=bool(cfg.get("clamp_non_negative", True)),
        batch_size=int(cfg.get("batch_size", 64)),
        energy=val_energy,
        cond=val_cond,
    )
    val_y_dev = val_y.to(device=device, dtype=recon.dtype)
    metadata = (
        _extract_dataset_metadata(full_val_dataset)
        if crit.region_weights
        else None
    )
    return float(
        _calculate_batch_loss(crit, recon, val_y_dev, {"meta": metadata}).item()
    )


def _validate_scheduler_bounds(
    learning_rate: float,
    min_learning_rate: float,
    reduce_factor: float,
    sched_patience: int,
) -> None:
    """Validate ReduceLROnPlateau bounds and learning-rate floor."""
    if not (0.0 < reduce_factor < 1.0):
        raise ValueError(
            "learning_rate_reduce_factor must be strictly between 0 and 1, "
            f"got {reduce_factor}"
        )
    if sched_patience < 1:
        raise ValueError(
            "learning_rate_scheduler_patience must be an integer >= 1, "
            f"got {sched_patience}"
        )
    if min_learning_rate < 0.0:
        raise ValueError(
            f"min_learning_rate cannot be negative, got {min_learning_rate}"
        )
    if learning_rate < min_learning_rate:
        raise ValueError(
            f"Base learning_rate ({learning_rate:.2e}) is lower than the floor "
            f"min_learning_rate ({min_learning_rate:.2e}). "
            "Please increase 'learning_rate' or decrease 'min_learning_rate'."
        )


def _validate_training_hyperparameters(
    cfg: dict[str, Any],
    epochs: int,
) -> dict[str, Any]:
    """Validate and return learning rate, scheduler, and patience settings."""
    for int_key in _POSITIVE_INT_CONFIG_KEYS:
        if int_key in cfg:
            validate_positive_int(cfg[int_key], int_key)

    from schemas.training import CostConfig, FiLMConfig, TrainConfig

    train_defaults = TrainConfig()
    learning_rate = float(cfg.get("learning_rate", train_defaults.learning_rate))
    l2_weight = float(cfg.get("l2_weight", CostConfig().l2_weight))
    rel_lr = float(
        cfg.get("relative_learning_rate", FiLMConfig().relative_learning_rate)
    )
    if rel_lr <= 0.0:
        raise ValueError(
            f"relative_learning_rate must be strictly positive, got {rel_lr}"
        )

    # Resolve scheduler hyperparameters and early-stopping patience.
    use_lr_sched = bool(
        cfg.get(
            "use_learning_rate_scheduler",
            train_defaults.use_learning_rate_scheduler,
        )
    )
    reduce_factor = float(
        cfg.get(
            "learning_rate_reduce_factor",
            train_defaults.learning_rate_reduce_factor,
        )
    )
    sched_patience = int(
        cfg.get(
            "learning_rate_scheduler_patience",
            train_defaults.learning_rate_scheduler_patience,
        )
    )
    min_lr = float(cfg.get("min_learning_rate", learning_rate / 10000.0))
    _validate_scheduler_bounds(
        learning_rate, min_lr, reduce_factor, sched_patience
    )

    default_pat = (sched_patience * 2) if use_lr_sched else 10
    patience = int(cfg.get("early_stopping_patience", default_pat))
    if (
        use_lr_sched
        and "early_stopping_patience" in cfg
        and patience <= sched_patience < epochs
    ):
        warnings.warn(
            f"early_stopping_patience ({patience}) <= "
            f"learning_rate_scheduler_patience ({sched_patience}) "
            "while epochs > patience.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "lr": learning_rate,
        "l2_weight": l2_weight,
        "use_sched": use_lr_sched,
        "reduce_factor": reduce_factor,
        "sched_patience": sched_patience,
        "min_lr": min_lr,
        "patience": patience,
    }


def _setup_loss_criterion(cfg: dict[str, Any], l2_weight: float) -> SpectralLoss:
    """Instantiate or configure the SpectralLoss criterion."""
    passed_criterion = cfg.get("criterion")
    if passed_criterion is not None:
        criterion = copy.copy(passed_criterion)
        if "l2_weight" in cfg and hasattr(criterion, "l2_weight"):
            criterion.l2_weight = l2_weight
        return criterion
    return SpectralLoss(config={**cfg, "l2_weight": l2_weight})


def _build_sliding_window_train_loader(
    train_dataset: SpectrumPairDataset,
    full_len: int,
    batch_size: int,
    explicit_ws: int | None,
    cfg: dict[str, Any],
) -> tuple[DataLoader, int, int]:
    """Build shuffled patch DataLoader and resolved (window_size, stride)."""
    is_patched = isinstance(train_dataset, SpectrumPatchDataset)
    ws_cfg_val = explicit_ws if explicit_ws is not None else 15
    if ws_cfg_val < 3:
        raise ValueError(
            "window_size must be >= 3 when sliding window is active, "
            f"got {ws_cfg_val}"
        )
    w_size = (
        train_dataset.window_size if is_patched else min(full_len, ws_cfg_val)
    )
    s_step = (
        train_dataset.stride
        if is_patched
        else max(1, min(w_size, int(cfg.get("stride", max(1, w_size // 2)))))
    )
    train_ds = (
        train_dataset
        if is_patched
        else SpectrumPatchDataset(
            train_dataset, window_size=w_size, stride=s_step
        )
    )
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=default_spectrum_collate,
    )
    return loader, w_size, s_step


def _setup_training_dataloaders(
    train_dataset: SpectrumPairDataset,
    val_dataset: SpectrumPairDataset | None,
    use_sw: bool,
    cfg: dict[str, Any],
) -> tuple[DataLoader, DataLoader | None, int, int, int]:
    """Configure training and validation DataLoaders and spatial lengths."""
    has_val = val_dataset is not None and len(val_dataset) > 0
    batch_size = validate_positive_int(cfg.get("batch_size", 16), "batch_size")
    full_len = int(train_dataset[0]["x"].shape[-1])
    explicit_ws = cfg.get("window_size_choice", cfg.get("window_size"))

    if use_sw:
        train_loader, w_size, s_step = _build_sliding_window_train_loader(
            train_dataset, full_len, batch_size, explicit_ws, cfg
        )
        seq_len, val_loader = w_size, None
    else:
        seq_len = w_size = s_step = full_len
        train_loader, val_loader = create_dataloaders(
            train_dataset,
            val_dataset if has_val else train_dataset,
            config={"batch_size": batch_size, "shuffle_train": True},
        )
        if not has_val:
            val_loader = None

    effective_max_k = (
        min(seq_len, explicit_ws) if explicit_ws is not None else seq_len
    )
    if "kernel_size" in cfg:
        validate_odd_kernel_size(cfg["kernel_size"], max_allowed=effective_max_k)

    return train_loader, val_loader, seq_len, w_size, s_step


def _setup_optimizer_and_scheduler(
    model: nn.Module,
    cfg: dict[str, Any],
    learning_rate: float,
    min_learning_rate: float,
    use_lr_sched: bool,
) -> tuple[torch.optim.Optimizer, ReduceLROnPlateau | None]:
    """Configure Adam optimizer with potential parameter groups and
    scheduler.
    """
    weight_decay = float(cfg.get("weight_decay", 0.0))
    film_cfg = cfg.get("film_config") if isinstance(cfg.get("film_config"), dict) else cfg
    relative_learning_rate = float(film_cfg.get("relative_learning_rate", 0.1))
    learning_rate_reduce_factor = float(
        cfg.get("learning_rate_reduce_factor", 0.9)
    )
    learning_rate_scheduler_patience = int(
        cfg.get("learning_rate_scheduler_patience", 10)
    )

    # Configure dedicated parameter groups for shortcut FiLM generators.
    if hasattr(model, "shortcut_film_gen") and model.shortcut_film_gen is not None:
        shortcut_lr = learning_rate * relative_learning_rate
        if shortcut_lr < min_learning_rate:
            raise ValueError(
                f"Initial learning rate of shortcut gain ({shortcut_lr:.2e}) is lower "
                f"than the floor min_learning_rate ({min_learning_rate:.2e}). "
                "Please increase 'learning_rate' or 'relative_learning_rate', "
                "or decrease 'min_learning_rate'."
            )
        shortcut_params = list(model.shortcut_film_gen.parameters())
        shortcut_param_ids = {id(p) for p in shortcut_params}
        base_params = [
            p for p in model.parameters() if id(p) not in shortcut_param_ids
        ]
        param_groups = [
            {"params": base_params, "lr": learning_rate},
            {
                "params": shortcut_params,
                "lr": shortcut_lr,
            },
        ]
        optimizer = torch.optim.Adam(
            param_groups, lr=learning_rate, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )

    # Instantiate ReduceLROnPlateau learning rate scheduler if enabled.
    scheduler = (
        ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=learning_rate_reduce_factor,
            patience=learning_rate_scheduler_patience,
            min_lr=min_learning_rate,
        )
        if use_lr_sched
        else None
    )
    return optimizer, scheduler


def _evaluate_validation_epoch(
    model: nn.Module,
    val_loader: DataLoader | None,
    val_dataset: SpectrumPairDataset | None,
    criterion: SpectralLoss,
    has_val: bool,
    use_sw: bool,
    run_cfg: dict[str, Any],
    eval_cfg: dict[str, Any],
) -> float:
    """Compute validation loss (full-spectrum or reconstructed SW) or NaN."""
    if not has_val:
        return float("nan")
    if use_sw:
        return evaluate_sliding_window(
            model, val_dataset, criterion, config=eval_cfg
        )
    return evaluate(model, val_loader, criterion, config=run_cfg)


def _step_plateau_scheduler(
    scheduler: ReduceLROnPlateau | None,
    optimizer: torch.optim.Optimizer,
    mon_loss: float,
    epoch: int,
    has_val: bool,
    verbose: bool,
) -> bool:
    """Step ReduceLROnPlateau scheduler and return True if LR decreased."""
    if scheduler is None:
        return False
    prev_lr = optimizer.param_groups[0]["lr"]
    scheduler.step(mon_loss)
    cur_lr = optimizer.param_groups[0]["lr"]
    if cur_lr >= prev_lr:
        return False
    if verbose:
        lbl = "Val Loss" if has_val else "Train Loss"
        print(
            f"Epoch {epoch:3d}: ReduceLROnPlateau reduced LR from "
            f"{prev_lr:.2e} to {cur_lr:.2e} ({lbl})."
        )
    return True


def _log_epoch_progress(
    epoch: int,
    epochs: int,
    tr_loss: float,
    val_loss: float,
    has_val: bool,
    verbose: bool,
) -> None:
    """Print periodic epoch training and validation losses when verbose."""
    if not verbose or not (epoch % 10 == 0 or epoch in (1, epochs)):
        return
    tr_str = format_loss_log10(tr_loss)
    v_str = (
        format_loss_log10(val_loss)
        if has_val
        else f"{tr_str} (No validation set; monitoring Train Loss)"
    )
    print(
        f"Epoch {epoch:3d}/{epochs:3d} - Train Loss: {tr_str}, Val Loss: {v_str}"
    )


def _prepare_epoch_caches(
    model: nn.Module,
    val_dataset: SpectrumPairDataset | None,
    criterion: SpectralLoss,
    exec_cfg: dict[str, Any],
    eval_cfg: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Build train, full-spectrum val, and SW val caches before training."""
    device: torch.device = exec_cfg["device"]
    has_val = bool(exec_cfg["has_val"])
    use_sw = bool(exec_cfg["use_sw"])
    train_cache = _prepare_tensor_epoch_cache(
        exec_cfg.get("train_dataset"), model, criterion, device
    )
    val_cache = (
        _prepare_tensor_epoch_cache(val_dataset, model, criterion, device)
        if has_val and not use_sw
        else None
    )
    sw_val_cache = (
        _prepare_sw_val_cache(model, val_dataset, criterion, eval_cfg)
        if has_val and use_sw
        else None
    )
    return train_cache, val_cache, sw_val_cache


def _eval_epoch_loss(
    model: nn.Module,
    val_loader: DataLoader | None,
    val_dataset: SpectrumPairDataset | None,
    criterion: SpectralLoss,
    caches: tuple[dict[str, Any] | None, dict[str, Any] | None],
    ctx: dict[str, Any],
) -> float:
    """Dispatch validation through cached SW, cached pair, or DataLoader."""
    val_cache, sw_val_cache = caches
    if sw_val_cache is not None:
        return _evaluate_sw_from_cache(
            model, sw_val_cache, criterion, ctx["eval_cfg"]
        )
    if val_cache is not None:
        return _run_cached_epoch(model, val_cache, criterion, ctx["val_ctx"])
    return _evaluate_validation_epoch(
        model,
        val_loader,
        val_dataset,
        criterion,
        bool(ctx["has_val"]),
        bool(ctx["use_sw"]),
        ctx["run_cfg"],
        ctx["eval_cfg"],
    )


def _execute_training_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau | None,
    criterion: SpectralLoss,
    val_dataset: SpectrumPairDataset | None,
    exec_cfg: dict[str, Any],
) -> tuple[float, int, dict[str, list[float]]]:
    """Run training and evaluation loop across epochs with early stopping."""
    epochs = int(exec_cfg["epochs"])
    use_sw = bool(exec_cfg["use_sw"])
    has_val = bool(exec_cfg["has_val"])
    patience = int(exec_cfg["patience"])
    device: torch.device = exec_cfg["device"]
    verbose = bool(exec_cfg["verbose"])

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "learning_rate": [],
    }
    best_loss, best_epoch, best_state, pat_count = float("inf"), 0, None, 0
    run_cfg = {"device": device}
    batch_size = int(exec_cfg.get("batch_size", 16))
    eval_cfg = {
        "device": device,
        "window_size": int(exec_cfg["w_size"]),
        "stride": int(exec_cfg["s_step"]),
        "clamp_non_negative": bool(exec_cfg.get("clamp_non_negative", True)),
    }

    # Precompute contiguous tensor and FiLM caches once before the epoch loop.
    train_cache, val_cache, sw_val_cache = _prepare_epoch_caches(
        model, val_dataset, criterion, exec_cfg, eval_cfg
    )
    train_ctx = {
        "device": device,
        "optimizer": optimizer,
        "batch_size": batch_size,
    }
    eval_dispatch_ctx = {
        "has_val": has_val,
        "use_sw": use_sw,
        "run_cfg": run_cfg,
        "eval_cfg": eval_cfg,
        "val_ctx": {"device": device, "batch_size": batch_size},
    }

    # Train and evaluate over epochs with dynamic LR and early stopping.
    with _scoped_cpu_threads(4):
        for epoch in range(1, epochs + 1):
            tr_loss = (
                _run_cached_epoch(model, train_cache, criterion, train_ctx)
                if train_cache is not None
                else train_one_epoch(
                    model, train_loader, optimizer, criterion, config=run_cfg
                )
            )
            val_loss = _eval_epoch_loss(
                model,
                val_loader,
                val_dataset,
                criterion,
                (val_cache, sw_val_cache),
                eval_dispatch_ctx,
            )
            mon_loss = val_loss if has_val else tr_loss

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_loss)
            history["learning_rate"].append(optimizer.param_groups[0]["lr"])

            if not math.isfinite(mon_loss):
                warnings.warn(
                    f"Training diverged at epoch {epoch} with NaN/Inf loss "
                    f"({mon_loss}). Stopping early."
                )
                break

            if mon_loss < best_loss:
                best_loss, best_epoch = mon_loss, epoch
                best_state = _clone_state_dict(model)
                pat_count = 0
            else:
                pat_count += 1

            if _step_plateau_scheduler(
                scheduler, optimizer, mon_loss, epoch, has_val, verbose
            ):
                pat_count = 0
            _log_epoch_progress(epoch, epochs, tr_loss, val_loss, has_val, verbose)

            if pat_count >= patience:
                if verbose:
                    t_str = "best val_loss" if has_val else "best train_loss"
                    print(
                        f"Early stopping at epoch {epoch} (best epoch: "
                        f"{best_epoch}, {t_str}: {format_loss_log10(best_loss)})"
                    )
                break

    # Restore best checkpoint weights before returning.
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_loss, best_epoch, history


def _package_training_result(
    model: nn.Module,
    best_loss: float,
    best_epoch: int,
    history: dict[str, list[float]],
    cfg: dict[str, Any],
    lr_params: dict[str, Any],
    exec_meta: dict[str, Any],
) -> dict[str, Any]:
    """Collate training outcomes and updated configuration into return
    dictionary.
    """
    # Update config dictionary with resolved training hyperparameters.
    cfg.update(
        {
            "epochs": exec_meta["epochs"],
            "batch_size": exec_meta["batch_size"],
            "learning_rate": lr_params["lr"],
            "l2_weight": lr_params["l2_weight"],
            "early_stopping_patience": lr_params["patience"],
            "model_type": exec_meta["model_type"],
            "use_sliding_window": exec_meta["use_sw"],
            "use_learning_rate_scheduler": lr_params["use_sched"],
            "learning_rate_reduce_factor": lr_params["reduce_factor"],
            "learning_rate_scheduler_patience": lr_params["sched_patience"],
            "min_learning_rate": lr_params["min_lr"],
            "window_size": exec_meta["w_size"],
            "stride": exec_meta["s_step"],
            "seq_len": exec_meta["seq_len"],
        }
    )

    # Package trained model weights, best loss metrics, and histories.
    return {
        "model": model,
        "best_val_loss": best_loss,
        "best_epoch": best_epoch,
        "history": history,
        "config": cfg,
        "window_size": exec_meta["w_size"],
        "stride": exec_meta["s_step"],
    }


def _validate_training_model_mode(
    cfg: dict[str, Any], model_type: str, use_sw: bool
) -> None:
    """Validate sliding-window and energy-channel support for training."""
    use_e_ch = bool(cfg.get("use_energy_input_channels", False))
    prebuilt = cfg.get("model")
    if prebuilt is not None:
        if use_sw and not getattr(prebuilt, "supports_sliding_window", True):
            raise ValueError(
                "Sliding window mode (use_sliding_window=True) is not "
                f"supported by pre-built model {type(prebuilt).__name__}."
            )
        if use_e_ch and not getattr(
            prebuilt, "supports_energy_input_channels", True
        ):
            raise ValueError(
                "Early coordinate input (use_energy_input_channels=True) is "
                f"not supported by pre-built model {type(prebuilt).__name__}."
            )
        if model_type in MODEL_REGISTRY:
            validate_registered_model_capabilities(
                model_type,
                use_sliding_window=use_sw,
                use_energy_input_channels=use_e_ch,
            )
        return
    if model_type:
        validate_registered_model_capabilities(
            model_type,
            use_sliding_window=use_sw,
            use_energy_input_channels=use_e_ch,
        )


def _init_training_config(
    train_dataset: SpectrumPairDataset,
    val_dataset: SpectrumPairDataset | None,
    config: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], torch.device, bool]:
    """Validate datasets and extract training configuration parameters."""
    if len(train_dataset) == 0:
        raise ValueError("Cannot train on an empty train_dataset.")
    has_val = val_dataset is not None and len(val_dataset) > 0
    cfg = dict(config or {})
    model_type = str(cfg.get("model_type", "")).lower()
    use_sw = bool(cfg.get("use_sliding_window", False)) or isinstance(
        train_dataset, SpectrumPatchDataset
    )
    _validate_training_model_mode(cfg, model_type, use_sw)

    from schemas.training import TrainConfig

    epochs = validate_positive_int(
        cfg.get("epochs", TrainConfig().epochs), "epochs"
    )
    lr_params = _validate_training_hyperparameters(cfg, epochs)
    device = resolve_model_device(
        config=cfg, enforce_cpu=True, context_label="Training"
    )
    return cfg, lr_params, device, has_val


def _build_training_model(
    cfg: dict[str, Any], seq_len: int, device: torch.device
) -> nn.Module:
    """Instantiate or retrieve target model and move to computation device."""
    from schemas.common import GlobalConfig

    model_type = str(cfg.get("model_type", GlobalConfig().model_type)).lower()
    model = cfg.get("model") or instantiate_model(
        model_type, seq_len=seq_len, config=cfg
    )
    return model.to(device)


def _prepare_training_execution(
    cfg: dict[str, Any],
    lr_params: dict[str, Any],
    device: torch.device,
    use_sw: bool,
    has_val: bool,
    w_size: int,
    s_step: int,
    seq_len: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build execution configuration and metadata dictionaries."""
    from schemas.common import GlobalConfig
    from schemas.training import TrainConfig

    train_defaults = TrainConfig()
    exec_cfg = {
        "epochs": cfg.get("epochs", train_defaults.epochs),
        "use_sw": use_sw,
        "has_val": has_val,
        "patience": lr_params["patience"],
        "device": device,
        "verbose": bool(cfg.get("verbose", train_defaults.verbose)),
        "w_size": w_size,
        "s_step": s_step,
        "clamp_non_negative": bool(cfg.get("clamp_non_negative", True)),
    }
    exec_meta = {
        "epochs": cfg.get("epochs", train_defaults.epochs),
        "batch_size": cfg.get("batch_size", train_defaults.batch_size),
        "model_type": str(
            cfg.get("model_type", GlobalConfig().model_type)
        ).lower(),
        "use_sw": use_sw,
        "w_size": w_size,
        "s_step": s_step,
        "seq_len": seq_len,
    }
    return exec_cfg, exec_meta


def train_model_region(
    train_dataset: SpectrumPairDataset,
    val_dataset: SpectrumPairDataset | None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a neural network model for a single spectral region.

    Parameters
    ----------
    train_dataset : SpectrumPairDataset
        Training dataset for this region.
    val_dataset : SpectrumPairDataset | None
        Validation dataset for this region.
    config : dict[str, Any] | None, optional
        Configuration dictionary containing training hyperparameters.

    Returns
    -------
    dict[str, Any]
        Dictionary containing trained model, best_val_loss, best_epoch,
        history, and resolved configuration.
    """
    cfg, lr_params, device, has_val = _init_training_config(
        train_dataset, val_dataset, config
    )
    use_sw = bool(cfg.get("use_sliding_window", False))
    train_loader, val_loader, seq_len, w_size, s_step = _setup_training_dataloaders(
        train_dataset, val_dataset, use_sw, cfg
    )
    model = _build_training_model(cfg, seq_len, device)
    criterion = _setup_loss_criterion(cfg, lr_params["l2_weight"])
    optimizer, scheduler = _setup_optimizer_and_scheduler(
        model, cfg, lr_params["lr"], lr_params["min_lr"], lr_params["use_sched"]
    )

    exec_cfg, exec_meta = _prepare_training_execution(
        cfg, lr_params, device, use_sw, has_val, w_size, s_step, seq_len
    )
    exec_cfg["batch_size"] = exec_meta["batch_size"]
    exec_cfg["train_dataset"] = train_loader.dataset
    best_loss, best_epoch, history = _execute_training_epochs(
        model, train_loader, val_loader, optimizer, scheduler, criterion, val_dataset, exec_cfg
    )
    return _package_training_result(
        model, best_loss, best_epoch, history, cfg, lr_params, exec_meta
    )
