"""Shared epoch execution, tensor caching, optimizer, and training loop."""

import math
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from models.cost import (
    SpectralLoss,
    TargetLossCache,
    format_loss_log10,
    slice_target_cache,
)
from models.dataset import (
    MultiLengthSpectrumPairDataset,
    SpectrumPairDataset,
    SpectrumPatchDataset,
)
from models.film import FiLMGenerator, build_model_film_condition
from models.halo import HaloBounds, resolve_effective_halo_radius
from models.layers import BaseSpectralModel1D, forward_spectral_model, resolve_model_device
from utility.seeding import scoped_cpu_threads


def bounds_from_batch_energy(batch: dict[str, Any]) -> Any:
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


def build_batch_film_condition(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    n: int | None = None,
) -> dict[str, torch.Tensor] | None:
    """Prepare unified conditioning dictionary for model FiLM generators."""
    if not getattr(model, "use_film", False):
        return None
    num_samples = n if n is not None else len(batch["x"])
    return build_model_film_condition(
        model,
        batch.get("meta"),
        device=device,
        energy_bounds=bounds_from_batch_energy(batch),
        region_energy_bounds=batch.get("region_energy_bounds"),
        num_samples=num_samples,
    )


def _region_name(record: Any, index: int) -> str:
    """Require an identifiable regional name for weighted sample metadata."""
    region = record.get("region") if isinstance(record, dict) else None
    if not isinstance(region, str) or not region.strip():
        raise ValueError(
            f"Regional loss weighting received metadata[{index}]={record!r}; "
            "expected a record containing a nonempty string 'region'."
        )
    return region


def calculate_batch_loss(
    criterion: SpectralLoss,
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    context: dict[str, Any],
) -> torch.Tensor:
    """Pass regional context to the loss while retaining sample averaging."""
    model = context.get("model")
    max_val = context.get("max_val")
    point_weights = context.get("point_weights")
    target_cache = context.get("target_cache")
    if not criterion.region_weights:
        if isinstance(point_weights, torch.Tensor) or isinstance(target_cache, TargetLossCache):
            loss_ctx: dict[str, Any] | torch.Tensor | None = {
                "max_val": max_val,
                "point_weights": point_weights,
                "target_cache": target_cache,
            }
        else:
            loss_ctx = max_val
        return criterion(y_pred, y_true, model=model, loss_context=loss_ctx)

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
            "max_val": (max_val[indices] if isinstance(max_val, torch.Tensor) else None),
            "point_weights": (point_weights[indices] if isinstance(point_weights, torch.Tensor) else None),
            "target_cache": (
                slice_target_cache(target_cache, indices) if isinstance(target_cache, TargetLossCache) else None
            ),
        }
        regional_loss = criterion(
            y_pred[indices],
            y_true[indices],
            model=None,
            loss_context=loss_context,
        )
        total_loss = total_loss + regional_loss * (len(indices) / len(y_pred))
    return criterion._apply_regularization_penalties(total_loss, model)


def clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot model state tensors without deepcopy Python overhead."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _maybe_pack_film_condition(
    model: nn.Module, cond: dict[str, torch.Tensor] | None
) -> dict[str, torch.Tensor] | torch.Tensor | None:
    """Pre-pack FiLM dict into a 2D tensor when no separate shortcut gen."""
    film_gen = getattr(model, "film_gen", None)
    if cond is not None and film_gen is not None and getattr(model, "shortcut_film_gen", None) is None:
        return film_gen.pack_condition(cond)
    return cond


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
    y_dev = dataset.y.to(device)
    target_cache = criterion.prepare_target_loss_cache(y_dev, max_val=None, point_weights=None)
    return {
        "kind": "pair",
        "n": n_samples,
        "x": dataset.x.to(device),
        "y": y_dev,
        "energy": (dataset.energy.to(device) if dataset.energy is not None else None),
        "cond": _maybe_pack_film_condition(model, cond),
        "meta": dataset.metadata if criterion.region_weights else None,
        "target_cache": target_cache,
    }


def _resolve_patch_source_dataset(
    dataset: SpectrumPatchDataset,
) -> tuple[list[SpectrumPairDataset], list[int]]:
    """Return underlying SpectrumPairDatasets and cumulative row offsets."""
    cum_sizes: list[int] = []
    total = 0
    for fd in dataset.full_datasets:
        total += len(fd)
        cum_sizes.append(total)
    return dataset.full_datasets, cum_sizes


def _slice_tensor_clamped_halo(
    tensor: torch.Tensor,
    row_idx: int,
    start: int,
    end: int,
    halo: int,
) -> torch.Tensor:
    """Slice one sample row with edge-clamped halo neighbors."""
    seq_len = int(tensor.shape[-1])
    idx = torch.arange(start - halo, end + halo, dtype=torch.long, device=tensor.device).clamp(0, seq_len - 1)
    return tensor[row_idx, :, idx]


def _materialize_patches(
    dataset: SpectrumPatchDataset,
    full_datasets: list[SpectrumPairDataset],
    cum_sizes: list[int],
    device: torch.device,
    has_energy: bool,
    halo: int = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Pre-slice patches (with optional halo) into contiguous tensors."""
    import bisect

    n_patches = len(dataset.patch_indices)
    w_size = int(dataset.window_size)
    in_width = w_size + 2 * halo
    px = torch.empty((n_patches, 1, in_width), dtype=torch.float32, device=device)
    py = torch.empty((n_patches, 1, w_size), dtype=torch.float32, device=device)
    pe = torch.empty((n_patches, 1, in_width), dtype=torch.float32, device=device) if has_energy else None
    b_left = torch.empty(n_patches, dtype=torch.long, device=device) if halo > 0 else None
    b_right = torch.empty(n_patches, dtype=torch.long, device=device) if halo > 0 else None
    single_ds = len(full_datasets) == 1
    for out_i, (spec_idx, s, e) in enumerate(dataset.patch_indices):
        if single_ds:
            ds_idx, local_i = 0, spec_idx
        else:
            ds_idx = bisect.bisect_right(cum_sizes, spec_idx)
            prev = cum_sizes[ds_idx - 1] if ds_idx > 0 else 0
            local_i = spec_idx - prev
        fd = full_datasets[ds_idx]
        if halo > 0:
            px[out_i] = _slice_tensor_clamped_halo(fd.x, local_i, s, e, halo)
            assert b_left is not None and b_right is not None
            b_left[out_i] = halo - s
            b_right[out_i] = halo + (int(fd.x.shape[-1]) - 1) - s
        else:
            px[out_i] = fd.x[local_i, :, s:e]
        py[out_i] = fd.y[local_i, :, s:e]
        if pe is not None and fd.energy is not None:
            pe[out_i] = (
                _slice_tensor_clamped_halo(fd.energy, local_i, s, e, halo) if halo > 0 else fd.energy[local_i, :, s:e]
            )
    return px, py, pe, b_left, b_right


def _build_gather_patch_cache(
    dataset: SpectrumPatchDataset,
    full_datasets: list[SpectrumPairDataset],
    device: torch.device,
    has_energy: bool,
    halo: int = 0,
) -> dict[str, Any] | None:
    """Build vectorized 2D torch.gather cache when patches exceed memory cap."""
    lengths = {int(fd.x.shape[-1]) for fd in full_datasets}
    if len(lengths) != 1:
        return None
    full_ds = full_datasets[0] if len(full_datasets) == 1 else dataset.full_dataset
    if full_ds is None:
        return None
    seq_len = int(full_ds.x.shape[-1])
    w_size = int(dataset.window_size)
    spec_idx = torch.tensor([p[0] for p in dataset.patch_indices], dtype=torch.long, device=device)
    starts = torch.tensor([p[1] for p in dataset.patch_indices], dtype=torch.long, device=device)
    y_offsets = torch.arange(w_size, dtype=torch.long, device=device).unsqueeze(0)
    y_gather_idx = (starts.unsqueeze(1) + y_offsets).unsqueeze(1)
    x_offsets = torch.arange(-halo, w_size + halo, dtype=torch.long, device=device).unsqueeze(0)
    x_gather_idx = (starts.unsqueeze(1) + x_offsets).clamp(0, seq_len - 1).unsqueeze(1)
    b_left = (halo - starts) if halo > 0 else None
    b_right = (halo + (seq_len - 1) - starts) if halo > 0 else None
    return {
        "kind": "patch_gather",
        "full_x": full_ds.x.to(device),
        "full_y": full_ds.y.to(device),
        "full_energy": (full_ds.energy.to(device) if has_energy and full_ds.energy is not None else None),
        "spec_idx": spec_idx,
        "x_gather_idx": x_gather_idx,
        "y_gather_idx": y_gather_idx,
        "halo_b_left": b_left,
        "halo_b_right": b_right,
    }


def _prepare_patch_cache(
    dataset: SpectrumPatchDataset,
    model: nn.Module,
    criterion: SpectralLoss,
    device: torch.device,
    sw_patch_cache_max_mb: float = 512.0,
    use_context_halo: bool = True,
) -> dict[str, Any] | None:
    """Build materialized or torch.gather cache for single/multi-backed SW."""
    n_samples = len(dataset)
    full_datasets, cum_sizes = _resolve_patch_source_dataset(dataset)
    has_energy = all(fd.energy is not None for fd in full_datasets)
    halo = resolve_effective_halo_radius(model, use_context_halo)
    in_w = int(dataset.window_size) + 2 * halo
    bytes_per_patch = (in_w * (2 if has_energy else 1) + int(dataset.window_size)) * 4
    est_mb = (n_samples * bytes_per_patch) / (1024.0 * 1024.0)

    if est_mb <= sw_patch_cache_max_mb:
        px, py, pe, b_left, b_right = _materialize_patches(
            dataset, full_datasets, cum_sizes, device, has_energy, halo=halo
        )
        payload: dict[str, Any] = {
            "kind": "patch_materialized",
            "x": px,
            "y": py,
            "energy": pe,
            "halo_b_left": b_left,
            "halo_b_right": b_right,
        }
    else:
        gather_payload = _build_gather_patch_cache(dataset, full_datasets, device, has_energy, halo=halo)
        if gather_payload is None:
            return None
        payload = gather_payload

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
    max_vals_dev = dataset.max_vals.to(device)
    pw_dev = dataset.point_weights.to(device)
    target_cache = (
        criterion.prepare_target_loss_cache(payload["y"], max_val=max_vals_dev, point_weights=pw_dev)
        if payload["kind"] == "patch_materialized"
        else None
    )
    return {
        **payload,
        "n": n_samples,
        "max_vals": max_vals_dev,
        "point_weights": pw_dev,
        "cond": _maybe_pack_film_condition(model, cond),
        "meta": dataset.meta_list if criterion.region_weights else None,
        "target_cache": target_cache,
    }


def can_use_tensor_epoch_cache(dataset: Any) -> bool:
    """Return True when dataset is guaranteed to use the tensor epoch cache."""
    if dataset is None or len(dataset) == 0:
        return False
    if isinstance(dataset, (SpectrumPairDataset, MultiLengthSpectrumPairDataset)):
        return True
    return (
        isinstance(dataset, SpectrumPatchDataset)
        and len(dataset.full_datasets) >= 1
        and all(isinstance(fd, SpectrumPairDataset) for fd in dataset.full_datasets)
        and len({int(fd.x.shape[-1]) for fd in dataset.full_datasets}) == 1
    )


def prepare_tensor_epoch_cache(
    dataset: Any,
    model: nn.Module,
    criterion: SpectralLoss,
    device: torch.device,
    *,
    sw_patch_cache_max_mb: float = 512.0,
    use_context_halo: bool = True,
) -> dict[str, Any] | None:
    """Cache in-memory pair/patch tensors and FiLM cond, or return None."""
    if dataset is None or len(dataset) == 0:
        return None
    if isinstance(dataset, SpectrumPairDataset):
        return _prepare_pair_cache(dataset, model, criterion, device)
    if isinstance(dataset, MultiLengthSpectrumPairDataset):
        bucket_caches = [_prepare_pair_cache(fd, model, criterion, device) for fd in dataset.buckets]
        return {
            "kind": "multi_pair",
            "n": len(dataset),
            "buckets": bucket_caches,
        }
    if (
        isinstance(dataset, SpectrumPatchDataset)
        and len(dataset.full_datasets) >= 1
        and all(isinstance(fd, SpectrumPairDataset) for fd in dataset.full_datasets)
    ):
        return _prepare_patch_cache(
            dataset,
            model,
            criterion,
            device,
            sw_patch_cache_max_mb=sw_patch_cache_max_mb,
            use_context_halo=use_context_halo,
        )
    return None


def _slice_cond_and_meta(
    cond: dict[str, torch.Tensor] | torch.Tensor | None,
    meta: list[Any] | None,
    idx_tensor: torch.Tensor | None,
    start: int,
    end: int,
) -> tuple[dict[str, torch.Tensor] | torch.Tensor | None, list[Any] | None]:
    """Slice precomputed FiLM condition tensors and optional metadata list."""
    sel: slice | torch.Tensor = slice(start, end) if idx_tensor is None else idx_tensor
    if isinstance(cond, torch.Tensor):
        b_cond: dict[str, torch.Tensor] | torch.Tensor | None = cond[sel]
    elif cond is not None:
        b_cond = {k: (v[sel] if isinstance(v, torch.Tensor) else v) for k, v in cond.items()}
    else:
        b_cond = None
    if meta is None:
        return b_cond, None
    b_meta = meta[start:end] if idx_tensor is None else [meta[i] for i in idx_tensor.tolist()]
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
    torch.Tensor,
    HaloBounds | None,
]:
    """Slice or gather patch tensors, weights, and optional halo bounds."""
    sel: slice | torch.Tensor = slice(start, end) if idx_tensor is None else idx_tensor
    bl_all = cache.get("halo_b_left")
    br_all = cache.get("halo_b_right")
    halo_bounds: HaloBounds | None = (bl_all[sel], br_all[sel]) if bl_all is not None and br_all is not None else None
    pw = cache["point_weights"][sel]
    if cache["kind"] == "patch_materialized":
        e_all = cache["energy"]
        be = e_all[sel] if e_all is not None else None
        return cache["x"][sel], cache["y"][sel], be, cache["max_vals"][sel], pw, halo_bounds

    spec_sel = cache["spec_idx"][sel]
    x_idx = cache["x_gather_idx"][sel]
    y_idx = cache["y_gather_idx"][sel]
    bx = torch.gather(cache["full_x"][spec_sel], 2, x_idx)
    by = torch.gather(cache["full_y"][spec_sel], 2, y_idx)
    full_e = cache["full_energy"]
    be = torch.gather(full_e[spec_sel], 2, x_idx) if full_e is not None else None
    return bx, by, be, cache["max_vals"][sel], pw, halo_bounds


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
    dict[str, torch.Tensor] | torch.Tensor | None,
    list[Any] | None,
    torch.Tensor | None,
    HaloBounds | None,
    TargetLossCache | None,
]:
    """Slice one mini-batch directly from a precomputed pair or patch cache."""
    sel: slice | torch.Tensor = slice(start, end) if idx_tensor is None else idx_tensor
    b_cond, b_meta = _slice_cond_and_meta(cache["cond"], cache["meta"], idx_tensor, start, end)
    tcache_all = cache.get("target_cache")
    b_tcache = slice_target_cache(tcache_all, sel) if isinstance(tcache_all, TargetLossCache) else None
    if cache["kind"] == "pair":
        e_all = cache["energy"]
        be = e_all[sel] if e_all is not None else None
        return cache["x"][sel], cache["y"][sel], be, None, b_cond, b_meta, None, None, b_tcache

    bx, by, be, bmax, bpw, bhalo = _slice_patch_batch(cache, idx_tensor, start, end)
    return bx, by, be, bmax, b_cond, b_meta, bpw, bhalo, b_tcache


def _step_cached_batch(
    model: nn.Module,
    batch: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        dict[str, torch.Tensor] | torch.Tensor | None,
        list[Any] | None,
        torch.Tensor | None,
        HaloBounds | None,
        TargetLossCache | None,
    ],
    criterion: SpectralLoss,
    optimizer: torch.optim.Optimizer | None,
    pass_model: bool,
) -> tuple[float, int]:
    """Execute one forward/loss (and optional backward) cached batch step."""
    bx, by, be, bmax, bcond, bmeta, bpw, bhalo, b_tcache = batch
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    yp = forward_spectral_model(model, bx, cond=bcond, energy=be, halo_bounds=bhalo)
    loss = calculate_batch_loss(
        criterion,
        yp,
        by,
        {
            "model": model if pass_model else None,
            "max_val": bmax,
            "point_weights": bpw,
            "meta": bmeta,
            "target_cache": b_tcache,
        },
    )
    if optimizer is not None:
        loss.backward()
        optimizer.step()
    return loss.item(), len(bx)


def _run_multi_pair_cached_epoch(
    model: nn.Module,
    cache: dict[str, Any],
    criterion: SpectralLoss,
    optimizer: torch.optim.Optimizer | None,
    batch_size: int,
    pass_model: bool,
    *,
    generator: torch.Generator | None = None,
) -> float:
    """Run one epoch across length-bucketed dense pair caches."""
    is_train = optimizer is not None
    bucket_caches: list[dict[str, Any]] = cache["buckets"]
    # Build mini-batch descriptors inside each length bucket, then shuffle order.
    perms: list[torch.Tensor | None] = [
        torch.randperm(int(bc["n"]), generator=generator) if is_train else None for bc in bucket_caches
    ]
    descriptors: list[tuple[int, int, int]] = []
    for b_idx, bc in enumerate(bucket_caches):
        n_b = int(bc["n"])
        for start in range(0, n_b, batch_size):
            descriptors.append((b_idx, start, min(start + batch_size, n_b)))
    if is_train and len(descriptors) > 1:
        order = torch.randperm(len(descriptors), generator=generator).tolist()
        descriptors = [descriptors[i] for i in order]

    total_loss, seen = 0.0, 0
    grad_ctx = torch.enable_grad() if is_train else torch.inference_mode()
    with grad_ctx:
        for b_idx, start, end in descriptors:
            bc = bucket_caches[b_idx]
            perm = perms[b_idx]
            idx = perm[start:end] if perm is not None else None
            batch = _slice_cached_batch(bc, idx, start, end)
            loss_val, count = _step_cached_batch(model, batch, criterion, optimizer, pass_model)
            total_loss += loss_val * count
            seen += count
    return total_loss / seen


def run_cached_epoch(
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
    if cache["kind"] == "multi_pair":
        return _run_multi_pair_cached_epoch(
            model,
            cache,
            criterion,
            optimizer,
            batch_size,
            pass_model,
            generator=exec_ctx.get("generator"),
        )
    generator: torch.Generator | None = exec_ctx.get("generator")
    perm = torch.randperm(n_samples, generator=generator) if is_train else None
    total_loss, seen = 0.0, 0
    grad_ctx = torch.enable_grad() if is_train else torch.inference_mode()
    with grad_ctx:
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            idx = perm[start:end] if perm is not None else None
            batch = _slice_cached_batch(cache, idx, start, end)
            loss_val, count = _step_cached_batch(model, batch, criterion, optimizer, pass_model)
            total_loss += loss_val * count
            seen += count
    return total_loss / seen


def run_dataloader_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: SpectralLoss,
    exec_ctx: dict[str, Any],
) -> float:
    """Run one train or eval epoch iterating over a PyTorch DataLoader."""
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
            energy_dev = raw_e.to(device) if isinstance(raw_e, torch.Tensor) else None
            raw_pw = batch.get("point_weights")
            point_w = raw_pw.to(device) if isinstance(raw_pw, torch.Tensor) else None
            raw_hb = batch.get("halo_bounds")
            halo_bounds: HaloBounds | None = (
                (raw_hb[:, 0].to(device), raw_hb[:, 1].to(device)) if isinstance(raw_hb, torch.Tensor) else None
            )
            cond = build_batch_film_condition(model, batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            yp = forward_spectral_model(model, x, cond=cond, energy=energy_dev, halo_bounds=halo_bounds)
            loss = calculate_batch_loss(
                criterion,
                yp,
                y,
                {
                    "model": model if is_train else None,
                    "max_val": max_v,
                    "point_weights": point_w,
                    "meta": batch.get("meta"),
                },
            )
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(x)
            num_samples += len(x)
    if num_samples == 0:
        label = "Training" if is_train else "Validation"
        raise ValueError(f"{label} dataloader is empty.")
    return total_loss / num_samples


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None = None,
    criterion: SpectralLoss | None = None,
    config: dict[str, Any] | None = None,
) -> float:
    """Train the model for a single epoch."""
    cfg = config or {}
    opt = optimizer or cfg.get("optimizer")
    crit = criterion or cfg.get("criterion")
    if opt is None or crit is None:
        raise ValueError("train_one_epoch requires 'optimizer' and 'criterion'.")
    return run_dataloader_epoch(
        model,
        loader,
        crit,
        {"device": resolve_model_device(model, cfg), "optimizer": opt},
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: SpectralLoss,
    config: dict[str, Any] | None = None,
) -> float:
    """Evaluate model reconstruction loss on validation loader without L2."""
    return run_dataloader_epoch(model, loader, criterion, {"device": resolve_model_device(model, config)})


def _create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: dict[str, Any],
    learning_rate: float,
    min_learning_rate: float,
) -> ReduceLROnPlateau | CosineAnnealingLR | None:
    """Instantiate plateau or cosine LR scheduler, failing on unknown type."""
    if not bool(cfg.get("use_learning_rate_scheduler", True)):
        return None
    sched_type = str(cfg.get("scheduler_type", "plateau")).lower()
    if sched_type == "plateau":
        factor = float(cfg.get("learning_rate_reduce_factor", 0.9))
        patience = int(cfg.get("learning_rate_scheduler_patience", 10))
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=factor,
            patience=patience,
            min_lr=min_learning_rate,
        )
    if sched_type == "cosine":
        epochs = int(cfg.get("epochs", 100))
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_learning_rate)
    raise ValueError(f"Unknown scheduler_type {sched_type!r}. Expected 'plateau' or 'cosine'.")


def _collect_param_group_tensors(
    model: nn.Module,
) -> tuple[list[torch.Tensor], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Collect unique (conv_weights, other_params, film_params) lists."""
    film_map: dict[int, torch.nn.Parameter] = {}
    for mod in model.modules():
        if isinstance(mod, FiLMGenerator):
            for param in mod.parameters():
                film_map[id(param)] = param
    conv_map: dict[int, torch.Tensor] = {}
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d) and id(mod.weight) not in film_map:
            conv_map[id(mod.weight)] = mod.weight
    excluded_ids = set(film_map) | set(conv_map)
    other_map = {id(p): p for p in model.parameters() if id(p) not in excluded_ids}
    return list(conv_map.values()), list(other_map.values()), list(film_map.values())


def _build_film_param_group(
    film_params: list[torch.nn.Parameter],
    learning_rate: float,
    rel_lr: float,
    min_learning_rate: float,
) -> dict[str, Any]:
    """Build Adam param group for FiLM parameters with minimum LR check."""
    film_lr = learning_rate * rel_lr
    if film_lr < min_learning_rate:
        raise ValueError(
            f"Initial FiLM learning rate ({film_lr:.2e}) "
            f"is lower than min_learning_rate ({min_learning_rate:.2e}). "
            "Increase 'learning_rate' or 'relative_learning_rate', or "
            "decrease 'min_learning_rate'."
        )
    return {"params": film_params, "lr": film_lr, "weight_decay": 0.0}


def _partition_optimizer_param_groups(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    rel_lr: float,
    min_learning_rate: float,
) -> list[dict[str, Any]]:
    """Split parameters into (Conv1d L2 / Other / FiLM) Adam groups."""
    conv_weights, other_params, film_params = _collect_param_group_tensors(model)
    param_groups: list[dict[str, Any]] = []
    if conv_weights:
        param_groups.append({"params": conv_weights, "lr": learning_rate, "weight_decay": weight_decay})
    if other_params:
        param_groups.append({"params": other_params, "lr": learning_rate, "weight_decay": 0.0})
    if film_params:
        param_groups.append(_build_film_param_group(film_params, learning_rate, rel_lr, min_learning_rate))
    return param_groups


def can_fold_conv_l2_into_adam(model: nn.Module) -> bool:
    """Return True when model L2 penalty is strictly non-FiLM Conv1d.weight."""
    if not isinstance(model, BaseSpectralModel1D):
        return False
    if type(model).get_l2_regularization is BaseSpectralModel1D.get_l2_regularization:
        return True
    backbone = getattr(model, "backbone", None)
    return bool(getattr(model, "_delegates_conv1d_l2", False)) and (
        isinstance(backbone, BaseSpectralModel1D)
        and type(backbone).get_l2_regularization is BaseSpectralModel1D.get_l2_regularization
    )


def fold_conv_l2_for_adam(
    model: nn.Module,
    criterion: SpectralLoss,
    opt_cfg: dict[str, Any],
) -> tuple[SpectralLoss, dict[str, Any]]:
    """Fold Conv1d-only L2 into Adam weight_decay=2*l2_weight without double-counting."""
    import copy

    l2_weight = float(getattr(criterion, "l2_weight", 0.0))
    if l2_weight <= 0.0 or float(opt_cfg.get("weight_decay", 0.0)) != 0.0:
        return criterion, opt_cfg
    if not can_fold_conv_l2_into_adam(model):
        return criterion, opt_cfg
    folded_criterion = copy.copy(criterion)
    folded_criterion.l2_weight = 0.0
    folded_criterion._folded_l2_weight = l2_weight
    return folded_criterion, {**opt_cfg, "weight_decay": 2.0 * l2_weight}


def _compute_folded_l2_logging_penalty(model: nn.Module, criterion: SpectralLoss) -> float:
    """Return detached Conv1d L2 penalty folded into Adam for loss logging."""
    folded_l2_weight = float(getattr(criterion, "_folded_l2_weight", 0.0))
    if folded_l2_weight <= 0.0:
        return 0.0
    l2_hook = getattr(model, "get_l2_regularization", None)
    if not callable(l2_hook):
        return 0.0
    with torch.no_grad():
        return float(folded_l2_weight * l2_hook().detach().item())


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: dict[str, Any],
) -> tuple[torch.optim.Optimizer, ReduceLROnPlateau | CosineAnnealingLR | None]:
    """Configure unified 3-group Adam optimizer (Conv L2 / Other / FiLM) and LR schedule."""
    learning_rate = float(config["learning_rate"])
    min_learning_rate = float(config["min_learning_rate"])
    weight_decay = float(config.get("weight_decay", 0.0))
    raw_film_cfg = config.get("film_config")
    film_cfg = raw_film_cfg if isinstance(raw_film_cfg, dict) else {}
    raw_rel_lr = config.get(
        "relative_learning_rate",
        film_cfg.get("relative_learning_rate", 0.1),
    )
    rel_lr = 0.1 if raw_rel_lr is None else float(raw_rel_lr)
    param_groups = _partition_optimizer_param_groups(model, learning_rate, weight_decay, rel_lr, min_learning_rate)
    optimizer = torch.optim.Adam(
        param_groups if param_groups else [{"params": list(model.parameters()), "lr": learning_rate}],
        lr=learning_rate,
        weight_decay=0.0,
        foreach=True,
    )
    scheduler = _create_lr_scheduler(optimizer, config, learning_rate, min_learning_rate)
    return optimizer, scheduler


def _step_scheduler(
    scheduler: ReduceLROnPlateau | CosineAnnealingLR | None,
    optimizer: torch.optim.Optimizer,
    mon_loss: float,
    epoch: int,
    has_val: bool,
    verbose: bool,
) -> bool:
    """Step LR scheduler and return True when plateau reduced LR."""
    if scheduler is None:
        return False
    prev_lr = optimizer.param_groups[0]["lr"]
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(mon_loss)
        cur_lr = optimizer.param_groups[0]["lr"]
        if cur_lr >= prev_lr:
            return False
        if verbose:
            lbl = "Val Loss" if has_val else "Train Loss"
            print(f"Epoch {epoch:3d}: ReduceLROnPlateau reduced LR from {prev_lr:.2e} to {cur_lr:.2e} ({lbl}).")
        return True
    scheduler.step()
    return False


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
    v_str = format_loss_log10(val_loss) if has_val else f"{tr_str} (No validation set; monitoring Train Loss)"
    print(f"Epoch {epoch:3d}/{epochs:3d} - Train Loss: {tr_str}, Val Loss: {v_str}")


def _eval_validation_loss(
    model: nn.Module,
    val_loader: DataLoader | None,
    val_cache: dict[str, Any] | None,
    criterion: SpectralLoss,
    ctx: dict[str, Any],
) -> float:
    """Evaluate validation loss via custom hook, tensor cache, or loader."""
    val_eval_fn: Callable[[nn.Module], float] | None = ctx.get("val_eval_fn")
    if val_eval_fn is not None:
        return float(val_eval_fn(model))
    if not ctx["has_val"]:
        return float("nan")
    if val_cache is not None:
        return run_cached_epoch(model, val_cache, criterion, ctx["val_ctx"])
    if val_loader is None:
        return float("nan")
    return evaluate(model, val_loader, criterion, config={"device": ctx["device"]})


def _init_training_caches(
    model: nn.Module,
    criterion: SpectralLoss,
    device: torch.device,
    config: dict[str, Any],
    has_val: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Build contiguous tensor caches for train and optional val splits."""
    cap_mb = float(config.get("sw_patch_cache_max_mb", 512.0))
    use_context_halo = bool(config.get("use_sliding_window_context_halo", True))
    train_cache = prepare_tensor_epoch_cache(
        config.get("train_dataset"),
        model,
        criterion,
        device,
        sw_patch_cache_max_mb=cap_mb,
        use_context_halo=use_context_halo,
    )
    should_cache_val = has_val and config.get("val_eval_fn") is None
    val_cache = (
        prepare_tensor_epoch_cache(
            config.get("val_dataset"),
            model,
            criterion,
            device,
            sw_patch_cache_max_mb=cap_mb,
            use_context_halo=use_context_halo,
        )
        if should_cache_val
        else None
    )
    return train_cache, val_cache


def _run_train_epoch_step(
    model: nn.Module,
    train_loader: DataLoader | None,
    train_cache: dict[str, Any] | None,
    optimizer: torch.optim.Optimizer,
    criterion: SpectralLoss,
    train_ctx: dict[str, Any],
) -> float:
    """Run one training epoch using precomputed cache or DataLoader."""
    if train_cache is not None:
        return run_cached_epoch(model, train_cache, criterion, train_ctx)
    if train_loader is None:
        raise ValueError("train_loader is required when tensor epoch caching is unavailable.")
    return train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        config={"device": train_ctx["device"]},
    )


def _log_early_stopping(
    epoch: int,
    best_epoch: int,
    best_loss: float,
    has_val: bool,
    verbose: bool,
) -> None:
    """Print early-stopping summary when verbose logging is active."""
    if not verbose:
        return
    t_str = "best val_loss" if has_val else "best train_loss"
    print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}, {t_str}: {format_loss_log10(best_loss)})")


def _build_loop_contexts(
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    has_val: bool,
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assemble train and validation execution context dictionaries."""
    seed = config.get("seed")
    gen: torch.Generator | None = None
    if seed is not None and not isinstance(seed, bool):
        gen = torch.Generator()
        gen.manual_seed(int(seed))
    train_ctx = {
        "device": device,
        "optimizer": optimizer,
        "batch_size": batch_size,
        "generator": gen,
    }
    eval_ctx = {
        "device": device,
        "has_val": has_val,
        "val_eval_fn": config.get("val_eval_fn"),
        "val_ctx": {
            "device": device,
            "batch_size": batch_size,
            "pass_model_on_eval": bool(config.get("include_l2_in_val", False)),
        },
    }
    return train_ctx, eval_ctx


def _check_finite_mon_loss(mon_loss: float, epoch: int) -> bool:
    """Return True if loss is finite; otherwise warn and signal early stop."""
    if math.isfinite(mon_loss):
        return True
    warnings.warn(
        f"Training diverged at epoch {epoch} with NaN/Inf loss ({mon_loss}). Stopping early.",
        stacklevel=2,
    )
    return False


def _record_epoch_metrics(
    history: dict[str, list[float]],
    tr_loss: float,
    val_loss: float,
    optimizer: torch.optim.Optimizer,
    has_val: bool,
) -> float:
    """Append epoch metrics to history and return the monitored loss."""
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(val_loss)
    history["learning_rate"].append(optimizer.param_groups[0]["lr"])
    return val_loss if has_val else tr_loss


def run_training_loop(
    model: nn.Module,
    train_loader: DataLoader | None,
    val_loader: DataLoader | None,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau | CosineAnnealingLR | None,
    config: dict[str, Any],
) -> tuple[float, int, dict[str, list[float]]]:
    """Run shared epoch loop with early stopping and best-weight restore."""
    criterion: SpectralLoss = config["criterion"]
    epochs = int(config["epochs"])
    has_val = bool(config["has_val"])
    patience = int(config["patience"])
    device: torch.device = config["device"]
    verbose = bool(config.get("verbose", False))
    batch_size = int(config.get("batch_size", 16))
    reset_on_lr_drop = bool(config.get("reset_patience_on_lr_drop", True))

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "learning_rate": [],
    }
    best_loss, best_epoch, pat_count = float("inf"), 0, 0
    best_state: dict[str, torch.Tensor] | None = None

    # Precompute contiguous tensor and FiLM caches once before training.
    train_cache, val_cache = _init_training_caches(model, criterion, device, config, has_val)
    train_ctx, eval_ctx = _build_loop_contexts(device, optimizer, batch_size, has_val, config)

    # Iterate epochs with divergence guard, LR scheduling, and early stopping.
    with scoped_cpu_threads(4, cap_only=True):
        for epoch in range(1, epochs + 1):
            # Evaluate folded L2 pre-step to match unfolded per-batch forward L2 loss logging.
            folded_l2 = _compute_folded_l2_logging_penalty(model, criterion)
            tr_loss = _run_train_epoch_step(model, train_loader, train_cache, optimizer, criterion, train_ctx)
            tr_loss += folded_l2
            val_loss = _eval_validation_loss(model, val_loader, val_cache, criterion, eval_ctx)
            mon_loss = _record_epoch_metrics(history, tr_loss, val_loss, optimizer, has_val)

            if not _check_finite_mon_loss(mon_loss, epoch):
                break
            if mon_loss < best_loss:
                best_loss, best_epoch = mon_loss, epoch
                best_state = clone_state_dict(model)
                pat_count = 0
            else:
                pat_count += 1

            lr_dropped = _step_scheduler(scheduler, optimizer, mon_loss, epoch, has_val, verbose)
            if lr_dropped and reset_on_lr_drop:
                pat_count = 0
            _log_epoch_progress(epoch, epochs, tr_loss, val_loss, has_val, verbose)
            if patience > 0 and pat_count >= patience:
                _log_early_stopping(epoch, best_epoch, best_loss, has_val, verbose)
                break

    # Restore best checkpoint weights before returning.
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_loss, best_epoch, history
