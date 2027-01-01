"""True-context halo padding and boundary-exact Conv1d helpers.

Kept strictly independent of other ``models.*`` modules so every CNN
architecture can import these helpers without introducing import cycles.
"""

from collections import OrderedDict
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

HaloBounds = tuple[torch.Tensor, torch.Tensor]

_REFLECT_INDEX_CACHE_MAX = 256
_REFLECT_INDEX_CACHE: OrderedDict[
    tuple[int, int, str, tuple[int, ...], tuple[int, ...]],
    tuple[torch.Tensor, torch.Tensor | None],
] = OrderedDict()


def resolve_effective_halo_radius(model: nn.Module, use_context_halo: bool) -> int:
    """Return model context halo radius when enabled, else 0."""
    if not use_context_halo:
        return 0
    getter = getattr(model, "get_context_halo_radius", None)
    if callable(getter):
        return max(int(getter()), 0)
    return 0


def crop_center_halo(x: torch.Tensor, halo: int) -> torch.Tensor:
    """Crop ``halo`` points from both ends of the sequence dimension."""
    if halo <= 0:
        return x
    return x[..., halo : x.shape[-1] - halo]


def unwrap_conv1d(conv_module: nn.Module) -> nn.Conv1d:
    """Extract the underlying ``nn.Conv1d`` from a bare or padded layer."""
    if isinstance(conv_module, nn.Conv1d):
        return conv_module
    if isinstance(conv_module, nn.Sequential):
        for child in conv_module:
            if isinstance(child, nn.Conv1d):
                return child
    raise TypeError(f"Expected nn.Conv1d or nn.Sequential containing nn.Conv1d, got {type(conv_module).__name__}.")


def extract_batched_halo_patches(
    x_dev: torch.Tensor,
    start_indices: Sequence[int],
    window_size: int,
    halo: int,
) -> tuple[torch.Tensor, HaloBounds]:
    """Extract halo-extended patches ``(N * n_win, C, W + 2*halo)`` and bounds.

    Orders patches identically to ``patches.view(-1, C, W)`` (sample-major,
    then window index). Out-of-range slots receive finite edge-clamped values;
    convolution layers overwrite slots beyond ``(b_left, b_right)`` with true
    boundary reflection or zeros.
    """
    n_samples, n_channels, seq_len = x_dev.shape
    starts = torch.tensor(list(start_indices), dtype=torch.long, device=x_dev.device)
    offsets = torch.arange(-halo, window_size + halo, dtype=torch.long, device=x_dev.device)
    idx = (starts.unsqueeze(1) + offsets.unsqueeze(0)).clamp(0, seq_len - 1)
    gathered = x_dev[:, :, idx.reshape(-1)].view(n_samples, n_channels, len(start_indices), window_size + 2 * halo)
    patches = gathered.permute(0, 2, 1, 3).reshape(n_samples * len(start_indices), n_channels, window_size + 2 * halo)
    b_left = (halo - starts).repeat(n_samples)
    b_right = (halo + (seq_len - 1) - starts).repeat(n_samples)
    return patches, (b_left, b_right)


def _build_reflect_gather_map(
    seq_len: int,
    pad: int,
    padding_mode: str,
    b_left_vals: tuple[int, ...],
    b_right_vals: tuple[int, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build cached (index_map, valid_mask) for vectorized boundary padding."""
    cache_key = (seq_len, pad, padding_mode, b_left_vals, b_right_vals)
    if device.type == "cpu":
        cached = _REFLECT_INDEX_CACHE.get(cache_key)
        if cached is not None:
            _REFLECT_INDEX_CACHE.move_to_end(cache_key)
            return cached

    # Disable inference_mode so cached tensors stay valid for autograd training.
    with torch.inference_mode(False), torch.no_grad():
        n_batch = len(b_left_vals)
        base = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(n_batch, seq_len)
        b_left = torch.tensor(b_left_vals, dtype=torch.long, device=device).unsqueeze(1)
        b_right = torch.tensor(b_right_vals, dtype=torch.long, device=device).unsqueeze(1)
        idx = base.clone()
        zero_mask = torch.zeros((n_batch, seq_len), dtype=torch.bool, device=device)

        left_oob = (base < b_left) & (b_left > 0) & (b_left < seq_len)
        left_in_pad = left_oob & (base >= (b_left - pad))
        if bool(left_in_pad.any()):
            if padding_mode != "reflect":
                zero_mask |= left_in_pad
            else:
                ref_idx = 2 * b_left - base
                k = torch.minimum(torch.full_like(b_left, pad), b_left)
                can_ref = (b_left + k < seq_len) & ((b_right - b_left) >= pad)
                use_ref = left_in_pad & can_ref
                use_zero = left_in_pad & (~can_ref)
                idx = torch.where(use_ref, ref_idx.clamp(0, seq_len - 1), idx)
                zero_mask |= use_zero

        right_oob = (base > b_right) & (b_right >= 0) & (b_right < seq_len - 1)
        right_in_pad = right_oob & (base <= (b_right + pad))
        if bool(right_in_pad.any()):
            if padding_mode != "reflect":
                zero_mask |= right_in_pad
            else:
                ref_idx = 2 * b_right - base
                k = torch.minimum(torch.full_like(b_right, pad), seq_len - 1 - b_right)
                can_ref = (b_right - k >= 0) & ((b_right - b_left) >= pad)
                use_ref = right_in_pad & can_ref
                use_zero = right_in_pad & (~can_ref)
                idx = torch.where(use_ref, ref_idx.clamp(0, seq_len - 1), idx)
                zero_mask |= use_zero

        mask_out: torch.Tensor | None = zero_mask if bool(zero_mask.any()) else None
    result = (idx, mask_out)
    if device.type == "cpu":
        _REFLECT_INDEX_CACHE[cache_key] = result
        _REFLECT_INDEX_CACHE.move_to_end(cache_key)
        while len(_REFLECT_INDEX_CACHE) > _REFLECT_INDEX_CACHE_MAX:
            _REFLECT_INDEX_CACHE.popitem(last=False)
    return result


def enforce_true_boundary_padding(
    h: torch.Tensor,
    pad: int,
    bounds: HaloBounds,
    padding_mode: str,
) -> torch.Tensor:
    """Overwrite slots outside true boundaries via cached gather/mask maps."""
    if pad <= 0:
        return h
    b_left, b_right = bounds
    seq_len = h.shape[-1]
    left_active = (b_left > 0) & (b_left < seq_len)
    right_active = (b_right >= 0) & (b_right < seq_len - 1)
    if not bool(left_active.any()) and not bool(right_active.any()):
        return h

    b_left_vals = tuple(int(v) for v in b_left.detach().tolist())
    b_right_vals = tuple(int(v) for v in b_right.detach().tolist())
    idx_map, zero_mask = _build_reflect_gather_map(seq_len, pad, padding_mode, b_left_vals, b_right_vals, h.device)
    out = torch.gather(h, 2, idx_map.unsqueeze(1).expand(-1, h.shape[1], -1))
    if zero_mask is not None:
        out = out.masked_fill(zero_mask.unsqueeze(1), 0.0)
    return out


def apply_halo_conv1d(
    h: torch.Tensor,
    conv_module: nn.Module,
    bounds: HaloBounds,
    padding_mode: str,
) -> tuple[torch.Tensor, HaloBounds]:
    """Run unpadded Conv1d on halo buffer, enforcing true-boundary padding."""
    conv = unwrap_conv1d(conv_module)
    pad = (conv.kernel_size[0] - 1) * conv.dilation[0] // 2
    if pad == 0:
        out = F.conv1d(
            h,
            conv.weight,
            conv.bias,
            stride=conv.stride,
            dilation=conv.dilation,
            groups=conv.groups,
        )
        return out, bounds
    h_prep = enforce_true_boundary_padding(h, pad, bounds, padding_mode)
    out = F.conv1d(
        h_prep,
        conv.weight,
        conv.bias,
        stride=conv.stride,
        padding=0,
        dilation=conv.dilation,
        groups=conv.groups,
    )
    return out, (bounds[0] - pad, bounds[1] - pad)


def apply_length_preserving_halo_conv1d(
    h: torch.Tensor,
    conv_module: nn.Module,
    bounds: HaloBounds,
    padding_mode: str,
) -> torch.Tensor:
    """Enforce true-boundary padding before a length-preserving Conv1d."""
    conv = unwrap_conv1d(conv_module)
    pad = (conv.kernel_size[0] - 1) * conv.dilation[0] // 2
    h_prep = enforce_true_boundary_padding(h, pad, bounds, padding_mode)
    return conv_module(h_prep)
