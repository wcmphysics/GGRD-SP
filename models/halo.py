"""True-context halo padding and boundary-exact Conv1d helpers.

Kept strictly independent of other ``models.*`` modules so every CNN
architecture can import these helpers without introducing import cycles.
"""

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

HaloBounds = tuple[torch.Tensor, torch.Tensor]


def resolve_effective_halo_radius(
    model: nn.Module, use_context_halo: bool
) -> int:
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
    raise TypeError(
        "Expected nn.Conv1d or nn.Sequential containing nn.Conv1d, "
        f"got {type(conv_module).__name__}."
    )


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
    starts = torch.tensor(
        list(start_indices), dtype=torch.long, device=x_dev.device
    )
    offsets = torch.arange(
        -halo, window_size + halo, dtype=torch.long, device=x_dev.device
    )
    idx = (starts.unsqueeze(1) + offsets.unsqueeze(0)).clamp(0, seq_len - 1)
    gathered = x_dev[:, :, idx.reshape(-1)].view(
        n_samples, n_channels, len(start_indices), window_size + 2 * halo
    )
    patches = gathered.permute(0, 2, 1, 3).reshape(
        n_samples * len(start_indices), n_channels, window_size + 2 * halo
    )
    b_left = (halo - starts).repeat(n_samples)
    b_right = (halo + (seq_len - 1) - starts).repeat(n_samples)
    return patches, (b_left, b_right)


def _fill_left_boundary(
    out: torch.Tensor,
    src: torch.Tensor,
    bl_int: int,
    pad: int,
    br_t: torch.Tensor,
    mask: torch.Tensor,
    padding_mode: str,
) -> None:
    """Populate out-of-range slots strictly to the left of true index ``bl``."""
    k = min(pad, bl_int)
    if k <= 0:
        return
    if padding_mode != "reflect":
        out[mask, :, bl_int - k : bl_int] = 0.0
        return
    seq_len = src.shape[-1]
    can_reflect = (bl_int + k < seq_len) & ((br_t - bl_int) >= pad)
    ref_mask = mask & can_reflect
    zero_mask = mask & (~can_reflect)
    if bool(ref_mask.any()):
        out[ref_mask, :, bl_int - k : bl_int] = src[
            ref_mask, :, bl_int + 1 : bl_int + 1 + k
        ].flip(-1)
    if bool(zero_mask.any()):
        out[zero_mask, :, bl_int - k : bl_int] = 0.0


def _fill_right_boundary(
    out: torch.Tensor,
    src: torch.Tensor,
    br_int: int,
    pad: int,
    bl_t: torch.Tensor,
    mask: torch.Tensor,
    padding_mode: str,
) -> None:
    """Populate out-of-range slots strictly to the right of index ``br``."""
    seq_len = src.shape[-1]
    k = min(pad, seq_len - 1 - br_int)
    if k <= 0:
        return
    if padding_mode != "reflect":
        out[mask, :, br_int + 1 : br_int + 1 + k] = 0.0
        return
    can_reflect = (br_int - k >= 0) & ((br_int - bl_t) >= pad)
    ref_mask = mask & can_reflect
    zero_mask = mask & (~can_reflect)
    if bool(ref_mask.any()):
        out[ref_mask, :, br_int + 1 : br_int + 1 + k] = src[
            ref_mask, :, br_int - k : br_int
        ].flip(-1)
    if bool(zero_mask.any()):
        out[zero_mask, :, br_int + 1 : br_int + 1 + k] = 0.0


def enforce_true_boundary_padding(
    h: torch.Tensor,
    pad: int,
    bounds: HaloBounds,
    padding_mode: str,
) -> torch.Tensor:
    """Overwrite slots outside true boundaries with reflect or zero padding."""
    if pad <= 0:
        return h
    b_left, b_right = bounds
    seq_len = h.shape[-1]
    left_active = (b_left > 0) & (b_left < seq_len)
    right_active = (b_right >= 0) & (b_right < seq_len - 1)
    if not bool(left_active.any()) and not bool(right_active.any()):
        return h

    out = h.clone()
    if bool(left_active.any()):
        for bl_val in torch.unique(b_left[left_active]).tolist():
            bl_int = int(bl_val)
            mask = b_left == bl_val
            _fill_left_boundary(
                out, h, bl_int, pad, b_right, mask, padding_mode
            )
    if bool(right_active.any()):
        for br_val in torch.unique(b_right[right_active]).tolist():
            br_int = int(br_val)
            mask = b_right == br_val
            _fill_right_boundary(
                out, h, br_int, pad, b_left, mask, padding_mode
            )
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
