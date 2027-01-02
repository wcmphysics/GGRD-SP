"""Shared neural network layers, padding, and validation utilities."""

import copy
import math
import warnings
from typing import Any, Self

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from models.film import FiLMGenerator, compute_film_l2_reg
from schemas.model_specs import INTENSITY_COUPLED_FILM_KEYS


class SafeReflectionPad1d(nn.Module):
    """Dynamically applies boundary-excluded mirror reflection padding.

    Uses ``F.pad(..., mode="reflect")`` when ``L > pad``, exact periodic
    mirror indexing matching ``np.pad(..., mode="reflect")`` when
    ``1 < L <= pad``, replicate padding when ``L == 1``, and raises
    ``ValueError`` when ``L == 0``.

    Parameters
    ----------
    pad : int
        Number of padding elements applied to both boundaries.
    """

    def __init__(self, pad: int) -> None:
        super().__init__()
        self.pad = int(pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply safe symmetric mirror padding along the sequence dimension."""
        seq_len = int(x.shape[-1])
        if seq_len == 0:
            raise ValueError(
                f"SafeReflectionPad1d requires sequence length >= 1, got shape {tuple(x.shape)} (pad={self.pad})."
            )
        if self.pad == 0:
            return x
        if seq_len > self.pad:
            return F.pad(x, (self.pad, self.pad), mode="reflect")
        if seq_len == 1:
            return F.pad(x, (self.pad, self.pad), mode="replicate")
        # Periodic mirror reflection matching numpy mode="reflect" (scipy mode="mirror").
        period = 2 * (seq_len - 1)
        coords = torch.arange(-self.pad, seq_len + self.pad, device=x.device) % period
        idx = torch.where(coords < seq_len, coords, period - coords)
        return x.index_select(-1, idx)


class SafeBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d that safely handles single-element tensors.

    When batch_size * length <= 1 during training (such as following
    global average pooling when batch_size == 1 or on the trailing batch
    of a dataset), PyTorch's standard BatchNorm raises ValueError
    because sample variance is undefined. This class falls back to
    running statistics (eval mode) without throwing an exception.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply batch normalization with single-element fallback."""
        if self.training and (x.size(0) * x.size(-1) <= 1) and self.running_mean is not None:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=0.1 if self.momentum is None else self.momentum,
                eps=self.eps,
            )
        return super().forward(x)


def _extract_and_clamp_shortcut_gain(
    shortcut_mods: list[tuple[torch.Tensor, torch.Tensor]],
    model_name: str,
) -> torch.Tensor:
    """Extract scalar shortcut gain gamma_out with finite check and softplus clamping."""
    gamma_out, _ = shortcut_mods[0]
    if not torch.isfinite(gamma_out).all():
        finite_vals = gamma_out[torch.isfinite(gamma_out)]
        nonfinite_count = int((~torch.isfinite(gamma_out)).sum().item())
        stats = (
            f"min={finite_vals.min().item():.4g}, max={finite_vals.max().item():.4g}"
            if finite_vals.numel() > 0
            else "no finite values"
        )
        raise ValueError(
            f"Non-finite shortcut gain gamma_out detected in {model_name}: "
            f"shape={tuple(gamma_out.shape)}, nonfinite_count={nonfinite_count}, {stats}."
        )
    if (gamma_out >= 0.0).all():
        return gamma_out

    warnings.warn(
        f"Negative shortcut scaling detected in {model_name}; "
        "applying softplus to gamma_out to prevent dead-gradient freeze.",
        UserWarning,
        stacklevel=3,
    )
    return torch.where(gamma_out >= 0.0, gamma_out, F.softplus(gamma_out))


class BaseSpectralModel1D(nn.Module):
    """Base class for 1D sequence-to-sequence spectral neural network models."""

    supports_sliding_window: bool = True
    supports_energy_input_channels: bool = True
    accepts_energy: bool = False
    requires_energy: bool = False
    accepts_halo_bounds: bool = False
    film_gen: FiLMGenerator | None
    shortcut_film_gen: FiLMGenerator | None

    def get_context_halo_radius(self) -> int:
        """Return multi-layer receptive-field halo radius per patch side."""
        return 0

    def _init_film_shortcut(self, cfg: dict[str, Any]) -> None:
        """Initialize optional FiLM-scaled global shortcut generator."""
        self.film_shortcut = bool(cfg.get("film_shortcut", False))
        self.film_internal_layers = bool(cfg.get("film_internal_layers", True))
        if not self.film_shortcut:
            self.shortcut_film_gen: FiLMGenerator | None = None
            return
        if not getattr(self, "shortcut", True):
            raise ValueError(f"{type(self).__name__} with film_shortcut=True requires shortcut=True.")
        if not getattr(self, "use_film", False):
            raise ValueError(f"{type(self).__name__} with film_shortcut=True requires use_film=True.")
        if not self.film_internal_layers:
            self.film_gen = None
        self.shortcut_film_gen = FiLMGenerator(
            [1],
            config=cfg,
            scale_only=bool(getattr(self, "_film_scale_only", False)),
        )

    def _apply_shortcut(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
        shortcut_cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply disabled, identity, or FiLM-scaled global shortcut."""
        if not getattr(self, "shortcut", True):
            return delta
        shortcut_gen = getattr(self, "shortcut_film_gen", None)
        if not getattr(self, "film_shortcut", False) or shortcut_gen is None:
            return x + delta
        if shortcut_cond is not None:
            eff_cond: dict[str, torch.Tensor] | torch.Tensor = shortcut_cond
        elif cond is None or not isinstance(cond, dict):
            got_type = type(cond).__name__ if cond is not None else "None"
            raise ValueError(
                f"{type(self).__name__} with film_shortcut=True requires a "
                f"metadata conditioning dictionary 'cond', got {got_type}."
            )
        elif "region_energy_bounds" in cond and shortcut_gen.encode_energy:
            eff_cond = dict(cond)
            eff_cond["energy_bounds"] = cond["region_energy_bounds"]
        else:
            eff_cond = cond

        shortcut_mods = shortcut_gen(eff_cond)
        gamma_out = _extract_and_clamp_shortcut_gain(shortcut_mods, type(self).__name__)
        return (gamma_out.unsqueeze(-1) * x) + delta

    def validate_input(self, x: torch.Tensor, name: str | None = None) -> None:
        """Ensure input tensor has shape (batch_size, 1, seq_len)."""
        validate_3d_spectrum_tensor(x, name=name)

    def get_l2_regularization(self) -> torch.Tensor:
        """Compute the sum of squared weights for conv layers."""
        return compute_conv1d_l2_reg(self)

    def get_film_l2_regularization(self) -> torch.Tensor:
        """Compute sum of squared linear weights across unique FiLM modules."""
        return compute_film_l2_reg(self)

    def compute_conv1d_l2_reg(self) -> torch.Tensor:
        """Alias for get_l2_regularization."""
        return compute_conv1d_l2_reg(self)

    def fuse_for_eval(self) -> Self:
        """Return an eval-mode copy with sequential Conv1d+BatchNorm fused."""
        fused = copy.deepcopy(self)
        fused.eval()
        _fuse_conv_bn_pairs_in_place(fused)
        return fused


def fuse_conv_bn_module(conv_module: nn.Module, bn_module: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Fuse a bare or (pad, Conv1d) Sequential with BatchNorm1d."""
    if not isinstance(bn_module, nn.BatchNorm1d):
        return conv_module, bn_module
    if getattr(bn_module, "running_mean", None) is None or getattr(bn_module, "running_var", None) is None:
        return conv_module, bn_module
    if isinstance(conv_module, nn.Conv1d):
        return fuse_conv_bn_eval(conv_module, bn_module), nn.Identity()
    if isinstance(conv_module, nn.Sequential) and len(conv_module) == 2 and isinstance(conv_module[1], nn.Conv1d):
        conv_module[1] = fuse_conv_bn_eval(conv_module[1], bn_module)
        return conv_module, nn.Identity()
    return conv_module, bn_module


def maybe_fuse_model_for_eval[ModuleT: nn.Module](model: ModuleT, device: torch.device) -> ModuleT:
    """Return an eval-mode model, fusing Conv1d+BatchNorm1d copies when present."""
    model.eval()
    has_conv = any(isinstance(m, nn.Conv1d) for m in model.modules())
    has_bn = any(isinstance(m, nn.BatchNorm1d) for m in model.modules())
    fuse_fn = getattr(model, "fuse_for_eval", None)
    if has_conv and has_bn and callable(fuse_fn):
        fused: ModuleT = fuse_fn()
        return fused.to(device)
    return model.to(device)


def _fuse_conv_bn_pairs_in_place(module: nn.Module) -> None:
    """Recursively fuse adjacent (Conv1d, BatchNorm1d) pairs in nn.Sequential."""
    for child in module.children():
        _fuse_conv_bn_pairs_in_place(child)
        if not isinstance(child, nn.Sequential) or len(child) < 2:
            continue
        for idx in range(len(child) - 1):
            fused_conv, fused_bn = fuse_conv_bn_module(child[idx], child[idx + 1])
            child[idx] = fused_conv
            child[idx + 1] = fused_bn


def validate_positive_int(val: Any, name: str, min_val: int = 1) -> int:
    """Validate that a value is an integer (not bool) >= min_val."""
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def validate_odd_kernel_size(val: Any, max_allowed: int | None = None) -> int:
    """Validate that kernel_size is a positive odd integer within bounds."""
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0 or val % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {val!r}")
    if max_allowed is not None and val > max_allowed:
        raise ValueError(f"kernel_size ({val}) cannot be larger than window_size / n_points ({max_allowed}).")
    return val


def validate_common_model_config(
    cfg: dict[str, Any],
    n_points: int,
) -> int:
    """Return maximum allowed kernel size bounded by n_points and window size.

    Returns the maximum allowed kernel size bounded by n_points and any
    explicit window_size override.
    """
    explicit_ws = cfg.get("window_size_choice", cfg.get("window_size"))
    return min(n_points, explicit_ws) if explicit_ws is not None else n_points


def validate_3d_spectrum_tensor(x: torch.Tensor, name: str | None = None) -> None:
    """Ensure input tensor has shape (batch_size, 1, seq_len)."""
    if x.dim() != 3 or x.size(1) != 1:
        if name is not None:
            raise ValueError(f"{name} must have shape (batch, 1, seq_len), got {tuple(x.shape)}")
        raise ValueError(f"Expected 3D tensor of shape (batch, 1, seq_len), got shape {tuple(x.shape)}")


def build_conv1d_layer(
    channels: tuple[int, int],
    kernel_size: int,
    dilation: int = 1,
    padding_mode: str = "reflect",
    bias: bool = True,
) -> nn.Module:
    """Build a 1D conv layer with safe symmetric padding."""
    in_channels, out_channels = channels
    validate_odd_kernel_size(kernel_size)
    if dilation < 1:
        raise ValueError(f"dilation must be a positive integer, got {dilation}")
    pad = (kernel_size - 1) * dilation // 2
    if pad > 0 and padding_mode == "reflect":
        return nn.Sequential(
            SafeReflectionPad1d(pad),
            nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, bias=bias),
        )
    return nn.Conv1d(
        in_channels,
        out_channels,
        kernel_size,
        dilation=dilation,
        padding=pad,
        bias=bias,
    )


def _get_cached_conv1d_weights(module: nn.Module) -> tuple[torch.Tensor, ...]:
    """Return cached tuple of trainable Conv1d weight tensors on module."""
    cached = getattr(module, "_cached_conv1d_l2_state", None)
    if cached is not None:
        all_weights, grad_flags, trainable = cached
        cur_flags = tuple(w.requires_grad for w in all_weights)
        if cur_flags == grad_flags:
            return trainable
        trainable = tuple(w for w in all_weights if w.requires_grad)
        object.__setattr__(
            module,
            "_cached_conv1d_l2_state",
            (all_weights, cur_flags, trainable),
        )
        return trainable

    all_weights = tuple(m.weight for m in module.modules() if isinstance(m, nn.Conv1d))
    grad_flags = tuple(w.requires_grad for w in all_weights)
    trainable = tuple(w for w in all_weights if w.requires_grad)
    object.__setattr__(module, "_cached_conv1d_l2_state", (all_weights, grad_flags, trainable))
    return trainable


def compute_conv1d_l2_reg(module: nn.Module) -> torch.Tensor:
    """Compute sum of squared Conv1d weights for L2 regularization."""
    weights = _get_cached_conv1d_weights(module)
    if not weights:
        device = next((p.device for p in module.parameters()), torch.device("cpu"))
        return torch.tensor(0.0, device=device)
    norms = torch._foreach_norm(weights)
    return torch.stack([n * n for n in norms]).sum()


def resolve_optional_bool(cfg: dict[str, Any], key: str, default: bool) -> bool:
    """Resolve an optional boolean config key, falling back when None."""
    val = cfg.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValueError(f"{key} must be a boolean, got {val!r}.")
    return val


def validate_positive_finite_float(val: Any, name: str) -> float:
    """Validate that a value is a finite positive float (not bool)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite positive float, got {val!r}.")
    num = float(val)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {val!r}.")
    return num


def validate_non_negative_finite_float(val: Any, name: str) -> float:
    """Validate that a value is a finite non-negative float (not bool)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0.0, got {val!r}.")
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0.0, got {val!r}.")
    return num


def validate_and_format_energy(
    energy: torch.Tensor | None,
    x: torch.Tensor,
    model_name: str,
    active_desc: str,
) -> torch.Tensor:
    """Validate binding-energy tensor and return 2D tensor of shape (B, L)."""
    if energy is None:
        raise ValueError(
            f"{model_name} requires binding-energy tensor 'energy' "
            f"when {active_desc}, got None. Expected shape "
            f"({x.shape[0]}, {x.shape[-1]}) or ({x.shape[0]}, 1, {x.shape[-1]})."
        )
    if not isinstance(energy, torch.Tensor):
        raise TypeError(f"energy must be a torch.Tensor, got {type(energy).__name__}.")
    b_size, _, seq_len = x.shape
    if energy.dim() == 2 and energy.shape == (b_size, seq_len):
        e_2d = energy
    elif energy.dim() == 3 and energy.shape == (b_size, 1, seq_len):
        e_2d = energy.squeeze(1)
    else:
        raise ValueError(
            f"energy must have shape ({b_size}, {seq_len}) or ({b_size}, 1, {seq_len}), got {tuple(energy.shape)}."
        )
    e_2d = e_2d.to(device=x.device, dtype=x.dtype)
    if not torch.isfinite(e_2d).all():
        raise ValueError("energy tensor contains non-finite (NaN/Inf) values.")
    return e_2d


def _fix_clamped_energy_gradient(
    step_e: torch.Tensor,
    e_2d: torch.Tensor,
    halo_bounds: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Restore one-sided dE at true boundaries inside edge-clamped halo buffers."""
    b_left, b_right = halo_bounds
    seq_len = e_2d.shape[-1]
    left_active = (b_left > 0) & (b_left < seq_len - 1)
    right_active = (b_right > 0) & (b_right < seq_len - 1)
    if not bool(left_active.any()) and not bool(right_active.any()):
        return step_e
    out = step_e.clone()
    if bool(left_active.any()):
        for bl_val in torch.unique(b_left[left_active]).tolist():
            bl = int(bl_val)
            m = b_left == bl_val
            out[m, 0, bl] = e_2d[m, bl + 1] - e_2d[m, bl]
    if bool(right_active.any()):
        for br_val in torch.unique(b_right[right_active]).tolist():
            br = int(br_val)
            m = b_right == br_val
            out[m, 0, br] = e_2d[m, br] - e_2d[m, br - 1]
    return out


def build_energy_stem_input(
    x: torch.Tensor,
    energy_2d: torch.Tensor,
    energy_scale_ev: float,
    halo_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Concatenate [intensity, E_B / energy_scale_ev, dE_B] into (B, 3, L)."""
    scale = validate_positive_finite_float(energy_scale_ev, "energy_scale_ev")
    scaled_e = (energy_2d / scale).unsqueeze(1)
    if energy_2d.shape[-1] <= 1:
        step_e = torch.zeros_like(x)
    else:
        step_e = torch.gradient(energy_2d, dim=-1)[0].unsqueeze(1)
        if halo_bounds is not None:
            step_e = _fix_clamped_energy_gradient(step_e, energy_2d, halo_bounds)
    return torch.cat([x, scaled_e, step_e], dim=1)


def prepare_energy_stem_input(
    x: torch.Tensor,
    energy: torch.Tensor | None,
    *,
    use_energy_input_channels: bool,
    energy_scale_ev: float,
    model_name: str,
    halo_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Return (B, 3, L) coordinate stem when enabled, else 1-channel x."""
    if not use_energy_input_channels:
        return x
    e_2d = validate_and_format_energy(energy, x, model_name, "use_energy_input_channels=True")
    return build_energy_stem_input(x, e_2d, energy_scale_ev, halo_bounds=halo_bounds)


def resolve_model_device(
    model: nn.Module | None = None,
    config: dict[str, Any] | None = None,
    *,
    enforce_cpu: bool = False,
    context_label: str = "Execution",
) -> torch.device:
    """Resolve target execution device and optionally enforce CPU-only rule."""
    raw_dev = (config or {}).get("device")
    if raw_dev is None and model is not None:
        raw_dev = next((p.device for p in model.parameters()), "cpu")
    device = torch.device(raw_dev or "cpu")
    if enforce_cpu and device.type != "cpu":
        raise ValueError(f"{context_label} device {str(device)!r} is unsupported; expected a CPU device.")
    return device


def model_encodes_energy(model: nn.Module) -> bool:
    """Return True if either internal or shortcut FiLM encodes energy."""
    return any(
        bool(getattr(gen, "encode_energy", False))
        for gen in (
            getattr(model, "film_gen", None),
            getattr(model, "shortcut_film_gen", None),
        )
        if gen is not None
    )


def forward_spectral_model(
    model: nn.Module,
    x: torch.Tensor,
    cond: dict[str, torch.Tensor] | torch.Tensor | None = None,
    energy: torch.Tensor | None = None,
    halo_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Invoke model forward pass with optional FiLM, energy, and halo."""
    kwargs: dict[str, Any] = {}
    if getattr(model, "accepts_energy", False):
        kwargs["energy"] = energy
    if halo_bounds is not None and getattr(model, "accepts_halo_bounds", False):
        kwargs["halo_bounds"] = halo_bounds
    if cond is not None or kwargs:
        return model(x, cond=cond, **kwargs)
    return model(x)


def apply_film_modulation(
    features: torch.Tensor,
    modulation: tuple[torch.Tensor, torch.Tensor],
    *,
    scale_only: bool = False,
) -> torch.Tensor:
    """Apply FiLM scale (and optional shift) modulation to a (B, C, L) feature map."""
    gamma, beta = modulation
    if scale_only:
        return gamma.unsqueeze(-1) * features
    return gamma.unsqueeze(-1) * features + beta.unsqueeze(-1)


def build_conv_norm_act_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 1,
    dilation: int = 1,
    padding_mode: str = "reflect",
    use_batch_norm: bool = True,
    dropout: float = 0.0,
    bias: bool = True,
) -> nn.Sequential:
    """Build a Conv1d-SafeBatchNorm1d-ReLU sequential block with optional dropout."""
    conv = (
        nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)
        if kernel_size == 1
        else build_conv1d_layer(
            (in_channels, out_channels),
            kernel_size=kernel_size,
            dilation=dilation,
            padding_mode=padding_mode,
            bias=bias,
        )
    )
    bn = SafeBatchNorm1d(out_channels) if use_batch_norm else nn.Identity()
    drop = [nn.Dropout(dropout)] if dropout > 0.0 else []
    return nn.Sequential(conv, bn, nn.ReLU(inplace=True), *drop)


def validate_no_sliding_window(cfg: dict[str, Any], model_label: str) -> None:
    """Reject sliding-window mode for full-spectrum multi-field-of-view models."""
    if bool(cfg.get("use_sliding_window", False)):
        raise ValueError(
            f"Sliding window mode (use_sliding_window=True) is not supported "
            f"for {model_label}. Multi-field-of-view architectures process "
            "full regional spectra directly."
        )


def validate_1homo_model_config(
    cfg: dict[str, Any],
    model_label: str,
    *,
    check_batch_norm: bool = True,
    check_energy_channels: bool = True,
) -> None:
    """Enforce strict 1-homogeneity constraints on model configuration."""
    if check_energy_channels and resolve_optional_bool(cfg, "use_energy_input_channels", False):
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for {model_label}; expected use_energy_input_channels=False."
        )
    if check_batch_norm and bool(cfg.get("use_batch_norm", False)):
        raise ValueError(
            f"Batch normalization (use_batch_norm=True) is forbidden for "
            f"{model_label} because it breaks strict 1-homogeneity; expected "
            "use_batch_norm=False."
        )
    if not check_batch_norm or bool(cfg.get("use_film", False)):
        forbidden = [key for key in sorted(INTENSITY_COUPLED_FILM_KEYS) if bool(cfg.get(key, False))]
        if forbidden:
            raise ValueError(
                f"{model_label} forbids intensity-coupled FiLM features "
                f"{forbidden} when use_film=True because they break "
                "1-homogeneity. Set encode_relative_intensity=False, "
                "encode_flux=False, and encode_chemical_composition=False."
            )


def prepare_validated_stem_input(
    model: BaseSpectralModel1D,
    x: torch.Tensor,
    energy: torch.Tensor | None,
    halo_bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Validate 3D spectrum input and optionally append coordinate energy channels."""
    validate_3d_spectrum_tensor(x)
    return prepare_energy_stem_input(
        x,
        energy,
        use_energy_input_channels=bool(getattr(model, "use_energy_input_channels", False)),
        energy_scale_ev=float(getattr(model, "energy_scale_ev", 1000.0)),
        model_name=type(model).__name__,
        halo_bounds=halo_bounds,
    )


def forward_block_stack_with_film(
    model: BaseSpectralModel1D,
    x: torch.Tensor,
    blocks: nn.ModuleList,
    head: nn.Module,
    cond: dict[str, torch.Tensor] | torch.Tensor | None,
    shortcut_cond: dict[str, torch.Tensor] | None,
) -> torch.Tensor:
    """Run sequential blocks -> optional FiLM modulation -> head -> shortcut."""
    validate_3d_spectrum_tensor(x)
    h = x
    for block in blocks:
        h = block(h)
    film_gen = getattr(model, "film_gen", None)
    if bool(getattr(model, "use_film", False)) and cond is not None and film_gen is not None:
        h = apply_film_modulation(h, film_gen(cond)[0], scale_only=bool(getattr(model, "_film_scale_only", False)))
    delta = head(h)
    return model._apply_shortcut(x, delta, cond=cond, shortcut_cond=shortcut_cond)
