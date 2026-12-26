"""Unified neural network model registry and factory for spectral transfer."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from models.aspp import ASPP1D
from models.aspp_transformer import ASPPWithTransformer1D
from models.cnn_1homo import ASPP1Homo1D, ResNet1Homo1D, UNet1Homo1D
from models.fpn import FPN1D
from models.homo1d import Homo1D
from models.inception import InceptionTime1D
from models.mlp import (
    BasisMLP1D,
    BasisMLP1Homo1D,
    ResidualMLP1D,
    ResidualMLP1Homo1D,
)
from models.resnet import ResNet1D
from models.tcn import TCN1D
from models.unet import UNet1D
from schemas.model_specs import (
    MODEL_SPECS,
    SHARED_BO_SEARCH_KEYS,
    ModelSpec,
)

TrialValidatorFn = Callable[[dict[str, Any], int], str | None]
ParamCanonicalizerFn = Callable[
    [dict[str, Any], frozenset[str] | set[str], dict[str, Any] | None], None
]
CanonicalDefaultsFn = Callable[
    [dict[str, Any], dict[str, Any], dict[str, list[Any]]], dict[str, Any]
]

_MICRO_REFINEMENT_DEFAULTS: dict[str, Any] = {
    "micro_refinement_channels": 16,
    "micro_refinement_layers": 2,
    "micro_refinement_depth": 2,
    "micro_refinement_kernel_size": 5,
}
_MICRO_REFINEMENT_INACTIVE_KEYS: dict[str, tuple[str, ...]] = {
    "none": tuple(_MICRO_REFINEMENT_DEFAULTS.keys()),
    "cnn": ("micro_refinement_depth",),
    "unet": ("micro_refinement_layers",),
}


def _validate_aspp_transformer_trial(
    trial_cfg: dict[str, Any], seq_len: int
) -> str | None:
    """Check ASPPWithTransformer head divisibility and RoPE constraints."""
    del seq_len
    aspp_ch = int(trial_cfg.get("aspp_channel", 32))
    heads = int(trial_cfg.get("transformer_heads", 4))
    if heads < 1 or aspp_ch % heads != 0:
        return (
            f"aspp_channel ({aspp_ch}) is not divisible by "
            f"transformer_heads ({heads})."
        )
    pos_mode = str(trial_cfg.get("energy_pos_encoding_mode", "rope_and_macro"))
    if pos_mode == "rope_and_macro" and ((aspp_ch // heads) % 2 != 0):
        return (
            f"RoPE requires even (aspp_channel // transformer_heads), got "
            f"{aspp_ch} // {heads} = {aspp_ch // heads}."
        )
    return None


def _validate_homo1d_micro_trial(
    trial_cfg: dict[str, Any], seq_len: int
) -> str | None:
    """Check micro_refinement_kernel_size and depth against sequence length."""
    micro_type = str(trial_cfg.get("micro_refinement_type", "none")).lower()
    if micro_type == "none":
        return None
    mk = int(trial_cfg.get("micro_refinement_kernel_size", 5))
    if mk > seq_len:
        return (
            f"micro_refinement_kernel_size ({mk}) exceeds "
            f"sequence length ({seq_len})."
        )
    if micro_type == "unet":
        depth = int(trial_cfg.get("micro_refinement_depth", 2))
        if (2**depth) > seq_len:
            return (
                f"2**micro_refinement_depth ({2**depth}) exceeds "
                f"sequence length ({seq_len})."
            )
    return None


_CURVE_POLY_DEFAULTS: dict[str, Any] = {
    "shift_polynomial_degree": 1,
    "gain_polynomial_degree": 3,
}


def _canonicalize_homo1d_micro_params(
    out: dict[str, Any],
    locked: frozenset[str] | set[str],
    canon_defaults: dict[str, Any] | None,
) -> None:
    """Collapse inactive micro_refinement_* and MLP-unused poly degrees."""
    defaults = canon_defaults or {
        **_MICRO_REFINEMENT_DEFAULTS,
        **_CURVE_POLY_DEFAULTS,
    }
    raw_type = out.get(
        "micro_refinement_type",
        defaults.get("micro_refinement_type", "none"),
    )
    eff_type = str(raw_type).lower()
    for key in _MICRO_REFINEMENT_INACTIVE_KEYS.get(eff_type, ()):
        if key not in locked and key in out:
            out[key] = defaults.get(key, _MICRO_REFINEMENT_DEFAULTS[key])
    curve_mode = str(
        out.get(
            "energy_curve_mode",
            defaults.get("energy_curve_mode", "chebyshev"),
        )
    ).lower()
    if curve_mode == "mlp":
        for key, fallback in _CURVE_POLY_DEFAULTS.items():
            if key not in locked and key in out:
                out[key] = defaults.get(key, fallback)


def _build_homo1d_canonical_defaults(
    base_cfg: dict[str, Any],
    fixed_overrides: dict[str, Any],
    searched_candidates: dict[str, list[Any]],
) -> dict[str, Any]:
    """Compute canonical placeholders for inactive micro and poly params."""
    defaults: dict[str, Any] = {
        "micro_refinement_type": str(
            fixed_overrides.get(
                "micro_refinement_type",
                base_cfg.get("micro_refinement_type", "none"),
            )
        ).lower(),
        "energy_curve_mode": str(
            fixed_overrides.get(
                "energy_curve_mode",
                base_cfg.get("energy_curve_mode", "chebyshev"),
            )
        ).lower(),
    }
    for key, fallback in {
        **_MICRO_REFINEMENT_DEFAULTS,
        **_CURVE_POLY_DEFAULTS,
    }.items():
        if key in searched_candidates:
            defaults[key] = min(searched_candidates[key])
        elif key in fixed_overrides:
            defaults[key] = fixed_overrides[key]
        else:
            defaults[key] = base_cfg.get(key, fallback)
    return defaults


@dataclass(frozen=True)
class ModelRegistration:
    """Unified registration binding ModelSpec, class, and optional BO hooks."""

    spec: ModelSpec
    model_class: type[nn.Module]
    trial_validator: TrialValidatorFn | None = None
    param_canonicalizer: ParamCanonicalizerFn | None = None
    canonical_defaults_builder: CanonicalDefaultsFn | None = None


_BUILTIN_MODEL_CLASSES: dict[str, type[nn.Module]] = {
    "resnet": ResNet1D,
    "resnet_1homo": ResNet1Homo1D,
    "unet": UNet1D,
    "unet_1homo": UNet1Homo1D,
    "aspp": ASPP1D,
    "aspp_1homo": ASPP1Homo1D,
    "inception_time": InceptionTime1D,
    "tcn": TCN1D,
    "fpn": FPN1D,
    "aspp_with_transformer": ASPPWithTransformer1D,
    "1homo": Homo1D,
    "mlp": ResidualMLP1D,
    "mlp_1homo": ResidualMLP1Homo1D,
    "basis_mlp": BasisMLP1D,
    "basis_mlp_1homo": BasisMLP1Homo1D,
}

_BUILTIN_HOOKS: dict[str, dict[str, Any]] = {
    "aspp_with_transformer": {
        "trial_validator": _validate_aspp_transformer_trial,
    },
    "1homo": {
        "trial_validator": _validate_homo1d_micro_trial,
        "param_canonicalizer": _canonicalize_homo1d_micro_params,
        "canonical_defaults_builder": _build_homo1d_canonical_defaults,
    },
}

MODEL_REGISTRATIONS: dict[str, ModelRegistration] = {
    name: ModelRegistration(
        spec=MODEL_SPECS[name],
        model_class=cls,
        **_BUILTIN_HOOKS.get(name, {}),
    )
    for name, cls in _BUILTIN_MODEL_CLASSES.items()
}
MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    name: reg.model_class for name, reg in MODEL_REGISTRATIONS.items()
}

# Validate built-in MODEL_SPECS and MODEL_REGISTRATIONS stay in lockstep.
if set(MODEL_SPECS) != set(MODEL_REGISTRATIONS):
    missing_reg = sorted(set(MODEL_SPECS) - set(MODEL_REGISTRATIONS))
    extra_reg = sorted(set(MODEL_REGISTRATIONS) - set(MODEL_SPECS))
    raise RuntimeError(
        f"MODEL_SPECS and MODEL_REGISTRATIONS mismatch: "
        f"missing={missing_reg}, extra={extra_reg}."
    )

NO_SLIDING_WINDOW_MODEL_TYPES: frozenset[str] = frozenset(
    name
    for name, reg in MODEL_REGISTRATIONS.items()
    if not reg.spec.supports_sliding_window
)
NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES: frozenset[str] = frozenset(
    name
    for name, reg in MODEL_REGISTRATIONS.items()
    if not reg.spec.supports_energy_input_channels
)

__all__ = [
    "MODEL_REGISTRATIONS",
    "MODEL_REGISTRY",
    "ModelRegistration",
    "NO_ENERGY_INPUT_CHANNELS_MODEL_TYPES",
    "NO_SLIDING_WINDOW_MODEL_TYPES",
    "get_model_registration",
    "instantiate_model",
    "register_model",
    "validate_registered_model_capabilities",
]


def get_model_registration(model_type: str) -> ModelRegistration:
    """Return the ModelRegistration for model_type or raise ValueError."""
    norm_type = model_type.lower()
    registration = MODEL_REGISTRATIONS.get(norm_type)
    if registration is None:
        valid = ", ".join(repr(k) for k in MODEL_REGISTRATIONS)
        raise ValueError(
            f"Unknown model_type {model_type!r}. Expected one of: {valid}."
        )
    return registration


def register_model(
    name: str,
    model_class: type[nn.Module],
    *,
    spec: ModelSpec | None = None,
    trial_validator: TrialValidatorFn | None = None,
    param_canonicalizer: ParamCanonicalizerFn | None = None,
    canonical_defaults_builder: CanonicalDefaultsFn | None = None,
) -> ModelRegistration:
    """Register a spectral model class together with its spec and BO hooks."""
    norm_name = name.lower()
    effective_spec = (
        spec
        if spec is not None
        else ModelSpec(
            config_file=f"{norm_name}.yaml",
            supports_sliding_window=bool(
                getattr(model_class, "supports_sliding_window", True)
            ),
            supports_energy_input_channels=bool(
                getattr(model_class, "supports_energy_input_channels", True)
            ),
            bo_search_keys=SHARED_BO_SEARCH_KEYS | {"shortcut"},
        )
    )
    registration = ModelRegistration(
        spec=effective_spec,
        model_class=model_class,
        trial_validator=trial_validator,
        param_canonicalizer=param_canonicalizer,
        canonical_defaults_builder=canonical_defaults_builder,
    )
    MODEL_REGISTRATIONS[norm_name] = registration
    MODEL_REGISTRY[norm_name] = model_class
    return registration


def validate_registered_model_capabilities(
    model_type: str,
    *,
    use_sliding_window: bool = False,
    use_energy_input_channels: bool = False,
) -> type[nn.Module]:
    """Validate architecture lookup and live capability flags via registry."""
    registration = get_model_registration(model_type)
    spec = registration.spec
    if use_sliding_window and not spec.supports_sliding_window:
        raise ValueError(
            f"Sliding window mode (use_sliding_window=True) is not supported "
            f"for model_type={model_type!r}. Please set "
            "'use_sliding_window: false'."
        )
    if use_energy_input_channels and not spec.supports_energy_input_channels:
        raise ValueError(
            f"Early coordinate input (use_energy_input_channels=True) is not "
            f"supported for model_type={model_type!r}. "
            "Expected use_energy_input_channels=False."
        )
    return registration.model_class


def instantiate_model(
    model_type: str,
    seq_len: int,
    config: dict[str, Any] | None = None,
) -> nn.Module:
    """Instantiate a 1D spectral neural network by architecture name."""
    cfg = config or {}
    model_class = validate_registered_model_capabilities(
        model_type,
        use_energy_input_channels=bool(
            cfg.get("use_energy_input_channels", False)
        ),
    )
    return model_class(seq_len, config=cfg)
