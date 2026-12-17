"""Search-space partitioning, Ax hierarchy, and valid-grid utilities."""

from collections.abc import Callable, Sequence
import itertools
import json
import math
import random
from typing import Any
import warnings

from models.factory import (
    NO_SLIDING_WINDOW_MODEL_TYPES,
    validate_registered_model_capabilities,
)
from utility.config_io import CNN_1HOMO_MODEL_TYPES, ONE_HOMO_MODEL_TYPES
from utility.config_schema import BayesianSearchSpaceConfig

_SHARED_SEARCH_KEYS = (
    "learning_rate",
    "l2_weight",
    "batch_size",
    "dropout",
    "use_film",
    "film_shortcut",
    "film_internal_layers",
)
_SLIDING_WINDOW_SEARCH_KEYS = ("window_size", "stride")
_HIERARCHY_KEYS = (
    "shortcut",
    "use_film",
    "film_shortcut",
    "film_internal_layers",
)
_PAIR_ROOT_NAME = "_shortcut_use_film"
_PAIR_LABELS = {
    (False, False): "F_F",
    (False, True): "F_T",
    (True, False): "T_F",
    (True, True): "T_T",
}
_LABEL_TO_PAIR = {v: k for k, v in _PAIR_LABELS.items()}

_MODEL_ACTIVE_SEARCH_KEYS: dict[str, frozenset[str]] = {
    "resnet": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "resnet_channel",
            "num_layers",
            "shortcut",
        }
    ),
    "resnet_1homo": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "resnet_channel",
            "num_layers",
            "shortcut",
        }
    ),
    "unet": frozenset(
        {*_SHARED_SEARCH_KEYS, "kernel_size", "unet_channel", "depth", "shortcut"}
    ),
    "unet_1homo": frozenset(
        {*_SHARED_SEARCH_KEYS, "kernel_size", "unet_channel", "depth", "shortcut"}
    ),
    "aspp": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "aspp_backbone_channel",
            "aspp_channel",
            "multi_grid",
            "aspp_rates",
            "shortcut",
        }
    ),
    "aspp_1homo": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "aspp_backbone_channel",
            "aspp_channel",
            "multi_grid",
            "aspp_rates",
            "shortcut",
        }
    ),
    "aspp_with_transformer": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "aspp_backbone_channel",
            "aspp_channel",
            "multi_grid",
            "aspp_rates",
            "fov_transformer_layers",
            "energy_transformer_layers",
            "transformer_heads",
            "transformer_feedforward_multiplier",
            "transformer_dropout",
            "use_channel_attention",
            "channel_attention_reduction",
            "shortcut",
        }
    ),
    "fpn": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "fpn_base_channel",
            "fpn_pyramid_channel",
            "depth",
            "shortcut",
        }
    ),
    "inception_time": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "inception_channel",
            "bottleneck_channels",
            "kernel_sizes",
            "num_blocks",
            "modules_per_block",
            "use_bottleneck",
            "shortcut",
        }
    ),
    "tcn": frozenset(
        {
            *_SHARED_SEARCH_KEYS,
            "kernel_size",
            "tcn_channel",
            "dilations",
            "shortcut",
        }
    ),
    "1homo": frozenset(
        {
            "learning_rate",
            "l2_weight",
            "batch_size",
            "use_film",
            "energy_curve_mode",
            "shift_polynomial_degree",
            "gain_polynomial_degree",
            "energy_mlp_hidden_dim",
            "max_shift_ev",
            "resolution_kernel_points",
            "resolution_span_ev",
            "use_inelastic_tail",
            "micro_refinement_type",
            "micro_refinement_channels",
            "micro_refinement_layers",
            "micro_refinement_depth",
            "micro_refinement_kernel_size",
        }
    ),
}


def resolve_active_search_keys(model_type: str, use_sw: bool) -> frozenset[str]:
    """Return valid search_space keys for the active model and SW mode."""
    if model_type not in _MODEL_ACTIVE_SEARCH_KEYS:
        raise ValueError(
            f"Unsupported model_type={model_type!r} for Bayesian optimization. "
            f"Expected one of {sorted(_MODEL_ACTIVE_SEARCH_KEYS.keys())}."
        )
    keys = set(_MODEL_ACTIVE_SEARCH_KEYS[model_type])
    if use_sw and model_type not in NO_SLIDING_WINDOW_MODEL_TYPES:
        keys.update(_SLIDING_WINDOW_SEARCH_KEYS)
    return frozenset(keys)


def validate_model_mode_compatibility(
    model_type: str, cfg: dict[str, Any], use_sw: bool
) -> None:
    """Reject sliding window or energy channels for unsupported models."""
    validate_registered_model_capabilities(
        model_type,
        use_sliding_window=use_sw,
        use_energy_input_channels=bool(
            cfg.get("use_energy_input_channels", False)
        ),
    )


def partition_search_space(
    raw_search_space: dict[str, Any],
    model_type: str,
    use_sw: bool,
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Validate search_space and split into 1-value fixed and >1 searched."""
    validated = BayesianSearchSpaceConfig.model_validate(
        raw_search_space
    ).model_dump(exclude_none=True)
    active_keys = resolve_active_search_keys(model_type, use_sw)

    fixed_overrides: dict[str, Any] = {}
    searched_candidates: dict[str, list[Any]] = {}
    for key, values in validated.items():
        if key not in active_keys:
            warnings.warn(
                f"Ignoring unsupported search_space key {key!r} for "
                f"model_type={model_type!r}, use_sliding_window={use_sw}.",
                UserWarning,
                stacklevel=2,
            )
            continue
        if len(values) == 1:
            fixed_overrides[key] = values[0]
        else:
            searched_candidates[key] = list(values)
    return fixed_overrides, searched_candidates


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


def build_canonical_defaults(
    base_cfg: dict[str, Any],
    fixed_overrides: dict[str, Any],
    searched_candidates: dict[str, list[Any]],
) -> dict[str, Any]:
    """Compute canonical placeholder values for inactive micro parameters."""
    defaults: dict[str, Any] = {
        "micro_refinement_type": str(
            fixed_overrides.get(
                "micro_refinement_type",
                base_cfg.get("micro_refinement_type", "none"),
            )
        ).lower()
    }
    for key, fallback in _MICRO_REFINEMENT_DEFAULTS.items():
        if key in searched_candidates:
            defaults[key] = min(searched_candidates[key])
        elif key in fixed_overrides:
            defaults[key] = fixed_overrides[key]
        else:
            defaults[key] = base_cfg.get(key, fallback)
    return defaults


def _canonicalize_micro_refinement_params(
    out: dict[str, Any],
    locked: frozenset[str] | set[str],
    canon_defaults: dict[str, Any] | None,
) -> None:
    """Collapse inactive micro_refinement_* parameters to canonical defaults."""
    defaults = canon_defaults or _MICRO_REFINEMENT_DEFAULTS
    raw_type = out.get(
        "micro_refinement_type",
        defaults.get("micro_refinement_type", "none"),
    )
    eff_type = str(raw_type).lower()
    for key in _MICRO_REFINEMENT_INACTIVE_KEYS.get(eff_type, ()):
        if key not in locked and key in out:
            out[key] = defaults.get(key, _MICRO_REFINEMENT_DEFAULTS[key])


def canonicalize_hierarchy_params(
    params: dict[str, Any],
    fixed_keys: frozenset[str] | set[str] | None = None,
    canon_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collapse inactive conditional FiLM and micro parameters to defaults."""
    out = dict(params)
    locked = fixed_keys or frozenset()
    shortcut_on = bool(out.get("shortcut", True))
    use_film_on = bool(out.get("use_film", False))
    if "film_shortcut" not in locked and not (shortcut_on and use_film_on):
        out["film_shortcut"] = False
    if "film_internal_layers" not in locked and not bool(
        out.get("film_shortcut", False)
    ):
        out["film_internal_layers"] = True
    _canonicalize_micro_refinement_params(out, locked, canon_defaults)
    return out


def canonical_param_key(
    params: dict[str, Any],
    tracked_keys: Sequence[str],
    fixed_keys: frozenset[str] | set[str] | None = None,
    canon_defaults: dict[str, Any] | None = None,
) -> str:
    """Return deterministic JSON key for deduplicating parameter sets."""
    canon = canonicalize_hierarchy_params(
        params, fixed_keys=fixed_keys, canon_defaults=canon_defaults
    )
    subset = {k: canon.get(k) for k in sorted(tracked_keys)}
    return json.dumps(subset, sort_keys=True)


def _check_sw_bounds(
    trial_cfg: dict[str, Any], full_len: int
) -> tuple[int, str | None]:
    """Validate sliding window size and stride against full spectrum length."""
    seq_len = int(trial_cfg.get("window_size", 15))
    if seq_len < 3 or seq_len > full_len:
        return seq_len, (
            f"window_size ({seq_len}) must be between 3 and "
            f"full_spectrum_length ({full_len})."
        )
    stride = int(trial_cfg.get("stride", max(1, seq_len // 2)))
    if stride < 1 or stride > seq_len:
        return seq_len, (
            f"stride ({stride}) must be between 1 and window_size ({seq_len})."
        )
    return seq_len, None


def _check_micro_refinement_constraints(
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


def _check_seq_len_constraints(
    trial_cfg: dict[str, Any], full_len: int, use_sw: bool
) -> str | None:
    """Check window, stride, kernel, and depth consistency."""
    if use_sw:
        seq_len, sw_err = _check_sw_bounds(trial_cfg, full_len)
        if sw_err is not None:
            return sw_err
    else:
        seq_len = full_len

    if "kernel_size" in trial_cfg and int(trial_cfg["kernel_size"]) > seq_len:
        return (
            f"kernel_size ({trial_cfg['kernel_size']}) exceeds "
            f"sequence length ({seq_len})."
        )
    if "kernel_sizes" in trial_cfg:
        max_k = max(int(k) for k in trial_cfg["kernel_sizes"])
        if max_k > seq_len:
            return (
                f"max(kernel_sizes) ({max_k}) exceeds "
                f"sequence length ({seq_len})."
            )
    if "depth" in trial_cfg and (2 ** int(trial_cfg["depth"])) > seq_len:
        return (
            f"2**depth ({2 ** int(trial_cfg['depth'])}) exceeds "
            f"sequence length ({seq_len})."
        )
    return _check_micro_refinement_constraints(trial_cfg, seq_len)


def _check_transformer_constraints(
    trial_cfg: dict[str, Any], model_type: str
) -> str | None:
    """Check ASPPWithTransformer head divisibility and RoPE constraints."""
    if model_type != "aspp_with_transformer":
        return None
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


def _check_lr_constraints(trial_cfg: dict[str, Any]) -> str | None:
    """Check learning_rate against min_learning_rate when configured."""
    if "min_learning_rate" not in trial_cfg or "learning_rate" not in trial_cfg:
        return None
    lr = float(trial_cfg["learning_rate"])
    min_lr = float(trial_cfg["min_learning_rate"])
    if lr < min_lr:
        return f"learning_rate ({lr}) < min_learning_rate ({min_lr})."
    if bool(trial_cfg.get("film_shortcut", False)):
        rel_lr = float(trial_cfg.get("relative_learning_rate", 0.1))
        if lr * rel_lr < min_lr:
            return (
                f"shortcut_lr ({lr * rel_lr}) < min_learning_rate ({min_lr})."
            )
    return None


def _check_shortcut_and_1homo_constraints(
    trial_cfg: dict[str, Any], model_type: str
) -> str | None:
    """Check film_shortcut prerequisites and 1-homogeneity trial guards."""
    if bool(trial_cfg.get("film_shortcut", False)):
        if not bool(trial_cfg.get("shortcut", True)):
            return "film_shortcut=True requires shortcut=True."
        if not bool(trial_cfg.get("use_film", False)):
            return "film_shortcut=True requires use_film=True."
    if model_type in CNN_1HOMO_MODEL_TYPES and bool(
        trial_cfg.get("use_batch_norm", False)
    ):
        return f"{model_type} forbids use_batch_norm=True."
    if model_type in ONE_HOMO_MODEL_TYPES and bool(
        trial_cfg.get("use_film", False)
    ):
        if bool(trial_cfg.get("encode_relative_intensity", False)) or bool(
            trial_cfg.get("encode_flux", False)
        ):
            return (
                f"{model_type} with use_film=True forbids "
                "encode_relative_intensity and encode_flux."
            )
    return None


def check_trial_compatibility(
    trial_cfg: dict[str, Any],
    model_type: str,
    full_len: int,
    use_sw: bool,
) -> str | None:
    """Return incompatibility reason if trial_cfg is invalid, else None."""
    return (
        _check_shortcut_and_1homo_constraints(trial_cfg, model_type)
        or _check_seq_len_constraints(trial_cfg, full_len, use_sw)
        or _check_transformer_constraints(trial_cfg, model_type)
        or _check_lr_constraints(trial_cfg)
    )


def _encode_float_choice(
    name: str, values: list[float]
) -> tuple[dict[str, Any], Callable[[Any], float], Callable[[Any], Any]]:
    """Build an Ax ChoiceParameter for floats, rank-scaling wide ranges."""
    sorted_vals = sorted(float(v) for v in values)
    pos_vals = [v for v in sorted_vals if v > 0.0]
    wide_span = len(pos_vals) >= 2 and (max(pos_vals) / min(pos_vals)) >= 100.0
    if wide_span:
        spec = {
            "name": name,
            "type": "choice",
            "values": list(range(len(sorted_vals))),
            "value_type": "int",
            "is_ordered": True,
            "sort_values": True,
        }
        val_to_rank = {v: idx for idx, v in enumerate(sorted_vals)}
        return (
            spec,
            lambda raw, sv=sorted_vals: sv[int(raw)],
            lambda v, r=val_to_rank: r[float(v)],
        )

    spec = {
        "name": name,
        "type": "choice",
        "values": sorted_vals,
        "value_type": "float",
        "is_ordered": True,
        "sort_values": True,
    }
    return spec, lambda raw: float(raw), lambda v: float(v)


def encode_choice_parameter(
    name: str, values: list[Any]
) -> tuple[dict[str, Any], Callable[[Any], Any], Callable[[Any], Any]]:
    """Convert a candidate list (>= 2 items) into an Ax ChoiceParameter."""
    # Dispatch encoding by candidate value type (list, bool, int, float).
    first = values[0]
    if isinstance(first, list):
        encoded = [json.dumps(v) for v in values]
        mapping = {enc: list(orig) for enc, orig in zip(encoded, values)}
        spec = {
            "name": name,
            "type": "choice",
            "values": encoded,
            "value_type": "str",
            "is_ordered": False,
            "sort_values": False,
        }
        return (
            spec,
            lambda raw, m=mapping: list(m[str(raw)]),
            lambda v: json.dumps(list(v)),
        )

    if isinstance(first, str):
        str_vals = [str(v) for v in values]
        spec = {
            "name": name,
            "type": "choice",
            "values": str_vals,
            "value_type": "str",
            "is_ordered": False,
            "sort_values": False,
        }
        return spec, lambda raw: str(raw), lambda v: str(v)

    if isinstance(first, bool):
        spec = {
            "name": name,
            "type": "choice",
            "values": [bool(v) for v in values],
            "value_type": "bool",
            "is_ordered": True,
            "sort_values": True,
        }
        return spec, lambda raw: bool(raw), lambda v: bool(v)

    if isinstance(first, int):
        spec = {
            "name": name,
            "type": "choice",
            "values": sorted(int(v) for v in values),
            "value_type": "int",
            "is_ordered": True,
            "sort_values": True,
        }
        return spec, lambda raw: int(raw), lambda v: int(v)

    return _encode_float_choice(name, values)


def _bool_spec(
    name: str, values: list[bool], dependents: dict[Any, list[str]] | None = None
) -> dict[str, Any]:
    """Build a boolean Ax ChoiceParameter with optional dependents."""
    spec: dict[str, Any] = {
        "name": name,
        "type": "choice",
        "values": [bool(v) for v in values],
        "value_type": "bool",
        "is_ordered": True,
        "sort_values": True,
    }
    if dependents:
        spec["dependents"] = dependents
    return spec


def _resolve_hierarchy_values(
    base_cfg: dict[str, Any],
    fixed_overrides: dict[str, Any],
    searched_candidates: dict[str, list[Any]],
) -> dict[str, tuple[bool, list[bool]]]:
    """Determine (is_searched, candidate_values) for the 4 hierarchy keys."""
    defaults = {
        "shortcut": True,
        "use_film": False,
        "film_shortcut": False,
        "film_internal_layers": True,
    }
    resolved: dict[str, tuple[bool, list[bool]]] = {}
    for key in _HIERARCHY_KEYS:
        if key in searched_candidates:
            resolved[key] = (True, [bool(v) for v in searched_candidates[key]])
        elif key in fixed_overrides:
            resolved[key] = (False, [bool(fixed_overrides[key])])
        else:
            resolved[key] = (False, [bool(base_cfg.get(key, defaults[key]))])
    return resolved


def _build_paired_root_spec(
    sc_vals: list[bool], uf_vals: list[bool], child: str
) -> dict[str, Any]:
    """Construct combined (shortcut, use_film) root ChoiceParameter spec."""
    pair_vals = [_PAIR_LABELS[(s, u)] for s in sc_vals for u in uf_vals]
    spec: dict[str, Any] = {
        "name": _PAIR_ROOT_NAME,
        "type": "choice",
        "values": pair_vals,
        "value_type": "str",
        "is_ordered": False,
        "sort_values": False,
    }
    if "T_T" in pair_vals:
        spec["dependents"] = {"T_T": [child]}
    return spec


def _single_root_deps(
    other_searched: bool, other_vals: list[bool], child: str | None
) -> dict[bool, list[str]] | None:
    """Return dependent child mapping for an independent boolean root node."""
    if not other_searched and other_vals == [True] and child is not None:
        return {True: [child]}
    return None


def _attach_pair_or_independent_roots(
    parameters: list[dict[str, Any]],
    h_info: dict[str, tuple[bool, list[bool]]],
    child: str | None,
) -> bool:
    """Append paired or independent shortcut/use_film root nodes to Ax."""
    sc_searched, sc_vals = h_info["shortcut"]
    uf_searched, uf_vals = h_info["use_film"]
    if sc_searched and uf_searched and child is not None:
        parameters.append(_build_paired_root_spec(sc_vals, uf_vals, child))
        return True
    if sc_searched:
        deps = _single_root_deps(uf_searched, uf_vals, child)
        parameters.append(_bool_spec("shortcut", sc_vals, deps))
    if uf_searched:
        deps = _single_root_deps(sc_searched, sc_vals, child)
        parameters.append(_bool_spec("use_film", uf_vals, deps))
    return False


def _resolve_root_child_name(
    fs_active: bool, fi_active: bool, fs_vals: list[bool]
) -> str | None:
    """Determine first dependent child attached beneath root FiLM flags."""
    if fs_active:
        return "film_shortcut"
    if fi_active and fs_vals == [True]:
        return "film_internal_layers"
    return None


def _attach_hierarchy_nodes(
    parameters: list[dict[str, Any]],
    h_info: dict[str, tuple[bool, list[bool]]],
) -> dict[str, Any]:
    """Append Tree-1 hierarchical Ax parameter specs and return metadata."""
    _, sc_vals = h_info["shortcut"]
    _, uf_vals = h_info["use_film"]
    fs_searched, fs_vals = h_info["film_shortcut"]
    fi_searched, fi_vals = h_info["film_internal_layers"]

    can_fs = (True in sc_vals) and (True in uf_vals)
    fs_active = fs_searched and can_fs
    fi_active = fi_searched and can_fs and (True in fs_vals)
    child = _resolve_root_child_name(fs_active, fi_active, fs_vals)

    use_pair = _attach_pair_or_independent_roots(parameters, h_info, child)
    if fs_active:
        fs_deps = {True: ["film_internal_layers"]} if fi_active else None
        parameters.append(_bool_spec("film_shortcut", fs_vals, fs_deps))
    if fi_active:
        parameters.append(_bool_spec("film_internal_layers", fi_vals))

    return {
        "use_pair": use_pair,
        "fs_active": fs_active,
        "fi_active": fi_active,
        "sc_default": sc_vals[0],
        "uf_default": uf_vals[0],
        "sc_searched": h_info["shortcut"][0],
        "uf_searched": h_info["use_film"][0],
        "fs_vals": fs_vals,
    }


def _make_hierarchy_codecs(
    h_meta: dict[str, Any],
    decoders: dict[str, Callable[[Any], Any]],
    encoders: dict[str, Callable[[Any], Any]],
    fixed_keys: frozenset[str],
    canon_defaults: dict[str, Any] | None = None,
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[dict[str, Any]], dict[str, Any]]]:
    """Create Ax->model decoder and model->Ax encoder for Tree 1."""

    def decode_ax_params(raw: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if k == _PAIR_ROOT_NAME:
                sc_val, uf_val = _LABEL_TO_PAIR[str(v)]
                out["shortcut"] = sc_val
                out["use_film"] = uf_val
            elif k in decoders:
                out[k] = decoders[k](v)
            else:
                out[k] = v
        return canonicalize_hierarchy_params(
            out, fixed_keys=fixed_keys, canon_defaults=canon_defaults
        )

    def encode_to_ax(params: dict[str, Any]) -> dict[str, Any]:
        canon = canonicalize_hierarchy_params(
            params, fixed_keys=fixed_keys, canon_defaults=canon_defaults
        )
        encoded: dict[str, Any] = {
            k: enc_fn(canon[k]) for k, enc_fn in encoders.items()
        }
        sc_val = bool(canon.get("shortcut", h_meta["sc_default"]))
        uf_val = bool(canon.get("use_film", h_meta["uf_default"]))
        if h_meta["use_pair"]:
            encoded[_PAIR_ROOT_NAME] = _PAIR_LABELS[(sc_val, uf_val)]
        return _populate_hierarchy_encoded(encoded, canon, sc_val, uf_val, h_meta)

    return decode_ax_params, encode_to_ax


def _attach_independent_root_values(
    encoded: dict[str, Any],
    sc_val: bool,
    uf_val: bool,
    h_meta: dict[str, Any],
) -> None:
    """Populate independent shortcut/use_film entries when not paired."""
    if h_meta["use_pair"]:
        return
    if h_meta["sc_searched"]:
        encoded["shortcut"] = sc_val
    if h_meta["uf_searched"]:
        encoded["use_film"] = uf_val


def _populate_hierarchy_encoded(
    encoded: dict[str, Any],
    canon: dict[str, Any],
    sc_val: bool,
    uf_val: bool,
    h_meta: dict[str, Any],
) -> dict[str, Any]:
    """Attach active hierarchical parameters for ax_client.attach_trial."""
    _attach_independent_root_values(encoded, sc_val, uf_val, h_meta)
    if not (sc_val and uf_val):
        return encoded
    fs_val = (
        bool(canon.get("film_shortcut", False))
        if h_meta["fs_active"]
        else (h_meta["fs_vals"] == [True])
    )
    if h_meta["fs_active"]:
        encoded["film_shortcut"] = fs_val
    if h_meta["fi_active"] and fs_val:
        encoded["film_internal_layers"] = bool(
            canon.get("film_internal_layers", True)
        )
    return encoded


def build_ax_search_space(
    base_cfg: dict[str, Any],
    fixed_overrides: dict[str, Any],
    searched_candidates: dict[str, list[Any]],
) -> tuple[
    list[dict[str, Any]],
    Callable[[dict[str, Any]], dict[str, Any]],
    Callable[[dict[str, Any]], dict[str, Any]],
]:
    """Build Ax parameter specs (with Tree 1 hierarchy) and codecs."""
    parameters: list[dict[str, Any]] = []
    decoders: dict[str, Callable[[Any], Any]] = {}
    encoders: dict[str, Callable[[Any], Any]] = {}

    for name, values in searched_candidates.items():
        if name in _HIERARCHY_KEYS:
            continue
        spec, dec_fn, enc_fn = encode_choice_parameter(name, values)
        parameters.append(spec)
        decoders[name] = dec_fn
        encoders[name] = enc_fn

    h_info = _resolve_hierarchy_values(
        base_cfg, fixed_overrides, searched_candidates
    )
    h_meta = _attach_hierarchy_nodes(parameters, h_info)
    canon_defaults = build_canonical_defaults(
        base_cfg, fixed_overrides, searched_candidates
    )
    decode_fn, encode_fn = _make_hierarchy_codecs(
        h_meta,
        decoders,
        encoders,
        frozenset(fixed_overrides.keys()),
        canon_defaults=canon_defaults,
    )
    return parameters, decode_fn, encode_fn


def enumerate_valid_combinations(
    base_cfg: dict[str, Any],
    fixed_overrides: dict[str, Any],
    searched_candidates: dict[str, list[Any]],
    model_type: str,
    full_len: int,
    use_sw: bool,
) -> tuple[list[dict[str, Any]], int, int]:
    """Enumerate distinct canonical valid combinations and return counts."""
    fixed_keys = frozenset(fixed_overrides.keys())
    canon_defaults = build_canonical_defaults(
        base_cfg, fixed_overrides, searched_candidates
    )
    if not searched_candidates:
        merged = canonicalize_hierarchy_params(
            {**base_cfg, **fixed_overrides},
            fixed_keys=fixed_keys,
            canon_defaults=canon_defaults,
        )
        err = check_trial_compatibility(merged, model_type, full_len, use_sw)
        if err is not None:
            raise ValueError(f"Fixed BO configuration is invalid: {err}")
        return [dict(fixed_overrides)], 1, 1

    keys = list(searched_candidates.keys())
    lists = [searched_candidates[k] for k in keys]
    total_combos = math.prod(len(vals) for vals in lists)
    tracked_keys = sorted(set(fixed_overrides.keys()) | set(keys))

    valid_pool: list[dict[str, Any]] = []
    seen_canon: set[str] = set()
    for combo in itertools.product(*lists):
        raw_params = {**fixed_overrides, **dict(zip(keys, combo))}
        canon_params = canonicalize_hierarchy_params(
            raw_params, fixed_keys=fixed_keys, canon_defaults=canon_defaults
        )
        key = canonical_param_key(
            canon_params,
            tracked_keys,
            fixed_keys=fixed_keys,
            canon_defaults=canon_defaults,
        )
        if key in seen_canon:
            continue
        seen_canon.add(key)
        merged = {**base_cfg, **canon_params}
        if check_trial_compatibility(merged, model_type, full_len, use_sw) is None:
            valid_pool.append({k: canon_params[k] for k in tracked_keys})

    return valid_pool, len(valid_pool), total_combos


def pick_unseen_valid_combo(
    valid_pool: list[dict[str, Any]],
    seen_keys: set[str],
    tracked_keys: Sequence[str],
    rng: random.Random,
    fixed_keys: frozenset[str] | set[str] | None = None,
    canon_defaults: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Select a random unseen valid parameter dict, or None if exhausted."""
    unseen = [
        p
        for p in valid_pool
        if canonical_param_key(
            p, tracked_keys, fixed_keys=fixed_keys, canon_defaults=canon_defaults
        )
        not in seen_keys
    ]
    if not unseen:
        return None
    return dict(rng.choice(unseen))
